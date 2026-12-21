//! THE EXACTNESS STUDY of the chunked parallel Gated DeltaNet form against the per-token rule on
//! REAL Bonsai rows (Orca item 748): the capture `bonsai-capture-v1.bin` (sha256 `9b4490db…`) and
//! the official `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (`ededc9fc…`), the GDN tail's inputs
//! formed by the chain's own law (item 720's `gpu_gdn_tail_batch.rs` transcription: the host fold,
//! the int8 chart, the as-stored PQ2 gemv, the two small F32 projections, the conv + SiLU, the L2
//! norms, the gate scalars), then the SAME Q32.32 recurrence run two ways, per value head:
//!
//! 1. the per-token rule [`nous::engine::delta_head_step_ref`] (the deferred-decay carrier);
//! 2. the WY/UT chunk [`nous::engine::delta_head_chunk`] at 2, 4 and 8 rows;
//! 3. the chunk monoid [`nous::engine::delta_chunk_pair`] + [`delta_chunk_compose`] +
//!    [`delta_readout_correct`] (the parallel scan route).
//!
//! Every number is a deviation in Q32.32 LSB (1 LSB = 2^-32) over the 128x128 state words and
//! the readout words, with the relative figure against the oracle's row scale. The chunked form
//! is a REASSOCIATION: bit-identity is not assumed and is reported, not asserted.
//!
//! ```sh
//! ITEM720_CAPTURE=$HOME/item720-data/bonsai-capture-v1.bin \
//! ITEM720_CAPTURE_SHA256=9b4490db3a8ac106f7185c70a5c5caa7a7d4266d635675c404092f45d8d646a8 \
//! PQ2_BONSAI=<Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf> \
//! cargo test -p nous --features gpu --test gdn_chunk_exactness -- --ignored --nocapture
//! ```

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "a study: the chain's laws are transcribed with its short names as item 720's test does"
)]

#[path = "support/bonsai_capture.rs"]
mod cap;

use cap::{bonsai, f32_tensor, fold_chart, small_projection, Capture, Pq2Tensor, STAGE_LN1_OUT};
use nous::engine::{
    delta_chunk_apply, delta_chunk_compose, delta_chunk_decays, delta_chunk_pair, delta_head_chunk,
    delta_head_step_ref, f32_to_fixed, ChunkAffine, CHUNK_MAX, F32,
};
use nous::format::gguf::Gguf;
use nous::gpu::nn::delta_chunk_bytes;
use nous::gpu::runtime::{Buffer, Dispatch, Gpu};

/// The chain's `silu` in f32.
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The chain's `g` (the log decay): `softplus(alpha + dt_bias) * a` in f32, the kernel's
/// `max(t,0) + log(1 + exp(-|t|))` form.
fn log_decay(alpha: f32, dt: f32, a: f32) -> f32 {
    let t = alpha + dt;
    let sp = t.max(0.0) + (1.0 + (-t.abs()).exp()).ln();
    sp * a
}

/// The Q32.32 image of an f32 through apeiron's one conversion law.
fn q32(x: f32) -> i64 {
    f32_to_fixed(F32::from_bits(x.to_bits())).expect("the activation is in the Q32.32 range")
}

struct Rows {
    /// per token, every head: q (normalised, 1/sqrt(hd) folded), k (normalised), v
    q: Vec<i64>,
    k: Vec<i64>,
    v: Vec<i64>,
    decay: Vec<i64>,
    beta: Vec<i64>,
}

/// The GDN tail's inputs for `rows` tokens of `layer`, by the chain's law (item 720).
fn tail_rows(gguf: &Gguf, c: &Capture, layer: usize, rows: usize) -> Rows {
    let (hd, nv, nk, hidden) = (c.gdn_hd, c.n_v_heads, c.n_k_heads, c.hidden);
    let (kd, vd, cd) = (c.key_dim(), c.value_dim(), c.conv_dim());
    let qkv_t = Pq2Tensor::open(gguf, &format!("blk.{layer}.attn_qkv.weight"));
    let beta_w = f32_tensor(gguf, &format!("blk.{layer}.ssm_beta.weight"));
    let alpha_w = f32_tensor(gguf, &format!("blk.{layer}.ssm_alpha.weight"));
    let conv_w = f32_tensor(gguf, &format!("blk.{layer}.ssm_conv1d.weight"));
    let dt_bias = f32_tensor(gguf, &format!("blk.{layer}.ssm_dt.bias"));
    let a_w = f32_tensor(gguf, &format!("blk.{layer}.ssm_a"));
    assert_eq!(qkv_t.m, cd, "attn_qkv is conv_dim rows");
    assert_eq!(
        conv_w.len(),
        cd * c.d_conv,
        "conv weights are [conv_dim, d_conv]"
    );
    let signs = c.signs_for(hidden);
    let normed: Vec<Vec<f32>> = c
        .layers
        .iter()
        .filter(|l| l.gdn)
        .filter_map(|l| l.stages[STAGE_LN1_OUT].as_ref())
        .flat_map(|s| (0..s.rows.len() / s.width).map(move |i| s.row(i).to_vec()))
        .collect();
    assert!(!normed.is_empty(), "the capture holds GDN normed rows");

    let taps = c.d_conv - 1;
    let mut state = vec![0f32; cd * taps];
    let mut out = Rows {
        q: Vec::with_capacity(rows * kd),
        k: Vec::with_capacity(rows * kd),
        v: Vec::with_capacity(rows * vd),
        decay: Vec::with_capacity(rows * nv),
        beta: Vec::with_capacity(rows * nv),
    };
    let scale = 1.0f32 / (hd as f32).sqrt();
    for t in 0..rows {
        let x = &normed[t % normed.len()];
        let beta_raw = small_projection(&beta_w, x, nv);
        let alpha_raw = small_projection(&alpha_w, x, nv);
        let (_, chart) = fold_chart(x, &signs, c.fold_block);
        let qkv = qkv_t.gemv_f32(&chart);

        // conv + SiLU, the history shifting as the kernel does (channel-major weights)
        let mut y = vec![0f32; cd];
        for ch in 0..cd {
            let mut acc = 0f32;
            for r in 0..taps {
                acc += conv_w[ch * c.d_conv + r] * state[ch * taps + r];
            }
            acc += conv_w[ch * c.d_conv + taps] * qkv[ch];
            y[ch] = silu(acc);
            for r in 0..taps.saturating_sub(1) {
                state[ch * taps + r] = state[ch * taps + r + 1];
            }
            if taps >= 1 {
                state[ch * taps + taps - 1] = qkv[ch];
            }
        }
        // the L2 norms, per key head, in the kernel's order
        let mut qh = y[..kd].to_vec();
        let mut kh = y[kd..2 * kd].to_vec();
        for h in 0..nk {
            for win in [&mut qh, &mut kh] {
                let row = &mut win[h * hd..(h + 1) * hd];
                let mut ss = 0f32;
                for &w in row.iter() {
                    ss += w * w;
                }
                let inv = (ss + c.eps).sqrt().recip();
                for w in row.iter_mut() {
                    *w *= inv;
                }
            }
        }
        for &w in &qh {
            out.q.push(q32(w * scale));
        }
        for &w in &kh {
            out.k.push(q32(w));
        }
        for &w in &y[2 * kd..] {
            out.v.push(q32(w));
        }
        for h in 0..nv {
            let beta = 1.0 / (1.0 + (-beta_raw[h]).exp());
            let g = log_decay(alpha_raw[h], dt_bias[h], a_w[h]);
            out.beta.push(q32(beta));
            out.decay.push(q32(g.exp()));
        }
    }
    println!(
        "GDN rows: layer {layer}, {rows} tokens, q/k {kd}, v {vd}, conv {cd}, heads {nv}/{nk} x {hd}"
    );
    out
}

/// The worst absolute deviation, the worst relative one against the oracle's row scale, the
/// number of differing words and the word count.
fn dev(got: &[i64], want: &[i64], dv: usize) -> (i64, f64, usize, usize) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0i64;
    let mut max_rel = 0f64;
    let mut differing = 0usize;
    for (g, w) in got.chunks(dv).zip(want.chunks(dv)) {
        let scale = w.iter().map(|x| x.abs()).max().unwrap_or(0).max(1) as f64;
        for (&a, &b) in g.iter().zip(w) {
            let d = (a - b).abs();
            if d != 0 {
                differing += 1;
            }
            max_abs = max_abs.max(d);
            max_rel = max_rel.max(d as f64 / scale);
        }
    }
    (max_abs, max_rel, differing, got.len())
}

/// One chunk size's worst row over all heads: readout and state deviation, differing words.
#[derive(Default, Clone, Copy)]
struct Row {
    read: (i64, f64, usize, usize),
    state: (i64, f64, usize, usize),
    scan: i64,
    decay: i64,
}

impl Row {
    fn fold(&mut self, r: &Row) {
        self.read.0 = self.read.0.max(r.read.0);
        self.read.1 = self.read.1.max(r.read.1);
        self.read.2 += r.read.2;
        self.read.3 += r.read.3;
        self.state.0 = self.state.0.max(r.state.0);
        self.state.1 = self.state.1.max(r.state.1);
        self.state.2 += r.state.2;
        self.state.3 += r.state.3;
        self.scan = self.scan.max(r.scan);
        self.decay = self.decay.max(r.decay);
    }
}

/// One value head's recurrence over the rows: the oracle, then each chunked form.
fn one_head(r: &Rows, h: usize, c: &Capture, dk: usize, dv: usize, rows: usize) -> [Row; 3] {
    let (hd, nv, nk) = (c.gdn_hd, c.n_v_heads, c.n_k_heads);
    let kh = h % nk;
    let q: Vec<i64> = (0..rows)
        .flat_map(|t| r.q[t * nk * hd + kh * hd..t * nk * hd + (kh + 1) * hd].to_vec())
        .collect();
    let k: Vec<i64> = (0..rows)
        .flat_map(|t| r.k[t * nk * hd + kh * hd..t * nk * hd + (kh + 1) * hd].to_vec())
        .collect();
    let v: Vec<i64> = (0..rows)
        .flat_map(|t| r.v[t * nv * hd + h * hd..t * nv * hd + (h + 1) * hd].to_vec())
        .collect();
    let decay: Vec<i64> = (0..rows).map(|t| r.decay[t * nv + h]).collect();
    let beta: Vec<i64> = (0..rows).map(|t| r.beta[t * nv + h]).collect();

    let mut s_ora = vec![0i64; dk * dv];
    let mut c_ora = 1i64 << 32;
    let mut o_ora = Vec::with_capacity(rows * dv);
    for t in 0..rows {
        let o = delta_head_step_ref(
            &mut s_ora,
            &mut c_ora,
            &q[t * dk..(t + 1) * dk],
            &k[t * dk..(t + 1) * dk],
            &v[t * dv..(t + 1) * dv],
            decay[t],
            beta[t],
        )
        .expect("the oracle step");
        o_ora.extend_from_slice(&o);
    }
    let s_ora_real: Vec<i64> = s_ora
        .iter()
        .map(|&w| {
            let acc = (i128::from(w) * i128::from(c_ora) + (1 << 31)) >> 32;
            i64::try_from(acc).expect("the real state fits")
        })
        .collect();

    let mul32 = |a: i64, b: i64| -> i64 {
        i64::try_from((i128::from(a) * i128::from(b) + (1 << 31)) >> 32).expect("Q32")
    };
    let mut out = [Row::default(); 3];
    for (slot, chunk) in [2usize, 4, 8].into_iter().enumerate() {
        let mut s = vec![0i64; dk * dv];
        let mut cc = 1i64 << 32;
        let mut got = Vec::with_capacity(rows * dv);
        for lo in (0..rows).step_by(chunk) {
            let hi = (lo + chunk).min(rows);
            let n = hi - lo;
            let o = delta_head_chunk(
                &mut s,
                &mut cc,
                &q[lo * dk..hi * dk],
                &k[lo * dk..hi * dk],
                &v[lo * dv..hi * dv],
                &decay[lo..hi],
                &beta[lo..hi],
                dk,
                dv,
                n,
            )
            .expect("the chunk");
            got.extend_from_slice(&o);
        }
        out[slot].read = dev(&got, &o_ora, dv);
        out[slot].state = dev(&s, &s_ora_real, dv);

        // The exact affine scan: a pair a chunk, composed, applied to the entry.
        let mut exact = ChunkAffine::identity(dk, dv);
        // The decay-only map the PHOTON note names: a = ∏ α, B = the zero-entry exit.
        let mut scalar_b = vec![0i64; dk * dv];
        for lo in (0..rows).step_by(chunk) {
            let hi = (lo + chunk).min(rows);
            let n = hi - lo;
            let (qs, ks, vs) = (
                &q[lo * dk..hi * dk],
                &k[lo * dk..hi * dk],
                &v[lo * dv..hi * dv],
            );
            let (ds, bs) = (&decay[lo..hi], &beta[lo..hi]);
            let (map, _o0) = delta_chunk_pair(qs, ks, vs, ds, bs, dk, dv, n).expect("pair");
            exact = delta_chunk_compose(&map, &exact).expect("compose");
            let g = delta_chunk_decays(ds).expect("decays");
            let a = *g.last().expect("a chunk has a step");
            for (sb, &x) in scalar_b.iter_mut().zip(&map.offset) {
                *sb = mul32(a, *sb).checked_add(x).expect("scalar state");
            }
        }
        let zero = vec![0i64; dk * dv];
        out[slot].scan = dev(
            &delta_chunk_apply(&exact, &zero).expect("apply"),
            &s_ora_real,
            dv,
        )
        .0;
        out[slot].decay = dev(&scalar_b, &s_ora_real, dv).0;
    }
    out
}

#[test]
#[ignore = "needs the Bonsai artifact and the capture staged; run on the box"]
fn the_chunked_form_against_the_per_token_rule_on_real_bonsai_rows() {
    let Some(c) = Capture::load() else {
        panic!("ITEM720_CAPTURE not staged");
    };
    let Some(gguf) = bonsai() else {
        panic!("PQ2_BONSAI not staged");
    };
    let rows = c.ids.len();
    let (dk, dv) = (c.gdn_hd, c.gdn_hd);
    let layer = c
        .layers
        .iter()
        .find(|l| l.gdn)
        .map(|l| l.index)
        .expect("a GDN layer is recorded");
    let r = tail_rows(&gguf, &c, layer, rows);

    let mut rows_out = [Row::default(); 3];
    for h in 0..c.n_v_heads {
        for (slot, row) in one_head(&r, h, &c, dk, dv, rows).iter().enumerate() {
            rows_out[slot].fold(row);
        }
    }
    for (slot, chunk) in [2usize, 4, 8].into_iter().enumerate() {
        let x = rows_out[slot];
        println!(
            "EXACTNESS chunk {chunk}: readout max {} LSB (rel {:.3e}), {} of {} words differ; \
             state max {} LSB (rel {:.3e}), {} of {} words differ; \
             exact scan state {} LSB; decay-only scan state {} LSB",
            x.read.0,
            x.read.1,
            x.read.2,
            x.read.3,
            x.state.0,
            x.state.1,
            x.state.2,
            x.state.3,
            x.scan,
            x.decay
        );
    }
    assert!(
        rows_out.iter().any(|x| x.read.0 > 0 || x.state.0 > 0),
        "the chunked form was bit-identical on every word: report it, do not assume it"
    );
}

// ── the DEVICE form against the host chunk form on the same rows ──────────────────────────────

/// The head's rows as the recurrence takes them: q (normalised, scaled), k (normalised), v, the
/// two gates - the same slices [`one_head`] walks.
fn head_rows(
    r: &Rows,
    h: usize,
    c: &Capture,
    rows: usize,
) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let (hd, nv, nk) = (c.gdn_hd, c.n_v_heads, c.n_k_heads);
    let kh = h % nk;
    let q: Vec<i64> = (0..rows)
        .flat_map(|t| r.q[t * nk * hd + kh * hd..t * nk * hd + (kh + 1) * hd].to_vec())
        .collect();
    let k: Vec<i64> = (0..rows)
        .flat_map(|t| r.k[t * nk * hd + kh * hd..t * nk * hd + (kh + 1) * hd].to_vec())
        .collect();
    let v: Vec<i64> = (0..rows)
        .flat_map(|t| r.v[t * nv * hd + h * hd..t * nv * hd + (h + 1) * hd].to_vec())
        .collect();
    let decay: Vec<i64> = (0..rows).map(|t| r.decay[t * nv + h]).collect();
    let beta: Vec<i64> = (0..rows).map(|t| r.beta[t * nv + h]).collect();
    (q, k, v, decay, beta)
}

/// The DEVICE chunk form against the HOST chunk form on the capture's real Bonsai rows, word for
/// word (Orca item 748): the same chunk sequence on both, over every head, at chunk 8 and 32.
///
/// The comparison is the host CHUNK form (the device's reference), not the per-token rule.
#[test]
#[ignore = "needs the Bonsai artifact, the capture and a Vulkan device"]
fn the_device_chunk_is_the_host_chunk_on_capture_rows() {
    let Some(c) = Capture::load() else {
        panic!("ITEM720_CAPTURE not staged")
    };
    let Some(gguf) = bonsai() else {
        panic!("PQ2_BONSAI not staged")
    };
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no Vulkan device ({e})");
            return;
        }
    };
    let rows = c.ids.len();
    let (dk, dv) = (c.gdn_hd, c.gdn_hd);
    let layer = c
        .layers
        .iter()
        .find(|l| l.gdn)
        .map(|l| l.index)
        .expect("a GDN layer is recorded");
    let r = tail_rows(&gguf, &c, layer, rows);
    let one = 1i64 << 32;
    let host_i64 = |v: &[i64]| -> (Buffer, *mut u8) {
        let (b, p) = gpu.host_read_buffer(std::mem::size_of_val(v));
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p.cast::<i64>(), v.len()) };
        (b, p)
    };
    let read_i64 = |p: *mut u8, n: usize| -> Vec<i64> {
        unsafe { std::slice::from_raw_parts(p.cast::<i64>(), n) }.to_vec()
    };
    for chunk in [8usize, 32] {
        let spv = delta_chunk_bytes(dk as u32, dv as u32, chunk as u32);
        let pipe = gpu.pipeline(&spv, 12);
        let mut read_diff = 0usize;
        let mut read_total = 0usize;
        let mut state_diff = 0usize;
        let mut state_total = 0usize;
        for h in 0..c.n_v_heads {
            let (q, k, v, decay, beta) = head_rows(&r, h, &c, rows);
            // the host: the chunk sequence, the state carried
            let mut s_h = vec![0i64; dk * dv];
            let mut cc = one;
            let mut out_h = Vec::new();
            let mut lo = 0;
            while lo < rows {
                let n = (rows - lo).min(chunk);
                let o = delta_head_chunk(
                    &mut s_h,
                    &mut cc,
                    &q[lo * dk..(lo + n) * dk],
                    &k[lo * dk..(lo + n) * dk],
                    &v[lo * dv..(lo + n) * dv],
                    &decay[lo..lo + n],
                    &beta[lo..lo + n],
                    dk,
                    dv,
                    n,
                )
                .expect("the host chunk");
                out_h.extend_from_slice(&o);
                lo += n;
            }
            // the device: the same sequence, the state carried in the bound words
            let (s_b, s_p) = host_i64(&vec![0i64; dk * dv]);
            let (c_b, _c_p) = host_i64(&vec![one]);
            let (o_b, o_p) = host_i64(&vec![0i64; chunk * dv]);
            let (u_b, _u_p) = host_i64(&vec![0i64; chunk * dv]);
            let s0_b = gpu.upload(&vec![0i64; dk * dv]);
            let q_b = gpu.upload(&q);
            let k_b = gpu.upload(&k);
            let v_b = gpu.upload(&v);
            let dec_b = gpu.upload(&decay);
            let bet_b = gpu.upload(&beta);
            let (st_b, st_p) = gpu.host_read_buffer(4);
            unsafe { std::ptr::write(st_p.cast::<u32>(), 0) };
            let mut out_d = Vec::new();
            let mut lo = 0;
            while lo < rows {
                let n = (rows - lo).min(chunk);
                let nr_b = gpu.upload(&[n as u32]);
                let set = gpu.bind(
                    &pipe,
                    &[
                        &s_b, &c_b, &q_b, &k_b, &v_b, &dec_b, &bet_b, &o_b, &u_b, &nr_b, &st_b,
                        &s0_b,
                    ],
                );
                gpu.run(&[Dispatch {
                    pipe,
                    dset: set,
                    groups: (1, 1),
                }]);
                out_d.extend_from_slice(&read_i64(o_p, n * dv));
                lo += n;
            }
            assert_eq!(
                unsafe { *st_p.cast::<u32>() },
                0,
                "the device kernel left STATE_BOUND"
            );
            let ds = read_i64(s_p, dk * dv);
            read_diff += out_h.iter().zip(&out_d).filter(|(a, b)| a != b).count();
            read_total += out_h.len();
            state_diff += s_h.iter().zip(&ds).filter(|(a, b)| a != b).count();
            state_total += s_h.len();
        }
        println!(
            "CAPTURE chunk {chunk}: the device form against the host chunk form: readout {read_diff} of {read_total} words differ, exit state {state_diff} of {state_total}"
        );
        assert_eq!(
            read_diff, 0,
            "the device readouts differ from the host chunk's"
        );
        assert_eq!(
            state_diff, 0,
            "the device exit states differ from the host chunk's"
        );
    }
}

// ── the rows: the tail's time per token at the Bonsai shape ───────────────────────────────────

/// **The GDN tail's time per token on the capture's real rows** (Orca item 748): one chunk of
/// `chunk` tokens through the per-token rule, the host chunk form and the device chunk form,
/// like for like on the same words. The capture is `base` tokens long, so a `chunk`-token stream
/// is its rows cycled (`t` reads row `t % base`): every word is the capture's own, and each dial
/// runs one full chunk rather than a short tail.
///
/// The device form is timed with the DEVICE's timestamps ([`Gpu::time`], the Vulkan timestamp
/// queries around the recorded dispatch), not the wall; the host forms with `Instant`, so a host
/// figure is that host's and not the laptop's.
#[test]
#[ignore = "needs the Bonsai artifact, the capture and a Vulkan device"]
fn the_chunk_rows_on_capture_rows() {
    let Some(c) = Capture::load() else {
        panic!("ITEM720_CAPTURE not staged")
    };
    let Some(gguf) = bonsai() else {
        panic!("PQ2_BONSAI not staged")
    };
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no Vulkan device ({e})");
            return;
        }
    };
    let host_i64 = |v: &[i64]| -> (Buffer, *mut u8) {
        let (b, p) = gpu.host_read_buffer(std::mem::size_of_val(v));
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p.cast::<i64>(), v.len()) };
        (b, p)
    };
    let base = c.ids.len();
    let (dk, dv, heads) = (c.gdn_hd, c.gdn_hd, c.n_v_heads);
    let (nk, hd) = (c.n_k_heads, c.gdn_hd);
    let layer = c
        .layers
        .iter()
        .find(|l| l.gdn)
        .map(|l| l.index)
        .expect("a GDN layer is recorded");
    let r = tail_rows(&gguf, &c, layer, base);
    println!(
        "the capture is {base} tokens; the stream of a dial is its rows cycled to the dial's chunk"
    );
    let one = 1i64 << 32;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let spread = |v: &[f64]| {
        v.iter().fold(f64::MIN, |a, &x| a.max(x)) - v.iter().fold(f64::MAX, |a, &x| a.min(x))
    };
    for chunk in [32usize, 64, 128] {
        // the capture's rows cycled to `chunk` tokens: real words, one full chunk a dial
        let mut tiled = Rows {
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            decay: Vec::new(),
            beta: Vec::new(),
        };
        for t in 0..chunk {
            let s = t % base;
            tiled
                .q
                .extend_from_slice(&r.q[s * nk * hd..(s + 1) * nk * hd]);
            tiled
                .k
                .extend_from_slice(&r.k[s * nk * hd..(s + 1) * nk * hd]);
            tiled
                .v
                .extend_from_slice(&r.v[s * heads * hd..(s + 1) * heads * hd]);
            tiled
                .decay
                .extend_from_slice(&r.decay[s * heads..(s + 1) * heads]);
            tiled
                .beta
                .extend_from_slice(&r.beta[s * heads..(s + 1) * heads]);
        }
        let per: Vec<_> = (0..heads)
            .map(|h| head_rows(&tiled, h, &c, chunk))
            .collect();

        // the per-token rule, every head, the state and c carried
        let mut ta = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for (q, k, v, dec, bet) in &per {
                let mut s = vec![0i64; dk * dv];
                let mut cc = one;
                for t in 0..chunk {
                    delta_head_step_ref(
                        &mut s,
                        &mut cc,
                        &q[t * dk..(t + 1) * dk],
                        &k[t * dk..(t + 1) * dk],
                        &v[t * dv..(t + 1) * dv],
                        dec[t],
                        bet[t],
                    )
                    .expect("the rule");
                }
            }
            ta.push(t0.elapsed().as_secs_f64());
        }

        // the host chunk form, every head
        let mut tb = Vec::new();
        if chunk <= CHUNK_MAX {
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                for (q, k, v, dec, bet) in &per {
                    let mut s = vec![0i64; dk * dv];
                    let mut cc = one;
                    delta_head_chunk(&mut s, &mut cc, q, k, v, dec, bet, dk, dv, chunk)
                        .expect("the host chunk");
                }
                tb.push(t0.elapsed().as_secs_f64());
            }
        }
        let host_refusal = if chunk <= CHUNK_MAX {
            String::new()
        } else {
            let (q, k, v, dec, bet) = &per[0];
            let mut s = vec![0i64; dk * dv];
            let mut cc = one;
            let e = delta_head_chunk(&mut s, &mut cc, q, k, v, dec, bet, dk, dv, chunk)
                .expect_err("the host chunk refuses past CHUNK_MAX");
            format!("REFUSED by the host: {e:?} (CHUNK_MAX = {CHUNK_MAX})")
        };

        // the device chunk form: one dispatch of `heads` workgroups, the device's timestamps
        let (s_b, _s_p) = host_i64(&vec![0i64; heads * dk * dv]);
        let (c_b, _c_p) = host_i64(&vec![one; heads]);
        let (o_b, _o_p) = host_i64(&vec![0i64; heads * chunk * dv]);
        let mut qf = Vec::new();
        let mut kf = Vec::new();
        let mut vf = Vec::new();
        let mut decf = Vec::new();
        let mut betf = Vec::new();
        for (q, k, v, dec, bet) in &per {
            qf.extend_from_slice(q);
            kf.extend_from_slice(k);
            vf.extend_from_slice(v);
            decf.extend_from_slice(dec);
            betf.extend_from_slice(bet);
        }
        let q_b = gpu.upload(&qf);
        let k_b = gpu.upload(&kf);
        let v_b = gpu.upload(&vf);
        let dec_b = gpu.upload(&decf);
        let bet_b = gpu.upload(&betf);
        let u_b = gpu.upload(&vec![0i64; heads * chunk * dv]);
        let s0_b = gpu.upload(&vec![0i64; heads * dk * dv]);
        let nr_b = gpu.upload(&[chunk as u32]);
        let (st_b, st_p) = gpu.host_read_buffer(4);
        unsafe { std::ptr::write(st_p.cast::<u32>(), 0) };
        let spv = delta_chunk_bytes(dk as u32, dv as u32, chunk as u32);
        let pipe = gpu.pipeline(&spv, 12);
        let set = gpu.bind(
            &pipe,
            &[
                &s_b, &c_b, &q_b, &k_b, &v_b, &dec_b, &bet_b, &o_b, &u_b, &nr_b, &st_b, &s0_b,
            ],
        );
        let d = Dispatch {
            pipe,
            dset: set,
            groups: (1, heads as u32),
        };
        // an idle device runs its first dispatch at idle clocks
        for _ in 0..3 {
            gpu.run(&[d]);
        }
        let mut td = Vec::new();
        for _ in 0..3 {
            td.push(1e-6 * gpu.time(&[d]));
        }
        assert_eq!(
            unsafe { *st_p.cast::<u32>() },
            0,
            "the device kernel left STATE_BOUND"
        );
        let us = |x: f64| 1e6 * x / chunk as f64;
        println!(
            "ROWS chunk {chunk} rows {chunk} dk {dk} dv {dv} heads {heads}: per-token rule {:.1} us/token (spread {:.1}%); host chunk {}; device chunk {:.1} us/token (spread {:.1}%) [{:.3} ms a chunk]",
            us(mean(&ta)),
            100.0 * spread(&ta) / mean(&ta),
            if tb.is_empty() {
                host_refusal
            } else {
                format!(
                    "{:.1} us/token (spread {:.1}%), {:.2}x the rule",
                    us(mean(&tb)),
                    100.0 * spread(&tb) / mean(&tb),
                    mean(&ta) / mean(&tb)
                )
            },
            us(mean(&td)),
            100.0 * spread(&td) / mean(&td),
            1e3 * mean(&td)
        );
        println!(
            "  device chunk against the per-token rule: {:.2}x; against the host chunk: {}",
            mean(&ta) / mean(&td),
            if tb.is_empty() {
                String::from("no host chunk to compare")
            } else {
                format!("{:.2}x", mean(&tb) / mean(&td))
            }
        );
    }
}
