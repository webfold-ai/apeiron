//! THE ORACLE for the device attention read in the chain's arithmetic (Orca item 720):
//! `attn_read_exact_module` over the chain's f32 K/V carrier against the chain's own host read
//! (`host_attention` of omniguous PR 113 at `0c16b3b7`, verbatim in `support/bonsai_capture.rs`):
//! scores in f64, a global max, `exp` in f64, the global sum in f64 in key order, the weights cast
//! to f32 and the output accumulated in f32 in key order with the multiply and the add apart — on
//! the real Bonsai rows of the capture (the attention layer's post-`RoPE` query, key and value
//! rows), at the capture's own length and at 128 and 2,062 positions (the captured key/value rows
//! cycled: the values are real, the count is the context's).
//!
//! The oracle is stated, not assumed, in two counts. The cells that differ are counted and
//! localized — the f64 exponentials (`exp(s − mx)`: the host's libm against the device's), the f32
//! weights, the f32 output. And the residual is ATTRIBUTED: fed the device's exp values, the
//! host's own arithmetic (the key-order f64 sum, the f64 → f32 cast, the key-order f32
//! accumulation with the multiply and the add apart) must reproduce the device's weights and
//! output bit for bit — the `fed` count, asserted 0 — so what separates the read from the host's
//! libm read is the exp library and nothing else. That attribution holds under `NoContraction` =
//! SPIR-V Decoration 42 (the kernel's six sites); the first form shipped Decoration 18
//! (`Invariant`) under that name, the driver contracted every product feeding a sum, and the
//! `fed` count is non-zero under 18 — `the_control_at_decoration_18_is_not_the_host_arithmetic`,
//! the same rows through the same builder with 18 on the six sites, asserts it. The int8 K
//! carrier's read (items 646 / 673's chart: per-32-block int8 codes and scales) is computed
//! beside it on the same rows and its deviation from the host read printed: refused by name, with
//! the number.
//!
//! And the ROW: the device read's time at 2,062 and 256 positions against the host read's
//! (sequential here; the chain's is rayon over heads).
//!
//! The pin is read off the words: `the_read_pins_contraction_with_decoration_42` (no device)
//! counts `NoContraction` (42) and `Invariant` (18) `OpDecorate`s in the module — the first
//! commit wrote 18 under the name, and the driver contracted the f32 output chain under it (the
//! 18 reading: 2,500 / 2,031 / 738 output words at 1–100 ulp; the 42 reading below) — and the
//! device test prints the same counts for the module it dispatches.
//!
//! The device tests are `#[ignore]`d and routed through `tools/gpu-correctness-gate.sh`.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the chain's read is mirrored with short names, as the other gpu_* tests do"
)]

#[path = "support/bonsai_capture.rs"]
mod cap;

use cap::{host_attention, Capture, STAGE_K, STAGE_Q, STAGE_V};
use nous::gpu::nn::{
    attn_read_exact_bytes, attn_read_exact_module, attn_read_exact_module_decorated,
    attn_read_exact_scratch,
};
use nous::gpu::runtime::Gpu;

fn ulp_f64(x: f64) -> f64 {
    if x == 0.0 {
        return f64::from_bits(1);
    }
    f64::from_bits(x.abs().to_bits() + 1) - x.abs()
}

/// The int8 K carrier's read of one query row (items 646 / 673's chart: per-32-block absmax/127
/// scale and round-half-away codes — `quantize_vec`'s law — and the exact int8 dot per block
/// scaled back): the best case of a quantized carrier against the f64 read over f32 keys.
fn int8_carrier_read(
    kv_k: &[f32],
    kv_v: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
) -> Vec<f32> {
    let scale = 1.0 / (hd as f64).sqrt();
    let group = nh / nkv;
    let n = pos + 1;
    let mut out = vec![0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0f64; n];
        for (pp, sc) in scores.iter_mut().enumerate() {
            let kp = &kv_k[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let mut s = 0f64;
            for blk in 0..hd / 32 {
                let b = &kp[blk * 32..blk * 32 + 32];
                let mx = b.iter().fold(0f32, |a, &v| a.max(v.abs()));
                let sx = (mx / 127.0) as f64;
                let mut dot = 0i64;
                for j in 0..32 {
                    let qq = if sx > 0.0 {
                        ((b[j] as f64 / sx).round() as i64).clamp(-128, 127)
                    } else {
                        0
                    };
                    dot += qq * qh[blk * 32 + j] as i64;
                }
                s += sx * dot as f64;
            }
            *sc = s * scale;
        }
        let mx = scores.iter().cloned().fold(cap::NEG_BIG, f64::max);
        let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        let oh = &mut out[h * hd..(h + 1) * hd];
        for (pp, &ee) in ex.iter().enumerate() {
            let vp = &kv_v[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let a = (ee / z) as f32;
            for i in 0..hd {
                oh[i] += a * vp[i];
            }
        }
    }
    out
}

fn host_parts(
    kv_k: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
) -> (Vec<f64>, Vec<f32>) {
    let scale = 1.0 / (hd as f64).sqrt();
    let group = nh / nkv;
    let n = pos + 1;
    let mut ex = vec![0f64; n * nh];
    let mut wa = vec![0f32; n * nh];
    for h in 0..nh {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0f64; n];
        let mut mx = cap::NEG_BIG;
        for (pp, sc) in scores.iter_mut().enumerate() {
            let kp = &kv_k[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let s = (0..hd)
                .map(|i| f64::from(qh[i]) * f64::from(kp[i]))
                .sum::<f64>()
                * scale;
            *sc = s;
            mx = mx.max(s);
        }
        let e: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for (pp, &ee) in e.iter().enumerate() {
            ex[pp * nh + h] = ee;
            wa[pp * nh + h] = (ee / z) as f32;
        }
    }
    (ex, wa)
}

/// The host's arithmetic fed the DEVICE's exp values (read back as bits): the key-order f64 sum,
/// `z = Σ_pp e_pp` from +0.0; the weights `f32(e_pp / z)`; the output `Σ_pp a_pp · V_pp,i` in f32
/// in key order, each multiply and each add rounded on its own (rustc contracts nothing: it sets
/// none of LLVM's fast-math flags). The kernel's phases B3, B4 and C are this arithmetic with
/// `NoContraction` on every product and sum, so with the exps held fixed the two are one
/// function: the identity the `fed` count asserts.
fn fed_parts(
    ex_dev: &[u64],
    kv_v: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = ex_dev.len() / nh;
    let group = nh / nkv;
    let mut wa = vec![0f32; n * nh];
    let mut out = vec![0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let mut z = 0f64;
        for pp in 0..n {
            z += f64::from_bits(ex_dev[pp * nh + h]);
        }
        for pp in 0..n {
            wa[pp * nh + h] = (f64::from_bits(ex_dev[pp * nh + h]) / z) as f32;
        }
        let oh = &mut out[h * hd..(h + 1) * hd];
        for pp in 0..n {
            let a = wa[pp * nh + h];
            let vp = &kv_v[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            for i in 0..hd {
                oh[i] += a * vp[i];
            }
        }
    }
    (wa, out)
}

/// One read: the device against the host at `n` positions, the differences localized and the
/// residual attributed; returns the `fed` counts (weights, output words) for the caller to assert
/// after that length's counts have printed.
unsafe fn one(
    gpu: &Gpu,
    label: &str,
    kv_k: &[f32],
    kv_v: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    time_it: bool,
) -> (usize, usize) {
    let n = kv_k.len() / (nkv * hd);
    let want = host_attention(kv_k, kv_v, q, nh, nkv, hd, n - 1);
    let (hex, hwa) = host_parts(kv_k, q, nh, nkv, hd, n - 1);
    let qb = gpu.upload(q);
    let kb = gpu.upload(kv_k);
    let vb = gpu.upload(kv_v);
    let (ob, op) = gpu.host_read_buffer(nh * hd * 4);
    let (sb, sp) = gpu.host_read_buffer(n * nh * 8);
    let (wb, wp) = gpu.host_read_buffer(n * nh * 4);
    let (pb, pp) = gpu.host_buffer(4);
    std::ptr::write(pp.cast::<u32>(), n as u32);
    let pipe = gpu.pipeline(
        &attn_read_exact_bytes(hd as u32, nh as u32, nkv as u32, 256),
        7,
    );
    let dset = gpu.bind(&pipe, &[&qb, &kb, &vb, &ob, &sb, &wb, &pb]);
    // a static pipeline: `run`
    let list = [nous::gpu::runtime::Dispatch {
        pipe,
        dset,
        groups: (nh as u32, 1),
    }];
    gpu.run(&list);
    let got = std::slice::from_raw_parts(op.cast::<u32>(), nh * hd).to_vec();
    let ex_dev = std::slice::from_raw_parts(sp.cast::<u64>(), n * nh);
    let wa_dev = std::slice::from_raw_parts(wp.cast::<u32>(), n * nh);
    let ex_ulp = ex_dev
        .iter()
        .zip(&hex)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    let wa_diff = wa_dev
        .iter()
        .zip(&hwa)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    let out_diff = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    let max_out = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (f32::from_bits(*a) - *b).abs())
        .fold(0f32, f32::max);
    let max_ref = want.iter().fold(0f32, |a, &x| a.max(x.abs()));
    let ulp_ref = f32::from_bits(max_ref.to_bits() + 1) - max_ref;
    // the attribution: the host's arithmetic over the device's exp values against the device's
    // weights and output, bit for bit (0 of every word under Decoration 42; non-zero under 18)
    let (wa_fed, out_fed) = fed_parts(
        std::slice::from_raw_parts(sp.cast::<u64>(), n * nh),
        kv_v,
        nh,
        nkv,
        hd,
    );
    let wa_fed_diff = wa_dev
        .iter()
        .zip(&wa_fed)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    let out_fed_diff = got
        .iter()
        .zip(&out_fed)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    println!(
        "  FED the device's exp values, the host's arithmetic against the device's: f32 weights differing {wa_fed_diff} of {}, output words differing {out_fed_diff} of {} (the sum, the cast and the f32 accumulation: the host's bit for bit under NoContraction = Decoration 42)",
        n * nh, nh * hd
    );
    println!(
        "{label}: n={n} positions, {nh} heads: f64 exp values differing {ex_ulp} of {}, f32 weights differing {wa_diff} of {}, output words differing {out_diff} of {} (max |dev - host| {max_out:e} = {:.2} ulp of max |out| {max_ref:e})"
    , n * nh, n * nh, nh * hd, if ulp_ref > 0.0 { max_out / ulp_ref } else { 0.0 });
    if ex_ulp > 0 {
        // the first differing values, both sides, for the record
        for pp in 0..n.min(4) {
            println!(
                "  head 0 position {pp}: device exp {:e}, host exp {:e}; device weight {:e}, host weight {:e}",
                f64::from_bits(ex_dev[pp * nh]),
                hex[pp * nh],
                f32::from_bits(wa_dev[pp * nh]),
                hwa[pp * nh]
            );
        }
        println!(
            "  head 0: device out {:?} host out {:?}",
            &got[..4]
                .iter()
                .map(|&b| f32::from_bits(b))
                .collect::<Vec<_>>(),
            &want[..4]
        );
        // the mechanism: the two exp libraries' distance in f64 ulp on the differing values
        let mut worst_ulp = 0f64;
        for (a, b) in ex_dev.iter().zip(&hex) {
            if *a != b.to_bits() {
                let d = (f64::from_bits(*a) - b).abs();
                worst_ulp = worst_ulp.max(d / ulp_f64(*b));
            }
        }
        println!("  the differing exp values are at most {worst_ulp:.1} f64 ulp apart (the host libm's exp against the device's)");
    }
    // BOUNDED, not bit-identical: the device exp's class. The driver's f64 exp is a binary32-class
    // exp (its relative error against libm's, delta, measured over the capture's values and
    // asserted <= 2^-20); a weight is then off by at most delta + half an f32 ulp, and the f32
    // accumulation over weights that differ drifts by at most half an f32 ulp of its partial
    // sums a step (the host's order on both sides, each rounding its own: the `fed` count above
    // is 0, so this term is the weights' difference carried, not a different arithmetic): the
    // stated bound per element is (2·delta + 2^-23 + 2·n·2^-24)·Σ_pp |a_pp·v_pp,i|, asserted on
    // every cell.
    let delta = ex_dev
        .iter()
        .zip(&hex)
        .filter(|(_, b)| **b > 0.0)
        .map(|(a, b)| ((f64::from_bits(*a) - b).abs() / b).max(0.0))
        .fold(0f64, f64::max);
    assert!(
        delta <= 2f64.powi(-20),
        "{label}: the device exp's relative error {delta:e} is beyond the binary32 class"
    );
    let mut worst_ratio = 0f64;
    let mut worst_at = (0usize, 0usize);
    for h in 0..nh {
        let kvh = h / (nh / nkv);
        for i in 0..hd {
            let mut abs_sum = 0f64;
            for pp in 0..n {
                let a = f64::from(hwa[pp * nh + h]);
                let v = f64::from(kv_v[(pp * nkv + kvh) * hd + i]);
                abs_sum += a.abs() * v.abs();
            }
            let d =
                (f64::from(f32::from_bits(got[h * hd + i])) - f64::from(want[h * hd + i])).abs();
            let bound = (2.0 * delta + 2f64.powi(-23) + 2.0 * n as f64 * 2f64.powi(-24)) * abs_sum;
            if d / bound.max(1e-300) > worst_ratio {
                worst_ratio = d / bound.max(1e-300);
                worst_at = (h, i);
            }
        }
    }
    assert!(
        worst_ratio <= 1.0,
        "{label} n={n}: the device read exceeds (2·delta + 2^-23 + 2n·2^-24) of its absolute sum ({worst_ratio:.3})"
    );
    println!(
        "  the device exp's relative error against libm's over the capture's values: max {delta:e} (binary32 class); the worst output cell {worst_at:?} is {:.3} of the bound (2·delta + 2^-23 + 2n·2^-24)·Σ|a·v|",
        worst_ratio
    );
    println!(
        "  VERDICT {label} n={n}: BOUNDED, not bit-identical (the driver's f64 exp against libm's): {out_diff} of {} output words differ, max |dev - host| {max_out:e} = {:.0} ulp of max |out| {max_ref:e}; the residual is the exp alone (fed the device's exps, 0 of {} weights and 0 of {} output words differ); refused by name, the remedy a pinned software exp on both sides",
        nh * hd,
        max_out / ulp_ref,
        n * nh,
        nh * hd
    );
    if time_it {
        // the chain's layout: the scratch and the output in VRAM
        let sb2 = gpu.device_buffer(n * nh * 8);
        let wb2 = gpu.device_buffer(n * nh * 4);
        let ob2 = gpu.device_buffer(nh * hd * 4);
        let dset2 = gpu.bind(&pipe, &[&qb, &kb, &vb, &ob2, &sb2, &wb2, &pb]);
        let list = [nous::gpu::runtime::Dispatch {
            pipe,
            dset: dset2,
            groups: (nh as u32, 1),
        }];
        // the clocks (the GDN test's note): three seconds of the read first
        {
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_secs_f64() < 3.0 {
                gpu.run(&list);
            }
        }
        let mut runs = Vec::new();
        for _ in 0..3 {
            let mut r = Vec::new();
            for _ in 0..2 {
                let t0 = std::time::Instant::now();
                for _ in 0..7 {
                    gpu.run(&list);
                }
                r.push(t0.elapsed().as_secs_f64() / 7.0);
            }
            runs.push(r.into_iter().sum::<f64>() / 2.0);
        }
        let m = runs.iter().sum::<f64>() / runs.len() as f64;
        let s =
            runs.iter().fold(0f64, |a, &x| a.max(x)) - runs.iter().fold(f64::MAX, |a, &x| a.min(x));
        let t0 = std::time::Instant::now();
        let _ = host_attention(kv_k, kv_v, q, nh, nkv, hd, n - 1);
        let host_secs = t0.elapsed().as_secs_f64();
        println!(
            "ROW attn read n={n}: device {:.1} us (one dispatch, {} workgroups of 256; spread {:.1}%), host read (sequential over heads) {:.1} us",
            m * 1e6,
            nh,
            100.0 * s / m,
            host_secs * 1e6
        );
    }
    // the int8 K carrier's read beside it: refused by name, with the number
    let int8 = int8_carrier_read(kv_k, kv_v, q, nh, nkv, hd, n - 1);
    let max_i8 = int8
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let words_i8 = int8
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "  REFUSED by name: the int8 K carrier's read (items 646/673's per-32-block chart, the exact int8 dot scaled) is not the host's f64 read over f32 keys: {words_i8} of {} output words differ, max |int8 - host| {max_i8:e} = {:.3} relative to max |out|",
        nh * hd,
        max_i8 / max_ref
    );
    (wa_fed_diff, out_fed_diff)
}

/// `OpDecorate` (71): the word the decoration scan reads.
const OP_DECORATE: u32 = 71;
/// `NoContraction` (42) and `Invariant` (18): the first commit of this module wrote 18 under the
/// name `NoContraction`, and under 18 the NVIDIA driver contracted every product feeding a sum
/// on both cards (the item 723 lane's probe), so the pin is read off the words, not the name.
const DEC_NO_CONTRACTION: u32 = 42;
const DEC_INVARIANT: u32 = 18;

/// The counts of `NoContraction` (42) and `Invariant` (18) `OpDecorate`s in a module's words.
fn decoration_counts(words: &[u32]) -> (usize, usize) {
    let (mut pinned, mut invariant) = (0usize, 0usize);
    let mut i = 5; // the header: magic, version, generator, bound, schema
    while i < words.len() {
        let op = words[i] & 0xffff;
        let wc = (words[i] >> 16) as usize;
        if op == OP_DECORATE && wc == 3 {
            match words[i + 2] {
                DEC_NO_CONTRACTION => pinned += 1,
                DEC_INVARIANT => invariant += 1,
                _ => {}
            }
        }
        i += wc.max(1);
    }
    (pinned, invariant)
}

/// The read pins its roundings with `Decoration` 42 at every site and carries 18 nowhere: the
/// six pinned instructions (the f64 dot's product and sum, the scale product, the exp sum's add,
/// the f32 output's product and add) on the Bonsai geometry and on the capture's. No device: the
/// module is assembled on the host; it runs wherever the test binary is built (CI's
/// `cargo test --workspace` stops at the nous lib suite's base failures before the
/// integration tests, so the hosts and `tools/gpu-correctness-gate.sh` run it today).
#[test]
fn the_read_pins_contraction_with_decoration_42() {
    for (hd, nh, nkv, wg) in [
        (128u32, 48u32, 16u32, 256u32),
        (256, 24, 4, 256),
        (64, 8, 2, 128),
    ] {
        let words = attn_read_exact_module(hd, nh, nkv, wg);
        let (pinned, invariant) = decoration_counts(&words);
        println!(
            "THE PIN: attn_read_exact hd={hd} nh={nh} nkv={nkv} wg={wg}: {pinned} NoContraction (42) sites, {invariant} Invariant (18)"
        );
        assert!(
            pinned >= 6,
            "hd={hd} nh={nh}: {pinned} NoContraction sites under the six pinned instructions"
        );
        assert_eq!(
            invariant, 0,
            "hd={hd} nh={nh}: {invariant} Invariant (18) decorations: 18 is not NoContraction"
        );
    }
}

#[test]
#[ignore = "needs a Vulkan device with Float64 and the item 720 capture; run through tools/gpu-correctness-gate.sh"]
fn the_device_attention_read_is_the_host_read() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let module = attn_read_exact_module(128, 48, 16, 256);
    assert_eq!(module[0], nous::gpu::simt::SPV_MAGIC);
    let (pinned, invariant) = decoration_counts(&module);
    println!(
        "THE PIN: the dispatched module attn_read_exact hd=128 nh=48 nkv=16: {pinned} NoContraction (42) sites, {invariant} Invariant (18)"
    );
    assert_eq!(
        invariant, 0,
        "18 is Invariant, not NoContraction: the driver contracts under it"
    );
    assert_eq!(attn_read_exact_scratch(8, 48), (8 * 48 * 8, 8 * 48 * 4));
    let Some(c) = Capture::load() else {
        println!("SKIP: ITEM720_CAPTURE not staged");
        return;
    };
    let l = c
        .layers
        .iter()
        .find(|l| !l.gdn)
        .expect("a recorded attention layer");
    let q = l.stages[STAGE_Q].as_ref().expect("the tapped query rows");
    let k = l.stages[STAGE_K].as_ref().expect("the tapped key rows");
    let v = l.stages[STAGE_V].as_ref().expect("the tapped value rows");
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    assert_eq!(q.width, nh * hd, "the query row is nh·hd");
    assert_eq!(k.width, nkv * hd, "the key row is nkv·hd");
    assert_eq!(v.width, nkv * hd);
    let cols = q.rows.len() / q.width;
    assert_eq!(k.rows.len() / k.width, cols);
    // the captured key/value rows cycled to `n` positions; the query is the last captured column's
    let cache = |n: usize, s: &cap::StageRows| -> Vec<f32> {
        let mut out = Vec::with_capacity(n * s.width);
        for p in 0..n {
            out.extend_from_slice(s.row(p % cols));
        }
        out
    };
    for n in [cols, 128usize, 2062] {
        let (kv_k, kv_v) = (cache(n, k), cache(n, v));
        let qrow = q.row(cols - 1).to_vec();
        let fed = unsafe {
            one(
                &gpu,
                "attention read",
                &kv_k,
                &kv_v,
                &qrow,
                nh,
                nkv,
                hd,
                n >= 128,
            )
        };
        let (wa_fed_diff, out_fed_diff) = fed;
        assert_eq!(
            wa_fed_diff, 0,
            "n={n}: {wa_fed_diff} f32 weights are not the host's arithmetic over the device's own exps"
        );
        assert_eq!(
            out_fed_diff, 0,
            "n={n}: {out_fed_diff} output words are not the host's key-order f32 accumulation over the device's own exps: a product feeding a sum is not rounded apart on the device (NoContraction), or the host contracts"
        );
    }
}

/// THE CONTROL for the `fed` count, kept runnable: the same rows and the same law through the same
/// builder with the six sites decorated 18 (`Invariant`, the first form's value) — a module word for
/// word the head's except those six operands, which
/// `attn_read_exact_module_carries_no_contraction_as_42` pins. Under 18 the driver contracts the
/// output chain's products into its sums, so fed the device's own exp values the host's arithmetic
/// does not reproduce the device's output: the `fed` output count is asserted NON-ZERO, while the
/// weights (a sum of exps and a cast: no product) still are the host's, asserted 0. Without this
/// test the zero at the head is an unfalsifiable reading; with it, the mutation the oracle exists
/// to catch is a run. The capture's own length (the main test's first length).
#[test]
#[ignore = "needs a Vulkan device with Float64 and the item 720 capture; the control at Decoration 18"]
fn the_control_at_decoration_18_is_not_the_host_arithmetic() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let Some(c) = Capture::load() else {
        println!("SKIP: ITEM720_CAPTURE not staged");
        return;
    };
    let l = c
        .layers
        .iter()
        .find(|l| !l.gdn)
        .expect("a recorded attention layer");
    let q = l.stages[STAGE_Q].as_ref().expect("the tapped query rows");
    let k = l.stages[STAGE_K].as_ref().expect("the tapped key rows");
    let v = l.stages[STAGE_V].as_ref().expect("the tapped value rows");
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let n = q.rows.len() / q.width;
    let cache = |s: &cap::StageRows| -> Vec<f32> {
        let cols = s.rows.len() / s.width;
        let mut out = Vec::with_capacity(n * s.width);
        for p in 0..n {
            out.extend_from_slice(s.row(p % cols));
        }
        out
    };
    let (kv_k, kv_v) = (cache(k), cache(v));
    let qrow = q.row(n - 1).to_vec();
    let module = attn_read_exact_module_decorated(18, hd as u32, nh as u32, nkv as u32, 256);
    let (pinned, invariant) = decoration_counts(&module);
    println!(
        "THE CONTROL: the dispatched module at Decoration 18: {pinned} NoContraction (42) sites, {invariant} Invariant (18)"
    );
    assert_eq!(
        (pinned, invariant),
        (0, 6),
        "the control's module carries 18 on the six sites and 42 on none"
    );
    let bytes: Vec<u8> = module.iter().flat_map(|w| w.to_le_bytes()).collect();
    let qb = gpu.upload(&qrow);
    let kb = gpu.upload(&kv_k);
    let vb = gpu.upload(&kv_v);
    let (ob, op) = gpu.host_read_buffer(nh * hd * 4);
    let (sb, sp) = gpu.host_read_buffer(n * nh * 8);
    let (wb, wp) = gpu.host_read_buffer(n * nh * 4);
    let (pb, pp) = gpu.host_buffer(4);
    unsafe { std::ptr::write(pp.cast::<u32>(), n as u32) };
    let pipe = gpu.pipeline(&bytes, 7);
    let dset = gpu.bind(&pipe, &[&qb, &kb, &vb, &ob, &sb, &wb, &pb]);
    gpu.run(&[nous::gpu::runtime::Dispatch {
        pipe,
        dset,
        groups: (nh as u32, 1),
    }]);
    let (got, ex_dev, wa_dev) = unsafe {
        (
            std::slice::from_raw_parts(op.cast::<u32>(), nh * hd).to_vec(),
            std::slice::from_raw_parts(sp.cast::<u64>(), n * nh),
            std::slice::from_raw_parts(wp.cast::<u32>(), n * nh),
        )
    };
    let (wa_fed, out_fed) = fed_parts(ex_dev, &kv_v, nh, nkv, hd);
    let wa_fed_diff = wa_dev
        .iter()
        .zip(&wa_fed)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    let out_fed_diff = got
        .iter()
        .zip(&out_fed)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    println!(
        "CONTROL at Decoration 18 (Invariant) n={n}: fed the device's exp values, the host's arithmetic against the device's: f32 weights differing {wa_fed_diff} of {}, output words differing {out_fed_diff} of {} — the output chain is not the host's under 18 (its products contracted into its sums); the weights, with no product, are",
        n * nh,
        nh * hd
    );
    assert_eq!(
        wa_fed_diff, 0,
        "the weights (a sum of exps and a cast: no product) are the host's under 18 too"
    );
    assert!(
        out_fed_diff > 0,
        "under 18 the output chain read as the host's arithmetic: the contraction the item 723 probe measured is not in these rows, and the fed count would not detect it"
    );
}
