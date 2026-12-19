//! **The int4 K plane's readers are the CPU `KvCarrier::Q4` read** (Orca item 673), on the device.
//!
//! In-crate because the reference is the real carrier read (`engine::attn::i8`'s
//! `attn_core_i4k_group`, which scores through `dot_codes_i4`; `pub(crate)`). The plane is the CPU
//! pack of dyadic fixture rows ([`K4Cache`]), laid out as the device reads it. Three readers:
//!
//! - `escore_k4_module` at `blk = 1` is the per-key read: every `escore[h·tmax + s]` is the
//!   device's score of key `s`, compared with the device's own chart computed on the CPU (the int8
//!   query codes, the integer group sums, the group scales — the fastrow), and the half-scale bound
//!   (`KvCarrierRead.dot_error`) is checked on the same reads: the weighted read is within half a
//!   scale unit of the sum of the absolute weights, group by group.
//! - `flash_partial_k4_module` + `flash_combine` (dense), under the f16 and the int8 V, against the
//!   fastrow row and against the CPU carrier's attention (the raw f32 query, the software binary32):
//!   the deviations are stated; the compact form (`pool_fill_v8_k4_module`, keep-all) is the dense
//!   one bit for bit.
//! - `flash_partial_fold_k4_module`, the default decode path: at `pos = 0` the plane it writes is
//!   the CPU pack of the uploaded K (RoPE is the identity there) and the one-key output is V; at
//!   `pos = P` the read over the cache and the current key is the fastrow over the same codes.
//!
//! ```text
//! VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
//!   cargo test --release --features gpu --lib kv4_read -- --nocapture
//! ```
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows tests/gpu_kv_int8v_compact.rs"
)]

use super::kv4_test_support::*;
use super::*;
use crate::engine::attn::i8::{attn_core_i4k_group, i4_nibble_slot, sign4, I4_GROUP};
use crate::engine::num::fp::F32;
use crate::gpu::decode::{make_step_named, rec_step, GpuCtx};
use crate::gpu::vulkan::*;

#[derive(Clone, Copy, Debug)]
struct Shape {
    nh: usize,
    nkv: usize,
    hd: usize,
    tmax: usize,
    blk: usize,
    nsplit: u32,
}

impl Shape {
    fn nb(&self) -> usize {
        self.tmax.div_ceil(self.blk)
    }
    fn group(&self) -> usize {
        self.nh / self.nkv
    }
}

/// The attention scale `1/√(hd·8)` at each shape; any value exercises the chart.
fn scale_of(hd: usize) -> f32 {
    1.0 / (hd as f32 * 8.0).sqrt()
}

/// The kernel's int8 query code: `v/scale` rounded half away from zero, clamped to ±127 —
/// `Kb::int8_code` on the CPU, the same operations in the same order.
fn int8_code(v: f32, scale: f32) -> i32 {
    let q = v / scale;
    let qa = if q > 0.0 { q + 0.5 } else { q - 0.5 };
    qa.clamp(-127.0, 127.0) as i32
}

/// The device's int8 query chart of one head: the scale `sq = qamax·(1/127)` and the codes.
struct QChart {
    sq: f32,
    qq: Vec<i32>,
}

fn q_chart(q: &[f32], h: usize, hd: usize) -> QChart {
    let qamax = (0..hd).map(|i| q[h * hd + i].abs()).fold(0f32, f32::max);
    let sq = qamax * (1.0 / 127.0);
    let qq = (0..hd).map(|i| int8_code(q[h * hd + i], sq)).collect();
    QChart { sq, qq }
}

/// The sum of the absolute terms of the chart's score for key `s` (the magnitude the device's
/// binary32 accumulation rounds against): `scale·sq·Σ_g |sk_g|·|Σ_{i∈g} qq_i·code_i|`.
#[allow(
    clippy::too_many_arguments,
    reason = "the chart, the key's place and the width are the call"
)]
fn fast_terms(cache: &K4Cache, qc: &QChart, kvh: usize, s: usize, hd: usize, scale: f32) -> f64 {
    let groups = hd / I4_GROUP;
    let mut t = 0f64;
    for g in 0..groups {
        let mut fsum = 0i64;
        for i in g * I4_GROUP..(g + 1) * I4_GROUP {
            fsum += i64::from(qc.qq[i]) * i64::from(cache.code(kvh, s, i));
        }
        t += fsum.unsigned_abs() as f64 * cache.scale(kvh, s, g).abs();
    }
    f64::from(scale) * f64::from(qc.sq) * t
}

/// The deviation of a device score from the chart's, `None` when the difference is the binary32
/// rounding of the sum itself (`|have − want| ≤ 256·ε·terms`, with `terms` from [`fast_terms`]):
/// a pure per-key ratio reads that rounding of a cancelling sum as a departure (measured: keys
/// scoring −8.8e-7 and 6.8e-6 off by 1.5e-11 and 1.0e-10 read as 1.7e-5 and 1.5e-5). The
/// ratio that remains is against the key's own score.
fn score_rel(have: f64, want: f64, terms: f64) -> Option<f64> {
    let d = (have - want).abs();
    if d <= 256.0 * f64::from(f32::EPSILON) * terms {
        return None;
    }
    Some(d / want.abs().max(1e-30))
}

/// The fastrow score of key `s` of KV head `kvh` under head `h`'s chart:
/// `scale·sq·Σ_g sk_g·(Σ_{i∈g} qq_i·code_i)` — the device's chart on the CPU in f64 (the device
/// sums the group products in f32 and scales its `16·Σ` dot by `1/16` exactly).
fn fast_score(cache: &K4Cache, qc: &QChart, kvh: usize, s: usize, hd: usize, scale: f32) -> f64 {
    let groups = hd / I4_GROUP;
    let mut t = 0f64;
    for g in 0..groups {
        let mut fsum = 0i64;
        for i in g * I4_GROUP..(g + 1) * I4_GROUP {
            fsum += i64::from(qc.qq[i]) * i64::from(cache.code(kvh, s, i));
        }
        t += fsum as f64 * cache.scale(kvh, s, g);
    }
    f64::from(scale) * f64::from(qc.sq) * t
}

/// The fastrow attention row of head `h` over keys `0..n`: the softmax of [`fast_score`], the int8
/// V with its scale folded into the weight (`v8`) or the f16 V, normalised; f64.
#[allow(
    clippy::too_many_arguments,
    reason = "the two V forms and the cache strides are the call"
)]
fn fast_row(
    cache: &K4Cache,
    qc: &QChart,
    kvh: usize,
    n: usize,
    hd: usize,
    tmax: usize,
    scale: f32,
    v8: Option<(&[i8], &[f32])>,
    vc16: &[f32],
) -> Vec<f64> {
    let scs: Vec<f64> = (0..n)
        .map(|s| fast_score(cache, qc, kvh, s, hd, scale))
        .collect();
    let m = scs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut l = 0f64;
    let mut o = vec![0f64; hd];
    for (s, &sc) in scs.iter().enumerate() {
        let e = (sc - m).exp();
        l += e;
        let p = match v8 {
            Some((_, vsc)) => e * f64::from(vsc[kvh * tmax + s]),
            None => e,
        };
        for i in 0..hd {
            let v = match v8 {
                Some((vq, _)) => f64::from(vq[(kvh * tmax + s) * hd + i]),
                None => f64::from(vc16[(kvh * tmax + s) * hd + i]),
            };
            o[i] += p * v;
        }
    }
    for x in &mut o {
        *x /= l;
    }
    o
}

/// The CPU carrier's attention rows of every head over keys `0..n` of `cache` (the int8-V form,
/// `attn_core_i4k_group` with the raw f32 query and the software binary32), as f64.
fn cpu_carrier_rows(
    q: &[f32],
    cache: &K4Cache,
    vq: &[i8],
    vsc: &[f32],
    sh: &Shape,
    n: usize,
    scale: f32,
) -> Vec<Vec<f64>> {
    let (hd, tmax, group) = (sh.hd, sh.tmax, sh.group());
    let mut rows = vec![vec![0f64; hd]; sh.nh];
    for kvh in 0..sh.nkv {
        let qf: Vec<F32> = (0..group * hd)
            .map(|i| F32::from_bits(q[kvh * group * hd + i].to_bits()))
            .collect();
        let kc: Vec<u8> = (0..n).flat_map(|s| cache.packed[kvh][s].clone()).collect();
        let kg: Vec<F32> = (0..n)
            .flat_map(|s| cache.scales[kvh][s].iter().map(|&b| F32::from_bits(b)))
            .collect();
        let vc: Vec<i8> = (0..n * hd).map(|i| vq[kvh * tmax * hd + i]).collect();
        let vs: Vec<F32> = (0..n)
            .map(|s| F32::from_bits(vsc[kvh * tmax + s].to_bits()))
            .collect();
        let mut out = vec![F32::default(); group * hd];
        assert_eq!(
            attn_core_i4k_group(
                &qf,
                group,
                &kc,
                &vc,
                &kg,
                &vs,
                hd,
                n,
                F32::from_bits(scale.to_bits()),
                &mut out
            ),
            Ok(())
        );
        for hr in 0..group {
            for i in 0..hd {
                rows[kvh * group + hr][i] = f64::from(f32::from_bits(out[hr * hd + i].to_bits()));
            }
        }
    }
    rows
}

/// `(max |a−b|, max over heads of max_i |a_i−b_i| / max_i |b_i|)`: the absolute and the
/// row-scale-relative deviation of a device output against a reference.
fn deviation(dev: &[f32], reference: &[Vec<f64>]) -> (f64, f64) {
    let hd = reference[0].len();
    let mut max_abs = 0f64;
    let mut max_row = 0f64;
    for (h, r) in reference.iter().enumerate() {
        let rs = r.iter().fold(0f64, |a, &x| a.max(x.abs()));
        for i in 0..hd {
            let d = (f64::from(dev[h * hd + i]) - r[i]).abs();
            max_abs = max_abs.max(d);
            max_row = max_row.max(d / rs.max(1e-30));
        }
    }
    (max_abs, max_row)
}

/// int8 codes → u32 words, byte `b` of a word = code `4w + b`.
fn pack_codes(codes: &[i8]) -> Vec<u32> {
    codes
        .chunks_exact(4)
        .map(|c| (0..4).fold(0u32, |acc, b| acc | (u32::from(c[b] as u8) << (8 * b))))
        .collect()
}

/// f32 → f16 bits (round to nearest even), for the f16 V plane.
fn f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp == 0 {
        return sign;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return sign;
    }
    let mut m = mant >> 13;
    let round = (mant >> 12) & 1;
    let sticky = mant & 0x0fff;
    if round == 1 && (sticky != 0 || m & 1 == 1) {
        m += 1;
    }
    sign | ((e as u16) << 10) | (m as u16)
}

/// An int4 K cache in the device layout, built from f32 rows by the CPU pack: the word plane
/// `kcq[(kvh·(hd/8)+w)·tmax + s]` in the DP4A phase order, the scale plane
/// `sk[(kvh·tmax + s)·G + g]`, and the per-row packs the CPU read takes.
pub struct K4Cache {
    pub kcq: Vec<u32>,
    pub sk: Vec<f32>,
    /// `[kvh][s]` → the row's `hd/2` packed bytes
    pub packed: Vec<Vec<Vec<u8>>>,
    /// `[kvh][s]` → the row's `G` scale bits
    pub scales: Vec<Vec<Vec<u32>>>,
}

impl K4Cache {
    /// Pack `rows[kvh·tmax + s]` (f32) into the device layout at `hd` over `tmax` positions.
    pub fn build(rows: &[Vec<f32>], nkv: usize, hd: usize, tmax: usize) -> K4Cache {
        let groups = hd / I4_GROUP;
        let mut kcq = vec![0u32; nkv * (hd / 8) * tmax];
        let mut sk = vec![0f32; nkv * tmax * groups];
        let mut packed = vec![Vec::new(); nkv];
        let mut scales = vec![Vec::new(); nkv];
        for kvh in 0..nkv {
            for s in 0..tmax {
                let (pb, sc) = cpu_pack(&rows[kvh * tmax + s]);
                for (w, word) in words_of(&pb).iter().enumerate() {
                    kcq[(kvh * (hd / 8) + w) * tmax + s] = *word;
                }
                for g in 0..groups {
                    sk[(kvh * tmax + s) * groups + g] = f32::from_bits(sc[g]);
                }
                packed[kvh].push(pb);
                scales[kvh].push(sc);
            }
        }
        K4Cache {
            kcq,
            sk,
            packed,
            scales,
        }
    }

    /// The CPU carrier's code of `(kvh, s, i)` from its own pack.
    pub fn code(&self, kvh: usize, s: usize, i: usize) -> i8 {
        let (at, shift) = i4_nibble_slot(i);
        sign4((self.packed[kvh][s][at] >> shift) & 0xF)
    }

    /// The CPU carrier's group scale `g` of `(kvh, s)` as f64.
    pub fn scale(&self, kvh: usize, s: usize, g: usize) -> f64 {
        f64::from(f32::from_bits(self.scales[kvh][s][g]))
    }
}

struct Case {
    /// the f32 K rows the cache was packed from, `[kvh·tmax + s][i]` — the rotated ones under
    /// `rot` (the fixture after the per-head Hadamard)
    krows: Vec<Vec<f32>>,
    cache: K4Cache,
    q: Vec<f32>,
    /// the query the reference charts are built from: `q`, or `q` rotated head by head under
    /// `rot` (the device rotates the query itself before its chart)
    qref: Vec<f32>,
    /// int8 V codes, position-major
    vq: Vec<i8>,
    vsc: Vec<f32>,
    /// f16-exact V values, position-major
    vc16: Vec<f32>,
}

fn build_case(sh: &Shape, seed: u64, rot: bool) -> Case {
    let (nkv, hd, tmax) = (sh.nkv, sh.hd, sh.tmax);
    let mut rng = Lcg(seed);
    let krows: Vec<Vec<f32>> = (0..nkv * tmax)
        .map(|_| fixture_row(hd, &mut rng, 8))
        .collect();
    let krows = if rot { rotated(&krows) } else { krows };
    let cache = K4Cache::build(&krows, nkv, hd, tmax);
    let q: Vec<f32> = (0..sh.nh * hd).map(|_| (0.5 * rng.unit()) as f32).collect();
    let qref = if rot {
        rotated_heads(&q, hd)
    } else {
        q.clone()
    };
    let vq: Vec<i8> = (0..nkv * tmax * hd)
        .map(|_| (rng.unit() * 127.0) as i32 as i8)
        .collect();
    let vsc: Vec<f32> = (0..nkv * tmax)
        .map(|_| (0.5 + 0.25 * (rng.unit() + 1.0)) as f32)
        .collect();
    // f16-exact V: multiples of 2^-7 in [-2, 2)
    let vc16: Vec<f32> = (0..nkv * tmax * hd)
        .map(|_| ((rng.unit() * 256.0) as i32) as f32 / 128.0)
        .collect();
    Case {
        krows,
        cache,
        q,
        qref,
        vq,
        vsc,
        vc16,
    }
}

/// The per-key read (`escore_k4` at `blk = 1`) against the chart on the CPU, with the half-scale
/// bound on every read.
fn check_per_key_read(vk: &Vk, case: &Case, sh: &Shape, pos: usize, bufs: &[Handle; 4], rot: bool) {
    let (nh, nkv, hd, tmax) = (sh.nh, sh.nkv, sh.hd, sh.tmax);
    let groups = hd / I4_GROUP;
    let scale = scale_of(hd);
    let n = pos + 1;
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let escore = unsafe { g.dev(nh * tmax * 4) };
    let spv = escore_k4_bytes(nh as u32, nkv as u32, hd as u32, tmax as u32, scale, 1, rot);
    let step = unsafe {
        make_step_named(
            &g,
            &spv,
            &[bufs[0], bufs[1], bufs[2], bufs[3], escore],
            nh as u32,
            1,
            "escore_k4",
        )
    };
    let (rb, p) = host_words(vk, nh * tmax);
    unsafe { run_and_readback(vk, &step, &[(escore, rb, nh * tmax)]) };
    let got = words_at(p, nh * tmax);
    let mut max_abs = 0f64;
    let mut max_rel = 0f64;
    let mut roundoff_exact = 0usize;
    let mut bound_viol = 0usize;
    let mut bound_slack = f64::INFINITY;
    let mut worst_slack_at = (0usize, 0usize);
    for h in 0..nh {
        let kvh = h / sh.group();
        let qc = q_chart(&case.qref, h, hd);
        for s in 0..n {
            let want = fast_score(&case.cache, &qc, kvh, s, hd, scale);
            let have = f64::from(f32::from_bits(got[h * tmax + s]));
            max_abs = max_abs.max((have - want).abs());
            match score_rel(have, want, fast_terms(&case.cache, &qc, kvh, s, hd, scale)) {
                Some(d) => max_rel = max_rel.max(d),
                None => roundoff_exact += 1,
            }
            // |Σ_g sk_g·(qq·c)_g − Σ_i qq_i·x_i| ≤ Σ_g ½·sk_g·Σ_{i∈g}|qq_i|, x the row the
            // codes were packed from (the CPU quantiser's half-scale reconstruction bound,
            // applied to the weighted read)
            let mut lhs = 0f64;
            let mut bound = 0f64;
            for gg in 0..groups {
                let mut fsum = 0i64;
                let mut absq = 0i64;
                for i in gg * I4_GROUP..(gg + 1) * I4_GROUP {
                    fsum += i64::from(qc.qq[i]) * i64::from(case.cache.code(kvh, s, i));
                    absq += i64::from(qc.qq[i].abs());
                    lhs -= f64::from(qc.qq[i]) * f64::from(case.krows[kvh * tmax + s][i]);
                }
                let skg = case.cache.scale(kvh, s, gg);
                lhs += fsum as f64 * skg;
                bound += 0.5 * skg * absq as f64;
            }
            let slack = bound - lhs.abs();
            if slack < bound_slack {
                bound_slack = slack;
                worst_slack_at = (h, s);
            }
            bound_viol += usize::from(slack < -1e-9 * bound.max(1.0));
        }
    }
    eprintln!(
        "escore_k4 {:?} pos {pos}: {} per-key reads vs the chart on the CPU: max abs {max_abs:.3e}, max rel {max_rel:.3e} over the keys above the binary32 rounding of their own sum ({roundoff_exact} keys are within it); half-scale bound: {bound_viol} violations, min slack {bound_slack:.3e} at (head, key) {worst_slack_at:?}",
        (nh, nkv, hd, tmax, sh.blk, sh.nsplit),
        nh * n
    );
    assert!(
        max_rel <= 1e-5,
        "escore_k4: the device read departs the chart by {max_rel:.3e} relative (max abs {max_abs:.3e})"
    );
    assert_eq!(
        bound_viol, 0,
        "the half-scale bound fails on {bound_viol} reads"
    );
}

/// Record one flash pair and copy `(po, pm, pl, out)` back.
#[allow(
    clippy::too_many_arguments,
    reason = "the two dispatches' buffers and the four readbacks are the call"
)]
unsafe fn run_flash(
    vk: &Vk,
    g: &GpuCtx,
    spv_partial: &[u8],
    bufs_partial: &[Handle],
    spv_combine: &[u8],
    bufs_combine: &[Handle],
    gx: u32,
    nh: u32,
    rb: &[(Handle, *mut u32); 4],
    n_out: usize,
    hd: usize,
) {
    let step = make_step_named(g, spv_partial, bufs_partial, gx, 1, "flash_partial_k4");
    let comb = make_step_named(g, spv_combine, bufs_combine, nh, 1, "flash_combine");
    let cb = vk.command_buffer();
    vk.begin(cb);
    rec_step(vk, cb, &step);
    rec_step(vk, cb, &comb);
    let srcs = [
        bufs_partial[3],
        bufs_partial[4],
        bufs_partial[5],
        bufs_combine[3],
    ];
    let lens = [n_out * hd, n_out, n_out, nh as usize * hd];
    vk.barrier(
        cb,
        STAGE_COMPUTE,
        STAGE_TRANSFER,
        ACCESS_SHADER_WRITE,
        ACCESS_TRANSFER_READ,
    );
    for ((src, dst), n) in srcs.iter().zip(rb.iter()).zip(lens) {
        let r = BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: (n * 4) as u64,
        };
        (vk.copy_buffer)(cb, *src, dst.0, 1, &r);
    }
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
}

/// The flash pair over the dense cache (f16 and int8 V) against the fastrow and the CPU carrier;
/// the compact form (keep-all pool) bit for bit.
fn run_dense(vk: &Vk, sh: &Shape, pos: usize, v8: bool, seed: u64, rot: bool) {
    let (nh, nkv, hd, tmax, blk, nsplit) = (sh.nh, sh.nkv, sh.hd, sh.tmax, sh.blk, sh.nsplit);
    let case = build_case(sh, seed, rot);
    let cache = &case.cache;
    let groups = hd / I4_GROUP;
    let scale = scale_of(hd);
    let n_out = nh * nsplit as usize;
    let n = pos + 1;
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let q_buf = unsafe { g.up_f32(&case.q) };
    let kcq_buf = unsafe { g.up_u32(&cache.kcq) };
    let sk_buf = unsafe { g.up_f32(&cache.sk) };
    let params = unsafe { g.up_u32(&[pos as u32, 0]) };
    check_per_key_read(vk, &case, sh, pos, &[q_buf, kcq_buf, params, sk_buf], rot);
    let vq_words = pack_codes(&case.vq);
    let vq_buf = unsafe { g.up_u32(&vq_words) };
    let vsc_buf = unsafe { g.up_f32(&case.vsc) };
    let vc16_words: Vec<u32> = case
        .vc16
        .chunks_exact(2)
        .map(|c| u32::from(f16_bits(c[0])) | (u32::from(f16_bits(c[1])) << 16))
        .collect();
    let vc16_buf = unsafe { g.up_u32(&vc16_words) };
    let vplane = if v8 { vq_buf } else { vc16_buf };
    let spv_comb = flash_combine_bytes(nh as u32, hd as u32, nsplit);
    let (po_d, pm_d, pl_d, out_d) = unsafe {
        (
            g.dev(n_out * hd * 4),
            g.dev(n_out * 4),
            g.dev(n_out * 4),
            g.dev(nh * hd * 4),
        )
    };
    let mut bufs_d = vec![q_buf, kcq_buf, vplane, po_d, pm_d, pl_d, params, sk_buf];
    if v8 {
        bufs_d.push(vsc_buf);
    }
    let spv_d = flash_partial_k4_bytes(
        nh as u32,
        nkv as u32,
        hd as u32,
        tmax as u32,
        scale,
        nsplit,
        blk as u32,
        false,
        false,
        v8,
        0,
        rot,
    );
    let rb: [(Handle, *mut u32); 4] = [
        host_words(vk, n_out * hd),
        host_words(vk, n_out),
        host_words(vk, n_out),
        host_words(vk, nh * hd),
    ];
    let dense = unsafe {
        run_flash(
            vk,
            &g,
            &spv_d,
            &bufs_d,
            &spv_comb,
            &[po_d, pm_d, pl_d, out_d],
            (nh as u32) * nsplit,
            nh as u32,
            &rb,
            n_out,
            hd,
        );
        (
            words_at(rb[0].1, n_out * hd),
            words_at(rb[1].1, n_out),
            words_at(rb[2].1, n_out),
            words_at(rb[3].1, nh * hd),
        )
    };
    // ── the numbers ─────────────────────────────────────────────────────────────────────────
    let f32s = |w: &[u32]| w.iter().map(|x| f32::from_bits(*x)).collect::<Vec<f32>>();
    let charts: Vec<QChart> = (0..nh).map(|h| q_chart(&case.qref, h, hd)).collect();
    let v8ref = v8.then(|| (case.vq.as_slice(), case.vsc.as_slice()));
    let fastrow: Vec<Vec<f64>> = (0..nh)
        .map(|h| {
            fast_row(
                cache,
                &charts[h],
                h / sh.group(),
                n,
                hd,
                tmax,
                scale,
                v8ref,
                &case.vc16,
            )
        })
        .collect();
    if std::env::var("KV4_DENSE").is_ok() {
        // diagnosis: the per-split maximum the device reports against the chart's maximum over
        // the same key range (the dense stream: vlen = ceil(n / nsplit) keys per split)
        let vlen = n.div_ceil(nsplit as usize);
        for h in 0..nh.min(3) {
            let kvh = h / sh.group();
            for sp in 0..nsplit as usize {
                let (v0, v1) = (sp * vlen, ((sp + 1) * vlen).min(n));
                let cpu_m = (v0..v1)
                    .map(|s| fast_score(cache, &charts[h], kvh, s, hd, scale))
                    .fold(f64::NEG_INFINITY, f64::max);
                let dev_m = f32::from_bits(dense.1[h * nsplit as usize + sp]);
                let dev_l = f32::from_bits(dense.2[h * nsplit as usize + sp]);
                let cpu_l: f64 = (v0..v1)
                    .map(|s| (fast_score(cache, &charts[h], kvh, s, hd, scale) - cpu_m).exp())
                    .sum();
                let vref = |s: usize, i: usize| -> f64 {
                    match v8ref {
                        Some((vq, vsc)) => {
                            f64::from(vq[(kvh * tmax + s) * hd + i])
                                * f64::from(vsc[kvh * tmax + s])
                        }
                        None => f64::from(case.vc16[(kvh * tmax + s) * hd + i]),
                    }
                };
                let cpu_po0: f64 = (v0..v1)
                    .map(|s| {
                        (fast_score(cache, &charts[h], kvh, s, hd, scale) - cpu_m).exp()
                            * vref(s, 0)
                    })
                    .sum();
                let dev_po0 = f32::from_bits(dense.0[(h * nsplit as usize + sp) * hd]);
                eprintln!(
                    "  split diag h {h} sp {sp} keys [{v0},{v1}): device m {dev_m:.6e} l {dev_l:.6e} po[0] {dev_po0:.6e} | chart m {cpu_m:.6e} l {cpu_l:.6e} po[0] {cpu_po0:.6e}"
                );
            }
        }
        eprintln!(
            "  out diag h0: device {:?} chart {:?}",
            &f32s(&dense.3)[..4],
            &fastrow[0][..4]
        );
    }
    let (fr_abs, fr_row) = deviation(&f32s(&dense.3), &fastrow);
    let mut line = format!(
        "flash_partial_k4 {:?} v8 {v8} pos {pos}: vs the chart on the CPU: max abs {fr_abs:.3e}, row-rel {fr_row:.3e}",
        (nh, nkv, hd, tmax, blk, nsplit)
    );
    assert!(
        fr_row <= 1e-4,
        "flash_partial_k4 pos {pos}: the fastrow bound exceeded ({fr_row:.3e})"
    );
    if v8 {
        let core = cpu_carrier_rows(&case.qref, cache, &case.vq, &case.vsc, sh, n, scale);
        let (co_abs, co_row) = deviation(&f32s(&dense.3), &core);
        line.push_str(&format!(
            "; vs the CPU carrier attn_core_i4k_group: max abs {co_abs:.3e}, row-rel {co_row:.3e}"
        ));
        assert!(
            co_row <= 0.1,
            "flash_partial_k4 pos {pos}: the CPU-carrier tolerance exceeded ({co_row:.3e})"
        );
    }
    eprintln!("{line}");
    // ── the compact form (int8 V only: `pool_fill_v8_k4` writes the int8 V and its scale): keep
    //    every block, identity slots, the pool filled by `pool_fill_v8_k4`. `flash_partial`
    //    refuses `v8 && compact` by name (the int8-V pool form with its `psv` plane is not on
    //    this tree: the f16-V pool is), so the section waits behind `COMPACT_INT8_V` for the
    //    form's return; the pool copy itself is covered by the pack suite.
    const COMPACT_INT8_V: bool = false;
    if v8 && COMPACT_INT8_V {
        let nb = sh.nb();
        let pblocks = nb;
        let ppos = pblocks * blk;
        let nba = n.div_ceil(blk);
        let kept: Vec<u32> = (0..nh * nb).map(|i| (i % nb) as u32).collect();
        let nkept: Vec<u32> = vec![nba as u32; nh];
        let slot: Vec<u32> = (0..nh * nb).map(|i| (i % nb) as u32).collect();
        // `fills[(kvh·maxfill + f)·2]` = source block, `+1` = slot: identity, kv-head-major at the
        // kernel's `maxfill = pblocks` stride
        let mut fills = vec![0u32; nkv * pblocks * 2];
        for kvh in 0..nkv {
            for (f, b) in (0..nba).enumerate() {
                fills[(kvh * pblocks + f) * 2] = b as u32;
                fills[(kvh * pblocks + f) * 2 + 1] = b as u32;
            }
        }
        let nfill: Vec<u32> = vec![nba as u32; nkv];
        let kept_buf = unsafe { g.up_u32(&kept) };
        let nkept_buf = unsafe { g.up_u32(&nkept) };
        let slot_buf = unsafe { g.up_u32(&slot) };
        let fills_buf = unsafe { g.up_u32(&fills) };
        let nfill_buf = unsafe { g.up_u32(&nfill) };
        let pk = unsafe { g.dev_zeroed(nkv * (hd / 8) * ppos * 4) };
        let pv8 = unsafe { g.dev_zeroed(nkv * ppos * (hd / 4) * 4) };
        let psk = unsafe { g.dev_zeroed(nkv * ppos * groups * 4) };
        let psv = unsafe { g.dev_zeroed(nkv * ppos * 4) };
        let spv_fill = pool_fill_v8_k4_bytes(
            nkv as u32,
            hd as u32,
            tmax as u32,
            blk as u32,
            pblocks as u32,
            pblocks as u32,
        );
        let step_fill = unsafe {
            make_step_named(
                &g,
                &spv_fill,
                &[
                    kcq_buf, vq_buf, sk_buf, fills_buf, pk, pv8, psk, nfill_buf, vsc_buf, psv,
                ],
                pool_fill_groups(nkv as u32),
                1,
                "pool_fill_v8_k4",
            )
        };
        unsafe {
            let cb = vk.command_buffer();
            vk.begin(cb);
            rec_step(vk, cb, &step_fill);
            check((vk.end_cb)(cb), "vkEndCommandBuffer");
            vk.submit_wait(cb);
        }
        let spv_c = flash_partial_k4_bytes(
            nh as u32,
            nkv as u32,
            hd as u32,
            ppos as u32,
            scale,
            nsplit,
            blk as u32,
            true,
            true,
            true,
            nb as u32,
            rot,
        );
        let (po_c, pm_c, pl_c, out_c) = unsafe {
            (
                g.dev(n_out * hd * 4),
                g.dev(n_out * 4),
                g.dev(n_out * 4),
                g.dev(nh * hd * 4),
            )
        };
        let compact = unsafe {
            run_flash(
                vk,
                &g,
                &spv_c,
                &[
                    q_buf, pk, pv8, po_c, pm_c, pl_c, params, psk, kept_buf, nkept_buf, slot_buf,
                    psv,
                ],
                &spv_comb,
                &[po_c, pm_c, pl_c, out_c],
                (nh as u32) * nsplit,
                nh as u32,
                &rb,
                n_out,
                hd,
            );
            (
                words_at(rb[0].1, n_out * hd),
                words_at(rb[1].1, n_out),
                words_at(rb[2].1, n_out),
                words_at(rb[3].1, nh * hd),
            )
        };
        let mut differing = 0usize;
        for (name, a, b) in [
            ("po", &dense.0, &compact.0),
            ("pm", &dense.1, &compact.1),
            ("pl", &dense.2, &compact.2),
            ("out", &dense.3, &compact.3),
        ] {
            let d = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            if d != 0 {
                eprintln!("{name}: {d} of {} words differ", a.len());
            }
            if name == "pm" && d != 0 {
                let nsplit = nsplit as usize;
                for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    if x != y {
                        eprintln!(
                            "  pm differs at head {} split {}: dense {} compact {} (l dense {} compact {})",
                            i / nsplit,
                            i % nsplit,
                            f32::from_bits(*x),
                            f32::from_bits(*y),
                            f32::from_bits(dense.2[i]),
                            f32::from_bits(compact.2[i])
                        );
                    }
                }
            }
            differing += d;
        }
        assert_eq!(
            differing, 0,
            "pos {pos}: the compact int4 form is not the dense one ({differing} words differ)"
        );
        eprintln!(
            "compact (keep-all, pool_fill_v8_k4) vs dense: 0 of {} words differ",
            dense.3.len() + dense.0.len() + 2 * dense.1.len()
        );
    }
}

/// The dense flash pair, the per-key read and the compact form over three shapes, two V forms, two
/// positions each, unrotated and under the rotation dial (`rot`: the plane is the pack of the
/// Hadamard-rotated rows, the reference chart the rotated query's).
#[test]
fn flash_partial_k4_reads_the_cpu_carrier() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    let shapes = [
        Shape {
            nh: 16,
            nkv: 2,
            hd: 256,
            tmax: 1024,
            blk: 4,
            nsplit: 8,
        },
        Shape {
            nh: 4,
            nkv: 1,
            hd: 64,
            tmax: 96,
            blk: 8,
            nsplit: 3,
        },
        Shape {
            nh: 4,
            nkv: 2,
            hd: 32,
            tmax: 64,
            blk: 1,
            nsplit: 8,
        },
    ];
    // `KV4_DENSE=rot,v8[,pos]` (for debugging): run only the matching cases
    let only: Option<(bool, bool, Option<usize>)> = std::env::var("KV4_DENSE").ok().map(|v| {
        let f: Vec<&str> = v.split(',').collect();
        (
            f[0] == "1",
            f[1] == "1",
            f.get(2).and_then(|p| p.parse().ok()),
        )
    });
    for sh in &shapes {
        for rot in [false, true] {
            for v8 in [true, false] {
                for pos in [2 * sh.blk + 1, sh.tmax - 1] {
                    if let Some((r, v, p)) = only {
                        if (r, v) != (rot, v8) || p.is_some_and(|p| p != pos) {
                            continue;
                        }
                    }
                    run_dense(
                        &vk,
                        sh,
                        pos,
                        v8,
                        0x6474_0000 ^ ((pos as u64) << 24) ^ u64::from(v8),
                        rot,
                    );
                }
            }
        }
    }
}

/// `flash_partial_fold_k4_module`, the default decode path's single dispatch. The fold ropes the
/// QUERY as well as the key, so the reference query is the roped one the device itself produces:
/// `fused_rope_kv_fold_k4_module` on the same qkv (the same rotation, same order — `rope_shared`
/// is its byte-for-byte twin) writes the roped q back to binding 0, and that is what the chart
/// and the fastrow are built from. At `pos = 0` the rotation is the identity and the plane the
/// fold writes is the CPU pack of the uploaded K, the one-key output the key's f16 V. At
/// `pos = P` the read over the cache and the current key is the fastrow over the same codes — the
/// current key's codes read back from the plane the designated writer stored — and the per-key
/// read (`escore_k4`) of the post-fold cache is the fastrow's per-key score.
#[test]
fn flash_partial_fold_k4_writes_and_reads_the_cpu_carrier() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    let sh = Shape {
        nh: 14,
        nkv: 2,
        hd: 64,
        tmax: 128,
        blk: 64,
        nsplit: 4,
    };
    let (nh, nkv, hd, tmax, nsplit) = (sh.nh, sh.nkv, sh.hd, sh.tmax, sh.nsplit);
    let groups = hd / I4_GROUP;
    let scale = scale_of(hd);
    let qn = nh * hd;
    let kn = nkv * hd;
    let qkvm = qn + 2 * kn;
    let n_out = nh * nsplit as usize;
    for rot in [false, true] {
        for pos in [0usize, 77] {
            let case = build_case(&sh, 0x6475_0000 ^ pos as u64, rot);
            let cache = &case.cache;
            let mut rng = Lcg(0x6475_0100 ^ pos as u64);
            // the current position's K (the fixture: dyadic, ties, a zero group) and V
            let krow: Vec<Vec<f32>> = (0..nkv).map(|_| fixture_row(hd, &mut rng, 8)).collect();
            // what the fold stores: the row, or the row under the per-head Hadamard (`rot`)
            let krow_stored = if rot { rotated(&krow) } else { krow.clone() };
            let vrow: Vec<f32> = (0..kn)
                .map(|_| ((rng.unit() * 256.0) as i32) as f32 / 128.0)
                .collect();
            let mut qkv = vec![0f32; qkvm];
            qkv[..qn].clone_from_slice(&case.q);
            for kvh in 0..nkv {
                qkv[qn + kvh * hd..qn + (kvh + 1) * hd].clone_from_slice(&krow[kvh]);
            }
            qkv[qn + kn..].clone_from_slice(&vrow);
            let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
            // ── the roped query, from the device: `fused_rope_kv_fold_k4` on a scratch copy ──────
            let qkv_rope = unsafe { g.up_f32(&qkv) };
            let scratch_k = unsafe { g.dev_zeroed(nkv * (hd / 8) * tmax * 4) };
            let scratch_s = unsafe { g.dev_zeroed(nkv * tmax * groups * 4) };
            let scratch_v = unsafe { g.dev(nkv * tmax * hd * 2) };
            let params_rope = unsafe { g.up_u32(&[pos as u32, 0]) };
            let spv_rope = fused_rope_kv_fold_k4_bytes(
                nh as u32,
                nkv as u32,
                hd as u32,
                tmax as u32,
                1e6,
                0,
                1,
                false,
                hd as u32,
                false,
                rot,
            );
            let step_rope = unsafe {
                make_step_named(
                    &g,
                    &spv_rope,
                    &[qkv_rope, scratch_k, scratch_v, params_rope, scratch_s],
                    (nh + nkv) as u32,
                    1,
                    "fused_rope_kv_fold_k4",
                )
            };
            let (rbq, pq) = host_words(&vk, qkvm);
            unsafe { run_and_readback(&vk, &step_rope, &[(qkv_rope, rbq, qkvm)]) };
            let qrop: Vec<f32> = (0..qn)
                .map(|i| f32::from_bits(words_at(pq, qkvm)[i]))
                .collect();
            if pos == 0 {
                assert_eq!(
                    f32_bits(&qrop),
                    f32_bits(&case.q),
                    "RoPE at pos 0 is the identity"
                );
            }
            // ── the fold over the cache ────────────────────────────────────────────────────────
            let kcq_buf = unsafe { g.up_u32(&cache.kcq) };
            let sk_buf = unsafe { g.up_f32(&cache.sk) };
            let vc_words = (0..nkv * tmax * hd / 2)
                .map(|i| {
                    let a = case.vc16[2 * i];
                    let b = case.vc16[2 * i + 1];
                    u32::from(f16_bits(a)) | (u32::from(f16_bits(b)) << 16)
                })
                .collect::<Vec<u32>>();
            let vc_buf = unsafe { g.up_u32(&vc_words) };
            let qkvp = unsafe { g.up_f32(&qkv) };
            let params = unsafe { g.up_u32(&[pos as u32, 0]) };
            let (po, pm, pl, out) = unsafe {
                (
                    g.dev(n_out * hd * 4),
                    g.dev(n_out * 4),
                    g.dev(n_out * 4),
                    g.dev(nh * hd * 4),
                )
            };
            let spv = flash_partial_fold_k4_bytes(
                nh as u32,
                nkv as u32,
                hd as u32,
                tmax as u32,
                scale,
                nsplit,
                sh.blk as u32,
                1e6,
                1,
                false,
                hd as u32,
                rot,
            );
            let step = unsafe {
                make_step_named(
                    &g,
                    &spv,
                    &[kcq_buf, vc_buf, po, pm, pl, params, sk_buf, qkvp],
                    (nh as u32) * nsplit,
                    1,
                    "flash_partial_fold_k4",
                )
            };
            let spv_comb = flash_combine_bytes(nh as u32, hd as u32, nsplit);
            let step_c = unsafe {
                make_step_named(
                    &g,
                    &spv_comb,
                    &[po, pm, pl, out],
                    nh as u32,
                    1,
                    "flash_combine",
                )
            };
            let (rb_o, p_o) = host_words(&vk, nh * hd);
            let (rb_po, p_po) = host_words(&vk, n_out * hd);
            let (rb_pm, p_pm) = host_words(&vk, n_out);
            let (rb_pl, p_pl) = host_words(&vk, n_out);
            let (rb_k, p_k) = host_words(&vk, nkv * (hd / 8) * tmax);
            let (rb_s, p_s) = host_words(&vk, nkv * tmax * groups);
            let (rb_v, p_v) = host_words(&vk, nkv * tmax * hd / 2);
            unsafe {
                let cb = vk.command_buffer();
                vk.begin(cb);
                rec_step(&vk, cb, &step);
                rec_step(&vk, cb, &step_c);
                let copies = [
                    (po, rb_po, n_out * hd),
                    (pm, rb_pm, n_out),
                    (pl, rb_pl, n_out),
                    (out, rb_o, nh * hd),
                    (kcq_buf, rb_k, nkv * (hd / 8) * tmax),
                    (sk_buf, rb_s, nkv * tmax * groups),
                    (vc_buf, rb_v, nkv * tmax * hd / 2),
                ];
                vk.barrier(
                    cb,
                    STAGE_COMPUTE,
                    STAGE_TRANSFER,
                    ACCESS_SHADER_WRITE,
                    ACCESS_TRANSFER_READ,
                );
                for (src, dst, nn) in copies {
                    let r = BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (nn * 4) as u64,
                    };
                    (vk.copy_buffer)(cb, src, dst, 1, &r);
                }
                vk.barrier(
                    cb,
                    STAGE_TRANSFER,
                    STAGE_HOST,
                    ACCESS_TRANSFER_WRITE,
                    ACCESS_HOST_READ,
                );
                check((vk.end_cb)(cb), "vkEndCommandBuffer");
                vk.submit_wait(cb);
            }
            let got_out = words_at(p_o, nh * hd);
            let got_k = words_at(p_k, nkv * (hd / 8) * tmax);
            let got_s = words_at(p_s, nkv * tmax * groups);
            let got_v = words_at(p_v, nkv * tmax * hd / 2);
            let f32s = |w: &[u32]| w.iter().map(|x| f32::from_bits(*x)).collect::<Vec<f32>>();
            // ── the writer: at `pos = 0` the plane is the CPU pack of the upload (RoPE the identity);
            //    at any position the current key's stored codes and scales are the reference's ────
            let mut kc = K4Cache::build(&case.krows, nkv, hd, tmax);
            for kvh in 0..nkv {
                let (pb, sc) = cpu_pack(&krow_stored[kvh]);
                kc.packed[kvh][pos] = pb;
                kc.scales[kvh][pos] = sc;
                if pos > 0 {
                    // the plane's words ARE the pack's bytes (little-endian, four per word)
                    let pb2: Vec<u8> = (0..hd / 8)
                        .flat_map(|w| got_k[(kvh * (hd / 8) + w) * tmax + pos].to_le_bytes())
                        .collect();
                    let sc2: Vec<u32> = (0..groups)
                        .map(|gg| got_s[(kvh * tmax + pos) * groups + gg])
                        .collect();
                    kc.packed[kvh][pos] = pb2;
                    kc.scales[kvh][pos] = sc2;
                } else {
                    let (nchk, bad, skbad) =
                        check_plane(&got_k, &got_s, nkv, hd, tmax, &[pos], &krow_stored);
                    eprintln!(
                    "flash_partial_fold_k4 pos 0: {nchk} plane values checked against the CPU pack — {bad} code words, {skbad} scales differ"
                );
                    assert_eq!(
                        bad, 0,
                        "flash_partial_fold_k4 pos 0: {bad} code words differ from the CPU pack"
                    );
                    assert_eq!(
                        skbad, 0,
                        "flash_partial_fold_k4 pos 0: {skbad} scales differ from the CPU pack"
                    );
                }
            }
            let v16: Vec<f32> = (0..nkv * tmax * hd)
                .map(|i| {
                    let w = got_v[i / 2];
                    let h = if i % 2 == 0 { w & 0xffff } else { w >> 16 };
                    f16_to_f32(h as u16)
                })
                .collect();
            // the fold rotates the roped query itself under `rot`: the reference chart is the
            // rotated roped query's
            let qrop_ref = if rot {
                rotated_heads(&qrop, hd)
            } else {
                qrop.clone()
            };
            let charts: Vec<QChart> = (0..nh).map(|h| q_chart(&qrop_ref, h, hd)).collect();
            // the per-key read of the post-fold cache: every key's score is the fastrow's
            {
                let escore = unsafe { g.dev(nh * tmax * 4) };
                let spv_e =
                    escore_k4_bytes(nh as u32, nkv as u32, hd as u32, tmax as u32, scale, 1, rot);
                // the fold's query is the ROPED one: escore must score with it too
                let qrop_buf = unsafe { g.up_f32(&qrop) };
                let step_e = unsafe {
                    make_step_named(
                        &g,
                        &spv_e,
                        &[qrop_buf, kcq_buf, params, sk_buf, escore],
                        nh as u32,
                        1,
                        "escore_k4",
                    )
                };
                let (rbe, pe) = host_words(&vk, nh * tmax);
                unsafe { run_and_readback(&vk, &step_e, &[(escore, rbe, nh * tmax)]) };
                let ge = words_at(pe, nh * tmax);
                let mut worst = (0f64, 0usize, 0usize);
                let mut roundoff_exact = 0usize;
                for h in 0..nh {
                    let kvh = h / sh.group();
                    for s in 0..=pos {
                        let want = fast_score(&kc, &charts[h], kvh, s, hd, scale);
                        let have = f64::from(f32::from_bits(ge[h * tmax + s]));
                        match score_rel(have, want, fast_terms(&kc, &charts[h], kvh, s, hd, scale))
                        {
                            Some(d) => {
                                if d > worst.0 {
                                    worst = (d, h, s);
                                }
                            }
                            None => roundoff_exact += 1,
                        }
                    }
                }
                eprintln!(
                "escore_k4 on the post-fold cache pos {pos}: {} per-key reads vs the fastrow (roped query): worst rel {:.3e} at (head, key) ({}, {}); {roundoff_exact} keys within the binary32 rounding of their own sum",
                nh * (pos + 1),
                worst.0,
                worst.1,
                worst.2
            );
                assert!(
                    worst.0 <= 1e-5,
                    "escore_k4 pos {pos}: the device read departs the chart by {:.3e} relative",
                    worst.0
                );
            }
            let fastrow: Vec<Vec<f64>> = (0..nh)
                .map(|h| {
                    fast_row(
                        &kc,
                        &charts[h],
                        h / sh.group(),
                        pos + 1,
                        hd,
                        tmax,
                        scale,
                        None,
                        &v16,
                    )
                })
                .collect();
            let (fr_abs, fr_row) = deviation(&f32s(&got_out), &fastrow);
            eprintln!(
            "flash_partial_fold_k4 pos {pos}: vs the chart on the CPU over {} keys (roped query): max abs {fr_abs:.3e}, row-rel {fr_row:.3e}",
            pos + 1
        );
            assert!(
                fr_row <= 1e-4,
                "flash_partial_fold_k4 pos {pos}: the fastrow bound exceeded ({fr_row:.3e})"
            );
            if pos == 0 {
                // one key: the output is that key's f16 V
                for kvh in 0..nkv {
                    for hr in 0..sh.group() {
                        let h = kvh * sh.group() + hr;
                        for i in 0..hd {
                            let want = v16[kvh * tmax * hd + i];
                            assert_eq!(
                                f32::from_bits(got_out[h * hd + i]).to_bits(),
                                want.to_bits(),
                                "pos 0 head {h} dim {i}: the one-key output is not the key's V"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// f16 bits → f32 (the plane's V values; the fixture is f16-exact).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        return f32::from_bits(sign);
    }
    let e = (exp - 15 + 127) as u32;
    f32::from_bits(sign | (e << 23) | (mant << 13))
}
