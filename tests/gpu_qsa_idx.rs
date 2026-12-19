//! The QSA indexer's kernel builders (`gpu::nn::attn::sparse::idx_*`, ported for Orca item 578)
//! against CPU references on the device: the raw-key append (exact), the pooled-key build (mean,
//! RMS with the gain, NeoX rope at the pool's first position), the query prepare (RMS with the
//! gain, rope at the position), the scorer (`Σ_h relu(q_h·k_pool)/√d` over the complete pools) and
//! the cut (the scan + fold pair: the top pools by score, ties to the lower pool id, head-shared,
//! the tail pool kept, the winners struck).
//!
//! The rope's device trig is range-reduced f32 against an f64 reference: the two rope tests carry
//! a stated bound; the append and the cut are exact.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_qsa_idx -- --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_swiglu test"
)]

use apeiron::gpu::decode::{make_step_named, rec_step, GpuCtx};
use apeiron::gpu::nn::{
    idx_key_append_bytes, idx_pair_fold_bytes, idx_pair_scan_bytes, idx_pool_build_bytes,
    idx_q_prepare_bytes, idx_score_bytes, idx_score_groups,
};
use apeiron::gpu::vulkan::*;

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        2.0 * u - 1.0
    }
}

fn load() -> Option<Vk> {
    match unsafe { Vk::load() } {
        Ok(vk) => {
            println!("device: {}", vk.device_name);
            Some(vk)
        }
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            None
        }
    }
}

/// A host-visible readback buffer of `n` f32 (or `n` u32: the same bytes).
fn host_buf(vk: &Vk, n: usize) -> (Handle, *mut f32) {
    unsafe {
        let (b, m) = vk
            .buffer(
                (n * 4) as u64,
                BUFFER_USAGE_TRANSFER_DST,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
            .expect("readback buffer");
        (b, vk.map(m).cast::<f32>())
    }
}

/// Record `steps` into one command buffer, copy each of `copies` (device source, host buffer,
/// host pointer, f32 count) back, submit, and return the host slices in order.
fn run_and_read(
    vk: &Vk,
    steps: &[apeiron::gpu::decode::Step],
    copies: &[(Handle, Handle, *mut f32, usize)],
) -> Vec<Vec<f32>> {
    // One-shot test work: one command buffer from the device pool, never freed (Orca item 662).
    let cb = unsafe { vk.command_buffer() };
    unsafe {
        vk.begin(cb);
        for s in steps {
            rec_step(vk, cb, s);
        }
        vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_TRANSFER,
            ACCESS_SHADER_WRITE,
            ACCESS_TRANSFER_READ,
        );
        for (src, dst, _, n) in copies {
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: (*n * 4) as u64,
            };
            (vk.copy_buffer)(cb, *src, *dst, 1, &region);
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
    copies
        .iter()
        .map(|(_, _, ptr, n)| unsafe { std::slice::from_raw_parts(*ptr, *n).to_vec() })
        .collect()
}

/// The kernels' rope (ggml's NEOX form, the attention's own walk): over the first `rope_dims`
/// lanes the pair is `(j, j + rope_dims/2)` for `j < rope_dims/2`, rotated by
/// `pos·theta^(−2j/rope_dims)`; the reference is f64.
fn rope(x: &mut [f64], pos: usize, rope_dims: usize, theta: f64) {
    let half = rope_dims / 2;
    for j in 0..half {
        let ang = pos as f64 * theta.powf(-(2.0 * j as f64) / rope_dims as f64);
        let (c, s) = (ang.cos(), ang.sin());
        let (x0, x1) = (x[j], x[j + half]);
        x[j] = x0 * c - x1 * s;
        x[j + half] = x0 * s + x1 * c;
    }
}

/// RMS with the gain: `x / sqrt(mean(x²) + eps) · g`.
fn rms_gain(x: &[f64], g: &[f64], eps: f32) -> Vec<f64> {
    let n = x.len() as f64;
    let ms = x.iter().map(|v| v * v).sum::<f64>() / n;
    let inv = 1.0 / (ms + f64::from(eps)).sqrt();
    x.iter().zip(g).map(|(v, g)| v * inv * g).collect()
}

fn max_abs_diff(a: &[f32], b: &[f64]) -> (f64, f64) {
    let (mut worst, mut scale) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        worst = worst.max((f64::from(*x) - y).abs());
        scale = scale.max(y.abs());
    }
    (worst, scale)
}

const D: usize = 128;
const KPOOL: usize = 4;
const TMAX: usize = 32;
const NB: usize = TMAX / KPOOL;
const ROPE_DIMS: usize = 128;
const THETA: f64 = 1_000_000.0;
const EPS: f32 = 1e-6;

#[test]
fn key_append_writes_the_row_at_the_position() {
    let Some(vk) = load() else {
        return;
    };
    let mut rng = Lcg(0x5a17_c0de_0001);
    let plane: Vec<f32> = (0..TMAX * D).map(|_| rng.unit() as f32).collect();
    let row: Vec<f32> = (0..D).map(|_| rng.unit() as f32).collect();
    let pos = 7usize;
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let plane_b = unsafe { g.up_f32(&plane) };
    let row_b = unsafe { g.up_f32(&row) };
    let params_b = unsafe { g.up_u32(&[pos as u32]) };
    let step = unsafe {
        make_step_named(
            &g,
            &idx_key_append_bytes(D as u32),
            &[plane_b, row_b, params_b],
            (D as u32).div_ceil(64),
            1,
            "idx_key_append",
        )
    };
    let (rb, rp) = host_buf(&vk, TMAX * D);
    let got = &run_and_read(&vk, &[step], &[(plane_b, rb, rp, TMAX * D)])[0];
    let mut expect = plane.clone();
    expect[pos * D..(pos + 1) * D].copy_from_slice(&row);
    let exact = got == &expect;
    println!(
        "key_append: pos {pos}, {} of {} lanes exact (the row bit-identical, the rest untouched)",
        got.iter().zip(&expect).filter(|(a, b)| a == b).count(),
        expect.len()
    );
    assert!(exact, "idx_key_append: the plane is not the reference copy");
}

/// Build every pool the token `pos` completes, once, on fresh buffers; returns the pooled rows.
fn run_pool_build(vk: &Vk, plane: &[f32], kn: &[f32], pos: usize) -> Vec<f32> {
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let plane_b = unsafe { g.up_f32(plane) };
    let kn_b = unsafe { g.up_f32(kn) };
    let pooled_b = unsafe { g.up_f32(&vec![-7.0f32; NB * D]) };
    let params_b = unsafe { g.up_u32(&[pos as u32]) };
    let step = unsafe {
        make_step_named(
            &g,
            &idx_pool_build_bytes(D as u32, KPOOL as u32, EPS, ROPE_DIMS as u32, THETA as f32),
            &[plane_b, kn_b, pooled_b, params_b],
            NB as u32,
            1,
            "idx_pool_build",
        )
    };
    let (rb, rp) = host_buf(vk, NB * D);
    run_and_read(vk, &[step], &[(pooled_b, rb, rp, NB * D)]);
    unsafe { std::slice::from_raw_parts(rp, NB * D).to_vec() }
}

#[test]
fn pool_build_matches_the_f64_reference() {
    let Some(vk) = load() else {
        return;
    };
    let mut rng = Lcg(0x5a17_c0de_0002);
    let plane: Vec<f32> = (0..TMAX * D).map(|_| rng.unit() as f32).collect();
    let kn: Vec<f32> = (0..D).map(|_| 0.5 + rng.unit() as f32).collect();
    // pool p builds ONLY on the token it completes, (p+1)·kpool == pos+1: pos 3 completes pool 0,
    // pos 7 completes pool 1, pos 19 completes pool 4; every other row stays as it was
    let mut worst = 0f64;
    let mut scale = 0f64;
    for &(pos, p_expect) in &[(3usize, 0usize), (7, 1), (19, 4)] {
        let got = run_pool_build(&vk, &plane, &kn, pos);
        for p in 0..NB {
            if p != p_expect {
                assert!(
                    got[p * D..(p + 1) * D].iter().all(|&v| v == -7.0),
                    "pos {pos}: pool {p} was written; only pool {p_expect} completes on this token"
                );
                continue;
            }
            let mut mean = vec![0f64; D];
            for m in 0..KPOOL {
                for i in 0..D {
                    mean[i] += f64::from(plane[(p * KPOOL + m) * D + i]);
                }
            }
            for v in &mut mean {
                *v /= KPOOL as f64;
            }
            let mut r = rms_gain(
                &mean,
                &kn.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
                EPS,
            );
            rope(&mut r, p * KPOOL, ROPE_DIMS, THETA);
            let (w, s) = max_abs_diff(&got[p * D..(p + 1) * D], &r);
            println!("pool_build: pos {pos} built pool {p} (128 lanes): max |gpu-ref| = {w:.3e} at row scale {s:.3e}");
            worst = worst.max(w);
            scale = scale.max(s);
        }
    }
    let bound = 2e-4 * scale;
    println!("pool_build: worst {worst:.3e} over 3 pools (bound {bound:.3e}, the range-reduced f32 trig)");
    assert!(worst <= bound, "pool_build exceeds its bound");
}

#[test]
fn q_prepare_matches_the_f64_reference() {
    let Some(vk) = load() else {
        return;
    };
    let nqh = 16usize;
    let mut rng = Lcg(0x5a17_c0de_0003);
    let raw: Vec<f32> = (0..nqh * D).map(|_| rng.unit() as f32).collect();
    let qn: Vec<f32> = (0..D).map(|_| 0.5 + rng.unit() as f32).collect();
    let pos = 13usize;
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let iq_b = unsafe { g.up_f32(&raw) };
    let qn_b = unsafe { g.up_f32(&qn) };
    let params_b = unsafe { g.up_u32(&[pos as u32]) };
    let step = unsafe {
        make_step_named(
            &g,
            &idx_q_prepare_bytes(nqh as u32, D as u32, EPS, ROPE_DIMS as u32, THETA as f32),
            &[iq_b, qn_b, params_b],
            1,
            1,
            "idx_q_prepare",
        )
    };
    let (rb, rp) = host_buf(&vk, nqh * D);
    let got = &run_and_read(&vk, &[step], &[(iq_b, rb, rp, nqh * D)])[0];
    let mut expect = Vec::with_capacity(nqh * D);
    for h in 0..nqh {
        let x: Vec<f64> = raw[h * D..(h + 1) * D]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let mut r = rms_gain(
            &x,
            &qn.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
            EPS,
        );
        rope(&mut r, pos, ROPE_DIMS, THETA);
        expect.extend(r);
    }
    let (worst, scale) = max_abs_diff(got, &expect);
    let bound = 2e-4 * scale;
    println!("q_prepare: max |gpu-ref| = {worst:.3e} at row scale {scale:.3e} (bound {bound:.3e})");
    assert!(worst <= bound, "q_prepare exceeds its bound");
}

#[test]
fn score_matches_the_f64_reference_over_the_complete_pools() {
    let Some(vk) = load() else {
        return;
    };
    let nqh = 16usize;
    let mut rng = Lcg(0x5a17_c0de_0004);
    let iq: Vec<f32> = (0..nqh * D).map(|_| rng.unit() as f32).collect();
    let pooled: Vec<f32> = (0..NB * D).map(|_| rng.unit() as f32).collect();
    let pos = 9usize; // (pos+1)/kpool = 2 complete pools
    let n_pool = (pos + 1) / KPOOL;
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let iq_b = unsafe { g.up_f32(&iq) };
    let pooled_b = unsafe { g.up_f32(&pooled) };
    let params_b = unsafe { g.up_u32(&[pos as u32]) };
    let scores_b = unsafe { g.up_f32(&vec![-13.0f32; NB]) };
    let step = unsafe {
        make_step_named(
            &g,
            &idx_score_bytes(nqh as u32, D as u32, KPOOL as u32),
            &[iq_b, pooled_b, params_b, scores_b],
            idx_score_groups(NB as u32),
            1,
            "idx_score",
        )
    };
    let (rb, rp) = host_buf(&vk, NB);
    let got = &run_and_read(&vk, &[step], &[(scores_b, rb, rp, NB)])[0];
    let mut worst = 0f64;
    for p in 0..NB {
        if p >= n_pool {
            assert_eq!(got[p], -13.0, "an incomplete pool scored");
            continue;
        }
        let mut s = 0f64;
        for h in 0..nqh {
            let dot: f64 = (0..D)
                .map(|i| f64::from(iq[h * D + i]) * f64::from(pooled[p * D + i]))
                .sum();
            s += dot.max(0.0);
        }
        s /= (D as f64).sqrt();
        worst = worst.max((f64::from(got[p]) - s).abs());
    }
    let scale: f64 = (0..NB).map(|p| got[p] as f64).fold(0.0, f64::max);
    let bound = 1e-5 * scale;
    println!("score: max |gpu-ref| = {worst:.3e} over {n_pool} complete pools (bound {bound:.3e})");
    assert!(worst <= bound, "score exceeds its bound");
}

/// One cut case: `pos + 1` positions scored per head from `scores` (head-shared), the pair
/// scan + fold run, and the kept lists read back against the reference cut — the top
/// `top_pools` of the COMPLETE pools by score descending, ties to the lower pool id, then the
/// tail pool when there is one — with the winners struck in the score buffer.
fn run_cut_case(vk: &Vk, nh: usize, top_pools: usize, pos: usize, scores: &[f32]) {
    let n_pool = (pos + 1) / KPOOL;
    let tail = (pos + 1) % KPOOL != 0;
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let scores_b = unsafe { g.up_f32(&scores) };
    let params_b = unsafe { g.up_u32(&[pos as u32]) };
    let kept_b = unsafe { g.up_u32(&vec![0xffff_ffffu32; nh * NB]) };
    let nkept_b = unsafe { g.up_u32(&vec![0xffff_ffffu32; nh]) };
    let pairf_b = unsafe { g.up_f32(&vec![0f32; 64]) };
    let pairu_b = unsafe { g.up_u32(&vec![0xffff_ffffu32; 65]) };
    let bufs = [scores_b, params_b, kept_b, nkept_b, pairf_b, pairu_b];
    let scan = unsafe {
        make_step_named(
            &g,
            &idx_pair_scan_bytes(nh as u32, NB as u32, top_pools as u32, KPOOL as u32),
            &bufs,
            1,
            1,
            "idx_pair_scan",
        )
    };
    let fold = unsafe {
        make_step_named(
            &g,
            &idx_pair_fold_bytes(nh as u32, NB as u32, top_pools as u32, KPOOL as u32),
            &bufs,
            1,
            1,
            "idx_pair_fold",
        )
    };
    let (rk, rkp) = host_buf(&vk, nh * NB);
    let (rn, rnp) = host_buf(&vk, nh);
    let (rs, rsp) = host_buf(&vk, NB);
    // the u32 readbacks ride the helper's f32 lanes: the same bytes, read back with to_bits
    let out = run_and_read(
        &vk,
        &[scan, fold],
        &[
            (kept_b, rk, rkp, nh * NB),
            (nkept_b, rn, rnp, nh),
            (scores_b, rs, rsp, NB),
        ],
    );
    let kept: Vec<u32> = out[0].iter().map(|v| v.to_bits()).collect();
    let nkept: Vec<u32> = out[1].iter().map(|v| v.to_bits()).collect();
    let struck = &out[2];
    // the reference cut: the top `top_pools` of the complete pools by score desc, ties to the
    // lower pool id, then the tail pool
    let mut order: Vec<usize> = (0..n_pool).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap()
            .then_with(|| a.cmp(&b))
    });
    let mut expect: Vec<usize> = order.into_iter().take(top_pools).collect();
    if tail && n_pool < NB {
        expect.push(n_pool);
    }
    let n_expect = expect.len() as u32;
    for h in 0..nh {
        assert_eq!(nkept[h], n_expect, "head {h}: nkept");
        let row = &kept[h * NB..h * NB + n_expect as usize];
        let got: Vec<usize> = row.iter().map(|&v| v as usize).collect();
        assert_eq!(
            got, expect,
            "head {h}: the kept list is not the reference cut"
        );
    }
    for p in 0..n_pool {
        let won = expect.contains(&p) && p != n_pool;
        if won {
            assert!(
                struck[p] <= -1e30,
                "pool {p} was not struck (score {})",
                struck[p]
            );
        } else {
            assert_eq!(struck[p], scores[p], "pool {p} was struck but not kept");
        }
    }
    println!(
        "cut: pos {pos}, n_pool {n_pool}, tail {tail}: kept {expect:?} head-shared across {nh} heads, {n_expect} each, winners struck"
    );
}

#[test]
fn cut_keeps_the_top_pools_head_shared_with_the_tail_and_strikes_the_winners() {
    let Some(vk) = load() else {
        return;
    };
    let (nh, top_pools) = (16usize, 8usize);
    let mut rng = Lcg(0x5a17_c0de_0005);
    // distinct scores with a few exact ties (whole numbers) so the lower-id tie rule is exercised
    let scores: Vec<f32> = (0..NB)
        .map(|i| {
            if i % 7 == 3 {
                1.0
            } else {
                ((rng.unit() * 50.0) as i32) as f32
            }
        })
        .collect();
    // 5 complete pools + a tail of 2 positions: n_pool = 5, tail pool 5 — `top_pools` 8 keeps
    // every complete pool, so this case exercises the strike and the tail, not the cut itself
    run_cut_case(&vk, nh, top_pools, 21, &scores);
}

/// THE STRICT CUT: fewer seats than complete pools, with ties across the cut line. Seven
/// complete pools scoring `[5, 7, 7, 1, 7, 0, 7]` for 3 seats: the three 7s tie exactly and
/// the lower pool ids win (`[1, 2, 4]`, not 6); the tail pool (7) is appended after them; every
/// non-winner keeps its score. The scan runs one lane (its documented `(1,1,1)` dispatch) over
/// all heads, so the head-shared form is measured too.
#[test]
fn the_strict_cut_resolves_ties_to_the_lower_pool_id_across_the_cut_line() {
    let Some(vk) = load() else {
        return;
    };
    let scores = [5.0f32, 7.0, 7.0, 1.0, 7.0, 0.0, 7.0, 2.0];
    // 7 complete pools + a tail of 2 positions (pos 29): n_pool = 7, tail pool 7; 3 seats
    run_cut_case(&vk, 16, 3, 29, &scores);
}

#[test]
fn binding_counts_match_the_documented_bindings() {
    // the runtime audit's floor: each ported module declares exactly the bindings its doc states
    let cases: [(&str, Vec<u8>, u32); 7] = [
        ("idx_key_append", idx_key_append_bytes(D as u32), 3),
        (
            "idx_pool_build",
            idx_pool_build_bytes(D as u32, KPOOL as u32, EPS, ROPE_DIMS as u32, THETA as f32),
            4,
        ),
        (
            "idx_q_prepare",
            idx_q_prepare_bytes(16, D as u32, EPS, ROPE_DIMS as u32, THETA as f32),
            3,
        ),
        ("idx_score", idx_score_bytes(16, D as u32, KPOOL as u32), 4),
        (
            "idx_pair_scan",
            idx_pair_scan_bytes(16, NB as u32, 8, KPOOL as u32),
            6,
        ),
        (
            "idx_pair_fold",
            idx_pair_fold_bytes(16, NB as u32, 8, KPOOL as u32),
            6,
        ),
        (
            "deltanet_rule_rb",
            apeiron::gpu::nn::deltanet_rule_rb_bytes(D as u32, 32, 16, (0, 2048, 4096)),
            7,
        ),
    ];
    for (name, code, declared) in &cases {
        let n = Vk::storage_binding_count(code);
        assert_eq!(
            n, *declared,
            "{name}: {n} storage-buffer bindings, {declared} documented"
        );
    }
    println!(
        "binding counts: {} modules match their documented bindings",
        cases.len()
    );
}
