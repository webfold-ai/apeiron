//! The serving chain's delta-net forms (`gpu::nn::deltanet::*_fold`, `deltanet_rule_rb`, ported for
//! Orca item 578) against the existing modules and an f64 reference on the device:
//!
//! * the split-K FOLD forms at `segs = 1` are BIT-IDENTICAL to the existing modules (they read row
//!   0 only — the port's additivity, measured);
//! * the fold forms at `segs = 4` are BIT-IDENTICAL to the existing modules run on the partial rows
//!   summed in ascending order (the F32 reduce's order — the fold is that launch's replacement);
//! * the ROW-BLOCK rule equals the existing per-row rule kernel on the same state (the dot
//!   groupings differ: a stated bound, measured) and both equal an f64 reference of the recurrence
//!   `M *= exp(g); d = (v − Mᵀk)·β; M += d·kᵀ; o = Mᵀq/√hd`.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_deltanet_forms -- --nocapture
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
    deltanet_conv_silu_bytes, deltanet_conv_silu_fold_bytes, deltanet_gate_norm_bytes,
    deltanet_gate_norm_fold_bytes, deltanet_gk_bytes, deltanet_gk_fold_bytes, deltanet_rule_bytes,
    deltanet_rule_rb_bytes, deltanet_rule_row_blocks,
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

const HD: usize = 128;
const HV: usize = 32;
const HK: usize = 16;
const KD: usize = HK * HD;
const VD: usize = HV * HD;
const CD: usize = (HK * 2 + HV) * HD;
const D_CONV: u32 = 4;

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

/// Run one step over `bufs` (uploaded fresh from `inputs`) and return every buffer's content.
fn run_step(vk: &Vk, spv: &[u8], inputs: &[Vec<f32>], gx: u32, gy: u32) -> Vec<Vec<f32>> {
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let bufs: Vec<Handle> = inputs.iter().map(|v| unsafe { g.up_f32(v) }).collect();
    let step = unsafe { make_step_named(&g, spv, &bufs, gx, gy, "deltanet_form") };
    let backs: Vec<(Handle, *mut f32)> = inputs.iter().map(|v| host_buf(vk, v.len())).collect();
    let copies: Vec<(Handle, Handle, *mut f32, usize)> = bufs
        .iter()
        .zip(&backs)
        .zip(inputs)
        .map(|((b, (hb, hp)), v)| (*b, *hb, *hp, v.len()))
        .collect();
    // One-shot test work: one command buffer from the device pool, never freed (Orca item 662).
    let cb = unsafe { vk.command_buffer() };
    unsafe {
        vk.begin(cb);
        rec_step(vk, cb, &step);
        vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_TRANSFER,
            ACCESS_SHADER_WRITE,
            ACCESS_TRANSFER_READ,
        );
        for (src, dst, _, n) in &copies {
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

fn max_abs(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut worst = 0f64;
    let mut scale = 0f64;
    for (x, y) in a.iter().zip(b) {
        worst = worst.max((f64::from(*x) - f64::from(*y)).abs());
        scale = scale.max(f64::from(*y).abs());
    }
    (worst, scale)
}

/// The conv's inputs: `segs` partial rows of `qkv`, the weights, the state, an output row.
fn conv_inputs(segs: usize, rng: &mut Lcg) -> Vec<Vec<f32>> {
    vec![
        (0..segs * CD).map(|_| rng.unit() as f32).collect(),
        (0..CD * D_CONV as usize)
            .map(|_| rng.unit() as f32)
            .collect(),
        (0..CD * (D_CONV as usize - 1))
            .map(|_| rng.unit() as f32)
            .collect(),
        vec![0f32; CD],
    ]
}

/// Sum `segs` partial rows into row 0, ascending — the F32 reduce's order.
fn reduce_rows(x: &[f32], segs: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for i in 0..n {
        let mut acc = 0f32;
        for s in 0..segs {
            acc += x[s * n + i];
        }
        out[i] = acc;
    }
    out
}

#[test]
fn conv_silu_fold_matches_the_existing_module() {
    let Some(vk) = load() else {
        return;
    };
    for segs in [1usize, 4] {
        let mut rng = Lcg(0xd07_0000_0000 + segs as u64);
        let inputs = conv_inputs(segs, &mut rng);
        let fold = run_step(
            &vk,
            &deltanet_conv_silu_fold_bytes(CD as u32, D_CONV, segs as u32),
            &inputs,
            (CD as u32).div_ceil(64),
            1,
        );
        let mut reduced = inputs.clone();
        reduced[0] = reduce_rows(&inputs[0], segs, CD);
        let base = run_step(
            &vk,
            &deltanet_conv_silu_bytes(CD as u32, D_CONV),
            &reduced,
            (CD as u32).div_ceil(64),
            1,
        );
        let same_y = fold[3] == base[3];
        let same_state = fold[2] == base[2];
        println!("conv_silu fold segs={segs}: y bit-identical to the existing module on the reduced row: {same_y}; state: {same_state}");
        assert!(
            same_y && same_state,
            "conv_silu fold segs={segs} drifted from the existing module"
        );
    }
}

#[test]
fn gk_fold_matches_the_existing_module() {
    let Some(vk) = load() else {
        return;
    };
    for segs in [1usize, 4] {
        let mut rng = Lcg(0x60a_0000_0000 + segs as u64);
        let inputs = vec![
            (0..segs * HV).map(|_| rng.unit() as f32).collect(),
            (0..segs * HV).map(|_| 2.0 * rng.unit() as f32).collect(),
            (0..HV).map(|_| rng.unit() as f32).collect(),
            (0..HV).map(|_| rng.unit() as f32).collect(),
        ];
        let fold = run_step(
            &vk,
            &deltanet_gk_fold_bytes(HV as u32, segs as u32),
            &inputs,
            HV as u32,
            1,
        );
        let mut reduced = inputs.clone();
        reduced[0] = reduce_rows(&inputs[0], segs, HV);
        reduced[1] = reduce_rows(&inputs[1], segs, HV);
        let base = run_step(&vk, &deltanet_gk_bytes(HV as u32), &reduced, HV as u32, 1);
        // row 0 carries the folded beta and log-decay; the partial rows behind it are the input's
        let same = fold[0][..HV] == base[0][..] && fold[1][..HV] == base[1][..];
        println!("gk fold segs={segs}: beta and log-decay bit-identical to the existing module on the reduced rows: {same}");
        assert!(same, "gk fold segs={segs} drifted from the existing module");
    }
}

#[test]
fn gate_norm_fold_matches_the_existing_module() {
    let Some(vk) = load() else {
        return;
    };
    for segs in [1usize, 4] {
        let mut rng = Lcg(0x6a7e_0000_0000 + segs as u64);
        let inputs = vec![
            (0..VD).map(|_| rng.unit() as f32).collect(),
            (0..segs * VD).map(|_| rng.unit() as f32).collect(),
            (0..HD).map(|_| 0.5 + rng.unit() as f32).collect(),
        ];
        // the existing module is the silu-gated readout: gate_sigmoid = false
        let fold = run_step(
            &vk,
            &deltanet_gate_norm_fold_bytes(HD as u32, HV as u32, 1e-6, false, segs as u32),
            &inputs,
            HV as u32,
            1,
        );
        let mut reduced = inputs.clone();
        reduced[1] = reduce_rows(&inputs[1], segs, VD);
        let base = run_step(
            &vk,
            &deltanet_gate_norm_bytes(HD as u32, HV as u32, 1e-6),
            &reduced,
            HV as u32,
            1,
        );
        let same = fold[0] == base[0];
        println!("gate_norm fold segs={segs}: the gated readout bit-identical to the existing module on the reduced row: {same}");
        assert!(
            same,
            "gate_norm fold segs={segs} drifted from the existing module"
        );
    }
}

/// The f64 recurrence, per v-head `h` with k-head `kh = h % HK`: `M[j][:] *= exp(g)`,
/// `d[j] = (v[j] − M[j]·k)·β`, `M[j] += d[j]·k`, `o[j] = M[j]·q/√hd`.
fn rule_reference(
    m: &[f32],
    k: &[f32],
    q: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut m2 = m.iter().map(|x| f64::from(*x)).collect::<Vec<_>>();
    let mut o = vec![0f64; HV * HD];
    for h in 0..HV {
        let kh = h % HK;
        let kk: Vec<f64> = k[kh * HD..(kh + 1) * HD]
            .iter()
            .map(|x| f64::from(*x))
            .collect();
        let qq: Vec<f64> = q[kh * HD..(kh + 1) * HD]
            .iter()
            .map(|x| f64::from(*x))
            .collect();
        let decay = f64::exp(f64::from(g[h]));
        let b = f64::from(beta[h]);
        for j in 0..HD {
            let row = &mut m2[h * HD * HD + j * HD..h * HD * HD + (j + 1) * HD];
            for x in row.iter_mut() {
                *x *= decay;
            }
            let dot_k: f64 = row.iter().zip(&kk).map(|(a, c)| a * c).sum();
            let d = (f64::from(v[h * HD + j]) - dot_k) * b;
            for (x, c) in row.iter_mut().zip(&kk) {
                *x += d * c;
            }
            o[h * HD + j] =
                row.iter().zip(&qq).map(|(a, c)| a * c).sum::<f64>() / (HD as f64).sqrt();
        }
    }
    (
        o.iter().map(|x| *x as f32).collect(),
        m2.iter().map(|x| *x as f32).collect(),
    )
}

#[test]
fn row_block_rule_matches_the_per_row_rule_and_the_f64_reference() {
    let Some(vk) = load() else {
        return;
    };
    let mut rng = Lcg(0x4ec0_5e1f_0001);
    let m: Vec<f32> = (0..HV * HD * HD)
        .map(|_| 0.25 * rng.unit() as f32)
        .collect();
    let inputs = vec![
        m.clone(),
        (0..KD).map(|_| rng.unit() as f32).collect(),
        (0..KD).map(|_| rng.unit() as f32).collect(),
        (0..VD).map(|_| rng.unit() as f32).collect(),
        (0..HV)
            .map(|i| -2.0 * (i as f32 + 1.0) / HV as f32)
            .collect(), // log-decays in [-2, 0)
        (0..HV).map(|_| 0.5 + 0.5 * rng.unit() as f32).collect(),
        vec![0f32; VD],
    ];
    assert_eq!(inputs[4].len(), HV, "the log-decay vector");
    let per_row = run_step(
        &vk,
        &deltanet_rule_bytes(HD as u32, HV as u32, HK as u32, (0, 0, 0)),
        &inputs,
        1,
        HV as u32,
    );
    let blocks = deltanet_rule_row_blocks(HD as u32);
    println!("row-block rule: {blocks} row blocks × {HV} v-heads workgroups of 256 lanes");
    let row_block = run_step(
        &vk,
        &deltanet_rule_rb_bytes(HD as u32, HV as u32, HK as u32, (0, 0, 0)),
        &inputs,
        blocks,
        HV as u32,
    );
    let (ref_o, ref_m) = rule_reference(
        &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5],
    );
    let (d_o, s_o) = max_abs(&row_block[6], &per_row[6]);
    let (d_m, s_m) = max_abs(&row_block[0], &per_row[0]);
    let bound = 2e-5;
    println!(
        "row-block vs per-row rule: o max |Δ| = {d_o:.3e} (scale {s_o:.3e}, bound {:.1e}·scale), M' max |Δ| = {d_m:.3e} (scale {s_m:.3e})",
        bound
    );
    assert!(
        d_o <= bound * s_o,
        "the row-block readout drifted from the per-row rule"
    );
    assert!(
        d_m <= bound * s_m,
        "the row-block state drifted from the per-row rule"
    );
    for (label, o, m_out) in [
        ("per-row", &per_row[6], &per_row[0]),
        ("row-block", &row_block[6], &row_block[0]),
    ] {
        let (d_ro, s_ro) = max_abs(o, &ref_o);
        let (d_rm, s_rm) = max_abs(m_out, &ref_m);
        let rb = 5e-5;
        println!("{label} vs f64 reference: o max |Δ| = {d_ro:.3e} (scale {s_ro:.3e}), M' max |Δ| = {d_rm:.3e} (scale {s_rm:.3e}; bound {rb:.1e}·scale)");
        assert!(
            d_ro <= rb * s_ro && d_rm <= rb * s_rm,
            "{label} rule drifted from the f64 reference"
        );
    }
}
