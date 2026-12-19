//! The serving chain's glue and moe fold forms (`gpu::nn::glue::attn_qgate_split_fold`,
//! `gpu::nn::glue::silu_mul_q_fold`, `gpu::nn::moe::silu_mul_q_slot_fold`, and the
//! `gate_sigmoid = true` arm of `gpu::nn::deltanet::deltanet_gate_norm_fold`) against the existing
//! modules and an f64 reference on the device — the parity cases the independent review of PR 81
//! (Orca item 578) asked for beside the delta-net ones, each pinning one of its two corrections:
//!
//! * `attn_qgate_split_fold` at `segs = 1` and `4`: `dst` and `gate[0..nh·hd]` BIT-IDENTICAL to
//!   `attn_qgate_split` on the same (reduced) rows, and the `2·nkv·hd` floats BEHIND the gate
//!   buffer untouched at a poison — the fold form used to store 0.0 there for every k/v lane;
//! * `silu_mul_q_fold` at `segs = 1` and `4`: xq, scales and xs bit-identical to `silu_mul_q`;
//! * `silu_mul_q_slot_fold`: at `segs = 1` over 3 slots bit-identical to `silu_mul_q_slot`; at
//!   `segs = 4` over 3 slots every slot bit-identical to `silu_mul_q` run on THAT slot's reduced
//!   row — the partial rows of slot `s` are at `(s·segs + r)·2·dff`, where the ported form
//!   addressed `(s + r)·2·dff` and read slot 1's row 0 onto slot 0's row 1;
//! * `deltanet_gate_norm_fold` with `gate_sigmoid = true` (qwen4exp's gate) within `1e-5` of an f64
//!   reference at `segs = 1` and `4`.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_glue_moe_folds -- --nocapture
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
    attn_qgate_split_bytes, attn_qgate_split_fold_bytes, deltanet_gate_norm_fold_bytes,
    deltanet_gate_norm_fold_module, deltanet_gate_norm_module, silu_mul_q_bytes,
    silu_mul_q_fold_bytes, silu_mul_q_slot_bytes, silu_mul_q_slot_fold_bytes,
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

/// Run one step over `inputs` (uploaded fresh) and return every BINDING's content as raw
/// f32-bit lanes; `alias[b]` names the input buffer binding `b` is bound to (two bindings may
/// name one buffer — the fused gate/up form's shape).
fn run_step(
    vk: &Vk,
    spv: &[u8],
    inputs: &[Vec<f32>],
    alias: &[usize],
    gx: u32,
    gy: u32,
) -> Vec<Vec<f32>> {
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let ups: Vec<Handle> = inputs.iter().map(|v| unsafe { g.up_f32(v) }).collect();
    let bufs: Vec<Handle> = alias.iter().map(|&a| ups[a]).collect();
    let step = unsafe { make_step_named(&g, spv, &bufs, gx, gy, "glue_moe_fold") };
    let backs: Vec<(Handle, *mut f32)> = alias
        .iter()
        .map(|&a| host_buf(vk, inputs[a].len()))
        .collect();
    let copies: Vec<(Handle, Handle, *mut f32, usize)> = bufs
        .iter()
        .zip(&backs)
        .zip(alias)
        .map(|((b, (hb, hp)), &a)| (*b, *hb, *hp, inputs[a].len()))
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

fn reduce_rows(x: &[f32], segs: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for i in 0..n {
        let mut acc = 0f32;
        for r in 0..segs {
            acc += x[r * n + i];
        }
        out[i] = acc;
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const QN: usize = NH * HD;
const KVN: usize = 2 * NKV * HD;
const DFF: usize = 1024;
const DPW: u32 = 8;
const POISON: f32 = 1.0e30;

/// A gate buffer of `nh·hd + 2·nkv·hd` floats with the k/v-length behind `nh·hd` at a poison:
/// after the split the first `nh·hd` carry the gate, the rest must still be the poison.
#[test]
fn qgate_split_fold_matches_the_split_and_stays_inside_the_gate_buffer() {
    let Some(vk) = load() else {
        return;
    };
    // the source row: q and gate interleaved per head, then k and v — `nh·2·hd + 2·nkv·hd`
    let m = 2 * QN + KVN;
    let n = QN + KVN;
    for segs in [1usize, 4] {
        let mut rng = Lcg(0x51a7_0000_0000 + segs as u64);
        let partials: Vec<f32> = (0..segs * m).map(|_| rng.unit() as f32).collect();
        let gate_poisoned = vec![POISON; QN + KVN];
        let fold = run_step(
            &vk,
            &attn_qgate_split_fold_bytes(NH as u32, NKV as u32, HD as u32, segs as u32),
            &[partials.clone(), vec![0f32; n], gate_poisoned.clone()],
            &[0, 1, 2],
            n as u32,
            1,
        );
        let reduced = reduce_rows(&partials, segs, m);
        let base = run_step(
            &vk,
            &attn_qgate_split_bytes(NH as u32, NKV as u32, HD as u32),
            &[reduced.clone(), vec![0f32; n], gate_poisoned.clone()],
            &[0, 1, 2],
            n as u32,
            1,
        );
        let dst_same = fold[1] == base[1];
        let gate_same = fold[2][..QN] == base[2][..QN];
        let at_poison = fold[2][QN..].iter().filter(|&&x| x == POISON).count();
        let zeroed = fold[2][QN..].iter().filter(|&&x| x == 0.0).count();
        println!(
            "qgate split fold segs={segs}: dst bit-identical to attn_qgate_split: {dst_same}; gate[0..nh·hd] bit-identical: {gate_same}; the {KVN} floats behind the gate buffer: {at_poison} at the poison, {zeroed} zeroed"
        );
        assert!(
            dst_same,
            "dst drifted from the existing split at segs={segs}"
        );
        assert!(
            gate_same,
            "the gate drifted from the existing split at segs={segs}"
        );
        assert_eq!(
            at_poison,
            KVN,
            "the fold form wrote {} floats past the nh·hd gate buffer at segs={segs}",
            KVN - at_poison
        );
    }
}

#[test]
fn silu_mul_q_fold_matches_the_existing_module() {
    let Some(vk) = load() else {
        return;
    };
    for segs in [1usize, 4] {
        let mut rng = Lcg(0x5b3c_0000_0000 + segs as u64);
        // the fused gate/up buffer: `segs` partial rows of 2·dff, g at [0, dff) and u at [dff, 2·dff)
        let gu: Vec<f32> = (0..segs * 2 * DFF)
            .map(|_| (0.5 * rng.unit()) as f32)
            .collect();
        let outs = vec![
            vec![0f32; DFF / 4],
            vec![0f32; DFF / 32],
            vec![0f32; DFF / 32],
        ];
        let fold = run_step(
            &vk,
            &silu_mul_q_fold_bytes(DFF as u32, DFF as u32, DPW, segs as u32),
            &[
                gu.clone(),
                gu.clone(),
                outs[0].clone(),
                outs[1].clone(),
                outs[2].clone(),
            ],
            &[0, 0, 2, 3, 4],
            1,
            1,
        );
        let reduced = reduce_rows(&gu, segs, 2 * DFF);
        let base = run_step(
            &vk,
            &silu_mul_q_bytes(DFF as u32, DFF as u32, DPW),
            &[
                reduced.clone(),
                reduced,
                outs[0].clone(),
                outs[1].clone(),
                outs[2].clone(),
            ],
            &[0, 0, 2, 3, 4],
            1,
            1,
        );
        let xq_same = bits(&fold[2]) == bits(&base[2]);
        let sc_same = fold[3] == base[3];
        let xs_same = fold[4] == base[4];
        println!(
            "silu_mul_q fold segs={segs}: xq words bit-identical: {xq_same}; scales: {sc_same}; xs: {xs_same}"
        );
        assert!(
            xq_same && sc_same && xs_same,
            "silu_mul_q fold drifted at segs={segs}"
        );
    }
}

#[test]
fn silu_mul_q_slot_fold_addresses_each_slots_partial_rows() {
    let Some(vk) = load() else {
        return;
    };
    const SLOTS: usize = 3;
    for segs in [1usize, 4] {
        let mut rng = Lcg(0x7c1d_0000_0000 + segs as u64);
        // per slot `segs` partial rows of 2·dff: slot s, row r at (s·segs + r)·2·dff
        let gu: Vec<f32> = (0..SLOTS * segs * 2 * DFF)
            .map(|_| (0.5 * rng.unit()) as f32)
            .collect();
        let xq = vec![0f32; SLOTS * DFF / 4];
        let sc = vec![0f32; SLOTS * DFF / 32];
        let xs_ = vec![0f32; SLOTS * DFF / 32];
        let fold = run_step(
            &vk,
            &silu_mul_q_slot_fold_bytes(DFF as u32, DPW, segs as u32),
            &[gu.clone(), gu.clone(), xq, sc, xs_],
            &[0, 0, 2, 3, 4],
            256,
            SLOTS as u32,
        );
        // the reference: the existing single-row module on each slot's reduced row
        let mut same = Vec::new();
        for s in 0..SLOTS {
            let rows: Vec<f32> = (0..segs)
                .flat_map(|r| {
                    let b = (s * segs + r) * 2 * DFF;
                    gu[b..b + 2 * DFF].to_vec()
                })
                .collect();
            let reduced = reduce_rows(&rows, segs, 2 * DFF);
            let base = run_step(
                &vk,
                &silu_mul_q_bytes(DFF as u32, DFF as u32, DPW),
                &[
                    reduced.clone(),
                    reduced,
                    vec![0f32; DFF / 4],
                    vec![0f32; DFF / 32],
                    vec![0f32; DFF / 32],
                ],
                &[0, 0, 2, 3, 4],
                1,
                1,
            );
            let xq_s = &fold[2][s * DFF / 4..(s + 1) * DFF / 4];
            let sc_s = &fold[3][s * DFF / 32..(s + 1) * DFF / 32];
            let xs_s = &fold[4][s * DFF / 32..(s + 1) * DFF / 32];
            let ok = bits(xq_s) == bits(&base[2]) && sc_s == &base[3][..] && xs_s == &base[4][..];
            println!(
                "silu_mul_q_slot fold segs={segs} slot {s}: xq/scales/xs bit-identical to silu_mul_q on the slot's reduced row: {ok}"
            );
            same.push(ok);
        }
        assert!(same.iter().all(|&x| x), "slot fold drifted at segs={segs}");
        if segs == 1 {
            // and the existing slot kernel, at its only segs, on the same buffer
            let base = run_step(
                &vk,
                &silu_mul_q_slot_bytes(DFF as u32, DPW),
                &[
                    gu.clone(),
                    gu.clone(),
                    vec![0f32; SLOTS * DFF / 4],
                    vec![0f32; SLOTS * DFF / 32],
                    vec![0f32; SLOTS * DFF / 32],
                ],
                &[0, 0, 2, 3, 4],
                1,
                SLOTS as u32,
            );
            let ok = bits(&base[2]) == bits(&fold[2]) && base[3] == fold[3] && base[4] == fold[4];
            println!("silu_mul_q_slot fold segs=1: bit-identical to the existing silu_mul_q_slot over {SLOTS} slots: {ok}");
            assert!(
                ok,
                "the slot fold at segs=1 drifted from the existing slot kernel"
            );
        }
    }
}

/// The f64 gated readout with the sigmoid gate: `o ← RMSNorm(o) · norm · sigmoid(z)`, per v-head.
fn gate_sigmoid_reference(o: &[f64], z: &[f64], gain: &[f64], hd: usize, eps: f64) -> Vec<f64> {
    let heads = o.len() / hd;
    let mut out = vec![0f64; o.len()];
    for h in 0..heads {
        let row = &o[h * hd..(h + 1) * hd];
        let ss: f64 = row.iter().map(|v| v * v).sum();
        let mean = ss / hd as f64 + eps;
        let inv = 1.0 / mean.sqrt();
        for j in 0..hd {
            let zz = z[h * hd + j];
            out[h * hd + j] = row[j] * inv * gain[j] * (1.0 / (1.0 + (-zz).exp()));
        }
    }
    out
}

#[test]
fn gate_norm_fold_sigmoid_arm_matches_the_f64_reference() {
    let Some(vk) = load() else {
        return;
    };
    let (hd, hv) = (HD, 32usize);
    let vd = hd * hv;
    for segs in [1usize, 4] {
        let mut rng = Lcg(0x9e5f_0000_0000 + segs as u64);
        let o: Vec<f64> = (0..vd).map(|_| rng.unit()).collect();
        let z: Vec<f64> = (0..segs * vd).map(|_| rng.unit()).collect();
        let gain: Vec<f64> = (0..hd).map(|_| 0.5 + rng.unit()).collect();
        let inputs = vec![
            o.iter().map(|&x| x as f32).collect(),
            z.iter().map(|&x| x as f32).collect(),
            gain.iter().map(|&x| x as f32).collect(),
        ];
        let fold = run_step(
            &vk,
            &deltanet_gate_norm_fold_bytes(hd as u32, hv as u32, 1e-6, true, segs as u32),
            &inputs,
            &[0, 1, 2],
            hv as u32,
            1,
        );
        let zr: Vec<f64> = (0..vd)
            .map(|i| (0..segs).map(|r| z[r * vd + i]).sum())
            .collect();
        let want = gate_sigmoid_reference(&o, &zr, &gain, hd, 1e-6);
        let mut worst = 0f64;
        let mut scale = 0f64;
        for i in 0..vd {
            worst = worst.max((f64::from(fold[0][i]) - want[i]).abs());
            scale = scale.max(want[i].abs());
        }
        println!(
            "gate_norm fold (gate_sigmoid = true) segs={segs}: worst |dev − f64| {worst:.3e} of scale {scale:.3e}"
        );
        assert!(
            worst <= 1e-5 * scale,
            "the sigmoid arm drifted at segs={segs}"
        );
        // and the module itself builds with the flag baked (no shader branch): both arms are
        // distinct instruction streams
        let a = deltanet_gate_norm_fold_module(hd as u32, hv as u32, 1e-6, true, segs as u32);
        let b = deltanet_gate_norm_fold_module(hd as u32, hv as u32, 1e-6, false, segs as u32);
        let c = deltanet_gate_norm_module(hd as u32, hv as u32, 1e-6);
        println!(
            "gate_norm fold segs={segs}: the sigmoid arm and the silu arm are distinct instruction streams: {}; the fold form is a different module from the existing one ({} vs {} words, output-identical at segs 1 by the delta-net forms test)",
            a != b,
            b.len(),
            c.len()
        );
        assert!(a != b, "the gate flag must be baked into the module");
    }
}
