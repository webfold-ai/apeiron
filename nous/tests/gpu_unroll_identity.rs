//! The `DEC_UNROLL` fold unroll must not change a logit: the whole-model decode row at `u = 1` and
//! `u = 2`, compared bit for bit on one device, Qwen2.5-0.5B-Q4_K_M.
//!
//! `dec_unroll` is a speed dial over `dp4a_chart_fold`'s block loop (two blocks per iteration),
//! and its contract is that the f32 sum stays in block order, so the row is the one the
//! one-at-a-time loop produces. This test is that contract on the device: two `GpuDecode`s, one
//! per arm, two tokens each, and the logit rows compared by `f32` bits (not by argmax - a
//! tolerance would hide exactly the reassociation the contract forbids).
//!
//! Measured: on the RTX 3060 the two rows are bit-identical (0 of 151936 logits differ) and both
//! sit 9.25e-2 relative to the CPU exact row. On llvmpipe (subgroup 8) the `u = 2` row is NaN
//! while `u = 1` is right (8.2e-2 against the same CPU row) - the UB that keeps the shipped
//! default at 1 (`nous/src/gpu/nn/attn/attn_dp4a.rs`). A device where this test fails is a
//! device where the unrolled path is wrong; do not widen it, fix the path.
//!
//! ```text
//! cargo test --release --locked -p nous --features gpu --test gpu_unroll_identity -- --ignored --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows gpu_prefill_match"
)]

use nous::engine::testdata::model_path;
use nous::engine::{Engine, KernelMode};
use nous::format::gguf::Gguf;
use nous::gpu::decode::GpuDecode;
use nous::gpu::simt::Carrier;
use nous::gpu::vulkan::*;

const CKPT: &str = "models/gguf/qwen05b-Q4_K_M.gguf";

/// FNV-1a over the row's `f32` bits: the arm's identity in one line of output.
fn row_hash(row: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in row {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f64::NEG_INFINITY), |(bi, bv), (k, &x)| {
            if x > bv {
                (k, x)
            } else {
                (bi, bv)
            }
        })
        .0
}

fn row_rel(cpu: &[f64], gpu: &[f64]) -> f64 {
    let denom = cpu.iter().fold(0f64, |m, v| m.max(v.abs()));
    let dmax = cpu.iter().zip(gpu).fold(0f64, |m, (a, b)| {
        let d = (a - b).abs();
        if d.is_nan() {
            f64::INFINITY
        } else {
            m.max(d)
        }
    });
    if denom > 0.0 {
        dmax / denom
    } else {
        0.0
    }
}

fn nonfinite(v: &[f64]) -> usize {
    v.iter().filter(|x| !x.is_finite()).count()
}

#[test]
#[ignore = "whole-model GPU run with a CPU reference: release, `--ignored`"]
fn the_fold_unroll_is_bit_identical() {
    let Some(path) = model_path(CKPT) else {
        println!("SKIP: model not found");
        return;
    };
    let Ok(vk) = (unsafe { Vk::load() }) else {
        println!("SKIP: No Vulkan device present");
        return;
    };
    println!("device: {}", vk.device_name);
    let gguf = Gguf::open(&path).expect("gguf open");
    let engine = Engine::open(&path).expect("engine open");
    let ids: [u32; 2] = [785, 7772];
    let toks: Vec<usize> = ids.iter().map(|&t| t as usize).collect();
    let mut st = engine.state(3).expect("cpu state");
    let mut cpurow = Vec::new();
    for &t in &ids {
        cpurow = engine
            .step_logits_state(&mut st, t, KernelMode::Exact)
            .expect("cpu logits");
    }
    let cpu: Vec<f64> = cpurow.iter().map(|&v| v as f64 / 4294967296.0).collect();
    println!("cpu argmax {}", argmax(&cpu));

    // `Vk` has no `Drop`; two whole-model devices is the count gpu_prefill_match documents as safe.
    let mut rows: Vec<(&str, Vec<f32>)> = Vec::new();
    for u in ["1", "2"] {
        std::env::set_var("DEC_UNROLL", u);
        let mut g = GpuDecode::new_with_prefill(&gguf, &engine.config, 64, Carrier::Q4, 8)
            .expect("GpuDecode::new_with_prefill");
        let mut row = Vec::new();
        for (pos, &t) in toks.iter().enumerate() {
            row = g.step(pos, t).to_vec();
        }
        let f: Vec<f64> = row.iter().map(|&v| v as f64).collect();
        println!(
            "DEC_UNROLL={u}: hash {:016x} argmax {} nonfinite {} rel {:.3e}",
            row_hash(&row),
            argmax(&f),
            nonfinite(&f),
            row_rel(&cpu, &f)
        );
        rows.push((u, row));
    }
    let (a, b) = (&rows[0].1, &rows[1].1);
    let diff = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert_eq!(
        diff,
        0,
        "the fold unroll changed {diff} of {} logits",
        a.len()
    );
}
