//! The `DEC_UNROLL` fold unroll must not change a logit: the whole-model decode row at `u = 1` and
//! `u = 2`, compared bit for bit on one device, Qwen2.5-0.5B-Q4_K_M.
//!
//! `dec_unroll` is a speed dial over `dp4a_chart_fold`'s block loop (two blocks per iteration),
//! and its contract is that the f32 sum stays in block order, so the row is the one the
//! one-at-a-time loop produces. This test is that contract on the device: two `GpuDecode`s, one
//! per arm, two tokens each, and the logit rows compared by `f32` bits (not by argmax - a
//! tolerance would hide exactly the reassociation the contract forbids). `u = 2` must also be
//! finite: a NaN row is an out-of-bounds read, not a reassociation.
//!
//! Two window shapes run: the engine's default split, and `DEC_SPLITK=8192`, where a split-K
//! segment is EMPTY at the 0.5B (16 segments over 28 blocks, 2 blocks each: the last two segments
//! start past block 28). The unrolled loop once took its chunk count from a host-side span rather
//! than from `bound_blk`, so on the empty segments it read blocks 28..32 past the weight, `dm` and
//! shared chart buffers - NaN on llvmpipe, Orca item 713. The second shape runs in a child
//! process because `Vk` has no `Drop` and four whole-model devices in one process crash or hang.
//!
//! Measured, `u = 1` against `u = 2` (0 of 151936 logits differ in every row):
//!
//! | device | split | hash | relative to the CPU exact row |
//! |---|---|---|---|
//! | llvmpipe (LLVM 20.1.2, `DEC_PDL=0`) | default | `221d701a542460fa` | 8.178e-2 |
//! | llvmpipe | `DEC_SPLITK=8192` | `a1d6962c22e7ef2a` | 8.526e-2 |
//! | RTX 3060 | default | `bda7fd9417fafb80` | 9.250e-2 |
//! | RTX 3060 | `DEC_SPLITK=8192` | `d80237d894020d80` | 1.020e-1 |
//!
//! A device where this test fails is a device where the unrolled path is wrong; do not widen
//! it, fix the path.
//!
//! ```text
//! cargo test --release --locked -p nous --features gpu --test gpu_unroll_identity -- --ignored --nocapture --test-threads=1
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

/// One window shape: `u = 1` against `u = 2`, two whole-model devices, bit for bit.
///
/// `splitk` is a `DEC_SPLITK` override, `None` the engine's default. The 8192 shape is the one
/// that makes a split-K segment empty: at the 0.5B's `m = 896`, `segs` is 16 and the block count 28,
/// so the last segments start past block 28 while the window length is a whole 2. A loop that
/// derives its chunk count from anything but `bound_blk` reads blocks 28..32 there.
fn run_pair(splitk: Option<&str>) {
    match splitk {
        Some(v) => std::env::set_var("DEC_SPLITK", v),
        None => std::env::remove_var("DEC_SPLITK"),
    }
    let Some(path) = model_path(CKPT) else {
        println!("SKIP: model not found");
        return;
    };
    let Ok(vk) = (unsafe { Vk::load() }) else {
        println!("SKIP: No Vulkan device present");
        return;
    };
    println!(
        "device: {} DEC_SPLITK={}",
        vk.device_name,
        splitk.unwrap_or("default")
    );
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
    let bad = b.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(
        bad,
        0,
        "the fold unroll at DEC_SPLITK={:?} produced {bad} non-finite logits",
        splitk.unwrap_or("default")
    );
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

/// The default split and the inexact-window split, each in its own process: `Vk` has no `Drop`,
/// so a process holds its two devices until exit, and four whole-model devices in one process
/// crashes or hangs (`gpu_prefill_match`). The second shape re-runs this test with
/// `UNROLL_SPLITK=8192`.
#[test]
#[ignore = "whole-model GPU run with a CPU reference: release, `--ignored`"]
fn the_fold_unroll_is_bit_identical() {
    match std::env::var("UNROLL_SPLITK") {
        Ok(v) => run_pair(Some(&v)),
        Err(_) => {
            run_pair(None);
            let status = std::process::Command::new(std::env::current_exe().expect("current_exe"))
                .args([
                    "the_fold_unroll_is_bit_identical",
                    "--exact",
                    "--ignored",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env("UNROLL_SPLITK", "8192")
                .status()
                .expect("re-run with the inexact split-K window");
            assert!(status.success(), "the inexact split-K window arm failed");
        }
    }
}
