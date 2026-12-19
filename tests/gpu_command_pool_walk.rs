//! The command-buffer leak assertion (Orca item 662): some thousand steps of each hot apeiron
//! path that records command buffers, and the runtime's own counters read flat.
//!
//! Until item 662 `Vk::command_buffer` created a `VkCommandPool` per call and dropped the handle;
//! the item 579 lane's chain called it twice per attention layer every four positions and leaked
//! about 2.5 pools per position at 1-3 MB each. Two walks cover apeiron's own hot paths:
//!
//! - **decode**, the serving path: `GpuDecode::step` re-submits one recorded tape per position
//!   and `GpuDecode::new` is the only allocation. Runs on lavapipe.
//! - **trainer**, the training step: `Trainer::step` called the per-call form once per step until
//!   item 662 and now resets its own buffer. The layer's bf16 GEMM is a cooperative-matrix
//!   shader, which lavapipe advertises and its LLVM backend cannot compile (it aborts on
//!   `@cmat_construct`), so this walk skips on llvmpipe and runs on a hardware device.
//!
//! `Vk::command_pools_created` / `Vk::command_buffers_allocated` are incremented at the real
//! `vkCreateCommandPool` / `vkAllocateCommandBuffers` calls and are read after every step of both
//! walks, beside the device-local allocation level `Vk::allocation_bytes` (Orca item 578).
//! Controls: (1) one `reusable_command_buffer()` after each walk moves the buffer count by
//! exactly one, so a flat count means no allocation and not a dead counter; (2) restoring the
//! per-step `vk.command_buffer()` in `step_inner` turns the trainer walk red with the step count
//! (the mutation run is in the item's record).
//!
//! Steps per walk: `APEIRON_CMDPOOL_WALK_STEPS`, default 3000. Trainer shape: the layer-step
//! test's (`t4 i8 h8 v8 nh2 nkv1 hd8`), or the Qwen2.5-0.5B layer-0 shape with
//! `APEIRON_CMDPOOL_WALK_SHAPE=production`; the allocation count does not depend on the shape, the
//! wall clock does. Decode needs `models/gguf/qwen05b-Q4_K_M.gguf` under `APEIRON_MODELS` and skips
//! without it. RSS from `/proc/self/smaps_rollup` is printed before and after each walk and is not
//! asserted: it carries the driver's own lazy work, and the counters are the assertion. The
//! decoder loads its own context and its walk reads that context's counters.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_command_pool_walk -- --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_train_timeline test"
)]

use apeiron::engine::testdata::model_path;
use apeiron::engine::Engine;
use apeiron::format::gguf::Gguf;
use apeiron::gpu::decode::{GpuCtx, GpuDecode};
use apeiron::gpu::nn::train::{HostWeights, LayerCfg, Trainer};
use apeiron::gpu::simt::Carrier;
use apeiron::gpu::vulkan::*;
use std::time::Instant;

/// Default steps of each walk; `APEIRON_CMDPOOL_WALK_STEPS` overrides.
const DEFAULT_STEPS: usize = 3000;
/// Warm-up steps per walk, not counted: the driver's lazy work per pipeline lands here.
const WARM: usize = 16;
/// `sync_weights` after every fourth step, the cadence the chain's completion step used.
const SYNC_EVERY: usize = 4;
/// Fixed seed, the timeline test's.
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
/// The decode checkpoint, under `APEIRON_MODELS`.
const CHECKPOINT: &str = "models/gguf/qwen05b-Q4_K_M.gguf";

#[test]
fn walks_allocate_no_command_buffer() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    let n = steps();
    println!(
        "device: {}; walks of {n} steps after {WARM} warm-up each",
        vk.device_name
    );
    // `GpuDecode` loads its own context; its walk reads that context's counters.
    decode_walk(n);
    trainer_walk(&vk, n);
}

fn steps() -> usize {
    std::env::var("APEIRON_CMDPOOL_WALK_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|n: &usize| *n > 0)
        .unwrap_or(DEFAULT_STEPS)
}

/// The counters after a warm-up, and the flatness check run after every step: the two command
/// counters and the device-local allocation level ([`Vk::allocation_bytes`], Orca item 578).
struct Baseline {
    pools: u64,
    buffers: u64,
    alloc: u64,
}

impl Baseline {
    fn take(vk: &Vk, name: &'static str) -> Self {
        let b = Baseline {
            pools: vk.command_pools_created(),
            buffers: vk.command_buffers_allocated(),
            alloc: vk.allocation_bytes(),
        };
        assert_eq!(
            b.pools, 1,
            "{name}: the device owns exactly one command pool"
        );
        println!(
            "{name}: after warm-up pools {}, buffers {}, device-local bytes {}, RSS {}",
            b.pools,
            b.buffers,
            b.alloc,
            rss().map_or("n/a".to_string(), |r| r.to_string())
        );
        b
    }

    fn check(&self, vk: &Vk, name: &'static str, step: usize) {
        let pools = vk.command_pools_created();
        let buffers = vk.command_buffers_allocated();
        let alloc = vk.allocation_bytes();
        assert_eq!(
            pools, self.pools,
            "{name} step {step}: a command pool was created"
        );
        assert_eq!(
            buffers,
            self.buffers,
            "{name} step {step}: {} command buffers allocated since warm-up",
            buffers - self.buffers
        );
        assert_eq!(
            alloc, self.alloc,
            "{name} step {step}: a device-local buffer was allocated"
        );
    }

    /// Report, then the control: one allocation moves the buffer count by exactly one and no
    /// pool is created, so the flat counts above meant no allocation.
    fn finish(&self, vk: &Vk, name: &'static str, rss0: Option<u64>, wall_s: f64, n: usize) {
        let rss1 = rss();
        println!(
            "{name}: {n} steps in {:.0} µs ({:.1} µs/step); pools {} buffers {} flat since \
             warm-up; RSS {} -> {} bytes ({})",
            wall_s * 1e6,
            wall_s * 1e6 / n as f64,
            vk.command_pools_created(),
            vk.command_buffers_allocated(),
            rss0.map_or("n/a".to_string(), |r| r.to_string()),
            rss1.map_or("n/a".to_string(), |r| r.to_string()),
            match (rss0, rss1) {
                (Some(a), Some(b)) => format!("{:+}", b as i64 - a as i64),
                _ => "n/a".to_string(),
            },
        );
        let extra = unsafe { vk.reusable_command_buffer() };
        std::hint::black_box(extra);
        assert_eq!(
            vk.command_buffers_allocated(),
            self.buffers + 1,
            "{name}: one allocation did not move the buffer count by one"
        );
        assert_eq!(vk.command_pools_created(), 1, "{name}: a second pool");
    }
}

/// The serving path: `GpuDecode::step` over `n` positions after `WARM`, greedy tokens, the
/// counters checked after each. The decoder loads its own `Vk`; the counters are its.
fn decode_walk(n: usize) {
    let Some(checkpoint) = model_path(CHECKPOINT) else {
        println!("SKIP decode walk: {CHECKPOINT} not found (set APEIRON_MODELS)");
        return;
    };
    let gguf = Gguf::open(&checkpoint).expect("gguf open");
    let engine = Engine::open(&checkpoint).expect("engine open");
    let tmax = (WARM + n + 64) as u32;
    let t0 = Instant::now();
    let mut d = GpuDecode::new(&gguf, &engine.config, tmax, Carrier::Q4).expect("GpuDecode::new");
    println!(
        "decode: GpuDecode::new {:.2} s, {} dispatches per token, {} command buffers in setup",
        t0.elapsed().as_secs_f64(),
        d.n_disp,
        d.vk().command_buffers_allocated()
    );
    let mut pos = 0usize;
    let mut tok = 1usize;
    for _ in 0..WARM {
        d.step(pos, tok);
        tok = d.last_argmax();
        pos += 1;
    }
    let base = Baseline::take(d.vk(), "decode");
    let rss0 = rss();
    let t0 = Instant::now();
    for s in 0..n {
        d.step(pos, tok);
        tok = d.last_argmax();
        pos += 1;
        base.check(d.vk(), "decode", s);
        if s % 1000 == 999 {
            println!(
                "decode: {} steps, {:.1} ms/step so far",
                s + 1,
                t0.elapsed().as_secs_f64() * 1e3 / (s + 1) as f64
            );
        }
    }
    base.finish(d.vk(), "decode", rss0, t0.elapsed().as_secs_f64(), n);
}

/// The training step: `Trainer::step`, `sync_weights` every fourth, the counters checked after
/// each. Skips on llvmpipe: its LLVM backend aborts on the layer's cooperative-matrix GEMM.
fn trainer_walk(vk: &Vk, n: usize) {
    if vk.device_name.starts_with("llvmpipe") {
        println!(
            "SKIP trainer walk: {} advertises VK_KHR_cooperative_matrix but cannot compile the \
             layer's bf16 GEMM (@cmat_construct)",
            vk.device_name
        );
        return;
    }
    let cfg = match std::env::var("APEIRON_CMDPOOL_WALK_SHAPE").as_deref() {
        Ok("production") => LayerCfg::new(64, 896, 4864, 64, 14, 2, 64),
        _ => LayerCfg::new(4, 8, 8, 8, 2, 1, 8),
    }
    .expect("layer cfg");
    println!(
        "trainer: shape t{} i{} h{} v{} nh{} nkv{} hd{}",
        cfg.t, cfg.i, cfg.h, cfg.v, cfg.nh, cfg.nkv, cfg.hd
    );
    let mut rng = Lcg(SEED);
    let x: Vec<f32> = (0..cfg.t as usize * cfg.i as usize)
        .map(|_| to_f32(real_to_q32(rng.unit())))
        .collect();
    let zt: Vec<f32> = (0..cfg.t as usize * cfg.v as usize)
        .map(|_| to_f32(real_to_q32(rng.unit())))
        .collect();
    let hw = HostWeights::lcg(&cfg, SEED);
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let mut trainer = Trainer::new(&g, cfg, &hw);
    trainer.set_batch(&x, &zt);

    for _ in 0..WARM {
        trainer.step(&g);
        trainer.sync_weights(&g);
    }
    let base = Baseline::take(vk, "trainer");
    let rss0 = rss();
    let t0 = Instant::now();
    for s in 0..n {
        trainer.step(&g);
        if s % SYNC_EVERY == SYNC_EVERY - 1 {
            trainer.sync_weights(&g);
        }
        base.check(vk, "trainer", s);
        if s % 1000 == 999 {
            println!(
                "trainer: {} steps, {:.1} ms/step so far",
                s + 1,
                t0.elapsed().as_secs_f64() * 1e3 / (s + 1) as f64
            );
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let loss = trainer.loss();
    assert!(
        loss.is_finite() && loss >= -1e-4,
        "loss {loss} is not finite non-negative"
    );
    println!("trainer: loss after the walk {loss:.6}");
    base.finish(vk, "trainer", rss0, wall, n);
}

/// Resident bytes of this process from `/proc/self/smaps_rollup` (`Rss:`, kB); `None` off Linux
/// or when the file is absent.
fn rss() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/smaps_rollup").ok()?;
    let line = text.lines().find(|l| l.starts_with("Rss:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// Fixed-seed LCG (Knuth's MMIX constants), uniform in `[-0.5, 0.5)` — `HostWeights::lcg`'s stream.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        u - 0.5
    }
}

fn real_to_q32(v: f64) -> i64 {
    (v * 4_294_967_296.0).round() as i64
}

fn to_f32(v: i64) -> f32 {
    (v as f64 / 4_294_967_296.0) as f32
}
