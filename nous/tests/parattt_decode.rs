//! The ParaTTT decode kernel (`gpu::nn::parattt_decode_module`) against the Q32.32 CPU definition
//! `numeric::parattt::recurrent_step`.
//!
//! One token, one launch, one workgroup per head. The device keeps f32; the CPU reference rounds
//! every product to Q32.32. Each GPU output is converted to Q32.32 by round-to-nearest and the
//! per-entry difference is bounded in Q32.32 units.
//!
//! ```text
//! cargo test --release --features gpu --test parattt_decode -- --nocapture
//! ```

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_swiglu/gpu_norm_backward tests"
)]

use nous::gpu::decode::{rec_step, GpuCtx};
use nous::gpu::nn::parattt_decode_dispatch;
use nous::gpu::vulkan::*;
use nous::numeric::parattt::{recurrent_step, ParaGeom, ParaState, ParaWeights, Readout, ONE};

/// Fixed-seed LCG (Knuth's MMIX constants), uniform in `[-b, b)`.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self, b: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        b * (2.0 * u - 1.0)
    }
}

fn to_q32(v: f32) -> i64 {
    let scaled = f64::from(v) * 4294967296.0;
    if scaled >= i64::MAX as f64 {
        i64::MAX
    } else if scaled <= i64::MIN as f64 {
        i64::MIN
    } else {
        scaled.round() as i64
    }
}

fn to_f32(v: i64) -> f32 {
    (v as f64 / 4294967296.0) as f32
}

#[test]
fn decode_kernel_matches_cpu() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", gpu_identity());
    let (dk, d, dv, heads) = (4usize, 3usize, 4usize, 1usize);
    let g = ParaGeom { dk, d, dv };
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    let w1: Vec<f32> = (0..d * dk).map(|_| rng.unit(0.5) as f32).collect();
    let b1: Vec<f32> = (0..d).map(|_| rng.unit(0.2) as f32).collect();
    let w2: Vec<f32> = (0..d * dv).map(|_| rng.unit(0.5) as f32).collect();
    let kk: Vec<f32> = (0..dk).map(|_| rng.unit(0.6) as f32).collect();
    let qq: Vec<f32> = (0..dk).map(|_| rng.unit(0.6) as f32).collect();
    let vv: Vec<f32> = (0..dv).map(|_| rng.unit(0.5) as f32).collect();
    let gain = vec![1.0f32; heads];
    let log_decay = vec![-0.05f32; heads];
    let lr_r = vec![0.5f32; heads];
    let lr_h = vec![0.5f32; heads];
    let s0 = vec![0.0f32; d * dv];
    let m0 = vec![0.0f32; dk * d];

    // The CPU definition on the same inputs.
    let q = |xs: &[f32]| xs.iter().map(|&x| to_q32(x)).collect::<Vec<_>>();
    let w = ParaWeights {
        w1: &q(&w1),
        b1: Some(&q(&b1)),
        w2: Some(&q(&w2)),
        gain: Some(ONE),
        readout: Readout::Centered,
    };
    let mut state = ParaState::zeros(g);
    let want = recurrent_step(
        g,
        &w,
        &mut state,
        &q(&qq),
        &q(&kk),
        &q(&vv),
        q(&log_decay)[0],
        q(&lr_r)[0],
        q(&lr_h)[0],
        true,
    )
    .expect("cpu step");

    // Device buffers, one per binding.
    let (gpu, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let up = |xs: &[f32]| unsafe { gpu.up_f32(xs) };
    let bufs = [
        up(&s0),
        up(&m0),
        up(&m0),
        up(&w1),
        up(&b1),
        up(&w2),
        up(&gain),
        up(&kk),
        up(&qq),
        up(&vv),
        up(&log_decay),
        up(&lr_r),
        up(&lr_h),
        unsafe { gpu.dev(dv * 4) },
    ];
    let step = unsafe {
        parattt_decode_dispatch(&gpu, &bufs, dk as u32, d as u32, dv as u32, heads as u32)
    };
    let cb = unsafe { vk.command_buffer() };
    let (rb, mem) = unsafe {
        vk.buffer(
            dv as u64 * 4,
            BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .expect("readback buffer")
    };
    unsafe {
        vk.begin(cb);
        rec_step(&vk, cb, &step);
        vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_TRANSFER,
            ACCESS_SHADER_WRITE,
            ACCESS_TRANSFER_READ,
        );
        let region = BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: dv as u64 * 4,
        };
        (vk.copy_buffer)(cb, bufs[13], rb, 1, &region);
        vk.barrier(
            cb,
            STAGE_TRANSFER,
            STAGE_HOST,
            ACCESS_TRANSFER_WRITE,
            ACCESS_HOST_READ,
        );
        assert_eq!((vk.end_cb)(cb), 0, "vkEndCommandBuffer");
        vk.submit_wait(cb);
    }
    let ptr = unsafe { vk.map(mem) }.cast::<f32>();
    let got: Vec<f32> = unsafe { std::slice::from_raw_parts(ptr, dv).to_vec() };
    assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
    let mut max = 0i128;
    for (&gv, &wv) in got.iter().zip(&want) {
        max = max.max((i128::from(to_q32(gv)) - i128::from(wv)).abs());
    }
    println!(
        "gpu {:?}\ncpu {:?}\nmax |gpu-cpu| = {max} Q32.32 units ({:.3e})",
        got,
        want.iter().map(|&x| to_f32(x)).collect::<Vec<_>>(),
        max as f64 / 4294967296.0
    );
    // The device is f32 and the reference Q32.32 with the same operation order; the bound is the
    // measured deviation with headroom.
    assert!(max <= 20_000, "decode deviation {max} Q32.32 units");
}

fn gpu_identity() -> String {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,driver_version", "--format=csv,noheader"])
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => String::from("(no nvidia-smi; Vulkan device as loaded)"),
    }
}

/// Decode throughput at the head geometry: the GPU kernel against the CPU step. Run in release
/// on the 3060: `cargo test --release --features gpu --test parattt_decode -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn decode_bench() {
    use std::time::Instant;
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", gpu_identity());
    let (dk, d, dv, heads) = (128usize, 128usize, 128usize, 8usize);
    let g = ParaGeom { dk, d, dv };
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    let w1: Vec<f32> = (0..d * dk).map(|_| rng.unit(0.05) as f32).collect();
    let b1: Vec<f32> = (0..d).map(|_| rng.unit(0.02) as f32).collect();
    let w2: Vec<f32> = (0..d * dv).map(|_| rng.unit(0.05) as f32).collect();
    let kk: Vec<f32> = (0..dk).map(|_| rng.unit(0.1) as f32).collect();
    let qq: Vec<f32> = (0..dk).map(|_| rng.unit(0.1) as f32).collect();
    let vv: Vec<f32> = (0..dv).map(|_| rng.unit(0.1) as f32).collect();
    let gain = vec![1.0f32; heads];
    let log_decay = vec![-0.001f32; heads];
    let lr_r = vec![0.3f32; heads];
    let lr_h = vec![0.3f32; heads];
    let s0 = vec![0.0f32; d * dv];
    let m0 = vec![0.0f32; dk * d];

    let (gpu, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let up = |xs: &[f32]| unsafe { gpu.up_f32(xs) };
    let bufs = [
        up(&s0),
        up(&m0),
        up(&m0),
        up(&w1),
        up(&b1),
        up(&w2),
        up(&gain),
        up(&kk),
        up(&qq),
        up(&vv),
        up(&log_decay),
        up(&lr_r),
        up(&lr_h),
        unsafe { gpu.dev(dv * 4) },
    ];
    let step = unsafe {
        parattt_decode_dispatch(&gpu, &bufs, dk as u32, d as u32, dv as u32, heads as u32)
    };
    let iters = 100u32;
    let cb = unsafe { vk.command_buffer() };
    // One submit per token: the decode latency.
    let mut latency = 0u128;
    unsafe { vk.begin(cb) };
    for _ in 0..iters {
        let now = Instant::now();
        unsafe { rec_step(&vk, cb, &step) };
        unsafe { vk.submit_wait(cb) };
        latency += now.elapsed().as_nanos();
        unsafe { vk.reset_cb(cb) };
        unsafe { vk.begin(cb) };
    }
    unsafe { assert_eq!((vk.end_cb)(cb), 0) };
    println!(
        "gpu decode, {heads} heads of {dk}x{d}x{dv}: {:.1} us/token, {:.0} tokens/s",
        latency as f64 / 1e3 / f64::from(iters),
        1e9 * f64::from(iters) / latency as f64
    );

    // The CPU step at the same geometry.
    let qq32: Vec<i64> = qq.iter().map(|&x| to_q32(x)).collect();
    let kq32: Vec<i64> = kk.iter().map(|&x| to_q32(x)).collect();
    let vq32: Vec<i64> = vv.iter().map(|&x| to_q32(x)).collect();
    let w = ParaWeights {
        w1: &w1.iter().map(|&x| to_q32(x)).collect::<Vec<_>>(),
        b1: Some(&b1.iter().map(|&x| to_q32(x)).collect::<Vec<_>>()),
        w2: Some(&w2.iter().map(|&x| to_q32(x)).collect::<Vec<_>>()),
        gain: Some(ONE),
        readout: Readout::Centered,
    };
    let mut st = ParaState::zeros(g);
    let cpu_iters = 200;
    let now = Instant::now();
    for _ in 0..cpu_iters {
        let _ = recurrent_step(
            g,
            &w,
            &mut st,
            &qq32,
            &kq32,
            &vq32,
            to_q32(-0.001),
            to_q32(0.3),
            to_q32(0.3),
            true,
        )
        .expect("cpu step");
    }
    let el = now.elapsed().as_nanos();
    println!(
        "cpu decode, {dk}x{d}x{dv}: {:.1} us/token, {:.0} tokens/s",
        el as f64 / 1e3 / f64::from(cpu_iters),
        1e9 * f64::from(cpu_iters) / el as f64
    );
}
