//! The linear GEMMs (`gpu::nn::fwd::lin`, `gpu::nn::bwd::lin`) against the CPU exact engine and
//! against the face the device runs.
//!
//! **The face.** The KD port replaced the f32 register-tiled body with the cooperative-matrix bf16
//! face of `nous/src/gpu/spirv/coopmat_gemm.comp` (`-DOPF=1`): the operands are narrowed to bf16
//! once at the shared-tile store (`narrow()`) and the products are accumulated in f32
//! (`HMMA.16816.F32.BF16`, the NanoQuant reference's own chain). GLSL leaves `bfloat16_t`'s
//! rounding to the implementation — measured on the RTX 3060 it truncates toward zero — so the
//! face's operand carries a relative error of at most `2^-8`, and a product of two narrowed
//! operands at most `2·2^-8`. The bit-pattern contract of the f32 tiled body it replaced — "the
//! word must not change" — cannot survive that narrowing: a product of two f32 operands and a
//! product of the same operands narrowed to bf16 differ by up to `2·2^-8` relative, so a
//! bit-identity demand against the exact engine is unsatisfiable by construction, not by a defect.
//! Measured on the RTX 3060: the `1x1x1` forward output is the narrowed product bit for bit, and
//! the exact engine's `x·w` differs from it in the eighth decimal.
//!
//! **The two bounds** (both stated, both derived from the face's arithmetic, neither an
//! observation):
//!
//! - the face's own arithmetic: the device against a CPU reference that runs the same narrowed
//!   operands through the same f32 accumulation. The narrowing is the implementation's, so the
//!   reference takes it from the device: the probe ([`probe_narrowing`]) reads the device's own
//!   `1x1x1` words, whose two candidate narrowings differ. The two sums then differ only in the
//!   summation order — the MMA reduces a tile of `k` at a time, the host walks `k` ascending — so
//!   the difference is bounded by `k·2^-24` of the terms' absolute sum ([`order_bound`]).
//! - the exact engine: the device against the f32 operands, whose difference is the face's
//!   precision loss, bounded by `2·2^-8` of the terms' absolute sum ([`BF16_REL`]). The bound is
//!   stated against the terms' absolute sum, not against the value: a sum that cancels is bounded
//!   by its terms.
//!
//! Test `a` runs both comparisons at four small shapes and a 256-row slice of the production
//! shape; test `b` times the nine training-tape cells with `vkCmdWriteTimestamp2` around the
//! dispatch and reports GFLOP/s = 2·n·i·o/t; the paired replacement ratio over the
//! one-output-per-lane body it replaced is in the lane receipt, not here, because that body no
//! longer exists in the tree. The control
//! ([`the_face_bound_rejects_an_oracle_without_the_narrowing`]) runs on the host: without the
//! narrowing the "face" is the exact engine, and the device is outside the summation-order bound
//! against it, so the bound is not vacuous.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_linear_tiled -- --test-threads=1 --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_linear_fwd/gpu_linear_bwd tests"
)]

use nous::gpu::decode::{rec_step, GpuCtx, Step};
use nous::gpu::nn::fwd::linear_fwd_dispatch;
use nous::gpu::nn::{linear_bwd_input_dispatch, linear_bwd_weight_dispatch};
use nous::gpu::vulkan::*;

/// Fixed-seed LCG (Knuth's MMIX constants), uniform in `[-0.5, 0.5)`.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        (u - 0.5) as f32
    }
}

fn fill(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..len).map(|_| rng.unit()).collect()
}

/// The narrowing to nearest even, as `bfloat16_t` is specified.
fn bf16_rne(v: f32) -> f32 {
    let b = v.to_bits();
    let lo = b & 0xFFFF;
    let hi = b & 0xFFFF_0000;
    let rounded = if lo > 0x8000 || (lo == 0x8000 && (b & 0x0001_0000) != 0) {
        hi.wrapping_add(0x0001_0000)
    } else {
        hi
    };
    f32::from_bits(rounded)
}

/// The narrowing toward zero in magnitude — the other candidate, and the one this driver uses.
fn bf16_trunc(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0xFFFF_0000)
}

/// The bound the narrowing puts on one operand: the truncation's `2^-8` (the rounding to nearest
/// even's `2^-9` is inside it), so a product of two narrowed operands carries at most `2·2^-8`.
const BF16_REL: f64 = 2.0 / 256.0;

/// The bound a different summation order puts on two f32 sums of the same terms: `k` additions,
/// each rounding at `2^-24` of the partial sum, so at most `k·2^-24` of the absolute sum.
fn order_bound(k: usize) -> f64 {
    k as f64 * 2f64.powi(-24)
}

/// One linear product on the host, three ways: the exact engine's arithmetic (the f32 operands,
/// `acc = a.mul_add(b, acc)`, `k` ascending), the face's arithmetic (the same terms with the
/// operands narrowed by `narrow`) and the absolute sum of the terms — the scale both bounds are
/// stated against. `terms(out, k)` gives the two factors of the `k`-th term of the `out`-th
/// output. The forward's are `x[r·i+k]` and `w[c·i+k]`, the input adjoint's `dy[r·o+k]` and
/// `w[k·i+c]`, the weight adjoint's `dy[k·o+r]` and `x[k·i+c]`.
fn cpu_product(
    outs: usize,
    k: usize,
    narrow: fn(f32) -> f32,
    terms: impl Fn(usize, usize) -> (f32, f32),
) -> (Vec<f32>, Vec<f32>, Vec<f64>) {
    let mut exact = Vec::with_capacity(outs);
    let mut face = Vec::with_capacity(outs);
    let mut abs = Vec::with_capacity(outs);
    for out in 0..outs {
        let (mut ae, mut af, mut s) = (0.0f32, 0.0f32, 0.0f64);
        for kk in 0..k {
            let (a, b) = terms(out, kk);
            ae = a.mul_add(b, ae);
            af = narrow(a).mul_add(narrow(b), af);
            s += f64::from(a * b).abs();
        }
        exact.push(ae);
        face.push(af);
        abs.push(s);
    }
    (exact, face, abs)
}

/// The narrowing the device used, read from the device's own words. GLSL leaves `bfloat16_t`'s
/// rounding to the implementation: this driver truncates toward zero (measured on the RTX 3060),
/// another may round to nearest even. The two candidates differ on an operand whose low bits are
/// above the half, so the device's `1x1x1` words name the narrowing: the forward's and the input
/// adjoint's, whose activation operand is such an operand. The probe refuses when neither
/// candidate's words are the device's — a third rounding is then the finding.
fn probe_narrowing(
    got_fwd: &[f32],
    got_bwd: &[f32],
    x: &[f32],
    w: &[f32],
    dy: &[f32],
) -> (fn(f32) -> f32, &'static str) {
    for (cand, name) in [
        (bf16_rne as fn(f32) -> f32, "round to nearest even"),
        (bf16_trunc, "truncation toward zero"),
    ] {
        let f = cpu_product(1, 1, cand, |_, _| (x[0], w[0])).1[0];
        let b = cpu_product(1, 1, cand, |_, _| (dy[0], w[0])).1[0];
        if f.to_bits() == got_fwd[0].to_bits() && b.to_bits() == got_bwd[0].to_bits() {
            return (cand, name);
        }
    }
    panic!(
        "the device's 1x1x1 words match neither narrowing: the implementation rounds some other \
         way"
    );
}

/// Record `step` and copy its `count` f32 words back.
///
/// # Safety
/// Vulkan submission over caller-owned handles; `out` must hold `count` f32.
unsafe fn run(vk: &Vk, step: &Step, out: Handle, count: usize) -> Vec<f32> {
    let (rb, m) = vk
        .buffer(
            count as u64 * 4,
            BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .expect("readback buffer");
    // One-shot test work: one command buffer from the device pool, never freed (Orca item 662).
    let cb = vk.command_buffer();
    vk.begin(cb);
    rec_step(vk, cb, step);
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
        size: (count * 4) as u64,
    };
    (vk.copy_buffer)(cb, out, rb, 1, &region);
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
    let p = vk.map(m).cast::<f32>();
    std::slice::from_raw_parts(p, count).to_vec()
}

/// The device against the face's own arithmetic (the summation order's bound) and against the
/// exact engine (the face's precision loss: the bf16 operand bound). Both bounds are stated and
/// derived from the face's arithmetic.
fn assert_face(label: &str, got: &[f32], exact: &[f32], face: &[f32], abs: &[f64], k: usize) {
    let mut worst_order = 0.0f64;
    let mut worst_loss = 0.0f64;
    let mut at_order = 0usize;
    let mut at_loss = 0usize;
    for (j, (&g, (&e, (&f, &s)))) in got
        .iter()
        .zip(exact.iter().zip(face.iter().zip(abs.iter())))
        .enumerate()
    {
        let scale = s.max(f64::MIN_POSITIVE);
        let d_order = (f64::from(g) - f64::from(f)).abs() / scale;
        let d_loss = (f64::from(g) - f64::from(e)).abs() / scale;
        if d_order > worst_order {
            worst_order = d_order;
            at_order = j;
        }
        if d_loss > worst_loss {
            worst_loss = d_loss;
            at_loss = j;
        }
    }
    let order = order_bound(k);
    println!(
        "{label}: worst |device - face| {worst_order:.3e} of the terms' absolute sum (bound \
         {order:.3e}) at {at_order}; worst |device - exact| {worst_loss:.3e} (bound {BF16_REL:.3e}) \
         at {at_loss}"
    );
    assert!(
        worst_order <= order,
        "{label}: the device differs from the face's own arithmetic by {worst_order:.3e} of the \
         terms' absolute sum at {at_order}, over the summation-order bound {order:.3e}"
    );
    assert!(
        worst_loss <= BF16_REL,
        "{label}: the device differs from the exact engine by {worst_loss:.3e} of the terms' \
         absolute sum at {at_loss}, over the bf16 operand bound {BF16_REL:.3e}"
    );
}

/// The control: an oracle without the narrowing is the exact engine, and the device (which
/// narrows) is outside the summation-order bound against it — so the bound in [`assert_face`]
/// rejects that oracle, and the row is not vacuous.
#[test]
fn the_face_bound_rejects_an_oracle_without_the_narrowing() {
    let (n, i, o) = (17usize, 33usize, 17usize);
    let x = fill(n * i, 0x9e37_79b9_7f4a_7c15);
    let w = fill(o * i, 0x0123_4567_89ab_cdef);
    let (exact, face, abs) = cpu_product(n * o, i, bf16_trunc, |out, kk| {
        let (r, c) = (out / o, out % o);
        (x[r * i + kk], w[c * i + kk])
    });
    let mut worst = 0.0f64;
    for (&e, (&f, &s)) in exact.iter().zip(face.iter().zip(abs.iter())) {
        let d = (f64::from(e) - f64::from(f)).abs() / s.max(f64::MIN_POSITIVE);
        if d > worst {
            worst = d;
        }
    }
    assert!(
        worst > order_bound(i),
        "the narrowing's own difference {worst:.3e} is inside the summation-order bound — the \
         control would not fire"
    );
}

/// The device that ran, in the device's own words (Orca item 909 defect 3): read from the `Vk`
/// under test, never from `nvidia-smi`, which names the host's GPU whether or not it is the device.
fn gpu_identity(vk: &Vk) -> String {
    vk.identity()
}

#[test]
fn linear_gemm_words_identical() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", gpu_identity(&vk));
    let shapes = [
        ("1x1x1", 1usize, 1usize, 1usize),
        ("17x33x65", 17, 33, 65),
        ("100x129x47", 100, 129, 47),
        ("64x64x64", 64, 64, 64),
        ("prod-slice-256x1024x3584", 256, 1024, 3584),
    ];
    let mut narrow: Option<(fn(f32) -> f32, &'static str)> = None;
    for &(label, n, i, o) in &shapes {
        let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
        let x = fill(n * i, 0x9e37_79b9_7f4a_7c15);
        let w = fill(o * i, 0x0123_4567_89ab_cdef);
        let dy = fill(n * o, 0xfeed_face_dead_beef);

        // forward: y = x·Wᵀ
        let x_b = unsafe { g.up_f32(&x) };
        let w_b = unsafe { g.up_f32(&w) };
        let y_b = unsafe { g.dev(n * o * 4) };
        let step = unsafe { linear_fwd_dispatch(&g, x_b, w_b, y_b, n as u32, i as u32, o as u32) };
        let got_f = unsafe { run(&vk, &step, y_b, n * o) };

        // backward input adjoint: dx = dy·W
        let dy_b = unsafe { g.up_f32(&dy) };
        let dx_b = unsafe { g.dev(n * i * 4) };
        let step =
            unsafe { linear_bwd_input_dispatch(&g, dy_b, w_b, dx_b, n as u32, i as u32, o as u32) };
        let got_i = unsafe { run(&vk, &step, dx_b, n * i) };

        // backward weight adjoint: dW = dyᵀ·x
        let dw_b = unsafe { g.dev(o * i * 4) };
        let step = unsafe {
            linear_bwd_weight_dispatch(&g, dy_b, x_b, dw_b, n as u32, i as u32, o as u32)
        };
        let got_w = unsafe { run(&vk, &step, dw_b, o * i) };

        // The narrowing is the implementation's; the device's own `1x1x1` words name it.
        if narrow.is_none() {
            let (probed, name) = probe_narrowing(&got_f, &got_i, &x, &w, &dy);
            println!("{label}: the device's narrowing is {name}");
            narrow = Some((probed, name));
        }
        let (narrow, _) = narrow.expect("the narrowing was probed at the first shape");

        let (exact, face, abs) = cpu_product(n * o, i, narrow, |out, kk| {
            let (r, c) = (out / o, out % o);
            (x[r * i + kk], w[c * i + kk])
        });
        assert_face(&format!("fwd {label}"), &got_f, &exact, &face, &abs, i);

        let (exact, face, abs) = cpu_product(n * i, o, narrow, |out, kk| {
            let (r, c) = (out / i, out % i);
            (dy[r * o + kk], w[kk * i + c])
        });
        assert_face(&format!("bwd-in {label}"), &got_i, &exact, &face, &abs, o);

        let (exact, face, abs) = cpu_product(o * i, n, narrow, |out, kk| {
            let (r, c) = (out / i, out % i);
            (dy[kk * o + r], x[kk * i + c])
        });
        assert_face(&format!("bwd-w {label}"), &got_w, &exact, &face, &abs, n);
    }
}

/// The nine production cells: the three training-tape GEMMs at the three tape shapes.
const CELLS: [(&str, usize, usize, usize); 9] = [
    ("fwd", 2048, 1024, 3584),
    ("fwd", 2048, 3584, 1024),
    ("fwd", 2048, 2048, 1024),
    ("bwd-in", 2048, 1024, 3584),
    ("bwd-in", 2048, 3584, 1024),
    ("bwd-in", 2048, 2048, 1024),
    ("bwd-w", 2048, 1024, 3584),
    ("bwd-w", 2048, 3584, 1024),
    ("bwd-w", 2048, 2048, 1024),
];

#[test]
fn linear_gemm_timings() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!(
        "machine: device+driver [{}]; 5 runs after 3 warmup; device time = two \
         vkCmdWriteTimestamp2 around the dispatch; timestamp_period {} ns",
        gpu_identity(&vk),
        vk.timestamp_period
    );
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let pool = unsafe { vk.timestamp_pool(2) };
    // The largest cell needs every operand buffer of the three ops: x (2048·3584), w (3584²),
    // dy (2048·3584), y/dx (2048·3584), dw (3584²).
    let x = fill(2048 * 3584, 0x9e37_79b9_7f4a_7c15);
    let w = fill(3584 * 3584, 0x0123_4567_89ab_cdef);
    let dy = fill(2048 * 3584, 0xfeed_face_dead_beef);
    let x_b = unsafe { g.up_f32(&x) };
    let w_b = unsafe { g.up_f32(&w) };
    let dy_b = unsafe { g.up_f32(&dy) };
    let y_b = unsafe { g.dev(2048 * 3584 * 4) };
    let dw_b = unsafe { g.dev(3584 * 3584 * 4) };
    for &(op, n, i, o) in &CELLS {
        let (nu, iu, ou) = (n as u32, i as u32, o as u32);
        let step = unsafe {
            if op == "fwd" {
                linear_fwd_dispatch(&g, x_b, w_b, y_b, nu, iu, ou)
            } else if op == "bwd-in" {
                linear_bwd_input_dispatch(&g, dy_b, w_b, y_b, nu, iu, ou)
            } else {
                linear_bwd_weight_dispatch(&g, dy_b, x_b, dw_b, nu, iu, ou)
            }
        };
        for _ in 0..3 {
            unsafe { timed(&vk, &step, &pool) };
        }
        let mut t = Vec::with_capacity(5);
        for _ in 0..5 {
            t.push(unsafe { timed(&vk, &step, &pool) });
        }
        let (mean, sd) = mean_spread(&t);
        let flops = 2.0 * (n as f64) * (i as f64) * (o as f64);
        println!(
            "TIMING {op} ({n},{i},{o}): device mean {mean:.1} us sd {sd:.1} us (n {}); \
             {:.1} GFLOP/s",
            t.len(),
            flops / (mean * 1e-6) / 1e9
        );
        assert!(
            mean > 0.0 && flops / (mean * 1e-6) / 1e9 > 1000.0,
            "{op} ({n},{i},{o}): device time {mean} us gives under 1 TFLOP/s — the timed window \
             did not bracket the dispatch"
        );
    }
}

/// Device time in µs of one dispatch: two `vkCmdWriteTimestamp2` around the step.
///
/// # Safety
/// Vulkan submission over caller-owned handles.
unsafe fn timed(vk: &Vk, step: &Step, pool: &QueryPool) -> f64 {
    // Bounded test loop (3 + 5 per step): one command buffer from the device pool per iteration,
    // never freed (Orca item 662).
    let cb = vk.command_buffer();
    vk.begin(cb);
    vk.cmd_reset_timestamps(cb, pool);
    vk.cmd_write_timestamp(cb, pool, STAGE_ALL_COMMANDS, 0);
    rec_step(vk, cb, step);
    vk.cmd_write_timestamp(cb, pool, STAGE_ALL_COMMANDS, 1);
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
    let ts = vk.read_timestamps(pool);
    let ticks = ts[1].wrapping_sub(ts[0]) as f64;
    ticks * f64::from(vk.timestamp_period) / 1000.0
}

fn mean_spread(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}
