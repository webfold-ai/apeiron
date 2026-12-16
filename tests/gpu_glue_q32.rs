#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "parity test; lint profile follows the gpu_dp4a_pq2/gpu_fwht_fixed tests"
)]
//! **The Q32.32 glue and the two-pass residual quantizer against their CPU references.**
//!
//! * `f32_to_q32` / `q32_to_f32` on the device against `engine::num`'s own conversions
//!   ([`apeiron::gpu::nn::word_f32_to_q32`], [`apeiron::gpu::nn::word_q32_to_f32`]), including the
//!   refusal classes (`NonFinite`, `OutOfRange`) and the `i64` boundary words.
//! * the residual quantizer's two charts on a 64-block (k = 8192) fixture: the per-32 scales
//!   against the CPU reference, and the two-pass reconstruction error against the one-pass chart
//!   (the item-523 lane's 1.8e-2 one-pass / 3.2e-4 two-pass class).
//! * the two-pass GEMV form against the exact PQ2 fold over the DEVICE's own two-pass
//!   reconstruction, so the fold is checked independently of the quantizer's last-bit rounding.
//!
//! The 64-block fixture is generated here (the deterministic LCG of `gpu_dp4a_pq2.rs`): the
//! item-523 lane's on-box fixture path was not available in this workspace, so the shape and the
//! chart layout are the same and the provenance is stated rather than implied.
//!
//! One thing this test deliberately does NOT assert is exact code equality between the device
//! chart and the CPU reference at a division boundary. The kernel splits `v/sx` with `OpFDiv`,
//! whose Vulkan precision is a few ulp, and a quotient within an ulp of a half-integer can round
//! to the other code. The scales and sums are bit-exact, and the reconstruction-class assertions
//! are the ones that bound the effect.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_glue_q32 -- --nocapture
//! ```

use apeiron::format::quant::PQ2_0_BLOCK_BYTES;
use apeiron::gpu::nn::q32_device::{
    f32_to_q32_device, gemv_two_pass_device, q32_to_f32_device, quantize_residual_device,
};
use apeiron::gpu::nn::{quantize_residual_ref, word_f32_to_q32, word_q32_to_f32};
use apeiron::gpu::runtime::Gpu;

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 33
}

#[test]
fn f32_to_q32_matches_the_engine_conversion() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut good: Vec<f32> = vec![
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        2f32.powi(31),
        -(2f32.powi(31)),
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        2f32.powi(-33),
        -(2f32.powi(-33)),
        f32::from_bits(0x4eff_ffff),
        f32::from_bits(0xcf00_0001),
    ];
    for _ in 0..200 {
        let bits = (lcg_next(&mut state) >> 16) as u32;
        let v = f32::from_bits(bits);
        if v.is_finite() {
            good.push(v);
        }
    }
    good.retain(|&v| word_f32_to_q32(v.to_bits()).is_ok());
    let dev = f32_to_q32_device(&gpu, &good).expect("in-range values");
    let mut worst = 0u64;
    for (i, &v) in good.iter().enumerate() {
        let cpu = word_f32_to_q32(v.to_bits()).expect("cpu");
        assert_eq!(dev[i], cpu, "bits {:#x}", v.to_bits());
        worst = worst.max(dev[i].unsigned_abs());
    }
    println!("{} values converted, worst |q| = {worst}", good.len());
    // the refusal classes
    for &bad in &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(
            f32_to_q32_device(&gpu, &[bad]),
            word_f32_to_q32(bad.to_bits()).map(|q| vec![q]),
            "bits {:#x}",
            bad.to_bits()
        );
    }
    for &bad in &[f32::MAX, f32::MIN, 2f32.powi(63), -(2f32.powi(63))] {
        assert_eq!(
            f32_to_q32_device(&gpu, &[bad]),
            word_f32_to_q32(bad.to_bits()).map(|q| vec![q]),
            "bits {:#x}",
            bad.to_bits()
        );
    }
}

#[test]
fn q32_to_f32_matches_the_engine_readout() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let mut state = 0x0bad_5eed_0000_0002u64;
    let mut xs: Vec<i64> = vec![
        0,
        1,
        -1,
        1 << 32,
        -(1 << 32),
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
    ];
    for _ in 0..300 {
        xs.push(lcg_next(&mut state) as i64);
    }
    let dev = q32_to_f32_device(&gpu, &xs);
    for (i, &x) in xs.iter().enumerate() {
        assert_eq!(dev[i], word_q32_to_f32(x), "x = {x}");
    }
    println!("{} words read back bit-identically", xs.len());
}

/// A heavy-tailed activation: a uniform body plus sparse large spikes, the shape a projection
/// output has (the outliers dominate the per-block absmax, which is what the second pass is for).
fn activation(k: usize, state: &mut u64) -> Vec<f32> {
    (0..k)
        .map(|i| {
            let u = (lcg_next(state) % 2001) as f32 / 1000.0 - 1.0;
            if i % 97 == 0 {
                u * 64.0
            } else {
                u
            }
        })
        .collect()
}

/// The int8 code per element of a packed activation chart (`dpw`-deinterleaved, one byte per
/// code, little byte first).
fn unpack_codes(words: &[u32], dpw: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    let mut c = 0usize;
    while c < n / 4 {
        let cc = c / dpw;
        let ll = c % dpw;
        let mut b = 0usize;
        while b < 4 {
            let idx = 4 * dpw * cc + ll + b * dpw;
            let byte = ((words[c] >> (8 * b)) & 0xff) as u8;
            out[idx] = f32::from(byte as i8);
            b += 1;
        }
        c += 1;
    }
    out
}

#[test]
fn residual_quantizer_matches_the_reference() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let n = 8192usize; // 64 blocks
    let dpw = 4u32;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let x = activation(n, &mut state);
    let xb: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
    let (a1, _a2, _r) = quantize_residual_ref(&xb, dpw);
    let (xq, sx, xs, rq, rx, rs) = quantize_residual_device(&gpu, &x, dpw);
    for b in 0..n / 32 {
        assert_eq!(sx[b], f32::from_bits(a1.scale[b]), "sx[{b}]");
        assert_eq!(xs[b], f32::from_bits(a1.sum[b]), "xs[{b}]");
        // the residual scale is the second pass's own absmax/127, never above the first's
        assert!(rx[b] <= sx[b] * 1.000_001, "rx[{b}] grew");
    }
    let q1 = unpack_codes(&xq, dpw as usize, n);
    let q2 = unpack_codes(&rq, dpw as usize, n);
    // projection-level relative error, the item-523 figure's own normalization:
    // ||x - x_rec||_2 / ||x||_2
    let (mut one_num, mut two_num, mut den) = (0f64, 0f64, 0f64);
    for i in 0..n {
        let b = i / 32;
        let one = f64::from(sx[b]) * f64::from(q1[i]);
        let two = one + f64::from(rx[b]) * f64::from(q2[i]);
        let v = f64::from(x[i]);
        one_num += (v - one) * (v - one);
        two_num += (v - two) * (v - two);
        den += v * v;
        // the pointwise bound the bridge states: the second pass rounds its residual to
        // nearest, so |x - (sx*q1 + rx*q2)| <= rx/2 (the clamp is reached only at the
        // block absmax, where the residual is exactly zero).
        assert!(
            (v - two).abs() <= f64::from(rx[b]) / 2.0 + 1e-9,
            "i={i}: |x - rec| = {} > rx/2 = {}",
            (v - two).abs(),
            f64::from(rx[b]) / 2.0
        );
    }
    let one_worst = (one_num / den).sqrt();
    let two_worst = (two_num / den).sqrt();
    println!("one-pass rel L2 {one_worst:.3e}, two-pass rel L2 {two_worst:.3e}");
    assert!(
        two_worst < 1e-3,
        "two-pass outside the 1e-3 class: {two_worst}"
    );
    assert!(
        two_worst < one_worst * 0.1,
        "two-pass not an order better: one {one_worst}, two {two_worst}"
    );
    // the residual sums are the residual vector's own block sums: Σ(x − sx·q1)
    let mut i = 0usize;
    while i < n {
        let b = i / 32;
        let mut expect = 0f32;
        let mut j = 0usize;
        while j < 32 {
            expect += x[i + j] - sx[b] * q1[i + j];
            j += 1;
        }
        assert!(
            (expect - rs[b]).abs() <= 1e-5 * expect.abs().max(1.0),
            "rs[{b}]: device {} vs recomputed {expect}",
            rs[b]
        );
        i += 32;
    }
}

#[test]
fn two_pass_gemv_matches_the_pq2_fold() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let (m, k) = (64usize, 8192usize); // 64 PQ2_0 scale groups = the 64-block fixture
    let groups = k / 128;
    let dpw = 4u32;
    let mut state = 0x51ed_2701_9e37_79b9u64;
    let mut raw = vec![0u8; m * groups * PQ2_0_BLOCK_BYTES];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = lcg_next(&mut state) as u8;
        if i % PQ2_0_BLOCK_BYTES == 1 {
            *b &= 0x3F; // a small f16 scale (sign 0, exponent bounded)
        }
    }
    let (codes, dm) = apeiron::engine::pq2_0_chart_layout(&raw, m, groups).expect("whole tensor");
    let x = activation(k, &mut state);
    let (xq, sx, xs, rq, rx, rs) = quantize_residual_device(&gpu, &x, dpw);
    // the device's own two-pass reconstruction, and the per-block sums the fold subtracts:
    // Σ(sx·xq) = Σx − Σr, then Σ(rx·rq) = Σr
    let q1 = unpack_codes(&xq, dpw as usize, k);
    let q2 = unpack_codes(&rq, dpw as usize, k);
    let mut x2 = vec![0f32; k];
    let mut xs1 = vec![0f32; k / 32];
    for i in 0..k {
        let b = i / 32;
        x2[i] = sx[b] * q1[i] + rx[b] * q2[i];
    }
    for b in 0..k / 32 {
        xs1[b] = xs[b] - rs[b];
    }
    let y = gemv_two_pass_device(
        &gpu,
        &codes,
        &dm,
        m as u32,
        k as u32,
        (m as u32).min(256),
        &xq,
        &sx,
        &xs1,
        &rq,
        &rx,
        &rs,
    );
    let mut worst = 0f64;
    for r in 0..m {
        let row = &raw[r * groups * PQ2_0_BLOCK_BYTES..(r + 1) * groups * PQ2_0_BLOCK_BYTES];
        // The exact fold in f64. `chart_fold_pq2_row` is the i64 oracle and cannot be used here:
        // its Q32.32 accumulator overflows once the activation leaves the int8 grid, which is the
        // whole point of the two-pass form. This is the same formula, evaluated exactly.
        let mut reference = 0f64;
        let mut bound = 0f64;
        for g in 0..groups {
            let (_, qs) = apeiron::engine::pq2_0_block(row, g).expect("block");
            let d = apeiron::format::quant::f16_to_f32(
                u16::from(row[34 * g]) | u16::from(row[34 * g + 1]) << 8,
            );
            for i in 0..128 {
                let q = i64::from((qs[i / 4] >> (2 * (i % 4))) & 3);
                let xv = f64::from(x2[128 * g + i]);
                reference += (q - 1) as f64 * f64::from(d) * xv;
                bound += (q - 1).abs() as f64 * f64::from(d) * xv.abs();
            }
        }
        let err = (f64::from(y[r]) - reference).abs();
        // The kernel's f32 epilogue: the int8 fixture's 1e-5 bound, with one more f32 term from
        // the two-pass activation (measured ratio ~1.2e-5).
        let tol = 2e-5 * (1.0 + bound);
        assert!(y[r].is_finite(), "r={r}: non-finite");
        assert!(
            err <= tol,
            "r={r}: device {} vs cpu {reference} (err {err}, tol {tol})",
            y[r]
        );
        worst = worst.max(err / (1.0 + bound));
    }
    println!("m={m} k={k}: worst rel err {worst:.3e} over {m} rows");
}
