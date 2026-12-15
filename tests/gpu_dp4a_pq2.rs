#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "parity test; lint profile follows the gpu_dp4a_sweep tests"
)]
//! **The per-128-group PQ2_0 integer-dot GEMV against the CPU ternary fold.**
//!
//! `gpu::simt::dp4a::gemv_dp4a_pq2_module` folds each 128-weight PQ2_0 scale group as
//! `d·(Σ₁₂₈ q·x) − d·(Σ₁₂₈ x)` in four 32-wide DP4A sub-sums with the file's own `f16 d`
//! (`engine::pq2_0_chart_layout` lays the chart out as a permutation of the file bytes). The CPU
//! fold `engine::chart_fold_pq2_row` computes `Σ (q−1)·d·x` exactly in Q32.32 `i64` through
//! `pq2_0_block`'s order. With exact int8 activations (`x ∈ [−127, 127]`, `sx = 1`, `XS = Σ₃₂ x`)
//! the two differ only by the kernel's f32 epilogue, which this test measures per shape against
//! the bound `10⁻⁵·(1 + Σ|term|)` (about 50 f32 roundings at `k = 1024`).
//!
//! Shapes: `(m, k) ∈ {(1, 128), (4, 128), (37, 512), (64, 1024)}`; the f16 scales are kept below
//! `2` so the CPU fold's Q32.32 products fit `i64` by a wide margin. The odd `m = 37` covers the
//! zero-padded high half of the last scale word.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_dp4a_pq2 -- --nocapture
//! ```

use apeiron::engine::{chart_fold_pq2_row, pq2_0_chart_layout};
use apeiron::format::quant::PQ2_0_BLOCK_BYTES;
use apeiron::gpu::runtime::{Dispatch, Gpu};
use apeiron::gpu::simt::dp4a::gemv_dp4a_pq2_bytes;

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 33
}

/// The phase-deinterleaved int8 activation words: word `4c + l` holds the four activations at
/// `k = 16c + 4j + l`, `j < 4`, byte `j`.
fn pack_xq(x: &[i32], k: usize) -> Vec<u32> {
    let mut xq = vec![0u32; k / 4];
    let mut c = 0usize;
    while c < k / 16 {
        let mut l = 0usize;
        while l < 4 {
            let mut word = 0u32;
            let mut j = 0usize;
            while j < 4 {
                word |= u32::from((x[16 * c + 4 * j + l]) as u8) << (8 * j);
                j += 1;
            }
            xq[4 * c + l] = word;
            l += 1;
        }
        c += 1;
    }
    xq
}

/// `Σ₃₂ x` per sub-block, as f32 (exact for these integers).
fn sums_32(x: &[i32]) -> Vec<f32> {
    (0..x.len() / 32)
        .map(|b| x[32 * b..32 * b + 32].iter().sum::<i32>() as f32)
        .collect()
}

#[test]
fn gemv_dp4a_pq2_matches_the_cpu_fold() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut worst = 0f64;
    for (m, k) in [(1usize, 128usize), (4, 128), (37, 512), (64, 1024)] {
        let groups = k / 128;
        // a synthetic PQ2_0 tensor: random codes, f16 scales below 2 (sign 0, exponent ≤ 15)
        let mut raw = vec![0u8; m * groups * PQ2_0_BLOCK_BYTES];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = lcg_next(&mut state) as u8;
            if i % PQ2_0_BLOCK_BYTES == 1 {
                *b &= 0x3F;
            }
        }
        let (codes, scales) = pq2_0_chart_layout(&raw, m, groups).expect("whole tensor");
        let x: Vec<i32> = (0..k)
            .map(|_| (lcg_next(&mut state) % 255) as i32 - 127)
            .collect();
        // the CPU fold scales integer activations by the Q32.32 scale: `y = Σ (q−1)·d·x` in
        // Q32.32 units, the same contract the DP4A kernel's int8 activations have
        let x_int: Vec<i64> = x.iter().map(|&v| i64::from(v)).collect();
        let xq = pack_xq(&x, k);
        let xs = sums_32(&x);
        let sx = vec![1.0f32; k / 32];

        let wb = gpu.upload(&codes);
        let xqb = gpu.upload(&xq);
        let dmb = gpu.upload(&scales);
        let xsb = gpu.upload(&xs);
        let sxb = gpu.upload(&sx);
        let (ob, op) = gpu.host_read_buffer(m * 4);
        unsafe { std::ptr::write_bytes(op, 0xAB, m * 4) };
        let local = m.min(256) as u32;
        let pipe = gpu.pipeline(&gemv_dp4a_pq2_bytes(m as u32, k as u32, local), 6);
        let dset = gpu.bind(&pipe, &[&wb, &xqb, &ob, &dmb, &xsb, &sxb]);
        gpu.run(&[Dispatch {
            pipe,
            dset,
            groups: (m.div_ceil(local as usize) as u32, 1),
        }]);
        let y: Vec<f32> = unsafe { std::slice::from_raw_parts(op.cast::<f32>(), m) }.to_vec();

        let mut shape_worst = 0f64;
        for r in 0..m {
            let row = &raw[r * groups * PQ2_0_BLOCK_BYTES..(r + 1) * groups * PQ2_0_BLOCK_BYTES];
            let cpu = chart_fold_pq2_row(row, &x_int, k);
            let reference = cpu as f64 / 4_294_967_296.0;
            // the magnitude bound: Σ_g d · Σ_i |q−1|·|x_i| (the sign of x does not matter)
            let mut bound = 0f64;
            for g in 0..groups {
                let (_, qs) = apeiron::engine::pq2_0_block(row, g).expect("block");
                let (lo, hi) = (row[34 * g], row[34 * g + 1]);
                let d = apeiron::format::quant::f16_to_f32(u16::from(lo) | u16::from(hi) << 8);
                let mut acc = 0i64;
                for i in 0..128 {
                    let q = i64::from((qs[i / 4] >> (2 * (i % 4))) & 3);
                    acc += (q - 1).abs() * i64::from(x[128 * g + i]).abs();
                }
                bound += f64::from(d) * acc as f64;
            }
            let err = (f64::from(y[r]) - reference).abs();
            let tol = 1e-5 * (1.0 + bound);
            assert!(y[r].is_finite(), "m={m} k={k} r={r}: non-finite");
            assert!(
                err <= tol,
                "m={m} k={k} r={r}: device {} vs cpu {} (err {err}, tol {tol})",
                y[r],
                reference
            );
            shape_worst = shape_worst.max(err / (1.0 + bound));
        }
        println!("m={m} k={k}: max rel err {shape_worst:.3e} over {m} rows (tol 1e-5)");
        worst = worst.max(shape_worst);
    }
    println!("worst rel err {worst:.3e}");
}
