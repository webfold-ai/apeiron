#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "parity test; lint profile follows the gpu_norm_fwd/gpu_dp4a_sweep tests"
)]
//! **The device `fwht_fixed` against the CPU `fwht_fixed`, bit for bit.**
//!
//! `gpu::simt::hadamard::fwht_fixed_module` is the device form of `engine::fwht_fixed`: the sign
//! vector, the `k` butterfly stages and the one normalized rounding, in 64-bit integer arithmetic
//! with the CPU kernel's `i128` product reproduced exactly from 32-bit limbs and the three
//! `Overflow` refusals reported through a status word. This test runs the kernel through
//! `fwht_fixed_device` on the box's device and holds it to the CPU kernel:
//!
//! * the transformed row is equal entry for entry (`k ∈ {1, 2, 3, 5, 6, 7, 8, 10, 12}`, three
//!   blocks per row, LCG inputs in `[-1000, 1000]`, a mixed sign vector and the no-sign form);
//!   `k = 12` strides the block (local 256 over 4096, 32 KiB of shared memory);
//! * every refusal class returns the CPU kernel's `HadamardError`: `NotPowerOfTwo`, both
//!   `LengthMismatch` forms and `BadSign` before dispatch, and the three overflows (butterfly add,
//!   butterfly subtract, sign negation) through the status word;
//! * an empty row succeeds without a dispatch.
//!
//! No timing, no claim beyond this comparison.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_fwht_fixed -- --nocapture
//! ```

use apeiron::engine::{fwht_fixed, HadamardError};
use apeiron::gpu::runtime::Gpu;
use apeiron::gpu::simt::hadamard::{fwht_fixed_device, DeviceFwhtError};

/// The fixed 64-bit LCG of `engine::ops::hadamard`'s own tests (Knuth's MMIX constants), in
/// `[-1000, 1000]`.
fn lcg_next(state: &mut u64) -> i64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 33) % 2001) as i64 - 1000
}

fn hadamard(e: DeviceFwhtError) -> HadamardError {
    match e {
        DeviceFwhtError::Hadamard(h) => h,
        DeviceFwhtError::DeviceLimit {
            shared_bytes,
            local,
        } => panic!("unexpected device limit: {shared_bytes} B shared, local {local}"),
    }
}

#[test]
fn device_fwht_fixed_is_bit_identical_to_cpu() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    println!(
        "device: {} (max shared {} B)",
        gpu.device_name(),
        gpu.vk.max_shared
    );
    let mut compared = 0usize;
    for k in [1u32, 2, 3, 5, 6, 7, 8, 10, 12] {
        let block = 1usize << k;
        let n = 3 * block;
        let mut state = 0x1234_5678_9abc_def0_u64 ^ u64::from(k);
        let x: Vec<i64> = (0..n).map(|_| lcg_next(&mut state)).collect();
        let signs: Vec<i8> = (0..n)
            .map(|i| if (i * 11 + 5) % 7 < 3 { -1 } else { 1 })
            .collect();
        // the signed form
        let mut cpu = x.clone();
        fwht_fixed(&mut cpu, Some(&signs), block).expect("cpu fwht_fixed");
        let mut dev = x.clone();
        match fwht_fixed_device(&gpu, &mut dev, Some(&signs), block) {
            Ok(()) => {
                assert_eq!(dev, cpu, "k={k}: signed form differs");
                compared += n;
            }
            Err(DeviceFwhtError::DeviceLimit {
                shared_bytes,
                local,
            }) => {
                println!(
                    "SKIP k={k}: {shared_bytes} B shared or local {local} over the device limit"
                );
                continue;
            }
            Err(e) => panic!("k={k}: {e:?}"),
        }
        // the unsigned form
        let mut cpu2 = x.clone();
        fwht_fixed(&mut cpu2, None, block).expect("cpu fwht_fixed");
        let mut dev2 = x.clone();
        fwht_fixed_device(&gpu, &mut dev2, None, block).expect("device fwht_fixed");
        assert_eq!(dev2, cpu2, "k={k}: no-sign form differs");
        compared += n;
    }
    println!("bit-identical entries compared: {compared}");
    assert!(compared >= 2 * 3 * 256, "no device comparison ran");
}

#[test]
fn device_refusals_are_the_cpu_refusals() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    // NotPowerOfTwo, before dispatch
    let mut x = vec![3_i64, -5, 7, 11];
    let e = fwht_fixed_device(&gpu, &mut x, None, 3).expect_err("block 3");
    assert_eq!(hadamard(e), HadamardError::NotPowerOfTwo);
    assert_eq!(
        fwht_fixed(&mut x, None, 3),
        Err(HadamardError::NotPowerOfTwo)
    );
    assert_eq!(x, vec![3, -5, 7, 11], "untouched on refusal");
    // LengthMismatch: x.len() not a multiple of block
    let mut x = vec![3_i64, -5, 7];
    let e = fwht_fixed_device(&gpu, &mut x, None, 2).expect_err("len 3 at block 2");
    assert_eq!(hadamard(e), HadamardError::LengthMismatch);
    assert_eq!(
        fwht_fixed(&mut x, None, 2),
        Err(HadamardError::LengthMismatch)
    );
    // LengthMismatch: signs length differs from x
    let mut x = vec![3_i64, -5, 7, 11];
    let e = fwht_fixed_device(&gpu, &mut x, Some(&[1, -1]), 4).expect_err("short signs");
    assert_eq!(hadamard(e), HadamardError::LengthMismatch);
    assert_eq!(
        fwht_fixed(&mut x, Some(&[1, -1]), 4),
        Err(HadamardError::LengthMismatch)
    );
    // BadSign
    for bad in [0_i8, 2, -2] {
        let mut x = vec![3_i64, -5, 7, 11];
        let signs = [1_i8, bad, -1, 1];
        let e = fwht_fixed_device(&gpu, &mut x, Some(&signs), 4).expect_err("bad sign");
        assert_eq!(hadamard(e), HadamardError::BadSign, "sign={bad}");
        assert_eq!(
            fwht_fixed(&mut x, Some(&signs), 4),
            Err(HadamardError::BadSign),
            "sign={bad}"
        );
    }
    // Overflow: butterfly add
    let mut cpu = vec![i64::MAX, 1];
    let mut dev = cpu.clone();
    assert_eq!(fwht_fixed(&mut cpu, None, 2), Err(HadamardError::Overflow));
    let e = fwht_fixed_device(&gpu, &mut dev, None, 2).expect_err("add overflow");
    assert_eq!(hadamard(e), HadamardError::Overflow);
    // Overflow: butterfly subtract
    let mut cpu = vec![0_i64, i64::MIN];
    let mut dev = cpu.clone();
    assert_eq!(fwht_fixed(&mut cpu, None, 2), Err(HadamardError::Overflow));
    let e = fwht_fixed_device(&gpu, &mut dev, None, 2).expect_err("sub overflow");
    assert_eq!(hadamard(e), HadamardError::Overflow);
    // Overflow: sign negation of i64::MIN
    let mut cpu = vec![i64::MIN, 0];
    let mut dev = cpu.clone();
    assert_eq!(
        fwht_fixed(&mut cpu, Some(&[-1, 1]), 2),
        Err(HadamardError::Overflow)
    );
    let e = fwht_fixed_device(&gpu, &mut dev, Some(&[-1, 1]), 2).expect_err("neg overflow");
    assert_eq!(hadamard(e), HadamardError::Overflow);
    // Overflow inside a larger block, where the refusing lane is not lane 0: block 256, the
    // overflowing pair sits at the end of the block
    let mut x = vec![0_i64; 256];
    x[254] = i64::MAX;
    x[255] = 1;
    let mut cpu = x.clone();
    assert_eq!(
        fwht_fixed(&mut cpu, None, 256),
        Err(HadamardError::Overflow)
    );
    let mut dev = x.clone();
    let e = fwht_fixed_device(&gpu, &mut dev, None, 256).expect_err("late overflow");
    assert_eq!(hadamard(e), HadamardError::Overflow);
    // the empty row succeeds without a dispatch
    let mut empty: Vec<i64> = Vec::new();
    assert_eq!(fwht_fixed_device(&gpu, &mut empty, None, 64), Ok(()));
}
