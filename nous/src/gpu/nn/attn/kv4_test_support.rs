//! Shared fixture and readback helpers of the int4 K plane's device tests (Orca item 673):
//! [`kv4_pack_tests`] (the writers) and [`kv4_read_tests`] (the readers).

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement-test support; lint profile follows tests/gpu_kv_int8v_compact.rs"
)]

use crate::engine::attn::i8::{quantise_row_i4, I4_GROUP};
use crate::gpu::decode::rec_step;
use crate::gpu::vulkan::*;

pub struct Lcg(pub u64);

impl Lcg {
    pub fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        2.0 * u - 1.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.unit() + 1.0) * 0.5 * n as f64) as usize % n
    }
}

/// One fixture row of `hd` dyadic values: per 32-code group a maximum of exactly `7·2^e` (so the
/// CPU scale `max/7 = 2^e` is a power of two and every other element, an odd multiple of
/// `2^(e−1)` below the maximum, sits ON a rounding tie), and one whole group zero (the unit
/// scale, every code 0). Exercised: the ties (`RoundEven`, not half-away), both clamps through
/// the maximum `7`, negative values, the unit scale.
pub fn fixture_row(hd: usize, rng: &mut Lcg, gain: i32) -> Vec<f32> {
    let groups = hd / I4_GROUP;
    let zero_group = rng.below(groups);
    let mut row = vec![0f32; hd];
    for g in 0..groups {
        if g == zero_group {
            continue;
        }
        let e = gain as f64 - (10.0 + rng.below(4) as f64);
        let scale = 2f64.powf(e);
        let at = g * I4_GROUP + rng.below(I4_GROUP);
        row[at] = (if rng.unit() < 0.0 { -7.0 } else { 7.0 } * scale) as f32;
        for i in g * I4_GROUP..(g + 1) * I4_GROUP {
            if i == at {
                continue;
            }
            // odd multiples of scale/2 below 7·scale: x/scale = odd/2 — a tie
            let odd = 1 + 2 * rng.below(7);
            let sign = if rng.unit() < 0.0 { -1.0 } else { 1.0 };
            row[i] = (sign * odd as f64 * scale * 0.5) as f32;
        }
    }
    row
}

/// The per-head Hadamard on the CPU, the device's [`Kb::fwht_shared`] operation for operation
/// in binary32: `log2(n)` butterfly stages at doubling stride, each pair `(a, b)` becoming
/// `((a + b)·0.5, (a − b)·0.5)`, so the result is `H·x / n` for the Sylvester Hadamard `H` —
/// orthogonal, `q·k`-preserving when both take it. Bit-identical to the device on the same
/// inputs: the same two loads before the two stores, the same f32 add, subtract and exact
/// halving, and the pairs of a stage are disjoint, so their order is free.
pub fn fwht(row: &mut [f32]) {
    let n = row.len();
    assert!(
        n.is_power_of_two(),
        "the Hadamard needs a power-of-two row, got {n}"
    );
    let mut s = 1usize;
    while s < n {
        let mut b = 0usize;
        while b < n {
            for pr in 0..s {
                let i = b + pr;
                let j = i + s;
                let a = row[i];
                let c = row[j];
                row[i] = (a + c) * 0.5;
                row[j] = (a - c) * 0.5;
            }
            b += 2 * s;
        }
        s *= 2;
    }
}

/// `rows` with [`fwht`] applied to each (the fixture a rotated writer packs).
pub fn rotated(rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut out = rows.to_vec();
    for r in &mut out {
        fwht(r);
    }
    out
}

/// `q` (`nh` heads of `hd` contiguous values) with [`fwht`] applied head by head: the chart a
/// rotated reader builds from the query the device rotates itself.
pub fn rotated_heads(q: &[f32], hd: usize) -> Vec<f32> {
    let mut out = q.to_vec();
    for h in out.chunks_exact_mut(hd) {
        fwht(h);
    }
    out
}

/// The CPU pack of `row`: `quantise_row_i4` over the values as Q32.32 words (exact for the
/// dyadic fixture), returning the packed bytes and the group scales' bits.
pub fn cpu_pack(row: &[f32]) -> (Vec<u8>, Vec<u32>) {
    let hd = row.len();
    let words: Vec<i64> = row
        .iter()
        .map(|&x| {
            let w = x as f64 * 4294967296.0;
            assert!(
                w.fract() == 0.0 && w.abs() < 9.0e18,
                "fixture value {x} is not a Q32.32 word"
            );
            w as i64
        })
        .collect();
    let mut packed = vec![0u8; hd / 2];
    let mut scales = vec![crate::engine::num::fp::F32::default(); hd / I4_GROUP];
    assert_eq!(quantise_row_i4(&words, &mut packed, &mut scales), Ok(()));
    (packed, scales.iter().map(|s| s.to_bits()).collect())
}

/// The packed bytes `pb` (a row of `hd/2` bytes) as the plane's little-endian words.
pub fn words_of(pb: &[u8]) -> Vec<u32> {
    pb.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Compare the device plane against the CPU pack of `rows` (one per KV head) at every position
/// in `positions`; returns the number of values checked and the differing code words and scale words.
pub fn check_plane(
    kcq: &[u32],
    sk: &[u32],
    nkv: usize,
    hd: usize,
    tmax: usize,
    positions: &[usize],
    rows: &[Vec<f32>],
) -> (usize, usize, usize) {
    let groups = hd / I4_GROUP;
    let mut bad = 0usize;
    let mut skbad = 0usize;
    let mut n = 0usize;
    for kvh in 0..nkv {
        let (packed, scales) = cpu_pack(&rows[kvh]);
        let words = words_of(&packed);
        for &s in positions {
            // BYTE FOR BYTE: the device's words are the CPU pack's bytes, little-endian, four
            // per word — the one layout (`i4_nibble_slot`), no permutation left to undo
            for w in 0..hd / 8 {
                // the plane's address: `kcq[(kvh·(hd/8) + w)·tmax + s]`, word-major by position
                let at = (kvh * (hd / 8) + w) * tmax + s;
                n += 1;
                if kcq[at] != words[w] {
                    bad += 1;
                }
            }
            for g in 0..groups {
                n += 1;
                if sk[(kvh * tmax + s) * groups + g] != scales[g] {
                    skbad += 1;
                }
            }
        }
    }
    (n, bad, skbad)
}

/// A host-visible readback buffer of `n` u32 words.
pub fn host_words(vk: &Vk, n: usize) -> (Handle, *mut u32) {
    unsafe {
        let (b, m) = vk
            .buffer(
                (n * 4) as u64,
                BUFFER_USAGE_TRANSFER_DST,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
            .expect("readback buffer");
        (b, vk.map(m).cast::<u32>())
    }
}

pub fn words_at(p: *const u32, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
}

pub fn f32_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Record `step`, then copy `(src, n)` pairs back and submit.
pub unsafe fn run_and_readback(
    vk: &Vk,
    step: &crate::gpu::decode::Step,
    copies: &[(Handle, Handle, usize)],
) {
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
    for (src, dst, n) in copies {
        let r = BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: (*n * 4) as u64,
        };
        (vk.copy_buffer)(cb, *src, *dst, 1, &r);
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
