//! `engine::attn_core_f32_strided` is callable from outside the crate (Orca item 649).
//!
//! The core was `pub` with a `pub(crate)` parameter type: `F32` sat behind `engine::num`'s
//! private `fp` module, so no downstream crate could name `q`, `k`, `v`, `scale` or `out`. The
//! type is now `engine::num::F32`; this test names it and calls the core the way a downstream
//! crate does — strided K/V planes, whichever body the CPU picks (AVX2+FMA or the scalar twin) —
//! against a plain `f64` softmax, and pins the exact cases the signature promises: one key reads
//! back as its value row, bit for bit, and a short or unstrided plane is `BadGeometry`.
//!
//! ```text
//! cargo test --test engine_attn_core_f32_strided_public
//! ```

#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    reason = "numerical verification over the core's own q/k/v names and strided index arithmetic"
)]

use apeiron::engine::num::F32;
use apeiron::engine::{attn_core_f32_strided, AttnError};

const HD: usize = 16;
const STRIDE: usize = 24; // a padded row: the stride is not the head dim
const SCALE: f32 = 0.25; // 1/sqrt(HD)

/// The plane's row `r`, element `i`: exact in binary32, in [-1, 1], different per (plane, row, i).
fn cell(plane: usize, r: usize, i: usize) -> f32 {
    let n = (plane * 7919 + r * 131 + i * 17) % 61;
    f32::from(i16::try_from(n).expect("small") - 30) / 31.0
}

fn plane(plane: usize, rows: usize) -> Vec<F32> {
    (0..rows * STRIDE)
        .map(|idx| F32::from_bits(cell(plane, idx / STRIDE, idx % STRIDE).to_bits()))
        .collect()
}

/// Plain softmax attention in `f64` over the same rows the core reads.
fn reference(q: &[F32], k: &[F32], v: &[F32], pos: usize, scale: f32) -> Vec<f64> {
    let f = |x: F32| f64::from(f32::from_bits(x.to_bits()));
    let scores: Vec<f64> = (0..=pos)
        .map(|r| (0..HD).map(|i| f(q[i]) * f(k[r * STRIDE + i])).sum::<f64>() * f64::from(scale))
        .collect();
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let den: f64 = scores.iter().map(|s| (s - m).exp()).sum();
    (0..HD)
        .map(|i| {
            (0..=pos)
                .map(|r| (scores[r] - m).exp() * f(v[r * STRIDE + i]))
                .sum::<f64>()
                / den
        })
        .collect()
}

#[test]
fn strided_planes_read_as_a_plain_softmax_from_outside_the_crate() {
    let pos = 37;
    let rows = pos + 1 + 3; // rows past `pos` are padding and must not be read
    let q = plane(0, 1);
    assert_eq!(q.len(), STRIDE);
    let q = &q[..HD];
    let k = plane(1, rows);
    let v = plane(2, rows);
    let scale = F32::from_bits(SCALE.to_bits());
    let mut out = vec![F32::from_bits(0x7fc0_0000); HD]; // NaN: every element must be written
    attn_core_f32_strided(q, &k, &v, HD, STRIDE, pos, scale, &mut out).expect("the core runs");
    let want = reference(q, &k, &v, pos, SCALE);
    let mut worst = 0f64;
    for (i, o) in out.iter().enumerate() {
        let got = f32::from_bits(o.to_bits());
        assert!(got.is_finite(), "out[{i}] was not written");
        worst = worst.max((f64::from(got) - want[i]).abs());
    }
    // the core's f32 recurrence (its exp is within 2e-7 relative) against an f64 reference over
    // 38 keys: rounding only; the bound is ten times the measured deviation
    assert!(
        worst <= 2e-6,
        "max |dev| {worst:e} against the f64 reference"
    );
    eprintln!("pos {pos}, hd {HD}, stride {STRIDE}: max |dev| {worst:e}");
}

#[test]
fn two_calls_are_bit_identical() {
    let pos = 9;
    let q = plane(3, 1);
    let q = &q[..HD];
    let k = plane(4, pos + 1);
    let v = plane(5, pos + 1);
    let scale = F32::from_bits(0.25f32.to_bits());
    let mut a = vec![F32::default(); HD];
    let mut b = vec![F32::default(); HD];
    attn_core_f32_strided(q, &k, &v, HD, STRIDE, pos, scale, &mut a).unwrap();
    attn_core_f32_strided(q, &k, &v, HD, STRIDE, pos, scale, &mut b).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.to_bits(), y.to_bits(), "the two calls differ");
    }
}

#[test]
fn one_key_is_its_value_row_bit_for_bit() {
    // softmax over a single key has weight 1 and `v * 1` is exact: no rounding anywhere
    let q = plane(6, 1);
    let q = &q[..HD];
    let k = plane(7, 1);
    let v = plane(8, 1);
    let scale = F32::from_bits(0.5f32.to_bits());
    let mut out = vec![F32::default(); HD];
    attn_core_f32_strided(q, &k, &v, HD, STRIDE, 0, scale, &mut out).expect("one key");
    for (i, o) in out.iter().enumerate() {
        assert_eq!(o.to_bits(), v[i].to_bits(), "out[{i}] at pos 0");
    }
}

#[test]
fn an_unstrided_or_short_plane_is_bad_geometry() {
    let pos = 4;
    let q = plane(9, 1);
    let q = &q[..HD];
    let k = plane(10, pos + 1);
    let v = plane(11, pos + 1);
    let scale = F32::from_bits(1.0f32.to_bits());
    let mut out = vec![F32::default(); HD];
    // stride < head_dim
    assert_eq!(
        attn_core_f32_strided(q, &k, &v, HD, HD - 1, pos, scale, &mut out),
        Err(AttnError::BadGeometry)
    );
    // the K plane short of pos·stride + head_dim
    let short = pos * STRIDE + HD - 1;
    assert_eq!(
        attn_core_f32_strided(q, &k[..short], &v, HD, STRIDE, pos, scale, &mut out),
        Err(AttnError::BadGeometry)
    );
    // the output is not one row
    assert_eq!(
        attn_core_f32_strided(q, &k, &v, HD, STRIDE, pos, scale, &mut out[..HD - 1]),
        Err(AttnError::BadGeometry)
    );
    // head_dim 0
    assert_eq!(
        attn_core_f32_strided(&[], &[], &[], 0, STRIDE, pos, scale, &mut []),
        Err(AttnError::BadGeometry)
    );
}
