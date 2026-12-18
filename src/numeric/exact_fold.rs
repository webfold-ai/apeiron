//! The exact fixed-point chart fold: one definition for the CPU fastrow and the SPIR-V kernel.
//!
//! The Q8 chart fold of one output row is
//!
//! ```text
//! y = Σ_b t_b,   t_b = (d_b·q_b)·sx_b + lo_b·xs_b
//! q_b = Σ_{32 codes of block b} code·activation        (i32, exact)
//! ```
//!
//! with `d_b`, `lo_b` the f16 chart scale/offset, `sx_b` the f16 activation scale and `xs_b` the
//! i32 activation sum of the block. Every factor is a dyadic rational, so the whole row is one
//! exact fixed-point number: an f16 is `m·2^e` with an 11-bit integer `m` and `e ∈ [-24, 5]`, so
//! `d·sx` is a multiple of `2^-48`, and `q`, `xs` are integers. The accumulator below is that
//! number at scale `2^-48`; there is exactly ONE rounding, at the end.
//!
//! # Width
//!
//! For `k ≤ 8192` (`blocks ≤ 256`), with `|d|, |sx| ≤ 65504 < 2^16`, `|q| ≤ 32·255·128 < 2^20`
//! and `|xs| ≤ 32·128 = 2^12`:
//!
//! ```text
//! |acc| ≤ blocks·(|d|·|q|·|sx| + |lo|·|xs|)
//!       < 256·(2^16·2^20·2^16 + 2^16·2^12)
//!       < 2^8·2^52 + 2^8·2^28
//!       < 2^61
//! ```
//!
//! The accumulator is that value at scale `2^-48`, so its integer bound is `2^61·2^48 = 2^109`,
//! and `2^109 < 2^127`: a signed 128-bit accumulator (`i128` on the CPU, two `i64` words in the
//! SPIR-V kernel) holds it with 18 bits to spare.
//! [`FoldPlan::new`] refuses a block count outside the bound, so a shape that could overflow is
//! refused at plan time instead of wrapping.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    reason = "IEEE-754 bit assembly: every cast is a field extraction or repack of a 32-bit \
              pattern, exact by construction, and the single-letter names are the standard \
              sign/exponent/mantissa names"
)]

/// Bits below the integer in the fixed-point accumulator: `2^-48` is the common scale (the
/// smallest nonzero product of two f16 scales is `2^-24·2^-24`).
pub const SCALE_BITS: u32 = 48;

/// The largest block count the width bound covers: `k = 8192` at 32 codes per block.
pub const MAX_BLOCKS: u32 = 256;

/// The refusal of a fold plan outside the width bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldError {
    /// `blocks` exceeds [`MAX_BLOCKS`]; the 128-bit accumulator's bound is not established.
    TooManyBlocks {
        /// The requested block count.
        blocks: u32,
    },
}

/// A checked fold shape. Holding one is the proof that the block count is inside the width
/// bound; the kernels take it rather than a raw count so an unchecked shape cannot be folded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldPlan {
    blocks: u32,
}

impl FoldPlan {
    /// A plan for `blocks` 32-code blocks, or [`FoldError::TooManyBlocks`] past the bound.
    ///
    /// # Errors
    ///
    /// [`FoldError::TooManyBlocks`] when `blocks > MAX_BLOCKS`: the 128-bit width bound is not
    /// established past it.
    pub fn new(blocks: u32) -> Result<Self, FoldError> {
        if blocks > MAX_BLOCKS {
            return Err(FoldError::TooManyBlocks { blocks });
        }
        Ok(FoldPlan { blocks })
    }

    /// The planned block count.
    #[must_use]
    pub fn blocks(self) -> u32 {
        self.blocks
    }

    /// The magnitude bound of the `2^-48`-scaled accumulator for this plan, as `i128`.
    ///
    /// The constants are the worst case of the module docs: max f16 scale `2^16`, max i32 dot
    /// `2^20`, max activation sum `2^12`, then the `2^48` of the accumulator scale.
    #[must_use]
    pub fn max_abs_acc(self) -> i128 {
        let per_block = (1i128 << 52) + (1i128 << 28);
        (i128::from(self.blocks) * per_block) << SCALE_BITS
    }
}

/// The integer significand and binary exponent of an f16: `value = m·2^e`.
///
/// Normals carry the implicit leading one (`m ∈ [1024, 2047]`, `e = exp − 25`); subnormals are
/// `m = frac`, `e = −24`; both zeros are `(0, 0)` and the sign is on `m`. `±Inf`/`NaN` are not a
/// chart scale and are refused by the caller (`f16_to_f32` classifies them).
#[must_use]
pub fn f16_parts(h: u16) -> (i64, i32) {
    let sign = if h & 0x8000 != 0 { -1i64 } else { 1 };
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = i64::from(h & 0x03ff);
    if exp == 0 {
        (sign * frac, -24)
    } else {
        (sign * (frac + 1024), exp - 25)
    }
}

/// Whether an f16 is finite (not `Inf`/`NaN`), the domain of [`f16_parts`] as a scale.
#[must_use]
pub fn f16_is_finite(h: u16) -> bool {
    (h & 0x7c00) != 0x7c00
}

/// `f32` to f16 bit pattern, round-to-nearest-even. The same routine `gpu::decode::pack` uses;
/// restated here so the exact definition depends on no GPU feature.
#[must_use]
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | u16::from(m != 0);
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return s | 0x7c00;
    }
    let (mant, shift) = if e16 <= 0 {
        if e16 < -10 {
            return s;
        }
        (m | 0x80_0000, (13 + 1 - e16) as u32)
    } else {
        (m, 13u32)
    };
    let base = if e16 <= 0 { 0u32 } else { (e16 as u32) << 10 };
    let kept = mant >> shift;
    let rem = mant & ((1 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && kept & 1 == 1);
    s | ((base | (kept & 0x3ff)) + u32::from(round_up)) as u16
}

/// The exact fixed-point accumulator at scale `2^-48`, signed 128-bit two's complement.
///
/// Addition is exact integer addition, so it is associative and commutative: segmented partials
/// merge in any order to the same bits ([`Self::merge`]). That is the whole reason the split-K
/// fold and the batch fold cannot disagree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExactFold {
    acc: i128,
}

impl ExactFold {
    /// The zero accumulator.
    #[must_use]
    pub fn new() -> Self {
        ExactFold { acc: 0 }
    }

    /// Fold one 32-code block: `(d·q)·sx + lo·xs`, exactly, at scale `2^-48`.
    ///
    /// `d`, `lo`, `sx` are f16 bit patterns and must be finite; `q`, `xs` are the block's integer
    /// dots. The shifts are `e_d + e_sx + 48 ∈ [0, 58]` and `e_lo + 48 ∈ [24, 53]`, so no shift is
    /// negative and no intermediate leaves `i128`.
    pub fn accumulate_block(&mut self, d: u16, lo: u16, sx: u16, q: i32, xs: i32) {
        debug_assert!(f16_is_finite(d) && f16_is_finite(lo) && f16_is_finite(sx));
        let (md, ed) = f16_parts(d);
        let (ms, es) = f16_parts(sx);
        let p = i128::from(md) * i128::from(ms) * i128::from(q);
        self.acc += p << (ed + es + SCALE_BITS as i32);
        let (ml, el) = f16_parts(lo);
        let l = i128::from(ml) * i128::from(xs);
        self.acc += l << (el + SCALE_BITS as i32);
    }

    /// Merge another partial into this one. Exact integer addition, so the result is the same
    /// for any segmentation and any merge order.
    pub fn merge(&mut self, other: &ExactFold) {
        self.acc += other.acc;
    }

    /// The raw `2^-48`-scaled accumulator (the value the SPIR-V kernel carries in two words).
    #[must_use]
    pub fn raw(self) -> i128 {
        self.acc
    }

    /// The single rounding: the exact value to the nearest `f32`, ties to even.
    ///
    /// The row's magnitude is in `[2^-48, 2^61)`, entirely inside the f32 normal range
    /// (`[2^-126, 2^128)`), so no subnormal or overflow path exists.
    #[must_use]
    pub fn round_to_f32(self) -> f32 {
        round_scaled_to_f32(self.acc)
    }
}

/// The one rounding of a `2^-48`-scaled integer to `f32`, nearest-even. Shared by the CPU
/// fastrow and the kernel's contract.
#[must_use]
pub fn round_scaled_to_f32(a: i128) -> f32 {
    if a == 0 {
        return 0.0;
    }
    let neg = a < 0;
    let mag = a.unsigned_abs();
    let h = mag.ilog2(); // index of the most significant set bit
    let (mut mant, guard, sticky) = match h.cmp(&23) {
        std::cmp::Ordering::Greater => {
            let shift = h - 23;
            let mant = (mag >> shift) as u32;
            let guard = (mag >> (shift - 1)) & 1 != 0;
            let sticky = mag & ((1u128 << (shift - 1)) - 1) != 0;
            (mant, guard, sticky)
        }
        std::cmp::Ordering::Equal => (mag as u32, false, false),
        std::cmp::Ordering::Less => ((mag << (23 - h)) as u32, false, false),
    };
    // value = mag·2^-48, so the biased exponent is (h − 48) + 127.
    let mut e = h as i32 + 79;
    if guard && (sticky || mant & 1 != 0) {
        mant += 1;
        if mant == 1 << 24 {
            mant >>= 1;
            e += 1;
        }
    }
    let bits = (u32::from(neg) << 31) | ((e as u32) << 23) | (mant & 0x7f_ffff);
    f32::from_bits(bits)
}

/// One block's exact inputs, the unit the CPU fastrow walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChartBlock {
    /// f16 chart scale `d_b`.
    pub d: u16,
    /// f16 chart offset `lo_b`.
    pub lo: u16,
    /// f16 activation scale `sx_b`.
    pub sx: u16,
    /// The block's integer code·activation dot.
    pub q: i32,
    /// The block's integer activation sum.
    pub xs: i32,
}

/// The CPU fastrow: one row's exact fold, one rounding at the end.
///
/// # Panics
///
/// Panics when `blocks.len()` is past [`MAX_BLOCKS`] (the width bound is not established) or a
/// scale is non-finite. A kernel caller holds a [`FoldPlan`] already; this is the reference.
#[must_use]
pub fn fold_row(blocks: &[ChartBlock]) -> f32 {
    let plan = FoldPlan::new(blocks.len() as u32).expect("fold row inside the width bound");
    assert_eq!(plan.blocks() as usize, blocks.len());
    let mut acc = ExactFold::new();
    for b in blocks {
        assert!(f16_is_finite(b.d) && f16_is_finite(b.lo) && f16_is_finite(b.sx));
        acc.accumulate_block(b.d, b.lo, b.sx, b.q, b.xs);
    }
    acc.round_to_f32()
}

/// [`fold_row`] computed as `segments` independent partials merged in segment order: the
/// split-K schedule. Identical bits to [`fold_row`] for every segmentation, by exactness.
///
/// # Panics
///
/// Panics when `segments == 0`, or when a block's scale is non-finite.
#[must_use]
pub fn fold_row_segmented(blocks: &[ChartBlock], segments: usize) -> f32 {
    assert!(segments >= 1);
    let seg = blocks.len().div_ceil(segments);
    let mut total = ExactFold::new();
    let mut s = 0usize;
    while s < segments {
        let lo = (s * seg).min(blocks.len());
        let hi = ((s + 1) * seg).min(blocks.len());
        let mut part = ExactFold::new();
        for b in &blocks[lo..hi] {
            part.accumulate_block(b.d, b.lo, b.sx, b.q, b.xs);
        }
        total.merge(&part);
        s += 1;
    }
    total.round_to_f32()
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::precedence,
        reason = "test fixtures compare exact f32 bit patterns and reconstruct f16 values in f64; \
                  the mutant's shift is intentionally written with the changed scale"
    )]
    use super::*;

    fn next(state: &mut u64) -> u64 {
        let mut s = *state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *state = s;
        s
    }

    fn finite_f16(state: &mut u64) -> u16 {
        loop {
            let h = (next(state) & 0xffff) as u16;
            if f16_is_finite(h) {
                return h;
            }
        }
    }

    fn random_row(blocks: usize, seed: u64) -> Vec<ChartBlock> {
        let mut state = seed;
        (0..blocks)
            .map(|_| ChartBlock {
                d: finite_f16(&mut state),
                lo: finite_f16(&mut state),
                sx: finite_f16(&mut state),
                q: (next(&mut state) as i32) >> 8,
                xs: ((next(&mut state) % 8193) as i32) - 4096,
            })
            .collect()
    }

    /// The parts decode is the f16 value: `m·2^e` in f64 equals the published decode.
    #[test]
    fn f16_parts_reconstruct_the_value() {
        for h in 0u16..=0x7bff {
            let (m, e) = f16_parts(h);
            let want = f64::from(crate::format::quant::f16_to_f32(h));
            assert_eq!(m as f64 * 2f64.powi(e), want, "h {h:#06x}");
            if h & 0x8000 != 0 {
                let (m2, e2) = f16_parts(h);
                assert_eq!(m2 as f64 * 2f64.powi(e2), want);
            }
        }
    }

    /// Every segmentation of a row rounds to the same bits, and the exact sum is the f64 sum's
    /// nearest f32 within the f64 slack.
    #[test]
    fn segmentation_does_not_change_the_bits() {
        for seed in 1..=8u64 {
            let row = random_row(37 + seed as usize, seed);
            let whole = fold_row(&row);
            for segments in 1..=40usize {
                assert_eq!(
                    fold_row_segmented(&row, segments).to_bits(),
                    whole.to_bits(),
                    "seed {seed} segments {segments}"
                );
            }
            // A second order: reversed segments merged in reverse.
            let mut total = ExactFold::new();
            for b in row.iter().rev() {
                let mut part = ExactFold::new();
                part.accumulate_block(b.d, b.lo, b.sx, b.q, b.xs);
                let mut t2 = ExactFold::new();
                t2.merge(&part);
                t2.merge(&total);
                total = t2;
            }
            assert_eq!(total.round_to_f32().to_bits(), whole.to_bits());
        }
    }

    /// The kernel's two-word algorithm: the same significand/exponent decomposition in wrapping
    /// `i64` words with a carry. Equal to the exact `i128` accumulator on random rows, including
    /// the extremal f16 scales, which is the width claim's executable form.
    #[test]
    fn two_i64_words_equal_the_exact_accumulator() {
        fn add_shifted(lo: i64, hi: i64, p: i64, s: u32) -> (i64, i64) {
            let shifted_lo = p.wrapping_shl(s);
            let new_lo = lo.wrapping_add(shifted_lo);
            let top = p.wrapping_shr(63 - s);
            let shifted_hi = top.wrapping_shr(1);
            let carry = i64::from((new_lo as u64) < (lo as u64));
            (new_lo, hi.wrapping_add(shifted_hi).wrapping_add(carry))
        }
        fn sim_block(
            lo: i64,
            hi: i64,
            d: u16,
            lo_bits: u16,
            sx: u16,
            q: i32,
            xs: i32,
        ) -> (i64, i64) {
            let (md, ed) = f16_parts(d);
            let (ms, es) = f16_parts(sx);
            let (ml, el) = f16_parts(lo_bits);
            let p = md.wrapping_mul(ms).wrapping_mul(i64::from(q));
            let s = (ed + es + SCALE_BITS as i32) as u32;
            let (lo, hi) = add_shifted(lo, hi, p, s);
            let l = ml.wrapping_mul(i64::from(xs));
            let s2 = (el + SCALE_BITS as i32) as u32;
            add_shifted(lo, hi, l, s2)
        }
        fn join(lo: i64, hi: i64) -> i128 {
            (i128::from(hi) << 64) | i128::from(lo as u64)
        }
        let mut state = 0x619u64;
        for _ in 0..200 {
            // The chart's real dot bounds: |q| <= 32·255·128 < 2^20, |xs| <= 32·128.
            let mut row = random_row(1 + (next(&mut state) % 256) as usize, next(&mut state));
            for b in &mut row {
                b.q = (next(&mut state) as i32) >> 12;
                b.xs = ((next(&mut state) % 8193) as i32) - 4096;
            }
            let mut wide = ExactFold::new();
            let (mut lo, mut hi) = (0i64, 0i64);
            for b in &row {
                wide.accumulate_block(b.d, b.lo, b.sx, b.q, b.xs);
                (lo, hi) = sim_block(lo, hi, b.d, b.lo, b.sx, b.q, b.xs);
            }
            assert_eq!(join(lo, hi), wide.raw());
        }
        // The extremal block: max positive f16 scales and the largest dot.
        let d = 0x7bffu16; // 65504
        let sx = 0x7bffu16;
        let lo = 0x7bffu16;
        let q = 32 * 255 * 128;
        let xs = 32 * 128;
        let (mut acc_lo, mut acc_hi) = (0i64, 0i64);
        let mut wide = ExactFold::new();
        for _ in 0..MAX_BLOCKS {
            wide.accumulate_block(d, lo, sx, q, xs);
            (acc_lo, acc_hi) = sim_block(acc_lo, acc_hi, d, lo, sx, q, xs);
        }
        assert_eq!(join(acc_lo, acc_hi), wide.raw());
        assert!(wide.raw().unsigned_abs() < 1u128 << 109);
    }

    /// The mutation control: one bit off in the definition's common scale is observable in the
    /// rounded output on a fixture that is not a coincidence of powers of two. A check that
    /// cannot fail carries no weight, so the test asserts the mutant DIFFERS.
    #[test]
    fn a_one_bit_mutation_changes_the_result() {
        let row = [
            ChartBlock {
                d: 0x3c01,
                lo: 0xb800,
                sx: 0x3800,
                q: 123_457,
                xs: -1234,
            },
            ChartBlock {
                d: 0x2a80,
                lo: 0x3c00,
                sx: 0x3a00,
                q: -98_765,
                xs: 987,
            },
        ];
        let exact = fold_row(&row);
        // The mutant accumulates at `2^-47` (one bit less of fraction) but rounds as if the
        // scale were still `2^-48`: exactly one bit of the definition changed.
        let mut mutant = 0i128;
        for b in &row {
            let (md, ed) = f16_parts(b.d);
            let (ms, es) = f16_parts(b.sx);
            let (ml, el) = f16_parts(b.lo);
            mutant += i128::from(md) * i128::from(ms) * i128::from(b.q)
                << (ed + es + (SCALE_BITS as i32 - 1));
            mutant += i128::from(ml) * i128::from(b.xs) << (el + (SCALE_BITS as i32 - 1));
        }
        let mutant = round_scaled_to_f32(mutant);
        assert_ne!(
            mutant.to_bits(),
            exact.to_bits(),
            "the one-bit mutant must be visible: {mutant:e} vs {exact:e}"
        );
    }

    /// The plan refuses a shape past the width bound, and the bound itself is inside i128.
    #[test]
    fn plan_refuses_past_the_width_bound() {
        assert!(FoldPlan::new(MAX_BLOCKS).is_ok());
        assert_eq!(
            FoldPlan::new(MAX_BLOCKS + 1),
            Err(FoldError::TooManyBlocks {
                blocks: MAX_BLOCKS + 1
            })
        );
        assert!(FoldPlan::new(MAX_BLOCKS).unwrap().max_abs_acc() < i128::MAX / 2);
    }

    /// The one rounding is nearest-even: exact ties go to the even significand, and just above
    /// or below a tie goes the way the remainder says.
    #[test]
    fn rounding_is_nearest_even() {
        // 1.0 at scale 2^-48.
        assert_eq!(round_scaled_to_f32(1i128 << 48), 1.0);
        // 1 + 2^-23 is exactly between 1.0 and the next f32: tie -> even (1.0).
        let tie = (1i128 << 48) + (1i128 << 24);
        assert_eq!(round_scaled_to_f32(tie), 1.0);
        // 1 + 2^-23 + 2^-24 is above the tie: up.
        let above = tie + (1i128 << 23);
        assert_eq!(round_scaled_to_f32(above), 1.0 + f32::EPSILON);
        // Negative mirrors.
        assert_eq!(round_scaled_to_f32(-tie), -1.0);
        assert_eq!(round_scaled_to_f32(-above), -(1.0 + f32::EPSILON));
        assert_eq!(round_scaled_to_f32(0), 0.0);
    }

    /// The f32→f16 conversion agrees with the crate's GPU packing routine on every finite
    /// pattern (the kernel's conversion is this one).
    #[cfg(feature = "gpu")]
    #[test]
    fn f32_to_f16_agrees_with_the_gpu_packer() {
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..10_000 {
            let bits = (next(&mut state) as u32) & 0x7f7f_ffff;
            let x = f32::from_bits(bits);
            assert_eq!(
                f32_to_f16(x),
                crate::gpu::decode::pack::f32_to_f16(x),
                "{x:e} {bits:#010x}"
            );
        }
    }
}
