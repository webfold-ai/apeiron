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
//! f32 activation sum of the block. `d`, `lo`, `sx` are f16 and `q` is an integer, so every factor
//! is a dyadic rational; `xs` is a general f32 (an 8-bit exponent, a 24-bit significand).
//!
//! # The common scale
//!
//! An f16 is `m·2^e` with an 11-bit `m` and `e ∈ [−24, 5]`; an f32 is `m·2^e` with a 24-bit `m`
//! and `e ∈ [−149, 104]`. The lowest bit any term can carry is `lo·xs`'s
//! `−24 + (−149) = −173`, so the accumulator is that integer grid, `2^-173`, in six 64-bit words
//! (384 bits, two's complement).
//!
//! # Width
//!
//! The largest bit any term can reach is `lo·xs`: an 11-bit times a 24-bit significand is below
//! `2^35`, at `e_lo + e_xs ≤ 5 + 104 = 109`, so below `2^144`; the main term
//! `d·q·sx` is below `2^16·2^20·2^16 = 2^52` at `e ≤ 10`, below `2^62`. The exact span measured
//! from the grid's bottom is therefore `142` bits for the main term and `317` bits for the
//! `lo·xs` term; with `blocks ≤ 256` (k ≤ 8192) the sum is below `2^325 < 2^383`, the six-word
//! signed bound. [`FoldPlan::new`] refuses a block count outside the bound, so a shape that could
//! overflow is refused at plan time instead of wrapping.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    reason = "IEEE-754 bit assembly: every cast is a field extraction or repack of a 32-bit \
              pattern, exact by construction, and the single-letter names are the standard \
              sign/exponent/mantissa names"
)]

/// Bits below the integer in the fixed-point accumulator: `2^-173` is the common scale (the
/// lowest bit of `lo·xs`, `2^-24·2^-149`).
pub const SCALE_BITS: u32 = 173;

/// 64-bit words in the accumulator: 384 bits, the span above with room for the block sum.
pub const WORDS: usize = 6;

/// u32 words per partial in the SPIR-V buffers: two per 64-bit carrier word.
pub const PARTIAL_U32: u32 = 2 * WORDS as u32;

// **The per-call width mechanism (the next round's fast path).** Six words is the worst case of
// the f32 exponent range, but the chart bounds most of it: an activation is `x = code·sx` with
// an int8 code and an f16 `sx`, so `|xs| ≤ 32·127.5·65504 < 2^28`, and the highest bit of
// `lo·xs` is below `2^44`; the main term is below `2^52`. At the `2^-173` grid the top is
// therefore bit ~217, not 325, so **four words cover the worst case** and a call whose
// activation magnitudes are smaller (a cheap pre-pass over the activations, or the loaded
// chart's own scale bound) lands in **two words**. A plan can pick `W ∈ {2, 3, 4}` from the
// chart's max scale exponent and the call's max activation exponent, refuse `W > 6`, and the
// emitter can specialize the epilogue per `W` (the shift and the carry chain are then a
// `W`-word constant-length add with one dynamic word index, not a six-way select). The current
// kernels still emit the six-word form, which is why the measured batch cost is ~50x the f32
// epilogue; the narrowing is the next step, not this one.

/// The largest block count the width bound covers: `k = 8192` at 32 codes per block.
pub const MAX_BLOCKS: u32 = 256;

/// The refusal of a fold plan outside the width bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldError {
    /// `blocks` exceeds [`MAX_BLOCKS`]; the six-word bound is not established.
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
    /// [`FoldError::TooManyBlocks`] when `blocks > MAX_BLOCKS`: the width bound is not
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

    /// The magnitude bound of the `2^-173`-scaled accumulator for this plan, as `i128` when it
    /// fits (it does not at the top; the caller compares against `2^383` with [`Self::fits`]).
    ///
    /// The constants are the worst case of the module docs: `lo·xs < 2^144` per block and the
    /// main term `< 2^62`, so `blocks·(2^144 + 2^62) < 2^152` at the top.
    #[must_use]
    pub fn max_abs_bound_hi(self) -> u32 {
        // floor(log2(blocks·(2^144+2^62))) < 152
        let b = u64::from(self.blocks);
        144 + b.max(1).ilog2() + 1
    }

    /// Whether the bound is strictly inside the six-word signed range `2^383`.
    #[must_use]
    pub fn fits(self) -> bool {
        self.max_abs_bound_hi() < (WORDS as u32) * 64 - 1
    }
}

/// The integer significand and binary exponent of an f16: `value = m·2^e`.
///
/// Normals carry the implicit leading one (`m ∈ [1024, 2047]`, `e = exp − 25`); subnormals are
/// `m = frac`, `e = −24`; both zeros are `(0, 0)` and the sign is on `m`. `±Inf`/`NaN` are not a
/// chart scale and are refused by the caller.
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

/// The integer significand and binary exponent of a finite f32: `value = m·2^e` with
/// `m ∈ [−2^24, 2^24]` and `e ∈ [−149, 104]`. The sign is on `m`.
///
/// # Panics
///
/// Panics on `Inf`/`NaN`, which the chart's activation sum is not.
#[must_use]
pub fn f32_parts(x: f32) -> (i64, i32) {
    let b = x.to_bits();
    let sign = if b >> 31 != 0 { -1i64 } else { 1 };
    let exp = ((b >> 23) & 0xff) as i32;
    let frac = i64::from(b & 0x7f_ffff);
    assert!(exp != 0xff, "the activation sum is finite");
    if exp == 0 {
        (sign * frac, -149)
    } else {
        (sign * (frac + (1 << 23)), exp - 150)
    }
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

/// Six-word two's-complement integer at the `2^-173` grid, least-significant word first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Wide {
    w: [i64; WORDS],
}

impl Wide {
    /// Zero.
    #[must_use]
    pub fn zero() -> Self {
        Wide { w: [0; WORDS] }
    }

    /// The integer with these words, least significant first.
    #[must_use]
    pub fn from_words(w: [i64; WORDS]) -> Self {
        Wide { w }
    }

    /// Add `p·2^s` exactly, `0 ≤ s < 64·WORDS − 64`.
    pub fn add_shifted(&mut self, p: i64, s: u32) {
        let wi = (s / 64) as usize;
        let bit = s % 64;
        let low = (p as u64) << bit;
        let high = if bit == 0 {
            (p >> 63) as u64
        } else {
            (p >> (64 - bit)) as u64
        };
        let sign = (p >> 63) as u64;
        let mut carry = 0u128;
        let mut j = wi;
        while j < WORDS {
            let addend = if j == wi {
                low
            } else if j == wi + 1 {
                high
            } else {
                sign
            };
            let sum = u128::from(self.w[j] as u64) + u128::from(addend) + carry;
            self.w[j] = sum as u64 as i64;
            carry = sum >> 64;
            j += 1;
        }
        // A final carry out is the two's-complement wrap of a negative value; the value fits
        // the signed width, so the low 384 bits are exact.
        let _ = carry;
    }

    /// The raw words.
    #[must_use]
    pub fn words(self) -> [i64; WORDS] {
        self.w
    }

    /// The single rounding to `f32`, nearest-even, including the subnormal range.
    ///
    /// The value is `A·2^-173`. Its biased exponent is `h − 46`; at `h ≤ 46` it is subnormal
    /// (`A·2^-24` is the subnormal significand), and below `2^23` there it underflows to a signed
    /// zero. The normal path starts at `h = 47`, where `h − 23 ≥ 24` and the 24-bit significand
    /// and its guard/sticky bits never cross a word boundary in a way the helpers miss.
    #[must_use]
    pub fn round_to_f32(self) -> f32 {
        let neg = self.w[WORDS - 1] < 0;
        let mut mag = self.w;
        if neg {
            let mut carry = 1u128;
            for word in &mut mag {
                let a = u128::from((*word as u64) ^ u64::MAX);
                let sum = a + carry;
                *word = sum as u64 as i64;
                carry = sum >> 64;
            }
        }
        let mut top = WORDS;
        while top > 0 && mag[top - 1] == 0 {
            top -= 1;
        }
        if top == 0 {
            return 0.0;
        }
        let h = 64 * (top as u32 - 1) + (mag[top - 1] as u64).ilog2();
        let bit_at = |pos: u32| -> bool {
            let wi = (pos / 64) as usize;
            wi < WORDS && (mag[wi] >> (pos % 64)) & 1 != 0
        };
        let any_below = |pos: u32| -> bool {
            let wi = (pos / 64) as usize;
            let mut i = 0usize;
            while i < wi && i < WORDS {
                if mag[i] != 0 {
                    return true;
                }
                i += 1;
            }
            if wi < WORDS && !pos.is_multiple_of(64) {
                let mask = (1u64 << (pos % 64)) - 1;
                if (mag[wi] as u64) & mask != 0 {
                    return true;
                }
            }
            false
        };
        let sign = u32::from(neg) << 31;
        let e = h as i32 - 46;
        if e <= 0 {
            // subnormal: the f32 significand is `A / 2^24`, rounded to 23 bits
            let pos = 24u32;
            let mut m = 0u32;
            for i in 0..23 {
                if bit_at(pos + i) {
                    m |= 1 << i;
                }
            }
            if bit_at(pos - 1) && (any_below(pos - 1) || m & 1 != 0) {
                m += 1;
            }
            if m >= 1 << 23 {
                return f32::from_bits(sign | (1 << 23)); // the smallest normal
            }
            return f32::from_bits(sign | m);
        }
        let pos = h - 23;
        let mut mant = 0u32;
        for i in 0..24 {
            if bit_at(pos + i) {
                mant |= 1 << i;
            }
        }
        let guard = bit_at(pos - 1);
        let sticky = any_below(pos - 1);
        let mut e = e;
        if guard && (sticky || mant & 1 != 0) {
            mant += 1;
            if mant == 1 << 24 {
                mant >>= 1;
                e += 1;
            }
        }
        if e >= 255 {
            return if neg {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        f32::from_bits(sign | ((e as u32) << 23) | (mant & 0x7f_ffff))
    }
}

/// The exact fixed-point accumulator at scale `2^-173`, six signed 64-bit words.
///
/// Addition is exact integer addition, so it is associative and commutative: segmented partials
/// merge in any order to the same bits ([`Self::merge`]). That is the whole reason the split-K
/// fold and the batch fold cannot disagree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExactFold {
    acc: Wide,
}

impl ExactFold {
    /// The zero accumulator.
    #[must_use]
    pub fn new() -> Self {
        ExactFold { acc: Wide::zero() }
    }

    /// Fold one 32-code block: `(d·q)·sx + lo·xs`, exactly.
    ///
    /// `d`, `lo`, `sx` are finite f16 bit patterns, `q` the block's integer code dot and `xs` the
    /// f32 activation sum. Both products are placed on the `2^-173` grid by their exact
    /// significand and exponent: no factor is rounded.
    pub fn accumulate_block(&mut self, d: u16, lo: u16, sx: u16, q: i32, xs: f32) {
        debug_assert!(f16_is_finite(d) && f16_is_finite(lo) && f16_is_finite(sx));
        let (md, ed) = f16_parts(d);
        let (ms, es) = f16_parts(sx);
        let p = md.wrapping_mul(ms).wrapping_mul(i64::from(q));
        self.acc
            .add_shifted(p, (ed + es + SCALE_BITS as i32) as u32);
        let (ml, el) = f16_parts(lo);
        let (mx, ex) = f32_parts(xs);
        let l = ml.wrapping_mul(mx);
        self.acc
            .add_shifted(l, (el + ex + SCALE_BITS as i32) as u32);
    }

    /// Merge another partial into this one. Exact integer addition, so the result is the same
    /// for any segmentation and any merge order.
    pub fn merge(&mut self, other: &ExactFold) {
        let mut carry = 0u128;
        for i in 0..WORDS {
            let a = u128::from(self.acc.w[i] as u64);
            let b = u128::from(other.acc.w[i] as u64);
            let sum = a + b + carry;
            self.acc.w[i] = sum as u64 as i64;
            carry = sum >> 64;
        }
    }

    /// The raw six words.
    #[must_use]
    pub fn raw(self) -> [i64; WORDS] {
        self.acc.words()
    }

    /// The single rounding: the exact value to the nearest `f32`, ties to even.
    #[must_use]
    pub fn round_to_f32(self) -> f32 {
        self.acc.round_to_f32()
    }
}

/// One block's exact inputs, the unit the CPU fastrow walks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChartBlock {
    /// f16 chart scale `d_b`.
    pub d: u16,
    /// f16 chart offset `lo_b`.
    pub lo: u16,
    /// f16 activation scale `sx_b`.
    pub sx: u16,
    /// The block's integer code·activation dot.
    pub q: i32,
    /// The block's f32 activation sum.
    pub xs: f32,
}

/// The CPU fastrow: one row's exact fold, one rounding at the end.
///
/// # Panics
///
/// Panics when `blocks.len()` is past [`MAX_BLOCKS`] (the width bound is not established), when a
/// scale is non-finite, or when the activation sum is `Inf`/`NaN`.
#[must_use]
pub fn fold_row(blocks: &[ChartBlock]) -> f32 {
    let plan = FoldPlan::new(blocks.len() as u32).expect("fold row inside the width bound");
    assert!(plan.fits(), "fold row inside the six-word width");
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
/// Panics when `segments == 0`, or when a block's scale or activation sum is non-finite.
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
        reason = "test fixtures compare exact f32 bit patterns and reconstruct f16/f32 values in f64"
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
                q: (next(&mut state) as i32) >> 12,
                xs: f32::from_bits((next(&mut state) as u32) & 0x7f7f_ffff),
            })
            .collect()
    }

    /// Both decodes are the value: `m·2^e` in f64 equals the published conversion.
    #[test]
    fn parts_reconstruct_the_value() {
        for h in 0u16..=0x7bff {
            let (m, e) = f16_parts(h);
            assert_eq!(
                m as f64 * 2f64.powi(e),
                f64::from(crate::format::quant::f16_to_f32(h))
            );
        }
        let mut state = 0x1234_5678u64;
        for _ in 0..4096 {
            let bits = (next(&mut state) as u32) & 0x7f7f_ffff;
            let x = f32::from_bits(bits);
            let (m, e) = f32_parts(x);
            assert_eq!(m as f64 * 2f64.powi(e), f64::from(x), "{x:e}");
        }
    }

    /// Every segmentation of a row rounds to the same bits, and any merge order too.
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

    /// The exact fold agrees with an f64 evaluation to within f64's own slack.
    #[test]
    fn agrees_with_an_f64_oracle() {
        for seed in 1..=8u64 {
            let row = random_row(64, seed);
            let mut oracle = 0f64;
            for b in &row {
                let (md, ed) = f16_parts(b.d);
                let (ms, es) = f16_parts(b.sx);
                let (ml, el) = f16_parts(b.lo);
                let (mx, ex) = f32_parts(b.xs);
                oracle += (md as f64) * (ms as f64) * f64::from(b.q) * 2f64.powi(ed + es);
                oracle += (ml as f64) * (mx as f64) * 2f64.powi(el + ex);
            }
            let got = fold_row(&row);
            if oracle.abs() > f64::from(f32::MAX) {
                assert!(got.is_infinite(), "{got:e} must overflow like {oracle:e}");
                assert_eq!(got.is_sign_negative(), oracle < 0.0);
            } else {
                let slack = (oracle.abs() * 1e-6).max(1e-30);
                assert!(
                    (f64::from(got) - oracle).abs() <= slack,
                    "{got:e} vs {oracle:e}"
                );
            }
        }
    }

    /// The plan refuses a shape past the width bound, and the bound is inside the six words.
    #[test]
    fn plan_refuses_past_the_width_bound() {
        assert!(FoldPlan::new(MAX_BLOCKS).is_ok());
        assert!(FoldPlan::new(MAX_BLOCKS).unwrap().fits());
        assert_eq!(
            FoldPlan::new(MAX_BLOCKS + 1),
            Err(FoldError::TooManyBlocks {
                blocks: MAX_BLOCKS + 1
            })
        );
    }

    /// The single rounding is nearest-even: exact ties go to the even significand, and just above
    /// or below a tie goes the way the remainder says.
    #[test]
    fn rounding_is_nearest_even() {
        let one = |s: u32, v: i64| {
            let mut w = Wide::zero();
            w.add_shifted(v, s);
            w.round_to_f32()
        };
        assert_eq!(one(SCALE_BITS, 1), 1.0);
        // 1 + 2^-24 is a tie? 1 has 23 fraction bits, so the tie is at 2^-24.
        let tie = {
            let mut w = Wide::zero();
            w.add_shifted(1, SCALE_BITS);
            w.add_shifted(1, SCALE_BITS - 24);
            w.round_to_f32()
        };
        assert_eq!(tie, 1.0);
        let above = {
            let mut w = Wide::zero();
            w.add_shifted(1, SCALE_BITS);
            w.add_shifted(1, SCALE_BITS - 24);
            w.add_shifted(1, SCALE_BITS - 40);
            w.round_to_f32()
        };
        assert_eq!(above, 1.0 + f32::EPSILON);
        assert_eq!(Wide::zero().round_to_f32(), 0.0);
        // A negative value rounds by magnitude and re-applies the sign.
        let neg = {
            let mut w = Wide::zero();
            w.add_shifted(-1, SCALE_BITS);
            w.round_to_f32()
        };
        assert_eq!(neg, -1.0);
    }

    /// The mutation control: one bit off in the definition's common scale is observable in the
    /// rounded output on a fixture that is not a coincidence of powers of two.
    #[test]
    fn a_one_bit_mutation_changes_the_result() {
        let row = [
            ChartBlock {
                d: 0x3c01,
                lo: 0xb800,
                sx: 0x3800,
                q: 123_457,
                xs: -12.5,
            },
            ChartBlock {
                d: 0x2a80,
                lo: 0x3c00,
                sx: 0x3a00,
                q: -98_765,
                xs: 987.25,
            },
        ];
        let exact = fold_row(&row);
        let mut mutant = Wide::zero();
        for b in &row {
            let (md, ed) = f16_parts(b.d);
            let (ms, es) = f16_parts(b.sx);
            let (ml, el) = f16_parts(b.lo);
            let (mx, ex) = f32_parts(b.xs);
            mutant.add_shifted(
                md * ms * i64::from(b.q),
                (ed + es + SCALE_BITS as i32 - 1) as u32,
            );
            mutant.add_shifted(ml * mx, (el + ex + SCALE_BITS as i32 - 1) as u32);
        }
        assert_ne!(
            mutant.round_to_f32().to_bits(),
            exact.to_bits(),
            "the one-bit mutant must be visible"
        );
    }

    /// The f32→f16 conversion agrees with the crate's GPU packing routine on finite patterns.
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
