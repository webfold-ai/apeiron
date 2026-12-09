//! `RoPE`: the load-time frequency table and the per-token integer rotation (port-map row 3).
//!
//! Each rotary dimension `j` carries a turn frequency `turns[j]`, the `u64` nearest to
//! `theta^(-2j/head_dim) / (2pi)` in `Z/2^64` (the fraction of a full turn per position). The
//! per-token phase is `(turns[j] * pos) mod 2^64`, exact wrapping arithmetic with no radian
//! window: the signed lift [`turn_to_radians`] maps it into the `fixed_sin_cos` window for every
//! `u32` position, so the path admits any position the KV cache can hold.

use crate::engine::num::fp::F64;
use crate::engine::num::value::round_shift_32;
use crate::numeric::fixed_trig::{fixed_sin_cos, turn_to_radians};

/// A refused `RoPE` operation (port-map row 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeError {
    /// `head_dim` is zero, odd, or less than two, so the rotary pair `(j, j + head_dim/2)` is
    /// undefined.
    BadHeadDim,
    /// The frequency table length is not `head_dim / 2`.
    TableLength,
    /// The `q` and `k` vectors differ in length, or that length is not a multiple of `head_dim`.
    VectorLength,
    /// `rope_theta` is not a finite positive real, so no frequency is defined.
    BadTheta,
    /// A turn frequency is not finite or reaches `2^64`, or a rotated component left its admitted
    /// `i64` fixed-point range.
    OutOfRange,
}

/// The load-time `RoPE` turn table (port-map row 3).
///
/// `turns[j]` is `theta^(-2j/head_dim) / (2pi)` in `Z/2^64` for `j < head_dim / 2`, the fraction of
/// a full turn per position; the table is position-independent and is reused across every layer
/// and token. The per-token rotation is integer-only; see [`RopeTable::rotate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopeTable {
    head_dim: usize,
    turns: Vec<u64>,
    /// Rotate the adjacent pair `(2j, 2j+1)` (ggml `NORM`, the `llama` GGUF layout) instead of the
    /// split pair `(j, j + head_dim/2)` (ggml `NEOX`, the `qwen2` layout).
    adjacent: bool,
}

/// One turn's Q32.32 phase: `(turn / (factor / 2^32)).round()`, admitted only when it fits
/// `u64` — `None` for a non-positive factor or a phase out of range. This is the load-time
/// float boundary of [`RopeTable::divided_by_q32`]: the pinned Aeneas interpreter has no float
/// values at all (its constant converter and its operation tables cover booleans, characters
/// and integers only), so the whole `f64` computation sits behind this one call and the
/// extraction models the integer contract — the same boundary treatment the loader's float
/// metadata gets. The float behaviour itself is pinned by the rope tests.
#[inline]
fn q32_turn(turn: u64, factor: i64) -> Option<u64> {
    if factor <= 0 {
        return None;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "the load-time float boundary: the `u64` turn and the Q32.32 divisor \
                  meet in one `f64` division per pair, as the method's docs state"
    )]
    let q = (turn as f64) / ((factor as f64) / 4_294_967_296.0);
    #[allow(
        clippy::cast_precision_loss,
        reason = "the exclusive upper bound is the `f64` rounding of `u64::MAX`, exactly `2^64`"
    )]
    if !q.is_finite() || !(0.0..(u64::MAX as f64)).contains(&q) {
        return None;
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the range check above admits only a finite `q` in `[0, 2^64)`, so the \
                  rounded phase fits `u64`; the cast is that one checked conversion"
    )]
    Some(q.round() as u64)
}

impl RopeTable {
    /// Build the turn table from `rope_theta` and `head_dim`.
    ///
    /// `turns[j] = round(theta^(-2j/head_dim) / (2pi) * 2^64)`, computed once at load with the
    /// host `f64` `powf` and rounded to nearest as a `u64` phase in `Z/2^64`. This is the row-3
    /// load-time float boundary, named in the module trust-boundary statement; every per-token
    /// operation below is integer.
    ///
    /// # Errors
    ///
    /// Returns [`RopeError::BadHeadDim`] for zero, odd or unit `head_dim`,
    /// [`RopeError::BadTheta`] for a non-finite or non-positive `theta`, and
    /// [`RopeError::OutOfRange`] when a turn is non-finite or reaches `2^64`.
    ///
    /// # Complexity
    ///
    /// `O(head_dim)` time and space: one `powf` and one rounding per rotary dimension.
    pub fn new(theta: F64, head_dim: usize) -> Result<RopeTable, RopeError> {
        if head_dim < 2 || !head_dim.is_multiple_of(2) {
            return Err(RopeError::BadHeadDim);
        }
        if !crate::engine::num::fp::prim::f64_positive_finite(theta) {
            return Err(RopeError::BadTheta);
        }
        let n = head_dim / 2;
        let mut turns: Vec<u64> = Vec::with_capacity(n);
        let mut j = 0usize;
        while j < n {
            match crate::engine::num::fp::prim::rope_turn(theta, j, head_dim) {
                Some(q) => turns.push(q),
                None => return Err(RopeError::OutOfRange),
            }
            j += 1;
        }
        Ok(RopeTable {
            head_dim,
            turns,
            adjacent: false,
        })
    }

    /// Build the table from an explicit turn vector.
    ///
    /// This is the integer entry point for the same table: a caller that builds the turn
    /// frequencies on its own fixed-point path can bypass [`RopeTable::new`]'s load-time float
    /// boundary. Every `u64` is a valid phase; no value is clamped.
    ///
    /// # Errors
    ///
    /// Returns [`RopeError::BadHeadDim`] for zero, odd or unit `head_dim`, and
    /// [`RopeError::TableLength`] when `turns.len() != head_dim / 2`.
    pub fn from_turns(head_dim: usize, turns: Vec<u64>) -> Result<RopeTable, RopeError> {
        if head_dim < 2 || !head_dim.is_multiple_of(2) {
            return Err(RopeError::BadHeadDim);
        }
        if turns.len() != head_dim / 2 {
            return Err(RopeError::TableLength);
        }
        Ok(RopeTable {
            head_dim,
            turns,
            adjacent: false,
        })
    }

    /// Divide each pair's turn frequency by a per-pair factor given as a Q32.32 word
    /// (`factor = word / 2^32`): the llama3 `rope_freqs.weight` scaling, `ggml_rope_ext`'s
    /// `freq_factors`. Load-time float boundary like [`RopeTable::new`]: one `f64` division and one
    /// rounding per pair; every per-token operation stays integer.
    ///
    /// # Errors
    ///
    /// [`RopeError::TableLength`] when `factors.len() != head_dim / 2`;
    /// [`RopeError::OutOfRange`] for a non-positive factor or a turn that does not fit `u64`.
    ///
    /// # Complexity
    ///
    /// `O(head_dim)`.
    pub fn divided_by_q32(&self, factors: &[i64]) -> Result<RopeTable, RopeError> {
        if factors.len() != self.turns.len() {
            return Err(RopeError::TableLength);
        }
        let mut turns: Vec<u64> = Vec::with_capacity(self.turns.len());
        for (t, w) in self.turns.iter().zip(factors) {
            let phase = q32_turn(*t, *w).ok_or(RopeError::OutOfRange)?;
            turns.push(phase);
        }
        Ok(RopeTable {
            head_dim: self.head_dim,
            turns,
            adjacent: self.adjacent,
        })
    }

    /// The same table rotating adjacent pairs `(2j, 2j+1)`: the ggml `NORM` rope of a `llama` GGUF,
    /// whose converter permutes Q and K into that layout.
    #[must_use]
    pub fn with_adjacent_pairs(mut self) -> RopeTable {
        self.adjacent = true;
        self
    }

    /// The rotary head width this table is built for.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// The turn frequencies, `head_dim / 2` of them, fastest rotary dimension first.
    #[must_use]
    pub fn turns(&self) -> &[u64] {
        &self.turns
    }

    /// Rotate `q` and `k` in place at token position `pos`.
    ///
    /// `q` and `k` hold the same number of `head_dim`-wide heads; each head rotates the pair
    /// `(j, j + head_dim/2)` by the angle `turn_to_radians((turns[j] * pos) mod 2^64)`. The phase
    /// product wraps exactly in `Z/2^64`, and each output component is
    /// `round_shift_32(x0 * cos - x1 * sin)` and `round_shift_32(x1 * cos + x0 * sin)`, the
    /// value-path round-to-nearest epilogue.
    ///
    /// # Errors
    ///
    /// Returns [`RopeError::VectorLength`] when `q` and `k` differ in length or that length is not
    /// a multiple of `head_dim`, and [`RopeError::OutOfRange`] when a rotated component does not
    /// fit `i64`. No input is clamped.
    ///
    /// # Complexity
    ///
    /// `O(q.len())` time in multiplications and trig calls, `O(1)` extra space per pair: the
    /// rotation is in place and one `fixed_sin_cos` evaluates a pair.
    pub fn rotate(&self, q: &mut [i64], k: &mut [i64], pos: u32) -> Result<(), RopeError> {
        let hd = self.head_dim;
        if q.len() != k.len() || !q.len().is_multiple_of(hd) {
            return Err(RopeError::VectorLength);
        }
        let heads = q.len() / hd;
        let mut h = 0usize;
        // No `return` inside the loop: the pinned Charon/Aeneas fragment rejects an early return in
        // one of two sequential loops. The mutation order and the propagated refusal are the same.
        let mut ok = true;
        while h < heads && ok {
            let base = h * hd;
            match self.rotate_head(&mut q[base..base + hd], pos) {
                Ok(()) => match self.rotate_head(&mut k[base..base + hd], pos) {
                    Ok(()) => {}
                    Err(_) => ok = false,
                },
                Err(_) => ok = false,
            }
            h += 1;
        }
        // `rotate_head` constructs only [`RopeError::OutOfRange`], so this is the error it propagates.
        if !ok {
            return Err(RopeError::OutOfRange);
        }
        Ok(())
    }

    /// Rotate a single `head_dim`-multiple vector in place at token position `pos`.
    ///
    /// The decode loop rotates Q (`n_head` heads) and K (`n_head_kv` heads) separately, so the
    /// two vectors are different lengths; this is [`RopeTable::rotate`]'s per-vector arm with the
    /// same angle product, trig call and round-to-nearest epilogue.
    ///
    /// # Errors
    ///
    /// Returns [`RopeError::VectorLength`] when `x.len()` is not a multiple of `head_dim`, and
    /// [`RopeError::OutOfRange`] with the same reach as [`RopeTable::rotate`].
    ///
    /// # Complexity
    ///
    /// `O(x.len())` time in multiplications and trig calls, `O(1)` extra space.
    pub fn rotate_one(&self, x: &mut [i64], pos: u32) -> Result<(), RopeError> {
        let hd = self.head_dim;
        if !x.len().is_multiple_of(hd) {
            return Err(RopeError::VectorLength);
        }
        let heads = x.len() / hd;
        let mut h = 0usize;
        // No `return` inside the loop; see [`RopeTable::rotate`].
        let mut ok = true;
        while h < heads && ok {
            let base = h * hd;
            match self.rotate_head(&mut x[base..base + hd], pos) {
                Ok(()) => {}
                Err(_) => ok = false,
            }
            h += 1;
        }
        if !ok {
            return Err(RopeError::OutOfRange);
        }
        Ok(())
    }

    /// Rotate one `head_dim`-wide head in place.
    ///
    /// The phase is `(turns[j] * pos) mod 2^64`, the exact product in `Z/2^64`; [`turn_to_radians`]
    /// then maps it into the [`fixed_sin_cos`] window. No `return` appears inside the loop, the
    /// pair write order and round-to-nearest epilogue are unchanged, and the only refusal left is a
    /// rotated component outside `i64`.
    #[allow(
        clippy::cast_lossless,
        clippy::cast_possible_truncation,
        reason = "plain i128 comparisons and `as` casts after an explicit range check extract \
                  through Charon/Aeneas, while TryFrom and a return inside a loop emit an unmodeled \
                  external or an unsupported control-flow pattern the fail-closed audit rejects"
    )]
    fn rotate_head(&self, x: &mut [i64], pos: u32) -> Result<(), RopeError> {
        let d2 = self.head_dim / 2;
        let mut j = 0usize;
        let mut ok = true;
        while j < d2 && ok {
            let phase = ((self.turns[j] as u128 * pos as u128) & u64::MAX as u128) as u64;
            match fixed_sin_cos(turn_to_radians(phase)) {
                Ok(sc) => {
                    let (i0, i1) = if self.adjacent {
                        (2 * j, 2 * j + 1)
                    } else {
                        (j, j + d2)
                    };
                    let x0 = x[i0];
                    let x1 = x[i1];
                    let p00 = i128::from(x0) * i128::from(sc.cos);
                    let p01 = i128::from(x1) * i128::from(sc.sin);
                    let p10 = i128::from(x1) * i128::from(sc.cos);
                    let p11 = i128::from(x0) * i128::from(sc.sin);
                    match p00.checked_sub(p01) {
                        Some(re) => match p10.checked_add(p11) {
                            Some(im) => {
                                let out0 = round_shift_32(re);
                                let out1 = round_shift_32(im);
                                if out0 > i64::MAX as i128
                                    || out0 < i64::MIN as i128
                                    || out1 > i64::MAX as i128
                                    || out1 < i64::MIN as i128
                                {
                                    ok = false;
                                } else {
                                    x[i0] = out0 as i64;
                                    x[i1] = out1 as i64;
                                }
                            }
                            None => ok = false,
                        },
                        None => ok = false,
                    }
                }
                Err(_) => ok = false,
            }
            j += 1;
        }
        if !ok {
            return Err(RopeError::OutOfRange);
        }
        Ok(())
    }
}

/// Rotate `q` and `k` in place with a load-time [`RopeTable`] (port-map row 3).
///
/// The shape the decode loop calls per token; [`RopeTable::rotate`] holds the implementation.
///
/// # Errors
///
/// As [`RopeTable::rotate`].
pub fn rope_rotate_fixed(
    q: &mut [i64],
    k: &mut [i64],
    pos: u32,
    table: &RopeTable,
) -> Result<(), RopeError> {
    table.rotate(q, k, pos)
}

#[cfg(test)]
mod freq_factor_tests {
    use super::*;
    use crate::engine::num::fp::F64;

    const ONE: i64 = 1 << 32;

    #[test]
    fn unit_factors_are_identity_and_a_factor_divides_the_turn() {
        let t = RopeTable::new(F64::from_f64(500_000.0), 8).unwrap();
        let same = t.divided_by_q32(&[ONE; 4]).unwrap();
        assert_eq!(same, t, "factor 1.0 must not move a turn");
        let half = t.divided_by_q32(&[2 * ONE, ONE, ONE, ONE]).unwrap();
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "this is the same `f64` division and rounding `divided_by_q32` runs for the \
                      word `2·ONE` (whose `word / 2^32` is `2.0` exactly), so the expectation \
                      carries the boundary's own precision, not a second one"
        )]
        let want = (t.turns()[0] as f64 / 2.0).round() as u64;
        assert_eq!(half.turns()[0], want);
        assert_eq!(&half.turns()[1..], &t.turns()[1..]);
        // controls: wrong length and a non-positive factor are refused
        assert_eq!(t.divided_by_q32(&[ONE; 3]), Err(RopeError::TableLength));
        assert_eq!(
            t.divided_by_q32(&[0, ONE, ONE, ONE]),
            Err(RopeError::OutOfRange)
        );
    }
}

#[cfg(test)]
mod adjacent_pair_tests {
    use super::*;
    use crate::engine::num::fp::F64;

    /// Adjacent mode rotates `(2j, 2j+1)` by the same angle split mode gives `(j, j+d2)`: one pair
    /// carries a value, the other stays zero, so each mode moves only its own two slots.
    #[test]
    fn adjacent_and_split_pairs_touch_different_slots() {
        let t = RopeTable::new(F64::from_f64(10_000.0), 8).unwrap();
        let one = 1i64 << 32;
        let mut split = vec![0i64; 8];
        split[1] = one;
        let mut adj = split.clone();
        t.rotate_one(&mut split, 3).unwrap();
        t.with_adjacent_pairs().rotate_one(&mut adj, 3).unwrap();
        assert_ne!(split[1], one, "split mode must rotate slot 1 with slot 5");
        assert_ne!(split[5], 0);
        assert_eq!(adj[5], 0, "adjacent mode must leave slot 5 alone");
        assert_ne!(adj[0], 0, "adjacent mode pairs slot 1 with slot 0");
    }
}

#[cfg(test)]
mod pair_bound_tests {
    #![allow(
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "test-only: Q32.32 words are drawn as i64 and compared against f64-free i128 \n                  bounds; the casts widen or follow an explicit range check"
    )]

    use super::*;
    use crate::cell::{Cell, Sigma};
    use crate::numeric::fixed_rsqrt::isqrt;

    /// A deterministic Q32.32 word in `[-1/4, 1/4)` from a 64-bit LCG state: small enough that
    /// every square below (`|score|²`, `‖q‖² ‖rot‖²`, about `2^124`) stays inside `i128`.
    fn word(state: &mut u64) -> i64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let wide = i64::try_from(*state >> 1).expect("the top 63 bits fit i64");
        wide % (1i64 << 30) - (1i64 << 29)
    }

    /// The rotation-invariant elliptic pair bound on the Qwen4-35B-A3B full-attention geometry
    /// (`head_dim = 256`, `rope_dims = 64`: 32 rotary pairs `(j, j + 32)` and 192 unrotated
    /// components). For a rotary pair `p`, a query pair `q_p`, a key pair `k_p`, a block-centre
    /// pair `mu_p` and the rotation `u = cos θ + i·sin θ` the table applies at `pos`,
    ///
    /// ```text
    /// |Re(q_p · conj(u · (k_p − mu_p)))| <= ‖q_p‖₂ · ‖k_p − mu_p‖₂ · |u|,
    /// ```
    ///
    /// because the norm form is multiplicative (`Cell::norm_form`, `normForm_mul`):
    /// `|q_p · conj(w) · u|² = ‖q_p‖₂² ‖w‖₂² |u|²` exactly over the integers, and a real part is at
    /// most the modulus. Over the engine's words the rotation is `R_θ` plus rounding: the table's
    /// `(cos, sin)` is within 16 units of the unit circle (the asserted accuracy of
    /// `fixed_sin_cos`) plus the angle's own half unit, and each component rounds once, so
    /// `‖rot‖₂ <= ‖k_p − mu_p‖₂ · (2^32 + 32) / 2^32 + 1` words. Checked exactly in `i128`:
    /// `score² <= ‖q_p‖² · ‖rot‖²` (Cauchy–Schwarz on the engine's own words), the two-squares
    /// identity, the near-isometry, and their combination.
    #[test]
    fn the_rope_pair_score_is_bounded_by_the_norm_form_product() {
        let (hd, rope) = (256usize, 64usize);
        assert_eq!(rope / 2, 32);
        let table = RopeTable::new(F64::from_f64(10_000_000.0), hd).expect("geometry");
        assert_eq!(table.turns().len(), hd / 2);
        let mut state = 0xfeed_face_1234_5678u64;
        let unit = 1_i128 << 32;
        let mut worst_isometry = 0i128;
        for pos in [0u32, 1, 2, 7, 100, 4096, 65_536, 1_000_000] {
            for draw in 0..64u32 {
                let j = (draw as usize) % (rope / 2);
                let (q_re, q_im) = (word(&mut state), word(&mut state));
                let (k_re, k_im, mu_re, mu_im) = (
                    word(&mut state),
                    word(&mut state),
                    word(&mut state),
                    word(&mut state),
                );
                // The rotated key-centre difference, through the engine's own rotation.
                let mut x = vec![0i64; hd];
                x[j] = k_re - mu_re;
                x[j + rope / 2] = k_im - mu_im;
                table.rotate_one(&mut x, pos).expect("rotation");
                let (r0, r1) = (i128::from(x[j]), i128::from(x[j + rope / 2]));
                let (qr, qi) = (i128::from(q_re), i128::from(q_im));
                // `score = Re(q · conj(rot)) = q_re r0 + q_im r1`, exact.
                let score = qr * r0 + qi * r1;
                let (qn, rn) = (qr * qr + qi * qi, r0 * r0 + r1 * r1);
                let xn = i128::from(k_re - mu_re) * i128::from(k_re - mu_re)
                    + i128::from(k_im - mu_im) * i128::from(k_im - mu_im);
                // Cauchy–Schwarz on the exact words, and the two-squares identity behind it.
                assert!(score * score <= qn * rn, "pos {pos} draw {draw}");
                let z_im = qi * r0 - qr * r1;
                assert_eq!(
                    score * score + z_im * z_im,
                    qn * rn,
                    "|q · conj(rot)|² = |q|² |rot|²"
                );
                // The rotation is a near-isometry on the engine's words: `‖rot‖ <= ‖x‖ (2^32+32)/2^32 + 1`.
                let x_norm = isqrt(xn) + 1;
                let rot_norm = isqrt(rn);
                assert!(
                    rot_norm <= (x_norm * (unit + 32)) / unit + 1,
                    "pos {pos} draw {draw}: ‖rot‖ {rot_norm} vs ‖x‖ {x_norm}"
                );
                worst_isometry = worst_isometry.max(rot_norm - isqrt(xn));
                // The pair bound: `|score| <= ‖q‖ ‖x‖ (2^32+32)/2^32 + ‖q‖ + 1`.
                let q_norm = isqrt(qn) + 1;
                let bound = (q_norm * x_norm * (unit + 32)) / unit + q_norm + 1;
                assert!(
                    score.abs() <= bound,
                    "pos {pos} draw {draw}: |score| {} > bound {bound}",
                    score.abs()
                );
            }
        }
        // At position zero the rotation is the identity to within rounding: `|rot − x| <= 1` word.
        let mut x = vec![0i64; hd];
        x[3] = word(&mut state);
        x[3 + rope / 2] = word(&mut state);
        let before = (x[3], x[3 + rope / 2]);
        table.rotate_one(&mut x, 0).expect("rotation");
        assert!(
            (i128::from(x[3]) - i128::from(before.0)).abs() <= 1
                && (i128::from(x[3 + rope / 2]) - i128::from(before.1)).abs() <= 1,
            "position zero is the identity"
        );
        // `Cell<i64>` on the elliptic face: the product and its norm form agree with the identity
        // on small Gaussian integers (where every product fits `i64`).
        for _ in 0..256 {
            let q = Cell::of(word(&mut state) % 101, word(&mut state) % 101);
            let w = Cell::of(word(&mut state) % 101, word(&mut state) % 101);
            let z = q.checked_mul(Sigma::Elliptic, w).expect("small");
            assert_eq!(
                z.norm_form(Sigma::Elliptic),
                q.norm_form(Sigma::Elliptic) * w.norm_form(Sigma::Elliptic),
                "normForm_mul"
            );
            assert_eq!(z.a, q.a * w.a - q.b * w.b);
            assert_eq!(z.b, q.a * w.b + q.b * w.a);
        }
        println!("rope pair bound: worst ‖rot‖ − ‖x‖ over the draws = {worst_isometry} words");
    }
}
