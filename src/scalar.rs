//! The scalars a cell is built from.
//!
//! The algebra needs a commutative ring. Which one is a choice with consequences: `i64` is the
//! fast lattice and cannot represent a half, so the nontrivial idempotents `(1 +/- j)/2` do not
//! live in it. That is not a reason to weaken the claim -- it is a reason to have a scalar that
//! holds them.
//!
//! [`Dyadic`] is that scalar: a mantissa and a power-of-two scale, `m / 2^e`. The same shape a
//! float has, minus the rounding -- a float is a sign, an exponent and a mantissa, and its
//! inexactness is that it truncates the mantissa to a fixed width. `Dyadic` is exact in that
//! sense, but it is **not** a total ring either: the mantissa is a fixed `i128` and the scale a
//! `u32`, so alignment, multiplication and scale growth can exceed the representation. The
//! `checked_*` methods return `None` there, and the [`Ring`]/[`Halve`] implementations panic
//! rather than dropping bits silently.
//!
//! The split is expressed in the bounds rather than in a comment. [`Ring`] is what the algebra
//! needs; [`Halve`] is the extra thing the idempotents need. `i64` implements the first and not
//! the second, so a construction that requires a half will not compile over `i64` -- which is the
//! honest form of "that theorem does not transfer".

use std::fmt::Debug;

/// A commutative ring: what the two-slot algebra is built over.
///
/// It deliberately does **not** require `Debug`: the algebra is arithmetic, and a formatting
/// supertrait would drag `core::fmt` into the extracted Lean model through
/// `Aeneas.Std.core.fmt.Formatter` for no arithmetic reason. Types that want `Debug` derive it.
pub trait Ring: Copy + PartialEq {
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;

    #[must_use]
    /// Ring addition.
    fn add(self, other: Self) -> Self;
    #[must_use]
    /// Ring subtraction.
    fn sub(self, other: Self) -> Self;
    #[must_use]
    /// Ring multiplication.
    fn mul(self, other: Self) -> Self;
    #[must_use]
    /// The ring element an integer names.
    fn from_i64(v: i64) -> Self;
}

/// A ring in which two is invertible.
///
/// The nontrivial idempotents are `(1 +/- j)/2` and the change into the null basis is
/// `a = (u + l)/2`, so both need exactly this and nothing more. Splitting it out is what makes
/// `Idempotents::exists_nontrivial_idempotent_iff_disc_pos` available over a scalar that has
/// halves and unavailable over one that does not, at compile time.
pub trait Halve: Ring {
    #[must_use]
    /// Division by two, exactly. What the idempotents need and `i64` cannot give.
    fn halve(self) -> Self;
}

/// A narrow ring, for proof only.
///
/// The algebra's laws are polynomial identities: `mul_assoc` is an equality of two polynomials in
/// the scalar variables, with integer coefficients, and such an identity holds in *every*
/// commutative ring or in none. It says nothing about a width.
///
/// A bit-precise checker does not know that. It bit-blasts a multiply to the width of the type
/// whatever the operands hold, so the same identity that decides in a second over 8 bits does not
/// return over 64. Proving it here is proving the structure; the engine keeps using `i64`.
impl Ring for i8 {
    const ZERO: Self = 0;
    const ONE: Self = 1;

    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    fn sub(self, other: Self) -> Self {
        self.wrapping_sub(other)
    }
    fn mul(self, other: Self) -> Self {
        self.wrapping_mul(other)
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "The narrowing is the caller's declared intent -- this is the `i64` -> `Self` direction \
                      of a scalar conversion whose contract is wrapping, matching the rest of the trait."
    )]
    fn from_i64(v: i64) -> Self {
        v as Self
    }
}

impl Ring for i64 {
    const ZERO: Self = 0;
    const ONE: Self = 1;

    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    fn sub(self, other: Self) -> Self {
        self.wrapping_sub(other)
    }
    fn mul(self, other: Self) -> Self {
        self.wrapping_mul(other)
    }
    fn from_i64(v: i64) -> Self {
        v
    }
}

/// A dyadic rational, `m / 2^e`, kept normalised.
///
/// Exact for `+`, `-` and `*` **when the result fits**: the mantissa is an `i128` and the scale a
/// `u32`. It is not a total ring. Aligning two values at very different scales, multiplying two
/// large mantissas, or growing the scale can exceed the representation, and the `checked_*` methods
/// return `None` for those cases instead of dropping bits. The [`Ring`] and [`Halve`]
/// implementations are correspondingly partial: they panic on an unrepresentable result rather than
/// returning a silently wrong one. That boundary is the correction to the previous `aligned`, which
/// shifted the smaller mantissa up by a plain `<<` and discarded the overflow without saying so.
///
/// Trailing zero bits are stripped from the mantissa, so equality is structural and `1/2` has one
/// representation rather than an infinite family.
#[derive(Debug, Clone, Copy)]
pub struct Dyadic {
    mantissa: i128,
    scale: u32,
}

/// Shift `value` left by `bits`, or `None` if any bit would be lost or the shift is out of range.
///
/// `i128`'s `<<` discards the shifted-out high bits silently, which is exactly how an aligned sum
/// can drop a term and still compare equal to a wrong answer. `value == 0` is representable at
/// every scale, so it is allowed even for an out-of-range `bits`.
fn checked_shl_exact(value: i128, bits: u32) -> Option<i128> {
    if value == 0 {
        return Some(0);
    }
    if bits >= i128::BITS {
        return None;
    }
    let shifted = value << bits;
    (shifted >> bits == value).then_some(shifted)
}

impl Dyadic {
    /// `m / 2^e`, normalised.
    #[must_use]
    pub fn new(mantissa: i128, scale: u32) -> Self {
        Self { mantissa, scale }.normalised()
    }

    /// A whole number.
    #[must_use]
    pub fn whole(v: i64) -> Self {
        Self {
            mantissa: i128::from(v),
            scale: 0,
        }
    }

    /// Strip the common factors of two, so equal values compare equal.
    fn normalised(self) -> Self {
        if self.mantissa == 0 {
            return Self {
                mantissa: 0,
                scale: 0,
            };
        }
        let shed = self.mantissa.trailing_zeros().min(self.scale);
        Self {
            mantissa: self.mantissa >> shed,
            scale: self.scale - shed,
        }
    }

    /// Both values at a common scale, for adding, or `None` if raising either to that scale would
    /// lose bits.
    fn checked_aligned(self, other: Self) -> Option<(i128, i128, u32)> {
        let scale = self.scale.max(other.scale);
        let a = checked_shl_exact(self.mantissa, scale - self.scale)?;
        let b = checked_shl_exact(other.mantissa, scale - other.scale)?;
        Some((a, b, scale))
    }

    /// `self + other`, or `None` if the aligned sum is not representable.
    #[must_use]
    pub fn checked_add(self, other: Self) -> Option<Self> {
        let (a, b, scale) = self.checked_aligned(other)?;
        Some(Self::new(a.checked_add(b)?, scale))
    }

    /// `self - other`, or `None` if the aligned difference is not representable.
    #[must_use]
    pub fn checked_sub(self, other: Self) -> Option<Self> {
        let (a, b, scale) = self.checked_aligned(other)?;
        Some(Self::new(a.checked_sub(b)?, scale))
    }

    /// `self * other`, or `None` if the product mantissa or the combined scale overflows.
    #[must_use]
    pub fn checked_mul(self, other: Self) -> Option<Self> {
        let mantissa = self.mantissa.checked_mul(other.mantissa)?;
        let scale = self.scale.checked_add(other.scale)?;
        Some(Self::new(mantissa, scale))
    }

    /// `self / 2`, or `None` if the scale would overflow.
    #[must_use]
    pub fn checked_halve(self) -> Option<Self> {
        Some(Self::new(self.mantissa, self.scale.checked_add(1)?))
    }

    /// The exact numerator and its power-of-two denominator.
    #[must_use]
    pub const fn parts(self) -> (i128, u32) {
        (self.mantissa, self.scale)
    }

    /// Whether this is a whole number.
    #[must_use]
    pub const fn is_whole(self) -> bool {
        self.scale == 0
    }
}

impl PartialEq for Dyadic {
    fn eq(&self, other: &Self) -> bool {
        let a = self.normalised();
        let b = other.normalised();
        a.mantissa == b.mantissa && a.scale == b.scale
    }
}

impl Eq for Dyadic {}

impl Ring for Dyadic {
    const ZERO: Self = Self {
        mantissa: 0,
        scale: 0,
    };
    const ONE: Self = Self {
        mantissa: 1,
        scale: 0,
    };

    /// # Panics
    ///
    /// Panics if the aligned sum is not representable. Use [`Dyadic::checked_add`] to handle that
    /// case; the [`Ring`] trait cannot express it.
    fn add(self, other: Self) -> Self {
        self.checked_add(other)
            .expect("dyadic addition overflow: the aligned sum is not representable")
    }

    /// # Panics
    ///
    /// Panics if the aligned difference is not representable. Use [`Dyadic::checked_sub`] to handle
    /// that case.
    fn sub(self, other: Self) -> Self {
        self.checked_sub(other)
            .expect("dyadic subtraction overflow: the aligned difference is not representable")
    }

    /// # Panics
    ///
    /// Panics if the product mantissa or the combined scale overflows. Use [`Dyadic::checked_mul`]
    /// to handle that case.
    fn mul(self, other: Self) -> Self {
        self.checked_mul(other)
            .expect("dyadic multiplication overflow: mantissa or scale exceeds its representation")
    }

    fn from_i64(v: i64) -> Self {
        Self::whole(v)
    }
}

impl Halve for Dyadic {
    /// # Panics
    ///
    /// Panics if the scale would overflow. Use [`Dyadic::checked_halve`] to handle that case.
    fn halve(self) -> Self {
        self.checked_halve()
            .expect("dyadic halving overflow: scale exceeds u32")
    }
}

/// Deterministic Miller–Rabin for every `u64` (Miller 1976, Rabin 1980): the first twelve primes
/// are a witness set below `2^64` (Sorenson and Webster 2015). This is the compile-time check of
/// [`ZMod`]'s modulus.
///
/// # Complexity
///
/// `O(12 · 64)` modular multiplications, `O(1)` space.
const fn is_prime_u64(candidate: u64) -> bool {
    const WITNESSES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if candidate < 2 {
        return false;
    }
    let mut small = 0usize;
    while small < WITNESSES.len() {
        if candidate.is_multiple_of(WITNESSES[small]) {
            return candidate == WITNESSES[small];
        }
        small += 1;
    }
    // Write `candidate - 1 = odd · 2^shifts`.
    let mut odd = candidate - 1;
    let mut shifts = 0u32;
    while odd.is_multiple_of(2) {
        odd /= 2;
        shifts += 1;
    }
    let mut witness = 0usize;
    while witness < WITNESSES.len() {
        let mut power = pow_mod_u64(WITNESSES[witness], odd, candidate);
        if power != 1 && power != candidate - 1 {
            let mut round = 1u32;
            let mut composite = true;
            while round < shifts {
                power = mul_mod_u64(power, power, candidate);
                if power == candidate - 1 {
                    composite = false;
                    break;
                }
                round += 1;
            }
            if composite {
                return false;
            }
        }
        witness += 1;
    }
    true
}

/// `a · b mod m` through `u128`, so every `u64` pair is admitted.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the remainder is below m <= u64::MAX, so the narrowing loses nothing"
)]
const fn mul_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % (m as u128)) as u64
}

/// `base^e mod m` by binary exponentiation; `O(log e)` multiplications, `O(1)` space.
const fn pow_mod_u64(mut base: u64, mut e: u64, m: u64) -> u64 {
    let mut acc = 1 % m;
    while e > 0 {
        if e & 1 == 1 {
            acc = mul_mod_u64(acc, base, m);
        }
        base = mul_mod_u64(base, base, m);
        e >>= 1;
    }
    acc
}

/// `Z / pZ`, the integers modulo an odd prime `p = P`: the residue ring of the wide-prime CRT
/// (`crt_complex::zmod_crt`).
///
/// A value is its canonical residue in `[0, P)`, so equality is structural. `P` is checked to be
/// an odd prime when the type is instantiated (every constructor evaluates the check in a `const`
/// block), and that is what makes the rest total: every non-zero value has an inverse (Fermat's
/// little theorem) and two is invertible, so [`Halve`] is implemented. `i64` implements [`Ring`]
/// and not [`Halve`]; `ZMod<P>` implements both, so the idempotent constructions compile over it.
/// The arithmetic is exact and admits every `u64` prime: `mul` widens to `u128` before reducing.
///
/// A composite or even `P` does not compile:
///
/// ```compile_fail
/// use apeiron::scalar::ZMod;
/// let composite = ZMod::<4>::ONE;
/// let even = ZMod::<2>::ONE;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ZMod<const P: u64>(u64);

/// `v mod P` for a `u128` product of two residues.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the remainder is below P <= u64::MAX, so the narrowing loses nothing"
)]
const fn rem_u128<const P: u64>(v: u128) -> u64 {
    (v % (P as u128)) as u64
}

impl<const P: u64> ZMod<P> {
    /// The modulus, an odd prime.
    pub const MODULUS: u64 = P;

    /// The value whose canonical residue is `r`.
    ///
    /// # Panics
    ///
    /// Panics at compile time when `P` is not an odd prime (the call is then never a program),
    /// and at run time when `r >= P`.
    #[must_use]
    pub const fn from_residue(r: u64) -> Self {
        const {
            assert!(is_prime_u64(P), "ZMod<P>: P must be prime");
            assert!(
                P % 2 == 1,
                "ZMod<P>: P must be odd, so that two is invertible"
            );
        }
        assert!(r < P, "ZMod residue out of range");
        Self(r)
    }

    /// `v mod P`, Euclidean: the value lies in `[0, P)` for every `v`, negative or not.
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "rem_euclid by a positive P is non-negative and below P <= u64::MAX, so the cast \
                  is exact"
    )]
    #[must_use]
    pub const fn reduce_i128(v: i128) -> Self {
        Self::from_residue(v.rem_euclid(P as i128) as u64)
    }

    /// The canonical residue, in `[0, P)`.
    #[must_use]
    pub const fn residue(self) -> u64 {
        self.0
    }

    /// The centred lift, in `[-(P-1)/2, (P-1)/2]`.
    #[must_use]
    pub const fn centered(self) -> i128 {
        let r = self.0 as i128;
        let p = P as i128;
        if r > (p - 1) / 2 {
            r - p
        } else {
            r
        }
    }

    /// `self^e`, by binary exponentiation.
    ///
    /// # Complexity
    ///
    /// `O(log e)` modular multiplications (one `u128` product and reduction each), `O(1)` space.
    #[must_use]
    pub const fn pow(self, mut e: u64) -> Self {
        let m = P as u128;
        let mut base = self.0 as u128;
        let mut acc = 1 % m;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % m;
            }
            base = base * base % m;
            e >>= 1;
        }
        Self(rem_u128::<P>(acc))
    }

    /// The multiplicative inverse: `None` for zero, otherwise `self^(P-2)` (Fermat's little
    /// theorem), total because `P` is prime.
    ///
    /// # Complexity
    ///
    /// `O(log P)` modular multiplications, `O(1)` space.
    #[must_use]
    pub const fn inverse(self) -> Option<Self> {
        if self.0 == 0 {
            None
        } else {
            Some(self.pow(P - 2))
        }
    }

    /// A square root of `-1` modulo `P`: the principal one, in `[1, (P-1)/2]`. `None` when
    /// `P ≡ 3 (mod 4)`, where `-1` is not a quadratic residue (Euler's criterion).
    ///
    /// Finds a quadratic non-residue `a` by Euler's criterion, `a^((P-1)/2) ≡ -1`, and returns
    /// `±a^((P-1)/4)`, which squares to it. Half of `1..P-1` are non-residues, so the search is
    /// expected to stop at its second candidate; `P - 1` is always a residue, so it is bounded by
    /// `P - 2` candidates.
    ///
    /// # Complexity
    ///
    /// `O(log P)` modular multiplications per candidate, `O(1)` space.
    #[must_use]
    pub fn sqrt_minus_one() -> Option<Self> {
        if P % 4 != 1 {
            return None;
        }
        let minus_one = Self::from_residue(P - 1);
        let mut a: u64 = 2;
        while a < P - 1 {
            let candidate = Self::from_residue(a);
            if candidate.pow((P - 1) / 2) == minus_one {
                let root = candidate.pow((P - 1) / 4);
                let inverse = root.inverse()?;
                return Some(if root.residue() <= inverse.residue() {
                    root
                } else {
                    inverse
                });
            }
            a += 1;
        }
        None
    }
}

impl<const P: u64> Ring for ZMod<P> {
    const ZERO: Self = Self::from_residue(0);
    const ONE: Self = Self::from_residue(1);

    fn add(self, other: Self) -> Self {
        Self::from_residue(rem_u128::<P>(u128::from(self.0) + u128::from(other.0)))
    }
    fn sub(self, other: Self) -> Self {
        Self::from_residue(rem_u128::<P>(
            u128::from(self.0) + u128::from(P) - u128::from(other.0),
        ))
    }
    fn mul(self, other: Self) -> Self {
        Self::from_residue(rem_u128::<P>(u128::from(self.0) * u128::from(other.0)))
    }
    fn from_i64(v: i64) -> Self {
        Self::reduce_i128(i128::from(v))
    }
}

impl<const P: u64> Halve for ZMod<P> {
    /// `self · (P + 1) / 2`, which doubles to `self`: `2 · (P + 1) / 2 = P + 1 ≡ 1 (mod P)`.
    /// Exact, because `P` is odd; the operation `i64` cannot give.
    fn halve(self) -> Self {
        self.mul(Self::from_residue(P / 2 + 1))
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "the ZMod checks cast i128 residues that rem_euclid made non-negative, so the \
                  unsigned result is the same integer, and reinterpret an LCG word's bits as i64 \
                  to reach i64::MIN"
    )]
    use super::*;
    use crate::cell::{Cell, Sigma};

    #[test]
    fn a_half_is_exact_and_round_trips() {
        let half = Dyadic::ONE.halve();
        assert_eq!(half.parts(), (1, 1));
        assert_eq!(half.add(half), Dyadic::ONE);
        assert!(!half.is_whole());
        assert!(Dyadic::ONE.is_whole());
    }

    #[test]
    fn equality_is_independent_of_scale() {
        assert_eq!(Dyadic::new(2, 1), Dyadic::ONE);
        assert_eq!(Dyadic::new(8, 3), Dyadic::ONE);
        assert_eq!(Dyadic::new(0, 7), Dyadic::ZERO);
        assert_ne!(Dyadic::new(1, 1), Dyadic::ONE);
    }

    /// The property the whole type exists for: quartering, then multiplying back, is exact.
    #[test]
    fn arithmetic_stays_exact_where_a_float_would_drift() {
        let mut v = Dyadic::ONE;
        for _ in 0..80 {
            v = v.halve();
        }
        let mut back = v;
        for _ in 0..80 {
            back = back.add(back);
        }
        assert_eq!(back, Dyadic::ONE, "80 halvings and 80 doublings round-trip");
    }

    /// The alignment bug: `2` at scale 0, raised to scale 127, needs 129 bits of mantissa. Before
    /// the fix it was shifted with a plain `<<`, the overflow was discarded, and the sum collapsed
    /// onto the first addend. It is now reported instead.
    #[test]
    fn checked_arithmetic_reports_every_overflow() {
        assert_eq!(Dyadic::new(1, 127).checked_add(Dyadic::whole(2)), None);
        assert_eq!(Dyadic::whole(3).checked_sub(Dyadic::new(1, 127)), None);
        assert_eq!(
            Dyadic::new(i128::MAX, 0).checked_mul(Dyadic::whole(2)),
            None
        );
        assert_eq!(
            Dyadic::new(1, u32::MAX).checked_mul(Dyadic::new(1, 1)),
            None
        );
        assert_eq!(Dyadic::new(1, u32::MAX).checked_halve(), None);
    }

    /// The same cases still work where the result is representable.
    #[test]
    fn checked_arithmetic_is_exact_where_it_is_representable() {
        assert_eq!(
            Dyadic::ONE.checked_add(Dyadic::whole(2)),
            Some(Dyadic::whole(3))
        );
        assert_eq!(
            Dyadic::whole(3).checked_sub(Dyadic::ONE),
            Some(Dyadic::whole(2))
        );
        assert_eq!(
            Dyadic::new(1, 1).checked_mul(Dyadic::new(1, 1)),
            Some(Dyadic::new(1, 2))
        );
        assert_eq!(Dyadic::new(1, 1).checked_halve(), Some(Dyadic::new(1, 2)));
    }

    /// The infallible [`Ring`] surface is partial and says so by panicking rather than returning a
    /// value with the overflow already gone.
    #[test]
    #[should_panic(expected = "dyadic addition overflow")]
    fn the_infallible_api_refuses_to_drop_bits() {
        let _ = Dyadic::new(1, 127).add(Dyadic::whole(2));
    }

    /// The 31-bit primes `p ≡ 1 (mod 4)` the wide-prime CRT tests use, largest first.
    const Q_PRIMES_1_MOD_4: [u64; 5] = [
        2_147_483_629,
        2_147_483_549,
        2_147_483_497,
        2_147_483_489,
        2_147_483_477,
    ];

    /// A deterministic 64-bit LCG word.
    fn word(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    /// A deterministic `i64` word, `i64::MIN` included.
    fn signed_word(state: &mut u64) -> i64 {
        word(state) as i64
    }

    /// Every ring operation against the `u128` oracle, over primes from one digit to sixty-four
    /// bits, with operands that reach `i64::MIN`.
    fn check_zmod_ring<const P: u64>(state: &mut u64) {
        type Z<const Q: u64> = ZMod<Q>;
        assert_eq!(Z::<P>::MODULUS, P);
        let modulus = u128::from(P);
        for _ in 0..64 {
            let left = signed_word(state);
            let right = signed_word(state);
            let (x, y) = (Z::<P>::from_i64(left), Z::<P>::from_i64(right));
            let (rx, ry) = (
                u128::try_from(i128::from(left).rem_euclid(i128::from(P))).unwrap(),
                u128::try_from(i128::from(right).rem_euclid(i128::from(P))).unwrap(),
            );
            assert_eq!(u128::from(x.residue()), rx, "from_i64 {left}");
            let centred = if rx > (modulus - 1) / 2 {
                i128::try_from(rx).unwrap() - i128::from(P)
            } else {
                i128::try_from(rx).unwrap()
            };
            assert_eq!(x.centered(), centred, "centred lift of {left}");
            assert_eq!(u128::from(x.add(y).residue()), (rx + ry) % modulus, "add");
            assert_eq!(
                u128::from(x.sub(y).residue()),
                (rx + modulus - ry) % modulus,
                "sub"
            );
            assert_eq!(u128::from(x.mul(y).residue()), rx * ry % modulus, "mul");
            let half = Z::<P>::from_residue(P / 2 + 1);
            assert_eq!(x.halve(), x.mul(half), "halve is the product by (P+1)/2");
            let exponent = word(state) % 128;
            let mut expected = 1 % modulus;
            for _ in 0..exponent {
                expected = expected * rx % modulus;
            }
            assert_eq!(
                u128::from(x.pow(exponent).residue()),
                expected,
                "pow {exponent}"
            );
            match x.inverse() {
                Some(inverse) => {
                    assert_ne!(rx, 0);
                    assert_eq!(x.mul(inverse), Z::<P>::ONE, "inverse of {left}");
                }
                None => assert_eq!(rx, 0, "only zero lacks an inverse"),
            }
        }
        assert_eq!(Z::<P>::ZERO.add(Z::<P>::ONE), Z::<P>::ONE);
        assert_eq!(
            u128::from(Z::<P>::reduce_i128(i128::MIN).residue()),
            u128::try_from(i128::MIN.rem_euclid(i128::from(P))).unwrap()
        );
    }

    #[test]
    fn zmod_ring_operations_match_the_i128_oracle() {
        let mut state = 0x5eed_1234_9876_abcdu64;
        check_zmod_ring::<5>(&mut state);
        check_zmod_ring::<97>(&mut state);
        check_zmod_ring::<241>(&mut state);
        check_zmod_ring::<{ Q_PRIMES_1_MOD_4[0] }>(&mut state);
        check_zmod_ring::<2_147_483_647>(&mut state);
        check_zmod_ring::<2_305_843_009_213_693_951>(&mut state);
        check_zmod_ring::<18_446_744_073_709_551_557>(&mut state);
    }

    /// Two is invertible, so halving is exact and idempotents exist over `ZMod<P>`: the
    /// hyperbolic idempotent squares to itself and the elliptic one (the same formula on a face
    /// with no channel) does not, which is `Idempotents.idemPlus` and
    /// `idempotent_iff_trivial_of_disc_nonpos` over a scalar that has a half.
    fn check_zmod_halves<const P: u64>(state: &mut u64) {
        type Z<const Q: u64> = ZMod<Q>;
        for _ in 0..64 {
            let x = Z::<P>::from_i64(signed_word(state));
            assert_eq!(x.halve().add(x.halve()), x);
            assert_eq!(x.add(x).halve(), x);
        }
        let e_plus = Cell::<Z<P>>::idem_plus();
        let e_minus = Cell::<Z<P>>::idem_minus();
        assert_eq!(
            e_plus.mul(Sigma::Hyperbolic, e_plus),
            e_plus,
            "(1+j)/2 is idempotent above zero"
        );
        assert_eq!(e_minus.mul(Sigma::Hyperbolic, e_minus), e_minus);
        assert_eq!(
            e_plus.mul(Sigma::Hyperbolic, e_minus),
            Cell::<Z<P>>::zero(),
            "the two idempotents are orthogonal"
        );
        assert_eq!(e_plus.add(e_minus), Cell::<Z<P>>::one(), "and sum to one");
        assert_ne!(
            e_plus.mul(Sigma::Elliptic, e_plus),
            e_plus,
            "the same formula is no idempotent on the elliptic face"
        );
    }

    #[test]
    fn zmod_halving_is_exact_and_the_idempotents_exist() {
        let mut state = 0x0bad_f00d_dead_10ccu64;
        check_zmod_halves::<5>(&mut state);
        check_zmod_halves::<97>(&mut state);
        check_zmod_halves::<{ Q_PRIMES_1_MOD_4[1] }>(&mut state);
        check_zmod_halves::<2_147_483_647>(&mut state);
        check_zmod_halves::<{ u64::MAX - 58 }>(&mut state);
    }

    /// The root of `-1` is principal and squares to `-1` above `p ≡ 1 (mod 4)`, and does not
    /// exist below it (Euler's criterion: `-1` is a residue exactly when `p ≡ 1 (mod 4)`).
    #[test]
    fn zmod_root_of_minus_one_is_principal_or_absent() {
        fn check<const P: u64>() {
            let root = ZMod::<P>::sqrt_minus_one().expect("p = 1 mod 4 has a root of -1");
            assert!((1..=(P - 1) / 2).contains(&root.residue()));
            assert_eq!(root.mul(root).residue(), P - 1);
        }
        check::<{ Q_PRIMES_1_MOD_4[0] }>();
        check::<{ Q_PRIMES_1_MOD_4[1] }>();
        check::<{ Q_PRIMES_1_MOD_4[2] }>();
        check::<{ Q_PRIMES_1_MOD_4[3] }>();
        check::<{ Q_PRIMES_1_MOD_4[4] }>();
        check::<5>();
        check::<97>();
        check::<241>();
        check::<18_446_744_073_709_551_557>();
        assert!(ZMod::<2_147_483_647>::sqrt_minus_one().is_none());
        assert!(ZMod::<2_305_843_009_213_693_951>::sqrt_minus_one().is_none());
        assert!(ZMod::<7>::sqrt_minus_one().is_none());
    }

    #[test]
    #[should_panic(expected = "ZMod residue out of range")]
    fn zmod_from_residue_refuses_a_residue_at_or_above_the_modulus() {
        let _ = ZMod::<5>::from_residue(5);
    }
}
