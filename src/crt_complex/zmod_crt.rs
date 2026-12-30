//! Wide-prime CRT over [`ZMod`]: Garner's mixed-radix recombination of residues modulo distinct
//! primes into a [`U192`], and the `Z[i]` 2M split and recombination modulo one prime
//! `P ≡ 1 (mod 4)`.
//!
//! The `u16` plans in [`super::moduli`] carry the INT8 GEMM. This module is the same algebra over
//! the ring scalar `ZMod<P>`, where [`Halve`] makes the complex recombination a ring operation
//! (`re = (plus + minus) / 2`) instead of the parity correction of [`super::arith`].

use crate::scalar::{Halve, Ring, ZMod};

use super::moduli::U192;

/// One Garner step: given `x_a = x mod P_a` (the value `x_a < P_a` and the modulus `P_a`) and
/// `r_b = x mod P_b` over the prime `P_b`, returns `(x mod (P_a · P_b), P_a · P_b)`.
///
/// The digit is `(r_b − x_a) · (P_a mod P_b)^{-1} mod P_b`, and `x = x_a + P_a · digit` satisfies
/// `x ≡ x_a (mod P_a)` and `x ≡ r_b (mod P_b)`.
///
/// # Errors
///
/// `None` when `P_a · P_b` or the result leaves `U192`, or when `P_a ≡ 0 (mod P_b)` (never for
/// distinct primes).
///
/// # Complexity
///
/// `O(1)`: two `U192` reductions (three `u128` divisions each), one `O(log P_b)` modular
/// exponentiation for the inverse, two `U192` products. No allocation.
pub fn garner_step<const PB: u64>(x_a: U192, p_a: U192, r_b: ZMod<PB>) -> Option<(U192, U192)> {
    let x_a_mod = x_a.rem_u64(PB)?;
    let p_a_mod = p_a.rem_u64(PB)?;
    let digit = r_b
        .sub(ZMod::<PB>::from_residue(x_a_mod))
        .mul(ZMod::<PB>::from_residue(p_a_mod).inverse()?);
    let term = p_a.checked_mul_u64(digit.residue())?;
    let x = x_a.checked_add(term)?;
    let modulus = p_a.checked_mul_u64(PB)?;
    Some((x, modulus))
}

/// The centred representative of `x mod P`: `(magnitude, is_negative)` with
/// `magnitude <= (P - 1) / 2`, the unique one in `[-P/2, P/2]`.
///
/// # Errors
///
/// `None` when `x > P` or `P == 0`; every `x < P` has a centred representative.
///
/// # Complexity
///
/// `O(1)`, no allocation.
#[must_use]
pub fn center(x: U192, modulus: U192) -> Option<(U192, bool)> {
    let half = modulus.checked_sub(U192::ONE)?.shr1();
    if x.cmp_val(half) == core::cmp::Ordering::Greater {
        Some((modulus.checked_sub(x)?, true))
    } else {
        Some((x, false))
    }
}

/// The `Z[i]` 2M split modulo `P`: `a + b·i ↦ (a + r·b, a − r·b)` with `r² ≡ −1 (mod P)`, the two
/// real lanes of one complex multiplication ([`ZMod::sqrt_minus_one`] supplies `r`).
///
/// # Complexity
///
/// `O(1)`: two ring multiplications and two additions.
pub fn split_2m<const P: u64>(re: ZMod<P>, im: ZMod<P>, root: ZMod<P>) -> (ZMod<P>, ZMod<P>) {
    (re.add(root.mul(im)), re.sub(root.mul(im)))
}

/// The inverse 2M map, through [`Halve`]: `re = (plus + minus) / 2` and
/// `im = (minus − plus) · r / 2`, since `plus = re + r·im` and `minus = re − r·im`, so
/// `(minus − plus) · r = −2·r²·im = 2·im` because `r² ≡ −1`.
///
/// # Complexity
///
/// `O(1)`: two additions, one multiplication, two halvings (each one multiplication).
pub fn combine_2m<const P: u64>(
    plus: ZMod<P>,
    minus: ZMod<P>,
    root: ZMod<P>,
) -> (ZMod<P>, ZMod<P>) {
    let re = plus.add(minus).halve();
    let im = minus.sub(plus).halve().mul(root);
    (re, im)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Five 31-bit primes `p ≡ 1 (mod 4)`, largest first: `log2(p_1 ··· p_5) = 154.97`.
    const P: [u64; 5] = [
        2_147_483_629,
        2_147_483_549,
        2_147_483_497,
        2_147_483_489,
        2_147_483_477,
    ];

    /// Deterministic 64-bit LCG, so a failure reproduces without a dependency.
    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn rand_i8(state: &mut u64) -> i8 {
        i8::try_from(lcg(state) >> 57).unwrap() - 64
    }

    /// A `w`-bit signed magnitude with a random sign.
    fn rand_signed(state: &mut u64, bits: u32) -> i128 {
        let magnitude = i128::from(lcg(state) >> (64 - bits.min(63)));
        let wide = if bits > 63 {
            magnitude << (bits - 63) | i128::from(lcg(state) >> (64 - (bits - 63)))
        } else {
            magnitude
        };
        if lcg(state) & 1 == 0 {
            wide
        } else {
            -wide
        }
    }

    /// The residues of `x` modulo the first `n` primes by `i128::rem_euclid`: the oracle's own
    /// arithmetic, independent of [`ZMod`].
    fn residues(x: i128, n: usize) -> Vec<u64> {
        P[..n]
            .iter()
            .map(|&p| x.rem_euclid(i128::from(p)) as u64)
            .collect()
    }

    /// The partial reconstruction `x mod (p_1 ··· p_k)` from residues `r_t` of the first `k`
    /// primes: `k - 1` Garner steps, each one in the ring of its own prime.
    fn garner(res: &[u64]) -> Option<(U192, U192)> {
        let mut x = U192::from_u64(res[0]);
        let mut modulus = U192::from_u64(P[0]);
        if res.len() > 1 {
            let step = garner_step::<{ P[1] }>(x, modulus, ZMod::<{ P[1] }>::from_residue(res[1]))?;
            (x, modulus) = step;
        }
        if res.len() > 2 {
            let step = garner_step::<{ P[2] }>(x, modulus, ZMod::<{ P[2] }>::from_residue(res[2]))?;
            (x, modulus) = step;
        }
        if res.len() > 3 {
            let step = garner_step::<{ P[3] }>(x, modulus, ZMod::<{ P[3] }>::from_residue(res[3]))?;
            (x, modulus) = step;
        }
        if res.len() > 4 {
            let step = garner_step::<{ P[4] }>(x, modulus, ZMod::<{ P[4] }>::from_residue(res[4]))?;
            (x, modulus) = step;
        }
        Some((x, modulus))
    }

    /// `(magnitude, is_negative)` as an `i128`, `-2^127` included (the magnitude `2^127` is outside
    /// `i128::MAX` but its negation is `i128::MIN`).
    fn signed(x: (U192, bool)) -> i128 {
        let magnitude = x.0.to_u128().unwrap() as i128;
        if x.1 {
            magnitude.wrapping_neg()
        } else {
            magnitude
        }
    }

    /// The exact dot product `Σ a_h · b_h` reduced modulo `Q`, every product a ring multiplication
    /// over `ZMod<Q>`: the per-prime lane of a multi-prime INT pipeline.
    fn dot_mod<const Q: u64>(a: &[i128], b: &[i128]) -> u64 {
        a.iter()
            .zip(b)
            .fold(ZMod::<Q>::ZERO, |acc, (&x, &y)| {
                acc.add(ZMod::<Q>::reduce_i128(x).mul(ZMod::<Q>::reduce_i128(y)))
            })
            .residue()
    }

    /// One prime suffices for the `int8 · int8` dot over `n = 2048`: `|Σ| <= 2048 · 128² = 2^25`,
    /// and a 31-bit prime makes every value below `P / 2 > 2^30` unique.
    #[test]
    fn one_prime_recovers_the_int8_dot_of_2048_terms() {
        const N: usize = 2048;
        const BOUND: i128 = 1 << 25;
        assert!(2 * BOUND < i128::from(P[0]));
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..16 {
            let a: Vec<i8> = (0..N).map(|_| rand_i8(&mut state)).collect();
            let b: Vec<i8> = (0..N).map(|_| rand_i8(&mut state)).collect();
            let a64: Vec<i128> = a.iter().map(|&x| i128::from(x)).collect();
            let b64: Vec<i128> = b.iter().map(|&x| i128::from(x)).collect();
            let oracle: i128 = a64.iter().zip(&b64).map(|(&x, &y)| x * y).sum();
            assert!(oracle.abs() <= BOUND);

            let residue = dot_mod::<{ P[0] }>(&a64, &b64);
            let (x, modulus) = garner(&[residue]).unwrap();
            assert_eq!(modulus.to_u128(), Some(u128::from(P[0])));
            assert_eq!(signed(center(x, modulus).unwrap()), oracle);
        }
        // The extremes of the range: 2048 copies of (-128)·(-128) and of 127·127.
        for (x, y) in [(-128i8, -128i8), (127, 127), (-128, 127)] {
            let a = vec![i128::from(x); N];
            let b = vec![i128::from(y); N];
            let oracle: i128 = x as i128 * i128::from(y) * N as i128;
            let (v, modulus) = garner(&[dot_mod::<{ P[0] }>(&a, &b)]).unwrap();
            assert_eq!(signed(center(v, modulus).unwrap()), oracle);
        }
    }

    /// Three primes cover the `i64` accumulator (`|x| < 2^63`): `p_1 p_2 p_3 ≈ 2^92.97`, so every
    /// `i64` is below `P / 2` and is recovered exactly.
    #[test]
    fn three_primes_recover_an_i64_accumulator() {
        let product = u128::from(P[0]) * u128::from(P[1]) * u128::from(P[2]);
        assert!(product > 1u128 << 92 && product < 1u128 << 93);
        let mut state = 0x0bad_f00d_dead_beefu64;
        for _ in 0..256 {
            let x = rand_signed(&mut state, 63);
            assert!(x.abs() <= i128::from(i64::MAX));
            let (v, modulus) = garner(&residues(x, 3)).unwrap();
            assert_eq!(modulus.to_u128(), Some(product));
            assert_eq!(signed(center(v, modulus).unwrap()), x, "x = {x}");
        }
        // An `i64` dot product of 2048 terms of 26-bit operands: |Σ| < 2048 · 2^52 = 2^63.
        const N: usize = 2048;
        for _ in 0..8 {
            let a: Vec<i128> = (0..N).map(|_| rand_signed(&mut state, 26)).collect();
            let b: Vec<i128> = (0..N).map(|_| rand_signed(&mut state, 26)).collect();
            let oracle: i128 = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
            assert!(oracle.abs() <= i128::from(i64::MAX));
            let lanes = [
                dot_mod::<{ P[0] }>(&a, &b),
                dot_mod::<{ P[1] }>(&a, &b),
                dot_mod::<{ P[2] }>(&a, &b),
            ];
            let (v, modulus) = garner(&lanes).unwrap();
            assert_eq!(signed(center(v, modulus).unwrap()), oracle);
        }
        // Outside the `i64` domain the reconstruction is still exact modulo `P`: `P + 5` has the
        // residues of `5` and centres to `5`.
        let p = i128::try_from(product).unwrap();
        let (v, modulus) = garner(&residues(p + 5, 3)).unwrap();
        assert_eq!(signed(center(v, modulus).unwrap()), 5);
        let (v, modulus) = garner(&residues(-p - 5, 3)).unwrap();
        assert_eq!(signed(center(v, modulus).unwrap()), -5);
    }

    /// Five primes cover the `i128` accumulator (`|x| < 2^127`): `p_1 ··· p_5 ≈ 2^154.97`.
    #[test]
    fn five_primes_recover_an_i128_accumulator() {
        let product: U192 = P
            .iter()
            .fold(U192::ONE, |acc, &p| acc.checked_mul_u64(p).unwrap());
        assert_eq!(product.bit_len(), 155);
        let mut state = 0xfeed_face_cafe_1234u64;
        for _ in 0..256 {
            let x = rand_signed(&mut state, 127);
            let (v, modulus) = garner(&residues(x, 5)).unwrap();
            assert_eq!(modulus, product);
            assert_eq!(signed(center(v, modulus).unwrap()), x, "x = {x}");
        }
        for &x in &[0, 1, -1, i128::MAX, i128::MIN, i128::MIN + 1, -i128::MAX] {
            let (v, modulus) = garner(&residues(x, 5)).unwrap();
            assert_eq!(signed(center(v, modulus).unwrap()), x);
        }
        // An `i128` dot product of 2048 terms of 50-bit operands: |Σ| < 2048 · 2^100 = 2^111.
        const N: usize = 2048;
        for _ in 0..8 {
            let a: Vec<i128> = (0..N).map(|_| rand_signed(&mut state, 50)).collect();
            let b: Vec<i128> = (0..N).map(|_| rand_signed(&mut state, 50)).collect();
            let oracle: i128 = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
            let mut lanes = [0u64; 5];
            lanes[0] = dot_mod::<{ P[0] }>(&a, &b);
            lanes[1] = dot_mod::<{ P[1] }>(&a, &b);
            lanes[2] = dot_mod::<{ P[2] }>(&a, &b);
            lanes[3] = dot_mod::<{ P[3] }>(&a, &b);
            lanes[4] = dot_mod::<{ P[4] }>(&a, &b);
            let (v, modulus) = garner(&lanes).unwrap();
            assert_eq!(signed(center(v, modulus).unwrap()), oracle);
        }
    }

    /// The 2M complex pipeline over `ZMod<P>`: split, multiply the two real lanes, recombine
    /// through [`Halve`], then Garner over five primes, against the exact Gaussian-integer
    /// product `c · conj(d)` in `i128`.
    #[test]
    fn five_primes_recover_a_gaussian_product_through_the_2m_split() {
        /// The two lanes `(c₊ · d₋, c₋ · d₊)` of `c · conj(d)` modulo `Q`.
        fn lanes<const Q: u64>(c: (i128, i128), d: (i128, i128)) -> (u64, u64) {
            let root = ZMod::<Q>::sqrt_minus_one().expect("Q = 1 mod 4");
            let cre = ZMod::<Q>::reduce_i128(c.0);
            let cim = ZMod::<Q>::reduce_i128(c.1);
            let dre = ZMod::<Q>::reduce_i128(d.0);
            let dim = ZMod::<Q>::reduce_i128(d.1);
            let (cp, cm) = split_2m(cre, cim, root);
            // conj(d) swaps the two lanes of d's split.
            let (dp, dm) = split_2m(dre, dim, root);
            (cp.mul(dm).residue(), cm.mul(dp).residue())
        }
        /// `re mod Q` and `im mod Q` of `c · conj(d)` from its two lanes.
        fn parts<const Q: u64>(c: (i128, i128), d: (i128, i128)) -> (u64, u64) {
            let root = ZMod::<Q>::sqrt_minus_one().unwrap();
            let (plus, minus) = lanes::<Q>(c, d);
            let (re, im) = combine_2m(
                ZMod::<Q>::from_residue(plus),
                ZMod::<Q>::from_residue(minus),
                root,
            );
            (re.residue(), im.residue())
        }
        let mut state = 0x0abc_0123_def4_5678u64;
        for _ in 0..128 {
            let c = (rand_signed(&mut state, 60), rand_signed(&mut state, 60));
            let d = (rand_signed(&mut state, 60), rand_signed(&mut state, 60));
            // c · conj(d) = (c_re d_re + c_im d_im) + (c_im d_re − c_re d_im)·i, each below 2^121.
            let want = (c.0 * d.0 + c.1 * d.1, c.1 * d.0 - c.0 * d.1);
            let mut re = [0u64; 5];
            let mut im = [0u64; 5];
            (re[0], im[0]) = parts::<{ P[0] }>(c, d);
            (re[1], im[1]) = parts::<{ P[1] }>(c, d);
            (re[2], im[2]) = parts::<{ P[2] }>(c, d);
            (re[3], im[3]) = parts::<{ P[3] }>(c, d);
            (re[4], im[4]) = parts::<{ P[4] }>(c, d);
            // The independent residues of the oracle product.
            for t in 0..5 {
                let p = i128::from(P[t]);
                assert_eq!(i128::from(re[t]), want.0.rem_euclid(p), "re mod {}", P[t]);
                assert_eq!(i128::from(im[t]), want.1.rem_euclid(p), "im mod {}", P[t]);
            }
            let (v, modulus) = garner(&re).unwrap();
            assert_eq!(signed(center(v, modulus).unwrap()), want.0);
            let (v, _) = garner(&im).unwrap();
            assert_eq!(signed(center(v, modulus).unwrap()), want.1);
        }
        // The split and the recombination are inverse maps on every lane pair of a small prime.
        let root = ZMod::<5>::sqrt_minus_one().unwrap();
        for re in 0..5u64 {
            for im in 0..5u64 {
                let (plus, minus) = split_2m(
                    ZMod::<5>::from_residue(re),
                    ZMod::<5>::from_residue(im),
                    root,
                );
                assert_eq!(
                    combine_2m(plus, minus, root),
                    (ZMod::<5>::from_residue(re), ZMod::<5>::from_residue(im))
                );
            }
        }
    }

    #[test]
    fn garner_step_and_center_state_their_domain() {
        // `P_a = 2^162` with `P_b ≈ 2^31` overflows `U192`.
        let p_a = U192([0, 0, 1 << 34]);
        assert_eq!(p_a.bit_len(), 163);
        assert!(garner_step::<{ P[0] }>(U192::ZERO, p_a, ZMod::<{ P[0] }>::ZERO).is_none());
        // `x > P` is refused by the centring; `x = P` is `0`.
        let modulus = U192::from_u64(97);
        assert!(center(U192::from_u64(98), modulus).is_none());
        assert_eq!(
            center(U192::from_u64(97), modulus),
            Some((U192::ZERO, true))
        );
        assert_eq!(
            center(U192::from_u64(49), modulus),
            Some((U192::from_u64(48), true))
        );
        assert_eq!(
            center(U192::from_u64(48), modulus),
            Some((U192::from_u64(48), false))
        );
        assert_eq!(center(U192::ZERO, U192::ZERO), None);
        assert_eq!(U192::from_u64(5).rem_u64(0), None);
    }

    /// [`U192::rem_u64`] against `u128` on values that span the three limbs.
    #[test]
    fn u192_rem_u64_matches_u128() {
        let mut state = 77u64;
        for _ in 0..256 {
            let v = U192([
                lcg(&mut state),
                lcg(&mut state),
                lcg(&mut state) & ((1 << 40) - 1),
            ]);
            let d = (lcg(&mut state) >> 32) | 1;
            // 128-bit reduction of the top limb, then the low 128 bits: the schoolbook check.
            let mut want = u128::from(v.0[2]) % u128::from(d);
            want = (want << 64 | u128::from(v.0[1])) % u128::from(d);
            want = (want << 64 | u128::from(v.0[0])) % u128::from(d);
            assert_eq!(v.rem_u64(d), Some(want as u64));
            if v.0[2] == 0 {
                let whole = u128::from(v.0[1]) << 64 | u128::from(v.0[0]);
                assert_eq!(v.rem_u64(d), Some((whole % u128::from(d)) as u64));
            }
        }
    }
}
