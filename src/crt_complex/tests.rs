//! Tests for the exact CRT complex GEMM, its baselines and the SPIR-V builders.
//!
//! Every oracle here is an independent computation: a naive loop for a GEMM, exact integer
//! arithmetic for a modular map, or a direct formula for a rotation. A test that only re-ran the
//! implementation's own formula would not be a check.

use super::*;
use crate::cell::Cell;
use crate::crt_complex::arith::{
    project_2m, reconstruct_2m_both, reconstruct_2m_real_only, trunc_scale_f64_mod,
};
use crate::crt_complex::baselines::{
    hermitian_real_f64_2m_real, zgemm_f64_3m_karatsuba, zgemm_f64_4m, zgemm_f64_compensated_ref,
    zgemm_f64_crt_3m_paper,
};
use crate::crt_complex::gemm_i8::{gemm_f32_nt, gemm_f64_nt};
use crate::crt_complex::moduli::{COPRIME_1_MOD_4, PRIMES_1_MOD_4};

/// Deterministic 64-bit LCG, so a failure reproduces without a dependency.
fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

/// Small signed byte in `[-64, 63]`.
fn rand_i8(state: &mut u64) -> i8 {
    i8::try_from(lcg(state) >> 57).unwrap() - 64
}

/// Independent naive `C = A * B^T` over `i32`.
fn naive_gemm_i8(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> Vec<i32> {
    let mut c = vec![0i32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0i32;
            for h in 0..k {
                acc = acc.wrapping_add(i32::from(a[i * k + h]) * i32::from(b[j * k + h]));
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// Independent naive complex product `C = A * B`, `A: [m, k]`, `B: [k, n]`.
fn naive_zgemm_f64(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut c_re = vec![0.0f64; m * n];
    let mut c_im = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s_re = 0.0f64;
            let mut s_im = 0.0f64;
            for h in 0..k {
                let (ar, ai) = (a_re[i * k + h], a_im[i * k + h]);
                let (br, bi) = (b_re[h * n + j], b_im[h * n + j]);
                s_re += ar * br - ai * bi;
                s_im += ar * bi + ai * br;
            }
            c_re[i * n + j] = s_re;
            c_im[i * n + j] = s_im;
        }
    }
    (c_re, c_im)
}

/// Independent naive Gaussian-integer product over `Cell<i64>`.
fn naive_cgemm_zi(
    a: &[Cell<i64>],
    b: &[Cell<i64>],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<(i128, i128)> {
    let mut c = vec![(0i128, 0i128); m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s_re = 0i128;
            let mut s_im = 0i128;
            for h in 0..k {
                let (ar, ai) = (i128::from(a[i * k + h].a), i128::from(a[i * k + h].b));
                let (br, bi) = (i128::from(b[h * n + j].a), i128::from(b[h * n + j].b));
                s_re += ar * br - ai * bi;
                s_im += ar * bi + ai * br;
            }
            c[i * n + j] = (s_re, s_im);
        }
    }
    c
}

/// Symmetric residues of `x` for every modulus in `mods`, each fitting in `i8`.
fn symmetric_residues(x: i128, mods: &[Modulus2M]) -> Vec<i8> {
    mods.iter()
        .map(|mm| {
            let p = i128::from(mm.p);
            let r = x.rem_euclid(p);
            let r = if r > p / 2 { r - p } else { r };
            i8::try_from(r).unwrap()
        })
        .collect()
}

fn all_modulus_sets() -> [(ModulusSet, &'static [Modulus2M]); 2] {
    [
        (
            ModulusSet::Primes1Mod4,
            select_moduli_2m(PRIMES_1_MOD_4.len(), ModulusSet::Primes1Mod4).unwrap(),
        ),
        (
            ModulusSet::Coprime1Mod4,
            select_moduli_2m(COPRIME_1_MOD_4.len(), ModulusSet::Coprime1Mod4).unwrap(),
        ),
    ]
}

#[test]
fn u192_is_an_exact_192_bit_integer() {
    let x = U192::from_u128((1u128 << 100) + 12_345);
    assert_eq!(x.to_u128(), Some((1u128 << 100) + 12_345));
    assert_eq!(U192::ZERO.bit_len(), 0);
    assert_eq!(U192::ONE.bit_len(), 1);
    assert_eq!(U192::from_u64(7).bit_len(), 3);
    assert_eq!(x.bit_len(), 101);

    let s = U192::from_u64(5).checked_add(U192::from_u64(7)).unwrap();
    assert_eq!(s.to_u128(), Some(12));
    assert_eq!(s.checked_sub(U192::from_u64(12)).unwrap(), U192::ZERO);
    assert!(U192::from_u64(1).checked_sub(U192::from_u64(2)).is_none());
    let max = U192([u64::MAX, u64::MAX, u64::MAX]);
    assert!(max.checked_add(U192::ONE).is_none());

    let (a, b) = ((1u128 << 64) + 3, (1u128 << 60) + 5);
    let p = U192::mul_u128(a, b).unwrap();
    assert_eq!(p.to_u128(), Some(a * b));
    assert_eq!(U192::mul_u128_u64(a, 7).unwrap().to_u128(), Some(a * 7));
    assert_eq!(U192::from_u64(10).shr1(), U192::from_u64(5));
    assert_eq!(U192::from_u64(1_234_567).to_f64(), 1_234_567.0);
    assert_eq!(U192::from_u128(1u128 << 80).to_f64(), (1u128 << 80) as f64);
}

#[test]
fn u192_to_f64_handles_192_bit_boundary_and_ties() {
    // `2^191` has `bit_len() == 192` (`shift == 128`, `s == 64`); must not panic or mis-shift.
    let two_191 = U192([0, 0, 1u64 << 63]);
    assert_eq!(two_191.bit_len(), 192);
    assert_eq!(two_191.to_f64(), 2.0f64.powi(191));

    // `U192::MAX = 2^192 - 1` rounds to `2^192` in IEEE-754 binary64.
    let max = U192([u64::MAX, u64::MAX, u64::MAX]);
    assert_eq!(max.bit_len(), 192);
    assert_eq!(max.to_f64(), 2.0f64.powi(192));

    // `2^191 - 1` (`bit_len() == 191`, `shift == 127`, `s == 63`) rounds to `2^191`.
    let just_below = U192([u64::MAX, u64::MAX, (1u64 << 63) - 1]);
    assert_eq!(just_below.bit_len(), 191);
    assert_eq!(just_below.to_f64(), 2.0f64.powi(191));

    // Round-to-nearest-ties-to-even at `bit_len() == 192`: ULP at `2^191` is `2^139`, halfway is
    // `2^191 + 2^138` (`bit 10` of limb 2). Exact tie rounds down to even (`2^191`); adding 1 in
    // limb 0 sets the sticky bit and rounds up to `2^191 + 2^139`.
    let tie = U192([0, 0, (1u64 << 63) | (1u64 << 10)]);
    assert_eq!(tie.to_f64(), 2.0f64.powi(191));
    let above_tie = U192([1, 0, (1u64 << 63) | (1u64 << 10)]);
    assert_eq!(above_tie.to_f64(), 2.0f64.powi(191) + 2.0f64.powi(139));
}

#[test]
fn modulus_tables_are_valid_and_coprime() {
    for (set, table) in all_modulus_sets() {
        for mm in table {
            let p = i128::from(mm.p);
            assert_eq!(
                (i128::from(mm.root) * i128::from(mm.root) + 1).rem_euclid(p),
                0,
                "{set:?} root for {}",
                mm.p
            );
            assert_eq!(
                (2 * i128::from(mm.half_root) - i128::from(mm.root)).rem_euclid(p),
                0,
                "{set:?} half root for {}",
                mm.p
            );
        }
        let raw: Vec<u16> = table.iter().map(|mm| mm.p).collect();
        assert!(CrtPlan::new(&raw).is_some());
    }
    assert!(select_moduli_2m(0, ModulusSet::Primes1Mod4).is_none());
    assert!(select_moduli_2m(PRIMES_1_MOD_4.len() + 1, ModulusSet::Primes1Mod4).is_none());
    assert!(CrtPlan::new(&[]).is_none());
    assert!(CrtPlan::new(&[0]).is_none());
    assert!(CrtPlan::new(&[257]).is_none());
    assert!(CrtPlan::new(&[3, 9]).is_none());
    assert!(CrtPlan::new(&[2, 4]).is_none());
}

#[test]
fn crt_reconstruction_is_exact_for_both_signs() {
    for (set, table) in all_modulus_sets() {
        let raw: Vec<u16> = table.iter().map(|mm| mm.p).collect();
        let plan = CrtPlan::new(&raw).unwrap();
        for x in [0i128, 1, -1, 12_345, -12_345, 999_999, -999_999, -1_000_000] {
            let res = symmetric_residues(x, table);
            let (mag, neg) = plan.reconstruct_centered(&res);
            let got = if neg {
                -i128::try_from(mag.to_u128().unwrap()).unwrap()
            } else {
                i128::try_from(mag.to_u128().unwrap()).unwrap()
            };
            assert_eq!(got, x, "{set:?}");
            assert_eq!(plan.reconstruct_i128(&res), Some(x), "{set:?}");
            assert_eq!(plan.reconstruct_f64(&res), x as f64, "{set:?}");
        }
    }
}

#[test]
fn z_i_split_round_trips_every_modulus() {
    for (_, table) in all_modulus_sets() {
        for &mm in table {
            let p = i32::from(mm.p);
            for a in [-p, -p / 2, -1, 0, 1, p / 2, p] {
                for b in [-p, -1, 0, 1, p] {
                    let (u, v) = project_2m(a, b, mm);
                    let (re, im) = reconstruct_2m_both(i32::from(u), i32::from(v), mm);
                    assert_eq!(i32::from(re).rem_euclid(p), a.rem_euclid(p));
                    assert_eq!(i32::from(im).rem_euclid(p), b.rem_euclid(p));
                    let only = reconstruct_2m_real_only(i32::from(u), i32::from(v), mm);
                    assert_eq!(i32::from(only).rem_euclid(p), a.rem_euclid(p));
                }
            }
        }
    }
}

#[test]
fn truncating_scale_matches_the_exact_integer_definition() {
    use super::arith::{pow2_mod_u32, sym_mod_i32, sym_mod_i64};
    for &p in &[5u16, 13, 97, 241, 256] {
        for x in [-1000i64, -7, -1, 0, 1, 7, 1000] {
            for sft in -10..=10 {
                let scaled = if sft >= 0 {
                    x << sft
                } else {
                    x / (1i64 << (-sft))
                };
                assert_eq!(
                    i32::from(trunc_scale_f64_mod(x as f64, sft, p)),
                    i32::from(sym_mod_i64(scaled, i32::from(p))),
                    "p={p} x={x} sft={sft}"
                );
            }
        }
        // A large exponent goes through the modular squaring path.
        let expected = i32::from(sym_mod_i32(
            i32::try_from(pow2_mod_u32(1000, u32::from(p))).unwrap(),
            i32::from(p),
        ));
        assert_eq!(
            i32::from(trunc_scale_f64_mod(1.0, 1000, p)),
            expected,
            "p={p}"
        );
        assert_eq!(trunc_scale_f64_mod(0.0, 1000, p), 0);
        assert_eq!(trunc_scale_f64_mod(f64::NAN, 3, p), 0);
    }
}

#[test]
fn int8_gemm_matches_the_naive_oracle() {
    let mut state = 0x1234_5678_9abc_def0u64;
    for (m, n, k) in [
        (0, 3, 4),
        (1, 1, 1),
        (2, 3, 5),
        (7, 9, 17),
        (16, 16, 16),
        (12, 13, 40),
        (33, 7, 130),
    ] {
        let a: Vec<i8> = (0..m * k).map(|_| rand_i8(&mut state)).collect();
        let b: Vec<i8> = (0..n * k).map(|_| rand_i8(&mut state)).collect();
        let want = naive_gemm_i8(&a, &b, m, n, k);

        let mut scalar = vec![0i32; m * n];
        gemm_i8_nt_scalar(&a, &b, &mut scalar, m, n, k);
        assert_eq!(scalar, want, "scalar {m}x{n}x{k}");

        let mut dispatched = vec![0i32; m * n];
        gemm_i8_nt(&a, &b, &mut dispatched, m, n, k);
        assert_eq!(dispatched, want, "dispatch {m}x{n}x{k}");

        let planes = 2usize;
        let mut a2 = Vec::with_capacity(planes * m * k);
        let mut b2 = Vec::with_capacity(planes * n * k);
        for _ in 0..planes {
            a2.extend_from_slice(&a);
            b2.extend_from_slice(&b);
        }
        let mut c2 = vec![0i32; planes * m * n];
        gemm_i8_nt_batched(&a2, &b2, &mut c2, m, n, k, planes);
        for p in 0..planes {
            assert_eq!(
                &c2[p * m * n..(p + 1) * m * n],
                &want[..],
                "batched {m}x{n}x{k}"
            );
        }
    }
}

#[test]
fn float_gemm_baselines_match_the_naive_oracle() {
    let (m, n, k) = (8usize, 8usize, 8usize);
    let a32: Vec<f32> = (0..m * k).map(|i| i as f32 - 20.0).collect();
    let b32: Vec<f32> = (0..n * k).map(|i| (i % 7) as f32 - 3.0).collect();
    let a64: Vec<f64> = a32.iter().map(|&x| f64::from(x)).collect();
    let b64: Vec<f64> = b32.iter().map(|&x| f64::from(x)).collect();
    let mut c32 = vec![0.0f32; m * n];
    gemm_f32_nt(&a32, &b32, &mut c32, m, n, k);
    let mut c64 = vec![0.0f64; m * n];
    gemm_f64_nt(&a64, &b64, &mut c64, m, n, k);
    for i in 0..m {
        for j in 0..n {
            let mut s32 = 0.0f32;
            let mut s64 = 0.0f64;
            for h in 0..k {
                s32 += a32[i * k + h] * b32[j * k + h];
                s64 += a64[i * k + h] * b64[j * k + h];
            }
            assert_eq!(c32[i * n + j], s32);
            assert_eq!(c64[i * n + j], s64);
        }
    }
}

#[test]
fn floating_baselines_agree_on_small_integers() {
    let (m, n, k) = (3usize, 4usize, 5usize);
    let mut state = 7u64;
    let a_re: Vec<f64> = (0..m * k).map(|_| f64::from(rand_i8(&mut state))).collect();
    let a_im: Vec<f64> = (0..m * k).map(|_| f64::from(rand_i8(&mut state))).collect();
    let b_re: Vec<f64> = (0..k * n).map(|_| f64::from(rand_i8(&mut state))).collect();
    let b_im: Vec<f64> = (0..k * n).map(|_| f64::from(rand_i8(&mut state))).collect();
    let (want_re, want_im) = naive_zgemm_f64(&a_re, &a_im, &b_re, &b_im, m, n, k);

    for (got_re, got_im) in [
        zgemm_f64_4m(&a_re, &a_im, &b_re, &b_im, m, n, k).unwrap(),
        zgemm_f64_3m_karatsuba(&a_re, &a_im, &b_re, &b_im, m, n, k).unwrap(),
        zgemm_f64_compensated_ref(&a_re, &a_im, &b_re, &b_im, m, n, k).unwrap(),
    ] {
        assert_eq!(got_re, want_re);
        assert_eq!(got_im, want_im);
    }
    let hermitian = hermitian_real_f64_2m_real(&a_re, &a_im, &b_re, &b_im, m, n, k).unwrap();
    for i in 0..m {
        for j in 0..n {
            let mut direct = 0.0f64;
            for h in 0..k {
                direct += a_re[i * k + h] * b_re[j * k + h] + a_im[i * k + h] * b_im[j * k + h];
            }
            assert_eq!(hermitian[i * n + j], direct);
        }
    }
}

#[test]
fn crt_complex_gemm_is_exact_on_integers() {
    let (m, n, k) = (3usize, 4usize, 5usize);
    let mut state = 99u64;
    let a_re: Vec<f64> = (0..m * k)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let a_im: Vec<f64> = (0..m * k)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let b_re: Vec<f64> = (0..k * n)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let b_im: Vec<f64> = (0..k * n)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let (want_re, want_im) = naive_zgemm_f64(&a_re, &a_im, &b_re, &b_im, m, n, k);

    for mode in [ScalingMode::Fast, ScalingMode::Accurate] {
        let cfg = CrtConfig::new(8, mode, ModulusSet::Primes1Mod4);
        let (got_re, got_im) = zgemm_f64_crt_2m(&a_re, &a_im, &b_re, &b_im, m, n, k, cfg).unwrap();
        assert_eq!(got_re, want_re, "{mode:?}");
        assert_eq!(got_im, want_im, "{mode:?}");
    }

    // A * B^H and its real part, B read as [n, k].
    let b_ht_re: Vec<f64> = (0..n * k)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let b_ht_im: Vec<f64> = (0..n * k)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let (want_ht_re, want_ht_im) = {
        let mut re = vec![0.0f64; m * n];
        let mut im = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s_re = 0.0f64;
                let mut s_im = 0.0f64;
                for h in 0..k {
                    let (ar, ai) = (a_re[i * k + h], a_im[i * k + h]);
                    let (br, bi) = (b_ht_re[j * k + h], b_ht_im[j * k + h]);
                    s_re += ar * br + ai * bi;
                    s_im += ai * br - ar * bi;
                }
                re[i * n + j] = s_re;
                im[i * n + j] = s_im;
            }
        }
        (re, im)
    };
    let cfg = CrtConfig::new(8, ScalingMode::Fast, ModulusSet::Primes1Mod4);
    let (got_ht_re, got_ht_im) =
        zgemm_f64_crt_2m_hermitian(&a_re, &a_im, &b_ht_re, &b_ht_im, m, n, k, cfg).unwrap();
    assert_eq!(got_ht_re, want_ht_re);
    assert_eq!(got_ht_im, want_ht_im);
    let real_only =
        hermitian_real_f64_crt_2m(&a_re, &a_im, &b_ht_re, &b_ht_im, m, n, k, cfg).unwrap();
    assert_eq!(real_only, want_ht_re);
}

#[test]
fn crt_gaussian_integer_gemm_is_exact() {
    let (m, n, k) = (3usize, 3usize, 4usize);
    let mut state = 4242u64;
    let a: Vec<Cell<i64>> = (0..m * k)
        .map(|_| Cell {
            a: i64::from(rand_i8(&mut state) % 4),
            b: i64::from(rand_i8(&mut state) % 4),
        })
        .collect();
    let b: Vec<Cell<i64>> = (0..k * n)
        .map(|_| Cell {
            a: i64::from(rand_i8(&mut state) % 4),
            b: i64::from(rand_i8(&mut state) % 4),
        })
        .collect();
    let want = naive_cgemm_zi(&a, &b, m, n, k);
    let got = cgemm_zi_crt_2m(&a, &b, m, n, k, 8, ModulusSet::Primes1Mod4).unwrap();
    for (value, &(re, im)) in got.iter().zip(&want) {
        assert_eq!((value.a, value.b), (re, im));
    }
}

#[test]
fn crt_gaussian_integer_gemm_refuses_out_of_range() {
    let a = [Cell {
        a: i64::MAX,
        b: i64::MIN,
    }];
    let b = [Cell {
        a: i64::MAX,
        b: i64::MIN,
    }];
    assert_eq!(
        cgemm_zi_crt_2m(&a, &b, 1, 1, 1, 8, ModulusSet::Primes1Mod4),
        Err(CrtComplexError::ModulusRangeExceeded)
    );
    assert_eq!(
        cgemm_zi_crt_2m(&[], &[], 0, 0, 0, 8, ModulusSet::Primes1Mod4),
        Ok(Vec::new())
    );
}

#[test]
fn crt_gemm_refuses_bad_input() {
    let cfg = CrtConfig::new(8, ScalingMode::Fast, ModulusSet::Primes1Mod4);
    let empty: [f64; 0] = [];
    assert_eq!(
        zgemm_f64_crt_2m(&empty, &empty, &empty, &empty, 1, 1, 1, cfg),
        Err(CrtComplexError::ShapeMismatch)
    );
    assert_eq!(
        zgemm_f64_crt_2m(&empty, &empty, &empty, &empty, 0, 0, MAX_K_INT8 + 1, cfg),
        Err(CrtComplexError::InnerDimTooLarge)
    );
    let bad = CrtConfig::new(0, ScalingMode::Fast, ModulusSet::Primes1Mod4);
    let one = [1.0f64];
    assert_eq!(
        zgemm_f64_crt_2m(&one, &one, &one, &one, 1, 1, 1, bad),
        Err(CrtComplexError::InvalidModuliCount)
    );
    let nan = [f64::NAN];
    assert_eq!(
        zgemm_f64_crt_2m(&nan, &one, &one, &one, 1, 1, 1, cfg),
        Err(CrtComplexError::NonFiniteInput)
    );
}

#[test]
fn paper_3m_crt_is_exact_on_integers() {
    let (m, n, k) = (3usize, 4usize, 5usize);
    let mut state = 11u64;
    let a_re: Vec<f64> = (0..m * k)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let a_im: Vec<f64> = (0..m * k)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let b_re: Vec<f64> = (0..k * n)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let b_im: Vec<f64> = (0..k * n)
        .map(|_| f64::from(rand_i8(&mut state) % 5))
        .collect();
    let (want_re, want_im) = naive_zgemm_f64(&a_re, &a_im, &b_re, &b_im, m, n, k);
    let (got_re, got_im) =
        zgemm_f64_crt_3m_paper(&a_re, &a_im, &b_re, &b_im, m, n, k, 8, ScalingMode::Fast).unwrap();
    assert_eq!(got_re, want_re);
    assert_eq!(got_im, want_im);
}

#[test]
fn rope_rotation_preserves_pairs_and_skips_the_tail() {
    let (seq, head_dim, rope_dims) = (3usize, 8usize, 4usize);
    let mut x: Vec<f64> = (0..seq * head_dim)
        .map(|i| (i as f64) * 0.25 - 1.0)
        .collect();
    let original = x.clone();
    rope_rotate_f64(
        &mut x,
        seq,
        head_dim,
        rope_dims,
        10_000.0,
        0,
        RopePairing::NeoX,
    )
    .unwrap();
    for t in 0..seq {
        let row = &x[t * head_dim..(t + 1) * head_dim];
        let orig = &original[t * head_dim..(t + 1) * head_dim];
        for j in 0..rope_dims / 2 {
            let (i0, i1) = (j, j + rope_dims / 2);
            let before = orig[i0] * orig[i0] + orig[i1] * orig[i1];
            let after = row[i0] * row[i0] + row[i1] * row[i1];
            assert!((before - after).abs() < 1e-12);
        }
        for i in rope_dims..head_dim {
            assert_eq!(row[i], orig[i], "tail index {i}");
        }
    }
    // At position zero the angle is zero: the rotated prefix is unchanged.
    for i in 0..rope_dims {
        assert!((x[i] - original[i]).abs() < 1e-15);
    }

    let mut adj = original.clone();
    rope_rotate_f64(
        &mut adj,
        seq,
        head_dim,
        rope_dims,
        10_000.0,
        0,
        RopePairing::Adjacent,
    )
    .unwrap();
    for j in 0..rope_dims / 2 {
        let freq = 10_000f64.powf(-2.0 * j as f64 / rope_dims as f64);
        let (s, c) = (0.0f64 * freq).sin_cos();
        let (x0, x1) = (original[2 * j], original[2 * j + 1]);
        assert!((adj[2 * j] - (x0 * c - x1 * s)).abs() < 1e-15);
    }
}

#[test]
fn rope_refuses_bad_geometry() {
    let mut x = vec![0.0f64; 8];
    assert_eq!(
        rope_rotate_f64(&mut x, 1, 7, 7, 10_000.0, 0, RopePairing::NeoX),
        Err(CrtComplexError::BadRopeGeometry)
    );
    assert_eq!(
        rope_rotate_f64(&mut x, 1, 8, 9, 10_000.0, 0, RopePairing::NeoX),
        Err(CrtComplexError::BadRopeGeometry)
    );
    assert_eq!(
        rope_rotate_f64(&mut x, 1, 8, 8, 0.0, 0, RopePairing::NeoX),
        Err(CrtComplexError::BadRopeGeometry)
    );
    assert_eq!(
        rope_rotate_f64(&mut x, 2, 8, 8, 10_000.0, 0, RopePairing::NeoX),
        Err(CrtComplexError::ShapeMismatch)
    );
}

#[test]
fn rope_complex_packing_keeps_the_real_inner_product() {
    let (rows, head_dim, rope_dims) = (3usize, 8usize, 8usize);
    let mut state = 5u64;
    let x: Vec<f64> = (0..rows * head_dim)
        .map(|_| f64::from(rand_i8(&mut state)))
        .collect();
    for pairing in [RopePairing::NeoX, RopePairing::Adjacent] {
        let (re, im) = pack_rope_complex_f64(&x, rows, head_dim, rope_dims, pairing).unwrap();
        let kc = head_dim / 2;
        for i in 0..rows {
            for j in 0..rows {
                let mut direct = 0.0f64;
                let mut packed = 0.0f64;
                for h in 0..head_dim {
                    direct += x[i * head_dim + h] * x[j * head_dim + h];
                }
                for c in 0..kc {
                    packed += re[i * kc + c] * re[j * kc + c] + im[i * kc + c] * im[j * kc + c];
                }
                assert_eq!(direct, packed, "{pairing:?} {i} {j}");
            }
        }
    }
}

#[test]
fn rope_attention_scores_match_the_direct_dot() {
    let (m, n, head_dim) = (2usize, 3usize, 4usize);
    let mut state = 808u64;
    let q: Vec<f64> = (0..m * head_dim)
        .map(|_| f64::from(rand_i8(&mut state)))
        .collect();
    let k: Vec<f64> = (0..n * head_dim)
        .map(|_| f64::from(rand_i8(&mut state)))
        .collect();
    let cfg = CrtConfig::new(8, ScalingMode::Fast, ModulusSet::Primes1Mod4);
    let got = rope_attention_scores_crt_2m_f64(
        &q,
        &k,
        m,
        n,
        head_dim,
        head_dim,
        RopePairing::NeoX,
        0.5,
        cfg,
    )
    .unwrap();
    for i in 0..m {
        for j in 0..n {
            let mut direct = 0.0f64;
            for h in 0..head_dim {
                direct += q[i * head_dim + h] * k[j * head_dim + h];
            }
            assert_eq!(got[i * n + j], direct * 0.5);
        }
    }
}

#[test]
fn spv_builders_emit_well_formed_modules() {
    use crate::gpu::simt::{SPV_MAGIC, SPV_VERSION_1_3};
    let modules = [
        gpu_spv::crt_i8_gemm_dp4a_module(),
        gpu_spv::gemm_f32_tiled_module(),
        gpu_spv::gemm_f64_tiled_module(),
    ];
    let bytes = [
        gpu_spv::crt_i8_gemm_dp4a_bytes(),
        gpu_spv::gemm_f32_tiled_bytes(),
        gpu_spv::gemm_f64_tiled_bytes(),
    ];
    for (module, bytes) in modules.iter().zip(&bytes) {
        assert_eq!(module[0], SPV_MAGIC);
        assert_eq!(module[1], SPV_VERSION_1_3);
        assert_eq!(module[2], 0);
        assert_eq!(module[4], 0);
        assert_eq!(bytes.len(), module.len() * 4);
        // Every instruction carries a nonzero word count that fits in the module.
        let mut at = 5usize;
        while at < module.len() {
            let wc = usize::try_from(module[at] >> 16).unwrap();
            assert!(wc > 0, "zero-length instruction at {at}");
            assert!(at + wc <= module.len(), "instruction overruns at {at}");
            at += wc;
        }
        assert_eq!(at, module.len());
    }
    let dp4a = gpu_spv::crt_i8_gemm_dp4a_module();
    assert!(dp4a.iter().any(|&w| (w & 0xffff) == 4450), "OpSDot");
    let f64m = gpu_spv::gemm_f64_tiled_module();
    assert!(
        f64m.windows(2).any(|w| (w[0] & 0xffff) == 17 && w[1] == 10),
        "Float64 capability"
    );
    assert!(
        gpu_spv::gemm_f32_tiled_module()
            .iter()
            .any(|&w| (w & 0xffff) == 15),
        "OpEntryPoint"
    );
}

#[test]
fn committed_coopmat_spirv_is_the_glsl() {
    use crate::gpu::nn::GLSLC_ARGS;
    use crate::gpu::simt::{SPV_MAGIC, SPV_VERSION_1_3};
    let committed = gpu_spv::CRT_I8_COOPMAT_SPV;
    assert_eq!(committed.len() % 4, 0);
    let first = u32::from_le_bytes([committed[0], committed[1], committed[2], committed[3]]);
    let second = u32::from_le_bytes([committed[4], committed[5], committed[6], committed[7]]);
    assert_eq!(first, SPV_MAGIC);
    assert_eq!(second, SPV_VERSION_1_3);

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/spirv");
    let out = std::env::temp_dir().join(format!("crt_i8_coopmat_{}.spv", std::process::id()));
    let status = std::process::Command::new("glslc")
        .args(GLSLC_ARGS)
        .arg(dir.join("crt_i8_coopmat.comp"))
        .arg("-o")
        .arg(&out)
        .status()
        .expect("glslc must be on PATH: the committed SPIR-V is checked against it");
    assert!(status.success(), "glslc failed: {status}");
    let fresh = std::fs::read(&out).expect("glslc output");
    let _ = std::fs::remove_file(&out);
    assert!(
        fresh == committed,
        "src/gpu/spirv/crt_i8_coopmat.spv is stale: recompile with glslc {GLSLC_ARGS:?}"
    );
}

#[test]
#[ignore = "benchmark, not a gate: run with --release --ignored --nocapture"]
fn qwen4_full_attention_shapes_bench() {
    use std::time::Instant;
    // Qwen4-35B-A3B full-attention tensors: q [8192, 2048], k/v [512, 2048],
    // output [2048, 4096], shared ffn [2048, 512] and [512, 2048], 8 routed experts,
    // head_dim 256. `T` is the token count.
    const T: usize = 32;
    let shapes: &[(&str, usize, usize, usize)] = &[
        ("attn_scores", T, T, 256),
        ("attn_k", T, 512, 2048),
        ("attn_v", T, 512, 2048),
        ("attn_q", T, 8192, 2048),
        ("attn_output", T, 2048, 4096),
        ("ffn_gate_shexp", T, 2048, 512),
        ("ffn_down_shexp", T, 512, 2048),
        ("expert_gate_up_x8", T, 2048 * 8, 512),
    ];
    let cfg = CrtConfig::new(8, ScalingMode::Fast, ModulusSet::Primes1Mod4);
    println!("Qwen4-35B-A3B full-attention shapes, T={T}, 8 primes, Fast scaling");
    println!(
        "{:<18} {:>5} {:>6} {:>5} {:>12} {:>12} {:>12} {:>10}",
        "shape", "m", "n", "k", "crt_ms", "4m_ms", "3m_ms", "max_rel"
    );
    for &(name, m, n, k) in shapes {
        let mut state = 0x5eed_1234_9876_abcdu64;
        let a_re: Vec<f64> = (0..m * k)
            .map(|_| f64::from(rand_i8(&mut state)) / 64.0)
            .collect();
        let a_im: Vec<f64> = (0..m * k)
            .map(|_| f64::from(rand_i8(&mut state)) / 64.0)
            .collect();
        let b_re: Vec<f64> = (0..k * n)
            .map(|_| f64::from(rand_i8(&mut state)) / 64.0)
            .collect();
        let b_im: Vec<f64> = (0..k * n)
            .map(|_| f64::from(rand_i8(&mut state)) / 64.0)
            .collect();

        let t0 = Instant::now();
        let (c_re, c_im) = zgemm_f64_crt_2m(&a_re, &a_im, &b_re, &b_im, m, n, k, cfg).unwrap();
        let t_crt = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let (r_re, r_im) = zgemm_f64_4m(&a_re, &a_im, &b_re, &b_im, m, n, k).unwrap();
        let t_4m = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let (k_re, k_im) = zgemm_f64_3m_karatsuba(&a_re, &a_im, &b_re, &b_im, m, n, k).unwrap();
        let t_3m = t0.elapsed().as_secs_f64() * 1e3;

        let mut max_rel = 0.0f64;
        for idx in 0..m * n {
            let scale = r_re[idx].abs().max(r_im[idx].abs()).max(1e-300);
            max_rel = max_rel
                .max((c_re[idx] - r_re[idx]).abs() / scale)
                .max((c_im[idx] - r_im[idx]).abs() / scale);
            let scale = k_re[idx].abs().max(k_im[idx].abs()).max(1e-300);
            max_rel = max_rel
                .max((c_re[idx] - k_re[idx]).abs() / scale)
                .max((c_im[idx] - k_im[idx]).abs() / scale);
        }
        assert!(max_rel < 1e-3, "{name}: relative error {max_rel:e}");
        println!(
            "{name:<18} {m:>5} {n:>6} {k:>5} {t_crt:>12.3} {t_4m:>12.3} {t_3m:>12.3} {max_rel:>10.2e}"
        );
    }
}

#[test]
fn presets_name_the_recommended_counts() {
    assert_eq!(
        CrtConfig::preset_f32(ScalingMode::Fast).num_moduli,
        moduli::recommended_moduli_f32(ScalingMode::Fast, ModulusSet::Primes1Mod4)
    );
    assert_eq!(
        CrtConfig::preset_f64(ScalingMode::Accurate).num_moduli,
        moduli::recommended_moduli_f64(ScalingMode::Accurate, ModulusSet::Primes1Mod4)
    );
    assert!(CrtConfig::preset_f32(ScalingMode::Fast).num_moduli <= PRIMES_1_MOD_4.len());
    assert!(CrtConfig::preset_f64(ScalingMode::Fast).num_moduli <= PRIMES_1_MOD_4.len());
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a Vulkan device with cooperative matrix support"]
fn coopmat_int8_kernel_matches_cpu() {
    use crate::gpu::vulkan::{
        check, Vk, ACCESS_HOST_READ, ACCESS_SHADER_WRITE, BUFFER_USAGE_STORAGE,
        MEMORY_HOST_COHERENT, MEMORY_HOST_VISIBLE, PIPELINE_BIND_POINT_COMPUTE, STAGE_COMPUTE,
        STAGE_HOST,
    };
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    // One plane, one 64x64x32 tile: the shader's M16N16K32 cooperative-matrix layout.
    const M: usize = 64;
    const N: usize = 64;
    const K: usize = 32;
    let mut state = 0x00c0_ffee_1234_5678u64;
    let a: Vec<i8> = (0..M * K).map(|_| rand_i8(&mut state)).collect();
    let b: Vec<i8> = (0..N * K).map(|_| rand_i8(&mut state)).collect();
    let mut want = vec![0i32; M * N];
    gemm_i8_nt_scalar(&a, &b, &mut want, M, N, K);

    let meta = [M as u32, N as u32, 1u32, 0u32];
    let bytes_a = M * K;
    let bytes_b = N * K;
    let bytes_c = M * N * 4;
    let host = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;
    let got = unsafe {
        let (ba, ma) = vk
            .buffer(bytes_a as u64, BUFFER_USAGE_STORAGE, host)
            .expect("a");
        let (bb, mb) = vk
            .buffer(bytes_b as u64, BUFFER_USAGE_STORAGE, host)
            .expect("b");
        let (bc, mc) = vk
            .buffer(bytes_c as u64, BUFFER_USAGE_STORAGE, host)
            .expect("c");
        let (bm, mm) = vk.buffer(16, BUFFER_USAGE_STORAGE, host).expect("meta");
        std::ptr::copy_nonoverlapping(a.as_ptr().cast::<u8>(), vk.map(ma).cast(), bytes_a);
        std::ptr::copy_nonoverlapping(b.as_ptr().cast::<u8>(), vk.map(mb).cast(), bytes_b);
        std::ptr::copy_nonoverlapping(meta.as_ptr().cast::<u8>(), vk.map(mm).cast(), 16);
        let (layout, dset) = vk.ssbo_set(&[ba, bb, bc, bm]);
        let pipe = vk.pipeline(gpu_spv::CRT_I8_COOPMAT_SPV, layout);
        // One-shot test work: one command buffer from the device pool, never freed (Orca item 662).
        let cb = vk.command_buffer();
        vk.begin(cb);
        (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, pipe);
        (vk.bind_sets)(
            cb,
            PIPELINE_BIND_POINT_COMPUTE,
            layout,
            0,
            1,
            &dset,
            0,
            std::ptr::null(),
        );
        (vk.dispatch)(cb, 1, 1, 1);
        vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_HOST,
            ACCESS_SHADER_WRITE,
            ACCESS_HOST_READ,
        );
        check((vk.end_cb)(cb), "vkEndCommandBuffer");
        vk.submit_wait(cb);
        std::slice::from_raw_parts(vk.map(mc).cast::<i32>(), M * N).to_vec()
    };
    let bad: Vec<usize> = (0..M * N).filter(|&i| got[i] != want[i]).collect();
    println!("coopmat int8: {} of {} differ", bad.len(), M * N);
    for &i in bad.iter().take(5) {
        println!("  {}: device {} cpu {}", i, got[i], want[i]);
    }
    assert!(bad.is_empty());
}

/// Device-side timing of the CRT INT8 kernels against the Vulkan `f32`/`f64` tiled kernels on the
/// Qwen4-35B-A3B full-attention shapes: the ignored test `qwen4_full_attention_shapes_gpu_bench`.
///
/// Measurement: Vulkan timestamp queries (`vkCmdWriteTimestamp2` at `ALL_COMMANDS`, read back with
/// `vkGetQueryPoolResults`), one timestamp pair around one batched dispatch per timed run, after
/// `WARMUP` untimed submits of the same dispatch; `RUNS` timed submits, each its own command buffer
/// and queue drain. Operands live in device-local memory (uploaded once per configuration through
/// the staging copy; the upload is never inside a timed region). The wall time of each timed
/// submit is recorded beside the device time as the fence-calibrated cross-check.
#[cfg(feature = "gpu")]
mod gpu_bench {
    use super::*;
    use crate::gpu::runtime::{Buffer, DescriptorSet, Gpu, Pipeline};
    use crate::gpu::vulkan::{
        check, BufferCopy, CommandBuffer, Vk, ACCESS_HOST_READ, ACCESS_SHADER_WRITE,
        ACCESS_TRANSFER_READ, ACCESS_TRANSFER_WRITE, PIPELINE_BIND_POINT_COMPUTE,
        STAGE_ALL_COMMANDS, STAGE_COMPUTE, STAGE_HOST, STAGE_TRANSFER,
    };

    /// Timed submits per configuration.
    const RUNS: usize = 20;
    /// The clock warm-up before every timed configuration: sustained dispatches for at least
    /// [`WARMUP_MIN`], until the last six device times are within `5 %` of their mean, for at most
    /// [`WARMUP_MAX`]. Without it the first configurations of a run are measured while the device is
    /// still raising its clocks (a five-fold spread was observed across one configuration's runs).
    const WARMUP_MIN: std::time::Duration = std::time::Duration::from_millis(1000);
    const WARMUP_MAX: std::time::Duration = std::time::Duration::from_millis(4000);
    /// The real GEMMs of each complex GEMM: CRT-2M over 8 primes (the `f32` preset) is `16` INT8
    /// planes, over 17 primes (the `f64` preset) `34`; the 3M Karatsuba baseline is `3` planes.
    const PLANES: [usize; 3] = [1, 16, 34];
    const FP_PLANES: [usize; 2] = [1, 3];

    struct Shape {
        name: &'static str,
        m_pad: usize,
        n_pad: usize,
        k: usize,
    }

    #[derive(Debug, Clone, Copy)]
    struct Stats {
        mean_us: f64,
        min_us: f64,
        max_us: f64,
        std_us: f64,
        wall_us: f64,
        warmup_dispatches: usize,
    }

    fn stats(samples: &[f64], wall: f64, warmup_dispatches: usize) -> Stats {
        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        let var = samples
            .iter()
            .map(|&s| (s - mean) * (s - mean))
            .sum::<f64>()
            / n;
        Stats {
            mean_us: mean,
            min_us: samples.iter().copied().fold(f64::INFINITY, f64::min),
            max_us: samples.iter().copied().fold(0.0, f64::max),
            std_us: var.sqrt(),
            wall_us: wall / n,
            warmup_dispatches,
        }
    }

    /// `planes` matrices `[rows][k]` of `i8`, each into `[k/4][rows]` of `u32`: four consecutive
    /// `k` per word, the layout the `OpSDot` kernel's `A` (`[plane][k/4][m_pad]`) and `B`
    /// (`[plane][k/4][n_pad]`) take.
    fn pack_dp4a(src: &[i8], planes: usize, rows: usize, k: usize) -> Vec<u8> {
        assert!(k.is_multiple_of(4));
        let mut dst = vec![0u8; src.len()];
        for p in 0..planes {
            for r in 0..rows {
                for c4 in 0..k / 4 {
                    let at = p * (k / 4) * rows + c4 * rows + r;
                    for h in 0..4 {
                        dst[4 * at + h] = src[p * rows * k + r * k + 4 * c4 + h] as u8;
                    }
                }
            }
        }
        dst
    }

    /// One plane `[rows][k]` of `T` into `[k][rows]`: the `k`-major layout of the tiled
    /// `f32`/`f64` kernel (`A` is `[plane][k][m_pad]`, `B` is `[plane][k][n_pad]`).
    fn pack_k_major<T: Copy>(src: &[T], rows: usize, k: usize) -> Vec<T> {
        assert_eq!(src.len(), rows * k);
        let mut dst = vec![src[0]; src.len()];
        for r in 0..rows {
            for c in 0..k {
                dst[c * rows + r] = src[r * k + c];
            }
        }
        dst
    }

    unsafe fn record(
        vk: &Vk,
        cb: CommandBuffer,
        pipe: &Pipeline,
        dset: &DescriptorSet,
        groups: (u32, u32, u32),
    ) {
        (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
        (vk.bind_sets)(
            cb,
            PIPELINE_BIND_POINT_COMPUTE,
            pipe.layout,
            0,
            1,
            &dset.set,
            0,
            std::ptr::null(),
        );
        (vk.dispatch)(cb, groups.0, groups.1, groups.2);
    }

    /// One timestamped submit of the dispatch; the device time in µs and the wall time of the
    /// submit. One pool serves every call: each submit drains the queue, so the host reset between
    /// submits never races a pending write (without host query reset the reset is recorded first).
    unsafe fn timed_submit(
        vk: &Vk,
        cb: CommandBuffer,
        pipe: &Pipeline,
        dset: &DescriptorSet,
        groups: (u32, u32, u32),
        pool: &crate::gpu::vulkan::QueryPool,
        host_reset: bool,
    ) -> (f64, f64) {
        if host_reset {
            vk.reset_timestamps_host(pool);
        }
        vk.reset_cb(cb);
        vk.begin(cb);
        if !host_reset {
            vk.cmd_reset_timestamps(cb, pool);
        }
        vk.cmd_write_timestamp(cb, pool, STAGE_ALL_COMMANDS, 0);
        record(vk, cb, pipe, dset, groups);
        vk.cmd_write_timestamp(cb, pool, STAGE_ALL_COMMANDS, 1);
        check((vk.end_cb)(cb), "vkEndCommandBuffer");
        let t0 = std::time::Instant::now();
        vk.submit_wait(cb);
        let wall = t0.elapsed().as_secs_f64() * 1e6;
        let ts = vk.read_timestamps(pool);
        let us = (ts[1].wrapping_sub(ts[0])) as f64 * f64::from(vk.timestamp_period) / 1000.0;
        (us, wall)
    }

    /// Warm the device's clocks with sustained dispatches (see [`WARMUP_MIN`]), then time `RUNS`
    /// submits of one batched dispatch. Returns the device time per dispatch (the timestamp pair),
    /// the mean wall time of the timed submits, and the warm-up dispatch count.
    unsafe fn time_dispatch(
        vk: &Vk,
        cb: CommandBuffer,
        pipe: &Pipeline,
        dset: &DescriptorSet,
        groups: (u32, u32, u32),
    ) -> Stats {
        let pool = vk.timestamp_pool(2);
        let host_reset = vk.reset_timestamps_host(&pool);
        let start = std::time::Instant::now();
        let mut recent: std::collections::VecDeque<f64> = Default::default();
        let mut warmups = 0usize;
        loop {
            let (us, _) = timed_submit(vk, cb, pipe, dset, groups, &pool, host_reset);
            warmups += 1;
            recent.push_back(us);
            if recent.len() > 6 {
                recent.pop_front();
            }
            let settled = recent.len() == 6 && {
                let mean = recent.iter().sum::<f64>() / 6.0;
                let spread = recent.iter().copied().fold(0.0f64, |a, b| a.max(b))
                    - recent.iter().copied().fold(f64::INFINITY, f64::min);
                spread <= 0.05 * mean
            };
            if (start.elapsed() >= WARMUP_MIN && settled) || start.elapsed() >= WARMUP_MAX {
                break;
            }
        }
        let mut samples = Vec::with_capacity(RUNS);
        let mut wall = 0.0f64;
        for _ in 0..RUNS {
            let (us, w) = timed_submit(vk, cb, pipe, dset, groups, &pool, host_reset);
            samples.push(us);
            wall += w;
        }
        stats(&samples, wall, warmups)
    }

    /// One dispatch, then a copy of `bytes` of `C` into host memory.
    unsafe fn dispatch_and_readback(
        vk: &Vk,
        cb: CommandBuffer,
        pipe: &Pipeline,
        dset: &DescriptorSet,
        groups: (u32, u32, u32),
        c: &Buffer,
        host_c: &Buffer,
        bytes: u64,
    ) {
        vk.reset_cb(cb);
        vk.begin(cb);
        record(vk, cb, pipe, dset, groups);
        vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_TRANSFER,
            ACCESS_SHADER_WRITE,
            ACCESS_TRANSFER_READ,
        );
        let region = BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: bytes,
        };
        (vk.copy_buffer)(cb, c.buffer, host_c.buffer, 1, &region);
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

    /// The Qwen4-35B-A3B full-attention shapes at token count `t`: `m = t` rows of the query or
    /// activation against the weight `[n, k]`; `m` and `n` are padded to the kernels' 64 tiles.
    fn shapes(t: usize) -> Vec<Shape> {
        let pad = |n: usize| n.div_ceil(64) * 64;
        [
            ("attn_scores", 32, 256),
            ("attn_k", 512, 2048),
            ("attn_q", 8192, 2048),
            ("attn_output", 2048, 4096),
            ("expert_gate_up_x8", 16384, 512),
        ]
        .into_iter()
        .map(|(name, n, k)| Shape {
            name,
            m_pad: pad(t),
            n_pad: pad(n),
            k,
        })
        .collect()
    }

    #[test]
    #[ignore = "benchmark, not a gate: needs the RTX 3060; run with --release --features gpu --ignored --nocapture"]
    fn qwen4_full_attention_shapes_gpu_bench() {
        run_bench(
            std::env::var("CRT_BENCH_TOKENS")
                .ok()
                .map(|v| {
                    v.split(',')
                        .map(|s| s.parse().expect("token count"))
                        .collect()
                })
                .unwrap_or_else(|| vec![32, 128, 256]),
        );
    }

    fn run_bench(token_counts: Vec<usize>) {
        let gpu = match Gpu::with_stage_capacity(600 << 20) {
            Ok(g) => g,
            Err(e) => {
                println!("SKIP: no Vulkan device: {e}");
                return;
            }
        };
        let vk = &gpu.vk;
        println!(
            "device: {} | timestamp period {} ns, {} valid bits | coopmat {} | f64 {}",
            vk.device_name,
            vk.timestamp_period,
            vk.timestamp_valid_bits,
            vk.has_coopmat,
            vk.has_f64
        );
        if vk.timestamp_valid_bits == 0 {
            println!("SKIP: the device reports no timestamp support");
            return;
        }
        assert!(
            vk.has_coopmat,
            "the cooperative-matrix INT8 kernel needs VK_KHR_cooperative_matrix int8 16x16x32"
        );
        let pipe_coop = gpu.pipeline(gpu_spv::CRT_I8_COOPMAT_SPV, 4);
        let pipe_dp4a = gpu.pipeline(&gpu_spv::crt_i8_gemm_dp4a_bytes(), 4);
        let pipe_f32 = gpu.pipeline(&gpu_spv::gemm_f32_tiled_bytes(), 4);
        let pipe_f64 = vk
            .has_f64
            .then(|| gpu.pipeline(&gpu_spv::gemm_f64_tiled_bytes(), 4));

        // The device-local operand buffers, sized for the largest configuration, reused by every
        // shape: INT8 `[34 planes]` for A `[256][4096]`, B `[16384][2048]`, C `[256][16384]`.
        let (a_i8, b_i8, c_i8) = (
            gpu.device_buffer(34 * 256 * 4096),
            gpu.device_buffer(34 * 16384 * 2048),
            gpu.device_buffer(34 * 256 * 16384 * 4),
        );
        let (a_f64, b_f64, c_f64) = (
            gpu.device_buffer(3 * 256 * 4096 * 8),
            gpu.device_buffer(3 * 16384 * 2048 * 8),
            gpu.device_buffer(3 * 256 * 16384 * 8),
        );
        let (a_f32, b_f32, c_f32) = (
            gpu.device_buffer(3 * 256 * 4096 * 4),
            gpu.device_buffer(3 * 16384 * 2048 * 4),
            gpu.device_buffer(3 * 256 * 16384 * 4),
        );
        let (meta_buf, meta_ptr) = gpu.host_buffer(16);
        let (host_c, host_c_ptr) = gpu.host_read_buffer(34 * 256 * 16384 * 4);
        let cb = unsafe { vk.reusable_command_buffer() };

        unsafe {
            println!(
                "{:>4} {:<18} {:>5} {:>6} {:>5} {:<26} {:>6} {:>5} {:>10} {:>8} {:>8} {:>7} {:>9} {:>9}",
                "T", "shape", "m_pad", "n_pad", "k", "kernel", "planes", "warm", "mean_us", "min_us", "max_us", "std_us", "wall_us", "GMAC/s"
            );
            for &t in &token_counts {
                for shape in shapes(t) {
                    let Shape {
                        name,
                        m_pad,
                        n_pad,
                        k,
                    } = shape;
                    let meta_i8 = [m_pad as u32, n_pad as u32, (k / 32) as u32, 0u32];
                    let meta_dp4a = [m_pad as u32, n_pad as u32, (k / 4) as u32, 0u32];
                    let meta_fp = [m_pad as u32, n_pad as u32, k as u32, 0u32];
                    let groups_coop = ((m_pad / 64) as u32, (n_pad / 64) as u32, 0);
                    let groups_tiled = ((n_pad / 64) as u32, (m_pad / 64) as u32, 0);
                    let macs = (m_pad * n_pad * k) as f64;

                    // INT8 planes in the coopmat layout: `a[plane][m_pad][k]`, `b[plane][n_pad][k]`.
                    let mut state = 0x5eed_c0de_1234_5678u64;
                    let (a_len, b_len) = (34 * m_pad * k, 34 * n_pad * k);
                    let a: Vec<i8> = (0..a_len).map(|_| rand_i8(&mut state)).collect();
                    let b: Vec<i8> = (0..b_len).map(|_| rand_i8(&mut state)).collect();

                    for &planes in &PLANES {
                        // Cooperative matrix: upload, check, time.
                        std::ptr::copy_nonoverlapping(meta_i8.as_ptr().cast::<u8>(), meta_ptr, 16);
                        gpu.write_into(&a_i8, &a[..planes * m_pad * k]);
                        gpu.write_into(&b_i8, &b[..planes * n_pad * k]);
                        let dset = gpu.bind(&pipe_coop, &[&a_i8, &b_i8, &c_i8, &meta_buf]);
                        let groups = (groups_coop.0, groups_coop.1, planes as u32);
                        dispatch_and_readback(
                            vk,
                            cb,
                            &pipe_coop,
                            &dset,
                            groups,
                            &c_i8,
                            &host_c,
                            (planes * m_pad * n_pad * 4) as u64,
                        );
                        check_int8(&a, &b, host_c_ptr.cast::<i32>(), planes, &shape, "coopmat");
                        let s = time_dispatch(vk, cb, &pipe_coop, &dset, groups);
                        report(t, &shape, "crt_i8_coopmat", planes, s, macs * planes as f64);

                        // DP4A: the uint k-major repacking of the same planes.
                        std::ptr::copy_nonoverlapping(
                            meta_dp4a.as_ptr().cast::<u8>(),
                            meta_ptr,
                            16,
                        );
                        let a4 = pack_dp4a(&a[..planes * m_pad * k], planes, m_pad, k);
                        let b4 = pack_dp4a(&b[..planes * n_pad * k], planes, n_pad, k);
                        gpu.write_into(&a_i8, &a4);
                        gpu.write_into(&b_i8, &b4);
                        let dset = gpu.bind(&pipe_dp4a, &[&a_i8, &b_i8, &c_i8, &meta_buf]);
                        let groups = (groups_tiled.0, groups_tiled.1, planes as u32);
                        dispatch_and_readback(
                            vk,
                            cb,
                            &pipe_dp4a,
                            &dset,
                            groups,
                            &c_i8,
                            &host_c,
                            (planes * m_pad * n_pad * 4) as u64,
                        );
                        check_int8(&a, &b, host_c_ptr.cast::<i32>(), planes, &shape, "dp4a");
                        let s = time_dispatch(vk, cb, &pipe_dp4a, &dset, groups);
                        report(t, &shape, "crt_i8_dp4a", planes, s, macs * planes as f64);
                    }
                    drop(a);
                    drop(b);

                    // f32 and f64 baselines, k-major.
                    for (label, pipe, buf_a, buf_b, buf_c, elem) in [
                        ("f32_tiled", Some(&pipe_f32), &a_f32, &b_f32, &c_f32, 4usize),
                        ("f64_tiled", pipe_f64.as_ref(), &a_f64, &b_f64, &c_f64, 8),
                    ] {
                        let Some(pipe) = pipe else {
                            println!("{t:>4} {name:<18} {label}: SKIP (no shaderFloat64)");
                            continue;
                        };
                        std::ptr::copy_nonoverlapping(meta_fp.as_ptr().cast::<u8>(), meta_ptr, 16);
                        for &planes in &FP_PLANES {
                            let mut samples = Vec::with_capacity(planes * (m_pad + n_pad) * k);
                            let mut state = 0xabcd_1234_ef00_5678u64;
                            for _ in 0..planes * (m_pad + n_pad) * k {
                                samples.push(f64::from(rand_i8(&mut state)) / 64.0);
                            }
                            // a' is [planes][m_pad][k], b' is [planes][n_pad][k]; the kernel reads k-major.
                            let mut a_t = Vec::with_capacity(planes * m_pad * k);
                            let mut b_t = Vec::with_capacity(planes * n_pad * k);
                            let mut c_host = vec![0f64; planes * m_pad * n_pad];
                            let mut expect = vec![0f64; planes * m_pad * n_pad];
                            for p in 0..planes {
                                let ap = &samples
                                    [p * (m_pad + n_pad) * k..p * (m_pad + n_pad) * k + m_pad * k];
                                let bp = &samples[p * (m_pad + n_pad) * k + m_pad * k
                                    ..(p + 1) * (m_pad + n_pad) * k];
                                a_t.extend_from_slice(&pack_k_major(ap, m_pad, k));
                                b_t.extend_from_slice(&pack_k_major(bp, n_pad, k));
                                // The oracle: C = A' · B'^T in f64, both row-major.
                                let mut c64 = vec![0f64; m_pad * n_pad];
                                if elem == 8 {
                                    gemm_f64_nt(ap, bp, &mut c64, m_pad, n_pad, k);
                                } else {
                                    let a32: Vec<f32> = ap.iter().map(|&x| x as f32).collect();
                                    let b32: Vec<f32> = bp.iter().map(|&x| x as f32).collect();
                                    let mut c32 = vec![0f32; m_pad * n_pad];
                                    gemm_f32_nt(&a32, &b32, &mut c32, m_pad, n_pad, k);
                                    c64 = c32.iter().map(|&x| f64::from(x)).collect();
                                }
                                expect[p * m_pad * n_pad..(p + 1) * m_pad * n_pad]
                                    .copy_from_slice(&c64);
                            }
                            let a_bytes: Vec<u8> = if elem == 8 {
                                a_t.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
                            } else {
                                a_t.iter()
                                    .flat_map(|x| (*x as f32).to_bits().to_le_bytes())
                                    .collect()
                            };
                            let b_bytes: Vec<u8> = if elem == 8 {
                                b_t.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
                            } else {
                                b_t.iter()
                                    .flat_map(|x| (*x as f32).to_bits().to_le_bytes())
                                    .collect()
                            };
                            gpu.write_into(buf_a, &a_bytes);
                            gpu.write_into(buf_b, &b_bytes);
                            let dset = gpu.bind(pipe, &[buf_a, buf_b, buf_c, &meta_buf]);
                            let groups = (groups_tiled.0, groups_tiled.1, planes as u32);
                            let bytes_c = (planes * m_pad * n_pad * elem) as u64;
                            dispatch_and_readback(
                                vk, cb, pipe, &dset, groups, buf_c, &host_c, bytes_c,
                            );
                            // Read back and compare.
                            for p in 0..planes * m_pad * n_pad {
                                let got = if elem == 8 {
                                    let w = std::slice::from_raw_parts(
                                        host_c_ptr.cast::<u64>().add(p),
                                        1,
                                    )[0];
                                    f64::from_bits(w)
                                } else {
                                    let w = std::slice::from_raw_parts(
                                        host_c_ptr.cast::<u32>().add(p),
                                        1,
                                    )[0];
                                    f64::from(f32::from_bits(w))
                                };
                                c_host[p] = got;
                            }
                            check_fp(&c_host, &expect, elem, &shape, label, planes);
                            let s = time_dispatch(vk, cb, pipe, &dset, groups);
                            report(t, &shape, label, planes, s, macs * planes as f64);
                        }
                    }
                }
            }
        }
    }

    /// Compare the device `C` of `planes` planes (rows `0..64` and the last row block) against
    /// the scalar INT8 oracle over the same operands.
    fn check_int8(a: &[i8], b: &[i8], got: *const i32, planes: usize, shape: &Shape, kernel: &str) {
        let Shape {
            m_pad, n_pad, k, ..
        } = *shape;
        let row_blocks = [0usize, m_pad / 64 - 1];
        for p in [0usize, planes - 1] {
            for &rb in &row_blocks {
                let a_rows = &a[p * m_pad * k + rb * 64 * k..p * m_pad * k + (rb + 1) * 64 * k];
                let b_rows = &b[p * n_pad * k..(p + 1) * n_pad * k];
                let mut want = vec![0i32; 64 * n_pad];
                gemm_i8_nt_scalar(a_rows, b_rows, &mut want, 64, n_pad, k);
                let dev = unsafe {
                    std::slice::from_raw_parts(
                        got.add(p * m_pad * n_pad + rb * 64 * n_pad),
                        64 * n_pad,
                    )
                };
                let bad = dev.iter().zip(&want).filter(|(g, w)| *g != *w).count();
                assert!(
                    bad == 0,
                    "{} {} planes {planes}: {bad} of {} i32 outputs differ",
                    kernel,
                    shape.name,
                    64 * n_pad
                );
            }
        }
    }

    fn check_fp(
        got: &[f64],
        want: &[f64],
        elem: usize,
        shape: &Shape,
        kernel: &str,
        planes: usize,
    ) {
        let mut worst = 0.0f64;
        for (g, w) in got.iter().zip(want) {
            let scale = w.abs().max(1.0);
            worst = worst.max((g - w).abs() / scale);
        }
        let tol = if elem == 8 { 1e-12 } else { 2e-5 };
        assert!(
            worst < tol,
            "{kernel} {} planes {planes}: worst relative error {worst:e} >= {tol:e}",
            shape.name
        );
    }

    fn report(t: usize, shape: &Shape, kernel: &str, planes: usize, s: Stats, macs: f64) {
        println!(
            "{t:>4} {:<18} {:>5} {:>6} {:>5} {:<26} {planes:>6} {:>5} {:>10.1} {:>8.1} {:>8.1} {:>7.2} {:>9.1} {:>9.1}",
            shape.name,
            shape.m_pad,
            shape.n_pad,
            shape.k,
            kernel,
            s.warmup_dispatches,
            s.mean_us,
            s.min_us,
            s.max_us,
            s.std_us,
            s.wall_us,
            macs / (s.mean_us * 1e-6) / 1e9
        );
    }
}
