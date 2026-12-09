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
