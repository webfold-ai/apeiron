//! Comparison baselines for `arXiv:2512.08321v3`: Paper CRT-3M Karatsuba over real moduli
//! `{256, 255, 253, ...}`, standard 4M `f32`/`f64`, and 3M Karatsuba `f32`/`f64`.

use super::arith::{ldexp_f64, sym_mod_i32, trunc_scale_f64_mod};
use super::gemm_i8::{gemm_f32_nt, gemm_f64_nt, gemm_i8_nt_batched};
use super::moduli::{CrtPlan, PAPER_3M_MODULI};
use super::ops::{
    compute_accurate_shifts_f64, compute_fast_shifts_f64, CrtComplexError, MAX_K_INT8,
};

use super::moduli::ScalingMode;

/// Double-precision complex GEMM `C = A * B` (`A`: `[m, k]`, `B`: `[k, n]`) using the Karatsuba
/// 3M Ozaki-II formulation from `arXiv:2512.08321v3` Eqs. (9)-(10) over [`PAPER_3M_MODULI`]
/// (`{256, 255, 253, 251, ...}`).
///
/// Computes `3 * N` INT8 GEMMs (`D = A_R B_R`, `E = A_I B_I`, `F = (A_R + A_I)(B_R + B_I)`) and
/// reconstructs `C_R = D - E`, `C_I = F - D - E`. Fast-mode shifts subtract 0.5 bits per factor
/// (`1.0` bit total) so `2 * |F'_{ij}| < P` holds even when `|a_R + a_I| = |a_R| + |a_I|`.
///
/// # Errors
///
/// Returns [`CrtComplexError`] on shape mismatch, invalid modulus count (`1..=20`), `k > MAX_K_INT8`,
/// or non-finite inputs.
///
/// # Complexity
///
/// `O(1.5 * N * m * n * k)` INT8 multiply-adds (`3N` real INT8 GEMMs vs `2N` for CRT-2M).
pub fn zgemm_f64_crt_3m_paper(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
    num_moduli: usize,
    mode: ScalingMode,
) -> Result<(Vec<f64>, Vec<f64>), CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != k * n || b_im.len() != k * n {
        return Err(CrtComplexError::ShapeMismatch);
    }
    if num_moduli == 0 || num_moduli > PAPER_3M_MODULI.len() {
        return Err(CrtComplexError::InvalidModuliCount);
    }
    if k > MAX_K_INT8 {
        return Err(CrtComplexError::InnerDimTooLarge);
    }
    for &x in a_re.iter().chain(a_im).chain(b_re).chain(b_im) {
        if !x.is_finite() {
            return Err(CrtComplexError::NonFiniteInput);
        }
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok((vec![0.0; m * n], vec![0.0; m * n]));
    }
    let mods = &PAPER_3M_MODULI[..num_moduli];
    let plan = CrtPlan::new(mods).ok_or(CrtComplexError::InvalidModuliCount)?;

    // Paper 3M Karatsuba F = (A_R + A_I)(B_R + B_I) can reach 2 * sum(|a_R||b_R| + |a_I||b_I|),
    // requiring 1 extra bit of CRT headroom (`-0.5` on log2_p_half per scaling vector).
    let log2_p_half_3m = plan.log2_p_half - 0.5;
    let (sft_a, sft_b) = match mode {
        ScalingMode::Fast => {
            compute_fast_shifts_f64(a_re, a_im, b_re, b_im, m, n, k, false, log2_p_half_3m)
        }
        ScalingMode::Accurate => compute_accurate_shifts_f64(
            a_re,
            a_im,
            b_re,
            b_im,
            m,
            n,
            k,
            false,
            false,
            log2_p_half_3m,
        ),
    };

    let planes = 3 * num_moduli;
    let mut a_planes = vec![0i8; planes * m * k];
    let mut b_planes = vec![0i8; planes * n * k];
    for (li, &p) in mods.iter().enumerate() {
        let p32 = i32::from(p);
        let ar_off = (3 * li) * m * k;
        let ai_off = (3 * li + 1) * m * k;
        let af_off = (3 * li + 2) * m * k;
        for i in 0..m {
            let s = sft_a[i];
            let row = i * k;
            for h in 0..k {
                let ar = trunc_scale_f64_mod(a_re[row + h], s, p);
                let ai = trunc_scale_f64_mod(a_im[row + h], s, p);
                a_planes[ar_off + row + h] = ar;
                a_planes[ai_off + row + h] = ai;
                a_planes[af_off + row + h] = sym_mod_i32(i32::from(ar) + i32::from(ai), p32);
            }
        }
        let br_off = (3 * li) * n * k;
        let bi_off = (3 * li + 1) * n * k;
        let bf_off = (3 * li + 2) * n * k;
        for h in 0..k {
            let src = h * n;
            for j in 0..n {
                let s = sft_b[j];
                let br = trunc_scale_f64_mod(b_re[src + j], s, p);
                let bi = trunc_scale_f64_mod(b_im[src + j], s, p);
                let dst = j * k + h;
                b_planes[br_off + dst] = br;
                b_planes[bi_off + dst] = bi;
                b_planes[bf_off + dst] = sym_mod_i32(i32::from(br) + i32::from(bi), p32);
            }
        }
    }

    let mut c_planes = vec![0i32; planes * m * n];
    gemm_i8_nt_batched(&a_planes, &b_planes, &mut c_planes, m, n, k, planes);

    let mn = m * n;
    let mut res_re = vec![0i8; num_moduli * mn];
    let mut res_im = vec![0i8; num_moduli * mn];
    for (li, &p) in mods.iter().enumerate() {
        let p32 = i32::from(p);
        let d = &c_planes[(3 * li) * mn..(3 * li + 1) * mn];
        let e = &c_planes[(3 * li + 1) * mn..(3 * li + 2) * mn];
        let f = &c_planes[(3 * li + 2) * mn..(3 * li + 3) * mn];
        let rr = &mut res_re[li * mn..(li + 1) * mn];
        let ri = &mut res_im[li * mn..(li + 1) * mn];
        for idx in 0..mn {
            rr[idx] = sym_mod_i32(d[idx] - e[idx], p32);
            ri[idx] = sym_mod_i32(f[idx] - d[idx] - e[idx], p32);
        }
    }

    let mut c_re = vec![0.0f64; mn];
    let mut c_im = vec![0.0f64; mn];
    let mut tmp_re = vec![0i8; num_moduli];
    let mut tmp_im = vec![0i8; num_moduli];
    for i in 0..m {
        let sa = sft_a[i];
        for j in 0..n {
            let idx = i * n + j;
            for li in 0..num_moduli {
                tmp_re[li] = res_re[li * mn + idx];
                tmp_im[li] = res_im[li * mn + idx];
            }
            let s = -(sa + sft_b[j]);
            c_re[idx] = ldexp_f64(plan.reconstruct_f64(&tmp_re), s);
            c_im[idx] = ldexp_f64(plan.reconstruct_f64(&tmp_im), s);
        }
    }
    Ok((c_re, c_im))
}

/// Transposes row-major `[k, n]` into `[n, k]`.
fn transpose_f64(src: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut dst = vec![0.0f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// Transposes row-major `f32` `[k, n]` into `[n, k]`.
fn transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// Standard 4-real-GEMM `f64` complex multiplication `C = A * B` (`A`: `[m, k]`, `B`: `[k, n]`),
/// using AVX2+FMA [`gemm_f64_nt`].
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] if slice lengths mismatch dimensions.
///
/// # Complexity
///
/// `O(m * n * k)` operations (4 real `f64` GEMMs).
pub fn zgemm_f64_4m(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Vec<f64>, Vec<f64>), CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != k * n || b_im.len() != k * n {
        return Err(CrtComplexError::ShapeMismatch);
    }
    let mn = m * n;
    let br_t = transpose_f64(b_re, k, n);
    let bi_t = transpose_f64(b_im, k, n);
    let mut ar_br = vec![0.0f64; mn];
    let mut ai_bi = vec![0.0f64; mn];
    let mut ar_bi = vec![0.0f64; mn];
    let mut ai_br = vec![0.0f64; mn];
    gemm_f64_nt(a_re, &br_t, &mut ar_br, m, n, k);
    gemm_f64_nt(a_im, &bi_t, &mut ai_bi, m, n, k);
    gemm_f64_nt(a_re, &bi_t, &mut ar_bi, m, n, k);
    gemm_f64_nt(a_im, &br_t, &mut ai_br, m, n, k);
    let mut c_re = vec![0.0f64; mn];
    let mut c_im = vec![0.0f64; mn];
    for idx in 0..mn {
        c_re[idx] = ar_br[idx] - ai_bi[idx];
        c_im[idx] = ar_bi[idx] + ai_br[idx];
    }
    Ok((c_re, c_im))
}

/// Standard 4-real-GEMM `f32` complex multiplication `C = A * B` (`A`: `[m, k]`, `B`: `[k, n]`),
/// using AVX2+FMA [`gemm_f32_nt`].
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] if slice lengths mismatch dimensions.
///
/// # Complexity
///
/// `O(m * n * k)` operations (4 real `f32` GEMMs).
pub fn cgemm_f32_4m(
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>), CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != k * n || b_im.len() != k * n {
        return Err(CrtComplexError::ShapeMismatch);
    }
    let mn = m * n;
    let br_t = transpose_f32(b_re, k, n);
    let bi_t = transpose_f32(b_im, k, n);
    let mut ar_br = vec![0.0f32; mn];
    let mut ai_bi = vec![0.0f32; mn];
    let mut ar_bi = vec![0.0f32; mn];
    let mut ai_br = vec![0.0f32; mn];
    gemm_f32_nt(a_re, &br_t, &mut ar_br, m, n, k);
    gemm_f32_nt(a_im, &bi_t, &mut ai_bi, m, n, k);
    gemm_f32_nt(a_re, &bi_t, &mut ar_bi, m, n, k);
    gemm_f32_nt(a_im, &br_t, &mut ai_br, m, n, k);
    let mut c_re = vec![0.0f32; mn];
    let mut c_im = vec![0.0f32; mn];
    for idx in 0..mn {
        c_re[idx] = ar_br[idx] - ai_bi[idx];
        c_im[idx] = ar_bi[idx] + ai_br[idx];
    }
    Ok((c_re, c_im))
}

/// 3M Karatsuba `f64` complex multiplication `C = A * B` (`A`: `[m, k]`, `B`: `[k, n]`).
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] if slice lengths mismatch dimensions.
///
/// # Complexity
///
/// `O(m * n * k)` operations (3 real `f64` GEMMs + elementwise adds).
pub fn zgemm_f64_3m_karatsuba(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Vec<f64>, Vec<f64>), CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != k * n || b_im.len() != k * n {
        return Err(CrtComplexError::ShapeMismatch);
    }
    let mn = m * n;
    let br_t = transpose_f64(b_re, k, n);
    let bi_t = transpose_f64(b_im, k, n);
    let a_sum: Vec<f64> = a_re.iter().zip(a_im).map(|(&r, &i)| r + i).collect();
    let b_sum: Vec<f64> = br_t.iter().zip(&bi_t).map(|(&r, &i)| r + i).collect();
    let mut d = vec![0.0f64; mn];
    let mut e = vec![0.0f64; mn];
    let mut f = vec![0.0f64; mn];
    gemm_f64_nt(a_re, &br_t, &mut d, m, n, k);
    gemm_f64_nt(a_im, &bi_t, &mut e, m, n, k);
    gemm_f64_nt(&a_sum, &b_sum, &mut f, m, n, k);
    let mut c_re = vec![0.0f64; mn];
    let mut c_im = vec![0.0f64; mn];
    for idx in 0..mn {
        c_re[idx] = d[idx] - e[idx];
        c_im[idx] = f[idx] - d[idx] - e[idx];
    }
    Ok((c_re, c_im))
}

/// 3M Karatsuba `f32` complex multiplication `C = A * B` (`A`: `[m, k]`, `B`: `[k, n]`).
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] if slice lengths mismatch dimensions.
///
/// # Complexity
///
/// `O(m * n * k)` operations (3 real `f32` GEMMs + elementwise adds).
pub fn cgemm_f32_3m_karatsuba(
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>), CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != k * n || b_im.len() != k * n {
        return Err(CrtComplexError::ShapeMismatch);
    }
    let mn = m * n;
    let br_t = transpose_f32(b_re, k, n);
    let bi_t = transpose_f32(b_im, k, n);
    let a_sum: Vec<f32> = a_re.iter().zip(a_im).map(|(&r, &i)| r + i).collect();
    let b_sum: Vec<f32> = br_t.iter().zip(&bi_t).map(|(&r, &i)| r + i).collect();
    let mut d = vec![0.0f32; mn];
    let mut e = vec![0.0f32; mn];
    let mut f = vec![0.0f32; mn];
    gemm_f32_nt(a_re, &br_t, &mut d, m, n, k);
    gemm_f32_nt(a_im, &bi_t, &mut e, m, n, k);
    gemm_f32_nt(&a_sum, &b_sum, &mut f, m, n, k);
    let mut c_re = vec![0.0f32; mn];
    let mut c_im = vec![0.0f32; mn];
    for idx in 0..mn {
        c_re[idx] = d[idx] - e[idx];
        c_im[idx] = f[idx] - d[idx] - e[idx];
    }
    Ok((c_re, c_im))
}

/// Real part of Hermitian inner product `S = Re(A * B^H) = A_R B_R^T + A_I B_I^T` in `f64`
/// (`A`: `[m, k]`, `B`: `[n, k]`).
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] if slice lengths mismatch dimensions.
///
/// # Complexity
///
/// `O(m * n * k)` operations (2 real `f64` GEMMs).
pub fn hermitian_real_f64_2m_real(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f64>, CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != n * k || b_im.len() != n * k {
        return Err(CrtComplexError::ShapeMismatch);
    }
    let mn = m * n;
    let mut r1 = vec![0.0f64; mn];
    let mut r2 = vec![0.0f64; mn];
    gemm_f64_nt(a_re, b_re, &mut r1, m, n, k);
    gemm_f64_nt(a_im, b_im, &mut r2, m, n, k);
    for idx in 0..mn {
        r1[idx] += r2[idx];
    }
    Ok(r1)
}

/// Real part of Hermitian inner product `S = Re(A * B^H) = A_R B_R^T + A_I B_I^T` in `f32`
/// (`A`: `[m, k]`, `B`: `[n, k]`).
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] if slice lengths mismatch dimensions.
///
/// # Complexity
///
/// `O(m * n * k)` operations (2 real `f32` GEMMs).
pub fn hermitian_real_f32_2m_real(
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != n * k || b_im.len() != n * k {
        return Err(CrtComplexError::ShapeMismatch);
    }
    let mn = m * n;
    let mut r1 = vec![0.0f32; mn];
    let mut r2 = vec![0.0f32; mn];
    gemm_f32_nt(a_re, b_re, &mut r1, m, n, k);
    gemm_f32_nt(a_im, b_im, &mut r2, m, n, k);
    for idx in 0..mn {
        r1[idx] += r2[idx];
    }
    Ok(r1)
}

/// High-precision `f64` reference using Kahan-compensated summation along `k` (for accuracy
/// grading when `C = A * B` has heavy dynamic range or cancellation).
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] if slice lengths mismatch dimensions.
///
/// # Complexity
///
/// `O(m * n * k)` compensated `f64` sums; intended as a reference oracle for tests/benchmarks.
pub fn zgemm_f64_compensated_ref(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Vec<f64>, Vec<f64>), CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != k * n || b_im.len() != k * n {
        return Err(CrtComplexError::ShapeMismatch);
    }
    let mut c_re = vec![0.0f64; m * n];
    let mut c_im = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            // TwoSum / compensated dot product in f64.
            let (mut s_re, mut e_re) = (0.0f64, 0.0f64);
            let (mut s_im, mut e_im) = (0.0f64, 0.0f64);
            let two_sum = |s: f64, x: f64| -> (f64, f64) {
                let t = s + x;
                let v = t - s;
                let err = (s - (t - v)) + (x - v);
                (t, err)
            };
            let two_prod = |x: f64, y: f64| -> (f64, f64) {
                let p = x * y;
                let err = x.mul_add(y, -p);
                (p, err)
            };
            for h in 0..k {
                let ar = a_re[i * k + h];
                let ai = a_im[i * k + h];
                let br = b_re[h * n + j];
                let bi = b_im[h * n + j];
                let (p1, p1e) = two_prod(ar, br);
                let (p2, p2e) = two_prod(-ai, bi);
                let (s1, d1) = two_sum(s_re, p1);
                let (s2, d2) = two_sum(s1, p2);
                s_re = s2;
                e_re += d1 + d2 + p1e + p2e;

                let (q1, q1e) = two_prod(ar, bi);
                let (q2, q2e) = two_prod(ai, br);
                let (t1, f1) = two_sum(s_im, q1);
                let (t2, f2) = two_sum(t1, q2);
                s_im = t2;
                e_im += f1 + f2 + q1e + q2e;
            }
            c_re[i * n + j] = s_re + e_re;
            c_im[i * n + j] = s_im + e_im;
        }
    }
    Ok((c_re, c_im))
}
