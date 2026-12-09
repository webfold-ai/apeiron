//! Core Ozaki-II 2M complex GEMM (`Sigma::Elliptic`, `Z[i]`), Fast/Accurate diagonal scaling,
//! Hermitian real-part specialization `Re(A * B^H)`, and RoPE complex inner-product equivalence.

use crate::cell::Cell;

use super::arith::{
    ldexp_f64, project_2m, reconstruct_2m_both, reconstruct_2m_real_only, sym_mod_i64,
    trunc_scale_f64_mod,
};
use super::gemm_i8::gemm_i8_nt_batched;
use super::moduli::{select_moduli_2m, CrtPlan, Modulus2M, ModulusSet, ScalingMode, U192};

/// Maximum inner contraction dimension `k` for error-free INT8 accumulation (`k <= 2^17 - 1`).
///
/// With signed residues in `[-128, 127]`, each term contributes at most `128^2 = 16_384`, so
/// `(2^17 - 1) * 16_384 = 2_147_467_264 < i32::MAX = 2_147_483_647`. The 2M split uses residues in
/// `[-120, 120]`; the bound is set by the widest carrier (the paper 3M `p = 256`).
pub const MAX_K_INT8: usize = (1 << 17) - 1;

/// Errors refused by Ozaki-II CRT complex GEMM and RoPE routines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrtComplexError {
    /// Matrix or vector slice lengths do not match the stated dimensions.
    ShapeMismatch,
    /// Requested modulus count is zero or exceeds the selected moduli table.
    InvalidModuliCount,
    /// Inner dimension `k` exceeds [`MAX_K_INT8`] (`2^17`), where INT8->INT32 accumulation can wrap.
    InnerDimTooLarge,
    /// Input contains a `NaN` or `±Inf` floating-point value.
    NonFiniteInput,
    /// Exact integer matrix product magnitude bound exceeds the CRT uniqueness threshold `P / 2`.
    ModulusRangeExceeded,
    /// RoPE head geometry is invalid (zero or odd `head_dim`/`rope_dims`, `rope_dims > head_dim`,
    /// or non-positive/non-finite `theta`).
    BadRopeGeometry,
}

/// Configuration for Ozaki-II 2M complex matrix multiplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrtConfig {
    /// Number of `p ≡ 1 (mod 4)` moduli to use.
    pub num_moduli: usize,
    /// Fast (Cauchy-Schwarz) vs Accurate (3 auxiliary INT8 GEMMs) exponent selection.
    pub mode: ScalingMode,
    /// Prime-only (`Primes1Mod4`, up to 24) or composite-enhanced (`Coprime1Mod4`, up to 22).
    pub moduli_set: ModulusSet,
}

impl CrtConfig {
    /// Creates a new configuration.
    #[must_use]
    pub const fn new(num_moduli: usize, mode: ScalingMode, moduli_set: ModulusSet) -> Self {
        Self {
            num_moduli,
            mode,
            moduli_set,
        }
    }

    /// Preset for single-precision `f32` emulation (`Fast` -> 8 primes, `Accurate` -> 7 primes).
    #[must_use]
    pub const fn preset_f32(mode: ScalingMode) -> Self {
        Self {
            num_moduli: super::moduli::recommended_moduli_f32(mode, ModulusSet::Primes1Mod4),
            mode,
            moduli_set: ModulusSet::Primes1Mod4,
        }
    }

    /// Preset for double-precision `f64` emulation (`Fast` -> 17 primes, `Accurate` -> 16 primes).
    #[must_use]
    pub const fn preset_f64(mode: ScalingMode) -> Self {
        Self {
            num_moduli: super::moduli::recommended_moduli_f64(mode, ModulusSet::Primes1Mod4),
            mode,
            moduli_set: ModulusSet::Primes1Mod4,
        }
    }
}

/// Complex pairing layout for Rotary Position Embeddings (RoPE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopePairing {
    /// Split-half pairing `(j, j + rope_dims/2)` (ggml `NEOX` / Qwen2 / Qwen3.5 / Qwen3.6 layout).
    #[default]
    NeoX,
    /// Interleaved adjacent pairing `(2j, 2j + 1)` (ggml `NORM` / LLaMA layout).
    Adjacent,
}

/// Exact unbiased IEEE-754 binary exponent `floor(log2(|x|))` for finite nonzero `f64`.
#[inline]
#[must_use]
pub(crate) fn ilogb_f64(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    if exp_bits != 0 {
        exp_bits - 1023
    } else {
        // Subnormal: normalize mantissa bits (top 52 bits).
        let frac = bits & ((1u64 << 52) - 1);
        if frac == 0 {
            0
        } else {
            -1022 - (frac.leading_zeros() as i32 - 11)
        }
    }
}

/// Integer ceiling square root of a `U192` via `f64` estimate + exact `u128` verification.
fn u192_ceil_sqrt(v: U192) -> Option<u128> {
    if v == U192::ZERO {
        return Some(0);
    }
    let approx = v.to_f64().sqrt();
    if !approx.is_finite() {
        return None;
    }
    let mut r = approx as u128;
    // Correct any off-by-one/two from f64 rounding via exact U192 squaring.
    let sq = |x: u128| -> U192 { U192::mul_u128(x, x).unwrap_or(U192([u64::MAX; 3])) };
    while r > 0
        && matches!(
            sq(r - 1).cmp_val(v),
            core::cmp::Ordering::Greater | core::cmp::Ordering::Equal
        )
    {
        r -= 1;
    }
    while matches!(sq(r).cmp_val(v), core::cmp::Ordering::Less) {
        r = r.checked_add(1)?;
    }
    Some(r)
}

/// Validates finite `f64` slices and returns `Err(NonFiniteInput)` if any entry is `NaN` or `±Inf`.
fn validate_finite_f64(xs: &[f64]) -> Result<(), CrtComplexError> {
    for &x in xs {
        if !x.is_finite() {
            return Err(CrtComplexError::NonFiniteInput);
        }
    }
    Ok(())
}

/// Exact Gaussian-integer matrix multiplication over `apeiron`'s elliptic face (`Sigma::Elliptic`,
/// `Z[i] = Z[x]/(x^2 + 1)`) using Ozaki-II 2M CRT over `num_moduli` primes `p ≡ 1 (mod 4)`.
///
/// Computes `C = A * B` where `A` is `[m, k]` row-major and `B` is `[k, n]` row-major.
/// Checks the CRT uniqueness condition `2 * sum_h (|a_R||b_R| + |a_I||b_I|) < P` via exact
/// `U192` Cauchy-Schwarz norms; refuses with [`CrtComplexError::ModulusRangeExceeded`] when the
/// modulus product `P` cannot guarantee unique recovery, and refuses `k > 2^17` with
/// [`CrtComplexError::InnerDimTooLarge`].
///
/// # Errors
///
/// Returns [`CrtComplexError`] on invalid shape, modulus count, `k > MAX_K_INT8`, or uniqueness
/// bound violation.
///
/// # Complexity
///
/// `O(N * m * n * k)` integer multiply-adds across `2N` independent `i8` GEMMs plus `O(N * (mk + nk + mn))`
/// projection and exact `U192` CRT reconstruction.
pub fn cgemm_zi_crt_2m(
    a: &[Cell<i64>],
    b: &[Cell<i64>],
    m: usize,
    n: usize,
    k: usize,
    num_moduli: usize,
    moduli_set: ModulusSet,
) -> Result<Vec<Cell<i128>>, CrtComplexError> {
    if a.len() != m * k || b.len() != k * n {
        return Err(CrtComplexError::ShapeMismatch);
    }
    if k > MAX_K_INT8 {
        return Err(CrtComplexError::InnerDimTooLarge);
    }
    let mods =
        select_moduli_2m(num_moduli, moduli_set).ok_or(CrtComplexError::InvalidModuliCount)?;
    if m == 0 || n == 0 || k == 0 {
        return Ok(vec![Cell { a: 0i128, b: 0i128 }; m * n]);
    }
    let raw_p: Vec<u16> = mods.iter().map(|mm| mm.p).collect();
    let plan = CrtPlan::new(&raw_p).ok_or(CrtComplexError::InvalidModuliCount)?;

    // Exact Cauchy-Schwarz uniqueness check in U192:
    // 2 * sum_h (|a_R||b_R| + |a_I||b_I|) <= 2 * ||a_i||_2 * ||b_j||_2 < P
    let mut row_norms = vec![0u128; m];
    for (i, rn) in row_norms.iter_mut().enumerate() {
        let mut sq = U192::ZERO;
        for h in 0..k {
            let c = a[i * k + h];
            let ar = u128::from(c.a.unsigned_abs());
            let ai = u128::from(c.b.unsigned_abs());
            let sum_sq = ar * ar + ai * ai;
            sq = sq
                .checked_add(U192::from_u128(sum_sq))
                .ok_or(CrtComplexError::ModulusRangeExceeded)?;
        }
        *rn = u192_ceil_sqrt(sq).ok_or(CrtComplexError::ModulusRangeExceeded)?;
    }
    let mut col_norms = vec![0u128; n];
    let mut col_sq = vec![U192::ZERO; n];
    for h in 0..k {
        for j in 0..n {
            let c = b[h * n + j];
            let br = u128::from(c.a.unsigned_abs());
            let bi = u128::from(c.b.unsigned_abs());
            let sum_sq = br * br + bi * bi;
            col_sq[j] = col_sq[j]
                .checked_add(U192::from_u128(sum_sq))
                .ok_or(CrtComplexError::ModulusRangeExceeded)?;
        }
    }
    for j in 0..n {
        col_norms[j] = u192_ceil_sqrt(col_sq[j]).ok_or(CrtComplexError::ModulusRangeExceeded)?;
    }
    let max_rn = row_norms.iter().copied().max().unwrap_or(0);
    let max_cn = col_norms.iter().copied().max().unwrap_or(0);
    let check_bound = |rn: u128, cn: u128| -> bool {
        if rn == 0 || cn == 0 {
            return true;
        }
        let Some(hi_prod) = U192::mul_u128(rn, cn) else {
            return false;
        };
        matches!(
            hi_prod.cmp_val(plan.p_half),
            core::cmp::Ordering::Less | core::cmp::Ordering::Equal
        )
    };
    if !check_bound(max_rn, max_cn) {
        for &rn in &row_norms {
            for &cn in &col_norms {
                if !check_bound(rn, cn) {
                    return Err(CrtComplexError::ModulusRangeExceeded);
                }
            }
        }
    }

    let planes = 2 * mods.len();
    let mut a_planes = vec![0i8; planes * m * k];
    let mut b_planes = vec![0i8; planes * n * k];
    for (li, &mm) in mods.iter().enumerate() {
        let p = i32::from(mm.p);
        let ap_off = (2 * li) * m * k;
        let am_off = (2 * li + 1) * m * k;
        for idx in 0..m * k {
            let c = a[idx];
            let ar = i32::from(sym_mod_i64(c.a, p));
            let ai = i32::from(sym_mod_i64(c.b, p));
            let (plus, minus) = project_2m(ar, ai, mm);
            a_planes[ap_off + idx] = plus;
            a_planes[am_off + idx] = minus;
        }
        let bp_off = (2 * li) * n * k;
        let bm_off = (2 * li + 1) * n * k;
        for h in 0..k {
            for j in 0..n {
                let c = b[h * n + j];
                let br = i32::from(sym_mod_i64(c.a, p));
                let bi = i32::from(sym_mod_i64(c.b, p));
                let (plus, minus) = project_2m(br, bi, mm);
                b_planes[bp_off + j * k + h] = plus;
                b_planes[bm_off + j * k + h] = minus;
            }
        }
    }

    let mut c_planes = vec![0i32; planes * m * n];
    gemm_i8_nt_batched(&a_planes, &b_planes, &mut c_planes, m, n, k, planes);

    let mut res_re = vec![0i8; mods.len() * m * n];
    let mut res_im = vec![0i8; mods.len() * m * n];
    let mn = m * n;
    for (li, &mm) in mods.iter().enumerate() {
        let u_slice = &c_planes[(2 * li) * mn..(2 * li + 1) * mn];
        let v_slice = &c_planes[(2 * li + 1) * mn..(2 * li + 2) * mn];
        let r_re = &mut res_re[li * mn..(li + 1) * mn];
        let r_im = &mut res_im[li * mn..(li + 1) * mn];
        for idx in 0..mn {
            let (re, im) = reconstruct_2m_both(u_slice[idx], v_slice[idx], mm);
            r_re[idx] = re;
            r_im[idx] = im;
        }
    }

    let mut out = Vec::with_capacity(mn);
    let mut tmp_re = vec![0i8; mods.len()];
    let mut tmp_im = vec![0i8; mods.len()];
    for idx in 0..mn {
        for li in 0..mods.len() {
            tmp_re[li] = res_re[li * mn + idx];
            tmp_im[li] = res_im[li * mn + idx];
        }
        let val_re = plan
            .reconstruct_i128(&tmp_re)
            .ok_or(CrtComplexError::ModulusRangeExceeded)?;
        let val_im = plan
            .reconstruct_i128(&tmp_im)
            .ok_or(CrtComplexError::ModulusRangeExceeded)?;
        out.push(Cell {
            a: val_re,
            b: val_im,
        });
    }
    Ok(out)
}

/// Computes Fast-mode (Cauchy-Schwarz) power-of-two diagonal scaling exponents for `A` (`[m, k]`)
/// and `B` (`[k, n]` when `b_transposed` is `false`, or `[n, k]` when `b_transposed` is `true`).
///
/// Guarantees `2 * |C'_{R,I}| < P` when inputs are truncated via `trunc(x * 2^sft)`.
///
/// # Complexity
///
/// `O(m*k + n*k)` floating-point operations and `O(m + n)` space.
#[must_use]
pub(crate) fn compute_fast_shifts_f64(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
    b_transposed: bool,
    log2_p_half: f64,
) -> (Vec<i32>, Vec<i32>) {
    let mut sft_a = vec![0i32; m];
    for i in 0..m {
        let mut amax = 0.0f64;
        let row_off = i * k;
        for h in 0..k {
            amax = amax
                .max(a_re[row_off + h].abs())
                .max(a_im[row_off + h].abs());
        }
        if amax == 0.0 {
            continue;
        }
        let e = ilogb_f64(amax);
        let mut sum_sq = 0.0f64;
        for h in 0..k {
            let xr = ldexp_f64(a_re[row_off + h], -e);
            let xi = ldexp_f64(a_im[row_off + h], -e);
            sum_sq += xr * xr + xi * xi;
        }
        if sum_sq == 0.0 {
            continue;
        }
        let sft_norm = (log2_p_half - 0.5 * sum_sq.log2() - 1.0 - 1e-11).floor() as i32;
        sft_a[i] = sft_norm - e;
    }

    let mut sft_b = vec![0i32; n];
    if b_transposed {
        for j in 0..n {
            let mut amax = 0.0f64;
            let row_off = j * k;
            for h in 0..k {
                amax = amax
                    .max(b_re[row_off + h].abs())
                    .max(b_im[row_off + h].abs());
            }
            if amax == 0.0 {
                continue;
            }
            let e = ilogb_f64(amax);
            let mut sum_sq = 0.0f64;
            for h in 0..k {
                let xr = ldexp_f64(b_re[row_off + h], -e);
                let xi = ldexp_f64(b_im[row_off + h], -e);
                sum_sq += xr * xr + xi * xi;
            }
            if sum_sq == 0.0 {
                continue;
            }
            let sft_norm = (log2_p_half - 0.5 * sum_sq.log2() - 1.0 - 1e-11).floor() as i32;
            sft_b[j] = sft_norm - e;
        }
    } else {
        let mut bmax = vec![0.0f64; n];
        for h in 0..k {
            let row_off = h * n;
            for j in 0..n {
                bmax[j] = bmax[j]
                    .max(b_re[row_off + j].abs())
                    .max(b_im[row_off + j].abs());
            }
        }
        let mut b_exp = vec![0i32; n];
        let mut b_sq = vec![0.0f64; n];
        for j in 0..n {
            if bmax[j] != 0.0 {
                b_exp[j] = ilogb_f64(bmax[j]);
            }
        }
        for h in 0..k {
            let row_off = h * n;
            for j in 0..n {
                if bmax[j] == 0.0 {
                    continue;
                }
                let e = b_exp[j];
                let xr = ldexp_f64(b_re[row_off + j], -e);
                let xi = ldexp_f64(b_im[row_off + j], -e);
                b_sq[j] += xr * xr + xi * xi;
            }
        }
        for j in 0..n {
            if bmax[j] != 0.0 && b_sq[j] > 0.0 {
                let sft_norm = (log2_p_half - 0.5 * b_sq[j].log2() - 1.0 - 1e-11).floor() as i32;
                sft_b[j] = sft_norm - b_exp[j];
            }
        }
    }
    (sft_a, sft_b)
}

/// Computes Accurate-mode scaling exponents using 6-bit ceiling-scaled magnitude matrices and
/// 3 (or 2 when `real_only`) auxiliary INT8 GEMMs (`arXiv:2512.08321v3` Eqs. 13-14).
///
/// # Complexity
///
/// `O(m*n*k)` auxiliary INT8 operations (2 or 3 GEMMs) plus `O(m*k + n*k + m*n)` passes.
pub(crate) fn compute_accurate_shifts_f64(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
    b_transposed: bool,
    real_only: bool,
    log2_p_half: f64,
) -> (Vec<i32>, Vec<i32>) {
    let ufp = 5i32.min(((31i32 - (k as u32).leading_zeros() as i32 - 2) / 2 - 1).max(0));

    let mut sft_a0 = vec![0i32; m];
    let mut bar_a_r = vec![0i8; m * k];
    let mut bar_a_i = vec![0i8; m * k];
    let mut bar_a_diff = if real_only {
        Vec::new()
    } else {
        vec![0i8; m * k]
    };
    for i in 0..m {
        let mut amax = 0.0f64;
        let off = i * k;
        for h in 0..k {
            amax = amax.max(a_re[off + h].abs()).max(a_im[off + h].abs());
        }
        if amax == 0.0 {
            continue;
        }
        let s0 = ufp - ilogb_f64(amax);
        sft_a0[i] = s0;
        for h in 0..k {
            let ar = ldexp_f64(a_re[off + h].abs(), s0).ceil().min(64.0) as i8;
            let ai = ldexp_f64(a_im[off + h].abs(), s0).ceil().min(64.0) as i8;
            bar_a_r[off + h] = ar;
            bar_a_i[off + h] = ai;
            if !real_only {
                bar_a_diff[off + h] = ar - ai;
            }
        }
    }

    let mut sft_b0 = vec![0i32; n];
    let mut bar_b_r = vec![0i8; n * k];
    let mut bar_b_i = vec![0i8; n * k];
    let mut bar_b_diff = if real_only {
        Vec::new()
    } else {
        vec![0i8; n * k]
    };
    if b_transposed {
        for j in 0..n {
            let mut bmax = 0.0f64;
            let off = j * k;
            for h in 0..k {
                bmax = bmax.max(b_re[off + h].abs()).max(b_im[off + h].abs());
            }
            if bmax == 0.0 {
                continue;
            }
            let s0 = ufp - ilogb_f64(bmax);
            sft_b0[j] = s0;
            for h in 0..k {
                let br = ldexp_f64(b_re[off + h].abs(), s0).ceil().min(64.0) as i8;
                let bi = ldexp_f64(b_im[off + h].abs(), s0).ceil().min(64.0) as i8;
                bar_b_r[off + h] = br;
                bar_b_i[off + h] = bi;
                if !real_only {
                    bar_b_diff[off + h] = br - bi;
                }
            }
        }
    } else {
        let mut bmax = vec![0.0f64; n];
        for h in 0..k {
            let off = h * n;
            for j in 0..n {
                bmax[j] = bmax[j].max(b_re[off + j].abs()).max(b_im[off + j].abs());
            }
        }
        for j in 0..n {
            if bmax[j] != 0.0 {
                sft_b0[j] = ufp - ilogb_f64(bmax[j]);
            }
        }
        for h in 0..k {
            let off = h * n;
            for j in 0..n {
                if bmax[j] == 0.0 {
                    continue;
                }
                let s0 = sft_b0[j];
                let br = ldexp_f64(b_re[off + j].abs(), s0).ceil().min(64.0) as i8;
                let bi = ldexp_f64(b_im[off + j].abs(), s0).ceil().min(64.0) as i8;
                bar_b_r[j * k + h] = br;
                bar_b_i[j * k + h] = bi;
                if !real_only {
                    bar_b_diff[j * k + h] = br - bi;
                }
            }
        }
    }

    let mn = m * n;
    let mut row_max = vec![0i64; m];
    let mut col_max = vec![0i64; n];

    if real_only {
        let mut a_all = Vec::with_capacity(2 * m * k);
        a_all.extend_from_slice(&bar_a_r);
        a_all.extend_from_slice(&bar_a_i);
        let mut b_all = Vec::with_capacity(2 * n * k);
        b_all.extend_from_slice(&bar_b_r);
        b_all.extend_from_slice(&bar_b_i);
        let mut c_all = vec![0i32; 2 * mn];
        gemm_i8_nt_batched(&a_all, &b_all, &mut c_all, m, n, k, 2);
        for i in 0..m {
            for j in 0..n {
                let cr = i64::from(c_all[i * n + j]) + i64::from(c_all[mn + i * n + j]);
                row_max[i] = row_max[i].max(cr);
                col_max[j] = col_max[j].max(cr);
            }
        }
    } else {
        let mut a_all = Vec::with_capacity(3 * m * k);
        a_all.extend_from_slice(&bar_a_i);
        a_all.extend_from_slice(&bar_a_r);
        a_all.extend_from_slice(&bar_a_diff);
        let mut b_all = Vec::with_capacity(3 * n * k);
        b_all.extend_from_slice(&bar_b_r);
        b_all.extend_from_slice(&bar_b_i);
        b_all.extend_from_slice(&bar_b_diff);
        let mut c_all = vec![0i32; 3 * mn];
        gemm_i8_nt_batched(&a_all, &b_all, &mut c_all, m, n, k, 3);
        let (c_ir, rest) = c_all.split_at(mn);
        let (c_ri, c_df) = rest.split_at(mn);
        for i in 0..m {
            for j in 0..n {
                let idx = i * n + j;
                let ci = i64::from(c_ir[idx]) + i64::from(c_ri[idx]);
                let cr = ci + i64::from(c_df[idx]);
                let mx = cr.max(ci);
                row_max[i] = row_max[i].max(mx);
                col_max[j] = col_max[j].max(mx);
            }
        }
    }

    let mut sft_a = vec![0i32; m];
    for i in 0..m {
        if row_max[i] > 0 {
            let delta = (log2_p_half - 0.5 * (row_max[i] as f64).log2() - 1e-11).floor() as i32;
            sft_a[i] = sft_a0[i] + delta;
        }
    }
    let mut sft_b = vec![0i32; n];
    for j in 0..n {
        if col_max[j] > 0 {
            let delta = (log2_p_half - 0.5 * (col_max[j] as f64).log2() - 1e-11).floor() as i32;
            sft_b[j] = sft_b0[j] + delta;
        }
    }
    (sft_a, sft_b)
}

/// Projects `A` (`[m, k]`) and `B` (`[k, n]` if `!b_transposed`, else `[n, k]`) into `2 * N`
/// signed `i8` residue planes `(A+, A-, B+, B-)` (or `(B-, B+)` on `B` when `conj_b`).
///
/// # Complexity
///
/// `O(N * (m*k + n*k))` operations.
pub(crate) fn project_planes_f64(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    sft_a: &[i32],
    sft_b: &[i32],
    m: usize,
    n: usize,
    k: usize,
    b_transposed: bool,
    conj_b: bool,
    mods: &[Modulus2M],
) -> (Vec<i8>, Vec<i8>) {
    let planes = 2 * mods.len();
    let mut a_planes = vec![0i8; planes * m * k];
    let mut b_planes = vec![0i8; planes * n * k];
    for (li, &mm) in mods.iter().enumerate() {
        let ap = (2 * li) * m * k;
        let am = (2 * li + 1) * m * k;
        for i in 0..m {
            let s = sft_a[i];
            let row = i * k;
            for h in 0..k {
                let ar = i32::from(trunc_scale_f64_mod(a_re[row + h], s, mm.p));
                let ai = i32::from(trunc_scale_f64_mod(a_im[row + h], s, mm.p));
                let (plus, minus) = project_2m(ar, ai, mm);
                a_planes[ap + row + h] = plus;
                a_planes[am + row + h] = minus;
            }
        }
        // When computing A * B^H (conj_b = true), b^* = b_re - i*b_im swaps (plus, minus) to (minus, plus).
        let bp = (2 * li) * n * k;
        let bm = (2 * li + 1) * n * k;
        if b_transposed {
            for j in 0..n {
                let s = sft_b[j];
                let row = j * k;
                for h in 0..k {
                    let br = i32::from(trunc_scale_f64_mod(b_re[row + h], s, mm.p));
                    let bi = i32::from(trunc_scale_f64_mod(b_im[row + h], s, mm.p));
                    let (plus, minus) = project_2m(br, bi, mm);
                    if conj_b {
                        b_planes[bp + row + h] = minus;
                        b_planes[bm + row + h] = plus;
                    } else {
                        b_planes[bp + row + h] = plus;
                        b_planes[bm + row + h] = minus;
                    }
                }
            }
        } else {
            for h in 0..k {
                let src_row = h * n;
                for j in 0..n {
                    let s = sft_b[j];
                    let br = i32::from(trunc_scale_f64_mod(b_re[src_row + j], s, mm.p));
                    let bi = i32::from(trunc_scale_f64_mod(b_im[src_row + j], s, mm.p));
                    let (plus, minus) = project_2m(br, bi, mm);
                    let dst = j * k + h;
                    if conj_b {
                        b_planes[bp + dst] = minus;
                        b_planes[bm + dst] = plus;
                    } else {
                        b_planes[bp + dst] = plus;
                        b_planes[bm + dst] = minus;
                    }
                }
            }
        }
    }
    (a_planes, b_planes)
}

/// Reconstructs `(c_re, c_im)` in `f64` from the `2 * N` INT32 product planes `c_planes`.
///
/// # Complexity
///
/// `O(N * m * n)` modular inverse splits and exact grouped CRT reconstructions.
pub(crate) fn reconstruct_planes_f64(
    c_planes: &[i32],
    sft_a: &[i32],
    sft_b: &[i32],
    m: usize,
    n: usize,
    mods: &[Modulus2M],
    plan: &CrtPlan,
) -> (Vec<f64>, Vec<f64>) {
    let mn = m * n;
    let num = mods.len();
    let mut res_re = vec![0i8; num * mn];
    let mut res_im = vec![0i8; num * mn];
    for (li, &mm) in mods.iter().enumerate() {
        let u_slice = &c_planes[(2 * li) * mn..(2 * li + 1) * mn];
        let v_slice = &c_planes[(2 * li + 1) * mn..(2 * li + 2) * mn];
        let r_re = &mut res_re[li * mn..(li + 1) * mn];
        let r_im = &mut res_im[li * mn..(li + 1) * mn];
        for idx in 0..mn {
            let (re, im) = reconstruct_2m_both(u_slice[idx], v_slice[idx], mm);
            r_re[idx] = re;
            r_im[idx] = im;
        }
    }
    let mut c_re = vec![0.0f64; mn];
    let mut c_im = vec![0.0f64; mn];
    let mut tmp_re = vec![0i8; num];
    let mut tmp_im = vec![0i8; num];
    for i in 0..m {
        let sa = sft_a[i];
        for j in 0..n {
            let idx = i * n + j;
            for li in 0..num {
                tmp_re[li] = res_re[li * mn + idx];
                tmp_im[li] = res_im[li * mn + idx];
            }
            let s = -(sa + sft_b[j]);
            c_re[idx] = ldexp_f64(plan.reconstruct_f64(&tmp_re), s);
            c_im[idx] = ldexp_f64(plan.reconstruct_f64(&tmp_im), s);
        }
    }
    (c_re, c_im)
}

/// Reconstructs ONLY the real part `Re(C)` in `f64` from the `2 * N` INT32 product planes,
/// skipping imaginary recombination and imaginary CRT reconstruction completely.
///
/// # Complexity
///
/// `O(N * m * n)` half-sums and exact grouped CRT reconstructions (half the work of full complex).
pub(crate) fn reconstruct_planes_real_only_f64(
    c_planes: &[i32],
    sft_a: &[i32],
    sft_b: &[i32],
    m: usize,
    n: usize,
    mods: &[Modulus2M],
    plan: &CrtPlan,
) -> Vec<f64> {
    let mn = m * n;
    let num = mods.len();
    let mut res_re = vec![0i8; num * mn];
    for (li, &mm) in mods.iter().enumerate() {
        let u_slice = &c_planes[(2 * li) * mn..(2 * li + 1) * mn];
        let v_slice = &c_planes[(2 * li + 1) * mn..(2 * li + 2) * mn];
        let r_re = &mut res_re[li * mn..(li + 1) * mn];
        for idx in 0..mn {
            r_re[idx] = reconstruct_2m_real_only(u_slice[idx], v_slice[idx], mm);
        }
    }
    let mut out = vec![0.0f64; mn];
    let mut tmp_re = vec![0i8; num];
    for i in 0..m {
        let sa = sft_a[i];
        for j in 0..n {
            let idx = i * n + j;
            for li in 0..num {
                tmp_re[li] = res_re[li * mn + idx];
            }
            let s = -(sa + sft_b[j]);
            out[idx] = ldexp_f64(plan.reconstruct_f64(&tmp_re), s);
        }
    }
    out
}

/// Validates geometry, moduli, finiteness, and constructs `(mods, plan)` for floating-point calls.
pub(crate) fn prepare_crt_f64(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
    cfg: CrtConfig,
) -> Result<(&'static [Modulus2M], CrtPlan), CrtComplexError> {
    if a_re.len() != m * k || a_im.len() != m * k || b_re.len() != k * n || b_im.len() != k * n {
        return Err(CrtComplexError::ShapeMismatch);
    }
    if k > MAX_K_INT8 {
        return Err(CrtComplexError::InnerDimTooLarge);
    }
    let mods = select_moduli_2m(cfg.num_moduli, cfg.moduli_set)
        .ok_or(CrtComplexError::InvalidModuliCount)?;
    validate_finite_f64(a_re)?;
    validate_finite_f64(a_im)?;
    validate_finite_f64(b_re)?;
    validate_finite_f64(b_im)?;
    let raw: Vec<u16> = mods.iter().map(|mm| mm.p).collect();
    let plan = CrtPlan::new(&raw).ok_or(CrtComplexError::InvalidModuliCount)?;
    Ok((mods, plan))
}

/// Double-precision complex matrix multiplication `C = A * B` (`A`: `[m, k]`, `B`: `[k, n]`,
/// `C`: `[m, n]`) emulated via Ozaki-II 2M CRT over `p ≡ 1 (mod 4)`.
///
/// # Errors
///
/// Returns [`CrtComplexError`] on shape mismatch, invalid modulus count, `k > MAX_K_INT8`, or
/// non-finite inputs.
///
/// # Complexity
///
/// `O(N * m * n * k)` INT8 multiply-adds plus `O(N * (mk + nk + mn))` projection/CRT work
/// (plus `3 * m * n * k` auxiliary INT8 ops in [`ScalingMode::Accurate`]).
pub fn zgemm_f64_crt_2m(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
    cfg: CrtConfig,
) -> Result<(Vec<f64>, Vec<f64>), CrtComplexError> {
    let (mods, plan) = prepare_crt_f64(a_re, a_im, b_re, b_im, m, n, k, cfg)?;
    if m == 0 || n == 0 || k == 0 {
        return Ok((vec![0.0; m * n], vec![0.0; m * n]));
    }
    let (sft_a, sft_b) = match cfg.mode {
        ScalingMode::Fast => {
            compute_fast_shifts_f64(a_re, a_im, b_re, b_im, m, n, k, false, plan.log2_p_half)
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
            plan.log2_p_half,
        ),
    };
    let (a_planes, b_planes) = project_planes_f64(
        a_re, a_im, b_re, b_im, &sft_a, &sft_b, m, n, k, false, false, mods,
    );
    let planes = 2 * mods.len();
    let mut c_planes = vec![0i32; planes * m * n];
    gemm_i8_nt_batched(&a_planes, &b_planes, &mut c_planes, m, n, k, planes);
    Ok(reconstruct_planes_f64(
        &c_planes, &sft_a, &sft_b, m, n, mods, &plan,
    ))
}

/// Single-precision complex matrix multiplication `C = A * B` (`A`: `[m, k]`, `B`: `[k, n]`)
/// emulated via Ozaki-II 2M CRT over `p ≡ 1 (mod 4)`.
///
/// # Errors
///
/// Returns [`CrtComplexError`] on shape mismatch, invalid modulus count, `k > MAX_K_INT8`, or
/// non-finite inputs.
///
/// # Complexity
///
/// `O(N * m * n * k)` INT8 multiply-adds plus `O(N * (mk + nk + mn))` projection/CRT work.
pub fn cgemm_f32_crt_2m(
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    m: usize,
    n: usize,
    k: usize,
    cfg: CrtConfig,
) -> Result<(Vec<f32>, Vec<f32>), CrtComplexError> {
    let ar: Vec<f64> = a_re.iter().map(|&x| f64::from(x)).collect();
    let ai: Vec<f64> = a_im.iter().map(|&x| f64::from(x)).collect();
    let br: Vec<f64> = b_re.iter().map(|&x| f64::from(x)).collect();
    let bi: Vec<f64> = b_im.iter().map(|&x| f64::from(x)).collect();
    let (cr, ci) = zgemm_f64_crt_2m(&ar, &ai, &br, &bi, m, n, k, cfg)?;
    Ok((
        cr.into_iter().map(|x| x as f32).collect(),
        ci.into_iter().map(|x| x as f32).collect(),
    ))
}

/// Double-precision complex conjugate-transpose product `C = A * B^H` where `A` is `[m, k]` and
/// `B` is `[n, k]` row-major.
///
/// # Errors
///
/// Returns [`CrtComplexError`] on shape mismatch, invalid modulus count, `k > MAX_K_INT8`, or
/// non-finite inputs.
///
/// # Complexity
///
/// `O(N * m * n * k)` INT8 multiply-adds plus `O(N * (mk + nk + mn))` projection/CRT work.
pub fn zgemm_f64_crt_2m_hermitian(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
    cfg: CrtConfig,
) -> Result<(Vec<f64>, Vec<f64>), CrtComplexError> {
    let (mods, plan) = prepare_crt_f64(a_re, a_im, b_re, b_im, m, n, k, cfg)?;
    if m == 0 || n == 0 || k == 0 {
        return Ok((vec![0.0; m * n], vec![0.0; m * n]));
    }
    let (sft_a, sft_b) = match cfg.mode {
        ScalingMode::Fast => {
            compute_fast_shifts_f64(a_re, a_im, b_re, b_im, m, n, k, true, plan.log2_p_half)
        }
        ScalingMode::Accurate => compute_accurate_shifts_f64(
            a_re,
            a_im,
            b_re,
            b_im,
            m,
            n,
            k,
            true,
            false,
            plan.log2_p_half,
        ),
    };
    let (a_planes, b_planes) = project_planes_f64(
        a_re, a_im, b_re, b_im, &sft_a, &sft_b, m, n, k, true, true, mods,
    );
    let planes = 2 * mods.len();
    let mut c_planes = vec![0i32; planes * m * n];
    gemm_i8_nt_batched(&a_planes, &b_planes, &mut c_planes, m, n, k, planes);
    Ok(reconstruct_planes_f64(
        &c_planes, &sft_a, &sft_b, m, n, mods, &plan,
    ))
}

/// Real part only of the Hermitian inner-product matrix `S = Re(A * B^H)` where `A` is `[m, k]`
/// and `B` is `[n, k]` row-major.
///
/// Specialized for RoPE attention scores (`Re(Q_C * K_C^H)`): skips the imaginary recombination
/// multiply/modulo and skips the entire imaginary CRT reconstruction (halving CRT work and using
/// 2 auxiliary GEMMs instead of 3 in [`ScalingMode::Accurate`]).
///
/// # Errors
///
/// Returns [`CrtComplexError`] on shape mismatch, invalid modulus count, `k > MAX_K_INT8`, or
/// non-finite inputs.
///
/// # Complexity
///
/// `O(N * m * n * k)` INT8 multiply-adds plus `O(N * (mk + nk) + 0.5 * N * mn)` real-only CRT.
pub fn hermitian_real_f64_crt_2m(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    m: usize,
    n: usize,
    k: usize,
    cfg: CrtConfig,
) -> Result<Vec<f64>, CrtComplexError> {
    let (mods, plan) = prepare_crt_f64(a_re, a_im, b_re, b_im, m, n, k, cfg)?;
    if m == 0 || n == 0 || k == 0 {
        return Ok(vec![0.0; m * n]);
    }
    let (sft_a, sft_b) = match cfg.mode {
        ScalingMode::Fast => {
            compute_fast_shifts_f64(a_re, a_im, b_re, b_im, m, n, k, true, plan.log2_p_half)
        }
        ScalingMode::Accurate => compute_accurate_shifts_f64(
            a_re,
            a_im,
            b_re,
            b_im,
            m,
            n,
            k,
            true,
            true,
            plan.log2_p_half,
        ),
    };
    let (a_planes, b_planes) = project_planes_f64(
        a_re, a_im, b_re, b_im, &sft_a, &sft_b, m, n, k, true, true, mods,
    );
    let planes = 2 * mods.len();
    let mut c_planes = vec![0i32; planes * m * n];
    gemm_i8_nt_batched(&a_planes, &b_planes, &mut c_planes, m, n, k, planes);
    Ok(reconstruct_planes_real_only_f64(
        &c_planes, &sft_a, &sft_b, m, n, mods, &plan,
    ))
}

/// Single-precision real-only Hermitian inner product `S = Re(A * B^H)` (`A`: `[m, k]`,
/// `B`: `[n, k]`).
///
/// # Errors
///
/// Returns [`CrtComplexError`] on shape mismatch, invalid modulus count, `k > MAX_K_INT8`, or
/// non-finite inputs.
///
/// # Complexity
///
/// Same as [`hermitian_real_f64_crt_2m`].
pub fn hermitian_real_f32_crt_2m(
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    m: usize,
    n: usize,
    k: usize,
    cfg: CrtConfig,
) -> Result<Vec<f32>, CrtComplexError> {
    let ar: Vec<f64> = a_re.iter().map(|&x| f64::from(x)).collect();
    let ai: Vec<f64> = a_im.iter().map(|&x| f64::from(x)).collect();
    let br: Vec<f64> = b_re.iter().map(|&x| f64::from(x)).collect();
    let bi: Vec<f64> = b_im.iter().map(|&x| f64::from(x)).collect();
    let out = hermitian_real_f64_crt_2m(&ar, &ai, &br, &bi, m, n, k, cfg)?;
    Ok(out.into_iter().map(|x| x as f32).collect())
}

/// Applies double-precision RoPE in place to a single-head sequence `[seq_len, head_dim]`
/// starting at `pos_offset`.
///
/// Supports partial rotary embeddings (`rope_dims <= head_dim`, e.g. Qwen3.6's `rope_dims = 64`
/// inside `head_dim = 256`) and both [`RopePairing::NeoX`] and [`RopePairing::Adjacent`].
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] if `x.len() != seq_len * head_dim`, or
/// [`CrtComplexError::BadRopeGeometry`] for invalid `head_dim`, `rope_dims`, or `theta`.
///
/// # Complexity
///
/// `O(seq_len * rope_dims)` trig/multiply operations; `O(rope_dims)` stack/vec inverse-frequency table.
pub fn rope_rotate_f64(
    x: &mut [f64],
    seq_len: usize,
    head_dim: usize,
    rope_dims: usize,
    theta: f64,
    pos_offset: usize,
    pairing: RopePairing,
) -> Result<(), CrtComplexError> {
    if head_dim == 0
        || !head_dim.is_multiple_of(2)
        || rope_dims > head_dim
        || !rope_dims.is_multiple_of(2)
    {
        return Err(CrtComplexError::BadRopeGeometry);
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(CrtComplexError::BadRopeGeometry);
    }
    if x.len() != seq_len * head_dim {
        return Err(CrtComplexError::ShapeMismatch);
    }
    validate_finite_f64(x)?;
    if rope_dims == 0 || seq_len == 0 {
        return Ok(());
    }
    let half = rope_dims / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| theta.powf(-2.0 * (j as f64) / (rope_dims as f64)))
        .collect();
    for t in 0..seq_len {
        let pos = (pos_offset + t) as f64;
        let row = &mut x[t * head_dim..(t + 1) * head_dim];
        for (j, &freq) in inv_freq.iter().enumerate() {
            let (i0, i1) = match pairing {
                RopePairing::NeoX => (j, j + half),
                RopePairing::Adjacent => (2 * j, 2 * j + 1),
            };
            let (s, c) = (pos * freq).sin_cos();
            let (x0, x1) = (row[i0], row[i1]);
            row[i0] = x0 * c - x1 * s;
            row[i1] = x1 * c + x0 * s;
        }
    }
    Ok(())
}

/// Packs real head-dimension rows `[rows, head_dim]` into split complex pairs `(re, im)` of shape
/// `[rows, head_dim / 2]` according to `pairing` on `0..rope_dims` and contiguous pairs on
/// `rope_dims..head_dim`.
///
/// Since `Re((a + b*i) * conj(c + d*i)) = a*c + b*d`, both rotated pairs and unrotated tail
/// pairs fold identically into `Re(Q_C * K_C^H)`.
///
/// # Errors
///
/// Returns [`CrtComplexError::ShapeMismatch`] or [`CrtComplexError::BadRopeGeometry`] on bad shapes.
///
/// # Complexity
///
/// `O(rows * head_dim)` copies.
pub fn pack_rope_complex_f64(
    x: &[f64],
    rows: usize,
    head_dim: usize,
    rope_dims: usize,
    pairing: RopePairing,
) -> Result<(Vec<f64>, Vec<f64>), CrtComplexError> {
    if head_dim == 0
        || !head_dim.is_multiple_of(2)
        || rope_dims > head_dim
        || !rope_dims.is_multiple_of(2)
    {
        return Err(CrtComplexError::BadRopeGeometry);
    }
    if x.len() != rows * head_dim {
        return Err(CrtComplexError::ShapeMismatch);
    }
    let kc = head_dim / 2;
    let rope_pairs = rope_dims / 2;
    let mut re = vec![0.0f64; rows * kc];
    let mut im = vec![0.0f64; rows * kc];
    for r in 0..rows {
        let src = &x[r * head_dim..(r + 1) * head_dim];
        let dst_off = r * kc;
        for j in 0..rope_pairs {
            let (i0, i1) = match pairing {
                RopePairing::NeoX => (j, j + rope_pairs),
                RopePairing::Adjacent => (2 * j, 2 * j + 1),
            };
            re[dst_off + j] = src[i0];
            im[dst_off + j] = src[i1];
        }
        // Unrotated tail dimensions `[rope_dims..head_dim]` pair consecutively as `(2j, 2j+1)`.
        for j in rope_pairs..kc {
            let base = rope_dims + 2 * (j - rope_pairs);
            re[dst_off + j] = src[base];
            im[dst_off + j] = src[base + 1];
        }
    }
    Ok((re, im))
}

/// Computes attention score matrix `scores[i, j] = (Q_rot[i] · K_rot[j]) * scale` via
/// [`hermitian_real_f64_crt_2m`] (`Re(Q_C * K_C^H)`), where `q_rot` (`[m, head_dim]`) and `k_rot`
/// (`[n, head_dim]`) are already RoPE-rotated (or unrotated when testing full rotary invariants).
///
/// # Errors
///
/// Returns [`CrtComplexError`] on invalid RoPE geometry, non-finite inputs, or CRT limits.
///
/// # Complexity
///
/// `O(N * m * n * (head_dim / 2))` INT8 multiply-adds plus `O(N * (m + n) * head_dim / 2 + 0.5 * N * mn)`
/// real-only CRT reconstruction.
pub fn rope_attention_scores_crt_2m_f64(
    q_rot: &[f64],
    k_rot: &[f64],
    m: usize,
    n: usize,
    head_dim: usize,
    rope_dims: usize,
    pairing: RopePairing,
    scale: f64,
    cfg: CrtConfig,
) -> Result<Vec<f64>, CrtComplexError> {
    if !scale.is_finite() {
        return Err(CrtComplexError::NonFiniteInput);
    }
    let (qr, qi) = pack_rope_complex_f64(q_rot, m, head_dim, rope_dims, pairing)?;
    let (kr, ki) = pack_rope_complex_f64(k_rot, n, head_dim, rope_dims, pairing)?;
    let mut scores = hermitian_real_f64_crt_2m(&qr, &qi, &kr, &ki, m, n, head_dim / 2, cfg)?;
    for s in &mut scores {
        *s *= scale;
    }
    Ok(scores)
}
