//! Multi-threaded cache-blocked AVX2 (`i16` `vpmaddwd`) INT8 GEMM and matching AVX2+FMA
//! `f32`/`f64` baselines.
//!
//! Computes `C = A * B^T` where `A` is `[m, k]` row-major and `B` is `[n, k]` row-major (so each
//! column `j` of `B^T` is contiguous row `j` of `B`). Accumulates exact `i32` products using
//! `vpmaddwd` over `i16`-widened pairs so every `i8` in `[-128, 127]` is exact without `i16`
//! saturation.

#[cfg(target_arch = "x86_64")]
#[allow(
    clippy::wildcard_imports,
    reason = "x86_64 AVX2/FMA intrinsics imported together for microkernels"
)]
use std::arch::x86_64::*;

/// Exact scalar `i32` inner-product GEMM `C = A * B^T` (`A`: `[m, k]`, `B`: `[n, k]`, `C`: `[m, n]`).
///
/// # Panics
///
/// Panics if slice lengths do not match `m * k`, `n * k`, and `m * n`.
///
/// # Complexity
///
/// `O(m * n * k)` integer multiply-adds, `O(1)` extra space.
pub fn gemm_i8_nt_scalar(a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    assert_eq!(c.len(), m * n);
    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        let cr = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let br = &b[j * k..(j + 1) * k];
            let mut acc = 0i32;
            for h in 0..k {
                acc = acc.wrapping_add(i32::from(ar[h]) * i32::from(br[h]));
            }
            cr[j] = acc;
        }
    }
}

/// Fast `C = A * B^T` over `i8` operands into `i32`, dispatching to AVX2 when available and
/// beneficial.
///
/// # Preconditions
///
/// For exact (non-wrapping) `i32` accumulation over arbitrary `i8` inputs in `[-128, 127]`,
/// requires `k < 2^17` (`k <= MAX_K_INT8 = 131_071`), since each product is at most
/// `128^2 = 16_384` and `131_071 * 16_384 = 2_147_467_264 < i32::MAX`. Larger `k` wraps modulo
/// `2^32`.
///
/// # Panics
///
/// Panics if slice lengths do not match `m * k`, `n * k`, and `m * n`.
///
/// # Complexity
///
/// `O(m * n * k)` operations; `O((MC + NC) * KC)` per-thread packing scratch.
pub fn gemm_i8_nt(a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && m * n * k >= 4096 {
        // SAFETY: AVX2 support verified above and slice lengths asserted.
        unsafe { gemm_i8_nt_avx2(a, b, c, m, n, k) };
        return;
    }
    gemm_i8_nt_scalar(a, b, c, m, n, k);
}

/// Batched `planes` independent `i8` GEMMs `C_p = A_p * B_p^T`, parallelized across `(plane, row)`
/// over `std::thread::available_parallelism()`.
///
/// `a_planes` has `planes * m * k`, `b_planes` has `planes * n * k`, `c_planes` has `planes * m * n`.
///
/// # Panics
///
/// Panics if slice lengths do not match `planes * m * k`, `planes * n * k`, and `planes * m * n`.
///
/// # Complexity
///
/// `O(planes * m * n * k)` operations across available CPU threads.
pub fn gemm_i8_nt_batched(
    a_planes: &[i8],
    b_planes: &[i8],
    c_planes: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
    planes: usize,
) {
    assert_eq!(a_planes.len(), planes * m * k);
    assert_eq!(b_planes.len(), planes * n * k);
    assert_eq!(c_planes.len(), planes * m * n);
    if planes == 0 || m == 0 || n == 0 || k == 0 {
        c_planes.fill(0);
        return;
    }
    let work = planes * m * n * k;
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(planes.max(1));
    if threads <= 1 || work < 65_536 {
        for p in 0..planes {
            gemm_i8_nt(
                &a_planes[p * m * k..(p + 1) * m * k],
                &b_planes[p * n * k..(p + 1) * n * k],
                &mut c_planes[p * m * n..(p + 1) * m * n],
                m,
                n,
                k,
            );
        }
        return;
    }

    let mk = m * k;
    let nk = n * k;
    let mn = m * n;
    let chunk_planes = planes.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, c_chunk) in c_planes.chunks_mut(chunk_planes * mn).enumerate() {
            let p0 = ti * chunk_planes;
            let p_cnt = c_chunk.len() / mn;
            s.spawn(move || {
                for lp in 0..p_cnt {
                    let p = p0 + lp;
                    gemm_i8_nt_single_thread(
                        &a_planes[p * mk..(p + 1) * mk],
                        &b_planes[p * nk..(p + 1) * nk],
                        &mut c_chunk[lp * mn..(lp + 1) * mn],
                        m,
                        n,
                        k,
                    );
                }
            });
        }
    });
}

fn gemm_i8_nt_single_thread(a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && m * n * k >= 2048 {
        // SAFETY: AVX2 checked above.
        unsafe { gemm_i8_nt_avx2_st(a, b, c, m, n, k) };
        return;
    }
    gemm_i8_nt_scalar(a, b, c, m, n, k);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2_row_pair(a_ptr: *const i8, b_ptr: *const i8, k: usize) -> i32 {
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut h = 0usize;
        while h + 16 <= k {
            let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(h).cast::<__m128i>()));
            let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(h).cast::<__m128i>()));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
            h += 16;
        }
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256(acc, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        let mut sum = _mm_cvtsi128_si32(s);
        while h < k {
            sum = sum.wrapping_add(i32::from(*a_ptr.add(h)) * i32::from(*b_ptr.add(h)));
            h += 1;
        }
        sum
    }
}

/// Packs `b[j0..j0+nc, k0..k0+kc]` into `kp = ceil(kc/2)` pairs, `NR=16` column panels (`2*8`
/// columns stored as `kp` blocks of two `__m256i` = `16` `i32`s holding `(i16, i16)` pairs).
#[cfg(target_arch = "x86_64")]
fn pack_b_panel_i8(
    b: &[i8],
    k_stride: usize,
    j0: usize,
    nc: usize,
    k0: usize,
    kc: usize,
    dst: &mut [i32],
) {
    let kp = kc.div_ceil(2);
    let nb = nc.div_ceil(16);
    dst.fill(0);
    for blk in 0..nb {
        let col_base = j0 + blk * 16;
        let col_cnt = (j0 + nc).saturating_sub(col_base).min(16);
        let panel_off = blk * kp * 16;
        for c in 0..col_cnt {
            let row = &b[(col_base + c) * k_stride + k0..(col_base + c) * k_stride + k0 + kc];
            for p in 0..(kc / 2) {
                let v0 = u32::from(i16::from(row[2 * p]) as u16);
                let v1 = u32::from(i16::from(row[2 * p + 1]) as u16);
                let packed = (v0 | (v1 << 16)) as i32;
                dst[panel_off + p * 16 + c] = packed;
            }
            if kc % 2 == 1 {
                let v0 = u32::from(i16::from(row[kc - 1]) as u16);
                dst[panel_off + (kp - 1) * 16 + c] = v0 as i32;
            }
        }
    }
}

/// Packs `a[i0..i0+mc, k0..k0+kc]` in strips of `MR=6` rows, storing `6` `i32` `(i16, i16)` pairs
/// per k-pair.
#[cfg(target_arch = "x86_64")]
fn pack_a_panel_i8(
    a: &[i8],
    k_stride: usize,
    i0: usize,
    mc: usize,
    k0: usize,
    kc: usize,
    dst: &mut [i32],
) {
    let kp = kc.div_ceil(2);
    let mb = mc.div_ceil(6);
    dst.fill(0);
    for blk in 0..mb {
        let row_base = i0 + blk * 6;
        let row_cnt = (i0 + mc).saturating_sub(row_base).min(6);
        let panel_off = blk * kp * 6;
        for r in 0..row_cnt {
            let row = &a[(row_base + r) * k_stride + k0..(row_base + r) * k_stride + k0 + kc];
            for p in 0..(kc / 2) {
                let v0 = u32::from(i16::from(row[2 * p]) as u16);
                let v1 = u32::from(i16::from(row[2 * p + 1]) as u16);
                dst[panel_off + p * 6 + r] = (v0 | (v1 << 16)) as i32;
            }
            if kc % 2 == 1 {
                let v0 = u32::from(i16::from(row[kc - 1]) as u16);
                dst[panel_off + (kp - 1) * 6 + r] = v0 as i32;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn uk_6x16_i8(
    ap: *const i32,
    bp: *const i32,
    c_ptr: *mut i32,
    ldc: usize,
    kp: usize,
    mr_act: usize,
    nr_act: usize,
    first_k: bool,
) {
    unsafe {
        let mut c00 = _mm256_setzero_si256();
        let mut c01 = _mm256_setzero_si256();
        let mut c10 = _mm256_setzero_si256();
        let mut c11 = _mm256_setzero_si256();
        let mut c20 = _mm256_setzero_si256();
        let mut c21 = _mm256_setzero_si256();
        let mut c30 = _mm256_setzero_si256();
        let mut c31 = _mm256_setzero_si256();
        let mut c40 = _mm256_setzero_si256();
        let mut c41 = _mm256_setzero_si256();
        let mut c50 = _mm256_setzero_si256();
        let mut c51 = _mm256_setzero_si256();

        for p in 0..kp {
            let b0 = _mm256_loadu_si256(bp.add(p * 16).cast::<__m256i>());
            let b1 = _mm256_loadu_si256(bp.add(p * 16 + 8).cast::<__m256i>());
            let a_row = ap.add(p * 6);
            let va0 = _mm256_set1_epi32(*a_row);
            c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(va0, b0));
            c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(va0, b1));
            let va1 = _mm256_set1_epi32(*a_row.add(1));
            c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(va1, b0));
            c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(va1, b1));
            let va2 = _mm256_set1_epi32(*a_row.add(2));
            c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(va2, b0));
            c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(va2, b1));
            let va3 = _mm256_set1_epi32(*a_row.add(3));
            c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(va3, b0));
            c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(va3, b1));
            let va4 = _mm256_set1_epi32(*a_row.add(4));
            c40 = _mm256_add_epi32(c40, _mm256_madd_epi16(va4, b0));
            c41 = _mm256_add_epi32(c41, _mm256_madd_epi16(va4, b1));
            let va5 = _mm256_set1_epi32(*a_row.add(5));
            c50 = _mm256_add_epi32(c50, _mm256_madd_epi16(va5, b0));
            c51 = _mm256_add_epi32(c51, _mm256_madd_epi16(va5, b1));
        }

        let accs = [
            (c00, c01),
            (c10, c11),
            (c20, c21),
            (c30, c31),
            (c40, c41),
            (c50, c51),
        ];
        if mr_act == 6 && nr_act == 16 {
            for (r, (v0, v1)) in accs.iter().enumerate() {
                let dst = c_ptr.add(r * ldc);
                if first_k {
                    _mm256_storeu_si256(dst.cast::<__m256i>(), *v0);
                    _mm256_storeu_si256(dst.add(8).cast::<__m256i>(), *v1);
                } else {
                    let prev0 = _mm256_loadu_si256(dst.cast::<__m256i>());
                    let prev1 = _mm256_loadu_si256(dst.add(8).cast::<__m256i>());
                    _mm256_storeu_si256(dst.cast::<__m256i>(), _mm256_add_epi32(prev0, *v0));
                    _mm256_storeu_si256(dst.add(8).cast::<__m256i>(), _mm256_add_epi32(prev1, *v1));
                }
            }
        } else {
            let mut tmp = [0i32; 16];
            for (r, (v0, v1)) in accs.iter().take(mr_act).enumerate() {
                _mm256_storeu_si256(tmp.as_mut_ptr().cast::<__m256i>(), *v0);
                _mm256_storeu_si256(tmp.as_mut_ptr().add(8).cast::<__m256i>(), *v1);
                let dst = c_ptr.add(r * ldc);
                if first_k {
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, nr_act);
                } else {
                    for col in 0..nr_act {
                        *dst.add(col) = (*dst.add(col)).wrapping_add(tmp[col]);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_i8_nt_avx2_st(a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize) {
    unsafe {
        if m <= 3 {
            for i in 0..m {
                let ap = a.as_ptr().add(i * k);
                for j in 0..n {
                    let bp = b.as_ptr().add(j * k);
                    c[i * n + j] = dot_i8_avx2_row_pair(ap, bp, k);
                }
            }
            return;
        }
        const MC: usize = 96;
        const NC: usize = 256;
        const KC: usize = 256;
        let mut pack_a = vec![0i32; MC.div_ceil(6) * 6 * KC.div_ceil(2)];
        let mut pack_b = vec![0i32; NC.div_ceil(16) * 16 * KC.div_ceil(2)];

        for j0 in (0..n).step_by(NC) {
            let nc = (n - j0).min(NC);
            let n_blocks = nc.div_ceil(16);
            for k0 in (0..k).step_by(KC) {
                let kc = (k - k0).min(KC);
                let kp = kc.div_ceil(2);
                let first_k = k0 == 0;
                pack_b_panel_i8(b, k, j0, nc, k0, kc, &mut pack_b[..n_blocks * kp * 16]);
                for i0 in (0..m).step_by(MC) {
                    let mc = (m - i0).min(MC);
                    let m_blocks = mc.div_ceil(6);
                    pack_a_panel_i8(a, k, i0, mc, k0, kc, &mut pack_a[..m_blocks * kp * 6]);
                    for ib in 0..m_blocks {
                        let mr_act = (mc - ib * 6).min(6);
                        let ap = pack_a.as_ptr().add(ib * kp * 6);
                        for jb in 0..n_blocks {
                            let nr_act = (nc - jb * 16).min(16);
                            let bp = pack_b.as_ptr().add(jb * kp * 16);
                            let dst = c.as_mut_ptr().add((i0 + ib * 6) * n + j0 + jb * 16);
                            uk_6x16_i8(ap, bp, dst, n, kp, mr_act, nr_act, first_k);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_i8_nt_avx2(a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize) {
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    if threads <= 1 || m * n * k < 131_072 || m < 12 {
        unsafe { gemm_i8_nt_avx2_st(a, b, c, m, n, k) };
        return;
    }
    let rows_per_thread = m.div_ceil(threads).div_ceil(6) * 6;
    std::thread::scope(|s| {
        for (ti, c_chunk) in c.chunks_mut(rows_per_thread * n).enumerate() {
            let i_start = ti * rows_per_thread;
            let m_sub = c_chunk.len() / n;
            s.spawn(move || {
                let a_sub = &a[i_start * k..(i_start + m_sub) * k];
                // SAFETY: AVX2 verified by caller.
                unsafe { gemm_i8_nt_avx2_st(a_sub, b, c_chunk, m_sub, n, k) };
            });
        }
    });
}

/// Real `f32` GEMM `C = A * B^T` (`A`: `[m, k]`, `B`: `[n, k]`, `C`: `[m, n]`) using AVX2+FMA
/// when available, for apples-to-apples CPU baseline comparisons.
///
/// # Panics
///
/// Panics if slice lengths do not match `m * k`, `n * k`, and `m * n`.
///
/// # Complexity
///
/// `O(m * n * k)` floating-point operations across available threads.
pub fn gemm_f32_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && m * n * k >= 4096 {
        // SAFETY: AVX2+FMA checked above.
        unsafe { gemm_f32_nt_avx2(a, b, c, m, n, k) };
        return;
    }
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for h in 0..k {
                acc += a[i * k + h] * b[j * k + h];
            }
            c[i * n + j] = acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, k: usize) -> f32 {
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let mut h = 0usize;
        while h + 8 <= k {
            let va = _mm256_loadu_ps(a.add(h));
            let vb = _mm256_loadu_ps(b.add(h));
            acc = _mm256_fmadd_ps(va, vb, acc);
            h += 8;
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        let mut sum = lanes.iter().sum::<f32>();
        while h < k {
            sum += *a.add(h) * *b.add(h);
            h += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_f32_nt_avx2_st(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    unsafe { gemm_f32_nt_avx2_st_plan(a, b, c, m, n, k, None, None, false) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn f32_6x16_avx512(
    ap: *const f32,
    bp: *const f32,
    dst: *mut f32,
    kc: usize,
    n: usize,
    mr: usize,
    nr: usize,
    first: bool,
) {
    unsafe {
        let mut c0 = _mm512_setzero_ps();
        let mut c1 = _mm512_setzero_ps();
        let mut c2 = _mm512_setzero_ps();
        let mut c3 = _mm512_setzero_ps();
        let mut c4 = _mm512_setzero_ps();
        let mut c5 = _mm512_setzero_ps();
        for h in 0..kc {
            let b = _mm512_loadu_ps(bp.add(h * 16));
            let a = ap.add(h * 6);
            c0 = _mm512_fmadd_ps(_mm512_set1_ps(*a), b, c0);
            c1 = _mm512_fmadd_ps(_mm512_set1_ps(*a.add(1)), b, c1);
            c2 = _mm512_fmadd_ps(_mm512_set1_ps(*a.add(2)), b, c2);
            c3 = _mm512_fmadd_ps(_mm512_set1_ps(*a.add(3)), b, c3);
            c4 = _mm512_fmadd_ps(_mm512_set1_ps(*a.add(4)), b, c4);
            c5 = _mm512_fmadd_ps(_mm512_set1_ps(*a.add(5)), b, c5);
        }
        let accum = [c0, c1, c2, c3, c4, c5];
        let mask = ((1u32 << nr) - 1) as u16;
        for (r, &v) in accum.iter().take(mr).enumerate() {
            let p = dst.add(r * n);
            let z = if first {
                v
            } else {
                _mm512_add_ps(_mm512_maskz_loadu_ps(mask, p), v)
            };
            _mm512_mask_storeu_ps(p, mask, z);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_f32_nt_avx2_st_plan(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    plan: Option<&F32PackedB>,
    left: Option<(&F32PackedA, usize)>,
    use512: bool,
) {
    unsafe {
        if m <= 3 {
            for i in 0..m {
                let ap = a.as_ptr().add(i * k);
                for j in 0..n {
                    let bp = b.as_ptr().add(j * k);
                    c[i * n + j] = dot_f32_avx2(ap, bp, k);
                }
            }
            return;
        }
        const MC: usize = 96;
        const NC: usize = 128;
        const KC: usize = 256;
        let mut pack_a = if left.is_none() {
            vec![0.0f32; MC.div_ceil(6) * 6 * KC]
        } else {
            vec![]
        };
        let mut pack_b = if plan.is_none() {
            vec![0.0f32; NC.div_ceil(16) * 16 * KC]
        } else {
            vec![]
        };

        for j0 in (0..n).step_by(NC) {
            let nc = (n - j0).min(NC);
            let nb = nc.div_ceil(16);
            for k0 in (0..k).step_by(KC) {
                let kc = (k - k0).min(KC);
                let first_k = k0 == 0;
                let packed = if let Some(plan) = plan {
                    &plan.tiles[(j0 / NC) * k.div_ceil(KC) + k0 / KC][..]
                } else {
                    pack_b[..nb * kc * 16].fill(0.0);
                    for jb in 0..nb {
                        let col_base = j0 + jb * 16;
                        let cnt = (j0 + nc).saturating_sub(col_base).min(16);
                        let off = jb * kc * 16;
                        for col in 0..cnt {
                            let src = &b[(col_base + col) * k + k0..];
                            for h in 0..kc {
                                pack_b[off + h * 16 + col] = src[h];
                            }
                        }
                    }
                    &pack_b[..nb * kc * 16]
                };
                for i0 in (0..m).step_by(MC) {
                    let mc = (m - i0).min(MC);
                    let mb = mc.div_ceil(6);
                    let packed_a = if let Some((left, start)) = left {
                        let i = ((start + i0) / 6) * kc * 6;
                        &left.tiles[k0 / KC][i..i + mb * kc * 6]
                    } else {
                        pack_a[..mb * kc * 6].fill(0.0);
                        for ib in 0..mb {
                            let row_base = i0 + ib * 6;
                            let cnt = (i0 + mc).saturating_sub(row_base).min(6);
                            let off = ib * kc * 6;
                            for r in 0..cnt {
                                let src = &a[(row_base + r) * k + k0..];
                                for h in 0..kc {
                                    pack_a[off + h * 6 + r] = src[h];
                                }
                            }
                        }
                        &pack_a[..mb * kc * 6]
                    };
                    for ib in 0..mb {
                        let mr_act = (mc - ib * 6).min(6);
                        let ap = packed_a.as_ptr().add(ib * kc * 6);
                        for jb in 0..nb {
                            let nr_act = (nc - jb * 16).min(16);
                            let bp = packed.as_ptr().add(jb * kc * 16);
                            if use512 {
                                let dst = c.as_mut_ptr().add((i0 + ib * 6) * n + j0 + jb * 16);
                                f32_6x16_avx512(ap, bp, dst, kc, n, mr_act, nr_act, first_k);
                                continue;
                            }
                            let mut c00 = _mm256_setzero_ps();
                            let mut c01 = _mm256_setzero_ps();
                            let mut c10 = _mm256_setzero_ps();
                            let mut c11 = _mm256_setzero_ps();
                            let mut c20 = _mm256_setzero_ps();
                            let mut c21 = _mm256_setzero_ps();
                            let mut c30 = _mm256_setzero_ps();
                            let mut c31 = _mm256_setzero_ps();
                            let mut c40 = _mm256_setzero_ps();
                            let mut c41 = _mm256_setzero_ps();
                            let mut c50 = _mm256_setzero_ps();
                            let mut c51 = _mm256_setzero_ps();
                            for h in 0..kc {
                                let b0 = _mm256_loadu_ps(bp.add(h * 16));
                                let b1 = _mm256_loadu_ps(bp.add(h * 16 + 8));
                                let ar = ap.add(h * 6);
                                let a0 = _mm256_set1_ps(*ar);
                                c00 = _mm256_fmadd_ps(a0, b0, c00);
                                c01 = _mm256_fmadd_ps(a0, b1, c01);
                                let a1 = _mm256_set1_ps(*ar.add(1));
                                c10 = _mm256_fmadd_ps(a1, b0, c10);
                                c11 = _mm256_fmadd_ps(a1, b1, c11);
                                let a2 = _mm256_set1_ps(*ar.add(2));
                                c20 = _mm256_fmadd_ps(a2, b0, c20);
                                c21 = _mm256_fmadd_ps(a2, b1, c21);
                                let a3 = _mm256_set1_ps(*ar.add(3));
                                c30 = _mm256_fmadd_ps(a3, b0, c30);
                                c31 = _mm256_fmadd_ps(a3, b1, c31);
                                let a4 = _mm256_set1_ps(*ar.add(4));
                                c40 = _mm256_fmadd_ps(a4, b0, c40);
                                c41 = _mm256_fmadd_ps(a4, b1, c41);
                                let a5 = _mm256_set1_ps(*ar.add(5));
                                c50 = _mm256_fmadd_ps(a5, b0, c50);
                                c51 = _mm256_fmadd_ps(a5, b1, c51);
                            }
                            let dst = c.as_mut_ptr().add((i0 + ib * 6) * n + j0 + jb * 16);
                            let accs = [
                                (c00, c01),
                                (c10, c11),
                                (c20, c21),
                                (c30, c31),
                                (c40, c41),
                                (c50, c51),
                            ];
                            if mr_act == 6 && nr_act == 16 {
                                for (r, (v0, v1)) in accs.iter().enumerate() {
                                    let p = dst.add(r * n);
                                    if first_k {
                                        _mm256_storeu_ps(p, *v0);
                                        _mm256_storeu_ps(p.add(8), *v1);
                                    } else {
                                        _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), *v0));
                                        _mm256_storeu_ps(
                                            p.add(8),
                                            _mm256_add_ps(_mm256_loadu_ps(p.add(8)), *v1),
                                        );
                                    }
                                }
                            } else {
                                let mut tmp = [0.0f32; 16];
                                for (r, (v0, v1)) in accs.iter().take(mr_act).enumerate() {
                                    _mm256_storeu_ps(tmp.as_mut_ptr(), *v0);
                                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), *v1);
                                    let p = dst.add(r * n);
                                    if first_k {
                                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), p, nr_act);
                                    } else {
                                        for col in 0..nr_act {
                                            *p.add(col) += tmp[col];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Six-row, K-block-major left operand in the exact existing F32 microkernel representation.
/// Padding rows are zero and never exposed in result. Lowered source producers can populate
/// these tiles directly without materializing an intermediate row-major matrix.
pub struct F32PackedA {
    m: usize,
    k: usize,
    tiles: Vec<Vec<f32>>,
}
impl F32PackedA {
    /// Fill one block at a time; each block is [ceil(M/6), KC, 6] row-major.
    pub fn from_tiles(m: usize, k: usize, mut fill: impl FnMut(usize, usize, &mut [f32])) -> Self {
        m.checked_mul(k).expect("left operand extent");
        if m == 0 || k == 0 {
            return Self {
                m,
                k,
                tiles: Vec::new(),
            };
        }
        let mut tiles = Vec::new();
        for k0 in (0..k).step_by(256) {
            let kc = (k - k0).min(256);
            let tile_len = m
                .div_ceil(6)
                .checked_mul(kc)
                .and_then(|v| v.checked_mul(6))
                .expect("left tile extent");
            let mut z = vec![0.; tile_len];
            fill(k0, kc, &mut z);
            tiles.push(z)
        }
        Self { m, k, tiles }
    }
    /// Ordinary row-major source for independent comparisons and constant left operands.
    pub fn new(a: &[f32], m: usize, k: usize) -> Self {
        assert_eq!(a.len(), m.checked_mul(k).expect("left operand extent"));
        Self::from_tiles(m, k, |k0, kc, out| {
            for i in 0..m {
                let pos = i / 6 * kc * 6 + i % 6;
                for h in 0..kc {
                    out[pos + h * 6] = a[i * k + k0 + h]
                }
            }
        })
    }
    /// Recover exact unpadded source for portable and tiny-tail fallback.
    pub fn rows(&self) -> Vec<f32> {
        if self.m == 0 || self.k == 0 {
            return Vec::new();
        }
        let mut a = vec![0.; self.m * self.k];
        for k0 in (0..self.k).step_by(256) {
            let kc = (self.k - k0).min(256);
            let tile = &self.tiles[k0 / 256];
            for i in 0..self.m {
                let pos = i / 6 * kc * 6 + i % 6;
                for h in 0..kc {
                    a[i * self.k + k0 + h] = tile[pos + h * 6]
                }
            }
        }
        a
    }
}
/// Explicit scheduling and CPU-kernel policy for reusable F32 contractions.
/// The default retains the existing scoped-thread AVX2 implementation.
/// A caller with its own work scheduler may choose one thread; this crate does
/// not depend on the higher-level Nous engine. AVX512F is opt-in and only used
/// on supported hosts. Both paths preserve the same per-lane K-block reduction.
#[derive(Clone, Copy, Debug)]
pub struct F32GemmPolicy {
    /// Maximum number of worker threads, clamped to available parallelism (at least one).
    pub threads: usize,
    /// Permit the AVX512F tile when available.
    pub avx512: bool,
}
impl Default for F32GemmPolicy {
    fn default() -> Self {
        Self {
            threads: std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1),
            avx512: false,
        }
    }
}
impl F32GemmPolicy {
    fn width(self) -> usize {
        self.threads.max(1).min(
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1),
        )
    }
}

/// Immutable right-hand tile plan. The source row-major matrix remains intact.
/// Tiles are in original NC/KC order, so all full microkernel reduction groups match.
pub struct F32PackedB {
    n: usize,
    k: usize,
    tiles: Vec<Vec<f32>>,
    original: Vec<f32>,
    transposed: bool,
}
impl F32PackedB {
    /// Compile an immutable row-major N×K right operand.
    ///
    /// # Panics
    /// Panics on mismatched source extent.
    pub fn new(b: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(b.len(), n.checked_mul(k).expect("right operand extent"));
        if n == 0 || k == 0 {
            return Self {
                n,
                k,
                tiles: Vec::new(),
                original: Vec::new(),
                transposed: false,
            };
        }
        let mut tiles = Vec::new();
        for j0 in (0..n).step_by(128) {
            let nc = (n - j0).min(128);
            let nb = nc.div_ceil(16);
            for k0 in (0..k).step_by(256) {
                let kc = (k - k0).min(256);
                let mut tile = vec![0.; nb * kc * 16];
                for jb in 0..nb {
                    let col_base = j0 + jb * 16;
                    let cnt = (j0 + nc - col_base).min(16);
                    for col in 0..cnt {
                        let src = &b[((col_base + col) * k + k0)..];
                        for h in 0..kc {
                            tile[jb * kc * 16 + h * 16 + col] = src[h];
                        }
                    }
                }
                tiles.push(tile);
            }
        }
        Self {
            n,
            k,
            tiles,
            original: b.to_vec(),
            transposed: false,
        }
    }
    /// Compile a row-major K×N operand directly: no temporary N×K transpose.
    pub fn from_kn(b: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(b.len(), n.checked_mul(k).expect("right operand extent"));
        if n == 0 || k == 0 {
            return Self {
                n,
                k,
                tiles: Vec::new(),
                original: Vec::new(),
                transposed: true,
            };
        }
        let mut tiles = Vec::new();
        for j0 in (0..n).step_by(128) {
            let nc = (n - j0).min(128);
            let nb = nc.div_ceil(16);
            for k0 in (0..k).step_by(256) {
                let kc = (k - k0).min(256);
                let mut tile = vec![0.; nb * kc * 16];
                for jb in 0..nb {
                    let col = j0 + jb * 16;
                    let cnt = (j0 + nc - col).min(16);
                    for h in 0..kc {
                        let src = (k0 + h) * n + col;
                        let dst = jb * kc * 16 + h * 16;
                        tile[dst..dst + cnt].copy_from_slice(&b[src..src + cnt]);
                    }
                }
                tiles.push(tile);
            }
        }
        Self {
            n,
            k,
            tiles,
            original: b.to_vec(),
            transposed: true,
        }
    }
    /// Multiply two admitted tiled operands using the default scheduling policy.
    pub fn multiply_packed_a(&self, a: &F32PackedA, c: &mut [f32]) {
        self.multiply_packed_a_with_policy(a, c, F32GemmPolicy::default())
    }
    /// Multiply two admitted tiled operands with explicit scheduling/kernel policy.
    ///
    /// # Panics
    /// Panics if the inner dimensions or result length do not match.
    pub fn multiply_packed_a_with_policy(
        &self,
        a: &F32PackedA,
        c: &mut [f32],
        policy: F32GemmPolicy,
    ) {
        let (m, n, k) = (a.m, self.n, self.k);
        assert_eq!(a.k, k);
        assert_eq!(c.len(), m.checked_mul(n).expect("output extent"));
        if m == 0 || n == 0 || k == 0 {
            c.fill(0.0);
            return;
        }
        let work = m.saturating_mul(n).saturating_mul(k);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && work >= 4096
            && m > 3
        {
            let threads = policy.width();
            let use512 = policy.avx512 && is_x86_feature_detected!("avx512f");
            if threads <= 1 || work < 131072 || m < 12 {
                // Large-row microkernel never dereferences the empty row-major slices.
                unsafe {
                    gemm_f32_nt_avx2_st_plan(&[], &[], c, m, n, k, Some(self), Some((a, 0)), use512)
                };
                return;
            }
            let rows = m
                .div_ceil(threads)
                .div_ceil(6)
                .checked_mul(6)
                .expect("row chunk extent");
            // Original small tail uses a distinct dot reduction; preserve it via row fallback.
            if m % rows == 0 || m % rows > 3 {
                std::thread::scope(|s| {
                    for (ti, piece) in c
                        .chunks_mut(rows.checked_mul(n).expect("output chunk extent"))
                        .enumerate()
                    {
                        let start = ti * rows;
                        let m_sub = piece.len() / n;
                        s.spawn(move || {
                            // SAFETY: feature checks above, disjoint result slices, start aligned to six.
                            unsafe {
                                gemm_f32_nt_avx2_st_plan(
                                    &[],
                                    &[],
                                    piece,
                                    m_sub,
                                    n,
                                    k,
                                    Some(self),
                                    Some((a, start)),
                                    use512,
                                )
                            }
                        });
                    }
                });
                return;
            }
        }
        self.multiply_with_policy(&a.rows(), c, m, policy)
    }
    /// Multiply against the immutable source represented by this plan.
    pub fn multiply(&self, a: &[f32], c: &mut [f32], m: usize) {
        self.multiply_with_policy(a, c, m, F32GemmPolicy::default())
    }
    /// Multiply against the immutable source with explicit scheduling/kernel policy.
    ///
    /// # Panics
    /// Panics when the source/result extents do not match.
    pub fn multiply_with_policy(&self, a: &[f32], c: &mut [f32], m: usize, policy: F32GemmPolicy) {
        let b = &self.original;
        let (n, k) = (self.n, self.k);
        assert_eq!(a.len(), m.checked_mul(k).expect("left operand extent"));
        assert_eq!(b.len(), n.checked_mul(k).expect("right operand extent"));
        assert_eq!(c.len(), m.checked_mul(n).expect("output extent"));
        if m == 0 || n == 0 || k == 0 {
            c.fill(0.0);
            return;
        }
        let work = m.saturating_mul(n).saturating_mul(k);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && work >= 4096
            && (!self.transposed || m > 3)
        {
            let threads = policy.width();
            let use512 = policy.avx512 && is_x86_feature_detected!("avx512f");
            let rows = m
                .div_ceil(threads)
                .div_ceil(6)
                .checked_mul(6)
                .expect("row chunk extent");
            // The KN representation cannot use its row-major small-tail dot fallback.
            if threads <= 1
                || work < 131072
                || m < 12
                || (self.transposed && m % rows != 0 && m % rows <= 3)
            {
                unsafe { gemm_f32_nt_avx2_st_plan(a, b, c, m, n, k, Some(self), None, use512) };
                return;
            }
            std::thread::scope(|s| {
                for (ti, piece) in c
                    .chunks_mut(rows.checked_mul(n).expect("output chunk extent"))
                    .enumerate()
                {
                    let start = ti * rows;
                    let m_sub = piece.len() / n;
                    let a_sub = &a[start * k..(start + m_sub) * k];
                    s.spawn(move || {
                        // SAFETY: feature checks above, disjoint output rows.
                        unsafe {
                            gemm_f32_nt_avx2_st_plan(
                                a_sub,
                                b,
                                piece,
                                m_sub,
                                n,
                                k,
                                Some(self),
                                None,
                                use512,
                            )
                        }
                    });
                }
            });
            return;
        }
        if self.transposed {
            let bt = (0..n * k)
                .map(|i| b[(i % k) * n + i / k])
                .collect::<Vec<_>>();
            gemm_f32_nt(a, &bt, c, m, n, k)
        } else {
            gemm_f32_nt(a, b, c, m, n, k)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_f32_nt_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    if threads <= 1 || m * n * k < 131_072 || m < 12 {
        unsafe { gemm_f32_nt_avx2_st(a, b, c, m, n, k) };
        return;
    }
    let rows_per_thread = m.div_ceil(threads).div_ceil(6) * 6;
    std::thread::scope(|s| {
        for (ti, c_chunk) in c.chunks_mut(rows_per_thread * n).enumerate() {
            let i_start = ti * rows_per_thread;
            let m_sub = c_chunk.len() / n;
            s.spawn(move || {
                let a_sub = &a[i_start * k..(i_start + m_sub) * k];
                // SAFETY: AVX2+FMA verified by caller.
                unsafe { gemm_f32_nt_avx2_st(a_sub, b, c_chunk, m_sub, n, k) };
            });
        }
    });
}

/// Real `f64` GEMM `C = A * B^T` (`A`: `[m, k]`, `B`: `[n, k]`, `C`: `[m, n]`) using AVX2+FMA
/// when available, for apples-to-apples CPU baseline comparisons.
///
/// # Panics
///
/// Panics if slice lengths do not match `m * k`, `n * k`, and `m * n`.
///
/// # Complexity
///
/// `O(m * n * k)` double-precision operations across available threads.
pub fn gemm_f64_nt(a: &[f64], b: &[f64], c: &mut [f64], m: usize, n: usize, k: usize) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && m * n * k >= 2048 {
        // SAFETY: AVX2+FMA verified above.
        unsafe { gemm_f64_nt_avx2(a, b, c, m, n, k) };
        return;
    }
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for h in 0..k {
                acc += a[i * k + h] * b[j * k + h];
            }
            c[i * n + j] = acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f64_avx2(a: *const f64, b: *const f64, k: usize) -> f64 {
    unsafe {
        let mut acc = _mm256_setzero_pd();
        let mut h = 0usize;
        while h + 4 <= k {
            let va = _mm256_loadu_pd(a.add(h));
            let vb = _mm256_loadu_pd(b.add(h));
            acc = _mm256_fmadd_pd(va, vb, acc);
            h += 4;
        }
        let mut lanes = [0.0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
        let mut sum = lanes.iter().sum::<f64>();
        while h < k {
            sum += *a.add(h) * *b.add(h);
            h += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_f64_nt_avx2_st(a: &[f64], b: &[f64], c: &mut [f64], m: usize, n: usize, k: usize) {
    unsafe {
        if m <= 3 {
            for i in 0..m {
                let ap = a.as_ptr().add(i * k);
                for j in 0..n {
                    let bp = b.as_ptr().add(j * k);
                    c[i * n + j] = dot_f64_avx2(ap, bp, k);
                }
            }
            return;
        }
        const MC: usize = 96;
        const NC: usize = 96;
        const KC: usize = 128;
        let mut pack_a = vec![0.0f64; MC.div_ceil(6) * 6 * KC];
        let mut pack_b = vec![0.0f64; NC.div_ceil(8) * 8 * KC];

        for j0 in (0..n).step_by(NC) {
            let nc = (n - j0).min(NC);
            let nb = nc.div_ceil(8);
            for k0 in (0..k).step_by(KC) {
                let kc = (k - k0).min(KC);
                let first_k = k0 == 0;
                pack_b[..nb * kc * 8].fill(0.0);
                for jb in 0..nb {
                    let col_base = j0 + jb * 8;
                    let cnt = (j0 + nc).saturating_sub(col_base).min(8);
                    let off = jb * kc * 8;
                    for col in 0..cnt {
                        let src = &b[(col_base + col) * k + k0..];
                        for h in 0..kc {
                            pack_b[off + h * 8 + col] = src[h];
                        }
                    }
                }
                for i0 in (0..m).step_by(MC) {
                    let mc = (m - i0).min(MC);
                    let mb = mc.div_ceil(6);
                    pack_a[..mb * kc * 6].fill(0.0);
                    for ib in 0..mb {
                        let row_base = i0 + ib * 6;
                        let cnt = (i0 + mc).saturating_sub(row_base).min(6);
                        let off = ib * kc * 6;
                        for r in 0..cnt {
                            let src = &a[(row_base + r) * k + k0..];
                            for h in 0..kc {
                                pack_a[off + h * 6 + r] = src[h];
                            }
                        }
                    }
                    for ib in 0..mb {
                        let mr_act = (mc - ib * 6).min(6);
                        let ap = pack_a.as_ptr().add(ib * kc * 6);
                        for jb in 0..nb {
                            let nr_act = (nc - jb * 8).min(8);
                            let bp = pack_b.as_ptr().add(jb * kc * 8);
                            let mut c00 = _mm256_setzero_pd();
                            let mut c01 = _mm256_setzero_pd();
                            let mut c10 = _mm256_setzero_pd();
                            let mut c11 = _mm256_setzero_pd();
                            let mut c20 = _mm256_setzero_pd();
                            let mut c21 = _mm256_setzero_pd();
                            let mut c30 = _mm256_setzero_pd();
                            let mut c31 = _mm256_setzero_pd();
                            let mut c40 = _mm256_setzero_pd();
                            let mut c41 = _mm256_setzero_pd();
                            let mut c50 = _mm256_setzero_pd();
                            let mut c51 = _mm256_setzero_pd();
                            for h in 0..kc {
                                let b0 = _mm256_loadu_pd(bp.add(h * 8));
                                let b1 = _mm256_loadu_pd(bp.add(h * 8 + 4));
                                let ar = ap.add(h * 6);
                                let a0 = _mm256_set1_pd(*ar);
                                c00 = _mm256_fmadd_pd(a0, b0, c00);
                                c01 = _mm256_fmadd_pd(a0, b1, c01);
                                let a1 = _mm256_set1_pd(*ar.add(1));
                                c10 = _mm256_fmadd_pd(a1, b0, c10);
                                c11 = _mm256_fmadd_pd(a1, b1, c11);
                                let a2 = _mm256_set1_pd(*ar.add(2));
                                c20 = _mm256_fmadd_pd(a2, b0, c20);
                                c21 = _mm256_fmadd_pd(a2, b1, c21);
                                let a3 = _mm256_set1_pd(*ar.add(3));
                                c30 = _mm256_fmadd_pd(a3, b0, c30);
                                c31 = _mm256_fmadd_pd(a3, b1, c31);
                                let a4 = _mm256_set1_pd(*ar.add(4));
                                c40 = _mm256_fmadd_pd(a4, b0, c40);
                                c41 = _mm256_fmadd_pd(a4, b1, c41);
                                let a5 = _mm256_set1_pd(*ar.add(5));
                                c50 = _mm256_fmadd_pd(a5, b0, c50);
                                c51 = _mm256_fmadd_pd(a5, b1, c51);
                            }
                            let dst = c.as_mut_ptr().add((i0 + ib * 6) * n + j0 + jb * 8);
                            let accs = [
                                (c00, c01),
                                (c10, c11),
                                (c20, c21),
                                (c30, c31),
                                (c40, c41),
                                (c50, c51),
                            ];
                            if mr_act == 6 && nr_act == 8 {
                                for (r, (v0, v1)) in accs.iter().enumerate() {
                                    let p = dst.add(r * n);
                                    if first_k {
                                        _mm256_storeu_pd(p, *v0);
                                        _mm256_storeu_pd(p.add(4), *v1);
                                    } else {
                                        _mm256_storeu_pd(p, _mm256_add_pd(_mm256_loadu_pd(p), *v0));
                                        _mm256_storeu_pd(
                                            p.add(4),
                                            _mm256_add_pd(_mm256_loadu_pd(p.add(4)), *v1),
                                        );
                                    }
                                }
                            } else {
                                let mut tmp = [0.0f64; 8];
                                for (r, (v0, v1)) in accs.iter().take(mr_act).enumerate() {
                                    _mm256_storeu_pd(tmp.as_mut_ptr(), *v0);
                                    _mm256_storeu_pd(tmp.as_mut_ptr().add(4), *v1);
                                    let p = dst.add(r * n);
                                    if first_k {
                                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), p, nr_act);
                                    } else {
                                        for col in 0..nr_act {
                                            *p.add(col) += tmp[col];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_f64_nt_avx2(a: &[f64], b: &[f64], c: &mut [f64], m: usize, n: usize, k: usize) {
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    if threads <= 1 || m * n * k < 65_536 || m < 12 {
        unsafe { gemm_f64_nt_avx2_st(a, b, c, m, n, k) };
        return;
    }
    let rows_per_thread = m.div_ceil(threads).div_ceil(6) * 6;
    std::thread::scope(|s| {
        for (ti, c_chunk) in c.chunks_mut(rows_per_thread * n).enumerate() {
            let i_start = ti * rows_per_thread;
            let m_sub = c_chunk.len() / n;
            s.spawn(move || {
                let a_sub = &a[i_start * k..(i_start + m_sub) * k];
                // SAFETY: AVX2+FMA verified by caller.
                unsafe { gemm_f64_nt_avx2_st(a_sub, b, c_chunk, m_sub, n, k) };
            });
        }
    });
}
