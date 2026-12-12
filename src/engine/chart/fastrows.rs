//! Bounded-error AVX2 row kernels for the `Q5_K`, `Q6_K`, `Q8_0` and `Q2_K` families: peregrine's
//! `row_dot_q4_avx2` scheme (`serving/peregrine/src/serve/model/rowdot.rs:52`, PR #49's Q4_K row
//! kernel) applied to the other block types. Each block's weight codes are dotted exactly in
//! widening `i32` against the same `ActPlan` activation the exact `q8act` kernels take — no second
//! activation format — and the block scales are applied and accumulated in `f32`, so the value
//! leaves the integers one block at a time instead of one row at a time.
//!
//! # The error bound (stated so a Lean module can be lifted from it later)
//!
//! Let `w_j` be the row's dequantised weights (the file's own decode, exact in `f64`) and let the
//! activation vector `x` be quantized into 32-lane blocks with power-of-two scales `S_b` exactly
//! as [`crate::engine::chart_native::build_act_plan`] does, so `|x_j − x̂_j| ≤ S_b/2` with `x̂` the
//! dequantized activation. The integer dots of every kernel here are exact, so against the true
//! dot `Σ w_j·x_j` each kernel's value `v` satisfies
//!
//! ```text
//! |v − Σ_j w_j·x_j| ≤ Σ_b (S_b/2)·Σ_{j∈b} |w_j|  +  (bound + 1)·2^-32 + 1e-6
//! ```
//!
//! where the first term is the activation half-quantum times the row's dequantised absolute
//! weight sum (the same statement peregrine's fetch-path test
//! `gguf_fetch_slab_raw_packs_a_native_face_that_serves_within_bound`,
//! `serving/peregrine/src/serve/model/tiers_gguf_tests.rs:942`, holds the `Q4_K` native face to,
//! with the same two constants `(bound + 1)·2^-32 + 1e-6` for the `f32` accumulation slack, which
//! are kept verbatim) and the second term bounds the per-block `f32` multiply/FMA roundings. The
//! `Q4_K` face itself stays on the exact `i128` path and is not re-served here.
//!
//! # Twins and refusals
//!
//! Every kernel is a whole-block-loop `#[target_feature(enable = "avx2")]` body with a scalar
//! portable twin that runs the same expressions in the same order — the twins agree bit for bit
//! (`tested`, the trust boundary the proof lane records). A twin returns `None` only when a
//! block's `f16` scale has an `Inf`/`NaN` exponent — the same refusal
//! [`super::portable::f16_to_fixed_fast`] makes — and the facade maps that to
//! `ChartNativeError::NonFiniteScale`. Geometry and family admission live in the facade
//! ([`crate::engine::chart_native`]); the kernels assume the caller checked them.
//!
//! # The proof lane
//!
//! The AVX2 bodies are held at the extraction boundary like the `kcols` twins are: entries in
//! `proof/boundary-axioms.txt` and hold specs in `proof/regen.sh` (`simd-twin` class, twin named),
//! so the next full extraction holds them by name.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "the i32 dot sums (|dot| ≤ 2^22) and 6-bit scale codes convert exactly to f32; \
              every f32 rounding is inside the stated bound"
)]
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "quantization math uses the standard GGML/llama.cpp single-letter names (d, dmin, \
              sc, ql, qh), as the rest of the chart does"
)]
#![allow(
    clippy::type_complexity,
    clippy::too_many_lines,
    reason = "the per-format fixture harness and its dequant reference mirror the tree's \
              per-family fixture style (chart::tests::random_payload et al), one block format \
              per arm"
)]
//!
//! # `Q2_K`
//!
//! The `Q2_K` kernel is lookup-style in the form the mixed-quant ladder needs: each 32-byte
//! window's four 2-bit planes are unpacked to byte lanes and folded through one
//! `vpmaddubsw`/`vpmaddwd` pass per 32 weights, so the time follows the bytes. The affine
//! `(scale, min)` terms are `f32` per 16-weight group against per-16-lane activation sums
//! computed once per call. It is accepted on its measured number, not tuned.
use crate::format::quant::{
    self, Q2_K_BLOCK_BYTES, Q4_K_SCALE_SIZE, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK_K,
};

use super::kcols_q5::{q5_k_group_dots_portable, Q5_K_BLOCK_BYTES};
use super::portable::{f16_to_fixed_fast_raw, portable_u8_i8_dot};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm256_and_si256, _mm256_blend_epi32, _mm256_castps256_ps128, _mm256_castsi128_si256,
    _mm256_castsi256_si128, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_cvtepu8_epi32,
    _mm256_extractf128_ps, _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_hadd_epi32,
    _mm256_inserti128_si256, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16,
    _mm256_maddubs_epi16, _mm256_mul_ps, _mm256_mullo_epi32, _mm256_or_si256,
    _mm256_permutevar8x32_epi32, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_epi8,
    _mm256_set1_ps, _mm256_set_ps, _mm256_setr_epi32, _mm256_setzero_ps, _mm256_setzero_si256,
    _mm256_slli_epi16, _mm256_slli_epi32, _mm256_srli_epi16, _mm256_srli_epi32, _mm256_storeu_ps,
    _mm256_sub_epi8, _mm_add_epi32, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadl_epi64,
    _mm_movehl_ps, _mm_shuffle_ps,
};

#[cfg(target_arch = "x86_64")]
use super::x86::{self, dot32_lanes, dot32_ptr_vnni, hsum128, reduce4, scale_word};

/// The `Q5_K` ggml type id (13). Declared here rather than taken from the serving facade
/// [`crate::engine::chart_native::GGML_TYPE_Q5_K`], so `chart` does not depend on a module the
/// extraction unit does not mirror; the tests pin this constant to the facade's so the two
/// cannot drift. The `Q6_K`/`Q8_0`/`Q2_K` arms name `format::quant` directly and so cannot
/// drift at all.
const GGML_TYPE_Q5_K: u32 = 13;

/// Byte offset of a `Q5_K` block's 32 `qh` high-bit bytes: `f16 d`, `f16 dmin`, `scales[12]`
/// (the layout constants of [`super::kcols_q5`], restated here as literals of the same block).
const Q5_K_QH_OFF: usize = 2 + 2 + Q4_K_SCALE_SIZE;

/// Byte offset of a `Q5_K` block's 128 packed low-nibble bytes: [`Q5_K_QH_OFF`] `+ QK_K/8`.
const Q5_K_QL_OFF: usize = Q5_K_QH_OFF + QK_K / 8;

/// `2^-32`: one Q32.32 unit.
const F64_Q32_32: f64 = 1.0 / 4_294_967_296.0;

/// One activation block's scale as `f32`: the Q32.32 `i64` is exact in `f64`, the power-of-two
/// product is exact, and every finite result is an exact `f32`. Shared by both twins so the
/// conversion cannot drift.
#[inline]
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "the Q32.32 scale is exact in f64 and the f32 result is the value the bound is \
              stated against; the f32 rounding is inside the stated slack"
)]
fn act_scale_f32(s: i64) -> f32 {
    (s as f64 * F64_Q32_32) as f32
}

/// A block scale word as `f32`, or `None` for an `Inf`/`NaN` `f16` exponent — the same refusal
/// [`super::portable::f16_to_fixed_fast`] makes (its table's non-finite marker is the low bit).
/// Every finite `f16` decodes exactly: the Q32.32 table entry is exact in `f64` and the result is
/// an `f16` value, exact in `f32`.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "as in act_scale_f32: exact in f64, exact in f32 for every finite f16"
)]
fn f16_scale_f32(h: u16) -> Option<f32> {
    let fixed = f16_to_fixed_fast_raw(h);
    if fixed & 1 != 0 {
        return None;
    }
    Some((fixed as f64 * F64_Q32_32) as f32)
}

/// The family dispatcher the facade calls: one weight row's bounded-error dot for a served
/// family, `None` only for a non-finite block scale. The caller (the facade) owns the family
/// table, the geometry checks and the `UnsupportedType` refusal; this match grows one arm per
/// format of the family.
pub(crate) fn row_dot_fast_cores(
    ggml_type: u32,
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums: &[i32],
    avx: bool,
) -> Option<f32> {
    match ggml_type {
        GGML_TYPE_Q5_K => q5_k_row_fast(row, blocks, codes, act_scales, xsums, avx),
        quant::GGML_TYPE_Q6_K => q6_k_row_fast(row, blocks, codes, act_scales, avx),
        quant::GGML_TYPE_Q8_0 => q8_0_row_fast(row, blocks, codes, act_scales, avx),
        quant::GGML_TYPE_Q2_K => {
            let xs16 = xsums_16(codes);
            q2_k_row_fast(row, blocks, codes, act_scales, &xs16, avx)
        }
        _ => None,
    }
}

// ── Q5_K ────────────────────────────────────────────────────────────────────────────────────────

/// One `Q5_K` weight row's bounded-error dot: affine super-blocks `w = d·sc·q − dmin·m` (eight
/// 32-lane groups per 176-byte block, two groups per 32-byte packed window), peregrine's scheme —
/// exact widening integer dots against `codes`, block scales in `f32`. `None` only for a
/// non-finite block scale.
///
/// The AVX2 core accumulates group `g`'s contribution in accumulator lane `g mod 8`; the portable
/// twin runs the identical expressions in the identical order, so the two agree bit for bit.
///
/// # Complexity
///
/// `O(blocks)` time, `O(1)` extra space.
pub(crate) fn q5_k_row_fast(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums: &[i32],
    avx: bool,
) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    if avx && super::avx2() {
        // SAFETY: AVX2 was just detected; the caller checked the family geometry.
        return unsafe { q5_k_row_fast_avx2(row, blocks, codes, act_scales, xsums) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx;
    q5_k_row_fast_portable(row, blocks, codes, act_scales, xsums)
}

/// AVX2 core of [`q5_k_row_fast`]: the whole block loop is one `#[target_feature(enable =
/// "avx2")]` body, so the pair dots inline and no per-block bounds check or call remains. The
/// eight 6-bit `(scale, min)` pairs unpack in one vector pass ([`q5_k_scales_vec`]), the four
/// pair windows' dot lanes reduce through two [`reduce4`] trees, and the block folds with two
/// lane-wise FMAs.
///
/// # Safety
///
/// AVX2 must be present; `row.len() >= blocks·Q5_K_BLOCK_BYTES`, `codes.len() >= 256·blocks`
/// lanes, `act_scales.len() >= 8·blocks` and `xsums.len() >= 8·blocks`, as the facade checks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q5_k_row_fast_avx2(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums: &[i32],
) -> Option<f32> {
    let ones = _mm256_set1_epi16(1);
    let mut acc_a = _mm256_setzero_ps();
    let mut acc_b = _mm256_setzero_ps();
    let mut b = 0usize;
    while b < blocks {
        let off = b * Q5_K_BLOCK_BYTES;
        // SAFETY: `off + 4 <= row.len()` by the caller's geometry.
        let d = f16_scale_f32(unsafe { scale_word(row.as_ptr(), off) })?;
        let dmin = f16_scale_f32(unsafe { scale_word(row.as_ptr(), off + 2) })?;
        let mut sc = [0u8; Q4_K_SCALE_SIZE];
        // SAFETY: `off + 16 <= row.len()`.
        sc.copy_from_slice(unsafe { row.get_unchecked(off + 4..off + 16) });
        // SAFETY: register arithmetic only; AVX2 held by the caller.
        let (scv, mv) = unsafe { q5_k_scales_vec(&sc) };
        let scf = _mm256_cvtepi32_ps(scv);
        let mf = _mm256_cvtepi32_ps(mv);
        let g0 = b * 8;
        // The block's eight activation scales, one stack vector.
        let mut sarr = [0f32; 8];
        let mut gi = 0usize;
        while gi < 8 {
            sarr[gi] = act_scale_f32(act_scales[g0 + gi]);
            gi += 1;
        }
        // SAFETY: 32-byte unaligned loads of stack/memory the caller sized; AVX2 held.
        let svec = unsafe { _mm256_loadu_ps(sarr.as_ptr()) };
        let coef_a = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), scf), svec);
        let coef_b = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(dmin), mf), svec);
        // The four pair windows: lanes in group order `[g0..g3]` and `[g4..g7]`.
        let qh = row.as_ptr().add(off + Q5_K_QH_OFF);
        let ql = row.as_ptr().add(off + Q5_K_QL_OFF);
        // SAFETY: the block's 128 packed bytes, 32 `qh` bytes and the four 32-lane code windows
        // are in range by the caller's geometry; AVX2 held.
        let (alo, ahi) = unsafe {
            q5_k_pair_lanes(
                ql,
                qh,
                codes.as_ptr().add(g0 * 32),
                codes.as_ptr().add((g0 + 1) * 32),
                0,
                ones,
            )
        };
        let (blo, bhi) = unsafe {
            q5_k_pair_lanes(
                ql.add(32),
                qh,
                codes.as_ptr().add((g0 + 2) * 32),
                codes.as_ptr().add((g0 + 3) * 32),
                1,
                ones,
            )
        };
        let r0 = unsafe { reduce4(alo, ahi, blo, bhi) };
        let (clo, chi) = unsafe {
            q5_k_pair_lanes(
                ql.add(64),
                qh,
                codes.as_ptr().add((g0 + 4) * 32),
                codes.as_ptr().add((g0 + 5) * 32),
                2,
                ones,
            )
        };
        let (dlo, dhi) = unsafe {
            q5_k_pair_lanes(
                ql.add(96),
                qh,
                codes.as_ptr().add((g0 + 6) * 32),
                codes.as_ptr().add((g0 + 7) * 32),
                3,
                ones,
            )
        };
        let r1 = unsafe { reduce4(clo, chi, dlo, dhi) };
        let dots = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
        let dotsf = _mm256_cvtepi32_ps(dots);
        // SAFETY: `xsums.len() >= 8·blocks`, so lanes `g0..g0+8` are in range.
        let xsf = _mm256_cvtepi32_ps(unsafe { _mm256_loadu_si256(xsums.as_ptr().add(g0).cast()) });
        acc_a = _mm256_fmadd_ps(dotsf, coef_a, acc_a);
        acc_b = _mm256_fmadd_ps(xsf, coef_b, acc_b);
        b += 1;
    }
    let mut a = [0f32; 8];
    let mut accs = [0f32; 8];
    // SAFETY: 32-byte stores to stack arrays; AVX2 held by the caller.
    unsafe {
        _mm256_storeu_ps(a.as_mut_ptr(), acc_a);
        _mm256_storeu_ps(accs.as_mut_ptr(), acc_b);
    }
    Some(final_fold_8(&a, &accs))
}

/// One `Q5_K` pair window's two dot lane-vectors: pair `pair`'s 32 packed bytes at `ql` and the
/// block's 32 `qh` bytes at `qh` against the two groups' 32-lane code windows. The nibble and
/// bit-plane assembly is `chart::kcols_q5`'s pair core; this variant returns the `vpmaddwd` lane
/// vectors (two exact pair sums per `i32` lane) instead of reducing them, so a block folds its
/// four pairs through two [`reduce4`] trees.
///
/// # Safety
///
/// `ql` must point at 32 readable bytes, `qh` at 32, each code window at 32 lanes; AVX2 must be
/// present.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q5_k_pair_lanes(
    ql: *const u8,
    qh: *const u8,
    xq_lo: *const i8,
    xq_hi: *const i8,
    pair: usize,
    ones: __m256i,
) -> (__m256i, __m256i) {
    // SAFETY: the caller guarantees the loads' extents and AVX2.
    unsafe {
        let bytes = _mm256_loadu_si256(ql.cast());
        let hbits = _mm256_loadu_si256(qh.cast());
        let nib = _mm256_set1_epi8(0x0F);
        let lo = _mm256_and_si256(bytes, nib);
        let hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nib);
        let one = _mm256_set1_epi8(1);
        let bl = match pair {
            0 => _mm256_and_si256(hbits, one),
            1 => _mm256_and_si256(_mm256_srli_epi16(hbits, 2), one),
            2 => _mm256_and_si256(_mm256_srli_epi16(hbits, 4), one),
            _ => _mm256_and_si256(_mm256_srli_epi16(hbits, 6), one),
        };
        let bh = match pair {
            0 => _mm256_and_si256(_mm256_srli_epi16(hbits, 1), one),
            1 => _mm256_and_si256(_mm256_srli_epi16(hbits, 3), one),
            2 => _mm256_and_si256(_mm256_srli_epi16(hbits, 5), one),
            _ => _mm256_and_si256(_mm256_srli_epi16(hbits, 7), one),
        };
        let q5_lo = _mm256_or_si256(lo, _mm256_slli_epi16(bl, 4));
        let q5_hi = _mm256_or_si256(hi, _mm256_slli_epi16(bh, 4));
        let xl = _mm256_loadu_si256(xq_lo.cast());
        let xh = _mm256_loadu_si256(xq_hi.cast());
        (
            _mm256_madd_epi16(_mm256_maddubs_epi16(q5_lo, xl), ones),
            _mm256_madd_epi16(_mm256_maddubs_epi16(q5_hi, xh), ones),
        )
    }
}

/// The eight 6-bit `(scale, min)` pairs of one K-quant scale field as two `i32` lane vectors in
/// group order: the vector form of [`quant::q4_scale_min`], exact integers either way.
///
/// # Safety
///
/// Register arithmetic only; AVX2 must be present.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q5_k_scales_vec(sc: &[u8; Q4_K_SCALE_SIZE]) -> (__m256i, __m256i) {
    // SAFETY: register arithmetic only; AVX2 held by the caller.
    unsafe {
        let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(sc.as_ptr().cast()));
        let hi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(sc.as_ptr().add(4).cast()));
        let low6 = _mm256_and_si256(lo, _mm256_set1_epi32(63));
        let six = _mm256_srli_epi32(lo, 6);
        let idx = _mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3);
        let six_lo = _mm256_permutevar8x32_epi32(six, idx);
        let sc_hi = _mm256_or_si256(
            _mm256_and_si256(hi, _mm256_set1_epi32(0x0F)),
            _mm256_slli_epi32(six_lo, 4),
        );
        let scv = _mm256_blend_epi32(low6, sc_hi, 0xF0);
        let m_lo = _mm256_and_si256(hi, _mm256_set1_epi32(63));
        let m_hi = _mm256_or_si256(
            _mm256_srli_epi32(hi, 4),
            _mm256_slli_epi32(_mm256_srli_epi32(lo, 6), 4),
        );
        let mv = _mm256_blend_epi32(m_lo, m_hi, 0xF0);
        (scv, mv)
    }
}

/// The portable twin of [`q5_k_row_fast_avx2`]: the same expressions in the same order, scalar —
/// the reference for the twin-identity test and the no-AVX2 path.
fn q5_k_row_fast_portable(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums: &[i32],
) -> Option<f32> {
    let mut acc_a = [0f32; 8];
    let mut acc_b = [0f32; 8];
    let mut b = 0usize;
    while b < blocks {
        let off = b * Q5_K_BLOCK_BYTES;
        let d = f16_scale_f32(u16::from_le_bytes([row[off], row[off + 1]]))?;
        let dmin = f16_scale_f32(u16::from_le_bytes([row[off + 2], row[off + 3]]))?;
        let mut sc = [0u8; Q4_K_SCALE_SIZE];
        sc.copy_from_slice(&row[off + 4..off + 16]);
        let g0 = b * 8;
        let mut p = 0usize;
        while p < 4 {
            let (sl, ml) = quant::q4_k_scale_min(&sc, 2 * p);
            let (sh, mh) = quant::q4_k_scale_min(&sc, 2 * p + 1);
            let lo = g0 + 2 * p;
            let hi = lo + 1;
            let ql = &row[off + Q5_K_QL_OFF + 32 * p..off + Q5_K_QL_OFF + 32 * p + 32];
            let qh = &row[off + Q5_K_QH_OFF..off + Q5_K_QH_OFF + 32];
            let (dl, dh) = q5_k_group_dots_portable(
                ql,
                qh,
                p,
                &codes[lo * 32..lo * 32 + 32],
                &codes[hi * 32..hi * 32 + 32],
            );
            let coef_l = d * f32::from(sl) * act_scale_f32(act_scales[lo]);
            acc_a[lo - g0] = f32::mul_add(dl as f32, coef_l, acc_a[lo - g0]);
            let coef_lb = dmin * f32::from(ml) * act_scale_f32(act_scales[lo]);
            acc_b[lo - g0] = f32::mul_add(xsums[lo] as f32, coef_lb, acc_b[lo - g0]);
            let coef_h = d * f32::from(sh) * act_scale_f32(act_scales[hi]);
            acc_a[hi - g0] = f32::mul_add(dh as f32, coef_h, acc_a[hi - g0]);
            let coef_hb = dmin * f32::from(mh) * act_scale_f32(act_scales[hi]);
            acc_b[hi - g0] = f32::mul_add(xsums[hi] as f32, coef_hb, acc_b[hi - g0]);
            p += 1;
        }
        b += 1;
    }
    Some(final_fold_8(&acc_a, &acc_b))
}

/// The shared final fold of the two 8-lane accumulators: `t[i] = a[i] − b[i]`, then the lane tree
/// `((t0+t1) + (t2+t3)) + ((t4+t5) + (t6+t7))` — the order a 256-bit horizontal sum runs, written
/// out once so both twins call the same function and cannot drift.
#[inline]
#[must_use]
fn final_fold_8(a: &[f32; 8], b: &[f32; 8]) -> f32 {
    let t = [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
        a[6] - b[6],
        a[7] - b[7],
    ];
    let x = [t[0] + t[4], t[1] + t[5], t[2] + t[6], t[3] + t[7]];
    let y = [x[0] + x[1], x[2] + x[3]];
    y[0] + y[1]
}

// ── Q6_K ────────────────────────────────────────────────────────────────────────────────────────

/// One `Q6_K` weight row's bounded-error dot: offset-free super-blocks `w = d·sc·q` (sixteen
/// 16-weight groups per 210-byte block, eight 32-lane activation groups), peregrine's scheme —
/// exact widening integer dots against `codes`, block scales in `f32`. `None` only for a
/// non-finite block scale.
///
/// # Complexity
///
/// `O(blocks)` time, `O(1)` extra space.
pub(crate) fn q6_k_row_fast(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    avx: bool,
) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    if avx && super::avx2() {
        // SAFETY: AVX2 was just detected; the caller checked the family geometry.
        return unsafe { q6_k_row_fast_avx2(row, blocks, codes, act_scales) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx;
    q6_k_row_fast_portable(row, blocks, codes, act_scales)
}

/// AVX2 core of [`q6_k_row_fast`]: per half-block the eight signed 16-lane group dots come from
/// [`q6_k_half_lanes`], the block's eight signed scale bytes pair them into the eight 32-lane
/// activation groups' exact `i32` dots, and the block folds with one lane-wise FMA into
/// accumulator lane `g mod 8` — the expressions and order [`q6_k_row_fast_portable`] runs.
///
/// # Safety
///
/// AVX2 must be present; `row.len() >= blocks·Q6_K_BLOCK_BYTES` and `codes.len() >= QK_K·blocks`
/// lanes, as the facade checks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q6_k_row_fast_avx2(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
) -> Option<f32> {
    let mut acc = _mm256_setzero_ps();
    let mut b = 0usize;
    while b < blocks {
        let off = b * Q6_K_BLOCK_BYTES;
        // SAFETY: `off + Q6_K_BLOCK_BYTES <= row.len()`; the scale word ends the block.
        let d = f16_scale_f32(unsafe { scale_word(row.as_ptr(), off + Q6_K_BLOCK_BYTES - 2) })?;
        let base = row.as_ptr().add(off);
        let g0 = b * 8;
        let mut dots8 = _mm256_setzero_si256();
        let mut n = 0usize;
        while n < 2 {
            // SAFETY: the half-block's 128 packed bytes, 32 `qh` bytes and 128 code lanes are in
            // range by the caller's geometry; AVX2 held.
            let dotsv = unsafe {
                q6_k_half_lanes(
                    base.add(64 * n),
                    base.add(128 + 32 * n),
                    codes.as_ptr().add(b * QK_K + 128 * n),
                )
            };
            // SAFETY: `base + 200 <= row end`; the half's eight signed scale bytes.
            let scv =
                _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(base.add(192 + 8 * n).cast()) });
            // The scales are already in the dots' pair order: `hadd` pairs lanes (2c, 2c+1),
            // exactly the (even, odd) 16-lane dots of activation group 4n+c — exact `i32`.
            let m = _mm256_mullo_epi32(dotsv, scv);
            let h = _mm256_hadd_epi32(m, m);
            let g4 = _mm256_permutevar8x32_epi32(h, _mm256_setr_epi32(0, 1, 4, 5, 0, 1, 4, 5));
            if n == 0 {
                dots8 = _mm256_castsi128_si256(_mm256_castsi256_si128(g4));
            } else {
                dots8 = _mm256_inserti128_si256(dots8, _mm256_castsi256_si128(g4), 1);
            }
            n += 1;
        }
        let dotsf = _mm256_cvtepi32_ps(dots8);
        let mut sarr = [0f32; 8];
        let mut gi = 0usize;
        while gi < 8 {
            sarr[gi] = act_scale_f32(act_scales[g0 + gi]);
            gi += 1;
        }
        // SAFETY: 32-byte unaligned load; AVX2 held.
        let coef = _mm256_mul_ps(_mm256_set1_ps(d), unsafe { _mm256_loadu_ps(sarr.as_ptr()) });
        acc = _mm256_fmadd_ps(dotsf, coef, acc);
        b += 1;
    }
    let mut a = [0f32; 8];
    // SAFETY: 32-byte store to a stack array; AVX2 held by the caller.
    unsafe { _mm256_storeu_ps(a.as_mut_ptr(), acc) };
    Some(final_fold_8_single(&a))
}

/// One `Q6_K` half-block's eight signed 16-lane group dots as one `i32` lane vector in group
/// order — `x86::q6_k_half_dots` without the store, so the caller pairs the dots with the
/// block's scale bytes in the register domain. Every lane is an exact `i32` pair sum (`q ≤ 32`,
/// `|x| ≤ 127`, `2·32·127 < 2^15`).
///
/// # Safety
///
/// `ql` must point at 64 readable bytes, `qh` at 32, `xq` at 128 lanes; AVX2 must be present.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_k_half_lanes(ql: *const u8, qh: *const u8, xq: *const i8) -> __m256i {
    // SAFETY: the caller guarantees the loads' extents and AVX2.
    unsafe {
        let a = _mm256_loadu_si256(ql.cast());
        let b = _mm256_loadu_si256(ql.add(32).cast());
        let h = _mm256_loadu_si256(qh.cast());
        let nib = _mm256_set1_epi8(0x0F);
        let two = _mm256_set1_epi8(0x03);
        let bias = _mm256_set1_epi8(32);
        let al = _mm256_and_si256(a, nib);
        let bl = _mm256_and_si256(b, nib);
        let ah = _mm256_and_si256(_mm256_srli_epi16(a, 4), nib);
        let bh = _mm256_and_si256(_mm256_srli_epi16(b, 4), nib);
        let h0 = _mm256_and_si256(h, two);
        let h1 = _mm256_and_si256(_mm256_srli_epi16(h, 2), two);
        let h2 = _mm256_and_si256(_mm256_srli_epi16(h, 4), two);
        let h3 = _mm256_and_si256(_mm256_srli_epi16(h, 6), two);
        let q1 = _mm256_sub_epi8(_mm256_or_si256(al, _mm256_slli_epi16(h0, 4)), bias);
        let q2 = _mm256_sub_epi8(_mm256_or_si256(bl, _mm256_slli_epi16(h1, 4)), bias);
        let q3 = _mm256_sub_epi8(_mm256_or_si256(ah, _mm256_slli_epi16(h2, 4)), bias);
        let q4 = _mm256_sub_epi8(_mm256_or_si256(bh, _mm256_slli_epi16(h3, 4)), bias);
        let x0 = _mm256_loadu_si256(xq.cast());
        let x1 = _mm256_loadu_si256(xq.add(32).cast());
        let x2 = _mm256_loadu_si256(xq.add(64).cast());
        let x3 = _mm256_loadu_si256(xq.add(96).cast());
        let hs = _mm256_hadd_epi32(
            _mm256_hadd_epi32(dot32_lanes(q1, x0), dot32_lanes(q2, x1)),
            _mm256_hadd_epi32(dot32_lanes(q3, x2), dot32_lanes(q4, x3)),
        );
        _mm256_permutevar8x32_epi32(hs, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
    }
}

/// The portable twin of [`q6_k_row_fast_avx2`]: the same expressions in the same order, scalar —
/// the reference for the twin-identity test and the no-AVX2 path.
fn q6_k_row_fast_portable(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
) -> Option<f32> {
    let mut acc = [0f32; 8];
    let mut b = 0usize;
    while b < blocks {
        let off = b * Q6_K_BLOCK_BYTES;
        let blk = &row[off..off + Q6_K_BLOCK_BYTES];
        let d = f16_scale_f32(u16::from_le_bytes([
            blk[Q6_K_BLOCK_BYTES - 2],
            blk[Q6_K_BLOCK_BYTES - 1],
        ]))?;
        let block_codes = quant::q6_k_codes(blk).ok()?;
        let g0 = b * 8;
        let mut n = 0usize;
        while n < 2 {
            let mut c = 0usize;
            while c < 4 {
                let g = g0 + 4 * n + c;
                let mut dot_a = 0i32;
                let mut dot_b = 0i32;
                let mut l = 0usize;
                while l < 16 {
                    dot_a +=
                        i32::from(block_codes[128 * n + 32 * c + l]) * i32::from(codes[g * 32 + l]);
                    dot_b += i32::from(block_codes[128 * n + 32 * c + 16 + l])
                        * i32::from(codes[g * 32 + 16 + l]);
                    l += 1;
                }
                let sc_lo = i32::from(blk[192 + 8 * n + 2 * c].cast_signed());
                let sc_hi = i32::from(blk[192 + 8 * n + 2 * c + 1].cast_signed());
                let gdot = sc_lo * dot_a + sc_hi * dot_b;
                acc[g - g0] =
                    f32::mul_add(gdot as f32, d * act_scale_f32(act_scales[g]), acc[g - g0]);
                c += 1;
            }
            n += 1;
        }
        b += 1;
    }
    Some(final_fold_8_single(&acc))
}

/// The shared final fold of one 8-lane accumulator: `((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7))` —
/// the order a 256-bit horizontal sum runs, written out once so both twins call the same
/// function and cannot drift.
#[inline]
#[must_use]
fn final_fold_8_single(a: &[f32; 8]) -> f32 {
    let x = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
    let y = [x[0] + x[1], x[2] + x[3]];
    y[0] + y[1]
}

// ── Q8_0 ────────────────────────────────────────────────────────────────────────────────────────

/// One `Q8_0` weight row's bounded-error dot: pure `w = d·q` blocks (32 signed codes per 34-byte
/// block), peregrine's scheme — exact widening integer dots against `codes`, block scales in
/// `f32`. `None` only for a non-finite block scale.
///
/// # Complexity
///
/// `O(blocks)` time, `O(1)` extra space.
pub(crate) fn q8_0_row_fast(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    avx: bool,
) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    if avx && super::avx2() {
        // SAFETY: AVX2 was just detected; the caller checked the family geometry.
        return unsafe { q8_0_row_fast_avx2(row, blocks, codes, act_scales) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx;
    q8_0_row_fast_portable(row, blocks, codes, act_scales)
}

/// AVX2 core of [`q8_0_row_fast`], peregrine `row_dot_q4_avx2`'s pair shape: the two blocks'
/// exact `i32` dots reduce through one `hadd` tree per pair, the combined `(d·s)` coefficients
/// spread to two accumulator lanes (even/odd blocks), and each pair folds with one FMA; the
/// lane order's horizontal reduce comes once at the end, then the odd tail block — the
/// expressions and order [`q8_0_row_fast_portable`] runs.
///
/// # Safety
///
/// AVX2 must be present; `row.len() >= blocks·Q8_0_BLOCK_BYTES` and
/// `codes.len() >= 32·blocks` lanes, as the facade checks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8_0_row_fast_avx2(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
) -> Option<f32> {
    let mut acc = _mm256_setzero_ps();
    let pairs = blocks / 2;
    let mut b2 = 0usize;
    while b2 < pairs {
        let b = 2 * b2;
        let off = b * Q8_0_BLOCK_BYTES;
        // SAFETY: `off + 2·Q8_0_BLOCK_BYTES <= row.len()` by the caller's geometry.
        let d0 = f16_scale_f32(unsafe { scale_word(row.as_ptr(), off) })?;
        let d1 = f16_scale_f32(unsafe { scale_word(row.as_ptr(), off + Q8_0_BLOCK_BYTES) })?;
        // SAFETY: the two blocks' 32 code bytes and the pair's 64 code lanes are in range;
        // AVX2 held.
        let c0 = _mm256_loadu_si256(row.as_ptr().add(off + 2).cast());
        let c1 = _mm256_loadu_si256(row.as_ptr().add(off + Q8_0_BLOCK_BYTES + 2).cast());
        let x0 = _mm256_loadu_si256(codes.as_ptr().add(b * 32).cast());
        let x1 = _mm256_loadu_si256(codes.as_ptr().add(b * 32 + 32).cast());
        let x = _mm256_hadd_epi32(dot32_lanes(c0, x0), dot32_lanes(c1, x1));
        let h = _mm256_hadd_epi32(x, x);
        let s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        let dotsf = _mm256_cvtepi32_ps(_mm256_castsi128_si256(s));
        let c0f = d0 * act_scale_f32(act_scales[b]);
        let c1f = d1 * act_scale_f32(act_scales[b + 1]);
        // Lane 0 carries the even block, lane 1 the odd one; the duplicated dot lanes of `s`
        // multiply zero here and never enter the accumulator.
        let dv = _mm256_set_ps(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, c1f, c0f);
        acc = _mm256_fmadd_ps(dotsf, dv, acc);
        b2 += 1;
    }
    // The lane order's horizontal reduce, then the odd tail block folds after it.
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut acc_f = _mm_cvtss_f32(s1);
    if blocks % 2 == 1 {
        let b = 2 * pairs;
        let off = b * Q8_0_BLOCK_BYTES;
        // SAFETY: `off + 2 <= row.len()`.
        let d = f16_scale_f32(unsafe { scale_word(row.as_ptr(), off) })?;
        // SAFETY: the tail block's code bytes and lanes are in range; AVX2 held.
        let dot = unsafe {
            dot32_ptr_vnni(
                row.as_ptr().add(off + 2),
                codes.as_ptr().add(b * 32),
                x86::avxvnni(),
            )
        };
        acc_f = f32::mul_add(dot as f32, d * act_scale_f32(act_scales[b]), acc_f);
    }
    Some(acc_f)
}

/// The portable twin of [`q8_0_row_fast_avx2`]: the same expressions in the same order, scalar —
/// the reference for the twin-identity test and the no-AVX2 path.
fn q8_0_row_fast_portable(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
) -> Option<f32> {
    let mut acc_e = 0f32;
    let mut acc_o = 0f32;
    let pairs = blocks / 2;
    let mut b2 = 0usize;
    while b2 < pairs {
        let b = 2 * b2;
        let off = b * Q8_0_BLOCK_BYTES;
        let d0 = f16_scale_f32(u16::from_le_bytes([row[off], row[off + 1]]))?;
        let d1 = f16_scale_f32(u16::from_le_bytes([
            row[off + Q8_0_BLOCK_BYTES],
            row[off + Q8_0_BLOCK_BYTES + 1],
        ]))?;
        let dot0 = portable_u8_i8_dot(&row[off + 2..off + 2 + 32], &codes[b * 32..b * 32 + 32]);
        let dot1 = portable_u8_i8_dot(
            &row[off + Q8_0_BLOCK_BYTES + 2..off + Q8_0_BLOCK_BYTES + 2 + 32],
            &codes[b * 32 + 32..b * 32 + 64],
        );
        acc_e = f32::mul_add(dot0 as f32, d0 * act_scale_f32(act_scales[b]), acc_e);
        acc_o = f32::mul_add(dot1 as f32, d1 * act_scale_f32(act_scales[b + 1]), acc_o);
        b2 += 1;
    }
    let mut acc_f = acc_e + acc_o;
    if blocks % 2 == 1 {
        let b = 2 * pairs;
        let off = b * Q8_0_BLOCK_BYTES;
        let d = f16_scale_f32(u16::from_le_bytes([row[off], row[off + 1]]))?;
        let dot = portable_u8_i8_dot(&row[off + 2..off + 2 + 32], &codes[b * 32..b * 32 + 32]);
        acc_f = f32::mul_add(dot as f32, d * act_scale_f32(act_scales[b]), acc_f);
    }
    Some(acc_f)
}

// ── Q2_K ────────────────────────────────────────────────────────────────────────────────────────

/// The per-16-lane activation sums the `Q2_K` affine groups need: the `ActPlan` carries sums per
/// 32 lanes, and each 16-weight group's `− dmin·m·Σx` term wants the half. Computed once per
/// call, O(n) — no second activation format, a derived view of the same codes.
#[must_use]
fn xsums_16(codes: &[i8]) -> Vec<i32> {
    codes
        .chunks(16)
        .map(|c| c.iter().fold(0i32, |a, &v| a + i32::from(v)))
        .collect()
}

/// One `Q2_K` weight row's bounded-error dot: affine super-blocks `w = d·sc·r − dmin·m` (sixteen
/// 16-weight groups per 84-byte block, two-bit codes), peregrine's scheme with the weights
/// lookup-style — each 32-byte window's four 2-bit planes unpack to byte lanes and fold through
/// one `vpmaddubsw`/`vpmaddwd` pass per 32 weights, so the time follows the bytes. Exact
/// widening integer dots against `codes`, block scales in `f32`, the `f32` accumulator in group
/// order. `None` only for a non-finite block scale.
///
/// Accepted on its measured number (see the bench): the 2-bit unpack costs more instructions per
/// weight than the nibble faces, so in-cache it need not beat `Q4_K` per weight even though its
/// row bytes per weight are the family's smallest.
///
/// # Complexity
///
/// `O(blocks)` time plus one `O(n_in)` pass for [`xsums_16`]; `O(n_in/16)` extra space.
pub(crate) fn q2_k_row_fast(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums16: &[i32],
    avx: bool,
) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    if avx && super::avx2() {
        // SAFETY: AVX2 was just detected; the caller checked the family geometry.
        return unsafe { q2_k_row_fast_avx2(row, blocks, codes, act_scales, xsums16) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx;
    q2_k_row_fast_portable(row, blocks, codes, act_scales, xsums16)
}

/// AVX2 core of [`q2_k_row_fast`]: the whole block loop is one `#[target_feature(enable =
/// "avx2")]` body; per 32-byte window the four 2-bit planes interleave into four 32-lane code
/// vectors, each folded by `maddubs`+`maddwd` against the activation, the two 16-lane group dots
/// reduced with [`hsum128`]s, and both groups' affine terms folded scalar into the one `f32`
/// accumulator in group order — the expressions and order [`q2_k_row_fast_portable`] runs.
///
/// # Safety
///
/// AVX2 must be present; `row.len() >= blocks·Q2_K_BLOCK_BYTES`, `codes.len() >= QK_K·blocks`
/// lanes, `act_scales.len() >= 8·blocks`, `xsums16.len() == 16·blocks`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q2_k_row_fast_avx2(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums16: &[i32],
) -> Option<f32> {
    let ones = _mm256_set1_epi16(1);
    let two = _mm256_set1_epi8(0x03);
    let mut acc = 0f32;
    let mut b = 0usize;
    while b < blocks {
        let off = b * Q2_K_BLOCK_BYTES;
        // SAFETY: `off + Q2_K_BLOCK_BYTES <= row.len()`; the scale words end the block.
        let d = f16_scale_f32(unsafe { scale_word(row.as_ptr(), off + 80) })?;
        let dmin = f16_scale_f32(unsafe { scale_word(row.as_ptr(), off + 82) })?;
        let mut sc = [0u8; 16];
        // SAFETY: `off + 16 <= row.len()`.
        sc.copy_from_slice(unsafe { row.get_unchecked(off..off + 16) });
        let base = row.as_ptr().add(off);
        // The four 2-bit planes of the block's 64 qs bytes; plane `s` holds, for both 32-byte
        // halves, the weight run of shift `s` — 32 lanes = two 16-weight groups per half.
        let bytes = unsafe { _mm256_loadu_si256(base.add(16).cast()) };
        let planes = [
            _mm256_and_si256(bytes, two),
            _mm256_and_si256(_mm256_srli_epi16(bytes, 2), two),
            _mm256_and_si256(_mm256_srli_epi16(bytes, 4), two),
            _mm256_and_si256(_mm256_srli_epi16(bytes, 6), two),
        ];
        // SAFETY: the second half's 32 qs bytes are in range; AVX2 held.
        let bytes2 = unsafe { _mm256_loadu_si256(base.add(48).cast()) };
        let planes2 = [
            _mm256_and_si256(bytes2, two),
            _mm256_and_si256(_mm256_srli_epi16(bytes2, 2), two),
            _mm256_and_si256(_mm256_srli_epi16(bytes2, 4), two),
            _mm256_and_si256(_mm256_srli_epi16(bytes2, 6), two),
        ];
        // `quant::q2_k_codes`' weight order, shift-major: group `8h + 2s + plane` is plane
        // `s` of half `h`. The folds run in that order — the order the portable twin runs.
        let mut s = 0usize;
        while s < 4 {
            let mut h = 0usize;
            while h < 2 {
                let planes_h = if h == 0 { &planes } else { &planes2 };
                // SAFETY: the two groups' 32-lane code window is in range; AVX2 held.
                let x = unsafe {
                    _mm256_loadu_si256(codes.as_ptr().add(16 * (b * 16 + h * 8 + s * 2)).cast())
                };
                let m2 = _mm256_madd_epi16(_mm256_maddubs_epi16(planes_h[s], x), ones);
                let dot_a = unsafe { hsum128(_mm256_castsi256_si128(m2)) };
                let dot_b = unsafe { hsum128(_mm256_extracti128_si256(m2, 1)) };
                let ga = b * 16 + h * 8 + s * 2;
                let sact = act_scale_f32(act_scales[ga / 2]);
                let scb = sc[ga - b * 16];
                let coef_a = d * f32::from(scb & 0xF) * sact;
                acc = f32::mul_add(dot_a as f32, coef_a, acc);
                let coef_b = -(dmin * f32::from(scb >> 4) * sact);
                acc = f32::mul_add(xsums16[ga] as f32, coef_b, acc);
                let scb2 = sc[ga - b * 16 + 1];
                let coef_a2 = d * f32::from(scb2 & 0xF) * sact;
                acc = f32::mul_add(dot_b as f32, coef_a2, acc);
                let coef_b2 = -(dmin * f32::from(scb2 >> 4) * sact);
                acc = f32::mul_add(xsums16[ga + 1] as f32, coef_b2, acc);
                h += 1;
            }
            s += 1;
        }
        b += 1;
    }
    Some(acc)
}

/// The portable twin of [`q2_k_row_fast_avx2`]: the same expressions in the same order, scalar —
/// the reference for the twin-identity test and the no-AVX2 path.
fn q2_k_row_fast_portable(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums16: &[i32],
) -> Option<f32> {
    let mut acc = 0f32;
    let mut b = 0usize;
    while b < blocks {
        let off = b * Q2_K_BLOCK_BYTES;
        let d = f16_scale_f32(u16::from_le_bytes([row[off + 80], row[off + 81]]))?;
        let dmin = f16_scale_f32(u16::from_le_bytes([row[off + 82], row[off + 83]]))?;
        let sc = &row[off..off + 16];
        let qs = &row[off + 16..off + 80];
        // `quant::q2_k_codes`' weight order, shift-major: group `8h + 2s + plane` is plane `s`
        // of half `h` — bytes `qs[32h + 16·plane + l]`, all shifted by `2s`.
        let mut s = 0usize;
        while s < 4 {
            let mut h = 0usize;
            while h < 2 {
                let mut plane = 0usize;
                while plane < 2 {
                    let gl = h * 8 + s * 2 + plane;
                    let g = b * 16 + gl;
                    let mut dot = 0i32;
                    let mut l = 0usize;
                    while l < 16 {
                        let r = i32::from((qs[32 * h + 16 * plane + l] >> (2 * s)) & 3);
                        dot += r * i32::from(codes[g * 16 + l]);
                        l += 1;
                    }
                    let sact = act_scale_f32(act_scales[g / 2]);
                    let scb = sc[gl];
                    let coef_a = d * f32::from(scb & 0xF) * sact;
                    acc = f32::mul_add(dot as f32, coef_a, acc);
                    let coef_b = -(dmin * f32::from(scb >> 4) * sact);
                    acc = f32::mul_add(xsums16[g] as f32, coef_b, acc);
                    plane += 1;
                }
                h += 1;
            }
            s += 1;
        }
        b += 1;
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::float_cmp,
        reason = "test-only fixture arithmetic on bounded small values; the float equalities are \
                  the twin-identity assertion; not extracted"
    )]

    use super::*;
    use crate::engine::chart::QuantAct;
    use crate::engine::chart_native::{build_act_plan, ActPlan};

    /// The local `Q5_K` type id cannot drift from the serving facade's: the facade is the
    /// family's id authority. The `Q6_K`/`Q8_0`/`Q2_K` arms name `format::quant` directly, so
    /// they cannot drift at all.
    #[test]
    fn q5_k_type_id_matches_the_facade() {
        assert_eq!(GGML_TYPE_Q5_K, crate::engine::chart_native::GGML_TYPE_Q5_K);
    }

    /// xorshift64: the deterministic stream the chart's own fixtures use.
    fn next_rand(state: &mut u64) -> u64 {
        let mut s = *state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *state = s;
        s
    }

    /// `n` small Q32.32 activations in `[-2048, 2047]` (the chart fixtures' convention).
    fn random_x(n: usize, seed: u64) -> Vec<i64> {
        let mut state = seed;
        let mut x = Vec::with_capacity(n);
        while x.len() < n {
            x.push((next_rand(&mut state) % 4096) as i64 - 2048);
        }
        x
    }

    /// `(weights per block, bytes per block)` of the four served families.
    fn geom(ty: u32) -> (usize, usize) {
        match ty {
            quant::GGML_TYPE_Q8_0 => (32, Q8_0_BLOCK_BYTES),
            quant::GGML_TYPE_Q2_K => (QK_K, Q2_K_BLOCK_BYTES),
            GGML_TYPE_Q5_K => (QK_K, Q5_K_BLOCK_BYTES),
            _ => (QK_K, Q6_K_BLOCK_BYTES),
        }
    }

    /// One well-formed random row of `ty`: random block bytes with every block's `f16` scale
    /// words overwritten (`d`, `dmin`), so codes and packed scales are random but every scale is
    /// finite.
    fn rand_row(ty: u32, n_in: usize, d: u16, dmin: u16, seed: u64) -> Vec<u8> {
        let (qk, bb) = geom(ty);
        let blocks = n_in / qk;
        let mut raw = vec![0u8; blocks * bb];
        let mut state = seed;
        let mut i = 0usize;
        while i < raw.len() {
            raw[i] = (next_rand(&mut state) & 0xff) as u8;
            i += 1;
        }
        let mut blk = 0usize;
        while blk < blocks {
            let o = blk * bb;
            match ty {
                quant::GGML_TYPE_Q8_0 => raw[o..o + 2].copy_from_slice(&d.to_le_bytes()),
                GGML_TYPE_Q5_K => {
                    raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                    raw[o + 2..o + 4].copy_from_slice(&dmin.to_le_bytes());
                }
                quant::GGML_TYPE_Q6_K => {
                    let off = o + bb - 2;
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                }
                _ => {
                    raw[o + 80..o + 82].copy_from_slice(&d.to_le_bytes());
                    raw[o + 82..o + 84].copy_from_slice(&dmin.to_le_bytes());
                }
            }
            blk += 1;
        }
        raw
    }

    /// The row's dequantised weights in `f64` — the file's own decode, exact: `Q8_0`
    /// `d·code`, `Q5_K` `d·sc·q − dmin·m`, `Q6_K` `d·sc·code`, `Q2_K` `d·sc·r − dmin·m`.
    fn dequant_ref(ty: u32, row: &[u8]) -> Vec<f64> {
        let (qk, bb) = geom(ty);
        let blocks = row.len() / bb;
        let n = blocks * qk;
        let mut w = vec![0f64; n];
        match ty {
            quant::GGML_TYPE_Q8_0 => {
                let mut blk = 0usize;
                while blk < blocks {
                    let o = blk * bb;
                    let d = f64::from(
                        f16_scale_f32(u16::from_le_bytes([row[o], row[o + 1]]))
                            .expect("finite fixture scale"),
                    );
                    let mut l = 0usize;
                    while l < 32 {
                        w[32 * blk + l] = d * f64::from(i8::from_le_bytes([row[o + 2 + l]]));
                        l += 1;
                    }
                    blk += 1;
                }
            }
            GGML_TYPE_Q5_K => {
                let mut blk = 0usize;
                while blk < blocks {
                    let o = blk * bb;
                    let d = f64::from(
                        f16_scale_f32(u16::from_le_bytes([row[o], row[o + 1]]))
                            .expect("finite fixture scale"),
                    );
                    let dmin = f64::from(
                        f16_scale_f32(u16::from_le_bytes([row[o + 2], row[o + 3]]))
                            .expect("finite fixture scale"),
                    );
                    let mut sc = [0u8; Q4_K_SCALE_SIZE];
                    sc.copy_from_slice(&row[o + 4..o + 16]);
                    let qh = &row[o + Q5_K_QH_OFF..o + Q5_K_QH_OFF + 32];
                    let ql = &row[o + Q5_K_QL_OFF..o + Q5_K_QL_OFF + 128];
                    let mut p = 0usize;
                    while p < 4 {
                        let mut l = 0usize;
                        while l < 32 {
                            let q_lo =
                                i64::from((ql[32 * p + l] & 0xF) | (((qh[l] >> (2 * p)) & 1) << 4));
                            let q_hi = i64::from(
                                (ql[32 * p + l] >> 4) | (((qh[l] >> (2 * p + 1)) & 1) << 4),
                            );
                            let (sl, ml) = quant::q4_k_scale_min(&sc, 2 * p);
                            let (sh, mh) = quant::q4_k_scale_min(&sc, 2 * p + 1);
                            w[256 * blk + 64 * p + l] =
                                d * f64::from(sl) * q_lo as f64 - dmin * f64::from(ml);
                            w[256 * blk + 64 * p + 32 + l] =
                                d * f64::from(sh) * q_hi as f64 - dmin * f64::from(mh);
                            l += 1;
                        }
                        p += 1;
                    }
                    blk += 1;
                }
            }
            quant::GGML_TYPE_Q6_K => {
                let mut blk = 0usize;
                while blk < blocks {
                    let o = blk * Q6_K_BLOCK_BYTES;
                    let d = f64::from(
                        f16_scale_f32(u16::from_le_bytes([
                            row[o + Q6_K_BLOCK_BYTES - 2],
                            row[o + Q6_K_BLOCK_BYTES - 1],
                        ]))
                        .expect("finite fixture scale"),
                    );
                    let one = &row[o..o + Q6_K_BLOCK_BYTES];
                    let codes = quant::q6_k_codes(one).expect("well-formed block");
                    let scales = quant::q6_k_scales(one).expect("well-formed block");
                    let mut j = 0usize;
                    while j < QK_K {
                        w[QK_K * blk + j] = d * f64::from(scales[j / 16]) * f64::from(codes[j]);
                        j += 1;
                    }
                    blk += 1;
                }
            }
            _ => {
                let mut blk = 0usize;
                while blk < blocks {
                    let o = blk * bb;
                    let d = f64::from(
                        f16_scale_f32(u16::from_le_bytes([row[o + 80], row[o + 81]]))
                            .expect("finite fixture scale"),
                    );
                    let dmin = f64::from(
                        f16_scale_f32(u16::from_le_bytes([row[o + 82], row[o + 83]]))
                            .expect("finite fixture scale"),
                    );
                    // `quant::q2_k_codes`' weight order, shift-major (see the portable twin).
                    let mut s = 0usize;
                    while s < 4 {
                        let mut h = 0usize;
                        while h < 2 {
                            let mut plane = 0usize;
                            while plane < 2 {
                                let gl = h * 8 + s * 2 + plane;
                                let mut l = 0usize;
                                while l < 16 {
                                    let y = QK_K * blk + 16 * gl + l;
                                    let r = i64::from(
                                        (row[o + 16 + 32 * h + 16 * plane + l] >> (2 * s)) & 3,
                                    );
                                    let scb = row[o + gl];
                                    w[y] = d * f64::from(scb & 0xF) * r as f64
                                        - dmin * f64::from(scb >> 4);
                                    l += 1;
                                }
                                plane += 1;
                            }
                            h += 1;
                        }
                        s += 1;
                    }
                    blk += 1;
                }
            }
        }
        w
    }

    /// The per-format harness: for both real Qwen4 shapes (512 and 2048 wide), 256 random rows —
    /// each checked against the `f64` reference dot and the exact plan kernel inside the stated
    /// bound, and the portable twin asserted bit-identical to the AVX2 one. Prints the maxima.
    ///
    /// `fast` is the format's kernel (the twin flag last); `exact` is the exact `q8act` kernel on
    /// the same bytes, returning the `i128` accumulator in units of `2^-64·(Q32.32)²`.
    fn check_format(
        name: &str,
        ty: u32,
        fast: &dyn Fn(&[u8], usize, &[i8], &[i64], &[i32], bool) -> Option<f32>,
        exact: &dyn Fn(&[u8], usize, &ActPlan, &QuantAct) -> Option<i128>,
        seed: u64,
    ) {
        let (qk, _bb) = geom(ty);
        let mut worst_ref = 0f64;
        let mut worst_ratio = 0f64;
        let mut worst_exact = 0f64;
        let mut worst_kernel_gap = 0f64;
        let mut rows = 0usize;
        for n_in in [512usize, 2048] {
            let blocks = n_in / qk;
            let x = random_x(n_in, seed ^ (n_in as u64));
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 * F64_Q32_32).collect();
            let plan = build_act_plan(&xf).expect("chart fixtures quantize");
            let q = QuantAct::from_parts(plan.act_scales.clone(), plan.codes.clone());
            for r in 0..256usize {
                let raw = rand_row(ty, n_in, 0x3800, 0x3400, seed ^ (r as u64));
                let w = dequant_ref(ty, &raw);
                let mut ref_dot = 0f64;
                let mut bound = 0f64;
                let mut j = 0usize;
                while j < n_in {
                    ref_dot += w[j] * xf[j];
                    let s = plan.act_scales[j / 32] as f64 * F64_Q32_32;
                    bound += w[j].abs() * s / 2.0;
                    j += 1;
                }
                bound += (bound + 1.0) * 2f64.powi(-32) + 1e-6;
                let fv = fast(
                    &raw,
                    blocks,
                    &plan.codes,
                    &plan.act_scales,
                    &plan.xsums,
                    true,
                )
                .expect("finite fixture scales");
                let fp = fast(
                    &raw,
                    blocks,
                    &plan.codes,
                    &plan.act_scales,
                    &plan.xsums,
                    false,
                )
                .expect("finite fixture scales");
                assert_eq!(
                    fv.to_bits(),
                    fp.to_bits(),
                    "{name} row {r} @ {n_in}: the portable twin must be bit-identical to AVX2"
                );
                let ex128 = exact(&raw, blocks, &plan, &q).expect("finite fixture scales");
                let ex_real = ex128 as f64 * 2f64.powi(-64);
                let e_ref = (f64::from(fv) - ref_dot).abs();
                let e_exact = (ex_real - ref_dot).abs();
                let e_gap = (f64::from(fv) - ex_real).abs();
                assert!(
                    e_ref <= bound,
                    "{name} row {r} @ {n_in}: fast {fv} outside the bound {bound} of the f64 \
                     reference {ref_dot}"
                );
                assert!(
                    e_exact <= bound,
                    "{name} row {r} @ {n_in}: exact {ex_real} outside the bound {bound} of the \
                     f64 reference {ref_dot}"
                );
                assert!(
                    e_gap <= bound,
                    "{name} row {r} @ {n_in}: fast {fv} and exact {ex_real} disagree past the \
                     bound {bound}"
                );
                worst_ref = worst_ref.max(e_ref);
                worst_ratio = worst_ratio.max(e_ref / bound);
                worst_exact = worst_exact.max(e_exact);
                worst_kernel_gap = worst_kernel_gap.max(e_gap);
                rows += 1;
            }
        }
        println!(
            "{name}: {rows} rows inside the bound; max |fast − f64 ref| = {worst_ref:.3e} \
             (worst {:.2}% of bound), max |exact − ref| = {worst_exact:.3e}, max |fast − exact| = \
             {worst_kernel_gap:.3e}, twin mismatches 0",
            worst_ratio * 100.0
        );
    }

    /// `Q5_K` fast rows: 512 random rows at the two real Qwen4 shapes, inside the bound against
    /// the `f64` reference and the exact kernel, twin bit-identical.
    #[test]
    fn q5_k_fast_rows_serve_within_bound() {
        check_format(
            "q5_k",
            GGML_TYPE_Q5_K,
            &|row, blocks, codes, act_scales, xsums, avx| {
                q5_k_row_fast(row, blocks, codes, act_scales, xsums, avx)
            },
            &|row, blocks, plan, q| {
                crate::engine::chart::kcols_q5::q8act_q5_k_row_fast(
                    row,
                    blocks,
                    q,
                    &plan.xsums,
                    true,
                )
            },
            0x5e37_79b9_7f4a_7c15,
        );
    }

    /// `Q6_K` fast rows: the same bound, exactness and twin contract at both shapes.
    #[test]
    fn q6_k_fast_rows_serve_within_bound() {
        check_format(
            "q6_k",
            quant::GGML_TYPE_Q6_K,
            &|row, blocks, codes, act_scales, _xsums, avx| {
                q6_k_row_fast(row, blocks, codes, act_scales, avx)
            },
            &|row, blocks, _plan, q| {
                crate::engine::chart::q8act_q6_k_row_fast(row, blocks, q, true)
            },
            0x6a09_e667_f3bc_c908,
        );
    }

    /// `Q8_0` fast rows: the same bound, exactness and twin contract at both shapes.
    #[test]
    fn q8_0_fast_rows_serve_within_bound() {
        check_format(
            "q8_0",
            quant::GGML_TYPE_Q8_0,
            &|row, blocks, codes, act_scales, _xsums, avx| {
                q8_0_row_fast(row, blocks, codes, act_scales, avx)
            },
            &|row, blocks, _plan, q| {
                crate::engine::chart::q8act_q8_0_row_fast(row, blocks, q, true)
            },
            0xbb67_ae85_84ca_a73b,
        );
    }

    /// `Q2_K` fast rows: the same bound, exactness and twin contract at both shapes, the lookup
    /// form accepted on its measured number.
    #[test]
    fn q2_k_fast_rows_serve_within_bound() {
        check_format(
            "q2_k",
            quant::GGML_TYPE_Q2_K,
            &|row, blocks, codes, act_scales, xsums, avx| {
                let xs16 = xsums_16(codes);
                let _ = xsums;
                q2_k_row_fast(row, blocks, codes, act_scales, &xs16, avx)
            },
            &|row, blocks, plan, q| {
                let n_in = blocks * QK_K;
                let xabs = plan
                    .codes
                    .iter()
                    .fold(0i128, |a, &c| a.max(i128::from(i32::from(c).abs())));
                crate::engine::chart::q8act_q2_k_row(row, n_in, q, xabs)
            },
            0x428a_2f98_d728_ae22,
        );
    }

    // ── END OF PER-FORMAT TESTS ──
}
