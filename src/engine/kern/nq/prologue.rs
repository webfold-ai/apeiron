//! Zero-allocation thread-local scratch and L1-tiled fused Q8 prologue for single-column decode.
//!
//! Combines `s_pre` scaling, per-group `absmax`, power-of-two quantization, `codes` emission,
//! group code summation (eliminating the `ones` vector and `code_select_avx2` sum pass) and
//! `LutEntry` generation into one L1-resident pass over 1,024-element (`NQ_ACT_GROUP`) tiles,
//! reusing retained scratch buffers across projections so steady-state decode performs zero
//! internal heap allocations or zero-fills.
//!
//! Exactness: every emitted `codes`, `scales`, `shift_vecs`, `lut`, `e_min`, `sum`, `group` and
//! output word equals `mul_q32` + `nq_act` + `CodeTerms::with_lut` bit for bit (`tested` in
//! `nq::tests::fused_prologue_equals_code_terms_with_lut`).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256i, _mm256_add_epi16, _mm256_add_epi64, _mm256_and_si256, _mm256_blendv_epi8,
    _mm256_castsi256_si128, _mm256_cmpgt_epi64, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_movemask_epi8, _mm256_or_si256, _mm256_permute4x64_epi64, _mm256_set1_epi64x,
    _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srlv_epi64,
    _mm256_storeu_si256, _mm256_sub_epi64, _mm256_xor_si256, _mm_cvtsi128_si32, _mm_or_si128,
    _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128, _mm_unpackhi_epi64, _mm_unpacklo_epi64,
};

#[cfg(target_arch = "x86_64")]
use super::code::{code_select_avx2, code_select_rows_avx2};
use super::code::{code_select_twin, uniform_group, NQ_ACT_GROUP, NQ_ROW_BLOCK};
#[cfg(target_arch = "x86_64")]
use super::lut::{code_select_32rows_entries_avx2, code_select_64rows_entries_avx2};
use super::lut::{pair_enabled, repack_enabled, LutEntry, RepackedPlane, NQ_LUT_ROWS};
use super::pooled::project_scaled;
use super::{NqError, NqLinear};
use crate::engine::chart::pool::Pool;
use crate::engine::kern::pow2::act_scale;
use crate::engine::num::value::mul_q32;

/// Whether the fused zero-allocation Q8 prologue is enabled (`APEIRON_NQ_PROLOGUE`, default on;
/// `"0"` forces the unfused path for same-binary A/B comparisons).
pub(super) fn fused_prologue_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("APEIRON_NQ_PROLOGUE")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Retained scratch buffers for one Q8 activation stage (`V` or `U`).
#[derive(Default)]
pub(super) struct StageScratch {
    pub(super) scales: Vec<i64>,
    pub(super) codes: Vec<i8>,
    pub(super) shift_vecs: Vec<[i32; 8]>,
    pub(super) lut: Vec<LutEntry>,
}

/// Retained thread-local scratch for single-column `NqLinear` projections (`~420 KiB` at 8B shapes).
#[derive(Default)]
pub(super) struct NqScratch {
    pub(super) t: Vec<i64>,
    pub(super) z: Vec<i64>,
    pub(super) t_stage: StageScratch,
    pub(super) t2_stage: StageScratch,
    pub(super) z_stage: StageScratch,
    pub(super) z2_stage: StageScratch,
}

thread_local! {
    static NQ_SCRATCH: std::cell::RefCell<NqScratch> =
        std::cell::RefCell::new(NqScratch::default());
}

/// Borrow the calling thread's retained [`NqScratch`], falling back to a local scratch if a nested
/// call ever re-enters on the same thread.
pub(super) fn with_nq_scratch<R>(f: impl FnOnce(&mut NqScratch) -> R) -> R {
    NQ_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut local = NqScratch::default();
            f(&mut local)
        }
    })
}

/// Immutable borrowed view of a prepared Q8 stage backed by [`StageScratch`], shared across pool
/// worker threads with zero copies or allocations.
pub(super) struct StageView<'a> {
    pub(super) codes: &'a [i8],
    pub(super) scales: &'a [i64],
    pub(super) shift_vecs: &'a [[i32; 8]],
    pub(super) lut: Option<&'a [LutEntry]>,
    pub(super) n: usize,
    pub(super) e_min: u32,
    pub(super) sum: i64,
    pub(super) group: usize,
    pub(super) vector: bool,
}

impl StageView<'_> {
    /// Dot up to `2 * NQ_LUT_ROWS` (64) rows starting at `row_at`: 64-row repacked pair, else
    /// 32-row repacked panel, else up to `NQ_ROW_BLOCK` (8) rows on `words`. Returns rows written.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "repacked plane, fallback words, row geometry and output slice; four-tier dispatch"
    )]
    pub(super) fn dot_tile(
        &self,
        repacked: &RepackedPlane,
        words: &[u32],
        stride: usize,
        row_at: usize,
        rem: usize,
        len: usize,
        out: &mut [i128],
    ) -> usize {
        #[cfg(target_arch = "x86_64")]
        if self.vector && len == self.n {
            if let Some(entries) = self.lut {
                let pair_rows = 2 * NQ_LUT_ROWS;
                if pair_enabled()
                    && row_at.is_multiple_of(pair_rows)
                    && rem >= pair_rows
                    && out.len() >= pair_rows
                {
                    if let Some(panels) = repacked.panel_pair(row_at / pair_rows) {
                        let mut sel = [0i64; 2 * NQ_LUT_ROWS];
                        // SAFETY: `self.vector` names AVX2; `entries` covers `len.div_ceil(32) * 8`.
                        if unsafe {
                            code_select_64rows_entries_avx2(
                                entries,
                                self.shift_vecs,
                                self.e_min,
                                panels,
                                len,
                                self.group,
                                &mut sel,
                            )
                        }
                        .is_some()
                        {
                            let sum = i128::from(self.sum);
                            for (slot, &s) in out.iter_mut().take(pair_rows).zip(&sel) {
                                *slot = sum - 2 * i128::from(s);
                            }
                            return pair_rows;
                        }
                    }
                }
                if row_at.is_multiple_of(NQ_LUT_ROWS)
                    && rem >= NQ_LUT_ROWS
                    && out.len() >= NQ_LUT_ROWS
                {
                    if let Some(panel) = repacked.panel(row_at / NQ_LUT_ROWS) {
                        let mut sel = [0i64; NQ_LUT_ROWS];
                        // SAFETY: `self.vector` names AVX2; `entries` covers `len.div_ceil(32) * 8`.
                        if unsafe {
                            code_select_32rows_entries_avx2(
                                entries,
                                self.shift_vecs,
                                self.e_min,
                                panel,
                                len,
                                self.group,
                                &mut sel,
                            )
                        }
                        .is_some()
                        {
                            let sum = i128::from(self.sum);
                            for (slot, &s) in out.iter_mut().take(NQ_LUT_ROWS).zip(&sel) {
                                *slot = sum - 2 * i128::from(s);
                            }
                            return NQ_LUT_ROWS;
                        }
                    }
                }
            }
        }
        let rows = NQ_ROW_BLOCK.min(rem).min(out.len());
        let slice = &words[row_at * stride..];
        let sum = i128::from(self.sum);
        #[cfg(target_arch = "x86_64")]
        if self.vector && len == self.n && rows > 1 {
            let mut sel = [0i64; NQ_ROW_BLOCK];
            // SAFETY: `self.vector` names AVX2 and extents are checked inside `code_select_rows_avx2`.
            if unsafe {
                code_select_rows_avx2(
                    self.codes,
                    self.scales,
                    self.shift_vecs,
                    self.e_min,
                    slice,
                    stride,
                    rows,
                    len,
                    self.group,
                    &mut sel[..rows],
                )
            }
            .is_some()
            {
                for (slot, &s) in out.iter_mut().take(rows).zip(&sel[..rows]) {
                    *slot = sum - 2 * i128::from(s);
                }
                return rows;
            }
        }
        for r in 0..rows {
            let w = &slice[r * stride..(r + 1) * stride];
            #[cfg(target_arch = "x86_64")]
            let sel = if self.vector && len <= self.n {
                unsafe {
                    code_select_avx2(self.codes, self.scales, self.shift_vecs, self.e_min, w, len)
                }
                .map(i128::from)
            } else {
                None
            };
            #[cfg(not(target_arch = "x86_64"))]
            let sel: Option<i128> = None;
            let sel = sel.unwrap_or_else(|| code_select_twin(self.codes, self.scales, w, len));
            out[r] = sum - 2 * sel;
        }
        rows
    }
}

/// Ensure `v` has at least `len` elements without zeroing already-live capacity on steady-state
/// calls.
#[inline]
pub(super) fn ensure_len<T: Clone>(v: &mut Vec<T>, len: usize, fill: T) {
    if v.len() < len {
        v.resize(len, fill);
    }
}

/// Pool chunk size aligned to `2 * NQ_LUT_ROWS` (64) when the dimension supports it, so worker
/// chunks stay on the 64-row panel-pair tile without odd-row tails.
pub(super) fn aligned_chunk(n: usize, width: usize) -> usize {
    let base = n.div_ceil(width.max(1)).max(1);
    let tile = 2 * NQ_LUT_ROWS;
    if n >= tile * width.max(1) {
        base.div_ceil(tile) * tile
    } else {
        base
    }
}

/// Compute `dst[i] = round_shift_32(x[i] * sp[i])` over `base..end`, returning `absmax` or
/// `Err(NqError::Overflow)` if any product leaves `i64`. Safe 4-way unrolled with one branch per
/// group.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    reason = "every `r as i64` narrowing is checked via `ovf |= i128::from(v) ^ r` before use"
)]
fn prescale_group(
    x: &[i64],
    sp: &[i64],
    dst: &mut [i64],
    base: usize,
    end: usize,
) -> Result<u64, NqError> {
    let x_sub = &x[base..end];
    let sp_sub = &sp[base..end];
    let dst_sub = &mut dst[base..end];
    let len = x_sub.len();
    let mut absmax = 0u64;
    let mut ovf = 0i128;
    let mut i = 0usize;
    while i + 4 <= len {
        let r0 = (i128::from(x_sub[i]) * i128::from(sp_sub[i]) + (1_i128 << 31)) >> 32;
        let r1 = (i128::from(x_sub[i + 1]) * i128::from(sp_sub[i + 1]) + (1_i128 << 31)) >> 32;
        let r2 = (i128::from(x_sub[i + 2]) * i128::from(sp_sub[i + 2]) + (1_i128 << 31)) >> 32;
        let r3 = (i128::from(x_sub[i + 3]) * i128::from(sp_sub[i + 3]) + (1_i128 << 31)) >> 32;
        let v0 = r0 as i64;
        let v1 = r1 as i64;
        let v2 = r2 as i64;
        let v3 = r3 as i64;
        ovf |= (i128::from(v0) ^ r0)
            | (i128::from(v1) ^ r1)
            | (i128::from(v2) ^ r2)
            | (i128::from(v3) ^ r3);
        dst_sub[i] = v0;
        dst_sub[i + 1] = v1;
        dst_sub[i + 2] = v2;
        dst_sub[i + 3] = v3;
        let m01 = v0.unsigned_abs().max(v1.unsigned_abs());
        let m23 = v2.unsigned_abs().max(v3.unsigned_abs());
        absmax = absmax.max(m01.max(m23));
        i += 4;
    }
    while i < len {
        let r = (i128::from(x_sub[i]) * i128::from(sp_sub[i]) + (1_i128 << 31)) >> 32;
        let v = r as i64;
        ovf |= i128::from(v) ^ r;
        dst_sub[i] = v;
        absmax = absmax.max(v.unsigned_abs());
        i += 1;
    }
    if ovf != 0 {
        return Err(NqError::Overflow);
    }
    Ok(absmax)
}

/// Safe scalar twin of [`absmax_group_avx2`]: group `absmax` over `src[base..end]`.
#[cfg_attr(
    target_arch = "x86_64",
    allow(
        dead_code,
        reason = "portable fallback and scalar twin tested against AVX2"
    )
)]
fn absmax_group_scalar(src: &[i64], base: usize, end: usize) -> u64 {
    let mut absmax = 0u64;
    let mut i = base;
    while i < end {
        absmax = absmax.max(src[i].unsigned_abs());
        i += 1;
    }
    absmax
}

/// Safe scalar twin of [`quant_lut_group_avx2`]: quantize `src[base..end]`, zero-pad to
/// `padded_end`, optionally populate `lut`, and return `Σ codes[base..end]`.
#[cfg_attr(
    target_arch = "x86_64",
    allow(
        dead_code,
        reason = "portable fallback and scalar twin tested against AVX2"
    )
)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "every signed code is checked in `-127..=127` before narrowing to `i8`"
)]
fn quant_lut_group_scalar(
    src: &[i64],
    base: usize,
    end: usize,
    padded_end: usize,
    s: u64,
    codes: &mut [i8],
    lut: Option<&mut [LutEntry]>,
) -> Option<i64> {
    let shift = s.trailing_zeros();
    let half = s >> 1;
    let mut group_sum = 0i64;
    let mut i = base;
    while i < end {
        let value = src[i];
        let m = value.unsigned_abs();
        let mag = m.wrapping_add(half) >> shift;
        let signed = if value < 0 {
            -i128::from(mag)
        } else {
            i128::from(mag)
        };
        if !(-127..=127).contains(&signed) {
            return None;
        }
        let c = signed as i8;
        codes[i] = c;
        group_sum += i64::from(c);
        i += 1;
    }
    if end < padded_end {
        codes[end..padded_end].fill(0);
    }
    if let Some(lut_slice) = lut {
        let mut g = base / 4;
        let g_end = padded_end / 4;
        while g < g_end {
            lut_slice[g] = if g * 4 < end {
                lut_entry_scalar(&codes[g * 4..g * 4 + 4])
            } else {
                LutEntry::ZERO
            };
            g += 1;
        }
    }
    Some(group_sum)
}

/// Group `absmax` over `src[base..end]` in AVX2 (4 `i64` lanes per iteration).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "`_mm256_loadu_si256` admits any alignment"
)]
unsafe fn absmax_group_avx2(src: &[i64], base: usize, end: usize) -> u64 {
    let zero = _mm256_setzero_si256();
    let min = _mm256_set1_epi64x(i64::MIN);
    let mut vmax = min;
    let mut i = base;
    while i + 4 <= end {
        let v = unsafe { _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>()) };
        let sign = _mm256_cmpgt_epi64(zero, v);
        let abs = _mm256_sub_epi64(_mm256_xor_si256(v, sign), sign);
        let flipped = _mm256_xor_si256(abs, min);
        let gt = _mm256_cmpgt_epi64(flipped, vmax);
        vmax = _mm256_blendv_epi8(vmax, flipped, gt);
        i += 4;
    }
    let mut lanes = [0i64; 4];
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), vmax) };
    let mut absmax = 0u64;
    for &a in &lanes {
        absmax = absmax.max((a ^ i64::MIN).cast_unsigned());
    }
    while i < end {
        absmax = absmax.max(src[i].unsigned_abs());
        i += 1;
    }
    absmax
}

/// Build one 4-element `LutEntry` directly from 4 scalar `i8` codes (used for ragged tails `< 4`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "s ∈ [-508, +508] splits as s = 256 * (s >> 8) + (s & 0xFF)"
)]
fn lut_entry_scalar(c: &[i8]) -> LutEntry {
    let c0 = i16::from(c[0]);
    let c1 = i16::from(c[1]);
    let c2 = i16::from(c[2]);
    let c3 = i16::from(c[3]);
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    let mut p = 0usize;
    while p < 16 {
        let mut s = 0i16;
        if p & 1 != 0 {
            s += c0;
        }
        if p & 2 != 0 {
            s += c1;
        }
        if p & 4 != 0 {
            s += c2;
        }
        if p & 8 != 0 {
            s += c3;
        }
        lo[p] = (s & 0xFF) as u8;
        hi[p] = (s >> 8) as u8;
        p += 1;
    }
    LutEntry { lo, hi }
}

/// Quantize one equal-scale group `src[base..end]` with nonzero power-of-two scale `s`, writing
/// `codes[base..padded_end]`, optionally building `lut[base/4..padded_end/4]` directly from YMM
/// registers without store-forwarding reloads, and returning the exact group code sum `Σ codes[j]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_ptr_alignment,
    clippy::cast_possible_truncation,
    reason = "single L1-hot fused quantize + LUT + sum loop; every narrowing is range-checked"
)]
unsafe fn quant_lut_group_avx2(
    src: &[i64],
    base: usize,
    end: usize,
    padded_end: usize,
    s: u64,
    codes: &mut [i8],
    lut: Option<&mut [LutEntry]>,
) -> Option<i64> {
    let zero = _mm256_setzero_si256();
    let shift = _mm256_set1_epi64x(i64::from(s.trailing_zeros()));
    let half = _mm256_set1_epi64x(s.wrapping_shr(1).cast_signed());
    let c127 = _mm256_set1_epi64x(127);

    let m0 = _mm256_setr_epi8(
        0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0,
        -1, -1, 0, 0, -1, -1,
    );
    let m1 = _mm256_setr_epi8(
        0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0,
        0, 0, -1, -1, -1, -1,
    );
    let m2 = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1,
        -1, -1, -1, -1, -1,
    );
    let m3 = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1,
    );
    let bcast_0 = _mm256_setr_epi8(
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        0, 1,
    );
    let bcast_8 = _mm256_setr_epi8(
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        8, 9,
    );
    let split = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    let pack01 = _mm_setr_epi8(0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let pack23 = _mm_setr_epi8(-1, -1, 0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

    let mut ovf = _mm256_setzero_si256();
    let mut sum_acc = _mm256_setzero_si256();
    let mut i = base;

    if let Some(lut_slice) = lut {
        let lut_ptr = lut_slice.as_mut_ptr();
        let codes_ptr = codes.as_mut_ptr();
        while i + 4 <= end {
            // SAFETY: `i + 4 <= end <= src.len(), codes.len()` and `i / 4 < lut_slice.len()`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
                let sign = _mm256_cmpgt_epi64(zero, v);
                let abs = _mm256_sub_epi64(_mm256_xor_si256(v, sign), sign);
                let mag = _mm256_srlv_epi64(_mm256_add_epi64(abs, half), shift);
                ovf = _mm256_or_si256(ovf, _mm256_cmpgt_epi64(mag, c127));
                let signed = _mm256_sub_epi64(_mm256_xor_si256(mag, sign), sign);
                sum_acc = _mm256_add_epi64(sum_acc, signed);

                // Broadcast `[c0, c1, c2, c3]` directly in YMM registers (low 16 bits of each i64
                // lane already hold the exact two's-complement `i16` for `|c| ≤ 127`).
                let q01 = _mm256_permute4x64_epi64::<0x44>(signed);
                let q23 = _mm256_permute4x64_epi64::<0xEE>(signed);
                let b4 = _mm_or_si128(
                    _mm_shuffle_epi8(_mm256_castsi256_si128(q01), pack01),
                    _mm_shuffle_epi8(_mm256_castsi256_si128(q23), pack23),
                );
                codes_ptr
                    .add(i)
                    .cast::<i32>()
                    .write_unaligned(_mm_cvtsi128_si32(b4));

                let v0 = _mm256_and_si256(_mm256_shuffle_epi8(q01, bcast_0), m0);
                let v1 = _mm256_and_si256(_mm256_shuffle_epi8(q01, bcast_8), m1);
                let v2 = _mm256_and_si256(_mm256_shuffle_epi8(q23, bcast_0), m2);
                let v3 = _mm256_and_si256(_mm256_shuffle_epi8(q23, bcast_8), m3);
                let sum = _mm256_add_epi16(_mm256_add_epi16(v0, v1), _mm256_add_epi16(v2, v3));
                let shuf = _mm256_shuffle_epi8(sum, split);
                let s0 = _mm256_castsi256_si128(shuf);
                let s1 = _mm256_extracti128_si256::<1>(shuf);
                let dst = lut_ptr.add(i / 4);
                _mm_storeu_si128(
                    (*dst).lo.as_mut_ptr().cast::<__m128i>(),
                    _mm_unpacklo_epi64(s0, s1),
                );
                _mm_storeu_si128(
                    (*dst).hi.as_mut_ptr().cast::<__m128i>(),
                    _mm_unpackhi_epi64(s0, s1),
                );
            }
            i += 4;
        }
        if _mm256_movemask_epi8(ovf) != 0 {
            return None;
        }
        let mut s_lanes = [0i64; 4];
        unsafe { _mm256_storeu_si256(s_lanes.as_mut_ptr().cast::<__m256i>(), sum_acc) };
        let mut group_sum = s_lanes[0] + s_lanes[1] + s_lanes[2] + s_lanes[3];
        let tail_start = i;
        while i < end {
            let value = src[i];
            let m = value.unsigned_abs();
            let mag = m.wrapping_add(s >> 1) >> s.trailing_zeros();
            let signed = if value < 0 {
                -i128::from(mag)
            } else {
                i128::from(mag)
            };
            if !(-127..=127).contains(&signed) {
                return None;
            }
            let c = signed as i8;
            codes[i] = c;
            group_sum += i64::from(c);
            i += 1;
        }
        if end < padded_end {
            codes[end..padded_end].fill(0);
        }
        // Build any partial tail LUT entry and zero any padding LUT entries.
        let mut g = tail_start / 4;
        let g_end = padded_end / 4;
        while g < g_end {
            lut_slice[g] = if g * 4 < end {
                lut_entry_scalar(&codes[g * 4..g * 4 + 4])
            } else {
                LutEntry::ZERO
            };
            g += 1;
        }
        Some(group_sum)
    } else {
        let codes_ptr = codes.as_mut_ptr();
        while i + 4 <= end {
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
                let sign = _mm256_cmpgt_epi64(zero, v);
                let abs = _mm256_sub_epi64(_mm256_xor_si256(v, sign), sign);
                let mag = _mm256_srlv_epi64(_mm256_add_epi64(abs, half), shift);
                ovf = _mm256_or_si256(ovf, _mm256_cmpgt_epi64(mag, c127));
                let signed = _mm256_sub_epi64(_mm256_xor_si256(mag, sign), sign);
                sum_acc = _mm256_add_epi64(sum_acc, signed);
                let q01 = _mm256_permute4x64_epi64::<0x44>(signed);
                let q23 = _mm256_permute4x64_epi64::<0xEE>(signed);
                let b4 = _mm_or_si128(
                    _mm_shuffle_epi8(_mm256_castsi256_si128(q01), pack01),
                    _mm_shuffle_epi8(_mm256_castsi256_si128(q23), pack23),
                );
                codes_ptr
                    .add(i)
                    .cast::<i32>()
                    .write_unaligned(_mm_cvtsi128_si32(b4));
            }
            i += 4;
        }
        if _mm256_movemask_epi8(ovf) != 0 {
            return None;
        }
        let mut s_lanes = [0i64; 4];
        unsafe { _mm256_storeu_si256(s_lanes.as_mut_ptr().cast::<__m256i>(), sum_acc) };
        let mut group_sum = s_lanes[0] + s_lanes[1] + s_lanes[2] + s_lanes[3];
        while i < end {
            let value = src[i];
            let m = value.unsigned_abs();
            let mag = m.wrapping_add(s >> 1) >> s.trailing_zeros();
            let signed = if value < 0 {
                -i128::from(mag)
            } else {
                i128::from(mag)
            };
            if !(-127..=127).contains(&signed) {
                return None;
            }
            let c = signed as i8;
            codes[i] = c;
            group_sum += i64::from(c);
            i += 1;
        }
        if end < padded_end {
            codes[end..padded_end].fill(0);
        }
        Some(group_sum)
    }
}

/// Fused L1-tiled Q8 prologue: optionally applies `s_pre` into `t_buf` (checking `mul_q32`
/// overflow), quantizes in 1,024-element (`NQ_ACT_GROUP`) tiles, builds `LutEntry`s directly from
/// registers, computes the exact `sum` without `ones`/`code_select_avx2`, and returns a borrowed
/// [`StageView`].
///
/// Returns `Err(NqError::Overflow)` on a `s_pre` product overflow, `Ok(None)` when the activation
/// leaves the Q8 reader domain (caller falls back to exact), and `Ok(Some(view))` on admission.
#[allow(
    clippy::too_many_lines,
    reason = "single fused L1-tiled prologue; keeping group scale, quant, LUT and bound checks together avoids intermediate passes"
)]
pub(super) fn prepare_q8_stage<'a>(
    x: &[i64],
    s_pre: Option<&[i64]>,
    t_buf: &mut Vec<i64>,
    scratch: &'a mut StageScratch,
) -> Result<Option<StageView<'a>>, NqError> {
    let n = x.len();
    if n == 0 {
        return Ok(None);
    }
    #[cfg(target_arch = "x86_64")]
    let vector = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let vector = false;
    if !vector {
        return Ok(None);
    }
    let blocks = n.div_ceil(32);
    let padded_n = blocks * 32;
    let build_lut = repack_enabled();
    let lut_len = blocks * 8;

    if s_pre.is_some() {
        ensure_len(t_buf, n, 0);
    }
    ensure_len(&mut scratch.scales, blocks, 0);
    ensure_len(&mut scratch.codes, padded_n, 0);
    ensure_len(&mut scratch.shift_vecs, blocks, [0i32; 8]);
    if build_lut {
        ensure_len(&mut scratch.lut, lut_len, LutEntry::ZERO);
    }

    // At 1,024 elements per group, 64 stack slots cover up to 65,536 inputs with zero allocation.
    let n_groups = blocks.div_ceil(NQ_ACT_GROUP);
    if n_groups > 64 {
        return Ok(None);
    }
    let mut group_scales = [0i64; 64];
    let mut group_runs = [0usize; 64];
    let mut group_sums = [0i64; 64];

    let mut e_min = u32::MAX;
    let mut block = 0usize;
    let mut g_idx = 0usize;
    while block < blocks {
        let run = NQ_ACT_GROUP.min(blocks - block);
        let base = block * 32;
        let end = ((block + run) * 32).min(n);
        let padded_end = (block + run) * 32;

        let (src, absmax): (&[i64], u64) = if let Some(sp) = s_pre {
            let am = prescale_group(x, sp, t_buf, base, end)?;
            (&t_buf[..n], am)
        } else {
            #[cfg(target_arch = "x86_64")]
            let am = unsafe { absmax_group_avx2(x, base, end) };
            #[cfg(not(target_arch = "x86_64"))]
            let am = absmax_group_scalar(x, base, end);
            (x, am)
        };

        let scale_wide = act_scale(absmax).unwrap_or(u64::MAX);
        if scale_wide > i64::MAX.unsigned_abs() {
            return Ok(None);
        }
        let scale = scale_wide.cast_signed();
        // Fast dequantization guard: if `scale * 127` fits `i64`, every `scale * code` fits `i64`.
        if scale.checked_mul(127).is_none() {
            return Ok(None);
        }
        let s = scale.unsigned_abs();
        group_scales[g_idx] = scale;
        group_runs[g_idx] = run;
        scratch.scales[block..block + run].fill(scale);

        if s == 0 {
            scratch.codes[base..padded_end].fill(0);
            if build_lut {
                scratch.lut[block * 8..(block + run) * 8].fill(LutEntry::ZERO);
            }
            group_sums[g_idx] = 0;
        } else {
            e_min = e_min.min(s.trailing_zeros());
            #[cfg(target_arch = "x86_64")]
            let gsum = unsafe {
                let lut_opt = if build_lut {
                    Some(&mut scratch.lut[..lut_len])
                } else {
                    None
                };
                quant_lut_group_avx2(
                    src,
                    base,
                    end,
                    padded_end,
                    s,
                    &mut scratch.codes[..padded_n],
                    lut_opt,
                )
            };
            #[cfg(not(target_arch = "x86_64"))]
            let gsum = quant_lut_group_scalar(
                src,
                base,
                end,
                padded_end,
                s,
                &mut scratch.codes[..padded_n],
                if build_lut {
                    Some(&mut scratch.lut[..lut_len])
                } else {
                    None
                },
            );
            let Some(gsum) = gsum else {
                return Ok(None);
            };
            group_sums[g_idx] = gsum;
        }
        block += run;
        g_idx += 1;
    }

    let e_min = if e_min == u32::MAX { 0 } else { e_min };
    let mut norm = 0u64;
    let mut scale_sum = 0u128;
    let mut sum_shifted = 0i128;
    let mut blk_off = 0usize;
    let mut gi = 0usize;
    while gi < g_idx {
        let run = group_runs[gi];
        let s = group_scales[gi].unsigned_abs();
        let sh = if s == 0 {
            0
        } else {
            s.trailing_zeros() - e_min
        };
        let Ok(sh_i32) = i32::try_from(sh) else {
            return Ok(None);
        };
        scratch.shift_vecs[blk_off..blk_off + run].fill([sh_i32; 8]);
        let factor = 1u64.checked_shl(sh).unwrap_or(u64::MAX);
        norm = norm.saturating_add((run as u64).saturating_mul(factor));
        scale_sum = scale_sum.saturating_add(u128::from(run as u64) * u128::from(s));
        if s != 0 {
            sum_shifted += i128::from(group_sums[gi]) << sh;
        }
        blk_off += run;
        gi += 1;
    }

    if norm.saturating_mul(4064) > u64::from(i32::MAX.cast_unsigned()) {
        return Ok(None);
    }
    if scale_sum.saturating_mul(4064) > i64::MAX as u128 {
        return Ok(None);
    }
    let Ok(sum) = i64::try_from(sum_shifted << e_min) else {
        return Ok(None);
    };
    let group = uniform_group(&scratch.scales[..blocks], blocks);
    Ok(Some(StageView {
        codes: &scratch.codes[..padded_n],
        scales: &scratch.scales[..blocks],
        shift_vecs: &scratch.shift_vecs[..blocks],
        lut: build_lut.then_some(&scratch.lut[..lut_len]),
        n,
        e_min,
        sum,
        group,
        vector,
    }))
}

/// Fast single-column Q8 projection using retained thread-local scratch and fused L1-tiled
/// prologues. Returns `Ok(None)` when either stage refuses the Q8 domain or when the linear has
/// dense residual layers (caller falls back to the general path).
pub(super) fn project_q8_fast(lin: &NqLinear, x: &[i64]) -> Result<Option<Vec<i64>>, NqError> {
    if lin.res_layers > 0 || !fused_prologue_enabled() {
        return Ok(None);
    }
    with_nq_scratch(|scratch| {
        let Some(t_view) =
            prepare_q8_stage(x, Some(&lin.s_pre), &mut scratch.t, &mut scratch.t_stage)?
        else {
            return Ok(None);
        };
        let pool = Pool::global();
        let width = pool.width().max(1);
        ensure_len(&mut scratch.z, lin.rank, 0);
        let z_slice = &mut scratch.z[..lin.rank];
        let z_chunk = aligned_chunk(lin.rank, width);
        let overflow = std::sync::atomic::AtomicBool::new(false);
        pool.chunks_mut(z_slice, z_chunk, &|_, at, zs| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < zs.len() {
                let rows = t_view.dot_tile(
                    &lin.v_repacked,
                    &lin.v,
                    lin.v_words,
                    at + d,
                    zs.len() - d,
                    lin.inn,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    let k = at + d + r;
                    let Some(dot) = i64::try_from(dots[r]).ok() else {
                        overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        r += 1;
                        continue;
                    };
                    match mul_q32(dot, lin.s_mid[k]) {
                        Some(v) => zs[d + r] = v,
                        None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        let Some(z_view) = prepare_q8_stage(
            &scratch.z[..lin.rank],
            None,
            &mut scratch.t,
            &mut scratch.z_stage,
        )?
        else {
            return Ok(None);
        };
        let mut y: Vec<i64> = vec![0; lin.out];
        let y_chunk = aligned_chunk(lin.out, width);
        let dense = lin.k == 0;
        pool.chunks_mut(&mut y, y_chunk, &|_, at, ys| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < ys.len() {
                let rows = z_view.dot_tile(
                    &lin.u_repacked,
                    &lin.u,
                    lin.u_words,
                    at + d,
                    ys.len() - d,
                    lin.rank,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    let row_idx = at + d + r;
                    let val = if dense {
                        project_scaled(dots[r], lin.s_post[row_idx])
                    } else {
                        project_row_sparse(lin, row_idx, dots[r], x)
                    };
                    match val {
                        Some(v) => ys[d + r] = v,
                        None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        Ok(Some(y))
    })
}

/// Fast single-column shared-`V` `[q, k, v]` Q8 projection using retained scratch and fused
/// prologues. Returns `Ok(None)` when either stage refuses Q8 or any linear has dense residuals.
#[allow(
    clippy::too_many_lines,
    reason = "two-stage shared V then combined U_q/U_k/U_v dispatch over one retained scratch borrow"
)]
pub(super) fn project_qkv_shared_q8_fast(
    q: &NqLinear,
    k: &NqLinear,
    v: &NqLinear,
    x: &[i64],
) -> Result<Option<[Vec<i64>; 3]>, NqError> {
    if q.res_layers > 0 || k.res_layers > 0 || v.res_layers > 0 || !fused_prologue_enabled() {
        return Ok(None);
    }
    with_nq_scratch(|scratch| {
        let Some(t_view) =
            prepare_q8_stage(x, Some(&q.s_pre), &mut scratch.t, &mut scratch.t_stage)?
        else {
            return Ok(None);
        };
        let pool = Pool::global();
        let width = pool.width().max(1);
        ensure_len(&mut scratch.z, q.rank, 0);
        let z_slice = &mut scratch.z[..q.rank];
        let z_chunk = aligned_chunk(q.rank, width);
        let overflow = std::sync::atomic::AtomicBool::new(false);
        pool.chunks_mut(z_slice, z_chunk, &|_, at, zs| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < zs.len() {
                let rows = t_view.dot_tile(
                    &q.v_repacked,
                    &q.v,
                    q.v_words,
                    at + d,
                    zs.len() - d,
                    q.inn,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    let row_idx = at + d + r;
                    let Some(dot) = i64::try_from(dots[r]).ok() else {
                        overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        r += 1;
                        continue;
                    };
                    match mul_q32(dot, q.s_mid[row_idx]) {
                        Some(val) => zs[d + r] = val,
                        None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        let Some(z_view) = prepare_q8_stage(
            &scratch.z[..q.rank],
            None,
            &mut scratch.t,
            &mut scratch.z_stage,
        )?
        else {
            return Ok(None);
        };
        let qk = q.out + k.out;
        let total = qk + v.out;
        let mut all: Vec<i64> = vec![0; total];
        let y_chunk = aligned_chunk(total, width);
        pool.chunks_mut(&mut all, y_chunk, &|_, at, ys| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < ys.len() {
                let g = at + d;
                let (lin, local, seg_rem) = if g < q.out {
                    (q, g, q.out - g)
                } else if g < qk {
                    (k, g - q.out, qk - g)
                } else {
                    (v, g - qk, total - g)
                };
                let rem = (ys.len() - d).min(seg_rem);
                let rows = z_view.dot_tile(
                    &lin.u_repacked,
                    &lin.u,
                    lin.u_words,
                    local,
                    rem,
                    lin.rank,
                    &mut dots,
                );
                let dense = lin.k == 0;
                let mut r = 0usize;
                while r < rows {
                    let val = if dense {
                        project_scaled(dots[r], lin.s_post[local + r])
                    } else {
                        project_row_sparse(lin, local + r, dots[r], x)
                    };
                    match val {
                        Some(val) => ys[d + r] = val,
                        None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        let yv = all.split_off(qk);
        let yk = all.split_off(q.out);
        Ok(Some([all, yk, yv]))
    })
}

/// Sparse-residual output epilogue (`res_layers == 0`, `k > 0`): exact twin of
/// [`NqLinear::project_row`] without requiring a full [`Stage`] wrapper.
#[inline]
fn project_row_sparse(lin: &NqLinear, i: usize, dot: i128, x: &[i64]) -> Option<i64> {
    let low = dot.checked_mul(i128::from(lin.s_post[i]))?;
    let mut corr: i128 = 0;
    let mut c = 0usize;
    while c < lin.k {
        let src = lin.salient_idx[c] as usize;
        let term = i128::from(lin.salient[i * lin.k + c]).checked_mul(i128::from(x[src]))?;
        corr = corr.checked_add(term)?;
        c += 1;
    }
    let v = low.checked_add(corr)?.checked_add(1_i128 << 31)?;
    i64::try_from(v >> 32).ok()
}

#[cfg(test)]
mod tests {
    use super::super::lut::build_lut_scalar;
    use super::*;

    fn next_u32(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 32) as u32
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn absmax_group_avx2_equals_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0xAB50_AA42_1122_3344u64;
        for (len, base, end) in [(8, 0, 1), (8, 1, 4), (16, 0, 7), (40, 3, 35), (64, 0, 64)] {
            let mut src: Vec<i64> = (0..len)
                .map(|_| (i64::from(next_u32(&mut seed)) - i64::from(u32::MAX / 2)) << 28)
                .collect();
            src[base] = i64::MIN;
            if end - base >= 2 {
                src[end - 1] = i64::MAX;
            }
            let want = absmax_group_scalar(&src, base, end);
            // SAFETY: AVX2 checked above and `base <= end <= src.len()`.
            let got = unsafe { absmax_group_avx2(&src, base, end) };
            assert_eq!(got, want, "len={len} base={base} end={end}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn quant_lut_group_avx2_equals_scalar_and_build_lut_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x70A1_7117_CAFE_BEEFu64;
        for (n, base, end) in [
            (1usize, 0usize, 1usize),
            (3, 0, 3),
            (32, 0, 32),
            (100, 32, 100),
        ] {
            let blocks = end.div_ceil(32);
            let padded_end = blocks * 32;
            let src: Vec<i64> = (0..n)
                .map(|_| (i64::from(next_u32(&mut seed) % 200_001) - 100_000) << 18)
                .collect();
            let am = absmax_group_scalar(&src, base, end);
            let s = act_scale(am).unwrap_or(1 << 20).max(1);
            for with_lut in [false, true] {
                let mut codes_s = vec![0i8; padded_end];
                let mut codes_v = vec![0i8; padded_end];
                let mut lut_s = vec![LutEntry::ZERO; blocks * 8];
                let mut lut_v = vec![LutEntry::ZERO; blocks * 8];
                let sum_s = quant_lut_group_scalar(
                    &src,
                    base,
                    end,
                    padded_end,
                    s,
                    &mut codes_s,
                    with_lut.then_some(&mut lut_s[..]),
                );
                // SAFETY: AVX2 checked above and slices cover `padded_end` / `blocks * 8`.
                let sum_v = unsafe {
                    quant_lut_group_avx2(
                        &src,
                        base,
                        end,
                        padded_end,
                        s,
                        &mut codes_v,
                        with_lut.then_some(&mut lut_v[..]),
                    )
                };
                assert_eq!(sum_v, sum_s, "n={n} base={base} with_lut={with_lut}");
                assert_eq!(codes_v, codes_s, "n={n} base={base} with_lut={with_lut}");
                if with_lut {
                    assert_eq!(lut_v, lut_s, "lut n={n} base={base}");
                    let lut_full = build_lut_scalar(&codes_s, blocks);
                    assert_eq!(lut_v[base / 4..], lut_full[base / 4..]);
                }
            }
        }
    }
}
