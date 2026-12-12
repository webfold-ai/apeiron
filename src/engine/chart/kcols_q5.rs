//! `Q5_K` row kernels: the affine `w = d·sc·q − dmin·m` twin of the `Q4_K`/`Q6_K` row kernels of
//! [`super::kcols`], for the file's own 176-byte super-blocks (ggml `block_q5_K`:
//! `f16 d`, `f16 dmin`, `scales[12]`, `qh[32]`, `qs[128]`, 256 weights of 4 nibble bits plus one
//! `qh` bit each). The decode follows llama.cpp's `ggml/src/ggml-quants.c`
//! (`dequantize_row_q5_K` and the shared `get_scale_min_k4`): weight `l` of pair `p` reads the
//! low (even group) or high (odd group) nibble of `qs[32·p + l mod 32]` and the bit `2·p + h` of
//! `qh[l mod 32]`, and sub-block `s`'s six-bit `(scale, min)` pair is the K-quant family packing.
//!
//! The packed 6-bit scale/min field is that family-wide layout, so this module calls apeiron's
//! one decode — [`crate::format::quant::q4_k_scale_min`] on the portable side and
//! [`super::x86::q4_k_scale_min_at`] under AVX2 — rather than duplicating `get_scale_min_k4`
//! under a second name.
//!
//! Contract: the single-column [`q8act_q5_k_row_fast`] has the call shape, the exact `i128`
//! accumulation and the one-refusal semantics of [`super::q8act_q4_k_row_fast`] (affine groups,
//! per-32-lane `Σ xq` supplied by the caller), so a caller swaps the type id; column `c` of the
//! multi-column [`q5_k_row_kcols_avx2`] is exactly the [`q8act_q5_k_row_fast`] value for
//! `qs[c]`, as in [`super::kcols`]. Every weight `q` here is `0..=31` unsigned, so the AVX2 core
//! uses the `vpmaddubsw`/`vpdpbusd` lane form with the operand pair `(q, x)` directly (`Q4_K`'s
//! 4-bit planes and `Q5_0`'s offset decode are the same instruction shape; `2·31·127 = 7874 <
//! 2^15`, so the widening add cannot saturate). The scalar path is the reference and works on
//! every target; the AVX2 cores are the only unsafe code, and their equality with the scalar row
//! is `tested`, not extracted (trust boundary).
#![allow(
    dead_code,
    reason = "the dispatch that consumes these kernels is the type-id swap in the chart's fast-row \
              facade; until it lands, only the tests below call them"
)]

use crate::format::quant::{self, Q4_K_SCALE_SIZE, QK_K};

use super::portable::f16_to_fixed_fast;
use super::{FastBlockDecoder, GroupSink, QuantAct, ACT_QK};

#[cfg(target_arch = "x86_64")]
use super::x86::{q4_k_scale_min_at, scale_word};

/// Byte offset of the block's 32 `qh` high-bit bytes: `f16 d`, `f16 dmin`, `scales[12]`.
const Q5_K_QH_OFF: usize = 2 + 2 + Q4_K_SCALE_SIZE;

/// Byte offset of the block's 128 packed low-nibble bytes (`qs` in ggml): `Q5_K_QH_OFF + QK_K/8`.
const Q5_K_QL_OFF: usize = Q5_K_QH_OFF + QK_K / 8;

/// Bytes per `Q5_K` super-block (ggml `sizeof(block_q5_K)`): `Q5_K_QL_OFF + QK_K/2`.
pub(crate) const Q5_K_BLOCK_BYTES: usize = Q5_K_QL_OFF + QK_K / 2;

/// Exact `(Σ lo_l·xq_lo[l], Σ hi_l·xq_hi[l])` for one 32-byte `Q5_K` `qs` window and the block's
/// 32 `qh` bytes at pair `pair` (the window serves two groups: lanes `64·pair + l` on the low
/// nibble plane with `qh` bit `2·pair`, lanes `64·pair + 32 + l` on the high plane with bit
/// `2·pair + 1`): the portable twin of the AVX2 pair core and the no-AVX2 path. `|Σ| ≤ 32·31·127
/// < 2^22`, so the `i32` accumulators cannot leave range. `O(32)` time, `O(1)` extra space.
pub(super) fn q5_k_group_dots_portable(
    ql: &[u8],
    qh: &[u8],
    pair: usize,
    xq_lo: &[i8],
    xq_hi: &[i8],
) -> (i32, i32) {
    let mut lo = 0i32;
    let mut hi = 0i32;
    let mut l = 0usize;
    while l < 32 {
        let q = ql[l];
        let h = qh[l];
        let w5_lo = (q & 0x0F) | (((h >> (2 * pair)) & 1) << 4);
        let w5_hi = (q >> 4) | (((h >> (2 * pair + 1)) & 1) << 4);
        lo += i32::from(w5_lo) * i32::from(xq_lo[l]);
        hi += i32::from(w5_hi) * i32::from(xq_hi[l]);
        l += 1;
    }
    (lo, hi)
}

/// Zero-sized block decoder for `Q5_K`: affine groups `w = d·sc·q − dmin·m`, eight 32-lane groups
/// per super-block, two groups per `qs` window.
#[allow(
    non_camel_case_types,
    reason = "GGML quantization family name convention"
)]
pub(crate) struct Q5_KDecoder;

impl FastBlockDecoder for Q5_KDecoder {
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[allow(
        clippy::many_single_char_names,
        reason = "quantization math uses standard GGML/llama.cpp single-letter names"
    )]
    unsafe fn decode_step_avx2<S: GroupSink>(
        row: &[u8],
        g: usize,
        _total_groups: usize,
        codes: &[i8],
        xsums: &[i32],
        emit: &mut S,
    ) -> Option<usize> {
        let pp = g / 2;
        let b = pp / 4;
        let p = pp % 4;
        let off = b * Q5_K_BLOCK_BYTES;
        // SAFETY: `off + 4 <= row.len()` by the caller's length check.
        let d = f16_to_fixed_fast(unsafe { scale_word(row.as_ptr(), off) })?;
        let dmin = f16_to_fixed_fast(unsafe { scale_word(row.as_ptr(), off + 2) })?;
        let mut sc = [0u8; Q4_K_SCALE_SIZE];
        // SAFETY: `off + 16 <= row.len()` by the caller's length check.
        sc.copy_from_slice(unsafe { row.get_unchecked(off + 4..off + 16) });
        // The shared K-quant 6-bit `(scale, min)` decode (`get_scale_min_k4`).
        let (sl, ml) = q4_k_scale_min_at(&sc, 2 * p);
        let (sh, mh) = q4_k_scale_min_at(&sc, 2 * p + 1);
        let slope_lo = d * i64::from(sl);
        let intercept_lo = dmin * i64::from(ml);
        let slope_hi = d * i64::from(sh);
        let intercept_hi = dmin * i64::from(mh);
        // SAFETY: the block's 32 `qh` bytes and the pair's 32 `qs` bytes are in range, and the
        // two groups' 32-lane windows sit below `codes.len()`; AVX2 was detected by the caller.
        let (dot_lo, dot_hi) = unsafe {
            q5_k_pair_dots(
                row.as_ptr().add(off + Q5_K_QL_OFF + 32 * p),
                row.as_ptr().add(off + Q5_K_QH_OFF),
                codes.as_ptr().add(g * ACT_QK),
                codes.as_ptr().add((g + 1) * ACT_QK),
                p,
                super::x86::avxvnni(),
            )
        };
        // SAFETY: `xsums.len() >= total_groups > g + 1` by the caller's length check.
        let (x_lo, x_hi) = unsafe { (*xsums.get_unchecked(g), *xsums.get_unchecked(g + 1)) };
        emit.emit(0, slope_lo, intercept_lo, i64::from(dot_lo), x_lo);
        emit.emit(1, slope_hi, intercept_hi, i64::from(dot_hi), x_hi);
        Some(2)
    }

    #[inline]
    #[allow(
        clippy::many_single_char_names,
        reason = "quantization math uses standard GGML/llama.cpp single-letter names"
    )]
    fn decode_step_portable<S: GroupSink>(
        row: &[u8],
        g: usize,
        _total_groups: usize,
        codes: &[i8],
        xsums: &[i32],
        emit: &mut S,
    ) -> Option<usize> {
        let pp = g / 2;
        let b = pp / 4;
        let p = pp % 4;
        let off = b * Q5_K_BLOCK_BYTES;
        let d = f16_to_fixed_fast(u16::from_le_bytes([row[off], row[off + 1]]))?;
        let dmin = f16_to_fixed_fast(u16::from_le_bytes([row[off + 2], row[off + 3]]))?;
        let mut sc = [0u8; Q4_K_SCALE_SIZE];
        sc.copy_from_slice(&row[off + 4..off + 16]);
        let (sl, ml) = quant::q4_k_scale_min(&sc, 2 * p);
        let (sh, mh) = quant::q4_k_scale_min(&sc, 2 * p + 1);
        let slope_lo = d * i64::from(sl);
        let intercept_lo = dmin * i64::from(ml);
        let slope_hi = d * i64::from(sh);
        let intercept_hi = dmin * i64::from(mh);
        let ql = &row[off + Q5_K_QL_OFF + 32 * p..off + Q5_K_QL_OFF + 32 * p + 32];
        let qh = &row[off + Q5_K_QH_OFF..off + Q5_K_QH_OFF + 32];
        let (dot_lo, dot_hi) = q5_k_group_dots_portable(
            ql,
            qh,
            p,
            &codes[g * ACT_QK..(g + 1) * ACT_QK],
            &codes[(g + 1) * ACT_QK..(g + 2) * ACT_QK],
        );
        emit.emit(0, slope_lo, intercept_lo, i64::from(dot_lo), xsums[g]);
        emit.emit(1, slope_hi, intercept_hi, i64::from(dot_hi), xsums[g + 1]);
        Some(2)
    }
}

/// `Q5_K` fast row dispatching to the unified accumulator: the [`super::q8act_q4_k_row_fast`]
/// contract for the `Q5_K` family — `blocks` 256-weight super-blocks, the caller's per-32-lane
/// `Σ xq` in `xsums`, `None` for a non-finite block scale (row-scoped, identical for every
/// activation column).
pub(crate) fn q8act_q5_k_row_fast(
    row: &[u8],
    blocks: usize,
    q: &QuantAct,
    xsums: &[i32],
    avx: bool,
) -> Option<i128> {
    super::q8act_accumulate_row::<Q5_KDecoder>(row, blocks * QK_K, q, xsums, avx)
}

/// AVX2 `Q5_K` fast row: the single-column oracle the multi-column kernel is tested against, in
/// the shape of [`super::q4_k_row_avx2`].
///
/// # Safety
///
/// AVX2 must be present; caller established slice extents (the unified accumulator's contract).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q5_k_row_avx2(
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums: &[i32],
) -> Option<i128> {
    // SAFETY: AVX2 is present; the extents are the caller's established geometry.
    unsafe {
        super::q8act_accumulate_row_avx2::<Q5_KDecoder>(
            row,
            blocks * QK_K,
            codes,
            act_scales,
            xsums,
        )
    }
}

// ── the AVX2 pair core and the multi-column kernel ──────────────────────────────────────────────

/// Activation columns per pass of the block loop: the same 32-column group as
/// [`super::kcols::COL_GROUP`], restated because that constant is private to `kcols`.
#[cfg(target_arch = "x86_64")]
const COL_GROUP: usize = 32;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm256_and_si256, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_or_si256,
    _mm256_set1_epi16, _mm256_set1_epi8, _mm256_setzero_si256, _mm256_slli_epi16,
    _mm256_srli_epi16, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32,
};

/// VEX-encoded `vpdpbusd` accumulating four `u8·i8` products into each `i32` lane: the same
/// instruction, and the same asm-inlining reason, as the private `super::x86::dpbusd_vex`
/// (written as `asm!` so no AVX2→AVX-VNNI inlining barrier or `incompatible_msrv` warning is
/// introduced). `q ≤ 31` and `|x| ≤ 127`, so `2·31·127 = 7874 < 2^15` and the `i16` widening add
/// cannot saturate.
///
/// # Safety
///
/// The caller must have AVX-VNNI (checked at runtime before the call).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dpbusd_zero(q: __m256i, x: __m256i) -> __m256i {
    let mut acc = _mm256_setzero_si256();
    // SAFETY: the caller guarantees AVX-VNNI.
    unsafe {
        core::arch::asm!(
            "{{vex}} vpdpbusd {acc}, {q}, {x}",
            acc = inout(ymm_reg) acc,
            q = in(ymm_reg) q,
            x = in(ymm_reg) x,
            options(pure, nomem, nostack)
        );
    }
    acc
}

/// `Σ_{pairs} q·x` per `i32` lane for one 32-byte weight vector against one activation vector,
/// by `vpdpbusd` or the `vpmaddubsw`/`vpmaddwd` pair; both are exact and lane-identical (`Q5_K`
/// weights are unsigned `0..=31`, so neither core needs `Q8_0`'s `abs`/`sign` prologue).
/// `O(1)`.
///
/// # Safety
///
/// Register arithmetic only; the caller must have AVX2, and AVX-VNNI when `vnni`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn plane_lanes(q: __m256i, x: __m256i, vnni: bool) -> __m256i {
    if vnni {
        // SAFETY: the caller resolved AVX-VNNI present once per kernel call.
        unsafe { dpbusd_zero(q, x) }
    } else {
        _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), _mm256_set1_epi16(1))
    }
}

/// Horizontal sum of the four `i32` lanes of `v`: the private `super::x86` hadd tree, restated
/// because that one is not visible outside `chart::x86`. Every intermediate is exact `i32`.
///
/// # Safety
///
/// Register arithmetic only; the caller must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E)))
}

/// The two 0/1 byte planes of pair `pair` — bit `2·pair` (the pair's low group's fifth bits) and
/// bit `2·pair + 1` (the high group's) of each of the block's 32 `qh` bytes, expanded per lane.
/// A 16-bit shift only carries the neighbour byte's high bits into positions the `0x01` mask
/// removes, so each plane is exact; the `match` keeps the shifts immediate, as `super::x86`'s
/// `q6_k_half_dots` two-bit planes do. `O(1)`.
///
/// # Safety
///
/// Register arithmetic only; the caller must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q5_k_bit_planes(hbits: __m256i, pair: usize) -> (__m256i, __m256i) {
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
    (bl, bh)
}

/// The two exact 32-lane dots of one `Q5_K` pair (groups `2·pair` and `2·pair + 1`): the low and
/// high nibble planes of the pair's 32 `qs` bytes, each OR-ed with its `qh` bit plane shifted
/// into the fifth bit, dotted against the two groups' activation lanes. `(dot_lo, dot_hi)` in
/// group order. `O(1)`.
///
/// # Safety
///
/// `ql` must point at 32 readable bytes, `qh` at 32 readable bytes, and each `xq` at 32 readable
/// lanes; the caller must have AVX2 and pass the host's actual AVX-VNNI state.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(
    clippy::many_single_char_names,
    reason = "quantization math uses standard GGML/llama.cpp single-letter names"
)]
unsafe fn q5_k_pair_dots(
    ql: *const u8,
    qh: *const u8,
    xq_lo: *const i8,
    xq_hi: *const i8,
    pair: usize,
    vnni: bool,
) -> (i32, i32) {
    // SAFETY: the caller guarantees the three loads' extents and AVX2.
    unsafe {
        let bytes = _mm256_loadu_si256(ql.cast());
        let hbits = _mm256_loadu_si256(qh.cast());
        let nib = _mm256_set1_epi8(0x0F);
        let lo = _mm256_and_si256(bytes, nib);
        let hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nib);
        let (bl, bh) = q5_k_bit_planes(hbits, pair);
        let q5_lo = _mm256_or_si256(lo, _mm256_slli_epi16(bl, 4));
        let q5_hi = _mm256_or_si256(hi, _mm256_slli_epi16(bh, 4));
        let xl = _mm256_loadu_si256(xq_lo.cast());
        let xh = _mm256_loadu_si256(xq_hi.cast());
        (
            hsum256(plane_lanes(q5_lo, xl, vnni)),
            hsum256(plane_lanes(q5_hi, xh, vnni)),
        )
    }
}

/// One group's contribution `act_scale·(w_scale·dot − w_min·xsum)` folded into `a`: the exact
/// expression [`super::RowAcc`]'s `emit` forms, in the same order of operations.
///
/// `#[inline]` so the caller's group folds stay independent `i128` multiply chains in registers.
#[cfg(target_arch = "x86_64")]
#[inline]
fn fold_affine(a: &mut i128, w_scale: i64, w_min: i64, act_scale: i64, dot: i32, xsum: i32) {
    let inner = i128::from(w_scale) * i128::from(dot) - i128::from(w_min) * i128::from(xsum);
    *a += i128::from(act_scale) * inner;
}

/// One `Q5_K` row's exact pre-rounding `i128` sums for `k = acc.len()` columns: `acc[c]` is the
/// value [`q8act_q5_k_row_fast`] returns for `row`, `blocks` and `qs[c]` with `avx = true`, or
/// `None` where that call refuses (`Inf`/`NaN` block scale, which is row-scoped). `xsums` runs
/// `[column][32-lane group]`, as [`super::portable::block_xsums`] lays it out per column.
/// `O(blocks·k)` multiply-adds.
///
/// # Safety
///
/// AVX2 must be present; `row.len() == blocks·Q5_K_BLOCK_BYTES`, every `qs[c]` holds
/// `blocks·8·32` codes and `blocks·8` scales, `xsums.len() >= k·blocks·8`, and
/// `acc.len() <= qs.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::many_single_char_names,
    reason = "quantization math uses standard GGML/llama.cpp single-letter names"
)]
pub(crate) unsafe fn q5_k_row_kcols_avx2(
    row: &[u8],
    blocks: usize,
    qs: &[QuantAct],
    xsums: &[i32],
    acc: &mut [i128],
) -> Option<()> {
    let k = acc.len();
    let total_groups = blocks * 8;
    // Resolved once: the pair cores branch on it per column group, not per pair call.
    let vnni = super::x86::avxvnni();
    let mut c0 = 0usize;
    while c0 < k {
        let c1 = if c0 + COL_GROUP < k {
            c0 + COL_GROUP
        } else {
            k
        };
        let mut g = 0usize;
        while g < total_groups {
            let pp = g / 2;
            let b = pp / 4;
            let p = pp % 4;
            let off = b * Q5_K_BLOCK_BYTES;
            // SAFETY: `off + 4 <= row.len()` by the caller's geometry.
            let d = unsafe { f16_to_fixed_fast(scale_word(row.as_ptr(), off)) }?;
            let dmin = unsafe { f16_to_fixed_fast(scale_word(row.as_ptr(), off + 2)) }?;
            let mut sc = [0u8; Q4_K_SCALE_SIZE];
            // SAFETY: `off + 16 <= row.len()` by the caller's geometry.
            sc.copy_from_slice(unsafe { row.get_unchecked(off + 4..off + 16) });
            let (rl, nl) = q4_k_scale_min_at(&sc, 2 * p);
            let (rh, nh) = q4_k_scale_min_at(&sc, 2 * p + 1);
            let slope_lo = d * i64::from(rl);
            let intercept_lo = dmin * i64::from(nl);
            let slope_hi = d * i64::from(rh);
            let intercept_hi = dmin * i64::from(nh);
            let mut c = c0;
            while c < c1 {
                let q = &qs[c];
                let codes = q.codes();
                let scales = q.scales();
                // SAFETY: the block's 32 `qh` bytes and the pair's 32 `qs` bytes are inside
                // `row.len()`, and the column's groups `g`, `g + 1` are below `total_groups`, so
                // their 32-lane windows are in range.
                let (dot_lo, dot_hi) = unsafe {
                    q5_k_pair_dots(
                        row.as_ptr().add(off + Q5_K_QL_OFF + 32 * p),
                        row.as_ptr().add(off + Q5_K_QH_OFF),
                        codes.as_ptr().add(g * ACT_QK),
                        codes.as_ptr().add((g + 1) * ACT_QK),
                        p,
                        vnni,
                    )
                };
                let base = c * total_groups + g;
                // SAFETY: `scales.len() == total_groups > g + 1` and
                // `xsums.len() >= k·total_groups > base + 1`.
                let (s_lo, s_hi) =
                    unsafe { (*scales.get_unchecked(g), *scales.get_unchecked(g + 1)) };
                let (x_lo, x_hi) =
                    unsafe { (*xsums.get_unchecked(base), *xsums.get_unchecked(base + 1)) };
                // Two accumulator chains: consecutive `i128` multiply chains are independent, so
                // one group's multiply latency overlaps the next; the value is the single-column
                // row's, exactly.
                let mut a0 = acc[c];
                let mut a1 = 0i128;
                fold_affine(&mut a0, slope_lo, intercept_lo, s_lo, dot_lo, x_lo);
                fold_affine(&mut a1, slope_hi, intercept_hi, s_hi, dot_hi, x_hi);
                acc[c] = a0 + a1;
                c += 1;
            }
            g += 2;
        }
        c0 = c1;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::too_many_lines,
        reason = "test-only fixture arithmetic on bounded small values; not extracted"
    )]

    use super::super::portable::block_xsums;
    use super::super::quant_act;
    use super::*;

    /// xorshift64: the same deterministic stream `chart::tests` uses for its fixtures.
    fn next_rand(state: &mut u64) -> u64 {
        let mut s = *state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *state = s;
        s
    }

    /// `n` small Q32.32 activations in `[-2048, 2047]`, from a deterministic stream.
    fn random_x(n: usize, seed: u64) -> Vec<i64> {
        let mut state = seed;
        let mut x: Vec<i64> = Vec::with_capacity(n);
        while x.len() < n {
            x.push((next_rand(&mut state) % 4096) as i64 - 2048);
        }
        x
    }

    /// A `rows × n_in` `Q5_K` payload of random bytes with every block's `f16` scales
    /// overwritten, so each block is well formed while its packed scales, `qh` and `qs` bytes
    /// are random (`chart::tests::random_payload`, narrowed to the `Q5_K` layout).
    fn q5_k_payload(rows: usize, n_in: usize, d: u16, dmin: u16, seed: u64) -> Vec<u8> {
        let blocks_per_row = n_in / QK_K;
        let row_bytes = blocks_per_row * Q5_K_BLOCK_BYTES;
        let mut raw = vec![0u8; rows * row_bytes];
        let mut state = seed;
        let mut i = 0usize;
        while i < raw.len() {
            raw[i] = (next_rand(&mut state) & 0xff) as u8;
            i += 1;
        }
        let mut block = 0usize;
        while block < rows * blocks_per_row {
            let o = block * Q5_K_BLOCK_BYTES;
            raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
            raw[o + 2..o + 4].copy_from_slice(&dmin.to_le_bytes());
            block += 1;
        }
        raw
    }

    /// `k` activation columns for an `n_in`-wide row: each column quantized by [`quant_act`],
    /// the per-column `Σ xq` appended column-major (`xs[c·groups + g]`), the layout
    /// [`q5_k_row_kcols_avx2`] reads.
    #[cfg(target_arch = "x86_64")]
    fn q5_k_columns(n_in: usize, k: usize, seed: u64) -> (Vec<QuantAct>, Vec<i32>, usize) {
        let groups = n_in / ACT_QK;
        let mut acts: Vec<QuantAct> = Vec::with_capacity(k);
        let mut xs: Vec<i32> = Vec::with_capacity(k * groups);
        let mut c = 0usize;
        while c < k {
            let column_seed = seed ^ (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let q = quant_act(&random_x(n_in, column_seed)).expect("small activations dequantize");
            xs.extend_from_slice(&block_xsums(&q.codes));
            acts.push(q);
            c += 1;
        }
        (acts, xs, groups)
    }

    /// Exact `f64` value of an `f16` bit pattern (`dequantize_row_q5_K`'s `GGML_FP16_TO_FP32`
    /// step, widened): every `f16` is dyadic with at most 11 significant bits, so the decode is
    /// exact in `f64`.
    fn f16_bits_f64(h: u16) -> f64 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let e = i32::from((h >> 10) & 0x1f);
        let m = f64::from(h & 0x3ff);
        if e == 0 {
            sign * m * 2f64.powi(-24)
        } else {
            sign * ((1024.0 + m) / 1024.0) * 2f64.powi(e - 15)
        }
    }

    /// The exact real value of the kernel's pre-rounding accumulator: `acc` counts Q32.32·Q32.32
    /// units, so the real dot is `acc / 2^64` (the shift is exact in `f64`).
    fn acc_real(acc: i128) -> f64 {
        acc as f64 / 2f64.powi(64)
    }

    /// ggml's shared `get_scale_min_k4` (`ggml-quants.c`), the test oracle's own decode.
    fn llama_get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    }

    /// One block's 256 weights by llama.cpp's `dequantize_row_q5_K` arithmetic, in `f64`: the
    /// independent reference the tests compare the kernels against. Every weight is a dyadic
    /// `d·sc·q − dmin·m` on f16-exact scales, exact in `f64` per weight.
    fn llama_q5_k_dequant_block(blk: &[u8]) -> [f64; QK_K] {
        let d = f16_bits_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_bits_f64(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[Q5_K_QH_OFF..Q5_K_QH_OFF + 32];
        let mut ql = &blk[Q5_K_QL_OFF..];
        let mut out = [0f64; QK_K];
        let mut o = 0usize;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        while o < QK_K {
            let (sc0, m0) = llama_get_scale_min_k4(is, scales);
            let (sc1, m1) = llama_get_scale_min_k4(is + 1, scales);
            let d1 = d * f64::from(sc0);
            let mm1 = dmin * f64::from(m0);
            let d2 = d * f64::from(sc1);
            let mm2 = dmin * f64::from(m1);
            let mut l = 0usize;
            while l < 32 {
                out[o + l] =
                    d1 * (f64::from(ql[l] & 0x0F) + if qh[l] & u1 != 0 { 16.0 } else { 0.0 }) - mm1;
                l += 1;
            }
            let mut l = 0usize;
            while l < 32 {
                out[o + 32 + l] =
                    d2 * (f64::from(ql[l] >> 4) + if qh[l] & u2 != 0 { 16.0 } else { 0.0 }) - mm2;
                l += 1;
            }
            ql = &ql[32..];
            o += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        out
    }

    /// The kernel's dot equals the `f64` dequantize-then-dot of the same bytes on random
    /// blocks: the largest absolute difference and the relative error stay inside the `f64`
    /// rounding the reference itself pays (about 600 exact-arithmetic operations per block, each
    /// at most half an `f64` ulp of a partial sum bounded by `Σ|w·x̂|`, so the bound is
    /// `1200·blocks·2^-52·Σ|w·x̂|`; the kernel side is exact integers with one final `i128`→`f64`
    /// rounding).
    #[test]
    fn q5_k_rows_match_the_f64_dequantized_reference() {
        // `d = 36.0`, `dmin = 0.25`: both finite and non-trivial, so every term carries the
        // affine `dmin·m` part and an `f16` exponent other than zero.
        const D: u16 = 0x4220;
        const DMIN: u16 = 0x3400;
        let mut seed = 0x359d_0c5f_a4b1_8822u64;
        let mut max_abs = 0f64;
        let mut max_rel = 0f64;
        for blocks in [1usize, 2, 4] {
            let n_in = blocks * QK_K;
            let row_bytes = blocks * Q5_K_BLOCK_BYTES;
            let raw = q5_k_payload(2, n_in, D, DMIN, seed);
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            for r in 0..2 {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                let q = quant_act(&random_x(n_in, seed ^ blocks as u64))
                    .expect("small activations quantize");
                let xsums = block_xsums(&q.codes);
                let acc = q8act_q5_k_row_fast(row, blocks, &q, &xsums, false)
                    .expect("finite block scales");
                let kernel_real = acc_real(acc);
                let mut ref_dot = 0f64;
                let mut sumabs = 0f64;
                for b in 0..blocks {
                    let blk = &row[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
                    let w = llama_q5_k_dequant_block(blk);
                    let mut l = 0usize;
                    while l < QK_K {
                        let lane = b * QK_K + l;
                        let xhat = (q.scales()[lane / ACT_QK] as f64) * f64::from(q.codes()[lane])
                            / 2f64.powi(32);
                        let term = w[l] * xhat;
                        ref_dot += term;
                        sumabs += term.abs();
                        l += 1;
                    }
                }
                let diff = (kernel_real - ref_dot).abs();
                let bound = 1200.0 * blocks as f64 * 2f64.powi(-52) * sumabs;
                assert!(
                    diff <= bound,
                    "blocks {blocks} row {r}: |kernel − f64 ref| = {diff:e} exceeds the \
                     f64-rounding bound {bound:e} (Σ|w·x̂| = {sumabs:e})"
                );
                max_abs = max_abs.max(diff);
                max_rel = max_rel.max(diff / sumabs);
            }
        }
        println!("q5_k f64 reference: max |diff| = {max_abs:e}, max relative error = {max_rel:e}");
    }

    /// The kernel agrees with llama.cpp's own arithmetic on a hand-built block with known
    /// nibbles and high bits, and the hand-computed weights and dot match to the last `f64` bit
    /// (every value is a dyadic multiple of `0.5` below `2^22`, exact in `f64` on both sides).
    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the hand weights are dyadic half-multiples below 2^22, and exact equality is \
                  the property under test"
    )]
    fn q5_k_matches_llama_arithmetic_on_a_hand_block() {
        // Scales bytes exercising both `get_scale_min_k4` branches (j < 4 direct, j >= 4
        // assembled from a low nibble plus two high bits): the decoded pairs are
        // (21,25), (38,42), (55,59), (8,13), (62,28), (63,29), (48,31), (49,9).
        const SCALES: [u8; 12] = [
            0xd5, 0xe6, 0xf7, 0xc8, 0x59, 0x6a, 0x7b, 0x0d, 0xce, 0xdf, 0xf0, 0x91,
        ];
        const D: u16 = 0x3c00; // 1.0
        const DMIN: u16 = 0x3800; // 0.5

        // Hand weights: `d·sc·q5 − dmin·m` with the fifth bits read off `qh` below.
        const SPOTS: [(usize, f64); 10] = [
            (0, 470.5),    // q5 = 7 + 16·1 = 23, sub-block 0: 21·23 − 12.5
            (1, 134.5),    // q5 = 7 (qh[1] bit 0 clear): 21·7 − 12.5
            (2, 134.5),    // q5 = 7 (qh[2] = 0)
            (32, 777.0),   // high plane, q5 = 5 + 16 = 21, sub-block 1: 38·21 − 21
            (64, 1235.5),  // q5 = 23, sub-block 2: 55·23 − 29.5
            (96, 161.5),   // high plane, q5 = 21, sub-block 3: 8·21 − 6.5
            (128, 1412.0), // q5 = 23, sub-block 4: 62·23 − 14
            (160, 1308.5), // high plane, q5 = 21, sub-block 5: 63·21 − 14.5
            (192, 1088.5), // q5 = 23, sub-block 6: 48·23 − 15.5
            (224, 1024.5), // high plane, q5 = 21, sub-block 7: 49·21 − 4.5
        ];
        let mut blk = [0u8; Q5_K_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&D.to_le_bytes());
        blk[2..4].copy_from_slice(&DMIN.to_le_bytes());
        blk[4..16].copy_from_slice(&SCALES);
        // qh[0] = 0xff gives lanes 0, 32, 64, 96, 128, 160, 192, 224 their fifth bit; qh[1] =
        // 0xaa gives lanes 33, 97, 161, 225 theirs; every other qh byte is clear.
        blk[Q5_K_QH_OFF] = 0xff;
        blk[Q5_K_QH_OFF + 1] = 0xaa;
        let mut l = 0usize;
        while l < QK_K / 2 {
            blk[Q5_K_QL_OFF + l] = 0x57; // low nibble 7, high nibble 5
            l += 1;
        }
        let w = llama_q5_k_dequant_block(&blk);
        for (lane, want) in SPOTS {
            assert_eq!(w[lane], want, "hand weight of lane {lane}");
        }
        // The dot against alternating ±1 codes (scale 2^32, so the dequantized activation is
        // the code itself), compared against the reference arithmetic's own dot.
        let codes: Vec<i8> = (0..QK_K).map(|j| if j % 2 == 0 { 1 } else { -1 }).collect();
        let q = QuantAct::from_parts(vec![1i64 << 32; ACT_QK], codes.clone());
        let xsums = block_xsums(&codes);
        let acc = q8act_q5_k_row_fast(&blk, 1, &q, &xsums, false).expect("finite scales");
        let ref_dot: f64 = w
            .iter()
            .zip(codes.iter())
            .map(|(wi, c)| wi * f64::from(*c))
            .sum();
        assert!(
            (acc_real(acc) - ref_dot).abs() < 1e-9,
            "hand dot: kernel {} vs llama arithmetic {ref_dot}",
            acc_real(acc)
        );
        #[cfg(target_arch = "x86_64")]
        if super::super::x86::avx2() {
            // SAFETY: AVX2 was detected; the block and column hold the geometry above.
            let acc_avx = unsafe { q5_k_row_avx2(&blk, 1, &q.codes, &q.scales, &xsums) }
                .expect("finite scales");
            assert!(
                (acc_real(acc_avx) - ref_dot).abs() < 1e-9,
                "hand dot (AVX2): kernel {} vs llama arithmetic {ref_dot}",
                acc_real(acc_avx)
            );
        }
    }

    /// The kernel's value is linear in the activation codes bit for bit: every group fold is one
    /// exact `i128` product chain (`w_scale·Σ q·xq − w_min·Σ xq`, scaled by the block's
    /// activation scale), so `acc(x + y) = acc(x) + acc(y)` and `acc(2x) = 2·acc(x)` exactly, on
    /// the scalar row and on the multi-column kernel alike.
    #[test]
    #[allow(
        clippy::similar_names,
        reason = "the linearity property names its two operands `a` and `b` and their folds \
                  accordingly"
    )]
    fn q5_k_row_is_linear_in_the_activation_codes() {
        let raw = q5_k_payload(1, 2 * QK_K, 0x3c00, 0x3400, 0x1dea_5e5b_a171_9d3bu64);
        let mut state = 0x97b0_c1e5_6a33_1f04u64;
        let mut a: Vec<i8> = Vec::with_capacity(2 * QK_K);
        let mut b: Vec<i8> = Vec::with_capacity(2 * QK_K);
        let mut i = 0usize;
        while i < 2 * QK_K {
            a.push(((next_rand(&mut state) % 127) as i64 - 63) as i8);
            b.push(((next_rand(&mut state) % 127) as i64 - 63) as i8);
            i += 1;
        }
        let scales = vec![1i64 << 37; (2 * QK_K) / ACT_QK];
        let qa = QuantAct::from_parts(scales.clone(), a.clone());
        let qb = QuantAct::from_parts(scales.clone(), b.clone());
        let qab = QuantAct::from_parts(
            scales.clone(),
            a.iter().zip(b.iter()).map(|(x, y)| x + y).collect(),
        );
        let q2a = QuantAct::from_parts(scales, a.iter().map(|x| 2 * x).collect());
        let acc_a = q8act_q5_k_row_fast(&raw, 2, &qa, &block_xsums(qa.codes()), false)
            .expect("finite scales");
        let acc_b = q8act_q5_k_row_fast(&raw, 2, &qb, &block_xsums(qb.codes()), false)
            .expect("finite scales");
        let acc_ab = q8act_q5_k_row_fast(&raw, 2, &qab, &block_xsums(qab.codes()), false)
            .expect("finite scales");
        let acc_2a = q8act_q5_k_row_fast(&raw, 2, &q2a, &block_xsums(q2a.codes()), false)
            .expect("finite scales");
        assert_eq!(
            acc_ab,
            acc_a + acc_b,
            "scalar row: acc(a + b) != acc(a) + acc(b)"
        );
        assert_eq!(acc_2a, 2 * acc_a, "scalar row: acc(2a) != 2·acc(a)");
        #[cfg(target_arch = "x86_64")]
        if super::super::x86::avx2() {
            let mut accs_ab = vec![0i128; 1];
            // SAFETY: AVX2 was detected; one row of two blocks and one column of the geometry
            // above.
            let got_ab = unsafe {
                q5_k_row_kcols_avx2(
                    &raw,
                    2,
                    core::slice::from_ref(&qab),
                    &block_xsums(qab.codes()),
                    &mut accs_ab,
                )
            };
            assert!(got_ab.is_some(), "kcols refused a well-formed row");
            let mut accs_a = vec![0i128; 1];
            let mut accs_b = vec![0i128; 1];
            // SAFETY: same geometry as the `qab` call.
            unsafe {
                let got_a = q5_k_row_kcols_avx2(
                    &raw,
                    2,
                    core::slice::from_ref(&qa),
                    &block_xsums(qa.codes()),
                    &mut accs_a,
                );
                let got_b = q5_k_row_kcols_avx2(
                    &raw,
                    2,
                    core::slice::from_ref(&qb),
                    &block_xsums(qb.codes()),
                    &mut accs_b,
                );
                assert!(
                    got_a.is_some() && got_b.is_some(),
                    "kcols refused a well-formed row"
                );
            }
            assert_eq!(
                accs_ab[0],
                accs_a[0] + accs_b[0],
                "multi-column kernel: acc(a + b) != acc(a) + acc(b)"
            );
        }
    }

    /// `q5_k_row_kcols_avx2` column `c` is the single-column `q5_k_row_avx2` (and portable
    /// `q8act_q5_k_row_fast`) value for column `c`, word for word, on every `Q5_K` geometry —
    /// one, two and four super-blocks per row, `k` in `{1, 3, 8, 17}` — and both refuse a row
    /// whose block scale is `Inf`.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q5_k_kcols_matches_single_column_calls() {
        const GEOMS: [usize; 3] = [1, 2, 4]; // super-blocks per row
        const KS: [usize; 4] = [1, 3, 8, 17];
        // `dmin = 0.25` keeps the affine `dmin·m` term non-zero, so a kernel that dropped it
        // would diverge here rather than on a zero.
        const D: u16 = 0x3c00;
        const DMIN: u16 = 0x3400;
        if !super::super::x86::avx2() {
            return;
        }
        let mut seed = 0x6b1c_5eed_9a2d_7e4fu64;
        for blocks in GEOMS {
            let n_in = blocks * QK_K;
            let row_bytes = blocks * Q5_K_BLOCK_BYTES;
            let raw = q5_k_payload(2, n_in, D, DMIN, seed);
            let inf = q5_k_payload(2, n_in, 0x7c00, DMIN, seed);
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            for k in KS {
                let (acts, xs, groups) = q5_k_columns(n_in, k, seed ^ k as u64);
                let mut r = 0usize;
                while r < 2 {
                    let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let mut acc = vec![0i128; k];
                    // SAFETY: AVX2 was detected above; the row holds `blocks` super-blocks of
                    // this geometry and every column holds `8·blocks` groups of codes/scales.
                    let got = unsafe { q5_k_row_kcols_avx2(row, blocks, &acts, &xs, &mut acc) };
                    assert!(
                        got.is_some(),
                        "q5_k kcols refused blocks {blocks} n_in {n_in} row {r}"
                    );
                    let mut c = 0usize;
                    while c < k {
                        let window = &xs[c * groups..(c + 1) * groups];
                        // SAFETY: same geometry as the multi-column call.
                        let one_avx = unsafe {
                            q5_k_row_avx2(row, blocks, &acts[c].codes, &acts[c].scales, window)
                        };
                        assert_eq!(
                            Some(acc[c]),
                            one_avx,
                            "q5_k kcols (blocks {blocks}, k {k}) row {r} column {c} diverged \
                             from the AVX2 single-column call"
                        );
                        let one = q8act_q5_k_row_fast(row, blocks, &acts[c], window, false);
                        assert_eq!(
                            Some(acc[c]),
                            one,
                            "q5_k kcols (blocks {blocks}, k {k}) row {r} column {c} diverged \
                             from the portable single-column call"
                        );
                        c += 1;
                    }
                    r += 1;
                }
                // Extreme scale: a non-finite `d` is the single-column row's refusal, identical
                // for every column and therefore for the multi-column kernel.
                let mut acc = vec![0i128; k];
                // SAFETY: same geometry as the finite payload.
                let got =
                    unsafe { q5_k_row_kcols_avx2(&inf[..row_bytes], blocks, &acts, &xs, &mut acc) };
                assert!(
                    got.is_none(),
                    "q5_k kcols must refuse a non-finite block scale (blocks {blocks}, k {k})"
                );
                // SAFETY: same geometry as the finite payload.
                let one = unsafe {
                    q5_k_row_avx2(
                        &inf[..row_bytes],
                        blocks,
                        &acts[0].codes,
                        &acts[0].scales,
                        &xs[..groups],
                    )
                };
                assert!(
                    one.is_none(),
                    "the single-column q5_k row must refuse the same payload"
                );
            }
        }
    }

    /// The first `Q5_K` super-block of `blk.0.ffn_down_exps.weight` in the served
    /// `Qwen4-35B-A3B-UD-Q4_K_XL` shard, checked against a Python dequantisation of the same
    /// bytes (llama.cpp's `dequantize_row_q5_K` formulas in `f64`).
    ///
    /// How the bytes were located: `gguf_dump.py`'s header parse of shard 1 gives 911 tensors
    /// and puts the data section at file byte 11006552; the tensor directory entry
    /// `blk.0.ffn_down_exps.weight` (ggml type 13 = `Q5_K`, dims `[512, 2048, 256]`, so rows of
    /// 512 weights = 2 super-blocks) sits at data offset 13502190080, and the block below is
    /// that tensor's first 176 bytes. The Python side dequantised those bytes and dotted them
    /// against the same codes and scale as the test (`c_j = (7j mod 15) − 7`, `S = 2^32`, so the
    /// dequantized activation is the code): dot `8254.229797363281`,
    /// `Σ|w·x̂| = 582241.2619628906`,
    /// with `d = 0.042938232421875` (bits `0x297f`), `dmin = 30.8125` (bits `0x4fb4`), scales
    /// `0x70 5e d6 3e 36 04 27 14 a2 f5 b1 bb` decoding to
    /// `(48,54), (30,4), (22,39), (62,20), (18,10), (21,15), (49,11), (11,11)` and weights
    /// beginning `-1604.10498046875, -1602.0439453125, -1653.56982421875, -1606.166015625`.
    ///
    /// Bound: the Python reference is a sum of 256 dyadic terms — every partial sum stays a
    /// multiple of `2^-22` below `2^20`, so the reference is itself exact in `f64` — and the
    /// kernel rounds once (`i128`→`f64`, at most `2^-52·|value| ≈ 8.7e-13` here). The assert
    /// keeps three orders of magnitude of slack; the scale/scale-pair checks are exact.
    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the Python fixture values are dyadic and exact equality is the property under \
                  test"
    )]
    #[allow(
        clippy::unreadable_literal,
        reason = "the floats are Python's verbatim repr of the real block's values; separators \
                  would blur the transcription"
    )]
    fn q5_k_real_ffn_down_exps_block_matches_the_python_reference() {
        const BLOCK: [u8; Q5_K_BLOCK_BYTES] = [
            0x7f, 0x29, 0xb4, 0x4f, 0x70, 0x5e, 0xd6, 0x3e, 0x36, 0x04, 0x27, 0x14, 0xa2, 0xf5,
            0xb1, 0xbb, 0x57, 0xef, 0xf0, 0xff, 0xa5, 0x7e, 0x7e, 0x66, 0xc9, 0xd7, 0xde, 0x48,
            0x68, 0xc0, 0x6c, 0xcc, 0xcd, 0x08, 0x01, 0xc2, 0xcc, 0x91, 0x86, 0x41, 0xac, 0xc3,
            0xd3, 0xfd, 0xfd, 0xd8, 0xa9, 0xde, 0xed, 0x8e, 0xe5, 0xcc, 0x6a, 0xdc, 0x8c, 0xa9,
            0xe3, 0x3f, 0x0d, 0xd9, 0xb5, 0xcd, 0x37, 0xc7, 0xa4, 0xeb, 0x8a, 0x22, 0xce, 0x61,
            0x50, 0x53, 0x8c, 0x75, 0x22, 0x67, 0x50, 0xdd, 0x93, 0x2d, 0x02, 0x11, 0xe7, 0xfc,
            0xe3, 0xed, 0x0e, 0x42, 0x0e, 0xc1, 0x60, 0x95, 0xe4, 0xea, 0x51, 0x2a, 0x4b, 0x15,
            0xbe, 0xac, 0x36, 0xbf, 0x21, 0xbf, 0x52, 0x00, 0xf6, 0x06, 0x00, 0x0c, 0x8c, 0x71,
            0x9b, 0x0e, 0x8a, 0x04, 0x8c, 0xf2, 0x11, 0xcc, 0x0b, 0xb2, 0xbc, 0xba, 0x08, 0xfd,
            0x0d, 0x69, 0xbc, 0x8d, 0x98, 0xe9, 0x76, 0xc9, 0x87, 0xc9, 0xed, 0xca, 0xa3, 0x0f,
            0x2c, 0xd5, 0x72, 0xd6, 0x08, 0xcf, 0x38, 0x9a, 0xf1, 0x82, 0xc0, 0x07, 0xb1, 0x2c,
            0x5b, 0xc4, 0x8d, 0x3a, 0x00, 0x69, 0xf7, 0x1f, 0xfe, 0xa1, 0xae, 0x00, 0xae, 0xdb,
            0x9f, 0x1b, 0x78, 0xcc, 0xc1, 0xa8, 0x86, 0x73,
        ];
        const PYTHON_DOT: f64 = 8254.229797363281;
        // The eight `(scale, min)` pairs, exactly as Python decoded them.
        const PAIRS: [(u8, u8); 8] = [
            (48, 54),
            (30, 4),
            (22, 39),
            (62, 20),
            (18, 10),
            (21, 15),
            (49, 11),
            (11, 11),
        ];
        // First eight weights, exactly as Python printed them (dyadic, f64-exact).
        const WEIGHTS8: [f64; 8] = [
            -1604.10498046875,
            -1602.0439453125,
            -1653.56982421875,
            -1606.166015625,
            -1610.2880859375,
            -1639.142578125,
            -1639.142578125,
            -1645.32568359375,
        ];
        // d, dmin and the scale pairs, exactly as Python decoded them.
        assert_eq!(
            f16_bits_f64(u16::from_le_bytes([BLOCK[0], BLOCK[1]])),
            0.042938232421875
        );
        assert_eq!(
            f16_bits_f64(u16::from_le_bytes([BLOCK[2], BLOCK[3]])),
            30.8125
        );
        let sc: [u8; Q4_K_SCALE_SIZE] = BLOCK[4..16].try_into().expect("12 scale bytes");
        let mut j = 0usize;
        while j < 8 {
            assert_eq!(
                quant::q4_k_scale_min(&sc, j),
                PAIRS[j],
                "scale pair {j} of the real block"
            );
            j += 1;
        }
        // First eight weights, exactly as Python printed them (dyadic, f64-exact).
        let w = llama_q5_k_dequant_block(&BLOCK);
        let mut l = 0usize;
        while l < 8 {
            assert_eq!(w[l], WEIGHTS8[l], "weight {l} of the real block");
            l += 1;
        }
        // The same activation Python dotted against: codes `(7j mod 15) − 7`, scale `2^32`.
        let codes: Vec<i8> = (0..QK_K)
            .map(|j| {
                let c = ((7 * (j % 15)) % 15) as i32 - 7;
                c as i8
            })
            .collect();
        let q = QuantAct::from_parts(vec![1i64 << 32; ACT_QK], codes.clone());
        let xsums = block_xsums(&codes);
        let acc = q8act_q5_k_row_fast(&BLOCK, 1, &q, &xsums, false).expect("finite scales");
        assert!(
            (acc_real(acc) - PYTHON_DOT).abs() < 1e-9,
            "real block dot: kernel {} vs Python {PYTHON_DOT}",
            acc_real(acc)
        );
        #[cfg(target_arch = "x86_64")]
        if super::super::x86::avx2() {
            // SAFETY: AVX2 was detected; the block and column hold the geometry above.
            let acc_avx = unsafe { q5_k_row_avx2(&BLOCK, 1, &q.codes, &q.scales, &xsums) }
                .expect("finite scales");
            assert!(
                (acc_real(acc_avx) - PYTHON_DOT).abs() < 1e-9,
                "real block dot (AVX2): kernel {} vs Python {PYTHON_DOT}",
                acc_real(acc_avx)
            );
        }
    }
}
