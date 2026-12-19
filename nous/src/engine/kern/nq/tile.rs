//! Multi-column and two-column AVX2 Q8 sign-dot tiles.

#[cfg(target_arch = "x86_64")]
use super::code::ColRef;

/// The horizontal sum of one `i32` lane accumulator as `i64`.
///
/// [`CodeTerms::new`] admits only activations whose eight shifted lane sums total at most
/// `i32::MAX` (`norm·4064 ≤ i32::MAX`), which bounds each lane as well: every partial sum here —
/// each lane, the halves' add, each adjacent pair, and the total — is bounded by that total in
/// absolute value and stays inside `i32`, so the wrapping adds are exact. That is why the fold is
/// two `vphaddd` on a four-lane vector instead of a widening to `i64` before every add: the bound
/// already rules out the wrap the wide form was guarding against.
///
/// # Safety
///
/// The host CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn lane_sum(lane: std::arch::x86_64::__m256i) -> i64 {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm_add_epi32, _mm_cvtsi128_si32,
        _mm_hadd_epi32,
    };
    // SAFETY: the caller names AVX2.
    let quarters = _mm_add_epi32(
        _mm256_castsi256_si128(lane),
        _mm256_extracti128_si256::<1>(lane),
    );
    let pairs = _mm_hadd_epi32(quarters, quarters);
    let total = _mm_hadd_epi32(pairs, pairs);
    i64::from(_mm_cvtsi128_si32(total))
}

/// Fold one factor row's weight words against **eight** activation columns: the word's bit
/// expansion (broadcast, `vpsrlvd`, two `vpshufb`, `vpand`) is built once per 32-term block and
/// folded against all eight columns, and only the `vpmaddubsw`/`vpaddw` chains repeat per column.
/// A run of `group` blocks with one scale (the NQ quantizer's shape) folds its pair sums in `i16`
/// and pays one `vpmaddwd`/`vpsllvd`/`vpaddd` per run instead of one per block.
///
/// `out` receives each column's **sign dot** `sum − 2·selected`, not just the selection: the fold
/// and the shift run once per column per row here, where the caller's separate pass over the
/// eight results would reload them, re-check the same bounds and pay a second call. A fold that
/// would leave `i64` returns `None`, so the caller's exact per-row loop forms the same value in
/// `i128` instead of this loop wrapping one.
///
/// This is the same arithmetic as eight [`code_select_block_avx2`] calls: each column's codes,
/// shift vectors, `e_min` and `sum` are read independently, and [`CodeTerms::new`]'s per-column
/// bounds make every lane sum exact, so each column's output equals the single-column kernel's
/// selection folded with `sum − 2·selected`. Its safe twin is [`code_sign_dot_twin`], which the
/// equality tests take as the specification. The row count is one by construction: eight column
/// accumulators plus the five selector constants and the two per-column loads fill the vector
/// register file, and a second row spills.
///
/// # Safety
///
/// The host CPU supports AVX2. For each column: `len <= codes.len()`, `scales.len() >=
/// len.div_ceil(32)`, `shift_vecs` covers `len.div_ceil(32)` blocks, `e_min` is the smallest
/// block exponent, `sum` is that column's dequantized total, `words.len() >= len.div_ceil(32)`,
/// and the [`CodeTerms::new`] bounds hold. `group` is `1` or a run of equal scales with
/// `2·127·group ≤ 32767`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "loadu admits the unaligned block pointer"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the one-run whole-row body and the general run loop share every load, shuffle \
              and accumulator declaration; factoring one out would duplicate the plane decode \
              the function exists to keep in registers"
)]
pub(super) unsafe fn code_select_row_c_avx2<const C: usize>(
    cols: &[ColRef<'_>; 8],
    words: &[u32],
    len: usize,
    group: usize,
    out: &mut [i64; 8],
) -> Option<()> {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_and_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_min_epu8, _mm256_set1_epi16,
        _mm256_set1_epi32, _mm256_set1_epi8, _mm256_setr_epi32, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_sllv_epi32, _mm256_srlv_epi32,
    };
    let blocks = len.div_ceil(32);
    let digit_mask = _mm256_set1_epi32(0x0804_0201);
    let bit_at = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let repeat = _mm256_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12,
        12, 12, 12,
    );
    let one = _mm256_set1_epi8(1);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); C];
    // A run of equal scales: fold its block pair sums in `i16` and shift once. `uniform_group`
    // gave every column the same run and `2·127·group ≤ 32767`; a `group` of one leaves the
    // per-block loop below untouched.
    let run = if group >= 2 && group <= blocks {
        group
    } else {
        1
    };
    let mut b = 0usize;
    if run >= 2 && run == blocks {
        // One run covers the whole row: every `len` term shares one scale, so eight `i16` pair
        // accumulators carry the row and one shift per column lands it in `acc`. That is the whole
        // register file the row needs, so nothing spills; the two-set form below (a `pair` set and
        // the `acc` set live together) costs a store and a load per column and block when the run
        // does not cover the row, which is what the widths past 1,024 pay.
        let mut pair = [_mm256_setzero_si256(); C];
        while b < blocks {
            let word = words[b];
            let spread = _mm256_srlv_epi32(_mm256_set1_epi32(word.cast_signed()), bit_at);
            let nibble = _mm256_shuffle_epi8(spread, repeat);
            // The masked byte is one of `1, 2, 4, 8` (or zero): `min(x, 1)` is the selector.
            let select = _mm256_min_epu8(_mm256_and_si256(nibble, digit_mask), one);
            let mut c = 0usize;
            while c < C {
                // SAFETY: the caller's per-column bounds cover the plane at `b`.
                let plane = unsafe {
                    _mm256_loadu_si256(cols[c].codes.as_ptr().add(b * 32).cast::<__m256i>())
                };
                pair[c] = _mm256_add_epi16(pair[c], _mm256_maddubs_epi16(select, plane));
                c += 1;
            }
            b += 1;
        }
        let mut c = 0usize;
        while c < C {
            let part = _mm256_madd_epi16(pair[c], ones);
            // SAFETY: the row is one run, so its shift vector is block 0's and the caller's bounds
            // cover it.
            let sv = unsafe { _mm256_loadu_si256(cols[c].shift_vecs.as_ptr().cast::<__m256i>()) };
            acc[c] = _mm256_sllv_epi32(part, sv);
            c += 1;
        }
    }
    if run >= 2 {
        while b + run <= blocks {
            let mut pair = [_mm256_setzero_si256(); C];
            let mut k = 0usize;
            while k < run {
                let word = words[b + k];
                let spread = _mm256_srlv_epi32(_mm256_set1_epi32(word.cast_signed()), bit_at);
                let nibble = _mm256_shuffle_epi8(spread, repeat);
                // The masked byte is one of `1, 2, 4, 8` (or zero): `min(x, 1)` is the selector.
                let select = _mm256_min_epu8(_mm256_and_si256(nibble, digit_mask), one);
                let mut c = 0usize;
                while c < C {
                    // SAFETY: the caller's per-column bounds cover the plane at `b + k`.
                    let plane = unsafe {
                        _mm256_loadu_si256(
                            cols[c].codes.as_ptr().add((b + k) * 32).cast::<__m256i>(),
                        )
                    };
                    pair[c] = _mm256_add_epi16(pair[c], _mm256_maddubs_epi16(select, plane));
                    c += 1;
                }
                k += 1;
            }
            let mut c = 0usize;
            while c < C {
                let part = _mm256_madd_epi16(pair[c], ones);
                // SAFETY: the run's blocks share one scale, so the first block's shift vector is
                // the run's, and the caller's bounds cover it.
                let sv = unsafe {
                    _mm256_loadu_si256(cols[c].shift_vecs.as_ptr().add(b).cast::<__m256i>())
                };
                acc[c] = _mm256_add_epi32(acc[c], _mm256_sllv_epi32(part, sv));
                c += 1;
            }
            b += run;
        }
    }
    while b < blocks {
        let word = words[b];
        let spread = _mm256_srlv_epi32(_mm256_set1_epi32(word.cast_signed()), bit_at);
        let nibble = _mm256_shuffle_epi8(spread, repeat);
        // The masked byte is one of `1, 2, 4, 8` (or zero): `min(x, 1)` is the selector.
        let select = _mm256_min_epu8(_mm256_and_si256(nibble, digit_mask), one);
        let mut c = 0usize;
        while c < C {
            // SAFETY: the caller's per-column bounds cover both planes at block `b`.
            let plane =
                unsafe { _mm256_loadu_si256(cols[c].codes.as_ptr().add(b * 32).cast::<__m256i>()) };
            let sv =
                unsafe { _mm256_loadu_si256(cols[c].shift_vecs.as_ptr().add(b).cast::<__m256i>()) };
            let pair = _mm256_maddubs_epi16(select, plane);
            let part = _mm256_madd_epi16(pair, ones);
            acc[c] = _mm256_add_epi32(acc[c], _mm256_sllv_epi32(part, sv));
            c += 1;
        }
        b += 1;
    }
    let mut c = 0usize;
    while c < C {
        // SAFETY: AVX2 is the caller's contract; the lane bound makes the fold exact.
        let lanes = unsafe { lane_sum(acc[c]) };
        // `lanes · 2^e_min` is the column's selection over every block in dequantized units.
        // `CodeTerms::new` bounded one column's whole dequantized total by `i64`
        // (`scale_sum·4064 ≤ i64::MAX`), so `e_min < 64` and the shift is exact.
        let selected = lanes.wrapping_shl(cols[c].e_min);
        out[c] = cols[c].sum.checked_sub(selected.checked_mul(2)?)?;
        c += 1;
    }
    Some(())
}

/// Fold one row block's weight words against **two** activation columns: the word's bit
/// expansion (broadcast, `vpsrlvd`, two `vpshufb`, `vpand`) is shared, and only the two
/// `vpmaddubsw`/`vpmaddwd`/`vpsllvd`/`vpaddd` chains are per column.
///
/// This is the same arithmetic as two [`code_select_block_avx2`] calls: each column's codes,
/// shift vectors and `e_min` are read independently, and [`CodeTerms::new`]'s per-column bounds
/// make both lane sums exact. Each column's result therefore equals the single-column kernel's
/// word for word.
///
/// # Safety
///
/// The host CPU supports AVX2. For each column: `len <= codes.len()`, `scales.len() >=
/// len.div_ceil(32)`, `shift_vecs` covers `len.div_ceil(32)` blocks, `e_min` is the smallest
/// block exponent, `words` covers `rows` rows of `len` terms at `stride >= len.div_ceil(32)`,
/// `out_a.len() >= R` and `out_b.len() >= R`, and the [`CodeTerms::new`] bounds hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_ptr_alignment,
    reason = "two columns' readers and their outputs; the arguments are the pair's input, and loadu admits the unaligned block pointer"
)]
pub(super) unsafe fn code_select_block2_avx2<const R: usize>(
    codes_a: &[i8],
    _scales_a: &[i64],
    shift_a: &[[i32; 8]],
    e_min_a: u32,
    codes_b: &[i8],
    _scales_b: &[i64],
    shift_b: &[[i32; 8]],
    e_min_b: u32,
    words: &[u32],
    stride: usize,
    len: usize,
    out_a: &mut [i64],
    out_b: &mut [i64],
) -> Option<()> {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_min_epu8, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_set1_epi8, _mm256_setr_epi32, _mm256_setr_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_sllv_epi32, _mm256_srlv_epi32,
    };
    let blocks = len.div_ceil(32);
    if codes_a.len() < blocks * 32
        || codes_b.len() < blocks * 32
        || shift_a.len() < blocks
        || shift_b.len() < blocks
        || stride < blocks
        || R.checked_mul(stride)? > words.len()
        || out_a.len() < R
        || out_b.len() < R
    {
        return None;
    }
    let digit_mask = _mm256_set1_epi32(0x0804_0201);
    let bit_at = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let repeat = _mm256_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12,
        12, 12, 12,
    );
    let one = _mm256_set1_epi8(1);
    let ones = _mm256_set1_epi16(1);
    let mut acc_a = [_mm256_setzero_si256(); R];
    let mut acc_b = [_mm256_setzero_si256(); R];
    let mut b = 0usize;
    while b < blocks {
        // SAFETY: `b < blocks = ceil(len/32)`; the check above covers both codes arrays (`blocks·32`
        // bytes each, zeros past `len`), both shift arrays and the word stride.
        let plane_a = unsafe { _mm256_loadu_si256(codes_a.as_ptr().add(b * 32).cast::<__m256i>()) };
        let plane_b = unsafe { _mm256_loadu_si256(codes_b.as_ptr().add(b * 32).cast::<__m256i>()) };
        let sv_a = unsafe { _mm256_loadu_si256(shift_a.as_ptr().add(b).cast::<__m256i>()) };
        let sv_b = unsafe { _mm256_loadu_si256(shift_b.as_ptr().add(b).cast::<__m256i>()) };
        let mut r = 0usize;
        while r < R {
            let word = words[r * stride + b];
            let spread = _mm256_srlv_epi32(_mm256_set1_epi32(word.cast_signed()), bit_at);
            let nibble = _mm256_shuffle_epi8(spread, repeat);
            // The masked byte is one of `1, 2, 4, 8` (or zero): `min(x, 1)` is the selector.
            let select = _mm256_min_epu8(_mm256_and_si256(nibble, digit_mask), one);
            let pair = _mm256_maddubs_epi16(select, plane_a);
            let part = _mm256_madd_epi16(pair, ones);
            acc_a[r] = _mm256_add_epi32(acc_a[r], _mm256_sllv_epi32(part, sv_a));
            let pair = _mm256_maddubs_epi16(select, plane_b);
            let part = _mm256_madd_epi16(pair, ones);
            acc_b[r] = _mm256_add_epi32(acc_b[r], _mm256_sllv_epi32(part, sv_b));
            r += 1;
        }
        b += 1;
    }
    let mut r = 0usize;
    while r < R {
        // SAFETY: AVX2 is the caller's contract; the lane bound makes each sum exact.
        let total_a = i128::from(unsafe { lane_sum(acc_a[r]) }) << e_min_a;
        let total_b = i128::from(unsafe { lane_sum(acc_b[r]) }) << e_min_b;
        out_a[r] = i64::try_from(total_a).ok()?;
        out_b[r] = i64::try_from(total_b).ok()?;
        r += 1;
    }
    Some(())
}

/// Dispatch the two-column blocked reader over a row count this monomorphises for: 2 to
/// [`NQ_BLOCK_MAX`]. Any other count returns `None` and the caller keeps the per-column entry.
///
/// # Safety
///
/// As [`code_select_block2_avx2`]: the host supports AVX2 and both readers, `words`, `stride`,
/// `len` and the two outputs cover `rows` rows of `len` terms.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    reason = "two columns' readers and their outputs; see `code_select_block2_avx2`"
)]
pub(super) unsafe fn code_select_rows2_avx2(
    codes_a: &[i8],
    scales_a: &[i64],
    shift_a: &[[i32; 8]],
    e_min_a: u32,
    codes_b: &[i8],
    scales_b: &[i64],
    shift_b: &[[i32; 8]],
    e_min_b: u32,
    words: &[u32],
    stride: usize,
    rows: usize,
    len: usize,
    out_a: &mut [i64],
    out_b: &mut [i64],
) -> Option<()> {
    macro_rules! dispatch {
        ($($r:literal),*) => {
            match rows {
                $($r => {
                    // SAFETY: the caller's contract is `rows` rows; the arm fixes `R = rows`.
                    unsafe {
                        code_select_block2_avx2::<$r>(
                            codes_a, scales_a, shift_a, e_min_a, codes_b, scales_b, shift_b,
                            e_min_b, words, stride, len, out_a, out_b,
                        )
                    }
                })*
                _ => None,
            }
        };
    }
    dispatch!(2, 3, 4, 5, 6, 7, 8)
}
