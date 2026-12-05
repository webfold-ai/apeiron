//! Q8 block activation reader and single-column AVX2 sign-dot kernels.

#[cfg(target_arch = "x86_64")]
use super::lut::{code_select_32rows_repacked_avx2, code_select_64rows_repacked_avx2};
use super::lut::{pair_enabled, repack_enabled, CodeLut, NQ_LUT_ROWS};
#[cfg(target_arch = "x86_64")]
use super::tile::{code_select_row_c_avx2, code_select_rows2_avx2};
use crate::engine::chart::{quant_act_grouped, QuantAct};
use crate::engine::kern::pow2::act_scale;

/// The Q8 block reader's safe twin: `Σ_b S_b · Σ_{bit=1} codes[j]` over `len` terms, folded block by
/// block in `i128` with no intrinsic. This is the selected sum, one half of the sign dot
/// (`Σ x̂ − 2·selected`); the block scale is applied once per 32 terms, so the twin is the
/// definition of the quantized selection, not a rearrangement of the exact Q32.32 dot.
pub(super) fn code_select_twin(codes: &[i8], scales: &[i64], words: &[u32], len: usize) -> i128 {
    let mut acc = 0i128;
    let mut i = 0usize;
    while i < len {
        let block = i / 32;
        let end = (i + 32).min(len);
        let mut inner = 0i64;
        while i < end {
            if (words[block] >> (i % 32)) & 1 == 1 {
                inner += i64::from(codes[i]);
            }
            i += 1;
        }
        acc += i128::from(scales[block]) * i128::from(inner);
    }
    acc
}

/// The Q8 block reader's safe twin: `sum - 2·selected` with the selection taken from
/// [`code_select_twin`] and narrowed exactly as the kernel narrows it. `None` is the kernel's
/// refusal: a selection that leaves `i64`, or a sign dot that leaves it, is the caller's exact
/// `i128` path. The kernel ([`code_select_row_c_avx2`]) is the intrinsic body and this is the
/// specification it is checked against, not a production route.
///
/// # Complexity
///
/// `O(len)` time; `O(len/32)` space for the words the caller already holds.
#[allow(
    dead_code,
    reason = "the kernel's safe twin: the equality tests' specification, extracted with the crate"
)]
pub(super) fn code_sign_dot_twin(
    codes: &[i8],
    scales: &[i64],
    words: &[u32],
    len: usize,
    sum: i64,
) -> Option<i64> {
    let selected = i64::try_from(code_select_twin(codes, scales, words, len)).ok()?;
    sum.checked_sub(selected.checked_mul(2)?)
}

/// One activation in the Q8 block reader: the int8 codes, their per-32 block scales, and the
/// exponent shifts that let one `i32` lane accumulator add every block's selected sum before a
/// single `e_min` shift at the row's end.
///
/// The scales are powers of two (`quant_act`'s `act_scale`), so block `b` contributes
/// `2^{e_min + shifts[b]} · inner_b`; normalizing by the smallest exponent turns the per-block
/// multiply into a per-lane shift. [`CodeTerms::new`] admits only the terms whose lane sum fits
/// `i32` and whose total fits `i64`, and refuses the rest, so the reader is exact over its whole
/// domain rather than truncated.
pub(super) struct CodeTerms<'a> {
    /// The int8 codes, one per activation element, zero-padded to a whole 32-wide block so the
    /// vector bodies fold the final partial block instead of a scalar tail on every row.
    pub(super) codes: Vec<i8>,
    /// The unpadded activation length.
    pub(super) n: usize,
    /// The verbatim per-block scale, the scalar dispatch's input.
    pub(super) scales: &'a [i64],
    /// `e_b − e_min` broadcast to eight lanes per block: the vector body loads this once per block
    /// instead of rebuilding it from a scalar, which keeps the per-block work off the shuffle
    /// port.
    pub(super) shift_vecs: Vec<[i32; 8]>,
    /// The smallest block exponent; the row's lane sum shifts left by it once.
    pub(super) e_min: u32,
    /// `Σ_b S_b·Σ_j codes[j]`, the dequantized activation's total, the sign dot's `Σ x̂` term.
    pub(super) sum: i64,
    /// Whether the host runs the AVX2 selector: detected once per activation instead of once per
    /// output row, where the same cached load competed with the row's own work.
    pub(super) vector: bool,
    /// The consecutive 32-wide blocks with one scale the row tile folds behind one pair
    /// accumulator and one shift; `1` when the scales are not aligned runs of equal values.
    pub(super) group: usize,
    /// Optional 4-bit nibble lookup tables for the 16-row decode kernel ([`CodeLut`]). Built only
    /// on the single-column decode path so multi-column prefill pays no table memory.
    pub(super) lut: Option<CodeLut>,
}

/// The largest leading run of equal block scales, clamped to [`NQ_GROUP_MAX`], when every aligned
/// run of that length holds one scale; `1` otherwise. [`quant_act_grouped`] emits such runs (one
/// scale per [`NQ_ACT_GROUP`] blocks). A `QuantAct` built block by block usually fails the
/// alignment and keeps the per-block chain, which is the same arithmetic.
///
/// # Complexity
///
/// `O(blocks)`.
pub(super) fn uniform_group(scales: &[i64], blocks: usize) -> usize {
    if blocks < 2 {
        return 1;
    }
    let mut first = 0usize;
    while first < blocks && scales[first] == scales[0] {
        first += 1;
    }
    let group = first.min(NQ_GROUP_MAX);
    if group < 2 || 254 * group > 32767 {
        return 1;
    }
    let mut b = 0usize;
    while b < blocks {
        let end = (b + group).min(blocks);
        let scale = scales[b];
        let mut i = b + 1;
        while i < end {
            if scales[i] != scale {
                return 1;
            }
            i += 1;
        }
        b = end;
    }
    group
}

/// One activation column as the wide column tile reads it: the codes, the verbatim block scales,
/// the normalized shift vectors, the smallest block exponent, the host's selector flag, the
/// equal-scale run the tile may fold behind one shift, and the dequantized total the sign dot
/// subtracts twice the selection from.
#[derive(Clone, Copy)]
pub(super) struct ColRef<'a> {
    pub(super) codes: &'a [i8],
    pub(super) scales: &'a [i64],
    pub(super) shift_vecs: &'a [[i32; 8]],
    pub(super) e_min: u32,
    pub(super) vector: bool,
    pub(super) group: usize,
    pub(super) sum: i64,
}

impl<'a> CodeTerms<'a> {
    /// Read `q` into the normalized block form, or `None` when a scale is not a power of two, the
    /// lane sum leaves `i32`, or the total leaves `i64`.
    ///
    /// # Complexity
    ///
    /// `O(n/32)` time and space in the activation length `n`: two passes over the blocks (the
    /// smallest exponent, then the shifts and the two lane bounds) and one vector pass over the
    /// codes for the total.
    pub(super) fn new(q: &'a QuantAct) -> Option<Self> {
        let raw = q.codes();
        let scales = q.scales();
        let blocks = raw.len().div_ceil(32);
        if scales.len() < blocks {
            return None;
        }
        // The last block is zero-padded past the activation length: the selector over its padding
        // bits then multiplies zero, so the vector body's block count is `ceil(n/32)` and no row
        // pays a scalar tail.
        let mut codes: Vec<i8> = Vec::with_capacity(blocks * 32);
        codes.extend_from_slice(raw);
        codes.resize(blocks * 32, 0);
        let mut e_min = u32::MAX;
        let mut b = 0usize;
        while b < blocks {
            let s = scales[b];
            if s != 0 {
                if s < 0 || !s.unsigned_abs().is_power_of_two() {
                    return None;
                }
                e_min = e_min.min(s.unsigned_abs().trailing_zeros());
            }
            b += 1;
        }
        let e_min = if e_min == u32::MAX { 0 } else { e_min };
        let mut shift_vecs: Vec<[i32; 8]> = Vec::with_capacity(blocks);
        let mut norm: u64 = 0;
        let mut scale_sum: u128 = 0;
        b = 0;
        while b < blocks {
            let s = scales[b].unsigned_abs();
            let sh = if s == 0 {
                0
            } else {
                s.trailing_zeros() - e_min
            };
            shift_vecs.push([i32::try_from(sh).ok()?; 8]);
            norm = norm.saturating_add(1u64.checked_shl(sh).unwrap_or(u64::MAX));
            scale_sum = scale_sum.saturating_add(u128::from(s));
            b += 1;
        }
        // A `vpmaddwd` lane sums four selected codes of at most 127 (`508` per block before the
        // shift), and the horizontal fold adds the eight lanes, so `4064·Σ 2^{shifts}` bounds both
        // one lane and the fold's total; `4064` also bounds one block's selected sum before its
        // scale, but that one is compared against `i64`. Both are the reader's whole domain check,
        // not padding: outside them the caller keeps the exact path, which is the same arithmetic.
        if norm.saturating_mul(4064) > u64::from(i32::MAX.cast_unsigned()) {
            return None;
        }
        if scale_sum.saturating_mul(4064) > i64::MAX as u128 {
            return None;
        }
        let group = uniform_group(scales, blocks);
        #[cfg(target_arch = "x86_64")]
        let vector = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let vector = false;
        // The dequantized total is the selector over every bit set: one vector pass over the codes
        // rather than a scalar walk, and exactly the body each output row then runs. The bounds
        // above make it exact, so its own shift agrees with the twin.
        let ones = vec![u32::MAX; blocks];
        #[cfg(target_arch = "x86_64")]
        let sum = if vector {
            // SAFETY: `vector` names AVX2; `codes` covers `blocks·32 = ceil(n/32)·32` bytes with
            // zeros past `raw.len()`, `ones` covers every block bit, `shift_vecs` covers `blocks`
            // (checked above), and the lane bound above keeps every lane sum inside `i32` with the
            // total inside `i64`.
            unsafe { code_select_avx2(&codes, scales, &shift_vecs, e_min, &ones, raw.len())? }
        } else {
            i64::try_from(code_select_twin(codes.as_slice(), scales, &ones, raw.len())).ok()?
        };
        #[cfg(not(target_arch = "x86_64"))]
        let sum =
            i64::try_from(code_select_twin(codes.as_slice(), scales, &ones, raw.len())).ok()?;
        Some(Self {
            codes,
            n: raw.len(),
            scales,
            shift_vecs,
            e_min,
            sum,
            vector,
            group,
            lut: None,
        })
    }

    /// As [`CodeTerms::new`], also precomputing the 4-bit nibble lookup tables for the 32-row
    /// repacked T-MAC decode kernel when AVX2 and repacking are enabled.
    pub(super) fn with_lut(q: &'a QuantAct) -> Option<Self> {
        let mut this = Self::new(q)?;
        if this.vector && repack_enabled() {
            let blocks = this.n.div_ceil(32);
            this.lut = CodeLut::new(&this.codes, blocks);
        }
        Some(this)
    }

    /// Thirty-two quantized selections over one contiguous repacked panel (`blocks * 128` bytes),
    /// returning `true` when served by the AVX2 nibble-LUT kernel.
    pub(super) fn selected_repacked_32(&self, panel: &[u8], len: usize, out: &mut [i64]) -> bool {
        #[cfg(target_arch = "x86_64")]
        if self.vector && len == self.n && out.len() >= NQ_LUT_ROWS {
            if let Some(lut) = &self.lut {
                // SAFETY: `vector` names AVX2; `lut` covers `len.div_ceil(32)` blocks;
                // `code_select_32rows_repacked_avx2` checks panel/shift/output extents before any
                // pointer read.
                return unsafe {
                    code_select_32rows_repacked_avx2(
                        lut,
                        &self.shift_vecs,
                        self.e_min,
                        panel,
                        len,
                        self.group,
                        out,
                    )
                }
                .is_some();
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (panel, len, out);
        false
    }

    /// Sixty-four quantized selections over two contiguous repacked panels (`2 * blocks * 128`
    /// bytes), returning `true` when served by the AVX2 nibble-LUT pair kernel.
    pub(super) fn selected_repacked_64(&self, panels: &[u8], len: usize, out: &mut [i64]) -> bool {
        #[cfg(target_arch = "x86_64")]
        if self.vector && len == self.n && out.len() >= 2 * NQ_LUT_ROWS && pair_enabled() {
            if let Some(lut) = &self.lut {
                // SAFETY: `vector` names AVX2; `lut` covers `len.div_ceil(32)` blocks;
                // `code_select_64rows_repacked_avx2` checks panel/shift/output extents before any
                // pointer read.
                return unsafe {
                    code_select_64rows_repacked_avx2(
                        lut,
                        &self.shift_vecs,
                        self.e_min,
                        panels,
                        len,
                        self.group,
                        out,
                    )
                }
                .is_some();
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (panels, len, out);
        false
    }

    /// The quantized selection `Σ_b S_b·Σ_{bit=1} codes[j]` of `words` over `codes[..len]`, or
    /// `None` when a caller's length is outside this reader (the caller then keeps the exact
    /// form). The sign dot is `sum − 2·selected`.
    pub(super) fn selected(&self, words: &[u32], len: usize) -> Option<i64> {
        if len > self.n || words.len() < len.div_ceil(32) {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        if self.vector {
            // SAFETY: `vector` names AVX2; `len <= codes.len()` and `words` covers `len` bits
            // (checked above); `shift_vecs` and `scales` cover `len.div_ceil(32)` blocks, and
            // `CodeTerms::new` admitted only a lane sum inside `i32` and a total inside `i64`.
            return unsafe {
                code_select_avx2(
                    &self.codes,
                    self.scales,
                    &self.shift_vecs,
                    self.e_min,
                    words,
                    len,
                )
            };
        }
        i64::try_from(code_select_twin(
            &self.codes[..self.n],
            self.scales,
            words,
            len,
        ))
        .ok()
    }

    /// The quantized selection of `rows` factor rows against this activation: row `r` reads
    /// `words[r·stride..]`. `true` when every row is served; `false` when the reader cannot serve
    /// `len`, which leaves the caller on its per-row entry. On `false` a prefix of `out` may hold
    /// rows already folded, so the caller must not read `out`. The vector body serves the full
    /// length `len == n`; a shorter `len` is served by the per-row twin, which stops at `len`.
    ///
    /// # Complexity
    ///
    /// `O(rows·len)` terms in the vector source, which reads this activation's codes and shift
    /// vectors once per 32-term block instead of once per row; `O(1)` space beyond `out`.
    pub(super) fn selected_rows(
        &self,
        words: &[u32],
        stride: usize,
        rows: usize,
        len: usize,
        out: &mut [i64],
    ) -> bool {
        let blocks = len.div_ceil(32);
        if len > self.n
            || self.codes.len() < blocks.saturating_mul(32)
            || self.shift_vecs.len() < blocks
            || stride < blocks
        {
            return false;
        }
        let Some(span) = rows.checked_mul(stride) else {
            return false;
        };
        if words.len() < span || out.len() < rows {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        // The vector body reads full 32-lane blocks, so a shorter `len` whose final word carries
        // bits past it would fold codes the twin never reaches; the twin serves that length.
        if self.vector && len == self.n {
            // SAFETY: `vector` names AVX2; the length, row-span, shift and code bounds were
            // checked above; `shift_vecs` and `scales` cover `blocks`; and `CodeTerms::new`
            // admitted only a lane sum inside `i32` and a total inside `i64`, per row.
            if unsafe {
                code_select_rows_avx2(
                    &self.codes,
                    self.scales,
                    &self.shift_vecs,
                    self.e_min,
                    words,
                    stride,
                    rows,
                    len,
                    self.group,
                    out,
                )
            }
            .is_some()
            {
                return true;
            }
        }
        code_select_rows_twin(&self.codes, self.scales, words, stride, rows, len, out)
    }

    /// The same domain check as [`CodeTerms::selected_rows`] for `rows` rows written to an output
    /// of `out_len`; the two-column entry uses it for both stages before it dispatches.
    pub(super) fn serves(
        &self,
        words: &[u32],
        stride: usize,
        rows: usize,
        len: usize,
        out_len: usize,
    ) -> bool {
        let blocks = len.div_ceil(32);
        let Some(span) = rows.checked_mul(stride) else {
            return false;
        };
        len <= self.codes.len()
            && self.shift_vecs.len() >= blocks
            && stride >= blocks
            && words.len() >= span
            && out_len >= rows
    }

    /// This reader as the wide column tile's per-column input.
    pub(super) fn col_ref(&self) -> ColRef<'_> {
        ColRef {
            codes: &self.codes,
            scales: self.scales,
            shift_vecs: &self.shift_vecs,
            e_min: self.e_min,
            vector: self.vector,
            group: self.group,
            sum: self.sum,
        }
    }

    /// The **sign dots** of eight activations against one factor row's `words`, one bit expansion
    /// of each 32-term block shared by all eight columns: `out[c] = sum_c − 2·selected_c`.
    ///
    /// `true` when every column's reader served `len`; `false` otherwise, leaving `out` partially
    /// written, so the caller stays on its blocked loop and does not read it.
    ///
    /// # Complexity
    ///
    /// `O(8·len)` terms: `len/32` blocks of one word load, one expansion and `8·6` vector
    /// operations, then one horizontal fold per column. `O(1)` space beyond `out`.
    #[cfg(test)]
    pub(super) fn selected_row_cols(
        cols: &[ColRef<'_>; 8],
        words: &[u32],
        len: usize,
        out: &mut [i64; 8],
    ) -> bool {
        let blocks = len.div_ceil(32);
        let mut c = 0usize;
        while c < 8 {
            let col = &cols[c];
            if col.codes.len() < blocks.saturating_mul(32)
                || col.shift_vecs.len() < blocks
                || col.scales.len() < blocks
            {
                return false;
            }
            c += 1;
        }
        Self::selected_row_cols_ready(cols, 8, words, len, out)
    }

    /// The wide tile's entry, with the columns' admission already established by its caller: the
    /// caller checked `codes.len() >= 32·⌈len/32⌉` (the reader's zero-padded plane),
    /// `shift_vecs.len() >= ⌈len/32⌉` and `scales.len() >= ⌈len/32⌉` for every column when it
    /// assembled the group. The word span is the one bound that changes from row to row, so it
    /// stays here. This entry runs once per output row: re-reading eight columns' lengths here
    /// cost 8.3 G instructions over the 1,827-token prefill (380.2 → 371.9 G).
    ///
    /// The wide tile calls this once per output row; re-checking eight columns' three fixed
    /// lengths there cost 8.3 G instructions over the 1,827-token prefill (380.2 → 371.9 G),
    /// measured on the box (`bench/cpu/1795660694-nq-select-sign-dot.md`).
    pub(super) fn selected_row_cols_ready(
        cols: &[ColRef<'_>; 8],
        n: usize,
        words: &[u32],
        len: usize,
        out: &mut [i64; 8],
    ) -> bool {
        if n == 0 || n > 8 {
            return false;
        }
        let blocks = len.div_ceil(32);
        if words.len() < blocks {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        if cols[..n].iter().all(|c| c.vector) {
            // The tile folds one equal-scale run at a time, so every column must see the same
            // run; a mixed group falls back to the per-block chain inside the same kernel.
            let group = if cols[..n].iter().all(|c| c.group == cols[0].group) {
                cols[0].group
            } else {
                1
            };
            // SAFETY: `vector` names AVX2 on every column; the length, block and word bounds were
            // checked above, and `CodeTerms::new` admitted only a lane sum inside `i32` and a
            // total inside `i64`, per column. `group` is either `1` or a run the same admission
            // bounded at `2·127·group ≤ 32767`. The const column count is the one the caller
            // assembled, so every column index below `n` is a live `ColRef`.
            let ran = match n {
                1 => unsafe { code_select_row_c_avx2::<1>(cols, words, len, group, out) },
                2 => unsafe { code_select_row_c_avx2::<2>(cols, words, len, group, out) },
                3 => unsafe { code_select_row_c_avx2::<3>(cols, words, len, group, out) },
                4 => unsafe { code_select_row_c_avx2::<4>(cols, words, len, group, out) },
                5 => unsafe { code_select_row_c_avx2::<5>(cols, words, len, group, out) },
                6 => unsafe { code_select_row_c_avx2::<6>(cols, words, len, group, out) },
                7 => unsafe { code_select_row_c_avx2::<7>(cols, words, len, group, out) },
                _ => unsafe { code_select_row_c_avx2::<8>(cols, words, len, group, out) },
            };
            if ran.is_some() {
                return true;
            }
        }
        false
    }

    /// The quantized selection of `rows` rows against **two** activations at once, both readers
    /// over the same weight words: the bit expansion of a word is shared, so one call costs
    /// less than two [`CodeTerms::selected_rows`] calls. Every row of each output is the
    /// single-column entry's value. `false` when either reader cannot serve the domain; on
    /// `false` a prefix of either output may hold rows already folded, so the caller must not read
    /// them.
    ///
    /// # Complexity
    ///
    /// `O(rows·len)` terms for the pair, with one bit expansion per `(row, 32-term block)`
    /// instead of one per column; `O(1)` space beyond the two outputs.
    #[allow(
        clippy::too_many_arguments,
        reason = "two columns' readers and outputs; the arguments are the pair's input"
    )]
    pub(super) fn selected_rows2(
        &self,
        other: &Self,
        words: &[u32],
        stride: usize,
        rows: usize,
        len: usize,
        out_a: &mut [i64],
        out_b: &mut [i64],
    ) -> bool {
        if !self.serves(words, stride, rows, len, out_a.len())
            || !other.serves(words, stride, rows, len, out_b.len())
        {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        if self.vector && other.vector {
            // SAFETY: `vector` names AVX2; both stages passed `serves`, so each has its length,
            // row span, shift and code bounds; `CodeTerms::new` admitted only a lane sum inside
            // `i32` and a total inside `i64`, per column and per row.
            if unsafe {
                code_select_rows2_avx2(
                    &self.codes,
                    self.scales,
                    &self.shift_vecs,
                    self.e_min,
                    &other.codes,
                    other.scales,
                    &other.shift_vecs,
                    other.e_min,
                    words,
                    stride,
                    rows,
                    len,
                    out_a,
                    out_b,
                )
            }
            .is_some()
            {
                return true;
            }
        }
        code_select_rows_twin(&self.codes, self.scales, words, stride, rows, len, out_a)
            && code_select_rows_twin(&other.codes, other.scales, words, stride, rows, len, out_b)
    }
}

/// The Q8 block selection, 32 terms per `__m256i`: the byte selector of [`sign_dot_planes_avx2`]
/// against one int8 activation plane instead of four digit planes.
///
/// A word's 32 bits become 32 `i8` selectors in five instructions (broadcast, `vpsrlvd`,
/// `vpshufb`, `vpand`, `vpshufb`), each block's `vpmaddubsw` selects the codes of its set bits,
/// `vpmaddwd` folds pairs into four-term `i32` lanes, and one `vpsllvd` by the normalized block
/// exponent plus one `vpaddd` adds the block before the row's single `e_min` shift. The block scale
/// multiply that the exact reader spends on four plane accumulators is one shift per block here.
///
/// # Complexity
///
/// `O(len)` terms: `len/32` words of eleven vector operations, plus at most 31 scalar tail terms.
/// `O(1)` space: one `i32` accumulator in registers.
///
/// # Safety
///
/// The host CPU supports AVX2; `len <= codes.len()`; `words` covers `len` bits; `shift_vecs` and
/// `scales` cover `len.div_ceil(32)` blocks; `e_min` is the smallest block exponent; every scale is
/// a non-negative power of two; and the [`CodeTerms::new`] bounds hold (`4064·Σ 2^{shifts} ≤
/// i32::MAX`, `4064·Σ scales ≤ i64::MAX`), so every lane shift and the final total are exact.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "`_mm256_loadu_si256` is the unaligned load; the cast target's alignment is not a \
              requirement of the instruction"
)]
pub(super) unsafe fn code_select_avx2(
    codes: &[i8],
    _scales: &[i64],
    shift_vecs: &[[i32; 8]],
    e_min: u32,
    words: &[u32],
    len: usize,
) -> Option<i64> {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_and_si256, _mm256_castsi256_si128,
        _mm256_cvtepi32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_min_epu8, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_set1_epi8, _mm256_setr_epi32, _mm256_setr_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_sllv_epi32, _mm256_srlv_epi32, _mm_add_epi64,
        _mm_cvtsi128_si64, _mm_unpackhi_epi64,
    };
    let blocks = len.div_ceil(32);
    if codes.len() < blocks * 32 || words.len() < blocks || shift_vecs.len() < blocks {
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
    let mut acc = _mm256_setzero_si256();
    // The full blocks iterate as three exact-length zips: no per-block bounds check, no `Option`,
    // no scalar `try_from`, and the shift arrives as one load rather than a port-5 broadcast.
    for ((chunk, &word), shift) in codes[..blocks * 32]
        .as_chunks::<32>()
        .0
        .iter()
        .zip(&words[..blocks])
        .zip(&shift_vecs[..blocks])
    {
        let spread = _mm256_srlv_epi32(_mm256_set1_epi32(word.cast_signed()), bit_at);
        let nibble = _mm256_shuffle_epi8(spread, repeat);
        // The masked byte is one of `1, 2, 4, 8` (or zero): `min(x, 1)` is the selector.
        let select = _mm256_min_epu8(_mm256_and_si256(nibble, digit_mask), one);
        // SAFETY: `chunk` is one 32-byte block of `codes`.
        let plane = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>()) };
        let pair = _mm256_maddubs_epi16(select, plane);
        let part = _mm256_madd_epi16(pair, ones);
        // SAFETY: `shift` is one `[i32; 8]`, exactly the 32 bytes the load reads.
        let sv = unsafe { _mm256_loadu_si256(shift.as_ptr().cast::<__m256i>()) };
        acc = _mm256_add_epi32(acc, _mm256_sllv_epi32(part, sv));
    }
    let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc));
    let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc));
    let quad = _mm256_add_epi64(lo, hi);
    let half = _mm_add_epi64(
        _mm256_castsi256_si128(quad),
        _mm256_extracti128_si256::<1>(quad),
    );
    let half = _mm_add_epi64(half, _mm_unpackhi_epi64(half, half));
    let norm = _mm_cvtsi128_si64(half);
    i64::try_from(i128::from(norm) << e_min).ok()
}

/// The largest factor-row block one column read folds: two `__m256i` accumulators per row (one
/// per activation column), so the blocked Q8 reader's register budget is twice this plus its five
/// constants.
pub(super) const NQ_BLOCK_MAX: usize = 8;

/// Output and rank rows folded per pass by the single-column entry: the blocked Q8 reader's
/// register tile. Eight is the reader's own row maximum and measured 2% faster than four on the
/// decode wall (3.679 s against 3.751 s, three rounds), so the eight accumulators do not spill
/// past the five selector constants.
pub(super) const NQ_ROW_BLOCK: usize = 8;

/// The factor rows folded per column read when `APEIRON_NQ_BLOCK` is absent.
///
/// Eight divides every 0.6B shape (rank 736, output widths 1024/2048/3072), so no stage pays a
/// short remainder block, and it is the two-column reader's best cold arm on the box:
/// 13.56–14.23 s at 8 participants against 15.62–15.70 s at 4
/// (`bench/cpu/1795557505-nq-two-column.md`). The laptop confirmation is open;
/// `bench/cpu/1795518973-nq-blocking.md` kept 4 because the laptop's single-column block-8
/// difference was inside the block-4 arm's spread, not because 8 lost.
pub(super) const NQ_BLOCK: usize = 8;

/// The activation columns one weight-word pass folds when `APEIRON_NQ_COLS` admits the wide
/// tile: eight, the register file's limit at one factor row.
pub(super) const NQ_TILE_COLS: usize = 8;

/// The 32-wide activation blocks one NQ quantizer scale covers: 1,024 elements. The row tile
/// folds such a run behind one `i16` pair accumulator and one shift, instead of one shift per
/// block. The coarser scale is no worse on the 0.6B v3 pack over the first 8,176 tokens of
/// wikitext-2: 53.991898 against the per-block reader's 54.797134 on the same harness and stream
/// (receipt `bench/cpu/1795617000-nq-grouped-scale.md`); the reader detects the runs, so a
/// `QuantAct` with per-block scales keeps the per-block chain.
pub(super) const NQ_ACT_GROUP: usize = 32;

/// The largest block run the grouped row tile folds: the `i16` pair accumulator holds
/// `2·127·G ≤ 32767`, so `G ≤ 129`; 32 also bounds the run the NQ quantizer emits.
pub(super) const NQ_GROUP_MAX: usize = NQ_ACT_GROUP;

/// The NQ Q8 activation quantization: [`quant_act_grouped`] at [`NQ_ACT_GROUP`], the shape the
/// row tile folds. The reader keeps the per-block chain for a `QuantAct` that is not an aligned
/// run of equal scales, so this is the only NQ quantizer call site.
///
/// The AVX2 body is the same quantization over four `i64` lanes: the group's magnitude maximum
/// decides the scale, and each code is `sign(x)·floor((2|x| + S)/(2S))`, which for the
/// power-of-two `S = 2^e` is `sign(x)·((|x| + S/2) >> e)`. `quant_act_grouped` is the scalar twin
/// and the fallback: the vector body writes exactly its codes and scales, and a value whose scale
/// or code would leave the twin's domain returns `None` from both.
///
/// # Complexity
///
/// `O(x.len())` time and space, as [`quant_act_grouped`]; the vector path retires four elements
/// per magnitude load and four per code load instead of one.
pub(super) fn nq_act(x: &[i64]) -> Option<QuantAct> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature test above names AVX2; the body reads and writes only `x.len()`
        // elements and returns `None` outside the twin's domain.
        return unsafe { quant_act_grouped_avx2(x, NQ_ACT_GROUP) };
    }
    quant_act_grouped(x, NQ_ACT_GROUP)
}

/// AVX2 body of [`nq_act`]: [`quant_act_grouped`]'s exact codes and scales over four `i64` lanes.
///
/// # Safety
///
/// The host CPU supports AVX2.
///
/// # Complexity
///
/// `O(x.len())` time and space; one magnitude pass and one code pass per group.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::cast_ptr_alignment,
    clippy::cast_possible_truncation,
    reason = "loadu/storeu admit the i64 pointer's alignment and each code is range-checked \
              against [-127, 127] before the i8 cast"
)]
pub(super) unsafe fn quant_act_grouped_avx2(x: &[i64], group: usize) -> Option<QuantAct> {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_blendv_epi8, _mm256_cmpgt_epi64, _mm256_loadu_si256,
        _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_srlv_epi64, _mm256_storeu_si256,
        _mm256_sub_epi64, _mm256_xor_si256,
    };
    let n = x.len();
    let blocks = n.div_ceil(32);
    let group = group.max(1);
    let mut scales: Vec<i64> = Vec::with_capacity(blocks);
    // A zero code is the `S = 0` group's whole output, and every other lane is overwritten below.
    let mut codes: Vec<i8> = vec![0; n];
    let zero = _mm256_setzero_si256();
    let min = _mm256_set1_epi64x(i64::MIN);
    let mut block = 0usize;
    while block < blocks {
        let run = group.min(blocks - block);
        let base = block * 32;
        let end = ((block + run) * 32).min(n);
        // The group's `absmax`: `abs = (x ^ sign) - sign` is the unsigned magnitude, and the
        // sign bit flip makes the signed `i64` comparison order the full unsigned range,
        // including `i64::MIN`'s `2^63`.
        let mut vmax = min;
        let mut i = base;
        while i + 4 <= end {
            let v = unsafe { _mm256_loadu_si256(x.as_ptr().add(i).cast::<__m256i>()) };
            let sign = _mm256_cmpgt_epi64(zero, v);
            let abs = _mm256_sub_epi64(_mm256_xor_si256(v, sign), sign);
            let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(abs, min), vmax);
            vmax = _mm256_blendv_epi8(vmax, _mm256_xor_si256(abs, min), gt);
            i += 4;
        }
        let mut lanes = [0i64; 4];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), vmax) };
        let mut absmax = 0u64;
        for &a in &lanes {
            absmax = absmax.max((a ^ i64::MIN).cast_unsigned());
        }
        while i < end {
            absmax = absmax.max(x[i].unsigned_abs());
            i += 1;
        }
        let scale_wide = act_scale(absmax).unwrap_or(u64::MAX);
        if scale_wide > i64::MAX.unsigned_abs() {
            return None;
        }
        let scale = scale_wide.cast_signed();
        let s = scale.unsigned_abs();
        if s == 0 {
            scales.extend(std::iter::repeat_n(scale, run));
        } else {
            // `S` is a power of two by `act_scale`'s contract, so the scalar twin's
            // `q + [2r ≥ S]` is `(m + S/2) >> e` for `m = |x|`.
            let shift = _mm256_set1_epi64x(i64::from(s.trailing_zeros()));
            let half = _mm256_set1_epi64x(s.wrapping_shr(1).cast_signed());
            let mut i = base;
            while i + 4 <= end {
                let v = unsafe { _mm256_loadu_si256(x.as_ptr().add(i).cast::<__m256i>()) };
                let sign = _mm256_cmpgt_epi64(zero, v);
                let abs = _mm256_sub_epi64(_mm256_xor_si256(v, sign), sign);
                let mag = _mm256_srlv_epi64(_mm256_add_epi64(abs, half), shift);
                let signed = _mm256_sub_epi64(_mm256_xor_si256(mag, sign), sign);
                unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), signed) };
                let mut lane = 0usize;
                while lane < 4 {
                    let code = lanes[lane];
                    if !(-127..=127).contains(&code) {
                        return None;
                    }
                    codes[i + lane] = code as i8;
                    lane += 1;
                }
                i += 4;
            }
            while i < end {
                let value = x[i];
                let m = value.unsigned_abs();
                let magnitude = m.wrapping_add(s >> 1) >> s.trailing_zeros();
                let signed = if value < 0 {
                    -i128::from(magnitude)
                } else {
                    i128::from(magnitude)
                };
                if !(-127..=127).contains(&signed) {
                    return None;
                }
                codes[i] = signed as i8;
                i += 1;
            }
            scales.extend(std::iter::repeat_n(scale, run));
        }
        block += run;
    }
    let quant = QuantAct::from_parts(scales, codes);
    quant.dequantizes().then_some(quant)
}

/// The blocked Q8 reader's safe twin: the per-row selection of [`code_select_twin`], one row at a
/// time, over `words[r·stride..]`. This is the definition the vector block implements; `false`
/// when the reader cannot serve `len` or a row's total leaves `i64`. On `false` a prefix of `out`
/// may hold rows already folded, so the caller stays on its per-row entry and does not read it.
///
/// # Complexity
///
/// `O(rows·len)` time and `O(1)` space beyond `out`.
pub(super) fn code_select_rows_twin(
    codes: &[i8],
    scales: &[i64],
    words: &[u32],
    stride: usize,
    rows: usize,
    len: usize,
    out: &mut [i64],
) -> bool {
    let blocks = len.div_ceil(32);
    if len > codes.len() || scales.len() < blocks || stride < blocks || out.len() < rows {
        return false;
    }
    let Some(span) = rows.checked_mul(stride) else {
        return false;
    };
    if words.len() < span {
        return false;
    }
    for (r, slot) in out.iter_mut().take(rows).enumerate() {
        let row = &words[r * stride..];
        let Ok(selected) = i64::try_from(code_select_twin(codes, scales, row, len)) else {
            return false;
        };
        *slot = selected;
    }
    true
}

/// `rows` selections against one activation: the byte selector and the block shift are read once
/// per 32-term block and folded against every row's word before the next block. The per-row
/// arithmetic is [`code_select_avx2`]'s, block for block, so each row's total is unchanged; only
/// the code load and the shift load are shared, and the constants are built once per block.
/// When `group >= 2` every run of `group` equal-scale blocks folds its pair sums in `i16` and
/// pays one `vpmaddwd`/`vpsllvd`/`vpaddd` per row per run instead of one per block, the same
/// nesting [`code_select_row_c_avx2`] uses; a tail shorter than the run keeps the per-block
/// chain.
///
/// # Complexity
///
/// `O(rows·len)` terms: `len/32` blocks of one code load, one word expansion and one
/// `vpmaddubsw`/`vpaddw` per row, one shift load and three vector operations per row per run,
/// then one horizontal fold per row. `O(rows)` space: `R` accumulators in registers.
///
/// # Safety
///
/// The host CPU supports AVX2; `len <= codes.len()`; every row's words cover `len` bits at
/// `words[r·stride..]`; `shift_vecs` and `scales` cover `len.div_ceil(32)` blocks; `group` is
/// `1` or a run of equal scales with `2·127·group ≤ 32767`; `R ≤ NQ_BLOCK_MAX` and
/// `out.len() >= R`; and the [`CodeTerms::new`] bounds hold, so every lane shift and each row's
/// total are exact.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_ptr_alignment,
    reason = "the reader and the row block are one call; splitting it would re-read the codes, and loadu admits the unaligned block pointer"
)]
pub(super) unsafe fn code_select_block_avx2<const R: usize>(
    codes: &[i8],
    _scales: &[i64],
    shift_vecs: &[[i32; 8]],
    e_min: u32,
    words: &[u32],
    stride: usize,
    len: usize,
    group: usize,
    out: &mut [i64],
) -> Option<()> {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_add_epi64, _mm256_and_si256,
        _mm256_castsi256_si128, _mm256_cvtepi32_epi64, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi16,
        _mm256_set1_epi32, _mm256_setr_epi32, _mm256_setr_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_sllv_epi32, _mm256_srlv_epi32, _mm_add_epi64,
        _mm_cvtsi128_si64, _mm_unpackhi_epi64,
    };
    let blocks = len.div_ceil(32);
    // The caller's span check, repeated so the row loads below need no per-block bounds test.
    if codes.len() < blocks * 32
        || stride < blocks
        || R.checked_mul(stride)? > words.len()
        || out.len() < R
    {
        return None;
    }
    let digit_mask = _mm256_set1_epi32(0x0804_0201);
    let bit_at = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let repeat = _mm256_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12,
        12, 12, 12,
    );
    // The AND leaves one of `1, 2, 4, 8` (or zero) per byte. A 16-entry byte shuffle maps any
    // set bit to one, replacing the compare-and-mask pair the backend emits for `min(x, 1)` with
    // one shuffle-port op; the selector is the same 0/1 byte either way.
    let one_at = _mm256_setr_epi8(
        0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1,
    );
    let ones = _mm256_set1_epi16(1);
    // A run of equal scales folds its pair sums in `i16` and shifts once. `uniform_group`
    // admitted every aligned run only when `254·run ≤ 32767`, so no lane leaves `i16`; the `i32`
    // accumulator's bound is `CodeTerms::new`'s, run or no run. The final aligned run may be
    // shorter than `group`; it is still one scale, so it folds as its own run.
    let run = if group >= 2 && group <= blocks {
        group
    } else {
        1
    };
    let mut acc = [_mm256_setzero_si256(); R];
    let mut b = 0usize;
    while run >= 2 && b < blocks {
        let take = run.min(blocks - b);
        if take < 2 {
            break;
        }
        // SAFETY: the run's blocks share one scale, so the first block's shift vector is the
        // run's; `b + take <= blocks` covers every shift vector and code plane below.
        let sv = unsafe { _mm256_loadu_si256(shift_vecs.as_ptr().add(b).cast::<__m256i>()) };
        let mut r = 0usize;
        while r < R {
            let mut pair = _mm256_setzero_si256();
            let mut k = 0usize;
            while k < take {
                // SAFETY: `b + k < blocks`, `codes` covers `blocks·32` bytes, and the span check
                // above covers `r·stride + b + k`.
                let plane = unsafe {
                    _mm256_loadu_si256(codes.as_ptr().add((b + k) * 32).cast::<__m256i>())
                };
                let word = unsafe { *words.get_unchecked(r * stride + b + k) };
                let spread = _mm256_srlv_epi32(_mm256_set1_epi32(word.cast_signed()), bit_at);
                let nibble = _mm256_shuffle_epi8(spread, repeat);
                let select = _mm256_shuffle_epi8(one_at, _mm256_and_si256(nibble, digit_mask));
                pair = _mm256_add_epi16(pair, _mm256_maddubs_epi16(select, plane));
                k += 1;
            }
            let part = _mm256_madd_epi16(pair, ones);
            acc[r] = _mm256_add_epi32(acc[r], _mm256_sllv_epi32(part, sv));
            r += 1;
        }
        b += take;
    }
    while b < blocks {
        // SAFETY: `b < blocks = ceil(len/32)`, `codes` covers `blocks·32` bytes with zeros past
        // `len`, and `shift_vecs` covers every block, so both loads read inside their own block.
        let plane = unsafe { _mm256_loadu_si256(codes.as_ptr().add(b * 32).cast::<__m256i>()) };
        let sv = unsafe { _mm256_loadu_si256(shift_vecs.as_ptr().add(b).cast::<__m256i>()) };
        let mut r = 0usize;
        while r < R {
            // SAFETY: the span check above covers every `r·stride + b` with `r < R` and
            // `b < full <= stride`.
            let word = unsafe { *words.get_unchecked(r * stride + b) };
            let spread = _mm256_srlv_epi32(_mm256_set1_epi32(word.cast_signed()), bit_at);
            let nibble = _mm256_shuffle_epi8(spread, repeat);
            let select = _mm256_shuffle_epi8(one_at, _mm256_and_si256(nibble, digit_mask));
            let pair = _mm256_maddubs_epi16(select, plane);
            let part = _mm256_madd_epi16(pair, ones);
            acc[r] = _mm256_add_epi32(acc[r], _mm256_sllv_epi32(part, sv));
            r += 1;
        }
        b += 1;
    }
    let mut r = 0usize;
    while r < R {
        let lane = acc[r];
        let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(lane));
        let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(lane));
        let quad = _mm256_add_epi64(lo, hi);
        let half = _mm_add_epi64(
            _mm256_castsi256_si128(quad),
            _mm256_extracti128_si256::<1>(quad),
        );
        let half = _mm_add_epi64(half, _mm_unpackhi_epi64(half, half));
        out[r] = i64::try_from(i128::from(_mm_cvtsi128_si64(half)) << e_min).ok()?;
        r += 1;
    }
    Some(())
}

/// Dispatch the blocked Q8 reader over a row count this monomorphises for: 2 to
/// [`NQ_BLOCK_MAX`]. Any other count returns `None` and the caller keeps the per-row entry.
///
/// # Safety
///
/// As [`code_select_block_avx2`]: the host supports AVX2 and the reader, `words`, `stride`, `len`
/// and `out` cover `rows` rows of `len` terms.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    reason = "one dispatch over the reader's arguments; see `code_select_block_avx2`"
)]
pub(super) unsafe fn code_select_rows_avx2(
    codes: &[i8],
    scales: &[i64],
    shift_vecs: &[[i32; 8]],
    e_min: u32,
    words: &[u32],
    stride: usize,
    rows: usize,
    len: usize,
    group: usize,
    out: &mut [i64],
) -> Option<()> {
    macro_rules! dispatch {
        ($($r:literal),*) => {
            match rows {
                $($r => {
                    // SAFETY: the caller's contract is `rows` rows; the arm fixes `R = rows`.
                    unsafe {
                        code_select_block_avx2::<$r>(
                            codes, scales, shift_vecs, e_min, words, stride, len, group, out,
                        )
                    }
                })*
                _ => None,
            }
        };
    }
    dispatch!(2, 3, 4, 5, 6, 7, 8)
}
