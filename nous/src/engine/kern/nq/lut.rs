//! Repacked 32-row T-MAC 4-bit nibble lookup-table (`vpshufb`) sign-dot kernel.
//!
//! For every 4-element group of int8 activation codes `(c0, c1, c2, c3)` (`|c_i| ≤ 127`), each
//! 4-bit sign nibble `p ∈ 0..16` selects a subset sum
//!
//! ```text
//! S(p) = Σ_{k=0..4, (p >> k) & 1 == 1} c_k  ∈ [-508, +508].
//! ```
//!
//! Splitting `S(p) = 256 · hi[p] + lo[p]` with unsigned `lo[p] = (S(p) & 0xFF) as u8 ∈ [0, 255]`
//! and signed `hi[p] = (S(p) >> 8) as i8 ∈ [-2, +1]` stores both tables in one 32-byte [`LutEntry`].
//!
//! Repacking 32 weight rows at load time into contiguous `[panel][block][byte_0..4][row_0..31]`
//! 32-byte vectors (`RepackedPlane`) eliminates strided loads and runtime transposes: one
//! sequential `_mm256_loadu_si256` feeds two `vpshufb` pairs covering **32 rows × 8 weights = 256
//! sign terms** (~2.4 instructions per 32 terms, 0.5 shuffle ops per 32 terms), and each sub-run of
//! up to 8 blocks (64 lookups) accumulates `hi` in `i8` (`∈ [-128, +64]`) and `lo` in two `u16`
//! halves (`∈ [0, 16320]`) with zero overflow.
//!
//! Every output equals [`super::code::code_select_rows_twin`] bit for bit (`tested` in
//! `nq::tests::the_lut_32row_repacked_source_equals_the_per_row_source`).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_add_epi8, _mm256_and_si256,
    _mm256_broadcastsi128_si256, _mm256_castsi256_si128, _mm256_cvtepi16_epi32,
    _mm256_cvtepi8_epi16, _mm256_cvtepu16_epi32, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_set1_epi16, _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_sll_epi32, _mm256_slli_epi32, _mm256_srli_epi16,
    _mm256_storeu_si256, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16, _mm_cvtsi32_si128,
    _mm_load_si128, _mm_storeu_si128, _mm_unpackhi_epi64, _mm_unpacklo_epi64,
};

/// Factor rows processed simultaneously by one repacked T-MAC panel.
pub(super) const NQ_LUT_ROWS: usize = 32;

/// Whether load-time 32-row T-MAC weight repacking is enabled: `APEIRON_NQ_REPACK`, default on
/// (`"0"` disables it for same-binary A/B comparisons).
pub(super) fn repack_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("APEIRON_NQ_REPACK")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Whether the 64-row panel-pair kernel serves 32-row tiles: `APEIRON_NQ_PAIR`, default on
/// (`"0"` falls back to two 32-row calls for a same-binary A/B comparison).
pub(super) fn pair_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("APEIRON_NQ_PAIR")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// 32-row repacked sign plane: for each full panel `p` of 32 rows, each 32-element block `b`
/// stores four 32-byte vectors `[byte_0(row 0..31), byte_1(row 0..31), byte_2(row 0..31),
/// byte_3(row 0..31)]` (128 bytes per panel per block).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct RepackedPlane {
    /// Full 32-row panels covered (`panels * 32 <= rows`).
    panels: usize,
    /// Blocks per row (`len.div_ceil(32)`).
    blocks: usize,
    /// Contiguous repacked bytes: `panels * blocks * 128`.
    bytes: Box<[u8]>,
}

impl RepackedPlane {
    /// Repack `rows` rows of `stride`-word packed sign bits covering `blocks` 32-element blocks
    /// into contiguous 32-row panels. Returns an empty plane when `rows < 32` or `blocks == 0`.
    ///
    /// # Complexity
    ///
    /// `O(panels · blocks · 32)` byte copies once at linear load.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "each extracted byte is masked to the low 8 bits of a u32 shift"
    )]
    pub(super) fn from_words(words: &[u32], rows: usize, stride: usize, blocks: usize) -> Self {
        let panels = rows / NQ_LUT_ROWS;
        if panels == 0
            || blocks == 0
            || stride < blocks
            || rows.saturating_mul(stride) > words.len()
        {
            return Self::default();
        }
        let panel_bytes = blocks * 128;
        let mut bytes = vec![0u8; panels * panel_bytes];
        let mut p = 0usize;
        while p < panels {
            let row_base = p * NQ_LUT_ROWS;
            let dst_panel = &mut bytes[p * panel_bytes..(p + 1) * panel_bytes];
            let mut b = 0usize;
            while b < blocks {
                let dst_blk = &mut dst_panel[b * 128..(b + 1) * 128];
                let mut r = 0usize;
                while r < NQ_LUT_ROWS {
                    let w = words[(row_base + r) * stride + b];
                    dst_blk[r] = w as u8;
                    dst_blk[32 + r] = (w >> 8) as u8;
                    dst_blk[64 + r] = (w >> 16) as u8;
                    dst_blk[96 + r] = (w >> 24) as u8;
                    r += 1;
                }
                b += 1;
            }
            p += 1;
        }
        Self {
            panels,
            blocks,
            bytes: bytes.into_boxed_slice(),
        }
    }

    /// Contiguous bytes of panel `p` (`blocks * 128` bytes), or `None` if out of range.
    #[inline]
    pub(super) fn panel(&self, p: usize) -> Option<&[u8]> {
        if p >= self.panels {
            return None;
        }
        let panel_bytes = self.blocks * 128;
        Some(&self.bytes[p * panel_bytes..(p + 1) * panel_bytes])
    }

    /// Contiguous bytes of the panel pair `p` (two panels, `2 * blocks * 128` bytes), or `None`
    /// when the plane does not hold both.
    #[inline]
    pub(super) fn panel_pair(&self, p: usize) -> Option<&[u8]> {
        if p.checked_add(1)? >= self.panels {
            return None;
        }
        let pair_bytes = self.blocks * 128 * 2;
        Some(&self.bytes[p * pair_bytes..(p + 1) * pair_bytes])
    }
}

/// One 4-element group's 16-entry subset-sum LUT split into unsigned low bytes (`lo`) and signed
/// high bytes (`hi`), 32-byte aligned so both 16-byte halves sit in one cache line.
#[repr(C, align(32))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct LutEntry {
    pub(super) lo: [u8; 16],
    pub(super) hi: [u8; 16],
}

impl LutEntry {
    pub(super) const ZERO: Self = Self {
        lo: [0u8; 16],
        hi: [0u8; 16],
    };
}

/// Precomputed 4-bit subset-sum lookup tables for one activation column: 8 [`LutEntry`]s per
/// 32-element block (low nibble then high nibble of each of the 4 bytes per block).
///
/// Memory footprint is `blocks * 256 = n * 8` bytes (16 KiB for `n = 2048`, 32 KiB for `n = 4096`).
pub(super) struct CodeLut {
    entries: Vec<LutEntry>,
}

impl CodeLut {
    /// Build nibble LUTs for `blocks` 32-element blocks of zero-padded int8 `codes`.
    ///
    /// # Complexity
    ///
    /// `O(blocks)` time and `blocks * 256` bytes.
    pub(super) fn new(codes: &[i8], blocks: usize) -> Option<Self> {
        if blocks == 0 || codes.len() < blocks.checked_mul(32)? {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        let entries = if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected and `codes.len() >= blocks * 32`.
            unsafe { build_lut_avx2(codes, blocks) }
        } else {
            build_lut_scalar(codes, blocks)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let entries = build_lut_scalar(codes, blocks);
        Some(Self { entries })
    }
}

/// Portable scalar [`CodeLut`] builder (fallback and specification).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "s ∈ [-508, +508] splits exactly as s = 256 * (s >> 8) + (s & 0xFF)"
)]
pub(super) fn build_lut_scalar(codes: &[i8], blocks: usize) -> Vec<LutEntry> {
    let mut entries = Vec::with_capacity(blocks * 8);
    let mut g = 0usize;
    let groups = blocks * 8;
    while g < groups {
        let base = g * 4;
        let c0 = i16::from(codes[base]);
        let c1 = i16::from(codes[base + 1]);
        let c2 = i16::from(codes[base + 2]);
        let c3 = i16::from(codes[base + 3]);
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
        entries.push(LutEntry { lo, hi });
        g += 1;
    }
    entries
}

/// Build one 4-element group's `(lo_16, hi_16)` subset-sum LUTs in AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn group4_lut_avx2(
    c: &[i8],
    m0: __m256i,
    m1: __m256i,
    m2: __m256i,
    m3: __m256i,
    split: __m256i,
) -> (__m128i, __m128i) {
    let v0 = _mm256_and_si256(_mm256_set1_epi16(i16::from(c[0])), m0);
    let v1 = _mm256_and_si256(_mm256_set1_epi16(i16::from(c[1])), m1);
    let v2 = _mm256_and_si256(_mm256_set1_epi16(i16::from(c[2])), m2);
    let v3 = _mm256_and_si256(_mm256_set1_epi16(i16::from(c[3])), m3);
    let sum = _mm256_add_epi16(_mm256_add_epi16(v0, v1), _mm256_add_epi16(v2, v3));
    let shuf = _mm256_shuffle_epi8(sum, split);
    let s0 = _mm256_castsi256_si128(shuf);
    let s1 = _mm256_extracti128_si256::<1>(shuf);
    (_mm_unpacklo_epi64(s0, s1), _mm_unpackhi_epi64(s0, s1))
}

/// Vectorized [`CodeLut`] builder: `O(blocks)` time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "`_mm_storeu_si128` admits any alignment; `LutEntry` is 32-byte aligned"
)]
unsafe fn build_lut_avx2(codes: &[i8], blocks: usize) -> Vec<LutEntry> {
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
    let split = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    let groups = blocks * 8;
    let mut entries = vec![
        LutEntry {
            lo: [0u8; 16],
            hi: [0u8; 16],
        };
        groups
    ];
    let mut g = 0usize;
    while g < groups {
        // SAFETY: `g * 4 + 4 <= blocks * 32 <= codes.len()`.
        let (lo, hi) = unsafe { group4_lut_avx2(&codes[g * 4..], m0, m1, m2, m3, split) };
        let dst = &mut entries[g];
        // SAFETY: `dst.lo` and `dst.hi` are 16 bytes each.
        unsafe {
            _mm_storeu_si128(dst.lo.as_mut_ptr().cast::<__m128i>(), lo);
            _mm_storeu_si128(dst.hi.as_mut_ptr().cast::<__m128i>(), hi);
        }
        g += 1;
    }
    entries
}

/// Lookup one 32-byte repacked vector `c` (32 rows × 1 byte = 2 nibbles) against two consecutive
/// [`LutEntry`]s (`lp` for low nibble, `lp + 1` for high nibble) and accumulate into
/// `(acc_lo_e, acc_lo_o, acc_hi)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "`LutEntry` is 32-byte aligned, so both 16-byte fields are 16-byte aligned"
)]
unsafe fn lut_accum_32(
    c: __m256i,
    lp: *const LutEntry,
    mask_0f: __m256i,
    mask_00ff: __m256i,
    acc_lo_e: &mut __m256i,
    acc_lo_o: &mut __m256i,
    acc_hi: &mut __m256i,
) {
    // Low nibble (4 elements × 32 rows = 128 sign terms)
    let idx0 = _mm256_and_si256(c, mask_0f);
    // SAFETY: `lp` points to a valid 32-byte aligned `LutEntry`.
    let l0 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128((*lp).lo.as_ptr().cast())) };
    let h0 = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128((*lp).hi.as_ptr().cast())) };
    let v_lo0 = _mm256_shuffle_epi8(l0, idx0);
    let v_hi0 = _mm256_shuffle_epi8(h0, idx0);
    *acc_hi = _mm256_add_epi8(*acc_hi, v_hi0);
    *acc_lo_e = _mm256_add_epi16(*acc_lo_e, _mm256_and_si256(v_lo0, mask_00ff));
    *acc_lo_o = _mm256_add_epi16(*acc_lo_o, _mm256_srli_epi16::<8>(v_lo0));

    // High nibble (4 elements × 32 rows = 128 sign terms)
    let idx1 = _mm256_and_si256(_mm256_srli_epi16::<4>(c), mask_0f);
    // SAFETY: `lp.add(1)` points to the paired high-nibble `LutEntry`.
    let l1 =
        unsafe { _mm256_broadcastsi128_si256(_mm_load_si128((*lp.add(1)).lo.as_ptr().cast())) };
    let h1 =
        unsafe { _mm256_broadcastsi128_si256(_mm_load_si128((*lp.add(1)).hi.as_ptr().cast())) };
    let v_lo1 = _mm256_shuffle_epi8(l1, idx1);
    let v_hi1 = _mm256_shuffle_epi8(h1, idx1);
    *acc_hi = _mm256_add_epi8(*acc_hi, v_hi1);
    *acc_lo_e = _mm256_add_epi16(*acc_lo_e, _mm256_and_si256(v_lo1, mask_00ff));
    *acc_lo_o = _mm256_add_epi16(*acc_lo_o, _mm256_srli_epi16::<8>(v_lo1));
}

/// Fold `(acc_lo_e, acc_lo_o, acc_hi)` from a sub-run of at most 8 blocks (64 lookups per row, so
/// `acc_hi ∈ [-128, +64]` and `acc_lo_e/o ∈ [0, 16320]`) into four 8-row `i32` accumulators
/// shifted left by `sh`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "four 8-row accumulators and three sub-run registers"
)]
unsafe fn flush_subrun_32(
    acc_lo_e: __m256i,
    acc_lo_o: __m256i,
    acc_hi: __m256i,
    sh: __m128i,
    acc0: &mut __m256i,
    acc1: &mut __m256i,
    acc2: &mut __m256i,
    acc3: &mut __m256i,
) {
    // Lane 0: rows 0..7 (lo_p) and 8..15 (hi_p); Lane 1: rows 16..23 (lo_p) and 24..31 (hi_p).
    let lo_p = _mm256_unpacklo_epi16(acc_lo_e, acc_lo_o);
    let hi_p = _mm256_unpackhi_epi16(acc_lo_e, acc_lo_o);

    let h_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(acc_hi));
    let h_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(acc_hi));

    let s0 = _mm256_add_epi32(
        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(lo_p)),
        _mm256_slli_epi32::<8>(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(h_lo))),
    );
    let s1 = _mm256_add_epi32(
        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(hi_p)),
        _mm256_slli_epi32::<8>(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(h_lo))),
    );
    let s2 = _mm256_add_epi32(
        _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(lo_p)),
        _mm256_slli_epi32::<8>(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(h_hi))),
    );
    let s3 = _mm256_add_epi32(
        _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(hi_p)),
        _mm256_slli_epi32::<8>(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(h_hi))),
    );

    *acc0 = _mm256_add_epi32(*acc0, _mm256_sll_epi32(s0, sh));
    *acc1 = _mm256_add_epi32(*acc1, _mm256_sll_epi32(s1, sh));
    *acc2 = _mm256_add_epi32(*acc2, _mm256_sll_epi32(s2, sh));
    *acc3 = _mm256_add_epi32(*acc3, _mm256_sll_epi32(s3, sh));
}

/// Fold one 32-row panel over blocks `[b0, b1)` into raw, unshifted `i32` selections.
///
/// # Safety
///
/// AVX2 is available; `b0 < b1 <= blocks`; `panel` covers `blocks · 128` bytes; `shift_vecs`
/// covers `blocks`; and `lut` covers `blocks · 8` entries.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_ptr_alignment,
    reason = "the LUT, shifts, repacked panel and raw output are the 32-row tile's input; the \
              block walk is one tile and splitting it would move its accumulator state"
)]
unsafe fn fold_32rows_range(
    entries: &[LutEntry],
    shift_vecs: &[[i32; 8]],
    panel: &[u8],
    blocks: usize,
    group: usize,
    b0: usize,
    b1: usize,
    out: &mut [i32; NQ_LUT_ROWS],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let lut_ptr = entries.as_ptr();
    let p_ptr = panel.as_ptr();

    let run = if group >= 2 && group <= blocks {
        group
    } else {
        1
    };

    let mut b = b0;
    while b < b1 {
        // The run containing `b`; a tile may start inside a run, in which case only the rest of
        // that run has this shift.
        let run_end = if run > 1 {
            ((b / run) + 1) * run
        } else {
            b + 1
        };
        let run_take = run_end.min(b1) - b;
        let sh = _mm_cvtsi32_si128(shift_vecs[b][0]);
        let mut r_off = 0usize;
        while r_off < run_take {
            let sub = (run_take - r_off).min(8);
            let mut acc_lo_e = _mm256_setzero_si256();
            let mut acc_lo_o = _mm256_setzero_si256();
            let mut acc_hi = _mm256_setzero_si256();
            let mut k = 0usize;
            while k < sub {
                let blk = b + r_off + k;
                // SAFETY: `blk < b1 <= blocks`, `p_ptr` covers `blocks * 128` bytes, and
                // `lut_ptr` covers `blocks * 8` aligned `LutEntry`s.
                unsafe {
                    let wp = p_ptr.add(blk * 128);
                    let lp = lut_ptr.add(blk * 8);
                    let c0 = _mm256_loadu_si256(wp.cast());
                    lut_accum_32(
                        c0,
                        lp,
                        mask_0f,
                        mask_00ff,
                        &mut acc_lo_e,
                        &mut acc_lo_o,
                        &mut acc_hi,
                    );
                    let c1 = _mm256_loadu_si256(wp.add(32).cast());
                    lut_accum_32(
                        c1,
                        lp.add(2),
                        mask_0f,
                        mask_00ff,
                        &mut acc_lo_e,
                        &mut acc_lo_o,
                        &mut acc_hi,
                    );
                    let c2 = _mm256_loadu_si256(wp.add(64).cast());
                    lut_accum_32(
                        c2,
                        lp.add(4),
                        mask_0f,
                        mask_00ff,
                        &mut acc_lo_e,
                        &mut acc_lo_o,
                        &mut acc_hi,
                    );
                    let c3 = _mm256_loadu_si256(wp.add(96).cast());
                    lut_accum_32(
                        c3,
                        lp.add(6),
                        mask_0f,
                        mask_00ff,
                        &mut acc_lo_e,
                        &mut acc_lo_o,
                        &mut acc_hi,
                    );
                }
                k += 1;
            }
            unsafe {
                flush_subrun_32(
                    acc_lo_e, acc_lo_o, acc_hi, sh, &mut acc0, &mut acc1, &mut acc2, &mut acc3,
                );
            }
            r_off += sub;
        }
        b += run_take;
    }

    // SAFETY: `out` is 32 `i32`s (128 bytes); four unaligned stores cover it.
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), acc0);
        _mm256_storeu_si256(out.as_mut_ptr().add(8).cast::<__m256i>(), acc1);
        _mm256_storeu_si256(out.as_mut_ptr().add(16).cast::<__m256i>(), acc2);
        _mm256_storeu_si256(out.as_mut_ptr().add(24).cast::<__m256i>(), acc3);
    }
}

/// Thirty-two quantized selections at once over one contiguous repacked panel (`blocks * 128`
/// bytes) via 4-bit nibble lookup tables (`vpshufb`).
///
/// Exact over the [`super::code::CodeTerms`] domain: every output word equals
/// [`super::code::code_select_rows_twin`] bit for bit.
///
/// # Complexity
///
/// `O(32·len)` terms: one sequential 32-byte load and two `vpshufb` pairs per 256 sign terms
/// (~2.4 instructions per 32 terms), plus one flush every 8 blocks (8,192 sign terms).
///
/// # Safety
///
/// The host CPU supports AVX2; `lut` covers `len.div_ceil(32)` blocks built from the zero-padded
/// codes; `shift_vecs` covers those blocks; `panel.len() >= blocks * 128`; `out.len() >= 32`;
/// `group` is `1` or an aligned equal-scale run length; and the [`super::code::CodeTerms::new`]
/// lane and total bounds hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_ptr_alignment,
    reason = "the LUT, shifts, repacked panel and output are the 32-row kernel's input"
)]
pub(super) unsafe fn code_select_32rows_repacked_avx2(
    lut: &CodeLut,
    shift_vecs: &[[i32; 8]],
    e_min: u32,
    panel: &[u8],
    len: usize,
    group: usize,
    out: &mut [i64],
) -> Option<()> {
    unsafe {
        code_select_32rows_entries_avx2(&lut.entries, shift_vecs, e_min, panel, len, group, out)
    }
}

/// Slice-backed entry of [`code_select_32rows_repacked_avx2`] for borrowed scratch LUTs.
///
/// # Safety
///
/// Same as [`code_select_32rows_repacked_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    reason = "the LUT entries, shifts, repacked panel and output are the 32-row kernel's input"
)]
pub(super) unsafe fn code_select_32rows_entries_avx2(
    entries: &[LutEntry],
    shift_vecs: &[[i32; 8]],
    e_min: u32,
    panel: &[u8],
    len: usize,
    group: usize,
    out: &mut [i64],
) -> Option<()> {
    let blocks = len.div_ceil(32);
    if entries.len() < blocks.checked_mul(8)?
        || shift_vecs.len() < blocks
        || panel.len() < blocks.checked_mul(128)?
        || out.len() < NQ_LUT_ROWS
    {
        return None;
    }
    let mut raw = [0i32; NQ_LUT_ROWS];
    // SAFETY: the checks above give every load its blocks, and `raw` is 32 words.
    unsafe {
        fold_32rows_range(
            entries, shift_vecs, panel, blocks, group, 0, blocks, &mut raw,
        );
    }
    let mut r = 0usize;
    while r < NQ_LUT_ROWS {
        out[r] = i64::try_from(i128::from(raw[r]) << e_min).ok()?;
        r += 1;
    }
    Some(())
}

/// Add the raw (unshifted) 32-row selections over blocks `[b0, b1)` to `out`.
///
/// The arithmetic is [`code_select_32rows_repacked_avx2`]'s over the same blocks; the caller
/// applies the `e_min` shift and the `sum - 2·selected` sign fold once after every tile, so a
/// block range can be summed across tiles without re-reading the LUT.
///
/// # Safety
///
/// AVX2 is available; `b0 < b1 <= blocks`; `panel` covers `blocks · 128` bytes; `shift_vecs`
/// covers `blocks`; `lut` covers `blocks · 8` entries; and the [`super::code::CodeTerms::new`]
/// lane bound holds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "the LUT, shifts, panel, block range and output are one tile's input"
)]
unsafe fn fold_pair_range(
    entries: &[LutEntry],
    shift_vecs: &[[i32; 8]],
    panels: &[u8],
    blocks: usize,
    group: usize,
    b0: usize,
    b1: usize,
    out: &mut [i32; 2 * NQ_LUT_ROWS],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    // Panel B starts one panel's bytes into the pair.
    let a_ptr = panels.as_ptr();
    let b_ptr = a_ptr.wrapping_add(blocks * 128);
    let lut_ptr = entries.as_ptr();
    let run = if group >= 2 && group <= blocks {
        group
    } else {
        1
    };
    // The two panels' 32 output words are disjoint halves of `out`.
    let (out_a, out_b) = out.split_at_mut(NQ_LUT_ROWS);

    let mut b = b0;
    while b < b1 {
        let run_end = if run > 1 {
            ((b / run) + 1) * run
        } else {
            b + 1
        };
        let run_take = run_end.min(b1) - b;
        let sh = _mm_cvtsi32_si128(shift_vecs[b][0]);
        let mut r_off = 0usize;
        while r_off < run_take {
            let sub = (run_take - r_off).min(8);
            let mut a_lo_e = _mm256_setzero_si256();
            let mut a_lo_o = _mm256_setzero_si256();
            let mut a_hi = _mm256_setzero_si256();
            let mut b_lo_e = _mm256_setzero_si256();
            let mut b_lo_o = _mm256_setzero_si256();
            let mut b_hi = _mm256_setzero_si256();
            let mut k = 0usize;
            while k < sub {
                let blk = b + r_off + k;
                // SAFETY: `blk < b1 <= blocks`; both panel pointers cover `blocks * 128` bytes
                // and `lut_ptr` covers `blocks * 8` aligned `LutEntry`s.
                unsafe {
                    let wa = a_ptr.add(blk * 128);
                    let wb = b_ptr.add(blk * 128);
                    let lp = lut_ptr.add(blk * 8);
                    // One `LutEntry` pair (low then high nibble) serves both panels: the table
                    // load is shared, the two nibble extractions and four shuffles are not.
                    let mut g = 0usize;
                    while g < 4 {
                        let ca = _mm256_loadu_si256(wa.add(g * 32).cast());
                        let cb = _mm256_loadu_si256(wb.add(g * 32).cast());
                        let ia = _mm256_and_si256(ca, mask_0f);
                        let ib = _mm256_and_si256(cb, mask_0f);
                        lut_pair_entry(
                            lp.add(g * 2),
                            ia,
                            ib,
                            mask_00ff,
                            &mut a_lo_e,
                            &mut a_lo_o,
                            &mut a_hi,
                            &mut b_lo_e,
                            &mut b_lo_o,
                            &mut b_hi,
                        );
                        let ia = _mm256_and_si256(_mm256_srli_epi16::<4>(ca), mask_0f);
                        let ib = _mm256_and_si256(_mm256_srli_epi16::<4>(cb), mask_0f);
                        lut_pair_entry(
                            lp.add(g * 2 + 1),
                            ia,
                            ib,
                            mask_00ff,
                            &mut a_lo_e,
                            &mut a_lo_o,
                            &mut a_hi,
                            &mut b_lo_e,
                            &mut b_lo_o,
                            &mut b_hi,
                        );
                        g += 1;
                    }
                }
                k += 1;
            }
            // SAFETY: each half is 32 `i32`s.
            unsafe {
                flush_add_slice(a_lo_e, a_lo_o, a_hi, sh, out_a);
                flush_add_slice(b_lo_e, b_lo_o, b_hi, sh, out_b);
            }
            r_off += sub;
        }
        b += run_take;
    }
}

/// Apply one [`LutEntry`] to both panels' nibble indices and accumulate the 32-row selections.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "two panels' indices and six accumulators against one shared table entry"
)]
unsafe fn lut_pair_entry(
    lp: *const LutEntry,
    ia: __m256i,
    ib: __m256i,
    mask_00ff: __m256i,
    a_lo_e: &mut __m256i,
    a_lo_o: &mut __m256i,
    a_hi: &mut __m256i,
    b_lo_e: &mut __m256i,
    b_lo_o: &mut __m256i,
    b_hi: &mut __m256i,
) {
    // SAFETY: `lp` points to a valid 32-byte aligned `LutEntry`.
    let l = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128((*lp).lo.as_ptr().cast())) };
    let h = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128((*lp).hi.as_ptr().cast())) };
    let v = _mm256_shuffle_epi8(l, ia);
    *a_hi = _mm256_add_epi8(*a_hi, _mm256_shuffle_epi8(h, ia));
    *a_lo_e = _mm256_add_epi16(*a_lo_e, _mm256_and_si256(v, mask_00ff));
    *a_lo_o = _mm256_add_epi16(*a_lo_o, _mm256_srli_epi16::<8>(v));
    let v = _mm256_shuffle_epi8(l, ib);
    *b_hi = _mm256_add_epi8(*b_hi, _mm256_shuffle_epi8(h, ib));
    *b_lo_e = _mm256_add_epi16(*b_lo_e, _mm256_and_si256(v, mask_00ff));
    *b_lo_o = _mm256_add_epi16(*b_lo_o, _mm256_srli_epi16::<8>(v));
}

/// Add one sub-run's 32 raw selections to `out`, shifted by `sh`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "unaligned _mm256_loadu_si256 and _mm256_storeu_si256 accept any alignment"
)]
unsafe fn flush_add_slice(
    acc_lo_e: __m256i,
    acc_lo_o: __m256i,
    acc_hi: __m256i,
    sh: __m128i,
    out: &mut [i32],
) {
    let lo_p = _mm256_unpacklo_epi16(acc_lo_e, acc_lo_o);
    let hi_p = _mm256_unpackhi_epi16(acc_lo_e, acc_lo_o);
    let h_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(acc_hi));
    let h_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(acc_hi));
    let s = [
        _mm256_add_epi32(
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(lo_p)),
            _mm256_slli_epi32::<8>(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(h_lo))),
        ),
        _mm256_add_epi32(
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(hi_p)),
            _mm256_slli_epi32::<8>(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(h_lo))),
        ),
        _mm256_add_epi32(
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(lo_p)),
            _mm256_slli_epi32::<8>(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(h_hi))),
        ),
        _mm256_add_epi32(
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(hi_p)),
            _mm256_slli_epi32::<8>(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(h_hi))),
        ),
    ];
    let mut i = 0usize;
    while i < 4 {
        // SAFETY: `out` is 32 `i32`s; each store covers 8 words.
        unsafe {
            let at = out.as_mut_ptr().add(i * 8).cast::<__m256i>();
            let acc = _mm256_add_epi32(_mm256_loadu_si256(at), _mm256_sll_epi32(s[i], sh));
            _mm256_storeu_si256(at, acc);
        }
        i += 1;
    }
}

/// Sixty-four quantized selections at once over two contiguous repacked panels: the pair shares
/// every [`LutEntry`] load across both panels, halving the table traffic of two 32-row calls.
///
/// Exact over the [`super::code::CodeTerms`] domain: every output word equals
/// [`super::code::code_select_rows_twin`] bit for bit.
///
/// # Complexity
///
/// `O(64·len)` terms: eight LUT cache lines per block pair instead of sixteen, and one flush every
/// 8 blocks.
///
/// # Safety
///
/// The host CPU supports AVX2; `lut` covers `len.div_ceil(32)` blocks built from the zero-padded
/// codes; `shift_vecs` covers those blocks; `panels.len() >= 2 · blocks * 128`; `out.len() >= 64`;
/// `group` is `1` or an aligned equal-scale run length; and the [`super::code::CodeTerms::new`]
/// lane and total bounds hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_ptr_alignment,
    reason = "the LUT, shifts, two panels and output are the 64-row kernel's input"
)]
pub(super) unsafe fn code_select_64rows_repacked_avx2(
    lut: &CodeLut,
    shift_vecs: &[[i32; 8]],
    e_min: u32,
    panels: &[u8],
    len: usize,
    group: usize,
    out: &mut [i64],
) -> Option<()> {
    unsafe {
        code_select_64rows_entries_avx2(&lut.entries, shift_vecs, e_min, panels, len, group, out)
    }
}

/// Slice-backed entry of [`code_select_64rows_repacked_avx2`] for borrowed scratch LUTs.
///
/// # Safety
///
/// Same as [`code_select_64rows_repacked_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_arguments,
    reason = "the LUT entries, shifts, two panels and output are the 64-row kernel's input"
)]
pub(super) unsafe fn code_select_64rows_entries_avx2(
    entries: &[LutEntry],
    shift_vecs: &[[i32; 8]],
    e_min: u32,
    panels: &[u8],
    len: usize,
    group: usize,
    out: &mut [i64],
) -> Option<()> {
    let blocks = len.div_ceil(32);
    if entries.len() < blocks.checked_mul(8)?
        || shift_vecs.len() < blocks
        || panels.len() < blocks.checked_mul(128)?.checked_mul(2)?
        || out.len() < 2 * NQ_LUT_ROWS
    {
        return None;
    }
    let mut raw = [0i32; 2 * NQ_LUT_ROWS];
    // SAFETY: the checks above give every load its blocks, and `raw` is 64 words.
    unsafe {
        fold_pair_range(
            entries, shift_vecs, panels, blocks, group, 0, blocks, &mut raw,
        );
    }
    let mut r = 0usize;
    while r < 2 * NQ_LUT_ROWS {
        out[r] = i64::try_from(i128::from(raw[r]) << e_min).ok()?;
        r += 1;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_lut_avx2_equals_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x51A7_C0DE_1234_5678u64;
        for blocks in [1usize, 3, 17, 32] {
            let mut codes = vec![0i8; blocks * 32];
            for c in &mut codes {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let v = i8::try_from(i32::try_from((seed >> 32) % 255).expect("small") - 127)
                    .expect("code");
                *c = v;
            }
            let want = build_lut_scalar(&codes, blocks);
            // SAFETY: `std::is_x86_feature_detected!("avx2")` checked above and `codes.len() == blocks * 32`.
            let got = unsafe { build_lut_avx2(&codes, blocks) };
            assert_eq!(got, want, "blocks={blocks}");
        }
    }
}
