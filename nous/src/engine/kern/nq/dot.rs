//! Exact and ternary sign-dot primitives for `NanoQuant` projections.

use super::NqError;
use crate::engine::kern::pow2::act_scale;
use crate::format::nq::PackedLinear;

/// The sign dot `Σ (1 − 2·bit)·t[i]` of one packed row, written once for both accumulator widths.
///
/// `$acc` is `i64` when the caller's `n·max|t|` bound fits and `i128` otherwise; the bit mask is
/// all ones for `1` and zero for `0`, so `(t ^ mask) - mask` is `t` or `-t` without a branch.
macro_rules! sign_dot {
    ($t:expr, $words:expr, $len:expr, $acc:ty) => {{
        let mut acc: $acc = 0;
        let mut i = 0usize;
        for &wordbits in $words {
            let mut bits = wordbits;
            let end = (i + 32).min($len);
            while i < end {
                let mask = -<$acc>::from(bits & 1);
                acc += ($t[i] as $acc ^ mask) - mask;
                bits >>= 1;
                i += 1;
            }
        }
        acc
    }};
}

/// The narrow sign dot: the AVX2 byte source when the stage's planes are present, the AVX2
/// `i64`-lane source otherwise, the scalar macro when the host has no AVX2.
///
/// `t.len()` is at least `len` and `words` covers those `len` bits; every caller passes the
/// `len` terms the caller's `len·max|t| ≤ i64::MAX` bound covers. `sum` is `Σ t[..len]` and
/// `planes` the four-digit split of the same terms; the `i64`-lane source and the macro read
/// neither.
pub(super) fn sign_dot_i64(
    t: &[i64],
    planes: Option<&BytePlanes>,
    sum: i64,
    words: &[u32],
    len: usize,
) -> i64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        if let Some(planes) = planes {
            // SAFETY: the detection above names AVX2; `t.len() >= len`, `words` covers `len`
            // bits, `sum` is `Σ t[..len]`, and `Terms` builds planes only for a term set whose
            // four digits and `i32` lane sums are exact.
            return unsafe { sign_dot_planes_avx2(t, planes, sum, words, len) };
        }
        if std::arch::is_x86_feature_detected!("popcnt") {
            // SAFETY: the detection above names AVX2 and POPCNT, and `t.len() >= len` is the
            // callers' precondition, the same prefix the scalar macro indexes.
            return unsafe { sign_dot_avx2(t, words, len) };
        }
    }
    sign_dot!(t, words, len, i64)
}

/// The 64-term ternary cell in safe Rust: `Σ_{i<64} (1 − 2·bit_i(w))·t_i` with `t_i = [p_i] − [n_i]`
/// and the contract `p & n = 0`. Bit `i` of `w` is the stored weight sign, bit `i` of `p`/`n` the
/// positive/negative trit; the three states per term are exact:
/// `00 → 0`, `10 → 1 − 2b`, `01 → 2b − 1`.
///
/// This is the extracted body (the denotation `proof/corpus/WordRefinement.lean` states); the row
/// loop is the same identity with the row-independent `pc(p) − pc(n)` folded into one constant per
/// activation vector. `count_ones` is the intrinsic the twin names.
///
/// # Complexity
///
/// `O(1)` time: two masks, four popcounts, three subtractions. `O(1)` space.
#[allow(
    clippy::cast_possible_truncation,
    reason = "`count_ones` of a `u64` is at most 64, exact in `i32`"
)]
pub(super) fn ternary_block(w: u64, p: u64, n: u64) -> i32 {
    2 * ((w & n).count_ones().cast_signed()) - 2 * ((w & p).count_ones().cast_signed())
        + (p.count_ones().cast_signed())
        - (n.count_ones().cast_signed())
}

/// Four `i64` lanes per `__m256i`: the vector twin of [`sign_dot!`] for the narrow accumulator.
///
/// AVX2 has no `vpsignq`, so bit `b` of a word becomes the mask `-(b)` and each lane is
/// `(t ^ mask) − mask`: `t` for `0`, `−t` for `1`, the scalar macro's own expression. One word
/// drives eight four-lane groups; the trailing word shorter than 32 terms runs the scalar source,
/// so bits past `len` are padding on both paths.
///
/// `− mask` is `+ b`, and `Σ b` over a word is its `popcount`: the bit sum is a property of the
/// packed word, not of the lanes. The vector accumulator therefore holds only `Σ (t ^ mask)` and
/// the bit count is added once per word in `i64`, which removes the eight `vpsrlq` and eight
/// `vpaddq` the lane-wise form spent rebuilding it. The intermediates are the same ones the
/// lane-wise expression produces, so the narrow-accumulator bound is unchanged.
///
/// # Complexity
///
/// `O(len)` terms: `len/32` words, each eight groups of four loads, masks and adds, plus one
/// scalar popcount per word and at most 31 scalar tail terms. `O(1)` space: one vector
/// accumulator in registers.
///
/// # Safety
///
/// The host CPU supports AVX2, and `t.len() >= len`: the groups read `t[..len]`, the same prefix
/// [`sign_dot!`] indexes. The caller's `len·max|t| ≤ i64::MAX` bound keeps every lane sum exact,
/// because each lane and horizontal fold is a subset sum of `±t`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "`_mm256_loadu_si256` is the unaligned load; the cast target's alignment is not a \
              requirement of the instruction"
)]
pub(super) unsafe fn sign_dot_avx2(t: &[i64], words: &[u32], len: usize) -> i64 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_and_si256, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi64x, _mm256_setr_epi64x,
        _mm256_setzero_si256, _mm256_srli_epi64, _mm256_srlv_epi64, _mm256_sub_epi64,
        _mm256_xor_si256, _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64,
    };
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi64x(1);
    // `bits` is shifted right four bits per group, so these are the four bit positions the
    // group's lanes read relative to its first term.
    let lane = _mm256_setr_epi64x(0, 1, 2, 3);
    let mut acc = zero;
    let mut i = 0usize;
    let mut bits_total = 0i64;
    for &word in words {
        if i + 32 > len {
            break;
        }
        bits_total += i64::from(word.count_ones());
        let mut bits = _mm256_set1_epi64x(i64::from(word));
        let mut g = 0usize;
        while g < 8 {
            let at = i + g * 4;
            // SAFETY: `i + 32 <= len <= t.len()`, so this load reads inside `t`.
            unsafe {
                let v = _mm256_loadu_si256(t.as_ptr().add(at).cast::<__m256i>());
                let bit = _mm256_and_si256(_mm256_srlv_epi64(bits, lane), one);
                let mask = _mm256_sub_epi64(zero, bit);
                acc = _mm256_add_epi64(acc, _mm256_xor_si256(v, mask));
            }
            bits = _mm256_srli_epi64::<4>(bits);
            g += 1;
        }
        i += 32;
    }
    let half = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    let half = _mm_add_epi64(half, _mm_unpackhi_epi64(half, half));
    let mut total = _mm_cvtsi128_si64(half) + bits_total;
    if i < len {
        // One partial word is left and it starts at `i`, a multiple of 32; its bits past `len`
        // are padding. The scalar source cuts at the same bit, so both paths skip them.
        let tail_words = &words[(i / 32).min(words.len())..];
        total += sign_dot!(&t[i..], tail_words, len - i, i64);
    }
    total
}

/// The four signed byte digits of one stage's terms, little-endian two's complement:
/// `Σ_b 2^{8b}·plane[b][i] == exact[i]` for every term `i`.
///
/// Four planes are the same bytes a 32-bit term array would hold, split into four streams the
/// vector source reads one `__m256i` at a time. [`BytePlanes::of`] returns `None` when a term
/// needs a fifth digit, so the split is exact over its whole domain rather than rounded.
pub(super) struct BytePlanes {
    /// `plane[b][i]` is digit `b` of term `i`, as its two's-complement byte.
    pub(super) plane: [Box<[u8]>; 4],
}

impl BytePlanes {
    /// Split `exact` into four signed byte digits, or `None` when a term leaves the range four
    /// digits cover: `−2,155,905,152 … 2,139,062,143`, the `i32` range less its top 8,421,504
    /// values.
    ///
    /// # Complexity
    ///
    /// `O(n)` time, four shift-and-subtract steps per term; `O(n)` space, four bytes per term.
    pub(super) fn of(exact: &[i64]) -> Option<Self> {
        let n = exact.len();
        let mut plane: [Box<[u8]>; 4] = std::array::from_fn(|_| vec![0u8; n].into_boxed_slice());
        for (i, &value) in exact.iter().enumerate() {
            let mut rest = value;
            for digit in &mut plane {
                let byte = rest.to_le_bytes()[0];
                // The byte read back as `i8` without a cast: the pattern is the digit.
                let signed = i64::from(i8::from_ne_bytes([byte]));
                digit[i] = byte;
                rest = (rest - signed) >> 8;
            }
            if rest != 0 {
                return None;
            }
        }
        Some(Self { plane })
    }
}

/// Whether the byte source's `i32` lanes hold every partial sum: each lane takes four digits per
/// word and a digit is at most `128` below zero, so `512·ceil(len/32) ≤ i32::MAX` bounds a lane,
/// and the `i64` epilogue stays inside `i64` for every `len` this admits.
pub(super) fn lane_sums_fit(len: usize) -> bool {
    i32::try_from(len.div_ceil(32).saturating_mul(512)).is_ok()
}

/// Thirty-two terms per `__m256i`: the byte-plane twin of [`sign_dot!`] for the narrow accumulator.
///
/// A word's 32 bits become 32 `i8` selectors in five instructions: one broadcast, one `vpsrlvd`
/// that puts bits `4k..4k+3` in the low nibble of dword `k`, one `vpshufb` that repeats that
/// nibble across the dword's four bytes, one `vpand` with `[1,2,4,8]`, and one `vpshufb` that maps
/// `2^j` to `1`. Each digit plane then costs one `vpmaddubsw` (unsigned selector × signed digit,
/// adjacent pairs in `i16`), one `vpmaddwd` with ones (pairs to four-term `i32` lanes) and one
/// `vpaddd`; the load folds into the `vpmaddubsw`. The four plane sums are combined as
/// `Σ_b 2^{8b}·(Σ_{bit=1} digit_b) = Σ_{bit=1} t`, and the result is `Σ t − 2·Σ_{bit=1} t`, the
/// macro's `Σ (1 − 2·bit)·t`.
///
/// # Complexity
///
/// `O(len)` terms: `len/32` words of five selector instructions and four planes of three vector
/// operations, plus at most 31 scalar tail terms. `O(1)` space: four accumulator registers.
///
/// # Safety
///
/// The host CPU supports AVX2; `t.len() >= len`; each of `planes.plane` holds at least `len`
/// bytes; `words` covers `len` bits; `sum == Σ t[..len]`; every term splits into four digits (the
/// [`BytePlanes`] invariant); and `lane_sums_fit(len)` holds, so each `i32` lane sum, the four
/// `i64` plane sums and `2·Σ_{bit=1} t` are exact.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "`_mm256_loadu_si256` is the unaligned load; the cast target's alignment is not a \
              requirement of the instruction"
)]
pub(super) unsafe fn sign_dot_planes_avx2(
    t: &[i64],
    planes: &BytePlanes,
    sum: i64,
    words: &[u32],
    len: usize,
) -> i64 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_and_si256, _mm256_castsi256_si128,
        _mm256_cvtepi32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_min_epu8, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_set1_epi8, _mm256_setr_epi32, _mm256_setr_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_srlv_epi32, _mm_add_epi64, _mm_cvtsi128_si64,
        _mm_unpackhi_epi64,
    };
    // `[1,2,4,8]` in each dword: byte `j` of dword `k` tests bit `4k + j` of the word.
    let digit_mask = _mm256_set1_epi32(0x0804_0201);
    // `word >> 4k` in dword `k`, so its low nibble holds bits `4k..4k+3`.
    let bit_at = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    // Byte `j` of dword `k` takes lane byte `4k`: the low nibble, four times.
    let repeat = _mm256_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12,
        12, 12, 12,
    );
    let one = _mm256_set1_epi8(1);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); 4];
    let mut i = 0usize;
    for &word in words {
        if i + 32 > len {
            break;
        }
        let spread = _mm256_srlv_epi32(_mm256_set1_epi32(word.cast_signed()), bit_at);
        let nibble = _mm256_shuffle_epi8(spread, repeat);
        // The masked byte is one of `1, 2, 4, 8` (or zero), so `min(x, 1)` is the same selector
        // as the table it replaces, on an ALU port instead of a shuffle port.
        let select = _mm256_min_epu8(_mm256_and_si256(nibble, digit_mask), one);
        let mut b = 0usize;
        while b < 4 {
            // SAFETY: `i + 32 <= len <= planes.plane[b].len()`, so the load reads inside it.
            let digits =
                unsafe { _mm256_loadu_si256(planes.plane[b].as_ptr().add(i).cast::<__m256i>()) };
            let pair = _mm256_maddubs_epi16(select, digits);
            acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(pair, ones));
            b += 1;
        }
        i += 32;
    }
    // The four plane sums to `i64`, then `Σ_b 2^{8b}·(Σ_{bit=1} digit_b)`.
    let mut selected = 0i64;
    let mut b = 0usize;
    while b < 4 {
        let lane = acc[b];
        let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(lane));
        let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(lane));
        let quad = _mm256_add_epi64(lo, hi);
        let half = _mm_add_epi64(
            _mm256_castsi256_si128(quad),
            _mm256_extracti128_si256::<1>(quad),
        );
        let half = _mm_add_epi64(half, _mm_unpackhi_epi64(half, half));
        selected += _mm_cvtsi128_si64(half) << (8 * b);
        b += 1;
    }
    let mut total = sum;
    if i < len {
        // The partial word starts at `i`, a multiple of 32; its bits past `len` are padding.
        // The plane identity covers `t[..i]`, so the tail's own `Σ t` leaves `total` and the
        // scalar source supplies the tail's signed sum.
        let tail_len = len - i;
        let tail = &t[i..i + tail_len];
        total -= tail.iter().copied().sum::<i64>();
        total += sign_dot!(tail, &words[(i / 32).min(words.len())..], tail_len, i64);
    }
    total - 2 * selected
}

/// One stage's terms in the forms the sign dot reads: the exact `i64` values, their four signed
/// byte digits when the split and the lane sums are exact, and the exact row sum.
pub(super) struct Terms<'a> {
    /// The exact terms: the scalar source's values and the `i64`-lane source's input.
    pub(super) exact: &'a [i64],
    /// The four byte digits, present when every term splits into four and the lanes fit.
    pub(super) planes: Option<BytePlanes>,
    /// `Σ exact`, the byte source's `Σ t` term.
    pub(super) sum: i64,
}

impl<'a> Terms<'a> {
    /// Read `exact` into its three forms: one `O(n)` pass for the sum and one for the digits.
    ///
    /// The caller has checked `n·max|exact| ≤ i64::MAX`, so the sum and the plane source's
    /// intermediates are exact.
    pub(super) fn new(exact: &'a [i64]) -> Self {
        let sum = exact.iter().copied().sum();
        let planes = if lane_sums_fit(exact.len()) {
            BytePlanes::of(exact)
        } else {
            None
        };
        Self { exact, planes, sum }
    }

    /// The narrow sign dot of `words` over `exact[..len]`; `len` is `exact.len()`.
    pub(super) fn dot(&self, words: &[u32], len: usize) -> i64 {
        sign_dot_i64(self.exact, self.planes.as_ref(), self.sum, words, len)
    }
}

/// One 64-term block of the ternary activation reader: the positive and negative trit masks and
/// the block scale's exponent.
///
/// The masks are the quantiser's, not the pack's: bit `i` of `p` is `τ_i = +1`, bit `i` of `n` is
/// `τ_i = −1`, and `p & n = 0`. Bits past the block's real term count are zero, so a tail word's
/// padding bits meet only zero masks.
pub(super) struct TernaryBlock {
    /// `τ_i = +1` at bit `i`.
    pub(super) p: u64,
    /// `τ_i = −1` at bit `i`.
    pub(super) n: u64,
    /// `k_b`: the block scale is `2^{k_b}` (`0` for an all-zero block).
    pub(super) shift: u32,
}

/// One activation in the ternary block reader: the per-64-term masks of
/// `t̂_i = 2^{k_b+6}·τ_i`, the pure trit level with the code residual dropped.
///
/// The reader is exact for `t̂`; the error against the pre-scaled activation is the dropped code
/// residual, which the 0.6B PPL arm measures.
pub(super) struct TernaryTerms {
    pub(super) blocks: Vec<TernaryBlock>,
    pub(super) len: usize,
}

impl TernaryTerms {
    /// Quantize `x` into the 64-term ternary form. `x` is the engine's pre-scaled Q32.32
    /// activation, so the block scale is chosen on the words the projection actually reads.
    ///
    /// Per block: `S = 2^k` the smallest power of two with `127·S ≥ absmax`, `c = round(x/S)` by
    /// the same ties-away rule as `quant_act`, and `τ = sign(c)` when `2|c| > 64` else `0`. The
    /// code residual `r = c − 64·τ` is dropped.
    ///
    /// # Complexity
    ///
    /// `O(n)` time and `O(n/64)` space in the activation length `n`: one absmax pass and one code
    /// pass per block.
    pub(super) fn new(x: &[i64]) -> Option<Self> {
        let blocks = x.len().div_ceil(64);
        let mut out: Vec<TernaryBlock> = Vec::with_capacity(blocks);
        let mut b = 0usize;
        while b < blocks {
            let lo = b * 64;
            let take = (x.len() - lo).min(64);
            let mut absmax = 0u64;
            let mut j = lo;
            while j < lo + take {
                absmax = absmax.max(x[j].unsigned_abs());
                j += 1;
            }
            let scale = act_scale(absmax)?;
            let shift = if scale == 0 {
                0
            } else {
                scale.trailing_zeros()
            };
            let mut p = 0u64;
            let mut n = 0u64;
            j = 0;
            while j < take {
                let t = x[lo + j];
                let tau = if scale == 0 {
                    0i64
                } else {
                    let mag = u128::from(t.unsigned_abs());
                    let q = (2 * mag + u128::from(scale)) / (2 * u128::from(scale));
                    let q = i64::try_from(q).ok()?;
                    let code = if t < 0 { -q } else { q };
                    if 2 * code.unsigned_abs() > 64 {
                        code.signum()
                    } else {
                        0
                    }
                };
                if tau > 0 {
                    p |= 1u64 << j;
                } else if tau < 0 {
                    n |= 1u64 << j;
                }
                j += 1;
            }
            out.push(TernaryBlock { p, n, shift });
            b += 1;
        }
        Some(Self {
            blocks: out,
            len: x.len(),
        })
    }

    /// The ternary sign dot `Σ_i (1 − 2·bit_i(w))·t̂_i` over the first `len` terms, or `None` when
    /// `len` is not this reader's activation (the caller then keeps the exact source).
    ///
    /// Per block the stored weight word and the trit masks meet [`ternary_block`]'s `2d + c`
    /// identity, shifted once by the block exponent: `t̂_i = 2^{k_b+6}·τ_i`, so the block sum is
    /// `(2d + c) << (k_b + 6)`.
    ///
    /// # Complexity
    ///
    /// `O(len/64)` time: four popcounts, three subtractions and one shift per block. `O(1)` space.
    pub(super) fn dot(&self, words: &[u32], len: usize) -> Option<i128> {
        if len != self.len || words.len() < len.div_ceil(32) {
            return None;
        }
        let mut acc: i128 = 0;
        let mut b = 0usize;
        while b < self.blocks.len() {
            let block = &self.blocks[b];
            let low = u64::from(words[2 * b]);
            let w = if 2 * b + 1 < words.len() && 64 * b + 32 < len {
                low | (u64::from(words[2 * b + 1]) << 32)
            } else {
                low
            };
            // The masks are zero past the block's real length, so the padding bits of `w`
            // contribute nothing.
            acc += i128::from(ternary_block(w, block.p, block.n)) << (block.shift + 6);
            b += 1;
        }
        Some(acc)
    }
}

pub(super) use sign_dot;

/// The decoded geometry of one packed linear: strides, sparse columns and residual planes.
pub(super) struct Shape {
    pub(super) u_words: usize,
    pub(super) v_words: usize,
    pub(super) salient_len: usize,
    pub(super) k: usize,
    pub(super) res_words: usize,
    pub(super) res_layers: usize,
}

/// Validate a [`PackedLinear`]'s dimensions and section lengths.
pub(super) fn checked_shape(p: &PackedLinear) -> Result<Shape, NqError> {
    if p.out == 0 || p.inn == 0 || p.rank == 0 {
        return Err(NqError::Packed {
            field: "dimensions",
            have: 0,
            expected: 1,
        });
    }
    let u_words = p.rank.div_ceil(32);
    let v_words = p.inn.div_ceil(32);
    let u_len = p.out.checked_mul(u_words).ok_or(NqError::Overflow)?;
    let v_len = p.rank.checked_mul(v_words).ok_or(NqError::Overflow)?;
    if p.u.len() != u_len {
        return Err(NqError::Packed {
            field: "U",
            have: p.u.len(),
            expected: u_len,
        });
    }
    if p.v.len() != v_len {
        return Err(NqError::Packed {
            field: "V",
            have: p.v.len(),
            expected: v_len,
        });
    }
    if p.s_pre.len() != p.inn {
        return Err(NqError::Packed {
            field: "s_pre",
            have: p.s_pre.len(),
            expected: p.inn,
        });
    }
    if p.s_mid.len() != p.rank {
        return Err(NqError::Packed {
            field: "s_mid",
            have: p.s_mid.len(),
            expected: p.rank,
        });
    }
    if p.s_post.len() != p.out {
        return Err(NqError::Packed {
            field: "s_post",
            have: p.s_post.len(),
            expected: p.out,
        });
    }
    let k = p.salient_idx.len();
    if k > p.inn {
        return Err(NqError::Packed {
            field: "salient_idx",
            have: k,
            expected: p.inn,
        });
    }
    let salient_len = p.out.checked_mul(k).ok_or(NqError::Overflow)?;
    if p.salient.len() != salient_len {
        return Err(NqError::Packed {
            field: "salient",
            have: p.salient.len(),
            expected: salient_len,
        });
    }
    let res_words = p.inn.div_ceil(32);
    let res_len = p
        .res_layers
        .checked_mul(p.out)
        .and_then(|x| x.checked_mul(res_words))
        .ok_or(NqError::Overflow)?;
    if p.res.len() != res_len {
        return Err(NqError::Packed {
            field: "res",
            have: p.res.len(),
            expected: res_len,
        });
    }
    let s_res_len = p.res_layers.checked_mul(p.out).ok_or(NqError::Overflow)?;
    if p.s_res.len() != s_res_len {
        return Err(NqError::Packed {
            field: "s_res",
            have: p.s_res.len(),
            expected: s_res_len,
        });
    }
    Ok(Shape {
        u_words,
        v_words,
        salient_len,
        k,
        res_words,
        res_layers: p.res_layers,
    })
}
