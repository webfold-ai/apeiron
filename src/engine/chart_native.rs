//! The public face of the chart's native row kernels: one function that serves one weight row
//! straight from its GGUF block bytes — the file's own precision, no dequant round-trip — for
//! the `Q8_0`, `Q4_K`, `Q5_K` and `Q6_K` families. It dispatches to the chart's exact integer
//! `q8act` row kernels (`chart::q8act_q8_0_row_fast`, `chart::q8act_q4_k_row_fast`,
//! `chart::kcols_q5::q8act_q5_k_row_fast`, `chart::q8act_q6_k_row_fast`) and refuses everything
//! it cannot serve with an error — an unsupported family, a short slice, a block scale that is
//! not finite, or a call whose exact-`i128` range bound cannot be proven in range. It never
//! returns a wrong number.
//!
//! # The activation contract (how the caller fills the arguments)
//!
//! Quantize the row-length activation vector exactly the way the chart's own projection does,
//! with [`crate::engine::chart::quant_act`] (the llama.cpp `q8_0` activation shape): per
//! 32-wide block `b` (the last block of a whole vector is never ragged on this facade's
//! geometry), the smallest power-of-two scale `S_b = 2^e_b` with `127·S_b ≥ absmax_b`, and
//! int8 codes `xq_j ∈ [−127, 127]` rounding to nearest, ties away from zero. The dequantized
//! activation `x̂_j = S_b·xq_j` is then exact in Q32.32 and `|x_j − x̂_j| ≤ S_b/2`.
//!
//! The three activation arguments of [`row_dot_native`] are exactly that quantization:
//! `codes` is the per-element `xq_j` vector (`32·blocks` lanes), `act_scales` holds the
//! per-block `S_b` in Q32.32 units (one per 32 lanes; the fold multiplies every group's
//! contribution by its block's scale, so scales are not optional), and `xsums` holds the
//! per-block sums `Σ xq` ([`crate::engine::chart::portable::block_xsums`]); the affine
//! `Q4_K`/`Q5_K` rows subtract `w_min·Σ xq` per group, so their calls need them, while the
//! offset-free `Q8_0`/`Q6_K` rows ignore `xsums` entirely. This is the same data the chart's
//! internal projection plan carries ([`crate::engine::chart::q8act_plan`] computes it once per
//! call and hands it to [`crate::engine::chart::q8act_row_i128_fast`]).
//!
//! # Admission (the bound the caller should apply before calling)
//!
//! The fast kernels accumulate in exact `i128`, which is proven in range by the chart's
//! admission rule ([`crate::engine::chart::q8act_fast_bound_ok`], the `fast` arm of
//! [`crate::engine::chart::q8act_plan`]):
//! `n_in · (65504·2^32) · top · 127 · S_max < i128::MAX`, with the family magnitude tops
//! `Q8_0` 128, `Q4_K` 1008, `Q5_K` 2016 (`63·31 + 63`) and `Q6_K` 4096. The facade re-runs
//! that rule on every call and returns [`ChartNativeError::RangeUnproven`] instead of computing
//! an unprovable sum; a caller that pre-filters with `q8act_plan` (the admission the `q8act`
//! type-id swap in the chart's fast-row facade uses) never sees the refusal. Every finite
//! scale decodes through the table lookup `f16_to_fixed_fast`; an `Inf`/`NaN` exponent refuses
//! the row, identically for every family.
//!
//! # Geometry
//!
//! `blocks` counts the family's ggml blocks: 32 weights (`Q8_0_BLOCK_BYTES` = 34 bytes) for
//! `Q8_0`, and `QK_K` = 256 weights (`Q4_K` 144, `Q5_K` 176, `Q6_K` 210 bytes) for the K
//! faces. `row` must hold at least `blocks` of them, `codes` exactly `qk·blocks` lanes,
//! `act_scales` exactly `8·blocks` (K) or `blocks` (`Q8_0`) scales, and `xsums` at least
//! `8·blocks` entries for `Q4_K`/`Q5_K`. `avx = true` selects the AVX2 cores; on a host
//! without AVX2 the same exact portable arithmetic runs instead, so the flag only ever changes
//! speed, never the value.
use crate::engine::chart::kcols_q5::{q8act_q5_k_row_fast, Q5_K_BLOCK_BYTES};
use crate::engine::chart::{
    q8act_fast_bound_ok, q8act_q4_k_row_fast, q8act_q6_k_row_fast, q8act_q8_0_row_fast, QuantAct,
};
use crate::format::quant::{Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK_K};

/// ggml `Q5_K` (type id 13): the family `chart::kcols_q5` serves. [`crate::format::quant`]'s
/// id table does not carry it yet — the `q8act` type-id swap adds it there; until then the
/// facade owns the constant.
pub const GGML_TYPE_Q5_K: u32 = 13;

/// Lanes of one activation quantization block: the block width `chart::quant_act` and the
/// kernels are built around.
const ACT_QK: usize = 32;

/// A refused [`row_dot_native`] call. Integer-only, so a consumer matches without formatting;
/// every variant leaves the row uncomputed (there is no partial result).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartNativeError {
    /// The ggml type id is not one of the four served faces (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
    UnsupportedType {
        /// The refused type id.
        ggml_type: u32,
    },
    /// A slice is shorter than the family geometry requires: the row's bytes, the codes, the
    /// scales, or (for the affine families) the per-block sums.
    ShortPayload {
        /// Extent the geometry requires.
        need: usize,
        /// Extent actually supplied.
        have: usize,
    },
    /// The call's exact-`i128` range bound cannot be proven in range
    /// (`q8act_fast_bound_ok` refused the family's admission); nothing was computed.
    RangeUnproven,
    /// A block scale decoded to an `Inf`/`NaN` `f16` exponent: the row-scoped refusal the
    /// single-column kernels themselves report.
    NonFiniteScale,
}

impl core::fmt::Display for ChartNativeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ChartNativeError::UnsupportedType { ggml_type } => {
                write!(f, "unsupported ggml type {ggml_type}")
            }
            ChartNativeError::ShortPayload { need, have } => {
                write!(f, "short payload: need {need}, have {have}")
            }
            ChartNativeError::RangeUnproven => {
                write!(f, "exact i128 range bound unproven for this call")
            }
            ChartNativeError::NonFiniteScale => write!(f, "non-finite block scale"),
        }
    }
}

impl std::error::Error for ChartNativeError {}

/// One weight row's exact pre-rounding dot against an int8-quantized activation vector, in the
/// `q8act` accumulator's own units (Q32.32 activation scale times Q32.32 weight scale, i.e.
/// `Σ w_j·x̂_j · 2^64`); the caller rounds once with the chart's `round_shift_32` epilogue, as
/// [`crate::engine::chart::matvec_q8act`] does. See the module docs for the activation
/// contract, the admission bound and the geometry.
///
/// # Errors
///
/// [`ChartNativeError::UnsupportedType`] for any ggml type outside {`Q8_0`, `Q4_K`, `Q5_K`,
/// `Q6_K`}, [`ChartNativeError::ShortPayload`] for a slice shorter than the geometry,
/// [`ChartNativeError::RangeUnproven`] when the exact-`i128` admission fails, and
/// [`ChartNativeError::NonFiniteScale`] for an `Inf`/`NaN` block scale.
///
/// # Complexity
///
/// `O(n_in)` time in exact integer multiply-adds, `O(n_in)` for the internal activation copy,
/// no allocation beyond it.
pub fn row_dot_native(
    ggml_type: u32,
    row: &[u8],
    blocks: usize,
    codes: &[i8],
    act_scales: &[i64],
    xsums: &[i32],
    avx: bool,
) -> Result<i128, ChartNativeError> {
    // The family table: (weights per block, bytes per block, magnitude top, narrow) — the tops
    // are `q8act_plan`'s own admission constants, `Q5_K`'s `63·31 + 63 = 2016` included.
    let (qk, bb, top, narrow) = match ggml_type {
        crate::format::quant::GGML_TYPE_Q8_0 => (ACT_QK, Q8_0_BLOCK_BYTES, 128i128, true),
        crate::format::quant::GGML_TYPE_Q4_K => (QK_K, Q4_K_BLOCK_BYTES, 1008, false),
        GGML_TYPE_Q5_K => (QK_K, Q5_K_BLOCK_BYTES, 2016, false),
        crate::format::quant::GGML_TYPE_Q6_K => (QK_K, Q6_K_BLOCK_BYTES, 4096, false),
        _ => return Err(ChartNativeError::UnsupportedType { ggml_type }),
    };
    let n_in = qk
        .checked_mul(blocks)
        .ok_or(ChartNativeError::RangeUnproven)?;
    let need_row = bb
        .checked_mul(blocks)
        .ok_or(ChartNativeError::RangeUnproven)?;
    if row.len() < need_row {
        return Err(ChartNativeError::ShortPayload {
            need: need_row,
            have: row.len(),
        });
    }
    if codes.len() != n_in {
        return Err(ChartNativeError::ShortPayload {
            need: n_in,
            have: codes.len(),
        });
    }
    let groups = n_in / ACT_QK;
    if act_scales.len() != groups {
        return Err(ChartNativeError::ShortPayload {
            need: groups,
            have: act_scales.len(),
        });
    }
    // The affine families read one `Σ xq` per 32-lane group; the offset-free ones ignore the
    // sums, so the caller may pass anything for them.
    let affine = ggml_type == GGML_TYPE_Q5_K || ggml_type == crate::format::quant::GGML_TYPE_Q4_K;
    if affine && xsums.len() < groups {
        return Err(ChartNativeError::ShortPayload {
            need: groups,
            have: xsums.len(),
        });
    }
    let q = QuantAct::from_parts(act_scales.to_vec(), codes.to_vec());
    // The fast kernels' precondition, re-checked here so no caller can push a sum out of
    // `i128` through the facade: `q8act_plan`'s own admission, verbatim.
    if !q8act_fast_bound_ok(n_in, top, &q, narrow) {
        return Err(ChartNativeError::RangeUnproven);
    }
    let dot = match ggml_type {
        crate::format::quant::GGML_TYPE_Q8_0 => q8act_q8_0_row_fast(row, blocks, &q, avx),
        crate::format::quant::GGML_TYPE_Q4_K => {
            q8act_q4_k_row_fast(row, 4 * blocks, &q, xsums, avx)
        }
        GGML_TYPE_Q5_K => q8act_q5_k_row_fast(row, blocks, &q, xsums, avx),
        _ => q8act_q6_k_row_fast(row, blocks, &q, avx),
    };
    dot.ok_or(ChartNativeError::NonFiniteScale)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "test-only fixture arithmetic on bounded small values; not extracted"
    )]

    use super::*;

    /// xorshift64: the deterministic stream the chart's own fixtures use.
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

    /// Per-32-lane `Σ xq` of a code vector: the chart's `portable::block_xsums`, restated here
    /// because that helper is `pub(super)` to the chart module (a consumer computes the same
    /// four-line loop).
    fn block_sums(codes: &[i8]) -> Vec<i32> {
        let mut out = Vec::new();
        let mut base = 0usize;
        while base + ACT_QK <= codes.len() {
            let mut acc = 0i32;
            let mut l = 0usize;
            while l < ACT_QK {
                acc += i32::from(codes[base + l]);
                l += 1;
            }
            out.push(acc);
            base += ACT_QK;
        }
        out
    }

    /// A `rows × blocks` payload of the family's random block bytes with every block's `f16`
    /// scale(s) overwritten, so each block is well formed while its codes and packed scales are
    /// random (`chart::tests::random_payload`, narrowed to the four served families).
    fn payload(
        ggml_type: u32,
        rows: usize,
        blocks: usize,
        d: u16,
        dmin: u16,
        seed: u64,
    ) -> Vec<u8> {
        let bb = match ggml_type {
            crate::format::quant::GGML_TYPE_Q8_0 => Q8_0_BLOCK_BYTES,
            crate::format::quant::GGML_TYPE_Q4_K => Q4_K_BLOCK_BYTES,
            GGML_TYPE_Q5_K => Q5_K_BLOCK_BYTES,
            _ => Q6_K_BLOCK_BYTES,
        };
        let row_bytes = blocks * bb;
        let mut raw = vec![0u8; rows * row_bytes];
        let mut state = seed;
        let mut i = 0usize;
        while i < raw.len() {
            raw[i] = (next_rand(&mut state) & 0xff) as u8;
            i += 1;
        }
        let mut block = 0usize;
        while block < rows * blocks {
            let o = block * bb;
            match ggml_type {
                crate::format::quant::GGML_TYPE_Q8_0 => {
                    raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                }
                crate::format::quant::GGML_TYPE_Q4_K | GGML_TYPE_Q5_K => {
                    raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                    raw[o + 2..o + 4].copy_from_slice(&dmin.to_le_bytes());
                }
                _ => {
                    let off = o + bb - 2;
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                }
            }
            block += 1;
        }
        raw
    }

    /// The kernel each family's facade arm dispatches to, called with the converted geometry
    /// the facade is supposed to reproduce.
    fn kernel_of_family(
        ggml_type: u32,
        row: &[u8],
        blocks: usize,
        q: &QuantAct,
        xsums: &[i32],
        avx: bool,
    ) -> Option<i128> {
        match ggml_type {
            crate::format::quant::GGML_TYPE_Q8_0 => q8act_q8_0_row_fast(row, blocks, q, avx),
            crate::format::quant::GGML_TYPE_Q4_K => {
                q8act_q4_k_row_fast(row, 4 * blocks, q, xsums, avx)
            }
            GGML_TYPE_Q5_K => q8act_q5_k_row_fast(row, blocks, q, xsums, avx),
            _ => q8act_q6_k_row_fast(row, blocks, q, avx),
        }
    }

    /// Every family's facade result equals its kernel's on the same blocks — random payloads
    /// (one and two family blocks) for all four faces and the hand-built `Q5_K` block with both
    /// `get_scale_min_k4` branches — with and without the AVX2 flag.
    #[test]
    fn facade_matches_the_native_kernels_per_family() {
        const TYPES: [u32; 4] = [
            crate::format::quant::GGML_TYPE_Q8_0,
            crate::format::quant::GGML_TYPE_Q4_K,
            GGML_TYPE_Q5_K,
            crate::format::quant::GGML_TYPE_Q6_K,
        ];
        const D: u16 = 0x3c00;
        const DMIN: u16 = 0x3400;
        let mut seed = 0x77e1_f00d_5a5e_11edu64;
        for ggml_type in TYPES {
            let qk = if ggml_type == crate::format::quant::GGML_TYPE_Q8_0 {
                ACT_QK
            } else {
                QK_K
            };
            for blocks in [1usize, 2] {
                let n_in = qk * blocks;
                let bb = if ggml_type == crate::format::quant::GGML_TYPE_Q8_0 {
                    Q8_0_BLOCK_BYTES
                } else if ggml_type == crate::format::quant::GGML_TYPE_Q4_K {
                    Q4_K_BLOCK_BYTES
                } else if ggml_type == GGML_TYPE_Q5_K {
                    Q5_K_BLOCK_BYTES
                } else {
                    Q6_K_BLOCK_BYTES
                };
                let row_bytes = blocks * bb;
                let raw = payload(ggml_type, 2, blocks, D, DMIN, seed);
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                for r in 0..2 {
                    let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let q = crate::engine::chart::quant_act(&random_x(n_in, seed ^ r as u64))
                        .expect("small activations quantize");
                    let codes = q.codes().to_vec();
                    let scales = q.scales().to_vec();
                    let xsums = block_sums(&codes);
                    for avx in [false, true] {
                        let got =
                            row_dot_native(ggml_type, row, blocks, &codes, &scales, &xsums, avx)
                                .expect("well-formed admitted call");
                        let want = kernel_of_family(ggml_type, row, blocks, &q, &xsums, avx)
                            .expect("finite scales");
                        assert_eq!(
                            got, want,
                            "facade diverged from the kernel (type {ggml_type}, blocks \
                             {blocks}, row {r}, avx {avx})"
                        );
                    }
                }
            }
        }
    }

    /// The `Q5_K` hand block with known nibbles and high bits (the fixture from
    /// `chart::kcols_q5::tests`, both `get_scale_min_k4` branches): the facade returns the
    /// kernel's exact dot.
    #[test]
    fn facade_matches_the_kernel_on_the_q5_k_hand_block() {
        const SCALES: [u8; 12] = [
            0xd5, 0xe6, 0xf7, 0xc8, 0x59, 0x6a, 0x7b, 0x0d, 0xce, 0xdf, 0xf0, 0x91,
        ];
        let mut blk = [0u8; Q5_K_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        blk[4..16].copy_from_slice(&SCALES);
        blk[16] = 0xff;
        blk[17] = 0xaa;
        let mut l = 0usize;
        while l < QK_K / 2 {
            blk[48 + l] = 0x57; // `Q5_K_QL_OFF` = 48: d, dmin, scales[12], qh[32], ql[128]
            l += 1;
        }
        let codes: Vec<i8> = (0..QK_K).map(|j| if j % 2 == 0 { 1 } else { -1 }).collect();
        let q = QuantAct::from_parts(vec![1i64 << 32; QK_K / ACT_QK], codes.clone());
        let xsums = block_sums(&codes);
        let got = row_dot_native(GGML_TYPE_Q5_K, &blk, 1, &codes, q.scales(), &xsums, false)
            .expect("admitted well-formed call");
        let want = q8act_q5_k_row_fast(&blk, 1, &q, &xsums, false).expect("finite scales");
        assert_eq!(got, want, "facade diverged from the q5_k kernel");
    }

    /// An unsupported ggml type is refused with [`ChartNativeError::UnsupportedType`], never
    /// computed through some other family's geometry: `Q5_0` (6, a different face the chart
    /// serves internally but this facade does not) and an out-of-range id.
    #[test]
    fn unsupported_types_are_refused() {
        let codes = vec![0i8; ACT_QK];
        let scales = vec![1i64 << 32; 1];
        for ggml_type in [6u32, 99] {
            assert_eq!(
                row_dot_native(ggml_type, &[0u8; 34], 1, &codes, &scales, &[], false),
                Err(ChartNativeError::UnsupportedType { ggml_type }),
                "type {ggml_type} must refuse"
            );
        }
    }

    /// The remaining refusal classes: a short row, short affine sums, an `Inf` block scale (the
    /// kernels' own refusal), and an exact-`i128` admission failure from extreme scales.
    #[test]
    fn refusal_classes_match_the_contract() {
        const Q5K: u32 = GGML_TYPE_Q5_K;
        // Short row: the geometry wants 176 bytes for one `Q5_K` block.
        let codes = vec![1i8; QK_K];
        let scales = vec![1i64 << 32; 8];
        let xsums = block_sums(&codes);
        assert_eq!(
            row_dot_native(Q5K, &[0u8; 175], 1, &codes, &scales, &xsums, false),
            Err(ChartNativeError::ShortPayload {
                need: 176,
                have: 175
            })
        );
        // Short affine sums: `Q4_K` with one `Σ xq` fewer than its eight groups.
        let row4 = vec![0u8; Q4_K_BLOCK_BYTES];
        assert_eq!(
            row_dot_native(
                crate::format::quant::GGML_TYPE_Q4_K,
                &row4,
                1,
                &codes,
                &scales,
                &xsums[..7],
                false
            ),
            Err(ChartNativeError::ShortPayload { need: 8, have: 7 })
        );
        // A well-formed call with `act_scales` one short.
        assert_eq!(
            row_dot_native(Q5K, &[0u8; 176], 1, &codes, &scales[..7], &xsums, false),
            Err(ChartNativeError::ShortPayload { need: 8, have: 7 })
        );
        // `Inf` block scale: the kernel refuses with `None`, the facade with `NonFiniteScale`.
        let inf_payload = payload(
            crate::format::quant::GGML_TYPE_Q4_K,
            1,
            1,
            0x7c00,
            // finite, so only `d` is non-finite.
            0x3400,
            0x1234_5678_9abc_def0u64,
        );
        assert_eq!(
            row_dot_native(
                crate::format::quant::GGML_TYPE_Q4_K,
                &inf_payload,
                1,
                &codes,
                &scales,
                &xsums,
                false
            ),
            Err(ChartNativeError::NonFiniteScale)
        );
        // Extreme scales: the exact-`i128` admission fails and nothing is computed.
        let big = vec![i64::MAX; 1];
        assert_eq!(
            row_dot_native(
                crate::format::quant::GGML_TYPE_Q8_0,
                &[0u8; Q8_0_BLOCK_BYTES],
                1,
                &codes[..ACT_QK],
                &big,
                &[],
                false
            ),
            Err(ChartNativeError::RangeUnproven)
        );
    }
}
