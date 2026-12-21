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
use crate::engine::chart::portable::block_xsums;
use crate::engine::chart::{
    q8act_fast_bound_ok, q8act_q4_k_row_fast, q8act_q6_k_row_fast, q8act_q8_0_row_fast, quant_act,
    QuantAct,
};
use crate::format::quant::{Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK_K};

/// ggml `Q5_K` (type id 13): the family `chart::kcols_q5` serves through BOTH public faces —
/// [`row_dot_native`]/[`row_dot_plan`] (exact `i128`) and [`row_dot_fast`] (the chain's default on
/// an AVX2 build) (`tests/q5_k_chart_native_pin.rs`, Orca item 726) — and the type the DP4A
/// decode chain serves as stored (`gpu::decode::pack::pack_q5_k_raw`, Orca item 728). The id, the
/// 176-byte block geometry and the checked field readers are
/// [`crate::format::quant::GGML_TYPE_Q5_K`]'s; the facade keeps its own constant because
/// omnigenous pins it by name, and `q5_k_faces_agree_with_the_id_table` pins the two equal.
/// `tests/q5_k_whole_file_fact.rs` pins the two tables' answers side by side over the shard's
/// directory.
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
    let (qk, bb, top, narrow) =
        family_table(ggml_type).ok_or(ChartNativeError::UnsupportedType { ggml_type })?;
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

/// The served families' table: `(weights per block, bytes per block, magnitude top, narrow)` —
/// the geometry every served call checks its payloads against, and the admission constants
/// `q8act_plan` uses (`Q5_K`'s top `63·31 + 63 = 2016` included). Shared by [`row_dot_native`]
/// and [`act_plan_admitted`] so the two cannot disagree about a family.
fn family_table(ggml_type: u32) -> Option<(usize, usize, i128, bool)> {
    match ggml_type {
        crate::format::quant::GGML_TYPE_Q8_0 => Some((ACT_QK, Q8_0_BLOCK_BYTES, 128, true)),
        crate::format::quant::GGML_TYPE_Q4_K => Some((QK_K, Q4_K_BLOCK_BYTES, 1008, false)),
        GGML_TYPE_Q5_K => Some((QK_K, Q5_K_BLOCK_BYTES, 2016, false)),
        crate::format::quant::GGML_TYPE_Q6_K => Some((QK_K, Q6_K_BLOCK_BYTES, 4096, false)),
        _ => None,
    }
}

/// The quantized activation plan the native row kernels consume: the per-lane int8 codes, the
/// per-32-lane-block Q32.32 scales, and the per-block `Σ xq`. Built ONCE per activation vector
/// by [`build_act_plan`] and reused for every row of a projection — the same data the chart's
/// internal projection plan carries, handed across the facade so a consumer never re-derives
/// the quantization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActPlan {
    /// Per-lane int8 codes: `qk·blocks` lanes, one per weight the row dots against.
    pub codes: Vec<i8>,
    /// Per-32-lane-block scales in Q32.32 units: `n_in/32` entries, each a power of two (0 for
    /// an all-zero block), the llama.cpp `q8_0` activation shape.
    pub act_scales: Vec<i64>,
    /// Per-32-lane-block `Σ xq`: `n_in/32` entries. The affine `Q4_K`/`Q5_K` rows subtract
    /// `w_min·Σ xq` per group; the offset-free `Q8_0`/`Q6_K` rows ignore these.
    pub xsums: Vec<i32>,
}

/// Builds the activation plan from an `f64` activation vector, exactly the chart's own
/// quantization: each lane converts to Q32.32 (`x·2^32`, rounded to nearest, refused outside
/// `i64` — the plan error bound still holds, `|x − x̂| ≤ S_b/2 + 2^-33`), and the chart's
/// [`quant_act`](crate::engine::chart::quant_act) picks the per-block power-of-two scales and
/// int8 codes (round to nearest, ties away from zero) while the per-block sums are computed
/// beside them.
///
/// `None` refuses the call: a lane that does not fit Q32.32 (an activation magnitude at
/// ~2^31 or beyond, or a non-finite lane), or a block whose scale overflows `i64` — the
/// caller routes the face elsewhere instead of serving a saturated plan.
///
/// # Complexity
///
/// `O(n)` time, `O(n)` space.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the range check immediately above admits only values inside `i64`"
)]
#[allow(
    clippy::cast_precision_loss,
    reason = "`i64::MIN/MAX as f64` are the nearest powers of two - the bounds only widen"
)]
#[must_use]
pub fn build_act_plan(x: &[f64]) -> Option<ActPlan> {
    let mut xi = Vec::with_capacity(x.len());
    for &v in x {
        let scaled = v * 4_294_967_296.0;
        if !scaled.is_finite() || scaled < i64::MIN as f64 || scaled >= i64::MAX as f64 {
            return None;
        }
        xi.push(scaled.round() as i64);
    }
    let q = quant_act(&xi)?;
    let xsums = block_xsums(q.codes());
    Some(ActPlan {
        codes: q.codes().to_vec(),
        act_scales: q.scales().to_vec(),
        xsums,
    })
}

/// The face-level admission gate: whether the chart's exact-`i128` fast-row bound
/// ([`q8act_fast_bound_ok`](crate::engine::chart::q8act_fast_bound_ok) — the rule every
/// [`row_dot_native`] call re-checks) holds for this plan against one family's geometry. A
/// plan this refuses is refused by [`row_dot_plan`] on EVERY row of that family, so a caller
/// can check once per activation vector and route the whole face elsewhere instead of
/// discovering it per row. `false` for an unsupported type id.
#[must_use]
pub fn act_plan_admitted(ggml_type: u32, n_in: usize, plan: &ActPlan) -> bool {
    let Some((_qk, _bb, top, narrow)) = family_table(ggml_type) else {
        return false;
    };
    let q = QuantAct::from_parts(plan.act_scales.clone(), plan.codes.clone());
    q8act_fast_bound_ok(n_in, top, &q, narrow)
}

/// Serves one weight row from a plan [`build_act_plan`] built — [`row_dot_native`] with the
/// plan's fields, so a caller that quantizes once per activation vector does not re-spread
/// them per row. The same refusals, unchanged.
///
/// # Errors
///
/// The [`ChartNativeError`] refusals [`row_dot_native`] reports: an unsupported type, a short
/// payload against the family geometry, an exact-`i128` bound the admission cannot prove, a
/// non-finite block scale. Nothing is computed on a refusal.
pub fn row_dot_plan(
    ggml_type: u32,
    row: &[u8],
    blocks: usize,
    plan: &ActPlan,
    avx: bool,
) -> Result<i128, ChartNativeError> {
    row_dot_native(
        ggml_type,
        row,
        blocks,
        &plan.codes,
        &plan.act_scales,
        &plan.xsums,
        avx,
    )
}

/// Serves one weight row through the bounded-error fast family — the peregrine
/// `row_dot_q4_avx2` scheme ([`crate::engine::chart::fastrows`]) applied to `Q5_K`, `Q6_K`,
/// `Q8_0` and `Q2_K`: each block's codes dot exactly in widening `i32` against [`ActPlan`]'s
/// codes, and the block scales apply and accumulate in `f32`, within the bound stated in the
/// `fastrows` module header (the activation half-quantum times the dequantised absolute weight
/// sum, plus the `f32` accumulation slack with the constants peregrine's
/// `gguf_fetch_slab_raw_packs_a_native_face_that_serves_within_bound` keeps). The same
/// [`ActPlan`] the exact family takes — no second activation format. `Q4_K` is not covered: it
/// stays on the exact path.
///
/// The refusals keep the exact facade's shape: [`ChartNativeError::UnsupportedType`] for a type
/// the family does not cover, [`ChartNativeError::ShortPayload`] for a slice shorter than the
/// family geometry (or a `blocks` product that overflows `usize`, refused as
/// [`ChartNativeError::RangeUnproven`] exactly as [`row_dot_native`] refuses it), and
/// [`ChartNativeError::NonFiniteScale`] for an `Inf`/`NaN` block scale. Nothing is computed on a
/// refusal. `avx = false` — or a host without AVX2 — runs the portable twin: same bits, same
/// bound.
///
/// # Errors
///
/// The [`ChartNativeError`] refusals above; the caller routes the face elsewhere on any of them.
pub fn row_dot_fast(
    ggml_type: u32,
    row: &[u8],
    blocks: usize,
    plan: &ActPlan,
    avx: bool,
) -> Result<f32, ChartNativeError> {
    let Some((qk, bb)) = fast_family_table(ggml_type) else {
        return Err(ChartNativeError::UnsupportedType { ggml_type });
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
    if plan.codes.len() != n_in {
        return Err(ChartNativeError::ShortPayload {
            need: n_in,
            have: plan.codes.len(),
        });
    }
    let groups = n_in / ACT_QK;
    if plan.act_scales.len() != groups {
        return Err(ChartNativeError::ShortPayload {
            need: groups,
            have: plan.act_scales.len(),
        });
    }
    // The affine `Q5_K` reads one `Σ xq` per 32-lane group; the other families ignore the sums,
    // so the caller may pass anything for them.
    if ggml_type == GGML_TYPE_Q5_K && plan.xsums.len() < groups {
        return Err(ChartNativeError::ShortPayload {
            need: groups,
            have: plan.xsums.len(),
        });
    }
    crate::engine::chart::fastrows::row_dot_fast_cores(
        ggml_type,
        row,
        blocks,
        &plan.codes,
        &plan.act_scales,
        &plan.xsums,
        avx,
    )
    .ok_or(ChartNativeError::NonFiniteScale)
}

/// The fast family's table: `(weights per block, bytes per block)` — the geometry every
/// [`row_dot_fast`] call checks its payloads against. The family covers `Q8_0`, `Q2_K`, `Q5_K`
/// and `Q6_K`; `Q4_K` stays on the exact path, so this table is deliberately not
/// [`family_table`].
fn fast_family_table(ggml_type: u32) -> Option<(usize, usize)> {
    use crate::format::quant::Q2_K_BLOCK_BYTES;
    match ggml_type {
        crate::format::quant::GGML_TYPE_Q8_0 => Some((ACT_QK, Q8_0_BLOCK_BYTES)),
        crate::format::quant::GGML_TYPE_Q2_K => Some((QK_K, Q2_K_BLOCK_BYTES)),
        GGML_TYPE_Q5_K => Some((QK_K, Q5_K_BLOCK_BYTES)),
        crate::format::quant::GGML_TYPE_Q6_K => Some((QK_K, Q6_K_BLOCK_BYTES)),
        _ => None,
    }
}

/// The chart's own finisher for an exact [`row_dot_native`] dot: `round_shift_32` from the
/// `i128` sum in units of `2^-64·scale` to Q32.32 — in range under the admission the facade
/// proved, which bounds the sum below `2^95` — then one f32 scale by `2^-32`. An out-of-range
/// sum is a contract violation the caller sees as NaN, never a wrapped number.
#[inline]
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "the chart's own finisher widens the Q32.32 `i64` to f32 the same way"
)]
pub fn native_dot_to_f32(acc: i128) -> f32 {
    match i64::try_from(acc.wrapping_add(1i128 << 31) >> 32) {
        Ok(q32) => q32 as f32 / 4_294_967_296.0,
        Err(_) => f32::NAN,
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::float_cmp,
        reason = "test-only fixture arithmetic on bounded small values - the Q32.32 lanes are                   small integers, exact in f64, and the finisher's outputs are dyadic, so the                   float equalities ARE the assertion; not extracted"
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
            crate::format::quant::GGML_TYPE_Q2_K => crate::format::quant::Q2_K_BLOCK_BYTES,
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
                crate::format::quant::GGML_TYPE_Q2_K => {
                    raw[o + 80..o + 82].copy_from_slice(&d.to_le_bytes());
                    raw[o + 82..o + 84].copy_from_slice(&dmin.to_le_bytes());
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

    /// The facade's `Q5_K` id is the format table's: one constant for the CPU face and the DP4A
    /// chain's as-stored carrier (Orca item 728), with the 176-byte super-block geometry.
    #[test]
    fn q5_k_faces_agree_with_the_id_table() {
        assert_eq!(GGML_TYPE_Q5_K, crate::format::quant::GGML_TYPE_Q5_K);
        assert_eq!(
            crate::format::quant::block_geom(GGML_TYPE_Q5_K),
            Some((QK_K, Q5_K_BLOCK_BYTES))
        );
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

    // ── the plan-builder facade ──────────────────────────────────────────────────────────────

    /// `build_act_plan` IS the chart's quantization: on the chart fixtures' own Q32.32
    /// activations (exact in `f64`), its codes and scales match `quant_act` lane for lane and
    /// its sums match the per-32 group sums.
    #[test]
    fn act_plan_is_the_chart_quantization() {
        for seed in [1u64, 7, 12345] {
            let x = random_x(3 * ACT_QK, seed);
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 / 4_294_967_296.0).collect();
            let plan = build_act_plan(&xf).expect("chart fixtures quantize");
            let q = quant_act(&x).expect("the same input quantizes");
            assert_eq!(plan.codes, q.codes());
            assert_eq!(plan.act_scales, q.scales());
            assert_eq!(plan.xsums, block_sums(q.codes()));
        }
    }

    /// Zero blocks quantize to the zero plan; a non-finite or out-of-Q32.32 lane refuses;
    /// a tiny lane rounds into range.
    #[test]
    fn act_plan_zero_and_refusals() {
        let plan = build_act_plan(&[0.0; 2 * ACT_QK]).expect("zero quantizes");
        assert!(plan.act_scales.iter().all(|&s| s == 0));
        assert!(plan.codes.iter().all(|&c| c == 0));
        assert!(plan.xsums.iter().all(|&s| s == 0));
        assert_eq!(build_act_plan(&[f64::NAN]), None);
        assert_eq!(build_act_plan(&[f64::INFINITY]), None);
        assert_eq!(build_act_plan(&[1e30]), None);
        assert!(build_act_plan(&[1e-30]).is_some());
    }

    /// `row_dot_plan` is `row_dot_native` with the plan's fields, on every family — the
    /// per-family test against the dequantized reference already pins the number itself.
    #[test]
    fn plan_row_dot_equals_row_dot_native() {
        for (ty, bb, blocks) in [
            (
                crate::format::quant::GGML_TYPE_Q8_0,
                Q8_0_BLOCK_BYTES,
                2usize,
            ),
            (crate::format::quant::GGML_TYPE_Q4_K, Q4_K_BLOCK_BYTES, 2),
            (GGML_TYPE_Q5_K, Q5_K_BLOCK_BYTES, 2),
            (crate::format::quant::GGML_TYPE_Q6_K, Q6_K_BLOCK_BYTES, 2),
        ] {
            let lanes = blocks
                * if ty == crate::format::quant::GGML_TYPE_Q8_0 {
                    ACT_QK
                } else {
                    QK_K
                };
            let x = random_x(lanes, 99);
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 / 4_294_967_296.0).collect();
            let plan = build_act_plan(&xf).expect("chart fixtures quantize");
            let row = payload(ty, 1, blocks, 0x3400, 0x2A00, 4242);
            assert_eq!(row.len(), bb * blocks, "fixture geometry");
            assert_eq!(
                row_dot_plan(ty, &row, blocks, &plan, false),
                row_dot_native(
                    ty,
                    &row,
                    blocks,
                    &plan.codes,
                    &plan.act_scales,
                    &plan.xsums,
                    false
                ),
                "family {ty}: row_dot_plan must be row_dot_native with the plan's fields"
            );
        }
    }

    /// The admission gate tracks `q8act_fast_bound_ok` per family: the fixtures' plan is
    /// admitted on all four families, an extreme-scale plan is refused by the gate AND by
    /// `row_dot_native` itself, an unsupported type refuses outright.
    #[test]
    fn act_plan_admission_tracks_the_bound() {
        let x = random_x(QK_K, 5);
        let xf: Vec<f64> = x.iter().map(|&v| v as f64 / 4_294_967_296.0).collect();
        let plan = build_act_plan(&xf).expect("chart fixtures quantize");
        for ty in [8u32, 12, 13, 14] {
            assert!(
                act_plan_admitted(ty, QK_K, &plan),
                "family {ty}: fixtures admit"
            );
        }
        let extreme = ActPlan {
            codes: vec![127i8; QK_K],
            act_scales: vec![i64::MAX / 2; QK_K / ACT_QK],
            xsums: vec![127 * ACT_QK as i32; QK_K / ACT_QK],
        };
        assert!(!act_plan_admitted(
            crate::format::quant::GGML_TYPE_Q8_0,
            QK_K,
            &extreme
        ));
        assert!(!act_plan_admitted(99, QK_K, &plan));
        let row = payload(
            crate::format::quant::GGML_TYPE_Q8_0,
            1,
            8,
            0x3400,
            0x2A00,
            77,
        );
        assert_eq!(
            row_dot_plan(
                crate::format::quant::GGML_TYPE_Q8_0,
                &row,
                8,
                &extreme,
                false
            ),
            Err(ChartNativeError::RangeUnproven)
        );
    }

    /// `native_dot_to_f32` is `round_shift_32` then `2^-32`: exact on small sums, the
    /// round-half boundary included, NaN on a sum outside `i64` (a contract violation).
    #[test]
    fn dot_finisher_rounds_then_scales() {
        assert_eq!(native_dot_to_f32(0), 0.0);
        // the sum is Q64.64: 5.0 arrives as `5·2^64`
        assert_eq!(native_dot_to_f32(5i128 << 64), 5.0);
        assert_eq!(native_dot_to_f32(-(5i128 << 64)), -5.0);
        // one `q32` grain is 2^-32, exact in f32 at this magnitude; the grain rounds at .5 up
        assert_eq!(native_dot_to_f32(1i128 << 63), 0.5);
        assert_eq!(native_dot_to_f32(-(3i128 << 63)), -1.5);
        assert_eq!(
            native_dot_to_f32((((1i128 << 22) + 1) << 32) - (1i128 << 31) - 1),
            2f32.powi(-10)
        );
        assert_eq!(
            native_dot_to_f32(((1i128 << 22) + 1) << 32),
            2f32.powi(-10) + 2f32.powi(-32)
        );
        assert!(native_dot_to_f32(i128::MAX).is_nan());
    }

    // ── the fast-row facade ──────────────────────────────────────────────────────────────────

    /// `row_dot_fast` equals its kernels per family on random rows (with and without the AVX2
    /// flag), refuses the exact family's `Q4_K` and unknown ids, and reports the geometry
    /// refusals of the exact facade.
    #[test]
    fn fast_facade_matches_the_kernels_and_refuses_uncovered_types() {
        use crate::format::quant::Q2_K_BLOCK_BYTES;
        // The uncovered faces: `Q4_K` stays on the exact path; unknown ids refuse too.
        let codes = vec![1i8; ACT_QK];
        let plan = ActPlan {
            codes: codes.clone(),
            act_scales: vec![1i64 << 32; 1],
            xsums: vec![32, 32],
        };
        assert_eq!(
            row_dot_fast(
                crate::format::quant::GGML_TYPE_Q4_K,
                &[0u8; Q4_K_BLOCK_BYTES],
                1,
                &plan,
                false
            ),
            Err(ChartNativeError::UnsupportedType {
                ggml_type: crate::format::quant::GGML_TYPE_Q4_K
            })
        );
        assert_eq!(
            row_dot_fast(99, &[0u8; Q8_0_BLOCK_BYTES], 1, &plan, false),
            Err(ChartNativeError::UnsupportedType { ggml_type: 99 })
        );
        // Short payload: one `Q8_0` block wants 34 bytes.
        assert_eq!(
            row_dot_fast(
                crate::format::quant::GGML_TYPE_Q8_0,
                &[0u8; 33],
                1,
                &plan,
                false
            ),
            Err(ChartNativeError::ShortPayload { need: 34, have: 33 })
        );
        // Codes one lane short of the geometry.
        let row8 = [0u8; Q8_0_BLOCK_BYTES];
        let bad = ActPlan {
            codes: codes[..31].to_vec(),
            act_scales: vec![1i64 << 32; 1],
            xsums: vec![0],
        };
        assert_eq!(
            row_dot_fast(crate::format::quant::GGML_TYPE_Q8_0, &row8, 1, &bad, false),
            Err(ChartNativeError::ShortPayload { need: 32, have: 31 })
        );
        // Per family: the facade equals its kernel on random rows, both twin flags.
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        for (ty, qk, bb) in [
            (
                crate::format::quant::GGML_TYPE_Q8_0,
                ACT_QK,
                Q8_0_BLOCK_BYTES,
            ),
            (crate::format::quant::GGML_TYPE_Q2_K, QK_K, Q2_K_BLOCK_BYTES),
            (GGML_TYPE_Q5_K, QK_K, Q5_K_BLOCK_BYTES),
            (crate::format::quant::GGML_TYPE_Q6_K, QK_K, Q6_K_BLOCK_BYTES),
        ] {
            for blocks in [1usize, 2] {
                let n_in = qk * blocks;
                let raw = payload(ty, 2, blocks, 0x3800, 0x3400, seed);
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let x = random_x(n_in, seed);
                let xf: Vec<f64> = x.iter().map(|&v| v as f64 / 4_294_967_296.0).collect();
                let plan = build_act_plan(&xf).expect("fixtures quantize");
                for r in 0..2 {
                    let row = &raw[r * blocks * bb..(r + 1) * blocks * bb];
                    for avx in [false, true] {
                        let got = row_dot_fast(ty, row, blocks, &plan, avx)
                            .expect("well-formed admitted call");
                        let want = crate::engine::chart::fastrows::row_dot_fast_cores(
                            ty,
                            row,
                            blocks,
                            &plan.codes,
                            &plan.act_scales,
                            &plan.xsums,
                            avx,
                        )
                        .expect("finite scales");
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "fast facade diverged from the kernels (type {ty}, blocks {blocks}, \
                             avx {avx})"
                        );
                    }
                }
            }
        }
    }
}
