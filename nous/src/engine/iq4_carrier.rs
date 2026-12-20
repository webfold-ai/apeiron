//! The IQ4 lattice carriers' public row entry, for the device harnesses that must feed a kernel the
//! SAME chart the CPU carrier folds.
//!
//! The serving CPU path for an `IQ4_XS`/`IQ4_NL` tensor is the int8-activation chart
//! (`KernelMode::Q8Act`): `chart::quant_act` turns a Q32.32 activation into one power-of-two
//! scale per 32 lanes and int8 codes, and `chart::matvec_q8act` folds every stored block through
//! the `IQ4_NL` lattice against it, exactly, in Q32.32 — no `f32` weight is ever formed. Both are
//! `pub(crate)`; this module is the one public door: [`Q8Activation`] holds a chart the caller can
//! read (codes and scales), and [`iq4_rows`] is `matvec_q8act` over the two lattice carriers. The
//! Vulkan identity harnesses (`examples/iq4_dp4a_gemv.rs`, `tests/iq4_xs_chain_pin.rs`,
//! `examples/iq2_iq1_gemv.rs`, `tests/iq2_iq1_chain_pin.rs`, `examples/iq3_iq1m_gemv.rs`,
//! `tests/iq3_iq1m_chain_pin.rs`) build the activation chart here, hand the same codes and scales
//! to the device, and compare. [`lattice_rows`] is the nine-carrier form.

use super::chart::{matvec_q8act, quant_act, QuantAct};
use super::ops::matvec::MatvecError;
use crate::format::quant::{GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS};

/// The int8-activation chart of one Q32.32 activation vector: one scale `S_b` (Q32.32, a power of
/// two, `0` for a zero block) per 32-wide block and one int8 code per element, exactly as the
/// engine's `Q8Act` kernels read it.
pub struct Q8Activation {
    act: QuantAct,
}

impl Q8Activation {
    /// Quantize `x` (Q32.32): `None` exactly when a `S_b·xq_j` would leave `i64` — the same
    /// refusal the chart kernel makes, in which case the engine falls back to the reference path.
    #[must_use]
    pub fn quantize(x: &[i64]) -> Option<Self> {
        quant_act(x).map(|act| Self { act })
    }

    /// The int8 codes, `codes[j]` for element `j`.
    #[must_use]
    pub fn codes(&self) -> &[i8] {
        self.act.codes()
    }

    /// The per-block scales, `scales[b]` (Q32.32) for block `b = j / 32`.
    #[must_use]
    pub fn scales(&self) -> &[i64] {
        self.act.scales()
    }

    /// The activation length (`codes.len()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.act.len()
    }

    /// Whether the activation is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.act.len() == 0
    }
}

/// The IQ4 lattice carriers' rows: `out[r] = Σ_j w[r, j]·x̂[j]` over the stored blocks of `raw`
/// (`n_out` rows of `n_in` weights, `GGML_TYPE_IQ4_XS` or `GGML_TYPE_IQ4_NL`), against `act`'s
/// chart, exactly, in Q32.32 — `chart::matvec_q8act` over the two lattice carriers, which every
/// other type refuses by name.
///
/// # Errors
///
/// [`MatvecError::UnsupportedQuant`] for any other `ggml_type`; the chart kernel's own refusals
/// (`ShortPayload`, `ShapeMismatch`, `Dequant`) otherwise.
pub fn iq4_rows(
    ggml_type: u32,
    raw: &[u8],
    n_out: usize,
    n_in: usize,
    act: &Q8Activation,
) -> Result<Vec<i64>, MatvecError> {
    if ggml_type != GGML_TYPE_IQ4_XS && ggml_type != GGML_TYPE_IQ4_NL {
        return Err(MatvecError::UnsupportedQuant { ggml_type });
    }
    matvec_q8act(ggml_type, raw, n_out, n_in, &act.act)
}

/// The nine lattice carriers' rows — `IQ4_XS`, `IQ4_NL` and the seven IQ carriers (`IQ2_XXS`,
/// `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_M`) — under [`iq4_rows`]'s contract:
/// `out[r] = Σ_j w[r, j]·x̂[j]` over
/// the stored blocks, exactly, in Q32.32 (`chart::matvec_q8act`, the `KernelMode::Q8Act` row);
/// every other type refuses by name.
///
/// # Errors
///
/// [`MatvecError::UnsupportedQuant`] for any non-lattice `ggml_type`; the chart kernel's own
/// refusals (`ShortPayload`, `ShapeMismatch`, `Dequant`) otherwise.
pub fn lattice_rows(
    ggml_type: u32,
    raw: &[u8],
    n_out: usize,
    n_in: usize,
    act: &Q8Activation,
) -> Result<Vec<i64>, MatvecError> {
    if ggml_type != GGML_TYPE_IQ4_XS
        && ggml_type != GGML_TYPE_IQ4_NL
        && !crate::engine::ops::fused::iq_lattice_type(ggml_type)
    {
        return Err(MatvecError::UnsupportedQuant { ggml_type });
    }
    matvec_q8act(ggml_type, raw, n_out, n_in, &act.act)
}
