//! Extraction root for the ParaTTT numeric core: one token of the gated delta-rule update.
//!
//! The real `nous/src/numeric/parattt.rs` is included by `#[path]`, with the three fixed-point
//! numeric modules it names. `word_delta_step` is the only root; it calls the real `delta_step`
//! and does not restate the arithmetic.

#[path = "../../nous/src/numeric/fixed_exp.rs"]
pub mod fixed_exp;
#[path = "../../nous/src/numeric/fixed_ln.rs"]
pub mod fixed_ln;
#[path = "../../nous/src/numeric/fixed_rsqrt.rs"]
pub mod fixed_rsqrt;

/// The `crate::numeric` parent the included source names.
pub mod numeric {
    pub use crate::{fixed_exp, fixed_ln, fixed_rsqrt};
}

#[path = "../../nous/src/numeric/parattt.rs"]
pub mod parattt;

/// One token of the gated delta rule on a `dk x dv` state, unshifted.
pub fn word_delta_step(
    s: &mut [i64],
    q: &[i64],
    k: &[i64],
    v: &[i64],
    decay: i64,
    beta: i64,
    dk: usize,
    dv: usize,
) -> Result<Vec<i64>, parattt::ParaError> {
    parattt::delta_step(s, q, k, v, decay, beta, false, dk, dv)
}
