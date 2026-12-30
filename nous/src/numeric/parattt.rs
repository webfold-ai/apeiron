//! ParaTTT: the parallel test-time-training token mixer, in Q32.32 fixed point.
//!
//! The memory of one head is a two-layer MLP whose weights are the recurrent state,
//!
//! ```text
//!   f_W(k) = W2 phi(k),   phi(k) = proj(silu(W1 k + b1 + gain dW1 k)),   proj(x) = x / max(1, |x|),
//! ```
//!
//! with slow weights `W1`, `b1`, `W2` and fast weights `dW1`, `dW2` that start at zero and are
//! updated once per token on the loss `1/2 |f_W(k) - v|^2` (ParaTTT, arXiv 2610.38255, Section 3).
//! `lr_hidden = lr_readout = ONE` in the reference is the plain gradient step; the gates
//! `decay[t]` decay every fast weight before its write.
//!
//! # What is implemented here
//!
//! - [`recurrent_step`] / [`fused_recurrent_step`]: one token of the exact recurrence (decode).
//! - [`naive_recurrent`]: the exact recurrence over a sequence, the test reference.
//! - [`picard`]: the parallel-in-time iteration. Each round evaluates the hidden layer from the
//!   current estimate of its pre-activation gradients, runs the readout exactly, and
//!   back-propagates the feature gradient into a new estimate, mixed in with damping. The exact
//!   recurrence is its fixed point.
//!
//! # Numeric contract
//!
//! Every value is `i64` Q32.32 (`ONE = 1.0`), every product is `round(a*b / 2^32)` (ties upward)
//! and every accumulation is `i128` before its one rounding, so the result is a function of the
//! inputs alone. A refusal ([`ParaError::Overflow`]) never leaves a half-written state: the
//! caller's state is written only after the whole step succeeded.

#![allow(
    clippy::doc_markdown,
    clippy::elidable_lifetime_names,
    clippy::explicit_iter_loop,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::uninlined_format_args,
    clippy::unnecessary_unwrap,
    reason = "S, q, k, v, d, o, p, r and e are the recurrence's standard symbols; the scans take \
              geometry, state and per-token gates explicitly, and the index loops mirror the \
              reference's row/column arithmetic with every length validated before use"
)]

use crate::numeric::fixed_exp::fixed_exp;
use crate::numeric::fixed_ln::{div_rne, fixed_sigmoid};
use crate::numeric::fixed_rsqrt::{fixed_rsqrt, isqrt};

/// The Q32.32 scale: `ONE` denotes `1.0`.
pub const ONE: i64 = 1 << 32;

/// Fixed intermediate precision of the chunked scans, in fractional bits: eight guard bits above
/// the Q32.32 carrier.
pub const CHUNK_PREC: u32 = 40;

/// Largest admissible chunk length of the chunked scans.
pub const CHUNK_MAX: usize = 64;

/// Upper bound on `|S|` for a state word, as in the engine's affine head.
pub const STATE_BOUND: i64 = 1 << 48;

/// The smallest readout learning rate, `1e-4` in Q32.32.
pub const LR_READOUT_MIN: i64 = 429_497;

/// The refusal of a ParaTTT argument or an intermediate word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParaError {
    /// A geometry, length or chunk-size argument is outside its documented domain.
    BadConfig,
    /// An intermediate product or sum left the `i64` carrier, or a state word left
    /// [`STATE_BOUND`].
    Overflow,
}

/// The readout parameterization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Readout {
    /// `dW2 phi + W2 (phi - phi0)`; `W2` is required.
    Centered,
    /// `(dW2 + W2) phi`; `W2` is required.
    Uncentered,
    /// `dW2 phi`; `W2` must be absent.
    Zero,
}

/// The geometry of one head: key width `dk`, hidden width `d`, value width `dv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParaGeom {
    /// Key width `K`.
    pub dk: usize,
    /// Hidden width `D`.
    pub d: usize,
    /// Value width `V`.
    pub dv: usize,
}

impl ParaGeom {
    /// Words of the recurrent state `(S, M_k, M_q)`: `D*V + 2*K*D`.
    #[must_use]
    pub fn state_words(&self) -> usize {
        self.d * self.dv + 2 * self.dk * self.d
    }

    /// Bytes of the recurrent state at eight bytes per word.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        self.state_words() * 8
    }
}

/// The slow weights of one head.
#[derive(Debug, Clone, Copy)]
pub struct ParaWeights<'a> {
    /// `W1`, `d x dk` row-major (`W1[j*dk + i]`).
    pub w1: &'a [i64],
    /// `b1`, `d`.
    pub b1: Option<&'a [i64]>,
    /// `W2`, `d x dv` row-major (`W2[j*dv + jv]`), required unless `readout` is [`Readout::Zero`].
    pub w2: Option<&'a [i64]>,
    /// Gain on the fast hidden pre-activation.
    pub gain: Option<i64>,
    /// The readout parameterization.
    pub readout: Readout,
}

/// The fast state `(S, M_k, M_q)` of one head, stored transposed as in the reference:
/// `S` is `d x dv` (feature x value), `M_k` and `M_q` are `dk x d` (key x hidden).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParaState {
    /// Fast readout, `d x dv`.
    pub s: Vec<i64>,
    /// Fast hidden weights read by keys, `dk x d`.
    pub m_k: Vec<i64>,
    /// Fast hidden weights read by queries, `dk x d`.
    pub m_q: Vec<i64>,
}

impl ParaState {
    /// Zero fast weights.
    #[must_use]
    pub fn zeros(g: ParaGeom) -> Self {
        Self {
            s: vec![0; g.d * g.dv],
            m_k: vec![0; g.dk * g.d],
            m_q: vec![0; g.dk * g.d],
        }
    }
}

// ── the fixed-point primitives ────────────────────────────────────────────────────────────────

/// Round-to-nearest `v / 2^32`, ties upward.
#[inline]
fn round_shift_32(v: i128) -> i128 {
    (v + (1_i128 << 31)) >> 32
}

/// `round(a*b / 2^32)`, refusing when the rounded value leaves `i64`.
#[inline]
fn mul_q32(a: i64, b: i64) -> Result<i64, ParaError> {
    i64::try_from(round_shift_32(i128::from(a) * i128::from(b))).map_err(|_| ParaError::Overflow)
}

/// `round(a·b / 2^(64−CHUNK_PREC))`: two Q32.32 words multiplied at the chunk precision.
#[inline]
fn mul_q32_prec(a: i64, b: i64) -> Result<i64, ParaError> {
    chunk_narrow(i128::from(a) * i128::from(b), 64 - CHUNK_PREC)
}

/// `round((a / 2^32) * b)` at the chunk precision: a precision-`CHUNK_PREC` word times a Q32 word.
#[inline]
fn mul_prec_q32(a: i64, b: i64) -> Result<i64, ParaError> {
    chunk_narrow(i128::from(a) * i128::from(b), 32)
}

/// `round(a / 2^CHUNK_PREC * b)` for two precision-`CHUNK_PREC` words.
#[inline]
fn mul_prec(a: i64, b: i64) -> Result<i64, ParaError> {
    chunk_narrow(i128::from(a) * i128::from(b), CHUNK_PREC)
}

/// Round-to-nearest `v / 2^shift`, ties upward.
#[inline]
fn chunk_round(v: i128, shift: u32) -> i128 {
    (v + (1_i128 << (shift - 1))) >> shift
}

/// [`chunk_round`] narrowed to `i64`.
#[inline]
fn chunk_narrow(v: i128, shift: u32) -> Result<i64, ParaError> {
    i64::try_from(chunk_round(v, shift)).map_err(|_| ParaError::Overflow)
}

/// `round(⟨a, b⟩ / 2^32)`: the Q32.32 inner product, `i128` accumulation, one rounding.
fn dot_q32(a: &[i64], b: &[i64]) -> Result<i64, ParaError> {
    let mut acc: i128 = 0;
    for (&x, &y) in a.iter().zip(b) {
        acc = acc
            .checked_add(i128::from(x) * i128::from(y))
            .ok_or(ParaError::Overflow)?;
    }
    i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)
}

/// `round(⟨a, b⟩ / 2^(64 - CHUNK_PREC))`: the Q32 inner product at the chunk precision.
fn dot_q32_prec(a: &[i64], b: &[i64]) -> Result<i64, ParaError> {
    let mut acc: i128 = 0;
    for (&x, &y) in a.iter().zip(b) {
        acc = acc
            .checked_add(i128::from(x) * i128::from(y))
            .ok_or(ParaError::Overflow)?;
    }
    chunk_narrow(acc, 64 - CHUNK_PREC)
}

/// `round(a*2^32 / b)` for `b != 0`, ties away from zero.
fn div_q32(a: i64, b: i64) -> Result<i64, ParaError> {
    if b == 0 {
        return Err(ParaError::Overflow);
    }
    let num = i128::from(a) << 32;
    let den = i128::from(b);
    let q = div_rne(num, den).ok_or(ParaError::Overflow)?;
    i64::try_from(q).map_err(|_| ParaError::Overflow)
}

/// `sqrt(x)` in Q32.32 for `x >= 0`: `isqrt(x * 2^32)`.
fn sqrt_q32(x: i64) -> Result<i64, ParaError> {
    if x < 0 {
        return Err(ParaError::Overflow);
    }
    i64::try_from(isqrt(i128::from(x) << 32)).map_err(|_| ParaError::Overflow)
}

/// The exponential of a Q32.32 word.
fn exp_q32(x: i64) -> Result<i64, ParaError> {
    fixed_exp(x).map_err(|_| ParaError::Overflow)
}

/// `sigmoid(x)` in Q32.32.
fn sigmoid_q32(x: i64) -> Result<i64, ParaError> {
    fixed_sigmoid(x).map_err(|_| ParaError::Overflow)
}

/// `silu(x) = x * sigmoid(x)`.
fn silu_q32(x: i64) -> Result<i64, ParaError> {
    let s = sigmoid_q32(x)?;
    mul_q32(x, s)
}

/// The unit-ball projection `x / max(1, |x|)` of a Q32.32 vector, in place.
fn unit_ball_proj(x: &mut [i64]) -> Result<(), ParaError> {
    let mut acc: i128 = 0;
    for &xi in x.iter() {
        acc = acc
            .checked_add(i128::from(xi) * i128::from(xi))
            .ok_or(ParaError::Overflow)?;
    }
    // The reference adds 1e-24 to the sum; in Q32.32 that is below one LSB, so the floor is 1.
    let sum = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
    let sum = sum.max(1);
    let r = sqrt_q32(sum)?;
    if r > ONE {
        let scale = div_q32(ONE, r)?;
        for xi in x.iter_mut() {
            *xi = mul_q32(*xi, scale)?;
        }
    }
    Ok(())
}

/// The Jacobian-transposed feature gradient, as the reference `hidden_grad`.
///
/// `g = e / max(lr_readout, 1e-4)`, then the transposed Jacobian of the unit-ball projection
/// (identity inside the ball, `(I - h hᵀ/|h|²)/|h|` outside) and of `silu`.
fn hidden_grad(e: &[i64], z: &[i64], lr_readout: i64) -> Result<Vec<i64>, ParaError> {
    let lr = lr_readout.max(LR_READOUT_MIN);
    let mut g = Vec::with_capacity(e.len());
    for &ei in e {
        g.push(div_q32(ei, lr)?);
    }
    let h: Vec<i64> = z.iter().map(|&zi| silu_q32(zi)).collect::<Result<_, _>>()?;
    let mut acc: i128 = 0;
    for &hi in &h {
        acc = acc
            .checked_add(i128::from(hi) * i128::from(hi))
            .ok_or(ParaError::Overflow)?;
    }
    let sum = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
    if sum >= ONE {
        // r >= 1: h_hat = h / r, and g <- (g - h_hat (h_hat·g)) / r.
        let r = sqrt_q32(sum)?;
        let mut h_hat = Vec::with_capacity(h.len());
        for &hi in &h {
            h_hat.push(div_q32(hi, r)?);
        }
        let hg = dot_q32(&h_hat, &g)?;
        for (gi, &hhi) in g.iter_mut().zip(&h_hat) {
            let proj = mul_q32(hhi, hg)?;
            let diff = gi.checked_sub(proj).ok_or(ParaError::Overflow)?;
            *gi = div_q32(diff, r)?;
        }
    }
    // silu'(z) = s (1 + z (1 - s)).
    let mut out = Vec::with_capacity(z.len());
    for (&zi, &gi) in z.iter().zip(&g) {
        let s = sigmoid_q32(zi)?;
        let om = ONE.checked_sub(s).ok_or(ParaError::Overflow)?;
        let zz = mul_q32(zi, om)?;
        let f = zz.checked_add(ONE).ok_or(ParaError::Overflow)?;
        let ds = mul_q32(s, f)?;
        out.push(mul_q32(gi, ds)?);
    }
    Ok(out)
}

// ── the exact recurrence ─────────────────────────────────────────────────────────────────────

/// One token of the exact recurrence.
///
/// Decays both fast weights, reads the key under the decayed hidden weights, takes one gradient
/// step on `1/2 |f_W(k) - v|^2` in both layers, and reads the query from the updated weights.
/// `q` and `k` need not be normalized; `k_hat = k / |k|` is the delta rule's key and `|k|` scales
/// the fast hidden contribution.
///
/// `update_hidden = false` freezes the hidden layer (the memory is then a delta rule on the
/// features of the slow MLP).
///
/// # Errors
///
/// [`ParaError::BadConfig`] on a geometry mismatch, [`ParaError::Overflow`] on a word leaving the
/// carrier. `state` is unchanged on refusal.
#[allow(
    clippy::too_many_lines,
    reason = "the reference step, one section per layer"
)]
pub fn recurrent_step(
    g: ParaGeom,
    w: &ParaWeights<'_>,
    state: &mut ParaState,
    q: &[i64],
    k: &[i64],
    v: &[i64],
    log_decay: i64,
    lr_readout: i64,
    lr_hidden: i64,
    update_hidden: bool,
) -> Result<Vec<i64>, ParaError> {
    if q.len() != g.dk
        || k.len() != g.dk
        || v.len() != g.dv
        || state.s.len() != g.d * g.dv
        || state.m_k.len() != g.dk * g.d
        || state.m_q.len() != g.dk * g.d
        || w.w1.len() != g.d * g.dk
        || w.b1.is_some_and(|b| b.len() != g.d)
        || match w.readout {
            Readout::Zero => w.w2.is_some(),
            Readout::Centered | Readout::Uncentered => w.w2.is_none_or(|w2| w2.len() != g.d * g.dv),
        }
    {
        return Err(ParaError::BadConfig);
    }

    // ── the hidden read of the key under the decayed weights ──
    let mut kk: i128 = 0;
    for &ki in k {
        kk = kk
            .checked_add(i128::from(ki) * i128::from(ki))
            .ok_or(ParaError::Overflow)?;
    }
    let n2 = i64::try_from(round_shift_32(kk)).map_err(|_| ParaError::Overflow)?;
    let n = sqrt_q32(n2.max(1))?;
    let inv_n = div_q32(ONE, n)?;
    let mut k_hat = Vec::with_capacity(g.dk);
    for &ki in k {
        k_hat.push(mul_q32(ki, inv_n)?);
    }
    let kappa = w.gain.unwrap_or(ONE);

    let decay = exp_q32(log_decay)?;

    // z0_k = W1 k + b1 and z0_q = W1 q + b1.
    let mut z0_k = vec![0i64; g.d];
    let mut z0_q = vec![0i64; g.d];
    for j in 0..g.d {
        let row = &w.w1[j * g.dk..(j + 1) * g.dk];
        z0_k[j] = dot_q32(row, k)?;
        z0_q[j] = dot_q32(row, q)?;
        if let Some(b) = w.b1 {
            z0_k[j] = z0_k[j].checked_add(b[j]).ok_or(ParaError::Overflow)?;
            z0_q[j] = z0_q[j].checked_add(b[j]).ok_or(ParaError::Overflow)?;
        }
    }

    // M_k *= decay, r_k = M_kᵀ k_hat.
    for x in state.m_k.iter_mut() {
        *x = mul_q32(*x, decay)?;
    }
    let mut r_k = vec![0i64; g.d];
    for i in 0..g.dk {
        let kh = k_hat[i];
        if kh == 0 {
            continue;
        }
        let row = &state.m_k[i * g.d..(i + 1) * g.d];
        for (j, &mj) in row.iter().enumerate() {
            r_k[j] = r_k[j]
                .checked_add(mul_q32(mj, kh)?)
                .ok_or(ParaError::Overflow)?;
        }
    }
    let mut z_k = vec![0i64; g.d];
    for j in 0..g.d {
        let fast = mul_q32(kappa, mul_q32(n, r_k[j])?)?;
        z_k[j] = z0_k[j].checked_add(fast).ok_or(ParaError::Overflow)?;
    }
    let mut phi_k: Vec<i64> = z_k.iter().map(|&z| silu_q32(z)).collect::<Result<_, _>>()?;
    unit_ball_proj(&mut phi_k)?;

    // ── the readout ──
    for x in state.s.iter_mut() {
        *x = mul_q32(*x, decay)?;
    }
    let slow_k = {
        let mut p: Vec<i64> = z0_k
            .iter()
            .map(|&z| silu_q32(z))
            .collect::<Result<_, _>>()?;
        unit_ball_proj(&mut p)?;
        p
    };
    let mut v_tilde = v.to_vec();
    match w.readout {
        Readout::Centered => {
            let w2 = w.w2.expect("checked above");
            for (jv, vt) in v_tilde.iter_mut().enumerate() {
                let mut acc: i128 = 0;
                for j in 0..g.d {
                    let diff = phi_k[j].checked_sub(slow_k[j]).ok_or(ParaError::Overflow)?;
                    acc += i128::from(w2[j * g.dv + jv]) * i128::from(diff);
                }
                *vt = vt
                    .checked_sub(
                        i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?,
                    )
                    .ok_or(ParaError::Overflow)?;
            }
        }
        Readout::Uncentered => {
            let w2 = w.w2.expect("checked above");
            for (jv, vt) in v_tilde.iter_mut().enumerate() {
                let mut acc: i128 = 0;
                for j in 0..g.d {
                    acc += i128::from(w2[j * g.dv + jv]) * i128::from(phi_k[j]);
                }
                *vt = vt
                    .checked_sub(
                        i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?,
                    )
                    .ok_or(ParaError::Overflow)?;
            }
        }
        Readout::Zero => {}
    }
    let mut u = vec![0i64; g.dv];
    for (jv, uj) in u.iter_mut().enumerate() {
        let mut acc: i128 = 0;
        for j in 0..g.d {
            acc += i128::from(state.s[j * g.dv + jv]) * i128::from(phi_k[j]);
        }
        let read = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
        let diff = v_tilde[jv].checked_sub(read).ok_or(ParaError::Overflow)?;
        *uj = mul_q32(lr_readout, diff)?;
    }
    // e = -(S + W2)ᵀ u (or -Sᵀu for the zero readout).
    let mut e = vec![0i64; g.d];
    for (j, ej) in e.iter_mut().enumerate() {
        let mut acc: i128 = 0;
        for jv in 0..g.dv {
            let mut s = state.s[j * g.dv + jv];
            if w.readout != Readout::Zero {
                s = s
                    .checked_add(w.w2.expect("checked above")[j * g.dv + jv])
                    .ok_or(ParaError::Overflow)?;
            }
            acc += i128::from(s) * i128::from(u[jv]);
        }
        let x = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
        *ej = x.checked_neg().ok_or(ParaError::Overflow)?;
    }

    // ── the hidden gradient step ──
    for x in state.m_q.iter_mut() {
        *x = mul_q32(*x, decay)?;
    }
    if update_hidden {
        let hg = hidden_grad(&e, &z_k, lr_readout)?;
        let mut w_k = Vec::with_capacity(g.d);
        for h in hg {
            let p = mul_q32(lr_hidden.checked_neg().ok_or(ParaError::Overflow)?, h)?;
            w_k.push(mul_q32(n, p)?);
        }
        let beta = lr_hidden.min(ONE);
        let mut w_q = Vec::with_capacity(g.d);
        for (j, &wk) in w_k.iter().enumerate() {
            let mut acc: i128 = 0;
            for i in 0..g.dk {
                acc += i128::from(state.m_q[i * g.d + j]) * i128::from(k_hat[i]);
            }
            let read = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
            let corr = r_k[j].checked_sub(read).ok_or(ParaError::Overflow)?;
            let scaled = mul_q32(beta, corr)?;
            w_q.push(wk.checked_add(scaled).ok_or(ParaError::Overflow)?);
        }
        for i in 0..g.dk {
            let kh = k_hat[i];
            for j in 0..g.d {
                // The write is k_hat ⊗ w, with w already carrying |k| for the key copy.
                let delta = mul_q32(kh, w_k[j])?;
                state.m_k[i * g.d + j] = state.m_k[i * g.d + j]
                    .checked_add(delta)
                    .ok_or(ParaError::Overflow)?;
                let delta_q = mul_q32(kh, w_q[j])?;
                state.m_q[i * g.d + j] = state.m_q[i * g.d + j]
                    .checked_add(delta_q)
                    .ok_or(ParaError::Overflow)?;
            }
        }
    }

    // ── the query read from the updated weights ──
    let mut z_q = vec![0i64; g.d];
    for j in 0..g.d {
        let mut acc: i128 = 0;
        for i in 0..g.dk {
            acc += i128::from(state.m_q[i * g.d + j]) * i128::from(q[i]);
        }
        let read = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
        let fast = mul_q32(kappa, read)?;
        z_q[j] = z0_q[j].checked_add(fast).ok_or(ParaError::Overflow)?;
    }
    let mut phi_q: Vec<i64> = z_q.iter().map(|&z| silu_q32(z)).collect::<Result<_, _>>()?;
    unit_ball_proj(&mut phi_q)?;

    // The readout write and read.
    for (j, &ph) in phi_k.iter().enumerate() {
        for jv in 0..g.dv {
            let delta = mul_q32(ph, u[jv])?;
            state.s[j * g.dv + jv] = state.s[j * g.dv + jv]
                .checked_add(delta)
                .ok_or(ParaError::Overflow)?;
        }
    }
    let mut o = vec![0i64; g.dv];
    for (jv, oj) in o.iter_mut().enumerate() {
        let mut acc: i128 = 0;
        for j in 0..g.d {
            acc += i128::from(state.s[j * g.dv + jv]) * i128::from(phi_q[j]);
        }
        *oj = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
    }
    match w.readout {
        Readout::Centered => {
            let w2 = w.w2.expect("checked above");
            let mut slow_q: Vec<i64> = z0_q
                .iter()
                .map(|&z| silu_q32(z))
                .collect::<Result<_, _>>()?;
            unit_ball_proj(&mut slow_q)?;
            for (jv, oj) in o.iter_mut().enumerate() {
                let mut acc: i128 = 0;
                for j in 0..g.d {
                    let diff = phi_q[j].checked_sub(slow_q[j]).ok_or(ParaError::Overflow)?;
                    acc += i128::from(w2[j * g.dv + jv]) * i128::from(diff);
                }
                *oj = oj
                    .checked_add(
                        i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?,
                    )
                    .ok_or(ParaError::Overflow)?;
            }
        }
        Readout::Uncentered => {
            let w2 = w.w2.expect("checked above");
            for (jv, oj) in o.iter_mut().enumerate() {
                let mut acc: i128 = 0;
                for j in 0..g.d {
                    acc += i128::from(w2[j * g.dv + jv]) * i128::from(phi_q[j]);
                }
                *oj = oj
                    .checked_add(
                        i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?,
                    )
                    .ok_or(ParaError::Overflow)?;
            }
        }
        Readout::Zero => {}
    }
    // The reference scales by D^{-1/2}.
    let scale = fixed_rsqrt(i64::try_from(g.d).map_err(|_| ParaError::BadConfig)? << 32)
        .map_err(|_| ParaError::Overflow)?;
    for oj in o.iter_mut() {
        *oj = mul_q32(*oj, scale)?;
    }
    Ok(o)
}

/// The fused decode step: one token, one call, the exact recurrence.
///
/// # Errors
///
/// As [`recurrent_step`].
pub fn fused_recurrent_step(
    g: ParaGeom,
    w: &ParaWeights<'_>,
    state: &mut ParaState,
    q: &[i64],
    k: &[i64],
    v: &[i64],
    log_decay: i64,
    lr_readout: i64,
    lr_hidden: i64,
) -> Result<Vec<i64>, ParaError> {
    recurrent_step(g, w, state, q, k, v, log_decay, lr_readout, lr_hidden, true)
}

/// The exact recurrence over a sequence, token by token.
///
/// `q` and `k` are `t x dk`, `v` is `t x dv`, and the gates are one word per token.
///
/// # Errors
///
/// As [`recurrent_step`].
pub fn naive_recurrent(
    g: ParaGeom,
    w: &ParaWeights<'_>,
    state: &mut ParaState,
    q: &[i64],
    k: &[i64],
    v: &[i64],
    log_decay: &[i64],
    lr_readout: &[i64],
    lr_hidden: &[i64],
) -> Result<Vec<i64>, ParaError> {
    let t = log_decay.len();
    if q.len() != t * g.dk
        || k.len() != t * g.dk
        || v.len() != t * g.dv
        || lr_readout.len() != t
        || lr_hidden.len() != t
    {
        return Err(ParaError::BadConfig);
    }
    let mut o = Vec::with_capacity(t * g.dv);
    for i in 0..t {
        let oi = recurrent_step(
            g,
            w,
            state,
            &q[i * g.dk..(i + 1) * g.dk],
            &k[i * g.dk..(i + 1) * g.dk],
            &v[i * g.dv..(i + 1) * g.dv],
            log_decay[i],
            lr_readout[i],
            lr_hidden[i],
            true,
        )?;
        o.extend_from_slice(&oi);
    }
    Ok(o)
}

// ── the iteration with sequential scans ──────────────────────────────────────────────────────

/// One state word decayed: `x ← x·decay`, or `None` on overflow.
fn delta_decay_word(x: i64, decay: i64) -> Option<i64> {
    mul_q32(x, decay).ok()
}

/// `Sᵀx` for value column `jv`: the `dk`-long dot in ascending key order, one rounding.
fn delta_read_col(s: &[i64], x: &[i64], dk: usize, dv: usize, jv: usize) -> Option<i64> {
    let mut acc: i128 = 0;
    let mut i = 0usize;
    while i < dk {
        acc += i128::from(s[i * dv + jv]) * i128::from(x[i]);
        i += 1;
    }
    i64::try_from(round_shift_32(acc)).ok()
}

/// One value column of the delta rule's write: `m = Sᵀk`, `d = β(v − m)`.
fn delta_write_value(
    s: &[i64],
    k: &[i64],
    v_j: i64,
    beta: i64,
    dk: usize,
    dv: usize,
    jv: usize,
) -> Option<i64> {
    let m = delta_read_col(s, k, dk, dv, jv)?;
    let diff = v_j.checked_sub(m)?;
    mul_q32(beta, diff).ok()
}

/// One word of the rank-1 write: `S[i,jv] += k_i·d_jv`.
fn delta_write_word(
    s: &mut [i64],
    k_i: i64,
    d_j: i64,
    dv: usize,
    i: usize,
    jv: usize,
) -> Option<()> {
    let delta = mul_q32(k_i, d_j).ok()?;
    let at = i * dv + jv;
    s[at] = s[at].checked_add(delta)?;
    Some(())
}

/// One gated-delta-rule step on a `dk x dv` state, `S ← α S + β k (v − (α S)ᵀ k)ᵀ`, reading
/// shifted (before the write) or unshifted (after it).
///
/// # Errors
///
/// [`ParaError::BadConfig`] on a geometry mismatch, [`ParaError::Overflow`] on a word leaving the
/// carrier.
///
/// # Complexity
///
/// `O(dk·dv)` Q32 multiplies over `O(dv)` scratch words, in ascending key order.
///
/// The body is written for extraction: every fallible operation sits in a leaf helper with no
/// enclosing loop, and the loops below continue on an error flag, so there is no labelled break.
/// The operation order is the reference's: decay, per-column write value, shifted read, rank-1
/// write, unshifted read.
pub(crate) fn delta_step(
    s: &mut [i64],
    q: &[i64],
    k: &[i64],
    v: &[i64],
    decay: i64,
    beta: i64,
    shifted: bool,
    dk: usize,
    dv: usize,
) -> Result<Vec<i64>, ParaError> {
    if s.len() != dk * dv || q.len() != dk || k.len() != dk || v.len() != dv {
        return Err(ParaError::BadConfig);
    }
    // Decay every state word.
    let mut idx = 0usize;
    let mut err = false;
    while idx < s.len() && !err {
        match delta_decay_word(s[idx], decay) {
            Some(x) => s[idx] = x,
            None => err = true,
        }
        idx += 1;
    }
    if err {
        return Err(ParaError::Overflow);
    }
    // The corrected values `d`.
    let mut d = Vec::with_capacity(dv);
    let mut jv = 0usize;
    while jv < dv && !err {
        match delta_write_value(s, k, v[jv], beta, dk, dv, jv) {
            Some(x) => d.push(x),
            None => err = true,
        }
        jv += 1;
    }
    if err {
        return Err(ParaError::Overflow);
    }
    let mut o = vec![0i64; dv];
    // The shifted read sees the state before this token's write.
    if shifted {
        let mut jv = 0usize;
        while jv < dv && !err {
            match delta_read_col(s, q, dk, dv, jv) {
                Some(x) => o[jv] = x,
                None => err = true,
            }
            jv += 1;
        }
    }
    // The rank-1 write.
    let mut i = 0usize;
    while i < dk && !err {
        let mut jv = 0usize;
        while jv < dv && !err {
            match delta_write_word(s, k[i], d[jv], dv, i, jv) {
                Some(()) => {}
                None => err = true,
            }
            jv += 1;
        }
        i += 1;
    }
    if err {
        return Err(ParaError::Overflow);
    }
    // The unshifted read sees the state after it.
    if !shifted {
        let mut jv = 0usize;
        while jv < dv && !err {
            match delta_read_col(s, q, dk, dv, jv) {
                Some(x) => o[jv] = x,
                None => err = true,
            }
            jv += 1;
        }
    }
    if err {
        return Err(ParaError::Overflow);
    }
    Ok(o)
}

/// The gated-delta-rule feature gradient over a sequence, Eq. (18) of the paper:
/// `e_t = -(S̄_{t-1} + W2)ᵀ u_t`, the state read before token `t`'s write.
#[cfg(test)]
fn kgrad(
    phi: &[i64],
    v_tilde: &[i64],
    log_decay: &[i64],
    lr_readout: &[i64],
    w2: Option<&[i64]>,
    d: usize,
    dv: usize,
) -> Result<Vec<i64>, ParaError> {
    let t = log_decay.len();
    if phi.len() != t * d || v_tilde.len() != t * dv || lr_readout.len() != t {
        return Err(ParaError::BadConfig);
    }
    let mut s = vec![0i64; d * dv];
    let mut e = Vec::with_capacity(t * d);
    for i in 0..t {
        let phi_t = &phi[i * d..(i + 1) * d];
        let decay = exp_q32(log_decay[i])?;
        for x in s.iter_mut() {
            *x = mul_q32(*x, decay)?;
        }
        let mut u = Vec::with_capacity(dv);
        for jv in 0..dv {
            let mut acc: i128 = 0;
            for j in 0..d {
                acc += i128::from(s[j * dv + jv]) * i128::from(phi_t[j]);
            }
            let read = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
            let diff = v_tilde[i * dv + jv]
                .checked_sub(read)
                .ok_or(ParaError::Overflow)?;
            u.push(mul_q32(lr_readout[i], diff)?);
        }
        for j in 0..d {
            let mut acc: i128 = 0;
            for jv in 0..dv {
                let mut sw = s[j * dv + jv];
                if let Some(w2) = w2 {
                    sw = sw.checked_add(w2[j * dv + jv]).ok_or(ParaError::Overflow)?;
                }
                acc += i128::from(sw) * i128::from(u[jv]);
            }
            let x = i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?;
            e.push(x.checked_neg().ok_or(ParaError::Overflow)?);
        }
        for j in 0..d {
            for jv in 0..dv {
                let delta = mul_q32(phi_t[j], u[jv])?;
                s[j * dv + jv] = s[j * dv + jv]
                    .checked_add(delta)
                    .ok_or(ParaError::Overflow)?;
            }
        }
    }
    Ok(e)
}

/// The result of [`picard`].
#[derive(Debug, Clone)]
pub struct PicardOut {
    /// The output, `t x dv`.
    pub o: Vec<i64>,
    /// The final state `(S, M_k, M_q)`.
    pub state: ParaState,
    /// The largest absolute change of the estimate at each iteration, in Q32.32 words.
    pub residual: Vec<i64>,
    /// The final estimate `p_t = -eta_t dL/dz_t` of the hidden pre-activation gradient, `t x d`.
    pub p: Option<Vec<i64>>,
}

/// The ParaTTT iteration with chunkwise scans.
///
/// `num_iters = 0` freezes the hidden layer (the memory is a delta rule on the features of the
/// slow MLP). `damping` is the Picard mixing factor, `0.8` in the reference. `chunk` is the scan
/// length (`1..=CHUNK_MAX`); `chunk = 1` is the token-by-token iteration.
///
/// The residual recorded per iteration is the largest absolute change of the estimate
/// `p_t = -eta_t dL/dz_t`, in Q32.32 words.
///
/// # Errors
///
/// As [`recurrent_step`], [`ParaError::BadConfig`] on a sequence-length mismatch or a chunk
/// outside `1..=CHUNK_MAX`.
#[allow(
    clippy::too_many_lines,
    reason = "the reference iteration, one section per pass"
)]
pub fn picard(
    g: ParaGeom,
    w: &ParaWeights<'_>,
    q: &[i64],
    k: &[i64],
    v: &[i64],
    log_decay: &[i64],
    lr_readout: &[i64],
    lr_hidden: &[i64],
    num_iters: usize,
    damping: i64,
    chunk: usize,
) -> Result<PicardOut, ParaError> {
    let t = log_decay.len();
    if chunk == 0 || chunk > CHUNK_MAX {
        return Err(ParaError::BadConfig);
    }
    if q.len() != t * g.dk
        || k.len() != t * g.dk
        || v.len() != t * g.dv
        || lr_readout.len() != t
        || lr_hidden.len() != t
        || w.w1.len() != g.d * g.dk
        || w.b1.is_some_and(|b| b.len() != g.d)
        || match w.readout {
            Readout::Zero => w.w2.is_some(),
            Readout::Centered | Readout::Uncentered => w.w2.is_none_or(|w2| w2.len() != g.d * g.dv),
        }
    {
        return Err(ParaError::BadConfig);
    }
    let kappa = w.gain.unwrap_or(ONE);
    let decay_m: Vec<i64> = log_decay
        .iter()
        .map(|&x| exp_q32(x))
        .collect::<Result<_, _>>()?;
    let beta_clamped: Vec<i64> = lr_hidden.iter().map(|&b| b.clamp(0, ONE)).collect();

    // k_hat and |k| per token.
    let mut k_hat = Vec::with_capacity(t * g.dk);
    let mut knorm = Vec::with_capacity(t);
    for i in 0..t {
        let kt = &k[i * g.dk..(i + 1) * g.dk];
        let mut kk: i128 = 0;
        for &ki in kt {
            kk += i128::from(ki) * i128::from(ki);
        }
        let n2 = i64::try_from(round_shift_32(kk)).map_err(|_| ParaError::Overflow)?;
        let n = sqrt_q32(n2.max(1))?;
        let inv = div_q32(ONE, n)?;
        knorm.push(n);
        for &ki in kt {
            k_hat.push(mul_q32(ki, inv)?);
        }
    }
    // z0_k and z0_q.
    let mut z0_k = vec![0i64; t * g.d];
    let mut z0_q = vec![0i64; t * g.d];
    for i in 0..t {
        for j in 0..g.d {
            let row = &w.w1[j * g.dk..(j + 1) * g.dk];
            let mut zk = dot_q32(row, &k[i * g.dk..(i + 1) * g.dk])?;
            let mut zq = dot_q32(row, &q[i * g.dk..(i + 1) * g.dk])?;
            if let Some(b) = w.b1 {
                zk = zk.checked_add(b[j]).ok_or(ParaError::Overflow)?;
                zq = zq.checked_add(b[j]).ok_or(ParaError::Overflow)?;
            }
            z0_k[i * g.d + j] = zk;
            z0_q[i * g.d + j] = zq;
        }
    }
    let mut phi0_k: Vec<i64> = z0_k
        .iter()
        .map(|&z| silu_q32(z))
        .collect::<Result<_, _>>()?;
    let mut phi0_q: Vec<i64> = z0_q
        .iter()
        .map(|&z| silu_q32(z))
        .collect::<Result<_, _>>()?;
    for i in 0..t {
        unit_ball_proj(&mut phi0_k[i * g.d..(i + 1) * g.d])?;
        unit_ball_proj(&mut phi0_q[i * g.d..(i + 1) * g.d])?;
    }

    // The corrected values of a feature sequence phi_k.
    let corrected = |phi_k: &[i64]| -> Result<Vec<i64>, ParaError> {
        let mut out = v.to_vec();
        match w.readout {
            Readout::Zero => {}
            Readout::Centered | Readout::Uncentered => {
                let w2 = w.w2.expect("checked above");
                for i in 0..t {
                    for jv in 0..g.dv {
                        let mut acc: i128 = 0;
                        for j in 0..g.d {
                            let ph = if w.readout == Readout::Centered {
                                phi_k[i * g.d + j]
                                    .checked_sub(phi0_k[i * g.d + j])
                                    .ok_or(ParaError::Overflow)?
                            } else {
                                phi_k[i * g.d + j]
                            };
                            acc += i128::from(w2[j * g.dv + jv]) * i128::from(ph);
                        }
                        out[i * g.dv + jv] = out[i * g.dv + jv]
                            .checked_sub(
                                i64::try_from(round_shift_32(acc))
                                    .map_err(|_| ParaError::Overflow)?,
                            )
                            .ok_or(ParaError::Overflow)?;
                    }
                }
            }
        }
        Ok(out)
    };

    // One hidden scan over the chunkwise delta rule. `r_prev` anchors the target at the previous
    // iteration's reads; `query` is read shifted (the key) or unshifted (the query).
    let hidden_scan = |state: &mut [i64],
                       p: &[i64],
                       r_prev: Option<&[i64]>,
                       query: &[i64],
                       shifted: bool|
     -> Result<Vec<i64>, ParaError> {
        let mut target = Vec::with_capacity(t * g.d);
        for i in 0..t {
            let n = knorm[i];
            let b = beta_clamped[i].max(1);
            for j in 0..g.d {
                let mut y = mul_q32(p[i * g.d + j], div_q32(n, b)?)?;
                if let Some(r) = r_prev {
                    y = y.checked_add(r[i * g.d + j]).ok_or(ParaError::Overflow)?;
                }
                target.push(y);
            }
        }
        let mut out = Vec::with_capacity(t * g.d);
        let mut c = ONE;
        let mut base = 0usize;
        while base < t {
            let len = chunk.min(t - base);
            let o = delta_chunk(
                state,
                &mut c,
                &query[base * g.dk..(base + len) * g.dk],
                &k_hat[base * g.dk..(base + len) * g.dk],
                &target[base * g.d..(base + len) * g.d],
                &decay_m[base..base + len],
                &beta_clamped[base..base + len],
                g.dk,
                g.d,
                len,
                shifted,
            )?;
            out.extend(o);
            base += len;
        }
        Ok(out)
    };

    let mut p: Option<Vec<i64>> = None;
    let mut r_prev: Option<Vec<i64>> = None;
    let mut residual = Vec::with_capacity(num_iters);
    for _ in 0..num_iters {
        let z_k = if p.is_none() {
            z0_k.clone()
        } else {
            let pp = p.as_ref().expect("checked");
            let r = hidden_scan(
                &mut vec![0; g.dk * g.d],
                pp,
                r_prev.as_deref(),
                &k_hat,
                true,
            )?;
            r_prev = Some(r.clone());
            let mut z = Vec::with_capacity(t * g.d);
            for i in 0..t {
                let n = knorm[i];
                for j in 0..g.d {
                    let fast = mul_q32(kappa, mul_q32(n, r[i * g.d + j])?)?;
                    z.push(
                        z0_k[i * g.d + j]
                            .checked_add(fast)
                            .ok_or(ParaError::Overflow)?,
                    );
                }
            }
            z
        };
        let mut phi_k: Vec<i64> = z_k.iter().map(|&z| silu_q32(z)).collect::<Result<_, _>>()?;
        for i in 0..t {
            unit_ball_proj(&mut phi_k[i * g.d..(i + 1) * g.d])?;
        }
        let v_tilde = corrected(&phi_k)?;
        let mut e = Vec::with_capacity(t * g.d);
        {
            let mut s = vec![0i64; g.d * g.dv];
            let mut c = ONE;
            let mut base = 0usize;
            while base < t {
                let len = chunk.min(t - base);
                let ei = kgrad_chunk(
                    &mut s,
                    &mut c,
                    &phi_k[base * g.d..(base + len) * g.d],
                    &v_tilde[base * g.dv..(base + len) * g.dv],
                    &decay_m[base..base + len],
                    &lr_readout[base..base + len],
                    w.w2,
                    g.d,
                    g.dv,
                    len,
                )?;
                e.extend(ei);
                base += len;
            }
        }
        let mut p_new = Vec::with_capacity(t * g.d);
        for i in 0..t {
            let hg = hidden_grad(
                &e[i * g.d..(i + 1) * g.d],
                &z_k[i * g.d..(i + 1) * g.d],
                lr_readout[i],
            )?;
            let lr = lr_hidden[i].checked_neg().ok_or(ParaError::Overflow)?;
            for h in hg {
                p_new.push(mul_q32(lr, h)?);
            }
        }
        let mut res: i64 = 0;
        let next = match &p {
            None => {
                for &x in &p_new {
                    res = res.max(x.abs());
                }
                p_new
                    .iter()
                    .map(|&x| mul_q32(damping, x))
                    .collect::<Result<Vec<_>, _>>()?
            }
            Some(old) => {
                let mut next = Vec::with_capacity(old.len());
                for (&o, &nw) in old.iter().zip(&p_new) {
                    let diff = nw.checked_sub(o).ok_or(ParaError::Overflow)?;
                    res = res.max(diff.abs());
                    next.push(
                        o.checked_add(mul_q32(damping, diff)?)
                            .ok_or(ParaError::Overflow)?,
                    );
                }
                next
            }
        };
        residual.push(res);
        p = Some(next);
    }

    // The output passes.
    let mut m_k = vec![0i64; g.dk * g.d];
    let mut m_q = vec![0i64; g.dk * g.d];
    let (phi_k, phi_q) = match &p {
        None => (phi0_k.clone(), phi0_q.clone()),
        Some(pp) => {
            let r = hidden_scan(&mut m_k, pp, r_prev.as_deref(), &k_hat, true)?;
            let mut phi_k = Vec::with_capacity(t * g.d);
            for i in 0..t {
                let n = knorm[i];
                for j in 0..g.d {
                    let fast = mul_q32(kappa, mul_q32(n, r[i * g.d + j])?)?;
                    let z = z0_k[i * g.d + j]
                        .checked_add(fast)
                        .ok_or(ParaError::Overflow)?;
                    phi_k.push(silu_q32(z)?);
                }
            }
            for i in 0..t {
                unit_ball_proj(&mut phi_k[i * g.d..(i + 1) * g.d])?;
            }
            let o_q = hidden_scan(&mut m_q, pp, Some(&r), q, false)?;
            let mut phi_q = Vec::with_capacity(t * g.d);
            for i in 0..t {
                for j in 0..g.d {
                    let z = z0_q[i * g.d + j]
                        .checked_add(mul_q32(kappa, o_q[i * g.d + j])?)
                        .ok_or(ParaError::Overflow)?;
                    phi_q.push(silu_q32(z)?);
                }
            }
            for i in 0..t {
                unit_ball_proj(&mut phi_q[i * g.d..(i + 1) * g.d])?;
            }
            (phi_k, phi_q)
        }
    };

    let v_tilde = corrected(&phi_k)?;
    let mut s = vec![0i64; g.d * g.dv];
    let mut o = Vec::with_capacity(t * g.dv);
    {
        let mut c = ONE;
        let mut base = 0usize;
        while base < t {
            let len = chunk.min(t - base);
            let oi = delta_chunk(
                &mut s,
                &mut c,
                &phi_q[base * g.d..(base + len) * g.d],
                &phi_k[base * g.d..(base + len) * g.d],
                &v_tilde[base * g.dv..(base + len) * g.dv],
                &decay_m[base..base + len],
                &lr_readout[base..base + len],
                g.d,
                g.dv,
                len,
                false,
            )?;
            o.extend(oi);
            base += len;
        }
    }
    match w.readout {
        Readout::Zero => {}
        Readout::Centered | Readout::Uncentered => {
            let w2 = w.w2.expect("checked above");
            for i in 0..t {
                for jv in 0..g.dv {
                    let mut acc: i128 = 0;
                    for j in 0..g.d {
                        let ph = if w.readout == Readout::Centered {
                            phi_q[i * g.d + j]
                                .checked_sub(phi0_q[i * g.d + j])
                                .ok_or(ParaError::Overflow)?
                        } else {
                            phi_q[i * g.d + j]
                        };
                        acc += i128::from(w2[j * g.dv + jv]) * i128::from(ph);
                    }
                    o[i * g.dv + jv] = o[i * g.dv + jv]
                        .checked_add(
                            i64::try_from(round_shift_32(acc)).map_err(|_| ParaError::Overflow)?,
                        )
                        .ok_or(ParaError::Overflow)?;
                }
            }
        }
    }
    let scale = fixed_rsqrt(i64::try_from(g.d).map_err(|_| ParaError::BadConfig)? << 32)
        .map_err(|_| ParaError::Overflow)?;
    for x in o.iter_mut() {
        *x = mul_q32(*x, scale)?;
    }
    Ok(PicardOut {
        o,
        state: ParaState { s, m_k, m_q },
        residual,
        p,
    })
}

/// One token of the exact recurrence with a linear memory (`L = 1`): the gated delta rule.
///
/// `s` is `dk x dv`, `beta` the readout step size, `decay` the gate. This is the case the paper
/// identifies with Gated DeltaNet, and the equality test against the engine's chunk scan.
///
/// # Errors
///
/// [`ParaError::BadConfig`] on a geometry mismatch.
pub fn delta_rule_step(
    s: &mut [i64],
    q: &[i64],
    k: &[i64],
    v: &[i64],
    decay: i64,
    beta: i64,
    dk: usize,
    dv: usize,
) -> Result<Vec<i64>, ParaError> {
    if s.len() != dk * dv || q.len() != dk || k.len() != dk || v.len() != dv {
        return Err(ParaError::BadConfig);
    }
    delta_step(s, q, k, v, decay, beta, false, dk, dv)
}

// ── the chunkwise scans ──────────────────────────────────────────────────────────────────────
//
// The fixed intermediate precision is CHUNK_PREC fractional bits, eight guard bits above the
// Q32.32 carrier. Every composed word is rounded to 2^-CHUNK_PREC; the entry decode, the readouts
// and the chunk-boundary state are the roundings that reach 2^-32. The composition is the one of
// the engine's `delta_head_chunk` (Yang, Kautz and Hatamizadeh 2024; Yang et al. 2025): with
// `Q_t = alpha_t Q_{t-1} + k_t u_t^T`, `u_t = beta_t (v_t - (alpha_t Q_{t-1})^T k_t)`,
// `G_t = prod_{l<=t} alpha_l` and `D(t<-j) = prod_{j<l<=t} alpha_l`, the forward substitution is
//
//   u_t = beta_t v_t - alpha_t beta_t G_{t-1} (S0^T k_t) - sum_{j<t} alpha_t beta_t D(t-1<-j) (k_j.k_t) u_j,
//
// the readout is `o_t = G_t (S0^T q_t) + sum_{j<=t} D(t<-j) (k_j.q_t) u_j` (strictly `j<t` for the
// shifted read, which is what the key of token t sees before its own write), and the exit state is
// `S_C = G_{C-1} S0 + sum_j D(C-1<-j) k_j u_j^T`.

/// `round(S0^T x / 2^32)`: every value column of the `dk x dv` chunk-precision state read against
/// the `dk`-long Q32.32 vector `x`, at the chunk precision.
fn state_read_prec(s0: &[i64], dv: usize, x: &[i64]) -> Result<Vec<i64>, ParaError> {
    let mut acc = vec![0i128; dv];
    for (i, &xw) in x.iter().enumerate() {
        let row = &s0[i * dv..(i + 1) * dv];
        for (j, &rw) in row.iter().enumerate() {
            acc[j] = acc[j]
                .checked_add(i128::from(rw) * i128::from(xw))
                .ok_or(ParaError::Overflow)?;
        }
    }
    acc.into_iter().map(|x| chunk_narrow(x, 32)).collect()
}

/// `acc[i] ∓= mul_prec(coef, row[i])`, checked.
fn row_axpy_prec(acc: &mut [i64], coef: i64, row: &[i64], subtract: bool) -> Result<(), ParaError> {
    let n = acc.len().min(row.len());
    for i in 0..n {
        let m = mul_prec(coef, row[i])?;
        let next = if subtract {
            acc[i].checked_sub(m)
        } else {
            acc[i].checked_add(m)
        };
        acc[i] = next.ok_or(ParaError::Overflow)?;
    }
    Ok(())
}

/// `acc[i*dv + jv] += D * k[i] * u[jv]` at the chunk precision.
fn exit_accumulate(
    acc: &mut [i128],
    k: &[i64],
    u: &[i64],
    d: i64,
    dv: usize,
) -> Result<(), ParaError> {
    for (i, &ki) in k.iter().enumerate() {
        for (jv, &uj) in u.iter().enumerate() {
            let p = mul_prec_q32(ki, uj)?;
            let term = mul_prec(d, p)?;
            acc[i * dv + jv] = acc[i * dv + jv]
                .checked_add(i128::from(term))
                .ok_or(ParaError::Overflow)?;
        }
    }
    Ok(())
}

/// `ut -= D * alpha_beta * (k_j.k_t) * u_j`: one forward-substitution term.
fn subst_term(
    ut: &mut [i64],
    uj: &[i64],
    kj: &[i64],
    kt: &[i64],
    alpha_beta: i64,
    d: i64,
) -> Result<(), ParaError> {
    let dot = dot_q32_prec(kj, kt)?;
    let coef = mul_prec(mul_prec(alpha_beta, d)?, dot)?;
    row_axpy_prec(ut, coef, uj, true)
}

/// `ot += D * (k_j.q_t) * u_j`: one readout term.
fn readout_term(
    ot: &mut [i64],
    uj: &[i64],
    kj: &[i64],
    qt: &[i64],
    d: i64,
) -> Result<(), ParaError> {
    let dot = dot_q32_prec(kj, qt)?;
    let coef = mul_prec(d, dot)?;
    row_axpy_prec(ot, coef, uj, false)
}

/// `beta_t v_j - beta_g s0k_j` at the chunk precision.
fn rhs_word(beta_t: i64, v_j: i64, beta_g: i64, s0k_j: i64) -> Result<i64, ParaError> {
    let vt = mul_q32_prec(beta_t, v_j)?;
    let sub = mul_prec(beta_g, s0k_j)?;
    vt.checked_sub(sub).ok_or(ParaError::Overflow)
}

/// One chunk of the forward substitution: writes `u[t]` from the entry state `s0` and the
/// cumulative decays `g`.
fn chunk_u_step(
    t: usize,
    k: &[i64],
    v: &[i64],
    beta: &[i64],
    decay: &[i64],
    s0: &[i64],
    g: &[i64],
    dk: usize,
    dv: usize,
    u: &mut [i64],
) -> Result<(), ParaError> {
    let one = 1i64 << CHUNK_PREC;
    let kt = &k[t * dk..(t + 1) * dk];
    let alpha_beta = mul_q32_prec(beta[t], decay[t])?;
    let s0k = state_read_prec(s0, dv, kt)?;
    let beta_g = mul_prec(alpha_beta, if t == 0 { one } else { g[t - 1] })?;
    let mut ut = Vec::with_capacity(dv);
    for jv in 0..dv {
        ut.push(rhs_word(beta[t], v[t * dv + jv], beta_g, s0k[jv])?);
    }
    let mut d = one;
    for j in (0..t).rev() {
        subst_term(
            &mut ut,
            &u[j * dv..(j + 1) * dv],
            &k[j * dk..(j + 1) * dk],
            kt,
            alpha_beta,
            d,
        )?;
        if j > 0 {
            d = mul_prec_q32(d, decay[j])?;
        }
    }
    u[t * dv..(t + 1) * dv].copy_from_slice(&ut);
    Ok(())
}

/// One chunk of the readout: `o_t = G_t(S0^T q_t) + sum_{j<t or j<=t} D(t<-j)(k_j.q_t) u_j`.
fn chunk_read_step(
    t: usize,
    k: &[i64],
    q: &[i64],
    s0: &[i64],
    g: &[i64],
    decay: &[i64],
    dk: usize,
    dv: usize,
    u: &[i64],
    out: &mut [i64],
    shifted: bool,
) -> Result<(), ParaError> {
    let qt = &q[t * dk..(t + 1) * dk];
    let s0q = state_read_prec(s0, dv, qt)?;
    let ot = &mut out[t * dv..(t + 1) * dv];
    for i in 0..dv {
        ot[i] = mul_prec(g[t], s0q[i])?;
    }
    let one = 1i64 << CHUNK_PREC;
    // The shifted read excludes j = t, the token's own write: its sum starts at j = t-1 with
    // coefficient D(t<-t-1) = alpha_t, the factor the unshifted loop would have applied after
    // the j = t term.
    let (mut d, start) = if shifted {
        (mul_prec_q32(one, decay[t])?, t)
    } else {
        (one, t + 1)
    };
    for jj in (0..start).rev() {
        let j = jj;
        readout_term(
            ot,
            &u[j * dv..(j + 1) * dv],
            &k[j * dk..(j + 1) * dk],
            qt,
            d,
        )?;
        if j > 0 {
            d = mul_prec_q32(d, decay[j])?;
        }
    }
    Ok(())
}

/// One head's `chunk`-step gated delta-rule composition at the fixed intermediate precision,
/// shifted (the token reads the state before its own write) or unshifted.
///
/// `s` (`dk x dv`) and `c` are the entry state and its deferred decay; on return they are the
/// composed exit state at `c = 1`. The readouts are `chunk x dv`. A refusal leaves `s` and `c`
/// untouched.
///
/// # Complexity
///
/// `O(chunk*dk*dv + chunk^2*(dk + dv))` checked `i128` multiply-adds over
/// `O(dk*dv + chunk*dv)` scratch words.
#[allow(
    clippy::too_many_arguments,
    reason = "geometry, entry state and per-step gates are the kernel's input"
)]
pub fn delta_chunk(
    s: &mut [i64],
    c: &mut i64,
    q: &[i64],
    k: &[i64],
    v: &[i64],
    decay: &[i64],
    beta: &[i64],
    dk: usize,
    dv: usize,
    chunk: usize,
    shifted: bool,
) -> Result<Vec<i64>, ParaError> {
    if chunk == 0 || chunk > CHUNK_MAX || decay.len() != chunk || beta.len() != chunk {
        return Err(ParaError::BadConfig);
    }
    if dk == 0
        || dv == 0
        || s.len() != dk * dv
        || q.len() != chunk * dk
        || k.len() != chunk * dk
        || v.len() != chunk * dv
    {
        return Err(ParaError::BadConfig);
    }
    if *c <= 0 {
        return Err(ParaError::Overflow);
    }
    if s.iter().any(|x| x.abs() > STATE_BOUND) {
        return Err(ParaError::Overflow);
    }
    if chunk == 1 {
        let o = delta_step(s, q, k, v, decay[0], beta[0], shifted, dk, dv)?;
        *c = ONE;
        return Ok(o);
    }
    // Entry state decoded to the chunk precision and the cumulative decays.
    let mut s0 = Vec::with_capacity(s.len());
    for &x in s.iter() {
        s0.push(mul_q32_prec(x, *c)?);
    }
    let one = 1i64 << CHUNK_PREC;
    let mut g = Vec::with_capacity(chunk);
    let mut g_prev = one;
    for &a in decay {
        g_prev = mul_prec_q32(g_prev, a)?;
        g.push(g_prev);
    }
    let mut u = vec![0i64; chunk * dv];
    for t in 0..chunk {
        chunk_u_step(t, k, v, beta, decay, &s0, &g, dk, dv, &mut u)?;
    }
    let mut out = vec![0i64; chunk * dv];
    for t in 0..chunk {
        chunk_read_step(t, k, q, &s0, &g, decay, dk, dv, &u, &mut out, shifted)?;
    }
    // Composed exit state.
    let mut acc = Vec::with_capacity(s0.len());
    for &x in &s0 {
        acc.push(i128::from(mul_prec(g[chunk - 1], x)?));
    }
    let mut d = one;
    for j in (0..chunk).rev() {
        exit_accumulate(
            &mut acc,
            &k[j * dk..(j + 1) * dk],
            &u[j * dv..(j + 1) * dv],
            d,
            dv,
        )?;
        if j > 0 {
            d = mul_prec_q32(d, decay[j])?;
        }
    }
    let mut next_s = Vec::with_capacity(dk * dv);
    for &x in &acc {
        let w = chunk_narrow(x, CHUNK_PREC - 32)?;
        if w.abs() > STATE_BOUND {
            return Err(ParaError::Overflow);
        }
        next_s.push(w);
    }
    let mut next_o = Vec::with_capacity(chunk * dv);
    for &x in &out {
        next_o.push(chunk_narrow(i128::from(x), CHUNK_PREC - 32)?);
    }
    s.copy_from_slice(&next_s);
    *c = ONE;
    Ok(next_o)
}

/// The gated delta rule's feature gradient over a sequence, Eq. (18) of the paper:
/// `e_t = -(S_bar_{t-1} + W2)^T u_t`, with the state read before token `t`'s write.
///
/// `s` (`d x dv`) and `c` are the entry state; `w2` is the slow readout offset (`d x dv`, Q32) or
/// `None`. `decay` and `lr_readout` are one word per token. Returns the `t x d` gradients; `s` and
/// `c` are the exit state. The state walk and the forward substitution are at the fixed
/// intermediate precision, and the gradient is one Q32.32 word.
///
/// # Complexity
///
/// `O(t*d*dv + t^2*(d + dv))` checked `i128` multiply-adds over `O(d*dv + chunk*dv)` scratch.
#[allow(
    clippy::too_many_arguments,
    reason = "geometry, entry state, gates and the slow offset are the kernel's input"
)]
pub fn kgrad_chunk(
    s: &mut [i64],
    c: &mut i64,
    phi: &[i64],
    v_tilde: &[i64],
    decay: &[i64],
    lr_readout: &[i64],
    w2: Option<&[i64]>,
    d: usize,
    dv: usize,
    chunk: usize,
) -> Result<Vec<i64>, ParaError> {
    let t_all = decay.len();
    if chunk == 0 || chunk > CHUNK_MAX || lr_readout.len() != t_all {
        return Err(ParaError::BadConfig);
    }
    if d == 0
        || dv == 0
        || s.len() != d * dv
        || phi.len() != t_all * d
        || v_tilde.len() != t_all * dv
    {
        return Err(ParaError::BadConfig);
    }
    if w2.is_some_and(|w| w.len() != d * dv) {
        return Err(ParaError::BadConfig);
    }
    if *c <= 0 {
        return Err(ParaError::Overflow);
    }
    let one = 1i64 << CHUNK_PREC;
    let mut e = Vec::with_capacity(t_all * d);
    let mut base = 0usize;
    while base < t_all {
        let len = chunk.min(t_all - base);
        let phi_c = &phi[base * d..(base + len) * d];
        let v_c = &v_tilde[base * dv..(base + len) * dv];
        let dec_c = &decay[base..base + len];
        let lr_c = &lr_readout[base..base + len];

        let mut s0 = Vec::with_capacity(s.len());
        for &x in s.iter() {
            s0.push(mul_q32_prec(x, *c)?);
        }
        let mut g = Vec::with_capacity(len);
        let mut g_prev = one;
        for &a in dec_c {
            g_prev = mul_prec_q32(g_prev, a)?;
            g.push(g_prev);
        }
        let mut u = vec![0i64; len * dv];
        for t in 0..len {
            chunk_u_step(t, phi_c, v_c, lr_c, dec_c, &s0, &g, d, dv, &mut u)?;
        }
        // Walk the state at the chunk precision: P_t = alpha_t P_{t-1} + k_t u_t^T.
        let mut p = s0;
        for t in 0..len {
            let alpha = dec_c[t];
            for x in p.iter_mut() {
                *x = mul_prec_q32(*x, alpha)?;
            }
            let ut = &u[t * dv..(t + 1) * dv];
            for j in 0..d {
                let mut acc: i128 = 0;
                for jv in 0..dv {
                    let mut sw = p[j * dv + jv];
                    if let Some(w) = w2 {
                        sw = sw
                            .checked_add(
                                w[j * dv + jv]
                                    .checked_mul(1 << (CHUNK_PREC - 32))
                                    .ok_or(ParaError::Overflow)?,
                            )
                            .ok_or(ParaError::Overflow)?;
                    }
                    acc = acc
                        .checked_add(i128::from(sw) * i128::from(ut[jv]))
                        .ok_or(ParaError::Overflow)?;
                }
                let x = chunk_narrow(acc, 2 * CHUNK_PREC - 32)?;
                e.push(x.checked_neg().ok_or(ParaError::Overflow)?);
            }
            for j in 0..d {
                for jv in 0..dv {
                    let delta = mul_prec_q32(phi_c[t * d + j], ut[jv])?;
                    p[j * dv + jv] = p[j * dv + jv]
                        .checked_add(delta)
                        .ok_or(ParaError::Overflow)?;
                }
            }
        }
        let mut next_s = Vec::with_capacity(d * dv);
        for &x in &p {
            next_s.push(chunk_narrow(i128::from(x), CHUNK_PREC - 32)?);
        }
        s.copy_from_slice(&next_s);
        *c = ONE;
        base += len;
    }
    Ok(e)
}

#[cfg(test)]
mod tests;
