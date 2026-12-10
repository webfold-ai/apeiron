//! Certified attention cut: a softmax read over partial sums that carries its own error bound.
//!
//! Statements: `Apeiron.Numeric.AttentionCut` in the `sanguine` corpus (not in this tree;
//! source sha256 `3bbd73592d6ec51f…`). No refinement theorem links this module to them. Grade
//! `tested` only: the Lean statements are over `ℝ`; this module is `f64` arithmetic over `f32` data
//! and adds the rounding of that arithmetic, which `Accumulator.lean`'s layer owns and which nothing
//! here bounds.
//!
//! # Frames
//!
//! Lean states `N = Σ e^{sᵢ}·vᵢ`, `Z = Σ e^{sᵢ}` over unshifted exponentials. A [`Part`] stores
//! the same sums shifted by a frame `m`: `N_m = e^{-m}·N`, `Z_m = e^{-m}·Z`, with its error
//! budgets `εN_m = e^{-m}·εN`, `εZ_m = e^{-m}·εZ`. The three quantities the read uses are
//! homogeneous of degree 0 in that common factor: `N/Z`, and `(εN + V·εZ)/Z'`. A part rebases to
//! a frame `M ≥ m` by multiplying all four sums by `e^{m-M} ≤ 1`, which cannot overflow.
//!
//! # What each function refines
//!
//! | function | Lean theorem | statement used |
//! |---|---|---|
//! | [`Part::exact`] | `partition_error` (exact part) | the part's stand-in equals its sum, `ε = 0` |
//! | [`Part::dropped`] | `dropped_mass_bound`, `num_le` | a dropped set `D` of scores `≤ m−Δ` has `\|num D\| ≤ V·den D` and `den D ≤ \|D\|·e^{m−Δ}`; stand-in `(0,0)`, `εZ = \|D\|·e^{−Δ}`, `εN = V·εZ` in frame `m` |
//! | [`Part::merge`] | `partition_error` | over a disjoint union the errors of the parts add |
//! | [`certified_read`] | `certified_read`, `ratio_error` | `\|N/Z − N'/Z'\| ≤ (εN + V·εZ)/Z'` |
//!
//! # Obligations the caller carries
//!
//! `certified_read` is the theorem `certified_read` with these hypotheses; only the ones marked
//! *checked* are tested at run time.
//!
//! * `0 < Z'`: *checked*, [`CutError::NonPositiveDenominator`] otherwise.
//! * `0 ≤ V`: *checked*, [`CutError::BadValueBound`] otherwise.
//! * `0 < Z`: the true softmax denominator over at least one key, positive for finite scores.
//! * `|N| ≤ V·Z`: every value of every key, kept or dropped, satisfies `|v| ≤ V` componentwise
//!   (Lean `num_le`).
//! * `|N−N'| ≤ εN`, `|Z−Z'| ≤ εZ`: each part's budget covers its true sum (exact parts are
//!   constructed so; a dropped part's `delta`, `vmax` and `mk` must describe its keys).
//! * Disjointness (`partition_error` `hdisj`): each key is in at most one part. Parts carry no key
//!   indices, so [`Part::merge`] cannot check this.

/// Why a certified read is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutError {
    /// No parts were given.
    NoParts,
    /// `Z' ≤ 0` or not finite: Lean's `0 < Z'` fails, the bound is not defined.
    NonPositiveDenominator,
    /// `V < 0` or not finite: Lean's `0 ≤ V` fails.
    BadValueBound,
    /// The bound itself is not finite (budget overflow).
    NonFiniteBound,
}

/// The softmax floor in nats: a key whose shifted score is below `-16` has a zero numerator on
/// the fixed-point path (`exp_at` in the attention read, `exp_shifted` in the `MoE` gate).
pub const SOFTMAX_FLOOR_NATS: f64 = 16.0;

/// A max-shifted partial softmax sum with its error budgets, all in frame `m`.
///
/// `n[j] = Σ e^{sᵢ−m}·vᵢ[j]`, `z = Σ e^{sᵢ−m}` over the keys the part stands for; the true sums
/// differ by at most `en` per component (max-norm) and `ez`.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// Shifted numerator stand-in, one entry per value component.
    pub n: Vec<f64>,
    /// Shifted denominator stand-in.
    pub z: f64,
    /// Bound on `|N_j − n_j|` for every component `j`, in frame `m`.
    pub en: f64,
    /// Bound on `|Z − z|`, in frame `m`.
    pub ez: f64,
    /// The frame: all four sums are scaled by `e^{−m}`. `-∞` for the empty part.
    pub m: f64,
}

impl Part {
    /// The empty part of value dimension `dim`: no keys, frame `-∞`, all sums zero.
    #[must_use]
    pub fn empty(dim: usize) -> Self {
        Part {
            n: vec![0.0; dim],
            z: 0.0,
            en: 0.0,
            ez: 0.0,
            m: f64::NEG_INFINITY,
        }
    }

    /// Keys read exactly in frame `m`: `ε = 0` (`partition_error` with an exact part).
    ///
    /// `values` is row-major, `scores.len()` rows of `dim`. Every `sᵢ − m` should be `≤ 0` so no
    /// exponential overflows (not required for correctness).
    ///
    /// Complexity: time `O(len·dim)` multiply-adds plus `len` `exp` calls; space `O(dim)` words.
    /// One pass over the keys, each key touching `dim` accumulators.
    ///
    /// # Panics
    /// If `values.len() != scores.len() * dim`.
    #[must_use]
    pub fn exact(scores: &[f32], values: &[f32], dim: usize, m: f64) -> Self {
        assert_eq!(
            values.len(),
            scores.len() * dim,
            "values must be scores.len() rows of dim"
        );
        let mut p = Part::empty(dim);
        if scores.is_empty() {
            return p;
        }
        p.m = m;
        for (i, &s) in scores.iter().enumerate() {
            let w = (f64::from(s) - m).exp();
            p.z += w;
            for (acc, &v) in p.n.iter_mut().zip(&values[i * dim..(i + 1) * dim]) {
                *acc += w * f64::from(v);
            }
        }
        p
    }

    /// Summary of `count` dropped keys of value dimension `dim`, each with `|v| ≤ vmax` and
    /// score `≤ mk − delta`, in frame `m = mk` (`dropped_mass_bound`).
    ///
    /// Stand-in `(n, z) = (0, 0)`. True `den D ≤ count·e^{mk−Δ}` and `|num D| ≤ vmax·den D`
    /// (`num_le`), so in frame `mk`: `ez = count·e^{−Δ}`, `en = vmax·ez`. `mk` is the score the
    /// kept keys reach, so the merged `Z'` is at least `1` in this frame and the bound is at most
    /// `(vmax + V)·count·e^{−Δ}`.
    ///
    /// Complexity: `O(dim)` words, one `exp`.
    #[must_use]
    pub fn dropped(dim: usize, count: usize, delta: f64, vmax: f64, mk: f64) -> Self {
        if count == 0 {
            return Part::empty(dim);
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "count is a key count, far below 2^53"
        )]
        let ez = count as f64 * (-delta).exp();
        Part {
            n: vec![0.0; dim],
            z: 0.0,
            en: vmax * ez,
            ez,
            m: mk,
        }
    }

    /// Summary of `count` dropped keys of value dimension `dim`, each with `|v| ≤ vmax` and
    /// score `≤ mk − 16`, in frame `m = mk`: the mass the engine's `-16` softmax floor discards
    /// (`exp_at`/`exp_shifted` return a zero numerator below `-16·ONE`).
    ///
    /// This is [`Part::dropped`] at `delta = 16`. The true denominator of the dropped keys is at
    /// most `count·e^-16` and their numerator at most `vmax` times that, so `ez = count·e^-16`,
    /// `en = vmax·ez`: the certified read's bound carries the discarded mass instead of the
    /// weights being silently renormalised over the survivors.
    ///
    /// Complexity: `O(dim)` words, one `exp`.
    #[must_use]
    pub fn floor_dropped(dim: usize, count: usize, vmax: f64, mk: f64) -> Self {
        Part::dropped(dim, count, SOFTMAX_FLOOR_NATS, vmax, mk)
    }

    /// The softmax read of `scores`/`values` under the engine's `-16` floor, as one accounted
    /// [`Part`]: keys within `16` nats of the exact maximum `mk` are read exactly, and the keys
    /// below it are accounted in `ez`/`en` by [`Part::floor_dropped`].
    ///
    /// `mk` is the exact maximum score (the engine's max shift). A key with `s − mk ≥ −16` keeps
    /// its numerator (`exp_at`/`exp_shifted`); a key below it gets a zero numerator, and its true
    /// mass is at most `e^-16`, which the dropped part bounds. This is the constructor that
    /// applies the floor to a real score set: [`certified_read`] over the result certifies the
    /// full softmax instead of silently renormalising over the survivors.
    ///
    /// Complexity: time `O(len·dim)` for the kept keys, space `O(dim)` words.
    ///
    /// # Panics
    /// If `values.len() != scores.len() * dim`.
    #[must_use]
    pub fn floored_softmax(scores: &[f32], values: &[f32], dim: usize, mk: f64) -> Self {
        assert_eq!(
            values.len(),
            scores.len() * dim,
            "values must be scores.len() rows of dim"
        );
        let mut kept_scores: Vec<f32> = Vec::new();
        let mut kept_values: Vec<f32> = Vec::new();
        let mut dropped = 0usize;
        let mut vmax = 0.0f64;
        for (i, &s) in scores.iter().enumerate() {
            if f64::from(s) - mk >= -SOFTMAX_FLOOR_NATS {
                kept_scores.push(s);
                kept_values.extend_from_slice(&values[i * dim..(i + 1) * dim]);
            } else {
                dropped += 1;
                for &v in &values[i * dim..(i + 1) * dim] {
                    let a = f64::from(v).abs();
                    if a > vmax {
                        vmax = a;
                    }
                }
            }
        }
        let kept = Part::exact(&kept_scores, &kept_values, dim, mk);
        kept.merge(&Part::floor_dropped(dim, dropped, vmax, mk))
    }

    /// Rebase to frame `big ≥ self.m`: scale all four sums by `e^{m−big}` (`≤ 1`).
    ///
    /// Complexity: time `O(dim)` multiplies, space `O(dim)` words (the rebased numerator).
    fn rebased(&self, big: f64) -> Part {
        if self.m == f64::NEG_INFINITY {
            // empty part: all sums are zero, any frame holds them
            return Part {
                m: big,
                ..self.clone()
            };
        }
        let f = (self.m - big).exp();
        let mut n: Vec<f64> = Vec::with_capacity(self.n.len());
        let mut i = 0usize;
        while i < self.n.len() {
            n.push(self.n[i] * f);
            i += 1;
        }
        Part {
            n,
            z: self.z * f,
            en: self.en * f,
            ez: self.ez * f,
            m: big,
        }
    }

    /// Merge two disjoint parts: rebase both to the larger frame and add numerators,
    /// denominators and budgets (`partition_error`: errors add).
    ///
    /// Disjointness of the key sets is the caller's obligation; parts hold no indices.
    ///
    /// Complexity: time `O(dim)` multiplies and adds, space `O(dim)` words (the result).
    ///
    /// # Panics
    /// If the value dimensions differ.
    #[must_use]
    pub fn merge(&self, other: &Part) -> Part {
        assert_eq!(
            self.n.len(),
            other.n.len(),
            "parts must share a value dimension"
        );
        let big = self.m.max(other.m);
        if big == f64::NEG_INFINITY {
            return self.clone();
        }
        let (a, b) = (self.rebased(big), other.rebased(big));
        let len = a.n.len().min(b.n.len());
        let mut n: Vec<f64> = Vec::with_capacity(len);
        let mut i = 0usize;
        while i < len {
            n.push(a.n[i] + b.n[i]);
            i += 1;
        }
        Part {
            n,
            z: a.z + b.z,
            en: a.en + b.en,
            ez: a.ez + b.ez,
            m: big,
        }
    }
}

/// Read the softmax output `N/Z` from `parts` with its certified max-norm error bound
/// `(εN + V·εZ)/Z'` (Lean `certified_read`, applied per component with the shared `εN`).
///
/// `v` is the bound `V` with `|v| ≤ V` for every key's value, kept or dropped. Hypotheses as in
/// the module header: `Z' > 0` and `V ≥ 0` are checked; the rest are the caller's.
///
/// Complexity: `parts.len() − 1` merges, so time `O(parts.len()·dim)` and space `O(dim)` words
/// (the running merge). The merge is a left fold; each step is `O(dim)`.
///
/// # Errors
/// [`CutError`] when `parts` is empty, `Z' ≤ 0` or non-finite, `V` is negative or non-finite, or
/// the bound overflows. The failure branch returns no number, never a NaN.
pub fn certified_read(parts: &[Part], v: f64) -> Result<(Vec<f64>, f64), CutError> {
    let (first, rest) = parts.split_first().ok_or(CutError::NoParts)?;
    if !(v.is_finite() && v >= 0.0) {
        return Err(CutError::BadValueBound);
    }
    let total = rest.iter().fold(first.clone(), |acc, p| acc.merge(p));
    if !(total.z.is_finite() && total.z > 0.0) {
        return Err(CutError::NonPositiveDenominator);
    }
    let bound = (total.en + v * total.ez) / total.z;
    if !bound.is_finite() {
        return Err(CutError::NonFiniteBound);
    }
    let mut out: Vec<f64> = Vec::with_capacity(total.n.len());
    let mut i = 0usize;
    while i < total.n.len() {
        out.push(total.n[i] / total.z);
        i += 1;
    }
    Ok((out, bound))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Control for the `merge` numerator loop and the `certified_read` quotient loop: the inline
    // formula rebases `a` by e^{a.m−big} and `b` by 1, sums, then divides by the total denominator.
    #[test]
    fn certified_read_matches_inline_rebased_formula() {
        let a = Part {
            n: vec![1.0, 2.0],
            z: 3.0,
            en: 0.0,
            ez: 0.0,
            m: 0.5,
        };
        let b = Part {
            n: vec![0.25, -1.0],
            z: 0.75,
            en: 0.0,
            ez: 0.0,
            m: 2.0,
        };
        let fa = (a.m - 2.0).exp();
        let expect_z = a.z * fa + b.z;
        let expect = vec![
            (a.n[0] * fa + b.n[0]) / expect_z,
            (a.n[1] * fa + b.n[1]) / expect_z,
        ];
        let (got, bound) = certified_read(&[a, b], 0.0).expect("read");
        assert_eq!(got, expect);
        assert_eq!(bound.to_bits(), 0.0f64.to_bits());
    }
}
