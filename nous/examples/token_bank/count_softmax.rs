//! Count softmax: a mixture of `d` multinomials fitted to the count tensor.
//!
//! # Operator
//!
//! ```text
//! h_z(x) = log λ_z + Σ_{j=0..k-1} log u[j][z][x_{t-1-j}]
//! a(x)   = softmax_z h(x)
//! p(y|x) = Σ_z a_z(x) v[z][y]
//! ```
//!
//! Every factor is a probability vector, so the read is normalized by construction: no
//! `vocab`-wide partition function, no signed logits. A score costs `O(k · d)` lookups plus `d`
//! multiply-adds; the full row costs `O(k · d + vocab · d)`.
//!
//! # Fit
//!
//! EM on the live cells, no step size and no gradient. The E-step forms the component
//! responsibilities; the M-step adds `count · responsibility` into the position factors, the
//! output factor and the mixture weights. One sweep is `O(cells · k · d)`: the bilinear ALS fit
//! is `O(cells · d²)` because every cell updates a `d × d` normal.
//!
//! # Complexity
//!
//! Fit: `O(iters · cells · k · d)` time and `O(k · vocab · d)` space. Query: `O(k · d)` time and
//! `O(d)` space for a score.
//!
//! Grade: `model` until a measured run.
#![allow(
    dead_code,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    reason = "the model indexes f32 space by token id and dimension; the casts are exact in the \
              tested domain and the loops name their parallel index"
)]

use std::time::{Duration, Instant};

use super::{CountCell, SplitMix64};

/// The EM fit's report: the completed sweeps, their count-weighted loss in nats per token and
/// the wall time.
#[derive(Clone, Debug)]
pub(crate) struct EmReport {
    pub(crate) iters: usize,
    pub(crate) losses: Vec<f64>,
    pub(crate) seconds: f64,
}

/// A `d`-component mixture of multinomials over the count tensor.
///
/// `u` is `k · d · vocab`: `u[(j * d + z) * vocab + x]` is the probability of token `x` at
/// position `j` (0 = newest) in component `z`. `v` is `d · vocab`: `v[z * vocab + y]` is the
/// probability of successor `y` in component `z`. `lambda` is the component prior.
#[derive(Clone, Debug)]
pub(crate) struct CountSoftmax {
    pub(crate) vocab: u32,
    pub(crate) k: usize,
    pub(crate) d: usize,
    lambda: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
    /// The smoothed unigram from the same count table, the read's backoff.
    base: Vec<f32>,
    /// The unigram mix at read time; `0` leaves the mixture unsmoothed.
    eps: f32,
    /// The Dirichlet mass of the unigram prior each factor row is smoothed with.
    smooth: f32,
}

impl CountSoftmax {
    /// A deterministic random initialization: every factor row is a positive draw normalized to
    /// one, and the components share the prior `1 / d`.
    ///
    /// Random positive factors break the mixture symmetry; a shared unigram start would keep
    /// every component identical under the first E-step. Returns `None` when a dimension is zero
    /// or a length overflows `usize`.
    pub(crate) fn new(vocab: u32, k: usize, d: usize, seed: u64) -> Option<Self> {
        if vocab == 0 || k == 0 || d == 0 {
            return None;
        }
        let v = vocab as usize;
        let u_len = k.checked_mul(d)?.checked_mul(v)?;
        let v_len = d.checked_mul(v)?;
        let mut rng = SplitMix64::new(seed);
        let mut u: Vec<f32> = (0..u_len).map(|_| (2.0 * rng.unit() - 1.0).exp()).collect();
        let mut vv: Vec<f32> = (0..v_len).map(|_| (2.0 * rng.unit() - 1.0).exp()).collect();
        normalize_rows(&mut u, k * d, v);
        normalize_rows(&mut vv, d, v);
        Some(Self {
            vocab,
            k,
            d,
            lambda: vec![1.0 / d as f32; d],
            u,
            v: vv,
            base: vec![1.0 / v as f32; v],
            eps: 0.05,
            smooth: 1e-3,
        })
    }

    /// `k · vocab · d + vocab · d + d`, saturating at `usize::MAX`.
    pub(crate) fn params(&self) -> usize {
        let v = self.vocab as usize;
        self.k
            .saturating_mul(v)
            .saturating_mul(self.d)
            .saturating_add(v.saturating_mul(self.d))
            .saturating_add(self.d)
            .saturating_add(v)
    }

    /// The `f32` byte size of [`Self::params`].
    pub(crate) fn bytes(&self) -> usize {
        self.params().saturating_mul(std::mem::size_of::<f32>())
    }

    /// Install the smoothed unigram the count table holds; it is the read's backoff, not a
    /// fitted parameter. Returns `false` on a wrong length, a negative entry or a zero sum.
    pub(crate) fn set_base(&mut self, base: &[f32]) -> bool {
        if base.len() != self.vocab as usize || base.iter().any(|&p| !p.is_finite() || p < 0.0) {
            return false;
        }
        let sum: f64 = base.iter().map(|&p| f64::from(p)).sum();
        if sum <= 0.0 {
            return false;
        }
        for (dst, &src) in self.base.iter_mut().zip(base) {
            *dst = (f64::from(src) / sum) as f32;
        }
        true
    }

    /// Set the unigram mix; `0` disables it and `1` reads the unigram only. Returns `false`
    /// outside `[0, 1)`.
    pub(crate) fn set_eps(&mut self, eps: f32) -> bool {
        if !(eps.is_finite() && (0.0..1.0).contains(&eps)) {
            return false;
        }
        self.eps = eps;
        true
    }

    /// Set the Dirichlet mass of the unigram prior. The M-step writes
    /// `(acc + smooth * base) / (weight + smooth)` into every factor row, so no entry reaches
    /// zero and an unseen context token keeps the unigram's mass. Returns `false` when the mass
    /// is negative or not finite.
    pub(crate) fn set_smooth(&mut self, smooth: f32) -> bool {
        if !(smooth.is_finite() && smooth >= 0.0) {
            return false;
        }
        self.smooth = smooth;
        true
    }

    /// The component log-scores `h(x)` into `out`, using the last at most `k` tokens of
    /// `context` oldest to newest. Returns `false` on a short buffer or an out-of-vocabulary
    /// token.
    fn gate(&self, context: &[u32], out: &mut [f32]) -> bool {
        let v = self.vocab as usize;
        let d = self.d;
        if out.len() != d {
            return false;
        }
        let take = context.len().min(self.k);
        for (z, slot) in out.iter_mut().enumerate().take(d) {
            let mut h = self.lambda[z].max(1e-30).ln();
            for j in 0..take {
                let token = context[context.len() - 1 - j] as usize;
                if token >= v {
                    return false;
                }
                h += self.u[(j * d + z) * v + token].max(1e-30).ln();
            }
            *slot = h;
        }
        true
    }

    /// `p(y | context)` into `h` and the component posterior into `a`; caller-owned buffers of
    /// length `d`. Returns `None` on an out-of-vocabulary token or target, a wrong length, or a
    /// zero probability.
    pub(crate) fn prob_with(
        &self,
        context: &[u32],
        y: u32,
        h: &mut [f32],
        a: &mut [f32],
    ) -> Option<f64> {
        let v = self.vocab as usize;
        if y as usize >= v || h.len() != self.d || a.len() != self.d {
            return None;
        }
        if !self.gate(context, h) {
            return None;
        }
        softmax_into(h, a);
        let mut mix = 0.0f64;
        for z in 0..self.d {
            mix += f64::from(a[z]) * f64::from(self.v[z * v + y as usize]);
        }
        let eps = f64::from(self.eps);
        let p = (1.0 - eps) * mix + eps * f64::from(self.base[y as usize]);
        (p > 0.0).then_some(p)
    }

    /// The full next-token distribution at `context`, into `out`, with `h` and `a` scratch.
    /// Returns `false` on an out-of-vocabulary token or a wrong buffer length.
    pub(crate) fn distribution(
        &self,
        context: &[u32],
        out: &mut [f32],
        h: &mut [f32],
        a: &mut [f32],
    ) -> bool {
        let v = self.vocab as usize;
        if out.len() != v || h.len() != self.d || a.len() != self.d {
            return false;
        }
        if !self.gate(context, h) {
            return false;
        }
        softmax_into(h, a);
        let eps = self.eps;
        for (y, slot) in out.iter_mut().enumerate() {
            let mut mix = 0.0f32;
            for z in 0..self.d {
                mix += a[z] * self.v[z * v + y];
            }
            *slot = (1.0 - eps) * mix + eps * self.base[y];
        }
        true
    }

    /// Mean bits per scored token over up to `max_tokens` positions, first `k` of a document
    /// skipped. Returns `None` when no document has a scorable position or a scored position
    /// holds an out-of-vocabulary token.
    pub(crate) fn bits(&self, docs: &[&[u32]], max_tokens: usize) -> Option<f64> {
        if self.d == 0 || self.k == 0 || max_tokens == 0 {
            return None;
        }
        let mut h = vec![0.0f32; self.d];
        let mut a = vec![0.0f32; self.d];
        let mut total = 0.0f64;
        let mut n = 0usize;
        'docs: for doc in docs {
            for t in self.k..doc.len() {
                let p = self.prob_with(&doc[t - self.k..t], doc[t], &mut h, &mut a)?;
                total += -p.max(1e-30).ln() / std::f64::consts::LN_2;
                n += 1;
                if n == max_tokens {
                    break 'docs;
                }
            }
        }
        if n == 0 {
            None
        } else {
            Some(total / n as f64)
        }
    }

    /// The largest absolute entry in each block: `(λ, u, v)`.
    pub(crate) fn probe_norms(&self) -> (f32, f32, f32) {
        let max = |values: &[f32]| values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        (max(&self.lambda), max(&self.u), max(&self.v))
    }

    /// The context-side log factors `(log u, log λ)`, the form the residual fit reads once per
    /// sweep instead of taking a logarithm per cell.
    pub(crate) fn context_logs(&self) -> (Vec<f32>, Vec<f32>) {
        let u = self.u.iter().map(|&p| p.max(1e-30).ln()).collect();
        let lambda = self.lambda.iter().map(|&p| p.max(1e-30).ln()).collect();
        (u, lambda)
    }

    /// The component posterior of `context` alone (no successor), into `out`. Returns `false` on
    /// an empty context, a wrong buffer, or an out-of-vocabulary token.
    pub(crate) fn posterior(&self, context: &[u32], out: &mut [f32]) -> bool {
        let v = self.vocab as usize;
        let d = self.d;
        if context.is_empty() || out.len() != d {
            return false;
        }
        let take = context.len().min(self.k);
        for (z, slot) in out.iter_mut().enumerate() {
            let mut h = self.lambda[z].max(1e-30).ln();
            for j in 0..take {
                let token = context[context.len() - 1 - j] as usize;
                if token >= v {
                    return false;
                }
                h += self.u[(j * d + z) * v + token].max(1e-30).ln();
            }
            *slot = h;
        }
        normalize_logits_in_place(out);
        true
    }

    /// Fit the mixture by EM over the live cells of the count tensor.
    ///
    /// The budget is checked between sweeps, so a completed sweep is never cut. `threads`
    /// workers each accumulate a private `u`, `v` and `lambda` block, merged once per sweep.
    /// Returns `None` when the cells or dimensions are empty, the bit width is outside `1..32`,
    /// or a sweep assigns no responsibility to any component.
    pub(crate) fn fit_em(
        &mut self,
        cells: &[CountCell],
        bits: u32,
        max_iters: usize,
        budget: Duration,
        threads: usize,
    ) -> Option<EmReport> {
        let v = self.vocab as usize;
        let d = self.d;
        let k = self.k;
        if cells.is_empty() || max_iters == 0 || bits == 0 || bits >= 32 || v == 0 || d == 0 {
            return None;
        }
        let mask = (1u64 << bits) - 1;
        let started = Instant::now();
        let mut losses: Vec<f64> = Vec::new();
        let mut iters = 0usize;
        let mut last = 0.0f64;
        let mut log_u = vec![0.0f32; self.u.len()];
        let mut log_v = vec![0.0f32; self.v.len()];
        let mut log_lambda = vec![0.0f32; d];
        for _ in 0..max_iters {
            let elapsed = started.elapsed().as_secs_f64();
            if elapsed >= budget.as_secs_f64()
                || (iters > 0 && elapsed + last > budget.as_secs_f64())
            {
                break;
            }
            let iter_started = Instant::now();
            for (dst, &src) in log_u.iter_mut().zip(&self.u) {
                *dst = src.max(1e-30).ln();
            }
            for (dst, &src) in log_v.iter_mut().zip(&self.v) {
                *dst = src.max(1e-30).ln();
            }
            for (dst, &src) in log_lambda.iter_mut().zip(&self.lambda) {
                *dst = src.max(1e-30).ln();
            }
            let view = SweepView {
                v,
                d,
                k,
                bits,
                mask,
                log_u: &log_u,
                log_v: &log_v,
                log_lambda: &log_lambda,
            };
            let parts: Vec<Part> = if threads <= 1 {
                vec![sweep_chunk(cells, &view)]
            } else {
                let chunks = chunks_of(cells, threads);
                std::thread::scope(|scope| {
                    let handles: Vec<_> = chunks
                        .into_iter()
                        .map(|chunk| scope.spawn(move || sweep_chunk(chunk, &view)))
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| handle.join().expect("count softmax worker panicked"))
                        .collect()
                })
            };
            let mut u_acc = vec![0.0f64; self.u.len()];
            let mut v_acc = vec![0.0f64; self.v.len()];
            let mut lambda_acc = vec![0.0f64; d];
            let mut loglik = 0.0f64;
            let mut total = 0.0f64;
            for part in parts {
                for (dst, src) in u_acc.iter_mut().zip(&part.u) {
                    *dst += src;
                }
                for (dst, src) in v_acc.iter_mut().zip(&part.v) {
                    *dst += src;
                }
                for (dst, src) in lambda_acc.iter_mut().zip(&part.lambda) {
                    *dst += src;
                }
                loglik += part.loglik;
                total += part.total;
            }
            let total_lambda: f64 = lambda_acc.iter().sum();
            if total_lambda <= 0.0 || total <= 0.0 {
                return None;
            }
            let prior = self.base.clone();
            let smooth = f64::from(self.smooth);
            for z in 0..d {
                let weight = lambda_acc[z];
                self.lambda[z] = (weight / total_lambda) as f32;
                let denom = (weight + smooth).max(1e-30);
                for j in 0..k {
                    let row = (j * d + z) * v;
                    for x in 0..v {
                        self.u[row + x] =
                            ((u_acc[row + x] + smooth * f64::from(prior[x])) / denom) as f32;
                    }
                }
                let row = z * v;
                for y in 0..v {
                    self.v[row + y] =
                        ((v_acc[row + y] + smooth * f64::from(prior[y])) / denom) as f32;
                }
            }
            let loss = -loglik / total;
            let converged = losses
                .last()
                .is_some_and(|&prev| (prev - loss).abs() <= 1e-4 * prev.abs().max(1e-12));
            losses.push(loss);
            iters += 1;
            last = iter_started.elapsed().as_secs_f64();
            if converged {
                break;
            }
        }
        Some(EmReport {
            iters,
            losses,
            seconds: started.elapsed().as_secs_f64(),
        })
    }
}

/// The frozen log-tables one sweep reads.
#[derive(Clone, Copy)]
struct SweepView<'a> {
    v: usize,
    d: usize,
    k: usize,
    bits: u32,
    mask: u64,
    log_u: &'a [f32],
    log_v: &'a [f32],
    log_lambda: &'a [f32],
}

/// One worker's sufficient statistics for a sweep.
struct Part {
    u: Vec<f64>,
    v: Vec<f64>,
    lambda: Vec<f64>,
    loglik: f64,
    total: f64,
}

/// Accumulate one chunk of cells: responsibilities in, weighted factor counts out.
fn sweep_chunk(cells: &[CountCell], view: &SweepView) -> Part {
    let v = view.v;
    let d = view.d;
    let k = view.k;
    let mut part = Part {
        u: vec![0.0; k * d * v],
        v: vec![0.0; d * v],
        lambda: vec![0.0; d],
        loglik: 0.0,
        total: 0.0,
    };
    let mut window = vec![0usize; k];
    let mut logits = vec![0.0f32; d];
    let mut resp = vec![0.0f32; d];
    'cells: for cell in cells {
        let n = f64::from(cell.count);
        let y = cell.successor as usize;
        if n == 0.0 || y >= v {
            continue;
        }
        for (j, slot) in window.iter_mut().enumerate() {
            let token = ((cell.context >> (view.bits * j as u32)) & view.mask) as usize;
            if token >= v {
                continue 'cells;
            }
            *slot = token;
        }
        for (z, slot) in logits.iter_mut().enumerate() {
            let mut h = view.log_lambda[z];
            for j in 0..k {
                h += view.log_u[(j * d + z) * v + window[j]];
            }
            h += view.log_v[z * v + y];
            *slot = h;
        }
        let lse = softmax_into(&logits, &mut resp);
        part.loglik += n * lse;
        part.total += n;
        for z in 0..d {
            let w = n * f64::from(resp[z]);
            part.lambda[z] += w;
            for j in 0..k {
                part.u[(j * d + z) * v + window[j]] += w;
            }
            part.v[z * v + y] += w;
        }
    }
    part
}

fn chunks_of(cells: &[CountCell], threads: usize) -> Vec<&[CountCell]> {
    let step = cells.len().div_ceil(threads.max(1)).max(1);
    cells.chunks(step).collect()
}

/// The component posterior of `context` from precomputed log factors, into `out`. Returns
/// `false` on a wrong buffer or an out-of-vocabulary token.
pub(crate) fn posterior_logs(
    log_u: &[f32],
    log_lambda: &[f32],
    vocab: usize,
    k: usize,
    d: usize,
    context: &[u32],
    out: &mut [f32],
) -> bool {
    if context.is_empty() || out.len() != d || log_lambda.len() != d {
        return false;
    }
    let take = context.len().min(k);
    for (z, slot) in out.iter_mut().enumerate() {
        let mut h = log_lambda[z];
        for j in 0..take {
            let token = context[context.len() - 1 - j] as usize;
            if token >= vocab {
                return false;
            }
            h += log_u[(j * d + z) * vocab + token];
        }
        *slot = h;
    }
    normalize_logits_in_place(out);
    true
}

/// Normalize each contiguous row of `rows` entries to sum to one; an all-zero row becomes
/// uniform.
fn normalize_rows(values: &mut [f32], rows: usize, len: usize) {
    if len == 0 {
        return;
    }
    for row in 0..rows {
        let base = row * len;
        let sum: f32 = values[base..base + len].iter().sum();
        if sum > 0.0 {
            for value in &mut values[base..base + len] {
                *value /= sum;
            }
        } else {
            values[base..base + len].fill(1.0 / len as f32);
        }
    }
}

/// Normalize a vector of logits to a probability vector in place.
fn normalize_logits_in_place(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for value in values.iter_mut() {
        let e = (f64::from(*value) - f64::from(max)).exp();
        *value = e as f32;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-300);
    for value in values.iter_mut() {
        *value = (f64::from(*value) * inv) as f32;
    }
}

/// The softmax of `logits` into `out`, returning the log-sum-exp.
fn softmax_into(logits: &[f32], out: &mut [f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for (slot, &value) in out.iter_mut().zip(logits) {
        let e = (f64::from(value) - f64::from(max)).exp();
        *slot = e as f32;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-300);
    for slot in out.iter_mut() {
        *slot = (f64::from(*slot) * inv) as f32;
    }
    f64::from(max) + sum.max(1e-300).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bigram_cells(vocab: u32) -> Vec<CountCell> {
        let mut cells = Vec::new();
        for x in 0..vocab {
            for y in 0..vocab {
                let count = if y == (x + 1) % vocab { 10 } else { 1 };
                cells.push(CountCell {
                    context: u64::from(x),
                    successor: y,
                    count,
                    total: 2,
                    target: 0.0,
                });
            }
        }
        cells
    }

    #[test]
    fn probability_sums_to_one() {
        let model = CountSoftmax::new(8, 2, 4, 42).unwrap();
        let context = [3, 1, 4, 1, 5, 7, 2, 6];
        let mut h = vec![0.0f32; model.d];
        let mut a = vec![0.0f32; model.d];
        let total: f64 = (0..8)
            .map(|y| model.prob_with(&context, y, &mut h, &mut a).unwrap())
            .sum();
        assert!((total - 1.0).abs() < 1e-6, "{total}");
        assert!(model.prob_with(&[8], 1, &mut h, &mut a).is_none());
        assert!(model.prob_with(&[1], 8, &mut h, &mut a).is_none());
    }

    #[test]
    fn the_row_and_the_point_read_agree() {
        // The mixture's two passes read one candidate at a time (`prob_with`) and generation reads
        // the whole row (`distribution`). A disagreement between them is a score the generator
        // cannot produce, so they are held to the same value.
        let mut model = CountSoftmax::new(8, 2, 4, 42).unwrap();
        let base: Vec<f32> = (0..8).map(|y| (y as f32 + 1.0) / 36.0).collect();
        assert!(model.set_base(&base));
        let context = [3, 1, 4, 1, 5, 7, 2, 6];
        let mut row = vec![0.0f32; 8];
        let mut h = vec![0.0f32; model.d];
        let mut a = vec![0.0f32; model.d];
        assert!(model.distribution(&context, &mut row, &mut h, &mut a));
        for y in 0..8u32 {
            let point = model.prob_with(&context, y, &mut h, &mut a).unwrap();
            assert!(
                (point - f64::from(row[y as usize])).abs() < 1e-6,
                "y {y}: point {point} row {}",
                row[y as usize]
            );
        }
    }

    #[test]
    fn parameter_count_matches_the_formula() {
        let model = CountSoftmax::new(17, 3, 5, 1).unwrap();
        assert_eq!(model.params(), 3 * 17 * 5 + 17 * 5 + 5 + 17);
        assert_eq!(model.bytes(), model.params() * std::mem::size_of::<f32>());
    }

    #[test]
    fn new_rejects_empty_dimensions() {
        assert!(CountSoftmax::new(0, 4, 8, 1).is_none());
        assert!(CountSoftmax::new(8, 0, 8, 1).is_none());
        assert!(CountSoftmax::new(8, 4, 0, 1).is_none());
        assert!(CountSoftmax::new(8, 4, 8, 1).is_some());
    }

    #[test]
    fn em_learns_a_deterministic_bigram() {
        let vocab = 4u32;
        let cells = bigram_cells(vocab);
        let mut model = CountSoftmax::new(vocab, 1, 4, 7).unwrap();
        let report = model
            .fit_em(&cells, 3, 20, Duration::from_secs(5), 1)
            .unwrap();
        assert!(report.iters >= 2, "{report:?}");
        let mut h = vec![0.0f32; model.d];
        let mut a = vec![0.0f32; model.d];
        for x in 0..vocab {
            let p = model
                .prob_with(&[x], (x + 1) % vocab, &mut h, &mut a)
                .unwrap();
            assert!(p > 0.45, "p({x}) = {p}, {report:?}");
        }
    }

    #[test]
    fn em_does_not_decrease_the_count_likelihood() {
        let cells = bigram_cells(4);
        let mut model = CountSoftmax::new(4, 1, 3, 11).unwrap();
        let report = model
            .fit_em(&cells, 2, 4, Duration::from_secs(5), 1)
            .unwrap();
        assert!(report.iters >= 2, "{report:?}");
        for pair in report.losses.windows(2) {
            assert!(pair[1] <= pair[0] + 1e-9, "loss rose: {:?}", report.losses);
        }
    }

    #[test]
    fn em_never_starts_past_the_budget() {
        let cells = [CountCell {
            context: 0,
            successor: 1,
            count: 1,
            total: 1,
            target: 0.0,
        }];
        let mut model = CountSoftmax::new(2, 1, 2, 1).unwrap();
        let report = model.fit_em(&cells, 1, 4, Duration::ZERO, 1).unwrap();
        assert_eq!(report.iters, 0);
    }
}
