//! Residual on the KN read: a count-only correction that starts at KN and can only move its
//! mass between successors.
//!
//! # Operator
//!
//! ```text
//! a(x)   = softmax_z(log λ_z + Σ_j log u[j][z][x_{t-1-j}])
//! s(x, y) = Σ_z a_z(x) V[z][y]
//! p(y|x) = p_KN(y|x) exp(s(x, y)) / Z(x),   Z(x) = Σ_y p_KN(y|x) exp(s(x, y))
//! ```
//!
//! `V = 0` gives `Z = 1` and `p = p_KN` exactly, so the fit can only be judged against the KN
//! read it corrects. `a` is the context posterior of the count softmax; both factors are fitted
//! from the count tensor, not from a token stream.
//!
//! # Fit
//!
//! One weighted least-squares pass, no iteration and no step size. For every live cell the
//! target is the residual of the smoothed empirical conditional over the KN read:
//!
//! ```text
//! r = ln((n + α p0(y)) / (N + α)) − ln p_KN(y|x)
//! ```
//!
//! and `V[·][y]` solves `(Σ n a aᵀ + ridge·I) V = Σ n r a` per successor. The Gram is `d × d`
//! per successor, so the pass is `O(cells · d²)` time and `O(vocab · d²)` space; the read is
//! `O(k · d)` per score and `O(vocab · d)` for the normalized row.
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

use std::time::Instant;

use super::{posterior_logs, CountCell, CountSoftmax, KnContext, TokenKn};

/// The fit's report: the successors with a solved block, the weighted residual before the fit
/// and the wall time.
#[derive(Clone, Debug)]
pub(crate) struct ResReport {
    pub(crate) cells: usize,
    pub(crate) solved: usize,
    pub(crate) rms: f64,
    pub(crate) seconds: f64,
}

/// The held-out sweep: KN bits, corrected bits per shrinkage, and the correction's scale.
#[derive(Clone, Debug)]
pub(crate) struct ResProbe {
    pub(crate) kn: f64,
    pub(crate) corrected: Vec<(f32, f64)>,
    pub(crate) positions: usize,
    pub(crate) max_v: f32,
    pub(crate) mean_s: f64,
    pub(crate) mean_ln_z: f64,
}

/// A `d × vocab` correction on the log scale of the KN read.
#[derive(Clone, Debug)]
pub(crate) struct KnResidual {
    pub(crate) vocab: u32,
    pub(crate) d: usize,
    /// `v[z * vocab + y]`, the correction of successor `y` in component `z`.
    v: Vec<f32>,
}

impl KnResidual {
    /// A zero correction, which reads exactly the KN probabilities.
    pub(crate) fn new(vocab: u32, d: usize) -> Option<Self> {
        if vocab == 0 || d == 0 {
            return None;
        }
        let len = (vocab as usize).checked_mul(d)?;
        Some(Self {
            vocab,
            d,
            v: vec![0.0; len],
        })
    }

    /// `d · vocab`, saturating at `usize::MAX`.
    pub(crate) fn params(&self) -> usize {
        (self.vocab as usize).saturating_mul(self.d)
    }

    /// The `f32` byte size of [`Self::params`].
    pub(crate) fn bytes(&self) -> usize {
        self.params().saturating_mul(std::mem::size_of::<f32>())
    }

    /// Fit the correction from the live cells of the count tensor.
    ///
    /// `threads` workers partition the successors; each scans every cell, keeps only the cells
    /// whose successor falls in its range and solves that successor's `d × d` block. The work is
    /// one pass, so the budget is a guard on a pathological input, not a convergence cut.
    #[allow(
        clippy::too_many_arguments,
        reason = "the fit's geometry: the cells, the order, three model references, the shrinkage \
                  and ridge constants and the worker count"
    )]
    pub(crate) fn fit(
        &mut self,
        cells: &[CountCell],
        bits: u32,
        softmax: &CountSoftmax,
        kn: &TokenKn,
        order: usize,
        base: &[f32],
        alpha: f64,
        ridge: f64,
        threads: usize,
    ) -> Option<ResReport> {
        let v = self.vocab as usize;
        let d = self.d;
        let k = order.checked_sub(1)?;
        if k == 0
            || d == 0
            || cells.is_empty()
            || bits == 0
            || bits >= 32
            || base.len() != v
            || softmax.d != d
            || softmax.k != k
            || !(ridge.is_finite() && ridge >= 0.0)
        {
            return None;
        }
        let started = Instant::now();
        let (log_u, log_lambda) = softmax.context_logs();
        let vocab = self.vocab as usize;
        let threads = threads.max(1).min(v);
        let step = v.div_ceil(threads);
        let ranges: Vec<(usize, usize)> = (0..threads)
            .map(|index| (index * step, ((index + 1) * step).min(v)))
            .filter(|(lo, hi)| lo < hi)
            .collect();
        let parts: Vec<(usize, Vec<f32>, usize, f64, f64)> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter()
                .map(|&(lo, hi)| {
                    let log_u = &log_u;
                    let log_lambda = &log_lambda;
                    scope.spawn(move || {
                        fit_range(
                            cells, bits, log_u, log_lambda, kn, order, base, alpha, ridge, d, lo,
                            hi, vocab,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("kn residual worker panicked"))
                .collect()
        });
        let mut solved = 0usize;
        let mut rms = 0.0f64;
        let mut total = 0.0f64;
        for (lo, block, count, sum_sq, sum_w) in parts {
            for (offset, row) in block.chunks_exact(d).enumerate() {
                let y = lo + offset;
                for (z, &value) in row.iter().enumerate() {
                    self.v[z * v + y] = value;
                }
            }
            solved += count;
            rms += sum_sq;
            total += sum_w;
        }
        Some(ResReport {
            cells: cells.len(),
            solved,
            rms: if total > 0.0 {
                (rms / total).sqrt()
            } else {
                0.0
            },
            seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// The largest absolute correction entry.
    pub(crate) fn probe_norm(&self) -> f32 {
        self.v.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    }

    /// One pass over held-out positions: the KN bits, then the corrected bits at each shrinkage
    /// `γ`, where `p ∝ p_KN exp(γ s)`. The KN row is read once per position and reused.
    #[allow(
        clippy::float_cmp,
        reason = "1.0 is the CLI's exact default; the branch records the full-correction normaliser"
    )]
    pub(crate) fn sweep(
        &self,
        docs: &[&[u32]],
        kn: &TokenKn,
        order: usize,
        softmax: &CountSoftmax,
        max_positions: usize,
        gammas: &[f32],
    ) -> Option<ResProbe> {
        let v = self.vocab as usize;
        let d = self.d;
        let k = order.checked_sub(1)?;
        if k == 0 || max_positions == 0 || gammas.is_empty() || softmax.d != d || softmax.k != k {
            return None;
        }
        let (log_u, log_lambda) = softmax.context_logs();
        let mut a = vec![0.0f32; d];
        let mut s = vec![0.0f32; v];
        let mut row = vec![0.0f32; v];
        let mut ctx = KnContext::default();
        let mut kn_total = 0.0f64;
        let mut totals = vec![0.0f64; gammas.len()];
        let mut mean_s = 0.0f64;
        let mut mean_z = 0.0f64;
        let mut n = 0usize;
        'docs: for doc in docs {
            for t in k..doc.len() {
                let context = &doc[t - k..t];
                if !posterior_logs(&log_u, &log_lambda, v, k, d, context, &mut a) {
                    return None;
                }
                ctx.reset();
                for &token in context {
                    ctx.advance(token, order, v as u32);
                }
                for (candidate, slot) in row.iter_mut().enumerate() {
                    *slot = kn.read_at(&ctx, candidate as u32).unwrap_or(0.0) as f32;
                }
                let y = doc[t] as usize;
                let p_observed = f64::from(row[y]);
                if p_observed <= 0.0 {
                    return None;
                }
                s.fill(0.0);
                for (z, &weight) in a.iter().enumerate() {
                    let correction = &self.v[z * v..(z + 1) * v];
                    for (slot, &value) in s.iter_mut().zip(correction) {
                        *slot += weight * value;
                    }
                }
                let s_observed = f64::from(s[y]);
                mean_s += s_observed;
                kn_total += -p_observed.ln() / std::f64::consts::LN_2;
                for (slot, &gamma) in totals.iter_mut().zip(gammas) {
                    let mut z_sum = 0.0f64;
                    for (&p, &value) in row.iter().zip(&s) {
                        if p > 0.0 {
                            z_sum += f64::from(p) * (f64::from(gamma) * f64::from(value)).exp();
                        }
                    }
                    if z_sum <= 0.0 {
                        return None;
                    }
                    *slot += -(p_observed.ln() + f64::from(gamma) * s_observed - z_sum.ln())
                        / std::f64::consts::LN_2;
                    if gamma == 1.0 {
                        mean_z += z_sum.ln();
                    }
                }
                n += 1;
                if n == max_positions {
                    break 'docs;
                }
            }
        }
        if n == 0 {
            return None;
        }
        Some(ResProbe {
            kn: kn_total / n as f64,
            corrected: gammas
                .iter()
                .zip(&totals)
                .map(|(&gamma, &total)| (gamma, total / n as f64))
                .collect(),
            positions: n,
            max_v: self.probe_norm(),
            mean_s: mean_s / n as f64,
            mean_ln_z: mean_z / n as f64,
        })
    }
}

/// One worker's successor range: accumulate its blocks and solve them.
#[allow(clippy::too_many_arguments)]
fn fit_range(
    cells: &[CountCell],
    bits: u32,
    log_u: &[f32],
    log_lambda: &[f32],
    kn: &TokenKn,
    order: usize,
    base: &[f32],
    alpha: f64,
    ridge: f64,
    d: usize,
    lo: usize,
    hi: usize,
    vocab: usize,
) -> (usize, Vec<f32>, usize, f64, f64) {
    let k = order - 1;
    let mask = (1u64 << bits) - 1;
    let span = hi - lo;
    let mut gram = vec![0.0f64; span * d * d];
    let mut rhs = vec![0.0f64; span * d];
    let mut a = vec![0.0f32; d];
    let mut window = vec![0u32; k];
    let mut ctx = KnContext::default();
    let mut sum_sq = 0.0f64;
    let mut sum_w = 0.0f64;
    'cells: for cell in cells {
        let y = cell.successor as usize;
        if y < lo || y >= hi || cell.count == 0 {
            continue;
        }
        for j in 0..k {
            let token = ((cell.context >> (bits * j as u32)) & mask) as u32;
            if token as usize >= vocab {
                continue 'cells;
            }
            // Packed low bits hold the newest token; the posterior reads oldest to newest.
            window[k - 1 - j] = token;
        }
        if !posterior_logs(log_u, log_lambda, vocab, k, d, &window, &mut a) {
            continue;
        }
        ctx.reset();
        for &token in &window {
            ctx.advance(token, order, vocab as u32);
        }
        let Some(p_kn) = kn.read_at(&ctx, y as u32) else {
            continue;
        };
        if p_kn <= 0.0 {
            continue;
        }
        let n = f64::from(cell.count);
        let total = f64::from(cell.total.max(cell.count));
        let p0 = f64::from(base[y]);
        let empirical = (n + alpha * p0) / (total + alpha);
        let residual = empirical.ln() - p_kn.ln();
        let slot = (y - lo) * d * d;
        for i in 0..d {
            let ai = n * f64::from(a[i]);
            if ai == 0.0 {
                continue;
            }
            let row = &mut gram[slot + i * d..slot + (i + 1) * d];
            for (j, entry) in row.iter_mut().enumerate() {
                *entry += ai * f64::from(a[j]);
            }
            rhs[(y - lo) * d + i] += ai * residual;
        }
        sum_sq += n * residual * residual;
        sum_w += n;
    }
    let mut block = vec![0.0f32; span * d];
    let mut solved = 0usize;
    let mut order_buf = vec![0.0f64; d];
    let mut solution = vec![0.0f64; d];
    for offset in 0..span {
        let block_start = offset * d * d;
        let trace: f64 = (0..d).map(|i| gram[block_start + i * d + i]).sum();
        if trace <= 0.0 {
            continue;
        }
        let lambda = ridge * trace / d as f64;
        for i in 0..d {
            gram[block_start + i * d + i] += lambda;
        }
        if !solve_spd(
            &mut gram[block_start..block_start + d * d],
            &rhs[offset * d..(offset + 1) * d],
            d,
            &mut order_buf,
            &mut solution,
        ) {
            continue;
        }
        for (z, &value) in solution.iter().enumerate() {
            block[offset * d + z] = value as f32;
        }
        solved += 1;
        // The Gram is consumed by the solve; zero it for the next read of this block.
        gram[block_start..block_start + d * d].fill(0.0);
    }
    (lo, block, solved, sum_sq, sum_w)
}

/// Solve `A x = b` for a symmetric positive-definite row-major `A` in place, returning `false`
/// when a pivot is not positive. `work` and `out` are length-`d` scratch.
fn solve_spd(a: &mut [f64], b: &[f64], d: usize, work: &mut [f64], out: &mut [f64]) -> bool {
    for j in 0..d {
        let mut pivot = a[j * d + j];
        for k in 0..j {
            pivot -= a[j * d + k] * a[j * d + k];
        }
        if pivot.is_nan() || pivot <= 1e-12 {
            return false;
        }
        let diag = pivot.sqrt();
        a[j * d + j] = diag;
        for i in (j + 1)..d {
            let mut value = a[i * d + j];
            for k in 0..j {
                value -= a[i * d + k] * a[j * d + k];
            }
            a[i * d + j] = value / diag;
        }
    }
    for i in 0..d {
        let mut value = b[i];
        for k in 0..i {
            value -= a[i * d + k] * work[k];
        }
        work[i] = value / a[i * d + i];
    }
    for i in (0..d).rev() {
        let mut value = work[i];
        for k in (i + 1)..d {
            value -= a[k * d + i] * out[k];
        }
        out[i] = value / a[i * d + i];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_correction(vocab: u32, d: usize) -> KnResidual {
        KnResidual::new(vocab, d).unwrap()
    }

    #[test]
    fn new_rejects_empty_dimensions() {
        assert!(KnResidual::new(0, 4).is_none());
        assert!(KnResidual::new(4, 0).is_none());
        assert!(KnResidual::new(4, 4).is_some());
    }

    #[test]
    fn new_starts_at_the_kn_read() {
        let model = identity_correction(4, 3);
        assert_eq!(model.params(), 12);
        assert!(model.v.iter().all(|&value| value == 0.0));
    }

    #[test]
    fn fit_rejects_a_softmax_of_the_wrong_depth() {
        let cells = [CountCell {
            context: 0,
            successor: 1,
            count: 1,
            total: 1,
            target: 0.0,
        }];
        let mut model = identity_correction(4, 2);
        let kn = TokenKn::new(3, 4).unwrap();
        let softmax = CountSoftmax::new(4, 1, 2, 1).unwrap();
        assert!(model
            .fit(&cells, 2, &softmax, &kn, 3, &[0.25; 4], 1.0, 1e-3, 1)
            .is_none());
    }

    #[test]
    fn solve_spd_recovers_a_known_solution() {
        // A = [[2, 1], [1, 2]], x = [1, -1] gives b = [1, -1].
        let mut a = [2.0, 1.0, 1.0, 2.0];
        let b = [1.0, -1.0];
        let mut work = [0.0; 2];
        let mut out = [0.0; 2];
        assert!(solve_spd(&mut a, &b, 2, &mut work, &mut out));
        assert!((out[0] - 1.0).abs() < 1e-12);
        assert!((out[1] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn solve_spd_rejects_a_singular_matrix() {
        let mut a = [1.0, 1.0, 1.0, 1.0];
        let b = [1.0, 1.0];
        let mut work = [0.0; 2];
        let mut out = [0.0; 2];
        assert!(!solve_spd(&mut a, &b, 2, &mut work, &mut out));
    }
}
