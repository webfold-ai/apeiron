//! Low-rank factorization of the count tensor: a log-bilinear expert that shares weights.
//!
//! # Operator
//!
//! The count table carries an independent row per context, so a context it did not observe gets
//! nothing. This expert replaces the row with a bilinear form over token embeddings:
//!
//! ```text
//! logits[y] = b[y] + Σ_{j=0..k-1} E[j][x_{t-1-j}] · V[y]
//! p(y | context) = softmax(logits)
//! ```
//!
//! `E[j]` is the position-specific context embedding, `V` the output embedding and `b` the output
//! bias. A gradient step on one position changes `E[j][x_t]` and `V[y]`, so every context holding
//! `x_t` and every target sharing `V[y]` moves with it. That is the transfer the count table cannot
//! make: `k · vocab · d` context weights stand in for `vocab^k` rows.
//!
//! # Face
//!
//! Each position is a count slice `M_j = E[j] · Vᵀ`, a `vocab × vocab` matrix of rank at most
//! `d`; the logit row for a context is `Σ_j M_j[x_{t-1-j}]`. In the symmetric–skew split
//! `M_j = S_j + A_j`, `S_j` carries co-occurrence energy and `A_j` directed order. The
//! factorization constrains neither: a rank-`d` product can carry a real or a complex spectrum.
//! The softmax maps the signed logits onto the simplex, the `σ < 0` face; the logits stay signed.
//!
//! # Fit
//!
//! Alternating least squares over the live cells of the count tensor, no token stream and no
//! gradient step. The surrogate is weighted least squares on the log-probability target
//! `log((n + alpha) / (total + alpha·vocab))` with weight `n`: holding `V` fixed the model is
//! linear in `E`, and holding `E` fixed it is linear in `V` and `b`, so each block is one
//! `d × d` solve per token. One sweep is five passes over the live cells (`k` positions plus the
//! output), each pass `O(cells · d²)`.
//!
//! # Complexity
//!
//! Fit: `O(iters · cells · (k + 1) · d²)` time and `O(cells + threads · vocab · d²)` space.
//! Query: `O(k · d + vocab · d)` time and `O(vocab)` space.
//!
//! Grade: `model` until a measured run.
#![allow(
    dead_code,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    non_snake_case,
    reason = "the model indexes f32 space by token id and dimension; the casts are exact in the \
              tested domain, the loops name their parallel index, and E/V keep the paper's names"
)]

use std::time::{Duration, Instant};

/// The splitmix64 increment; advancing the state by it and finalizing is the generator.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// A deterministic splitmix64 stream: initialization, shuffles and sampling share the primitive.
#[derive(Clone, Copy)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform draw in `[0, 1)` with 24 bits of mantissa.
    pub(crate) fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// A uniform index below `n`; the modulo bias is below `n / 2^64`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Fisher–Yates over a document order.
fn shuffle(order: &mut [usize], rng: &mut SplitMix64) {
    for i in (1..order.len()).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
}

/// One live `(context, successor)` cell sampled from the count tensor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CountCell {
    /// The packed context, newest symbol in the low `bits`.
    pub(crate) context: u64,
    /// The next token the context was counted with.
    pub(crate) successor: u32,
    /// The pair's count in that context.
    pub(crate) count: u32,
    /// Every counted successor of that context, the row's normalizer.
    pub(crate) total: u32,
    /// The target `log p(successor | context)`, computed from the count read by the caller.
    pub(crate) target: f32,
}

/// The ALS fit's report: the completed sweeps, their weighted RMSE in nats and the wall time.
#[derive(Clone, Debug)]
pub(crate) struct AlsReport {
    pub(crate) iters: usize,
    pub(crate) losses: Vec<f64>,
    pub(crate) seconds: f64,
}

/// The log-probability smoothing of the ALS target; the same add-`alpha` base as the KN unigram.
pub(crate) const ALS_ALPHA: f64 = 0.1;

/// The ridge added to each `d × d` block, relative to its mean diagonal.
const ALS_RIDGE: f64 = 0.1;

/// Per-row normal equations: the upper triangle of `A_x` and the vector `g_x`.
struct Normal {
    dim: usize,
    tri: usize,
    a: Vec<f32>,
    g: Vec<f32>,
    /// The row's total weight; a zero row has no observation and keeps its old vector.
    w: Vec<f32>,
}

impl Normal {
    fn new(dim: usize, rows: usize) -> Self {
        Self {
            dim,
            tri: dim * (dim + 1) / 2,
            a: vec![0.0; rows * dim * (dim + 1) / 2],
            g: vec![0.0; rows * dim],
            w: vec![0.0; rows],
        }
    }

    /// Add `weight · design · designᵀ` and `weight · design · target` to `row`.
    fn add(&mut self, row: usize, weight: f32, design: &[f32], target: f32) {
        let base = row * self.tri;
        let gbase = row * self.dim;
        let mut index = base;
        for i in 0..self.dim {
            let di = design[i];
            self.g[gbase + i] += weight * di * target;
            for j in i..self.dim {
                self.a[index] += weight * di * design[j];
                index += 1;
            }
        }
        self.w[row] += weight;
    }

    fn merge(&mut self, other: &Self) {
        for (dst, src) in self.a.iter_mut().zip(&other.a) {
            *dst += *src;
        }
        for (dst, src) in self.g.iter_mut().zip(&other.g) {
            *dst += *src;
        }
        for (dst, src) in self.w.iter_mut().zip(&other.w) {
            *dst += *src;
        }
    }

    /// The mean diagonal over the rows that hold an observation.
    fn diagonal_scale(&self) -> f64 {
        let mut total = 0.0f64;
        let mut rows = 0usize;
        for row in 0..self.w.len() {
            if self.w[row] <= 0.0 {
                continue;
            }
            let mut diagonal = 0.0f64;
            for i in 0..self.dim {
                let offset = i * self.dim - i * i.saturating_sub(1) / 2;
                diagonal += f64::from(self.a[row * self.tri + offset]);
            }
            total += diagonal;
            rows += 1;
        }
        if rows == 0 {
            0.0
        } else {
            total / (rows * self.dim) as f64
        }
    }

    /// Solve `(A_row + ridge·I) x = g_row` in `f64` and write `x` into `out`.
    ///
    /// Returns `false` when the block is not positive definite; the caller keeps the old vector.
    fn solve(&self, row: usize, out: &mut [f32], ridge: f64) -> bool {
        let dim = self.dim;
        let mut m = vec![0.0f64; dim * dim];
        let mut index = row * self.tri;
        for i in 0..dim {
            for j in i..dim {
                let value = f64::from(self.a[index]);
                m[i * dim + j] = value;
                m[j * dim + i] = value;
                index += 1;
            }
        }
        for i in 0..dim {
            m[i * dim + i] += ridge;
        }
        // In-place Cholesky: `m` holds `L` below the diagonal after this loop.
        for i in 0..dim {
            for j in 0..=i {
                let mut sum = m[i * dim + j];
                for p in 0..j {
                    sum -= m[i * dim + p] * m[j * dim + p];
                }
                if i == j {
                    if sum <= 1e-12 {
                        return false;
                    }
                    m[i * dim + j] = sum.sqrt();
                } else {
                    m[i * dim + j] = sum / m[j * dim + j];
                }
            }
        }
        let mut y = vec![0.0f64; dim];
        for i in 0..dim {
            let mut sum = f64::from(self.g[row * dim + i]);
            for p in 0..i {
                sum -= m[i * dim + p] * y[p];
            }
            y[i] = sum / m[i * dim + i];
        }
        for i in (0..dim).rev() {
            let mut sum = y[i];
            for p in i + 1..dim {
                sum -= m[p * dim + i] * f64::from(out[p]);
            }
            out[i] = (sum / m[i * dim + i]) as f32;
        }
        true
    }
}

/// The log-bilinear expert: `k` position embeddings, one output embedding and one bias.
#[derive(Clone, Debug)]
pub(crate) struct LowRank {
    /// Vocabulary size; every token id is below it.
    pub(crate) vocab: u32,
    /// Context length, in tokens.
    pub(crate) k: usize,
    /// Embedding width.
    pub(crate) d: usize,
    /// `k · vocab · d` position embeddings, `E[j][x]` at `(j · vocab + x) · d`.
    pub(crate) E: Vec<f32>,
    /// `vocab · d` output embeddings, `V[y]` at `y · d`.
    pub(crate) V: Vec<f32>,
    /// `vocab` output biases.
    pub(crate) b: Vec<f32>,
}

impl LowRank {
    /// A deterministic initialization: `E = 0`, `V` uniform with unit RMS and `b` uniform.
    ///
    /// Returns `None` when `vocab`, `k` or `d` is zero, or when the parameter count overflows
    /// `usize`. Total over its stated domain.
    pub(crate) fn new(vocab: u32, k: usize, d: usize, seed: u64) -> Option<Self> {
        if vocab == 0 || k == 0 || d == 0 {
            return None;
        }
        let v = vocab as usize;
        let e_len = v.checked_mul(d)?.checked_mul(k)?;
        let v_len = v.checked_mul(d)?;
        let scale = 3.0f32.sqrt();
        let mut rng = SplitMix64::new(seed);
        let mut draw = || (2.0 * rng.unit() - 1.0) * scale;
        let E = vec![0.0; e_len];
        let V = (0..v_len).map(|_| draw()).collect();
        Some(Self {
            vocab,
            k,
            d,
            E,
            V,
            // The bias starts at the uniform log-probability, so an output with no fitted row
            // reads as uniform instead of as probability one.
            b: vec![uniform_log(v); v],
        })
    }

    /// The context sum `s = Σ_j E[j][x]` for `window` oldest to newest, at most `k` tokens.
    ///
    /// Returns `false` on an out-of-vocabulary token.
    fn embed(&self, window: &[u32], s: &mut [f32]) -> bool {
        let v = self.vocab as usize;
        let d = self.d;
        if window.len() > self.k || s.len() < d {
            return false;
        }
        s[..d].fill(0.0);
        for j in 0..window.len() {
            let tok = window[window.len() - 1 - j] as usize;
            if tok >= v {
                return false;
            }
            let base = (j * v + tok) * d;
            for i in 0..d {
                s[i] += self.E[base + i];
            }
        }
        true
    }

    /// `logits = b + V · s`, into a caller-owned buffer of at least `vocab` words.
    fn score(&self, s: &[f32], logits: &mut [f32]) {
        let v = self.vocab as usize;
        let d = self.d;
        for y in 0..v {
            let row = &self.V[y * d..(y + 1) * d];
            let mut z = self.b[y];
            for i in 0..d {
                z += s[i] * row[i];
            }
            logits[y] = z;
        }
    }

    /// Mean bits per scored token over up to `max_tokens` positions, first `k` of a document skipped.
    ///
    /// Returns `None` when no document has a scorable position or a scored position holds an
    /// out-of-vocabulary token. Total over its stated domain.
    pub(crate) fn bits(&self, docs: &[&[u32]], max_tokens: usize) -> Option<f64> {
        let v = self.vocab as usize;
        if v == 0 || self.k == 0 || self.d == 0 || max_tokens == 0 {
            return None;
        }
        let mut logits = vec![0.0f32; v];
        let mut s = vec![0.0f32; self.d];
        let mut total = 0.0f64;
        let mut n = 0usize;
        'docs: for doc in docs {
            for t in self.k..doc.len() {
                let target = doc[t] as usize;
                if target >= v || !self.embed(&doc[t - self.k..t], &mut s) {
                    return None;
                }
                self.score(&s, &mut logits);
                let lse = log_sum_exp(&logits);
                total += (lse - f64::from(logits[target])) / std::f64::consts::LN_2;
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

    /// `p(y | context)`, using the last at most `k` tokens of `context` oldest to newest.
    ///
    /// Returns `None` on an out-of-vocabulary context token or target. Total over its stated
    /// domain.
    pub(crate) fn prob(&self, context: &[u32], y: u32) -> Option<f64> {
        let mut logits = vec![0.0f32; self.vocab as usize];
        let mut s = vec![0.0f32; self.d];
        self.prob_with(context, y, &mut logits, &mut s)
    }

    /// [`Self::prob`] with caller-owned buffers, so a val pass does not allocate per token.
    ///
    /// `logits` must hold `vocab` slots and `s` must hold `d`; a wrong length returns `None`
    /// rather than panicking.
    pub(crate) fn prob_with(
        &self,
        context: &[u32],
        y: u32,
        logits: &mut [f32],
        s: &mut [f32],
    ) -> Option<f64> {
        let v = self.vocab as usize;
        if v == 0 || self.d == 0 || self.k == 0 || y as usize >= v {
            return None;
        }
        if logits.len() != v || s.len() != self.d {
            return None;
        }
        let take = context.len().min(self.k);
        let window = &context[context.len() - take..];
        s.fill(0.0);
        if !self.embed(window, s) {
            return None;
        }
        self.score(s, logits);
        let lse = log_sum_exp(logits);
        Some((f64::from(logits[y as usize]) - lse).exp())
    }

    /// The raw read of one row, for a diagnostic: `(log-sum-exp, logit[y], max logit, min logit)`.
    pub(crate) fn probe_logits(&self, context: &[u32], y: u32) -> Option<(f64, f64, f64, f64)> {
        let v = self.vocab as usize;
        if y as usize >= v || context.len() < self.k {
            return None;
        }
        let mut logits = vec![0.0f32; v];
        let mut s = vec![0.0f32; self.d];
        let window = &context[context.len() - self.k..];
        s.fill(0.0);
        if !self.embed(window, &mut s) {
            return None;
        }
        self.score(&s, &mut logits);
        let lse = log_sum_exp(&logits);
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min = logits.iter().copied().fold(f32::INFINITY, f32::min);
        Some((
            lse,
            f64::from(logits[y as usize]),
            f64::from(max),
            f64::from(min),
        ))
    }

    /// The largest absolute entry in each parameter block: `(E, V, b)`.
    pub(crate) fn probe_norms(&self) -> (f32, f32, f32) {
        let max = |values: &[f32]| values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        (max(&self.E), max(&self.V), max(&self.b))
    }

    /// The full next-token distribution at `context`, into `out` and a reused `s` buffer.
    ///
    /// Generation needs every candidate at once; the val pass needs one target per token and uses
    /// [`Self::prob_with`] instead. Returns `false` on an out-of-vocabulary context token or a
    /// buffer of the wrong length.
    pub(crate) fn distribution(&self, context: &[u32], out: &mut [f32], s: &mut [f32]) -> bool {
        let v = self.vocab as usize;
        let d = self.d;
        if v == 0 || d == 0 || self.k == 0 || out.len() != v || s.len() != d {
            return false;
        }
        let take = context.len().min(self.k);
        let window = &context[context.len() - take..];
        s.fill(0.0);
        if !self.embed(window, s) {
            return false;
        }
        self.score(s, out);
        let max = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for value in out.iter_mut() {
            *value = (*value - max).exp();
            sum += *value;
        }
        if sum <= 0.0 {
            return false;
        }
        for value in out.iter_mut() {
            *value /= sum;
        }
        true
    }

    /// `k · vocab · d + vocab · d + vocab`, saturating at `usize::MAX`.
    pub(crate) fn params(&self) -> usize {
        let v = self.vocab as usize;
        self.k
            .saturating_mul(v)
            .saturating_mul(self.d)
            .saturating_add(v.saturating_mul(self.d))
            .saturating_add(v)
    }

    /// Replace the output bias with a caller-computed log-probability row.
    ///
    /// The count tensor supplies the smoothed unigram, so the bias is a count, not a fitted
    /// parameter. Returns `false` on a wrong length or a non-finite entry.
    pub(crate) fn set_bias(&mut self, bias: &[f32]) -> bool {
        if bias.len() != self.vocab as usize || bias.iter().any(|value| !value.is_finite()) {
            return false;
        }
        self.b.copy_from_slice(bias);
        true
    }

    /// The `f32` byte size of [`Self::params`], saturating at `usize::MAX`.
    pub(crate) fn bytes(&self) -> usize {
        self.params().saturating_mul(std::mem::size_of::<f32>())
    }

    /// Fit `E`, `V` and `b` by alternating least squares over `cells`.
    ///
    /// One sweep updates every position block and then the output block. The budget is checked
    /// between sweeps against the previous sweep's duration, so a completed fit does not start a
    /// sweep it cannot finish in roughly the remaining time. Returns `None` on an empty cell set,
    /// a bit width outside `1..32`, or a worker that cannot join; the model is unchanged only in
    /// the first two cases.
    pub(crate) fn fit_als(
        &mut self,
        cells: &[CountCell],
        bits: u32,
        max_iters: usize,
        budget: Duration,
        threads: usize,
    ) -> Option<AlsReport> {
        if cells.is_empty() || max_iters == 0 || threads == 0 || bits == 0 || bits >= 32 {
            return None;
        }
        let mask = (1u64 << bits) - 1;
        let started = Instant::now();
        let mut losses = Vec::new();
        let mut iters = 0usize;
        let mut last = 0.0f64;
        for _ in 0..max_iters {
            let elapsed = started.elapsed().as_secs_f64();
            if elapsed >= budget.as_secs_f64()
                || (iters > 0 && elapsed + last > budget.as_secs_f64())
            {
                break;
            }
            let iter_started = Instant::now();
            for j in 0..self.k {
                if !self.solve_position(cells, bits, mask, j, threads) {
                    return None;
                }
            }
            losses.push(self.solve_output(cells, bits, mask, threads));
            self.rebalance();
            iters += 1;
            last = iter_started.elapsed().as_secs_f64();
        }
        Some(AlsReport {
            iters,
            losses,
            seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// Split a common scale between `E` and `V`, which leaves every logit unchanged.
    ///
    /// The bilinear form is invariant under `E -> E/c`, `V -> cV`. Without the split the first
    /// position solve can make `E` large and `V` small by the same factor, and the ridge, which is
    /// relative to the observed energy, then no longer constrains the next solve.
    fn rebalance(&mut self) {
        let rms = |values: &[f32]| {
            if values.is_empty() {
                return 0.0f64;
            }
            let sum: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            (sum / values.len() as f64).sqrt()
        };
        let e = rms(&self.E);
        let v = rms(&self.V);
        if e > 0.0 && v > 0.0 {
            let factor = (e / v).sqrt();
            for value in &mut self.E {
                *value /= factor as f32;
            }
            for value in &mut self.V {
                *value *= factor as f32;
            }
        }
    }

    /// One position block: solve every `E[j][x]` with the other positions and `V`, `b` fixed.
    fn solve_position(
        &mut self,
        cells: &[CountCell],
        bits: u32,
        mask: u64,
        j: usize,
        threads: usize,
    ) -> bool {
        let v = self.vocab as usize;
        let d = self.d;
        let k = self.k;
        let chunks = chunks_of(cells, threads);
        let parts: Vec<Normal> = {
            let view = FitView {
                e: &self.E,
                v: &self.V,
                b: &self.b,
                vocab: v,
                k,
                d,
                bits,
                mask,
            };
            std::thread::scope(|scope| {
                let handles: Vec<_> = chunks
                    .iter()
                    .map(|chunk| scope.spawn(move || position_normal(chunk, &view, j)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("ALS worker panicked"))
                    .collect()
            })
        };
        let mut parts = parts.into_iter();
        let Some(mut total) = parts.next() else {
            return false;
        };
        for part in parts {
            total.merge(&part);
        }
        let start = j * v * d;
        let mut fresh = self.E[start..start + v * d].to_vec();
        let ridge = ALS_RIDGE * total.diagonal_scale().max(1e-12) + 1e-9;
        for token in 0..v {
            if total.w[token] >= d as f32 {
                let _ = total.solve(token, &mut fresh[token * d..(token + 1) * d], ridge);
            } else {
                fresh[token * d..(token + 1) * d].fill(0.0);
            }
        }
        self.E[start..start + v * d].copy_from_slice(&fresh);
        true
    }

    /// The output block: solve every `V[y]` and `b[y]` with `E` fixed; return the weighted RMSE
    /// entering the solve, in nats.
    fn solve_output(&mut self, cells: &[CountCell], bits: u32, mask: u64, threads: usize) -> f64 {
        let v = self.vocab as usize;
        let d = self.d;
        let k = self.k;
        let chunks = chunks_of(cells, threads);
        let parts: Vec<(Normal, f64, f64)> = {
            let view = FitView {
                e: &self.E,
                v: &self.V,
                b: &self.b,
                vocab: v,
                k,
                d,
                bits,
                mask,
            };
            std::thread::scope(|scope| {
                let handles: Vec<_> = chunks
                    .iter()
                    .map(|chunk| scope.spawn(move || output_normal(chunk, &view)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("ALS worker panicked"))
                    .collect()
            })
        };
        let mut parts = parts.into_iter();
        let Some((mut total, mut sse, mut weight)) = parts.next() else {
            return f64::NAN;
        };
        for (part, part_sse, part_weight) in parts {
            total.merge(&part);
            sse += part_sse;
            weight += part_weight;
        }
        let mut fresh_v = self.V.clone();
        let mut row = vec![0.0f32; d];
        let ridge = ALS_RIDGE * total.diagonal_scale().max(1e-12) + 1e-9;
        for y in 0..v {
            if total.w[y] >= d as f32 {
                if total.solve(y, &mut row, ridge) {
                    fresh_v[y * d..(y + 1) * d].copy_from_slice(&row[..d]);
                }
            } else {
                // One observation cannot identify `d` output weights; back off to the unigram.
                fresh_v[y * d..(y + 1) * d].fill(0.0);
            }
        }
        self.V = fresh_v;
        (sse / weight.max(1e-12)).sqrt()
    }
}

/// The frozen parameters one sweep reads.
#[derive(Clone, Copy)]
struct FitView<'a> {
    e: &'a [f32],
    v: &'a [f32],
    b: &'a [f32],
    vocab: usize,
    k: usize,
    d: usize,
    bits: u32,
    mask: u64,
}

fn chunks_of(cells: &[CountCell], threads: usize) -> Vec<&[CountCell]> {
    let step = cells.len().div_ceil(threads.max(1)).max(1);
    cells.chunks(step).collect()
}

/// Decode the context token at `offset` back from the newest symbol.
fn decode_context(cell: &CountCell, view: &FitView, offset: usize) -> Option<usize> {
    let token = ((cell.context >> (view.bits * offset as u32)) & view.mask) as usize;
    (token < view.vocab).then_some(token)
}

/// `s = Σ_j E[j][x_j]` for one context.
fn embed_cell(cell: &CountCell, view: &FitView, s: &mut [f32]) -> bool {
    s[..view.d].fill(0.0);
    for offset in 0..view.k {
        let Some(token) = decode_context(cell, view, offset) else {
            return false;
        };
        let base = (offset * view.vocab + token) * view.d;
        for i in 0..view.d {
            s[i] += view.e[base + i];
        }
    }
    true
}

/// The uniform log-probability the bias is centred on.
fn uniform_log(vocab: usize) -> f32 {
    -(vocab as f32).ln()
}

/// The cell's target, the count read's log-probability at this context and successor.
fn log_target(cell: &CountCell) -> f32 {
    cell.target
}

/// The position block's normal equations: the residual excludes the row being solved.
fn position_normal(cells: &[CountCell], view: &FitView, j: usize) -> Normal {
    let d = view.d;
    let vocab = view.vocab;
    let mut normal = Normal::new(d, vocab);
    let mut s = vec![0.0f32; d];
    for cell in cells {
        let y = cell.successor as usize;
        if y >= vocab || cell.count == 0 || !embed_cell(cell, view, &mut s) {
            continue;
        }
        let Some(token) = decode_context(cell, view, j) else {
            continue;
        };
        let row = &view.v[y * d..(y + 1) * d];
        let own_base = (j * vocab + token) * d;
        let mut dot = 0.0f32;
        let mut own = 0.0f32;
        for i in 0..d {
            dot += s[i] * row[i];
            own += view.e[own_base + i] * row[i];
        }
        let target = log_target(cell);
        normal.add(
            token,
            cell.count as f32,
            row,
            target - (view.b[y] + dot - own),
        );
    }
    normal
}

/// The output block's normal equations over `[s, 1]`, plus the weighted squared error entering it.
fn output_normal(cells: &[CountCell], view: &FitView) -> (Normal, f64, f64) {
    let d = view.d;
    let vocab = view.vocab;
    let mut normal = Normal::new(d, vocab);
    let mut s = vec![0.0f32; d];
    let mut sse = 0.0f64;
    let mut weight = 0.0f64;
    for cell in cells {
        let y = cell.successor as usize;
        if y >= vocab || cell.count == 0 || !embed_cell(cell, view, &mut s) {
            continue;
        }
        let row = &view.v[y * d..(y + 1) * d];
        let mut dot = 0.0f32;
        for i in 0..d {
            dot += s[i] * row[i];
        }
        let target = log_target(cell) - view.b[y];
        let residual = target - dot;
        normal.add(y, cell.count as f32, &s, target);
        let n = f64::from(cell.count);
        sse += n * f64::from(residual) * f64::from(residual);
        weight += n;
    }
    (normal, sse, weight)
}

/// The stable log-sum-exp of a nonempty logit row, accumulated in `f64`.
fn log_sum_exp(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for &z in logits {
        sum += (f64::from(z) - f64::from(max)).exp();
    }
    f64::from(max) + sum.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cyclic(len: usize, vocab: u32) -> Vec<u32> {
        let mut x = vec![0u32; len];
        if len > 0 {
            x[0] = 1 % vocab;
        }
        if len > 1 {
            x[1] = 2 % vocab;
        }
        for t in 2..len {
            x[t] = (x[t - 1] + x[t - 2]) % vocab;
        }
        x
    }

    fn uniform(rng: &mut SplitMix64, docs: usize, len: usize, vocab: u32) -> Vec<Vec<u32>> {
        (0..docs)
            .map(|_| {
                (0..len)
                    .map(|_| (rng.next_u64() % u64::from(vocab)) as u32)
                    .collect()
            })
            .collect()
    }

    fn as_refs(docs: &[Vec<u32>]) -> Vec<&[u32]> {
        docs.iter().map(Vec::as_slice).collect()
    }

    fn unigram_bits(tokens: &[u32], k: usize) -> f64 {
        let v = 8usize;
        let mut count = vec![0usize; v];
        for &y in &tokens[k..] {
            count[y as usize] += 1;
        }
        let n = (tokens.len() - k) as f64;
        let bits: f64 = tokens[k..]
            .iter()
            .map(|&y| -(count[y as usize] as f64 / n).log2())
            .sum();
        bits / n
    }

    #[test]
    fn probability_sums_to_one() {
        let model = LowRank::new(8, 4, 5, 42).unwrap();
        let context = [3, 1, 4, 1, 5, 7, 2, 6];
        let total: f64 = (0..8).map(|y| model.prob(&context, y).unwrap()).sum();
        assert!((total - 1.0).abs() < 1e-6, "{total}");
        assert!(model.prob(&[8], 1).is_none());
        assert!(model.prob(&[1], 8).is_none());
        assert!(model.prob(&[], 3).is_some());
    }

    #[test]
    fn parameter_count_matches_the_formula() {
        let model = LowRank::new(17, 3, 5, 1).unwrap();
        assert_eq!(model.params(), 3 * 17 * 5 + 17 * 5 + 17);
        assert_eq!(model.bytes(), model.params() * std::mem::size_of::<f32>());
    }

    #[test]
    fn new_rejects_empty_dimensions() {
        assert!(LowRank::new(0, 4, 8, 1).is_none());
        assert!(LowRank::new(8, 0, 8, 1).is_none());
        assert!(LowRank::new(8, 4, 0, 1).is_none());
        assert!(LowRank::new(8, 4, 8, 1).is_some());
    }

    #[test]
    fn als_learns_a_deterministic_bigram_tensor() {
        let vocab = 4usize;
        let mut counts = [[0u32; 4]; 4];
        for x in 0..vocab {
            for y in 0..vocab {
                counts[x][y] = if y == (x + 1) % vocab { 10 } else { 1 };
            }
        }
        let mut cells = Vec::new();
        for x in 0..vocab {
            let total: u32 = counts[x].iter().sum();
            for y in 0..vocab {
                if counts[x][y] > 0 {
                    cells.push(CountCell {
                        context: x as u64,
                        successor: y as u32,
                        count: counts[x][y],
                        total,
                        target: ((counts[x][y] as f64 + 0.1) / (f64::from(total) + 0.4)).ln()
                            as f32,
                    });
                }
            }
        }
        let mut model = LowRank::new(vocab as u32, 1, 3, 7).unwrap();
        let report = model
            .fit_als(&cells, 3, 20, Duration::from_secs(5), 2)
            .unwrap();
        assert!(report.iters >= 2, "{report:?}");
        for x in 0..vocab {
            let p = model.prob(&[x as u32], ((x + 1) % vocab) as u32).unwrap();
            assert!(p > 0.5, "p({x}) = {p}, {report:?}");
        }
    }

    #[test]
    fn als_never_starts_past_the_budget() {
        let cells = [CountCell {
            context: 0,
            successor: 1,
            count: 1,
            total: 2,
            target: (1.1f32 / 2.2).ln(),
        }];
        let mut model = LowRank::new(2, 1, 2, 1).unwrap();
        let report = model.fit_als(&cells, 1, 4, Duration::ZERO, 1).unwrap();
        assert_eq!(report.iters, 0);
    }
}
