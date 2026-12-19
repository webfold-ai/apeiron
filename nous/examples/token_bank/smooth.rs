//! T2: the smooth readout `q` from bigram PPMI vectors and an elliptic state.
//!
//! # The read
//!
//! The twelve count experts are exact addresses: each one reads a table keyed by the context, so
//! a token whose context has never occurred gets only the backoff. The smooth readout pools
//! *similar* contexts instead: a feature `phi(x_{<t})` from the bigram spectrum and a decaying
//! complex state, and a closed-form shared-covariance softmax over the full alphabet.
//!
//! ```text
//! u(x)    = rank-DIMS left singular vectors of the bigram PPMI
//! z_t(j)  = lambda_j z_{t-1}(j) + u(x_t),  lambda_j = rho_j exp(i omega_j)
//! phi_t   = [u(x_{t-1}), ..., u(x_{t-4}); Re z_{t-1}(1..6); Im z_{t-1}(1..6)]
//! mu_y    = (S_y + kappa mu_bar) / (n_y + kappa),   S_y = sum_t [y_t = y] phi_t
//! Sigma   = C / |C| - sum_y pi_y mu_y mu_y^T + gamma I
//! q(y|x)  = softmax_y(tau (Sigma^{-1} mu_y . phi + log pi_y - mu_y^T Sigma^{-1} mu_y / 2))
//! ```
//!
//! Every statistic is a sum, so the fit is one pass over the training stream plus a 512 x 512
//! solve; there is no gradient and no schedule. `q` is a proper distribution over the full
//! alphabet, so it enters the pool as one more expert and the pool's normaliser stays exact.
//!
//! # Causality
//!
//! The feature at position `t` is built from `x_{<t}`: the state is advanced *after* the target is
//! scored, and the lag ring holds only earlier tokens. The document boundary resets the state and
//! the ring, so no token sees a previous document.
//!
//! # Deviations from the design
//!
//! The design's `s(x)` is a separate ±8-window SVD over a 200M-token slice; this module uses the
//! bigram vector `u(x)` for both `u` and `s`, the substitution the receipt records. The design
//! asks for rank-64 `u` and `s` but a `4 x 32 + 6 x 2 x 32 = 512` feature; the randomized range
//! finder runs at rank `RANK` and keeps the leading 32 directions per block. The design lists five
//! moduli and six states in `phi`; this module uses six states and extends the rates to
//! `1 - 2^-13`. The covariance `C` is estimated on a 5M-token stride, not 100M, because `C` is a
//! dense 512² outer product and 100M tokens is a 30-minute pass on the box by itself. Each state's
//! input is scaled by `sqrt(1 - rho²)`, so the slowest state has unit stationary variance instead
//! of a gain of 8192; the readout's weights can absorb any per-dimension scale, but the covariance
//! ridge cannot, and without the scaling the six slow directions dominate the inverse. The
//! design's `tau` is not a separate scalar: `q` enters the pool as an expert, so its pool weight
//! is the temperature.
//!
//! # Complexity
//!
//! The bigram fold is `O(fit tokens)` time and `O(distinct pairs)` space. The SVD is
//! `O(pairs · RANK)` time and `O(vocab · RANK)` space. The statistics pass is
//! `O(tokens · PHI)` time and `O(vocab · PHI + PHI²)` space per worker. A readout row is
//! `O(vocab · PHI)` time and `O(vocab)` space.

use crate::*;

/// The used rank of the bigram spectrum; the design's 4 x 32 + 6 x 2 x 32 feature shape.
const DIMS: usize = 32;

/// The lag ring's length.
const LAGS: usize = 4;

/// The number of complex decay states.
const STATES: usize = 6;

/// `4 · DIMS + 6 · 2 · DIMS`.
pub(crate) const PHI: usize = LAGS * DIMS + STATES * 2 * DIMS;

/// The randomized range finder's oversampling.
const OVERSAMPLE: usize = 16;

/// The range finder's width, `DIMS + OVERSAMPLE`.
const RANK: usize = DIMS + OVERSAMPLE;

/// The shrinkage of a token's mean feature toward the global mean.
const KAPPA: f32 = 10.0;

/// The covariance ridge, as a fraction of the mean feature variance.
const GAMMA: f32 = 1e-3;

/// The number of tokens the covariance is estimated on.
const C_TOKENS: u64 = 5_000_000;

/// The complex decay of the six elliptic states.
///
/// The modulus is recency and the phase is offset (design §4.2): six phases evenly spaced around
/// the circle and the first state real. The rates span `1 - 2^-3` to `1 - 2^-13`.
fn decay(j: usize) -> (f32, f32) {
    let rho = 1.0 - 2.0f32.powi(-(i32::try_from(2 * j + 3).expect("six states fit the exponent")));
    let omega = std::f32::consts::TAU * j as f32 / STATES as f32;
    (rho * omega.cos(), rho * omega.sin())
}

/// The causal feature state at one position: the four previous token vectors and the six complex
/// decay sums. `feature` reads the prefix; `push` consumes the token that follows it.
#[derive(Clone)]
pub(crate) struct SmoothState {
    lags: [[f32; DIMS]; LAGS],
    re: [[f32; DIMS]; STATES],
    im: [[f32; DIMS]; STATES],
}

impl Default for SmoothState {
    fn default() -> Self {
        Self {
            lags: [[0.0; DIMS]; LAGS],
            re: [[0.0; DIMS]; STATES],
            im: [[0.0; DIMS]; STATES],
        }
    }
}

impl SmoothState {
    /// Zero the prefix state at a document boundary.
    pub(crate) fn reset(&mut self) {
        self.lags = [[0.0; DIMS]; LAGS];
        self.re = [[0.0; DIMS]; STATES];
        self.im = [[0.0; DIMS]; STATES];
    }

    /// Write the feature of the prefix seen so far. The target is not an input.
    pub(crate) fn feature(&self, phi: &mut [f32]) {
        for (lag, row) in self.lags.iter().enumerate() {
            phi[lag * DIMS..(lag + 1) * DIMS].copy_from_slice(row);
        }
        let base = LAGS * DIMS;
        for j in 0..STATES {
            let at = base + j * 2 * DIMS;
            phi[at..at + DIMS].copy_from_slice(&self.re[j]);
            phi[at + DIMS..at + 2 * DIMS].copy_from_slice(&self.im[j]);
        }
    }

    /// Consume one token vector: shift the lag ring and advance the six states.
    ///
    /// The input is scaled by `sqrt(1 - rho^2)` per state so a stationary unit-variance input
    /// gives a unit-variance state; without it the slowest state carries a gain of 8192 and the
    /// shared covariance is dominated by six directions.
    pub(crate) fn push(&mut self, u: &[f32]) {
        for lag in (1..LAGS).rev() {
            self.lags[lag] = self.lags[lag - 1];
        }
        self.lags[0].copy_from_slice(u);
        for j in 0..STATES {
            let (lr, li) = decay(j);
            let rho = lr.hypot(li);
            let gain = (1.0 - rho * rho).sqrt();
            for d in 0..DIMS {
                let zr = self.re[j][d];
                let zi = self.im[j][d];
                self.re[j][d] = lr * zr - li * zi + gain * u[d];
                self.im[j][d] = lr * zi + li * zr;
            }
        }
    }
}

/// The fitted smooth readout: the bigram vectors, the discriminant weights and the bias.
pub(crate) struct SmoothRead {
    /// `vocab × DIMS`, row `y` is `u(y)`.
    u: Vec<f32>,
    /// `vocab × PHI`, row `y` is `Sigma^{-1} mu_y`.
    w: Vec<f32>,
    /// `vocab`, `log pi_y - mu_y^T Sigma^{-1} mu_y / 2`.
    b: Vec<f32>,
}

impl SmoothRead {
    /// The token vector, for the state's `push`.
    pub(crate) fn token(&self, token: u32) -> &[f32] {
        let at = token as usize * DIMS;
        &self.u[at..at + DIMS]
    }

    /// The log row `log q(y | phi)` over the full alphabet, in place.
    ///
    /// # Complexity
    ///
    /// `O(vocab · PHI)` time and no allocation.
    pub(crate) fn row(&self, phi: &[f32], out: &mut [f32]) {
        for (y, value) in out.iter_mut().enumerate() {
            let row = &self.w[y * PHI..(y + 1) * PHI];
            let mut acc = 0.0f32;
            for d in 0..PHI {
                acc += row[d] * phi[d];
            }
            *value = self.b[y] + acc;
        }
        let mut max = f32::NEG_INFINITY;
        for &value in out.iter() {
            if value > max {
                max = value;
            }
        }
        let mut z = 0.0f32;
        for &value in out.iter() {
            z += (value - max).exp();
        }
        let lse = max + z.ln();
        for value in out.iter_mut() {
            *value -= lse;
        }
    }
}

/// Fit the T2 readout on the training stream.
///
/// # Complexity
///
/// `O(fit tokens · PHI + pairs · RANK + vocab · PHI²)` time and
/// `O(vocab · PHI + pairs)` space, with the bigram table and the per-worker statistics the
/// dominant terms.
pub(crate) fn fit_smooth(
    fit: &[u32],
    fit_ranges: &[(usize, usize)],
    vocab: usize,
    threads: usize,
) -> Result<SmoothRead, String> {
    let started = Instant::now();
    let docs: Vec<&[u32]> = fit_ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let mut bigram = TokenKn::with_shards(
        2,
        u32::try_from(vocab).map_err(|_| "the alphabet does not fit the fold")?,
        nous::token_kn::DEFAULT_ALPHA,
        nous::token_kn::DEFAULT_DISCOUNT,
        threads,
    )
    .ok_or("the bigram fold is outside its domain")?;
    bigram
        .fit_parallel(&docs, threads)
        .ok_or("the bigram fold failed")?;
    let bigram_wall = started.elapsed().as_secs_f64();
    let u = ppmi_svd(&bigram, threads)?;
    let svd_wall = started.elapsed().as_secs_f64() - bigram_wall;
    drop(bigram);
    println!("smooth: bigram fold {bigram_wall:.1}s, PPMI rank {DIMS} SVD {svd_wall:.1}s");

    let stats_started = Instant::now();
    let (s_y, n_y, second) = accumulate(&u, fit, fit_ranges, threads)?;
    let stats_wall = stats_started.elapsed().as_secs_f64();
    let readout_started = Instant::now();
    let (w, b) = readout(&s_y, &n_y, &second, vocab)?;
    let readout_wall = readout_started.elapsed().as_secs_f64();
    println!(
        "smooth: statistics {stats_wall:.1}s on {} tokens (C on {}), readout {readout_wall:.1}s, \
         total {:.1}s",
        n_y.iter().sum::<u64>(),
        second.tokens,
        started.elapsed().as_secs_f64()
    );
    Ok(SmoothRead { u, w, b })
}

/// The second moment of the feature, summed over a stride of the training stream.
struct Second {
    sum: Vec<f32>,
    tokens: u64,
}

/// Accumulate `S_y`, `n_y` and the feature second moment.
///
/// Each worker keeps its own dense statistics and the parts are summed once. The state resets at
/// every document range, so the feature at the first token of a document is the zero vector.
fn accumulate(
    u: &[f32],
    fit: &[u32],
    ranges: &[(usize, usize)],
    threads: usize,
) -> Result<(Vec<f32>, Vec<u64>, Second), String> {
    let vocab = u.len() / DIMS;
    let total_tokens: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let stride = (total_tokens / C_TOKENS).max(1);
    let (bounds, bases) = split_ranges(ranges, threads);
    let parts: Vec<(Vec<f32>, Vec<u64>, Second)> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &ranges[pair[0]..pair[1]];
                scope.spawn(move || {
                    let mut s_y = vec![0.0f32; vocab * PHI];
                    let mut n_y = vec![0u64; vocab];
                    let mut second = Second {
                        sum: vec![0.0f32; PHI * PHI],
                        tokens: 0,
                    };
                    let mut state = SmoothState::default();
                    let mut phi = vec![0.0f32; PHI];
                    let mut index = base;
                    for &(a, b) in slice {
                        state.reset();
                        for &y in &fit[a..b] {
                            state.feature(&mut phi);
                            let token = y as usize;
                            let row = &mut s_y[token * PHI..(token + 1) * PHI];
                            for (value, &feature) in row.iter_mut().zip(&phi) {
                                *value += feature;
                            }
                            n_y[token] += 1;
                            if index.is_multiple_of(stride) && second.tokens < C_TOKENS {
                                let matrix = &mut second.sum;
                                for i in 0..PHI {
                                    let left = phi[i];
                                    if left == 0.0 {
                                        continue;
                                    }
                                    for j in 0..=i {
                                        matrix[i * PHI + j] += left * phi[j];
                                    }
                                }
                                second.tokens += 1;
                            }
                            index += 1;
                            state.push(&u[token * DIMS..(token + 1) * DIMS]);
                        }
                    }
                    (s_y, n_y, second)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("smooth statistics worker"))
            .collect()
    });
    let mut s_y = vec![0.0f32; vocab * PHI];
    let mut n_y = vec![0u64; vocab];
    let mut second = Second {
        sum: vec![0.0f32; PHI * PHI],
        tokens: 0,
    };
    for (part_s, part_n, part_second) in parts {
        for (total, part) in s_y.iter_mut().zip(part_s) {
            *total += part;
        }
        for (total, part) in n_y.iter_mut().zip(part_n) {
            *total += part;
        }
        for (total, part) in second.sum.iter_mut().zip(part_second.sum) {
            *total += part;
        }
        second.tokens += part_second.tokens;
    }
    if second.tokens == 0 {
        return Err("the smooth statistics sampled no tokens".into());
    }
    Ok((s_y, n_y, second))
}

/// The shared-covariance discriminant: `Sigma^{-1} mu_y` and its bias.
///
/// # Complexity
///
/// `O(vocab · PHI²)` time and `O(vocab · PHI + PHI²)` space.
fn readout(
    s_y: &[f32],
    n_y: &[u64],
    second: &Second,
    vocab: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let n = n_y.iter().sum::<u64>().max(1) as f32;
    let mut mean = vec![0.0f32; PHI];
    for y in 0..vocab {
        for (total, &value) in mean.iter_mut().zip(&s_y[y * PHI..(y + 1) * PHI]) {
            *total += value;
        }
    }
    for value in &mut mean {
        *value /= n;
    }

    let mut pi = vec![0.0f32; vocab];
    let mut mu = vec![0.0f32; vocab * PHI];
    for y in 0..vocab {
        let count = n_y[y] as f32;
        pi[y] = count / n;
        let denom = count + KAPPA;
        for d in 0..PHI {
            let shrunk = (s_y[y * PHI + d] + KAPPA * mean[d]) / denom;
            mu[y * PHI + d] = shrunk;
        }
    }

    // Sigma = E[phi phi^T] - sum_y pi_y mu_y mu_y^T + gamma I.
    let mut sigma = second.sum.clone();
    let scale = 1.0 / second.tokens as f32;
    for value in &mut sigma {
        *value *= scale;
    }
    for y in 0..vocab {
        let p = pi[y];
        if p == 0.0 {
            continue;
        }
        let row = &mu[y * PHI..(y + 1) * PHI];
        for i in 0..PHI {
            let left = p * row[i];
            if left == 0.0 {
                continue;
            }
            for j in 0..=i {
                sigma[i * PHI + j] -= left * row[j];
            }
        }
    }
    let trace: f32 = (0..PHI).map(|i| sigma[i * PHI + i]).sum();
    let ridge = (GAMMA * trace / PHI as f32).max(1e-8);
    for i in 0..PHI {
        sigma[i * PHI + i] += ridge;
        for j in 0..i {
            sigma[j * PHI + i] = sigma[i * PHI + j];
        }
    }

    let inverse = invert(&sigma)?;
    let mut w = vec![0.0f32; vocab * PHI];
    let mut b = vec![0.0f32; vocab];
    for y in 0..vocab {
        let row = &mu[y * PHI..(y + 1) * PHI];
        for i in 0..PHI {
            let mut acc = 0.0f32;
            for (j, &value) in row.iter().enumerate() {
                acc += inverse[i * PHI + j] * value;
            }
            w[y * PHI + i] = acc;
        }
        let mut quad = 0.0f32;
        for i in 0..PHI {
            quad += row[i] * w[y * PHI + i];
        }
        b[y] = pi[y].max(1e-12).ln() - 0.5 * quad;
    }
    if !w.iter().all(|value| value.is_finite()) || !b.iter().all(|value| value.is_finite()) {
        return Err("the smooth readout has a non-finite weight or bias".into());
    }
    Ok((w, b))
}

/// Invert a symmetric positive-definite matrix by Gauss–Jordan elimination with partial pivoting.
///
/// `Sigma` has a positive ridge, so the pivot is expected to stay above the guard; a pivot that
/// falls through it is a refusal, not a row of zeros.
fn invert(matrix: &[f32]) -> Result<Vec<f32>, String> {
    let n = PHI;
    let mut a = matrix.to_vec();
    let mut inv = vec![0.0f32; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row * n + col].abs() > a[pivot * n + col].abs() {
                pivot = row;
            }
        }
        if pivot != col {
            for slot in 0..n {
                a.swap(pivot * n + slot, col * n + slot);
                inv.swap(pivot * n + slot, col * n + slot);
            }
        }
        let diagonal = a[col * n + col];
        if diagonal.abs() < 1e-20 {
            return Err(format!(
                "the covariance is singular at column {col}: pivot {diagonal:e}"
            ));
        }
        for slot in 0..n {
            a[col * n + slot] /= diagonal;
            inv[col * n + slot] /= diagonal;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row * n + col];
            if factor == 0.0 {
                continue;
            }
            for slot in 0..n {
                a[row * n + slot] -= factor * a[col * n + slot];
                inv[row * n + slot] -= factor * inv[col * n + slot];
            }
        }
    }
    Ok(inv)
}

/// The rank-`DIMS` left singular vectors of the bigram PPMI, by randomized range finding.
///
/// `A[c, y] = pmax(0, ln(count(c, y) · N / (row(c) · col(y))))`. The range finder forms
/// `Y = A Ω`, orthonormalises it to `Q`, forms `B = Qᵀ A`, and takes the leading eigenvectors of
/// `B Bᵀ`; the left singular vectors are `Q` times those eigenvectors.
fn ppmi_svd(bigram: &TokenKn, _threads: usize) -> Result<Vec<f32>, String> {
    let vocab = bigram.vocab() as usize;
    let mut col = vec![0u64; vocab];
    let mut total = 0u64;
    bigram
        .for_each_count(1, |_context, successor, count, _row_total| {
            col[successor as usize] += u64::from(count);
            total += u64::from(count);
        })
        .ok_or("the bigram table is not enumerable; the fold must be packed")?;
    if total == 0 {
        return Err("the bigram table is empty".into());
    }

    let mut omega = vec![0.0f32; vocab * RANK];
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for value in &mut omega {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *value = (seed >> 40) as f32 / 8_388_608.0 - 1.0;
    }

    let mut range = vec![0.0f32; vocab * RANK];
    bigram
        .for_each_count(1, |context, successor, count, row_total| {
            let weight = ppmi(count, row_total, col[successor as usize], total);
            if weight == 0.0 {
                return;
            }
            let c = context[0] as usize;
            let y = successor as usize;
            let out = &mut range[c * RANK..(c + 1) * RANK];
            let source = &omega[y * RANK..(y + 1) * RANK];
            for (slot, &value) in out.iter_mut().zip(source) {
                *slot += weight * value;
            }
        })
        .ok_or("the bigram table is not enumerable; the fold must be packed")?;
    let q = orthonormalize(&mut range, vocab, RANK);

    let mut bt = vec![0.0f32; vocab * RANK];
    bigram
        .for_each_count(1, |context, successor, count, row_total| {
            let weight = ppmi(count, row_total, col[successor as usize], total);
            if weight == 0.0 {
                return;
            }
            let c = context[0] as usize;
            let y = successor as usize;
            let out = &mut bt[y * RANK..(y + 1) * RANK];
            let source = &q[c * RANK..(c + 1) * RANK];
            for (slot, &value) in out.iter_mut().zip(source) {
                *slot += weight * value;
            }
        })
        .ok_or("the bigram table is not enumerable; the fold must be packed")?;

    let mut gram = vec![0.0f32; RANK * RANK];
    for y in 0..vocab {
        let row = &bt[y * RANK..(y + 1) * RANK];
        for i in 0..RANK {
            let left = row[i];
            if left == 0.0 {
                continue;
            }
            for j in 0..=i {
                gram[i * RANK + j] += left * row[j];
            }
        }
    }
    for i in 0..RANK {
        for j in 0..i {
            gram[j * RANK + i] = gram[i * RANK + j];
        }
    }
    let (values, vectors) = jacobi(gram, RANK);
    let mut order: Vec<usize> = (0..RANK).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let mut u = vec![0.0f32; vocab * DIMS];
    for row in 0..vocab {
        for d in 0..DIMS {
            let vec = order[d];
            let mut acc = 0.0f32;
            for j in 0..RANK {
                acc += q[row * RANK + j] * vectors[j * RANK + vec];
            }
            u[row * DIMS + d] = acc;
        }
    }
    Ok(u)
}

/// The PPMI of one pair, clamped at zero.
fn ppmi(count: u32, row_total: u32, col_total: u64, total: u64) -> f32 {
    let expected = f64::from(count) * (total as f64) / (f64::from(row_total) * col_total as f64);
    if expected > 1.0 {
        expected.ln() as f32
    } else {
        0.0
    }
}

/// Modified Gram–Schmidt with one reorthogonalisation pass, in place.
///
/// A column whose residual is below `1e-6` of the column it entered the pass with is a
/// dependent direction, not a short one: normalizing it would turn rounding noise into a unit
/// vector that is not orthogonal to the columns before it. It is zeroed instead, so the returned
/// columns are orthonormal or zero even when the sketch rank exceeds the matrix rank.
fn orthonormalize(matrix: &mut [f32], rows: usize, cols: usize) -> Vec<f32> {
    for _ in 0..2 {
        for col in 0..cols {
            let mut input = 0.0f32;
            for row in 0..rows {
                input += matrix[row * cols + col] * matrix[row * cols + col];
            }
            let input = input.sqrt();
            for other in 0..col {
                let mut dot = 0.0f32;
                for row in 0..rows {
                    dot += matrix[row * cols + col] * matrix[row * cols + other];
                }
                for row in 0..rows {
                    matrix[row * cols + col] -= dot * matrix[row * cols + other];
                }
            }
            let mut norm = 0.0f32;
            for row in 0..rows {
                norm += matrix[row * cols + col] * matrix[row * cols + col];
            }
            let norm = norm.sqrt();
            for row in 0..rows {
                matrix[row * cols + col] = if input > 0.0 && norm > 1e-6 * input {
                    matrix[row * cols + col] / norm
                } else {
                    0.0
                };
            }
        }
    }
    matrix.to_vec()
}

/// Cyclic Jacobi eigenvalues and eigenvectors of a symmetric matrix, columns as eigenvectors.
#[allow(
    clippy::many_single_char_names,
    reason = "the rotation is conventionally p, q, c, s, t over the matrix a and the vectors v"
)]
fn jacobi(mut a: Vec<f32>, n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut v = vec![0.0f32; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..64 {
        let mut off = 0.0f32;
        for i in 0..n {
            for j in 0..i {
                off += a[i * n + j] * a[i * n + j];
            }
        }
        if off < 1e-18 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-20 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let values = (0..n).map(|i| a[i * n + i]).collect();
    (values, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_bigram() -> TokenKn {
        let docs: [&[u32]; 2] = [&[1, 2, 3, 1, 2, 4, 1, 2, 3, 1], &[2, 3, 4, 2, 1, 2, 3]];
        let mut kn = TokenKn::with_shards(2, 8, 1.0, 0.5, 1).expect("bigram fold");
        kn.fit_parallel(&docs, 1).expect("bigram fit");
        kn
    }

    /// The feature at a position is a function of the prefix only: the token that follows it
    /// cannot change it.
    #[test]
    fn the_feature_is_causal() {
        let mut left = SmoothState::default();
        let mut right = SmoothState::default();
        left.push(&[1.0; DIMS]);
        right.push(&[1.0; DIMS]);
        let mut before = vec![0.0f32; PHI];
        left.feature(&mut before);
        right.push(&[9.0; DIMS]);
        let mut after_left = vec![0.0f32; PHI];
        let mut after_right = vec![0.0f32; PHI];
        left.feature(&mut after_left);
        right.feature(&mut after_right);
        assert_eq!(
            before, after_left,
            "the feature does not depend on the future"
        );
        assert_ne!(
            after_left, after_right,
            "a consumed token changes the next feature"
        );
        for d in 0..DIMS {
            assert_eq!(
                after_right[DIMS + d],
                1.0,
                "the lag ring holds the older token"
            );
            assert_eq!(after_right[d], 9.0, "the lag ring holds the newest token");
        }
    }

    /// The readout's log row is a distribution over the full alphabet.
    #[test]
    fn the_readout_row_is_a_distribution() {
        let vocab = 7usize;
        let mut w = vec![0.0f32; vocab * PHI];
        let mut b = vec![0.0f32; vocab];
        for (index, value) in w.iter_mut().enumerate() {
            *value = (index as f32 * 0.13).sin() * 0.1;
        }
        for (index, value) in b.iter_mut().enumerate() {
            *value = index as f32 * 0.2;
        }
        let model = SmoothRead {
            u: vec![0.0; vocab * DIMS],
            w,
            b,
        };
        let phi = vec![0.01f32; PHI];
        let mut log_row = vec![0.0f32; vocab];
        model.row(&phi, &mut log_row);
        let mass: f32 = log_row.iter().map(|&value| value.exp()).sum();
        assert!((mass - 1.0).abs() < 1e-5, "{mass}");
    }

    /// The PPMI SVD returns a finite sketch from a real packed bigram fold. This fold has eight
    /// tokens, fewer than `RANK`, so the sketch is rank-deficient: its columns are orthogonal with
    /// norms at most one, and the directions the fold cannot support are zero.
    #[test]
    fn the_bigram_svd_returns_an_orthogonal_sketch() {
        let kn = tiny_bigram();
        let u = ppmi_svd(&kn, 1).expect("svd");
        let tokens = kn.vocab() as usize;
        assert_eq!(u.len(), tokens * DIMS);
        for value in &u {
            assert!(value.is_finite(), "the sketch has a non-finite entry");
        }
        for d in 0..DIMS {
            let mut norm = 0.0f32;
            for row in 0..tokens {
                norm += u[row * DIMS + d] * u[row * DIMS + d];
            }
            assert!(norm <= 1.0 + 1e-3, "column {d} norm {norm}");
        }
        for d in 1..DIMS {
            let mut dot = 0.0f32;
            for row in 0..tokens {
                dot += u[row * DIMS] * u[row * DIMS + d];
            }
            assert!(dot.abs() < 1e-3, "columns 0 and {d} dot {dot}");
        }
    }

    /// A full-rank range comes back with unit, mutually orthogonal columns, and directions the
    /// input cannot support come back zero rather than as amplified rounding noise.
    #[test]
    fn the_orthonormalizer_drops_dependent_columns() {
        let rows = 16usize;
        let cols = 8usize;
        let mut matrix = vec![0.0f32; rows * cols];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for value in matrix.iter_mut() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *value = (seed >> 40) as f32 / 8_388_608.0 - 1.0;
        }
        let q = orthonormalize(&mut matrix, rows, cols);
        for col in 0..cols {
            let mut norm = 0.0f32;
            for row in 0..rows {
                norm += q[row * cols + col] * q[row * cols + col];
            }
            assert!((norm - 1.0).abs() < 1e-3, "column {col} norm {norm}");
            for other in 0..col {
                let mut dot = 0.0f32;
                for row in 0..rows {
                    dot += q[row * cols + col] * q[row * cols + other];
                }
                assert!(dot.abs() < 1e-3, "columns {other} and {col} dot {dot}");
            }
        }
        // A copy of column 0 entering as column 7 is dependent and must be zeroed.
        let mut dependent = vec![0.0f32; rows * cols];
        for (index, value) in dependent.iter_mut().enumerate() {
            *value = (index as f32 * 0.37).cos();
        }
        for row in 0..rows {
            dependent[row * cols + 7] = dependent[row * cols];
        }
        let q = orthonormalize(&mut dependent, rows, cols);
        let mut norm = 0.0f32;
        for row in 0..rows {
            norm += q[row * cols + 7] * q[row * cols + 7];
        }
        assert!(norm < 1e-12, "the dependent column norm {norm}");
    }
}
