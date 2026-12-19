//! The linear per-token gate over the mixture experts.
//!
//! The bucket gate fits one weight vector per bucket, so every token in a bucket receives the same
//! convex combination. This gate replaces the bucket index with a feature vector read from the
//! prefix and the experts' coverage, then fits one multinomial-logistic weight vector per expert:
//!
//! ```text
//! z_k = theta_k . f(x)          w(x) = softmax(z)
//! mix(y) = sum_k w_k(x) p_k(y)
//! ```
//!
//! Every `p_k` is a proper distribution over the alphabet and `w` sums to one, so the mixture is
//! proper for every feature vector; the gate can move mass between experts but cannot create it.
//! The features are causal: depth, document load, decay mass, the count-attention read's agreement
//! and weight, position and repetition rate. None reads the target token, so the same gate runs at
//! generation and in the val pass.
//!
//! Fit: cross-entropy on held-out tune rows with Adam and L2, initialised at the global EM weights
//! so the gate starts where the bucket fit ends and can only improve on the tune half.
//!
//! Operator: `theta` is `experts x GATE_FEATURES`. Read O(experts * features) for `w`, then
//! O(experts) for the mix; fit O(rows * experts * features) per epoch. Space O(experts * features).
//! Grade: model until the score-half run reports its bits.

use crate::*;

/// The feature width. Every slot is documented at the assignment in `gate_features`.
pub(crate) const GATE_FEATURES: usize = 22;

/// The fitted gate: standardisation for the continuous columns plus the logit weights.
pub(crate) struct TokenGate {
    experts: usize,
    /// Per-column mean and scale over the tune rows. Column 0 is the constant bias and is not
    /// standardised, so `theta[k][0]` stays a log prior.
    mean: [f64; GATE_FEATURES],
    scale: [f64; GATE_FEATURES],
    /// `experts * GATE_FEATURES`, expert-major.
    theta: Vec<f64>,
}

impl TokenGate {
    /// A gate initialised at `weights`: the bias column carries `ln w_k`, so the initial mixture
    /// is the global EM mixture and every fitted feature must earn its move.
    pub(crate) fn from_weights(weights: &[f64; MAX_EXPERTS], experts: usize) -> Self {
        let mut theta = vec![0.0; experts * GATE_FEATURES];
        for k in 0..experts {
            theta[k * GATE_FEATURES] = if weights[k] > 0.0 {
                weights[k].ln()
            } else {
                -30.0
            };
        }
        Self {
            experts,
            mean: [0.0; GATE_FEATURES],
            scale: [1.0; GATE_FEATURES],
            theta,
        }
    }

    pub(crate) fn params(&self) -> usize {
        self.theta.len()
    }

    /// Standardise one feature vector in place: column 0 is the bias and stays one.
    pub(crate) fn standardise(&self, f: &mut [f32; GATE_FEATURES]) {
        for column in 1..GATE_FEATURES {
            f[column] = ((f64::from(f[column]) - self.mean[column]) / self.scale[column]) as f32;
        }
    }

    /// The expert weights for one token. `out[..experts]` sums to one within rounding.
    ///
    /// `f` is the raw feature vector; the gate standardises it here so no caller can fit on
    /// standardised columns and read raw ones.
    pub(crate) fn weights(&self, f: &[f32; GATE_FEATURES], out: &mut [f64; MAX_EXPERTS]) {
        let mut f = *f;
        self.standardise(&mut f);
        let mut max = f64::NEG_INFINITY;
        for k in 0..self.experts {
            let row = &self.theta[k * GATE_FEATURES..(k + 1) * GATE_FEATURES];
            let mut z = 0.0;
            for column in 0..GATE_FEATURES {
                z += row[column] * f64::from(f[column]);
            }
            out[k] = z;
            if z > max {
                max = z;
            }
        }
        let mut sum = 0.0;
        for slot in out.iter_mut().take(self.experts) {
            *slot = (*slot - max).exp();
            sum += *slot;
        }
        if sum > 0.0 {
            for slot in out.iter_mut().take(self.experts) {
                *slot /= sum;
            }
        } else {
            let uniform = 1.0 / self.experts as f64;
            for slot in out.iter_mut().take(self.experts) {
                *slot = uniform;
            }
        }
    }

    /// The mixture bits of `rows` under this gate.
    pub(crate) fn bits(
        &self,
        rows: &[[f32; MAX_EXPERTS]],
        features: &[[f32; GATE_FEATURES]],
    ) -> f64 {
        let mut bits = 0.0;
        let mut w = [0.0; MAX_EXPERTS];
        for (row, feature) in rows.iter().zip(features) {
            self.weights(feature, &mut w);
            let mut mix = 0.0;
            for k in 0..self.experts {
                mix += w[k] * f64::from(row[k]);
            }
            if mix > 0.0 {
                bits -= mix.log2();
            }
        }
        bits
    }
}

/// The causal feature vector at one position.
///
/// Columns: 0 bias; 1..=5 one-hot KN depth 0..=4 (the bucket-3 gate is this block alone);
/// 6 document load; 7/8 decay mass at the first two timescales; 9 fraction of document n-gram
/// orders present; 10 position; 11 repetition rate over the last eight reads; 12 count-attention
/// fires; 13 the read's top-1 agreement; 14 log corpus count of the key ending at `t - 1`; 15 the
/// inverse sign distance of the nearest window position; 16 the read's weight over the window;
/// 17 a previous token exists; 18 document load per position; 19 decay mass per position; 20 log
/// position; 21 agreement against a half threshold.
#[allow(
    clippy::too_many_arguments,
    reason = "the prefix's measured state: every argument is one observable the gate reads and \
              bundling them would restate the pass's locals"
)]
pub(crate) fn gate_features(
    depth: usize,
    doc_total: u64,
    decay_mass: &[f64],
    orders_present: usize,
    orders: usize,
    position: usize,
    seen_rate: f64,
    attn: Option<(u32, f64, u32, f64, f64)>,
    previous: u32,
) -> [f32; GATE_FEATURES] {
    let mut f = [0.0f32; GATE_FEATURES];
    f[0] = 1.0;
    f[1 + depth.min(4)] = 1.0;
    f[6] = ((1.0 + doc_total as f64).ln() / 8.0) as f32;
    if let Some(&mass) = decay_mass.first() {
        f[7] = ((1.0 + mass).ln() / 10.0) as f32;
    }
    if let Some(&mass) = decay_mass.get(1) {
        f[8] = ((1.0 + mass).ln() / 10.0) as f32;
    }
    f[9] = orders_present as f32 / orders.max(1) as f32;
    f[10] = (position as f64 / 512.0).min(1.0) as f32;
    f[11] = seen_rate as f32;
    if let Some((_, agreement, key_count, distance, total)) = attn {
        f[12] = 1.0;
        f[13] = agreement as f32;
        f[14] = ((1.0 + f64::from(key_count)).ln() / 12.0) as f32;
        f[15] = (1.0 / (1.0 + distance)) as f32;
        f[16] = (total / ATTN_WINDOW as f64).min(1.0) as f32;
        f[21] = if agreement >= 0.5 { 1.0 } else { 0.0 };
    }
    f[17] = if previous == u32::MAX { 0.0 } else { 1.0 };
    let elapsed = (position + 1) as f64;
    f[18] = (doc_total as f64 / elapsed).min(1.0) as f32;
    let mass: f64 = decay_mass.iter().sum();
    f[19] = (mass / elapsed).min(1.0) as f32;
    f[20] = ((1.0 + position as f64).ln() / 8.0) as f32;
    f
}

/// Fit the gate on the tune rows. `workers` splits the gradient accumulation; the rows are
/// independent, so the sum is deterministic for a fixed split.
#[allow(
    clippy::many_single_char_names,
    reason = "the tuner's symbols: n rows, m/v Adam moments, w/z mixture weights, g gradient"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the tuner's geometry: the rows, the seed weights, the optimiser's three constants and \
              the worker count"
)]
pub(crate) fn fit_token_gate(
    rows: &[[f32; MAX_EXPERTS]],
    features: &[[f32; GATE_FEATURES]],
    experts: usize,
    seed_weights: &[f64; MAX_EXPERTS],
    iters: usize,
    lr: f64,
    l2: f64,
    workers: usize,
) -> TokenGate {
    let mut gate = TokenGate::from_weights(seed_weights, experts);
    if rows.len() < 2 || features.len() != rows.len() || experts == 0 {
        return gate;
    }
    // Standardise the continuous columns; the bias column stays one.
    let n = rows.len() as f64;
    for column in 1..GATE_FEATURES {
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for f in features {
            let value = f64::from(f[column]);
            sum += value;
            sum_sq += value * value;
        }
        let mean = sum / n;
        let variance = (sum_sq / n - mean * mean).max(0.0);
        let scale = variance.sqrt();
        gate.mean[column] = mean;
        gate.scale[column] = if scale > 1e-6 { scale } else { 1.0 };
    }
    let mut rows_std = Vec::with_capacity(features.len());
    for f in features {
        let mut g = *f;
        gate.standardise(&mut g);
        rows_std.push(g);
    }
    let params = experts * GATE_FEATURES;
    let mut m = vec![0.0f64; params];
    let mut v = vec![0.0f64; params];
    let beta1 = 0.9;
    let beta2 = 0.999;
    let eps = 1e-8;
    let workers = workers.max(1).min(rows.len());
    for step in 1..=iters {
        let step = i32::try_from(step).expect("a fit step fits i32");
        let chunk = rows.len().div_ceil(workers);
        let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = rows
                .chunks(chunk)
                .zip(rows_std.chunks(chunk))
                .map(|(row_chunk, feature_chunk)| {
                    let theta = &gate.theta;
                    scope.spawn(move || {
                        let mut grad = vec![0.0f64; params];
                        let mut w = [0.0f64; MAX_EXPERTS];
                        let mut z = [0.0f64; MAX_EXPERTS];
                        for (row, f) in row_chunk.iter().zip(feature_chunk) {
                            let mut max = f64::NEG_INFINITY;
                            for k in 0..experts {
                                let at = k * GATE_FEATURES;
                                let mut value = 0.0;
                                for column in 0..GATE_FEATURES {
                                    value += theta[at + column] * f64::from(f[column]);
                                }
                                z[k] = value;
                                if value > max {
                                    max = value;
                                }
                            }
                            let mut sum = 0.0;
                            for slot in z.iter_mut().take(experts) {
                                *slot = (*slot - max).exp();
                                sum += *slot;
                            }
                            if sum <= 0.0 {
                                continue;
                            }
                            let mut mix = 0.0;
                            for k in 0..experts {
                                w[k] = z[k] / sum;
                                mix += w[k] * f64::from(row[k]);
                            }
                            if mix <= 0.0 {
                                continue;
                            }
                            // d(-log mix)/dz_k = w_k - w_k p_k / mix.
                            for k in 0..experts {
                                let g = w[k] * (1.0 - f64::from(row[k]) / mix);
                                if g == 0.0 {
                                    continue;
                                }
                                let at = k * GATE_FEATURES;
                                for column in 0..GATE_FEATURES {
                                    grad[at + column] += g * f64::from(f[column]);
                                }
                            }
                        }
                        grad
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("gate worker"))
                .collect()
        });
        let mut grad = vec![0.0f64; params];
        for part in parts {
            for (slot, value) in grad.iter_mut().zip(part) {
                *slot += value;
            }
        }
        let scale = 1.0 / rows.len() as f64;
        for index in 0..params {
            let column = index % GATE_FEATURES;
            let penalty = if column == 0 {
                0.0
            } else {
                l2 * gate.theta[index]
            };
            grad[index] = grad[index] * scale + penalty;
            m[index] = beta1 * m[index] + (1.0 - beta1) * grad[index];
            v[index] = beta2 * v[index] + (1.0 - beta2) * grad[index] * grad[index];
            let m_hat = m[index] / (1.0 - beta1.powi(step));
            let v_hat = v[index] / (1.0 - beta2.powi(step));
            gate.theta[index] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
    gate
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_are_a_distribution_for_any_theta() {
        let mut weights = [0.0f64; MAX_EXPERTS];
        weights[0] = 0.4;
        weights[1] = 0.35;
        weights[2] = 0.25;
        let mut gate = TokenGate::from_weights(&weights, 3);
        gate.mean[1] = 0.5;
        gate.scale[1] = 2.0;
        let mut f = [0.0f32; GATE_FEATURES];
        f[0] = 1.0;
        f[1] = 3.0;
        let mut out = [0.0f64; MAX_EXPERTS];
        gate.weights(&f, &mut out);
        let sum: f64 = out[..3].iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "sum {sum}");
        assert!(out[..3].iter().all(|&w| w >= 0.0 && w <= 1.0));
        let f_before = f[1];
        gate.standardise(&mut f);
        assert!((f64::from(f[1]) - (f64::from(f_before) - 0.5) / 2.0).abs() < 1e-6);
        assert_eq!(f[0], 1.0, "the bias column is not standardised");
    }

    #[test]
    fn the_fit_learns_which_expert_the_feature_selects() {
        // Two populations. With f[1] = 1 expert 1 is right; with f[1] = 0 expert 0 is right.
        let mut rows = Vec::new();
        let mut features = Vec::new();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        for index in 0..4000 {
            let split = index % 2 == 0;
            let mut row = [0.0f32; MAX_EXPERTS];
            // Both experts are valid distributions at the target; the right one puts 0.7 there.
            row[0] = if split { 0.01 } else { 0.7 };
            row[1] = if split { 0.7 } else { 0.01 };
            rows.push(row);
            let mut f = [0.0f32; GATE_FEATURES];
            f[0] = 1.0;
            f[1] = if split { 0.0 } else { 1.0 };
            f[10] = next() as f32 * 0.1;
            features.push(f);
        }
        let mut seed = [0.0f64; MAX_EXPERTS];
        seed[0] = 0.5;
        seed[1] = 0.5;
        let gate = fit_token_gate(&rows, &features, 2, &seed, 300, 0.08, 1e-4, 2);
        let gated = gate.bits(&rows, &features) / rows.len() as f64;
        let uniform = 0.5f64.mul_add(
            -(0.5 * 0.7 + 0.5 * 0.01f64).log2(),
            0.5 * -(0.5 * 0.7 + 0.5 * 0.01f64).log2(),
        );
        assert!(
            gated < uniform - 0.5,
            "gated {gated:.4} uniform {uniform:.4}"
        );
        assert!(gated < 1.2, "gated {gated:.4}");
    }

    #[test]
    fn the_seed_gate_reproduces_the_em_mixture() {
        let mut seed = [0.0f64; MAX_EXPERTS];
        seed[0] = 0.75;
        seed[1] = 0.25;
        let gate = TokenGate::from_weights(&seed, 2);
        let mut f = [0.0f32; GATE_FEATURES];
        f[0] = 1.0;
        let mut w = [0.0f64; MAX_EXPERTS];
        gate.weights(&f, &mut w);
        assert!((w[0] - 0.75).abs() < 1e-12);
        assert!((w[1] - 0.25).abs() < 1e-12);
    }
}
