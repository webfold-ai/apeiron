//! Sentence-state filter: a count-fitted HMM over sentence clusters.
//!
//! # Mechanism
//!
//! Every expert so far is local or a bag: the exact row keys on the last few tokens, the document
//! cache keys on the whole prefix, the class read keys on the previous class, the long head copies
//! a self-match. None of them carries *which sentence comes next*. This module fits that state.
//!
//! Fit, all counts and no gradient:
//!
//! 1. Split each fit document at `.`, `!` and `?` into sentence token ranges.
//! 2. Sketch each sentence with a random-indexing vector: token `t` adds `sign(t, d)` to dimension
//!    `d`, then the sentence vector is L2-normalised. Sentences with the same content words land
//!    near each other.
//! 3. k-means (`k` states, `dims` dimensions, `iters` Lloyd sweeps) assigns every sentence one
//!    state.
//! 4. Count the start state per document, the transition `state -> next state` between consecutive
//!    sentences, and the token emission of every state.
//!
//! Read: the state posterior `q` is filtered over the observed prefix. Each token multiplies
//! `q[s]` by that state's emission and renormalises; at a sentence boundary the transition is
//! applied. The expert distribution is
//!
//! ```text
//! p(y) = Σ_s q[s] · (emit[s, y] + alpha · unigram(y)) / (total[s] + alpha)
//! ```
//!
//! a convex combination of proper distributions, so it enters the mixture as an expert. `q` is the
//! long-range state: it is updated by every token, transitioned at every sentence, and carried
//! across the whole document.
//!
//! # Face
//!
//! The filter is the parabolic face `A = I` applied to the state simplex: a linear read of the
//! emission table that is renormalised after each observation. There is no rotation and no signed
//! score.
//!
//! # Complexity
//!
//! Fit: `O(tokens · dims + sentences · k · dims · iters + tokens)` time and
//! `O(sentences · dims + k · vocab)` space. `PlanState::prob` is `O(k)` and `PlanState::observe`
//! is `O(k)` per token, `O(k²)` at a sentence boundary; generation calls `prob` once per candidate
//! token, so the expert costs `O(k · vocab)` per generated token.
//!
//! The fit stores one `f32` per sentence per dimension while k-means runs; 2.4M sentences at 16
//! dimensions is 154 MB, dropped before the table fit. The read is `k · vocab · 4 B` for the
//! emission counts (32 × 33,024 × 4 = 4.2 MB) plus `k²` transition cells.

/// The transition prior mass added to every row.
const TRANS_ALPHA: f64 = 0.5;
/// The start-state prior mass, spread uniformly over the states.
const START_ALPHA: f64 = 0.5;
/// The unigram prior mass added to the token counts.
const UNI_ALPHA: f64 = 0.5;

/// One sentence-state model: the state chain and its token emissions.
pub(crate) struct PlanRead {
    k: usize,
    vocab: usize,
    /// `trans[s * k + s2]`, row-stochastic.
    trans: Vec<f64>,
    /// The document-start distribution, `k` cells summing to one.
    start: Vec<f64>,
    /// `emit[token * k + state]`; transposed so one candidate reads one contiguous row.
    emit: Vec<u32>,
    /// `1 / (total[s] + alpha)`.
    inv_total: Vec<f64>,
    /// `alpha * unigram(token)`.
    alpha_uni: Vec<f64>,
    /// Whether a token ends a sentence.
    boundary: Vec<bool>,
    /// The number of fit sentences, for the run line.
    sentences: usize,
}

/// A filtered state posterior `q`, with the two derived vectors `prob` reads.
pub(crate) struct PlanState {
    q: Vec<f64>,
    /// `q[s] / (total[s] + alpha)`.
    w: Vec<f64>,
    /// `Σ_s w[s]`.
    c: f64,
}

impl PlanRead {
    /// Fit `k` sentence states from `docs`.
    ///
    /// Returns `None` when a parameter is degenerate (fewer than two states, no dimensions or
    /// iterations, an empty corpus or vocabulary, or fewer sentences than states).
    ///
    /// `O(tokens · dims + sentences · k · dims · iters / threads + tokens)` time and
    /// `O(sentences · dims + k · vocab)` space.
    #[allow(
        clippy::too_many_arguments,
        reason = "the corpus, the tokenizer pieces, the vocabulary and the four fit parameters \
                  are separate pieces with no shared owner"
    )]
    pub(crate) fn fit(
        docs: &[&[u32]],
        token_bytes: &[Vec<u8>],
        vocab: u32,
        k: usize,
        dims: usize,
        iters: usize,
        alpha: f64,
        threads: usize,
    ) -> Option<Self> {
        let vocab = vocab as usize;
        if !(2..(1 << 15)).contains(&k)
            || dims == 0
            || iters == 0
            || vocab == 0
            || docs.is_empty()
            || !alpha.is_finite()
            || alpha < 0.0
        {
            return None;
        }
        let boundary: Vec<bool> = (0..vocab)
            .map(|token| {
                token_bytes
                    .get(token)
                    .is_some_and(|bytes| sentence_end(bytes))
            })
            .collect();

        let mut unigram_count = vec![0u64; vocab];
        let mut sketches: Vec<f32> = Vec::new();
        let mut sentences = 0usize;
        for &doc in docs {
            let mut begin = 0usize;
            for (index, &token) in doc.iter().enumerate() {
                let token = token as usize;
                if token >= vocab {
                    return None;
                }
                unigram_count[token] += 1;
                if boundary[token] {
                    add_sketch(&mut sketches, &doc[begin..=index], dims);
                    sentences += 1;
                    begin = index + 1;
                }
            }
            if begin < doc.len() {
                add_sketch(&mut sketches, &doc[begin..], dims);
                sentences += 1;
            }
        }
        if sentences < k {
            return None;
        }
        let assignments = kmeans(&sketches, sentences, dims, k, iters, threads);

        let mut emit = vec![0u32; vocab * k];
        let mut emit_total = vec![0u64; k];
        let mut start_count = vec![0u64; k];
        let mut trans_count = vec![0u64; k * k];
        let mut sentence = 0usize;
        for &doc in docs {
            let mut begin = 0usize;
            let mut previous: Option<usize> = None;
            for (index, &token) in doc.iter().enumerate() {
                if !boundary[token as usize] {
                    continue;
                }
                let state = usize::from(assignments[sentence]);
                sentence += 1;
                for &token in &doc[begin..=index] {
                    emit[token as usize * k + state] += 1;
                    emit_total[state] += 1;
                }
                match previous {
                    Some(previous) => trans_count[previous * k + state] += 1,
                    None => start_count[state] += 1,
                }
                previous = Some(state);
                begin = index + 1;
            }
            if begin < doc.len() {
                let state = usize::from(assignments[sentence]);
                sentence += 1;
                for &token in &doc[begin..] {
                    emit[token as usize * k + state] += 1;
                    emit_total[state] += 1;
                }
                match previous {
                    Some(previous) => trans_count[previous * k + state] += 1,
                    None => start_count[state] += 1,
                }
            }
        }
        debug_assert_eq!(sentence, sentences);

        let unigram_total: u64 = unigram_count.iter().sum();
        let alpha_uni: Vec<f64> = unigram_count
            .iter()
            .map(|&count| {
                alpha * (count as f64 + UNI_ALPHA)
                    / (unigram_total as f64 + UNI_ALPHA * vocab as f64)
            })
            .collect();
        let starts: u64 = start_count.iter().sum();
        let start: Vec<f64> = start_count
            .iter()
            .map(|&count| (count as f64 + START_ALPHA) / (starts as f64 + START_ALPHA * k as f64))
            .collect();
        let mut trans = vec![0.0f64; k * k];
        for state in 0..k {
            let row_total: u64 = trans_count[state * k..(state + 1) * k].iter().sum();
            let denominator = row_total as f64 + TRANS_ALPHA;
            for next in 0..k {
                trans[state * k + next] = (trans_count[state * k + next] as f64
                    + TRANS_ALPHA * start[next])
                    / denominator;
            }
        }
        let inv_total: Vec<f64> = emit_total
            .iter()
            .map(|&total| 1.0 / (total as f64 + alpha))
            .collect();
        Some(Self {
            k,
            vocab,
            trans,
            start,
            emit,
            inv_total,
            alpha_uni,
            boundary,
            sentences,
        })
    }

    /// The number of states.
    pub(crate) const fn states(&self) -> usize {
        self.k
    }

    /// The number of fit sentences.
    pub(crate) const fn sentences(&self) -> usize {
        self.sentences
    }

    /// A fresh posterior at the document start.
    pub(crate) fn state(&self) -> PlanState {
        let mut state = PlanState {
            q: self.start.clone(),
            w: vec![0.0; self.k],
            c: 0.0,
        };
        state.refresh(self);
        state
    }
}

impl PlanState {
    /// `p(token)` under the current posterior. `O(k)`.
    pub(crate) fn prob(&self, plan: &PlanRead, token: u32) -> f64 {
        let token = token as usize;
        if token >= plan.vocab {
            return 0.0;
        }
        let row = &plan.emit[token * plan.k..(token + 1) * plan.k];
        let mut probability = self.c * plan.alpha_uni[token];
        for (state, &count) in row.iter().enumerate() {
            probability += self.w[state] * f64::from(count);
        }
        probability.max(0.0)
    }

    /// Observe one token: the emission update, then the transition at a sentence boundary.
    /// `O(k)`, or `O(k²)` at a boundary.
    pub(crate) fn observe(&mut self, plan: &PlanRead, token: u32) {
        let token = token as usize;
        if token < plan.vocab {
            let row = &plan.emit[token * plan.k..(token + 1) * plan.k];
            let prior = plan.alpha_uni[token];
            let mut total = 0.0f64;
            for state in 0..plan.k {
                let value = (f64::from(row[state]) + prior) * plan.inv_total[state] * self.q[state];
                self.q[state] = value;
                total += value;
            }
            if total > 0.0 {
                for value in &mut self.q {
                    *value /= total;
                }
            }
        }
        if plan.boundary.get(token).copied().unwrap_or(false) {
            let mut next = vec![0.0f64; plan.k];
            for state in 0..plan.k {
                let weight = self.q[state];
                if weight == 0.0 {
                    continue;
                }
                let row = &plan.trans[state * plan.k..(state + 1) * plan.k];
                for (slot, &cell) in next.iter_mut().zip(row) {
                    *slot += weight * cell;
                }
            }
            self.q = next;
            let total: f64 = self.q.iter().sum();
            if total > 0.0 {
                for value in &mut self.q {
                    *value /= total;
                }
            }
        }
        self.refresh(plan);
    }

    /// Recompute `w` and `c` from `q`. `O(k)`.
    fn refresh(&mut self, plan: &PlanRead) {
        let mut c = 0.0f64;
        for state in 0..plan.k {
            self.w[state] = self.q[state] * plan.inv_total[state];
            c += self.w[state];
        }
        self.c = c;
    }
}

/// Whether a token piece ends a sentence: the trailing non-alphanumeric bytes contain `.`, `!` or
/// `?`. `3.14` ends in a digit and is not a boundary; `."` and `...` are.
fn sentence_end(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .rev()
        .take_while(|byte| !byte.is_ascii_alphanumeric())
        .any(|byte| matches!(byte, b'.' | b'!' | b'?'))
}

/// The random-indexing sign of `token` in dimension `d`.
fn sign(token: u32, d: usize) -> f32 {
    let hash = u64::from(token)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ (d as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    if hash & (1 << 63) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Append the L2-normalised sketch of one sentence. `O(tokens · dims)`.
fn add_sketch(out: &mut Vec<f32>, sentence: &[u32], dims: usize) {
    let base = out.len();
    out.resize(base + dims, 0.0);
    for &token in sentence {
        for (d, slot) in out[base..].iter_mut().enumerate() {
            *slot += sign(token, d);
        }
    }
    let norm: f32 = out[base..]
        .iter()
        .map(|&value| value * value)
        .sum::<f32>()
        .sqrt();
    if norm > 0.0 {
        for slot in &mut out[base..] {
            *slot /= norm;
        }
    }
}

/// Lloyd's k-means over L2-normalised sentence sketches; cosine is the dot product.
///
/// `O(sentences · k · dims · iters / threads)` time and `O(k · dims)` space beyond the sketches
/// and the assignment. Empty clusters keep their previous centroid.
fn kmeans(
    sketches: &[f32],
    sentences: usize,
    dims: usize,
    k: usize,
    iters: usize,
    threads: usize,
) -> Vec<u16> {
    let mut centroids = vec![0.0f32; k * dims];
    let step = (sentences / k).max(1);
    for state in 0..k {
        let sentence = (state * step).min(sentences - 1);
        centroids[state * dims..(state + 1) * dims]
            .copy_from_slice(&sketches[sentence * dims..(sentence + 1) * dims]);
    }
    let mut assignments = vec![0u16; sentences];
    for _ in 0..iters {
        if threads <= 1 || sentences < 4_096 {
            assign_chunk(sketches, dims, k, &centroids, &mut assignments);
        } else {
            let budget = sentences.div_ceil(threads);
            let base = &centroids;
            std::thread::scope(|scope| {
                for (chunk, out) in assignments.chunks_mut(budget).enumerate() {
                    let start = chunk * budget;
                    scope.spawn(move || {
                        assign_chunk(&sketches[start * dims..], dims, k, base, out);
                    });
                }
            });
        }
        let mut sums = vec![0.0f32; k * dims];
        let mut counts = vec![0u32; k];
        for sentence in 0..sentences {
            let state = usize::from(assignments[sentence]);
            counts[state] += 1;
            let row = &sketches[sentence * dims..(sentence + 1) * dims];
            for (slot, &value) in sums[state * dims..(state + 1) * dims].iter_mut().zip(row) {
                *slot += value;
            }
        }
        for state in 0..k {
            if counts[state] == 0 {
                continue;
            }
            let scale = 1.0 / counts[state] as f32;
            let mut norm = 0.0f32;
            for d in 0..dims {
                let value = sums[state * dims + d] * scale;
                centroids[state * dims + d] = value;
                norm += value * value;
            }
            let norm = norm.sqrt();
            if norm > 0.0 {
                for d in 0..dims {
                    centroids[state * dims + d] /= norm;
                }
            }
        }
    }
    assignments
}

/// Assign each sentence in `out` (starting at sketch row zero) to its nearest centroid. `O(n · k ·
/// dims)`.
fn assign_chunk(sketches: &[f32], dims: usize, k: usize, centroids: &[f32], out: &mut [u16]) {
    for (sentence, slot) in out.iter_mut().enumerate() {
        let row = &sketches[sentence * dims..(sentence + 1) * dims];
        let mut best = 0usize;
        let mut best_dot = f32::NEG_INFINITY;
        for state in 0..k {
            let centroid = &centroids[state * dims..(state + 1) * dims];
            let dot: f32 = row
                .iter()
                .zip(centroid)
                .map(|(&value, &centre)| value * centre)
                .sum();
            if dot > best_dot {
                best_dot = dot;
                best = state;
            }
        }
        *slot = u16::try_from(best).expect("state below 2^15");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> PlanRead {
        // 0 is the sentence boundary; 1..=5 are content tokens.
        let docs = [
            vec![1u32, 2, 3, 0, 4, 5, 0],
            vec![5, 4, 3, 0, 2, 1, 0],
            vec![1, 1, 2, 0, 3, 3, 0],
        ];
        let refs: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
        let token_bytes: Vec<Vec<u8>> = vec![
            b".".to_vec(),
            b"a".to_vec(),
            b"b".to_vec(),
            b"c".to_vec(),
            b"d".to_vec(),
            b"e".to_vec(),
        ];
        PlanRead::fit(&refs, &token_bytes, 6, 2, 4, 3, 1.0, 2).expect("plan fit")
    }

    #[test]
    fn the_plan_read_is_a_distribution() {
        let plan = fixture();
        let mut state = plan.state();
        for token in [0u32, 1, 2, 3, 0, 4, 5] {
            let total: f64 = (0..6).map(|y| state.prob(&plan, y)).sum();
            assert!((total - 1.0).abs() < 1e-9, "state sum {total}");
            state.observe(&plan, token);
        }
    }

    #[test]
    fn the_plan_transition_is_row_stochastic() {
        let plan = fixture();
        for state in 0..plan.k {
            let total: f64 = plan.trans[state * plan.k..(state + 1) * plan.k]
                .iter()
                .sum();
            assert!((total - 1.0).abs() < 1e-9, "row {state} sums {total}");
        }
        let total: f64 = plan.start.iter().sum();
        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
    fn the_sentence_boundary_splits_the_piece() {
        assert!(sentence_end(b"."));
        assert!(sentence_end(b"?\""));
        assert!(sentence_end(b"..."));
        assert!(!sentence_end(b"3.14"));
        assert!(!sentence_end(b","));
        assert!(!sentence_end(b"word"));
    }
}
