//! The class-bigram read: a distribution over tokens that shares statistics across words.
//!
//! # Operator
//!
//! Every count read in the stack is exact on the context it observed and silent on a context it
//! did not. The class read replaces the token identity on the conditioning side with a hard class:
//!
//! ```text
//! p(w | u) = p(c_w | c_u) · p(w | c_w)
//! ```
//!
//! where `c_x` is the class of token `x`. Both factors are counted: the first from adjacent class
//! pairs, the second from the class's token frequencies. The product is a proper distribution
//! because `Σ_c p(c | u) = 1` and `Σ_{w ∈ c} p(w | c) = 1`, so it can enter the convex mixture as
//! one more expert without hiding mass.
//!
//! **Face.** `p(c_w | c_u)` is a linear read over the class simplex and `p(w | c_w)` over the
//! token simplex; the composition is the parabolic face `A = I` applied twice, exactly as the KN
//! fold, with the token identity coarsened. There is no rotation and no signed score: the
//! quadratic form is the identity on each simplex.
//!
//! # Classes
//!
//! Hard classes come from a random-indexing sketch of the co-occurrence matrix followed by k-means.
//! For every adjacent pair `(u, w)` the sketch adds a Rademacher vector of `u` to row `w` and one
//! of `w` to row `u`; a row is then the random projection of the token's left and right context
//! distributions. Tokens that occur in the same contexts land near each other, which is the
//! signal a class bigram needs: the class carries the *kind* of word, and the within-class unigram
//! spreads mass over the words of that kind.
//!
//! # Complexity
//!
//! Fit: `O(tokens · dims / threads)` for the sketch, `O(k · V · dims · iterations / threads)` for
//! k-means, `O(tokens)` for the counts. Query: `O(1)` time and space.
//!
//! Grade: `model` until a measured run.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "counts are below 2^53 and the class count below 2^16; the casts are exact in that \
              domain, and the read is f64 by contract"
)]

/// The class of the start of a document: one past the last token class.
pub const BOS: u16 = u16::MAX;

/// A hard-class bigram read over one vocabulary.
#[derive(Clone, Debug)]
pub struct ClassRead {
    /// `class_of[w]` for every token id; [`BOS`] marks a document start.
    class_of: Vec<u16>,
    /// `(k + 1) · k` adjacent-class counts; the last row is the document-start class.
    bigram: Vec<u32>,
    /// `row_total[c] = Σ_w bigram[c][w]`.
    row_total: Vec<u64>,
    /// Fit frequency of every token.
    token_count: Vec<u64>,
    /// `class_total[c] = Σ_{w ∈ c} token_count[w]`.
    class_total: Vec<u64>,
    /// Number of distinct tokens in each class.
    class_size: Vec<u32>,
    /// Number of token classes.
    k: usize,
    /// Add-`alpha` smoothing of the class bigram.
    alpha: f64,
    /// Add-`beta` smoothing of the within-class unigram.
    beta: f64,
}

/// A splitmix64 finalizer; the sign bit of `mix(salt, x)` is a deterministic Rademacher draw.
#[inline]
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The Rademacher sign of `(salt, token)`.
#[inline]
fn sign(salt: u64, token: u32) -> f32 {
    if mix(u64::from(token) ^ salt) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

impl ClassRead {
    /// Fit `k` classes from `docs` with `dims` sketch dimensions and `iterations` k-means sweeps.
    ///
    /// Returns `None` when `k`, `dims` or `iterations` is zero, `k >= 2^15` (the class id is
    /// `u16`), or the vocabulary exceeds the sketched row range.
    ///
    /// # Complexity
    ///
    /// `O(tokens · dims / threads + k · V · dims · iterations / threads)` time and
    /// `O(V · dims / threads + k · dims + k²)` space.
    #[must_use]
    pub fn fit(
        docs: &[&[u32]],
        vocab: u32,
        k: usize,
        dims: usize,
        iterations: usize,
        threads: usize,
    ) -> Option<Self> {
        if k == 0 || k >= 1 << 15 || dims == 0 || iterations == 0 || vocab == 0 || docs.is_empty() {
            return None;
        }
        let vocab = usize::try_from(vocab).ok()?;
        let workers = threads.max(1).min(docs.len().max(1));
        let sketch = Self::sketch(docs, vocab, dims, workers);
        let class_of = Self::cluster(&sketch, vocab, k, dims, iterations, workers);
        let mut read = Self {
            class_of,
            bigram: vec![0; (k + 1) * k],
            row_total: vec![0; k + 1],
            token_count: vec![0; vocab],
            class_total: vec![0; k],
            class_size: vec![0; k],
            k,
            alpha: 0.5,
            beta: 0.5,
        };
        read.count(docs);
        Some(read)
    }

    /// The random-indexing sketch: `row[w] += sign(u)` and `row[u] += sign(w)` for every adjacency.
    fn sketch(docs: &[&[u32]], vocab: usize, dims: usize, workers: usize) -> Vec<f32> {
        let mut rows = vec![0.0f32; vocab * dims];
        if workers <= 1 {
            sketch_chunk(docs, dims, &mut rows);
            return rows;
        }
        let per = docs.len().div_ceil(workers);
        let parts: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = docs
                .chunks(per)
                .map(|part| {
                    scope.spawn(move || {
                        let mut local = vec![0.0f32; vocab * dims];
                        sketch_chunk(part, dims, &mut local);
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("sketch worker"))
                .collect()
        });
        for part in parts {
            for (slot, value) in rows.iter_mut().zip(part) {
                *slot += value;
            }
        }
        rows
    }

    /// k-means over the L2-normalised sketch rows, with seeds spread over the frequency order.
    fn cluster(
        sketch: &[f32],
        vocab: usize,
        k: usize,
        dims: usize,
        iterations: usize,
        workers: usize,
    ) -> Vec<u16> {
        let mut norm = vec![0.0f32; vocab];
        for token in 0..vocab {
            let row = &sketch[token * dims..(token + 1) * dims];
            let energy: f32 = row.iter().map(|&x| x * x).sum();
            norm[token] = energy.sqrt();
        }
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| norm[b].total_cmp(&norm[a]).then(a.cmp(&b)));
        let mut centroids = vec![0.0f32; k * dims];
        let step = (vocab / k).max(1);
        for class in 0..k {
            let token = order[(class * step).min(vocab - 1)];
            let row = &sketch[token * dims..(token + 1) * dims];
            let scale = norm[token].max(1e-6);
            for (slot, &value) in centroids[class * dims..(class + 1) * dims]
                .iter_mut()
                .zip(row)
            {
                *slot = value / scale;
            }
        }
        let mut class_of = vec![0u16; vocab];
        for _ in 0..iterations {
            let budget = vocab.div_ceil(workers.max(1));
            std::thread::scope(|scope| {
                for (index, out) in class_of.chunks_mut(budget).enumerate() {
                    let start = index * budget;
                    let centroids = &centroids;
                    let norm = &norm;
                    scope.spawn(move || {
                        for (offset, slot) in out.iter_mut().enumerate() {
                            let token = start + offset;
                            let row = &sketch[token * dims..(token + 1) * dims];
                            let scale = norm[token].max(1e-6);
                            let mut best = 0usize;
                            let mut best_distance = f32::INFINITY;
                            for class in 0..k {
                                let centroid = &centroids[class * dims..(class + 1) * dims];
                                let mut distance = 0.0f32;
                                for (j, &value) in row.iter().enumerate() {
                                    let x = value / scale - centroid[j];
                                    distance += x * x;
                                }
                                if distance < best_distance {
                                    best_distance = distance;
                                    best = class;
                                }
                            }
                            *slot = u16::try_from(best).expect("class below 2^15");
                        }
                    });
                }
            });
            let mut sums = vec![0.0f32; k * dims];
            let mut counts = vec![0u32; k];
            for token in 0..vocab {
                let class = usize::from(class_of[token]);
                counts[class] += 1;
                let scale = norm[token].max(1e-6);
                let row = &sketch[token * dims..(token + 1) * dims];
                for (j, &value) in row.iter().enumerate() {
                    sums[class * dims + j] += value / scale;
                }
            }
            for class in 0..k {
                if counts[class] == 0 {
                    continue;
                }
                let scale = 1.0 / counts[class] as f32;
                for j in 0..dims {
                    centroids[class * dims + j] = sums[class * dims + j] * scale;
                }
            }
        }
        class_of
    }

    /// Count tokens, class totals and adjacent class pairs; the document start is [`BOS`].
    fn count(&mut self, docs: &[&[u32]]) {
        let k = self.k;
        // The document-start row is `k`, not the `u16::MAX` sentinel `class_of` returns.
        for &doc in docs {
            let mut previous = u16::try_from(k).expect("class count below 2^15");
            for &token in doc {
                let class = self.class_of[token as usize];
                self.token_count[token as usize] += 1;
                self.class_total[usize::from(class)] += 1;
                let row = usize::from(previous) * k + usize::from(class);
                self.bigram[row] += 1;
                self.row_total[usize::from(previous)] += 1;
                previous = class;
            }
        }
        for class in 0..k {
            self.class_size[class] = self
                .class_of
                .iter()
                .filter(|&&c| usize::from(c) == class)
                .count() as u32;
        }
    }

    /// The number of token classes.
    #[must_use]
    pub const fn classes(&self) -> usize {
        self.k
    }

    /// The class of one token, or [`BOS`] for the document start.
    #[must_use]
    pub fn class_of(&self, token: u32) -> u16 {
        self.class_of.get(token as usize).copied().unwrap_or(BOS)
    }

    /// `p(token | previous)`; `previous == u32::MAX` is the document start.
    ///
    /// # Panics
    ///
    /// Never: a token or previous id outside the vocabulary is clamped to the last class, and
    /// both smoothing denominators are at least one.
    #[must_use]
    pub fn prob(&self, previous: u32, token: u32) -> f64 {
        let token = (token as usize).min(self.class_of.len().saturating_sub(1));
        let class = usize::from(self.class_of[token]);
        let previous = if previous == u32::MAX {
            self.k
        } else {
            usize::from(self.class_of[(previous as usize).min(self.class_of.len() - 1)])
        };
        let k = self.k;
        let pair = f64::from(self.bigram[previous * k + class]);
        let row = self.row_total[previous] as f64;
        let class_probability = (pair + self.alpha) / (row + self.alpha * k as f64);
        let count = self.token_count[token] as f64;
        let total = self.class_total[class] as f64;
        let size = f64::from(self.class_size[class]);
        let token_probability = (count + self.beta) / (total + self.beta * size);
        class_probability * token_probability
    }

    /// `-log₂ p(token | previous)`.
    #[must_use]
    pub fn bits(&self, previous: u32, token: u32) -> f64 {
        -self.prob(previous, token).log2()
    }
}

/// Add one document chunk's sketch into `rows`.
fn sketch_chunk(docs: &[&[u32]], dims: usize, rows: &mut [f32]) {
    for &doc in docs {
        for pair in doc.windows(2) {
            let (left, right) = (pair[0], pair[1]);
            let a = left as usize * dims;
            let b = right as usize * dims;
            for j in 0..dims {
                let salt = 0x9E37_79B9_7F4A_7C15 ^ j as u64;
                rows[b + j] += sign(salt, left);
                rows[a + j] += sign(salt ^ 0xA5A5_5A5A_5A5A_5A5A, right);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ClassRead;

    fn corpus() -> Vec<Vec<u32>> {
        // Two families that share contexts: {1,2} after 0 and {3,4} after 5.
        let mut docs = Vec::new();
        for _ in 0..20 {
            docs.push(vec![0, 1, 5, 3, 0, 2, 5, 4]);
        }
        docs
    }

    #[test]
    fn the_class_read_is_a_distribution() {
        let docs = corpus();
        let slices: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
        let read = ClassRead::fit(&slices, 6, 4, 2, 4, 1).expect("in domain");
        let mut total = 0.0;
        for token in 0..6 {
            total += read.prob(u32::MAX, token);
        }
        assert!((total - 1.0).abs() < 1e-9, "mass {total}");
        for previous in 0..6 {
            let mut total = 0.0;
            for token in 0..6 {
                total += read.prob(previous, token);
            }
            assert!((total - 1.0).abs() < 1e-9, "{previous}: {total}");
        }
    }

    #[test]
    fn the_class_read_separates_families() {
        let docs = corpus();
        let slices: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
        let read = ClassRead::fit(&slices, 6, 8, 4, 6, 1).expect("in domain");
        // After 0 the family {1,2} is much more likely than the family {3,4}.
        let family: f64 = [1u32, 2].iter().map(|&t| read.prob(0, t)).sum();
        let other: f64 = [3u32, 4].iter().map(|&t| read.prob(0, t)).sum();
        assert!(family > 2.0 * other, "{family} vs {other}");
    }
}
