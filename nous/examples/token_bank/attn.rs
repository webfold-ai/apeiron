//! Count attention: the key is an elliptic sign bundle, the read is the exact cut.

use crate::*;

/// The components of the `convex` read: the KN base, the document counts, the decay caches and the
/// in-document n-gram contexts.
pub(crate) const MAX_EXPERTS: usize = 24;
/// Half-bit surprise bins from 0 to 24 bits/token; the last bin holds the tail.
pub(crate) const SURPRISE_BINS: usize = 49;

/// The count attention head: a document-local read over the window, keyed by the elliptic bundle.
///
/// A token is a 64-bit Rademacher vector `e(w)` ([`PhaseCells`]); the context of the last `L`
/// tokens is the bundle
///
/// ```text
/// v = Σ_{i=1..L} ρⁱ e(w_{t−i}),   ρ = rotate the dimensions by `shift` places
/// ```
///
/// and the key is the sign pattern of `bits` dimensions, one cell on the elliptic lattice. Two
/// contexts that never share a token sequence land in nearby cells when their bundles agree, which
/// is the generalisation exact-match counts cannot do.
///
/// The earlier phase expert read one cell's row and pooled it flat: at 12 bits the cell held about
/// `2^20` observations over tens of thousands of successors, so its row was 11 bits/token, worse
/// than the unigram, and the convex mixture sent it to zero (`2026-11-29-phase-expert.md`). The
/// cell is not the defect; the flat pool is. This head weights the pool by the cell's own metric:
///
/// ```text
/// h(c, c') = popcount(c xor c') / bits      the elliptic sign distance
/// w(h)     = 1 / (1 + h / bandwidth)^2      the Poisson kernel on the cell lattice
/// p(y)     = (Σ_{p} w(h) [doc[p] = y] + alpha * base(y)) / (Σ_{p} w(h) + alpha)
/// ```
///
/// `p` runs over the earlier positions of the window, and `doc[p]` is the token that followed the
/// key ending at `p - 1`. The weight is the squared Poisson kernel, not `exp(-h²/λ)`: its Fourier
/// transform is `e^{-|ξ|}` on the elliptic face, so it is positive definite without a null cone,
/// and it is a rational function of the exact integer distance, so the fold stays exact.
///
/// At `bandwidth = 0` every position with a different cell weighs zero and the head is the hard
/// exact-match key; the dial interpolates between that and the unigram.
pub(crate) const ATTN_KEY_LEN_MAX: usize = 2;
pub(crate) const ATTN_RHO: usize = 12;
/// The phase dimensions the cell reads. The cell space must be about the window size for exact
/// matches to exist: at `b` bits over a `W`-position window the expected exact matches are
/// `W / 2^b`, so 24 bits over 256 positions is 1.5e-5 and the read is all Cauchy tail.
pub(crate) const ATTN_BITS: u32 = 12;
/// The rotation of the token sign vector per lag, in dimension slots out of 64.
pub(crate) const ATTN_SHIFT: usize = 13;
/// The lags the bundle folds.
pub(crate) const ATTN_LAGS: usize = 8;
/// The earlier positions a read weights.
pub(crate) const ATTN_WINDOW: usize = 256;
/// The most continuation weights a read keeps; the tail is below the smoothing mass.
pub(crate) const ATTN_MAX_CANDIDATES: usize = 32;
/// The pseudo-count of base mass in the read.
pub(crate) const ATTN_ALPHA: f64 = 1.0;
/// The Poisson bandwidth on the normalised sign distance. Zero is the hard cell.
pub(crate) const ATTN_BANDWIDTH: f64 = 0.1;
/// The bandwidth spread of a multi-expert arm: one locality scale per expert, sharp on exact sign
/// matches at 0.05 and near-flat over the window at 0.5. A single expert keeps
/// [`ATTN_BANDWIDTH`], so a one-expert arm reproduces its recorded logs bit for bit.
pub(crate) const ATTN_BANDWIDTH_SPREAD: [f64; 8] = [0.05, 0.1, 0.25, 0.5, 0.02, 0.75, 1.0, 1.5];
/// How many times the row's correction is folded into the base: `p ∝ base (row/base)^power`.
///
/// One is the row. Each further fold multiplies the correction, and the elliptic norm is
/// multiplicative, so the fold's weight is `N(z)^power` and the pool sharpens rather than
/// averages. Zero leaves the base.
pub(crate) const ATTN_POWER: u32 = 1;
/// A chat answer cue with less than this much mass on its best first token abstains: the mixture
/// has no answer, and continuing would replay the question.
pub(crate) const ABSTAIN_BITS: f64 = 2.0;
/// A copy key must be at most this common in the corpus; a common key is not a pointer.
pub(crate) const ATTN_COPY_MAX_COUNT: u32 = 30_000;

/// The head's corpus counts and its lattice.
///
/// One instance per expert. The corpus fields and the lattice are the corpus' and a second expert
/// clones them; `bandwidth`, `power` and `alpha` are the instance's, so `K` experts share one index
/// and one window profile and differ only in how they reweight it.
#[derive(Clone)]
pub(crate) struct CountAttn {
    pub(crate) unigram: Vec<u32>,
    pub(crate) bigram: HashMap<u64, u32>,
    pub(crate) alpha: f64,
    pub(crate) bandwidth: f64,
    pub(crate) power: u32,
    pub(crate) bits: u32,
    pub(crate) lattice: PhaseCells,
}

/// The per-document key index: the exact-match maps for the span copy, and the cell of the key
/// ending one token before each position.
#[derive(Default)]
pub(crate) struct AttnDoc {
    pub(crate) unigram: HashMap<u32, Vec<u32>>,
    pub(crate) bigram: HashMap<u64, Vec<u32>>,
    fold: PhaseFold,
    /// `cells[p]` is the cell of the key `doc[p − LAGS .. p]`: the context of `doc[p]`. The read at
    /// `t` compares `cells[t]` (the context of `t`) against `cells[p]`, whose successor is
    /// `doc[p]`.
    pub(crate) cells: Vec<u32>,
}

impl AttnDoc {
    pub(crate) fn reset(&mut self) {
        self.unigram.clear();
        self.bigram.clear();
        self.fold.reset();
        self.cells.clear();
    }

    /// Index both exact keys ending at `pos`, and record the cell of the context of `pos`.
    pub(crate) fn push(&mut self, doc: &[u32], pos: usize, lattice: &PhaseCells) {
        self.unigram.entry(doc[pos]).or_default().push(pos as u32);
        if pos > 0 {
            self.bigram
                .entry(pack_pair(doc[pos - 1], doc[pos]))
                .or_default()
                .push((pos - 1) as u32);
        }
        self.cells.push(self.fold.cell(lattice));
        self.fold.advance(doc[pos]);
    }
}

pub(crate) fn pack_pair(first: u32, second: u32) -> u64 {
    (u64::from(first) << 32) | u64::from(second)
}

/// The count-attention read: one weighted continuation row.
///
/// `candidates` is `(token, weight)` in descending weight; `total` is the weight sum, the
/// denominator of the cut. `agreement` is `candidates[0].1 / total`; `key_count` is the corpus
/// count of the exact bigram at the key end; `distance` is the nearest neighbour's normalised sign
/// distance, `min h`.
#[derive(Clone, Debug, Default)]
pub(crate) struct AttnRead {
    pub(crate) candidates: Vec<(u32, f64)>,
    pub(crate) total: f64,
    pub(crate) agreement: f64,
    pub(crate) key_count: u32,
    pub(crate) distance: f64,
    pub(crate) alpha: f64,
}

/// The per-thread accumulation buffers: a dense weight row over the vocabulary and the tokens it
/// touched, so a read clears only what it wrote.
#[derive(Default)]
pub(crate) struct AttnScratch {
    weights: Vec<f64>,
    touched: Vec<u32>,
}

impl AttnScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

impl CountAttn {
    /// Count the corpus, build the elliptic lattice, and set the smoothing.
    ///
    /// `bandwidth` and `power` start at [`ATTN_BANDWIDTH`] and [`ATTN_POWER`]; an arm that opens
    /// several experts clones this and overwrites them per slot.
    pub(crate) fn fit(docs: &[&[u32]], vocab: u32, bits: u32, alpha: f64) -> Result<Self, String> {
        let mut unigram = vec![0u32; vocab as usize];
        let mut bigram: HashMap<u64, u32> = HashMap::new();
        for &doc in docs {
            for &token in doc {
                unigram[token as usize] += 1;
            }
            for pair in doc.windows(2) {
                *bigram.entry(pack_pair(pair[0], pair[1])).or_insert(0) += 1;
            }
        }
        let lattice = PhaseCells::new(vocab, bits, ATTN_SHIFT, ATTN_LAGS)
            .ok_or("count attention lattice outside its domain")?;
        Ok(Self {
            unigram,
            bigram,
            alpha,
            bandwidth: ATTN_BANDWIDTH,
            power: ATTN_POWER,
            bits,
            lattice,
        })
    }

    /// The exact cut over the window, weighted by the elliptic sign distance.
    ///
    /// `O(ATTN_WINDOW)` distance evaluations and weight adds; the top-`ATTN_MAX_CANDIDATES`
    /// selection sorts at most `ATTN_WINDOW` touched tokens. Space is one dense weight row per
    /// scratch, `O(vocab)`.
    ///
    /// A read is [`CountAttn::window`] then [`CountAttn::read_profile`]; the split is what lets `K`
    /// experts share the distance pass, so this single-expert form is a test seam and is not the
    /// path the engine runs.
    #[cfg(test)]
    pub(crate) fn read(
        &self,
        index: &AttnDoc,
        doc: &[u32],
        t: usize,
        scratch: &mut AttnScratch,
    ) -> Option<AttnRead> {
        let mut profile = Vec::new();
        let nearest = self.window(index, doc, t, &mut profile)?;
        self.read_profile(doc, t, &profile, nearest, scratch)
    }

    /// The window's dial-free profile: the Hamming distance of every past position's key to the
    /// query's, in ascending position order, and the nearest distance.
    ///
    /// The dials are `bandwidth`, `power` and `alpha`, and none of them touches the distance, so
    /// several experts over one lattice share this pass and reweight it (`read_profile`). Cost is
    /// `O(ATTN_WINDOW)` distance evaluations and no allocation past `profile`'s capacity.
    ///
    /// Returns `None` at position zero and while the index cannot name the query cell.
    ///
    /// The teacher-forced pass pushes the cell of the position it is about to read, so `cells[t]`
    /// exists there. Generation reads one position past the last indexed token, where the query's
    /// cell is the fold's current state: the same value `push` would store, without a token to
    /// index. Refusing that position is what made the head return `None` on every generation step.
    pub(crate) fn window(
        &self,
        index: &AttnDoc,
        doc: &[u32],
        t: usize,
        profile: &mut Vec<(u32, f64)>,
    ) -> Option<f64> {
        if t == 0 {
            return None;
        }
        let query = match index.cells.get(t) {
            Some(&cell) => cell,
            None if t == index.cells.len() => index.fold.cell(&self.lattice),
            None => return None,
        };
        let lo = t.saturating_sub(ATTN_WINDOW);
        profile.clear();
        let bits = f64::from(self.bits);
        let mut nearest = f64::INFINITY;
        for p in lo..t {
            let distance = f64::from((index.cells[p] ^ query).count_ones()) / bits;
            nearest = nearest.min(distance);
            profile.push((doc[p], distance));
        }
        Some(nearest)
    }

    /// One expert's read over a profile: `self.bandwidth` weights the distances and `self.alpha`
    /// backs the row off to the base. Cost is `O(profile.len())` kernel evaluations plus one sort
    /// of the touched tokens, `O(vocab)` space in `scratch`.
    pub(crate) fn read_profile(
        &self,
        doc: &[u32],
        t: usize,
        profile: &[(u32, f64)],
        nearest: f64,
        scratch: &mut AttnScratch,
    ) -> Option<AttnRead> {
        if profile.is_empty() {
            return None;
        }
        let weights = if scratch.weights.len() < self.unigram.len() {
            scratch.weights.resize(self.unigram.len(), 0.0);
            &mut scratch.weights
        } else {
            &mut scratch.weights
        };
        let mut total = 0.0f64;
        for &(token, distance) in profile {
            let weight = 1.0 / (1.0 + distance / self.bandwidth).powi(2);
            if weights[token as usize] == 0.0 {
                scratch.touched.push(token);
            }
            weights[token as usize] += weight;
            total += weight;
        }
        let mut candidates: Vec<(u32, f64)> = scratch
            .touched
            .iter()
            .map(|&token| (token, weights[token as usize]))
            .collect();
        for &token in &scratch.touched {
            weights[token as usize] = 0.0;
        }
        scratch.touched.clear();
        // Descending weight; ties keep token order so the read is deterministic.
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        candidates.truncate(ATTN_MAX_CANDIDATES);
        let best = candidates.first()?.1;
        if candidates.is_empty() || total <= 0.0 {
            return None;
        }
        Some(AttnRead {
            candidates,
            total,
            agreement: best / total,
            key_count: self.key_count(doc, t),
            distance: if nearest.is_finite() { nearest } else { 1.0 },
            alpha: self.alpha,
        })
    }

    /// The corpus count of the exact bigram ending at `t - 1`, the gate's rarity observable.
    fn key_count(&self, doc: &[u32], t: usize) -> u32 {
        if t < 2 {
            return 0;
        }
        self.bigram
            .get(&pack_pair(doc[t - 2], doc[t - 1]))
            .copied()
            .unwrap_or(0)
    }

    /// The earlier occurrence a copy should start after: the rarest distant key with at most
    /// `max_count` corpus occurrences. Returns the source position and the key length.
    pub(crate) fn span_source(
        &self,
        index: &AttnDoc,
        doc: &[u32],
        t: usize,
        max_count: u32,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(u64, usize, usize)> = None;
        for key_len in 1..=ATTN_KEY_LEN_MAX {
            for rho in 4..=ATTN_RHO {
                let Some(end) = t.checked_sub(rho) else {
                    break;
                };
                if end + 1 < key_len {
                    continue;
                }
                let start = end + 1 - key_len;
                let (positions, key_count) = if key_len == 1 {
                    (
                        index.unigram.get(&doc[end]),
                        self.unigram.get(doc[end] as usize).copied().unwrap_or(0),
                    )
                } else {
                    let key = pack_pair(doc[start], doc[end]);
                    (
                        index.bigram.get(&key),
                        self.bigram.get(&key).copied().unwrap_or(0),
                    )
                };
                if key_count == 0 || key_count > max_count {
                    continue;
                }
                let Some(positions) = positions else {
                    continue;
                };
                let cut = positions.partition_point(|&position| (position as usize) < start);
                if cut == 0 {
                    continue;
                }
                let occurrence = positions[cut - 1] as usize;
                // Rarity per named token: a two-token key is not defeated by a common one-token
                // prefix of itself.
                let score = u64::from(key_count) * 2 / key_len as u64;
                let better = match best {
                    None => true,
                    Some((best_score, _, _)) => score < best_score,
                };
                if better {
                    best = Some((score, occurrence, key_len));
                }
            }
        }
        best.map(|(_, occurrence, key_len)| (occurrence + key_len, key_len))
    }

    /// The log-linear pool of the row with the base: `p(y) ∝ base(y) (row(y) / base(y))^power`.
    ///
    /// The row is `(w(y) + alpha * base(y)) / (total + alpha)`, so its ratio to the base is
    /// `r(y) = r_out + w(y) / ((total + alpha) * base(y))` inside the named candidates and
    /// `r_out = alpha / (total + alpha)` outside them. The fold over `power` copies is the
    /// elliptic product of the correction cells, and the normaliser is exact over the candidates
    /// plus the base residual, so the pool costs `O(candidates)` and not `O(vocab)`.
    ///
    /// `base_at` must return the base probability of a named candidate. `power = 1` reproduces
    /// the row; `power > 1` sharpens the correction without adding a member.
    ///
    /// # Complexity
    ///
    /// `O(candidates)` time, one `powi` per candidate, and `O(1)` space.
    pub(crate) fn pool(
        read: &AttnRead,
        y: u32,
        power: u32,
        base: f64,
        base_at: impl Fn(u32) -> f64,
    ) -> f64 {
        if power == 0 {
            return base;
        }
        let exponent = i32::try_from(power).unwrap_or(i32::MAX);
        let denominator = read.total + read.alpha;
        let r_out = read.alpha / denominator;
        let mut z = 0.0f64;
        let mut covered = 0.0f64;
        let mut kept = 0.0f64;
        let mut ratio_y = r_out;
        for &(token, weight) in &read.candidates {
            let b = base_at(token);
            covered += b;
            kept += weight;
            let ratio = if b > 0.0 {
                r_out + weight / (denominator * b)
            } else {
                r_out
            };
            if token == y {
                ratio_y = ratio;
            }
            z += b * ratio.powi(exponent);
        }
        // The candidates are the heaviest rows; the rest of the row keeps the base ratio.
        let tail = (read.total - kept).max(0.0) / denominator;
        let outside = (1.0 - covered).max(0.0);
        z += outside * r_out.powi(exponent) + tail;
        if !z.is_finite() || z <= 0.0 {
            return base;
        }
        let pooled = base * ratio_y.powi(exponent) / z;
        if pooled.is_finite() {
            pooled.clamp(0.0, 1.0)
        } else {
            base
        }
    }

    /// The weighted row at `y`, smoothed by the base with `alpha` pseudo-counts.
    ///
    /// `(w(y) + alpha * base(y)) / (total + alpha)` is a proper distribution whenever `base` is.
    /// This is the specification [`CountAttn::pool`] is checked against at `power = 1`, not a
    /// second read of the engine.
    ///
    /// # Complexity
    ///
    /// `O(distinct continuations)` time for the linear lookup and `O(1)` space.
    #[cfg(test)]
    pub(crate) fn prob(read: Option<&AttnRead>, y: u32, base: f64) -> f64 {
        let Some(read) = read else {
            return base;
        };
        let weight = read
            .candidates
            .iter()
            .find_map(|&(token, weight)| (token == y).then_some(weight))
            .unwrap_or(0.0);
        (weight + read.alpha * base) / (read.total + read.alpha)
    }
}
