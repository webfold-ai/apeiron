//! Count attention: a precision cell selects the key, the exact row is the read.

use crate::*;

/// The components of the `convex` read: the KN base, the document counts, the decay caches and the
/// in-document n-gram contexts.
pub(crate) const MAX_EXPERTS: usize = 24;
/// Half-bit surprise bins from 0 to 24 bits/token; the last bin holds the tail.
pub(crate) const SURPRISE_BINS: usize = 49;

/// The count attention head: a document-local, content-keyed copy whose read is the exact row.
///
/// At position `t` a cell `(key length, query offset rho)` takes the key ending at `t - rho`, finds
/// its earlier occurrences in the document, and reads the token that followed each one. The cell is
/// scored by the key's corpus rarity and its fitted top-1 precision; the best cell selects the key
/// and the read is that key's exact continuation row:
///
/// ```text
/// p(y | key) = c(key, y) / c(key, ·) = softmax_y(log c(key, y))
/// ```
///
/// the cut at temperature 1. The read offset is fixed at one token: an offset above one is the
/// conditional at a different horizon, which is not the token the mixture scores. The row is
/// smoothed by the base with a pseudo-count, `(c(y) + alpha * base(y)) / (total + alpha)`, so a
/// continuation the key never showed keeps base mass and a broad row falls back to the base.
pub(crate) const ATTN_KEY_LEN_MAX: usize = 2;
pub(crate) const ATTN_RHO: usize = 12;
pub(crate) const ATTN_CELLS: usize = ATTN_KEY_LEN_MAX * ATTN_RHO;
/// Rarity buckets over the key's corpus count: a repeated common n-gram is noise, a repeated rare
/// key is a pointer.
pub(crate) const ATTN_BUCKETS: [(u32, u32); 8] = [
    (0, 10),
    (10, 100),
    (100, 1_000),
    (1_000, 3_000),
    (3_000, 10_000),
    (10_000, 30_000),
    (30_000, 100_000),
    (100_000, u32::MAX),
];
/// The most recent earlier occurrences a key's row counts. A key repeated more often keeps its
/// most recent continuations; the cut is exact over that support.
pub(crate) const ATTN_MAX_CANDIDATES: usize = 32;
/// The pseudo-count of base mass in the read. `alpha = 1` trusts a row of three occurrences at
/// three quarters; a larger value keeps more of the base for the same evidence.
pub(crate) const ATTN_ALPHA: f64 = 1.0;
/// A chat answer cue with less than this much mass on its best first token abstains: the mixture
/// has no answer, and continuing would replay the question.
pub(crate) const ABSTAIN_BITS: f64 = 2.0;
/// A copy key must be at most this common in the corpus; a common key is not a pointer.
pub(crate) const ATTN_COPY_MAX_COUNT: u32 = 30_000;
/// The precision fit samples every this many positions of the fit corpus.
pub(crate) const ATTN_FIT_STRIDE: usize = 8;

/// Fitted count attention: the precision table and the corpus counts that set a key's rarity.
pub(crate) struct CountAttn {
    /// `ATTN_CELLS * ATTN_BUCKETS.len()`, top-1 precision per cell and rarity bucket.
    pub(crate) precision: Vec<f64>,
    pub(crate) unigram: Vec<u32>,
    pub(crate) bigram: HashMap<u64, u32>,
    pub(crate) total: u64,
    pub(crate) alpha: f64,
}

/// The per-document key index: every key occurrence in order, so a query can bisect for the
/// occurrences of its key.
#[derive(Default)]
pub(crate) struct AttnDoc {
    pub(crate) unigram: HashMap<u32, Vec<u32>>,
    pub(crate) bigram: HashMap<u64, Vec<u32>>,
}

impl AttnDoc {
    pub(crate) fn reset(&mut self) {
        self.unigram.clear();
        self.bigram.clear();
    }

    /// Index both keys ending at `pos`.
    pub(crate) fn push(&mut self, doc: &[u32], pos: usize) {
        self.unigram.entry(doc[pos]).or_default().push(pos as u32);
        if pos > 0 {
            self.bigram
                .entry(pack_pair(doc[pos - 1], doc[pos]))
                .or_default()
                .push((pos - 1) as u32);
        }
    }
}

pub(crate) fn pack_pair(first: u32, second: u32) -> u64 {
    (u64::from(first) << 32) | u64::from(second)
}

pub(crate) fn attn_cell(key_len: usize, rho: usize) -> usize {
    (key_len - 1) * ATTN_RHO + (rho - 1)
}

pub(crate) fn attn_bucket(count: u32) -> usize {
    ATTN_BUCKETS
        .iter()
        .position(|&(low, high)| count >= low && count < high)
        .unwrap_or(ATTN_BUCKETS.len() - 1)
}

/// The count-attention read: one key's exact continuation row.
///
/// `candidates` is `(token, count)` in descending count, most recent first on ties; `total` is the
/// row's count sum, the denominator of the cut. `agreement` is `candidates[0].1 / total`, the row's
/// top-1 share; `key_count` and `cell` are the selected cell's, carried for the gate.
#[derive(Clone, Debug, Default)]
pub(crate) struct AttnRead {
    pub(crate) candidates: Vec<(u32, u32)>,
    pub(crate) total: u32,
    pub(crate) agreement: f64,
    pub(crate) key_count: u32,
    pub(crate) cell: usize,
    pub(crate) alpha: f64,
}

impl CountAttn {
    /// Count the corpus, then fit each cell's top-1 precision over sampled fit positions.
    ///
    /// The fit samples one occurrence per cell, the key's most recent earlier occurrence, and
    /// records whether the cell named the next token. That is the cell's measured accuracy, which
    /// ranks the cells for a query and calibrates nothing on its own: the read is the row.
    pub(crate) fn fit(docs: &[&[u32]], vocab: u32, threads: usize, alpha: f64) -> Self {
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
        let total: u64 = unigram.iter().map(|&count| u64::from(count)).sum();
        let slots = ATTN_CELLS * ATTN_BUCKETS.len();
        let mut attn = Self {
            precision: vec![0.0; slots],
            unigram,
            bigram,
            total,
            alpha,
        };
        let workers = threads.max(1).min(docs.len().max(1));
        let parts: Vec<(Vec<u64>, Vec<u64>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|worker| {
                    let attn = &attn;
                    scope.spawn(move || {
                        let mut fires = vec![0u64; slots];
                        let mut hits = vec![0u64; slots];
                        let mut index = AttnDoc::default();
                        let mut buf = Vec::new();
                        let mut doc_index = worker;
                        while doc_index < docs.len() {
                            let doc = docs[doc_index];
                            index.reset();
                            let mut pushed = 0usize;
                            for t in (1..doc.len()).step_by(ATTN_FIT_STRIDE) {
                                while pushed < t {
                                    index.push(doc, pushed);
                                    pushed += 1;
                                }
                                attn.fires(&index, doc, t, &mut buf);
                                let y = doc[t];
                                for &(cell, candidate, key_count) in &buf {
                                    let slot = cell * ATTN_BUCKETS.len() + attn_bucket(key_count);
                                    fires[slot] += 1;
                                    hits[slot] += u64::from(candidate == y);
                                }
                            }
                            doc_index += workers;
                        }
                        (hits, fires)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("count attention worker"))
                .collect()
        });
        let mut hits = vec![0u64; slots];
        let mut fires = vec![0u64; slots];
        for (part_hits, part_fires) in parts {
            for slot in 0..slots {
                hits[slot] += part_hits[slot];
                fires[slot] += part_fires[slot];
            }
        }
        for slot in 0..slots {
            // Add-one prior: a cell that fired three times cannot outrank one that fired
            // thousands, and no cell is exactly certain.
            attn.precision[slot] = (hits[slot] as f64 + 0.5) / (fires[slot] as f64 + 1.0);
        }
        attn
    }

    /// All firing `(cell, candidate, key corpus count)` triples at position `t`.
    ///
    /// One occurrence per cell: the key's most recent earlier occurrence, read one token ahead.
    /// The precision the fit measures is this candidate's accuracy.
    pub(crate) fn fires(
        &self,
        index: &AttnDoc,
        doc: &[u32],
        t: usize,
        out: &mut Vec<(usize, u32, u32)>,
    ) {
        out.clear();
        for key_len in 1..=ATTN_KEY_LEN_MAX {
            for rho in 1..=ATTN_RHO {
                let Some((positions, key_count, start)) = self.lookup(index, doc, t, key_len, rho)
                else {
                    continue;
                };
                let cut = positions.partition_point(|&position| (position as usize) < start);
                if cut == 0 {
                    continue;
                }
                let read = positions[cut - 1] as usize + key_len;
                if read < t {
                    out.push((attn_cell(key_len, rho), doc[read], key_count));
                }
            }
        }
    }

    /// The earlier occurrences of the key `(key_len, rho)` ending before `t`, its corpus count and
    /// the key's start position.
    ///
    /// # Complexity
    ///
    /// `O(log n)` time to bisect the occurrence list, `O(1)` space.
    fn lookup<'a>(
        &self,
        index: &'a AttnDoc,
        doc: &[u32],
        t: usize,
        key_len: usize,
        rho: usize,
    ) -> Option<(&'a [u32], u32, usize)> {
        let end = t.checked_sub(rho)?;
        if end + 1 < key_len {
            return None;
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
        Some((positions?, key_count, start))
    }

    /// The exact cut: the selected key's continuation row over its earlier occurrences.
    ///
    /// The cell is chosen by `-log2 p(key) + log2 precision(cell, bucket)`, the rarity term the
    /// bank's fitted score uses. The read is the row of the selected key at read offset one,
    /// `c(y) / total`, carried with the pseudo-count `alpha` so `prob` can smooth it against the
    /// base.
    ///
    /// # Complexity
    ///
    /// `O(ATTN_CELLS log n)` for the cell scan and `O(ATTN_MAX_CANDIDATES^2)` for the row (the
    /// linear lookup over at most 32 named continuations); space is `O(distinct continuations)`.
    pub(crate) fn read(&self, index: &AttnDoc, doc: &[u32], t: usize) -> Option<AttnRead> {
        let mut best: Option<(f64, usize, u32, usize, usize)> = None;
        for key_len in 1..=ATTN_KEY_LEN_MAX {
            for rho in 1..=ATTN_RHO {
                let Some((positions, key_count, start)) = self.lookup(index, doc, t, key_len, rho)
                else {
                    continue;
                };
                let cut = positions.partition_point(|&position| (position as usize) < start);
                if cut == 0 {
                    continue;
                }
                let cell = attn_cell(key_len, rho);
                let precision = self.precision[cell * ATTN_BUCKETS.len() + attn_bucket(key_count)];
                let rarity = -(f64::from(key_count.max(1)) / self.total as f64).log2();
                let score = rarity + precision.max(1e-6).log2();
                let better = match best {
                    None => true,
                    Some((best_score, ..)) => score > best_score,
                };
                if better {
                    best = Some((score, cell, key_count, key_len, rho));
                }
            }
        }
        let (_, cell, key_count, key_len, rho) = best?;
        let (positions, _, start) = self.lookup(index, doc, t, key_len, rho)?;
        let cut = positions.partition_point(|&position| (position as usize) < start);
        let mut candidates: Vec<(u32, u32)> = Vec::new();
        let mut total = 0u32;
        for &position in positions[..cut].iter().rev().take(ATTN_MAX_CANDIDATES) {
            let read = position as usize + key_len;
            if read >= t {
                continue;
            }
            let token = doc[read];
            match candidates.iter_mut().find(|(seen, _)| *seen == token) {
                Some((_, count)) => *count += 1,
                None => candidates.push((token, 1)),
            }
            total += 1;
        }
        // Descending count; the sort is stable, so ties keep the most recent continuation first.
        candidates.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        let best_count = candidates.first()?.1;
        Some(AttnRead {
            candidates,
            total,
            agreement: f64::from(best_count) / f64::from(total),
            key_count,
            cell,
            alpha: self.alpha,
        })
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
                let Some((positions, key_count, start)) = self.lookup(index, doc, t, key_len, rho)
                else {
                    continue;
                };
                if key_count == 0 || key_count > max_count {
                    continue;
                }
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

    /// The row at `y`, smoothed by the base row with `alpha` pseudo-counts.
    ///
    /// `(c(y) + alpha * base(y)) / (total + alpha)` is a proper distribution whenever `base` is:
    /// the observed counts supply `total/(total + alpha)` and the base supplies the rest. An
    /// unseen continuation keeps the base model's own density rather than zero, and a row backed
    /// by one occurrence does not claim the whole mass.
    ///
    /// # Complexity
    ///
    /// `O(distinct continuations)` time for the linear lookup and `O(1)` space.
    pub(crate) fn prob(read: Option<&AttnRead>, y: u32, base: f64) -> f64 {
        let Some(read) = read else {
            return base;
        };
        let count = read
            .candidates
            .iter()
            .find_map(|&(token, count)| (token == y).then_some(count))
            .unwrap_or(0);
        (f64::from(count) + read.alpha * base) / (f64::from(read.total) + read.alpha)
    }
}
