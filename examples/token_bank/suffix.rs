//! Exact longest-suffix counts over the fit stream.
//!
//! # Mechanism
//!
//! The fixed order-4 table is a suffix model truncated at four tokens: a context the corpus has
//! not seen backs off to a shorter row, and at `Assistant:` every prompt shares one row. This
//! module keeps the whole suffix, so the read is the count over the **longest** suffix of the
//! current context that occurs in the fit stream, with the shorter lengths as the backoff.
//!
//! The index is a suffix array: every suffix start in lexicographic order, built by prefix
//! doubling with a stable counting sort. A read binary-searches the range of suffixes that start
//! with a candidate suffix, counts the token after each occurrence, and returns the first length,
//! longest first, whose successor count reaches `min_count`. The count is exact; a hash collision
//! cannot contribute because the search compares the tokens, not a hash.
//!
//! # Read
//!
//! `SuffixRead::prob(y) = (count(y) + alpha * base(y)) / (total + alpha)`: a convex average of
//! the longest match's empirical next-token distribution and the caller's exact-table read. It is
//! a proper distribution over the alphabet, so the base expert can carry it without a second
//! normalization, and an unseen token keeps `alpha * base / (total + alpha)`.
//!
//! # Complexity
//!
//! Build: `O(n log n)` time and `O(n)` space for `n` fit tokens, with a stable counting sort per
//! doubling pass; the arrays are three `u32` per token (`sa`, `rank`, `tmp`).
//! `read` does at most `max_order` binary searches, each `O(log n)` comparisons of at most
//! `max_order` tokens, then one pass over the matched occurrences. Space per read is the successor
//! table, at most `SUFFIX_READ_CAP` cells.
//!
//! The array is built from the same stream the exact table reads, so the two agree on document
//! separators and on the token alphabet.

/// The longest suffix the read tries. A longer context costs only the binary search.
pub(crate) const SUFFIX_MAX_ORDER: usize = 64;
/// The most successor cells one read returns. Beyond this the read keeps the first occurrences,
/// which is a proper distribution over the counted cells; the cap bounds the per-token work.
pub(crate) const SUFFIX_READ_CAP: usize = 256;
/// The most occurrences one read visits. A short suffix can occur millions of times; the first
/// `SUFFIX_VISIT_CAP` occurrences are a deterministic sample in suffix-array order.
pub(crate) const SUFFIX_VISIT_CAP: usize = 4096;

/// A suffix array over the fit stream, with the stream borrowed for comparison and successors.
pub(crate) struct SuffixIndex<'a> {
    text: &'a [u32],
    /// Suffix starts in lexicographic order.
    sa: Vec<u32>,
}

/// One longest-suffix read: the successor counts, their total, and the matched length.
#[derive(Clone, Debug)]
pub(crate) struct SuffixRead {
    pub(crate) counts: Vec<(u32, u32)>,
    pub(crate) total: u32,
    pub(crate) order: usize,
}

impl SuffixRead {
    /// The probability of `token` under the read, smoothed by the caller's `base` distribution.
    ///
    /// # Complexity
    ///
    /// `O(SUFFIX_READ_CAP)` time, `O(1)` space.
    pub(crate) fn prob(&self, token: u32, base: f64, alpha: f64) -> f64 {
        let count = self
            .counts
            .iter()
            .find(|&&(seen, _)| seen == token)
            .map_or(0, |&(_, count)| count);
        (f64::from(count) + alpha * base) / (f64::from(self.total) + alpha)
    }
}

impl<'a> SuffixIndex<'a> {
    /// Build the suffix array over `text`; `u32::MAX` is the document separator.
    ///
    /// # Complexity
    ///
    /// `O(n log n)` time and `O(n)` space for `n = text.len()`, with three `u32` arrays and a
    /// rank-sized counting buffer. The doubling stops as soon as every rank is distinct.
    pub(crate) fn build(text: &'a [u32]) -> Self {
        let n = text.len();
        let mut sa: Vec<u32> = (0..n as u32).collect();
        if n < 2 {
            return Self { text, sa };
        }
        // The separator compares greater than every token in `cmp_suffix` (it is `u32::MAX`), so
        // its initial rank must also be greater. Token ids are below 2^16 in this corpus.
        let separator_rank = text
            .iter()
            .filter(|&&token| token != u32::MAX)
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(2);
        let mut rank: Vec<u32> = text
            .iter()
            .map(|&token| {
                if token == u32::MAX {
                    separator_rank
                } else {
                    token.saturating_add(1)
                }
            })
            .collect();
        let mut tmp = vec![0u32; n];
        let mut count: Vec<u32> = Vec::new();
        let mut k = 1usize;
        while k < n {
            let max_rank = rank.iter().copied().max().unwrap_or(0) as usize;
            // Keys are `rank + 1` (the end of text is key zero), so the last key is
            // `max_rank + 1` and `count[key + 1]` needs `max_rank + 3` cells.
            let width = max_rank + 3;

            // Stable sort by the second key, `rank[i + k]`, with the end of text as key zero.
            count.clear();
            count.resize(width, 0);
            for i in 0..n {
                let key = if i + k < n { rank[i + k] + 1 } else { 0 };
                count[key as usize + 1] += 1;
            }
            for i in 1..width {
                count[i] += count[i - 1];
            }
            for i in 0..n {
                let key = if i + k < n { rank[i + k] + 1 } else { 0 };
                tmp[count[key as usize] as usize] = i as u32;
                count[key as usize] += 1;
            }

            // Stable sort by the first key, `rank[i]`, preserving the second-key order.
            count.clear();
            count.resize(width, 0);
            for &index in &tmp {
                let key = rank[index as usize] + 1;
                count[key as usize + 1] += 1;
            }
            for i in 1..width {
                count[i] += count[i - 1];
            }
            for &index in &tmp {
                let key = rank[index as usize] + 1;
                sa[count[key as usize] as usize] = index;
                count[key as usize] += 1;
            }

            // The first counting sort's output is dead after the second sort, so `tmp` is free
            // to hold the new ranks; the old ranks are not read again.
            tmp[sa[0] as usize] = 0;
            for j in 1..n {
                let a = sa[j - 1] as usize;
                let b = sa[j] as usize;
                let a_pair = (rank[a], if a + k < n { rank[a + k] } else { u32::MAX });
                let b_pair = (rank[b], if b + k < n { rank[b + k] } else { u32::MAX });
                tmp[b] = tmp[a] + u32::from(a_pair != b_pair);
            }
            std::mem::swap(&mut rank, &mut tmp);
            if rank[sa[n - 1] as usize] == n as u32 - 1 {
                break;
            }
            k = k.saturating_mul(2);
        }
        Self { text, sa }
    }

    /// Compare the suffix at `pos` with `query`; a suffix shorter than the query is less.
    ///
    /// # Complexity
    ///
    /// `O(query.len())` time, `O(1)` space.
    fn cmp_suffix(&self, pos: usize, query: &[u32]) -> std::cmp::Ordering {
        let end = (pos + query.len()).min(self.text.len());
        for offset in pos..end {
            let order = self.text[offset].cmp(&query[offset - pos]);
            if order != std::cmp::Ordering::Equal {
                return order;
            }
        }
        if pos + query.len() <= self.text.len() {
            std::cmp::Ordering::Equal
        } else {
            std::cmp::Ordering::Less
        }
    }

    /// The suffix-array range whose suffixes start with `query`.
    ///
    /// # Complexity
    ///
    /// `O(query.len() · log n)` time, `O(1)` space: two binary searches over `sa`.
    fn range(&self, query: &[u32]) -> (usize, usize) {
        let lo = self.sa.partition_point(|&pos| {
            self.cmp_suffix(pos as usize, query) == std::cmp::Ordering::Less
        });
        let hi = self.sa.partition_point(|&pos| {
            self.cmp_suffix(pos as usize, query) != std::cmp::Ordering::Greater
        });
        (lo, hi)
    }

    /// The longest suffix read for `context`, or `None` when no length in
    /// `min_order..=max_order` reaches `min_count`.
    ///
    /// `max_order` is clamped to [`SUFFIX_MAX_ORDER`] and to the context length. Lengths are
    /// tried longest first; the first with at least `min_count` successor tokens wins, so the
    /// returned `order` is the longest match that has evidence, not the longest match alone.
    /// `min_order` keeps a sparse short match from replacing the exact table's fitted 4-gram.
    ///
    /// # Complexity
    ///
    /// `O(max_order · (max_order · log n + SUFFIX_VISIT_CAP))` time and
    /// `O(SUFFIX_READ_CAP)` space.
    pub(crate) fn read(
        &self,
        context: &[u32],
        max_order: usize,
        min_order: usize,
        min_count: u32,
    ) -> Option<SuffixRead> {
        let max = max_order.min(context.len()).min(SUFFIX_MAX_ORDER);
        let floor = min_order.max(1).min(max);
        let need = min_count.max(1) as usize;
        for order in (floor..=max).rev() {
            let query = &context[context.len() - order..];
            let (lo, hi) = self.range(query);
            if hi - lo < need {
                continue;
            }
            let mut counts: Vec<(u32, u32)> = Vec::new();
            let mut total = 0u32;
            for &start in self.sa[lo..hi].iter().take(SUFFIX_VISIT_CAP) {
                let at = start as usize + order;
                if at >= self.text.len() {
                    continue;
                }
                let token = self.text[at];
                if token == u32::MAX {
                    continue;
                }
                total += 1;
                if let Some(slot) = counts.iter_mut().find(|(seen, _)| *seen == token) {
                    slot.1 += 1;
                } else if counts.len() < SUFFIX_READ_CAP {
                    counts.push((token, 1));
                }
            }
            if (total as usize) < need {
                continue;
            }
            // The cap may have dropped successor cells; keep the distribution proper over the
            // cells that were counted.
            let counted: u32 = counts.iter().map(|&(_, count)| count).sum();
            if counted == 0 {
                continue;
            }
            counts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            return Some(SuffixRead {
                counts,
                total: counted,
                order,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted_suffixes(text: &[u32]) -> Vec<u32> {
        let mut order: Vec<u32> = (0..text.len() as u32).collect();
        order.sort_by(|&a, &b| text[a as usize..].cmp(&text[b as usize..]));
        order
    }

    #[test]
    fn suffix_array_matches_the_sorted_suffixes() {
        let text = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, u32::MAX, 3, 1, 4];
        let index = SuffixIndex::build(&text);
        assert_eq!(index.sa, sorted_suffixes(&text));
    }

    #[test]
    fn the_read_counts_the_successors_of_the_context() {
        let text = [u32::MAX, 1, 2, 3, 1, 2, 4, u32::MAX, 1, 2, 3];
        let index = SuffixIndex::build(&text);
        let read = index.read(&[1, 2], 2, 1, 2).expect("two occurrences");
        assert_eq!(read.order, 2);
        assert_eq!(read.total, 3);
        assert_eq!(read.counts, vec![(3, 2), (4, 1)]);
    }

    #[test]
    fn the_read_backs_off_to_the_longest_length_with_evidence() {
        let text = [9, 1, 2, 3, 1, 2, 4];
        let index = SuffixIndex::build(&text);
        // The three-token context occurs once; the two-token context occurs twice and wins.
        let read = index.read(&[9, 1, 2], 3, 1, 2).expect("backoff");
        assert_eq!(read.order, 2);
        assert_eq!(read.counts, vec![(3, 1), (4, 1)]);
    }

    #[test]
    fn the_read_prefers_a_longer_context_when_both_have_evidence() {
        let text = [1, 5, 6, 1, 5, 7, 1, 2, 3, 1, 2, 4];
        let index = SuffixIndex::build(&text);
        let read = index.read(&[1, 5], 2, 1, 2).expect("two occurrences");
        assert_eq!(read.order, 2);
        assert_eq!(read.counts, vec![(6, 1), (7, 1)]);
    }

    #[test]
    fn the_read_does_not_predict_a_document_separator() {
        let text = [1, 2, u32::MAX, 1, 2, 3];
        let index = SuffixIndex::build(&text);
        let read = index.read(&[1, 2], 2, 1, 1).expect("one successor");
        assert_eq!(read.total, 1);
        assert_eq!(read.counts, vec![(3, 1)]);
    }

    #[test]
    fn the_read_probability_sums_to_one() {
        let read = SuffixRead {
            counts: vec![(1, 3), (2, 1)],
            total: 4,
            order: 2,
        };
        let alpha = 0.5;
        let base = 0.25;
        let sum: f64 = (0..4).map(|token| read.prob(token, base, alpha)).sum();
        assert!((sum - 1.0).abs() < 1e-12, "sum {sum}");
    }
}
