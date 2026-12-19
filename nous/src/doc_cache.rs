//! The per-document recency cache: one document's own token counts and its recent window.
//!
//! An n-gram model averages over the corpus, so a token the current document has already repeated
//! several times still carries the corpus prior. A document cache is the local/global split read at
//! the document scale: the counts are the document's own, and the window supplies the candidate set
//! that a conditional model cannot enumerate from a hash table keyed by context.
//!
//! The read is the same smoothed form as a count head, with the document's own mass as the total:
//!
//! ```text
//! p_doc(c) = (count_doc(c) + alpha·p0(c)) / (n_doc + alpha)
//! ```
//!
//! `p0` is the model the cache backs off to. At `n_doc = 0` the read is `p0`, so a cache is a
//! no-op at the start of a document and grows into the document's distribution as it fills.
//!
//! # Domain
//!
//! Counts saturate at `u16::MAX` and the total at `u32::MAX`; a document longer than 4.29 billion
//! tokens or one token repeated more than 65,535 times keeps a correct total but a clipped count.
//! Neither is reachable from a `ClimbMix` document.
//!
//! # Complexity
//!
//! `push`, `count` and `reset` are `O(1)` expected time. `recent` is `O(1)`. Space is
//! `O(distinct tokens in the document + window)`.

use std::collections::HashMap;
use std::collections::VecDeque;

/// One document's token counts and the tail of its stream.
#[derive(Clone, Debug)]
pub struct DocCache {
    counts: HashMap<u32, u16>,
    total: u32,
    recent: VecDeque<u32>,
    width: usize,
}

impl DocCache {
    /// An empty cache whose recent window holds the last `width` tokens.
    ///
    /// # Complexity
    ///
    /// `O(width)` space, `O(1)` time.
    #[must_use]
    pub fn new(width: usize) -> Self {
        Self {
            counts: HashMap::new(),
            total: 0,
            recent: VecDeque::with_capacity(width.max(1)),
            width,
        }
    }

    /// Drop every count: the next token starts a new document.
    ///
    /// # Complexity
    ///
    /// `O(distinct tokens)` time, `O(1)` amortised.
    pub fn reset(&mut self) {
        self.counts.clear();
        self.total = 0;
        self.recent.clear();
    }

    /// Fold one observed token into the document.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected time.
    pub fn push(&mut self, token: u32) {
        let count = self.counts.entry(token).or_insert(0);
        *count = count.saturating_add(1);
        self.total = self.total.saturating_add(1);
        if self.width > 0 {
            if self.recent.len() == self.width {
                self.recent.pop_front();
            }
            self.recent.push_back(token);
        }
    }

    /// How many times the document has shown `token`.
    #[must_use]
    pub fn count(&self, token: u32) -> u16 {
        self.counts.get(&token).copied().unwrap_or(0)
    }

    /// The number of tokens the document has shown.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    /// The last `width` tokens, oldest first.
    pub fn recent(&self) -> impl Iterator<Item = u32> + '_ {
        self.recent.iter().copied()
    }

    /// Every distinct token the document has shown and its count, in unspecified order.
    ///
    /// This is the bag a row read needs: the cache's values are zero outside it, so a caller
    /// that materialises the row over the alphabet writes only these entries and leaves the
    /// rest at the backoff value.
    ///
    /// # Complexity
    ///
    /// `O(distinct tokens)` time and `O(1)` space.
    pub fn iter(&self) -> impl Iterator<Item = (u32, u16)> + '_ {
        self.counts.iter().map(|(&token, &count)| (token, count))
    }

    /// The number of distinct tokens the document has shown.
    #[must_use]
    pub fn distinct(&self) -> usize {
        self.counts.len()
    }
}

/// One document's token counts under exponential forgetting.
///
/// The weight of a token is `n · exp(−(t − last)/τ)`: its count decays with the distance from its
/// last occurrence. The decayed total is maintained incrementally as `M ← M·e^(−1/τ) + 1`, and a
/// cell stores `n` renewed at `last`, so a query costs one `exp` and no scan. That replaces the
/// FIFO window with a smooth kernel: a token 4·τ back carries `e⁻⁴ = 1.8%` of its mass instead of
/// falling off a cliff, and no eviction is needed.
///
/// # Domain
///
/// `τ > 0` and finite; `t − last` is a `u32` distance, so a document longer than 4.29 billion
/// tokens reuses positions. Neither is reachable from a `ClimbMix` document. `weight` is exact in
/// `f64` up to the rounding of one `exp`.
///
/// # Complexity
///
/// `push`, `weight` and `mass` are `O(1)` expected time. `reset` is `O(distinct)`. Space is
/// `O(distinct tokens in the document)`.
#[derive(Clone, Debug)]
pub struct DecayCache {
    cells: HashMap<u32, (f64, u32)>,
    tau: f64,
    decay: f64,
    position: u32,
    mass: f64,
}

impl DecayCache {
    /// An empty cache with time constant `tau` tokens.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    #[must_use]
    pub fn new(tau: f64) -> Self {
        Self {
            cells: HashMap::new(),
            tau,
            decay: (-1.0 / tau).exp(),
            position: 0,
            mass: 0.0,
        }
    }

    /// Drop every count: the next token starts a new document.
    ///
    /// # Complexity
    ///
    /// `O(distinct tokens)` time, `O(1)` amortised.
    pub fn reset(&mut self) {
        self.cells.clear();
        self.position = 0;
        self.mass = 0.0;
    }

    /// Fold one observed token into the cache.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected time.
    pub fn push(&mut self, token: u32) {
        let held = self.weight(token);
        self.cells.insert(token, (held + 1.0, self.position));
        // The token just pushed sits one position back from the next query point, so it enters the
        // mass at `decay`, not at one: `M_{p+1} = decay·M_p + decay`.
        self.mass = self.decay * (self.mass + 1.0);
        self.position = self.position.saturating_add(1);
    }

    /// The decayed count of `token` at the current position.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected time.
    #[must_use]
    pub fn weight(&self, token: u32) -> f64 {
        self.cells.get(&token).map_or(0.0, |&(raw, last)| {
            raw * (-f64::from(self.position.saturating_sub(last)) / self.tau).exp()
        })
    }

    /// The decayed mass of the whole document at the current position.
    ///
    /// # Complexity
    ///
    /// `O(1)` time.
    #[must_use]
    pub const fn mass(&self) -> f64 {
        self.mass
    }
}

/// The most offsets one in-document context pattern may name.
pub const MAX_DOC_PATTERN: usize = 5;

/// The longest history a pattern can reach back over.
pub const MAX_DOC_OFFSET: usize = 8;

/// One document's own context counts: the place cell extended to n-gram and skip-gram contexts.
///
/// A pattern is a list of offsets back from the next token: `[0,1]` is the bigram context, `[0,2]`
/// is the skip-gram `(t−2, t)`, `[0,1,3]` skips the token at distance two. `cells` is keyed by
/// `mix(context, successor)` and `totals` by `mix(context)`. Both tables are document-local, so a
/// collision is bounded by the birthday bound on the document's distinct contexts (a few
/// thousand), not on the corpus. A read happens before the push that consumes the same context, so
/// no lookahead leaks.
///
/// # Domain
///
/// A pattern names at most `MAX_DOC_PATTERN` offsets, each below `MAX_DOC_OFFSET`. A token repeated
/// more than `u32::MAX` times in one document overflows the count and panics in debug; no
/// `ClimbMix` document reaches it.
///
/// # Complexity
///
/// `push` is `O(patterns · pattern length)` expected hash operations; `count`/`total` rebuild one
/// context hash. Space is `O(distinct document contexts)`.
#[derive(Clone, Debug)]
pub struct DocOrders {
    patterns: Vec<Vec<u8>>,
    history: [u32; MAX_DOC_OFFSET],
    filled: usize,
    cells: HashMap<u64, u32>,
    totals: HashMap<u64, u32>,
    types: HashMap<u64, u32>,
}

/// A 64-bit finalizer: two odd multiplies and an xor-shift.
#[inline]
fn mix(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// The key of a context and its successor.
#[inline]
fn cell_key(context: u64, token: u32) -> u64 {
    mix(context ^ u64::from(token).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

impl DocOrders {
    /// An empty table for `patterns`; an empty pattern or one past `MAX_DOC_OFFSET` is dropped.
    ///
    /// # Complexity
    ///
    /// `O(patterns)` time and space.
    #[must_use]
    pub fn new(patterns: &[Vec<u8>]) -> Self {
        let patterns = patterns
            .iter()
            .filter(|pattern| !pattern.is_empty() && pattern.len() <= MAX_DOC_PATTERN)
            .filter(|pattern| {
                pattern
                    .iter()
                    .all(|&offset| usize::from(offset) < MAX_DOC_OFFSET)
            })
            .map(|pattern| {
                let mut sorted = pattern.clone();
                sorted.sort_unstable();
                sorted.dedup();
                sorted
            })
            .collect();
        Self {
            patterns,
            history: [0; MAX_DOC_OFFSET],
            filled: 0,
            cells: HashMap::new(),
            totals: HashMap::new(),
            types: HashMap::new(),
        }
    }

    /// The number of retained patterns.
    #[must_use]
    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    /// Whether no pattern is retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Drop every count: the next token starts a new document.
    ///
    /// # Complexity
    ///
    /// `O(distinct contexts)` time.
    pub fn reset(&mut self) {
        self.history = [0; MAX_DOC_OFFSET];
        self.filled = 0;
        self.cells.clear();
        self.totals.clear();
        self.types.clear();
    }

    /// The hash of pattern `index`, or `None` when the document is shorter than its reach.
    ///
    /// # Complexity
    ///
    /// `O(pattern length)` time.
    #[must_use]
    pub fn context(&self, index: usize) -> Option<u64> {
        let pattern = self.patterns.get(index)?;
        let reach = usize::from(*pattern.last()?) + 1;
        if reach > self.filled {
            return None;
        }
        let mut hash = 0xA076_1D64_78BD_642F;
        for &offset in pattern {
            hash = mix(hash ^ u64::from(self.history[usize::from(offset)]));
        }
        Some(hash)
    }

    /// Fold one observed token into every context it extends.
    ///
    /// # Complexity
    ///
    /// `O(patterns · pattern length)` expected time.
    pub fn push(&mut self, token: u32) {
        for index in 0..self.patterns.len() {
            if let Some(context) = self.context(index) {
                *self.totals.entry(context).or_insert(0) += 1;
                let cell = self.cells.entry(cell_key(context, token)).or_insert(0);
                if *cell == 0 {
                    *self.types.entry(context).or_insert(0) += 1;
                }
                *cell += 1;
            }
        }
        self.history.rotate_right(1);
        self.history[0] = token;
        self.filled = (self.filled + 1).min(MAX_DOC_OFFSET);
    }

    /// The document's count of `token` after pattern `index`.
    ///
    /// # Complexity
    ///
    /// `O(pattern length)` time.
    #[must_use]
    pub fn count(&self, index: usize, token: u32) -> u32 {
        self.context(index).map_or(0, |context| {
            self.cells
                .get(&cell_key(context, token))
                .copied()
                .unwrap_or(0)
        })
    }

    /// The document's distinct successors after pattern `index`: the `k` of absolute discounting.
    ///
    /// # Complexity
    ///
    /// `O(pattern length)` time.
    #[must_use]
    pub fn types(&self, index: usize) -> u32 {
        self.context(index)
            .and_then(|context| self.types.get(&context).copied())
            .unwrap_or(0)
    }

    /// The document's total observations after pattern `index`.
    ///
    /// # Complexity
    ///
    /// `O(pattern length)` time.
    #[must_use]
    pub fn total(&self, index: usize) -> u32 {
        self.context(index)
            .and_then(|context| self.totals.get(&context).copied())
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_is_bounded_and_ordered() {
        let mut cache = DocCache::new(3);
        for token in [1, 2, 3, 4] {
            cache.push(token);
        }
        assert_eq!(cache.recent().collect::<Vec<_>>(), vec![2, 3, 4]);
        assert_eq!(cache.total(), 4, "the window is not the total");
    }

    #[test]
    fn the_count_sees_every_occurrence_not_only_the_window() {
        let mut cache = DocCache::new(2);
        for _ in 0..5 {
            cache.push(7);
        }
        cache.push(8);
        assert_eq!(cache.count(7), 5);
        assert_eq!(cache.recent().collect::<Vec<_>>(), vec![7, 8]);
        assert_eq!(cache.distinct(), 2);
    }

    #[test]
    fn a_reset_drops_the_document() {
        let mut cache = DocCache::new(4);
        cache.push(1);
        cache.push(2);
        cache.reset();
        assert_eq!(cache.count(1), 0);
        assert_eq!(cache.total(), 0);
        assert_eq!(cache.recent().count(), 0);
        assert_eq!(cache.distinct(), 0);
    }

    #[test]
    fn the_bag_iterates_every_distinct_token_once() {
        let mut cache = DocCache::new(0);
        for token in [3, 1, 3, 2, 3] {
            cache.push(token);
        }
        let mut bag: Vec<(u32, u16)> = cache.iter().collect();
        bag.sort_unstable();
        assert_eq!(bag, vec![(1, 1), (2, 1), (3, 3)]);
        assert_eq!(cache.iter().count(), cache.distinct());
    }

    #[test]
    fn a_zero_width_window_still_counts() {
        let mut cache = DocCache::new(0);
        cache.push(1);
        cache.push(1);
        assert_eq!(cache.count(1), 2);
        assert_eq!(cache.total(), 2);
        assert_eq!(cache.recent().count(), 0);
    }

    #[test]
    fn the_decayed_mass_is_the_sum_of_the_decayed_weights() {
        let mut cache = DecayCache::new(1.0);
        cache.push(1);
        cache.push(2);
        let sum = cache.weight(1) + cache.weight(2);
        assert!(
            (sum - cache.mass()).abs() < 1e-12,
            "{sum} vs {}",
            cache.mass()
        );
        assert!((cache.weight(1) - (-2.0f64).exp()).abs() < 1e-12);
        assert!((cache.weight(2) - (-1.0f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn a_renewed_decay_cell_is_the_weight_plus_one() {
        let mut cache = DecayCache::new(2.0);
        cache.push(7);
        cache.push(8);
        let before = cache.weight(7);
        cache.push(7);
        // The renewed cell holds `before + 1` at the push position; one tick of decay follows.
        assert!((cache.weight(7) - (before + 1.0) * (-0.5f64).exp()).abs() < 1e-12);
        assert!((cache.weight(7) - (before + 1.0)).abs() > 0.1);
        assert!(cache.weight(9).abs() < 1e-12);
    }

    #[test]
    fn document_orders_count_only_the_context_before_the_read() {
        // One pattern: the two-token context (t-2, t-1), so the entries are trigrams.
        let mut orders = DocOrders::new(&[vec![0, 1]]);
        for token in [1, 2, 1, 2] {
            orders.push(token);
        }
        // The context is (1, 2): the document has shown (1, 2) -> 1 once.
        assert_eq!(orders.count(0, 1), 1);
        assert_eq!(orders.count(0, 2), 0);
        assert_eq!(orders.total(0), 1);
        orders.push(1);
        // The context is now (2, 1): the document has shown (2, 1) -> 2 once.
        assert_eq!(orders.count(0, 2), 1);
        assert_eq!(
            orders.count(0, 1),
            0,
            "the pushed token must not be visible"
        );
        assert_eq!(orders.total(0), 1);
    }

    #[test]
    fn a_three_token_context_counts_its_successors() {
        let mut orders = DocOrders::new(&[vec![0, 1, 2]]);
        for token in [1, 2, 3, 1, 2, 3] {
            orders.push(token);
        }
        // The last three tokens are (1, 2, 3); the earlier (1, 2, 3) was followed by 1.
        assert_eq!(orders.count(0, 1), 1);
        assert_eq!(orders.count(0, 2), 0);
        assert_eq!(orders.total(0), 1);
    }
}
