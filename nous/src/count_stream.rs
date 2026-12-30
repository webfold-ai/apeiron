//! The exact count fold (`A = I`) over byte contexts, with an interpolated absolute-discounting
//! read.
//!
//! [`CountStream::push`] is the `A = I` transition of the stream: the state is a map from
//! context to counts, and one observation adds one to its tally. Addition commutes, so the fold is
//! order-free, and the state is the `K → ℤ` group of `Substrate.Algebra.Neural.MirasCountLM`
//! (`hebb`, `hebb_comm`). This is the test-time memorizer at its exact learning rule: no gradient,
//! no momentum, no decay; a `push` is the whole update.
//!
//! The read is interpolated absolute discounting, the Kneser–Ney form of
//! `Substrate.Algebra.Neural.KneserNey`:
//!
//! ```text
//! p1(c)     = (c1(c) + alpha) / (N1 + alpha·V)
//! p2(c|b)   = max(c2(b,c) − D2, 0)/N2(b) + (D2·N1plus2(b)/N2(b))·p1(c)
//! p3(c|a,b) = max(c3(a,b,c) − D3, 0)/N3(a,b) + (D3·N1plus3(a,b)/N3(a,b))·p2(c|b)
//! ```
//!
//! `N1plus` is the number of distinct successors of the context. The backoff weight is the mass the
//! discount shaved, `D·N1plus/N`, so each level is a proper distribution
//! (`KneserNey.kn_normalizes`, proved over ℝ for a finite vocabulary in the corpus); [`CountStream::distribution`]
//! sums to one. The discounts are estimated from the count-of-counts `n1/(n1 + 2·n2)`
//! ([`CountStream::derive_discounts`]), not tuned against the held-out split.
//!
//! The read changes as the stream is read: [`CountStream::read`] uses only the counts already
//! pushed, so a caller that predicts before pushing the observed symbol learns at test time. The
//! `push` and `read` are `O(1)` expected in the number of distinct contexts held; the space is
//! `O(distinct unigrams + bigrams + trigrams)`, independent of the sequence length.
//!
//! Grade: `tested` for every Rust body here. The Lean modules named above are `anchor` on this host
//! (no `proof/corpus/.lake`, so no kernel check ran); no theorem refines this body. The executed
//! table is the in-tree [`FreqMap`], whose non-member false-positive rate is `2^-64` and whose
//! counts are exact for inserted keys; the canonical table the Lean refinement names is
//! `Apeiron.Table`. Any comparison against a corpus measures this body, not the canonical one.

#![allow(
    clippy::missing_errors_doc,
    reason = "every `Option` here is the vocabulary or overflow domain stated on the item; a valid \
              symbol is total"
)]

use apeiron::map::freq::FreqMap;

/// One byte-context count stream: unigram, bigram and trigram tables, their context totals and
/// their distinct-successor counts.
///
/// The three tables are the same `A = I` fold at three context lengths. A table entry is a count of
/// observations, not a weight; the read divides at lookup time, so the state is exact `i64`.
#[derive(Clone, Debug)]
pub struct CountStream {
    /// The number of symbols in the alphabet, at most 256.
    vocab: u32,
    /// The add-`alpha` smoothing of the unigram base.
    alpha: f64,
    /// The absolute discount of the bigram level, in `[0, 1]`.
    d_bigram: f64,
    /// The absolute discount of the trigram level, in `[0, 1]`.
    d_trigram: f64,
    /// `c1(symbol)`.
    unigram: FreqMap<u64, i64>,
    /// `c2(prev, symbol)`, keyed by `prev << 8 | symbol`.
    bigram: FreqMap<u64, i64>,
    /// `c3(prev2, prev, symbol)`, keyed by `prev2 << 16 | prev << 8 | symbol`.
    trigram: FreqMap<u64, i64>,
    /// `N2(prev)`, the number of bigram observations in the context.
    bigram_total: FreqMap<u64, i64>,
    /// `N3(prev2, prev)`, the number of trigram observations in the context.
    trigram_total: FreqMap<u64, i64>,
    /// `N1plus2(prev)`, the distinct successors of the bigram context.
    bigram_types: FreqMap<u64, i64>,
    /// `N1plus3(prev2, prev)`, the distinct successors of the trigram context.
    trigram_types: FreqMap<u64, i64>,
    /// `N1`, the total unigram observations.
    unigram_total: i64,
}

/// The default add-`alpha` smoothing of the unigram base.
pub const DEFAULT_ALPHA: f64 = 0.1;

/// The default absolute discount before [`CountStream::derive_discounts`] runs.
pub const DEFAULT_DISCOUNT: f64 = 0.5;

/// The tables and context of one interpolated level.
///
/// Grouping them keeps the read's argument list to `(key, lower)` and makes the two levels at the
/// two orders visibly the same operation.
struct Level<'a> {
    /// `cj(context, symbol)`.
    counts: &'a FreqMap<u64, i64>,
    /// `Nj(context)`.
    totals: &'a FreqMap<u64, i64>,
    /// `N1plusj(context)`.
    types: &'a FreqMap<u64, i64>,
    /// The packed context key.
    context: u64,
    /// The absolute discount of this order.
    discount: f64,
}

impl Level<'_> {
    /// One interpolated level: discounted seen count plus the shaved mass times `lower`.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected time: three table reads.
    #[allow(
        clippy::cast_precision_loss,
        reason = "the counts are below 2^53 in the documented domain; the read is f64 by contract"
    )]
    fn probability(&self, key: u64, lower: f64) -> f64 {
        let total = table_get(self.totals, self.context);
        if total <= 0 {
            return lower;
        }
        let count = table_get(self.counts, key) as f64;
        let seen = (count - self.discount).max(0.0) / total as f64;
        let backoff = self.discount * table_get(self.types, self.context) as f64 / total as f64;
        seen + backoff * lower
    }
}

impl CountStream {
    /// A stream over `vocab` symbols with `alpha = 0.1` and both discounts at `0.5`.
    ///
    /// # Panics
    ///
    /// Panics when `vocab` is zero or above 256: a byte-context stream has at most 256 symbols.
    #[must_use]
    pub fn new(vocab: u32) -> Self {
        assert!(
            (1..=256).contains(&vocab),
            "a byte alphabet has 1..=256 symbols, got {vocab}"
        );
        Self::with_parameters(vocab, DEFAULT_ALPHA, DEFAULT_DISCOUNT, DEFAULT_DISCOUNT)
            .expect("the defaults are in range")
    }

    /// A stream with explicit smoothing and discounts.
    ///
    /// `None` when `vocab` is outside `1..=256`, or when `alpha` is not finite and positive, or when
    /// a discount is not finite and in `[0, 1]`. The read's normalization holds for every discount
    /// in that interval; the choice of discount is the estimator's, not the read's.
    #[must_use]
    pub fn with_parameters(vocab: u32, alpha: f64, d_bigram: f64, d_trigram: f64) -> Option<Self> {
        if !(1..=256).contains(&vocab)
            || !alpha.is_finite()
            || alpha <= 0.0
            || !(0.0..=1.0).contains(&d_bigram)
            || !(0.0..=1.0).contains(&d_trigram)
        {
            return None;
        }
        Some(Self {
            vocab,
            alpha,
            d_bigram,
            d_trigram,
            unigram: FreqMap::with_capacity(8),
            bigram: FreqMap::with_capacity(8),
            trigram: FreqMap::with_capacity(8),
            bigram_total: FreqMap::with_capacity(8),
            trigram_total: FreqMap::with_capacity(8),
            bigram_types: FreqMap::with_capacity(8),
            trigram_types: FreqMap::with_capacity(8),
            unigram_total: 0,
        })
    }

    /// The alphabet size.
    #[must_use]
    pub const fn vocab(&self) -> u32 {
        self.vocab
    }

    /// The add-`alpha` smoothing of the unigram base.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// The `(bigram, trigram)` absolute discounts.
    #[must_use]
    pub const fn discounts(&self) -> (f64, f64) {
        (self.d_bigram, self.d_trigram)
    }

    /// The total number of observations folded.
    #[must_use]
    pub const fn count(&self) -> i64 {
        self.unigram_total
    }

    /// The number of live entries in the unigram, bigram and trigram tables.
    #[must_use]
    pub fn table_len(&self) -> (usize, usize, usize) {
        (self.unigram.len(), self.bigram.len(), self.trigram.len())
    }

    /// The unigram count of `symbol`.
    #[must_use]
    pub fn unigram_count(&self, symbol: u8) -> Option<i64> {
        self.symbol_ok(symbol)?;
        Some(table_get(&self.unigram, u64::from(symbol)))
    }

    /// The bigram count of `symbol` after `prev`.
    #[must_use]
    pub fn bigram_count(&self, prev: u8, symbol: u8) -> Option<i64> {
        self.context_ok(prev, symbol)?;
        Some(table_get(&self.bigram, bigram_key(prev, symbol)))
    }

    /// The trigram count of `symbol` after `(prev2, prev)`.
    #[must_use]
    pub fn trigram_count(&self, prev2: u8, prev: u8, symbol: u8) -> Option<i64> {
        self.context2_ok(prev2, prev, symbol)?;
        Some(table_get(&self.trigram, trigram_key(prev2, prev, symbol)))
    }

    /// The number of distinct successors of the bigram context `prev`.
    #[must_use]
    pub fn bigram_types(&self, prev: u8) -> Option<i64> {
        self.symbol_ok(prev)?;
        Some(table_get(&self.bigram_types, u64::from(prev)))
    }

    /// The number of distinct successors of the trigram context `(prev2, prev)`.
    #[must_use]
    pub fn trigram_types(&self, prev2: u8, prev: u8) -> Option<i64> {
        self.symbol_ok(prev2)?;
        self.symbol_ok(prev)?;
        Some(table_get(&self.trigram_types, bigram_context(prev2, prev)))
    }

    /// Fold one observation `(prev2, prev) -> symbol` into all three tables.
    ///
    /// Every candidate lane is computed before any is stored, so `None` leaves the stream unchanged.
    /// `None` when a symbol is outside the vocabulary or when a count or total would leave `i64`.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected time and space: seven table reads, seven checked adds and at most seven
    /// table writes, each an expected-constant probe.
    #[allow(
        clippy::similar_names,
        reason = "`c1`/`c2`/`c3`, `n2`/`n3` and `t2`/`t3` are the count, total and distinct-type \
                  lanes at orders 1, 2 and 3; renaming them would hide the chain"
    )]
    pub fn push(&mut self, prev2: u8, prev: u8, symbol: u8) -> Option<()> {
        self.context2_ok(prev2, prev, symbol)?;
        let uni_key = u64::from(symbol);
        let bi_key = bigram_key(prev, symbol);
        let tri_key = trigram_key(prev2, prev, symbol);
        let bi_ctx = u64::from(prev);
        let tri_ctx = bigram_context(prev2, prev);

        let c1 = table_get(&self.unigram, uni_key);
        let c2 = table_get(&self.bigram, bi_key);
        let c3 = table_get(&self.trigram, tri_key);
        let n2 = table_get(&self.bigram_total, bi_ctx);
        let n3 = table_get(&self.trigram_total, tri_ctx);
        let t2 = table_get(&self.bigram_types, bi_ctx);
        let t3 = table_get(&self.trigram_types, tri_ctx);

        let c1_next = c1.checked_add(1)?;
        let c2_next = c2.checked_add(1)?;
        let c3_next = c3.checked_add(1)?;
        let n2_next = n2.checked_add(1)?;
        let n3_next = n3.checked_add(1)?;
        let t2_next = if c2 == 0 { t2.checked_add(1)? } else { t2 };
        let t3_next = if c3 == 0 { t3.checked_add(1)? } else { t3 };
        let total_next = self.unigram_total.checked_add(1)?;

        self.unigram.insert(&uni_key, c1_next);
        self.bigram.insert(&bi_key, c2_next);
        self.trigram.insert(&tri_key, c3_next);
        self.bigram_total.insert(&bi_ctx, n2_next);
        self.trigram_total.insert(&tri_ctx, n3_next);
        if c2 == 0 {
            self.bigram_types.insert(&bi_ctx, t2_next);
        }
        if c3 == 0 {
            self.trigram_types.insert(&tri_ctx, t3_next);
        }
        self.unigram_total = total_next;
        Some(())
    }

    /// The interpolated probability of `symbol` after `(prev2, prev)`.
    ///
    /// `None` when a symbol is outside the vocabulary. The result is in `[0, 1]` and the full
    /// distribution over the alphabet sums to one.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected time: seven table reads, independent of the sequence length.
    #[must_use]
    pub fn read(&self, prev2: u8, prev: u8, symbol: u8) -> Option<f64> {
        self.context2_ok(prev2, prev, symbol)?;
        let p1 = self.unigram_probability(symbol);
        let bigram = Level {
            counts: &self.bigram,
            totals: &self.bigram_total,
            types: &self.bigram_types,
            context: u64::from(prev),
            discount: self.d_bigram,
        };
        let p2 = bigram.probability(bigram_key(prev, symbol), p1);
        let trigram = Level {
            counts: &self.trigram,
            totals: &self.trigram_total,
            types: &self.trigram_types,
            context: bigram_context(prev2, prev),
            discount: self.d_trigram,
        };
        Some(trigram.probability(trigram_key(prev2, prev, symbol), p2))
    }

    /// The full read over the alphabet after `(prev2, prev)`.
    ///
    /// `None` when a context symbol is outside the vocabulary. The vector is `vocab` long and sums
    /// to one up to floating-point rounding.
    ///
    /// # Complexity
    ///
    /// `O(vocab)` expected time and space: one [`CountStream::read`] per symbol.
    #[must_use]
    pub fn distribution(&self, prev2: u8, prev: u8) -> Option<Vec<f64>> {
        self.symbol_ok(prev2)?;
        self.symbol_ok(prev)?;
        let mut out = Vec::with_capacity(self.vocab as usize);
        for symbol in 0..=u8::MAX {
            if u32::from(symbol) < self.vocab {
                out.push(self.read(prev2, prev, symbol)?);
            }
        }
        Some(out)
    }

    /// Estimate both discounts from the count-of-counts `n1/(n1 + 2·n2)` and store them.
    ///
    /// `n1` and `n2` are the numbers of table entries seen once and twice. The estimate is clipped
    /// to `[0.1, 0.9]`; `0.5` is returned when the table has no singleton. This is Ney's estimate,
    /// used once after a fit pass; it is not fitted on held-out data.
    ///
    /// # Complexity
    ///
    /// `O(entries)` time over the two tables and `O(1)` space.
    pub fn derive_discounts(&mut self) -> (f64, f64) {
        self.d_bigram = derive_discount(&self.bigram);
        self.d_trigram = derive_discount(&self.trigram);
        (self.d_bigram, self.d_trigram)
    }

    /// The add-`alpha` unigram probability of `symbol`.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected time.
    #[allow(
        clippy::cast_precision_loss,
        reason = "the counts are below 2^53 in the documented domain; the read is f64 by contract"
    )]
    fn unigram_probability(&self, symbol: u8) -> f64 {
        let count = table_get(&self.unigram, u64::from(symbol)) as f64;
        let total = self.unigram_total as f64;
        (count + self.alpha) / (total + self.alpha * f64::from(self.vocab))
    }

    /// Whether `symbol` is in the vocabulary.
    fn symbol_ok(&self, symbol: u8) -> Option<()> {
        (u32::from(symbol) < self.vocab).then_some(())
    }

    /// Whether one context symbol and the target are in the vocabulary.
    fn context_ok(&self, prev: u8, symbol: u8) -> Option<()> {
        self.symbol_ok(prev)?;
        self.symbol_ok(symbol)
    }

    /// Whether both context symbols and the target are in the vocabulary.
    fn context2_ok(&self, prev2: u8, prev: u8, symbol: u8) -> Option<()> {
        self.symbol_ok(prev2)?;
        self.context_ok(prev, symbol)
    }
}

/// The bigram key `prev << 8 | symbol`.
#[inline]
fn bigram_key(prev: u8, symbol: u8) -> u64 {
    u64::from(prev) << 8 | u64::from(symbol)
}

/// The trigram key `prev2 << 16 | prev << 8 | symbol`.
#[inline]
fn trigram_key(prev2: u8, prev: u8, symbol: u8) -> u64 {
    u64::from(prev2) << 16 | u64::from(prev) << 8 | u64::from(symbol)
}

/// The bigram context key `prev2 << 8 | prev`.
#[inline]
fn bigram_context(prev2: u8, prev: u8) -> u64 {
    u64::from(prev2) << 8 | u64::from(prev)
}

/// A table read, zero when absent.
#[inline]
fn table_get(map: &FreqMap<u64, i64>, key: u64) -> i64 {
    map.get(&key).copied().unwrap_or(0)
}

/// Ney's count-of-counts discount, clipped to `[0.1, 0.9]`.
#[allow(
    clippy::cast_precision_loss,
    reason = "the entry counts are far below 2^53 for any table this host can hold"
)]
fn derive_discount(map: &FreqMap<u64, i64>) -> f64 {
    let mut singletons = 0u64;
    let mut doubletons = 0u64;
    for &count in map.values() {
        if count == 1 {
            singletons += 1;
        } else if count == 2 {
            doubletons += 1;
        }
    }
    if singletons == 0 {
        return DEFAULT_DISCOUNT;
    }
    let denominator = singletons + 2 * doubletons;
    (singletons as f64 / denominator as f64).clamp(0.1, 0.9)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The read over a tiny alphabet, as the formula states it, in `f64`.
    #[allow(
        clippy::cast_precision_loss,
        reason = "the oracle is the formula in f64; the tiny test tables are far below 2^53"
    )]
    fn oracle(stream: &CountStream, prev2: u8, prev: u8, symbol: u8) -> f64 {
        let v = f64::from(stream.vocab);
        let c1 = table_get(&stream.unigram, u64::from(symbol)) as f64;
        let p1 = (c1 + stream.alpha) / (stream.unigram_total as f64 + stream.alpha * v);
        let n2 = table_get(&stream.bigram_total, u64::from(prev));
        let p2 = if n2 == 0 {
            p1
        } else {
            let c2 = table_get(&stream.bigram, bigram_key(prev, symbol)) as f64;
            let t2 = table_get(&stream.bigram_types, u64::from(prev)) as f64;
            (c2 - stream.d_bigram).max(0.0) / n2 as f64 + stream.d_bigram * t2 / n2 as f64 * p1
        };
        let context = bigram_context(prev2, prev);
        let n3 = table_get(&stream.trigram_total, context);
        if n3 == 0 {
            return p2;
        }
        let c3 = table_get(&stream.trigram, trigram_key(prev2, prev, symbol)) as f64;
        let t3 = table_get(&stream.trigram_types, context) as f64;
        (c3 - stream.d_trigram).max(0.0) / n3 as f64 + stream.d_trigram * t3 / n3 as f64 * p2
    }

    #[test]
    fn empty_stream_is_uniform() {
        let s = CountStream::new(4);
        for symbol in 0..4 {
            let p = s.read(0, 0, symbol).expect("in range");
            assert!((p - 0.25).abs() < 1e-15, "{p}");
        }
        assert!((s.distribution(0, 0).unwrap().iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn push_matches_the_pairwise_counts() {
        let mut s = CountStream::new(4);
        let obs = [(0u8, 1u8, 2u8), (0, 1, 2), (1, 2, 3), (0, 1, 3)];
        for &(a, b, c) in &obs {
            assert_eq!(s.push(a, b, c), Some(()));
        }
        assert_eq!(s.count(), 4);
        assert_eq!(s.unigram_count(2), Some(2));
        assert_eq!(s.bigram_count(1, 2), Some(2));
        assert_eq!(s.trigram_count(0, 1, 2), Some(2));
        assert_eq!(s.bigram_types(1), Some(2), "successors 2 and 3");
        assert_eq!(s.trigram_types(0, 1), Some(2), "successors 2 and 3");
    }

    #[test]
    fn every_distribution_normalizes() {
        let mut s = CountStream::new(5);
        for &(a, b, c) in &[(0u8, 1u8, 2u8), (0, 1, 2), (1, 2, 3), (2, 3, 4), (4, 0, 1)] {
            assert_eq!(s.push(a, b, c), Some(()));
        }
        for &(a, b) in &[(0u8, 1u8), (1, 2), (3, 4), (4, 0), (2, 2)] {
            let sum: f64 = s.distribution(a, b).unwrap().iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "({a},{b}) sums to {sum}");
        }
    }

    #[test]
    fn read_matches_the_formula() {
        let mut s = CountStream::with_parameters(4, 0.2, 0.4, 0.6).unwrap();
        for &(a, b, c) in &[(0u8, 1u8, 2u8), (0, 1, 2), (1, 2, 3), (0, 1, 3)] {
            assert_eq!(s.push(a, b, c), Some(()));
        }
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    let got = s.read(a, b, c).unwrap();
                    let want = oracle(&s, a, b, c);
                    assert!((got - want).abs() < 1e-15, "({a},{b},{c}): {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn unseen_context_reads_the_lower_order() {
        let mut s = CountStream::new(4);
        assert_eq!(s.push(0, 1, 2), Some(()));
        // `(3, 0)` has no trigram observations, so the read is the bigram after 0, which is also
        // unseen and falls to the unigram.
        let p = s.read(3, 0, 2).unwrap();
        let p1 = s.read(2, 2, 2).unwrap();
        assert!((p - p1).abs() < 1e-15);
    }

    #[test]
    fn one_observation_splits_the_mass_by_the_discount() {
        let mut s = CountStream::with_parameters(2, 0.5, 0.25, 0.25).unwrap();
        assert_eq!(s.push(0, 0, 0), Some(()));
        // Unigram: p1(0) = 1.5/2.0, p1(1) = 0.5/2.0 (N = 1, alpha = 0.5, V = 2).
        let p1_0 = 1.5 / 2.0;
        let p1_1 = 0.5 / 2.0;
        let p2_0 = (1.0 - 0.25) + 0.25 * p1_0;
        let p2_1 = 0.25 * p1_1;
        // Trigram: identical, with the bigram as the lower order.
        let p3_0 = (1.0 - 0.25) + 0.25 * p2_0;
        let p3_1 = 0.25 * p2_1;
        assert!((s.read(0, 0, 0).unwrap() - p3_0).abs() < 1e-15);
        assert!((s.read(0, 0, 1).unwrap() - p3_1).abs() < 1e-15);
        assert!((p3_0 + p3_1 - 1.0).abs() < 1e-15);
    }

    #[test]
    fn discounts_derive_from_the_count_of_counts() {
        let mut s = CountStream::new(4);
        // The bigram table gets counts 2, 1 and 1: n1 = 2, n2 = 1, so D = 2/(2 + 2) = 0.5.
        for &(b, c) in &[(0u8, 0u8), (0, 0), (0, 1), (0, 2)] {
            assert_eq!(s.push(0, b, c), Some(()));
        }
        let (d2, _) = s.derive_discounts();
        assert!((d2 - 0.5).abs() < 1e-15, "{d2}");
    }

    #[test]
    fn out_of_vocabulary_refuses_without_changing_the_state() {
        let mut s = CountStream::new(2);
        assert_eq!(s.push(0, 0, 2), None);
        assert_eq!(s.count(), 0);
        assert_eq!(s.read(0, 0, 2), None);
        assert_eq!(s.distribution(2, 0), None);
    }

    #[test]
    fn a_full_lane_refuses_atomically() {
        let mut s = CountStream::new(2);
        assert_eq!(s.push(0, 0, 0), Some(()));
        s.unigram_total = i64::MAX;
        let before = s.clone();
        assert_eq!(s.push(0, 0, 0), None, "the total leaves i64");
        assert_eq!(s.count(), before.count());
        assert_eq!(s.unigram_count(0), before.unigram_count(0));
        assert_eq!(s.bigram_count(0, 0), before.bigram_count(0, 0));
        assert_eq!(s.trigram_count(0, 0, 0), before.trigram_count(0, 0, 0));
    }
}
