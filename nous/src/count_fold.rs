//! The order-`k` count fold: the same `A = I` accumulation and interpolated absolute-discounting
//! read as [`crate::count_stream`], with the context length as a parameter instead of three fixed
//! tables.
//!
//! [`CountFold::push`] folds one byte into every level whose context is available. The context is
//! the tail of the stream since the last [`CountFold::reset`]; at a document start the shorter
//! levels still update and the missing longer levels are skipped. The read is
//!
//! ```text
//! p1(c)   = (c1(c) + alpha) / (N1 + alpha·V)
//! pj(c|h) = max(cj(h,c) − Dj, 0)/Nj(h) + (Dj·Tj(h)/Nj(h))·p(j−1)(c|h')
//! ```
//!
//! for every `j` whose context `h` is present, with `Tj(h)` the number of distinct successors of
//! `h`. The discount is the count-of-counts estimate `D = n1/(n1 + 2·n2)`, derived from a fit
//! table and then frozen.
//!
//! # The optional top-level cell
//!
//! [`CountFold::with_cells`] partitions only the longest level by a `cell_bits`-bit key set with
//! [`CountFold::set_cell`]; every shorter level stays global. A read whose `(cell, context)` is
//! unseen therefore backs off through the same global shorter levels as an unconditioned fold. The
//! cell is the soft-key hook: a sketch of a longer window can select the class of the text without
//! duplicating the lower-order tables.
//!
//! # Domain
//!
//! `order ∈ 1..=8`: a `u64` key holds at most eight bytes, seven of context plus the symbol. A
//! symbol outside `vocab` refuses and leaves the state unchanged, as does any count that would
//! leave `i64`. A cell must fit above the longest key: `order + cell_bits/8 ≤ 8` bytes, so order 8
//! admits no cell.
//!
//! # Complexity
//!
//! `push` and `read` are `O(order)` expected time, independent of the sequence length. The space is
//! `O(distinct n-grams)` over the levels actually reached.
//!
//! Grade: `tested`. The Lean normalization statement is
//! `Substrate.Algebra.Neural.KneserNey.kn_normalizes`, an `anchor` on this host; no theorem refines
//! this body.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "counts are below 2^53 and vocab is at most 256 by construction; the casts are exact \
              in that domain, and the read is f64 by contract"
)]

use apeiron::map::freq::FreqMap;

/// The default add-`alpha` smoothing of the unigram base.
pub const DEFAULT_ALPHA: f64 = 0.1;

/// The default absolute discount before [`CountFold::derive_discounts`] runs.
pub const DEFAULT_DISCOUNT: f64 = 0.5;

/// The largest supported order: seven context bytes and one symbol fit a `u64`.
pub const MAX_ORDER: usize = 8;

/// One context length: `counts` keyed by context-symbol, and the context totals and distinct
/// successors keyed by context alone.
#[derive(Clone, Debug)]
struct Level {
    counts: FreqMap<u64, i64>,
    totals: FreqMap<u64, i64>,
    types: FreqMap<u64, i64>,
    discount: f64,
}

impl Level {
    fn new(discount: f64) -> Self {
        Self {
            counts: FreqMap::with_capacity(8),
            totals: FreqMap::with_capacity(8),
            types: FreqMap::with_capacity(8),
            discount,
        }
    }
}

/// One pending level write, computed before any lane is stored.
#[derive(Clone, Copy, Default)]
struct Pending {
    depth: usize,
    key: u64,
    context: u64,
    count: i64,
    count_next: i64,
    total_next: i64,
    types_next: i64,
}

/// The order-`k` count fold over one byte stream.
#[derive(Clone, Debug)]
pub struct CountFold {
    order: usize,
    vocab: u32,
    alpha: f64,
    /// `levels[d]` is the `(d + 1)`-gram level; `levels[0]` is the unigram.
    levels: Vec<Level>,
    /// The last `filled` symbols, oldest first; capacity `order - 1`.
    history: [u8; MAX_ORDER],
    filled: usize,
    total: i64,
    /// The number of cell bits above the longest level's key; 0 is the unconditioned fold.
    cell_bits: u32,
    /// The current cell, below `1 << cell_bits`.
    cell: u64,
}

impl CountFold {
    /// A fold of `order` with `alpha = 0.1` and every discount at `0.5`.
    ///
    /// `None` when `order` is outside `1..=8` or `vocab` is outside `1..=256`.
    #[must_use]
    pub fn new(order: usize, vocab: u32) -> Option<Self> {
        Self::with_parameters(order, vocab, DEFAULT_ALPHA, DEFAULT_DISCOUNT)
    }

    /// A fold with explicit smoothing and one discount for every level above the unigram.
    ///
    /// `None` on an out-of-range order or alphabet, a non-finite or non-positive `alpha`, or a
    /// discount outside `[0, 1]`.
    #[must_use]
    pub fn with_parameters(order: usize, vocab: u32, alpha: f64, discount: f64) -> Option<Self> {
        if !(1..=MAX_ORDER).contains(&order)
            || !(1..=256).contains(&vocab)
            || !alpha.is_finite()
            || alpha <= 0.0
            || !(0.0..=1.0).contains(&discount)
        {
            return None;
        }
        let levels = (0..order).map(|_| Level::new(discount)).collect();
        Some(Self {
            order,
            vocab,
            alpha,
            levels,
            history: [0; MAX_ORDER],
            filled: 0,
            total: 0,
            cell_bits: 0,
            cell: 0,
        })
    }

    /// An order-`k` fold whose longest level is partitioned by a `cell_bits`-bit cell.
    ///
    /// `cell_bits` is at most eight and the cell must fit above the longest key:
    /// `order + cell_bits / 8` bytes or less. `None` outside that domain.
    #[must_use]
    pub fn with_cells(order: usize, vocab: u32, cell_bits: u32) -> Option<Self> {
        if cell_bits > 8 || order * 8 + cell_bits as usize > 64 {
            return None;
        }
        let mut fold = Self::with_parameters(order, vocab, DEFAULT_ALPHA, DEFAULT_DISCOUNT)?;
        fold.cell_bits = cell_bits;
        Some(fold)
    }

    /// The maximum n-gram order.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// The alphabet size.
    #[must_use]
    pub const fn vocab(&self) -> u32 {
        self.vocab
    }

    /// The number of symbols folded since construction.
    #[must_use]
    pub const fn count(&self) -> i64 {
        self.total
    }

    /// The number of live count entries at each level, shortest context first.
    #[must_use]
    pub fn table_len(&self) -> Vec<usize> {
        self.levels.iter().map(|level| level.counts.len()).collect()
    }

    /// The absolute discount of the level with `depth + 1` context symbols.
    #[must_use]
    pub fn discount(&self, depth: usize) -> Option<f64> {
        self.levels.get(depth).map(|level| level.discount)
    }

    /// The number of context symbols currently held (`0..=order - 1`).
    #[must_use]
    pub const fn context_len(&self) -> usize {
        self.filled
    }

    /// The number of cell bits above the longest level's key; 0 is unconditioned.
    #[must_use]
    pub const fn cell_bits(&self) -> u32 {
        self.cell_bits
    }

    /// The current cell.
    #[must_use]
    pub const fn cell(&self) -> u64 {
        self.cell
    }

    /// Set the cell used by the longest level; `None` when `cell` does not fit `cell_bits`.
    ///
    /// The lower levels are unpartitioned, so the cell changes only which longest-level table a
    /// key lands in.
    pub fn set_cell(&mut self, cell: u64) -> Option<()> {
        if cell >> self.cell_bits != 0 {
            return None;
        }
        self.cell = cell;
        Some(())
    }

    /// The context key of `depth`, with the cell above it when `depth` is the longest level.
    ///
    /// `depth < order` and `context` is `depth` bytes wide. The cell occupies bits `8·depth..`.
    fn cell_context(&self, depth: usize, context: u64) -> u64 {
        if self.cell_bits == 0 || depth + 1 != self.order {
            context
        } else {
            context | (self.cell << (8 * depth))
        }
    }

    /// Drop the context but keep the counts: the next byte starts a new document.
    pub fn reset(&mut self) {
        self.filled = 0;
    }

    /// The packed key of the last `depth` symbols, oldest first.
    ///
    /// `depth <= filled` is an invariant of every caller.
    fn context_key(&self, depth: usize) -> u64 {
        let mut key = 0u64;
        let start = self.filled - depth;
        for &symbol in &self.history[start..self.filled] {
            key = key << 8 | u64::from(symbol);
        }
        key
    }

    /// The packed keys of every suffix length `1..=depth_max`, in one `O(order)` pass.
    ///
    /// The longest suffix is packed once; each shorter key is its low bytes, so the descending
    /// shifts cost one step per level instead of re-reading the history at every depth.
    fn context_keys(&self, depth_max: usize) -> [u64; MAX_ORDER] {
        let mut keys = [0u64; MAX_ORDER];
        if depth_max == 0 {
            return keys;
        }
        let mut key = self.context_key(depth_max);
        keys[depth_max] = key;
        for depth in (1..depth_max).rev() {
            key &= (1u64 << (8 * depth)) - 1;
            keys[depth] = key;
        }
        keys
    }

    /// Fold one observed `symbol` into every level whose context is complete.
    ///
    /// `None` when `symbol` is outside the vocabulary or a lane would leave `i64`; the state is
    /// then unchanged.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time: at most three table reads and three writes per level.
    pub fn push(&mut self, symbol: u8) -> Option<()> {
        if u32::from(symbol) >= self.vocab {
            return None;
        }
        let depth_max = self.filled.min(self.order - 1);
        let contexts = self.context_keys(depth_max);
        // Every candidate is computed before the first write, so a refusal is a no-op. The plan is
        // a fixed array: a heap allocation per byte would dominate the fold.
        let mut plan = [Pending::default(); MAX_ORDER];
        for (depth, slot) in plan.iter_mut().enumerate().take(depth_max + 1) {
            let context = self.cell_context(depth, contexts[depth]);
            let key = if depth == 0 {
                u64::from(symbol)
            } else {
                context << 8 | u64::from(symbol)
            };
            let level = &self.levels[depth];
            let count = table_get(&level.counts, key);
            let mut pending = Pending {
                depth,
                key,
                context,
                count,
                count_next: count.checked_add(1)?,
                ..Pending::default()
            };
            if depth > 0 {
                let total = table_get(&level.totals, context);
                let types = table_get(&level.types, context);
                pending.total_next = total.checked_add(1)?;
                pending.types_next = if count == 0 {
                    types.checked_add(1)?
                } else {
                    types
                };
            }
            *slot = pending;
        }
        let total_next = self.total.checked_add(1)?;
        for pending in plan.iter().take(depth_max + 1) {
            let level = &mut self.levels[pending.depth];
            level.counts.insert(&pending.key, pending.count_next);
            if pending.depth > 0 {
                level.totals.insert(&pending.context, pending.total_next);
                if pending.count == 0 {
                    level.types.insert(&pending.context, pending.types_next);
                }
            }
        }
        self.total = total_next;
        if self.order > 1 {
            if self.filled == self.order - 1 {
                self.history.copy_within(1..self.filled, 0);
                self.history[self.filled - 1] = symbol;
            } else {
                self.history[self.filled] = symbol;
                self.filled += 1;
            }
        }
        Some(())
    }

    /// Advance the context without changing any count. Frozen scoring uses this after a read.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    pub fn advance(&mut self, symbol: u8) -> Option<()> {
        if u32::from(symbol) >= self.vocab {
            return None;
        }
        if self.order > 1 {
            if self.filled == self.order - 1 {
                self.history.copy_within(1..self.filled, 0);
                self.history[self.filled - 1] = symbol;
            } else {
                self.history[self.filled] = symbol;
                self.filled += 1;
            }
        }
        Some(())
    }

    /// The interpolated probability of `symbol` after the current context.
    ///
    /// `None` outside the vocabulary. The distribution over the alphabet sums to one.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    #[must_use]
    pub fn read(&self, symbol: u8) -> Option<f64> {
        let ladder = self.ladder(symbol)?;
        Some(ladder[self.filled.min(self.order - 1)])
    }

    /// The interpolated probability at every context depth, shortest first.
    ///
    /// `out[d]` is the read that stops backing off after `d` bytes of history, so `out[0]` is the
    /// smoothed unigram and `out[order - 1]` is `read`. Entries above the current context length
    /// repeat the last filled depth.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    #[must_use]
    pub fn ladder(&self, symbol: u8) -> Option<[f64; MAX_ORDER]> {
        if u32::from(symbol) >= self.vocab {
            return None;
        }
        let mut out = [0.0f64; MAX_ORDER];
        let unigram = &self.levels[0];
        let count = table_get(&unigram.counts, u64::from(symbol));
        let mut probability =
            (count as f64 + self.alpha) / (self.total as f64 + self.alpha * f64::from(self.vocab));
        out[0] = probability;
        let depth_max = self.filled.min(self.order - 1);
        let contexts = self.context_keys(depth_max);
        for (depth, &key) in contexts.iter().enumerate().take(depth_max + 1).skip(1) {
            let level = &self.levels[depth];
            let context = self.cell_context(depth, key);
            let total = table_get(&level.totals, context);
            if total > 0 {
                let seen = table_get(&level.counts, context << 8 | u64::from(symbol));
                let types = table_get(&level.types, context);
                let discount = level.discount;
                let kept = (seen as f64 - discount).max(0.0) / total as f64;
                let backoff = discount * types as f64 / total as f64;
                probability = kept + backoff * probability;
            }
            out[depth] = probability;
        }
        Some(out)
    }

    /// The read over every symbol in the alphabet, `symbol = 0..vocab`.
    ///
    /// # Complexity
    ///
    /// `O(vocab · order)` expected time.
    #[must_use]
    pub fn distribution(&self) -> Vec<f64> {
        (0..self.vocab)
            .map(|symbol| self.read(symbol as u8).unwrap_or(0.0))
            .collect()
    }

    /// Draw one symbol from the read at `temperature`, with `unit` the caller's uniform in
    /// `[0, 1)`.
    ///
    /// `None` outside the domain (`unit ∉ [0, 1)`, a non-positive or non-finite temperature).
    /// The probabilities are raised to `1/temperature` and renormalized; `temperature = 1` is the
    /// model's own distribution.
    ///
    /// # Complexity
    ///
    /// `O(vocab · order)` expected time.
    #[must_use]
    pub fn sample_with(&self, unit: f64, temperature: f64) -> Option<u8> {
        if !(0.0..1.0).contains(&unit) || !temperature.is_finite() || temperature <= 0.0 {
            return None;
        }
        let inverse = 1.0 / temperature;
        let mut weights = [0.0f64; 256];
        let mut sum = 0.0f64;
        for symbol in 0..self.vocab {
            let weight = self.read(symbol as u8)?.powf(inverse);
            weights[symbol as usize] = weight;
            sum += weight;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return None;
        }
        let target = unit * sum;
        let mut walk = 0.0f64;
        for symbol in 0..self.vocab {
            walk += weights[symbol as usize];
            if walk > target {
                return u8::try_from(symbol).ok();
            }
        }
        u8::try_from(self.vocab - 1).ok()
    }

    /// Replace every level's discount with `n1/(n1 + 2·n2)` from its fit counts, clipped to
    /// `[0.1, 0.9]`.
    ///
    /// # Complexity
    ///
    /// `O(total live entries)` time.
    pub fn derive_discounts(&mut self) {
        for level in &mut self.levels[1..] {
            level.discount = derive_discount(&level.counts);
        }
    }
}

/// A table read, zero when absent.
#[inline]
fn table_get(map: &FreqMap<u64, i64>, key: u64) -> i64 {
    map.get(&key).copied().unwrap_or(0)
}

/// Ney's count-of-counts discount, clipped to `[0.1, 0.9]`.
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
    use crate::count_stream::CountStream;

    fn fold(order: usize, text: &[u8]) -> CountFold {
        let mut model = CountFold::new(order, 256).expect("in range");
        for &byte in text {
            model.push(byte).expect("in range");
        }
        model
    }

    /// At order 3 the fold agrees with the fixed-order stream on every symbol, after a warm-up.
    #[test]
    fn order_three_matches_the_fixed_stream() {
        let text = b"the quick brown fox jumps over the lazy dog";
        let mut stream = CountStream::with_parameters(256, 0.1, 0.4, 0.3).expect("in range");
        let mut model = CountFold::with_parameters(3, 256, 0.1, 0.5).expect("in range");
        model.levels[1].discount = 0.4;
        model.levels[2].discount = 0.3;
        for i in 0..text.len() {
            if i < 2 {
                model.advance(text[i]).expect("in range");
                continue;
            }
            for symbol in 0..=255u8 {
                let a = stream.read(text[i - 2], text[i - 1], symbol);
                let b = model.read(symbol);
                assert!(
                    (a.expect("in range") - b.expect("in range")).abs() < 1e-15,
                    "byte {i} symbol {symbol}"
                );
            }
            stream
                .push(text[i - 2], text[i - 1], text[i])
                .expect("in range");
            model.push(text[i]).expect("in range");
        }
    }

    #[test]
    fn every_distribution_normalizes() {
        let mut model = fold(5, b"abracadabra abracadabra");
        for _ in 0..3 {
            model.push(b'a').expect("in range");
            let sum: f64 = model.distribution().iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "sum {sum}");
        }
    }

    #[test]
    fn reset_drops_the_context_and_keeps_the_counts() {
        let mut model = fold(3, b"abcabc");
        let before = model.read(b'a').expect("in range");
        model.reset();
        assert_eq!(model.count(), 6);
        let after = model.read(b'a').expect("in range");
        assert!(
            after < before,
            "the context was still active: {before} -> {after}"
        );
    }

    #[test]
    fn the_read_learns_at_test_time() {
        let mut model = CountFold::new(3, 4).expect("in range");
        for &byte in b"\x01\x02\x03" {
            model.push(byte).expect("in range");
        }
        let before = model.read(0).expect("in range");
        model.push(0).expect("in range");
        let after = model.read(0).expect("in range");
        assert!(after > before, "{before} -> {after}");
    }

    #[test]
    fn an_out_of_vocabulary_symbol_refuses_unchanged() {
        let mut model = CountFold::new(3, 3).expect("in range");
        model.push(1).expect("in range");
        let before = model.read(0).expect("in range");
        assert_eq!(model.push(3), None);
        assert_eq!(model.count(), 1);
        let after = model.read(0).expect("in range");
        assert!((after - before).abs() < 1e-15, "{before} -> {after}");
    }

    #[test]
    fn order_eight_separates_the_seventh_context_byte() {
        let mut model = CountFold::new(8, 5).expect("in range");
        let a = [1u8, 2, 3, 4, 0, 1, 2];
        let b = [2u8, 3, 4, 0, 1, 2, 3];
        for &byte in &a {
            model.push(byte).expect("in range");
        }
        model.push(1).expect("in range");
        assert_eq!(model.table_len()[7], 1, "the first 8-gram");
        model.reset();
        for &byte in &b {
            model.push(byte).expect("in range");
        }
        model.push(1).expect("in range");
        assert_eq!(model.table_len()[7], 2, "the two 8-gram keys collided");
    }

    #[test]
    fn the_sampler_matches_the_read() {
        let model = fold(3, b"aababcabcdabcde aababcabcdabcde aababcabcdabcde");
        let read = model.distribution();
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut hits = [0u32; 256];
        let draws = 20_000u32;
        for _ in 0..draws {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let unit =
                (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f64 / f64::from(1u32 << 24);
            let symbol = model.sample_with(unit, 1.0).expect("in range");
            hits[usize::from(symbol)] += 1;
        }
        for symbol in b'a'..=b'e' {
            let symbol = usize::from(symbol);
            let empirical = f64::from(hits[symbol]) / f64::from(draws);
            assert!(
                (empirical - read[symbol]).abs() < 0.02,
                "symbol {symbol}: read {} empirical {empirical}",
                read[symbol]
            );
        }
    }

    #[test]
    fn the_sampler_refuses_outside_its_domain() {
        let model = fold(2, b"abc");
        assert!(model.sample_with(1.0, 1.0).is_none());
        assert!(model.sample_with(0.5, 0.0).is_none());
        assert!(model.sample_with(0.5, f64::NAN).is_none());
        assert!(model.sample_with(0.5, 2.0).is_some());
    }

    #[test]
    fn the_order_is_bounded() {
        assert!(CountFold::new(0, 256).is_none());
        assert!(CountFold::new(MAX_ORDER + 1, 256).is_none());
        assert!(CountFold::new(8, 256).is_some());
    }

    #[test]
    fn the_cell_partitions_the_longest_level() {
        let mut model = CountFold::with_cells(2, 3, 1).expect("in range");
        for &byte in b"\x01\x02" {
            model.push(byte).expect("in range");
        }
        model.reset();
        model.set_cell(1).expect("one bit");
        for &byte in b"\x01\x02" {
            model.push(byte).expect("in range");
        }
        assert_eq!(model.table_len(), vec![2, 2]);
    }

    #[test]
    fn the_cell_changes_the_read() {
        let mut model = CountFold::with_cells(2, 4, 1).expect("in range");
        for _ in 0..4 {
            model.reset();
            model.set_cell(0).expect("one bit");
            model.push(1).expect("in range");
            model.push(2).expect("in range");
        }
        for _ in 0..4 {
            model.reset();
            model.set_cell(1).expect("one bit");
            model.push(1).expect("in range");
            model.push(3).expect("in range");
        }
        model.reset();
        model.set_cell(0).expect("one bit");
        model.push(1).expect("in range");
        let b0 = model.read(2).expect("in range");
        let c0 = model.read(3).expect("in range");
        assert!(b0 > c0, "cell 0: b {b0} c {c0}");
        model.set_cell(1).expect("one bit");
        let b1 = model.read(2).expect("in range");
        let c1 = model.read(3).expect("in range");
        assert!(c1 > b1, "cell 1: b {b1} c {c1}");
    }

    #[test]
    fn an_out_of_range_cell_refuses() {
        let mut model = CountFold::with_cells(2, 4, 1).expect("in range");
        assert_eq!(model.set_cell(2), None);
        assert_eq!(model.cell(), 0);
        assert!(model.set_cell(1).is_some());
    }

    #[test]
    fn the_cell_must_fit_above_the_longest_key() {
        assert!(CountFold::with_cells(8, 256, 1).is_none());
        assert!(CountFold::with_cells(7, 256, 8).is_some());
        assert!(CountFold::with_cells(7, 256, 9).is_none());
        assert!(CountFold::with_cells(8, 256, 0).is_some());
    }
}
