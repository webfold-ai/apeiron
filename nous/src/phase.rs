//! The elliptic read: a context as a bundle of rotated token phases, quantised to a grid cell.
//!
//! # Operator
//!
//! A token `w` is a sign vector `e(w) ∈ {−1,+1}^64`: one phase bit per dimension, drawn from a
//! fixed hash of `w`. The context of the last `L` tokens is the bundle
//!
//! ```text
//! v = Σ_{i=1..L} ρⁱ e(w_{t−i}),      ρ = rotate the dimensions by `shift` places
//! ```
//!
//! The sum is the trace face (`A = I`): one occurrence contributes one vector, and the fold is
//! exact integer arithmetic. The rotation is the elliptic face: the dimension index is a phase
//! and `ρ` has finite order `64 / gcd(64, shift)`, so a token contributes to a different
//! dimension at every distance. The cell is the sign pattern of `bits` dimensions, which reads
//! the hyperbolic face: each dimension is the quadratic form `Q_d(v) = v_d` and its sign splits
//! the two faces of the trichotomy, `+` on one side of `Q_d = 0` and `−` on the other. A cell is
//! a product of half-spaces, an orthant of the 64-torus.
//!
//! # Read
//!
//! `p(w | cell) = (n(cell, w) + α·p₀(w)) / (N(cell) + α)`: a convex average of the cell's
//! empirical distribution and the base, with non-negative weight. The cell is the one place two
//! contexts that never share a token sequence still pool their successor counts, which
//! exact-match counts cannot do: at a 12-bit cell the pool is about `2²⁰` observations on a
//! 1.1B-token fit, so a novel successor is read from the cell rather than from the unigram.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The number of phase dimensions in a token's sign vector.
pub const DIM: usize = 64;

/// The longest history a bundle reaches back over.
pub const MAX_LAGS: usize = 16;

/// The mixer of the token hash: two odd multiplies and an xor-shift.
#[inline]
fn finalize(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// The phase lattice: one rotated sign vector per token and distance.
///
/// `masks[w][i]` is token `w`'s sign vector rotated by `(i + 1)·shift` dimensions, so
/// `masks[w][i]` is the contribution of `w` when it sits `i + 1` tokens back. `shift = 0` drops
/// the rotation and makes the bundle the bag of the last `L` tokens.
#[derive(Clone, Debug)]
pub struct PhaseCells {
    bits: u32,
    lags: usize,
    masks: Vec<[u64; MAX_LAGS]>,
}

impl PhaseCells {
    /// A lattice over `vocab` tokens with `bits` phase bits and rotation `shift`.
    ///
    /// `None` when `vocab` is zero, `bits` is outside `1..=24`, `shift ≥ DIM`, or `lags` is
    /// outside `1..=MAX_LAGS`.
    ///
    /// # Panics
    ///
    /// Never: the rotation amount is reduced modulo `DIM`, which fits `u32`.
    ///
    /// # Complexity
    ///
    /// `O(vocab)` time and space: 32 bytes per token.
    #[must_use]
    pub fn new(vocab: u32, bits: u32, shift: usize, lags: usize) -> Option<Self> {
        if vocab == 0 || !(1..=24).contains(&bits) || shift >= DIM {
            return None;
        }
        if !(1..=MAX_LAGS).contains(&lags) {
            return None;
        }
        let masks = (0..vocab)
            .map(|token| {
                let base = finalize(
                    u64::from(token).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678,
                );
                let mut row = [0u64; MAX_LAGS];
                for (distance, slot) in row.iter_mut().enumerate() {
                    let turn = ((distance + 1) * shift) % DIM;
                    *slot = base.rotate_right(u32::try_from(turn).expect("below DIM"));
                }
                row
            })
            .collect();
        Some(Self { bits, lags, masks })
    }

    /// The number of history tokens the bundle reaches over.
    #[must_use]
    pub fn lags(&self) -> usize {
        self.lags
    }

    /// The number of cells: `2^bits`.
    #[must_use]
    pub fn cells(&self) -> usize {
        1usize << self.bits
    }

    /// The phase bits.
    #[must_use]
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// The cell of `history`, whose first `filled` entries are the tokens before the read.
    ///
    /// A dimension is on when the bundle's sum there is positive; a tie is off, which only
    /// happens when `shift = 0` and the history is even.
    ///
    /// # Complexity
    ///
    /// `O(bits · filled)` time, `O(1)` space.
    #[must_use]
    pub fn cell(&self, history: &[u32; MAX_LAGS], filled: usize) -> u32 {
        let filled = filled.min(self.lags);
        let mut cell = 0u32;
        for dimension in 0..self.bits {
            let mut ones = 0usize;
            for (distance, &token) in history.iter().enumerate().take(filled) {
                let mask = self
                    .masks
                    .get(token as usize)
                    .copied()
                    .unwrap_or([0; MAX_LAGS]);
                ones += ((mask[distance] >> dimension) & 1) as usize;
            }
            if ones * 2 > filled {
                cell |= 1 << dimension;
            }
        }
        cell
    }
}

/// The successor counts of every cell: the count table the read indexes.
///
/// Dense in `cells · vocab`, because at 1.1B tokens and 12 bits nearly every (cell, token) pair
/// is observed, and a dense `u32` table is both smaller than a hash map and one multiply away.
///
/// # Domain
///
/// A (cell, token) pair observed more than `u32::MAX` times saturates the count; the whole
/// `ClimbMix` fit is under `2³¹` tokens, so no cell can reach it.
#[derive(Debug)]
pub struct PhaseTable {
    vocab: u32,
    cells: usize,
    counts: Vec<AtomicU32>,
    totals: Vec<AtomicU64>,
}

impl PhaseTable {
    /// An empty table of `cells` cells.
    ///
    /// # Complexity
    ///
    /// `O(cells · vocab)` time and space.
    #[must_use]
    pub fn new(cells: usize, vocab: u32) -> Self {
        let entries = cells.saturating_mul(vocab as usize);
        Self {
            vocab,
            cells,
            counts: std::iter::repeat_with(|| AtomicU32::new(0))
                .take(entries)
                .collect(),
            totals: std::iter::repeat_with(|| AtomicU64::new(0))
                .take(cells)
                .collect(),
        }
    }

    /// The table's memory in bytes, for the run report.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.counts.len() * 4 + self.totals.len() * 8
    }

    /// Fold one observation of `token` into `cell`. Returns false outside the alphabet.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected time, one relaxed increment and one relaxed add.
    #[must_use]
    pub fn record(&self, cell: u32, token: u32) -> bool {
        if token >= self.vocab || cell as usize >= self.cells {
            return false;
        }
        let index = cell as usize * self.vocab as usize + token as usize;
        self.counts[index].fetch_add(1, Ordering::Relaxed);
        self.totals[cell as usize].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The count of `token` in `cell`.
    ///
    /// # Complexity
    ///
    /// `O(1)` time, one relaxed load.
    #[must_use]
    pub fn count(&self, cell: u32, token: u32) -> u32 {
        if token >= self.vocab || cell as usize >= self.cells {
            return 0;
        }
        self.counts[cell as usize * self.vocab as usize + token as usize].load(Ordering::Relaxed)
    }

    /// The observations in `cell`.
    ///
    /// # Complexity
    ///
    /// `O(1)` time, one relaxed load.
    #[must_use]
    pub fn total(&self, cell: u32) -> u64 {
        if cell as usize >= self.cells {
            return 0;
        }
        self.totals[cell as usize].load(Ordering::Relaxed)
    }
}

/// One document's cursor: the last tokens the next read's cell is built from.
#[derive(Clone, Debug, Default)]
pub struct PhaseFold {
    history: [u32; MAX_LAGS],
    filled: usize,
}

impl PhaseFold {
    /// An empty cursor: the next token starts a document.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop the history: the next token starts a new document.
    ///
    /// # Complexity
    ///
    /// `O(1)` time.
    pub fn reset(&mut self) {
        self.history = [0; MAX_LAGS];
        self.filled = 0;
    }

    /// The cell the next token will be read in.
    ///
    /// # Complexity
    ///
    /// `O(bits · filled)` time.
    #[must_use]
    pub fn cell(&self, phase: &PhaseCells) -> u32 {
        phase.cell(&self.history, self.filled)
    }

    /// Record `token` in the cell of the tokens before it, then advance the history.
    ///
    /// Returns false when `token` is outside the alphabet.
    ///
    /// # Complexity
    ///
    /// `O(bits · filled)` time, `O(1)` space.
    pub fn push(&mut self, phase: &PhaseCells, table: &PhaseTable, token: u32) -> bool {
        let cell = self.cell(phase);
        if !table.record(cell, token) {
            return false;
        }
        self.advance(token);
        true
    }

    /// Advance the history without recording: the read of a frozen table still needs the cell.
    ///
    /// # Complexity
    ///
    /// `O(1)` time.
    pub fn advance(&mut self, token: u32) {
        self.history.rotate_right(1);
        self.history[0] = token;
        self.filled = (self.filled + 1).min(MAX_LAGS);
    }
}

/// Fold every document into `table`, one cursor per worker.
///
/// Returns false when a token is outside the alphabet. The counts are exact sums, so the result
/// does not depend on the worker count.
///
/// # Complexity
///
/// `O(tokens · bits · LAGS / threads)` time and `O(cells · vocab)` space outside the fold.
#[must_use]
pub fn fold_docs(phase: &PhaseCells, table: &PhaseTable, docs: &[&[u32]], threads: usize) -> bool {
    let workers = threads.max(1).min(docs.len().max(1));
    let failed = AtomicU32::new(0);
    let flag = &failed;
    std::thread::scope(|scope| {
        let chunk = docs.len().div_ceil(workers);
        for part in docs.chunks(chunk.max(1)) {
            scope.spawn(move || {
                let mut fold = PhaseFold::new();
                for doc in part {
                    fold.reset();
                    for &token in *doc {
                        if !fold.push(phase, table, token) {
                            flag.store(1, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            });
        }
    });
    failed.load(Ordering::Relaxed) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A right-aligned history array: the tokens the read sees, in order before the cursor.
    fn history(tokens: &[u32]) -> [u32; MAX_LAGS] {
        let mut out = [0u32; MAX_LAGS];
        out[..tokens.len()].copy_from_slice(tokens);
        out
    }

    #[test]
    fn the_cell_is_a_function_of_the_ordered_history() {
        let phase = PhaseCells::new(64, 12, 13, 4).expect("lattice");
        let forward = phase.cell(&history(&[2, 1]), 2);
        let reverse = phase.cell(&history(&[1, 2]), 2);
        assert_ne!(forward, reverse, "the rotation must keep the order");
        assert_eq!(forward, phase.cell(&history(&[2, 1]), 2));
    }

    #[test]
    fn an_empty_history_reads_the_origin_cell() {
        let phase = PhaseCells::new(64, 8, 13, 4).expect("lattice");
        assert_eq!(phase.cell(&[0; MAX_LAGS], 0), 0);
    }

    #[test]
    fn a_document_reset_drops_the_history() {
        let phase = PhaseCells::new(64, 12, 13, 4).expect("lattice");
        let table = PhaseTable::new(phase.cells(), 64);
        let origin = phase.cell(&[0; MAX_LAGS], 0);
        let mut fold = PhaseFold::new();
        assert!(fold.push(&phase, &table, 7));
        assert!(fold.push(&phase, &table, 9));
        assert_ne!(fold.cell(&phase), origin, "the history must move the cell");
        fold.reset();
        assert_eq!(fold.cell(&phase), origin);
        assert!(fold.push(&phase, &table, 9));
        assert_eq!(table.count(origin, 9), 1);
        assert_eq!(table.count(origin, 7), 1);
    }

    #[test]
    fn the_table_totals_are_the_tokens_it_folded() {
        let phase = PhaseCells::new(64, 6, 13, 4).expect("lattice");
        let table = PhaseTable::new(phase.cells(), 64);
        let doc: Vec<u32> = (1..=20).collect();
        assert!(fold_docs(&phase, &table, &[&doc[..]], 2));
        let cells = u32::try_from(phase.cells()).expect("cells below 2^32");
        let total: u64 = (0..cells).map(|cell| table.total(cell)).sum();
        assert_eq!(total, 20);
        assert!(!table.record(0, 64), "outside the alphabet is refused");
    }
}
