//! Ordered event tape: a count read keyed on the order of content tokens.
//!
//! # Mechanism
//!
//! The exact row keys on the last few surface tokens, the document caches are bags, the sentence
//! filter carries a topic. None of them carries *which event happened before which* once the event
//! has left the surface window. This module fits that state.
//!
//! A token is an *event* when it is not in the corpus's top-`stop` unigram head and its piece has
//! an alphanumeric byte. The tape is the ordered subsequence of events in the document. At every
//! position the key is the last `order` events, oldest first, padded at the document start with
//! `0xFFFF`. The fit counts the successor of every key, keeping a Misra-Gries heavy-hitter list of
//! `top` successors per row; the residual mass is left for the exact backoff.
//!
//! Read, with `c` the stored successor count, `r` the residual count, `a` the smoothing mass and
//! `p0` the base row:
//!
//! ```text
//! p(y) = (c(y) + (r + a) · p0(y)) / (total + a)
//! ```
//!
//! Every part is non-negative and the parts sum to `total + a`, so the expert is a proper
//! distribution whenever `p0` is. The key is a tuple of token ids in time order: `[draws, dies]`
//! and `[dies, draws]` are different keys, which no bag can express.
//!
//! # Complexity
//!
//! Fit: `O(tokens)` expected for the hash counts plus `O(rows · log rows)` for the sort, with
//! `O(rows · top)` space during the fit. The read is a binary search per observed token, `O(log
//! rows)`, plus `O(top)` per candidate token; generation calls it once per candidate.
//!
//! # Face
//!
//! A linear read of a count table, renormalised against the base row. It carries order, but only
//! over the event subsequence: the surface function words between two events are not part of the
//! key.

use std::collections::HashMap;

/// The longest tape key the packing supports: four 16-bit token ids in a `u64`.
pub(crate) const MAX_TAPE_ORDER: usize = 4;
/// The largest heavy-hitter list per key.
pub(crate) const MAX_TAPE_TOP: usize = 16;
/// The padding id for the document start; a real token id is strictly below it.
const PAD: u32 = u16::MAX as u32;

/// The fitted tape table, compacted after the fit: sorted keys, row offsets and successor counts.
pub(crate) struct TapeRead {
    stop: Vec<bool>,
    order: usize,
    alpha: f64,
    /// Sorted tape keys, `u64` big-endian in the event tuple.
    keys: Vec<u64>,
    /// `rows + 1` offsets into `entries`.
    offsets: Vec<u32>,
    /// The successor total of each row.
    totals: Vec<u32>,
    /// The stored heavy-hitter mass of each row, at most `totals`.
    sums: Vec<u32>,
    /// `(token, count)` heavy hitters, row-major.
    entries: Vec<(u32, u32)>,
    events: u64,
    tokens: u64,
}

/// One row under construction; fixed storage so the fit does not allocate a `Vec` per key.
#[derive(Clone, Copy)]
struct FitRow {
    total: u32,
    len: u8,
    sum: u32,
    top: [(u32, u32); MAX_TAPE_TOP],
}

impl FitRow {
    fn new() -> Self {
        Self {
            total: 0,
            len: 0,
            sum: 0,
            top: [(0, 0); MAX_TAPE_TOP],
        }
    }

    /// Count one successor. When the list is full, decrement every counter by the minimum
    /// (Misra-Gries), which frees at least one slot and keeps `sum <= total`. `O(MAX_TAPE_TOP)`.
    fn push(&mut self, token: u32) {
        let len = usize::from(self.len);
        if let Some(cell) = self.top[..len].iter_mut().find(|(held, _)| *held == token) {
            cell.1 += 1;
            self.sum += 1;
            return;
        }
        if len < MAX_TAPE_TOP {
            self.top[len] = (token, 1);
            self.len += 1;
            self.sum += 1;
            return;
        }
        let min = self.top.iter().map(|&(_, count)| count).min().unwrap_or(0);
        let mut kept = 0usize;
        for slot in 0..MAX_TAPE_TOP {
            let (held, count) = self.top[slot];
            if count > min {
                self.top[kept] = (held, count - min);
                kept += 1;
            }
        }
        self.len = kept as u8;
        self.sum -= min * MAX_TAPE_TOP as u32;
        self.top[kept] = (token, 1);
        self.len += 1;
        self.sum += 1;
    }
}

/// The filtered state: the last `order` events, and the row the current key resolves to.
pub(crate) struct TapeState {
    history: [u32; MAX_TAPE_ORDER],
    len: usize,
    at: Option<usize>,
    total: u32,
}

impl TapeRead {
    /// Fit `order`-event keys over `docs`.
    ///
    /// `stop` is the number of most frequent tokens treated as function words; tokens whose piece
    /// has no alphanumeric byte are always function words. Rows with fewer than `min_total`
    /// successors are dropped. Returns `None` outside the domain or on an empty corpus.
    ///
    /// `O(tokens)` expected time and `O(rows · top)` space during the fit; the returned table is
    /// compacted to `O(rows + entries)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the corpus, the byte table, the vocabulary and the five tape parameters are \
                  separate pieces with no shared owner"
    )]
    pub(crate) fn fit(
        docs: &[&[u32]],
        token_bytes: &[Vec<u8>],
        vocab: u32,
        order: usize,
        stop: usize,
        top: usize,
        min_total: u32,
        alpha: f64,
    ) -> Option<Self> {
        let vocab = vocab as usize;
        if order == 0
            || order > MAX_TAPE_ORDER
            || vocab == 0
            || vocab > PAD as usize
            || top == 0
            || top > MAX_TAPE_TOP
            || min_total == 0
            || docs.is_empty()
            || !alpha.is_finite()
            || alpha < 0.0
        {
            return None;
        }
        let mut unigram = vec![0u64; vocab];
        let mut tokens = 0u64;
        for &doc in docs {
            for &token in doc {
                let token = token as usize;
                if token >= vocab {
                    return None;
                }
                unigram[token] += 1;
                tokens += 1;
            }
        }
        if tokens == 0 {
            return None;
        }
        let mut ranked: Vec<u32> = (0..vocab as u32).collect();
        ranked.sort_unstable_by(|&a, &b| unigram[b as usize].cmp(&unigram[a as usize]));
        let stop = stop.min(vocab);
        let mut is_stop = vec![false; vocab];
        for &token in ranked.iter().take(stop) {
            is_stop[token as usize] = true;
        }
        for (token, slot) in is_stop.iter_mut().enumerate() {
            if !token_bytes
                .get(token)
                .is_some_and(|bytes| bytes.iter().any(u8::is_ascii_alphanumeric))
            {
                *slot = true;
            }
        }
        let mut rows: HashMap<u64, FitRow> = HashMap::new();
        let mut events = 0u64;
        for &doc in docs {
            let mut history = [PAD; MAX_TAPE_ORDER];
            let mut len = 0usize;
            for &token in doc {
                let key = pack(&history, len, order);
                let row = rows.entry(key).or_insert_with(FitRow::new);
                row.total += 1;
                row.push(token);
                if !is_stop[token as usize] {
                    events += 1;
                    if len < order {
                        history[len] = token;
                        len += 1;
                    } else {
                        history.copy_within(1..order, 0);
                        history[order - 1] = token;
                    }
                }
            }
        }
        let mut kept: Vec<(u64, FitRow)> = rows
            .into_iter()
            .filter(|(_, row)| row.total >= min_total)
            .collect();
        kept.sort_unstable_by_key(|&(key, _)| key);
        let mut keys = Vec::with_capacity(kept.len());
        let mut offsets = Vec::with_capacity(kept.len() + 1);
        let mut totals = Vec::with_capacity(kept.len());
        let mut sums = Vec::with_capacity(kept.len());
        let mut entries = Vec::new();
        offsets.push(0u32);
        for (key, row) in kept {
            keys.push(key);
            totals.push(row.total);
            sums.push(row.sum);
            entries.extend_from_slice(&row.top[..usize::from(row.len)]);
            offsets.push(entries.len() as u32);
        }
        Some(Self {
            stop: is_stop,
            order,
            alpha,
            keys,
            offsets,
            totals,
            sums,
            entries,
            events,
            tokens,
        })
    }

    pub(crate) const fn order(&self) -> usize {
        self.order
    }

    /// The number of kept keys.
    pub(crate) fn rows(&self) -> usize {
        self.keys.len()
    }

    /// The number of tokens classified as events.
    pub(crate) const fn events(&self) -> u64 {
        self.events
    }

    /// The number of tokens seen by the fit.
    pub(crate) const fn tokens(&self) -> u64 {
        self.tokens
    }

    fn is_event(&self, token: u32) -> bool {
        !self.stop.get(token as usize).copied().unwrap_or(true)
    }

    /// The initial tape state for a document (all slots padded).
    pub(crate) fn state(&self) -> TapeState {
        let mut state = TapeState {
            history: [PAD; MAX_TAPE_ORDER],
            len: 0,
            at: None,
            total: 0,
        };
        state.resolve(self);
        state
    }
}

impl TapeState {
    /// `p(token)` under the current tape key, backing off to `p0` when the row is unseen and for
    /// the residual mass. `O(MAX_TAPE_TOP)`.
    pub(crate) fn prob(&self, tape: &TapeRead, token: u32, p0: f64) -> f64 {
        let Some(at) = self.at else {
            return p0;
        };
        let total = self.total;
        if total == 0 {
            return p0;
        }
        let start = tape.offsets[at] as usize;
        let end = tape.offsets[at + 1] as usize;
        let held = tape.entries[start..end]
            .iter()
            .find(|(successor, _)| *successor == token)
            .map_or(0, |&(_, count)| count);
        let residual = total - tape.sums[at];
        (f64::from(held) + f64::from(residual) * p0 + tape.alpha * p0)
            / (f64::from(total) + tape.alpha)
    }

    /// Whether the current key has a fitted row.
    pub(crate) const fn covered(&self) -> bool {
        self.at.is_some()
    }

    /// Append one observed token and resolve the next key. `O(log rows)`.
    pub(crate) fn observe(&mut self, tape: &TapeRead, token: u32) {
        if tape.is_event(token) {
            if self.len < tape.order {
                self.history[self.len] = token;
                self.len += 1;
            } else {
                self.history.copy_within(1..tape.order, 0);
                self.history[tape.order - 1] = token;
            }
        }
        self.resolve(tape);
    }

    fn resolve(&mut self, tape: &TapeRead) {
        let key = pack(&self.history, self.len, tape.order);
        self.at = tape.keys.binary_search(&key).ok();
        self.total = self.at.map_or(0, |at| tape.totals[at]);
    }
}

/// Pack the last `len` events, oldest in the low bits, padded with `PAD`. `O(order)`.
fn pack(history: &[u32; MAX_TAPE_ORDER], len: usize, order: usize) -> u64 {
    let mut key = 0u64;
    for slot in 0..order {
        let token = if slot < len { history[slot] } else { PAD };
        key |= u64::from(token) << (16 * slot);
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (TapeRead, Vec<Vec<u8>>) {
        // 0 is a sentence boundary (non-alphanumeric); 1..=5 are content tokens.
        let bytes: Vec<Vec<u8>> = vec![
            b".".to_vec(),
            b"a".to_vec(),
            b"b".to_vec(),
            b"c".to_vec(),
            b"d".to_vec(),
            b"e".to_vec(),
        ];
        let docs = [vec![1u32, 2, 3, 0, 2, 1, 4, 0], vec![1, 2, 5, 0]];
        let refs: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
        let tape = TapeRead::fit(&refs, &bytes, 6, 2, 0, 4, 1, 0.5).expect("tape fit");
        (tape, bytes)
    }

    #[test]
    fn the_tape_read_is_a_distribution() {
        let (tape, _) = fixture();
        let mut state = tape.state();
        for token in [1u32, 2, 0, 2, 1] {
            let uniform = 1.0 / 6.0;
            let total: f64 = (0..6).map(|y| state.prob(&tape, y, uniform)).sum();
            assert!((total - 1.0).abs() < 1e-9, "state sum {total}");
            state.observe(&tape, token);
        }
    }

    #[test]
    fn the_tape_key_carries_order() {
        let (tape, _) = fixture();
        let mut forward = tape.state();
        forward.observe(&tape, 1);
        forward.observe(&tape, 2);
        let mut reverse = tape.state();
        reverse.observe(&tape, 2);
        reverse.observe(&tape, 1);
        // [1,2] was followed by 3 and 5; [2,1] by 4.
        assert!(forward.prob(&tape, 3, 0.0) > 0.0);
        assert_eq!(forward.prob(&tape, 4, 0.0), 0.0);
        assert!(reverse.prob(&tape, 4, 0.0) > 0.0);
        assert_eq!(reverse.prob(&tape, 3, 0.0), 0.0);
    }

    #[test]
    fn an_unseen_key_backs_off_exactly() {
        let (tape, _) = fixture();
        let mut state = tape.state();
        state.observe(&tape, 5);
        state.observe(&tape, 5);
        assert!(!state.covered());
        for token in 0..6 {
            assert_eq!(state.prob(&tape, token, 0.25), 0.25);
        }
    }
}
