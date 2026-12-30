//! Long-key document match: an exact longest-suffix copy head over key lengths 4, 8, 12 and 16.
//!
//! # Mechanism
//!
//! `push` indexes the key ending at `pos` for each of the four lengths. A rolling polynomial hash
//! maps each key to the end positions where it occurred. `read(t)` hashes `doc[t - key_len..t]`,
//! tries the lengths longest first, and walks the matching bucket most recent first. Every stored
//! position is checked token by token against `doc` before its next token is counted, so two keys
//! that share a 64-bit hash cannot contribute: a collision is a miss. The longest length with an
//! earlier occurrence whose next token is before `t` decides the read; shorter lengths are the
//! backoff. Nothing is fitted and nothing is corpus-local: the only evidence is the text before
//! `t` in the same document.
//!
//! # Face
//!
//! `LongHead::prob` is `(n(y) + alpha * base(y)) / (n + alpha)`, a convex average of the
//! document's empirical next-token distribution and the caller's KN read. It is a proper
//! distribution over the alphabet (`sigma < 0` face), so a mixture can weight it like any other
//! expert, and an unseen token keeps `base / (total + 1)` instead of uniform mass.
//!
//! # Complexity
//!
//! `push` is `O(1)` expected per key length: one rolling-hash step and one `HashMap` append.
//! `read` hashes the tried keys in `O(max_key)`, verifies each of at most `max_candidates` stored
//! occurrences in `O(max_key)`, and aggregates in expected `O(candidates)`; `max_key <= 16`.
//! `prob` is `O(candidates)`. Space is `O(distinct keys)` for the maps plus one `u32` end position
//! per indexed occurrence.

use std::collections::HashMap;

/// The key lengths the head indexes and reads, shortest first.
pub(crate) const LONG_KEY_LENS: [usize; 4] = [4, 8, 12, 16];

/// The additive smoothing mass of [`LongHead::prob`].
const LONG_ALPHA: f64 = 1.0;

/// Odd multiplier of the polynomial rolling hash.
const LONG_HASH_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

const fn long_pow(exp: usize) -> u64 {
    let mut value = 1u64;
    let mut step = 0;
    while step < exp {
        value = value.wrapping_mul(LONG_HASH_BASE);
        step += 1;
    }
    value
}

/// `LONG_HASH_BASE ^ key_len`, one per indexed length.
const LONG_HASH_POW: [u64; 4] = [
    long_pow(LONG_KEY_LENS[0]),
    long_pow(LONG_KEY_LENS[1]),
    long_pow(LONG_KEY_LENS[2]),
    long_pow(LONG_KEY_LENS[3]),
];

/// The hash of `key`, in the same order and with the same token encoding as the rolling update.
fn long_hash(key: &[u32]) -> u64 {
    key.iter().fold(0u64, |hash, &token| {
        hash.wrapping_mul(LONG_HASH_BASE)
            .wrapping_add(u64::from(token) + 1)
    })
}

/// One read from the head: the matched key length, the next-token counts and their agreement.
///
/// `candidates` is `(next_token, count)` in first-seen order over occurrences visited most recent
/// first; `total` is the sum of the counts; `agreement` is the largest count over `total`.
#[derive(Clone, Debug)]
pub(crate) struct LongRead {
    #[allow(
        dead_code,
        reason = "the read's unit tests check the matched key length"
    )]
    pub key_len: usize,
    pub candidates: Vec<(u32, u32)>,
    pub total: u32,
    #[allow(dead_code, reason = "the read's unit tests check the agreement")]
    pub agreement: f64,
}

/// The per-document long-key index.
///
/// `push` must be called once per position, in order, after [`LongHead::reset`]. A skipped position
/// leaves every later rolling hash out of step with [`long_hash`]; the stored positions still fail
/// verification, so the cost is a miss, not a wrong prediction.
pub(crate) struct LongHead {
    max_candidates: usize,
    /// One hash table per entry of [`LONG_KEY_LENS`], holding end positions in push order.
    index: [HashMap<u64, Vec<u32>>; LONG_KEY_LENS.len()],
    /// The rolling hash of the last indexed window, one per entry of [`LONG_KEY_LENS`].
    rolling: [u64; LONG_KEY_LENS.len()],
    /// The next position `push` expects.
    pushed: usize,
}

impl LongHead {
    /// A head that counts at most `max_candidates` occurrences per read; zero disables it.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space: four empty maps and four zero hashes.
    pub(crate) fn new(max_candidates: usize) -> Self {
        Self {
            max_candidates: max_candidates.min(u32::MAX as usize),
            index: std::array::from_fn(|_| HashMap::new()),
            rolling: [0; LONG_KEY_LENS.len()],
            pushed: 0,
        }
    }

    /// Clear every index and rolling state, leaving `max_candidates` unchanged.
    ///
    /// # Complexity
    ///
    /// `O(distinct keys)` time to clear the maps; their capacity is retained for the next document.
    pub(crate) fn reset(&mut self) {
        for map in &mut self.index {
            map.clear();
        }
        self.rolling = [0; LONG_KEY_LENS.len()];
        self.pushed = 0;
    }

    /// Index the keys of lengths 4, 8, 12 and 16 ending at `pos`.
    ///
    /// # Complexity
    ///
    /// `O(1)` expected per key length: one rolling-hash step and one `HashMap` append. Space grows
    /// by one `u32` end position per key length that fits before `pos`.
    pub(crate) fn push(&mut self, doc: &[u32], pos: usize) {
        assert_eq!(
            pos, self.pushed,
            "long head positions must be pushed in order"
        );
        assert!(
            u32::try_from(pos).is_ok(),
            "a long head document position must fit u32"
        );
        let token = u64::from(doc[pos]) + 1;
        for (slot, &key_len) in LONG_KEY_LENS.iter().enumerate() {
            let mut hash = self.rolling[slot]
                .wrapping_mul(LONG_HASH_BASE)
                .wrapping_add(token);
            if pos >= key_len {
                // The token that leaves the window ending at `pos`.
                let leaving = u64::from(doc[pos - key_len]) + 1;
                hash = hash.wrapping_sub(leaving.wrapping_mul(LONG_HASH_POW[slot]));
            }
            self.rolling[slot] = hash;
            if pos + 1 >= key_len {
                self.index[slot].entry(hash).or_default().push(pos as u32);
            }
        }
        self.pushed = pos + 1;
    }

    /// The longest exact suffix match ending at `t`, or `None` when no length has a usable
    /// occurrence.
    ///
    /// Tries 16, 12, 8 and 4; the first length with an earlier occurrence whose next token is
    /// before `t` supplies the read. Occurrences are visited most recent first and at most
    /// `max_candidates` are counted. A stored end position is verified against `doc`, so a hash
    /// collision is skipped rather than counted.
    ///
    /// # Complexity
    ///
    /// Hashing the tried keys is `O(max_key)`, verification is `O(max_key)` per counted candidate,
    /// and aggregation is expected `O(candidates)`; `max_key <= 16` and `candidates` is at most
    /// `max_candidates`. Transient space is `O(candidates)`.
    pub(crate) fn read(&self, doc: &[u32], t: usize) -> Option<LongRead> {
        if self.max_candidates == 0 || t > doc.len() {
            return None;
        }
        for (slot, &key_len) in LONG_KEY_LENS.iter().enumerate().rev() {
            if key_len > t {
                continue;
            }
            let key = &doc[t - key_len..t];
            let Some(positions) = self.index[slot].get(&long_hash(key)) else {
                continue;
            };
            let mut counts: HashMap<u32, u32> = HashMap::new();
            let mut order: Vec<u32> = Vec::new();
            let mut taken = 0usize;
            for &end in positions.iter().rev() {
                let end = end as usize;
                // The next token must exist and lie strictly before the read position.
                if end + 1 >= t {
                    continue;
                }
                let Some(start) = (end + 1).checked_sub(key_len) else {
                    continue;
                };
                if &doc[start..=end] != key {
                    continue;
                }
                let next = doc[end + 1];
                if let Some(count) = counts.get_mut(&next) {
                    *count += 1;
                } else {
                    counts.insert(next, 1);
                    order.push(next);
                }
                taken += 1;
                if taken >= self.max_candidates {
                    break;
                }
            }
            if taken == 0 {
                continue;
            }
            let candidates: Vec<(u32, u32)> =
                order.iter().map(|&token| (token, counts[&token])).collect();
            let total: u32 = candidates.iter().map(|&(_, count)| count).sum();
            let max_count = candidates.iter().map(|&(_, count)| count).max()?;
            return Some(LongRead {
                key_len,
                agreement: f64::from(max_count) / f64::from(total),
                candidates,
                total,
            });
        }
        None
    }

    /// The head's proper distribution: `(count(y) + alpha * base) / (total + alpha)`, alpha = 1.
    ///
    /// `vocab` bounds the alphabet: a `y` at or above it gets zero mass. The distribution sums to
    /// one over `0..vocab` whenever `base` does.
    ///
    /// # Complexity
    ///
    /// `O(candidates)` time and `O(1)` space.
    pub(crate) fn prob(read: &LongRead, y: u32, vocab: u32, base: f64) -> f64 {
        if y >= vocab {
            return 0.0;
        }
        let count = read
            .candidates
            .iter()
            .find_map(|&(token, count)| (token == y).then_some(count))
            .unwrap_or(0);
        (f64::from(count) + LONG_ALPHA * base) / (f64::from(read.total) + LONG_ALPHA)
    }
}

#[cfg(test)]
mod tests {
    use super::{LongHead, LongRead};

    fn build(doc: &[u32]) -> LongHead {
        let mut head = LongHead::new(8);
        for pos in 0..doc.len() {
            head.push(doc, pos);
        }
        head
    }

    #[test]
    fn a_repeated_phrase_predicts_its_continuation() {
        let doc = [1, 2, 3, 4, 5, 1, 2, 3, 4];
        let head = build(&doc);
        let read = head.read(&doc, 9).expect("the four-token suffix recurs");
        assert_eq!(read.key_len, 4);
        assert_eq!(read.candidates, vec![(5, 1)]);
        assert_eq!(read.total, 1);
        assert_eq!(read.agreement, 1.0);
    }

    #[test]
    fn no_earlier_occurrence_returns_none() {
        let doc = [1, 2, 3, 4, 5, 6, 7, 8];
        let head = build(&doc);
        assert!(head.read(&doc, 8).is_none());
    }

    #[test]
    fn two_continuations_aggregate_to_half_agreement() {
        let doc = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 8, 9, 1, 2, 3, 4];
        let head = build(&doc);
        let read = head.read(&doc, 17).expect("both occurrences are before t");
        assert_eq!(read.key_len, 4);
        assert_eq!(read.candidates, vec![(8, 1), (5, 1)]);
        assert_eq!(read.total, 2);
        assert_eq!(read.agreement, 0.5);
    }

    #[test]
    fn the_longest_matching_key_wins() {
        let doc = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 5, 6, 7, 8, 42, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        let head = build(&doc);
        let read = head.read(&doc, 22).expect("the eight-token key recurs");
        assert_eq!(read.key_len, 8);
        assert_eq!(read.candidates, vec![(9, 1)]);
    }

    #[test]
    fn a_colliding_bucket_entry_is_verified() {
        let doc = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4];
        let mut head = build(&doc);
        // This end position is stored under the query key's hash but holds a different key.
        let hash = super::long_hash(&[1, 2, 3, 4]);
        head.index[0].entry(hash).or_default().push(6);
        let read = head
            .read(&doc, 12)
            .expect("the real occurrence is still found");
        assert_eq!(read.candidates, vec![(5, 1)]);
    }

    #[test]
    fn prob_is_normalized_over_the_vocabulary() {
        let read = LongRead {
            key_len: 4,
            candidates: vec![(1, 3), (3, 1)],
            total: 4,
            agreement: 0.75,
        };
        let base = [0.4, 0.3, 0.2, 0.1];
        let sum: f64 = (0..4)
            .map(|y| LongHead::prob(&read, y, 4, base[y as usize]))
            .sum();
        assert!((sum - 1.0).abs() < 1e-12, "sum = {sum}");
        assert!((LongHead::prob(&read, 1, 4, base[1]) - 0.66).abs() < 1e-12);
        assert!((LongHead::prob(&read, 2, 4, base[2]) - 0.04).abs() < 1e-12);
    }

    #[test]
    fn reset_clears_the_index() {
        let doc = [1, 2, 3, 4, 5, 1, 2, 3, 4];
        let mut head = build(&doc);
        assert!(head.read(&doc, 9).is_some());
        head.reset();
        assert!(head.read(&doc, 9).is_none());
        for pos in 0..doc.len() {
            head.push(&doc, pos);
        }
        assert!(head.read(&doc, 9).is_some());
    }
}
