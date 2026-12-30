//! The positional match head: the last place a token context occurred, and what followed it.
//!
//! An n-gram fold counts every continuation of a context and averages them. A match head keeps
//! only the most recent occurrence, so it is sharper where text repeats verbatim and it reaches
//! across documents, where a per-document cache does not. The gate decides how far to trust it:
//! the head offers one candidate token and one evidence column, exactly like the cache head.
//!
//! The table stores, per slot, the hash of a context of `order` tokens and the stream position
//! just after that context. [`MatchHead::query`] verifies the stored context against the fit
//! stream before it offers a prediction, so a hash collision is a miss, not a corrupted count.
//!
//! # Complexity
//!
//! Fit: `O(tokens · order)` hash steps and one slot write per position. Space: `2^bits` slots of
//! 16 B. Query: `O(order + run)` time and one slot read, with `run ≤ `[`MatchHead::MAX_RUN`].

/// One table slot; `pos == u64::MAX` is empty.
#[derive(Clone, Copy, Default)]
struct Slot {
    /// Hash of the context stored at `pos`.
    key: u64,
    /// The position just after the context, or `u64::MAX` when the slot is empty.
    pos: u64,
}

/// A verified match and the length of the repeated run that supports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    /// The token that followed the last occurrence of the context.
    pub token: u32,
    /// Tokens of context confirmed equal, from `order` up to [`MatchHead::MAX_RUN`].
    pub run: u32,
}

/// The last-occurrence table for one context order.
#[derive(Clone)]
pub struct MatchHead {
    order: u32,
    table: Vec<Slot>,
}

impl MatchHead {
    /// The longest run [`MatchHead::query`] reports.
    pub const MAX_RUN: u32 = 255;

    /// A table of `1 << bits` slots keyed by the last `order` tokens, or `None` outside the
    /// domain `2..=16` tokens and `12..=28` bits.
    ///
    /// A direct-mapped table keeps the last write per slot, so it retains a key only while no
    /// other key hashes to the slot after it. The useful table is therefore about as large as the
    /// number of distinct contexts: `2^28` slots (4 GiB) at a billion tokens, `2^26` at 46M.
    #[must_use]
    pub fn new(order: usize, bits: u32) -> Option<Self> {
        if !(2..=16).contains(&order) || !(12..=28).contains(&bits) {
            return None;
        }
        Some(Self {
            order: u32::try_from(order).ok()?,
            table: vec![Slot::default(); 1usize << bits],
        })
    }

    /// The context length in tokens.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order as usize
    }

    /// Bytes the table occupies.
    #[must_use]
    pub fn table_bytes(&self) -> usize {
        std::mem::size_of_val(self.table.as_slice())
    }

    /// The hash of `doc[t - order..t]`; `t` must be at least `order`.
    fn key(doc: &[u32], t: usize, order: usize) -> u64 {
        let mut hash = 0x9E37_79B9_7F4A_7C15u64;
        for &token in &doc[t - order..t] {
            hash = (hash ^ u64::from(token)).wrapping_mul(0x0000_0100_0000_01B3);
            hash ^= hash >> 29;
        }
        hash
    }

    /// The slot a key lands in: its low bits, which the table length masks.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the key is masked by `table.len() - 1`, so only pointer-width bits are kept"
    )]
    fn slot_of(&self, key: u64) -> usize {
        (key as usize) & (self.table.len() - 1)
    }

    /// Fit the table over the documents in `ranges` of `stream`, keeping the last occurrence of
    /// every context.
    ///
    /// The stream is the flat concatenation of the documents; `ranges` are half-open and exclude
    /// the `u32::MAX` separators, so a context never crosses a document boundary. Positions are
    /// stored in the stream's coordinates, which is what [`MatchHead::query`] verifies against.
    pub fn fit(&mut self, stream: &[u32], ranges: &[(usize, usize)]) {
        for &(a, b) in ranges {
            let doc = &stream[a..b];
            for t in self.order as usize..doc.len() {
                let key = Self::key(doc, t, self.order as usize);
                let index = self.slot_of(key);
                self.table[index] = Slot {
                    key,
                    pos: (a + t) as u64,
                };
            }
        }
    }

    /// The continuation of the most recent occurrence of `doc[t - order..t]` in `fit`.
    ///
    /// `None` when the position has no full context, the slot is empty, the key differs, or the
    /// stored context does not equal the queried one. The run length extends the verified context
    /// backwards while the two streams agree.
    #[must_use]
    pub fn query(&self, fit: &[u32], doc: &[u32], t: usize) -> Option<Match> {
        if t < self.order as usize || t > doc.len() {
            return None;
        }
        let key = Self::key(doc, t, self.order as usize);
        let slot = self.table[self.slot_of(key)];
        if slot.pos == u64::MAX || slot.key != key {
            return None;
        }
        let p = usize::try_from(slot.pos).ok()?;
        if p < self.order as usize || p >= fit.len() {
            return None;
        }
        if fit[p - self.order as usize..p] != doc[t - self.order as usize..t] {
            return None;
        }
        let mut run = self.order;
        while run < Self::MAX_RUN
            && p > run as usize
            && t > run as usize
            && fit[p - run as usize - 1] == doc[t - run as usize - 1]
        {
            run += 1;
        }
        Some(Match { token: fit[p], run })
    }
}

#[cfg(test)]
mod tests {
    use super::MatchHead;

    fn head(order: usize) -> MatchHead {
        MatchHead::new(order, 12).expect("in the domain")
    }

    #[test]
    fn the_last_occurrence_predicts_its_continuation() {
        let fit: Vec<u32> = (0..40).collect();
        let mut table = head(3);
        table.fit(&fit, &[(0, fit.len())]);
        // The last occurrence of (10, 11, 12) is followed by 13.
        let doc = vec![10, 11, 12];
        let found = table.query(&fit, &doc, 3).expect("a hit");
        assert_eq!(found.token, 13);
        assert!(found.run >= 3);
    }

    #[test]
    fn the_shortest_context_has_no_prediction() {
        let fit = vec![1u32, 2, 3, 4];
        let mut table = head(3);
        table.fit(&fit, &[(0, fit.len())]);
        let doc = vec![1u32, 2];
        assert_eq!(table.query(&fit, &doc, 2), None);
    }

    #[test]
    fn a_context_seen_once_is_a_hit_only_where_it_has_a_successor() {
        let fit = vec![7u32, 8, 9];
        let mut table = head(2);
        table.fit(&fit, &[(0, fit.len())]);
        let doc = vec![7u32, 8];
        assert_eq!(table.query(&fit, &doc, 2).map(|m| m.token), Some(9));
        // A context ending at the last token has no continuation and is never stored.
        let doc = vec![8u32, 9];
        assert_eq!(table.query(&fit, &doc, 2), None);
    }

    #[test]
    fn the_run_extends_beyond_the_key() {
        let fit: Vec<u32> = (0..30).collect();
        let mut table = head(2);
        table.fit(&fit, &[(0, fit.len())]);
        // The last occurrence of (18, 19) is followed by 20, and the stream before it agrees
        // with 14..20 for four more tokens.
        let doc: Vec<u32> = (14..20).collect();
        let found = table.query(&fit, &doc, 6).expect("a hit");
        assert_eq!(found.token, 20);
        assert_eq!(found.run, 6);
    }

    #[test]
    fn a_collision_is_rejected_by_the_stored_context() {
        let fit: Vec<u32> = (0..64).collect();
        let mut table = head(2);
        table.fit(&fit, &[(0, fit.len())]);
        // A document whose key lands in a slot with another key must be a miss whenever the
        // stored context disagrees, which the verification guarantees for any input.
        let doc = vec![1000u32, 1001];
        assert_eq!(table.query(&fit, &doc, 2), None);
    }

    #[test]
    fn the_domain_is_enforced() {
        assert!(MatchHead::new(1, 12).is_none());
        assert!(MatchHead::new(17, 12).is_none());
        assert!(MatchHead::new(4, 11).is_none());
        assert!(MatchHead::new(4, 29).is_none());
        assert!(MatchHead::new(4, 12).is_some());
        assert!(MatchHead::new(4, 28).is_some());
        assert_eq!(MatchHead::new(4, 12).expect("in the domain").order(), 4);
    }
}
