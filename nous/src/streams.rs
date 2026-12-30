//! Many parabolic streams addressed by key: one [`Parabolic`] per key, indexed by the hashtrinity
//! [`Table`].
//!
//! [`Parabolic`] is the arithmetic unit and is extracted to Lean
//! (`proof/corpus/Nous/Model/ParabolicAttention.lean`). This module is the container that lets a
//! decode step address many streams by key without a second arithmetic path: the key resolves to a
//! slot, and the slot's [`Parabolic`] runs the same checked [`Parabolic::push`] and
//! [`Parabolic::read`] bodies. It adds no arithmetic of its own, and it is not extracted: the index
//! is [`Table`], whose probe borrows the same `unsafe` core as the rest of the map module.
//!
//! The index holds the map face only. A key absent from the index has no state and reads as the
//! empty state's read `(0, 0)` for every `q` — the merge identity, not a sentinel; see
//! [`Streams::read`].
//!
//! # Why the push is not a table merge
//!
//! hashtrinity's merge is infallible (`(V, V) -> V`), and the parabolic push is checked `i64`
//! arithmetic that can refuse. The two are therefore sequenced rather than merged: the state is
//! advanced first, and the index is written only after the advance succeeds, so a refused push on
//! an absent key leaves no slot behind.  A key that is already present is advanced in place, and a
//! refusal leaves both the index and the state unchanged.

use crate::stream::Parabolic;
use apeiron::map::freq::Table;

/// A `key -> Parabolic` table: one parabolic stream per key.
///
/// Slots are dense (`0..len`), so [`Streams::read`] is one index read and one array read; the
/// states are `Copy` and live in one `Vec`, which makes a full pass over every stream a linear
/// scan of `32 B` per key.
#[derive(Debug, Clone, Default)]
pub struct Streams {
    index: Table<u64, u32>,
    states: Vec<Parabolic>,
}

impl Streams {
    /// An empty container.
    ///
    /// # Complexity
    ///
    /// `O(1)` time; `O(1)` space (the index allocates its first eight slots).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty container presized for `cap` keys.
    ///
    /// # Complexity
    ///
    /// `O(cap)` time and space: the index allocates `cap` slots and the state vector its backing
    /// array.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            index: Table::with_capacity(cap),
            states: Vec::with_capacity(cap),
        }
    }

    /// The number of keys with a state.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    #[must_use]
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Whether no key has a state.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// The state of `key`, or [`Parabolic::ZERO`] when the key is absent.
    ///
    /// # Complexity
    ///
    /// `O(1)` time: one index probe and one array read. `O(1)` space.
    #[must_use]
    pub fn state(&self, key: u64) -> Parabolic {
        match self.index.get(&key) {
            Some(&slot) => self.states[slot as usize],
            None => Parabolic::ZERO,
        }
    }

    /// Add one `(k, v)` token to `key`'s stream, creating the stream on first use.
    ///
    /// Every lane product and sum is checked `i64` arithmetic, as in [`Parabolic::push`]. `None` is
    /// returned on overflow, on a first-use push that would overflow, and when the slot address
    /// `u32` cannot hold another stream; in every case the container is left unchanged.
    ///
    /// # Complexity
    ///
    /// `O(1)` amortized time: one index probe, one array read, one checked push. The state vector
    /// grows by doubling, so `n` first uses cost `O(n)` total. `O(1)` space per stream.
    pub fn push(&mut self, key: u64, k: i64, v: i64) -> Option<()> {
        if let Some(&slot) = self.index.get(&key) {
            return self.states[slot as usize].push(k, v);
        }
        // First use: advance a detached state, then publish it. A refusal here must not create a
        // slot, and the slot address must fit the index's value type before the push grows the vec.
        let mut fresh = Parabolic::ZERO;
        fresh.push(k, v)?;
        let slot = u32::try_from(self.states.len()).ok()?;
        self.states.push(fresh);
        self.index.insert_merge_last_write(key, slot);
        Some(())
    }

    /// Read `key`'s stream against `q`: `(V + q·S, N + q·z)`, or `(0, 0)` for an absent key.
    ///
    /// The empty state reads `(0, 0)` for every `q`, so an absent key is the identity of the
    /// stream merge, not an error: the caller divides, and a zero denominator is the caller's
    /// normaliser case. `None` on overflow of a lane of a present state.
    ///
    /// # Complexity
    ///
    /// `O(1)` time: one index probe, one array read, two checked cell multiplies. `O(1)` space.
    #[must_use]
    pub fn read(&self, key: u64, q: i64) -> Option<(i64, i64)> {
        match self.index.get(&key) {
            Some(&slot) => self.states[slot as usize].read(q),
            None => Some((0, 0)),
        }
    }

    /// The decode step: add one `(k, v)` token to `key` and read it against `q`, with **one** index
    /// probe instead of the two that [`push`](Self::push) followed by [`read`](Self::read) costs.
    ///
    /// The push commits if its arithmetic lands, as in [`Parabolic::push`]; a read overflow then
    /// returns `None` with the token already added, so a caller that treats `None` as "nothing
    /// happened" must use the two calls. A refused first-use push creates no slot.
    ///
    /// # Complexity
    ///
    /// `O(1)` amortized time: one index probe, one checked push, two checked cell multiplies.
    /// `O(1)` space per stream.
    pub fn push_read(&mut self, key: u64, k: i64, v: i64, q: i64) -> Option<(i64, i64)> {
        if let Some(&slot) = self.index.get(&key) {
            let state = &mut self.states[slot as usize];
            state.push(k, v)?;
            return state.read(q);
        }
        let mut fresh = Parabolic::ZERO;
        fresh.push(k, v)?;
        // The read is taken before the slot is published so a read refusal still leaves the
        // advanced state indexed, the same as the present-key path.
        let out = fresh.read(q);
        let slot = u32::try_from(self.states.len()).ok()?;
        self.states.push(fresh);
        self.index.insert_merge_last_write(key, slot);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apeiron::cell::Cell;

    /// The pairwise numerator and denominator in `i128`, per key, in push order.
    fn pairwise(pairs: &[(u64, i64, i64)], q: i64) -> Vec<(u64, i128, i128)> {
        let mut out: Vec<(u64, i128, i128)> = Vec::new();
        for &(key, k, v) in pairs {
            let score = i128::from(1i64) + i128::from(q) * i128::from(k);
            match out.iter_mut().find(|(seen, _, _)| *seen == key) {
                Some((_, num, den)) => {
                    *num += score * i128::from(v);
                    *den += score;
                }
                None => out.push((key, score * i128::from(v), score)),
            }
        }
        out
    }

    #[test]
    fn absent_keys_read_the_empty_state() {
        let streams = Streams::new();
        assert!(streams.is_empty());
        for q in [0i64, 1, -1, i64::MAX, i64::MIN] {
            assert_eq!(streams.read(7, q), Some((0, 0)), "q {q}");
            assert_eq!(streams.state(7), Parabolic::ZERO);
        }
        assert!(streams.is_empty(), "a read created a slot");
    }

    #[test]
    fn keys_accumulate_independently() {
        let pairs = [
            (10u64, 2i64, 3i64),
            (11, -1, 4),
            (10, 5, -2),
            (12, 0, 7),
            (11, -3, -6),
            (10, 7, 1),
        ];
        let mut streams = Streams::new();
        for &(key, k, v) in &pairs {
            assert_eq!(streams.push(key, k, v), Some(()));
        }
        assert_eq!(streams.len(), 3);
        for q in [0i64, 1, -2, 11, -1_000_000] {
            for (key, want_num, want_den) in pairwise(&pairs, q) {
                let (num, den) = streams.read(key, q).expect("no lane leaves i64");
                assert_eq!(
                    (i128::from(num), i128::from(den)),
                    (want_num, want_den),
                    "key {key} q {q}"
                );
            }
        }
        // A key that was never pushed stays absent while the others carry state.
        assert_eq!(streams.read(13, 5), Some((0, 0)));
        assert_eq!(streams.len(), 3);
    }

    #[test]
    fn one_key_matches_the_single_stream() {
        let pairs = [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)];
        let mut one = Parabolic::ZERO;
        let mut streams = Streams::new();
        for &(k, v) in &pairs {
            assert_eq!(one.push(k, v), Some(()));
            assert_eq!(streams.push(99, k, v), Some(()));
        }
        assert_eq!(streams.state(99), one);
        for q in [0i64, 1, -2, 7, 11, -1_000_000] {
            assert_eq!(streams.read(99, q), one.read(q), "q {q}");
        }
    }

    #[test]
    fn a_refused_push_leaves_the_container_unchanged() {
        let mut streams = Streams::new();
        assert_eq!(streams.push(5, 2, 3), Some(()));
        assert_eq!(streams.push(6, -1, 4), Some(()));
        let before: Vec<(u64, Parabolic)> = (0..8).map(|key| (key, streams.state(key))).collect();
        let len = streams.len();

        // An existing key: the lane sum refuses, and both the state and the index stay put.
        assert_eq!(streams.push(5, i64::MAX, 1), None);
        assert_eq!(streams.push(5, i64::MIN, -1), None);
        // An absent key: the product refuses, and no slot is created for it.
        assert_eq!(streams.push(7, i64::MAX, 2), None);
        assert_eq!(streams.len(), len, "a refused first push created a slot");
        for (key, state) in before {
            assert_eq!(streams.state(key), state, "key {key} changed");
        }
        assert_eq!(streams.state(7), Parabolic::ZERO, "key 7 gained a state");
        assert_eq!(streams.read(7, 0), Some((0, 0)));
    }

    #[test]
    fn the_decode_step_matches_push_then_read() {
        let pairs = [
            (10u64, 2i64, 3i64),
            (11, -1, 4),
            (10, 5, -2),
            (12, 0, 7),
            (11, -3, -6),
        ];
        let mut two = Streams::new();
        let mut one = Streams::new();
        for &(key, k, v) in &pairs {
            for q in [0i64, 1, -2, 11] {
                assert_eq!(two.push(key, k, v), Some(()));
                let want = two.read(key, q);
                assert_eq!(one.push_read(key, k, v, q), want, "key {key} q {q}");
            }
        }
        for key in 10..13 {
            assert_eq!(one.state(key), two.state(key), "key {key}");
        }
    }

    #[test]
    fn a_refused_decode_step_creates_no_slot_and_commits_the_push() {
        let mut streams = Streams::new();
        // First use with an overflowing product: nothing is created.
        assert_eq!(streams.push_read(7, i64::MAX, 2, 0), None);
        assert!(streams.is_empty());
        assert_eq!(streams.read(7, 0), Some((0, 0)));
        // First use whose push lands but whose read overflows: the token is committed and the
        // slot exists, so the next read sees it.
        assert_eq!(streams.push_read(9, i64::MAX, 1, 2), None);
        assert_eq!(streams.len(), 1);
        assert_eq!(
            streams.state(9),
            Parabolic {
                num: Cell::new(i64::MAX, 1),
                den: Cell::new(i64::MAX, 1),
            }
        );
        assert_eq!(streams.read(9, 0), Some((1, 1)));
    }

    #[test]
    fn growth_preserves_every_key() {
        let n = 300u64;
        let mut streams = Streams::with_capacity(1);
        for key in 0..n {
            assert_eq!(streams.push(key, 1, i64::try_from(key).unwrap()), Some(()));
        }
        assert_eq!(streams.len(), usize::try_from(n).unwrap());
        for key in 0..n {
            let v = i64::try_from(key).unwrap();
            // `S = k·v = v`, `V = v`, `z = 1`, `N = 1`, so the read is `v·(1 + q)` over `1 + q`.
            for q in [0i64, 1, -3] {
                assert_eq!(
                    streams.read(key, q),
                    Some((v * (1 + q), 1 + q)),
                    "key {key} q {q}"
                );
            }
        }
        // Re-pushing after the resize still addresses the same slot: key 0 holds `(1, 1)` over
        // `(2, 2)` after the extra `(k, v) = (1, 1)`.
        assert_eq!(streams.push(0, 1, 1), Some(()));
        assert_eq!(streams.read(0, 0), Some((1, 2)));
        assert_eq!(streams.read(1, 0), Some((1, 1)));
    }
}
