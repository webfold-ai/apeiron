//! The token-level Kneser–Ney fold: the same interpolated absolute-discounting read as
//! [`crate::count_fold`], over `u32` BPE token ids instead of bytes.
//!
//! A byte fold's alphabet is 256 and its key packs seven context bytes into a `u64`. A BPE fold's
//! alphabet is tens of thousands of ids, so the same budget packs `floor(64 / bits)` symbols, with
//! `bits = ceil(log2(vocab))`: four symbols at 16 bits (65,536 ids) or three at 18 bits (262,144).
//! That is the domain below.
//!
//! The read is modified Kneser–Ney, with one discount per count bucket:
//!
//! ```text
//! p1(c)   = (c1(c) + alpha) / (N1 + alpha·V)
//! pj(c|h) = max(cj(h,c) − Dj(c), 0)/Nj(h) + (Bj(h)/Nj(h))·p(j−1)(c|h')
//! Dj(c)   = D1 if c = 1, D2 if c = 2, D3+ otherwise
//! Bj(h)   = D1·n1(h) + D2·n2(h) + D3·n3(h)
//! ```
//!
//! for every `j` whose context `h` is present, with `n1(h)`, `n2(h)`, `n3(h)` the number of
//! successors of `h` seen once, twice and more. `Bj(h)` is the mass the discounts remove, so the
//! recursion is normalised exactly. The three discounts are the count-of-counts estimates
//! `D1 = n1/(n1 + 2·n2)`, `D2 = 2·n2/(n2 + 2·n3)`, `D3 = 3·n3/(n3 + 2·n4)` over the level's
//! entries, derived from the fit tables and then frozen. This is the base the token bank's gate is
//! measured against: the gate's residual over this read is what the hashed heads add beyond a real
//! n-gram model, rather than beyond an add-one unigram.
//!
//! # Context split
//!
//! [`TokenKn::read`] reads with the fold's own history. Parallel scoring needs many readers over
//! one frozen table, so [`KnContext`] carries the history separately: [`TokenKn::read_at`] reads
//! at any context, and [`KnContext::advance`] moves one without touching counts. The sequential
//! [`TokenKn::push`] is the fit; [`TokenKn::observe`] is the fit's read-then-write pair.
//!
//! # Domain
//!
//! `order ∈ 1..=8`; a symbol outside `vocab` refuses and leaves the state unchanged, as does any
//! count that would leave `u32`. The key is exact packing when `order · bits ≤ 64`, with
//! `bits = ceil(log2(vocab))`, and a rolling 64-bit mix otherwise, so the order is not capped by
//! the width of a `u64` for a wide alphabet.
//!
//! # Complexity
//!
//! `push`, `advance` and `read` are `O(order)` expected time, independent of the sequence length.
//! The space is `O(distinct n-grams)` over the levels actually reached: three count, total and
//! type entries per distinct n-gram, plus the unigram.
//!
//! Grade: `tested`. The Lean normalization statement is
//! `Substrate.Algebra.Neural.KneserNey.kn_normalizes`, an `anchor` on this host; no theorem
//! refines this body.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "counts are below 2^53 and the alphabet below 2^24 by construction; the casts are \
              exact in that domain, and the read is f64 by contract"
)]

use apeiron::map::freq::FreqMap;

/// The default add-`alpha` smoothing of the unigram base.
pub const DEFAULT_ALPHA: f64 = 0.1;

/// How a context key is formed from the history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keying {
    /// `bits` per symbol packed into a `u64`; exact, and the pre-existing key layout.
    Packed(u32),
    /// A rolling 64-bit mix, for an order whose packed width would exceed `u64`.
    ///
    /// Two distinct n-grams collide with probability `2^-64`; at 2^28 live entries the expected
    /// number of collisions is below `1e-3`, and a collision merges two counts, which the read
    /// smooths over anyway.
    Hashed,
}

/// The odd multiplier of the 64-bit finalizer (the golden-ratio constant).
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// One step of the rolling context mix.
#[inline]
fn mix(context: u64, symbol: u64) -> u64 {
    (context ^ symbol.wrapping_mul(GOLDEN))
        .rotate_left(29)
        .wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

/// The default absolute discount before [`TokenKn::derive_discounts`] runs.
pub const DEFAULT_DISCOUNT: f64 = 0.5;

/// The largest supported order: the key budget of eight symbols is the outer bound.
pub const MAX_ORDER: usize = 8;

/// The successor histogram of one context, as the three counters modified KN needs.
///
/// `n1` and `n2` are the successors seen once and twice; `n3` is the rest. The discounted mass a
/// context gives back is `(D1·n1 + D2·n2 + D3·n3)/total`, which is exactly the mass the count
/// discounts remove — that is the difference from single-discount KN, where the mass is
/// `D·types/total` and every successor is discounted by the same amount.
#[derive(Clone, Copy, Debug, Default)]
pub struct ContextStat {
    /// Successors seen exactly once.
    pub n1: u32,
    /// Successors seen exactly twice.
    pub n2: u32,
    /// Successors seen three or more times.
    pub n3: u32,
    /// Total successor observations, `n1 + 2·n2 + Σ_{c≥3} c`.
    pub total: u32,
}

impl ContextStat {
    /// The histogram after `count` more observations of one successor, whose old count is `count`.
    ///
    /// A successor moves buckets, so the old bucket loses it: `1 → 2` decrements `n1` and
    /// increments `n2`. Leaving the old bucket in place would over-count the discounted mass and
    /// break normalisation.
    #[must_use]
    pub fn increment(self, count: u32) -> Option<Self> {
        let (n1, n2, n3) = match count {
            0 => (self.n1 + 1, self.n2, self.n3),
            1 => (self.n1.saturating_sub(1), self.n2 + 1, self.n3),
            2 => (self.n1, self.n2.saturating_sub(1), self.n3 + 1),
            _ => (self.n1, self.n2, self.n3),
        };
        Some(Self {
            n1,
            n2,
            n3,
            total: self.total.checked_add(1)?,
        })
    }
}

/// The exact counts of the saturated head entries: an open-addressed `u64 → u32` table.
///
/// [`PairTable`] stores one byte per slot, with `255` marking a count that does not fit. The exact
/// value lives here. The table is separate from the main probe because the head is small — the
/// 48.4M-token 4-gram has 46k saturated entries against 52.4M pairs — and a `HashMap` there would
/// pay bucket overhead on every level.
///
/// `occupied` is the state: `0` empty, `1` live, `2` deleted. A tombstone does not stop a probe;
/// it is reused by the next insert and dropped by `grow`. Deletion exists because `set_at` can
/// lower a count below 255 when a table is rebuilt or merged.
#[derive(Clone, Debug)]
struct HeadTable {
    keys: Vec<u64>,
    values: Vec<u32>,
    occupied: Vec<u8>,
    len: usize,
    tombs: usize,
}

impl Default for HeadTable {
    fn default() -> Self {
        Self::with_slots(16)
    }
}

impl HeadTable {
    fn with_slots(slots: usize) -> Self {
        let slots = slots.max(16);
        Self {
            keys: vec![0; slots],
            values: vec![0; slots],
            occupied: vec![0; slots],
            len: 0,
            tombs: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn capacity(&self) -> usize {
        self.keys.len()
    }

    /// The home slot of `key`. The head is small, so a modulo keeps the probe in `u64`; the main
    /// table's Lemire reduction is not needed at 46k entries.
    #[inline]
    fn index(&self, key: u64) -> usize {
        let slots = self.keys.len() as u64;
        (finalize(key) % slots) as usize
    }

    /// The exact count of `key`, `None` when absent.
    fn get(&self, key: u64) -> Option<u32> {
        let slots = self.keys.len();
        let mut index = self.index(key);
        for _ in 0..slots {
            match self.occupied[index] {
                0 => return None,
                1 if self.keys[index] == key => return Some(self.values[index]),
                _ => {}
            }
            index += 1;
            if index == slots {
                index = 0;
            }
        }
        None
    }

    /// Set `key → value`, reusing a tombstone on the probe path and growing past 3/4 occupancy.
    fn insert(&mut self, key: u64, value: u32) {
        if (self.len + self.tombs + 1) * 4 > self.keys.len() * 3 {
            self.grow();
        }
        let slots = self.keys.len();
        let mut index = self.index(key);
        let mut first_tomb = None;
        for _ in 0..slots {
            match self.occupied[index] {
                0 => {
                    let at = first_tomb.unwrap_or(index);
                    self.keys[at] = key;
                    self.values[at] = value;
                    self.occupied[at] = 1;
                    self.len += 1;
                    if first_tomb.is_some() {
                        self.tombs -= 1;
                    }
                    return;
                }
                1 if self.keys[index] == key => {
                    self.values[index] = value;
                    return;
                }
                2 if first_tomb.is_none() => first_tomb = Some(index),
                _ => {}
            }
            index += 1;
            if index == slots {
                index = 0;
            }
        }
        // Every slot is live or a tombstone; the load check should have grown first.
        self.grow();
        self.insert(key, value);
    }

    /// Delete `key`, leaving a tombstone that does not break another key's probe.
    fn remove(&mut self, key: u64) {
        let slots = self.keys.len();
        let mut index = self.index(key);
        for _ in 0..slots {
            match self.occupied[index] {
                0 => return,
                1 if self.keys[index] == key => {
                    self.occupied[index] = 2;
                    self.len -= 1;
                    self.tombs += 1;
                    return;
                }
                _ => {}
            }
            index += 1;
            if index == slots {
                index = 0;
            }
        }
    }

    /// Double the slot count and reinsert every live key, dropping tombstones.
    fn grow(&mut self) {
        let slots = self.keys.len() * 2 + 1;
        let keys = std::mem::take(&mut self.keys);
        let values = std::mem::take(&mut self.values);
        let occupied = std::mem::take(&mut self.occupied);
        self.keys = vec![0; slots];
        self.values = vec![0; slots];
        self.occupied = vec![0; slots];
        self.len = 0;
        self.tombs = 0;
        for index in 0..keys.len() {
            if occupied[index] == 1 {
                self.insert(keys[index], values[index]);
            }
        }
    }
}

/// An open-addressed `u64 → u32` count table: **9 bytes per slot** (8-byte key, 1-byte count,
/// head counts in `overflow`), against 12 for the wide form.
///
/// `FreqMap` fuses `(u64, V)` into one slot, so a `u32` value still occupies 16 bytes there
/// (alignment padding) on top of its control byte. This table stores the keys and the counts in
/// separate arrays, and — the reason it exists — its slot count need not be a power of two: the
/// 4-gram level at 1.109B tokens needs 509M slots, which a power-of-two table rounds to 1G.
///
/// The index is the high half of a 128-bit multiply of the key's finalizer by the slot count
/// (Lemire's reduction), exact for any slot count. The probe is linear. Counts below 255 are exact
/// in one byte; counts of 255 or more are exact in `overflow`, so nothing is lossy.
#[derive(Clone, Debug)]
struct PairTable {
    /// The full packed or hashed key. It cannot be truncated: a `Packed` key carries the context
    /// in its high bits, so a 32-bit short key keeps only the last symbol and merges every context
    /// that shares it. Measured at 200M: 63.9M trigrams collapsed to 23.9M and the read stopped
    /// being a probability, so the count is the only field that shrinks.
    keys: Vec<u64>,
    /// One count per slot: `0` empty, `1..=254` exact, `255` a saturated head entry whose exact
    /// count is in `overflow`. Saturation at 255 keeps the overflow to the top of the head, where
    /// a 4-bit code would have pushed millions of entries into it and spent more than it saved.
    codes: Vec<u8>,
    overflow: HeadTable,
    len: usize,
}

impl PairTable {
    /// A table of `slots` entries, at least 16.
    fn with_slots(slots: usize) -> Self {
        let slots = slots.max(16);
        Self {
            keys: vec![0; slots],
            codes: vec![0; slots],
            overflow: HeadTable::with_slots(16),
            len: 0,
        }
    }

    /// The number of live keys.
    fn len(&self) -> usize {
        self.len
    }

    /// Resident bytes: the 8-byte keys, the 1-byte codes and the head table's three arrays.
    fn bytes(&self) -> usize {
        self.keys.len() * 8
            + self.codes.len()
            + self.overflow.capacity() * (8 + std::mem::size_of::<u32>() + 1)
    }

    /// The number of head entries held in `overflow`.
    fn head_len(&self) -> usize {
        self.overflow.len()
    }

    /// Rehash the live entries into slots sized to them at the 8/7 load the insert path assumes.
    fn compact(&mut self) {
        let live = self.len;
        if live == 0 {
            return;
        }
        let want = slots_for(live as f64 * 8.0 / 7.0 * 1.02);
        if want >= self.keys.len() {
            return;
        }
        let mut fresh = Self::with_slots(want);
        for index in 0..self.keys.len() {
            let code = self.codes[index];
            if code == 0 {
                continue;
            }
            let key = self.keys[index];
            let value = if code == 255 {
                self.overflow.get(key).unwrap_or(255)
            } else {
                u32::from(code)
            };
            fresh.insert(key, value);
        }
        *self = fresh;
    }

    /// The count code at `index`.
    #[inline]
    fn code(&self, index: usize) -> u8 {
        self.codes[index]
    }

    /// Write the count code at `index`.
    #[inline]
    fn set_code(&mut self, index: usize, code: u8) {
        self.codes[index] = code;
    }

    /// Store one exact count, splitting the head into `overflow`.
    #[inline]
    fn set_at(&mut self, index: usize, key: u64, value: u32) {
        if value < 255 {
            self.set_code(index, u8::try_from(value).expect("value below 255"));
            self.overflow.remove(key);
        } else {
            self.set_code(index, 255);
            self.overflow.insert(key, value);
        }
    }

    /// The home slot of `key`: the high half of `hash · slots`.
    #[inline]
    fn index(&self, key: u64) -> usize {
        let slots = self.keys.len() as u128;
        ((u128::from(finalize(key)) * slots) >> 64) as usize
    }

    /// The count of `key`, zero when absent.
    #[inline]
    fn get(&self, key: u64) -> u32 {
        let slots = self.keys.len();
        let mut index = self.index(key);
        for _ in 0..slots {
            let code = self.code(index);
            if code == 0 {
                return 0;
            }
            if self.keys[index] == key {
                return if code < 255 {
                    u32::from(code)
                } else {
                    self.overflow.get(key).unwrap_or(255)
                };
            }
            index += 1;
            if index == slots {
                index = 0;
            }
        }
        0
    }

    /// Set `key → value`, growing when the load would pass 7/8.
    fn insert(&mut self, key: u64, value: u32) {
        if (self.len + 1) * 8 > self.keys.len() * 7 {
            self.grow();
        }
        self.insert_here(key, value);
    }

    /// Place `key → value` in the current table, growing once if the probe is blocked.
    fn insert_here(&mut self, key: u64, value: u32) {
        debug_assert!(value > 0, "a live slot has a positive count");
        let slots = self.keys.len();
        let mut index = self.index(key);
        for _ in 0..slots {
            let code = self.code(index);
            if code == 0 {
                self.keys[index] = key;
                self.set_at(index, key, value);
                self.len += 1;
                return;
            }
            if self.keys[index] == key {
                self.set_at(index, key, value);
                return;
            }
            index += 1;
            if index == slots {
                index = 0;
            }
        }
        panic!("count table probe exhausted at 7/8 load");
    }

    /// Double the slot count and reinsert every live key.
    fn grow(&mut self) {
        let slots = self.keys.len() * 2 + 1;
        let keys = std::mem::take(&mut self.keys);
        let codes = std::mem::take(&mut self.codes);
        let overflow = std::mem::take(&mut self.overflow);
        self.keys = vec![0; slots];
        self.codes = vec![0; slots];
        self.overflow = HeadTable::with_slots(16);
        self.len = 0;
        for (index, &key) in keys.iter().enumerate() {
            let code = codes[index];
            if code == 0 {
                continue;
            }
            let count = if code < 255 {
                u32::from(code)
            } else {
                overflow.get(key).unwrap_or(255)
            };
            self.insert_here(key, count);
        }
    }

    /// Add one to `key`'s count, inserting it at 1 when absent.
    fn insert_or_increment(&mut self, key: u64) {
        if (self.len + 1) * 8 > self.keys.len() * 7 {
            self.grow();
        }
        let slots = self.keys.len();
        let mut index = self.index(key);
        for _ in 0..slots {
            let code = self.code(index);
            if code == 0 {
                self.keys[index] = key;
                self.set_code(index, 1);
                self.len += 1;
                return;
            }
            if self.keys[index] == key {
                match code {
                    1..=253 => self.set_code(index, code + 1),
                    254 => {
                        self.set_code(index, 255);
                        self.overflow.insert(key, 255);
                    }
                    _ => {
                        let count = self.overflow.get(key).unwrap_or(255);
                        self.overflow.insert(key, count.saturating_add(1));
                    }
                }
                return;
            }
            index += 1;
            if index == slots {
                index = 0;
            }
        }
        panic!("count table probe exhausted at 7/8 load");
    }

    /// Visit every live key and its count.
    fn for_each_live(&self, mut visit: impl FnMut(u64, u32)) {
        for index in 0..self.keys.len() {
            let code = self.code(index);
            if code == 0 {
                continue;
            }
            let key = self.keys[index];
            let count = if code < 255 {
                u32::from(code)
            } else {
                self.overflow.get(key).unwrap_or(255)
            };
            visit(key, count);
        }
    }

    /// Add counts **exactly** `1..=4` to `n`: `n4` is the number of events seen four times, which
    /// is what `D3 = 3·n3/(n3 + 2·n4)` needs. Counts of five or more contribute to no bucket.
    fn histogram(&self, n: &mut [u64; 5]) {
        for index in 0..self.keys.len() {
            let code = self.code(index);
            if (1..=4).contains(&code) {
                n[code as usize] += 1;
            }
        }
    }
}

/// A splitmix64 finalizer: the index needs the high bits to carry the packed key's low context
/// bits, which a raw packed key does not.
#[inline]
fn finalize(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One context length: `counts` keyed by context-symbol, and the successor histogram keyed by
/// context alone.
#[derive(Clone, Debug)]
struct Level {
    /// Counts of `(context, successor)` pairs in the 9-byte slot table. `u32` is the compact
    /// representation: a stream long enough to give one pair `2^32` observations is refused by
    /// [`TokenKn::push`].
    counts: PairTable,
    stats: FreqMap<u64, ContextStat>,
    discount: [f64; 3],
}

impl Level {
    fn new(discount: f64) -> Self {
        Self {
            counts: PairTable::with_slots(16),
            stats: FreqMap::with_capacity(8),
            discount: [discount; 3],
        }
    }
}

/// [`Level::discount_of`] for a discount set not attached to a level.
#[inline]
fn bucket_discount(discount: [f64; 3], count: u32) -> f64 {
    match count {
        0 | 1 => discount[0],
        2 => discount[1],
        _ => discount[2],
    }
}

/// Shrink a context's own count-of-counts discounts toward the level estimate.
///
/// `pLevel_normalizes` holds for every context and every `0 ≤ D1 ≤ 1`, `0 ≤ D2 ≤ 2`,
/// `0 ≤ D3 ≤ 3` independently, so a discount may depend on the context's own histogram. The
/// context stores `n1`, `n2` and `n3` but not `n4`, so `D3` stays at the level value and the
/// blend covers `D1` and `D2`. `weight = m/(m + kappa)` over the `m = n1 + n2 + n3` distinct
/// successors.
fn local_discounts(stat: ContextStat, level: [f64; 3], kappa: f64) -> [f64; 3] {
    let n1 = f64::from(stat.n1);
    let n2 = f64::from(stat.n2);
    let n3 = f64::from(stat.n3);
    let successors = n1 + n2 + n3;
    let weight = successors / (successors + kappa);
    let d1 = if stat.n1 == 0 {
        level[0]
    } else {
        n1 / (n1 + 2.0 * n2)
    };
    let d2 = if stat.n2 == 0 {
        level[1]
    } else {
        2.0 * n2 / (n2 + 2.0 * n3)
    };
    [
        weight * d1 + (1.0 - weight) * level[0],
        weight * d2 + (1.0 - weight) * level[1],
        level[2],
    ]
}

/// The key of the entry `(context, token)`, in the mode the fold was built with.
#[inline]
fn entry_key(context: u64, token: u32, keying: Keying) -> u64 {
    match keying {
        Keying::Packed(bits) => context << bits | u64::from(token),
        Keying::Hashed => mix(context, u64::from(token)),
    }
}

/// The last `order - 1` tokens, oldest first, plus how many are filled.
///
/// This is the only mutable state a read needs, so a frozen [`TokenKn`] admits one context per
/// worker.
#[derive(Clone, Copy, Debug, Default)]
pub struct KnContext {
    history: [u32; MAX_ORDER],
    filled: usize,
}

impl KnContext {
    /// Drop the history: the next token starts a new document.
    pub const fn reset(&mut self) {
        self.filled = 0;
    }

    /// The number of context tokens currently held (`0..=order - 1`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.filled
    }

    /// True when no context token is held.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.filled == 0
    }

    /// Move the context forward by `token` without reading; the fold must have `order > 1`.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    pub fn advance(&mut self, token: u32, order: usize, vocab: u32) {
        if order <= 1 || token >= vocab {
            return;
        }
        let symbol = token;
        if self.filled == order - 1 {
            self.history.copy_within(1..self.filled, 0);
            self.history[self.filled - 1] = symbol;
        } else {
            self.history[self.filled] = symbol;
            self.filled += 1;
        }
    }

    /// The keys of every suffix length `1..=depth_max`, in one `O(order)` pass.
    fn keys(&self, depth_max: usize, keying: Keying) -> [u64; MAX_ORDER] {
        let mut keys = [0u64; MAX_ORDER];
        if depth_max == 0 {
            return keys;
        }
        let start = self.filled - depth_max;
        match keying {
            Keying::Packed(bits) => {
                let mut key = 0u64;
                for &symbol in &self.history[start..self.filled] {
                    key = key << bits | u64::from(symbol);
                }
                keys[depth_max] = key;
                for depth in (1..depth_max).rev() {
                    key &= (1u64 << (bits * depth as u32)) - 1;
                    keys[depth] = key;
                }
            }
            Keying::Hashed => {
                // The window is oldest-first, so walking it backward accumulates the hash of the
                // last 1, 2, … symbols: `keys[d]` must be the last `d`, not a prefix of the
                // window, and only the reversed walk gives that.
                let mut key = 0u64;
                for (offset, &symbol) in self.history[start..self.filled].iter().rev().enumerate() {
                    key = mix(key, u64::from(symbol));
                    keys[offset + 1] = key;
                }
            }
        }
        keys
    }
}

/// One pending level write, computed before any lane is stored.
#[derive(Clone, Copy, Default)]
struct Pending {
    live: bool,
    depth: usize,
    shard: usize,
    key: u64,
    context: u64,
    count_next: u32,
    stats_next: ContextStat,
}

/// The context-dependent constants of a read: the successor histogram and discounts of each level.
///
/// A candidate set of `m` tokens re-reads the same context histogram `m` times. [`TokenKn::view`]
/// reads it once; [`TokenKn::read_view`] then needs only the count entry per level. This is the
/// difference between about `3·m` table reads and `m` per token.
#[derive(Clone, Copy, Debug, Default)]
pub struct KnView {
    stat: [ContextStat; MAX_ORDER],
    discount: [[f64; 3]; MAX_ORDER],
    keys: [u64; MAX_ORDER],
    depth_max: usize,
}

impl KnView {
    /// The total successor count of the view's deepest context; zero when the context is unseen.
    #[must_use]
    pub const fn deepest_total(&self) -> u32 {
        self.stat[self.depth_max].total
    }

    /// The deepest depth the context reached: the index of the entry [`TokenKn::read_view`] returns.
    ///
    /// [`TokenKn::reads_view`] fills the entries past this depth with the same probability, so a
    /// caller that wants the deepest read without a second walk indexes this.
    #[must_use]
    pub const fn depth_max(&self) -> usize {
        self.depth_max
    }
}

/// The context-count distribution of one level: the sizes a compact layout has to hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelStats {
    /// Distinct contexts at the level (the number of [`ContextStat`] entries).
    pub contexts: u64,
    /// Distinct `(context, successor)` pairs (the number of count entries).
    pub pairs: u64,
    /// Contexts seen exactly once.
    pub once: u64,
    /// Contexts seen exactly twice.
    pub twice: u64,
    /// Contexts seen more than twice.
    pub more: u64,
    /// Pairs whose context was seen at least twice; a layout that drops singleton contexts keeps
    /// this many pairs.
    pub repeated_pairs: u64,
    /// Contexts seen at least twice.
    pub contexts_ge2: u64,
    /// Pairs whose context was seen at least twice.
    pub pairs_ge2: u64,
    /// Contexts seen at least three times.
    pub contexts_ge3: u64,
    /// Pairs whose context was seen at least three times.
    pub pairs_ge3: u64,
    /// Contexts seen at least four times.
    pub contexts_ge4: u64,
    /// Pairs whose context was seen at least four times.
    pub pairs_ge4: u64,
}

/// The order-`k` Kneser–Ney fold over one token stream.
#[derive(Clone, Debug)]
pub struct TokenKn {
    order: usize,
    vocab: u32,
    /// The bits of one packed symbol, `ceil(log2(vocab))`.
    symbol_bits: u32,
    /// How a key is formed: packed when `order · symbol_bits ≤ 64`, else hashed.
    keying: Keying,
    alpha: f64,
    /// A level whose context total is below this is treated as unseen (the read stops).
    ///
    /// `1` is exact interpolated KN. `2` drops singleton contexts: their successor gets
    /// `(1 − D) + D·p_lower` from the exact read, while the pruned read keeps `p_lower`. The
    /// difference is the estimate a compact layout gives up to avoid storing the singleton level.
    min_total: u32,
    /// Per-context discount shrinkage, `0` for the level discount at every context.
    ///
    /// `kappa > 0` blends each context's own count-of-counts estimate toward the level estimate
    /// with weight `m/(m + kappa)`; see [`TokenKn::set_local_discount`].
    local_discount: f64,
    /// `shards[s][d]` is the `(d + 1)`-gram level of shard `s`; `shards[s][0]` is the unigram.
    ///
    /// An entry belongs to the shard of its *context*, so every successor of a context and that
    /// context's [`ContextStat`] live in one shard: a read needs one shard per level, not one
    /// lookup per shard. Every shard counts the unigram, which makes the base identical in all of
    /// them; the read takes shard 0's.
    shards: Vec<Vec<Level>>,
    /// `shards.len() - 1`; the shard index is the high bits of a mixed key.
    shard_mask: usize,
    ctx: KnContext,
    total: i64,
    /// The continuation unigram: how many distinct contexts each token follows. KN's base level
    /// is a type count, not the raw token frequency, and the two differ exactly on the words that
    /// appear in many contexts. Built during the fit (a new bigram type bumps its successor).
    cont: Vec<u32>,
    /// `Σ cont`; zero for a fold with no bigram type, where the read keeps the raw unigram.
    cont_total: u64,
}

/// The shard an entry with context key `key` belongs to.
///
/// The low bits of a packed key are the *newest* symbol, so the shard index mixes first: for a
/// 16-bit alphabet a raw shift would put every bigram in one shard.
#[inline]
fn shard_of(key: u64, mask: usize) -> usize {
    (key.wrapping_mul(GOLDEN) >> 40) as usize & mask
}

impl TokenKn {
    /// A fold of `order` with `alpha = 0.1` and every discount at `0.5`.
    ///
    /// `None` when `order` is outside `1..=8` or `vocab` is zero. An order whose packed width
    /// exceeds `u64` uses hashed keys rather than refusing.
    #[must_use]
    pub fn new(order: usize, vocab: u32) -> Option<Self> {
        Self::with_parameters(order, vocab, DEFAULT_ALPHA, DEFAULT_DISCOUNT)
    }

    /// A fold with explicit smoothing and one discount for every level above the unigram.
    ///
    /// `None` outside the domain; the unigram must be level 0.
    #[must_use]
    pub fn with_parameters(order: usize, vocab: u32, alpha: f64, discount: f64) -> Option<Self> {
        Self::with_shards(order, vocab, alpha, discount, 1)
    }

    /// A fold sharded `shards` ways, which is the unit the parallel fit writes into.
    ///
    /// `shards` is rounded up to a power of two. The read and the sequential fit are identical to
    /// a one-shard fold: sharding changes which table an entry is stored in, not any count.
    ///
    /// # Complexity
    ///
    /// `O(shards · order)` space for the empty tables.
    #[must_use]
    pub fn with_shards(
        order: usize,
        vocab: u32,
        alpha: f64,
        discount: f64,
        shards: usize,
    ) -> Option<Self> {
        if !(1..=MAX_ORDER).contains(&order) || vocab == 0 || shards == 0 {
            return None;
        }
        let symbol_bits = (32 - vocab.saturating_sub(1).leading_zeros()).max(1);
        let keying = if order as u32 * symbol_bits <= 64 {
            Keying::Packed(symbol_bits)
        } else {
            Keying::Hashed
        };
        if !alpha.is_finite() || alpha <= 0.0 || !discount.is_finite() || discount <= 0.0 {
            return None;
        }
        let count = shards.next_power_of_two();
        let shards: Vec<Vec<Level>> = (0..count)
            .map(|_| {
                (0..order)
                    .map(|depth| {
                        if depth == 0 {
                            Level::new(0.0)
                        } else {
                            Level::new(discount)
                        }
                    })
                    .collect()
            })
            .collect();
        Some(Self {
            order,
            vocab,
            symbol_bits,
            keying,
            alpha,
            min_total: 1,
            local_discount: 0.0,
            shards,
            shard_mask: count - 1,
            ctx: KnContext::default(),
            total: 0,
            cont: vec![0; vocab as usize],
            cont_total: 0,
        })
    }

    /// The number of shards the fold was built with.
    #[must_use]
    pub fn shards(&self) -> usize {
        self.shards.len()
    }

    /// The order this fold was built with.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// The alphabet size.
    #[must_use]
    pub const fn vocab(&self) -> u32 {
        self.vocab
    }

    /// The bits of one packed symbol, `ceil(log2(vocab))`.
    #[must_use]
    pub const fn symbol_bits(&self) -> u32 {
        self.symbol_bits
    }

    /// True when an order's packed width exceeds `u64` and the keys are hashed.
    #[must_use]
    pub const fn is_hashed(&self) -> bool {
        matches!(self.keying, Keying::Hashed)
    }

    /// The number of tokens folded.
    #[must_use]
    pub const fn total(&self) -> i64 {
        self.total
    }

    /// Resident bytes of the count tables at each level: 4-byte keys, 1-byte codes and the head
    /// overflow's capacity.
    #[must_use]
    pub fn table_bytes(&self) -> Vec<usize> {
        (0..self.order)
            .map(|depth| {
                self.shards
                    .iter()
                    .map(|shard| shard[depth].counts.bytes())
                    .sum()
            })
            .collect()
    }

    /// Per level, the live pairs and the head entries held in the overflow map.
    #[must_use]
    pub fn table_head(&self) -> Vec<(usize, usize)> {
        (0..self.order)
            .map(|depth| {
                self.shards.iter().fold((0, 0), |(live, head), shard| {
                    let table = &shard[depth].counts;
                    (live + table.len(), head + table.head_len())
                })
            })
            .collect()
    }

    /// The number of live count entries at each level, shortest context first.
    #[must_use]
    pub fn table_len(&self) -> Vec<usize> {
        (0..self.order)
            .map(|depth| {
                self.shards
                    .iter()
                    .map(|shard| shard[depth].counts.len())
                    .sum()
            })
            .collect()
    }

    /// Visit every live `(context, successor, count)` at `depth`, oldest context token first.
    ///
    /// `visit` receives the decoded context, the successor, the pair count and the context's
    /// successor total. Only exact packed keys decode: a hashed fold and a depth outside
    /// `1..order` return `None` before the first visit, leaving the caller's state unchanged.
    ///
    /// # Complexity
    ///
    /// `O(live entries at depth)` expected time and `O(order)` transient space.
    #[must_use]
    pub fn for_each_count(
        &self,
        depth: usize,
        mut visit: impl FnMut(&[u32], u32, u32, u32),
    ) -> Option<()> {
        if depth == 0 || depth >= self.order {
            return None;
        }
        let Keying::Packed(bits) = self.keying else {
            return None;
        };
        let mask = (1u64 << bits) - 1;
        let mut context = [0u32; MAX_ORDER];
        for shard in &self.shards {
            let level = &shard[depth];
            level.counts.for_each_live(|key, count| {
                let successor = (key & mask) as u32;
                let packed = key >> bits;
                for (offset, slot) in context.iter_mut().enumerate().take(depth) {
                    *slot = ((packed >> (bits * (depth - 1 - offset) as u32)) & mask) as u32;
                }
                let total = level.stats.get(&packed).copied().unwrap_or_default().total;
                visit(&context[..depth], successor, count, total);
            });
        }
        Some(())
    }

    /// Rehash every count table into slots sized to the live entries and return the bytes freed.
    ///
    /// The fit pre-sizes each level from a distinct-pair law calibrated on unpruned text. A fold
    /// that prunes rare contexts can leave the table at a small fraction of its allocation:
    /// `TinyStories` order 3 keeps 17.2M live pairs in 149M slots, 1.35 GB used as 1.21 GB. The
    /// rehash is `O(live)` per level and does not change any count or read. Every `fit_*` ends
    /// with it, so a second call frees nothing.
    ///
    /// # Complexity
    ///
    /// `O(live)` time and `O(live)` transient space per level, one level at a time.
    pub fn compact(&mut self) -> usize {
        let before: usize = self.table_bytes().iter().sum();
        for shard in &mut self.shards {
            for level in shard.iter_mut().skip(1) {
                level.counts.compact();
            }
        }
        before.saturating_sub(self.table_bytes().iter().sum())
    }

    /// Compact the count tables and log the bytes freed, when any.
    ///
    /// Every fit ends with this rather than leaving the caller to remember the rehash; the line
    /// makes the rehash visible in a run log.
    fn compact_after_fit(&mut self) {
        let freed = self.compact();
        if freed > 0 {
            eprintln!("kn compact: freed {:.1} MB", freed as f64 / 1e6);
        }
    }

    /// The three count-of-counts discounts of the level with `depth` context symbols.
    #[must_use]
    pub fn discounts(&self, depth: usize) -> Option<[f64; 3]> {
        self.shards
            .first()
            .and_then(|shard| shard.get(depth))
            .map(|level| level.discount)
    }

    /// The context total below which a level is treated as unseen: `1` is exact KN.
    #[must_use]
    pub const fn min_total(&self) -> u32 {
        self.min_total
    }

    /// Drop every context seen fewer than `min_total` times from the read.
    ///
    /// The counts stay in the tables; this changes the read, not the fit. `1` restores exact KN,
    /// `2` is the pruned model a compact level layout can store without singletons.
    pub fn set_min_total(&mut self, min_total: u32) {
        self.min_total = min_total.max(1);
    }

    /// Blend each context's own discounts toward the level estimate with weight
    /// `m/(m + kappa)`, where `m` is the context's distinct successors.
    ///
    /// `kappa = 0`, a negative value or a non-finite value restores the level discount at every
    /// context. The read stays a distribution for every `kappa`: each blended discount stays
    /// inside `D1 ≤ 1`, `D2 ≤ 2`, `D3 ≤ 3`, which is the hypothesis of the normalization
    /// theorem `pLevel_normalizes`.
    ///
    /// Measured on the 49M fit, every `kappa` in 1, 4, 16 raised the Dolly score; the level
    /// estimate is the better shrinkage target (`bench/notes/2026-11-29-local-discount.md`).
    pub fn set_local_discount(&mut self, kappa: f64) {
        self.local_discount = if kappa.is_finite() && kappa > 0.0 {
            kappa
        } else {
            0.0
        };
    }

    /// The per-context discount shrinkage, `0` when the read uses the level discounts.
    #[must_use]
    pub const fn local_discount(&self) -> f64 {
        self.local_discount
    }

    /// The context-count distribution at `depth`, summed over the shards.
    ///
    /// `depth == 0` has no context entries; its counts are the unigram's distinct tokens. The
    /// method walks every [`ContextStat`] of the level, so it is `O(contexts)` and is a sizing
    /// diagnostic, not part of the read.
    #[must_use]
    pub fn level_stats(&self, depth: usize) -> Option<LevelStats> {
        let shards = self.shards.first()?;
        shards.get(depth)?;
        if depth == 0 {
            let pairs = self.shards.first()?[0].counts.len() as u64;
            return Some(LevelStats {
                contexts: pairs,
                pairs,
                ..LevelStats::default()
            });
        }
        let mut stats = LevelStats::default();
        for shard in &self.shards {
            let level = &shard[depth];
            stats.pairs += level.counts.len() as u64;
            for stat in level.stats.values() {
                stats.contexts += 1;
                match stat.total {
                    0 | 1 => stats.once += 1,
                    2 => stats.twice += 1,
                    _ => stats.more += 1,
                }
                if stat.total >= 2 {
                    let distinct = u64::from(stat.n1) + u64::from(stat.n2) + u64::from(stat.n3);
                    stats.repeated_pairs += distinct;
                    stats.contexts_ge2 += 1;
                    stats.pairs_ge2 += distinct;
                }
                if stat.total >= 3 {
                    stats.contexts_ge3 += 1;
                    stats.pairs_ge3 += u64::from(stat.n1) + u64::from(stat.n2) + u64::from(stat.n3);
                }
                if stat.total >= 4 {
                    stats.contexts_ge4 += 1;
                    stats.pairs_ge4 += u64::from(stat.n1) + u64::from(stat.n2) + u64::from(stat.n3);
                }
            }
        }
        Some(stats)
    }

    /// The number of context tokens currently held (`0..=order - 1`).
    #[must_use]
    pub const fn context_len(&self) -> usize {
        self.ctx.filled
    }

    /// The current context, for [`TokenKn::read_at`].
    #[must_use]
    pub const fn context(&self) -> &KnContext {
        &self.ctx
    }

    /// Drop the context but keep the counts: the next token starts a new document.
    pub fn reset(&mut self) {
        self.ctx.reset();
    }

    /// Move the context forward without changing any count. Frozen scoring uses this after a read.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    pub fn advance(&mut self, token: u32) {
        self.ctx.advance(token, self.order, self.vocab);
    }

    /// Fold one observed `token` into every level whose context is complete, then advance.
    ///
    /// `None` when `token` is outside the vocabulary or a pair would reach `2^32` observations;
    /// the state is then unchanged.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time: at most three table reads and three writes per level.
    pub fn push(&mut self, token: u32) -> Option<()> {
        if token >= self.vocab {
            return None;
        }
        let mask = self.shard_mask;
        let keying = self.keying;
        let order = self.order;
        let new_bigram = fold_token(
            &mut self.shards,
            None,
            &[],
            mask,
            keying,
            order,
            self.vocab,
            &mut self.ctx,
            token,
            &mut self.cont,
        )?;
        self.total = self.total.checked_add(1)?;
        if new_bigram {
            self.cont_total = self.cont_total.checked_add(1)?;
        }
        Some(())
    }

    /// Fold every document into the shut shard, in parallel, then freeze the counts.
    ///
    /// Each worker owns one shard and inserts only the entries whose context hashes to it, so two
    /// workers never touch the same table and no count is shared. Every worker walks the whole
    /// stream, which reads 2.2 GB of ids `shards` times — the read is bandwidth, the inserts are
    /// the cost, and the inserts divide exactly.
    ///
    /// Returns `None` if a token is outside the vocabulary; the tables are then partial.
    ///
    /// # Complexity
    ///
    /// `O(tokens · order / shards)` inserts per worker, `O(tokens)` reads.
    #[must_use]
    pub fn fit_parallel(&mut self, docs: &[&[u32]], threads: usize) -> Option<()> {
        self.cont.fill(0);
        self.cont_total = 0;
        if threads <= 1 || self.shards.len() == 1 {
            for &doc in docs {
                self.reset();
                for &token in doc {
                    self.push(token)?;
                }
            }
            self.reset();
            self.compact_after_fit();
            return Some(());
        }
        let total = docs.iter().try_fold(0i64, |sum, doc| {
            sum.checked_add(i64::try_from(doc.len()).ok()?)
        })?;
        // Pre-size every level from the measured distinct-pair law. `FreqMap` grows by doubling
        // into a fresh allocation, so at a billion tokens an un-sized level would need its old
        // and new tables live at once; a sizing estimate that lands in the right power-of-two
        // band removes that peak. The unigram lives in shard 0 only.
        let tokens = u64::try_from(total).ok()?;
        let shards = self.shards.len();
        for shard in &mut self.shards {
            for depth in 1..self.order {
                let pairs = pair_entries(tokens, PAIR_BASE[depth]) * 1.02 / shards as f64;
                let contexts = pair_entries(tokens, PAIR_BASE[depth - 1]) / shards as f64;
                shard[depth].counts = PairTable::with_slots(slots_for(pairs * 8.0 / 7.0));
                // No headroom on the histogram: `FreqMap` rounds the request to a power of two,
                // and 2% over the 2^25 boundary doubles 0.84 GB to 1.68 GB. The law is calibrated
                // at 1.109B and within 1% at 200M, where a miss only grows a 200M-scale table.
                shard[depth].stats = FreqMap::with_capacity(slots_for(contexts));
            }
        }
        self.shards[0][0].counts = PairTable::with_slots(self.vocab as usize);
        let mask = self.shard_mask;
        let keying = self.keying;
        let order = self.order;
        let vocab = self.vocab;
        let failed = std::sync::atomic::AtomicBool::new(false);
        // Each worker owns one shard and accumulates its own continuation unigram: two workers
        // can create a new bigram ending in the same token, so a shared array would race. The
        // arrays merge after the scope; a bigram belongs to one shard, so no type is counted
        // twice.
        let mut local_cont: Vec<Vec<u32>> = (0..self.shards.len())
            .map(|_| vec![0u32; self.vocab as usize])
            .collect();
        std::thread::scope(|scope| {
            for (index, (shard, cont)) in self
                .shards
                .iter_mut()
                .zip(local_cont.iter_mut())
                .enumerate()
            {
                let failed = &failed;
                scope.spawn(move || {
                    let slots = std::slice::from_mut(shard);
                    let cont = cont.as_mut_slice();
                    let mut ctx = KnContext::default();
                    for &doc in docs {
                        ctx.reset();
                        for &token in doc {
                            if token >= vocab {
                                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                            if fold_token(
                                slots,
                                Some(index),
                                &[],
                                mask,
                                keying,
                                order,
                                vocab,
                                &mut ctx,
                                token,
                                cont,
                            )
                            .is_none()
                            {
                                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                });
            }
        });
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        for local in &local_cont {
            for (slot, &count) in self.cont.iter_mut().zip(local) {
                *slot += count;
            }
        }
        self.cont_total = self.cont.iter().map(|&count| u64::from(count)).sum();
        self.total = total;
        self.reset();
        self.compact_after_fit();
        Some(())
    }

    /// Fold with the deepest level pruned to contexts observed at least `deep_min_total` times.
    ///
    /// Two walks: the first counts each deepest-level context, the second folds every level and
    /// skips a deepest context below the threshold. Levels below the deepest are exact, and the
    /// read is unchanged: a skipped context has no [`ContextStat`], so [`TokenKn::read_view`]
    /// stops at it exactly as at a context whose total is zero.
    ///
    /// The deepest level's discounts come from the retained pairs; the other levels' are exact.
    /// `deep_min_total <= 1` is [`TokenKn::fit_parallel`].
    ///
    /// # Complexity
    ///
    /// Two walks of `O(tokens · order / shards)` inserts per worker over `O(tokens)` reads.
    ///
    /// # Panics
    ///
    /// The pair table panics if a probe exhausts a table past 7/8 load; the sizing law keeps the
    /// load below it, and an estimate that is too small grows the table instead.
    #[allow(
        clippy::too_many_lines,
        reason = "the two walks, the filter build and the continuation-unigram merge share the \
                  sizing decisions and cannot be split without passing the same six locals"
    )]
    pub fn fit_pruned_parallel(
        &mut self,
        docs: &[&[u32]],
        threads: usize,
        deep_min_total: u32,
    ) -> Option<()> {
        if deep_min_total <= 1 || self.order == 1 {
            return self.fit_parallel(docs, threads);
        }
        self.cont.fill(0);
        self.cont_total = 0;
        let total = docs.iter().try_fold(0i64, |sum, doc| {
            sum.checked_add(i64::try_from(doc.len()).ok()?)
        })?;
        let tokens = u64::try_from(total).ok()?;
        let deepest = self.order - 1;
        let shards = self.shards.len();
        let mask = self.shard_mask;
        let keying = self.keying;
        let order = self.order;
        let vocab = self.vocab;

        // Pass one: the total observations of every deepest-level context.
        let pass_one = std::time::Instant::now();
        let totals = self.count_deep_totals(docs, threads, tokens)?;
        eprintln!(
            "pruned fit: first walk {:.1}s",
            pass_one.elapsed().as_secs_f64()
        );

        // Keep the contexts that passed the threshold. Count them first so every filter table is
        // allocated once at its final size: growing a table while inserting rehashes it at 7/8
        // load, which measured minutes on one core at 200M tokens.
        let started = std::time::Instant::now();
        let mut per_shard = vec![0u64; shards];
        let mut observations: u64 = 0;
        for (shard, table) in totals.iter().enumerate() {
            table.for_each_live(|_key, count| {
                if count >= deep_min_total {
                    per_shard[shard] += 1;
                    observations += u64::from(count);
                }
            });
        }
        let kept: u64 = per_shard.iter().sum();
        let mut filters: Vec<PairTable> = per_shard
            .iter()
            .map(|&count| PairTable::with_slots(slots_for(count as f64 * 8.0 / 7.0 * 1.02)))
            .collect();
        for (shard, table) in totals.iter().enumerate() {
            table.for_each_live(|key, count| {
                if count >= deep_min_total {
                    filters[shard].insert(key, 1);
                }
            });
        }
        drop(totals);
        eprintln!(
            "pruned fit: {kept} contexts at cut {deep_min_total}, {observations} observations, mean {:.1}",
            observations as f64 / kept.max(1) as f64
        );
        eprintln!(
            "pruned fit: filters {:.1}s",
            started.elapsed().as_secs_f64()
        );
        let second = std::time::Instant::now();

        for shard in &mut self.shards {
            for depth in 1..self.order {
                let (pairs, contexts) = if depth == deepest {
                    // The pair count is only known after the second walk; the measured
                    // pairs-per-observation law sizes the table from the first walk's totals.
                    let mean = observations as f64 / kept.max(1) as f64;
                    let pairs = observations as f64 * deep_pair_ratio(mean) / shards as f64;
                    (pairs, kept as f64 / shards as f64)
                } else {
                    (
                        pair_entries(tokens, PAIR_BASE[depth]) * 1.02 / shards as f64,
                        pair_entries(tokens, PAIR_BASE[depth - 1]) / shards as f64,
                    )
                };
                shard[depth].counts = PairTable::with_slots(slots_for(pairs * 8.0 / 7.0));
                shard[depth].stats = FreqMap::with_capacity(slots_for(contexts));
            }
        }
        self.shards[0][0].counts = PairTable::with_slots(self.vocab as usize);

        let mut prune: Vec<Option<&[PairTable]>> = vec![None; order];
        prune[deepest] = Some(filters.as_slice());
        if threads <= 1 || shards == 1 {
            fold_docs(
                &mut self.shards,
                None,
                &prune,
                mask,
                keying,
                order,
                vocab,
                docs,
                &mut self.cont,
            )?;
        } else {
            fold_docs_parallel(
                &mut self.shards,
                &prune,
                mask,
                keying,
                order,
                vocab,
                docs,
                &mut self.cont,
            )?;
        }
        self.cont_total = self.cont.iter().map(|&count| u64::from(count)).sum();
        self.total = total;
        self.reset();
        eprintln!(
            "pruned fit: second walk done in {:.1}s",
            second.elapsed().as_secs_f64()
        );
        self.compact_after_fit();
        Some(())
    }

    /// Fold with a minimum count on any set of levels, and a sampled first pass on the deepest.
    ///
    /// `cuts` lists `(depth, min_total)`: a context at a cut depth is kept only when its total
    /// reaches the cut; a context at a depth not listed is exact. `deep_stride` samples every
    /// `deep_stride`-th token in the first pass of a cut deepest level, so the all-n-gram table
    /// never has to exist; the second walk folds exact counts for the contexts the sample kept.
    ///
    /// The first walks take two shards at a time, so the temporary table is `2 / shards` of the
    /// full level. The final fold applies every cut through the same per-depth filter check as
    /// [`TokenKn::fit_pruned_parallel`].
    ///
    /// Returns `None` outside the domain (`depth` in `1..order`, `min_total >= 2`, no duplicate
    /// depth, `deep_stride >= 1`) or on a token outside the alphabet.
    ///
    /// # Panics
    ///
    /// Panics if a fold worker panics: the worker owns its shard and shares no state, so a panic
    /// there is a violated invariant of the fold, not a reachable input.
    ///
    /// # Complexity
    ///
    /// `O(tokens · cuts · shards / 2)` posts for the first walks over `O(tokens)` reads and
    /// `O(tokens · order / shards)` inserts per worker for the final fold.
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        reason = "the first walks, the filter split and the sizing share the cut list and ten locals"
    )]
    pub fn fit_cut_parallel(
        &mut self,
        docs: &[&[u32]],
        threads: usize,
        cuts: &[(usize, u32)],
        deep_stride: usize,
    ) -> Option<()> {
        if self.order == 1 || deep_stride == 0 {
            return None;
        }
        for (index, &(depth, cut)) in cuts.iter().enumerate() {
            if depth == 0 || depth >= self.order || cut < 2 {
                return None;
            }
            if cuts[..index].iter().any(|&(other, _)| other == depth) {
                return None;
            }
        }
        if cuts.is_empty() {
            return self.fit_parallel(docs, threads);
        }
        self.cont.fill(0);
        self.cont_total = 0;
        let total = docs.iter().try_fold(0i64, |sum, doc| {
            sum.checked_add(i64::try_from(doc.len()).ok()?)
        })?;
        let tokens = u64::try_from(total).ok()?;
        let shards = self.shards.len();
        let deepest = self.order - 1;
        let mask = self.shard_mask;
        let keying = self.keying;
        let order = self.order;
        let vocab = self.vocab;

        // First walks: two shards at a time so the temporary level is `2 / shards` of the whole.
        // The filters keep one table per shard, the exact lookups the final fold needs.
        let mut level_filters: Vec<(usize, Vec<PairTable>, u64, u64)> =
            Vec::with_capacity(cuts.len());
        for &(depth, cut) in cuts {
            let stride = if depth == deepest { deep_stride } else { 1 };
            let sample_cut = if stride > 1 {
                cut.div_ceil(u32::try_from(stride).ok()?).max(1)
            } else {
                cut
            };
            let started = std::time::Instant::now();
            let per_shard =
                pair_entries(tokens, PAIR_BASE[depth - 1]) * 1.02 / (shards as f64 * stride as f64);
            let mut filters: Vec<PairTable> = Vec::with_capacity(shards);
            let mut contexts = 0u64;
            let mut observations = 0u64;
            for start in (0..shards).step_by(2) {
                let end = (start + 2).min(shards);
                let mut tables: Vec<PairTable> = (start..end)
                    .map(|_| PairTable::with_slots(slots_for(per_shard * 8.0 / 7.0)))
                    .collect();
                let results: Vec<Option<()>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = tables
                        .iter_mut()
                        .enumerate()
                        .map(|(offset, table)| {
                            let shard = start + offset;
                            scope.spawn(move || {
                                count_deep_contexts(
                                    std::slice::from_mut(table),
                                    Some(shard),
                                    mask,
                                    keying,
                                    order,
                                    vocab,
                                    depth,
                                    stride,
                                    docs,
                                )
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| handle.join().expect("cut count worker"))
                        .collect()
                });
                for result in results {
                    result?;
                }
                for table in &tables {
                    table.for_each_live(|_key, count| {
                        if count >= sample_cut {
                            contexts += 1;
                            observations += u64::from(count);
                        }
                    });
                }
                let mut batch: Vec<PairTable> = tables
                    .iter()
                    .map(|table| {
                        let mut kept = 0usize;
                        table.for_each_live(|_key, count| {
                            if count >= sample_cut {
                                kept += 1;
                            }
                        });
                        PairTable::with_slots(slots_for(kept as f64 * 8.0 / 7.0 * 1.02))
                    })
                    .collect();
                for (table, filter) in tables.iter().zip(batch.iter_mut()) {
                    table.for_each_live(|key, count| {
                        if count >= sample_cut {
                            filter.insert(key, 1);
                        }
                    });
                }
                filters.extend(batch);
            }
            observations = observations.saturating_mul(u64::try_from(stride).ok()?);
            let mean = observations as f64 / contexts.max(1) as f64;
            eprintln!(
                "cut fit: depth {depth}, cut {cut}, stride {stride}, sample cut {sample_cut}, \
                 {contexts} contexts, {observations} observations, mean {mean:.1}, {:.1}s",
                started.elapsed().as_secs_f64()
            );
            level_filters.push((depth, filters, contexts, observations));
        }

        // Final sizes: cut levels from the retained contexts, exact levels from the pair law.
        for shard in &mut self.shards {
            for depth in 1..self.order {
                let cut = level_filters.iter().find(|(d, ..)| *d == depth);
                let (pairs, contexts) = if let Some((_, _filters, kept, observations)) = cut {
                    let mean = *observations as f64 / (*kept).max(1) as f64;
                    (
                        *observations as f64 * deep_pair_ratio(mean) / shards as f64,
                        *kept as f64 / shards as f64,
                    )
                } else {
                    (
                        pair_entries(tokens, PAIR_BASE[depth]) * 1.02 / shards as f64,
                        pair_entries(tokens, PAIR_BASE[depth - 1]) / shards as f64,
                    )
                };
                shard[depth].counts = PairTable::with_slots(slots_for(pairs * 8.0 / 7.0));
                shard[depth].stats = FreqMap::with_capacity(slots_for(contexts));
            }
        }
        self.shards[0][0].counts = PairTable::with_slots(self.vocab as usize);

        let mut prune: Vec<Option<&[PairTable]>> = vec![None; self.order];
        for (depth, filters, ..) in &level_filters {
            prune[*depth] = Some(filters.as_slice());
        }
        let second = std::time::Instant::now();
        if threads <= 1 || shards == 1 {
            fold_docs(
                &mut self.shards,
                None,
                &prune,
                mask,
                keying,
                order,
                vocab,
                docs,
                &mut self.cont,
            )?;
        } else {
            fold_docs_parallel(
                &mut self.shards,
                &prune,
                mask,
                keying,
                order,
                vocab,
                docs,
                &mut self.cont,
            )?;
        }
        self.cont_total = self.cont.iter().map(|&count| u64::from(count)).sum();
        self.total = total;
        self.reset();
        eprintln!(
            "cut fit: second walk done in {:.1}s",
            second.elapsed().as_secs_f64()
        );
        self.compact_after_fit();
        Some(())
    }

    /// Count each deepest-level context's observations into one table per shard.
    fn count_deep_totals(
        &self,
        docs: &[&[u32]],
        threads: usize,
        tokens: u64,
    ) -> Option<Vec<PairTable>> {
        let deepest = self.order - 1;
        let shards = self.shards.len();
        let estimate = pair_entries(tokens, PAIR_BASE[deepest - 1]) * 1.02 / shards as f64;
        let mut totals: Vec<PairTable> = (0..shards)
            .map(|_| PairTable::with_slots(slots_for(estimate * 8.0 / 7.0)))
            .collect();
        if threads <= 1 || shards == 1 {
            count_deep_contexts(
                &mut totals,
                None,
                self.shard_mask,
                self.keying,
                self.order,
                self.vocab,
                deepest,
                1,
                docs,
            )?;
        } else {
            count_deep_contexts_parallel(
                &mut totals,
                self.shard_mask,
                self.keying,
                self.order,
                self.vocab,
                deepest,
                1,
                docs,
            )?;
        }
        Some(totals)
    }

    /// The deepest level's context-total distribution, without building the fold.
    ///
    /// Returns `(cut, contexts, observations)` for each cut: the deepest-level contexts seen at
    /// least `cut` times and the observations those contexts account for. `observations` is an
    /// upper bound on the merged pair count at that cut and the exact bound on the largest
    /// pruned fit's work. One walk and one table per shard, the same memory as pass one of
    /// [`TokenKn::fit_pruned_parallel`]; the sizing diagnostic for that fit.
    ///
    /// # Complexity
    ///
    /// `O(tokens)` posts per worker, `O(tokens)` wall over `threads` workers; `O(contexts)` space
    /// for the table and `O(contexts · cuts)` for the report scan.
    #[must_use]
    pub fn deepest_context_cuts(
        &self,
        docs: &[&[u32]],
        threads: usize,
        cuts: &[u32],
    ) -> Option<Vec<(u32, u64, u64)>> {
        if self.order == 1 || cuts.is_empty() {
            return None;
        }
        let total = docs.iter().try_fold(0i64, |sum, doc| {
            sum.checked_add(i64::try_from(doc.len()).ok()?)
        })?;
        let totals = self.count_deep_totals(docs, threads, u64::try_from(total).ok()?)?;
        let mut report = vec![(0u32, 0u64, 0u64); cuts.len()];
        for (slot, &cut) in cuts.iter().enumerate() {
            let mut contexts = 0u64;
            let mut observations = 0u64;
            for table in &totals {
                table.for_each_live(|_key, count| {
                    if count >= cut {
                        contexts += 1;
                        observations += u64::from(count);
                    }
                });
            }
            report[slot] = (cut, contexts, observations);
        }
        Some(report)
    }

    /// The interpolated probability of `token` after the fold's own context.
    ///
    /// `None` outside the vocabulary. The distribution over the alphabet sums to one.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    #[must_use]
    pub fn read(&self, token: u32) -> Option<f64> {
        self.read_at(&self.ctx, token)
    }

    /// The interpolated probability of `token` after any context.
    ///
    /// `None` outside the vocabulary. Equal to [`TokenKn::read`] when `ctx` is the fold's own.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    #[must_use]
    pub fn read_at(&self, ctx: &KnContext, token: u32) -> Option<f64> {
        self.read_view(&self.view(ctx), token)
    }

    /// The reverse read's normalisers over the vocabulary.
    ///
    /// `p1[y]` is the unigram read and `z[u] = sum_y p1[y] * p(u | [y])`, so
    /// `p_rev(y | u) = p1[y] * p(u | [y]) / z[u]` is a distribution over `y` for every `u`: the
    /// probability the unigram gives a candidate, times the probability the candidate's context
    /// gives the observed predecessor, normalised once per predecessor.
    ///
    /// This is the kinesin head R read: the same pair counts as the forward bigram, normalised by
    /// the successor's context total instead of the predecessor's. It needs no new count table.
    ///
    /// # Complexity
    ///
    /// `O(vocab^2 * order / threads)` time and `O(vocab)` space. The quadratic walk is the exact
    /// normaliser; it runs once at fit time.
    ///
    /// # Panics
    ///
    /// A worker panic propagates through the join; the loop itself does not panic.
    #[must_use]
    pub fn reverse_norms(&self, threads: usize) -> (Vec<f64>, Vec<f64>) {
        let vocab = self.vocab;
        let v = vocab as usize;
        let empty = KnContext::default();
        let p1: Vec<f64> = (0..vocab)
            .map(|token| self.read_at(&empty, token).unwrap_or(0.0))
            .collect();
        let workers = threads.max(1).min(v.max(1));
        let per = v.div_ceil(workers);
        let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|worker| {
                    let start = worker * per;
                    let end = ((worker + 1) * per).min(v);
                    let p1 = &p1;
                    scope.spawn(move || {
                        let mut z = Vec::with_capacity(end.saturating_sub(start));
                        let mut context = KnContext::default();
                        for u in start..end {
                            let u = u32::try_from(u).expect("vocab below 2^32");
                            let mut sum = 0.0f64;
                            for y in 0..vocab {
                                context.reset();
                                context.advance(y, self.order, vocab);
                                if let Some(p) = self.read_at(&context, u) {
                                    sum += p1[y as usize] * p;
                                }
                            }
                            z.push(sum);
                        }
                        z
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("reverse norm worker"))
                .collect()
        });
        let mut z = Vec::with_capacity(v);
        for part in parts {
            z.extend(part);
        }
        (p1, z)
    }

    /// `p_rev(token | previous)` with the normalisers from [`TokenKn::reverse_norms`].
    ///
    /// At a document start (`previous == u32::MAX`) the read is the unigram `p1[token]`. The
    /// distribution over the alphabet sums to one for every predecessor.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    #[must_use]
    pub fn reverse_prob(&self, p1: &[f64], z: &[f64], previous: u32, token: u32) -> f64 {
        let prior = p1.get(token as usize).copied().unwrap_or(0.0);
        if previous == u32::MAX {
            return prior;
        }
        let denom = z.get(previous as usize).copied().unwrap_or(0.0);
        if denom <= 0.0 {
            return prior;
        }
        let mut context = KnContext::default();
        context.advance(token, self.order, self.vocab);
        let conditional = self.read_at(&context, previous).unwrap_or(0.0);
        prior * conditional / denom
    }

    /// The context constants of `ctx`, for repeated [`TokenKn::read_view`] calls.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time and `O(order)` space.
    #[must_use]
    pub fn view(&self, ctx: &KnContext) -> KnView {
        self.view_to(ctx, MAX_ORDER - 1)
    }

    /// [`TokenKn::view`] with the read stopped at `cap` context symbols.
    ///
    /// `cap = 0` reads the base level only, `cap = order - 1` reads every level. The cap changes
    /// the view, not the tables: the same fit answers "what does level `depth` buy" without a
    /// refit.
    ///
    /// # Complexity
    ///
    /// `O(min(cap, order))` table lookups, the same as [`TokenKn::view`].
    #[must_use]
    pub fn view_to(&self, ctx: &KnContext, cap: usize) -> KnView {
        let depth_max = ctx.filled.min(self.order - 1).min(cap);
        let keys = ctx.keys(depth_max, self.keying);
        let mut view = KnView {
            keys,
            depth_max,
            ..KnView::default()
        };
        for (depth, &key) in keys.iter().enumerate().take(depth_max + 1).skip(1) {
            let level = &self.shards[shard_of(key, self.shard_mask)][depth];
            let stat = level.stats.get(&key).copied().unwrap_or_default();
            view.stat[depth] = stat;
            view.discount[depth] = if self.local_discount > 0.0 {
                local_discounts(stat, level.discount, self.local_discount)
            } else {
                level.discount
            };
        }
        view
    }

    /// The interpolated probability of `token` under a precomputed context view.
    ///
    /// `None` outside the vocabulary. Equal to [`TokenKn::read_at`] for the same context.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time, one count read per context level.
    #[must_use]
    pub fn read_view(&self, view: &KnView, token: u32) -> Option<f64> {
        self.reads_view(view, token)
            .map(|reads| reads[view.depth_max])
    }

    /// The exact conditional's integer read: `(count, total)` at the deepest observed context.
    ///
    /// The exact cut is the count row itself: at the deepest level whose context total reaches the
    /// fold's `min_total`, the row is `count / total`, with no discount and no interpolation. A
    /// successor the context never saw has count zero. A context the table does not hold backs off
    /// to the next shorter level, and a context with no observed level reads the continuation
    /// unigram, the same base [`TokenKn::reads_view`] uses.
    ///
    /// The `f64` division lives in [`TokenKn::read_exact_view`] so this body — the count selection
    /// and the table probe — is an integer fragment Aeneas translates. `total` is zero only for an
    /// unfitted fold, where the caller's probability is zero.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time, one count read at the deepest observed level.
    #[must_use]
    pub fn read_exact_count(&self, view: &KnView, token: u32) -> Option<(u64, u64)> {
        self.read_exact_count_at(view, token, usize::MAX)
    }

    /// [`TokenKn::read_exact_count`] starting no deeper than `depth_cap`.
    ///
    /// The exact row at a shallower depth has wider support: a 4-gram context at `Assistant:` may
    /// hold only a handful of openings, while its 2-gram row holds the vocabulary of every prompt
    /// continuation. The cap is a read dial, not a second table; the row is still exact.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time, one count read at the deepest observed level at or below the cap.
    #[must_use]
    pub fn read_exact_count_at(
        &self,
        view: &KnView,
        token: u32,
        depth_cap: usize,
    ) -> Option<(u64, u64)> {
        if token >= self.vocab {
            return None;
        }
        let mut depth = view.depth_max.min(depth_cap);
        while depth >= 1 {
            let stat = view.stat[depth];
            if stat.total >= self.min_total {
                let level = &self.shards[shard_of(view.keys[depth], self.shard_mask)][depth];
                let seen = table_get(
                    &level.counts,
                    entry_key(view.keys[depth], token, self.keying),
                );
                return Some((u64::from(seen), u64::from(stat.total)));
            }
            depth -= 1;
        }
        let (count, total) = if self.cont_total > 0 {
            (u64::from(self.cont[token as usize]), self.cont_total)
        } else {
            let unigram = &self.shards[0][0];
            // `total` counts tokens, so a negative fit total is no evidence rather than a wrapped
            // count. The conversion stays checked; the match makes the zero case explicit, and
            // that match is the shape Aeneas translates into the extracted body.
            #[allow(
                clippy::manual_unwrap_or,
                clippy::manual_unwrap_or_default,
                reason = "the explicit match is the extraction shape; `unwrap_or(0)` hides the \
                          zero branch the proof reads"
            )]
            let total = match u64::try_from(self.total) {
                Ok(total) => total,
                Err(_) => 0,
            };
            (
                u64::from(table_get(&unigram.counts, u64::from(token))),
                total,
            )
        };
        Some((count, total))
    }

    /// The exact conditional of `token` after the deepest observed context in `view`.
    ///
    /// This is a sampling read, not a likelihood. On held-out text a zero successor of a seen
    /// context makes the cross-entropy unbounded; use [`TokenKn::read_view`] for the smoothed read.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time, one count read at the deepest observed level.
    #[must_use]
    pub fn read_exact_view(&self, view: &KnView, token: u32) -> Option<f64> {
        self.read_exact_view_at(view, token, usize::MAX)
    }

    /// [`TokenKn::read_exact_view`] starting no deeper than `depth_cap`.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time.
    #[must_use]
    pub fn read_exact_view_at(&self, view: &KnView, token: u32, depth_cap: usize) -> Option<f64> {
        let (count, total) = self.read_exact_count_at(view, token, depth_cap)?;
        Some(if total == 0 {
            0.0
        } else {
            count as f64 / total as f64
        })
    }

    /// The interpolated probability at every depth `0..=order - 1` for one token.
    ///
    /// Entry `d` is the probability after the levels `1..=d` have run, so entry 0 is the unigram
    /// and entry `depth_max` is [`TokenKn::read_view`]. Entries past the deepest observed context
    /// repeat the deepest one. A convex combination of the entries is a distribution over the
    /// alphabet, because each entry is one, which is what makes a fitted depth mixture exact
    /// without a candidate set.
    ///
    /// # Complexity
    ///
    /// `O(order)` expected time, one count read per context level.
    #[must_use]
    pub fn reads_view(&self, view: &KnView, token: u32) -> Option<[f64; MAX_ORDER]> {
        if token >= self.vocab {
            return None;
        }
        // The base level is the continuation unigram: the number of distinct contexts a token
        // follows, which is the quantity KN's type counts estimate. A fold with no bigram type
        // (order 1, or an unfitted table) has no continuation evidence and keeps the raw count.
        let (count, total) = if self.cont_total > 0 {
            (u64::from(self.cont[token as usize]), self.cont_total)
        } else {
            let unigram = &self.shards[0][0];
            (
                u64::from(table_get(&unigram.counts, u64::from(token))),
                u64::try_from(self.total).unwrap_or(0),
            )
        };
        let mut probability =
            (count as f64 + self.alpha) / (total as f64 + self.alpha * f64::from(self.vocab));
        let mut reads = [probability; MAX_ORDER];
        let mut deepest = 0usize;
        for (depth, slot) in reads
            .iter_mut()
            .enumerate()
            .take(view.depth_max + 1)
            .skip(1)
        {
            let stat = view.stat[depth];
            if stat.total < self.min_total {
                break;
            }
            let total = f64::from(stat.total);
            let level = &self.shards[shard_of(view.keys[depth], self.shard_mask)][depth];
            let seen = table_get(
                &level.counts,
                entry_key(view.keys[depth], token, self.keying),
            );
            let discount = view.discount[depth];
            let kept = (f64::from(seen) - bucket_discount(discount, seen)).max(0.0) / total;
            let backoff = (discount[0] * f64::from(stat.n1)
                + discount[1] * f64::from(stat.n2)
                + discount[2] * f64::from(stat.n3))
                / total;
            probability = kept + backoff * probability;
            *slot = probability;
            deepest = depth;
        }
        // A level with no observed context stops the recursion; every deeper entry, including
        // `depth_max` when the stop came early, is the probability of the deepest level reached.
        for entry in reads.iter_mut().skip(deepest + 1) {
            *entry = probability;
        }
        Some(reads)
    }

    /// Replace every level's discount with the three Chen–Goodman count-of-counts estimates:
    /// `Y = n1/(n1 + 2·n2)`, `D1 = 1 − 2·Y·n2/n1`, `D2 = 2 − 3·Y·n3/n2`, `D3 = 3 − 4·Y·n4/n3`.
    ///
    /// `D1 < 1`, `D2 < 2`, `D3 < 3`; the read subtracts the bucket's discount from each seen count.
    ///
    /// # Complexity
    ///
    /// `O(total live entries)` time.
    pub fn derive_discounts(&mut self) {
        for depth in 1..self.order {
            let mut n = [0u64; 5];
            for shard in &self.shards {
                tally(&shard[depth].counts, &mut n);
            }
            let discounts = estimates(&n);
            for shard in &mut self.shards {
                shard[depth].discount = discounts;
            }
        }
    }

    /// Collapse each level's three discounts to its first: the single-`D` read a compact layout
    /// stores (`backoff = D·distinct/total`).
    ///
    /// With the Chen–Goodman estimates `D2, D3 > 1`, so collapsing them to `D1 < 1` is a different
    /// model, not a rounding. The earlier "identical at 1.109B" claim came from a run that never
    /// called this method; it has no measurement behind it.
    pub fn collapse_discounts(&mut self) {
        for shard in &mut self.shards {
            for level in &mut shard[1..] {
                level.discount[1] = level.discount[0];
                level.discount[2] = level.discount[0];
            }
        }
    }

    /// [`TokenKn::fit_pruned_parallel`] followed by a gain-ranked cut of the deepest level.
    ///
    /// The count threshold picks the candidate set and bounds the fit's memory; the survivors are
    /// ranked by their fit-time log-loss gain over the depth-`order-2` read,
    /// `Σ_c n(h,c)·ln(p(c|h)/p_back(c|h))`, and whole contexts are kept until `keep_pairs`
    /// deepest-level pairs remain. A frequent context whose successors the backoff already
    /// predicts scores near zero; a rare context with a successor the backoff cannot predict
    /// scores high. On the byte fold at order 5, a quarter of the deepest pairs costs 0.005 b/B by
    /// gain against 0.065 by a whole-context count cut; a count cut that ranks pairs instead of
    /// contexts costs 0.305 (`bench/notes/2026-12-04-count-pack.md`). On the 1.109B token table a
    /// 231.2M-pair budget scores 1.3518 b/B by count and 1.3502 by gain.
    ///
    /// The gain is measured against the candidate table's read, so `min_total` and
    /// `local_discount` must be set before the call; the discounts are re-derived on the pruned
    /// table before it returns. A context the scoring read ignores (below `min_total`) is not
    /// ranked and its pairs are not spent. `keep_pairs` at or above the fitted deepest pair count
    /// is a no-op. Returns `None` when `keep_pairs` is zero, `order` is 1, a token is outside the
    /// alphabet, or a count overflows.
    ///
    /// # Complexity
    ///
    /// The pruned fit's two walks, then one read per token for the gain and one deepest-level
    /// fold per token for the rebuild: `O(tokens · order)` expected time over the shard workers
    /// and `O(contexts · log contexts)` for the ranking, with `O(contexts)` space in the gains.
    pub fn fit_gain_parallel(
        &mut self,
        docs: &[&[u32]],
        threads: usize,
        deep_min_total: u32,
        keep_pairs: u64,
    ) -> Option<()> {
        self.fit_rank_parallel(docs, threads, deep_min_total, keep_pairs, DeepRank::Gain)
    }

    /// [`TokenKn::fit_gain_parallel`] with the ranking statistic named.
    ///
    /// [`DeepRank::Count`] is the control: the same candidate table, discounts and `cont`, with
    /// the contexts ordered by total observations instead of gain, so the two arms differ only in
    /// which contexts survive the budget.
    ///
    /// # Complexity
    ///
    /// As [`TokenKn::fit_gain_parallel`].
    pub fn fit_rank_parallel(
        &mut self,
        docs: &[&[u32]],
        threads: usize,
        deep_min_total: u32,
        keep_pairs: u64,
        rank: DeepRank,
    ) -> Option<()> {
        // A unigram has no depth-`order-2` backoff to rank against, and `deepest - 1` would
        // underflow in the gain walk.
        if keep_pairs == 0 || self.order < 2 {
            return None;
        }
        self.fit_pruned_parallel(docs, threads, deep_min_total)?;
        // The gain must see the candidate table's estimated discounts, not the fit's constant.
        self.derive_discounts();
        self.prune_deep_by_rank(docs, keep_pairs, rank)
    }

    /// Rank the fitted deepest contexts and refold the survivors.
    fn prune_deep_by_rank(
        &mut self,
        docs: &[&[u32]],
        keep_pairs: u64,
        rank: DeepRank,
    ) -> Option<()> {
        let deepest = self.order - 1;
        let pairs: Vec<u64> = self
            .shards
            .iter()
            .map(|shard| shard[deepest].counts.len() as u64)
            .collect();
        let fitted: u64 = pairs.iter().sum();
        if fitted == 0 || keep_pairs >= fitted {
            return Some(());
        }

        let started = std::time::Instant::now();
        let mut gains: Vec<GainTable> = self
            .shards
            .iter()
            .map(|shard| {
                let contexts = shard[deepest].stats.len() as f64;
                GainTable::with_slots(slots_for(contexts * 8.0 / 7.0 * 1.02))
            })
            .collect();
        gain_deep_parallel(self, docs, &mut gains, rank)?;
        eprintln!(
            "deep prune: {} pairs in {} contexts by {rank:?}, walk {:.1}s",
            fitted,
            gains.iter().map(GainTable::len).sum::<usize>(),
            started.elapsed().as_secs_f64()
        );

        let mut keep: Vec<(PairTable, u64)> = Vec::with_capacity(self.shards.len());
        let mut kept = 0u64;
        for (index, gain) in gains.into_iter().enumerate() {
            let share = (keep_pairs * pairs[index]) / fitted;
            let budget = share.min(keep_pairs.saturating_sub(kept));
            let level = &self.shards[index][deepest];
            // `f64` holds a `u32` total exactly; `f32` would tie totals above 2^24.
            let mut ranked: Vec<(f64, u64)> = Vec::with_capacity(gain.len());
            match rank {
                DeepRank::Gain => gain.for_each_live(|context, value| {
                    ranked.push((f64::from(value), context));
                }),
                DeepRank::Count => gain.for_each_live(|context, _| {
                    let total = level
                        .stats
                        .get(&context)
                        .map_or(0.0, |stat| f64::from(stat.total));
                    ranked.push((total, context));
                }),
            }
            ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            let mut filter =
                PairTable::with_slots(slots_for(ranked.len() as f64 * 8.0 / 7.0 * 1.02));
            let mut used = 0u64;
            for (_, context) in ranked {
                let stat = level.stats.get(&context).copied().unwrap_or_default();
                let row = u64::from(stat.n1) + u64::from(stat.n2) + u64::from(stat.n3);
                if used + row <= budget {
                    filter.insert(context, 1);
                    used += row;
                }
            }
            kept += used;
            keep.push((filter, used));
        }

        let contexts: usize = keep.iter().map(|(filter, _)| filter.len()).sum();
        let refold = std::time::Instant::now();
        self.refold_deep_kept(docs, &keep)?;
        // The cut changes the count-of-counts the discounts are estimated from, so the returned
        // table must not keep the candidate table's estimates.
        self.derive_discounts();
        eprintln!(
            "deep prune: kept {kept} of {fitted} pairs in {contexts} contexts by {rank:?}, \
             refold {:.1}s",
            refold.elapsed().as_secs_f64()
        );
        Some(())
    }

    /// Rebuild the deepest level from `docs`, keeping only the contexts in `keep`.
    fn refold_deep_kept(&mut self, docs: &[&[u32]], keep: &[(PairTable, u64)]) -> Option<()> {
        let deepest = self.order - 1;
        for (shard, (filter, used)) in self.shards.iter_mut().zip(keep) {
            shard[deepest].counts =
                PairTable::with_slots(slots_for(*used as f64 * 8.0 / 7.0 * 1.02));
            shard[deepest].stats = FreqMap::with_capacity(filter.len());
        }
        refold_deep_parallel(
            &mut self.shards,
            keep,
            self.shard_mask,
            self.keying,
            self.order,
            self.vocab,
            docs,
        )
    }
}

/// Which statistic orders the deepest contexts when a fit cuts to a pair budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepRank {
    /// Fit-time log-loss gain over the depth-`order-2` read.
    Gain,
    /// Total observations. The control for [`DeepRank::Gain`]: the same candidate table and
    /// backoff, ordered by frequency instead of by what the backoff cannot predict.
    Count,
}

/// An open-addressed `u64 → f32` accumulator for the deepest level's gain, 12 bytes per slot:
/// the key, the gain, and `NaN` marking an empty slot.
///
/// The gain walk visits each token once and adds a finite logarithm, so an empty slot is the only
/// non-finite value. `f32` keeps about seven significant digits; a tie at the cut boundary is
/// broken arbitrarily and changes only which equal-gain contexts survive.
#[derive(Clone, Debug)]
struct GainTable {
    keys: Vec<u64>,
    values: Vec<f32>,
    len: usize,
}

impl GainTable {
    fn with_slots(slots: usize) -> Self {
        let slots = slots.max(16);
        Self {
            keys: vec![0; slots],
            values: vec![f32::NAN; slots],
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    /// The home slot of `key`, the same Lemire reduction [`PairTable`] uses.
    #[inline]
    fn index(&self, key: u64) -> usize {
        let slots = self.keys.len() as u128;
        ((u128::from(finalize(key)) * slots) >> 64) as usize
    }

    /// Add `delta` to `key`'s gain, inserting it at `delta` when absent.
    fn add(&mut self, key: u64, delta: f32) {
        if (self.len + 1) * 8 > self.keys.len() * 7 {
            self.grow();
        }
        let slots = self.keys.len();
        let mut index = self.index(key);
        for _ in 0..slots {
            if self.values[index].is_nan() {
                self.keys[index] = key;
                self.values[index] = delta;
                self.len += 1;
                return;
            }
            if self.keys[index] == key {
                self.values[index] += delta;
                return;
            }
            index += 1;
            if index == slots {
                index = 0;
            }
        }
        panic!("gain table probe exhausted at 7/8 load");
    }

    fn grow(&mut self) {
        let keys = std::mem::take(&mut self.keys);
        let values = std::mem::take(&mut self.values);
        let slots = keys.len() * 2 + 1;
        self.keys = vec![0; slots];
        self.values = vec![f32::NAN; slots];
        self.len = 0;
        for (index, &key) in keys.iter().enumerate() {
            let value = values[index];
            if !value.is_nan() {
                self.add(key, value);
            }
        }
    }

    fn for_each_live(&self, mut visit: impl FnMut(u64, f32)) {
        for (index, &value) in self.values.iter().enumerate() {
            if !value.is_nan() {
                visit(self.keys[index], value);
            }
        }
    }
}

/// One worker per shard: each walks every document and updates only its shard's gain table.
fn gain_deep_parallel(
    kn: &TokenKn,
    docs: &[&[u32]],
    gains: &mut [GainTable],
    rank: DeepRank,
) -> Option<()> {
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for (index, gain) in gains.iter_mut().enumerate() {
            let failed = &failed;
            scope.spawn(move || {
                if gain_deep_shard(kn, index, docs, std::slice::from_mut(gain), rank).is_none() {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        None
    } else {
        Some(())
    }
}

/// Add every token's statistic at the deepest level to `gains[0]`.
///
/// `only` is the shard this worker owns; the one-element `gains` slice is the worker's table.
/// `DeepRank::Count` only needs the context key, so it skips the backoff read.
fn gain_deep_shard(
    kn: &TokenKn,
    only: usize,
    docs: &[&[u32]],
    gains: &mut [GainTable],
    rank: DeepRank,
) -> Option<()> {
    let deepest = kn.order - 1;
    let mut ctx = KnContext::default();
    for &doc in docs {
        ctx.reset();
        for &token in doc {
            if token >= kn.vocab {
                return None;
            }
            if ctx.filled == deepest {
                let context = ctx.keys(deepest, kn.keying)[deepest];
                if shard_of(context, kn.shard_mask) == only {
                    let level = &kn.shards[only][deepest];
                    if let Some(stat) = level.stats.get(&context).copied() {
                        if stat.total >= kn.min_total {
                            if rank == DeepRank::Count {
                                gains[0].add(context, 1.0);
                            } else {
                                let count =
                                    table_get(&level.counts, entry_key(context, token, kn.keying));
                                let total = f64::from(stat.total);
                                let discount = if kn.local_discount > 0.0 {
                                    local_discounts(stat, level.discount, kn.local_discount)
                                } else {
                                    level.discount
                                };
                                let kept = (f64::from(count) - bucket_discount(discount, count))
                                    .max(0.0)
                                    / total;
                                let backoff = (discount[0] * f64::from(stat.n1)
                                    + discount[1] * f64::from(stat.n2)
                                    + discount[2] * f64::from(stat.n3))
                                    / total;
                                let view = kn.view_to(&ctx, deepest - 1);
                                let back = kn.reads_view(&view, token)?[deepest - 1];
                                let probability = kept + backoff * back;
                                if back > 0.0 && probability > 0.0 {
                                    gains[0].add(context, (probability / back).ln() as f32);
                                }
                            }
                        }
                    }
                }
            }
            ctx.advance(token, kn.order, kn.vocab);
        }
    }
    Some(())
}

/// One worker per shard: each folds only its kept deepest contexts into its own table.
#[allow(
    clippy::too_many_arguments,
    reason = "one call per shard: the shard geometry, the keep set and the fold's options"
)]
fn refold_deep_parallel(
    shards: &mut [Vec<Level>],
    keep: &[(PairTable, u64)],
    mask: usize,
    keying: Keying,
    order: usize,
    vocab: u32,
    docs: &[&[u32]],
) -> Option<()> {
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for (index, (shard, (filter, _))) in shards.iter_mut().zip(keep).enumerate() {
            let failed = &failed;
            scope.spawn(move || {
                if refold_deep_shard(
                    std::slice::from_mut(shard),
                    index,
                    filter,
                    mask,
                    keying,
                    order,
                    vocab,
                    docs,
                )
                .is_none()
                {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        None
    } else {
        Some(())
    }
}

/// Fold the deepest level of one shard from `docs`, keeping only contexts in `filter`.
#[allow(
    clippy::too_many_arguments,
    reason = "one call per shard: the shard geometry, the keep set and the fold's options"
)]
fn refold_deep_shard(
    shards: &mut [Vec<Level>],
    only: usize,
    filter: &PairTable,
    mask: usize,
    keying: Keying,
    order: usize,
    vocab: u32,
    docs: &[&[u32]],
) -> Option<()> {
    let deepest = order - 1;
    let mut ctx = KnContext::default();
    for &doc in docs {
        ctx.reset();
        for &token in doc {
            if token >= vocab {
                return None;
            }
            if ctx.filled == deepest {
                let context = ctx.keys(deepest, keying)[deepest];
                if shard_of(context, mask) == only && filter.get(context) != 0 {
                    let level = &mut shards[0][deepest];
                    let key = entry_key(context, token, keying);
                    let held = table_get(&level.counts, key);
                    let next = held.checked_add(1)?;
                    level.counts.insert(key, next);
                    let stat = level.stats.get(&context).copied().unwrap_or_default();
                    level.stats.insert(&context, stat.increment(held)?);
                }
            }
            ctx.advance(token, order, vocab);
        }
    }
    Some(())
}

/// Fold one token into `shards`, skipping every entry whose shard is not `only`.
///
/// Walk `docs` and fold every token, optionally restricted to one shard and one pruned depth.
#[allow(
    clippy::too_many_arguments,
    reason = "the walk is one call per document: shard geometry, keying and the fold's options"
)]
fn fold_docs(
    shards: &mut [Vec<Level>],
    only: Option<usize>,
    prune: &[Option<&[PairTable]>],
    mask: usize,
    keying: Keying,
    order: usize,
    vocab: u32,
    docs: &[&[u32]],
    cont: &mut [u32],
) -> Option<()> {
    let mut ctx = KnContext::default();
    for &doc in docs {
        ctx.reset();
        for &token in doc {
            if token >= vocab {
                return None;
            }
            fold_token(
                shards, only, prune, mask, keying, order, vocab, &mut ctx, token, cont,
            )?;
        }
    }
    Some(())
}

/// Run [`count_deep_contexts`] one worker per shard; `None` if any walk refused a token.
#[allow(
    clippy::too_many_arguments,
    reason = "the pass is one call per document: shard geometry, keying and the deepest depth"
)]
fn count_deep_contexts_parallel(
    totals: &mut [PairTable],
    mask: usize,
    keying: Keying,
    order: usize,
    vocab: u32,
    depth: usize,
    stride: usize,
    docs: &[&[u32]],
) -> Option<()> {
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for (index, table) in totals.iter_mut().enumerate() {
            let failed = &failed;
            scope.spawn(move || {
                if count_deep_contexts(
                    std::slice::from_mut(table),
                    Some(index),
                    mask,
                    keying,
                    order,
                    vocab,
                    depth,
                    stride,
                    docs,
                )
                .is_none()
                {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        None
    } else {
        Some(())
    }
}

/// Run [`fold_docs`] one worker per shard; `None` if any walk refused a token.
#[allow(
    clippy::too_many_arguments,
    reason = "one call per document: shard geometry, keying and the pruned-depth options"
)]
fn fold_docs_parallel(
    shards: &mut [Vec<Level>],
    prune: &[Option<&[PairTable]>],
    mask: usize,
    keying: Keying,
    order: usize,
    vocab: u32,
    docs: &[&[u32]],
    cont: &mut [u32],
) -> Option<()> {
    let failed = std::sync::atomic::AtomicBool::new(false);
    let mut local_cont: Vec<Vec<u32>> = (0..shards.len())
        .map(|_| vec![0u32; vocab as usize])
        .collect();
    std::thread::scope(|scope| {
        for (index, (shard, local)) in shards.iter_mut().zip(local_cont.iter_mut()).enumerate() {
            let failed = &failed;
            scope.spawn(move || {
                if fold_docs(
                    std::slice::from_mut(shard),
                    Some(index),
                    prune,
                    mask,
                    keying,
                    order,
                    vocab,
                    docs,
                    local.as_mut_slice(),
                )
                .is_none()
                {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    cont.fill(0);
    for local in &local_cont {
        for (slot, &count) in cont.iter_mut().zip(local) {
            *slot += count;
        }
    }
    Some(())
}

/// Count the observations of every `deepest`-length context in `docs` into `totals`.
#[allow(
    clippy::too_many_arguments,
    reason = "the pass is one call per document: shard geometry, keying and the deepest depth"
)]
fn count_deep_contexts(
    totals: &mut [PairTable],
    only: Option<usize>,
    mask: usize,
    keying: Keying,
    order: usize,
    vocab: u32,
    depth: usize,
    stride: usize,
    docs: &[&[u32]],
) -> Option<()> {
    let mut ctx = KnContext::default();
    for &doc in docs {
        ctx.reset();
        for (position, &token) in doc.iter().enumerate() {
            if token >= vocab {
                return None;
            }
            if position.is_multiple_of(stride) && ctx.filled >= depth {
                let context = ctx.keys(depth, keying)[depth];
                let shard = shard_of(context, mask);
                if only.is_none_or(|index| index == shard) {
                    let local = if only.is_some() { 0 } else { shard };
                    totals[local].insert_or_increment(context);
                }
            }
            ctx.advance(token, order, vocab);
        }
    }
    Some(())
}

/// `None` when a pair would reach `u32::MAX`; nothing is written in that case, because every level's
/// new value is computed before the first write.
#[allow(
    clippy::too_many_arguments,
    reason = "one call per token: the shard geometry, the keying and the context are separate \
              pieces of the fold's state, and naming them here keeps the write path one function"
)]
fn fold_token(
    shards: &mut [Vec<Level>],
    only: Option<usize>,
    prune: &[Option<&[PairTable]>],
    mask: usize,
    keying: Keying,
    order: usize,
    vocab: u32,
    ctx: &mut KnContext,
    token: u32,
    cont: &mut [u32],
) -> Option<bool> {
    let depth_max = ctx.filled.min(order - 1);
    let contexts = ctx.keys(depth_max, keying);
    // The plan is a fixed array: a heap allocation per token would dominate the fold.
    let mut plan = [Pending::default(); MAX_ORDER];
    for (depth, slot) in plan.iter_mut().enumerate().take(depth_max + 1) {
        let context = contexts[depth];
        let shard = if depth == 0 {
            0
        } else {
            shard_of(context, mask)
        };
        if only.is_some_and(|index| index != shard) {
            *slot = Pending::default();
            continue;
        }
        // A worker owns one shard and passes it as a one-element slice, so the local index is 0;
        // the sequential fold passes every shard and indexes by the shard id.
        let local = if only.is_some() { 0 } else { shard };
        if let Some(Some(filters)) = prune.get(depth) {
            if filters[shard].get(context) == 0 {
                *slot = Pending::default();
                continue;
            }
        }
        let key = if depth == 0 {
            u64::from(token)
        } else {
            entry_key(context, token, keying)
        };
        let level = &shards[local][depth];
        let held = table_get(&level.counts, key);
        let mut pending = Pending {
            live: true,
            depth,
            shard: local,
            key,
            context,
            count_next: held.checked_add(1)?,
            stats_next: ContextStat::default(),
        };
        if depth > 0 {
            let stat = level.stats.get(&context).copied().unwrap_or_default();
            pending.stats_next = stat.increment(held)?;
        }
        *slot = pending;
    }
    let mut new_bigram = false;
    for pending in plan.iter().take(depth_max + 1).filter(|plan| plan.live) {
        let level = &mut shards[pending.shard][pending.depth];
        level.counts.insert(pending.key, pending.count_next);
        if pending.depth > 0 {
            level.stats.insert(&pending.context, pending.stats_next);
        }
        // A bigram type the fold did not hold before is one more distinct context for `token`.
        // `count_next == 1` is exactly the absent-before case, since the count is read and
        // written once per token.
        if pending.depth == 1 && pending.count_next == 1 {
            if let Some(slot) = cont.get_mut(token as usize) {
                *slot += 1;
                new_bigram = true;
            }
        }
    }
    ctx.advance(token, order, vocab);
    Some(new_bigram)
}

/// A table read, zero when absent.
#[inline]
fn table_get(map: &PairTable, key: u64) -> u32 {
    map.get(key)
}

/// Add one table's count-of-counts histogram for counts `1..=4` to `n`.
fn tally(map: &PairTable, n: &mut [u64; 5]) {
    map.histogram(n);
}

/// Distinct pairs per token at 1.109B tokens, by context length: bigrams 28.95M/1.109B,
/// trigrams 226.5M/1.109B, and 0.38 for the 4-gram estimate. Index 0 is the distinct unigram.
const PAIR_BASE: [f64; 8] = [0.000_05, 0.026_1, 0.204_3, 0.38, 0.5, 0.6, 0.7, 0.8];

/// Slots to allocate for an estimated entry count, rounded up. The estimate is positive and
/// further from zero than the allocation sizes that matter; the cast is sizing, not a count.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the estimate is a positive count, so the sign cannot be lost and the truncation is sub-slot"
)]
fn slots_for(entries: f64) -> usize {
    entries.ceil() as usize
}

/// Distinct deepest-level pairs per observation, as a function of the retained contexts' mean
/// total.
///
/// Measured on `ClimbMix`: 200M cut 2 mean 8.7 → 0.52, cut 3 mean 14.2 → 0.48, cut 4 mean 19.3 →
/// 0.46, cut 6 mean 28.8 → 0.435, cut 8 mean 37.7 → 0.417; 200M cut 12 mean 54.3 → 0.393
/// (39.1M pairs / 99.3M observations); 1.109B cut 12 mean 76.0 → 0.318 (231.2M / 727.0M). The
/// ratio falls with the mean, so the old 0.44 floor over-allocated by 12% at 200M and 38% at
/// 1.109B. Above mean 54 the line declines 0.001 per unit to 0.30; the 12 GB ladder
/// (mean 194–651) tests that floor. A shard that under-estimates still grows its own table, so the
/// cost of a low estimate is a rehash, not a wrong count.
fn deep_pair_ratio(mean: f64) -> f64 {
    if mean <= 54.0 {
        return 0.44;
    }
    (0.44 - 0.001 * (mean - 54.0)).max(0.30)
}

/// The distinct-pair law measured on `ClimbMix`: `entries(t) = c · t^0.746`.
///
/// The exponent fits the measured trigram counts at 200M (63.89M) and 1.109B (226.5M) tokens.
/// It predicts 63.3M at 200M, 1% under, which the 2% headroom in the caller covers.
fn pair_entries(total: u64, base_per_token: f64) -> f64 {
    let tokens = total as f64;
    base_per_token * tokens * (tokens / 1.109e9).powf(-0.254)
}

/// The three discounts from a count-of-counts histogram, Chen & Goodman (1999):
/// `Y = n1/(n1 + 2·n2)`, `D1 = 1 − 2·Y·n2/n1`, `D2 = 2 − 3·Y·n3/n2`, `D3 = 3 − 4·Y·n4/n3`.
///
/// The ceilings are just below the bucket's integer bound: an exact `1`, `2` or `3` would discard
/// the whole seen count.
fn estimates(n: &[u64; 5]) -> [f64; 3] {
    if n[1] == 0 {
        return [DEFAULT_DISCOUNT; 3];
    }
    let y = n[1] as f64 / (n[1] + 2 * n[2]) as f64;
    [
        (1.0 - 2.0 * y * n[2] as f64 / n[1] as f64).clamp(0.1, 0.999),
        if n[2] == 0 {
            DEFAULT_DISCOUNT
        } else {
            (2.0 - 3.0 * y * n[3] as f64 / n[2] as f64).clamp(0.1, 1.999)
        },
        if n[3] == 0 {
            DEFAULT_DISCOUNT
        } else {
            (3.0 - 4.0 * y * n[4] as f64 / n[3] as f64).clamp(0.1, 2.999)
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fold(order: usize, tokens: &[u32]) -> TokenKn {
        let mut model = TokenKn::new(order, 8).expect("in range");
        for &token in tokens {
            model.push(token).expect("in range");
        }
        model
    }

    /// Slots and live entries per level, summed over the shards.
    fn level_load(kn: &TokenKn) -> Vec<(usize, usize)> {
        (0..kn.order)
            .map(|depth| {
                kn.shards.iter().fold((0, 0), |(slots, live), shard| {
                    let table = &shard[depth].counts;
                    (slots + table.keys.len(), live + table.len())
                })
            })
            .collect()
    }

    /// Every vocabulary read after `ctx`, as bit patterns so equality is exact.
    fn bit_reads(kn: &TokenKn, ctx: &KnContext) -> Vec<Option<u64>> {
        (0..kn.vocab())
            .map(|token| kn.read_at(ctx, token).map(f64::to_bits))
            .collect()
    }

    #[test]
    fn a_count_table_keeps_every_key_across_growth() {
        let mut table = PairTable::with_slots(16);
        for key in 0..5000u64 {
            table.insert(
                key.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                u32::try_from(key).unwrap() + 1,
            );
        }
        assert_eq!(table.len(), 5000);
        for key in 0..5000u64 {
            let stored = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            assert_eq!(table.get(stored), u32::try_from(key).unwrap() + 1, "{key}");
        }
        assert_eq!(table.get(0xDEAD_BEEF), 0);
    }

    #[test]
    fn a_count_table_keeps_keys_that_share_the_low_word() {
        // The 4.5-byte design addressed by `key as u32`; a Packed key keeps its context in the high
        // bits, so every context ending in the same token merged and the read stopped being a
        // probability (200M: 63.9M trigrams collapsed to 23.9M, `kn base inf`).
        let mut table = PairTable::with_slots(16);
        let a = 0x0000_0001_0000_0002u64;
        let b = 0x0000_0003_0000_0002u64;
        assert_eq!(a as u32, b as u32);
        table.insert(a, 3);
        table.insert(b, 7);
        assert_eq!(table.get(a), 3);
        assert_eq!(table.get(b), 7);
        assert_eq!(table.len(), 2);
        table.grow();
        assert_eq!(table.get(a), 3);
        assert_eq!(table.get(b), 7);
    }

    #[test]
    fn a_count_past_the_byte_saturation_stays_exact() {
        let mut table = PairTable::with_slots(16);
        for _ in 0..1000 {
            table.insert_or_increment(9);
        }
        assert_eq!(table.get(9), 1000);
        assert_eq!(table.head_len(), 1);
        assert_eq!(table.len(), 1);
    }

    #[test]
    fn the_histogram_buckets_counts_exactly_to_four() {
        let mut table = PairTable::with_slots(16);
        for _ in 0..5 {
            table.insert_or_increment(1);
        }
        for _ in 0..4 {
            table.insert_or_increment(2);
        }
        let mut n = [0u64; 5];
        table.histogram(&mut n);
        assert_eq!(
            n,
            [0, 0, 0, 0, 1],
            "five contributes to no bucket, four to n4"
        );
    }

    #[test]
    fn a_count_table_keeps_the_load_below_seven_eighths() {
        let mut table = PairTable::with_slots(16);
        for key in 0..1000u64 {
            table.insert(key, 1);
            assert!(table.len() * 8 <= table.keys.len() * 7);
        }
        assert_eq!(table.len(), 1000);
    }

    #[test]
    fn a_pruned_fit_matches_the_exact_fit_when_every_context_survives() {
        // A 5-cycle makes every context's total far above the threshold, so a pruned fit keeps
        // the whole table and a global read cut changes nothing: the two models must agree
        // exactly, table length and every read.
        let doc: Vec<u32> = (0..240u32).map(|i| i % 5).collect();
        let docs: Vec<&[u32]> = vec![doc.as_slice()];
        let mut exact = TokenKn::new(4, 8).expect("in range");
        exact.fit_parallel(&docs, 1).expect("token in range");
        exact.derive_discounts();
        exact.set_min_total(3);
        let mut pruned = TokenKn::new(4, 8).expect("in range");
        pruned
            .fit_pruned_parallel(&docs, 1, 3)
            .expect("token in range");
        pruned.derive_discounts();
        assert_eq!(exact.table_len(), pruned.table_len());
        let mut ctx = KnContext::default();
        for &token in &[0u32, 1, 2, 3] {
            ctx.advance(token, 4, 8);
        }
        for token in 0..8 {
            assert_eq!(
                exact.read_at(&ctx, token),
                pruned.read_at(&ctx, token),
                "{token}"
            );
        }
    }

    #[test]
    fn compacting_the_tables_preserves_every_read() {
        // A pseudo-random walk over 16 symbols pre-sizes each level from the token-count law, while
        // the pruned deepest level keeps only contexts seen three times, so the fitted tables
        // start with slack. The fit compacts them; a second rehash must free nothing and change no
        // read.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let doc: Vec<u32> = (0..40_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u32::try_from(state % 16).expect("below 16")
            })
            .collect();
        let docs: Vec<&[u32]> = vec![doc.as_slice()];
        let mut kn =
            TokenKn::with_shards(4, 16, DEFAULT_ALPHA, DEFAULT_DISCOUNT, 4).expect("in range");
        kn.fit_pruned_parallel(&docs, 4, 3).expect("token in range");
        kn.derive_discounts();
        kn.set_min_total(3);

        // (a) The auto-compaction leaves every level above the unigram tight: the rehash targets
        // 8/7 · 1.02 live entries, and a table it did not rehash was already under that target.
        for (depth, (slots, live)) in level_load(&kn).into_iter().enumerate().skip(1) {
            assert!(live > 0, "level {depth} lost every entry");
            assert!(
                slots * 2 <= live * 3,
                "level {depth}: {live} live entries in {slots} slots"
            );
        }

        let mut contexts = Vec::new();
        for start in [0usize, 1, 997, 12_345, doc.len() - 4] {
            let mut ctx = KnContext::default();
            for &token in &doc[start..start + 4] {
                ctx.advance(token, kn.order(), kn.vocab());
            }
            contexts.push(ctx);
        }
        let before: Vec<Vec<Option<u64>>> =
            contexts.iter().map(|ctx| bit_reads(&kn, ctx)).collect();
        let before_len = kn.table_len();
        let before_bytes: usize = kn.table_bytes().iter().sum();

        // (b) The fit already compacted: a second call frees nothing and no read moves.
        let freed = kn.compact();
        assert_eq!(freed, 0, "the fit left slack for a second rehash");
        assert_eq!(kn.table_len(), before_len);
        assert_eq!(kn.table_bytes().iter().sum::<usize>(), before_bytes);
        let after: Vec<Vec<Option<u64>>> = contexts.iter().map(|ctx| bit_reads(&kn, ctx)).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn a_count_table_compact_keeps_every_count() {
        // A table sized for a law and filled to a fraction of it: the rehash must move every key,
        // keep the saturated head exact and leave the table tight.
        let mut table = PairTable::with_slots(1024);
        let mut expected = Vec::new();
        for key in 0..200u64 {
            let count = u32::try_from(key).expect("below 200") + 1;
            let key = 0x1000_0000 + key;
            table.insert(key, count);
            expected.push((key, count));
        }
        table.insert(0xDEAD_BEEF, 1000);
        expected.push((0xDEAD_BEEF, 1000));
        assert_eq!(table.head_len(), 1);
        let before = table.bytes();
        table.compact();
        assert!(
            table.bytes() < before,
            "the rehash did not shrink the table"
        );
        assert_eq!(table.len(), expected.len());
        for &(key, count) in &expected {
            assert_eq!(table.get(key), count, "{key:#x}");
        }
        assert_eq!(table.get(0x5EED), 0);
        assert_eq!(table.head_len(), 1);
        assert!(
            table.keys.len() * 2 <= table.len() * 3,
            "{} live entries in {} slots",
            table.len(),
            table.keys.len()
        );
    }

    #[test]
    fn a_pruned_fit_drops_the_singleton_deepest_context() {
        let doc = vec![
            1u32, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 9, 5, 6, 7, 8, 5, 6, 7, 10,
        ];
        let docs: Vec<&[u32]> = vec![doc.as_slice()];
        let mut exact = TokenKn::new(4, 16).expect("in range");
        exact.fit_parallel(&docs, 1).expect("token in range");
        let mut pruned = TokenKn::new(4, 16).expect("in range");
        pruned
            .fit_pruned_parallel(&docs, 1, 2)
            .expect("token in range");
        let exact_deep = exact.level_stats(3).expect("level exists");
        let pruned_deep = pruned.level_stats(3).expect("level exists");
        assert_eq!(exact_deep.contexts, 11);
        assert_eq!(pruned_deep.contexts, 4);
        assert_eq!(pruned_deep.pairs, 6);
        // Levels above the deepest are untouched: every 2-gram context stays.
        let exact_mid = exact.level_stats(2).expect("level exists");
        let pruned_mid = pruned.level_stats(2).expect("level exists");
        assert_eq!(exact_mid.contexts, pruned_mid.contexts);
        assert_eq!(exact_mid.pairs, pruned_mid.pairs);
    }

    #[test]
    fn a_gain_pruned_fit_keeps_the_context_the_backoff_cannot_predict() {
        // One hundred distinct fillers precede 2 twice each, so the continuation unigram already
        // predicts 2 at 0.87; 1 -> 2 (200 observations) adds almost nothing over that backoff.
        // 3 -> 4 has half the observations but the unigram gives 4 at 0.0095, so its gain is an
        // order larger. At a one-pair budget the gain keeps 3 -> 4; the count control keeps 1 -> 2.
        // Each pair is its own document, so the successor never becomes a context in turn.
        let mut docs: Vec<Vec<u32>> = Vec::new();
        for filler in 0..100u32 {
            docs.push(vec![10 + filler, 2]);
            docs.push(vec![10 + filler, 2]);
        }
        for _ in 0..200 {
            docs.push(vec![1, 2]);
        }
        for _ in 0..100 {
            docs.push(vec![3, 4]);
        }
        let slices: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
        let mut kn =
            TokenKn::with_parameters(2, 128, DEFAULT_ALPHA, DEFAULT_DISCOUNT).expect("in range");
        kn.fit_gain_parallel(&slices, 1, 2, 1).expect("gain fit");

        let deep = kn.level_stats(1).expect("level exists");
        assert_eq!((deep.contexts, deep.pairs), (1, 1));
        let mut kept = Vec::new();
        kn.for_each_count(1, |context, successor, count, total| {
            kept.push((context[0], successor, count, total));
        })
        .expect("packed order 2");
        assert_eq!(kept, vec![(3, 4, 100, 100)]);

        let mut by_count =
            TokenKn::with_parameters(2, 128, DEFAULT_ALPHA, DEFAULT_DISCOUNT).expect("in range");
        by_count
            .fit_rank_parallel(&slices, 1, 2, 1, DeepRank::Count)
            .expect("count fit");
        let mut counted = Vec::new();
        by_count
            .for_each_count(1, |context, successor, count, total| {
                counted.push((context[0], successor, count, total));
            })
            .expect("packed order 2");
        assert_eq!(counted, vec![(1, 2, 200, 200)]);

        let mut ctx = KnContext::default();
        ctx.advance(3, 2, 128);
        let mass: f64 = (0..128).map(|token| kn.read_at(&ctx, token).unwrap()).sum();
        assert!((mass - 1.0).abs() < 1e-12, "{mass}");
        assert!(kn.read_at(&ctx, 4).unwrap() > 0.9);

        // A unigram has no backoff to rank against; the fit refuses instead of underflowing
        // `deepest - 1`.
        let mut unigram = TokenKn::new(1, 8).expect("in range");
        assert!(unigram
            .fit_rank_parallel(&slices, 1, 1, 1, DeepRank::Gain)
            .is_none());
    }

    #[test]
    fn a_stride_one_cut_fit_matches_the_deepest_pruned_fit() {
        let doc: Vec<u32> = (0..240u32).map(|i| i % 5).collect();
        let docs: Vec<&[u32]> = vec![doc.as_slice()];
        let mut pruned =
            TokenKn::with_shards(4, 8, DEFAULT_ALPHA, DEFAULT_DISCOUNT, 4).expect("in range");
        pruned
            .fit_pruned_parallel(&docs, 2, 3)
            .expect("token in range");
        pruned.derive_discounts();
        let mut cut =
            TokenKn::with_shards(4, 8, DEFAULT_ALPHA, DEFAULT_DISCOUNT, 4).expect("in range");
        cut.fit_cut_parallel(&docs, 2, &[(3, 3)], 1)
            .expect("token in range");
        cut.derive_discounts();
        assert_eq!(pruned.table_len(), cut.table_len());
        assert_eq!(
            pruned.level_stats(3).map(|s| (s.contexts, s.pairs)),
            cut.level_stats(3).map(|s| (s.contexts, s.pairs))
        );
        let mut ctx = KnContext::default();
        for &token in &[0u32, 1, 2, 3] {
            ctx.advance(token, 4, 8);
        }
        for token in 0..8 {
            assert_eq!(
                pruned.read_at(&ctx, token),
                cut.read_at(&ctx, token),
                "{token}"
            );
        }
    }

    #[test]
    fn a_mid_level_cut_drops_singleton_contexts() {
        // A linear generator leaves few distinct trigrams; xorshift over 2,000 symbols gives
        // ~1,940 distinct trigram contexts, of which the cut at 2 keeps only the repeats.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let doc: Vec<u32> = (0..2000u32)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 32) as u32
            })
            .collect();
        let docs: Vec<&[u32]> = vec![doc.as_slice()];
        let mut exact = TokenKn::new(4, 32).expect("in range");
        exact.fit_parallel(&docs, 2).expect("token in range");
        let mut cut = TokenKn::new(4, 32).expect("in range");
        cut.fit_cut_parallel(&docs, 2, &[(2, 2)], 1)
            .expect("token in range");
        let exact_mid = exact.level_stats(2).expect("level exists");
        let cut_mid = cut.level_stats(2).expect("level exists");
        // The live pair table is the observable; the stats map's capacity is a power-of-two
        // rounding of the pair law, which saturates on a 400-token corpus and hides the cut.
        assert!(
            cut_mid.pairs < exact_mid.pairs,
            "{} vs {}",
            cut_mid.pairs,
            exact_mid.pairs
        );
        assert!(cut_mid.pairs > 0);
        cut.derive_discounts();
        let mut ctx = KnContext::default();
        for &token in &[3u32, 7, 11] {
            ctx.advance(token, 4, 32);
        }
        let total: f64 = (0..32).map(|token| cut.read_at(&ctx, token).unwrap()).sum();
        assert!((total - 1.0).abs() < 1e-9, "{total}");
    }

    #[test]
    fn a_strided_deepest_cut_is_a_distribution() {
        let doc: Vec<u32> = (0..400u32).map(|i| (i * 7 + i / 5) % 16).collect();
        let docs: Vec<&[u32]> = vec![doc.as_slice()];
        let mut model = TokenKn::new(3, 16).expect("in range");
        model
            .fit_cut_parallel(&docs, 2, &[(2, 2)], 2)
            .expect("token in range");
        model.derive_discounts();
        let mut ctx = KnContext::default();
        ctx.advance(1, 3, 16);
        ctx.advance(2, 3, 16);
        let total: f64 = (0..16)
            .map(|token| model.read_at(&ctx, token).unwrap())
            .sum();
        assert!((total - 1.0).abs() < 1e-9, "{total}");
    }

    #[test]
    fn the_reverse_read_is_a_distribution() {
        let doc: Vec<u32> = (0..240u32).map(|i| (i * 7 + i / 5) % 8).collect();
        let docs: Vec<&[u32]> = vec![doc.as_slice()];
        let mut model = TokenKn::new(3, 8).expect("in range");
        model.fit_parallel(&docs, 2).expect("token in range");
        model.derive_discounts();
        let (p1, z) = model.reverse_norms(2);
        assert_eq!(p1.len(), 8);
        assert_eq!(z.len(), 8);
        for previous in 0..8u32 {
            let total: f64 = (0..8)
                .map(|token| model.reverse_prob(&p1, &z, previous, token))
                .sum();
            assert!((total - 1.0).abs() < 1e-9, "{previous}: {total}");
        }
        let bos: f64 = (0..8)
            .map(|token| model.reverse_prob(&p1, &z, u32::MAX, token))
            .sum();
        assert!((bos - 1.0).abs() < 1e-9, "bos {bos}");
    }

    #[test]
    fn the_deepest_context_cuts_count_observations() {
        let doc = vec![
            1u32, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 9, 5, 6, 7, 8, 5, 6, 7, 10,
        ];
        let docs: Vec<&[u32]> = vec![doc.as_slice()];
        let model = TokenKn::new(4, 16).expect("in range");
        let report = model
            .deepest_context_cuts(&docs, 1, &[2, 3])
            .expect("token in range");
        // 18 trigrams, 12 distinct: (5,6,7) four times, three others twice, the rest once.
        assert_eq!(report[0], (2, 4, 10));
        assert_eq!(report[1], (3, 1, 4));
    }

    #[test]
    fn a_sharded_pruned_fit_matches_the_sequential_one() {
        let first: Vec<u32> = (0..240u32).map(|i| i % 5).collect();
        let second: Vec<u32> = (0..90u32).map(|i| i % 3).collect();
        let docs: Vec<&[u32]> = vec![first.as_slice(), second.as_slice()];
        let mut sequential =
            TokenKn::with_shards(4, 8, DEFAULT_ALPHA, DEFAULT_DISCOUNT, 4).expect("in range");
        sequential
            .fit_pruned_parallel(&docs, 1, 2)
            .expect("token in range");
        sequential.derive_discounts();
        let mut parallel =
            TokenKn::with_shards(4, 8, DEFAULT_ALPHA, DEFAULT_DISCOUNT, 4).expect("in range");
        parallel
            .fit_pruned_parallel(&docs, 4, 2)
            .expect("token in range");
        parallel.derive_discounts();
        assert_eq!(sequential.table_len(), parallel.table_len());
        assert_eq!(
            sequential.level_stats(3).map(|s| (s.contexts, s.pairs)),
            parallel.level_stats(3).map(|s| (s.contexts, s.pairs))
        );
        let mut ctx = KnContext::default();
        for &token in &[0u32, 1, 2, 3] {
            ctx.advance(token, 4, 8);
        }
        for token in 0..8 {
            assert_eq!(
                sequential.read_at(&ctx, token),
                parallel.read_at(&ctx, token),
                "{token}"
            );
        }
    }

    /// Sum the read over the whole alphabet at one fixed context.
    fn mass(model: &TokenKn) -> f64 {
        (0..model.vocab())
            .map(|token| model.read(token).unwrap())
            .sum()
    }

    #[test]
    fn the_order_one_read_equals_the_add_one_unigram() {
        let model = fold(1, &[0, 1, 1, 2, 1]);
        let total = 5.0;
        for (token, count) in [(0, 1.0), (1, 3.0), (2, 1.0), (3, 0.0)] {
            let expected = (count + DEFAULT_ALPHA) / (total + DEFAULT_ALPHA * 8.0);
            let read = model.read(token).expect("in range");
            assert!(
                (read - expected).abs() < 1e-12,
                "{token}: {read} != {expected}"
            );
        }
    }

    #[test]
    fn the_base_level_is_the_continuation_unigram() {
        // Token 0 occurs three times, always after 1; token 1 twice, after 0; token 2 once after
        // 0. The distinct bigrams (1,0), (0,1), (0,2) give every token one context type.
        let model = fold(2, &[0, 1, 0, 1, 0, 2]);
        let total = 3.0;
        for token in [0u32, 1, 2] {
            let expected = (1.0 + DEFAULT_ALPHA) / (total + DEFAULT_ALPHA * 8.0);
            let read = model
                .read_at(&KnContext::default(), token)
                .expect("in range");
            assert!(
                (read - expected).abs() < 1e-12,
                "{token}: {read} != {expected}"
            );
        }
        // The raw unigram would give token 0 about 0.46; the continuation base gives 0.29.
        let read = model.read_at(&KnContext::default(), 0).expect("in range");
        assert!(read < 0.30, "raw frequency leaked through: {read}");
    }

    #[test]
    fn the_read_sums_to_one_over_the_alphabet() {
        let model = fold(3, &[0, 1, 2, 3, 0, 1, 2, 1, 0, 2]);
        assert_eq!(model.vocab(), 8);
        assert!((mass(&model) - 1.0).abs() < 1e-9, "{}", mass(&model));
    }

    #[test]
    fn local_discounts_stay_inside_the_theorem_bounds() {
        let level = [0.6, 1.1, 1.4];
        for (n1, n2, n3, total) in [(1, 0, 0, 1), (3, 1, 0, 5), (0, 2, 1, 4), (7, 5, 3, 30)] {
            let stat = ContextStat { n1, n2, n3, total };
            for kappa in [0.5, 1.0, 4.0, 16.0] {
                let discount = local_discounts(stat, level, kappa);
                assert!((0.0..=1.0).contains(&discount[0]), "{discount:?}");
                assert!((0.0..=2.0).contains(&discount[1]), "{discount:?}");
                assert!((discount[2] - level[2]).abs() < 1e-12, "{discount:?}");
            }
        }
    }

    #[test]
    fn a_local_discount_changes_the_read_and_keeps_it_normalised() {
        // After `1` the only successor is `2`, seen once: the context histogram is
        // `(1, 0, 0, 1)`, whose local `D1` is 1 against the level's 0.5.
        let mut model = TokenKn::new(2, 8).expect("in range");
        for token in [0u32, 1, 2, 4, 5, 6, 7, 3, 3, 3] {
            model.push(token).expect("in range");
        }
        let mut ctx = KnContext::default();
        ctx.advance(1, 2, 8);
        let plain = model.read_at(&ctx, 2).expect("in range");
        model.set_local_discount(1.0);
        assert!(model.local_discount() > 0.0);
        let local = model.read_at(&ctx, 2).expect("in range");
        assert!(local < plain, "{local} >= {plain}");
        let mass: f64 = (0..model.vocab())
            .map(|token| model.read_at(&ctx, token).expect("in range"))
            .sum();
        assert!((mass - 1.0).abs() < 1e-9, "{mass}");
        model.set_local_discount(0.0);
        assert!((model.read_at(&ctx, 2).expect("in range") - plain).abs() < 1e-12);
    }

    #[test]
    fn a_seen_context_moves_mass_to_its_successor() {
        // After `0 1`, only `2` was seen; the bigram must put more mass on `2` than the unigram
        // would, and still leave some on the other tokens. The read is taken at the context `1`
        // explicitly: the fold's own context after the last push is `2`, which has two different
        // successors and cannot show the effect. The default discount is used because the
        // count-of-counts estimate on ten tokens returns a degenerate `D3`.
        let model = fold(2, &[0, 1, 2, 0, 1, 2, 3, 0, 1, 2]);
        let mut ctx = KnContext::default();
        ctx.advance(1, 2, 8);
        let conditioned = model.read_at(&ctx, 2).unwrap();
        let other = model.read_at(&ctx, 3).unwrap();
        assert!(conditioned > other, "{conditioned} <= {other}");
        assert!((mass(&model) - 1.0).abs() < 1e-9, "{}", mass(&model));
    }

    #[test]
    fn a_stopped_recursion_repeats_the_deepest_level() {
        // After `1 2 3 1` the context is `3 1`: the bigram `1 -> 2` exists, the trigram `3 1 -> 2`
        // does not. The read must stop at the bigram and every deeper entry must repeat it, not
        // fall back to the unigram.
        let model = fold(3, &[1, 2, 3, 1]);
        let view = model.view(model.context());
        let reads = model.reads_view(&view, 2).expect("in range");
        assert!(reads[1] > reads[0], "{} <= {}", reads[1], reads[0]);
        assert_eq!(reads[2].to_bits(), reads[1].to_bits());
        assert_eq!(reads[3].to_bits(), reads[1].to_bits());
        assert_eq!(
            reads[2].to_bits(),
            model.read(2).expect("in range").to_bits()
        );
    }

    #[test]
    fn a_document_reset_keeps_the_unigram_and_drops_the_long_context() {
        // The fold has just consumed `4 5 6 5 6`, so its context is `5 6`, whose one successor
        // is 5. A read before the reset therefore sees that level's backoff mass and a read after
        // it does not; pushing the final 4 would advance the context past the level under test.
        let mut model = fold(3, &[4, 5, 6, 5, 6]);
        let before = model.read(4).unwrap();
        model.reset();
        assert_eq!(model.context_len(), 0);
        // The unigram read at an empty context is the add-one base; it cannot be the conditioned
        // read, because the trigram context `5 6` no longer applies.
        let after = model.read(4).unwrap();
        assert!((before - after).abs() > 1e-9, "{before} == {after}");
        assert_eq!(model.table_len()[0], 3);
    }

    #[test]
    fn read_at_a_copied_context_matches_the_fold_read() {
        let model = fold(3, &[0, 1, 2, 3, 1, 2, 3, 0]);
        let ctx = *model.context();
        for token in 0..4 {
            assert_eq!(model.read(token), model.read_at(&ctx, token));
        }
    }

    #[test]
    fn advance_moves_the_context_without_changing_counts() {
        let mut model = fold(2, &[0, 1, 2]);
        let counts = model.table_len();
        model.advance(3);
        assert_eq!(model.table_len(), counts);
        assert_eq!(model.context_len(), 1);
    }

    #[test]
    fn a_token_outside_the_alphabet_is_refused_and_leaves_the_state() {
        let mut model = fold(2, &[0, 1]);
        let before = model.table_len();
        assert!(model.push(8).is_none());
        assert_eq!(model.table_len(), before);
        assert!(model.read(8).is_none());
    }

    #[test]
    fn three_distinct_discounts_still_sum_to_one() {
        // One context `0` with successors seen 1, 2 and 4 times: D1, D2 and D3+ all apply. The
        // backoff mass `B(h)/N(h)` is what the discounts remove, so the read stays normalised
        // without clipping; `D1·n1 + D2·n2 + D3·n3` is exactly that mass.
        let mut model = fold(2, &[0, 1, 0, 2, 0, 2, 0, 3, 0, 3, 0, 3, 0, 3]);
        model.derive_discounts();
        let d = model.discounts(1).expect("bigram level");
        assert!(
            (d[0] - d[1]).abs() > 1e-9,
            "discounts did not separate: {d:?}"
        );
        assert!((mass(&model) - 1.0).abs() < 1e-9, "{}", mass(&model));
    }

    #[test]
    fn a_second_observation_moves_a_successor_from_n1_to_n2() {
        let model = fold(2, &[0, 1, 0, 1]);
        let stat = model.shards[0][1]
            .stats
            .get(&0)
            .copied()
            .expect("context 0");
        assert_eq!((stat.n1, stat.n2, stat.n3, stat.total), (0, 1, 0, 2));
    }

    #[test]
    fn derive_discounts_uses_the_chen_goodman_ranges() {
        let mut model = fold(3, &[0, 1, 2, 0, 1, 2, 3, 3, 3]);
        model.derive_discounts();
        let ceilings = [0.999, 1.999, 2.999];
        for depth in 1..3 {
            let discounts = model.discounts(depth).expect("level");
            for (discount, ceiling) in discounts.into_iter().zip(ceilings) {
                assert!((0.1..=ceiling).contains(&discount), "{discount}");
            }
        }
    }

    #[test]
    fn discounts_match_chen_goodman() {
        let n = [0, 100, 50, 25, 10];
        let y = 100.0 / (100.0 + 2.0 * 50.0);
        let expected = [
            1.0 - 2.0 * y * 50.0 / 100.0,
            2.0 - 3.0 * y * 25.0 / 50.0,
            3.0 - 4.0 * y * 10.0 / 25.0,
        ];
        for (got, want) in estimates(&n).into_iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
    }

    #[test]
    fn order_four_packs_a_three_token_context() {
        let model = fold(4, &[0, 1, 2, 3, 0, 1, 2, 3]);
        assert_eq!(model.context_len(), 3);
        assert_eq!(model.table_len()[3], 4);
        assert!((mass(&model) - 1.0).abs() < 1e-9, "{}", mass(&model));
    }

    #[test]
    fn a_min_total_skips_singleton_contexts_and_level_stats_count_them() {
        // `0 1 0 1`: context `0` was seen twice with successor 1; context `1` was seen once with
        // successor 0. The fold ends on context `1`, so the read of 0 is a singleton context.
        let mut model = fold(2, &[0, 1, 0, 1]);
        let stats = model.level_stats(1).expect("bigram level");
        assert_eq!(
            (
                stats.contexts,
                stats.pairs,
                stats.once,
                stats.twice,
                stats.repeated_pairs
            ),
            (2, 2, 1, 1, 1)
        );
        let conditioned = model.read(0).expect("in range");
        model.set_min_total(2);
        let unigram = {
            let mut empty = model.clone();
            empty.reset();
            empty.read(0).expect("in range")
        };
        assert_eq!(
            model.read(0).expect("in range").to_bits(),
            unigram.to_bits()
        );
        assert!(conditioned > unigram, "{conditioned} <= {unigram}");
    }

    #[test]
    fn the_view_read_matches_the_context_read() {
        let model = fold(3, &[0, 1, 2, 3, 1, 2, 3, 0, 2, 1, 3, 3, 2]);
        let ctx = *model.context();
        let view = model.view(&ctx);
        for token in 0..model.vocab() {
            assert_eq!(
                model.read_at(&ctx, token),
                model.read_view(&view, token),
                "token {token}"
            );
        }
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the exact row returns 0.0 as an exact sentinel, not an approximate mass"
    )]
    fn the_exact_read_is_the_deepest_context_row() {
        // Context 0,1 was followed by 2 twice and 3 once, so the exact trigram row is 2/3 and
        // 1/3. The shorter context 1 was followed by 2 twice and 3 twice, so it is 1/2. The
        // smoothed read discounts both counts and is not the row.
        let model = fold(3, &[0, 1, 2, 0, 1, 2, 0, 1, 3, 4, 1, 3]);
        let mut ctx = KnContext::default();
        ctx.advance(0, 3, 8);
        ctx.advance(1, 3, 8);
        let view = model.view(&ctx);
        assert_eq!(
            model.read_exact_view(&view, 2).expect("in range").to_bits(),
            (2.0f64 / 3.0).to_bits()
        );
        assert_eq!(
            model.read_exact_view(&view, 3).expect("in range").to_bits(),
            (1.0f64 / 3.0).to_bits()
        );
        // A successor the deepest context never saw is support, not mass: the exact row gives it
        // zero rather than the shorter row's count.
        assert_eq!(model.read_exact_view(&view, 4).expect("in range"), 0.0);
        assert_eq!(model.read_exact_view(&view, 8), None);
        assert_ne!(
            model.read_view(&view, 2).expect("in range").to_bits(),
            (2.0f64 / 3.0).to_bits(),
            "the smoothed read is the row"
        );
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the exact row returns 1.0 and 0.0 as exact sentinels, not approximate masses"
    )]
    fn the_exact_read_backs_off_an_unseen_context_and_reads_the_unigram() {
        let model = fold(3, &[0, 1, 2, 0, 1, 2, 0, 1, 3, 4, 1, 3]);
        // The trigram 2,4 is unseen, but the bigram 4 was followed by 1 once: the hard backoff
        // reads the shorter row, not zero and not a blend.
        let mut ctx = KnContext::default();
        ctx.advance(2, 3, 8);
        ctx.advance(4, 3, 8);
        let view = model.view(&ctx);
        assert_eq!(model.read_exact_view(&view, 1).expect("in range"), 1.0);
        assert_eq!(model.read_exact_view(&view, 2).expect("in range"), 0.0);
        // With no observed level the read is the continuation unigram: token 0 starts one bigram
        // type of six, not three of the twelve raw tokens.
        let empty = model.view(&KnContext::default());
        assert_eq!(
            model
                .read_exact_view(&empty, 0)
                .expect("in range")
                .to_bits(),
            (1.0f64 / 6.0).to_bits()
        );
    }

    #[test]
    fn the_domain_is_enforced() {
        assert!(TokenKn::new(0, 8).is_none());
        assert!(TokenKn::new(9, 8).is_none());
        assert!(TokenKn::new(2, 0).is_none());
        assert!(TokenKn::new(4, 65536).is_some(), "16 bits x 4 = 64");
        assert!(TokenKn::new(5, 65536).is_some(), "16 bits x 5 > 64, hashed");
        assert!(TokenKn::new(3, 151_646).is_some(), "18 bits x 3 = 54");
        assert!(
            TokenKn::new(4, 151_646).is_some(),
            "18 bits x 4 > 64, hashed"
        );
        assert!(!TokenKn::new(4, 65536).expect("in range").is_hashed());
        assert!(TokenKn::new(5, 65536).expect("in range").is_hashed());
    }

    #[test]
    fn a_hashed_order_separates_contexts_and_stays_normalised() {
        // Five-symbol contexts over an 18-bit alphabet exceed the packing budget, so this order
        // is only reachable through the rolling mix. Two different contexts must give different
        // reads, and the read must still sum to one over the alphabet.
        // The read is taken at the history `1 2 3 4 5`, which exists before the sixth symbol is
        // pushed; a read after the push would sit at `2 3 4 5 9` and test nothing.
        let mut model = TokenKn::new(6, 151_646).expect("hashed");
        assert!(model.is_hashed());
        for token in [1u32, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5, 9] {
            model.push(token).expect("in range");
        }
        let mut other = TokenKn::new(6, 151_646).expect("hashed");
        for token in [1u32, 2, 3, 4, 5, 8, 1, 2, 3, 4, 5, 9] {
            other.push(token).expect("in range");
        }
        let mut ctx = KnContext::default();
        for token in [1u32, 2, 3, 4, 5] {
            ctx.advance(token, 6, 151_646);
        }
        let after_six = model.read_at(&ctx, 9).expect("in range");
        let after_seven = other.read_at(&ctx, 9).expect("in range");
        assert!(after_six > after_seven, "{after_six} <= {after_seven}");
        let mass: f64 = (0..151_646)
            .map(|t| model.read_at(&ctx, t).expect("in range"))
            .sum();
        assert!((mass - 1.0).abs() < 1e-6, "{mass}");
    }

    #[test]
    fn an_eighteen_bit_alphabet_packs_three_symbols() {
        let mut model = TokenKn::new(3, 151_646).expect("in range");
        assert_eq!(model.symbol_bits(), 18);
        for token in [0, 1, 100_000, 151_645, 0, 151_645] {
            model.push(token).expect("in range");
        }
        assert_eq!(model.context_len(), 2);
        let mass: f64 = (0..151_646).map(|token| model.read(token).unwrap()).sum();
        assert!((mass - 1.0).abs() < 1e-6, "{mass}");
    }
}
