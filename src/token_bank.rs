//! The token bank: many small hashed n-gram tables over a token stream, read through one gate.
//!
//! Each [`HeadSpec`] is a key function over the last few tokens plus optional side features (the
//! rolling cell, the document position, the document hash). A head owns a table of set-associative
//! buckets: eight slots of `(token, context tag, count)`, one 64-byte line. A bucket admits on a
//! miss by evicting its lowest count when that count is at most one, or with probability 1/16 over
//! a heavier slot, so the table keeps the heavy successors and a colliding context is a miss
//! (backoff), not a corrupted count. The context tag is 16 bits, so a false hit costs one spurious
//! candidate at rate `2^-16`.
//!
//! The bank is the memory half of the Fold Engram: the tables are counts and the read is a
//! log-linear pool over [`TokenBank::query`] hits. [`TokenBank`] does not fit the gate; it supplies
//! the hits, the unigram backoff, and the per-token features a fitter reads.
//!
//! # Domain
//!
//! `vocab ∈ 1..=2^32`, `heads ∈ 1..=26`, `bits ∈ 6..=24`. A token outside `vocab` refuses and
//! leaves the state unchanged. Counts saturate at `u16::MAX`; a saturated slot never evicts.
//!
//! # Complexity
//!
//! `push` and `query` are `O(heads + hits)` expected time, independent of the stream length: one
//! bucket read per head. [`TokenBank::fit_parallel`] is `O(len · heads)` over the stream, split
//! across workers by head, and its result equals the sequential fit because each head's table is
//! independent. Space is `heads · 2^bits · 64` bytes, fixed at construction.
//!
//! Grade: `tested`. The tests below exercise the bucket, the tag separation, the eviction, the
//! query/advance split, and the equality of the parallel and sequential fits; no theorem refines
//! this body.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the token count is below 2^53, the bucket index is masked to `bits` bits, and the \
              counts are below `u16::MAX`; every cast is exact in that domain"
)]

/// Slots in one bucket. Eight `(token, tag, count)` slots fill one 64-byte cache line.
pub const SLOTS: usize = 8;

/// The largest supported head count. The dimensional ladder's 24 transverse directions plus the
/// two directions of the null cell; a read has one weight per head, and its centered covariance
/// spans at most `heads - 1` directions.
pub const MAX_HEADS: usize = 26;

/// The longest token history a key can address.
const HISTORY: usize = 6;

/// The rolling cell's window in tokens; a power of two so the XOR sketch is exact.
const CELL_WINDOW: usize = 64;

/// One bucket slot. Field order keeps the size at eight bytes: `u32`, `u16`, `u16`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct Slot {
    /// The successor token.
    tok: u32,
    /// The high 16 bits of the context hash.
    ctx: u16,
    /// The saturating count.
    cnt: u16,
}

/// Eight slots on one cache line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
struct Bucket {
    slots: [Slot; SLOTS],
}

impl Default for Bucket {
    fn default() -> Self {
        Self {
            slots: [Slot::default(); SLOTS],
        }
    }
}

/// Which view of each lag a key carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyMode {
    /// The token id itself.
    Token,
    /// The token's shape class (first-byte class and length bucket).
    Shape,
    /// The token's first byte.
    First,
}

/// One head: a key function and its salt.
#[derive(Clone, Copy, Debug)]
pub struct HeadSpec {
    /// Display name, used by the probe's report.
    pub name: &'static str,
    /// Token lags, 1-based; lag 1 is the most recent token.
    pub lags: &'static [u8],
    /// The view of each lag the key carries.
    pub mode: KeyMode,
    /// Mix the rolling cell into the key.
    pub cell: bool,
    /// Mix the document-position bucket into the key.
    pub pos: bool,
    /// Mix the document hash into the key.
    pub doc: bool,
    /// Per-head salt, so equal key functions still collide differently.
    pub seed: u64,
}

impl HeadSpec {
    /// The 64-bit key of the current history under this head.
    #[must_use]
    pub fn key(
        &self,
        history: &[u32; HISTORY],
        filled: usize,
        meta: &TokenMeta,
        cell: u64,
        pos: u32,
        doc: u64,
    ) -> u64 {
        let mut key = self.seed;
        for &lag in self.lags {
            let index = (lag as usize).saturating_sub(1);
            let value = if index < filled {
                let token = history[index] as usize;
                let value = match self.mode {
                    KeyMode::Token => u64::from(history[index]),
                    KeyMode::Shape => u64::from(meta.shape[token]),
                    KeyMode::First => u64::from(meta.first[token]),
                };
                value + 1
            } else {
                0
            };
            key = mix(key ^ value.wrapping_add(SALT.wrapping_mul(u64::from(lag))));
        }
        if self.cell {
            key = mix(key ^ cell);
        }
        if self.pos {
            key = mix(key ^ u64::from(position_bucket(pos)));
        }
        if self.doc {
            key = mix(key ^ doc);
        }
        key
    }
}

/// Per-token features the key functions read. The probe fills this from the tokenizer's byte
/// decode, so a token's length is its UTF-8 byte length, not its string length.
#[derive(Clone, Debug, Default)]
pub struct TokenMeta {
    /// UTF-8 byte length of each token.
    pub len: Vec<u16>,
    /// Shape class: the low three bits are the first-byte class, bits 3..5 the length bucket.
    pub shape: Vec<u8>,
    /// First byte of each token.
    pub first: Vec<u8>,
    /// 64-bit hash of each token's bytes, used by the rolling cell.
    pub hash: Vec<u64>,
}

impl TokenMeta {
    /// An empty table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one token's bytes.
    pub fn push(&mut self, bytes: &[u8]) {
        self.len.push(bytes.len().min(u16::MAX as usize) as u16);
        self.shape.push(shape_of(bytes));
        self.first.push(bytes.first().copied().unwrap_or(0));
        self.hash.push(hash_bytes(bytes));
    }

    /// The number of tokens described.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len.len()
    }

    /// Whether no token is described.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len.is_empty()
    }
}

/// One query hit: the successor, its count, and the head that returned it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    /// The candidate token.
    pub tok: u32,
    /// The slot count.
    pub cnt: u16,
    /// The head index.
    pub head: u8,
}

/// The rolling state a key reads: the last tokens, the cell, the position, and the document hash.
///
/// The state is separate from the tables so a thread can walk the token stream without borrowing
/// the bank mutably. Two contexts over the same stream produce the same keys; this is what makes
/// the head-parallel fit exact.
#[derive(Clone, Debug)]
pub struct Context {
    history: [u32; HISTORY],
    filled: usize,
    cell: u64,
    ring: [u64; CELL_WINDOW],
    ring_at: usize,
    pos: u32,
    doc: u64,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            history: [0; HISTORY],
            filled: 0,
            cell: 0,
            ring: [0; CELL_WINDOW],
            ring_at: 0,
            pos: 0,
            doc: 0,
        }
    }
}

impl Context {
    /// Start a new document: drop the context, reset the cell and position, and set the document
    /// hash.
    pub fn reset_doc(&mut self, doc: u64) {
        self.filled = 0;
        self.cell = 0;
        self.ring = [0; CELL_WINDOW];
        self.ring_at = 0;
        self.pos = 0;
        self.doc = doc;
    }

    /// Advance the context by one token without changing any count.
    ///
    /// # Complexity
    ///
    /// `O(HISTORY + 1)` expected time; the cell update is constant time.
    pub fn advance(&mut self, token: u32, meta: &TokenMeta) {
        if self.filled < HISTORY {
            self.history.copy_within(0..self.filled, 1);
            self.filled += 1;
        } else {
            self.history.copy_within(0..HISTORY - 1, 1);
        }
        self.history[0] = token;
        let hash = meta.hash.get(token as usize).copied().unwrap_or(0);
        let old = self.ring[self.ring_at];
        self.cell ^= old;
        let rotated = hash.rotate_left(self.pos & 63);
        self.ring[self.ring_at] = rotated;
        self.cell ^= rotated;
        self.ring_at = (self.ring_at + 1) & (CELL_WINDOW - 1);
        self.pos = self.pos.saturating_add(1);
    }

    /// The key of `spec` at this context.
    #[must_use]
    pub fn key(&self, spec: &HeadSpec, meta: &TokenMeta) -> u64 {
        spec.key(
            &self.history,
            self.filled,
            meta,
            self.cell,
            self.pos,
            self.doc,
        )
    }
}

/// The bank: one table per head, one unigram, one rolling state.
#[derive(Clone, Debug)]
pub struct TokenBank {
    vocab: u32,
    meta: TokenMeta,
    heads: Vec<HeadSpec>,
    tables: Vec<Vec<Bucket>>,
    bits: u32,
    mask: usize,
    unigram: Vec<u64>,
    total: u64,
    ctx: Context,
}

impl TokenBank {
    /// A bank over `vocab` tokens with one table per head.
    ///
    /// `None` when the vocabulary is empty, `meta` does not describe exactly `vocab` tokens, the
    /// head count is outside `1..=MAX_HEADS`, or `bits` is outside `6..=24`.
    #[must_use]
    pub fn new(vocab: u32, meta: TokenMeta, heads: Vec<HeadSpec>, bits: u32) -> Option<Self> {
        if vocab == 0
            || meta.len() != vocab as usize
            || heads.is_empty()
            || heads.len() > MAX_HEADS
            || !(6..=24).contains(&bits)
        {
            return None;
        }
        let buckets = 1usize << bits;
        let tables = heads
            .iter()
            .map(|_| vec![Bucket::default(); buckets])
            .collect();
        Some(Self {
            vocab,
            meta,
            heads,
            tables,
            bits,
            mask: buckets - 1,
            unigram: vec![0; vocab as usize],
            total: 0,
            ctx: Context::default(),
        })
    }

    /// The alphabet size.
    #[must_use]
    pub const fn vocab(&self) -> u32 {
        self.vocab
    }

    /// The bucket-index width.
    #[must_use]
    pub const fn bits(&self) -> u32 {
        self.bits
    }

    /// The heads, in query order.
    #[must_use]
    pub fn heads(&self) -> &[HeadSpec] {
        &self.heads
    }

    /// The per-token features the key functions read.
    #[must_use]
    pub fn meta(&self) -> &TokenMeta {
        &self.meta
    }

    /// The number of tokens observed.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.total
    }

    /// The resident bytes of the tables.
    #[must_use]
    pub fn table_bytes(&self) -> usize {
        self.tables.len() * (1usize << self.bits) * size_of::<Bucket>()
    }

    /// The add-one unigram probability of `token`, or `None` outside the alphabet.
    #[must_use]
    pub fn unigram(&self, token: u32) -> Option<f64> {
        if token >= self.vocab {
            return None;
        }
        let count = self.unigram[token as usize] as f64;
        Some((count + 1.0) / (self.total as f64 + f64::from(self.vocab)))
    }

    /// Start a new document: drop the context, reset the cell and position, and set the document
    /// hash the `doc` heads read. Counts are untouched.
    pub fn reset_doc(&mut self, doc: u64) {
        self.ctx.reset_doc(doc);
    }

    /// Fold one observed token into the unigram and every head, then advance the context.
    ///
    /// `None` outside the alphabet, with the state unchanged.
    ///
    /// # Complexity
    ///
    /// `O(heads)` expected time, one bucket write per head.
    pub fn push(&mut self, token: u32) -> Option<()> {
        self.observe(token)?;
        self.advance(token);
        Some(())
    }

    /// Fold one observed token into the unigram and every head without advancing the context.
    ///
    /// The query that measures what a head already knew must run before this call; the insert here
    /// and that query address the same bucket.
    ///
    /// # Complexity
    ///
    /// `O(heads)` expected time.
    pub fn observe(&mut self, token: u32) -> Option<()> {
        if token >= self.vocab {
            return None;
        }
        self.observe_heads(token);
        self.unigram[token as usize] = self.unigram[token as usize].saturating_add(1);
        self.total = self.total.saturating_add(1);
        Some(())
    }

    /// Insert into every head, without touching the unigram or the total.
    fn observe_heads(&mut self, token: u32) {
        let keys = self.keys();
        for (head, &key) in keys.iter().enumerate().take(self.heads.len()) {
            self.insert(head, key, token);
        }
    }

    /// Advance the context by one token without changing any count. Frozen scoring uses this.
    ///
    /// # Complexity
    ///
    /// `O(HISTORY + 1)` expected time; the cell update is constant time.
    pub fn advance(&mut self, token: u32) {
        self.ctx.advance(token, &self.meta);
    }

    /// The hits of every head for the current context, appended to `out` after clearing it.
    ///
    /// A head returns at most one hit per successor: the slot whose context tag matches the
    /// query. The caller deduplicates tokens across heads.
    ///
    /// # Complexity
    ///
    /// `O(heads · SLOTS)` expected time.
    pub fn query(&self, out: &mut Vec<Hit>) {
        self.query_at(&self.ctx, out);
    }

    /// The hits of every head at `ctx`, appended to `out` after clearing it.
    ///
    /// This reads the shared tables and leaves the bank untouched, so workers can score disjoint
    /// document ranges against one bank, each with its own [`Context`].
    ///
    /// # Complexity
    ///
    /// `O(heads · SLOTS)` expected time.
    pub fn query_at(&self, ctx: &Context, out: &mut Vec<Hit>) {
        out.clear();
        for (head, spec) in self.heads.iter().enumerate() {
            let key = ctx.key(spec, &self.meta);
            let bucket = &self.tables[head][(key as usize) & self.mask];
            let tag = (key >> 48) as u16;
            for slot in &bucket.slots {
                if slot.cnt != 0 && slot.ctx == tag {
                    out.push(Hit {
                        tok: slot.tok,
                        cnt: slot.cnt,
                        head: head as u8,
                    });
                }
            }
        }
    }

    /// The keys of every head for the current context.
    fn keys(&self) -> [u64; MAX_HEADS] {
        let mut keys = [0u64; MAX_HEADS];
        for (head, spec) in self.heads.iter().enumerate() {
            keys[head] = self.ctx.key(spec, &self.meta);
        }
        keys
    }

    /// Insert `token` under `key` into head `head`, with frequency eviction on overflow.
    fn insert(&mut self, head: usize, key: u64, token: u32) {
        insert_bucket(&mut self.tables[head], self.mask, key, token);
    }

    /// Fit every head over `docs` with `workers` threads, each owning a disjoint run of heads.
    ///
    /// Each worker walks the whole stream and writes only its own tables, so the result is exactly
    /// the sequential fit: a head's counts depend on its key function and the stream, never on the
    /// other heads. The unigram is filled once, before the workers start.
    ///
    /// `workers` is clamped to `1..=heads.len()`. Returns `None` if a token is outside the
    /// alphabet; the tables then hold a partial fit and the caller must discard the bank.
    ///
    /// # Complexity
    ///
    /// `O(len(docs) · heads)` total expected time, split across `workers`; the stream is read once
    /// per worker. Space is unchanged: the tables are allocated at construction.
    pub fn fit_parallel(&mut self, docs: &[&[u32]], workers: usize) -> Option<()> {
        for doc in docs {
            for &token in *doc {
                if token >= self.vocab {
                    return None;
                }
                self.unigram[token as usize] = self.unigram[token as usize].saturating_add(1);
                self.total = self.total.saturating_add(1);
            }
        }
        let workers = workers.clamp(1, self.heads.len());
        if workers == 1 {
            for doc in docs {
                self.reset_doc(doc_hash(doc));
                for &token in *doc {
                    self.observe_heads(token);
                    self.advance(token);
                }
            }
            return Some(());
        }
        let chunk = self.heads.len().div_ceil(workers);
        let Self {
            vocab,
            meta,
            heads,
            tables,
            mask,
            ..
        } = self;
        let vocab = *vocab;
        let mask = *mask;
        let meta: &TokenMeta = meta;
        let ok = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(tables.len().div_ceil(chunk));
            for (index, table_chunk) in tables.chunks_mut(chunk).enumerate() {
                let lo = index * chunk;
                let specs = &heads[lo..lo + table_chunk.len()];
                handles.push(scope.spawn(move || {
                    let mut ctx = Context::default();
                    for doc in docs {
                        ctx.reset_doc(doc_hash(doc));
                        for &token in *doc {
                            if token >= vocab {
                                return false;
                            }
                            for (local, spec) in specs.iter().enumerate() {
                                let key = ctx.key(spec, meta);
                                insert_bucket(&mut table_chunk[local], mask, key, token);
                            }
                            ctx.advance(token, meta);
                        }
                    }
                    true
                }));
            }
            handles
                .into_iter()
                .all(|handle| handle.join().unwrap_or(false))
        });
        ok.then_some(())
    }
}

/// Insert `token` under `key` into `table`, with frequency eviction on overflow.
fn insert_bucket(table: &mut [Bucket], mask: usize, key: u64, token: u32) {
    let bucket = &mut table[(key as usize) & mask];
    let ctx = (key >> 48) as u16;
    let mut empty = None;
    let mut victim = 0usize;
    let mut minimum = u16::MAX;
    for (index, slot) in bucket.slots.iter().enumerate() {
        if slot.cnt == 0 {
            if empty.is_none() {
                empty = Some(index);
            }
        } else if slot.ctx == ctx && slot.tok == token {
            bucket.slots[index].cnt = slot.cnt.saturating_add(1);
            return;
        } else if slot.cnt < minimum {
            minimum = slot.cnt;
            victim = index;
        }
    }
    let (victim, minimum) = match empty {
        Some(index) => (index, 0),
        None => (victim, minimum),
    };
    // Admit a singleton only over a singleton (or with probability 1/16 over a larger count), so
    // a bucket full of frequent successors is not flushed by a stream of rare contexts.
    if minimum <= 1 || key.trailing_zeros() >= 4 {
        bucket.slots[victim] = Slot {
            tok: token,
            ctx,
            cnt: 1,
        };
    }
}

/// The document hash the `doc` heads read: the first 32 tokens and the length.
#[must_use]
pub fn doc_hash(doc: &[u32]) -> u64 {
    let mut hash = SALT;
    for &token in doc.iter().take(32) {
        hash = mix(hash ^ u64::from(token));
    }
    mix(hash ^ doc.len() as u64)
}

/// The salt every key mixes; the golden-ratio odd constant.
const SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// `SplitMix64`'s finalizer: a bijection with avalanche in every output bit.
#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The first-byte class and length bucket of a token.
fn shape_of(bytes: &[u8]) -> u8 {
    let class = match bytes.first() {
        None => 0,
        Some(b' ') => 1,
        Some(b'\n' | b'\r' | b'\t') => 2,
        Some(b'0'..=b'9') => 3,
        Some(byte) if byte.is_ascii_alphabetic() => 4,
        Some(byte) if byte.is_ascii_punctuation() => 5,
        _ => 6,
    };
    let length = (bytes.len() / 4).min(3) as u8;
    class | (length << 3)
}

/// A hash of a token's bytes, for the rolling cell.
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = SALT;
    for &byte in bytes {
        hash = mix(hash ^ u64::from(byte));
    }
    hash
}

/// `log2` of the position, clamped to seven buckets.
fn position_bucket(pos: u32) -> u8 {
    pos.saturating_add(1).ilog2().min(7) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(vocab: u32) -> TokenMeta {
        let mut meta = TokenMeta::new();
        for id in 0..vocab {
            meta.push(&[id as u8]);
        }
        meta
    }

    fn head(lags: &'static [u8]) -> HeadSpec {
        HeadSpec {
            name: "test",
            lags,
            mode: KeyMode::Token,
            cell: false,
            pos: false,
            doc: false,
            seed: 1,
        }
    }

    fn bank(heads: Vec<HeadSpec>) -> TokenBank {
        TokenBank::new(16, meta(16), heads, 8).expect("in range")
    }

    #[test]
    fn an_observed_successor_is_returned_by_its_head() {
        let mut bank = bank(vec![head(&[1])]);
        bank.observe(1).expect("in range");
        bank.advance(1);
        bank.observe(2).expect("in range");
        bank.advance(2);
        bank.observe(3).expect("in range");
        let mut hits = Vec::new();
        bank.query(&mut hits);
        assert!(
            hits.iter().any(|hit| hit.tok == 3 && hit.head == 0),
            "the successor of (2, 1) is missing: {hits:?}"
        );
    }

    #[test]
    fn the_context_tag_separates_a_shared_bucket() {
        let mut bank = bank(vec![head(&[1])]);
        // Two raw keys with the same low eight bits and different high tags.
        let key_a = 5u64 | (1 << 48);
        let key_b = 5u64 | (2 << 48);
        bank.insert(0, key_a, 10);
        bank.insert(0, key_b, 11);
        let bucket = &bank.tables[0][5];
        let mut seen = Vec::new();
        for slot in &bucket.slots {
            if slot.cnt != 0 {
                seen.push((slot.ctx, slot.tok));
            }
        }
        assert!(seen.contains(&(1, 10)), "{seen:?}");
        assert!(seen.contains(&(2, 11)), "{seen:?}");
    }

    #[test]
    fn the_frequent_successor_survives_eviction() {
        let mut bank = bank(vec![head(&[1])]);
        let key = 7u64 | (9 << 48);
        for token in 1..=SLOTS as u32 {
            bank.insert(0, key, token);
        }
        for _ in 0..32 {
            bank.insert(0, key, 1);
        }
        bank.insert(0, key, 99);
        let bucket = &bank.tables[0][7];
        let first = bucket
            .slots
            .iter()
            .find(|slot| slot.cnt != 0 && slot.tok == 1)
            .expect("the frequent successor was evicted");
        assert_eq!(first.cnt, 33);
        assert!(
            bucket
                .slots
                .iter()
                .any(|slot| slot.tok == 99 && slot.cnt == 1),
            "the newcomer was not admitted"
        );
    }

    #[test]
    fn a_saturated_slot_counts_no_further() {
        let mut bank = bank(vec![head(&[1])]);
        let key = 3u64 | (4 << 48);
        bank.insert(0, key, 1);
        for _ in 0..u32::from(u16::MAX) + 4 {
            bank.insert(0, key, 1);
        }
        let slot = bank.tables[0][3]
            .slots
            .iter()
            .find(|slot| slot.tok == 1)
            .expect("resident");
        assert_eq!(slot.cnt, u16::MAX);
    }

    #[test]
    fn reset_drops_the_context_and_keeps_the_counts() {
        let mut bank = bank(vec![head(&[1])]);
        bank.observe(1).expect("in range");
        bank.advance(1);
        bank.observe(2).expect("in range");
        let total = bank.total();
        bank.reset_doc(0);
        assert_eq!(bank.total(), total);
        let mut hits = Vec::new();
        bank.query(&mut hits);
        assert!(
            !hits.iter().any(|hit| hit.tok == 2),
            "the reset kept the context"
        );
    }

    #[test]
    fn an_out_of_vocabulary_token_refuses_unchanged() {
        let mut bank = bank(vec![head(&[1])]);
        bank.observe(1).expect("in range");
        assert_eq!(bank.push(16), None);
        assert_eq!(bank.total(), 1);
    }

    #[test]
    fn the_shape_head_separates_tokens_with_the_same_length() {
        let mut meta = TokenMeta::new();
        meta.push(b"a");
        meta.push(b"b");
        meta.push(b"\n");
        assert_eq!(meta.shape[0] >> 3, 0);
        let shape = HeadSpec {
            name: "shape",
            lags: &[1],
            mode: KeyMode::Shape,
            ..head(&[1])
        };
        let mut bank = TokenBank::new(3, meta, vec![shape], 8).expect("in range");
        bank.advance(0);
        bank.advance(1);
        let keys = bank.keys();
        let other = HeadSpec {
            mode: KeyMode::Token,
            ..shape
        };
        let token_key = other.key(&bank.ctx.history, bank.ctx.filled, &bank.meta, 0, 0, 0);
        assert_ne!(keys[0], token_key);
    }

    #[test]
    fn the_table_bytes_are_fixed_at_construction() {
        let bank = bank(vec![head(&[1]), head(&[1, 2])]);
        assert_eq!(bank.table_bytes(), 2 * 256 * 64);
        assert_eq!(bank.bits(), 8);
        assert_eq!(bank.vocab(), 16);
    }

    #[test]
    fn the_parallel_fit_equals_the_sequential_fit() {
        let mut one = bank(vec![head(&[1]), head(&[1, 2]), head(&[2]), head(&[1, 3])]);
        let mut four = one.clone();
        let docs: [&[u32]; 3] = [&[1, 2, 3, 4, 1, 2], &[5, 6, 7, 8], &[1, 1, 2, 2, 3, 3]];
        one.fit_parallel(&docs, 1).expect("in range");
        four.fit_parallel(&docs, 4).expect("in range");
        assert_eq!(one.total(), four.total());
        assert_eq!(one.unigram, four.unigram);
        assert_eq!(one.tables, four.tables);
    }
}
