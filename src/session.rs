//! The session store: declared facts, gated implicit counts, a delta log and rollback.
//!
//! The corpus table is read-only; this store is the small, versioned state that moves at test
//! time. It holds three things:
//!
//! - a **slot**, `key -> (value, epoch)`: a fact the user declared or corrected. One mention
//!   writes it, and the next epoch supersedes the old value for reads.
//! - a **cell**, `(key, first) -> u`: distributional evidence that a key was followed by an answer
//!   starting with `first`. The cell is written only by the gate in [`SessionStore::observe`], not
//!   on every observation.
//! - a **pending** byte, `(key, first) -> 1`: the first implicit observation, which writes no
//!   count. Its second observation promotes it to a cell.
//!
//! Every write is a [`DeltaOp`] in an append-only log. [`SessionStore::snapshot`] records the log
//! and arena positions; [`SessionStore::rollback`] walks the tail and applies each op's inverse in
//! reverse order. A key created after the snapshot is deleted, not zeroed.
//!
//! [`SessionStore::to_bytes`] serializes the live state with a magic, a version, the section
//! lengths and an FNV-1a checksum. The delta log and snapshots are not persisted: a restart begins
//! a new log with no earlier snapshot.

use std::collections::HashMap;
use std::io;
use std::path::Path;

/// The serialized header's magic.
const MAGIC: &[u8; 4] = b"ASN1";
/// The serialized format version.
const VERSION: u32 = 1;
/// The serialized header length: magic, version, epoch, five section counts, body length, checksum.
const HEADER_LEN: usize = 4 + 4 + 8 + 4 * 5 + 4 + 8;
/// A section larger than this is a corrupt file, not a session.
const MAX_ENTRIES: usize = 16_000_000;
/// A key or value longer than this is a corrupt file, not a session.
const MAX_STRING: u32 = 1 << 20;
/// Stop words trimmed from either end of a question key.
const STOP_WORDS: &[&str] = &[
    "a", "an", "the", "what", "which", "who", "whom", "whose", "is", "are", "was", "were", "do",
    "does", "did", "of", "to", "in", "on", "at", "for", "we", "i", "you", "it", "this", "that",
    "please", "use", "using",
];

/// A declared fact and the epoch that wrote it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    /// The declared value, as the user wrote it (trimmed).
    pub value: String,
    /// The epoch of the declaration. A later epoch supersedes an earlier one.
    pub epoch: u64,
}

/// A rollback point: the log and arena positions at a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// The number of log entries at the snapshot.
    pub log_len: usize,
    /// The arena length at the snapshot.
    pub arena_len: usize,
    /// The epoch counter at the snapshot.
    pub epoch: u64,
    /// The caller's turn label.
    pub turn: u64,
}

/// One reversible session write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeltaOp {
    /// Write or replace a declared fact.
    PutSlot {
        /// The normalized key.
        key: String,
        /// The value before the write, or `None` when the key did not exist.
        old: Option<Slot>,
        /// The value written.
        new: Slot,
    },
    /// Write or replace an implicit cell count.
    PutCell {
        /// The normalized key.
        key: String,
        /// The answer's first token.
        first: u32,
        /// The count before the write, or `None` when the cell did not exist.
        old: Option<u32>,
        /// The count written.
        new: u32,
    },
    /// Write or replace the total count of a key.
    PutTotal {
        /// The normalized key.
        key: String,
        /// The total before the write, or `None` when the key did not exist.
        old: Option<u32>,
        /// The total written.
        new: u32,
    },
    /// Write or clear a pending first observation.
    PutPending {
        /// The normalized key.
        key: String,
        /// The answer's first token.
        first: u32,
        /// The pending byte before the write.
        old: Option<u8>,
        /// The pending byte written; `None` removes the entry.
        new: Option<u8>,
    },
    /// Append a span to the arena.
    AppendArena {
        /// The arena length before the append.
        old_len: u32,
        /// The arena length after the append.
        new_len: u32,
    },
}

/// The branch [`SessionStore::observe`] took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Observed {
    /// The first implicit observation: only the pending byte was written.
    Pending,
    /// A cell and the total were written.
    Cell,
}

/// The session's versioned state and its write log.
#[allow(
    clippy::module_name_repetitions,
    reason = "the architecture names the type SessionStore in the session module"
)]
#[derive(Clone, Debug, Default)]
pub struct SessionStore {
    slots: HashMap<String, Slot>,
    cells: HashMap<(String, u32), u32>,
    totals: HashMap<String, u32>,
    pending: HashMap<(String, u32), u8>,
    arena: Vec<u32>,
    log: Vec<DeltaOp>,
    snapshots: Vec<Snapshot>,
    epoch: u64,
}

impl SessionStore {
    /// An empty store with an empty log and no snapshots.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The current epoch counter.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The number of declared slots.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// The number of implicit cells.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// The number of pending first observations.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// The number of log entries, including entries before a rollback point.
    #[must_use]
    pub fn log_len(&self) -> usize {
        self.log.len()
    }

    /// The number of snapshots.
    #[must_use]
    pub fn snapshot_count(&self) -> usize {
        self.snapshots.len()
    }

    /// The arena length in tokens.
    #[must_use]
    pub fn arena_len(&self) -> usize {
        self.arena.len()
    }

    /// Write a declared fact and return the new epoch.
    ///
    /// The key is normalized by [`normalize_key`]; an empty key or value is a no-op and returns
    /// the current epoch. The old slot, including its value and epoch, goes into the delta log.
    pub fn declare(&mut self, key: &str, value: &str) -> u64 {
        let key = normalize_key(key);
        let value = value.trim();
        if key.is_empty() || value.is_empty() {
            return self.epoch;
        }
        self.epoch += 1;
        let new = Slot {
            value: value.to_string(),
            epoch: self.epoch,
        };
        let old = self.slots.insert(key.clone(), new.clone());
        self.log.push(DeltaOp::PutSlot { key, old, new });
        self.epoch
    }

    /// Declare a fact written as a sentence: `"<key> is <value>"`, `"<key> are <value>"` or
    /// `"<key>: <value>"`.
    ///
    /// The key is normalized and the value is trimmed of trailing sentence punctuation. Returns
    /// `false` when no cue separates a non-empty key and value.
    pub fn declare_sentence(&mut self, sentence: &str) -> bool {
        let lower = sentence.to_ascii_lowercase();
        for cue in [" is ", " are ", ": "] {
            let Some(at) = lower.find(cue) else {
                continue;
            };
            let key = normalize_key(&sentence[..at]);
            let value = sentence[at + cue.len()..]
                .trim()
                .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '.' | '!' | '?'));
            if !key.is_empty() && !value.is_empty() {
                self.declare(&key, value);
                return true;
            }
        }
        false
    }

    /// Read a declared fact by key, normalizing the key first.
    #[must_use]
    pub fn read(&self, key: &str) -> Option<&str> {
        self.read_slot(key).map(|slot| slot.value.as_str())
    }

    /// Read a declared fact's full slot, including its epoch.
    #[must_use]
    pub fn read_slot(&self, key: &str) -> Option<&Slot> {
        self.slots.get(&normalize_key(key))
    }

    /// The cell count for `(key, first)`, or zero.
    #[must_use]
    pub fn cell(&self, key: &str, first: u32) -> u32 {
        self.cells
            .get(&(normalize_key(key), first))
            .copied()
            .unwrap_or(0)
    }

    /// The total count for `key`, or zero.
    #[must_use]
    pub fn total(&self, key: &str) -> u32 {
        self.totals.get(&normalize_key(key)).copied().unwrap_or(0)
    }

    /// The pending byte for `(key, first)`, or zero.
    #[must_use]
    pub fn pending(&self, key: &str, first: u32) -> u8 {
        self.pending
            .get(&(normalize_key(key), first))
            .copied()
            .unwrap_or(0)
    }

    /// Observe that `key` was followed by an answer starting with `first`.
    ///
    /// The gate is the evidence type, not a surprise threshold:
    ///
    /// - a whole question with no other value (`lower == 0`) is a one-shot pointer and writes;
    /// - a repeat of an existing value (`u > 0`) writes;
    /// - a second observation of a pending `(key, first)` writes and clears the pending byte;
    /// - a first implicit observation of a new value writes only the pending byte.
    ///
    /// `whole` is whether the key is the whole question. A partial key that has never been seen
    /// cannot write a cell on one observation.
    pub fn observe(&mut self, key: &str, first: u32, whole: bool) -> Observed {
        let key = normalize_key(key);
        let total = self.totals.get(&key).copied().unwrap_or(0);
        let u = self.cells.get(&(key.clone(), first)).copied().unwrap_or(0);
        let lower = total.saturating_sub(u);
        let pending = self
            .pending
            .get(&(key.clone(), first))
            .copied()
            .unwrap_or(0);
        if u > 0 || (whole && lower == 0) || pending >= 1 {
            self.put_cell(&key, first, u + 1);
            self.put_total(&key, total + 1);
            if pending >= 1 {
                self.put_pending(&key, first, None);
            }
            Observed::Cell
        } else {
            self.put_pending(&key, first, Some(1));
            Observed::Pending
        }
    }

    /// Append a span to the arena and return `(offset, length)`.
    ///
    /// Returns `None` when the arena or the span does not fit the log's `u32` offsets.
    pub fn append_span(&mut self, tokens: &[u32]) -> Option<(u32, u32)> {
        let old_len = u32::try_from(self.arena.len()).ok()?;
        let len = u32::try_from(tokens.len()).ok()?;
        let new_len = old_len.checked_add(len)?;
        self.arena.extend_from_slice(tokens);
        self.log.push(DeltaOp::AppendArena { old_len, new_len });
        Some((old_len, len))
    }

    /// Read a span from the arena.
    #[must_use]
    pub fn span(&self, offset: u32, len: u32) -> Option<&[u32]> {
        let start = offset as usize;
        let end = start.checked_add(len as usize)?;
        self.arena.get(start..end)
    }

    /// Record a rollback point and return its index.
    pub fn snapshot(&mut self, turn: u64) -> usize {
        self.snapshots.push(Snapshot {
            log_len: self.log.len(),
            arena_len: self.arena.len(),
            epoch: self.epoch,
            turn,
        });
        self.snapshots.len() - 1
    }

    /// Roll the store back to snapshot `n`.
    ///
    /// Every log entry after the snapshot is inverted, newest first; the arena is truncated and
    /// the epoch counter is restored. Later snapshots are dropped. Returns `false` when `n` is not
    /// a snapshot index, leaving the store unchanged.
    pub fn rollback(&mut self, n: usize) -> bool {
        let Some(snapshot) = self.snapshots.get(n).copied() else {
            return false;
        };
        while self.log.len() > snapshot.log_len {
            let Some(op) = self.log.pop() else {
                break;
            };
            match op {
                DeltaOp::PutSlot { key, old, .. } => match old {
                    Some(slot) => {
                        self.slots.insert(key, slot);
                    }
                    None => {
                        self.slots.remove(&key);
                    }
                },
                DeltaOp::PutCell {
                    key, first, old, ..
                } => match old {
                    Some(count) => {
                        self.cells.insert((key, first), count);
                    }
                    None => {
                        self.cells.remove(&(key, first));
                    }
                },
                DeltaOp::PutTotal { key, old, .. } => match old {
                    Some(count) => {
                        self.totals.insert(key, count);
                    }
                    None => {
                        self.totals.remove(&key);
                    }
                },
                DeltaOp::PutPending {
                    key, first, old, ..
                } => match old {
                    Some(count) => {
                        self.pending.insert((key, first), count);
                    }
                    None => {
                        self.pending.remove(&(key, first));
                    }
                },
                DeltaOp::AppendArena { old_len, .. } => self.arena.truncate(old_len as usize),
            }
        }
        self.arena.truncate(snapshot.arena_len);
        self.epoch = snapshot.epoch;
        self.snapshots.truncate(n + 1);
        true
    }

    fn put_cell(&mut self, key: &str, first: u32, new: u32) {
        let old = self.cells.insert((key.to_string(), first), new);
        self.log.push(DeltaOp::PutCell {
            key: key.to_string(),
            first,
            old,
            new,
        });
    }

    fn put_total(&mut self, key: &str, new: u32) {
        let old = self.totals.insert(key.to_string(), new);
        self.log.push(DeltaOp::PutTotal {
            key: key.to_string(),
            old,
            new,
        });
    }

    fn put_pending(&mut self, key: &str, first: u32, new: Option<u8>) {
        let old = match new {
            Some(value) => self.pending.insert((key.to_string(), first), value),
            None => self.pending.remove(&(key.to_string(), first)),
        };
        self.log.push(DeltaOp::PutPending {
            key: key.to_string(),
            first,
            old,
            new,
        });
    }

    /// Serialize the live state: slots, cells, totals, pending, epoch and arena.
    ///
    /// Sections are sorted by key, so two stores with the same live state serialize identically.
    /// The delta log and snapshots are not included.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` when a section or string exceeds the format's `u32` lengths.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        let mut body = Vec::new();
        let mut slots: Vec<(&String, &Slot)> = self.slots.iter().collect();
        slots.sort_by(|a, b| a.0.cmp(b.0));
        for (key, slot) in slots {
            push_str(&mut body, key)?;
            push_str(&mut body, &slot.value)?;
            push_u64(&mut body, slot.epoch);
        }
        let mut cells: Vec<(&(String, u32), &u32)> = self.cells.iter().collect();
        cells.sort_by(|a, b| a.0.cmp(b.0));
        for ((key, first), count) in cells {
            push_str(&mut body, key)?;
            push_u32(&mut body, *first);
            push_u32(&mut body, *count);
        }
        let mut totals: Vec<(&String, &u32)> = self.totals.iter().collect();
        totals.sort_by(|a, b| a.0.cmp(b.0));
        for (key, total) in totals {
            push_str(&mut body, key)?;
            push_u32(&mut body, *total);
        }
        let mut pending: Vec<(&(String, u32), &u8)> = self.pending.iter().collect();
        pending.sort_by(|a, b| a.0.cmp(b.0));
        for ((key, first), byte) in pending {
            push_str(&mut body, key)?;
            push_u32(&mut body, *first);
            body.push(*byte);
        }
        for token in &self.arena {
            push_u32(&mut body, *token);
        }
        let body_len = count_u32(body.len())?;
        let mut out = Vec::with_capacity(HEADER_LEN + body.len());
        out.extend_from_slice(MAGIC);
        push_u32(&mut out, VERSION);
        push_u64(&mut out, self.epoch);
        push_u32(&mut out, count_u32(self.slots.len())?);
        push_u32(&mut out, count_u32(self.cells.len())?);
        push_u32(&mut out, count_u32(self.totals.len())?);
        push_u32(&mut out, count_u32(self.pending.len())?);
        push_u32(&mut out, count_u32(self.arena.len())?);
        push_u32(&mut out, body_len);
        push_u64(&mut out, checksum(&body));
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Deserialize a store written by [`SessionStore::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns `InvalidData` when the magic, version, checksum, lengths or UTF-8 are invalid, or
    /// when the file is truncated or carries trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut header = Cursor::new(bytes);
        if header.take(MAGIC.len())? != MAGIC {
            return Err(invalid("session store: bad magic"));
        }
        if header.u32()? != VERSION {
            return Err(invalid("session store: unsupported version"));
        }
        let epoch = header.u64()?;
        let slot_n = read_count(&mut header)?;
        let cell_n = read_count(&mut header)?;
        let total_n = read_count(&mut header)?;
        let pending_n = read_count(&mut header)?;
        let arena_n = read_count(&mut header)?;
        let body_len = header.u32()? as usize;
        let expected = header.u64()?;
        let body = header.take(body_len)?;
        if !header.is_empty() {
            return Err(invalid("session store: trailing bytes"));
        }
        if checksum(body) != expected {
            return Err(invalid("session store: bad checksum"));
        }
        let mut cursor = Cursor::new(body);
        let mut store = Self {
            epoch,
            ..Self::default()
        };
        for _ in 0..slot_n {
            let key = cursor.string()?;
            let value = cursor.string()?;
            let epoch = cursor.u64()?;
            store.slots.insert(key, Slot { value, epoch });
        }
        for _ in 0..cell_n {
            let key = cursor.string()?;
            let first = cursor.u32()?;
            let count = cursor.u32()?;
            store.cells.insert((key, first), count);
        }
        for _ in 0..total_n {
            let key = cursor.string()?;
            let total = cursor.u32()?;
            store.totals.insert(key, total);
        }
        for _ in 0..pending_n {
            let key = cursor.string()?;
            let first = cursor.u32()?;
            let byte = cursor.u8()?;
            store.pending.insert((key, first), byte);
        }
        for _ in 0..arena_n {
            store.arena.push(cursor.u32()?);
        }
        if !cursor.is_empty() {
            return Err(invalid("session store: trailing body bytes"));
        }
        Ok(store)
    }

    /// Write the store to `path` with [`SessionStore::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns the serialization error or the filesystem error.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        std::fs::write(path, self.to_bytes()?)
    }

    /// Read a store written by [`SessionStore::save`].
    ///
    /// # Errors
    ///
    /// Returns the filesystem error or a format error from [`SessionStore::from_bytes`].
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }
}

/// Lowercase, punctuation-strip and stop-word-trim a key.
///
/// The transformation keeps the words, joined by one space. Only leading and trailing stop words
/// are removed, so `"what database do we use"` becomes `"database"` while
/// `"database connection string"` keeps both content words. This is exact-key matching, not
/// paraphrase: a question that shares no content word with the declaration does not match.
#[must_use]
pub fn normalize_key(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    let start = words
        .iter()
        .position(|word| !STOP_WORDS.contains(word))
        .unwrap_or(words.len());
    let end = words
        .iter()
        .rposition(|word| !STOP_WORDS.contains(word))
        .map_or(start, |index| index + 1);
    words[start..end].join(" ")
}

fn count_u32(value: usize) -> io::Result<u32> {
    u32::try_from(value).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "session store: section exceeds u32",
        )
    })
}

fn read_count(cursor: &mut Cursor<'_>) -> io::Result<usize> {
    let count = cursor.u32()? as usize;
    if count > MAX_ENTRIES {
        return Err(invalid("session store: section too large"));
    }
    Ok(count)
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, value: &str) -> io::Result<()> {
    let len = count_u32(value.len())?;
    if len > MAX_STRING {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "session store: string too long",
        ));
    }
    push_u32(out, len);
    out.extend_from_slice(value.as_bytes());
    Ok(())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A bounds-checked byte reader over the serialized body.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| invalid("session store: length overflow"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| invalid("session store: truncated"))?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> io::Result<u32> {
        let bytes = self.take(4)?;
        let mut word = [0u8; 4];
        word.copy_from_slice(bytes);
        Ok(u32::from_le_bytes(word))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let bytes = self.take(8)?;
        let mut word = [0u8; 8];
        word.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(word))
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.u32()?;
        if len > MAX_STRING {
            return Err(invalid("session store: string too long"));
        }
        let bytes = self.take(len as usize)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| invalid("session store: string is not UTF-8"))
    }

    fn is_empty(&self) -> bool {
        self.pos == self.bytes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn bytes(store: &SessionStore) -> Vec<u8> {
        store.to_bytes().expect("the test store fits the format")
    }

    #[test]
    fn normalize_keeps_content_words() {
        assert_eq!(normalize_key("What is the database?"), "database");
        assert_eq!(normalize_key("which database are we on"), "database");
        assert_eq!(
            normalize_key("The database connection string"),
            "database connection string"
        );
        assert_eq!(normalize_key("???"), "");
    }

    #[test]
    fn a_declaration_is_read_after_a_restart() {
        let mut store = SessionStore::new();
        for i in 0..100 {
            assert!(store.declare_sentence(&format!("The service{i} is value{i}")));
        }
        for i in 0..100 {
            let expected = format!("value{i}");
            assert_eq!(
                store.read(&format!("what is the service{i}?")),
                Some(expected.as_str())
            );
        }
        let loaded = SessionStore::from_bytes(&bytes(&store)).expect("round trip");
        for i in 0..100 {
            let expected = format!("value{i}");
            assert_eq!(loaded.read(&format!("service{i}")), Some(expected.as_str()));
        }
        for i in 100..200 {
            assert_eq!(loaded.read(&format!("service{i}")), None);
        }
        assert_eq!(loaded.slot_count(), 100);
    }

    #[test]
    fn a_partial_key_needs_two_observations() {
        let mut store = SessionStore::new();
        assert_eq!(store.observe("database", 7, false), Observed::Pending);
        assert_eq!(store.cell("database", 7), 0);
        assert_eq!(store.total("database"), 0);
        assert_eq!(store.pending("database", 7), 1);
        assert_eq!(store.observe("database", 7, false), Observed::Cell);
        assert_eq!(store.cell("database", 7), 1);
        assert_eq!(store.total("database"), 1);
        assert_eq!(store.pending("database", 7), 0);
    }

    #[test]
    fn a_whole_question_is_a_one_shot_pointer() {
        let mut store = SessionStore::new();
        assert_eq!(store.observe("capital of france", 7, true), Observed::Cell);
        assert_eq!(store.cell("capital of france", 7), 1);
        assert_eq!(store.total("capital of france"), 1);
    }

    #[test]
    fn a_new_value_on_a_known_key_needs_two_observations() {
        let mut store = SessionStore::new();
        store.observe("database", 7, true);
        assert_eq!(store.observe("database", 8, true), Observed::Pending);
        assert_eq!(store.cell("database", 8), 0);
        assert_eq!(store.observe("database", 8, true), Observed::Cell);
        assert_eq!(store.cell("database", 8), 1);
        assert_eq!(store.total("database"), 2);
    }

    #[test]
    fn rollback_write_100_50_replay_50_is_byte_identical() {
        let events: Vec<(String, u32, bool)> = (0..100u32)
            .map(|i| (format!("key{}", i % 7), i % 5, i % 3 == 0))
            .collect();
        let replay = |store: &mut SessionStore, events: &[(String, u32, bool)]| {
            for (key, first, whole) in events {
                store.observe(key, *first, *whole);
            }
        };
        let mut store = SessionStore::new();
        replay(&mut store, &events[..50]);
        let snapshot = store.snapshot(50);
        replay(&mut store, &events[50..]);
        let before = bytes(&store);
        assert!(store.rollback(snapshot));
        replay(&mut store, &events[50..]);
        assert_eq!(bytes(&store), before);
    }

    #[test]
    fn rollback_restores_the_earlier_declaration() {
        let mut store = SessionStore::new();
        store.declare("database", "Postgres");
        let snapshot = store.snapshot(1);
        store.declare("database", "SQLite");
        assert_eq!(store.read("database"), Some("SQLite"));
        assert!(store.rollback(snapshot));
        assert_eq!(store.read("database"), Some("Postgres"));
        assert_eq!(store.epoch(), 1);
    }

    #[test]
    fn rollback_deletes_a_slot_created_after_the_snapshot() {
        let mut store = SessionStore::new();
        let snapshot = store.snapshot(0);
        store.declare("database", "SQLite");
        assert!(store.rollback(snapshot));
        assert_eq!(store.read("database"), None);
        assert_eq!(store.slot_count(), 0);
    }

    #[test]
    fn rollback_deletes_a_total_created_after_the_snapshot() {
        let mut store = SessionStore::new();
        let empty = bytes(&store);
        let snapshot = store.snapshot(0);
        assert_eq!(store.observe("database", 7, true), Observed::Cell);
        assert_eq!(store.total("database"), 1);
        assert!(store.rollback(snapshot));
        assert_eq!(bytes(&store), empty);
    }

    #[test]
    fn rollback_drops_a_pending_observation() {
        let mut store = SessionStore::new();
        let snapshot = store.snapshot(0);
        assert_eq!(store.observe("database", 7, false), Observed::Pending);
        assert!(store.rollback(snapshot));
        assert_eq!(store.pending("database", 7), 0);
        assert_eq!(store.observe("database", 7, false), Observed::Pending);
        assert_eq!(store.cell("database", 7), 0);
    }

    #[test]
    fn rollback_truncates_the_arena() {
        let mut store = SessionStore::new();
        store.append_span(&[1, 2, 3]);
        let snapshot = store.snapshot(0);
        assert!(store.append_span(&[4, 5]).is_some());
        assert_eq!(store.span(0, 5), Some(&[1, 2, 3, 4, 5][..]));
        assert!(store.rollback(snapshot));
        assert_eq!(store.span(0, 5), None);
        assert_eq!(store.span(0, 3), Some(&[1, 2, 3][..]));
    }

    #[test]
    fn an_invalid_snapshot_leaves_the_store_unchanged() {
        let mut store = SessionStore::new();
        store.declare("database", "Postgres");
        let before = bytes(&store);
        assert!(!store.rollback(0));
        assert_eq!(bytes(&store), before);
    }

    #[test]
    fn corrupt_serialized_stores_are_rejected() {
        let mut store = SessionStore::new();
        store.declare("database", "Postgres");
        let good = bytes(&store);

        let mut bad_magic = good.clone();
        bad_magic[0] ^= 0xff;
        assert!(SessionStore::from_bytes(&bad_magic).is_err());

        let mut bad_checksum = good.clone();
        let last = bad_checksum.len() - 1;
        bad_checksum[last] ^= 0xff;
        assert!(SessionStore::from_bytes(&bad_checksum).is_err());

        assert!(SessionStore::from_bytes(&good[..good.len() - 1]).is_err());
        let mut trailing = good;
        trailing.push(0);
        assert!(SessionStore::from_bytes(&trailing).is_err());
    }

    #[test]
    fn one_hundred_thousand_cells_load_under_one_second() {
        let mut store = SessionStore::new();
        for i in 0..100_000u32 {
            store.observe(&format!("cell{i}"), 0, true);
        }
        assert_eq!(store.cell_count(), 100_000);
        let serialized = bytes(&store);
        let started = Instant::now();
        let loaded = SessionStore::from_bytes(&serialized).expect("round trip");
        let elapsed = started.elapsed();
        assert_eq!(loaded.cell_count(), 100_000);
        assert!(elapsed.as_secs_f64() < 1.0, "load took {elapsed:?}");
    }

    #[test]
    fn a_saved_store_round_trips_through_the_filesystem() {
        let mut store = SessionStore::new();
        store.declare("database", "Postgres");
        store.observe("database", 7, true);
        store.append_span(&[4, 5, 6]);
        let path = std::env::temp_dir().join(format!("apeiron-session-{}.bin", std::process::id()));
        store.save(&path).expect("save");
        let loaded = SessionStore::load(&path).expect("load");
        assert_eq!(loaded.read("database"), Some("Postgres"));
        assert_eq!(loaded.cell("database", 7), 1);
        assert_eq!(loaded.span(0, 3), Some(&[4, 5, 6][..]));
        std::fs::remove_file(path).expect("remove the probe file");
    }
}
