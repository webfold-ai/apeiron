//! The blob-face wrapper: content-addressed, fsync-sealed records under one data directory.
//!
//! [`SsdStore`] is the one place the tier touches `iotadb::blob`. A record is a little-endian
//! `i64` word array (Q32.32 engine words); a put encodes, hashes (SHA-256 — the digest the upload
//! verifies against) and seals; the name moves in one CRC-framed, fsync-per-record journal entry
//! after every chunk is durable, so a crash leaves the previous name in force. A read streams the
//! chunks into one buffer and every chunk is re-hashed against its BLAKE3 digest on the way out —
//! a corrupt read is a refusal, never silent bytes. No socket and no listener exists on this path.
//!
//! One store per face directory: the expert face and the KV face open
//! `<data_dir>/blob` under *different* `data_dir`s, because `BlobStore::open` holds the
//! directory's single-writer lock (`refs.lock`) for the store's lifetime and a second open of the
//! same directory refuses.

use std::path::Path;

use std::fmt::Write as _;
use std::path::Path;

use sha2::{Digest, Sha256};

use super::TierError;

/// The cold-tier record header: magic, the ggml type of the payload, the payload byte length.
/// The type is what the executing dequant path
/// ([`matvec_fixed`](crate::engine::ops::matvec::matvec_fixed)) consumes; the bytes stay in their
/// sealed precision until that call, so a record staged to RAM holds its cold size, not a
/// dequantized copy.
pub const RECORD_MAGIC: u32 = 0x4151_4552; // "AQER"
pub const RECORD_HEADER_BYTES: usize = 16;

/// A decoded cold-tier record: the payload's ggml type and its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// The ggml type id the payload is laid out in (for example
    /// [`GGML_TYPE_F16`](crate::format::quant::GGML_TYPE_F16)).
    pub ggml_type: u32,
    /// The payload bytes, exactly as sealed.
    pub bytes: Vec<u8>,
}

/// Seal one record with the cold-tier header: magic, `ggml_type`, byte length, payload.
#[must_use]
pub fn seal_record(ggml_type: u32, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(RECORD_HEADER_BYTES + bytes.len());
    out.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
    out.extend_from_slice(&ggml_type.to_le_bytes());
    out.extend_from_slice(&u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

/// Open one sealed record: the type and the payload.
///
/// # Errors
///
/// [`TierError::Corrupt`] for a wrong magic or a length that does not match the bytes on hand.
pub fn open_record(raw: &[u8]) -> Result<Record, TierError> {
    if raw.len() < RECORD_HEADER_BYTES {
        return Err(TierError::Corrupt(format!(
            "record is {} bytes, shorter than the {}-byte header",
            raw.len(),
            RECORD_HEADER_BYTES
        )));
    }
    let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if magic != RECORD_MAGIC {
        return Err(TierError::Corrupt(format!(
            "record magic 0x{magic:08x} is not the cold-tier magic"
        )));
    }
    let ggml_type = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let len = u64::from_le_bytes([
        raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
    ]);
    let payload = &raw[RECORD_HEADER_BYTES..];
    let want = usize::try_from(len).unwrap_or(usize::MAX);
    if payload.len() != want {
        return Err(TierError::Corrupt(format!(
            "record header says {len} payload bytes, the blob holds {}",
            payload.len()
        )));
    }
    Ok(Record {
        ggml_type,
        bytes: payload.to_vec(),
    })
}

/// The little-endian encoding of engine words: a record is `words.len() · 8` bytes.
///
/// # Complexity
///
/// `O(words.len())` time and space.
#[must_use]
pub fn encode_words(words: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// The decode of [`encode_words`]: exactly `bytes.len() / 8` words, bit-for-bit.
///
/// # Errors
///
/// [`TierError::Corrupt`] when `bytes.len()` is not a multiple of eight — a truncated or extended
/// record is damage, never a partial read.
pub fn decode_words(bytes: &[u8]) -> Result<Vec<i64>, TierError> {
    let (words, tail) = bytes.as_chunks::<8>();
    if !tail.is_empty() {
        return Err(TierError::Corrupt(format!(
            "record is {} bytes, not a multiple of the 8-byte word",
            bytes.len()
        )));
    }
    Ok(words.iter().map(|w| i64::from_le_bytes(*w)).collect())
}

/// The SHA-256 hex digest of `bytes`, the value [`SsdStore::put`] seals against.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let mut hex = String::with_capacity(64);
    for b in h.finalize() {
        let _written = write!(hex, "{b:02x}");
    }
    hex
}

/// The expert and KV cold records of one face directory, over iotadb's blob face.
#[derive(Clone)]
pub struct SsdStore {
    blobs: iotadb::blob::BlobStore,
}

impl SsdStore {
    /// Open (creating if needed) the store under `<data_dir>/blob`, replaying the ref journal.
    ///
    /// # Errors
    ///
    /// [`TierError::Store`] when the directory or the journal refuses; [`TierError::Io`] when the
    /// single-writer lock is already held by another open of the same directory.
    pub fn open(data_dir: &Path) -> Result<SsdStore, TierError> {
        Ok(SsdStore {
            blobs: iotadb::blob::BlobStore::open(data_dir, iotadb::blob::DEFAULT_CHUNK_PARAMS)?,
        })
    }

    /// Seal an already-framed record (header included) under `name`.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for empty bytes (a zero-size blob cannot be read back —
    /// `read_range` refuses an empty range — so it is refused at the write); [`TierError::Store`]
    /// for a name outside `^[0-9A-Za-z_./:-]{1,200}$` or a refused upload.
    ///
    /// # Complexity
    ///
    /// `O(bytes.len())` time to hash; the chunk writes fsync as they complete.
    pub fn put_sealed(&self, name: &str, sealed: &[u8]) -> Result<(), TierError> {
        self.put_bytes(name, sealed)
    }

    /// Seal `bytes` under `name`, replacing any earlier copy. The name moves only after every
    /// chunk and the manifest are durable and the declared digest matches; the journal record is
    /// fsync'd before [`SsdStore::put_bytes`] returns, so a returned put survives a crash.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for empty bytes (a zero-size blob cannot be read back —
    /// `read_range` refuses an empty range — so it is refused at the write); [`TierError::Store`]
    /// for a name outside `^[0-9A-Za-z_./:-]{1,200}$` or a refused upload.
    ///
    /// # Complexity
    ///
    /// `O(bytes.len())` time to hash; the chunk writes fsync as they complete.
    pub fn put_bytes(&self, name: &str, bytes: &[u8]) -> Result<(), TierError> {
        if bytes.is_empty() {
            return Err(TierError::Geometry("an empty record seals nothing"));
        }
        let mut up = self.blobs.begin_upload(name, &sha256_hex(bytes))?;
        up.write(bytes)?;
        up.finish()?;
        Ok(())
    }

    /// Seal `words` under `name` as [`encode_words`] bytes.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for empty `words`; otherwise [`SsdStore::put_bytes`].
    ///
    /// # Complexity
    ///
    /// `O(words.len())` time and space to encode, then [`SsdStore::put_bytes`].
    pub fn put_words(&self, name: &str, words: &[i64]) -> Result<(), TierError> {
        let bytes = encode_words(words);
        self.put_bytes(name, &bytes)
    }

    /// The bytes of one stored record, or [`TierError::Missing`].
    ///
    /// # Errors
    ///
    /// [`TierError::Missing`] for an unstored name; [`TierError::Corrupt`] for a chunk that does
    /// not hash to its name; [`TierError::Store`] for a manifest or range refusal.
    ///
    /// # Complexity
    ///
    /// `O(size)` time and space: one chunk buffer at a time inside the store, one whole-record
    /// buffer here.
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, TierError> {
        let info = self.blobs.stat(name)?;
        let mut bytes = Vec::with_capacity(usize::try_from(info.size).unwrap_or(usize::MAX));
        let last = info.size - 1; // a stored blob is non-empty; `put_bytes` refuses empties
        self.blobs.read_range(name, 0, last, &mut |chunk| {
            bytes.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(bytes)
    }

    /// The bytes of one sealed record, header opened: the type and the payload, or
    /// [`TierError::Missing`].
    ///
    /// # Errors
    ///
    /// [`TierError::Missing`] for an unstored name; [`TierError::Corrupt`] for a chunk that does
    /// not hash to its name or a header that does not parse; [`TierError::Store`] for a manifest
    /// or range refusal.
    ///
    /// # Complexity
    ///
    /// `O(size)` time and space.
    pub fn read_record(&self, name: &str) -> Result<Record, TierError> {
        open_record(&self.read_bytes(name)?)
    }

    /// The words of one stored record: [`decode_words`] over [`SsdStore::read_bytes`].
    ///
    /// # Errors
    ///
    /// [`TierError::Corrupt`] for a record that is not whole 8-byte words; otherwise
    /// [`SsdStore::read_bytes`].
    ///
    /// # Complexity
    ///
    /// `O(size)` time and space.
    pub fn read_words(&self, name: &str) -> Result<Vec<i64>, TierError> {
        decode_words(&self.read_bytes(name)?)
    }

    /// The sealed byte size of `name`, `None` when absent. `O(1)` — a manifest lookup, no read.
    #[must_use]
    pub fn size(&self, name: &str) -> Option<u64> {
        self.blobs.stat(name).ok().map(|info| info.size)
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_words, encode_words, sha256_hex, SsdStore};
    use crate::engine::tier::test_util::{scratch, Lcg};
    use crate::engine::TierError;

    /// `i64` extremes plus palette words, to prove the LE roundtrip is bit-for-bit.
    fn sample_words(n: usize) -> Vec<i64> {
        let mut rng = Lcg(0xfeed);
        let mut words: Vec<i64> = (0..n)
            .map(|_| i64::try_from(rng.next() >> 16).expect("u64 fits i64"))
            .collect();
        words[0] = i64::MIN;
        words[1] = i64::MAX;
        words[2] = 0;
        words
    }

    #[test]
    fn words_roundtrip_is_bit_exact() {
        let dir = scratch("ssd-words");
        let store = SsdStore::open(&dir.0).expect("open");
        let words = sample_words(1_000);
        store.put_words("kv/0/0/7", &words).expect("put");
        let back = store.read_words("kv/0/0/7").expect("read");
        assert_eq!(back, words);
        assert_eq!(
            store.size("kv/0/0/7"),
            Some(u64::try_from(words.len()).expect("fits") * 8)
        );
    }

    #[test]
    fn bytes_roundtrip_across_chunks() {
        // 5 MiB: the blob chunker's max is 4 MiB, so the record spans several chunks.
        let dir = scratch("ssd-bytes");
        let store = SsdStore::open(&dir.0).expect("open");
        let mut rng = Lcg(0xbeef);
        let bytes: Vec<u8> = (0..5 * 1024 * 1024)
            .map(|_| u8::try_from(rng.next() >> 56).expect("u64 fits u8"))
            .collect();
        store.put_bytes("experts/1/2/gate", &bytes).expect("put");
        let back = store.read_bytes("experts/1/2/gate").expect("read");
        assert_eq!(back, bytes);
    }

    #[test]
    fn reopen_replays_the_journal() {
        let dir = scratch("ssd-reopen");
        let words = sample_words(512);
        {
            let store = SsdStore::open(&dir.0).expect("open");
            store.put_words("kv/2/1/0", &words).expect("put");
        }
        let reopened = SsdStore::open(&dir.0).expect("reopen");
        assert_eq!(reopened.read_words("kv/2/1/0").expect("read"), words);
    }

    #[test]
    fn missing_and_empty_refuse() {
        let dir = scratch("ssd-refuse");
        let store = SsdStore::open(&dir.0).expect("open");
        assert_eq!(store.read_words("kv/9/9/9"), Err(TierError::Missing));
        assert_eq!(store.size("kv/9/9/9"), None);
        assert_eq!(
            store.put_words("kv/9/9/9", &[]),
            Err(TierError::Geometry("an empty record seals nothing"))
        );
        assert_eq!(
            store.put_bytes("kv/9/9/9", &[]),
            Err(TierError::Geometry("an empty record seals nothing"))
        );
    }

    #[test]
    fn decode_refuses_partial_words() {
        let bytes = [0u8; 9];
        assert!(matches!(decode_words(&bytes), Err(TierError::Corrupt(_))));
        assert_eq!(decode_words(&encode_words(&[5, -5])), Ok(vec![5, -5]));
        assert_eq!(sha256_hex(&[1u8; 4]).len(), 64);
    }
}
