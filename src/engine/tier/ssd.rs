//! The cold-tier record store: content-addressed, fsync-sealed files under one data directory,
//! over `std::fs` and the in-tree [`crate::crypto::sha256`]. No dependency, no socket, no
//! listener — the default build's zero-dependency property holds with the feature on.
//!
//! [`SsdStore`] is the one place the tier touches the filesystem. A record is a little-endian
//! `i64` word array (Q32.32 engine words) or a packed-face payload; a put frames it (the
//! caller's sealed bytes), hashes, appends the 32-byte digest as a footer, fsyncs the file and
//! renames it into place, then fsyncs the directory — a returned put survives a crash, and a
//! crash mid-put leaves the previous file in force. A read verifies the whole file against its
//! footer before a byte is served — a corrupt read is a refusal, never silent bytes.
//!
//! # Domain
//!
//! - One file per record, named by the record name (`kv/2/1/0`, `experts/1/2/gate`). Names are
//!   validated at the write; a name outside `^[0-9A-Za-z_./:-]{1,200}$`, with a `..` component
//!   or an empty component, is refused.
//! - Single writer by contract: the tier's callers open one store per face directory and write
//!   from the publishing thread. Readers are concurrent; `read_bytes` takes no lock.
//! - The file length is `header + payload + 32`; [`SsdStore::size`] reports the sealed length
//!   (header + payload), the figure the byte receipts count. The footer is storage overhead.
//! - After a restart the store serves any file that hashes to its own footer; no journal replay
//!   is needed. A file left behind by a crashed put is a `.put-…tmp` leftover, never a record.

use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use crate::crypto::sha256::sha256;

use super::TierError;

/// The cold-tier record header: magic, the ggml type of the payload, the payload byte length.
/// The type is what the executing dequant path
/// ([`matvec_fixed`](crate::engine::ops::matvec::matvec_fixed)) consumes; the bytes stay in their
/// sealed precision until that call, so a record staged to RAM holds its cold size, not a
/// dequantized copy.
pub const RECORD_MAGIC: u32 = 0x4151_4552; // "AQER"

/// The byte length of the record header: magic, type id, payload length.
pub const RECORD_HEADER_BYTES: usize = 16;

/// The digest footer's length: the SHA-256 of the sealed bytes, appended by
/// [`SsdStore::put_bytes`] and verified on every read.
pub const RECORD_FOOTER_BYTES: usize = 32;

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
            "record header says {len} payload bytes, the file holds {}",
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

/// The SHA-256 hex digest of `bytes`, the value [`SsdStore::put_bytes`] seals against.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for b in sha256(bytes) {
        let _written = write!(hex, "{b:02x}");
    }
    hex
}

/// The expert and KV cold records of one face directory, one file per record.
#[derive(Clone)]
pub struct SsdStore {
    dir: PathBuf,
}

/// A name the record store refuses.
fn check_name(name: &str) -> Result<(), TierError> {
    let ok = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'/' | b':' | b'-');
    if name.is_empty() || name.len() > 200 || name.starts_with('/') {
        return Err(TierError::Geometry(
            "a record name is 1..=200 path bytes and never absolute",
        ));
    }
    if !name.bytes().all(ok) || name.split('/').any(|part| part.is_empty() || part == "..") {
        return Err(TierError::Geometry(
            "a record name holds only [0-9A-Za-z_./:-] and no empty or .. component",
        ));
    }
    Ok(())
}

/// The footer's expected position: `RECORD_HEADER_BYTES` were counted by the caller's framing.
fn sealed_len(file_len: u64) -> Option<u64> {
    file_len.checked_sub(u64::try_from(RECORD_FOOTER_BYTES).ok()?)
}

impl SsdStore {
    /// Open (creating if needed) the record directory under `<data_dir>/records`.
    ///
    /// # Errors
    ///
    /// [`TierError::Io`] when the directory cannot be created or read.
    pub fn open(data_dir: &Path) -> Result<SsdStore, TierError> {
        let dir = data_dir.join("records");
        std::fs::create_dir_all(&dir)
            .map_err(|e| TierError::Io(format!("{}: {e}", dir.display())))?;
        Ok(SsdStore { dir })
    }

    /// The file path of one record name.
    fn path(&self, name: &str) -> Result<PathBuf, TierError> {
        check_name(name)?;
        Ok(self.dir.join(name))
    }

    /// Seal an already-framed record (header included) under `name`.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for empty bytes (a zero-size record reads as damage, so it is
    /// refused at the write) or a refused name; [`TierError::Io`] when the file, the fsync or
    /// the rename refuses.
    ///
    /// # Complexity
    ///
    /// `O(bytes.len())` time to hash; the file fsyncs before the rename and the directory after.
    pub fn put_sealed(&self, name: &str, sealed: &[u8]) -> Result<(), TierError> {
        self.put_bytes(name, sealed)
    }

    /// Seal `bytes` under `name`, replacing any earlier copy. The bytes are hashed, the digest is
    /// appended as a footer, the file fsyncs under a temporary name and renames into place, and
    /// the directory fsyncs — a returned put survives a crash, and a crash mid-put leaves the
    /// previous file in force.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for empty bytes or a refused name; [`TierError::Io`] when the
    /// filesystem refuses.
    ///
    /// # Complexity
    ///
    /// `O(bytes.len())` time and space to hash and write.
    pub fn put_bytes(&self, name: &str, bytes: &[u8]) -> Result<(), TierError> {
        if bytes.is_empty() {
            return Err(TierError::Geometry("an empty record seals nothing"));
        }
        let path = self.path(name)?;
        let mut raw = Vec::with_capacity(bytes.len() + RECORD_FOOTER_BYTES);
        raw.extend_from_slice(bytes);
        raw.extend_from_slice(&sha256(bytes));
        let tmp = self.dir.join(format!(
            ".put-{}-{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0_u64, |d| u64::try_from(d.as_nanos()).unwrap_or(0))
        ));
        std::fs::write(&tmp, &raw).map_err(|e| TierError::Io(format!("{}: {e}", tmp.display())))?;
        let synced = std::fs::File::open(&tmp)
            .and_then(|f| f.sync_all())
            .map_err(|e| TierError::Io(format!("{}: {e}", tmp.display())));
        if let Err(e) = synced {
            let _removed = std::fs::remove_file(&tmp);
            return Err(e);
        }
        // The record name is a nested path (`kv/2/1/0`); its parent directories are part of the
        // write.
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| TierError::Io(format!("{}: {e}", parent.display())))?;
        }
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _removed = std::fs::remove_file(&tmp);
            return Err(TierError::Io(format!("{}: {e}", path.display())));
        }
        // The directory entry itself must be durable before the put returns.
        std::fs::File::open(&self.dir)
            .and_then(|d| d.sync_all())
            .map_err(|e| TierError::Io(format!("{}: {e}", self.dir.display())))?;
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

    /// The bytes of one stored record, footer-verified, or [`TierError::Missing`].
    ///
    /// # Errors
    ///
    /// [`TierError::Missing`] for an unstored name; [`TierError::Corrupt`] when the file does not
    /// hash to its own footer or is shorter than the footer; [`TierError::Io`] when the read
    /// refuses.
    ///
    /// # Complexity
    ///
    /// `O(size)` time and space.
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, TierError> {
        let path = self.path(name)?;
        let raw = std::fs::read(&path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => TierError::Missing,
            _ => TierError::Io(format!("{}: {e}", path.display())),
        })?;
        let split = raw.len().checked_sub(RECORD_FOOTER_BYTES).ok_or_else(|| {
            TierError::Corrupt(format!(
                "{} is {} bytes, shorter than the {}-byte digest footer",
                name,
                raw.len(),
                RECORD_FOOTER_BYTES
            ))
        })?;
        let (sealed, footer) = raw.split_at(split);
        if sha256(sealed) != footer {
            return Err(TierError::Corrupt(format!(
                "{name} does not hash to its own digest footer"
            )));
        }
        Ok(sealed.to_vec())
    }

    /// The 16-byte sealed header of one record: the type id and the payload length, without
    /// reading the payload. The weight-0 skip path validates geometry from this and
    /// [`SsdStore::size`], so a skipped expert is never staged.
    ///
    /// # Errors
    ///
    /// [`TierError::Missing`] for an unstored name; [`TierError::Corrupt`] for a file shorter
    /// than the header; [`TierError::Io`] when the read refuses.
    ///
    /// # Complexity
    ///
    /// `O(1)` — one [`RECORD_HEADER_BYTES`]-byte read.
    pub fn read_header(&self, name: &str) -> Result<[u8; RECORD_HEADER_BYTES], TierError> {
        let path = self.path(name)?;
        let mut head = [0u8; RECORD_HEADER_BYTES];
        std::fs::File::open(&path)
            .and_then(|mut f| f.read_exact(&mut head))
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => TierError::Missing,
                std::io::ErrorKind::UnexpectedEof => TierError::Corrupt(format!(
                    "{name} is shorter than the {RECORD_HEADER_BYTES}-byte record header"
                )),
                _ => TierError::Io(format!("{}: {e}", path.display())),
            })?;
        Ok(head)
    }

    /// The bytes of one sealed record, header opened: the type and the payload, or
    /// [`TierError::Missing`].
    ///
    /// # Errors
    ///
    /// [`TierError::Missing`] for an unstored name; [`TierError::Corrupt`] for a footer mismatch
    /// or a header that does not parse; [`TierError::Io`] when the read refuses.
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

    /// The sealed byte size of `name` (header + payload, the digest footer excluded), `None`
    /// when absent. `O(1)` — a metadata read, no content.
    #[must_use]
    pub fn size(&self, name: &str) -> Option<u64> {
        let path = self.path(name).ok()?;
        let len = std::fs::metadata(path).ok()?.len();
        sealed_len(len)
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_words, encode_words, open_record, seal_record, sha256_hex, SsdStore};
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
    fn bytes_roundtrip_multi_megabyte() {
        // 5 MiB of pseudo-random bytes: the read verifies the whole digest.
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
    fn reopen_serves_the_directory() {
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
    fn a_flipped_byte_refuses_the_read() {
        let dir = scratch("ssd-corrupt");
        let store = SsdStore::open(&dir.0).expect("open");
        let words = sample_words(64);
        store.put_words("kv/0/0/1", &words).expect("put");
        // Damage one payload byte under the store's own feet.
        let path = dir.0.join("records/kv/0/0/1");
        let mut raw = std::fs::read(&path).expect("file");
        let last = raw.len() - 1;
        raw[0] ^= 0xff;
        let _kept = last;
        std::fs::write(&path, &raw).expect("rewrite");
        assert!(matches!(
            store.read_words("kv/0/0/1"),
            Err(TierError::Corrupt(_))
        ));
        // A truncated footer is damage too, never a partial read.
        std::fs::write(&path, &raw[..raw.len() - 8]).expect("truncate");
        assert!(matches!(
            store.read_words("kv/0/0/1"),
            Err(TierError::Corrupt(_))
        ));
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
    fn record_names_refuse_outside_the_contract() {
        let dir = scratch("ssd-names");
        let store = SsdStore::open(&dir.0).expect("open");
        for name in [
            "",
            "/abs",
            "a/../b",
            "a//b",
            "a b",
            "a\\b",
            &"x".repeat(201),
        ] {
            assert!(
                store.put_words(name, &[1]).is_err(),
                "name {name:?} must refuse"
            );
        }
        assert!(store.put_words("a/b_c:d-e.f", &[1]).is_ok());
    }

    #[test]
    fn decode_refuses_partial_words() {
        let bytes = [0u8; 9];
        assert!(matches!(decode_words(&bytes), Err(TierError::Corrupt(_))));
        assert_eq!(decode_words(&encode_words(&[5, -5])), Ok(vec![5, -5]));
        assert_eq!(sha256_hex(&[1u8; 4]).len(), 64);
        let sealed = seal_record(0, &[1, 2, 3]);
        assert_eq!(open_record(&sealed).expect("open").bytes, vec![1, 2, 3]);
    }
}
