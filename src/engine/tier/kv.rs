//! The KV block tier: sealed block rows held on iotadb's blob face, outside the dense `KvState`
//! plane and outside the RAM [`ColdStore`](crate::engine::step::cold_store::ColdStore) table.
//!
//! One record per `(layer, kv-head, block)` holds the block's key rows followed by its value rows,
//! `2 · rows · head_dim` Q32.32 words — the record layout of `ColdStore`, sealed instead as a
//! content-addressed, fsync-sealed blob under `kv/<layer>/<kv-head>/<block>`. `put` validates the
//! geometry exactly as `ColdStore::put` does and replaces on re-put; `gather` returns the rows
//! bit-for-bit or refuses — a block the tier does not hold is a refusal, never a read of the plane
//! the rows came from.
//!
//! Two differences from `ColdStore` are the point of the tier, and they are stated, not hidden:
//! the authority is the SSD copy, not a resident table, and `gather` returns owned rows — the
//! bytes arrive from a chunk read, so there is no borrowed view of a resident buffer. A
//! position-budgeted cache serves repeated gathers; the budget is a byte count, reported by
//! [`SsdKvTier::cached_bytes`], never summed into the payload claim.
//!
//! # After a restart
//!
//! The blobs and the ref journal survive the process, so `gather` works from the manifest alone.
//! The counters ([`SsdKvTier::blocks`], [`SsdKvTier::positions`]) count the session's own puts and
//! read as zero on a fresh open even when blocks exist on disk; the authoritative existence test
//! is `gather` or [`SsdStore::size`](super::SsdStore::size), not the counter.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use super::{SsdStore, TierError};

/// Bits per packed key field: `layer`, `kv_head` and `block` each below `2^21`, the same packing
/// contract as `ColdStore`.
const KEY_FIELD_BITS: u32 = 21;

/// The largest value a packed key field admits.
const KEY_FIELD_MASK: usize = (1 << KEY_FIELD_BITS) - 1;

/// One gathered block: the key rows then the value rows, each `head_dim` wide, in position order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvRecord {
    /// The block's key rows, `rows · head_dim` Q32.32 words.
    pub k: Vec<i64>,
    /// The block's value rows, `rows · head_dim` Q32.32 words.
    pub v: Vec<i64>,
}

impl KvRecord {
    /// Payload words of this record: K plane plus V plane.
    #[must_use]
    pub fn words(&self) -> usize {
        self.k.len() + self.v.len()
    }
}

/// The block cache: an LRU over `(layer, kv-head, block)`, byte-budgeted by record size.
#[derive(Debug)]
struct KvCache {
    map: HashMap<(usize, usize, usize), Arc<KvRecord>>,
    lru: VecDeque<(usize, usize, usize)>,
    bytes: usize,
    budget: usize,
}

impl KvCache {
    fn touch(&mut self, key: (usize, usize, usize)) {
        if let Some(at) = self.lru.iter().position(|&k| k == key) {
            self.lru.remove(at);
        }
        self.lru.push_back(key);
    }

    fn insert(&mut self, key: (usize, usize, usize), record: Arc<KvRecord>, evictions: &mut u64) {
        let fresh = record.k.len() * 8 + record.v.len() * 8;
        if let Some(old) = self.map.remove(&key) {
            self.bytes -= (old.k.len() + old.v.len()) * 8;
        }
        self.lru.retain(|&k| k != key);
        while self.bytes + fresh > self.budget {
            let Some(victim) = self.lru.pop_front() else {
                break;
            };
            if let Some(old) = self.map.remove(&victim) {
                self.bytes -= (old.k.len() + old.v.len()) * 8;
                *evictions += 1;
            }
        }
        self.bytes += fresh;
        self.lru.push_back(key);
        self.map.insert(key, record);
    }
}

/// The session's stored-block index: rows per sealed key, updated by [`SsdKvTier::put`]. It counts
/// this session's puts; the disk's own contents are the authority after a restart.
#[derive(Debug, Default)]
struct KvMeta {
    rows_of: HashMap<(usize, usize, usize), usize>,
    evictions: u64,
}

/// Sealed KV block rows on iotadb's blob face.
pub struct SsdKvTier {
    store: SsdStore,
    block: usize,
    head_dim: usize,
    cache: Mutex<KvCache>,
    meta: Mutex<KvMeta>,
}

impl SsdKvTier {
    /// A tier of `block`-position records of `head_dim`-wide Q32.32 rows over `data_dir`, caching
    /// at most `budget_bytes` of decoded records.
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] for a zero geometry or budget; [`TierError::Store`] or
    /// [`TierError::Io`] when the data directory or its journal refuses.
    pub fn open(
        data_dir: &Path,
        block: usize,
        head_dim: usize,
        budget_bytes: usize,
    ) -> Result<SsdKvTier, TierError> {
        if block == 0 || head_dim == 0 || budget_bytes == 0 {
            return Err(TierError::Geometry(
                "block, head_dim and the cache budget are non-zero",
            ));
        }
        Ok(SsdKvTier {
            store: SsdStore::open(data_dir)?,
            block,
            head_dim,
            cache: Mutex::new(KvCache {
                map: HashMap::new(),
                lru: VecDeque::new(),
                bytes: 0,
                budget: budget_bytes,
            }),
            meta: Mutex::new(KvMeta::default()),
        })
    }

    /// The block width, positions per full block.
    #[must_use]
    pub fn block(&self) -> usize {
        self.block
    }

    /// The row width, Q32.32 words per plane per position.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Store one block's key and value rows, replacing any earlier copy and priming the cache.
    ///
    /// `k` and `v` are the block's rows in position order, each `head_dim` wide; a final partial
    /// block may be stored (`rows ≤ block`).
    ///
    /// # Errors
    ///
    /// [`TierError::Geometry`] when `k` and `v` differ in length, are not a whole number of
    /// `head_dim` rows, are empty, exceed the block width, or a key field is at or above `2^21`;
    /// [`TierError::Store`] for a refused upload.
    ///
    /// # Complexity
    ///
    /// `O(rows · head_dim)` time and space to encode, plus the blob face's fsync-per-chunk seal.
    pub fn put(
        &self,
        layer: usize,
        kv_head: usize,
        block: usize,
        k: &[i64],
        v: &[i64],
    ) -> Result<(), TierError> {
        if k.len() != v.len() || !k.len().is_multiple_of(self.head_dim) {
            return Err(TierError::Geometry(
                "k and v must agree and be a whole number of head_dim rows",
            ));
        }
        let rows = k.len() / self.head_dim;
        if rows == 0 || rows > self.block {
            return Err(TierError::Geometry("rows must be in 1..=block"));
        }
        if layer > KEY_FIELD_MASK || kv_head > KEY_FIELD_MASK || block > KEY_FIELD_MASK {
            return Err(TierError::Geometry("a packed key field exceeds 2^21 - 1"));
        }
        self.store
            .put_words(&block_name(layer, kv_head, block), &record_words(k, v))?;
        let record = Arc::new(KvRecord {
            k: k.to_vec(),
            v: v.to_vec(),
        });
        let key = (layer, kv_head, block);
        let mut meta = self.lock_meta();
        {
            let mut cache = self.lock_cache();
            cache.insert(key, record, &mut meta.evictions);
        }
        meta.rows_of.insert(key, rows);
        Ok(())
    }

    /// The `(key rows, value rows)` of one stored block, or [`TierError::Missing`].
    ///
    /// There is no dense-plane fallback: an unsealed block is an error, not a read of the plane
    /// the rows were moved out of. The rows are owned: they arrive from a chunk read or the cache,
    /// not from a resident table.
    ///
    /// # Errors
    ///
    /// [`TierError::Missing`] for an unstored block; [`TierError::Geometry`] for a key outside the
    /// packed range; [`TierError::Corrupt`] for a stored record that is not two whole planes;
    /// [`TierError::Store`] for a refused read.
    ///
    /// # Complexity
    ///
    /// `O(1)` probe on a cache hit, `O(rows · head_dim)` on a read.
    pub fn gather(
        &self,
        layer: usize,
        kv_head: usize,
        block: usize,
    ) -> Result<KvRecord, TierError> {
        if layer > KEY_FIELD_MASK || kv_head > KEY_FIELD_MASK || block > KEY_FIELD_MASK {
            return Err(TierError::Geometry("a packed key field exceeds 2^21 - 1"));
        }
        {
            let mut cache = self.lock_cache();
            if let Some(hit) = cache.map.get(&(layer, kv_head, block)).cloned() {
                cache.touch((layer, kv_head, block));
                return Ok((*hit).clone());
            }
        }
        let words = self.store.read_words(&block_name(layer, kv_head, block))?;
        let plane = words.len() / 2;
        if words.len() != plane * 2 || plane % self.head_dim != 0 {
            return Err(TierError::Corrupt(
                "record is not two whole head_dim-wide planes".to_string(),
            ));
        }
        let record = KvRecord {
            k: words[..plane].to_vec(),
            v: words[plane..].to_vec(),
        };
        let key = (layer, kv_head, block);
        let mut meta = self.lock_meta();
        let mut cache = self.lock_cache();
        cache.insert(key, Arc::new(record.clone()), &mut meta.evictions);
        Ok(record)
    }

    /// The records of exactly `blocks`, in that order: one record per named block, no substitution
    /// and no silent skip. A block the tier does not hold refuses the whole read.
    ///
    /// # Errors
    ///
    /// The first refusal of [`SsdKvTier::gather`], identically.
    ///
    /// # Complexity
    ///
    /// `O(blocks.len())` probes or reads.
    pub fn gather_many(
        &self,
        layer: usize,
        kv_head: usize,
        blocks: &[usize],
    ) -> Result<Vec<KvRecord>, TierError> {
        let mut out = Vec::with_capacity(blocks.len());
        for &block in blocks {
            out.push(self.gather(layer, kv_head, block)?);
        }
        Ok(out)
    }

    /// Blocks this session sealed. `0` on a fresh open of a directory that already holds blocks —
    /// the module docs state the after-a-restart contract.
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.lock_meta().rows_of.len()
    }

    /// Stored positions, summed over the distinct blocks this session put.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.lock_meta().rows_of.values().sum()
    }

    /// Payload bytes this session's puts represent, `positions · 2 · head_dim · 8`: `O(tokens)`,
    /// living on the SSD, not in this process.
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.positions() * self.bytes_per_position()
    }

    /// Payload bytes one stored position costs on one `(layer, kv-head)` plane: `2 · head_dim · 8`
    /// for K and V together.
    #[must_use]
    pub fn bytes_per_position(&self) -> usize {
        2 * self.head_dim * core::mem::size_of::<i64>()
    }

    /// Cached decoded records.
    #[must_use]
    pub fn cached_blocks(&self) -> usize {
        self.lock_cache().map.len()
    }

    /// Cached payload bytes.
    #[must_use]
    pub fn cached_bytes(&self) -> usize {
        self.lock_cache().bytes
    }

    /// Cache evictions this session.
    #[must_use]
    pub fn evictions(&self) -> u64 {
        self.lock_meta().evictions
    }

    fn lock_cache(&self) -> MutexGuard<'_, KvCache> {
        match self.cache.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn lock_meta(&self) -> MutexGuard<'_, KvMeta> {
        match self.meta.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// One record's words: the key rows followed by the value rows, the `ColdStore` layout.
fn record_words(k: &[i64], v: &[i64]) -> Vec<i64> {
    let mut out = Vec::with_capacity(k.len() + v.len());
    out.extend_from_slice(k);
    out.extend_from_slice(v);
    out
}

/// The blob name of one `(layer, kv-head, block)` record.
fn block_name(layer: usize, kv_head: usize, block: usize) -> String {
    format!("kv/{layer}/{kv_head}/{block}")
}

#[cfg(test)]
mod tests {
    use super::{record_words, SsdKvTier};
    use crate::engine::tier::test_util::{scratch, Lcg};
    use crate::engine::TierError;

    const BLOCK: usize = 8;
    const HEAD_DIM: usize = 4;

    fn fresh(tag: &str) -> (crate::engine::tier::test_util::ScratchDir, SsdKvTier) {
        let dir = scratch(tag);
        let tier = SsdKvTier::open(&dir.0, BLOCK, HEAD_DIM, 64 * 1024).expect("open");
        (dir, tier)
    }

    /// Deterministic row words, with the extremes planted.
    fn row_words(rows: usize, seed: u64) -> Vec<i64> {
        let mut rng = Lcg(seed);
        let mut words: Vec<i64> = (0..rows * HEAD_DIM)
            .map(|_| i64::try_from(rng.next() >> 24).expect("u64 fits i64"))
            .collect();
        if !words.is_empty() {
            let last = words.len() - 1;
            words[0] = i64::MIN;
            words[last] = i64::MAX;
        }
        words
    }

    #[test]
    fn put_gather_roundtrip_is_bit_exact() {
        let (_dir, tier) = fresh("kv-roundtrip");
        let k = row_words(8, 1);
        let v = row_words(8, 2);
        tier.put(3, 1, 5, &k, &v).expect("put");
        let record = tier.gather(3, 1, 5).expect("gather");
        assert_eq!(record.k, k);
        assert_eq!(record.v, v);
        assert_eq!(tier.blocks(), 1);
        assert_eq!(tier.positions(), 8);
        assert_eq!(tier.payload_bytes(), 8 * tier.bytes_per_position());
        assert_eq!(tier.bytes_per_position(), 2 * HEAD_DIM * 8);
    }

    #[test]
    fn partial_block_roundtrips() {
        let (_dir, tier) = fresh("kv-partial");
        let k = row_words(3, 3);
        let v = row_words(3, 4);
        tier.put(0, 0, 7, &k, &v).expect("put");
        let record = tier.gather(0, 0, 7).expect("gather");
        assert_eq!(record.k, k);
        assert_eq!(record.v, v);
    }

    #[test]
    fn re_put_replaces_the_rows() {
        let (_dir, tier) = fresh("kv-replace");
        tier.put(1, 0, 2, &row_words(4, 5), &row_words(4, 6))
            .expect("put");
        let fresh_k = row_words(4, 7);
        let fresh_v = row_words(4, 8);
        tier.put(1, 0, 2, &fresh_k, &fresh_v).expect("re-put");
        let record = tier.gather(1, 0, 2).expect("gather");
        assert_eq!(record.k, fresh_k);
        assert_eq!(record.v, fresh_v);
        assert_eq!(tier.blocks(), 1);
    }

    #[test]
    fn missing_refuses_gather_and_gather_many() {
        let (_dir, tier) = fresh("kv-missing");
        tier.put(0, 0, 0, &row_words(2, 9), &row_words(2, 10))
            .expect("put");
        assert_eq!(tier.gather(0, 0, 1), Err(TierError::Missing));
        // All-or-refuse: a list with one missing block refuses whole.
        let many = tier.gather_many(0, 0, &[0, 1, 2]);
        assert_eq!(many.unwrap_err(), TierError::Missing);
        let ok = tier.gather_many(0, 0, &[0]).expect("one block");
        assert_eq!(ok.len(), 1);
    }

    #[test]
    fn geometry_refuses() {
        let (_dir, tier) = fresh("kv-geometry");
        let ok = row_words(2, 11);
        // k and v disagree
        assert!(tier.put(0, 0, 0, &ok, &row_words(4, 12)).is_err());
        // not whole rows
        assert!(tier
            .put(0, 0, 0, &row_words(2, 13)[..7], &row_words(2, 13)[..7])
            .is_err());
        // zero rows
        assert!(tier.put(0, 0, 0, &[], &[]).is_err());
        // rows exceed the block width
        assert!(tier
            .put(0, 0, 0, &row_words(9, 14), &row_words(9, 15))
            .is_err());
        // a key field at the packed limit
        assert!(tier.put(1 << 21, 0, 0, &ok, &ok).is_err());
        assert!(tier.gather(0, 1 << 21, 0).is_err());
        // zero geometry at open
        assert!(SsdKvTier::open(&scratch("kv-zero").0, 0, HEAD_DIM, 1024).is_err());
    }

    #[test]
    fn reopen_serves_from_the_disk_and_counters_restart() {
        let dir = scratch("kv-reopen");
        let k = row_words(8, 16);
        let v = row_words(8, 17);
        {
            let tier = SsdKvTier::open(&dir.0, BLOCK, HEAD_DIM, 64 * 1024).expect("open");
            tier.put(2, 1, 3, &k, &v).expect("put");
            assert_eq!(tier.blocks(), 1);
        }
        let reopened = SsdKvTier::open(&dir.0, BLOCK, HEAD_DIM, 64 * 1024).expect("reopen");
        let record = reopened.gather(2, 1, 3).expect("gather from disk");
        assert_eq!(record.k, k);
        assert_eq!(record.v, v);
        // The module docs' after-a-restart contract: the counters count this session's puts.
        assert_eq!(reopened.blocks(), 0);
        assert_eq!(reopened.positions(), 0);
    }

    #[test]
    fn cache_hits_and_eviction() {
        let dir = scratch("kv-cache");
        // Budget exactly one record: 2 planes · 4 rows · 4 words · 8 B = 256 B.
        let tier = SsdKvTier::open(&dir.0, BLOCK, HEAD_DIM, 256).expect("open");
        tier.put(0, 0, 0, &row_words(4, 18), &row_words(4, 19))
            .expect("put");
        tier.put(0, 0, 1, &row_words(4, 20), &row_words(4, 21))
            .expect("put");
        tier.gather(0, 0, 0).expect("gather 0");
        assert_eq!(tier.cached_blocks(), 1);
        tier.gather(0, 0, 1).expect("gather 1");
        assert!(tier.evictions() >= 1);
        assert!(tier.cached_bytes() <= 256);
        // Second gather of a cached block hits, and the rows are identical.
        let again = tier.gather(0, 0, 1).expect("gather cached");
        assert_eq!(again.k, row_words(4, 20));
        assert_eq!(tier.cached_blocks(), 1);
    }

    #[test]
    fn record_words_is_k_then_v() {
        assert_eq!(record_words(&[1, 2], &[3, 4, 5]), vec![1, 2, 3, 4, 5]);
    }
}
