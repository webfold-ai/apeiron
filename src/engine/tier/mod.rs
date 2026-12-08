//! The SSD cold tier (feature `iotadb`): the `MoE` expert cold store and the KV block store backed
//! by iotadb's file-only blob face.
//!
//! The tier model and the paper mapping are in `docs/design/moe-ssd-tier.md`. In one paragraph:
//! every published expert and every sealed KV block lives as a content-addressed, fsync-sealed
//! iotadb blob under a data directory; RAM holds a byte-budgeted staging cache; the decode thread's
//! routing decisions (`route_topk`, `gate_weights`, the proved kernels in
//! [`crate::engine::ops::moe`]) drive which records stage next, and the selection of one layer
//! prefetches the next. The executing path is file-only — no socket, no listener, no client — so
//! the engine's no-network property on the inference path holds with the feature on.
//!
//! The proved bodies are called, never edited: the tier composes
//! [`matvec_fixed`](crate::engine::ops::matvec::matvec_fixed),
//! [`route_topk`](crate::engine::ops::moe::route_topk),
//! [`gate_weights`](crate::engine::ops::moe::gate_weights) and
//! [`ffn_fixed`](crate::engine::ops::ffn::ffn_fixed) exactly as
//! [`moe_ffn_fixed`](crate::engine::ops::moe::moe_ffn_fixed) does, so the Charon/Aeneas extraction
//! unit (default features; this module is `#[cfg(feature = "iotadb")]`) is unchanged.

pub mod experts;
pub mod kv;
pub mod quant;
pub mod ssd;
#[cfg(test)]
pub(crate) mod validation;

pub use experts::{ExpertGeometry, ExpertTier, Predictor, StagedExpert, TierStatsSnapshot};
pub use kv::{KvRecord, SsdKvTier};
pub use ssd::{decode_words, encode_words, open_record, seal_record, Record, SsdStore};

use std::fmt;

/// A refused cold-tier operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TierError {
    /// A zero or oversized geometry: a layer, expert, kv-head, block or field outside the record
    /// layout, or rows that are not a whole number of `head_dim` rows.
    Geometry(&'static str),
    /// No record is stored under that name. Reported, never substituted.
    Missing,
    /// A stored record failed a decode or a digest check. The store's own chunk re-verification
    /// runs under this variant too.
    Corrupt(String),
    /// The data directory or the journal refused an I/O step.
    Io(String),
    /// The router kernels refused: a [`MoeError`](crate::engine::ops::moe::MoeError) from
    /// [`moe_ffn_fixed`]'s first half.
    Moe(crate::engine::ops::moe::MoeError),
    /// An expert or the shared FFN refused through
    /// [`FfnError`](crate::engine::ops::ffn::FfnError).
    Ffn(crate::engine::ops::ffn::FfnError),
    /// The iotadb blob store refused an upload, a stat or a range read.
    Store(String),
}

impl fmt::Display for TierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TierError::Geometry(why) => write!(f, "cold-tier geometry refusal: {why}"),
            TierError::Missing => write!(f, "no cold-tier record under that name"),
            TierError::Corrupt(why) => write!(f, "cold-tier record corrupt: {why}"),
            TierError::Io(why) => write!(f, "cold-tier io: {why}"),
            TierError::Moe(e) => write!(f, "cold-tier router step: {e:?}"),
            TierError::Ffn(e) => write!(f, "cold-tier expert FFN: {e:?}"),
            TierError::Store(why) => write!(f, "cold-tier store: {why}"),
        }
    }
}

impl std::error::Error for TierError {}

impl From<std::io::Error> for TierError {
    fn from(e: std::io::Error) -> Self {
        TierError::Io(e.to_string())
    }
}

impl From<iotadb::blob::BlobError> for TierError {
    fn from(e: iotadb::blob::BlobError) -> Self {
        match e {
            iotadb::blob::BlobError::NotFound => TierError::Missing,
            other => TierError::Store(other.to_string()),
        }
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    //! Scratch directories and deterministic fixtures shared by the tier's unit tests.

    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// The small exact f16 values the fixtures draw from: `0`, `±0.125`, `±0.25`, `±0.5`, `±1`,
    /// `±2`. Values this small keep the expert `SiLU` arguments inside its exact window, the same
    /// palette the `moe.rs` tests use.
    pub const PALETTE: [u16; 11] = [
        0x0000, 0x3000, 0xB000, 0x3400, 0xB400, 0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000,
    ];

    /// A scratch directory under the system temp root, removed on drop.
    pub struct ScratchDir(pub PathBuf);

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _removed = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A unique scratch directory for one test.
    #[must_use]
    pub fn scratch(tag: &str) -> ScratchDir {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0_u64, |d| u64::try_from(d.as_nanos()).unwrap_or(0));
        let path =
            std::env::temp_dir().join(format!("apeiron-tier-{tag}-{}-{nanos}", std::process::id()));
        ScratchDir(path)
    }

    /// Deterministic pseudo-random `u64` (Knuth's LCG), test-only.
    #[derive(Debug)]
    pub struct Lcg(pub u64);

    impl Lcg {
        /// The next state word.
        pub fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        /// One palette f16 bit pattern.
        pub fn pick_bits(&mut self) -> u16 {
            PALETTE[usize::try_from(self.next() % 11).expect("index < 11")]
        }
    }

    /// A row-major `F16` payload of `n_words` palette values, little-endian.
    #[must_use]
    pub fn f16_payload(n_words: usize, seed: u64) -> Vec<u8> {
        let mut rng = Lcg(seed);
        let mut out = Vec::with_capacity(n_words * 2);
        for _ in 0..n_words {
            out.extend_from_slice(&rng.pick_bits().to_le_bytes());
        }
        out
    }

    /// `n` Q32.32 activations of palette magnitude, exactly representable.
    #[must_use]
    pub fn x_vector(n: usize, seed: u64) -> Vec<i64> {
        let mut rng = Lcg(seed);
        (0..n)
            .map(|_| crate::engine::f16_to_fixed(rng.pick_bits()).expect("palette f16 is finite"))
            .collect()
    }
}
