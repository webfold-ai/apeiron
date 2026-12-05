#![warn(missing_docs)]
#![warn(clippy::allow_attributes_without_reason)]

//! The two-slot algebra `R[x]/(x^2 - sigma)`, the growable tables built on it, and an integer
//! inference engine.
//!
//! [`Cell`] is the algebra: a pair over a ring with multiplication and norm form, and `Sigma`
//! selecting the elliptic, parabolic or hyperbolic face. The `Cell<i64>` word bodies are extracted
//! to Lean and refined to the canonical definitions (`proof/`). [`freq`] holds the executed tables
//! (`Table`, `CoordMap`, `FreqMap`); they are tested, and their refinement to the canonical
//! `Apeiron.Table` is open.
//!
//! | area | modules |
//! |---|---|
//! | algebra | `cell`, `scalar`, `numeric`, `kepler`, `carrier`, `exchange` |
//! | finite state | `stream`, `streams` |
//! | count fold | `count_fold`, `count_stream`, `token_bank`, `token_kn`, `doc_cache`, `match_head`, `session` |
//! | addressing and tables | `coord`, `fold`, `freq`, `table`, `keystore`, `merge`, `pepper` |
//! | engine | `format` (GGUF, quant unpacking, BPE), `engine`, `attn_cut`, `learn` |
//! | GPU | `simt`, `simt_nn`, `spirv`, `gpu` (feature `gpu`) |
//! | policy | `policy` |
//! | unaudited crypto | `aes`, `chacha`, `crypto`, `sha256` |
//!
//! `learn`, `attn_cut`, `carrier`, `exchange` and `kepler` are experiments: tested, with no
//! stability promise.
//!
//! # Features
//!
//! The default `full` build is every module. A consumer that needs one component turns the default
//! off and names it; the minimal build has no crate dependencies:
//!
//! ```toml
//! apeiron = { path = "../apeiron", default-features = false, features = ["hashtrinity"] }
//! ```
//!
//! | feature | modules | dependencies |
//! |---|---|---|
//! | `algebra` | `scalar`, `cell` | none |
//! | `hashtrinity` | `algebra` plus the hashtrinity `freq` face (`Table`, `CoordMap`, `FreqMap`) | none |
//! | `table` | `algebra` plus the flat/spill `table`, `coord`, `fold`, `keystore`, `merge`, `pepper`, `map::count` | none |
//! | `hash` | `hashtrinity` and `table` | none |
//! | `count` | `hashtrinity` plus the count folds, streams, token bank, caches and session | none |
//! | `crypto` | `crypto` | none |
//! | `experiments` | `algebra` plus `attn_cut`, `carrier`, `exchange`, `kepler`, `policy` | none |
//! | `engine` | `hash` plus `format`, `engine`, `learn`, `numeric`, the SPIR-V builders | `libc` on Linux |
//! | `gpu` | `engine` plus the Vulkan runtime | none |
//! | `derive` | the `Coord`/`Packed` derives | `syn`, `quote`, `proc-macro2` (build) |

#[cfg(feature = "experiments")]
pub mod attn_cut;
#[cfg(feature = "experiments")]
pub mod carrier;
#[cfg(feature = "algebra")]
pub mod cell;
#[cfg(feature = "count")]
pub mod class_read;
#[cfg(feature = "count")]
pub mod count_fold;
#[cfg(feature = "count")]
pub mod count_stream;
/// AES-128, ChaCha20-Poly1305, SHA-3/SHAKE and SHA-256. Unaudited; see each module.
#[cfg(feature = "crypto")]
pub mod crypto;
#[cfg(feature = "count")]
pub mod doc_cache;
#[cfg(feature = "engine")]
pub mod engine;
#[cfg(feature = "experiments")]
pub mod exchange;
#[cfg(feature = "engine")]
pub mod format;
/// The GPU stack: the SPIR-V kernel builders (`simt`, `nn`), the SPIR-V fragment checker
/// (`spirv`), and behind the `gpu` feature the Vulkan runtime and the decode path.
#[cfg(feature = "engine")]
pub mod gpu;
#[cfg(feature = "experiments")]
pub mod kepler;
/// Training, finetuning and quantization.
#[cfg(feature = "engine")]
pub mod learn;
/// Every `K -> V` map in the crate and the key addressing it rests on.
#[cfg(any(feature = "hashtrinity", feature = "table"))]
pub mod map;
#[cfg(feature = "count")]
pub mod match_head;
#[cfg(feature = "engine")]
pub mod numeric;
#[cfg(feature = "count")]
pub mod phase;
#[cfg(feature = "experiments")]
pub mod policy;
#[cfg(feature = "algebra")]
pub mod scalar;
#[cfg(feature = "count")]
pub mod session;
/// The trichotomy streaming states: the finite-state units over [`cell`].
#[cfg(feature = "count")]
pub mod stream;
/// Many [`stream`] states addressed by key, indexed by the hashtrinity table.
#[cfg(feature = "count")]
pub mod streams;
#[cfg(feature = "count")]
pub mod token_bank;
#[cfg(feature = "count")]
pub mod token_kn;

/// Coordinate and packed-key derives, available with the `derive` feature.
#[cfg(feature = "derive")]
pub use apeiron_derive::{Coord, Packed};

#[cfg(feature = "experiments")]
pub use carrier::{
    conservative_density_step, diffusive_flux_half, diffusive_line3_step, point_density,
    point_flux, DensityLine3,
};
#[cfg(feature = "algebra")]
pub use cell::{Cell, Sigma};
#[cfg(feature = "experiments")]
pub use exchange::{accept_derived_impulse, elastic_exchange, exchange_impulse, Exchange};
#[cfg(feature = "hashtrinity")]
pub use map::freq;
#[cfg(feature = "table")]
pub use map::pepper::{process_pepper, set_process_pepper};
#[cfg(feature = "table")]
pub use map::table::{StorageError, Table};
