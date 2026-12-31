#![warn(missing_docs)]
#![warn(clippy::allow_attributes_without_reason)]

//! The two-slot algebra `R[x]/(x^2 - sigma)` and the growable tables built on it.
//!
//! [`Cell`] is the algebra: a pair over a ring with multiplication and norm form, and `Sigma`
//! selecting the elliptic, parabolic or hyperbolic face. The `Cell<i64>` word bodies are extracted
//! to Lean and refined to the canonical definitions (`proof/`). [`freq`] holds the executed tables
//! (`Table`, `CoordMap`, `FreqMap`); they are tested, and their refinement to the canonical
//! `Apeiron.Table` is open.
//!
//! The count-memory reading, GGUF/text format layer, fixed-point inference engine, quantiser and
//! GPU stack live in the sibling `nous` crate, which depends on `apeiron`.
//!
//! | area | modules |
//! |---|---|
//! | algebra | `cell`, `scalar`, `numeric`, `kepler`, `carrier`, `exchange` |
//! | exact complex GEMM | `crt_complex` (CRT over `Z[i]`, baselines, SPIR-V builders) |
//! | addressing and tables | `coord`, `fold`, `freq`, `table`, `keystore`, `merge`, `pepper` |
//! | experiments | `attn_cut`, `carrier`, `exchange`, `kepler`, `policy` |
//! | unaudited crypto | `aes`, `chacha`, `crypto`, `sha256` |
//!
//! `attn_cut`, `carrier`, `exchange` and `kepler` are experiments: tested, with no stability
//! promise.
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
//! | `crypto` | `crypto` | none |
//! | `experiments` | `algebra` plus `attn_cut`, `carrier`, `exchange`, `kepler`, `policy` | none |
//! | `derive` | the `Coord`/`Packed` derives | `syn`, `quote`, `proc-macro2` (build) |

#[cfg(feature = "experiments")]
pub mod attn_cut;
#[cfg(feature = "experiments")]
pub mod carrier;
#[cfg(feature = "algebra")]
pub mod cell;
pub mod crt_complex;
/// AES-128, ChaCha20-Poly1305, SHA-3/SHAKE and SHA-256. Unaudited; see each module.
#[cfg(feature = "crypto")]
pub mod crypto;
#[cfg(feature = "experiments")]
pub mod exchange;
#[cfg(feature = "experiments")]
pub mod kepler;
/// Every `K -> V` map in the crate and the key addressing it rests on.
#[cfg(any(feature = "hashtrinity", feature = "table"))]
pub mod map;
#[cfg(all(windows, any(feature = "hashtrinity", feature = "table")))]
mod os_rand;
#[cfg(feature = "experiments")]
pub mod policy;
pub mod reconcile;
mod reconcile_word;
#[cfg(feature = "algebra")]
pub mod scalar;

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
