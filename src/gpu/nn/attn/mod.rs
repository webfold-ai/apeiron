//! The attention kernels: the flat and tiled prefill passes and the glue that joins them to the
//! decode path, the sparse-attention (knot) kernels, the DP4A score builders and the KV delta fill.
//! `use super::*;` gives every file below the parent's name set, private items included.

use super::*;

mod attn_dp4a;
pub(crate) use attn_dp4a::I4_GROUP;
mod bwd;
mod fwd;
#[cfg(feature = "gpu")]
pub mod kd;
#[cfg(all(test, feature = "gpu"))]
mod kv4_pack_tests;
#[cfg(all(test, feature = "gpu"))]
mod kv4_read_tests;
#[cfg(all(test, feature = "gpu"))]
mod kv4_test_support;
mod pool;
mod prefill;
mod prefill_glue;
mod sparse;

pub use bwd::*;
pub use fwd::*;
#[cfg(feature = "gpu")]
pub use kd::*;
pub use pool::*;
pub use prefill::*;
pub use prefill_glue::*;
pub use sparse::*;
