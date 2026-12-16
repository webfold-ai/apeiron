//! Forward products of the dense layer, as f32 SPIR-V twins of `learn::grad::dense`.
//!
//! `lin` carries the forward map `y = x·Wᵀ`; the backward adjoints that invert it live in the
//! sibling `bwd` module.

pub mod head;
pub mod lin;
pub mod norm;
pub mod rope;
pub use head::*;
#[allow(
    unused_imports,
    reason = "re-export for the feature-gated nn callers (`gpu::nn::train` paths)"
)]
pub use lin::*;
pub use norm::*;
pub use rope::*;
