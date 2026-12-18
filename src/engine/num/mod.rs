//! The fixed-point value path: the Q32.32 epilogue helpers, IEEE 754 binary32 as a bit pattern,
//! the `F32` load-boundary conversion and the GGML block dequantizers.

pub(super) mod dequant;
pub(super) mod f32_convert;
// Exported by the `pub use fp::{F32, F64}` below. The module's items predate the export, and the
// file is an extraction source (`proof/extract/lib.rs` mounts it as `crate::fp`), so the lint the
// export raises is allowed here rather than edited there (the extraction refresh is item 618).
#[allow(
    missing_docs,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    reason = "an extraction source exported by the re-export below; not edited for lint in this change"
)]
pub(crate) mod fp;
pub(super) mod value;

pub use dequant::{chart_fold_pq2_row, pq2_0_block, pq2_0_chart_layout};
// Named at a public path because public signatures carry these types (`attn_core_f32_strided`,
// `f32_to_fixed`, `RopeTable::new`, `Engine`'s config fields); behind `pub(crate) mod fp` they
// were `pub` and unnameable outside the crate.
pub use fp::{F32, F64};
