// A faithful port of fold's `modelfold::gpu` (the dlopen Vulkan runtime + dispatch). See the same
// reason at `crate::gpu::simt`.
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "faithful port of fold's modelfold::gpu Vulkan runtime; lint profile is fold's, not \
              apeiron's"
)]

//! gpu — the GPU computational primitive: the runtime (device / buffer / pipeline / dispatch) plus
//! the `simt` kernel builders, the device-side parallel of the CPU `Table`.
//!
//! Two halves, matching the CPU side (`Coord` + `KeyStore` + `Merge` → one `Table`): the runtime
//! ([`runtime`]) is the device and its dispatch loop; the ops are the `_bytes` builders in
//! [`crate::gpu::simt`] (GEMM, reduction, elementwise, the sparse-attention knot), re-exported
//! here so `gpu::gemv_dp4a_bytes` reads as one namespace. Sovereign — the whole stack bottoms out
//! in [`vulkan::Vk`], a hand-rolled dlopen of `libvulkan.so.1`, zero crates. Behind the `gpu`
//! feature; the kernel builders themselves stay always-on in `simt`.
//!
//! A quantized GEMM, standalone (`y = W·x`, q4, one call) — see `examples/gemm.rs`:
//!
//! ```ignore
//! let gpu = Gpu::new()?;
//! let (w, x) = (gpu.upload(&weights_q4), gpu.upload(&input));
//! let y = gpu.device_buffer(m * 4);
//! let pipe = gpu.pipeline(&gemv_dp4a_bytes(m, k, 256, segs, Carrier::Q4), 5);
//! let ds = gpu.bind(&pipe, &[&w, &x, &y, &dm, &xs]);
//! gpu.run(&[Dispatch { pipe, dset: ds, groups: (m.div_ceil(256), segs) }]);
//! ```

pub mod nn;
pub mod simt;
pub mod spirv;

#[cfg(feature = "gpu")]
pub mod decode;
#[cfg(feature = "gpu")]
pub(crate) mod limb;

/// Whether the [`limb`] path loads a Vulkan device with cooperative matrices. A fit campaign calls
/// this before its first linear so a CPU-only build cannot silently run the full wall.
#[cfg(feature = "gpu")]
#[must_use]
pub fn limb_available() -> bool {
    limb::available()
}
// `runtime` is declared unconditionally so the extraction unit compiles its pure handoff
// arithmetic (`stage_align`, `stage_fit`, `stage_region`, `scatter_src`, `binds_exactly`,
// `write_chunk`, `bar_emits`) without the `gpu` feature; the Vulkan half of the file is gated
// inside it. See `proof/corpus/Gpu/Handoff.lean`.
pub mod runtime;
#[cfg(feature = "gpu")]
pub mod vulkan;

#[cfg(feature = "gpu")]
pub use runtime::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};
#[cfg(feature = "gpu")]
pub use vulkan::*;
// The PQ2 as-stored family at the crate root's `gpu` face, so a consumer that imported the bare
// names from the pre-split `apeiron::gpu` keeps them (the chain migration, item 710). The glue's
// real items are the module/bytes pair in each direction, not a bare `f32_to_q32`.
pub use nn::{f32_to_q32_bytes, f32_to_q32_module, q32_to_f32_bytes, q32_to_f32_module};
pub use nn::{word_f32_to_q32, word_q32_to_f32};
pub use simt::dp4a::gemv_dp4a_pq2_module;
// The PQ2_0 gemv's dials and their grid (Orca item 749) at the root's face: the chain binds a
// dial's module beside the default kernel's and dispatches it by `gemv_dp4a_pq2_dial_groups`.
pub use simt::dp4a::{
    gemv_dp4a_pq2_dial_bytes, gemv_dp4a_pq2_dial_groups, gemv_dp4a_pq2_dial_module, GemvPq2Dial,
};
pub use simt::hadamard::fwht_fixed_module;
// The lattice carriers at the crate root's `gpu` face, for the chain's REFUSED_AS_STORED
// derivation and its IQ wiring (items 710, 719, 724): `Carrier::lattice_of_ggml_type` is the
// served table (a ggml type with a carrier here is served as stored; every other type is refused),
// the two FORMAT-constant buffers the IQ kernels bind beside the chart (`Carrier::lattice_words`,
// `Carrier::ksigns_words`, from `format::quant::iq_grids`), and the two module builders that
// carry the lattice arm (the row DP4A decode kernel, dense and MoE; the scalar GEMV).
pub use crate::format::quant::iq_grids;
pub use simt::dp4a::{gemv_dp4a_dyn_bytes_sc, gemv_dp4a_moe_bytes};
pub use simt::gemv_bytes;
pub use simt::Carrier;
// The PQ2_0 carrier's cooperative-matrix batch GEMM (Orca item 717) at the root's face too, with its
// grid: the chain binds it by tag beside `gemv_dp4a_pq2_module` and the batch module.
pub use nn::{
    coopmat_gemm_groups, coopmat_gemm_pq2_bytes, coopmat_gemm_pq2_module, TILE_BM, TILE_BN,
};
// The tail of that GEMM (Orca item 720): the real-token count a narrow chunk dispatches, so a
// 32-row chunk is not padded to the 64-token tile's work; and the fold's batch geometry.
pub use nn::{coopmat_gemm_pq2_tail_bytes, coopmat_gemm_pq2_tail_module, FoldBatch, TOK_FRAG};
