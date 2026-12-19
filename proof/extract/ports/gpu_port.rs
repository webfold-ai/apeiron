//! The `word_gpu_*` extraction roots for the real GPU module tree.
//!
//! `lib.rs` declares the real `nous/src/gpu/mod.rs` as the crate-root `gpu` module, so this port file
//! only carries the monomorphic roots. Every wrapper calls the real builder body and restates no
//! SPIR-V word; the wrappers fix the concrete `u32` argument and `Vec<u32>` return types.

/// Real `gpu::simt::dp4a::gemv_dp4a_pq2_module`: the integer-dot GEMV over the PQ2_0 file's own
/// 128-weight scale group, with concrete geometry.
///
/// The wrapper fixes `m = 4`, `k = 128` (one scale group) and `local = 4`, so the extracted body
/// would be the real per-group DP4A builder (four 32-wide sub-sums, the one `f16 d` per group,
/// `lo = -d` formed in the kernel), not a restatement of it.
///
/// **Not registered in `regen.sh` (measured, Orca item 562).** Alone this root extracts in 9 s at
/// a 1.1 GB peak; the full extraction of the merged tree is OOM-killed at the fixed 20 GiB cap
/// with or without the lane's roots (62–68 min in, after a 13.5–14 GB plateau). The per-32
/// `Carrier::Q2` form (`gemv_dp4a_module`) is not rooted either: its body alone exceeds the cap.
/// The root stays so the geometry is named; the kernel is pinned by `tests/gpu_dp4a_pq2.rs`.
pub fn word_gpu_gemv_dp4a_q2_module() -> Vec<u32> {
    crate::gpu::simt::dp4a::gemv_dp4a_pq2_module(4, 128, 4)
}

/// Real `gpu::simt::hadamard::fwht_fixed_module` with concrete geometry.
///
/// The wrapper fixes `block = 64 = 2^6` and `local = 64`, so the extracted body would be the real
/// device `fwht_fixed` emitter (sign multiply, six butterfly stages, the exact normalization), not
/// a restatement of it.
///
/// **Not registered in `regen.sh` (measured, Orca item 562).** Alone this root extracts in 8 s at
/// a 1.1 GB peak; the full extraction of the merged tree is OOM-killed at the fixed 20 GiB cap
/// with or without the lane's roots (62–68 min in, after a 13.5–14 GB plateau). The root stays so the
/// geometry is named; the kernel is pinned bit-identical to the CPU rotation by
/// `tests/gpu_fwht_fixed.rs`.
pub fn word_gpu_fwht_fixed_module() -> Vec<u32> {
    crate::gpu::simt::hadamard::fwht_fixed_module(64, 64)
}

/// Real `gpu::nn::two_level_chart_buffer`.
pub fn word_gpu_two_level_chart_buffer(sub: &[u32], sup: &[u32]) -> Vec<u32> {
    crate::gpu::nn::two_level_chart_buffer(sub, sup)
}

/// Real `gpu::nn::embed_f16_module`.
pub fn word_gpu_embed_f16_module(hidden: u32, vocab: u32, local: u32) -> Vec<u32> {
    crate::gpu::nn::embed_f16_module(hidden, vocab, local)
}

/// Real `gpu::nn::silu_mul_module`.
pub fn word_gpu_silu_mul_module(n: u32, local: u32, u_off: u32) -> Vec<u32> {
    crate::gpu::nn::silu_mul_module(n, local, u_off)
}

/// Real `gpu::nn::add_inplace_module`.
pub fn word_gpu_add_inplace_module(n: u32, local: u32) -> Vec<u32> {
    crate::gpu::nn::add_inplace_module(n, local)
}

/// Real `gpu::nn::commit_advance_module`.
pub fn word_gpu_commit_advance_module(slot: u32) -> Vec<u32> {
    crate::gpu::nn::commit_advance_module(slot)
}

/// Real `gpu::nn::copy_vec_module`.
pub fn word_gpu_copy_vec_module(n: u32, src_off: u32) -> Vec<u32> {
    crate::gpu::nn::copy_vec_module(n, src_off)
}

// ── Orca item 573: the Q32.32 glue and the residual quantizer ─────────────────────────────────

/// Real `gpu::nn::word_f32_to_q32` (the CPU twin of the device `f32_to_q32`): the existing
/// `engine::num::f32_convert::f32_to_fixed` body, not a restatement of the rounding.
pub fn word_f32_to_q32(v: u32) -> Result<i64, crate::f32_convert::F32Error> {
    crate::gpu::nn::word_f32_to_q32(v)
}

/// Real `gpu::nn::word_q32_to_f32` (the CPU twin of the device `q32_to_f32`): the existing
/// `engine::num::fp::F32::from_q32` body.
pub fn word_q32_to_f32(x: i64) -> u32 {
    crate::gpu::nn::word_q32_to_f32(x)
}

/// Real `gpu::nn::quantize_residual_ref` (the CPU twin of the residual quantizer): two passes of
/// the one-pass activation chart, the second over `x - sx*xq`.
pub fn word_quantize_residual_ref(x: &[u32], dpw: u32) -> crate::gpu::nn::ActChart {
    crate::gpu::nn::quantize_residual_ref(x, dpw).0
}

/// Real `gpu::nn::f32_to_q32_module` at `n = 64`, `local = 64`.
pub fn word_gpu_f32_to_q32_module() -> Vec<u32> {
    crate::gpu::nn::f32_to_q32_module(64, 64)
}

/// Real `gpu::nn::q32_to_f32_module` at `n = 64`, `local = 64`.
pub fn word_gpu_q32_to_f32_module() -> Vec<u32> {
    crate::gpu::nn::q32_to_f32_module(64, 64)
}

/// Real `gpu::nn::quantize_residual_module` at `n = 256`, `dpw = 2`.
pub fn word_gpu_quantize_residual_module() -> Vec<u32> {
    crate::gpu::nn::quantize_residual_module(256, 2)
}
