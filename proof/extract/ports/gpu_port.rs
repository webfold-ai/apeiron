//! The `word_gpu_*` extraction roots for the real GPU module tree.
//!
//! `lib.rs` declares the real `src/gpu/mod.rs` as the crate-root `gpu` module, so this port file
//! only carries the monomorphic roots. Every wrapper calls the real builder body and restates no
//! SPIR-V word; the wrappers fix the concrete `u32` argument and `Vec<u32>` return types.

/// Real `gpu::simt::dp4a::gemv_dp4a_pq2_module`: the integer-dot GEMV over the PQ2_0 file's own
/// 128-weight scale group, with concrete geometry.
///
/// The wrapper fixes `m = 4`, `k = 128` (one scale group) and `local = 4`, so the extracted body is
/// the real per-group DP4A builder (four 32-wide sub-sums, the one `f16 d` per group, `lo = -d`
/// formed in the kernel), not a restatement of it. The per-32 `Carrier::Q2` form
/// (`gemv_dp4a_module`) is not rooted: its body exceeds the fixed 20 GiB extraction cap.
pub fn word_gpu_gemv_dp4a_q2_module() -> Vec<u32> {
    crate::gpu::simt::dp4a::gemv_dp4a_pq2_module(4, 128, 4)
}

/// Real `gpu::simt::hadamard::fwht_fixed_module` with concrete geometry.
///
/// The wrapper fixes `block = 64 = 2^6` and `local = 64`, so the extracted body is the real device
/// `fwht_fixed` emitter (sign multiply, six butterfly stages, the exact normalization), not a
/// restatement of it.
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
