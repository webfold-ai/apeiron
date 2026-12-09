#![allow(
    clippy::pedantic,
    reason = "numerical kernel code: single-letter math names, index loops and explicit casts are \
              the subject matter; every cast that can lose bits is bounded by a checked domain \
              stated in its function's docs"
)]
#![allow(
    clippy::needless_range_loop,
    clippy::manual_range_contains,
    clippy::too_many_arguments,
    reason = "the loops index several parallel buffers by the same position, the explicit range \
              test reads as the mathematical condition it is, and the GEMM entry points take \
              the dimensions and split complex slices that their callers already hold"
)]

//! Exact complex GEMM by CRT over `Z[i] = Z[x]/(x^2 + 1)` (Ozaki-II 2M), with comparison
//! baselines and SPIR-V kernel builders.
//!
//! The complex face is apeiron's elliptic base ([`crate::cell::Sigma::Elliptic`]): a complex
//! number `a + b*i` is a [`crate::cell::Cell`] `(a, b)` with `i^2 = -1`. Each modulus `p` with
//! `p ≡ 1 (mod 4)` splits `Z[i] / p` into two real residue lanes through a square root of `-1`,
//! so one complex GEMM becomes `2N` exact INT8 GEMMs over `N` moduli, recombined by grouped
//! Garner CRT into the centered integer result.
//!
//! | module | contents |
//! |---|---|
//! | [`moduli`] | modulus tables, 192-bit exact integer, grouped CRT plans |
//! | [`arith`] | modular projection, `Z[i]` split/recombination, CRT reconstruction |
//! | [`gemm_i8`] | exact INT8 `C = A * B^T` (scalar, AVX2 `vpmaddwd`, threaded) and `f32`/`f64` baselines |
//! | [`ops`] | Ozaki-II 2M complex GEMM, Hermitian real part, diagonal scaling, RoPE |
//! | [`baselines`] | paper 3M Karatsuba, 4M and 3M floating-point references, compensated oracle |
//! | [`gpu_spv`] | pure-Rust SPIR-V 1.3 builders for the batched INT8 and `f32`/`f64` tiled GEMMs |
//! | [`zmod_crt`] | Garner's recombination over `ZMod<P>` residues into a `U192`, the `Z[i]` 2M split over one wide prime |
//!
//! The INT8 GEMM is exact: `vpmaddwd` sums pairs of `i16` products into `i32`, and the product of
//! two `i8` values is at most `2^14`, so the inner dimension is bounded by
//! [`ops::MAX_K_INT8`] before `i32` can wrap.

pub mod arith;
pub mod baselines;
pub mod gemm_i8;
pub mod gpu_spv;
pub mod moduli;
pub mod ops;
pub mod zmod_crt;

pub use gemm_i8::{gemm_i8_nt, gemm_i8_nt_batched, gemm_i8_nt_scalar};
pub use moduli::{
    mod_inverse_u128, select_moduli_2m, CrtGroup, CrtPlan, Modulus2M, ModulusSet, ScalingMode, U192,
};
pub use ops::{
    cgemm_f32_crt_2m, cgemm_zi_crt_2m, hermitian_real_f32_crt_2m, hermitian_real_f64_crt_2m,
    pack_rope_complex_f64, rope_attention_scores_crt_2m_f64, rope_rotate_f64, zgemm_f64_crt_2m,
    zgemm_f64_crt_2m_hermitian, CrtComplexError, CrtConfig, RopePairing, MAX_K_INT8,
};
pub use zmod_crt::{center, combine_2m, garner_step, split_2m};

#[cfg(test)]
mod tests;
