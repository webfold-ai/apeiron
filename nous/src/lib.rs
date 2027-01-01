#![warn(missing_docs)]
#![warn(clippy::allow_attributes_without_reason)]

//! The neural, count-memory and machine-learning stack built over `apeiron`.
//!
//! `nous` owns the count folds and streams, the token bank and Kneser-Ney tables, the document and
//! session caches, the class-bigram and phase reads, the GGUF and `NanoQuant` format layer, the
//! Q32.32 inference engine, the quantiser/training path and the SPIR-V/Vulkan GPU stack. It depends
//! on `apeiron` for the algebra, deterministic tables and key addressing.
//!
//! | area | modules |
//! |---|---|
//! | finite state | `stream`, `streams` |
//! | count fold | `count_fold`, `count_stream`, `token_bank`, `token_kn`, `doc_cache`, `match_head`, `session`, `class_read`, `phase` |
//! | engine | `format` (GGUF, quant unpacking, BPE), `engine`, `learn`, `numeric` |
//! | GPU | `gpu` (`simt`, `nn`, `spirv`; the Vulkan runtime and `decode` under feature `gpu`) |
//!
//! `learn` is an experiment: tested, with no stability promise.
//!
//! # Features
//!
//! | feature | modules | dependencies |
//! |---|---|---|
//! | `count` | the count folds, streams, token bank, caches and session | `apeiron` (`hash`) |
//! | `engine` | `format`, `engine`, `learn`, `numeric`, the SPIR-V builders | `apeiron` (`hash`), `libc` on Linux |
//! | `gpu` | `engine` plus the Vulkan runtime | `apeiron` (`hash`), `libc` on Linux |

#[cfg(feature = "count")]
pub mod class_read;
#[cfg(feature = "count")]
pub mod count_fold;
#[cfg(feature = "count")]
pub mod count_stream;
#[cfg(feature = "count")]
pub mod doc_cache;
#[cfg(feature = "engine")]
pub mod engine;
#[cfg(feature = "engine")]
pub mod format;
/// The GPU stack: the SPIR-V kernel builders (`simt`, `nn`), the SPIR-V fragment checker
/// (`spirv`), and behind the `gpu` feature the Vulkan runtime and the decode path.
#[cfg(feature = "engine")]
pub mod gpu;
/// Training, finetuning and quantization.
#[cfg(feature = "engine")]
pub mod learn;
#[cfg(feature = "count")]
pub mod match_head;
#[cfg(feature = "engine")]
pub mod numeric;
#[cfg(feature = "count")]
pub mod phase;
#[cfg(feature = "count")]
pub mod session;
/// The trichotomy streaming states: the finite-state units over [`apeiron::cell`].
#[cfg(feature = "count")]
pub mod stream;
/// Many [`stream`] states addressed by key, indexed by the hashtrinity table.
#[cfg(feature = "count")]
pub mod streams;
#[cfg(feature = "count")]
pub mod token_bank;
#[cfg(feature = "count")]
pub mod token_kn;

pub mod speech;

pub mod tzf;
