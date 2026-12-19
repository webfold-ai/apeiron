//! The f32-expansion counter (feature `expand-count`): every entry point that turns stored blocks
//! into `f32` weights — the GGUF reader's tensor dequantizer, the block oracles of `quant`, the
//! decode loader's f32 rows, the f32 re-chart packers — adds the weights it forms here, so a
//! serving path can prove it formed none. The counter is a process-wide relaxed `AtomicU64`: the
//! read is a pin, not a measurement.
//!
//! Behind a cargo feature because the extraction unit runs with default features and must not
//! carry a static atomic (`proof/README.md`); the hooks are `#[cfg(feature = "expand-count")]`
//! one-liners at the entry points, compiled out of every other build.

use std::sync::atomic::{AtomicU64, Ordering};

static EXPANDED: AtomicU64 = AtomicU64::new(0);

/// Count `n` `f32` weights formed from stored blocks.
pub fn note(n: u64) {
    EXPANDED.fetch_add(n, Ordering::Relaxed);
}

/// The count so far, unchanged.
pub fn get() -> u64 {
    EXPANDED.load(Ordering::Relaxed)
}

/// The count so far, then zero.
pub fn take() -> u64 {
    EXPANDED.swap(0, Ordering::Relaxed)
}
