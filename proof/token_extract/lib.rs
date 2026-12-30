//! Extraction root for the token Kneser–Ney histogram update.
//!
//! The real `nous/src/token_kn.rs` and the real `src/map/hashtrinity/` count face are included by
//! `#[path]`. The hashtrinity module is declared at the crate root, then re-exported under the
//! `crate::map::hashtrinity` path its own files use, exactly as `proof/extract/lib.rs` does.
//!
//! `word_context_stat_increment` is the only root. It calls the real `ContextStat::increment`;
//! it does not restate the bucket update. The rest of `token_kn` is translated as its call
//! closure (none: `increment` is a leaf), so the generated body is the source body.

#[path = "../../src/map/hashtrinity/mod.rs"]
pub mod hashtrinity;

/// The `apeiron::map` parent `token_kn` names.
pub mod map {
    pub use super::hashtrinity;

    /// The `crate::map::freq` re-export the real `FreqMap` lives behind.
    pub mod freq {
        pub use super::super::hashtrinity::FreqMap;
    }
}

/// Mirror of the external `apeiron` dependency name used by the extracted `nous` source.
extern crate self as apeiron;

#[path = "../../nous/src/token_kn.rs"]
pub mod token_kn;

/// Real `ContextStat::increment`: the histogram update the modified-KN read's backoff mass uses.
pub fn word_context_stat_increment(
    stat: token_kn::ContextStat,
    count: u32,
) -> Option<token_kn::ContextStat> {
    stat.increment(count)
}

/// Real `TokenKn::read_exact_count_at`: the exact row's integer read and its table probe.
///
/// The `f64` division stays in `read_exact_view`; this root is the count selection, the context
/// backoff and the `PairTable` lookup, all integer and slice operations. `depth_cap` is the read's
/// depth dial; `usize::MAX` is the uncapped exact row.
pub fn word_token_kn_read_exact_count(
    kn: &token_kn::TokenKn,
    view: &token_kn::KnView,
    token: u32,
    depth_cap: usize,
) -> Option<(u64, u64)> {
    kn.read_exact_count_at(view, token, depth_cap)
}
