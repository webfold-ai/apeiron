//! Extraction unit for the relational link kernels (`src/map/hashtrinity/link.rs`).
//!
//! `crate::hashtrinity` already roots the module tree (`proof/extract/lib.rs`, the
//! `#[path = "../../src/map/hashtrinity/mod.rs"] pub mod hashtrinity` declaration), so this file
//! declares no second `#[path]` root: a second inclusion would translate every body twice. Each
//! `word_links_*` wrapper below fixes the monomorphic link words (`u32` parent/child ids, `i64`
//! times) and calls the real body, restating no formula.
//!
//! The reachable set is the first-order surface: `Option`/`Result`, a `Range<usize>` return and
//! `match`, no `Fn`/`FnOnce` argument, no iterator, no closure, no raw pointer, no `unsafe`.

use crate::hashtrinity::{build, Links, LinksError};

/// Real `hashtrinity::build` — the CSR fold over `(parent, time)` at `u32`/`i64` words.
pub fn word_links_build(
    parent: &[u32],
    time: &[i64],
    n_parents: usize,
) -> Result<Links, LinksError> {
    build(parent, time, n_parents)
}

/// Real `hashtrinity::Links::visible` — the anchor cut's prefix length.
pub fn word_links_visible(links: &Links, parent: u32, anchor: i64) -> usize {
    links.visible(parent, anchor)
}

/// Real `hashtrinity::Links::window` — the `(lo, hi]` row positions.
pub fn word_links_window(
    links: &Links,
    parent: u32,
    lo: Option<i64>,
    hi: i64,
) -> std::ops::Range<usize> {
    links.window(parent, lo, hi)
}
