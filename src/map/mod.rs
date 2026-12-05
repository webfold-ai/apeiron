//! Every `K -> V` map in the crate and the key addressing it rests on: the growable flat/spill
//! [`table`], the subsumed incumbent `hashtrinity` (public face [`freq`]), the coordinate-keyed
//! counting container [`count`], key addressing ([`coord`], [`fold`], [`pepper`]), the storage
//! faces ([`keystore`]) and the [`merge`]s.
//!
//! The two faces are separate features: `hashtrinity` builds `freq` and the port it re-exports;
//! `table` builds the flat/spill table, `coord`, `fold`, `keystore`, `merge`, `pepper` and
//! `count`; `hash` is both.

#[cfg(feature = "table")]
pub mod coord;
#[cfg(feature = "table")]
pub mod count;
#[cfg(feature = "table")]
pub mod fold;
/// The incumbent's exact NB count face (`FreqMap`) and map face (`Table`), ported into this crate.
#[cfg(feature = "hashtrinity")]
pub mod freq;
// `hashtrinity`, ported from the author's `fold` repository at rev `4cc14471` with its upstream
// layout. The host lint policy is scoped off it by the module-level `#![allow]` in
// `src/map/hashtrinity/mod.rs`; `rustfmt` is scoped off it by the `#[rustfmt::skip]` below.
/// The subsumed incumbent: `hashtrinity` at rev `4cc14471`, ported as this crate's own module.
/// Public, so the `hashtrinity` crate (the user-facing overlay) can re-export it instead of
/// carrying its own copy; [`freq`] stays the short public face for `Table`, `Coord`, `CoordMap`
/// and `FreqMap`. The external `hashtrinity` git dependency is removed, so the doctests in the
/// submodules are marked `ignore`: they document the upstream crate's API.
#[cfg(feature = "hashtrinity")]
#[rustfmt::skip]
pub mod hashtrinity;
#[cfg(feature = "table")]
pub mod keystore;
#[cfg(feature = "table")]
pub mod merge;
#[cfg(feature = "table")]
pub mod pepper;
#[cfg(feature = "table")]
pub mod table;
