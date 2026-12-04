//! Narrow, dependency-free CPU register package. It compiles the SAME source files as apeiron.
//! No copy, vendored surrogate, engine/GPU dependency, extraction claim or default-feature change.
#[path = "../../src/cell.rs"]
#[allow(
    dead_code,
    reason = "Source-shared algebra has operations outside this narrow CPU package"
)]
#[allow(
    unfulfilled_lint_expectations,
    reason = "The parent's public Cell::mul trait-name expectation is inactive in this private module"
)]
mod cell;
#[path = "../../src/numeric/register.rs"]
pub mod register;
#[path = "../../src/scalar.rs"]
#[allow(
    dead_code,
    reason = "Source-shared scalars include exact arithmetic outside this experiment"
)]
mod scalar;
pub mod numeric {
    //! Native numeric register API, source-shared with the parent crate.
    pub use crate::register;
}
