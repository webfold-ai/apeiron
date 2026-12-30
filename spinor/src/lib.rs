//! CPU build of the Nous register with the same Apeiron cell and scalar types.
#[path = "../../nous/src/numeric/register.rs"]
pub mod register;
pub mod numeric {
    //! Same module path as Nous.
    pub use crate::register;
}
