//! Arithmetic shared by the production semi-join and its focused extraction.
#[inline]
pub fn in_run(key: u64, first: u64, len: u64) -> bool {
    key.wrapping_sub(first) < len
}

#[inline]
pub fn word_index(key: u64, first: u64) -> u64 {
    key.wrapping_sub(first) / 64
}
