/// Add a byte and incoming carry. The carry is in 0..=1.
#[must_use]
pub fn add_byte(a: u8, b: u8, carry: bool) -> (u8, bool) {
    let n = a as u16 + b as u16 + (if carry { 1 } else { 0 });
    ((n % 256) as u8, n >= 256)
}

/// Subtract a byte and incoming borrow.
#[must_use]
pub fn sub_byte(a: u8, b: u8, borrow: bool) -> (u8, bool) {
    let n = 256 + a as u16 - b as u16 - (if borrow { 1 } else { 0 });
    ((n % 256) as u8, n < 256)
}
