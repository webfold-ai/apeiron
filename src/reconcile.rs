//! Negentropy v1 range algebra: the sum of 256-bit little-endian identities
//! modulo 2^256, followed by SHA-256(sum || count-varint)[0..16].
//! See https://github.com/hoytech/negentropy (protocol specification).
//! Fingerprints are discovery hints, never authentication or deletion authority.

/// A content identity or modular sum of identities (little endian).
pub type Word = [u8; 32];

pub use crate::reconcile_word::{add_byte, sub_byte};

/// Modular addition, O(32) byte operations, constant storage.
#[must_use]
pub fn add(mut a: Word, b: Word) -> Word {
    let mut carry = false;
    for i in 0..32 {
        (a[i], carry) = add_byte(a[i], b[i], carry);
    }
    a
}

/// Modular subtraction, O(32) byte operations, constant storage.
#[must_use]
pub fn sub(mut a: Word, b: Word) -> Word {
    let mut borrow = false;
    for i in 0..32 {
        (a[i], borrow) = sub_byte(a[i], b[i], borrow);
    }
    a
}

/// Program-compatible Negentropy v1 range fingerprint. Count is the number
/// of distinct ordered items in the range. O(1) for 32 bytes + <=10 varint bytes.
#[must_use]
#[cfg(feature = "crypto")]
pub fn fingerprint(sum: Word, mut count: u64) -> [u8; 16] {
    let mut buf = [0u8; 42];
    buf[..32].copy_from_slice(&sum);
    let mut start = 41;
    buf[start] = (count & 127) as u8;
    count >>= 7;
    while count != 0 {
        start -= 1;
        buf[start] = (count & 127) as u8 | 128;
        count >>= 7;
    }
    let len = 42 - start;
    buf.copy_within(start..42, 32);
    let digest = crate::crypto::sha256::sha256(&buf[..32 + len]);
    let mut out = [0; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exhaustive_byte_arithmetic() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                for carry in [false, true] {
                    let (v, c) = add_byte(a, b, carry);
                    assert_eq!(
                        u16::from(v) + 256 * u16::from(c),
                        u16::from(a) + u16::from(b) + u16::from(carry)
                    );
                    let (v, c) = sub_byte(a, b, carry);
                    assert_eq!(
                        i32::from(v) - 256 * i32::from(c),
                        i32::from(a) - i32::from(b) - i32::from(carry)
                    );
                }
            }
        }
    }
    #[test]
    fn group_laws_and_carry() {
        let mut one = [0; 32];
        one[0] = 1;
        assert_eq!(add([255; 32], one), [0; 32]);
        assert_eq!(sub([0; 32], one), [255; 32]);
        let a = [127; 32];
        let b = [184; 32];
        let c = [201; 32];
        assert_eq!(add(add(a, b), c), add(a, add(b, c)));
        assert_eq!(sub(add(a, b), b), a);
    }
}
