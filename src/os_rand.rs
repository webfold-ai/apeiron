//! Windows CSPRNG adapter for `map::hashtrinity::crypto::rand_bytes`.
//!
//! `#![forbid(unsafe_code)]` covers the crypto module, so the OS FFI call lives here behind a
//! safe `fill` wrapper. `BCryptGenRandom` with `BCRYPT_USE_SYSTEM_PREFERRED_RNG` is the documented
//! Windows CNG system-preferred RNG and needs no algorithm handle.

use std::ffi::c_void;

type NtStatus = i32;
type BcryptAlgHandle = *mut c_void;

const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptGenRandom(
        h_algorithm: BcryptAlgHandle,
        pb_buffer: *mut u8,
        cb_buffer: u32,
        dw_flags: u32,
    ) -> NtStatus;
}

/// One system call per ULONG-sized chunk, O(buf.len()) time and O(1) space.
pub(crate) fn fill(buf: &mut [u8]) -> std::io::Result<()> {
    for chunk in buf.chunks_mut(u32::MAX as usize) {
        // SAFETY: the exclusive slice remains writable for the entire call.
        // The system-preferred provider requires a null algorithm handle.
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                chunk.as_mut_ptr(),
                u32::try_from(chunk.len()).expect("chunk length fits u32"),
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        check_status(status)?;
    }
    Ok(())
}

fn check_status(status: NtStatus) -> std::io::Result<()> {
    if status != 0 {
        return Err(std::io::Error::other(format!(
            "BCryptGenRandom failed with NTSTATUS {status:#x}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_errors_are_fallible() {
        assert!(check_status(0).is_ok());
        assert!(check_status(-1).is_err());
    }

    #[test]
    fn request_lengths_are_preserved() {
        for n in [0, 1, 32, 4097] {
            assert_eq!(
                crate::map::hashtrinity::crypto::try_rand_bytes(n)
                    .unwrap()
                    .len(),
                n
            );
        }
    }
}
