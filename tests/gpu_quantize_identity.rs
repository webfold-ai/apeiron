//! **The five one-pass quantize-emitting builders, pinned to their v0.3.0 bytes.**
//!
//! Orca item 631. The serving crate's `basis_identity` gate compares apeiron's kernel surface
//! byte for byte with the fork its device chain was built on; at v0.4.0 five rows of that table
//! read `DIFF`, each 80 bytes (20 SPIR-V words) longer than at v0.3.0: PR 80 (Orca item 573) had
//! replaced the two lane-strided loops of `Kb::emit_quantize_from_shared` with round-strided ones
//! whose `b = tid + t·wg` carried no bound. This is that table's five rows, in the chain's own
//! argument shapes, as a pin in this crate: word count and an FNV-1a fingerprint of the module
//! bytes. A change to the one-pass emitter that moves a word moves a row here, and a change that
//! does not move a word does not exist.
//!
//! The two-pass residual quantizer's module is not pinned: it builds through the guarded
//! round-strided twin `Kb::emit_quantize_from_shared_taps` and is not one of the chain's rows.
//!
//! ```text
//! cargo test --test gpu_quantize_identity -- --nocapture
//! ```

use apeiron::gpu::nn::{quantize_vec_bytes, silu_mul_q_fold_bytes, silu_mul_q_slot_fold_bytes};

/// FNV-1a over the module bytes (no dependency): a 64-bit fingerprint of the words.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// `(SPIR-V words, FNV-1a of the little-endian bytes)`: a module's pin.
type Fingerprint = (usize, u64);

/// The pin of one module.
fn fingerprint(bytes: &[u8]) -> Fingerprint {
    assert_eq!(bytes.len() % 4, 0, "a module is whole words");
    (bytes.len() / 4, fnv1a(bytes))
}

/// The five rows, at the chain's shapes: `silu_mul_q_fold(dff, dff, 1, segs)`,
/// `quantize_vec(nh·hd, 1)`, `silu_mul_q_slot_fold(sdff, 1, segs)` for hidden 2048 (16 q heads
/// at hd 256, so `qn = 4096`), dff 1024 and sdff 512.
#[test]
fn the_five_one_pass_quantize_builders_keep_their_v0_3_0_words() {
    let (dff, sdff, qn) = (1024u32, 512u32, 16u32 * 256u32);
    let rows: [(&str, Fingerprint, Fingerprint); 5] = [
        (
            "silu_mul_q_fold(1024, 1024, 1, segs = 1)",
            fingerprint(&silu_mul_q_fold_bytes(dff, dff, 1, 1)),
            (903, 0x35d4_ce31_0ef5_8e9c),
        ),
        (
            "silu_mul_q_fold(1024, 1024, 1, segs = 4)",
            fingerprint(&silu_mul_q_fold_bytes(dff, dff, 1, 4)),
            (1069, 0xf987_7cec_5f8a_81b7),
        ),
        (
            "quantize_vec(4096, 1)",
            fingerprint(&quantize_vec_bytes(qn, 1)),
            (843, 0x30dc_1c0a_08d6_5800),
        ),
        (
            "silu_mul_q_slot_fold(512, 1, segs = 1)",
            fingerprint(&silu_mul_q_slot_fold_bytes(sdff, 1, 1)),
            (955, 0x8200_491f_8d7d_0def),
        ),
        (
            "silu_mul_q_slot_fold(512, 1, segs = 4)",
            fingerprint(&silu_mul_q_slot_fold_bytes(sdff, 1, 4)),
            (1125, 0x5fb9_3dea_51b8_32a1),
        ),
    ];
    let mut same = true;
    for (name, got, want) in rows {
        let row_same = got == want;
        println!(
            "{name}: {} words, fnv1a {:#018x} (v0.3.0: {} words, {:#018x}) {}",
            got.0,
            got.1,
            want.0,
            want.1,
            if row_same { "same" } else { "DIFF" }
        );
        same &= row_same;
    }
    assert!(same, "the one-pass quantize emitter moved");
}
