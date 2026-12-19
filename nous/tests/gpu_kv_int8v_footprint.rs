//! **The compact int8-V form's pins and its footprint** (Orca item 646) — CPU only, no device.
//!
//! Three statements, each a named test:
//!
//! 1. The f16 `pool_fill_bytes` and every `flash_partial_bytes` form that existed before this
//!    item keep the words of the merge base: `(SPIR-V words, FNV-1a of the bytes)` pinned at
//!    `768fbfa7` (the fork's own `2a6c4c17` pins do not survive the sync, which reworked both
//!    builders upstream). The int8 refusal was an `assert!`, and removing an assert emits
//!    nothing, so every row must be identical after the restoration.
//! 2. The capability is declared where bindings are: `pool_fill_v8_bytes` decorates bindings 8
//!    (`vsc`, the source V scale) and 9 (`psv`, the pool's), `pool_fill_bytes` stops at 7, and the
//!    compact int8 `flash_partial` decorates 11 (`psv`) where the compact f16 form stops at 10.
//! 3. The bytes per position on the qwen4exp chain's geometry (nkv 2, hd 256, 10 attention
//!    layers — the layer count item 579's 15,440 B/position implies at 1,544 per layer): the f16
//!    store against the int8 one, dense at `tmax` and resident in the compact pool at `pblk`
//!    blocks.
//!
//! ```text
//! cargo test --test gpu_kv_int8v_footprint -- --nocapture
//! ```

use nous::gpu::nn::{flash_partial_bytes, pool_fill_bytes, pool_fill_v8_bytes};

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

fn fingerprint(bytes: &[u8]) -> Fingerprint {
    assert_eq!(bytes.len() % 4, 0, "a module is whole words");
    (bytes.len() / 4, fnv1a(bytes))
}

/// The words of a module, and a walk that proves the instruction stream is self-consistent.
fn words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0);
    let w: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(w[0], 0x0723_0203, "SPIR-V magic");
    let mut i = 5;
    while i < w.len() {
        let wc = (w[i] >> 16) as usize;
        assert!(wc >= 1, "zero word count at {i}");
        i += wc;
    }
    assert_eq!(i, w.len(), "instruction stream misaligned");
    w
}

/// The `OpDecorate <id> Binding <n>` numbers of a module, ascending.
fn bindings(bytes: &[u8]) -> Vec<u32> {
    const OP_DECORATE: u32 = 71;
    const DEC_BINDING: u32 = 33;
    let w = words(bytes);
    let mut out = Vec::new();
    let mut i = 5;
    while i < w.len() {
        let wc = (w[i] >> 16) as usize;
        if w[i] & 0xffff == OP_DECORATE && w[i + 2] == DEC_BINDING {
            out.push(w[i + 3]);
        }
        i += wc;
    }
    out.sort_unstable();
    out
}

/// The chain's shapes: its own row of the `basis_identity` table (`pool_fill_bytes(nkv, hd,
/// tmax, 64, 16, 4)`, `flash_partial_bytes(nh, nkv, hd, tmax, 0.125, 4, 64, true, false, false,
/// 16)` at hidden 2048, 16 q heads / 2 kv heads of 256, tmax 4096) and the module-walk shape.
fn pre_item_modules() -> Vec<(&'static str, Fingerprint)> {
    let (nh, nkv, hd, tmax) = (16u32, 2u32, 256u32, 4096u32);
    vec![
        (
            "pool_fill_bytes(2, 256, 4096, 64, 16, 4)  [basis_identity row]",
            fingerprint(&pool_fill_bytes(nkv, hd, tmax, 64, 16, 4)),
        ),
        (
            "pool_fill_bytes(2, 64, 2048, 16, 4, 128)",
            fingerprint(&pool_fill_bytes(2, 64, 2048, 16, 4, 128)),
        ),
        (
            "flash_partial_bytes(16, 2, 256, 4096, 0.125, 4, 64, knot, !compact, !v8, 16)  [basis_identity row]",
            fingerprint(&flash_partial_bytes(
                nh, nkv, hd, tmax, 0.125, 4, 64, true, false, false, 16,
            )),
        ),
        (
            "flash_partial_bytes(14, 2, 64, 2048, 0.125, 8, 64, knot, !compact, v8, 0)",
            fingerprint(&flash_partial_bytes(
                14, 2, 64, 2048, 0.125, 8, 64, true, false, true, 0,
            )),
        ),
        (
            "flash_partial_bytes(14, 2, 64, 2048, 0.125, 8, 64, knot, compact, !v8, 0)",
            fingerprint(&flash_partial_bytes(
                14, 2, 64, 2048, 0.125, 8, 64, true, true, false, 0,
            )),
        ),
        (
            "flash_partial_bytes(14, 2, 64, 2048, 0.125, 8, 64, !knot, !compact, !v8, 0)",
            fingerprint(&flash_partial_bytes(
                14, 2, 64, 2048, 0.125, 8, 64, false, false, false, 0,
            )),
        ),
    ]
}

/// The pins at the merge base `070e17c2` (origin/main), measured on that tree by a probe that
/// calls the same six builders: the fork's own `2a6c4c17` pins do not survive the upstream sync,
/// which reworked `pool_fill` (per-8-block K scales, then the int4 K carrier) and
/// `flash_partial` before it (the last move is PR 115's barrier: a sync adds words, the
/// per-form byte footprint is unchanged). These values are what the restored int8-V form must leave
/// untouched: measured again after the restoration, every row is identical.
const PRE_ITEM_PINS: [Fingerprint; 6] = [
    (4301, 0x67e4_c699_b82f_8a25),
    (1621, 0x59aa_d141_253c_652b),
    (8698, 0x057e_61c0_2940_570e),
    (4460, 0xde4d_72bd_803d_b8a5),
    (4513, 0x1631_4198_9f03_0c2a),
    (4045, 0x211a_6507_c607_8ef2),
];

#[test]
fn the_pre_item_pool_fill_and_flash_partial_keep_the_merge_base_words() {
    let mut moved = 0usize;
    for ((name, got), want) in pre_item_modules().iter().zip(PRE_ITEM_PINS) {
        let same = *got == want;
        println!(
            "{} {name}: {} words, fnv {:#018x}",
            if same { "same" } else { "DIFF" },
            got.0,
            got.1
        );
        moved += usize::from(!same);
    }
    assert_eq!(
        moved, 0,
        "{moved} of the pre-item modules moved against their 070e17c2 pins"
    );
}

#[test]
fn the_int8_form_declares_the_psv_bindings() {
    let f16 = pool_fill_bytes(2, 256, 4096, 4, 64, 64);
    let v8 = pool_fill_v8_bytes(2, 256, 4096, 4, 64, 64);
    assert_eq!(
        bindings(&f16),
        (0..=7).collect::<Vec<_>>(),
        "the f16 fill's bindings"
    );
    assert_eq!(
        bindings(&v8),
        (0..=9).collect::<Vec<_>>(),
        "the int8 fill adds 8 = vsc (source) and 9 = psv (pool)"
    );
    let compact16 = flash_partial_bytes(16, 2, 256, 64, 0.125, 8, 4, true, true, false, 0);
    let compact_v8 = flash_partial_bytes(16, 2, 256, 64, 0.125, 8, 4, true, true, true, 0);
    assert_eq!(
        bindings(&compact16),
        (0..=10).collect::<Vec<_>>(),
        "compact f16: 0..7, kept 8, nkept 9, slot 10"
    );
    assert_eq!(
        bindings(&compact_v8),
        (0..=11).collect::<Vec<_>>(),
        "compact int8 V: binding 11 is the pool's psv"
    );
    let knot_v8 = flash_partial_bytes(16, 2, 256, 64, 0.125, 8, 4, true, false, true, 0);
    assert_eq!(
        bindings(&knot_v8),
        (0..=10).collect::<Vec<_>>(),
        "non-compact int8 V: the V scale rides binding 10"
    );
    let dense_v8 = flash_partial_bytes(16, 2, 256, 64, 0.125, 8, 64, false, false, true, 0);
    assert_eq!(
        bindings(&dense_v8),
        (0..=8).collect::<Vec<_>>(),
        "dense int8 V: the V scale rides binding 8"
    );
    // the int8 fill walks, and is the f16 body plus the scale copy: longer by whole instructions
    let (nf, nv) = (words(&f16).len(), words(&v8).len());
    println!(
        "pool_fill: f16 {nf} words, int8 {nv} words (+{}: two descriptors and the scale copy)",
        nv - nf
    );
    assert!(
        nv > nf,
        "the int8 form carries the scale copy the f16 form has no plane for"
    );
}

/// The qwen4exp chain's geometry, read off its `basis_identity` shapes (hidden 2048: 16 q heads
/// over 2 kv heads of 256) and the per-layer footprint item 579's device record states (15,440
/// B/position at f16 V over the model's attention layers = 1,544 per layer).
const CHAIN: (usize, usize, usize) = (2, 256, 10); // (nkv, hd, attention layers)

/// The device KV's bytes per position per layer at `(nkv, hd)`: K int8 + its f32 scale, V at f16
/// or at int8 + its f32 scale — the allocation formulas the serving chain's `gpu.rs` sizes its
/// planes by (`kn·tmax` K, `nkv·tmax·4` sk, `kn·tmax·2` f16 V or `kn·tmax` + `nkv·tmax·4`).
fn bytes_per_position_layer(nkv: usize, hd: usize, int8_v: bool) -> usize {
    let kn = nkv * hd;
    if int8_v {
        kn + 4 * nkv + kn + 4 * nkv
    } else {
        kn + 4 * nkv + 2 * kn
    }
}

/// `part` per cent of `whole`, to a tenth: integer per-mille, so no `usize → f64` cast.
fn pct(part: usize, whole: usize) -> f64 {
    f64::from(u32::try_from(1000 * part / whole).expect("a per-mille under 2^32")) / 10.0
}

#[test]
fn kv_bytes_per_position_at_the_chain_geometry() {
    let (nkv, hd, layers) = CHAIN;
    let f16 = bytes_per_position_layer(nkv, hd, false);
    let int8 = bytes_per_position_layer(nkv, hd, true);
    assert_eq!(f16, 1_544, "the f16-V layer: K 512 + sk 8 + V 1024");
    assert_eq!(
        int8, 1_040,
        "the int8-V layer: K 512 + sk 8 + V 512 + psv 8"
    );
    assert_eq!(
        f16 * layers,
        15_440,
        "item 579's 15,440 B/position on the card"
    );
    assert_eq!(
        int8 * layers,
        10_400,
        "the serving-boundary int8 K/V record's 10,400 B/position"
    );
    println!(
        "chain geometry nkv {nkv} hd {hd}, {layers} attention layers: f16 V {f16} B/position/layer = {} B/position; int8 V {int8} = {} B/position ({:.1}%)",
        f16 * layers,
        int8 * layers,
        pct(int8, f16)
    );
    // the compact pool: the same planes at `pblk` blocks of `blk` positions instead of `tmax`,
    // so the resident bytes are the per-position figure times the pool's span
    let (tmax, blk, pblk) = (4096usize, 4usize, 64usize);
    let dense16 = f16 * tmax;
    let dense8 = int8 * tmax;
    let pool8 = int8 * pblk * blk;
    println!(
        "per layer at tmax {tmax}: dense f16 V {dense16} B, dense int8 V {dense8} B; compact pool of {pblk} blocks x {blk} = {} positions at int8 V: {pool8} B ({:.1}% of the dense int8 store)",
        pblk * blk,
        pct(pool8, dense8)
    );
    assert_eq!(pool8, int8 * pblk * blk);
    assert_eq!(
        dense8 * layers,
        42_598_400,
        "10 layers of dense int8 KV at tmax 4096 = 40.6 MiB"
    );
}
