//! ggml quant block geometry and integer code unpacking for GGUF tensor payloads.
//!
//! Ported from the served inference path in the sibling `fold` tree
//! (`fold/bedrock/src/serve/gguf.rs`, which in turn transliterates
//! `llama.cpp/ggml/src/ggml-quants.c`). The arithmetic is the reference arithmetic; this module
//! keeps the reproducibility contract by factoring every field offset and integer code unpack out
//! of the float scaling.
//!
//! Refusal is explicit: every length is checked against the block geometry and every failure is a
//! [`QuantError`]. There is no indexing before a bounds check and no panic on the data path.
//!
//! Implements the `F32`, `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` and
//! `IQ4_XS` formats, and the geometry and type ids of the six low-bit faces `Q1_0`, `Q2_0`, `PQ2_0`, `TQ2_0`,
//! `TQ1_0` and `PTQ1_0` (whose fixed-point row dequantizers live in `crate::engine::num::dequant`).
//! `IQ4_XS` is the first codebook i-quant ported here: its 16-entry `IQ4_NL` lattice is a constant
//! table, so the block decodes with a lookup and no trained grid. The seven as-stored carriers of
//! the GSQ-RCO build follow the same shape (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ3_XXS`,
//! `IQ3_S`, `IQ1_M`): a code is an index into a table of four or eight int8 values (`iq_grids`, a
//! FORMAT constant like `KVALUES_IQ4NL`), never a weight, and the block decodes with a lookup and
//! a per-16 or per-32 scale code.

/// Weights per k-quant super-block (ggml `QK_K`).
pub const QK_K: usize = 256;

// The IQ2/IQ1 lattice tables live in a sibling file. `#[path]` is written relative to this file,
// so it resolves to the same `nous/src/format/iq_grids.rs` whether this module is
// `crate::format::quant` or the extraction unit's `#[path]`-declared root module (the
// `dequant_lowbit.rs` precedent).
#[path = "iq_grids.rs"]
pub mod iq_grids;
pub use iq_grids::{
    IQ1M_DELTA, IQ1S_DELTA, IQ1_S_GRID, IQ2_S_GRID, IQ2_XS_GRID, IQ2_XXS_GRID, IQ3_S_GRID,
    IQ3_XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
};

/// ggml `F32`.
pub const GGML_TYPE_F32: u32 = 0;
/// ggml `F16`.
pub const GGML_TYPE_F16: u32 = 1;
/// ggml `BF16`: the high 16 bits of an IEEE binary32, one weight per element.
pub const GGML_TYPE_BF16: u32 = 30;
/// ggml `Q8_0`.
pub const GGML_TYPE_Q8_0: u32 = 8;
/// ggml `Q5_0`.
pub const GGML_TYPE_Q5_0: u32 = 6;
/// ggml `Q2_K`.
pub const GGML_TYPE_Q2_K: u32 = 10;
/// ggml `Q3_K`.
pub const GGML_TYPE_Q3_K: u32 = 11;
/// ggml `Q4_K`.
pub const GGML_TYPE_Q4_K: u32 = 12;
/// ggml `Q5_K` (`ggml.h` at `af6528e`: `GGML_TYPE_Q5_K = 13`): a 256-weight affine super-block
/// `w = d·sc·q − dmin·m` over UNSIGNED five-bit codes, the Q4_K scale packing beside a `qh` bit
/// plane (Orca item 728's as-stored carrier on the DP4A chain).
pub const GGML_TYPE_Q5_K: u32 = 13;
/// ggml `Q6_K`.
pub const GGML_TYPE_Q6_K: u32 = 14;
/// ggml `IQ4_XS`: 4-bit codes indexing the 16-entry `IQ4_NL` lattice, with a per-32 sub-block
/// 6-bit scale and one fp16 super-block scale.
pub const GGML_TYPE_IQ4_XS: u32 = 23;
/// ggml `IQ4_NL`: 32 four-bit codes indexing the same 16-entry lattice, one fp16 scale.
pub const GGML_TYPE_IQ4_NL: u32 = 20;
/// ggml `IQ2_XXS`: 32-weight sub-blocks of four 8-bit indices into the 256-entry `IQ2_XXS` lattice
/// with 7-bit sign patterns, one 4-bit scale code per sub-block and one fp16 block scale.
pub const GGML_TYPE_IQ2_XXS: u32 = 16;
/// ggml `IQ2_XS`: 32-weight sub-blocks of four 9-bit indices into the 512-entry `IQ2_XS` lattice
/// with 7-bit sign patterns, two 4-bit scale codes per sub-block (one per 16 weights).
pub const GGML_TYPE_IQ2_XS: u32 = 17;
/// ggml `IQ3_XXS`: 32-weight sub-blocks of eight 8-bit indices into the 256-entry `IQ3_XXS`
/// lattice of four lanes, a 7-bit sign pattern per 8-weight group, one 4-bit scale code per
/// sub-block (llama.cpp `ggml.h` at `af6528e`: `GGML_TYPE_IQ3_XXS = 18`).
pub const GGML_TYPE_IQ3_XXS: u32 = 18;
/// ggml `IQ1_S`: 32-weight sub-blocks of four 11-bit indices into the 2048-entry `IQ1_S` lattice
/// of `{-1, 0, 1}` values offset by `±1/8`, one 3-bit scale code per sub-block.
pub const GGML_TYPE_IQ1_S: u32 = 19;
/// ggml `IQ3_S`: 32-weight sub-blocks of eight 9-bit indices into the 512-entry `IQ3_S` lattice
/// of four lanes, raw sign bytes, one 4-bit scale code per sub-block (`GGML_TYPE_IQ3_S = 21`).
pub const GGML_TYPE_IQ3_S: u32 = 21;
/// ggml `IQ2_S`: 32-weight sub-blocks of four 10-bit indices into the 1024-entry `IQ2_S` lattice
/// with raw sign bytes, two 4-bit scale codes per sub-block.
pub const GGML_TYPE_IQ2_S: u32 = 22;
/// ggml `IQ1_M`: 32-weight sub-blocks of four 11-bit indices into the `IQ1_S` lattice with the
/// `±1/8` delta, two 3-bit scale codes per sub-block and the `f16` block scale scattered over the
/// high nibbles of the `scales` bytes (`GGML_TYPE_IQ1_M = 29`).
pub const GGML_TYPE_IQ1_M: u32 = 29;
/// ggml `TQ1_0` (ternary base-3 trits, 256 weights per block).
pub const GGML_TYPE_TQ1_0: u32 = 34;
/// ggml `TQ2_0` (four-level 2-bit ternary codes, 256 weights per block).
pub const GGML_TYPE_TQ2_0: u32 = 35;
/// ggml `Q1_0` (one signed bit, 128 weights per block).
pub const GGML_TYPE_Q1_0: u32 = 41;
/// ggml `Q2_0` (four-level 2-bit codes, 64 weights per block).
pub const GGML_TYPE_Q2_0: u32 = 42;
/// ggml `PQ2_0` (fork-private `Q2_0` at 128 weights per block).
pub const GGML_TYPE_PQ2_0: u32 = 142;
/// ggml `PTQ1_0` (fork-private ternary base-3 trits, 128 weights per block).
pub const GGML_TYPE_PTQ1_0: u32 = 143;

/// Weights per Q8_0 block: one `f16` scale and 32 `i8` codes.
pub const Q8_0_QK: usize = 32;
/// Bytes per Q8_0 block.
pub const Q8_0_BLOCK_BYTES: usize = 2 + 32;
/// Weights per Q5_0 block: one `f16` scale, a 4-byte high-bit plane and 16 bytes of nibbles.
pub const Q5_0_QK: usize = Q8_0_QK;
/// Bytes per Q5_0 block: `f16 d`, `qh[4]`, `qs[16]`.
pub const Q5_0_BLOCK_BYTES: usize = 2 + 4 + Q5_0_QK / 2;
/// Bytes per Q2_K super-block: `scales[16]`, `qs[64]`, `f16 d`, `f16 dmin`.
pub const Q2_K_BLOCK_BYTES: usize = QK_K / 16 + QK_K / 4 + 4;
/// Bytes per Q3_K super-block: `hmask[32]`, `qs[64]`, `scales[12]`, `f16 d`.
pub const Q3_K_BLOCK_BYTES: usize = QK_K / 8 + QK_K / 4 + 12 + 2;
/// Bytes per Q4_K super-block: `f16 d`, `f16 dmin`, `scales[12]`, `qs[128]`.
pub const Q4_K_BLOCK_BYTES: usize = 2 + 2 + 12 + QK_K / 2;
/// Weights per Q5_K super-block (ggml `QK_K`).
pub const Q5_K_QK: usize = QK_K;
/// Byte offset of a Q5_K block's 32 `qh` high-bit bytes: `f16 d`, `f16 dmin`, `scales[12]`.
pub const Q5_K_QH_OFF: usize = 2 + 2 + 12;
/// Byte offset of a Q5_K block's 128 packed low-nibble bytes (`qs`): `qh` follows `scales`.
pub const Q5_K_QS_OFF: usize = Q5_K_QH_OFF + QK_K / 8;
/// Bytes per Q5_K super-block: `f16 d`, `f16 dmin`, `scales[12]`, `qh[32]`, `qs[128]` (ggml
/// `sizeof(block_q5_K)` at `af6528e`: `2·sizeof(ggml_half) + K_SCALE_SIZE + QK_K/2 + QK_K/8`).
pub const Q5_K_BLOCK_BYTES: usize = Q5_K_QS_OFF + QK_K / 2;
/// Bytes per Q6_K super-block: `ql[128]`, `qh[64]`, `scales[16]`, `f16 d`.
pub const Q6_K_BLOCK_BYTES: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
/// Bytes of the packed 6-bit `scales`/`mins` field of a `Q4_K` block (ggml `K_SCALE_SIZE`).
pub const Q4_K_SCALE_SIZE: usize = 12;
/// Weights per `IQ4_XS` block (ggml `QK_K`).
pub const IQ4_XS_QK: usize = QK_K;
/// Sub-blocks of 32 weights in one `IQ4_XS` block: one 6-bit scale each (ggml `QK_K/32`).
pub const IQ4_XS_GROUPS: usize = QK_K / 32;
/// Bytes per `IQ4_XS` block: `f16 d`, `u16 scales_h`, `scales_l[QK_K/64]`, `qs[QK_K/2]`.
pub const IQ4_XS_BLOCK_BYTES: usize = 2 + 2 + QK_K / 64 + QK_K / 2;
/// The fixed 16-entry int8 `IQ4_NL` lattice (llama.cpp `kvalues_iq4nl`, `ggml-common.h`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
/// Weights per `IQ4_NL` block (ggml `QK4_NL`).
pub const IQ4_NL_QK: usize = 32;
/// Bytes per `IQ4_NL` block: `f16 d`, `qs[16]`.
pub const IQ4_NL_BLOCK_BYTES: usize = 2 + IQ4_NL_QK / 2;
/// 32-weight sub-blocks in one `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_S` block (ggml `QK_K/32`); each
/// holds four 8-weight lattice groups.
pub const IQ2_GROUPS: usize = QK_K / 32;
/// Weights per `IQ2_XXS` block (ggml `QK_K`).
pub const IQ2_XXS_QK: usize = QK_K;
/// Bytes per `IQ2_XXS` block: `f16 d`, `qs[QK_K/8]` as `uint16` (eight 8-byte sub-blocks).
pub const IQ2_XXS_BLOCK_BYTES: usize = 2 + 2 * (QK_K / 8);
/// Weights per `IQ2_XS` block (ggml `QK_K`).
pub const IQ2_XS_QK: usize = QK_K;
/// Bytes per `IQ2_XS` block: `f16 d`, `qs[QK_K/8]` as `uint16`, `scales[QK_K/32]`.
pub const IQ2_XS_BLOCK_BYTES: usize = 2 + 2 * (QK_K / 8) + QK_K / 32;
/// Weights per `IQ2_S` block (ggml `QK_K`).
pub const IQ2_S_QK: usize = QK_K;
/// Bytes per `IQ2_S` block: `f16 d`, `qs[QK_K/4]` (32 index bytes then 32 sign bytes),
/// `qh[QK_K/32]`, `scales[QK_K/32]`.
pub const IQ2_S_BLOCK_BYTES: usize = 2 + QK_K / 4 + QK_K / 32 + QK_K / 32;
/// Weights per `IQ1_S` block (ggml `QK_K`).
pub const IQ1_S_QK: usize = QK_K;
/// Bytes per `IQ1_S` block: `f16 d`, `qs[QK_K/8]`, `qh[QK_K/32]` as `uint16`.
pub const IQ1_S_BLOCK_BYTES: usize = 2 + QK_K / 8 + 2 * (QK_K / 32);
/// The largest `|lattice|` over the three IQ2 grids: every byte of `IQ2_XXS_GRID`, `IQ2_XS_GRID`
/// and `IQ2_S_GRID` is one of `{8, 25, 43}`.
pub const IQ2_LATTICE_MAX: i32 = 43;
/// The largest `|lattice|` of `IQ1_S` in the kernel's units `8·(g + δ)`: `{9, 7, 1}`.
pub const IQ1_S_LATTICE_MAX: i32 = 9;
/// 32-weight sub-blocks in one `IQ3_XXS`/`IQ3_S`/`IQ1_M` block (ggml `QK_K/32`); each holds four
/// 8-weight lattice groups, an `IQ3` group reading two 4-lane entries.
pub const IQ3_GROUPS: usize = QK_K / 32;
/// Weights per `IQ3_XXS` block (ggml `QK_K`).
pub const IQ3_XXS_QK: usize = QK_K;
/// Bytes per `IQ3_XXS` block: `f16 d`, `qs[3·QK_K/8]` (64 index bytes, then eight sign/scale
/// words).
pub const IQ3_XXS_BLOCK_BYTES: usize = 2 + 3 * (QK_K / 8);
/// Weights per `IQ3_S` block (ggml `QK_K`).
pub const IQ3_S_QK: usize = QK_K;
/// Scale bytes of an `IQ3_S` block (ggml `IQ3S_N_SCALE = QK_K/64`): two 4-bit codes each.
pub const IQ3_S_N_SCALE: usize = QK_K / 64;
/// Bytes per `IQ3_S` block: `f16 d`, `qs[QK_K/4]`, `qh[QK_K/32]`, `signs[QK_K/8]`,
/// `scales[QK_K/64]`.
pub const IQ3_S_BLOCK_BYTES: usize = 2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + IQ3_S_N_SCALE;
/// Weights per `IQ1_M` block (ggml `QK_K`).
pub const IQ1_M_QK: usize = QK_K;
/// Bytes per `IQ1_M` block: `qs[QK_K/8]`, `qh[QK_K/32]` as `uint16`, `scales[QK_K/32]`; no `d`
/// field (the `f16` scale rides the `scales` nibbles).
pub const IQ1_M_BLOCK_BYTES: usize = QK_K / 8 + 2 * (QK_K / 32) + QK_K / 32;
/// The largest `|lattice|` of `IQ3_XXS`: every byte of `IQ3_XXS_GRID` is one of
/// `{4, 12, 20, 28, 36, 44, 52, 62}`.
pub const IQ3_XXS_LATTICE_MAX: i32 = 62;
/// The largest `|lattice|` of `IQ3_S`: every byte of `IQ3_S_GRID` is one of `{1, 3, …, 15}`.
pub const IQ3_S_LATTICE_MAX: i32 = 15;

/// Weights per Q1_0 block: one `f16` scale and 16 packed sign bits.
pub const Q1_0_QK: usize = 128;
/// Bytes per Q1_0 block: `f16 d`, `qs[16]`.
pub const Q1_0_BLOCK_BYTES: usize = 2 + Q1_0_QK / 8;
/// Weights per Q2_0 block: one `f16` scale and 16 packed two-bit codes.
pub const Q2_0_QK: usize = 64;
/// Bytes per Q2_0 block: `f16 d`, `qs[16]`.
pub const Q2_0_BLOCK_BYTES: usize = 2 + Q2_0_QK / 4;
/// Weights per PQ2_0 block: one `f16` scale and 32 packed two-bit codes.
pub const PQ2_0_QK: usize = 128;
/// Bytes per PQ2_0 block: `f16 d`, `qs[32]`.
pub const PQ2_0_BLOCK_BYTES: usize = 2 + PQ2_0_QK / 4;
/// Weights per TQ2_0 block: 64 packed two-bit bytes and one `f16` scale.
pub const TQ2_0_QK: usize = 256;
/// Bytes per TQ2_0 block: `qs[64]`, `f16 d`.
pub const TQ2_0_BLOCK_BYTES: usize = TQ2_0_QK / 4 + 2;
/// Weights per TQ1_0 block: 240 base-3 trits in `qs` and 16 in `qh`.
pub const TQ1_0_QK: usize = 256;
/// Bytes per TQ1_0 block: `qs[48]`, `qh[4]`, `f16 d`.
pub const TQ1_0_BLOCK_BYTES: usize = (TQ1_0_QK - 4 * TQ1_0_QK / 64) / 5 + TQ1_0_QK / 64 + 2;
/// Weights per PTQ1_0 block: 120 base-3 trits in `qs` and 8 in `qh`.
pub const PTQ1_0_QK: usize = 128;
/// Bytes per PTQ1_0 block: `qs[24]`, `qh[2]`, `f16 d`.
pub const PTQ1_0_BLOCK_BYTES: usize = (PTQ1_0_QK - 4 * PTQ1_0_QK / 64) / 5 + PTQ1_0_QK / 64 + 2;

/// A refused quant operation. Integer-only so callers can match without formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantError {
    /// A block or payload was shorter than the geometry requires.
    Truncated {
        /// Bytes the geometry requires.
        need: usize,
        /// Bytes actually available.
        have: usize,
    },
    /// The ggml type id has no geometry in this module.
    UnknownType(u32),
    /// A length or byte count did not fit the target integer width.
    LengthOverflow,
}

impl core::fmt::Display for QuantError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            QuantError::Truncated { need, have } => {
                write!(f, "truncated: need {need} bytes, have {have}")
            }
            QuantError::UnknownType(t) => write!(f, "unknown ggml type {t}"),
            QuantError::LengthOverflow => write!(f, "length overflow"),
        }
    }
}

impl std::error::Error for QuantError {}

/// `(weights per block, bytes per block)` for every type this module implements, or `None`.
///
/// One table, so the directory's size arithmetic, the payload read and the dequantizer dispatch
/// cannot drift apart.
pub fn block_geom(t: u32) -> Option<(usize, usize)> {
    Some(match t {
        GGML_TYPE_F32 => (1, 4),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => (1, 2),
        GGML_TYPE_Q5_0 => (Q5_0_QK, Q5_0_BLOCK_BYTES),
        GGML_TYPE_Q8_0 => (Q8_0_QK, Q8_0_BLOCK_BYTES),
        GGML_TYPE_Q2_K => (QK_K, Q2_K_BLOCK_BYTES),
        GGML_TYPE_Q3_K => (QK_K, Q3_K_BLOCK_BYTES),
        GGML_TYPE_Q4_K => (QK_K, Q4_K_BLOCK_BYTES),
        GGML_TYPE_Q5_K => (Q5_K_QK, Q5_K_BLOCK_BYTES),
        GGML_TYPE_Q6_K => (QK_K, Q6_K_BLOCK_BYTES),
        GGML_TYPE_IQ4_XS => (IQ4_XS_QK, IQ4_XS_BLOCK_BYTES),
        GGML_TYPE_IQ4_NL => (IQ4_NL_QK, IQ4_NL_BLOCK_BYTES),
        GGML_TYPE_IQ2_XXS => (IQ2_XXS_QK, IQ2_XXS_BLOCK_BYTES),
        GGML_TYPE_IQ2_XS => (IQ2_XS_QK, IQ2_XS_BLOCK_BYTES),
        GGML_TYPE_IQ2_S => (IQ2_S_QK, IQ2_S_BLOCK_BYTES),
        GGML_TYPE_IQ1_S => (IQ1_S_QK, IQ1_S_BLOCK_BYTES),
        GGML_TYPE_IQ3_XXS => (IQ3_XXS_QK, IQ3_XXS_BLOCK_BYTES),
        GGML_TYPE_IQ3_S => (IQ3_S_QK, IQ3_S_BLOCK_BYTES),
        GGML_TYPE_IQ1_M => (IQ1_M_QK, IQ1_M_BLOCK_BYTES),
        GGML_TYPE_Q1_0 => (Q1_0_QK, Q1_0_BLOCK_BYTES),
        GGML_TYPE_Q2_0 => (Q2_0_QK, Q2_0_BLOCK_BYTES),
        GGML_TYPE_PQ2_0 => (PQ2_0_QK, PQ2_0_BLOCK_BYTES),
        GGML_TYPE_TQ2_0 => (TQ2_0_QK, TQ2_0_BLOCK_BYTES),
        GGML_TYPE_TQ1_0 => (TQ1_0_QK, TQ1_0_BLOCK_BYTES),
        GGML_TYPE_PTQ1_0 => (PTQ1_0_QK, PTQ1_0_BLOCK_BYTES),
        _ => return None,
    })
}

/// The human-readable ggml type name, for diagnostics only.
pub fn ggml_type_name(t: u32) -> String {
    match t {
        GGML_TYPE_F32 => String::from("F32"),
        GGML_TYPE_F16 => String::from("F16"),
        GGML_TYPE_BF16 => String::from("BF16"),
        GGML_TYPE_Q8_0 => String::from("Q8_0"),
        GGML_TYPE_Q5_0 => String::from("Q5_0"),
        GGML_TYPE_Q2_K => String::from("Q2_K"),
        GGML_TYPE_Q3_K => String::from("Q3_K"),
        GGML_TYPE_Q4_K => String::from("Q4_K"),
        GGML_TYPE_Q5_K => String::from("Q5_K"),
        GGML_TYPE_Q6_K => String::from("Q6_K"),
        GGML_TYPE_IQ4_XS => String::from("IQ4_XS"),
        GGML_TYPE_IQ4_NL => String::from("IQ4_NL"),
        GGML_TYPE_IQ2_XXS => String::from("IQ2_XXS"),
        GGML_TYPE_IQ2_XS => String::from("IQ2_XS"),
        GGML_TYPE_IQ2_S => String::from("IQ2_S"),
        GGML_TYPE_IQ1_S => String::from("IQ1_S"),
        GGML_TYPE_IQ3_XXS => String::from("IQ3_XXS"),
        GGML_TYPE_IQ3_S => String::from("IQ3_S"),
        GGML_TYPE_IQ1_M => String::from("IQ1_M"),
        GGML_TYPE_Q1_0 => String::from("Q1_0"),
        GGML_TYPE_Q2_0 => String::from("Q2_0"),
        GGML_TYPE_PQ2_0 => String::from("PQ2_0"),
        GGML_TYPE_TQ2_0 => String::from("TQ2_0"),
        GGML_TYPE_TQ1_0 => String::from("TQ1_0"),
        GGML_TYPE_PTQ1_0 => String::from("PTQ1_0"),
        _ => String::from("UNKNOWN"),
    }
}

/// Number of storage blocks for `n_elements` weights of type `t`, checked.
pub fn block_count(t: u32, n_elements: u64) -> Result<u64, QuantError> {
    let (qk, _) = block_geom(t).ok_or(QuantError::UnknownType(t))?;
    let qk = qk as u64;
    // `n.div_ceil(qk)` without an intermediate `n + qk - 1` that could overflow.
    let whole = n_elements / qk;
    Ok(whole + u64::from(n_elements % qk != 0))
}

/// Storage bytes for `n_elements` weights of type `t`, checked for overflow.
///
/// This is the directory-size computation: a corrupt element count that overflows `u64` refuses
/// rather than wrapping.
pub fn required_bytes(t: u32, n_elements: u64) -> Result<u64, QuantError> {
    let (_, bb) = block_geom(t).ok_or(QuantError::UnknownType(t))?;
    block_count(t, n_elements)?
        .checked_mul(bb as u64)
        .ok_or(QuantError::LengthOverflow)
}

/// Exact IEEE-754 half → single conversion (inverse of the storage narrowing). Every `u16` maps to
/// a defined `f32`; NaN payloads collapse to the canonical quiet NaN, matching the reference.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let e = (h >> 10) & 0x1F;
    let m = u32::from(h & 0x3FF);
    match (e, m) {
        (0, 0) => f32::from_bits(sign),
        (0, _) => {
            let v = m as f32 * 5.960_464_5e-8;
            if sign != 0 {
                -v
            } else {
                v
            }
        }
        (0x1F, 0) => f32::from_bits(sign | 0x7F80_0000),
        (0x1F, _) => f32::from_bits(sign | 0x7FC0_0000),
        _ => f32::from_bits(sign | ((u32::from(e) + 112) << 23) | (m << 13)),
    }
}

// ── checked little-endian readers ───────────────────────────────────────────────────────────────

fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn f16le(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16le(b, i))
}

#[inline]
fn need(blk: &[u8], n: usize) -> Result<(), QuantError> {
    if blk.len() < n {
        Err(QuantError::Truncated {
            need: n,
            have: blk.len(),
        })
    } else {
        Ok(())
    }
}

// ── Q8_0 ────────────────────────────────────────────────────────────────────────────────────────

/// The 32 signed codes of Q8_0 block `b` in `raw`.
pub fn q8_0_codes(raw: &[u8], b: usize) -> Result<[i8; Q8_0_QK], QuantError> {
    let o = b
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or(QuantError::LengthOverflow)?;
    need(raw, o + Q8_0_BLOCK_BYTES)?;
    let mut out = [0i8; Q8_0_QK];
    let mut j = 0usize;
    while j < Q8_0_QK {
        out[j] = raw[o + 2 + j] as i8;
        j += 1;
    }
    Ok(out)
}

/// The `f16` scale of Q8_0 block `b`.
pub fn q8_0_scale(raw: &[u8], b: usize) -> Result<f32, QuantError> {
    let o = b
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or(QuantError::LengthOverflow)?;
    need(raw, o + Q8_0_BLOCK_BYTES)?;
    Ok(f16le(raw, o))
}

// ── Q5_0 ────────────────────────────────────────────────────────────────────────────────────────

// A Q5_0 block is `f16 d`, then `qh[4]` (the fifth, high bit of each code, one bit per code) and
// then `qs[16]` (two 4-bit low nibbles per byte). ggml reads `qh` as one little-endian `u32`; the
// low-plane code `j` takes bit `j` and the high-plane code `QK/2 + j` takes bit `16 + j`.

/// The raw little-endian `f16` bits of the Q5_0 scale `d` in block `blk`.
///
/// Integer accessor for a fixed-point reader: the caller converts the bits with
/// [`f16_to_f32`] or its own exact decoder.
pub fn q5_0_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, Q5_0_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// The 32 signed five-bit Q5_0 codes of `blk`, in output order (already offset by −16).
///
/// ggml order: `qs[j]` low nibble is output `j`, high nibble is output `QK/2 + j`; the fifth bit of
/// output `j` is bit `j` of `qh` and of output `QK/2 + j` is bit `16 + j`.
pub fn q5_0_codes(blk: &[u8]) -> Result<[i8; Q5_0_QK], QuantError> {
    need(blk, Q5_0_BLOCK_BYTES)?;
    let qh = &blk[2..6];
    let qs = &blk[6..6 + Q5_0_QK / 2];
    let mut out = [0i8; Q5_0_QK];
    let mut j = 0usize;
    while j < Q5_0_QK / 2 {
        let nib = qs[j];
        let lo_bit = (qh[j / 8] >> (j % 8)) & 1;
        let hi_bit = (qh[2 + j / 8] >> (j % 8)) & 1;
        let lo = (nib & 0xF) | (lo_bit << 4);
        let hi = (nib >> 4) | (hi_bit << 4);
        out[j] = (i32::from(lo) - 16) as i8;
        out[Q5_0_QK / 2 + j] = (i32::from(hi) - 16) as i8;
        j += 1;
    }
    Ok(out)
}

/// The `f16` scale of Q5_0 block `b`, matching [`q8_0_scale`].
pub fn q5_0_scale(raw: &[u8], b: usize) -> Result<f32, QuantError> {
    let o = b
        .checked_mul(Q5_0_BLOCK_BYTES)
        .ok_or(QuantError::LengthOverflow)?;
    need(raw, o + Q5_0_BLOCK_BYTES)?;
    Ok(f16le(raw, o))
}

// ── Q2_K ────────────────────────────────────────────────────────────────────────────────────────

/// The sixteen packed `(scale, min)` bytes of a Q2_K block, in output-group order.
pub fn q2_k_scales(blk: &[u8]) -> Result<[u8; 16], QuantError> {
    need(blk, QK_K / 16)?;
    let mut out = [0u8; 16];
    out.copy_from_slice(&blk[..16]);
    Ok(out)
}

/// Split one packed Q2_K `(scale, min)` byte: low nibble is the scale, high nibble the min.
pub fn q2_k_scale_min(sc: u8) -> (u8, u8) {
    (sc & 0xF, sc >> 4)
}

/// The raw little-endian `f16` bits of the Q2_K scale `d`.
pub fn q2_k_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, Q2_K_BLOCK_BYTES)?;
    Ok(u16le(blk, QK_K / 16 + QK_K / 4))
}

/// The raw little-endian `f16` bits of the Q2_K minimum scale `dmin`.
pub fn q2_k_dmin(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, Q2_K_BLOCK_BYTES)?;
    Ok(u16le(blk, QK_K / 16 + QK_K / 4 + 2))
}

/// The 256 two-bit `Q2_K` codes, in output order (sixteen groups of sixteen).
pub fn q2_k_codes(blk: &[u8]) -> Result<[u8; QK_K], QuantError> {
    need(blk, QK_K / 16 + QK_K / 4)?;
    let qs = &blk[QK_K / 16..QK_K / 16 + QK_K / 4];
    let mut out = [0u8; QK_K];
    let mut y = 0usize;
    let mut half = 0usize;
    while half < 2 {
        let base = half * 32;
        let mut shift = 0u32;
        let mut round = 0usize;
        while round < 4 {
            let mut plane = 0usize;
            while plane < 2 {
                let lo = plane * 16;
                let mut l = 0usize;
                while l < 16 {
                    out[y] = (qs[base + l + lo] >> shift) & 3;
                    y += 1;
                    l += 1;
                }
                plane += 1;
            }
            shift += 2;
            round += 1;
        }
        half += 1;
    }
    Ok(out)
}

/// Q2_K → `f32`: `w = d·(sc & 0xF)·q − dmin·(sc >> 4)`, sixteen 16-weight groups.
pub fn dequant_q2_k_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, Q2_K_BLOCK_BYTES)?;
    let d = f16le(blk, QK_K / 16 + QK_K / 4);
    let dmin = f16le(blk, QK_K / 16 + QK_K / 4 + 2);
    let scales = q2_k_scales(blk)?;
    let codes = q2_k_codes(blk)?;
    let mut g = 0usize;
    while g < 16 {
        let sc = scales[g];
        let dl = d * f32::from(sc & 0xF);
        let ml = dmin * f32::from(sc >> 4);
        let mut l = 0usize;
        while l < 16 {
            out[g * 16 + l] = dl * f32::from(codes[g * 16 + l]) - ml;
            l += 1;
        }
        g += 1;
    }
    Ok(())
}

// ── Q3_K ────────────────────────────────────────────────────────────────────────────────────────

/// The sixteen signed 6-bit Q3_K group scales, decoded from the packed `scales[12]` shuffle.
pub fn q3_k_scales(blk: &[u8]) -> Result<[i8; 16], QuantError> {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    need(blk, Q3_K_BLOCK_BYTES)?;
    let sc_raw = &blk[QK_K / 8 + QK_K / 4..QK_K / 8 + QK_K / 4 + 12];
    let mut aux = [0u32; 4];
    let mut k = 0usize;
    while k < 3 {
        let o = 4 * k;
        aux[k] = u32::from_le_bytes([sc_raw[o], sc_raw[o + 1], sc_raw[o + 2], sc_raw[o + 3]]);
        k += 1;
    }
    let tmp = aux[2];
    let words = [
        (aux[0] & KMASK2) | ((tmp & KMASK1) << 4),
        (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let mut scales = [0i8; 16];
    let mut j = 0usize;
    while j < 16 {
        scales[j] = (words[j / 4] >> (8 * (j % 4))) as u8 as i8;
        j += 1;
    }
    Ok(scales)
}

/// The raw little-endian `f16` bits of the Q3_K scale `d`.
pub fn q3_k_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, Q3_K_BLOCK_BYTES)?;
    Ok(u16le(blk, QK_K / 8 + QK_K / 4 + 12))
}

/// The 256 signed `Q3_K` codes with the high bit folded in: `q − 4·[hmask bit clear]`.
pub fn q3_k_codes(blk: &[u8]) -> Result<[i8; QK_K], QuantError> {
    need(blk, Q3_K_BLOCK_BYTES)?;
    let hm = &blk[..QK_K / 8];
    let qs = &blk[QK_K / 8..QK_K / 8 + QK_K / 4];
    let mut out = [0i8; QK_K];
    let mut m = 1u32;
    let mut y = 0usize;
    let mut half = 0usize;
    while half < 2 {
        let base = half * 32;
        let mut shift = 0u32;
        let mut round = 0usize;
        while round < 4 {
            let mut plane = 0usize;
            while plane < 2 {
                let lo = plane * 16;
                let mut l = 0usize;
                while l < 16 {
                    let hi: i32 = if u32::from(hm[l + lo]) & m != 0 { 0 } else { 4 };
                    out[y] = (i32::from((qs[base + l + lo] >> shift) & 3) - hi) as i8;
                    y += 1;
                    l += 1;
                }
                plane += 1;
            }
            shift += 2;
            m <<= 1;
            round += 1;
        }
        half += 1;
    }
    Ok(out)
}

/// Q3_K → `f32`: `w = d·(sc − 32)·code`.
pub fn dequant_q3_k_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, Q3_K_BLOCK_BYTES)?;
    let d_all = f16le(blk, QK_K / 8 + QK_K / 4 + 12);
    let scales = q3_k_scales(blk)?;
    let codes = q3_k_codes(blk)?;
    let mut g = 0usize;
    while g < 16 {
        let dl = d_all * (f32::from(scales[g]) - 32.0);
        let mut l = 0usize;
        while l < 16 {
            out[g * 16 + l] = dl * f32::from(codes[g * 16 + l]);
            l += 1;
        }
        g += 1;
    }
    Ok(())
}

// ── Q4_K ────────────────────────────────────────────────────────────────────────────────────────

/// ggml `get_scale_min_k4`: the `j`-th of the eight packed 6-bit `(scale, min)` pairs, `j < 8`.
pub fn q4_k_scale_min(scales: &[u8; Q4_K_SCALE_SIZE], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// The 256 four-bit `Q4_K` codes, in output order: four 64-weight groups of 32 low nibbles then
/// 32 high nibbles over a shared 32-byte `qs` window.
pub fn q4_k_codes(blk: &[u8]) -> Result<[u8; QK_K], QuantError> {
    need(blk, Q4_K_BLOCK_BYTES)?;
    let qs = &blk[4 + Q4_K_SCALE_SIZE..];
    let mut out = [0u8; QK_K];
    let mut b = 0usize;
    while b < 4 {
        let mut l = 0usize;
        while l < 32 {
            out[64 * b + l] = qs[32 * b + l] & 0xF;
            out[64 * b + 32 + l] = qs[32 * b + l] >> 4;
            l += 1;
        }
        b += 1;
    }
    Ok(out)
}

/// The eight `(scale, min)` pairs of a Q4_K block, in output-group order (two groups per pair).
pub fn q4_k_scale_mins(blk: &[u8]) -> Result<[(u8, u8); 8], QuantError> {
    need(blk, 4 + Q4_K_SCALE_SIZE)?;
    let mut sc = [0u8; Q4_K_SCALE_SIZE];
    sc.copy_from_slice(&blk[4..4 + Q4_K_SCALE_SIZE]);
    let mut out = [(0u8, 0u8); 8];
    let mut j = 0usize;
    while j < 8 {
        out[j] = q4_k_scale_min(&sc, j);
        j += 1;
    }
    Ok(out)
}

/// Q4_K → `f32`: `w = d·sc·code − dmin·min`. Each 32-byte `qs` window serves two 32-weight groups,
/// low nibbles with pair `2b` and high nibbles with pair `2b+1` (ggml `get_scale_min_k4` order).
pub fn dequant_q4_k_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, Q4_K_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let dmin = f16le(blk, 2);
    let pairs = q4_k_scale_mins(blk)?;
    let codes = q4_k_codes(blk)?;
    let mut b = 0usize;
    while b < 4 {
        let (sl, ml) = pairs[2 * b];
        let (sh, mh) = pairs[2 * b + 1];
        let d1 = d * f32::from(sl);
        let m1 = dmin * f32::from(ml);
        let d2 = d * f32::from(sh);
        let m2 = dmin * f32::from(mh);
        let mut l = 0usize;
        while l < 32 {
            out[64 * b + l] = d1 * f32::from(codes[64 * b + l]) - m1;
            out[64 * b + 32 + l] = d2 * f32::from(codes[64 * b + 32 + l]) - m2;
            l += 1;
        }
        b += 1;
    }
    Ok(())
}

// ── Q6_K ────────────────────────────────────────────────────────────────────────────────────────

/// The sixteen signed Q6_K group scales (one per 16 output weights).
pub fn q6_k_scales(blk: &[u8]) -> Result<[i8; 16], QuantError> {
    need(blk, Q6_K_BLOCK_BYTES)?;
    let mut out = [0i8; 16];
    let mut k = 0usize;
    while k < 16 {
        out[k] = blk[QK_K / 2 + QK_K / 4 + k] as i8;
        k += 1;
    }
    Ok(out)
}

/// The raw little-endian `f16` bits of the Q6_K scale `d`.
pub fn q6_k_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, Q6_K_BLOCK_BYTES)?;
    Ok(u16le(blk, QK_K / 2 + QK_K / 4 + QK_K / 16))
}

/// The 256 signed six-bit `Q6_K` codes, in output order (already offset by −32).
pub fn q6_k_codes(blk: &[u8]) -> Result<[i8; QK_K], QuantError> {
    need(blk, Q6_K_BLOCK_BYTES)?;
    let ql = &blk[..QK_K / 2];
    let qh = &blk[QK_K / 2..QK_K / 2 + QK_K / 4];
    let mut out = [0i8; QK_K];
    let mut n = 0usize;
    while n < 2 {
        let qb64 = 64 * n;
        let qb32 = 32 * n;
        let mut l = 0usize;
        while l < 32 {
            let hi = qh[qb32 + l];
            let q1 = ((ql[qb64 + l] & 0xF) | (((hi >> 0) & 3) << 4)) as i32 - 32;
            let q2 = ((ql[qb64 + l + 32] & 0xF) | (((hi >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[qb64 + l] >> 4) | (((hi >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[qb64 + l + 32] >> 4) | (((hi >> 6) & 3) << 4)) as i32 - 32;
            out[128 * n + l] = q1 as i8;
            out[128 * n + l + 32] = q2 as i8;
            out[128 * n + l + 64] = q3 as i8;
            out[128 * n + l + 96] = q4 as i8;
            l += 1;
        }
        n += 1;
    }
    Ok(out)
}

/// Q6_K → `f32`: `w = d·sc·code`, sixteen 16-weight groups.
pub fn dequant_q6_k_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, Q6_K_BLOCK_BYTES)?;
    let d = f16le(blk, QK_K / 2 + QK_K / 4 + QK_K / 16);
    let scales = q6_k_scales(blk)?;
    let codes = q6_k_codes(blk)?;
    let mut g = 0usize;
    while g < 16 {
        let dl = d * f32::from(scales[g]);
        let mut l = 0usize;
        while l < 16 {
            out[g * 16 + l] = dl * f32::from(codes[g * 16 + l]);
            l += 1;
        }
        g += 1;
    }
    Ok(())
}

// ── Q5_K ────────────────────────────────────────────────────────────────────────────────────────

// A Q5_K block is `f16 d`, `f16 dmin`, `scales[12]` (the Q4_K family packing of eight 6-bit
// `(scale, min)` pairs), then `qh[32]` and `qs[128]`: weight `l` of pair `pair` (a 32-byte `qs`
// window) and parity `h` is the low (`h = 0`) or high (`h = 1`) nibble of `qs[32·pair + l]` with
// `qh[l]` bit `2·pair + h` as its fifth bit (llama.cpp `dequantize_row_q5_K`, ggml-quants.c at
// `af6528e`). The codes are UNSIGNED five-bit values; the slope is `d·sc`, the intercept `−dmin·m`.

/// The raw little-endian `f16` bits of the Q5_K super-block scale `d`.
pub fn q5_k_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, 4)?;
    Ok(u16le(blk, 0))
}

/// The raw little-endian `f16` bits of the Q5_K super-block min scale `dmin`.
pub fn q5_k_dmin(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, 4)?;
    Ok(u16le(blk, 2))
}

/// The eight `(scale, min)` pairs of a Q5_K block, in output-group order: the K-quant family
/// packing of `scales[12]` (llama.cpp `get_scale_min_k4`, the one decode [`q4_k_scale_min`]), one
/// pair per 32-weight group `g` (`sc_g` the slope's six-bit code, `m_g` the intercept's).
pub fn q5_k_scale_mins(blk: &[u8]) -> Result<[(u8, u8); 8], QuantError> {
    need(blk, Q5_K_QH_OFF)?;
    let mut sc = [0u8; Q4_K_SCALE_SIZE];
    sc.copy_from_slice(&blk[4..Q5_K_QH_OFF]);
    let mut out = [(0u8, 0u8); 8];
    let mut j = 0usize;
    while j < 8 {
        out[j] = q4_k_scale_min(&sc, j);
        j += 1;
    }
    Ok(out)
}

/// The 32 `qh` bytes of a Q5_K block, as stored: `qh[l]` bit `2·pair + h` is the fifth bit of
/// output `64·pair + 32·h + l`.
pub fn q5_k_qh(blk: &[u8]) -> Result<[u8; QK_K / 8], QuantError> {
    need(blk, Q5_K_QS_OFF)?;
    let mut out = [0u8; QK_K / 8];
    out.copy_from_slice(&blk[Q5_K_QH_OFF..Q5_K_QS_OFF]);
    Ok(out)
}

/// The 128 `qs` bytes of a Q5_K block, as stored: byte `32·pair + l` holds output
/// `64·pair + l`'s low nibble in its low half and output `64·pair + 32 + l`'s in its high half.
pub fn q5_k_qs(blk: &[u8]) -> Result<[u8; QK_K / 2], QuantError> {
    need(blk, Q5_K_BLOCK_BYTES)?;
    let mut out = [0u8; QK_K / 2];
    out.copy_from_slice(&blk[Q5_K_QS_OFF..Q5_K_BLOCK_BYTES]);
    Ok(out)
}

/// The 256 five-bit UNSIGNED `Q5_K` codes, in output order (`0..=31`): weight `l` of pair `pair`,
/// parity `h` is `((qs[32·pair + l] >> 4·h) & 0xF) | (((qh[l] >> (2·pair + h)) & 1) << 4)`.
pub fn q5_k_codes(blk: &[u8]) -> Result<[u8; QK_K], QuantError> {
    need(blk, Q5_K_BLOCK_BYTES)?;
    let qh = &blk[Q5_K_QH_OFF..Q5_K_QS_OFF];
    let qs = &blk[Q5_K_QS_OFF..Q5_K_BLOCK_BYTES];
    let mut out = [0u8; QK_K];
    let mut pair = 0usize;
    while pair < 4 {
        let mut l = 0usize;
        while l < 32 {
            let byte = qs[32 * pair + l];
            out[64 * pair + l] = (byte & 0xF) | (((qh[l] >> (2 * pair)) & 1) << 4);
            out[64 * pair + 32 + l] = (byte >> 4) | (((qh[l] >> (2 * pair + 1)) & 1) << 4);
            l += 1;
        }
        pair += 1;
    }
    Ok(out)
}

/// Q5_K → `f32` (the test oracle): `w = (d·sc)·q − dmin·m`, llama.cpp `dequantize_row_q5_K`'s
/// arithmetic and order (`d1 = d·sc`, `m1 = dmin·m`, `y = d1·q − m1`, `f32` throughout; `d1·q`
/// needs at most 22 significant bits, so no rounding precedes the one subtraction). Never on the
/// serving path.
pub fn dequant_q5_k_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, Q5_K_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let dmin = f16le(blk, 2);
    let pairs = q5_k_scale_mins(blk)?;
    let codes = q5_k_codes(blk)?;
    let mut g = 0usize;
    while g < 8 {
        let (sc, m) = pairs[g];
        let d1 = d * f32::from(sc);
        let m1 = dmin * f32::from(m);
        let mut l = 0usize;
        while l < 32 {
            out[32 * g + l] = d1 * f32::from(codes[32 * g + l]) - m1;
            l += 1;
        }
        g += 1;
    }
    Ok(())
}

// ── IQ4_XS ──────────────────────────────────────────────────────────────────────────────────────

/// The raw little-endian `f16` bits of the IQ4_XS super-block scale `d`.
pub fn iq4_xs_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ4_XS_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// The eight signed sub-block scales of an IQ4_XS block, in output order: the stored 6-bit
/// `ls` minus 32 (`llama.cpp dequantize_row_iq4_xs`: `dl = d * (ls - 32)`).
pub fn iq4_xs_scales(blk: &[u8]) -> Result<[i32; IQ4_XS_GROUPS], QuantError> {
    need(blk, IQ4_XS_BLOCK_BYTES)?;
    let scales_h = u16le(blk, 2);
    let mut out = [0i32; IQ4_XS_GROUPS];
    let mut ib = 0usize;
    while ib < IQ4_XS_GROUPS {
        let lo = (blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF;
        let hi = ((scales_h >> (2 * ib)) & 3) as u8;
        out[ib] = i32::from(lo | (hi << 4)) - 32;
        ib += 1;
    }
    Ok(out)
}

/// The 256 four-bit `IQ4_XS` codes, in output order: per 32-weight sub-block, the low nibbles of
/// the 16-byte `qs` window then the high nibbles.
pub fn iq4_xs_codes(blk: &[u8]) -> Result<[u8; QK_K], QuantError> {
    need(blk, IQ4_XS_BLOCK_BYTES)?;
    let mut out = [0u8; QK_K];
    let mut ib = 0usize;
    while ib < IQ4_XS_GROUPS {
        let mut j = 0usize;
        while j < 16 {
            let b = blk[8 + 16 * ib + j];
            out[32 * ib + j] = b & 0xF;
            out[32 * ib + j + 16] = b >> 4;
            j += 1;
        }
        ib += 1;
    }
    Ok(out)
}

/// IQ4_XS → `f32` (the test oracle): `w = d·(ls − 32)·lattice[code]`. Never on the serving path.
pub fn dequant_iq4_xs_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ4_XS_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let scales = iq4_xs_scales(blk)?;
    let codes = iq4_xs_codes(blk)?;
    let mut i = 0usize;
    while i < QK_K {
        let dl = d * scales[i / 32] as f32;
        out[i] = dl * f32::from(KVALUES_IQ4NL[usize::from(codes[i])]);
        i += 1;
    }
    Ok(())
}

/// The 32 four-bit `IQ4_NL` codes, in output order: the low nibbles of the 16-byte `qs` window
/// then the high nibbles.
pub fn iq4_nl_codes(blk: &[u8]) -> Result<[u8; IQ4_NL_QK], QuantError> {
    need(blk, IQ4_NL_BLOCK_BYTES)?;
    let mut out = [0u8; IQ4_NL_QK];
    let mut j = 0usize;
    while j < IQ4_NL_QK / 2 {
        out[j] = blk[2 + j] & 0xF;
        out[j + IQ4_NL_QK / 2] = blk[2 + j] >> 4;
        j += 1;
    }
    Ok(out)
}

/// The raw little-endian `f16` bits of the IQ4_NL scale `d`.
pub fn iq4_nl_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ4_NL_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// IQ4_NL → `f32` (the test oracle): `w = d·lattice[code]`. Never on the serving path.
pub fn dequant_iq4_nl_block(blk: &[u8], out: &mut [f32; IQ4_NL_QK]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ4_NL_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let codes = iq4_nl_codes(blk)?;
    let mut i = 0usize;
    while i < IQ4_NL_QK {
        out[i] = d * f32::from(KVALUES_IQ4NL[usize::from(codes[i])]);
        i += 1;
    }
    Ok(())
}

// ── IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S ─────────────────────────────────────────────────────────
//
// The as-stored carriers of the GSQ-RCO build. Each 256-weight block is eight 32-weight
// sub-blocks of four 8-weight lattice groups; a code is an INDEX into a table of int8
// values (`iq_grids`), so the weight is `scale · lattice[code][j] · sign` and the kernel looks the
// value up. The scale factors are small odd integers over a power of two: `d·(2·sub + 1)/2^k`
// with `sub` a 3- or 4-bit code (`IqGroup::slope_shift` names `k`), exact in Q32.32 and in f32
// (an `f16` times at most 31 needs 19 bits of mantissa; times a lattice value at most 62 needs
// 26). llama.cpp `dequantize_row_iq2_xxs`, `_iq2_xs`, `_iq2_s`, `_iq1_s`, `_iq3_xxs`, `_iq3_s`
// and `_iq1_m` at `af6528e` are the reference; the accessors below factor every field offset and
// bit unpack out of the arithmetic, and the `f32` rows are the test oracles.

/// Byte `j` (0..8) of an 8-vector lattice entry: the little-endian `uint64` of the IQ2/IQ1 grids,
/// as the unsigned byte the tables hold.
#[inline]
fn lattice_byte(entry: u64, j: usize) -> u8 {
    ((entry >> (8 * j)) & 0xff) as u8
}

/// Lane `j` (0..4) of a 4-lane lattice entry: the little-endian `uint32` of the IQ3 grids, as the
/// unsigned byte the tables hold.
#[inline]
fn lattice_lane(entry: u32, j: usize) -> u8 {
    ((entry >> (8 * j)) & 0xff) as u8
}

/// The power of two the slope `d·(2·sub + 1)` of the IQ carrier `t` is divided by: 3 for the four
/// IQ2/IQ1 carriers (`/8`), 2 for `IQ3_XXS` (`d·(0.5 + ls)·0.5`), 0 for `IQ3_S` (`d·(1 + 2·sc)`);
/// `None` for any other type. One table, so the CPU row, the kernels and the oracles cannot drift.
pub const fn iq_slope_shift(t: u32) -> Option<u8> {
    match t {
        GGML_TYPE_IQ2_XXS | GGML_TYPE_IQ2_XS | GGML_TYPE_IQ2_S | GGML_TYPE_IQ1_S
        | GGML_TYPE_IQ1_M => Some(3),
        GGML_TYPE_IQ3_XXS => Some(2),
        GGML_TYPE_IQ3_S => Some(0),
        _ => None,
    }
}

/// The raw little-endian `f16` bits of the IQ2_XXS block scale `d`.
pub fn iq2_xxs_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ2_XXS_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// The eight 8-byte sub-blocks of an IQ2_XXS block as `[[u32; 2]; 8]`, each pair little-endian:
/// word 0 holds the four 8-bit lattice indices (llama.cpp `aux8[0..4]`), word 1 the four 7-bit
/// sign-pattern indices (bits `7·l..7·l+6` for group `l`) and the 4-bit scale code in bits 28..31.
pub fn iq2_xxs_aux(blk: &[u8]) -> Result<[[u32; 2]; IQ2_GROUPS], QuantError> {
    need(blk, IQ2_XXS_BLOCK_BYTES)?;
    let mut out = [[0u32; 2]; IQ2_GROUPS];
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        out[ib][0] = u32le(blk, 2 + 8 * ib);
        out[ib][1] = u32le(blk, 2 + 8 * ib + 4);
        ib += 1;
    }
    Ok(out)
}

/// The raw little-endian `f16` bits of the IQ2_XS block scale `d`.
pub fn iq2_xs_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ2_XS_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// The 32 `uint16` of an IQ2_XS block: sub-block `ib`, group `l` reads `qs[4·ib + l]`, whose low
/// 9 bits index `IQ2_XS_GRID` and high 7 bits index `KSIGNS_IQ2XS`.
pub fn iq2_xs_qs(blk: &[u8]) -> Result<[u16; QK_K / 8], QuantError> {
    need(blk, IQ2_XS_BLOCK_BYTES)?;
    let mut out = [0u16; QK_K / 8];
    let mut i = 0usize;
    while i < QK_K / 8 {
        out[i] = u16le(blk, 2 + 2 * i);
        i += 1;
    }
    Ok(out)
}

/// The eight scale bytes of an IQ2_XS block: sub-block `ib` carries two 4-bit codes, groups 0-1
/// the low nibble and groups 2-3 the high nibble.
pub fn iq2_xs_scales(blk: &[u8]) -> Result<[u8; IQ2_GROUPS], QuantError> {
    need(blk, IQ2_XS_BLOCK_BYTES)?;
    let mut out = [0u8; IQ2_GROUPS];
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        out[ib] = blk[2 + 2 * (QK_K / 8) + ib];
        ib += 1;
    }
    Ok(out)
}

/// The raw little-endian `f16` bits of the IQ2_S block scale `d`.
pub fn iq2_s_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ2_S_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// The 64 `uint8` of an IQ2_S `qs` field: the 32 low-8 lattice-index bytes (sub-block `ib`, group
/// `l` at `4·ib + l`), then the 32 raw sign bytes (one bit per lane) in the same order.
pub fn iq2_s_qs(blk: &[u8]) -> Result<[u8; QK_K / 4], QuantError> {
    need(blk, IQ2_S_BLOCK_BYTES)?;
    let mut out = [0u8; QK_K / 4];
    let mut i = 0usize;
    while i < QK_K / 4 {
        out[i] = blk[2 + i];
        i += 1;
    }
    Ok(out)
}

/// The eight high-index bytes of an IQ2_S block: group `l` of sub-block `ib` takes the two high
/// bits of its 10-bit lattice index from bits `2l, 2l+1` of `qh[ib]`.
pub fn iq2_s_qh(blk: &[u8]) -> Result<[u8; IQ2_GROUPS], QuantError> {
    need(blk, IQ2_S_BLOCK_BYTES)?;
    let mut out = [0u8; IQ2_GROUPS];
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        out[ib] = blk[2 + QK_K / 4 + ib];
        ib += 1;
    }
    Ok(out)
}

/// The eight scale bytes of an IQ2_S block, two 4-bit codes per sub-block like `IQ2_XS`.
pub fn iq2_s_scales(blk: &[u8]) -> Result<[u8; IQ2_GROUPS], QuantError> {
    need(blk, IQ2_S_BLOCK_BYTES)?;
    let mut out = [0u8; IQ2_GROUPS];
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        out[ib] = blk[2 + QK_K / 4 + QK_K / 32 + ib];
        ib += 1;
    }
    Ok(out)
}

/// The raw little-endian `f16` bits of the IQ1_S block scale `d`.
pub fn iq1_s_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ1_S_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// The 32 low-8 lattice-index bytes of an IQ1_S block: sub-block `ib`, group `l` at `4·ib + l`.
pub fn iq1_s_qs(blk: &[u8]) -> Result<[u8; QK_K / 8], QuantError> {
    need(blk, IQ1_S_BLOCK_BYTES)?;
    let mut out = [0u8; QK_K / 8];
    let mut i = 0usize;
    while i < QK_K / 8 {
        out[i] = blk[2 + i];
        i += 1;
    }
    Ok(out)
}

/// The eight `uint16` of an IQ1_S block, one per sub-block: bits `3l..3l+2` carry the three high
/// bits of group `l`'s 11-bit lattice index, bits 12..14 the 3-bit scale code and bit 15 the
/// delta sign (`1` → `−IQ1S_DELTA`).
pub fn iq1_s_qh(blk: &[u8]) -> Result<[u16; IQ2_GROUPS], QuantError> {
    need(blk, IQ1_S_BLOCK_BYTES)?;
    let mut out = [0u16; IQ2_GROUPS];
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        out[ib] = u16le(blk, 2 + QK_K / 8 + 2 * ib);
        ib += 1;
    }
    Ok(out)
}

/// One 32-lane sub-block of an IQ carrier as every kernel reads it: the 32 int8 lattice
/// values with the sign applied (for `IQ1_S`/`IQ1_M`, `8·(g + δ)`, the kernel's units), the two
/// scale codes, one per 16-lane half (`IQ2_XXS`, `IQ3_XXS` and `IQ1_S` repeat their one code), and
/// the slope's denominator as a power of two. The weight of lane `j` is
/// `d·(2·sub[j/16] + 1)/2^slope_shift · lattice[j]` — exactly, in Q32.32 and in `f32` — so this view and
/// the `f32` oracles below agree bit for bit, and no `f32` weight is ever formed on the serving
/// path: the lookup is the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IqGroup {
    /// The 32 signed lattice values, sign applied (`IQ1_S`/`IQ1_M`: `8·g + δ`, δ = ±1).
    pub lattice: [i8; 32],
    /// The two scale codes: lanes 0..15 take `sub[0]`, lanes 16..31 `sub[1]`.
    pub sub: [u8; 2],
    /// The slope `d·(2·sub[h] + 1)` is divided by `2^slope_shift` ([`iq_slope_shift`]): 3 for the
    /// IQ2/IQ1 carriers, 2 for `IQ3_XXS`, 0 for `IQ3_S`.
    pub slope_shift: u8,
}

impl IqGroup {
    /// The slope factor `2^-slope_shift` as `f32` (a power of two, exact).
    #[must_use]
    pub fn slope_factor(&self) -> f32 {
        0.125 * (1i32 << (3 - i32::from(self.slope_shift))) as f32
    }

    /// The weight of lane `j` as `f32` from the block scale `d`:
    /// `d·(2·sub[j/16] + 1)·2^-slope_shift·lattice[j]`, the llama.cpp product in its kernel form
    /// (exact in `f32`: `d·(2·sub + 1)` is `2·d·(sub + 0.5)`, one rounding either way).
    #[must_use]
    pub fn weight_f32(&self, d: f32, j: usize) -> f32 {
        let odd = f32::from(2 * u16::from(self.sub[j / 16]) + 1);
        (d * odd * self.slope_factor()) * f32::from(self.lattice[j])
    }

    /// The two half-slopes in Q32.32: `(d·(2·sub[h] + 1)) >> slope_shift` for half `h`, or `None`
    /// when `d` is not a multiple of `2^slope_shift` after the code (unreachable for a finite
    /// `f16` `d`) or the product leaves `i64`.
    #[must_use]
    pub fn slopes_q32(&self, d: i64) -> Option<[i64; 2]> {
        let mut out = [0i64; 2];
        let sh = i32::from(self.slope_shift);
        let mut h = 0usize;
        while h < 2 {
            let scaled = d.checked_mul(i64::from(2 * u32::from(self.sub[h]) + 1))?;
            out[h] = scaled >> sh;
            if (out[h] << sh) != scaled {
                return None;
            }
            h += 1;
        }
        Some(out)
    }
}

/// The IQ2_XXS sub-block `ib` (0..8): lattice `±grid[aux8[l]][j]` under the sign pattern
/// `KSIGNS_IQ2XS[(aux32[1] >> 7l) & 127]`, one 4-bit scale code for the whole sub-block.
pub fn iq2_xxs_group(blk: &[u8], ib: usize) -> Result<IqGroup, QuantError> {
    if ib >= IQ2_GROUPS {
        return Err(QuantError::Truncated {
            need: IQ2_GROUPS,
            have: ib + 1,
        });
    }
    let aux = iq2_xxs_aux(blk)?;
    let mut lattice = [0i8; 32];
    let mut l = 0usize;
    while l < 4 {
        let grid = IQ2_XXS_GRID[((aux[ib][0] >> (8 * l)) & 0xff) as usize];
        let signs = KSIGNS_IQ2XS[((aux[ib][1] >> (7 * l)) & 127) as usize];
        let mut j = 0usize;
        while j < 8 {
            let v =
                i32::from(lattice_byte(grid, j)) * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
            lattice[8 * l + j] = v as i8;
            j += 1;
        }
        l += 1;
    }
    let ls = (aux[ib][1] >> 28) as u8;
    Ok(IqGroup {
        lattice,
        sub: [ls, ls],
        slope_shift: 3,
    })
}

/// The IQ2_XS sub-block `ib`: lattice `±IQ2_XS_GRID[qs[l] & 511][j]` under
/// `KSIGNS_IQ2XS[qs[l] >> 9]`, two 4-bit scale codes (groups 0-1, 2-3).
pub fn iq2_xs_group(blk: &[u8], ib: usize) -> Result<IqGroup, QuantError> {
    if ib >= IQ2_GROUPS {
        return Err(QuantError::Truncated {
            need: IQ2_GROUPS,
            have: ib + 1,
        });
    }
    let qs = iq2_xs_qs(blk)?;
    let scales = iq2_xs_scales(blk)?;
    let mut lattice = [0i8; 32];
    let mut l = 0usize;
    while l < 4 {
        let q = qs[4 * ib + l];
        let grid = IQ2_XS_GRID[usize::from(q & 511)];
        let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
        let mut j = 0usize;
        while j < 8 {
            let v =
                i32::from(lattice_byte(grid, j)) * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
            lattice[8 * l + j] = v as i8;
            j += 1;
        }
        l += 1;
    }
    Ok(IqGroup {
        lattice,
        sub: [scales[ib] & 0xf, scales[ib] >> 4],
        slope_shift: 3,
    })
}

/// The IQ2_S sub-block `ib`: lattice `±IQ2_S_GRID[qs[l] | qh bits][j]` under the raw sign byte
/// `signs[l]`, two 4-bit scale codes (groups 0-1, 2-3).
pub fn iq2_s_group(blk: &[u8], ib: usize) -> Result<IqGroup, QuantError> {
    if ib >= IQ2_GROUPS {
        return Err(QuantError::Truncated {
            need: IQ2_GROUPS,
            have: ib + 1,
        });
    }
    let qs = iq2_s_qs(blk)?;
    let qh = iq2_s_qh(blk)?;
    let scales = iq2_s_scales(blk)?;
    let mut lattice = [0i8; 32];
    let mut l = 0usize;
    while l < 4 {
        let idx = u32::from(qs[4 * ib + l]) | ((u32::from(qh[ib]) << (8 - 2 * l)) & 0x300);
        let grid = IQ2_S_GRID[idx as usize];
        let signs = qs[QK_K / 8 + 4 * ib + l];
        let mut j = 0usize;
        while j < 8 {
            let v =
                i32::from(lattice_byte(grid, j)) * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
            lattice[8 * l + j] = v as i8;
            j += 1;
        }
        l += 1;
    }
    Ok(IqGroup {
        lattice,
        sub: [scales[ib] & 0xf, scales[ib] >> 4],
        slope_shift: 3,
    })
}

/// The IQ1_S sub-block `ib`: lattice `8·(g + δ)` over `IQ1_S_GRID[qs[l] | qh bits]` (bytes
/// `00`, `01`, `ff`), one 3-bit scale code for the whole sub-block and the delta sign bit.
pub fn iq1_s_group(blk: &[u8], ib: usize) -> Result<IqGroup, QuantError> {
    if ib >= IQ2_GROUPS {
        return Err(QuantError::Truncated {
            need: IQ2_GROUPS,
            have: ib + 1,
        });
    }
    let qs = iq1_s_qs(blk)?;
    let qh = iq1_s_qh(blk)?;
    let delta: i32 = if qh[ib] & 0x8000 != 0 { -1 } else { 1 };
    let mut lattice = [0i8; 32];
    let mut l = 0usize;
    while l < 4 {
        let idx = usize::from(qs[4 * ib + l]) | (usize::from((qh[ib] >> (3 * l)) & 7) << 8);
        let grid = IQ1_S_GRID[idx];
        let mut j = 0usize;
        while j < 8 {
            let g = i32::from(lattice_byte(grid, j) as i8);
            lattice[8 * l + j] = (8 * g + delta) as i8;
            j += 1;
        }
        l += 1;
    }
    let sc = ((qh[ib] >> 12) & 7) as u8;
    Ok(IqGroup {
        lattice,
        sub: [sc, sc],
        slope_shift: 3,
    })
}

// ── IQ3_XXS / IQ3_S / IQ1_M ──────────────────────────────────────────────────────────────────
//
// The three remaining as-stored carriers of the GSQ-RCO build (item 724). The IQ3 grids are
// `uint32_t` tables of FOUR lanes: an 8-weight group reads two entries (lanes 0-3 and 4-7), so a
// 32-lane sub-block carries eight index bytes. The slopes are `d·(2·sub + 1)/4` (`IQ3_XXS`: one
// 4-bit code per sub-block, in its sign/scale word's top nibble) and `d·(2·sub + 1)` (`IQ3_S`: one
// 4-bit code per 16-lane half). `IQ1_M` is `IQ1_S`'s lattice and delta with its `f16` scale
// scattered over the high nibbles of its `scales` bytes and two 3-bit scale codes per sub-block.

/// The raw little-endian `f16` bits of the IQ3_XXS block scale `d`.
pub fn iq3_xxs_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ3_XXS_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// The 96 `uint8` of an IQ3_XXS `qs` field: sub-block `ib` reads its eight lattice index bytes at
/// `8·ib..8·ib+8` (group `l`: entries `qs[8·ib + 2l]` for lanes 0-3 and `qs[8·ib + 2l + 1]` for
/// lanes 4-7), then its sign/scale word at `64 + 4·ib`.
pub fn iq3_xxs_qs(blk: &[u8]) -> Result<[u8; 3 * QK_K / 8], QuantError> {
    need(blk, IQ3_XXS_BLOCK_BYTES)?;
    let mut out = [0u8; 3 * QK_K / 8];
    let mut i = 0usize;
    while i < 3 * QK_K / 8 {
        out[i] = blk[2 + i];
        i += 1;
    }
    Ok(out)
}

/// The eight sign/scale words of an IQ3_XXS block, each little-endian (llama.cpp `aux32`):
/// sub-block `ib`, group `l` takes its 7-bit `KSIGNS_IQ2XS` index from bits `7l..7l+6`, and the
/// 4-bit scale code of the whole sub-block from bits 28..31.
pub fn iq3_xxs_aux(blk: &[u8]) -> Result<[u32; IQ3_GROUPS], QuantError> {
    need(blk, IQ3_XXS_BLOCK_BYTES)?;
    let mut out = [0u32; IQ3_GROUPS];
    let mut ib = 0usize;
    while ib < IQ3_GROUPS {
        out[ib] = u32le(blk, 2 + QK_K / 4 + 4 * ib);
        ib += 1;
    }
    Ok(out)
}

/// The raw little-endian `f16` bits of the IQ3_S block scale `d`.
pub fn iq3_s_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ3_S_BLOCK_BYTES)?;
    Ok(u16le(blk, 0))
}

/// The 64 low-8 lattice-index bytes of an IQ3_S block: sub-block `ib`, entry `e` (0..8) at
/// `8·ib + e`; the index's ninth bit is bit `e` of `qh[ib]` ([`iq3_s_qh`]).
pub fn iq3_s_qs(blk: &[u8]) -> Result<[u8; QK_K / 4], QuantError> {
    need(blk, IQ3_S_BLOCK_BYTES)?;
    let mut out = [0u8; QK_K / 4];
    let mut i = 0usize;
    while i < QK_K / 4 {
        out[i] = blk[2 + i];
        i += 1;
    }
    Ok(out)
}

/// The eight high-index bytes of an IQ3_S block: bit `e` of `qh[ib]` is bit 8 of entry `e`'s
/// 9-bit index.
pub fn iq3_s_qh(blk: &[u8]) -> Result<[u8; IQ3_GROUPS], QuantError> {
    need(blk, IQ3_S_BLOCK_BYTES)?;
    let mut out = [0u8; IQ3_GROUPS];
    let mut ib = 0usize;
    while ib < IQ3_GROUPS {
        out[ib] = blk[2 + QK_K / 4 + ib];
        ib += 1;
    }
    Ok(out)
}

/// The 32 raw sign bytes of an IQ3_S block: group `l` of sub-block `ib` at `4·ib + l`, bit `j`
/// the sign of lane `j`.
pub fn iq3_s_signs(blk: &[u8]) -> Result<[u8; QK_K / 8], QuantError> {
    need(blk, IQ3_S_BLOCK_BYTES)?;
    let mut out = [0u8; QK_K / 8];
    let mut i = 0usize;
    while i < QK_K / 8 {
        out[i] = blk[2 + QK_K / 4 + IQ3_GROUPS + i];
        i += 1;
    }
    Ok(out)
}

/// The four scale bytes of an IQ3_S block: byte `ib/2`, the low nibble for the even sub-block and
/// the high nibble for the odd.
pub fn iq3_s_scales(blk: &[u8]) -> Result<[u8; IQ3_S_N_SCALE], QuantError> {
    need(blk, IQ3_S_BLOCK_BYTES)?;
    let mut out = [0u8; IQ3_S_N_SCALE];
    let mut i = 0usize;
    while i < IQ3_S_N_SCALE {
        out[i] = blk[2 + QK_K / 4 + IQ3_GROUPS + QK_K / 8 + i];
        i += 1;
    }
    Ok(out)
}

/// The `f16` scale bits of an IQ1_M block, assembled as llama.cpp does from the four `uint16` of
/// its `scales` field: the high nibble of `sc[i]` is nibble `i` of `d` (`(sc[0] >> 12) |
/// ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)`), i.e. the high nibbles
/// of the odd `scales` bytes, low nibble of `d` first.
pub fn iq1_m_d(blk: &[u8]) -> Result<u16, QuantError> {
    need(blk, IQ1_M_BLOCK_BYTES)?;
    let sc = iq1_m_scale_words(blk)?;
    Ok((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000))
}

/// The 32 low-8 lattice-index bytes of an IQ1_M block: sub-block `ib`, group `l` at `4·ib + l`.
pub fn iq1_m_qs(blk: &[u8]) -> Result<[u8; QK_K / 8], QuantError> {
    need(blk, IQ1_M_BLOCK_BYTES)?;
    let mut out = [0u8; QK_K / 8];
    let mut i = 0usize;
    while i < QK_K / 8 {
        out[i] = blk[i];
        i += 1;
    }
    Ok(out)
}

/// The eight `uint16` of an IQ1_M block, one per sub-block, little-endian: group `l`'s three high
/// index bits at `4l` (llama.cpp: `qh[0]` bits 0-2 and 4-6 for groups 0-1, `qh[1]` bits 0-2 and
/// 4-6 for groups 2-3) and the delta sign of group `l` at bit `4l + 3` (`1` → `−IQ1M_DELTA`).
pub fn iq1_m_qh(blk: &[u8]) -> Result<[u16; IQ3_GROUPS], QuantError> {
    need(blk, IQ1_M_BLOCK_BYTES)?;
    let mut out = [0u16; IQ3_GROUPS];
    let mut ib = 0usize;
    while ib < IQ3_GROUPS {
        out[ib] = u16le(blk, QK_K / 8 + 2 * ib);
        ib += 1;
    }
    Ok(out)
}

/// The eight `scales` bytes of an IQ1_M block.
pub fn iq1_m_scales(blk: &[u8]) -> Result<[u8; QK_K / 32], QuantError> {
    need(blk, IQ1_M_BLOCK_BYTES)?;
    let mut out = [0u8; QK_K / 32];
    let mut i = 0usize;
    while i < QK_K / 32 {
        out[i] = blk[QK_K / 8 + 2 * (QK_K / 32) + i];
        i += 1;
    }
    Ok(out)
}

/// The four `uint16` of an IQ1_M `scales` field (llama.cpp `sc`), little-endian: each carries four
/// 3-bit scale codes in bits 0..11 (two per sub-block) and one `f16` nibble in bits 12..15.
fn iq1_m_scale_words(blk: &[u8]) -> Result<[u16; 4], QuantError> {
    let s = iq1_m_scales(blk)?;
    let mut out = [0u16; 4];
    let mut i = 0usize;
    while i < 4 {
        out[i] = u16::from(s[2 * i]) | (u16::from(s[2 * i + 1]) << 8);
        i += 1;
    }
    Ok(out)
}

/// The two 3-bit scale codes of IQ1_M sub-block `ib` (lanes 0-15, 16-31):
/// `(sc[ib/2] >> (6·(ib % 2) + {0, 3})) & 7`.
pub fn iq1_m_scale_codes(blk: &[u8], ib: usize) -> Result<[u8; 2], QuantError> {
    if ib >= IQ3_GROUPS {
        return Err(QuantError::Truncated {
            need: IQ3_GROUPS,
            have: ib + 1,
        });
    }
    let sc = iq1_m_scale_words(blk)?[ib / 2] >> (6 * (ib % 2) as u32);
    Ok([(sc & 7) as u8, ((sc >> 3) & 7) as u8])
}

/// The IQ3_XXS sub-block `ib`: eight 4-lane entries `±IQ3_XXS_GRID[qs[8·ib + e]]` under the sign
/// pattern `KSIGNS_IQ2XS[(aux32 >> 7l) & 127]` (lane `j` of group `l` is entry `2l + j/4`, lane
/// `j % 4`), one 4-bit scale code for the whole sub-block; the slope is `d·(2·ls + 1)/4`.
pub fn iq3_xxs_group(blk: &[u8], ib: usize) -> Result<IqGroup, QuantError> {
    if ib >= IQ3_GROUPS {
        return Err(QuantError::Truncated {
            need: IQ3_GROUPS,
            have: ib + 1,
        });
    }
    let qs = iq3_xxs_qs(blk)?;
    let aux = iq3_xxs_aux(blk)?[ib];
    let mut lattice = [0i8; 32];
    let mut l = 0usize;
    while l < 4 {
        let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
        let mut j = 0usize;
        while j < 8 {
            let grid = IQ3_XXS_GRID[usize::from(qs[8 * ib + 2 * l + (j >> 2)])];
            let v = i32::from(lattice_lane(grid, j & 3))
                * if signs & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
            lattice[8 * l + j] = v as i8;
            j += 1;
        }
        l += 1;
    }
    let ls = (aux >> 28) as u8;
    Ok(IqGroup {
        lattice,
        sub: [ls, ls],
        slope_shift: 2,
    })
}

/// The IQ3_S sub-block `ib`: eight 4-lane entries `±IQ3_S_GRID[qs[8·ib + e] | qh_bit e << 8]`
/// under the raw sign byte `signs[4·ib + l]`, one 4-bit scale code per sub-block (the nibble of
/// `scales[ib/2]`); the slope is `d·(2·sc + 1)`.
pub fn iq3_s_group(blk: &[u8], ib: usize) -> Result<IqGroup, QuantError> {
    if ib >= IQ3_GROUPS {
        return Err(QuantError::Truncated {
            need: IQ3_GROUPS,
            have: ib + 1,
        });
    }
    let qs = iq3_s_qs(blk)?;
    let qh = iq3_s_qh(blk)?[ib];
    let signs = iq3_s_signs(blk)?;
    let scales = iq3_s_scales(blk)?;
    let sc = scales[ib / 2];
    let sc = if ib % 2 == 0 { sc & 0xf } else { sc >> 4 };
    let mut lattice = [0i8; 32];
    let mut l = 0usize;
    while l < 4 {
        let sign = signs[4 * ib + l];
        let mut j = 0usize;
        while j < 8 {
            let e = 2 * l + (j >> 2);
            let idx = usize::from(qs[8 * ib + e]) | (usize::from((qh >> e) & 1) << 8);
            let grid = IQ3_S_GRID[idx];
            let v = i32::from(lattice_lane(grid, j & 3))
                * if sign & KMASK_IQ2XS[j] != 0 { -1 } else { 1 };
            lattice[8 * l + j] = v as i8;
            j += 1;
        }
        l += 1;
    }
    Ok(IqGroup {
        lattice,
        sub: [sc, sc],
        slope_shift: 0,
    })
}

/// The IQ1_M sub-block `ib`: lattice `8·(g + δ)` over `IQ1_S_GRID[qs[l] | qh bits]` (bytes
/// `00`, `01`, `ff`), two 3-bit scale codes ([`iq1_m_scale_codes`]) and the per-group delta sign
/// bit; the slope is `d·(2·sc + 1)/8` like `IQ1_S`.
pub fn iq1_m_group(blk: &[u8], ib: usize) -> Result<IqGroup, QuantError> {
    if ib >= IQ3_GROUPS {
        return Err(QuantError::Truncated {
            need: IQ3_GROUPS,
            have: ib + 1,
        });
    }
    let qs = iq1_m_qs(blk)?;
    let qh = iq1_m_qh(blk)?[ib];
    let sub = iq1_m_scale_codes(blk, ib)?;
    let mut lattice = [0i8; 32];
    let mut l = 0usize;
    while l < 4 {
        // group l's field of the uint16: the three high index bits at 4l, the delta sign at 4l + 3
        let f = qh >> (4 * l);
        let idx = usize::from(qs[4 * ib + l]) | (usize::from(f & 7) << 8);
        let delta: i32 = if f & 8 != 0 { -1 } else { 1 };
        let grid = IQ1_S_GRID[idx];
        let mut j = 0usize;
        while j < 8 {
            let g = i32::from(lattice_byte(grid, j) as i8);
            lattice[8 * l + j] = (8 * g + delta) as i8;
            j += 1;
        }
        l += 1;
    }
    Ok(IqGroup {
        lattice,
        sub,
        slope_shift: 3,
    })
}

/// The carrier view of sub-block `ib` for the IQ type `t` (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`,
/// `IQ3_XXS`, `IQ3_S`, `IQ1_M`); `UnknownType` for any other.
pub fn iq_group(t: u32, blk: &[u8], ib: usize) -> Result<IqGroup, QuantError> {
    match t {
        GGML_TYPE_IQ2_XXS => iq2_xxs_group(blk, ib),
        GGML_TYPE_IQ2_XS => iq2_xs_group(blk, ib),
        GGML_TYPE_IQ2_S => iq2_s_group(blk, ib),
        GGML_TYPE_IQ1_S => iq1_s_group(blk, ib),
        GGML_TYPE_IQ3_XXS => iq3_xxs_group(blk, ib),
        GGML_TYPE_IQ3_S => iq3_s_group(blk, ib),
        GGML_TYPE_IQ1_M => iq1_m_group(blk, ib),
        other => Err(QuantError::UnknownType(other)),
    }
}

/// The raw `f16` scale bits of an IQ block of type `t` (`IQ1_M`: assembled from its `scales`
/// nibbles, [`iq1_m_d`]).
pub fn iq_d(t: u32, blk: &[u8]) -> Result<u16, QuantError> {
    match t {
        GGML_TYPE_IQ2_XXS => iq2_xxs_d(blk),
        GGML_TYPE_IQ2_XS => iq2_xs_d(blk),
        GGML_TYPE_IQ2_S => iq2_s_d(blk),
        GGML_TYPE_IQ1_S => iq1_s_d(blk),
        GGML_TYPE_IQ3_XXS => iq3_xxs_d(blk),
        GGML_TYPE_IQ3_S => iq3_s_d(blk),
        GGML_TYPE_IQ1_M => iq1_m_d(blk),
        other => Err(QuantError::UnknownType(other)),
    }
}

/// IQ2_XXS → `f32` (the test oracle), llama.cpp `dequantize_row_iq2_xxs`'s arithmetic and order:
/// `db = d·(0.5 + ls)·0.25`, `w = db·grid[j]·±1`. Never on the serving path.
pub fn dequant_iq2_xxs_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ2_XXS_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let aux = iq2_xxs_aux(blk)?;
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        let db = d * (0.5 + f32::from((aux[ib][1] >> 28) as u8)) * 0.25;
        let mut l = 0usize;
        while l < 4 {
            let grid = IQ2_XXS_GRID[((aux[ib][0] >> (8 * l)) & 0xff) as usize];
            let signs = KSIGNS_IQ2XS[((aux[ib][1] >> (7 * l)) & 127) as usize];
            let mut j = 0usize;
            while j < 8 {
                let s = if signs & KMASK_IQ2XS[j] != 0 {
                    -1.0
                } else {
                    1.0
                };
                out[32 * ib + 8 * l + j] = db * f32::from(lattice_byte(grid, j)) * s;
                j += 1;
            }
            l += 1;
        }
        ib += 1;
    }
    Ok(())
}

/// IQ2_XS → `f32` (the test oracle), llama.cpp `dequantize_row_iq2_xs`'s arithmetic and order:
/// `db[l/2] = d·(0.5 + nibble)·0.25`, `w = db·grid[j]·±1`. Never on the serving path.
pub fn dequant_iq2_xs_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ2_XS_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let qs = iq2_xs_qs(blk)?;
    let scales = iq2_xs_scales(blk)?;
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        let db = [
            d * (0.5 + f32::from(scales[ib] & 0xf)) * 0.25,
            d * (0.5 + f32::from(scales[ib] >> 4)) * 0.25,
        ];
        let mut l = 0usize;
        while l < 4 {
            let q = qs[4 * ib + l];
            let grid = IQ2_XS_GRID[usize::from(q & 511)];
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
            let mut j = 0usize;
            while j < 8 {
                let s = if signs & KMASK_IQ2XS[j] != 0 {
                    -1.0
                } else {
                    1.0
                };
                out[32 * ib + 8 * l + j] = db[l / 2] * f32::from(lattice_byte(grid, j)) * s;
                j += 1;
            }
            l += 1;
        }
        ib += 1;
    }
    Ok(())
}

/// IQ2_S → `f32` (the test oracle), llama.cpp `dequantize_row_iq2_s`'s arithmetic and order:
/// `db[l/2] = d·(0.5 + nibble)·0.25`, `w = db·grid[j]·±1` under the raw sign bytes. Never on the
/// serving path.
pub fn dequant_iq2_s_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ2_S_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let qs = iq2_s_qs(blk)?;
    let qh = iq2_s_qh(blk)?;
    let scales = iq2_s_scales(blk)?;
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        let db = [
            d * (0.5 + f32::from(scales[ib] & 0xf)) * 0.25,
            d * (0.5 + f32::from(scales[ib] >> 4)) * 0.25,
        ];
        let mut l = 0usize;
        while l < 4 {
            let idx = u32::from(qs[4 * ib + l]) | ((u32::from(qh[ib]) << (8 - 2 * l)) & 0x300);
            let grid = IQ2_S_GRID[idx as usize];
            let signs = qs[QK_K / 8 + 4 * ib + l];
            let mut j = 0usize;
            while j < 8 {
                let s = if signs & KMASK_IQ2XS[j] != 0 {
                    -1.0
                } else {
                    1.0
                };
                out[32 * ib + 8 * l + j] = db[l / 2] * f32::from(lattice_byte(grid, j)) * s;
                j += 1;
            }
            l += 1;
        }
        ib += 1;
    }
    Ok(())
}

/// IQ1_S → `f32` (the test oracle), llama.cpp `dequantize_row_iq1_s`'s arithmetic and order:
/// `dl = d·(2·sc + 1)`, `w = dl·(grid[j] + δ)`. Never on the serving path.
pub fn dequant_iq1_s_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ1_S_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let qs = iq1_s_qs(blk)?;
    let qh = iq1_s_qh(blk)?;
    let mut ib = 0usize;
    while ib < IQ2_GROUPS {
        let dl = d * f32::from(2 * ((qh[ib] >> 12) & 7) + 1);
        let delta = if qh[ib] & 0x8000 != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        let mut l = 0usize;
        while l < 4 {
            let idx = usize::from(qs[4 * ib + l]) | (usize::from((qh[ib] >> (3 * l)) & 7) << 8);
            let grid = IQ1_S_GRID[idx];
            let mut j = 0usize;
            while j < 8 {
                out[32 * ib + 8 * l + j] = dl * (f32::from(lattice_byte(grid, j) as i8) + delta);
                j += 1;
            }
            l += 1;
        }
        ib += 1;
    }
    Ok(())
}

/// IQ3_XXS → `f32` (the test oracle), llama.cpp `dequantize_row_iq3_xxs`'s arithmetic and order:
/// `db = d·(0.5 + ls)·0.5`, `w = db·grid[j]·±1` over two 4-lane entries per 8-weight group.
/// Never on the serving path.
pub fn dequant_iq3_xxs_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ3_XXS_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let qs = iq3_xxs_qs(blk)?;
    let aux = iq3_xxs_aux(blk)?;
    let mut ib = 0usize;
    while ib < IQ3_GROUPS {
        let a = aux[ib];
        let db = d * (0.5 + f32::from((a >> 28) as u8)) * 0.5;
        let mut l = 0usize;
        while l < 4 {
            let signs = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
            let grid1 = IQ3_XXS_GRID[usize::from(qs[8 * ib + 2 * l])];
            let grid2 = IQ3_XXS_GRID[usize::from(qs[8 * ib + 2 * l + 1])];
            let mut j = 0usize;
            while j < 4 {
                let s1 = if signs & KMASK_IQ2XS[j] != 0 {
                    -1.0
                } else {
                    1.0
                };
                let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 {
                    -1.0
                } else {
                    1.0
                };
                out[32 * ib + 8 * l + j] = db * f32::from(lattice_lane(grid1, j)) * s1;
                out[32 * ib + 8 * l + 4 + j] = db * f32::from(lattice_lane(grid2, j)) * s2;
                j += 1;
            }
            l += 1;
        }
        ib += 1;
    }
    Ok(())
}

/// IQ3_S → `f32` (the test oracle), llama.cpp `dequantize_row_iq3_s`'s arithmetic and order:
/// `db = d·(1 + 2·sc)`, `w = db·grid[j]·±1` under the raw sign bytes, one 4-bit code per
/// sub-block. Never on the serving path.
pub fn dequant_iq3_s_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ3_S_BLOCK_BYTES)?;
    let d = f16le(blk, 0);
    let qs = iq3_s_qs(blk)?;
    let qh = iq3_s_qh(blk)?;
    let signs = iq3_s_signs(blk)?;
    let scales = iq3_s_scales(blk)?;
    let mut ib = 0usize;
    while ib < IQ3_GROUPS {
        let code = if ib % 2 == 0 {
            scales[ib / 2] & 0xf
        } else {
            scales[ib / 2] >> 4
        };
        let db = d * (1 + 2 * u32::from(code)) as f32;
        let mut l = 0usize;
        while l < 4 {
            let sign = signs[4 * ib + l];
            let mut e = 0usize;
            while e < 2 {
                let idx = usize::from(qs[8 * ib + 2 * l + e])
                    | ((u32::from(qh[ib]) << (8 - 2 * l - e)) & 256) as usize;
                let grid = IQ3_S_GRID[idx];
                let mut j = 0usize;
                while j < 4 {
                    let s = if sign & KMASK_IQ2XS[4 * e + j] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out[32 * ib + 8 * l + 4 * e + j] = db * f32::from(lattice_lane(grid, j)) * s;
                    j += 1;
                }
                e += 1;
            }
            l += 1;
        }
        ib += 1;
    }
    Ok(())
}

/// IQ1_M → `f32` (the test oracle), llama.cpp `dequantize_row_iq1_m`'s arithmetic and order: the
/// `f16` scale from the `scales` nibbles, `dl = d·(2·sc + 1)` per 16 lanes, `w = dl·(grid[j] + δ)`.
/// Never on the serving path.
pub fn dequant_iq1_m_block(blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(out.len() as u64);
    need(blk, IQ1_M_BLOCK_BYTES)?;
    let sc = iq1_m_scale_words(blk)?;
    let d = f16_to_f32(iq1_m_d(blk)?);
    let qs = iq1_m_qs(blk)?;
    let qh = iq1_m_qh(blk)?;
    let mut ib = 0usize;
    while ib < IQ3_GROUPS {
        let dl1 = d * (2 * u32::from((sc[ib / 2] >> (6 * (ib % 2) as u32)) & 7) + 1) as f32;
        let dl2 = d * (2 * u32::from((sc[ib / 2] >> (6 * (ib % 2) as u32 + 3)) & 7) + 1) as f32;
        let mut l = 0usize;
        while l < 4 {
            let idx = usize::from(qs[4 * ib + l]) | (usize::from((qh[ib] >> (4 * l)) & 7) << 8);
            let delta = if qh[ib] & (8 << (4 * l)) != 0 {
                -IQ1M_DELTA
            } else {
                IQ1M_DELTA
            };
            let grid = IQ1_S_GRID[idx];
            let dl = if l < 2 { dl1 } else { dl2 };
            let mut j = 0usize;
            while j < 8 {
                out[32 * ib + 8 * l + j] = dl * (f32::from(lattice_byte(grid, j) as i8) + delta);
                j += 1;
            }
            l += 1;
        }
        ib += 1;
    }
    Ok(())
}

/// Dequantize one 256-weight super-block of type `t` from `blk` into `out`.
pub fn dequant_block(t: u32, blk: &[u8], out: &mut [f32; QK_K]) -> Result<(), QuantError> {
    match t {
        GGML_TYPE_Q2_K => dequant_q2_k_block(blk, out),
        GGML_TYPE_Q3_K => dequant_q3_k_block(blk, out),
        GGML_TYPE_Q4_K => dequant_q4_k_block(blk, out),
        GGML_TYPE_Q5_K => dequant_q5_k_block(blk, out),
        GGML_TYPE_Q6_K => dequant_q6_k_block(blk, out),
        GGML_TYPE_IQ4_XS => dequant_iq4_xs_block(blk, out),
        GGML_TYPE_IQ2_XXS => dequant_iq2_xxs_block(blk, out),
        GGML_TYPE_IQ2_XS => dequant_iq2_xs_block(blk, out),
        GGML_TYPE_IQ2_S => dequant_iq2_s_block(blk, out),
        GGML_TYPE_IQ1_S => dequant_iq1_s_block(blk, out),
        GGML_TYPE_IQ3_XXS => dequant_iq3_xxs_block(blk, out),
        GGML_TYPE_IQ3_S => dequant_iq3_s_block(blk, out),
        GGML_TYPE_IQ1_M => dequant_iq1_m_block(blk, out),
        other => Err(QuantError::UnknownType(other)),
    }
}

/// Dequantize `n` weights of super-block type `t` from `raw` into `out[..n]`.
///
/// The payload must hold `ceil(n / QK_K)` whole blocks; a short payload refuses, it is not
/// truncated silently. Returns the number of weights written.
pub fn dequant_super_block(
    t: u32,
    raw: &[u8],
    n: usize,
    out: &mut [f32],
) -> Result<usize, QuantError> {
    let (qk, bb) = block_geom(t).ok_or(QuantError::UnknownType(t))?;
    if qk != QK_K {
        return Err(QuantError::UnknownType(t));
    }
    let take = n.min(out.len());
    let nb = take.div_ceil(QK_K);
    let need_bytes = nb.checked_mul(bb).ok_or(QuantError::LengthOverflow)?;
    need(raw, need_bytes)?;
    let mut blk_out = [0f32; QK_K];
    let mut block_err: Option<QuantError> = None;
    let mut b = 0usize;
    while b < nb && block_err.is_none() {
        let o = b * bb;
        match dequant_block(t, &raw[o..o + bb], &mut blk_out) {
            Ok(()) => {
                let base = b * QK_K;
                let count = QK_K.min(take - base);
                out[base..base + count].copy_from_slice(&blk_out[..count]);
                b += 1;
            }
            Err(e) => block_err = Some(e),
        }
    }
    if let Some(e) = block_err {
        return Err(e);
    }
    Ok(take)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        reason = "the fixtures use exactly representable powers of two, so the dequant output is \
                  compared bit-for-bit against the reference value; a tolerance would hide a \
                  wrong scale"
    )]

    use super::*;

    fn h(v: f32) -> u16 {
        // Test helper: nearest even half of a value in the normal range (matches the reference
        // narrowing for the exact powers of two used here).
        let x = v.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let e = ((x >> 23) & 0xFF) as i32;
        let m = x & 0x007F_FFFF;
        let he = e - 112;
        assert!(he > 0 && he < 31);
        sign | ((he as u16) << 10) | ((m >> 13) as u16)
    }

    #[test]
    fn geometry_is_consistent() {
        assert_eq!(block_geom(GGML_TYPE_Q8_0), Some((32, 34)));
        assert_eq!(block_geom(GGML_TYPE_Q5_0), Some((32, 22)));
        assert_eq!(block_geom(GGML_TYPE_Q2_K), Some((256, 84)));
        assert_eq!(block_geom(GGML_TYPE_Q3_K), Some((256, 110)));
        assert_eq!(block_geom(GGML_TYPE_Q4_K), Some((256, 144)));
        assert_eq!(block_geom(GGML_TYPE_Q5_K), Some((256, 176)));
        assert_eq!(block_geom(GGML_TYPE_Q6_K), Some((256, 210)));
        assert_eq!(block_geom(GGML_TYPE_IQ4_XS), Some((256, 136)));
        assert_eq!(block_geom(3), None);
    }

    #[test]
    fn low_bit_geometry_and_names() {
        // QK and block bytes from `ggml-common.h:185-316`: 18, 18, 34, 66, 54, 28.
        assert_eq!(block_geom(GGML_TYPE_Q1_0), Some((128, 18)));
        assert_eq!(block_geom(GGML_TYPE_Q2_0), Some((64, 18)));
        assert_eq!(block_geom(GGML_TYPE_PQ2_0), Some((128, 34)));
        assert_eq!(block_geom(GGML_TYPE_TQ2_0), Some((256, 66)));
        assert_eq!(block_geom(GGML_TYPE_TQ1_0), Some((256, 54)));
        assert_eq!(block_geom(GGML_TYPE_PTQ1_0), Some((128, 28)));
        assert_eq!(ggml_type_name(GGML_TYPE_Q1_0), "Q1_0");
        assert_eq!(ggml_type_name(GGML_TYPE_Q2_0), "Q2_0");
        assert_eq!(ggml_type_name(GGML_TYPE_PQ2_0), "PQ2_0");
        assert_eq!(ggml_type_name(GGML_TYPE_TQ2_0), "TQ2_0");
        assert_eq!(ggml_type_name(GGML_TYPE_TQ1_0), "TQ1_0");
        assert_eq!(ggml_type_name(GGML_TYPE_PTQ1_0), "PTQ1_0");
        assert_eq!(required_bytes(GGML_TYPE_TQ1_0, 256).unwrap(), 54);
        assert_eq!(required_bytes(GGML_TYPE_PTQ1_0, 129).unwrap(), 56);
    }

    #[test]
    fn required_bytes_checks_overflow() {
        assert_eq!(required_bytes(GGML_TYPE_Q4_K, 256).unwrap(), 144);
        assert_eq!(required_bytes(GGML_TYPE_Q6_K, 1).unwrap(), 210);
        assert_eq!(required_bytes(GGML_TYPE_Q5_0, 32).unwrap(), 22);
        assert_eq!(required_bytes(GGML_TYPE_Q5_0, 33).unwrap(), 44);
        assert_eq!(
            required_bytes(GGML_TYPE_F32, u64::MAX),
            Err(QuantError::LengthOverflow)
        );
        assert_eq!(
            required_bytes(GGML_TYPE_Q8_0, u64::MAX),
            Err(QuantError::LengthOverflow)
        );
        // Q5_0 is the one type whose 22-byte block cannot overflow: the largest block count is
        // ceil((2^64-1)/32) = 2^59, and 2^59 * 22 still fits in u64. Pin the boundary value.
        assert_eq!(
            required_bytes(GGML_TYPE_Q5_0, u64::MAX).unwrap(),
            (u64::MAX / 32 + 1) * 22
        );
        assert_eq!(required_bytes(3, 8), Err(QuantError::UnknownType(3)));
    }

    #[test]
    fn short_payload_is_refused_not_truncated() {
        let mut out = [0f32; QK_K];
        let short = [0u8; 83];
        assert_eq!(
            dequant_q2_k_block(&short, &mut out),
            Err(QuantError::Truncated { need: 84, have: 83 })
        );
        let short4 = [0u8; 143];
        assert_eq!(
            dequant_q4_k_block(&short4, &mut out),
            Err(QuantError::Truncated {
                need: 144,
                have: 143
            })
        );
        let short6 = [0u8; 209];
        assert_eq!(
            dequant_q6_k_block(&short6, &mut out),
            Err(QuantError::Truncated {
                need: 210,
                have: 209
            })
        );
        let short5 = [0u8; 21];
        assert_eq!(
            q5_0_codes(&short5),
            Err(QuantError::Truncated { need: 22, have: 21 })
        );
        assert_eq!(
            q5_0_d(&short5),
            Err(QuantError::Truncated { need: 22, have: 21 })
        );
        let mut dst = [0f32; QK_K];
        assert!(dequant_super_block(GGML_TYPE_Q4_K, &short4, QK_K, &mut dst).is_err());
    }

    #[test]
    fn q8_0_dequant_matches_the_reference() {
        let mut blk = vec![0u8; Q8_0_BLOCK_BYTES];
        let d = h(0.5);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2] = 2u8; // +2
        blk[3] = 0xFE; // -2
        let codes = q8_0_codes(&blk, 0).unwrap();
        assert_eq!(codes[0], 2);
        assert_eq!(codes[1], -2);
        assert_eq!(q8_0_scale(&blk, 0).unwrap(), 0.5);
    }

    #[test]
    fn q4_k_codes_and_scale_min_unpack() {
        let mut blk = vec![0u8; Q4_K_BLOCK_BYTES];
        // scales[12] at offset 4: first four bytes are scale 0..3, next four min 0..3.
        blk[4] = 5;
        blk[8] = 7;
        // qs[128] at offset 16: group 0 low nibble / high nibble.
        blk[16] = 0xA3;
        let codes = q4_k_codes(&blk).unwrap();
        assert_eq!(codes[0], 0x3);
        assert_eq!(codes[32], 0xA);
        let pairs = q4_k_scale_mins(&blk).unwrap();
        assert_eq!(pairs[0], (5, 7));
    }

    #[test]
    fn q2_k_codes_are_two_bit_planes() {
        let mut blk = vec![0u8; Q2_K_BLOCK_BYTES];
        blk[16] = 0b11_10_01_00;
        let codes = q2_k_codes(&blk).unwrap();
        // Byte 16 carries four 2-bit fields; consecutive planes land 32 outputs apart.
        assert_eq!(codes[0], 0b00);
        assert_eq!(codes[32], 0b01);
        assert_eq!(codes[64], 0b10);
        assert_eq!(codes[96], 0b11);
        assert_eq!(codes[16], 0);
    }

    #[test]
    fn q6_k_codes_fold_the_high_plane() {
        let mut blk = vec![0u8; Q6_K_BLOCK_BYTES];
        // ql[0] low nibble = 0x1, qh[0] bits 0..2 = 0b01 -> code = 0x11 - 32 = -15.
        blk[0] = 0x01;
        blk[QK_K / 2] = 0b0000_0001;
        let codes = q6_k_codes(&blk).unwrap();
        assert_eq!(codes[0], -15);
        assert_eq!(codes[32], -32);
    }

    #[test]
    fn q5_0_codes_fold_the_high_plane() {
        // Hand-checked fixture. qh[0] = 0b0000_0101 sets the fifth bit of low-plane outputs 0 and 2;
        // qh[2] = 0b0000_0001 sets it for high-plane output 16 (overall bit 16).
        let mut blk = vec![0u8; Q5_0_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&h(0.5).to_le_bytes());
        blk[2] = 0b0000_0101;
        blk[4] = 0b0000_0001;
        blk[6 + 0] = 0xFF; // low nibble 0xF | 0x10 = 31 -> +15; high nibble 0xF | 0x10 -> +15
        blk[6 + 1] = 0x00; // low nibble 0 -> 0 | 0 = 0 -> -16
        blk[6 + 2] = 0x10; // low nibble 0 -> 0 | 0x10 = 16 -> 0; high nibble 1 -> 1 | 0 = 1 -> -15
        let codes = q5_0_codes(&blk).unwrap();
        assert_eq!(codes[0], 15);
        assert_eq!(codes[1], -16);
        assert_eq!(codes[2], 0);
        assert_eq!(codes[16], 15);
        assert_eq!(codes[17], -16);
        assert_eq!(codes[18], -15);
        assert_eq!(codes[3], -16);
        // d = 0.5 and the raw bits decode to the same value.
        assert_eq!(q5_0_d(&blk).unwrap(), h(0.5));
        assert_eq!(q5_0_scale(&blk, 0).unwrap(), 0.5);
    }

    /// The Q5_K field readers over a hand-checked fixture: the five-bit code of weight `l` of
    /// pair `pair`, parity `h` is the low/high nibble of `qs[32·pair + l]` with `qh[l]` bit
    /// `2·pair + h` as its fifth bit, UNSIGNED; the `(scale, min)` pairs are the Q4_K family
    /// packing (`get_scale_min_k4`); every reader refuses a short block.
    #[test]
    fn q5_k_codes_fold_the_qh_plane_unsigned() {
        let mut blk = vec![0u8; Q5_K_BLOCK_BYTES];
        assert_eq!(Q5_K_BLOCK_BYTES, 176, "sizeof(block_q5_K) at af6528e");
        assert_eq!(Q5_K_QH_OFF, 16);
        assert_eq!(Q5_K_QS_OFF, 48);
        blk[0..2].copy_from_slice(&h(0.5).to_le_bytes());
        blk[2..4].copy_from_slice(&h(0.25).to_le_bytes());
        // scales[12] at offset 4: first four bytes scale 0..3, next four min 0..3 (6 bits each)
        blk[4] = 5;
        blk[8] = 7;
        // qh[32] at offset 16: qh[0] bit 0 (pair 0, h = 0) and bit 3 (pair 1, h = 1)
        blk[16] = 0b0000_1001;
        // qs[128] at offset 48: pair 0's byte 0 = 0xA3 → output 0 low nibble 3 | 16 = 19,
        // output 32 high nibble 0xA = 10; pair 1's byte 0 (offset 80) = 0x10 → output 64 = 0,
        // output 96 = 1 | 16 = 17
        blk[48] = 0xA3;
        blk[48 + 32] = 0x10;
        let codes = q5_k_codes(&blk).unwrap();
        assert_eq!(codes[0], 19);
        assert_eq!(codes[32], 10);
        assert_eq!(codes[64], 0);
        assert_eq!(codes[96], 17);
        assert_eq!(codes[1], 0);
        assert_eq!(codes[65], 0);
        // every code is in 0..=31: unsigned, never offset
        assert!(codes.iter().all(|&c| c <= 31));
        assert_eq!(q5_k_d(&blk).unwrap(), h(0.5));
        assert_eq!(q5_k_dmin(&blk).unwrap(), h(0.25));
        assert_eq!(q5_k_scale_mins(&blk).unwrap()[0], (5, 7));
        assert_eq!(q5_k_qh(&blk).unwrap()[0], 0b0000_1001);
        assert_eq!(q5_k_qs(&blk).unwrap()[0], 0xA3);
        assert_eq!(q5_k_qs(&blk).unwrap()[32], 0x10);
        // the oracle's arithmetic and order: d1 = 0.5·5 = 2.5, m1 = 0.25·7 = 1.75
        let mut out = [0f32; QK_K];
        dequant_q5_k_block(&blk, &mut out).unwrap();
        assert_eq!(out[0].to_bits(), (2.5f32 * 19.0 - 1.75).to_bits());
        assert_eq!(out[1].to_bits(), (-1.75f32).to_bits());
        // group 1 (outputs 32..63): scale 0, min 0 → y = 0·q − 0 = 0
        assert_eq!(out[32], 0.0);
        // short blocks refuse
        assert_eq!(
            q5_k_codes(&blk[..Q5_K_BLOCK_BYTES - 1]).err(),
            Some(QuantError::Truncated {
                need: Q5_K_BLOCK_BYTES,
                have: Q5_K_BLOCK_BYTES - 1
            })
        );
        assert_eq!(
            q5_k_scale_mins(&blk[..Q5_K_QH_OFF - 1]).err(),
            Some(QuantError::Truncated {
                need: Q5_K_QH_OFF,
                have: Q5_K_QH_OFF - 1
            })
        );
        assert!(matches!(
            q5_k_d(&blk[..3]),
            Err(QuantError::Truncated { need: 4, have: 3 })
        ));
        assert_eq!(ggml_type_name(GGML_TYPE_Q5_K), "Q5_K");
    }

    /// `dequant_q5_k_block` is llama.cpp's `dequantize_row_q5_K` in its operation order, cast for
    /// cast: an inline transcription of ggml-quants.c at `af6528e` (`d1 = d·sc`, `m1 = min·m`,
    /// `y = d1·(lo + qh ? 16 : 0) − m1`) over random blocks whose `d`/`dmin` cycle nine finite
    /// `f16` values (normal, subnormal, negative, maximal, tiny) is bit-identical to it.
    #[test]
    fn q5_k_dequant_is_llama_cpp_order() {
        fn scale_min(q: &[u8], j: usize) -> (u8, u8) {
            if j < 4 {
                (q[j] & 63, q[j + 4] & 63)
            } else {
                (
                    (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                    (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
                )
            }
        }
        fn llamacpp(blk: &[u8], y: &mut [f32; QK_K]) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let min = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let (sc, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..176]);
            let mut is = 0usize;
            let (mut u1, mut u2) = (1u8, 2u8);
            for j in (0..QK_K).step_by(64) {
                let (s0, m0) = scale_min(sc, is);
                let d1 = d * f32::from(s0);
                let m1 = min * f32::from(m0);
                let (s1, m1b) = scale_min(sc, is + 1);
                let d2 = d * f32::from(s1);
                let m2 = min * f32::from(m1b);
                let ql = &qs[j / 2..j / 2 + 32];
                for l in 0..32 {
                    let v = f32::from((ql[l] & 0xF) | if qh[l] & u1 != 0 { 16 } else { 0 });
                    y[j + l] = d1 * v - m1;
                }
                for l in 0..32 {
                    let v = f32::from((ql[l] >> 4) | if qh[l] & u2 != 0 { 16 } else { 0 });
                    y[j + 32 + l] = d2 * v - m2;
                }
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        const D: [u16; 9] = [
            0x3800, 0x0001, 0xbc00, 0x7bff, 0x0400, 0x3555, 0xcb00, 0x6800, 0x3c00,
        ];
        let mut s = 0x0719_5e1du64;
        let mut checked = 0usize;
        for b in 0..512usize {
            let mut blk = vec![0u8; Q5_K_BLOCK_BYTES];
            for byte in &mut blk[4..] {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                *byte = (s >> 33) as u8;
            }
            blk[0..2].copy_from_slice(&D[b % 9].to_le_bytes());
            blk[2..4].copy_from_slice(&D[(b / 9) % 9].to_le_bytes());
            let mut want = [0f32; QK_K];
            llamacpp(&blk, &mut want);
            let mut got = [0f32; QK_K];
            dequant_q5_k_block(&blk, &mut got).unwrap();
            for j in 0..QK_K {
                assert_eq!(
                    got[j].to_bits(),
                    want[j].to_bits(),
                    "block {b} lane {j}: got {:e} want {:e}",
                    got[j],
                    want[j]
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 512 * QK_K);
    }

    #[test]
    fn k_quant_scale_and_scale_bits_accessors_are_public_and_checked() {
        let mut blk = vec![0u8; Q2_K_BLOCK_BYTES];
        blk[0] = 0x51; // group 0: scale 1, min 5
        blk[QK_K / 16 + QK_K / 4 + 1] = 0x3C; // d bits of 1.0 (little-endian f16 0x3C00)
        blk[QK_K / 16 + QK_K / 4 + 3] = 0x38; // dmin bits of 0.5 (little-endian f16 0x3800)
        let scales = q2_k_scales(&blk).unwrap();
        assert_eq!(scales[0], 0x51);
        assert_eq!(q2_k_scale_min(scales[0]), (1, 5));
        assert_eq!(q2_k_d(&blk).unwrap(), 0x3C00);
        assert_eq!(q2_k_dmin(&blk).unwrap(), 0x3800);
        let mut b3 = vec![0u8; Q3_K_BLOCK_BYTES];
        b3[QK_K / 8 + QK_K / 4 + 13] = 0x3C;
        assert_eq!(q3_k_d(&b3).unwrap(), 0x3C00);
        let mut b6 = vec![0u8; Q6_K_BLOCK_BYTES];
        b6[QK_K / 2 + QK_K / 4 + QK_K / 16 + 1] = 0x38;
        assert_eq!(q6_k_d(&b6).unwrap(), 0x3800);
        let short = [0u8; 1];
        assert!(q2_k_d(&short).is_err());
        assert!(q3_k_d(&short).is_err());
        assert!(q6_k_d(&short).is_err());
    }

    #[test]
    fn f16_roundtrip_known_values() {
        assert_eq!(f16_to_f32(h(0.5)), 0.5);
        assert_eq!(f16_to_f32(h(1.0)), 1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    #[test]
    fn iq4_xs_scales_and_codes_unpack() {
        let mut blk = vec![0u8; IQ4_XS_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&h(0.5).to_le_bytes());
        // scales_h: group 0 high bits 0b10, group 1 high bits 0b01 -> bits 0..4 = 0b0110.
        blk[2] = 0b0000_0110;
        // scales_l: group 0 low nibble 0x3, group 1 high nibble 0x5.
        blk[4] = 0x53;
        // First 16-byte qs window: byte 0 low nibble 1, high nibble 2.
        blk[8] = 0x21;
        let s = iq4_xs_scales(&blk).unwrap();
        assert_eq!(s[0], (0x3 | (0b10 << 4)) - 32);
        assert_eq!(s[1], (0x5 | (0b01 << 4)) - 32);
        assert_eq!(s[2], -32);
        let codes = iq4_xs_codes(&blk).unwrap();
        assert_eq!(codes[0], 1);
        assert_eq!(codes[16], 2);
        assert_eq!(codes[32], 0);
        assert_eq!(iq4_xs_d(&blk).unwrap(), h(0.5));
    }

    #[test]
    fn iq4_xs_dequant_reads_the_lattice() {
        let mut blk = vec![0u8; IQ4_XS_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&h(1.0).to_le_bytes());
        // Group 0 stored scale 47 (low nibble 0xF, high bits 2) -> +15; group 1 stored 1 -> -31.
        blk[4] = 0x1F;
        blk[2] = 0b0000_0010;
        // qs byte 0: low code 0, high code 15.
        blk[8] = 0xF0;
        let mut out = [0f32; QK_K];
        dequant_iq4_xs_block(&blk, &mut out).unwrap();
        assert_eq!(out[0], 15.0 * f32::from(KVALUES_IQ4NL[0]));
        assert_eq!(out[16], 15.0 * f32::from(KVALUES_IQ4NL[15]));
        // Group 1's first code is 0 with scale -31.
        assert_eq!(out[32], -31.0 * f32::from(KVALUES_IQ4NL[0]));
    }

    #[test]
    fn iq4_xs_short_payload_is_refused() {
        let short = [0u8; IQ4_XS_BLOCK_BYTES - 1];
        assert_eq!(
            iq4_xs_scales(&short),
            Err(QuantError::Truncated {
                need: IQ4_XS_BLOCK_BYTES,
                have: IQ4_XS_BLOCK_BYTES - 1
            })
        );
        let mut out = [0f32; QK_K];
        assert!(dequant_iq4_xs_block(&short, &mut out).is_err());
    }

    #[test]
    fn iq4_nl_lattice_is_the_llama_cpp_table() {
        // ggml-common.h kvalues_iq4nl: strictly increasing, first -127, last 113.
        assert_eq!(KVALUES_IQ4NL[0], -127);
        assert_eq!(KVALUES_IQ4NL[15], 113);
        assert!(KVALUES_IQ4NL.windows(2).all(|w| w[0] < w[1]));
    }

    /// The dequant oracle over every real `IQ4_XS` block, checked against llama.cpp
    /// `dequantize_row_iq4_xs` at `af6528e`. The input is the 16 `ffn_{gate,up}_exps` tensors of
    /// layers 0-7 of `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (sha256
    /// `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`), concatenated as raw
    /// 136-byte blocks (2,281,701,376 bytes, sha256
    /// `610b2b041e32c1c476838aca80de7ae47c540c07b2a45b91913ec1ceabe2a769`), staged by
    /// `IQ4_XS_RAW`. The aggregates are order-independent `u64` sums over the f32 bit patterns, so
    /// they compare exactly across the two implementations. Skipped when the file is not staged.
    #[test]
    fn iq4_xs_real_blocks_agree_with_llama_cpp() {
        let Ok(path) = std::env::var("IQ4_XS_RAW") else {
            return;
        };
        let raw = std::fs::read(path).expect("read IQ4_XS_RAW");
        assert_eq!(raw.len() % IQ4_XS_BLOCK_BYTES, 0, "whole blocks only");
        let blocks = raw.len() / IQ4_XS_BLOCK_BYTES;
        let mut sum = 0u64;
        let mut xor = 0u64;
        let mut mix = 0u64;
        let mut nan = 0usize;
        let mut maxabs = 0f32;
        let mut out = [0f32; QK_K];
        let mut b = 0usize;
        while b < blocks {
            let o = b * IQ4_XS_BLOCK_BYTES;
            dequant_iq4_xs_block(&raw[o..o + IQ4_XS_BLOCK_BYTES], &mut out).expect("whole block");
            let mut i = 0usize;
            while i < QK_K {
                let bits = u64::from(out[i].to_bits());
                sum = sum.wrapping_add(bits);
                xor ^= bits;
                mix = mix.wrapping_add(bits.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                maxabs = maxabs.max(out[i].abs());
                nan += usize::from(out[i].is_nan());
                i += 1;
            }
            b += 1;
        }
        assert_eq!(blocks, 16_777_216);
        assert_eq!(nan, 0);
        assert_eq!(maxabs, 1.546_646_1_f32);
        assert_eq!(sum, 0x7c59_1fc7_6468_3ef0);
        assert_eq!(xor, 0x00f4_4220);
        assert_eq!(mix, 0xf3cb_d8c8_fc69_69b0);
    }

    #[test]
    fn iq4_nl_block_is_18_bytes_and_reads_the_lattice() {
        assert_eq!(block_geom(GGML_TYPE_IQ4_NL), Some((32, 18)));
        assert_eq!(ggml_type_name(GGML_TYPE_IQ4_NL), "IQ4_NL");
        let mut blk = vec![0u8; IQ4_NL_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&h(1.0).to_le_bytes());
        blk[2] = 0xF0; // low code 0, high code 15
        assert_eq!(iq4_nl_d(&blk).unwrap(), h(1.0));
        let codes = iq4_nl_codes(&blk).unwrap();
        assert_eq!(codes[0], 0);
        assert_eq!(codes[16], 15);
        let mut out = [0f32; IQ4_NL_QK];
        dequant_iq4_nl_block(&blk, &mut out).unwrap();
        assert_eq!(out[0], f32::from(KVALUES_IQ4NL[0]));
        assert_eq!(out[16], f32::from(KVALUES_IQ4NL[15]));
        let short = [0u8; IQ4_NL_BLOCK_BYTES - 1];
        assert_eq!(
            iq4_nl_codes(&short),
            Err(QuantError::Truncated {
                need: IQ4_NL_BLOCK_BYTES,
                have: IQ4_NL_BLOCK_BYTES - 1
            })
        );
    }

    /// The `IQ4_NL` dequant oracle over real blocks, checked against llama.cpp
    /// `dequantize_row_iq4_nl` at `af6528e`. The input is every 320th 18-byte block of the 35B
    /// `per_layer_token_embd.weight` PLE gather table (640,014,336 blocks, 11,520,258,048 bytes,
    /// shard 2), 2,000,000 blocks staged by `IQ4_NL_RAW`. The aggregates are the order-independent
    /// `u64` sums over the f32 bit patterns. Skipped when the file is not staged.
    #[test]
    fn iq4_nl_real_blocks_agree_with_llama_cpp() {
        let Ok(path) = std::env::var("IQ4_NL_RAW") else {
            return;
        };
        let raw = std::fs::read(path).expect("read IQ4_NL_RAW");
        assert_eq!(raw.len() % IQ4_NL_BLOCK_BYTES, 0, "whole blocks only");
        let blocks = raw.len() / IQ4_NL_BLOCK_BYTES;
        let mut sum = 0u64;
        let mut xor = 0u64;
        let mut mix = 0u64;
        let mut nan = 0usize;
        let mut maxabs = 0f32;
        let mut out = [0f32; IQ4_NL_QK];
        let mut b = 0usize;
        while b < blocks {
            let o = b * IQ4_NL_BLOCK_BYTES;
            dequant_iq4_nl_block(&raw[o..o + IQ4_NL_BLOCK_BYTES], &mut out).expect("whole block");
            let mut i = 0usize;
            while i < IQ4_NL_QK {
                let bits = u64::from(out[i].to_bits());
                sum = sum.wrapping_add(bits);
                xor ^= bits;
                mix = mix.wrapping_add(bits.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                maxabs = maxabs.max(out[i].abs());
                nan += usize::from(out[i].is_nan());
                i += 1;
            }
            b += 1;
        }
        assert_eq!(blocks, 2_000_000);
        assert_eq!(nan, 0);
        assert_eq!(maxabs, 1.588_081_4f32);
        assert_eq!(sum, 0x01e0_6fa3_5fee_5300);
        assert_eq!(xor, 0x0000_0000_86b7_c000);
        assert_eq!(mix, 0xfcc2_3bef_4cc0_cf00);
    }

    #[test]
    fn dequant_zero_block_is_constant_min() {
        let mut blk = vec![0u8; Q4_K_BLOCK_BYTES];
        // d = 1.0, dmin = 1.0, but sc = 0, m = 0 -> every weight 0.
        blk[0..2].copy_from_slice(&h(1.0).to_le_bytes());
        blk[2..4].copy_from_slice(&h(1.0).to_le_bytes());
        let mut out = [9.0f32; QK_K];
        dequant_q4_k_block(&blk, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
    }

    // ── IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS / IQ3_S / IQ1_M ───────────────────────────

    /// Every IQ carrier type: the four of item 719 and the three of item 724.
    const IQ_TYPES: [u32; 7] = [
        GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ3_S,
        GGML_TYPE_IQ1_M,
    ];

    /// A deterministic IQ block of type `t` from an LCG stream, with the `f16` scale `d` set to
    /// `d_bits` (every code field random, so every lattice index and scale code is reachable).
    /// `IQ1_M` has no `d` field: its scale is written into the high nibbles of the odd `scales`
    /// bytes, as [`iq1_m_d`] assembles it.
    fn iq_block(t: u32, seed: u64, d_bits: u16) -> Vec<u8> {
        let (_, bb) = block_geom(t).expect("an IQ type");
        let mut s = seed;
        let mut blk: Vec<u8> = (0..bb)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (s >> 33) as u8
            })
            .collect();
        if t == GGML_TYPE_IQ1_M {
            let base = QK_K / 8 + 2 * (QK_K / 32);
            for (i, nib) in [(1usize, 0u32), (3, 4), (5, 8), (7, 12)] {
                blk[base + i] =
                    (blk[base + i] & 0x0f) | (((u32::from(d_bits) >> nib) & 0xf) as u8) << 4;
            }
            assert_eq!(iq1_m_d(&blk).unwrap(), d_bits);
        } else {
            blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        }
        blk
    }

    /// The block's 32-lane sub-blocks as the carrier view, with the Q32.32 `d` every finite `f16`
    /// decodes to exactly (every finite `f16` is a multiple of `2^-24`).
    fn d_q32(d_bits: u16) -> i64 {
        let (e, m) = ((d_bits >> 10) & 0x1f, i64::from(d_bits & 0x3ff));
        let mut v = if e == 0 {
            m << 8
        } else {
            (m + 1024) << (e + 7)
        };
        if d_bits >> 15 == 1 {
            v = -v;
        }
        v
    }

    /// The lattice tables are llama.cpp's: the value sets, the first and last entries, the sign
    /// table's first rows and the delta.
    #[test]
    fn iq_grids_are_the_llama_cpp_tables() {
        for grid in [&IQ2_XXS_GRID[..], &IQ2_XS_GRID[..], &IQ2_S_GRID[..]] {
            for v in grid {
                for j in 0..8 {
                    assert!(
                        matches!(lattice_byte(*v, j), 8 | 25 | 43),
                        "IQ2 lattice byte {} is not one of {{8, 25, 43}}",
                        lattice_byte(*v, j)
                    );
                }
            }
        }
        assert_eq!(IQ2_XXS_GRID[0], 0x0808_0808_0808_0808);
        assert_eq!(IQ2_XXS_GRID[255], 0x2b2b_2b19_0808_1908);
        assert_eq!(IQ2_XS_GRID[511], 0x2b2b_2b2b_2b2b_2b2b);
        assert_eq!(IQ2_S_GRID[1023], 0x2b2b_2b2b_2b2b_2b2b);
        for v in &IQ1_S_GRID {
            for j in 0..8 {
                assert!(matches!(lattice_byte(*v, j), 0 | 1 | 0xff));
            }
        }
        assert_eq!(IQ1_S_GRID[0], 0xffff_ffff_ffff_ffff);
        assert_eq!(IQ1_S_GRID[2047], 0x0101_0101_0101_0101);
        for v in &IQ3_XXS_GRID {
            for j in 0..4 {
                assert!(
                    matches!(lattice_lane(*v, j), 4 | 12 | 20 | 28 | 36 | 44 | 52 | 62),
                    "IQ3_XXS lane {} is not one of the eight magnitudes",
                    lattice_lane(*v, j)
                );
            }
        }
        assert_eq!(IQ3_XXS_GRID[0], 0x0404_0404);
        assert_eq!(IQ3_XXS_GRID[255], 0x3e34_1c04);
        for v in &IQ3_S_GRID {
            for j in 0..4 {
                assert!(matches!(
                    lattice_lane(*v, j),
                    1 | 3 | 5 | 7 | 9 | 11 | 13 | 15
                ));
            }
        }
        assert_eq!(IQ3_S_GRID[0], 0x0101_0101);
        assert_eq!(IQ3_S_GRID[511], 0x0f0f_0101);
        assert_eq!(KSIGNS_IQ2XS[0], 0);
        assert_eq!(KSIGNS_IQ2XS[1], 129);
        assert_eq!(KSIGNS_IQ2XS[127], 255);
        assert_eq!(KMASK_IQ2XS, [1, 2, 4, 8, 16, 32, 64, 128]);
        assert_eq!(IQ1S_DELTA, 0.125);
        assert_eq!(IQ1M_DELTA, 0.125);
        assert_eq!(IQ2_LATTICE_MAX, 43);
        assert_eq!(IQ1_S_LATTICE_MAX, 9);
        assert_eq!(IQ3_XXS_LATTICE_MAX, 62);
        assert_eq!(IQ3_S_LATTICE_MAX, 15);
        // the slope law, one table: /8 for the IQ2/IQ1 carriers, /4 for IQ3_XXS, whole for IQ3_S
        for t in [
            GGML_TYPE_IQ2_XXS,
            GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S,
            GGML_TYPE_IQ1_S,
            GGML_TYPE_IQ1_M,
        ] {
            assert_eq!(iq_slope_shift(t), Some(3));
        }
        assert_eq!(iq_slope_shift(GGML_TYPE_IQ3_XXS), Some(2));
        assert_eq!(iq_slope_shift(GGML_TYPE_IQ3_S), Some(0));
        assert_eq!(iq_slope_shift(GGML_TYPE_IQ4_NL), None);
    }

    #[test]
    fn iq2_iq1_geometry_and_names() {
        assert_eq!(block_geom(GGML_TYPE_IQ2_XXS), Some((256, 66)));
        assert_eq!(block_geom(GGML_TYPE_IQ2_XS), Some((256, 74)));
        assert_eq!(block_geom(GGML_TYPE_IQ2_S), Some((256, 82)));
        assert_eq!(block_geom(GGML_TYPE_IQ1_S), Some((256, 50)));
        // `ggml-common.h` block_iq3_xxs / iq3_s / iq1_m: 2 + 96, 2 + 64 + 8 + 32 + 4, 32 + 16 + 8
        assert_eq!(block_geom(GGML_TYPE_IQ3_XXS), Some((256, 98)));
        assert_eq!(block_geom(GGML_TYPE_IQ3_S), Some((256, 110)));
        assert_eq!(block_geom(GGML_TYPE_IQ1_M), Some((256, 56)));
        assert_eq!(ggml_type_name(GGML_TYPE_IQ2_XXS), "IQ2_XXS");
        assert_eq!(ggml_type_name(GGML_TYPE_IQ2_XS), "IQ2_XS");
        assert_eq!(ggml_type_name(GGML_TYPE_IQ2_S), "IQ2_S");
        assert_eq!(ggml_type_name(GGML_TYPE_IQ1_S), "IQ1_S");
        assert_eq!(ggml_type_name(GGML_TYPE_IQ3_XXS), "IQ3_XXS");
        assert_eq!(ggml_type_name(GGML_TYPE_IQ3_S), "IQ3_S");
        assert_eq!(ggml_type_name(GGML_TYPE_IQ1_M), "IQ1_M");
        // the type ids are `ggml.h`'s at af6528e (sha256 36c1c93e…): IQ3_XXS 18, IQ1_S 19,
        // IQ4_NL 20, IQ3_S 21, IQ2_S 22, IQ1_M 29
        assert_eq!(GGML_TYPE_IQ3_XXS, 18);
        assert_eq!(GGML_TYPE_IQ1_S, 19);
        assert_eq!(GGML_TYPE_IQ4_NL, 20);
        assert_eq!(GGML_TYPE_IQ3_S, 21);
        assert_eq!(GGML_TYPE_IQ2_S, 22);
        assert_eq!(GGML_TYPE_IQ1_M, 29);
        for t in IQ_TYPES {
            assert_eq!(
                required_bytes(t, 256).unwrap(),
                u64::from(block_geom(t).unwrap().1 as u16)
            );
            assert_eq!(
                required_bytes(t, 257).unwrap(),
                2 * u64::from(block_geom(t).unwrap().1 as u16)
            );
        }
    }

    /// Every accessor refuses a short payload with the block geometry, never panics, and the
    /// group view refuses a sub-block index past 8.
    #[test]
    fn iq_short_payload_is_refused() {
        for t in IQ_TYPES {
            let bb = block_geom(t).unwrap().1;
            let short = vec![0u8; bb - 1];
            assert_eq!(
                iq_d(t, &short),
                Err(QuantError::Truncated {
                    need: bb,
                    have: bb - 1
                })
            );
            assert_eq!(
                iq_group(t, &short, 0),
                Err(QuantError::Truncated {
                    need: bb,
                    have: bb - 1
                })
            );
            let full = iq_block(t, 7, 0x3800);
            assert_eq!(
                iq_group(t, &full, IQ3_GROUPS),
                Err(QuantError::Truncated {
                    need: IQ3_GROUPS,
                    have: IQ3_GROUPS + 1
                })
            );
            let mut out = [0f32; QK_K];
            assert_eq!(
                dequant_block(t, &short, &mut out),
                Err(QuantError::Truncated {
                    need: bb,
                    have: bb - 1
                })
            );
        }
        assert_eq!(
            iq_group(GGML_TYPE_IQ4_NL, &iq_block(GGML_TYPE_IQ1_S, 1, 0x3800), 0),
            Err(QuantError::UnknownType(GGML_TYPE_IQ4_NL))
        );
        assert_eq!(
            iq_d(GGML_TYPE_IQ4_NL, &[0u8; 18]),
            Err(QuantError::UnknownType(GGML_TYPE_IQ4_NL))
        );
        // IQ1_M's scale-code reader refuses a sub-block index past 8 too
        assert_eq!(
            iq1_m_scale_codes(&iq_block(GGML_TYPE_IQ1_M, 1, 0x3800), IQ3_GROUPS),
            Err(QuantError::Truncated {
                need: IQ3_GROUPS,
                have: IQ3_GROUPS + 1
            })
        );
    }

    /// THE CARRIER IDENTITY: on random blocks of each type, with `d` normal, subnormal, negative
    /// and maximal, the kernel form `d·(2·sub + 1)/2^slope_shift·lattice[j]` equals the
    /// llama.cpp-order oracle lane by lane, bit for bit, and the Q32.32 slopes are exact. The
    /// lattice lookup is the weight value; nothing is expanded.
    #[test]
    fn iq_lattice_times_slope_is_the_oracle() {
        for (t, oracle) in [
            (
                GGML_TYPE_IQ2_XXS,
                dequant_iq2_xxs_block as fn(&[u8], &mut [f32; QK_K]) -> Result<(), QuantError>,
            ),
            (GGML_TYPE_IQ2_XS, dequant_iq2_xs_block),
            (GGML_TYPE_IQ2_S, dequant_iq2_s_block),
            (GGML_TYPE_IQ1_S, dequant_iq1_s_block),
            (GGML_TYPE_IQ3_XXS, dequant_iq3_xxs_block),
            (GGML_TYPE_IQ3_S, dequant_iq3_s_block),
            (GGML_TYPE_IQ1_M, dequant_iq1_m_block),
        ] {
            for d_bits in [0x3800u16, 0x0001, 0xbc00, 0x7bff, 0x0400] {
                for seed in 1..24u64 {
                    let blk = iq_block(t, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), d_bits);
                    let mut want = [0f32; QK_K];
                    oracle(&blk, &mut want).expect("oracle");
                    assert_eq!(iq_d(t, &blk).unwrap(), d_bits, "{t}: the block scale");
                    let d = f16_to_f32(d_bits);
                    let d_q32 = d_q32(d_bits);
                    let mut ib = 0usize;
                    while ib < IQ3_GROUPS {
                        let g = iq_group(t, &blk, ib).expect("group");
                        assert_eq!(g.slope_shift, iq_slope_shift(t).unwrap());
                        let g = iq_group(t, &blk, ib).expect("group");
                        let slopes = g.slopes_q32(d_q32).expect("the slopes are exact");
                        let mut j = 0usize;
                        while j < 32 {
                            assert_eq!(
                                g.weight_f32(d, j).to_bits(),
                                want[32 * ib + j].to_bits(),
                                "{t} d={d_bits:#x} block {ib} lane {j}"
                            );
                            // the Q32.32 weight is the slope times the lattice value, in range
                            let _ = slopes[j / 16]
                                .checked_mul(i64::from(g.lattice[j]))
                                .expect("q32 weight");
                            j += 1;
                        }
                        ib += 1;
                    }
                }
            }
        }
    }

    /// Every lattice index of every table is reachable from some random block of its type, and
    /// the group view exercises all of them (the exhaustive synthetic stream the llama.cpp
    /// oracle harness scores is staged by `IQ2_XXS_RAW` and siblings below).
    #[test]
    fn iq_every_lattice_index_is_reachable() {
        let mut seen = [
            vec![false; 256],
            vec![false; 512],
            vec![false; 1024],
            vec![false; 2048],
            vec![false; 256],
            vec![false; 512],
            vec![false; 2048],
        ];
        for (i, t) in IQ_TYPES.into_iter().enumerate() {
            for seed in 1..4000u64 {
                let blk = iq_block(t, seed, 0x3800);
                let mut ib = 0usize;
                while ib < IQ3_GROUPS {
                    for l in 0..4 {
                        // the IQ3 types read TWO 4-lane entries per 8-lane group: mark both
                        if t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S {
                            for e in [2 * l, 2 * l + 1] {
                                let idx = if t == GGML_TYPE_IQ3_XXS {
                                    usize::from(iq3_xxs_qs(&blk).unwrap()[8 * ib + e])
                                } else {
                                    let qs = iq3_s_qs(&blk).unwrap();
                                    let qh = iq3_s_qh(&blk).unwrap()[ib];
                                    usize::from(qs[8 * ib + e]) | (usize::from((qh >> e) & 1) << 8)
                                };
                                seen[i][idx] = true;
                            }
                            iq_group(t, &blk, ib).expect("group");
                            continue;
                        }
                        let idx = match t {
                            GGML_TYPE_IQ1_M => {
                                let qs = iq1_m_qs(&blk).unwrap();
                                let qh = iq1_m_qh(&blk).unwrap()[ib];
                                usize::from(qs[4 * ib + l])
                                    | (usize::from((qh >> (4 * l)) & 7) << 8)
                            }
                            GGML_TYPE_IQ2_XXS => {
                                ((iq2_xxs_aux(&blk).unwrap()[ib][0] >> (8 * l)) & 0xff) as usize
                            }
                            GGML_TYPE_IQ2_XS => {
                                usize::from(iq2_xs_qs(&blk).unwrap()[4 * ib + l] & 511)
                            }
                            GGML_TYPE_IQ2_S => {
                                let qs = iq2_s_qs(&blk).unwrap();
                                let qh = iq2_s_qh(&blk).unwrap();
                                (u32::from(qs[4 * ib + l])
                                    | ((u32::from(qh[ib]) << (8 - 2 * l)) & 0x300))
                                    as usize
                            }
                            _ => {
                                let qs = iq1_s_qs(&blk).unwrap();
                                let qh = iq1_s_qh(&blk).unwrap();
                                usize::from(qs[4 * ib + l])
                                    | (usize::from((qh[ib] >> (3 * l)) & 7) << 8)
                            }
                        };
                        seen[i][idx] = true;
                        iq_group(t, &blk, ib).expect("group");
                    }
                    ib += 1;
                }
            }
            assert!(
                seen[i].iter().all(|&s| s),
                "type {t}: a lattice index is unreachable"
            );
        }
    }

    /// The order-independent aggregates of an `f32` stream: blocks, `NaN` count, `max |w|`, and
    /// the wrapping `u64` `Σ bits`, `⊕ bits`, `Σ bits·0x9E3779B97F4A7C15` over the bit patterns.
    /// The same six figures `tools/item719-llama-oracle.c` prints for llama.cpp's own dequantizer.
    #[derive(Default)]
    struct Agg {
        blocks: u64,
        nan: u64,
        maxabs: f32,
        sum: u64,
        xor: u64,
        mix: u64,
    }

    fn fold_f32(agg: &mut Agg, w: f32) {
        let bits = u64::from(w.to_bits());
        agg.sum = agg.sum.wrapping_add(bits);
        agg.xor ^= bits;
        agg.mix = agg
            .mix
            .wrapping_add(bits.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        agg.nan += u64::from(w.is_nan());
        agg.maxabs = agg.maxabs.max(w.abs());
    }

    /// The crate oracle over a raw whole-block stream of type `t`.
    fn aggregate_stream(t: u32, raw: &[u8]) -> Agg {
        let (_, bb) = block_geom(t).unwrap();
        assert_eq!(raw.len() % bb, 0, "whole blocks only");
        let mut agg = Agg::default();
        let mut out = [0f32; QK_K];
        let mut o = 0usize;
        while o < raw.len() {
            dequant_block(t, &raw[o..o + bb], &mut out).expect("whole block");
            for &w in &out {
                fold_f32(&mut agg, w);
            }
            agg.blocks += 1;
            o += bb;
        }
        agg
    }

    /// The crate oracle over EVERY tensor of type `t` in the GGUF at `path`, read in whole-block
    /// windows (the payloads are never resident whole). `tools/item719-llama-oracle.c` walks the
    /// same directory and prints the same aggregates for llama.cpp's dequantizer.
    fn aggregate_gguf_type(t: u32, path: &str) -> Agg {
        use crate::format::gguf::{host_read_at, Gguf};
        let g = Gguf::open(path).expect("open the GGUF");
        let (qk, bb) = block_geom(t).unwrap();
        assert_eq!(qk, QK_K);
        let window = (64usize << 20) / bb * bb;
        let mut agg = Agg::default();
        let mut out = [0f32; QK_K];
        let mut tensors = 0usize;
        for td in &g.header.tensors {
            if td.ggml_type != t {
                continue;
            }
            tensors += 1;
            let n_bytes = td.n_bytes().unwrap().expect("the type has geometry");
            assert_eq!(
                n_bytes % bb as u64,
                0,
                "{}: whole blocks only",
                String::from_utf8_lossy(&td.name)
            );
            let base = g.header.data0 + td.offset;
            let mut off = 0u64;
            while off < n_bytes {
                let n = (window as u64).min(n_bytes - off) as usize;
                let raw = host_read_at(path, base + off, n).expect("read the window");
                let mut o = 0usize;
                while o < raw.len() {
                    dequant_block(t, &raw[o..o + bb], &mut out).expect("whole block");
                    for &w in &out {
                        fold_f32(&mut agg, w);
                    }
                    agg.blocks += 1;
                    o += bb;
                }
                off += n as u64;
            }
        }
        assert!(tensors > 0, "the GGUF carries no tensor of type {t}");
        agg
    }

    /// The fixtures of one IQ carrier: the env naming its synthetic stream, the stream's note,
    /// llama.cpp's five aggregates and `max |w|` on it, and the same six on every real tensor of
    /// the type in the shard.
    #[allow(
        clippy::type_complexity,
        reason = "one row per type: the env names, the two fixtures' five aggregates and maxima"
    )]
    type Fixtures<const N: usize> = [(
        u32,
        &'static str,
        &'static str,
        [u64; 5],
        f32,
        [u64; 5],
        f32,
    ); N];

    /// Assert the crate oracle reproduces llama.cpp's aggregates on every staged fixture of
    /// `cases`: the synthetic stream when its env is set, the real shard when `GSQ_IQ_GGUF` is.
    fn assert_llama_cpp_fixtures<const N: usize>(cases: Fixtures<N>) {
        let real = std::env::var("GSQ_IQ_GGUF").ok();
        for (t, env, stream_note, synth, synth_max, want, want_max) in cases {
            if let Ok(path) = std::env::var(env) {
                let raw = std::fs::read(&path).expect("read the staged stream");
                let got = aggregate_stream(t, &raw);
                eprintln!(
                "type {t} synthetic {stream_note}: blocks {} nan {} sum {:#018x} xor {:#018x} mix {:#018x} maxabs {}",
                got.blocks, got.nan, got.sum, got.xor, got.mix, got.maxabs
            );
                assert_eq!(got.blocks, synth[0], "{t} {stream_note}");
                assert_eq!(got.nan, synth[1], "{t} NaN count");
                assert_eq!(got.sum, synth[2], "{t} Σ bits");
                assert_eq!(got.xor, synth[3], "{t} ⊕ bits");
                assert_eq!(got.mix, synth[4], "{t} mixed bits");
                assert_eq!(got.maxabs, synth_max, "{t} max |w|");
            }
            if let Some(path) = &real {
                let got = aggregate_gguf_type(t, path);
                eprintln!(
                "type {t} real: blocks {} nan {} sum {:#018x} xor {:#018x} mix {:#018x} maxabs {}",
                got.blocks, got.nan, got.sum, got.xor, got.mix, got.maxabs
            );
                assert_eq!(got.blocks, want[0], "{t}: real blocks");
                assert_eq!(got.nan, want[1], "{t}: real NaN count");
                assert_eq!(got.sum, want[2], "{t}: real Σ bits");
                assert_eq!(got.xor, want[3], "{t}: real ⊕ bits");
                assert_eq!(got.mix, want[4], "{t}: real mixed bits");
                assert_eq!(got.maxabs, want_max, "{t}: real max |w|");
            }
        }
    }

    /// `dequantize_row_iq3_xxs` / `_iq3_s` / `_iq1_m` through the extended
    /// `tools/item719-llama-oracle.c` (`evidence/item724/oracle/`): the synthetic streams
    /// (`IQ3_XXS_RAW` / `IQ3_S_RAW` / `IQ1_M_RAW`, 65,536 blocks each, every lattice index, sign
    /// pattern and scale code) and every real tensor of the three types in the same shard
    /// (`GSQ_IQ_GGUF`). The real block counts are the directory's: 2 / 30 / 6 tensors, 2,097,152 /
    /// 31,457,280 / 6,291,456 blocks.
    #[test]
    fn iq3_iq1m_blocks_agree_with_llama_cpp() {
        // (type, env, stream note, synth [blocks, nan, Σ, ⊕, mix], synth max, real [...], real max)
        let cases: Fixtures<3> = [
            // IQ3_XXS: synth 65536; real 2 tensors, 2,097,152 blocks
            (
                GGML_TYPE_IQ3_XXS,
                "IQ3_XXS_RAW",
                "IQ3_XXS.synth.bin sha256 22fc4981d3bdf16448cf4e6bee4c224190b6edb21c9536125aedd8ed773461c7",
                [
                    65_536,
                    0,
                    0x0081_cb4c_3c26_af50,
                    0x0000_0000_0ca9_3a80,
                    0x4a00_af5b_0937_2190,
                ],
                31_474_672.0,
                [
                    2_097_152,
                    0,
                    0x0f8e_8ca4_a532_af08,
                    0x0000_0000_0604_a238,
                    0x8970_73c9_aa40_3ba8,
                ],
                1.240_205_8_f32,
            ),
            // IQ3_S: synth 65536; real 30 tensors, 31,457,280 blocks
            (
                GGML_TYPE_IQ3_S,
                "IQ3_S_RAW",
                "IQ3_S.synth.bin sha256 5e783adc97408e91b110a27c4916f9ba63c7a8135ae6f05bb0acdcb143f0c195",
                [
                    65_536,
                    0,
                    0x0081_cec8_9a8b_e9f0,
                    0x0000_0000_887b_67d0,
                    0x68b5_b540_222a_70b0,
                ],
                30_459_360.0,
                [
                    31_457_280,
                    0,
                    0xe962_bad1_3a60_3b10,
                    0x0000_0000_78e1_18d0,
                    0xffec_871e_6920_9850,
                ],
                2.115_726_5_f32,
            ),
            // IQ1_M: synth 65536; real 6 tensors, 6,291,456 blocks
            (
                GGML_TYPE_IQ1_M,
                "IQ1_M_RAW",
                "IQ1_M.synth.bin sha256 020741f28197a60ae7ff51724849bb541f4649b88e9e82d6024b789059e6d7fc",
                [
                    65_536,
                    0,
                    0x007f_abc2_0959_01c0,
                    0x0000_0000_0e8a_8380,
                    0x7dca_f2ca_a2a6_24c0,
                ],
                1_105_380.0,
                [
                    6_291_456,
                    0,
                    0x2e9d_1b57_8e47_4900,
                    0x0000_0000_82b1_0b00,
                    0x750a_e5eb_4d34_fd00,
                ],
                1.487_274_2_f32,
            ),
        ];
        assert_llama_cpp_fixtures(cases);
    }

    /// llama.cpp's own aggregates over the two fixtures, per type: the synthetic exhaustive stream
    /// (`IQ2_*_RAW`: 65,536 blocks, every lattice index and scale code, `d` cycling nine finite
    /// `f16` values; `tools/item719-iq-synth.py` writes it) and the REAL GSQ-RCO shard
    /// (`GSQ_IQ_GGUF`: `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, sha256
    /// `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11`, the main shard of the
    /// build the item 523 row serves). Both from `dequantize_row_*` of `libggml-base.so` built at
    /// `af6528e6df5d798f7f1363ec1141699be0f638e2` through `tools/item719-llama-oracle.c`: the
    /// stream file's sha256 and the library's are in `evidence/item719/`. Each fixture is scored
    /// when its env is staged and skipped otherwise.
    #[test]
    fn iq2_iq1_blocks_agree_with_llama_cpp() {
        let cases: Fixtures<4> = [
            // IQ2_XXS: synth 65536 blocks; real 33 tensors, 34,603,008 blocks
            (
                GGML_TYPE_IQ2_XXS,
                "IQ2_XXS_RAW",
                "IQ2_XXS.synth.bin sha256 137c5ada6e36f05f3758434a3743031dd1eca87f0a243b707ecb1ad96513a89d",
                [
                    65_536,
                    0,
                    0x0081_28e5_5762_f0c0,
                    0x0000_0000_0848_37a0,
                    0x5697_83ec_ef3a_bfc0,
                ],
                10_914_604.0,
                [
                    34_603_008,
                    0,
                    0x00da_c369_2047_1f7c,
                    0x0000_0000_07c1_2324,
                    0xe8ea_ed0b_b6ed_a52c,
                ],
                1.583_687_8_f32,
            ),
            // IQ2_XS: synth 65536; real 28 tensors, 29,360,128 blocks
            (
                GGML_TYPE_IQ2_XS,
                "IQ2_XS_RAW",
                "IQ2_XS.synth.bin sha256 11efb891dfe600eb72c01ff444b427ce5992cf51c982ea05aafe7a73d304e39c",
                [
                    65_536,
                    0,
                    0x0081_3b11_548a_8700,
                    0x0000_0000_076d_0b00,
                    0xe213_f563_0ec1_1300,
                ],
                10_914_604.0,
                [
                    29_360_128,
                    0,
                    0xd9f2_537a_5618_5c64,
                    0x0000_0000_033f_8d0c,
                    0x6025_1be1_2da8_0434,
                ],
                1.341_945_6_f32,
            ),
            // IQ2_S: synth 65536; real 15 tensors, 15,728,640 blocks
            (
                GGML_TYPE_IQ2_S,
                "IQ2_S_RAW",
                "IQ2_S.synth.bin sha256 682a78a5abec9302753c518e7d6da943d4b63efdccaa2bda4ac1ae760c64adde",
                [
                    65_536,
                    0,
                    0x0081_341f_0baf_3b88,
                    0x0000_0000_7075_fad8,
                    0x169a_ecac_8385_c228,
                ],
                10_914_604.0,
                [
                    15_728_640,
                    0,
                    0x74c4_dfc1_c4a9_71c8,
                    0x0000_0000_807a_c708,
                    0xd64d_e01c_50d3_3568,
                ],
                1.360_071_2_f32,
            ),
            // IQ1_S: synth 65536; real 6 tensors, 6,291,456 blocks
            (
                GGML_TYPE_IQ1_S,
                "IQ1_S_RAW",
                "IQ1_S.synth.bin sha256 aaf5951c34b2e70713cffccc3f6b6db3846d109126906803a254efd09685a76b",
                [
                    65_536,
                    0,
                    0x007f_b348_5492_50e0,
                    0x0000_0000_7b0a_ca20,
                    0x8044_1830_4fed_2260,
                ],
                1_105_380.0,
                [
                    6_291_456,
                    0,
                    0x2e98_80f3_eb47_2a80,
                    0x0000_0000_059e_fc80,
                    0xc437_4120_8e6c_7c80,
                ],
                1.501_693_7_f32,
            ),
        ];
        assert_llama_cpp_fixtures(cases);
    }
}
