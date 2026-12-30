//! simt::dp4a — the integer-dot (DP4A) chart GEMV: the k-packed `OpSUDot` decode kernel with
//! its dynamic-activation-scale form, the batch-tiled prefill GEMM, and the roofline probe that
//! measures the instruction's own ceiling. Cut verbatim from `simt.rs`.
//!
//! The IQ4 lattice carriers (`IQ4_XS`, `IQ4_NL`) ride the same decode kernel beside Q4: the
//! nibble plane is Q4's, but a code is an index into the fixed 16-entry `IQ4_NL` int8 lattice, so
//! each phase word is mapped byte by byte through a function-local table of splatted lattice
//! bytes before ONE `OpSDot` (signed lattice × signed int8 activation), and the block epilogue
//! multiplies the exact integer sum by the stored sub-scale byte in the integer ring, then by
//! `d·sx` in f32. One definition for both carriers — `IQ4_NL`'s stored sub-scale byte is 1.
//!
//! `Carrier::Q5K` (`Q5_K` as stored, Orca item 728) rides Q4's phase loop: the low nibbles of the
//! block's 32 codes are four words, the fifth bit of each is one word per block (bit `j` = code
//! `j`'s), and the block's six-bit `(sc, m)` pair is a sixth word; `dm` is the super-block's
//! `f16(d) | f16(dmin)<<16`. The phase keeps its four fifth bits from the high word (the byte at
//! `8·cj`, masked `& 0x55` after shifting by `l`, compressed to 0..3 and spread by
//! `· 0x0204_0810 & 0x1010_1010`), the dot is `OpSUDot`,
//! the epilogue multiplies the block's integer sum by `sc` in the integer ring, by `d·sx` in f32
//! and adds `−(dmin·m)·xs`: the stored fields, nothing rounded.

use super::*;
use crate::gpu::nn::OP_FSUB;

/// OpConstantComposite (result type, result, constituents…) — the lattice table's initializer.
const OP_CONSTANT_COMPOSITE: u32 = 44;
/// OpFNeg (type, result, operand) — the Q5_K intercept `−(dmin·m)`.
const OP_FNEG: u32 = 127;

/// **The integer-dot GEMV — the chart fold in its native form** (`SealChartFold`, headline).
/// The float chart path (Q8/Q4 in [`gemv_module`]) dequantizes every code to fp32 and does a
/// float FMA per element — the SASS named that inner loop `SHR·AND·I2FP·FFMA`, the float tax.
/// The theorem says the fold *is* integer in the (code, scale) chart:
/// `Σ (d·q + m)·x = d·(Σ q·x) + m·(Σ x)`, with `Σ q·x` an int32-bounded integer sum. This
/// module computes that inner sum with [`OP_SUDOT`] (DP4A, hardware-accelerated on the 5080):
/// one instruction folds 4 codes × 4 int8 activations into one i32. One float multiply-add
/// per *block* (32 codes), not per element.
///
/// **The layout is k-packed** (not the row-packed [`gemv_module`] chart): weight word
/// `W[c·M + r]` holds the 4 uint8 codes at `k = 4c … 4c+3` for row `r` — so consecutive rows
/// read consecutive words (coalesced, `colmajor_unit_stride`) *and* each thread owns a whole
/// word (this is the "word-per-thread" lever — 8 chunks per 32-block, not 32 elements, killing
/// the per-element address IMAD). Activations `XQ[c]` = 4 int8 at the same k, broadcast. The
/// scale `d` is premultiplied by the activation scale on the host (`d' = d·sx`), so the chart
/// stays `d'·(Σ q·xq) + m·(Σ x)` with the activation quantization folded into `d'` — no extra
/// binding. Bindings: 0 = W (u32 codes, k-packed), 1 = XQ (u32 int8 activations), 2 = y,
/// 3 = DM (interleaved d', m per block·row), 4 = XS (`Σ_block x`, true fp32).
///
/// **The carrier is the dial** (`MetalNative` §7b): Q8 packs 4 uint8 codes per word (one DP4A),
/// Q4 packs 8 nibbles per word (half the transport — the energy floor is bytes moved, not
/// arithmetic; measured, the SASS's transport ops dominate once the float tax is gone). Q4 feeds
/// DP4A by splitting the word into even/odd nibbles (`w & 0x0F0F0F0F` and `(w>>4) & 0x0F0F0F0F`),
/// two `OpSUDot` per word against deinterleaved activation words — the split is 3 ops per 8
/// codes, amortized, versus the float path's ~4 ops *per* code. `k % 32 == 0` required.
/// Split-K as [`gemv_module`].
pub fn gemv_dp4a_module(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u32> {
    gemv_dp4a_module_dyn(m, k, local, segments, carrier, false)
}

/// [`gemv_dp4a_module`] with an optional DYNAMIC activation scale (binding 5 = `sx`, one float
/// PER 32-BLOCK): the decode loop int8-quantizes activations per token on the device with a
/// per-block scale (a single global scale is destroyed by activation outliers — measured
/// 7.9 rel dev on qwen0.5b logits), so `d` stays RAW in DM and the block epilogue multiplies
/// `d·(Σ q·xq)·sx[b]` at runtime. In this form DM is also **f16-packed** — one u32 word
/// `f16(d) | f16(lo)<<16` per (block, row), halving the block-param traffic (at q2 the f32
/// params equalled the codes themselves — 2 GB/token on an 8B). `dyn_sx = false` is the
/// bench's premultiplied f32 form, byte-identical.
pub fn gemv_dp4a_module_dyn(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: Carrier,
    dyn_sx: bool,
) -> Vec<u32> {
    gemv_dp4a_module_moe(m, k, local, segments, carrier, dyn_sx, None)
}

/// **The MoE DP4A gemv — the served decode kernel, with the expert chosen per slot by a buffer.**
///
/// This is the one that matters: the decode chain runs the DP4A charts, not [`gemv_module`]. A
/// command buffer is recorded once and replayed every token, so the routed expert cannot be a
/// descriptor offset — it is read inside the shader from `SEL[gid.y]`.
///
/// It reuses split-K's 2D grid rather than inventing a second convention: `gid.y` is the SLOT
/// (0..n_used) instead of a k-window, and the output already lands at `y[s·M + r]` exactly as
/// split-K partials do. The only new work per invocation is one indirect load and two `IADD`s.
///
/// Each expert's chart is a CONTIGUOUS run — `words_per_expert` u32 codes and `dm_per_expert` u32
/// scale words — which is the same layout `load_model_moe` keeps on the host, and the unit an
/// expert cache moves as a single transfer (`results/moe-route-locality.md`).
///
/// **`weighted` folds the router's mixture weight into the EPILOGUE** (vLLM's
/// `MUL_ROUTED_WEIGHT`, `fused_moe.py::fused_moe_kernel`): binding 7 = SWT (f32, `n_used`, exactly
/// what `moe_topk` writes), and the store becomes `OUT[s·M + r] = SWT[s]·acc`. One FMUL per output
/// element, after the f32 accumulation — where the down projection already stands. It replaces the
/// separate `moe_combine` dispatch that used to do the weighted sum, priced at ~1.3 µs marginal
/// (`results/dispatch-cost.md`) × 48 layers ≈ 62 µs/token (`results/moe-reference-set.md` §1).
/// **Slots stay SEPARATE in OUT** (stride `M` per slot, no cross-slot accumulation, no atomics):
/// the consumer seg-reduce (`rmsnorm_add_q_seg` with `segs = n_used`) sums them, so the fusion adds
/// a multiply and removes a dispatch without moving where the sum happens.
///
/// The weight applies ONCE per routed FFN, on the DOWN projection — the gate/up gemv is built with
/// `weighted = false`. That is why the flag is per-construction and not a runtime uniform.
///
/// **`x_slot` strides the ACTIVATION by slot as well** — `XQ[s·(k/4) + …]`, `XS`/`SX`
/// `[s·(k/32) + …]`, which is exactly the layout [`crate::gpu::nn::silu_mul_q_slot_module`] writes.
/// The two routed gemvs differ here and it is not cosmetic: the gate/up projection reads ONE
/// activation (the layer's normed hidden) for every slot, so it passes `false`; the down projection
/// reads the SwiGLU output of *its own* expert, so it must pass `true`. With `false` on the down
/// gemv every slot folds slot 0's activation against its own expert's chart — a wrong number, not a
/// wrong shape, and the composition gate is what names it. Same argument as the `dyn_sx` DM base
/// above (`moe.is_some()` there), one binding over.
///
/// Bindings: 0 = W, 1 = XQ, 2 = OUT, 3 = DM, 4 = XS, 5 = SX (when `dyn_sx`), **6 = SEL**,
/// **7 = SWT (when `weighted`)**.
/// `m` is the per-EXPERT row count. Dispatch `groups = (ceil(m/local), n_used)`.
pub fn gemv_dp4a_moe_bytes(
    m: u32,
    k: u32,
    local: u32,
    carrier: Carrier,
    words_per_expert: u32,
    dm_per_expert: u32,
    weighted: bool,
    x_slot: bool,
) -> Vec<u8> {
    gemv_dp4a_module_moe(
        m,
        k,
        local,
        1,
        carrier,
        true,
        Some((words_per_expert, dm_per_expert, weighted, x_slot)),
    )
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect()
}

fn gemv_dp4a_module_moe(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: Carrier,
    dyn_sx: bool,
    moe: Option<(u32, u32, bool, bool)>,
) -> Vec<u32> {
    gemv_dp4a_module_moe_sc(m, k, local, segments, carrier, dyn_sx, moe, false)
}

#[allow(clippy::too_many_arguments)]
fn gemv_dp4a_module_moe_sc(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: Carrier,
    dyn_sx: bool,
    moe: Option<(u32, u32, bool, bool)>,
    two_level: bool,
) -> Vec<u32> {
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    // **The two-level scale face has no expert stride.** An expert's chart is a contiguous run of
    // `dm_per_expert` scale words; the two-level layout is `[sub][sup]` per PROJECTION, so a routed
    // read would index `sup` as though it were the next expert's `sub`. That is a plausible-logits
    // failure, not a crash, so it is refused by name rather than left to the reader.
    assert!(
        !two_level || moe.is_none(),
        "the two-level scale face is not wired for the ROUTED gemv — an expert's chart is a \
contiguous run and `[sub][sup]` per projection has no per-expert stride"
    );
    // `gid.y` is either the k-window or the expert slot; the output index `s·M + r` means one
    // thing at a time.
    assert!(
        moe.is_none() || segments == 1,
        "split-K and MoE both claim gid.y"
    );
    // The routed weight is indexed by the SLOT, so it only exists on the MoE grid — the tuple
    // carries it rather than a free parameter so a dense module cannot ask for it. The epilogue
    // that applies it is shared by both `dyn_sx` branches, so no `dyn_sx` boundary is needed here.
    let weighted = moe.is_some_and(|(_, _, wt, _)| wt);
    // ...and the per-slot ACTIVATION base rides the same tuple, for the same reason.
    let x_slot = moe.is_some_and(|(_, _, _, xs)| xs);
    let grid_y = segments > 1 || moe.is_some();
    assert!(carrier.is_chart(), "DP4A is a chart carrier (Q8/Q4/Q2)");
    let codes_per_word = carrier.pack(); //  Q8 → 4, Q4 → 8, Q2 → 16, IQ2 → 16, IQ1_S → 32
    let q5k = carrier == Carrier::Q5K; // Q5_K as stored: six words + the (d, dmin) dm per block
    let iq = carrier.is_iq_lattice();
    let iq1 = matches!(carrier, Carrier::IQ1_S | Carrier::IQ1_M); // the 8·(g + δ) lattice
    let iq_ksigns = matches!(
        carrier,
        Carrier::IQ2_XXS | Carrier::IQ2_XS | Carrier::IQ3_XXS
    );
    let iq_two = matches!(carrier, Carrier::IQ2_XS | Carrier::IQ2_S | Carrier::IQ1_M); // two scale codes per block
    let iq3 = matches!(carrier, Carrier::IQ3_XXS | Carrier::IQ3_S); // 4-lane entries: two per group, THREE stored words
    let dots_per_word = if iq { 1 } else { codes_per_word / 4 }; // (the IQ lattice decode per block, not per phase)
    let cpb = if iq { 1 } else { 32 / codes_per_word }; //                             weight words per 32-block: Q8 → 8, Q4 → 4, Q2 → 2
    let wbits = 32 / codes_per_word; //       bits per code: Q8 → 8, Q4 → 4, Q2 → 2
    let byte_mask = 0x0101_0101u32 * ((1u32 << wbits) - 1); // per-byte code mask: FF / 0F / 03
    let split = dots_per_word > 1; //         Q4/Q2 mask-split the word; Q8 uses it whole
    let blocks = k / 32; // outer range (one 32-code block per iteration)

    const VOID: u32 = 1;
    const FNTY: u32 = 2;
    const UINT: u32 = 3;
    const SINT: u32 = 4; //     signed i32: the DP4A result + code-fold accumulator
    const FLOAT: u32 = 5;
    const BOOL: u32 = 6;
    const UVEC3: u32 = 7;
    const PTR_IN_UVEC3: u32 = 8;
    const GID: u32 = 9;
    const RTA_U: u32 = 10;
    const BUF_U: u32 = 11;
    const PTR_SB_BUF_U: u32 = 12;
    const RTA_F: u32 = 13;
    const BUF_F: u32 = 14;
    const PTR_SB_BUF_F: u32 = 15;
    const W: u32 = 16;
    const XQ: u32 = 17;
    const OUT: u32 = 18;
    const DM: u32 = 19;
    const XS: u32 = 20;
    const PTR_SB_U: u32 = 21;
    const PTR_SB_F: u32 = 22;
    const PTR_FN_U: u32 = 23;
    const PTR_FN_S: u32 = 24;
    const PTR_FN_F: u32 = 25;
    const C_U0: u32 = 26;
    const C_U1: u32 = 27;
    const C_M: u32 = 28;
    const C_BLOCKS: u32 = 29;
    const C_CPB: u32 = 30; //   chunks per 32-block (Q8 → 8, Q4 → 4)
    const C_F0: u32 = 31;
    const C_S0: u32 = 32; //    sint 0 (the integer accumulator's zero)
    const C_SEG: u32 = 33; //   split-K window length in blocks
    const C_DOTS: u32 = 34; //  dots per word (Q4 → 2; activation stride within a chunk)
    const C_NIBMASK: u32 = 35; // per-byte code mask (0F0F… Q4 / 0303… Q2); phase shifts at 181..183
    const MAIN: u32 = 40;
    const B_ENTRY: u32 = 41;
    const CVAR: u32 = 42; //    outer counter (block b)
    const JVAR: u32 = 43; //    inner counter (chunk cj in 0..8)
    const ACCQVAR: u32 = 44; // sint code-fold accumulator (per block)
    const ACCVAR: u32 = 45; //  float output accumulator
    const GIDV: u32 = 46;
    const R: u32 = 47;
    const S: u32 = 48;
    const W0: u32 = 49;
    const WEND_RAW: u32 = 50;
    const OVER: u32 = 51;
    const WEND: u32 = 52;
    const OI1: u32 = 53;
    const OI2: u32 = 54;
    const IN_RANGE: u32 = 55;
    const B_THEN: u32 = 56;
    const B_ENDIF: u32 = 57;
    const B_OHDR: u32 = 58;
    const B_OCHK: u32 = 59;
    const B_OBODY: u32 = 60;
    const B_OCONT: u32 = 61;
    const B_OMERGE: u32 = 62;
    const OCHK_C: u32 = 63;
    const OCOND: u32 = 64;
    const BB: u32 = 65;
    // block prelude (fused d',m + XS)
    const DM1: u32 = 66;
    const DM2: u32 = 67;
    const DMIDX: u32 = 68;
    const DMIDX1: u32 = 69;
    const PD: u32 = 70;
    const DV: u32 = 71;
    const PM: u32 = 72;
    const MV: u32 = 73;
    const PXS: u32 = 74;
    const XSV: u32 = 75;
    const B_IHDR: u32 = 76;
    const B_ICHK: u32 = 77;
    const B_IBODY: u32 = 78;
    const B_ICONT: u32 = 79;
    const B_IMERGE: u32 = 80;
    const JJ: u32 = 81;
    const ICOND: u32 = 82;
    const CBASE: u32 = 83; //   b·cpb
    const CC: u32 = 84; //      chunk index c = b·cpb + cj
    const WIDX1: u32 = 85; //   c·M
    const WIDX: u32 = 86; //    c·M + r
    const PW: u32 = 87;
    const WWORD: u32 = 88; //   the packed codes (4 bytes Q8, 8 nibbles Q4)
    const CDOTS: u32 = 89; //   dpw·c — the phase activation base index (split carriers)
                           // The per-phase DP4A temporaries live at ids `200 + l·8 + {0..7}` (allocated in the inner
                           // loop); the shift constants `wbits·l` at `181..183`. Q8 uses one phase (the word whole).
    const J2: u32 = 115;
    const JN: u32 = 116;
    // block epilogue: acc += d'·float(Σqx) + m·XS
    const ACCQF_S: u32 = 96;
    const ACCQF: u32 = 97;
    const DQ: u32 = 98;
    const MXS: u32 = 99;
    const SUM2: u32 = 100;
    const AB0: u32 = 101;
    const AB1: u32 = 102;
    const CTR2: u32 = 103;
    const CTRN: u32 = 104;
    const ACCF: u32 = 105;
    const POUT: u32 = 106;
    const SXBUF: u32 = 36; //  dyn_sx: the activation-scale SSBO (binding 5)
    const PSX: u32 = 37;
    const SXV: u32 = 38;
    const DQS: u32 = 39; //    dyn_sx: (d·Σqx)·sx
    const GLSL: u32 = 117; //  dyn_sx: GLSL.std.450 (UnpackHalf2x16 for the f16 DM pair)
    const VEC2F: u32 = 118;
    const DMW: u32 = 119; //   the packed (d, lo) word
    const DMUNP: u32 = 120; // its vec2 unpack
                            // MoE-only ids: chosen at 240..247, clear of the phase temporaries at 200 + l·8 (<= 231)
                            // and the phase shift constants at 181..183.
    const SEL: u32 = 240; //     binding 6: the selected expert per slot
    const PSEL: u32 = 241;
    const EIDX: u32 = 242; //    SEL[gid.y]
    const WBASE: u32 = 243; //   expert · words_per_expert
    const DMBASE: u32 = 244; //  expert · dm_per_expert
    const C_WPE: u32 = 245;
    const C_DMPE: u32 = 246;
    const WIDX2: u32 = 247; //   chart index before the expert base
    const DMIDX2: u32 = 248;
    // Weighted-epilogue ids, 249..252 — deliberately above the MoE block and still under BOUND.
    const SWT: u32 = 249; //     binding 7: the per-slot mixture weight (MUL_ROUTED_WEIGHT)
    const PSWT: u32 = 250;
    const SWTV: u32 = 251; //    SWT[gid.y]
    const ACCW: u32 = 252; //    SWT[gid.y] · acc — what the weighted store writes
                           // Per-slot ACTIVATION base, 253..258 — still under BOUND, so `x_slot` costs no bound bump.
    const C_XPE: u32 = 253; //   activation words per slot = k/4 (int8, 4 per word)
    const C_XBPE: u32 = 254; //  activation 32-blocks per slot = k/32
    const XBASE: u32 = 255; //   gid.y · C_XPE
    const XBBASE: u32 = 256; //  gid.y · C_XBPE
    const BBX: u32 = 257; //     block index + XBBASE (XS/SX)
    const XQIB: u32 = 258; //    activation word index + XBASE (XQ)
    const BOUND: u32 = 260; // phase temporaries live at 200 + l·8 (l ≤ 3) → ≤ 231; shifts 181..183

    // ── TWO-LEVEL scale face, ids 260..286 ────────────────────────────────────────────────────
    // Seven constants and twenty temporaries, all ABOVE the dense module's bound of 260, so the
    // bound is bumped only when the face is asked for and every existing module stays
    // byte-identical (which `SEQHASH` in `gpu_decode_bench` is the gate for).
    const C_MROW: u32 = 260; //   ⌈m/2⌉ — the `sub` row-pair stride
    const C_SUPOFF: u32 = 261; // blocks·⌈m/2⌉ — where `sup` starts in the SAME buffer
    const C_U4: u32 = 262;
    const C_U8: u32 = 263;
    const C_FF: u32 = 264;
    const C_80: u32 = 265;
    const C_NEG80: u32 = 266; // 0xffffff80: +this == −0x80 in wrapping uint, so no OpISub needed
    const SUPI: u32 = 267; //     C_SUPOFF + R
    const PSUP: u32 = 268;
    const SUPW: u32 = 269;
    const SUPUNP: u32 = 270;
    const DSUP: u32 = 271;
    const LOSUP: u32 = 272;
    const SB1: u32 = 273; //      BB · C_MROW
    const RH: u32 = 274; //       R >> 1
    const SB2: u32 = 275;
    const PSUB: u32 = 276;
    const SUBW: u32 = 277;
    const PAR: u32 = 278; //      R & 1
    const SHF: u32 = 279; //      PAR << 4  (= PAR·16)
    const HALF: u32 = 280; //     the 16 bits this row owns
    const D8: u32 = 281;
    const HI8: u32 = 282;
    const L8: u32 = 283;
    const XR: u32 = 284;
    const SB8: u32 = 285;
    const SI8: u32 = 286;
    const D8F: u32 = 287;
    const L8F: u32 = 288;
    const TL_BOUND: u32 = 289;

    // ── Carrier::Q3's TWO-PLANE decode, ids 289..332 ───────────────────────────────────────────
    // Plane A rides Q2's phase loop untouched; plane B contributes one high bit per code. Its
    // block word is loop-invariant across `cj` and `l`, so it is fetched in the block prelude.
    const C_PBOFF: u32 = 289; // plane B's element offset inside `w`
    const C_U16: u32 = 290;
    const C_0F: u32 = 291;
    const C_SPREAD: u32 = 292; // 0x00204081 — scatters nibble bit i to byte i
    const C_ONE8: u32 = 293; // 0x01010101
                             // the per-phase bit offset 4·l, for l = 1..3 (l = 0 needs no add). The 180+l constants above
                             // hold `wbits·l`, which is a DIFFERENT ladder — reusing them here read 2/4/6, not 4/8/12.
    const C_Q3SH: u32 = 294; // 294,295,296 = 4, 8, 12
    const C_TWO: u32 = 297;
    const BIDX1: u32 = 298;
    const BIDX2: u32 = 299;
    const BIDX3: u32 = 300; // SSA: three ids, not one reassigned three times
    const PBP: u32 = 301;
    const BWORD: u32 = 302; // the block's 32 permuted high bits
                            // phase temporaries at 320 + l·8 (l <= 3) -> <= 351, mirroring the 200 + l·8 convention above
    const Q3_BOUND: u32 = 352;

    // Conditional bound, unlike the MoE ids (240..252) which already fit under 260: the two-level
    // temporaries do not, and bumping unconditionally would change one header word in every
    // module this emitter produces.
    let q3 = carrier == Carrier::Q3;
    assert!(
        !q3 || two_level,
        "Carrier::Q3 is only wired against the two-level scale face — its 3.5 bpw figure in \
results/scale-ladder.md is 3.0 of codes plus 0.5 of scale, and the single-level face would make \
it 4.0 and pointless"
    );
    // ── The IQ4 LATTICE arm, ids 392..439 ───────────────────────────────────────────────────────
    // `IQ4_XS`/`IQ4_NL`: the nibble is an index into the fixed 16-entry `IQ4_NL` int8 lattice
    // (`crate::format::quant::KVALUES_IQ4NL`, every entry int8), so the Q4 phase word is mapped
    // byte by byte through a function-local table of SPLATTED lattice bytes before the dot, and
    // the dot is `OpSDot` (signed × signed) against the int8 activation word. The stored `dm`
    // word's byte 16 is the signed sub-scale (`ls − 32`, `1` for `IQ4_NL`); it multiplies the
    // block's integer sum in the epilogue, in the integer ring (`|Σ lattice·xq·sub| < 2^24`), and
    // `d` and `sx` scale it in f32. There is no min term, so `XS` is bound and unread.
    let iq4 = carrier.is_lattice() && !carrier.is_iq_lattice();
    assert!(
        !iq4 || (dyn_sx && !two_level),
        "the IQ4 lattice carriers read the STORED dm word (f16 d | sub<<16 | sub<<24): the DP4A \
decode form with dyn_sx on ScaleFace::Dm32, not the premultiplied f32 DM and not the two-level \
face, which would read the sub-scale byte as an f16 `lo` and serve a plausible wrong dot"
    );
    assert!(
        !carrier.is_lattice() || (dyn_sx && !two_level),
        "the IQ lattice carriers read the STORED dm word (f16 d | scale and index bits): the \
DP4A decode form with dyn_sx on ScaleFace::Dm32, not the premultiplied f32 DM and not the \
two-level face, which would read the scale byte as an f16 `lo` and serve a plausible wrong dot"
    );
    assert!(
        !q5k || (dyn_sx && !two_level),
        "Carrier::Q5K reads the STORED dm word (f16 d | f16 dmin): the DP4A decode form with \
dyn_sx on ScaleFace::Dm32, not the premultiplied f32 DM and not the two-level face"
    );
    // ── The IQ LATTICE arm, ids 450..619 ────────────────────────────────────────────────────────
    // `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_S`/`IQ3_XXS`/`IQ3_S`/`IQ1_M`: a code is an index into a
    // 256–2048-entry table of four or eight int8 values (`crate::format::quant::iq_grids`, a FORMAT
    // constant). The table — and the 128
    // sign patterns — is bound once per device as a storage buffer of the crate's own constant
    // (`Carrier::lattice_words()`), copied into WORKGROUP shared memory at kernel entry by a
    // strided loop and one barrier (the PR 105 pattern), and every lookup hits shared memory. Per
    // 32-lane block the stored words `A` (and `B`) are the stored fields: four lattice indices, the
    // sign source, and `dm` the `f16 d` with the scale code(s). Each 8-lane group's two lattice
    // words get the sign applied byte-wise (`(g ^ m) + e`, `m = e·0xff`, `e` the 0/1 expansion of
    // the sign byte: exact two's-complement negation since no lattice byte is 0) — `IQ1_S` shifts
    // its `{-1, 0, 1}` grid by 3 and adds the splatted `±1` delta — then two `OpSDot` against the
    // int8 activations. The block epilogue folds `d·(2·sub + 1)/8·sx` over the integer sums in the
    // integer ring first. No `f32` weight is ever formed.
    const IQ_BOUND: u32 = 900;
    const IQ_T0: u32 = 620; //   the per-group SSA temporaries, allocated from here (≤ 4·62)
    const C_I2N: u32 = 450; //   2·entries: the lattice table's u32 length
    const C_WSTRIDE: u32 = 451; // m·words_per_block: the row stride of the code words
    const C_LOCAL: u32 = 452; //  the workgroup's local size (the staging stride)
    const C_SLOPE: u32 = 453; //  f32 2^-slope_shift: 0.125 (IQ2/IQ1), 0.25 (IQ3_XXS), 1 (IQ3_S)
    const C_SPRD: u32 = 454; //  0x00204081 — scatters the sign byte's bit i to byte i
    const C_ONE8B: u32 = 455; // 0x01010101
    const C_FFB: u32 = 456; //  0xff
    const C_FC: u32 = 457; //    0xf
    const C_7FC: u32 = 458; //  0x7f
    const C_3C: u32 = 459; //   3 (the IQ1_S grid shift)
    const C_4C: u32 = 460; //   4
    const C_8C: u32 = 461; //   8
    const C_16C: u32 = 462; //  16
    const C_24C: u32 = 463; //  24
    const C_28C: u32 = 464; //  28
    const C_511C: u32 = 465; // 511: the IQ2_XS index mask
    const C_300C: u32 = 466; // 0x300: the IQ2_S high-index mask
    const C_7C: u32 = 467; //   7: the IQ1_S high-index / scale mask
    const C_F8F8: u32 = 468; // 0xf8f8f8f8: the IQ1_S shifted-grid mask
    const C_FEFE: u32 = 469; // 0xfefefefe: +0x01010101 == the splatted −1
    const C_0101: u32 = 470; // 0x01010101: the splatted +1 / the spread's keep mask
    const C_32C: u32 = 471; //  32
    const C_IKS: u32 = 472; //  32: the sign-pattern table's u32 length (128 bytes)
    const IQLUT_TY: u32 = 473; //  [C_I2N x u32] in Workgroup
    const KS_TY: u32 = 474; //   [32 x u32] in Workgroup
    const PTR_WG_U: u32 = 475; // pointer to a Workgroup u32
    const LUT_VAR: u32 = 476; // the shared lattice
    const KS_VAR: u32 = 477; //  the shared sign patterns
    const LUTBUF: u32 = 478; //  the lattice constant, u32 words (the binding after the chart's)
    const KSBUF: u32 = 479; //   the sign patterns, 128 bytes (the next binding)
    const SGID: u32 = 480; //   the staging loop's gid.x
    const SLID: u32 = 481; //    gid.x % local
    const SI: u32 = 482; //     the staging index
    const SCOND: u32 = 483;
    const SPTR: u32 = 484;
    const SV: u32 = 485;
    const SI2: u32 = 486;
    const SIN: u32 = 487;
    const SL_HDR: u32 = 488;
    const SL_CHK: u32 = 489;
    const SL_BODY: u32 = 490;
    const SL_CONT: u32 = 491;
    const SL_MERGE: u32 = 492;
    const SK_HDR: u32 = 493;
    const SK_CHK: u32 = 494;
    const SK_BODY: u32 = 495;
    const SK_CONT: u32 = 496;
    const SK_MERGE: u32 = 497;
    const IQIDX1: u32 = 500; // BB·C_WSTRIDE (+ WBASE)
    const IQIDX2: u32 = 501; // + R
    const IQPA: u32 = 502; //  pointer to A
    const IQPB: u32 = 503; //  pointer to B
    const IQA: u32 = 504; //   the block's word A
    const IQB: u32 = 505; //   the block's word B
    const IQIDX2C: u32 = 597; // B's index + C_M: C's index (the IQ3 charts)
    const IQPC: u32 = 599; //  pointer to C
    const IQC: u32 = 612; //   the block's word C (the IQ3 sign / sign-scale word)
    const C_100C: u32 = 525; // 0x100: the IQ3_S ninth index bit's mask
    const C_19C: u32 = 526; //  19: the IQ1_M second scale code's bit offset
    const C_12C: u32 = 527; //  12: the IQ1_M group-3 index field's shift
    const IQLS: u32 = 506; //  IQ2_XXS: the 4-bit scale code (B >> 28)
    const IQSUB0: u32 = 507; // (dm >> 16) & 0xf
    const IQSUB1: u32 = 508; // (dm >> 20) & 0xf
    const IQCOND: u32 = 509; // dm >> 31 (IQ1_S delta sign)
    const IQXQ8: u32 = 511; //  8·BB (+ XBASE): the block's first activation word
    const IQACC1VAR: u32 = 512; // the second integer accumulator (IQ2_XS/IQ2_S: groups 2-3)
    const PTR_WG_LUT: u32 = 519; // pointer to the shared lattice array (the variable's type)
    const PTR_WG_KS: u32 = 584; //  pointer to the shared sign-pattern array
    const C_2C: u32 = 586; //   2 (the IQ2_S high-index shift for l = 3)
    const C_6C: u32 = 587; //   6
    const C_9C: u32 = 588; //   9 (the IQ2_XS sign index's shift in its uint16)
    const C_14C: u32 = 589; //  14 (7·2)
    const C_21C: u32 = 590; //  21 (7·3)
    const C_FFFF: u32 = 591; // 0xffff (the IQ2_XS uint16 lane mask)
    const C_20C: u32 = 593; //  20 (the second scale nibble's bit offset)
    const C_31C: u32 = 594; //  31 (the IQ1_S delta sign bit)
    const C_5C: u32 = 595; //   5 (XQ word 2l + 1 for l = 2)
    const SGIDX: u32 = 596; //  gid.x before the modulo (SSA: SLID is the remainder)
    const SCOND2: u32 = 600; // the sign-pattern staging loop's own ids (SSA: the lattice loop's are above)
    const SPTR2: u32 = 601;
    const SV2: u32 = 602;
    const SI2B: u32 = 603;
    const SIN2: u32 = 604;
    const SPTRW: u32 = 605; // the workgroup-side pointer of the lattice loop
    const SPTRW2: u32 = 606; // of the sign-pattern loop
    const SV3: u32 = 607; //  the continue-block's reload of the index (SSA)
    const SV3B: u32 = 608;
    const IQSUB0T: u32 = 609; // the shifted dm word before its mask (SSA)
    const IQSUB1T: u32 = 610;
    const IQIDX1T: u32 = 611; // A's index before the expert base is added
    const IQXQ8T: u32 = 613;
    const IQT0T: u32 = 614;
    const IQT1T: u32 = 615;
    const IQT0U: u32 = 616; // the second half's (2·sub + 1) chain (SSA)
    const IQT0V: u32 = 617;
    const IQT1V: u32 = 618;
    const IQT2: u32 = 619; // T + the second half (SSA)
    const C_WGSCOPE: u32 = 521; // the Workgroup scope (2) as an id operand of OpControlBarrier
    const C_WGSEM: u32 = 522; //  AcquireRelease | WorkgroupMemory (0x108) as an id operand
    const C_8080: u32 = 523; //  0x80808080: the SWAR decrement's high-bit mask
    const IQIDX2B: u32 = 592; // B's index (= A's + m)
    const IQACC1: u32 = 513; //  its value at the epilogue
    const IQT: u32 = 514; //   (2·sub + 1)·accq, summed over the halves
    const IQT0: u32 = 515;
    const IQT1: u32 = 516;
    const IQDS: u32 = 518; //  d·0.125·sx
    const C_I16: u32 = 360; //   16: the lattice table's length
    const LUT_TY: u32 = 361; //  [16 x u32], each entry the lattice byte splatted to the four lanes
    const PTR_FN_LUT_ARR: u32 = 362; // pointer to the table (the function variable's type)
    const PTR_FN_LUT: u32 = 363; // pointer to a u32 ELEMENT (what an AccessChain into it yields)
    const LUT_ARR: u32 = 364; // the function-local table
    const LUT_CC: u32 = 365; //  its OpConstantComposite
    const C_L0: u32 = 366; //   366..381: the splatted lattice constants
    const C_IF: u32 = 382; //   0xF: the nibble index mask
    const C_I8: u32 = 383; //   8: the lane-1 shift
    const C_I24: u32 = 384; //  24: the lane-3 shift
    const C_LM: u32 = 385; //  385..388: lane masks 0xFF << 8i
    const Q_80: u32 = 389;
    const Q_NEG80: u32 = 390;
    const Q_FF: u32 = 391;
    const C_S16: u32 = 392; //  16: the sub-scale byte's bit offset (and the lane-2 shift)
                            // per phase l (<= 1): base IQ4_T0 + 24·l: {0,2,4,6} pointers, {1,3,5,7} masked indices,
                            // {8,10,12,14} loads, {9,11,13,15} masked bytes, {16,18,20} the shifted lanes 1..3,
                            // {17,19} the OR chain, {22} the word
    const IQ4_T0: u32 = 393;
    const Q_SB: u32 = 441; //     dmw >> 16
    const Q_SB8: u32 = 442; //    SB & 0xFF
    const Q_XR: u32 = 443; //     SB8 ^ 0x80
    const Q_SUBW: u32 = 444; //   XR + 0xFFFFFF80 (wrapping): the sign-extended i8 as u32
    const Q_SUBS: u32 = 445; //   OpBitcast to SINT
    const Q_ACCQS: u32 = 446; //  accq · sub, in the integer ring
    const IQ4_BOUND: u32 = 448;
    // ── Carrier::Q5K's as-stored decode, ids 700..759 ───────────────────────────────────────────
    // Emitted only for `Carrier::Q5K`, so every other module keeps its bytes. The block prelude
    // reads the fifth-bit word and the `(sc, m)` scale word beside `dm`; the phase loop ORs the
    // four fifth bits in; the epilogue scales the integer sum by `sc` in the integer ring.
    const C_Q5K_4: u32 = 700;
    const C_Q5K_5: u32 = 701;
    const C_Q5K_6: u32 = 702;
    const C_Q5K_3F: u32 = 703; //      0x3F: the six-bit code mask
    const C_Q5K_8: u32 = 704;
    const C_Q5K_F: u32 = 705; //       0xF: a phase's four fifth bits
    const C_Q5K_SPREAD: u32 = 706; //  0x02040810: nibble bit i → byte-lane i, bit 4
    const C_Q5K_HIMASK: u32 = 707; // 0x10101010
    const C_Q5K_55: u32 = 708; //      0x55: the even bits of a byte
    const C_Q5K_33: u32 = 709; //      0x33: the pair-compression mask
    const Q5K_WB: u32 = 710; //       6·BB
    const Q5K_I4: u32 = 711;
    const Q5K_I5: u32 = 712;
    const Q5K_WI4: u32 = 713;
    const Q5K_WI5: u32 = 714;
    const Q5K_WI4R: u32 = 715;
    const Q5K_WI5R: u32 = 716;
    const Q5K_WI4B: u32 = 717;
    const Q5K_WI5B: u32 = 718;
    const Q5K_PH: u32 = 719;
    const Q5K_PS: u32 = 720;
    const Q5K_HW: u32 = 721; //       the block's fifth-bit word, W[(6b + 4)·M + R]
    const Q5K_SW: u32 = 722; //       the block's (sc, m) word, W[(6b + 5)·M + R]
    const Q5K_SC: u32 = 723; //       sw & 0x3F
    const Q5K_SCS: u32 = 724; //      the same bits as SINT (0..63: the bitcast is the value)
    const Q5K_MT: u32 = 725;
    const Q5K_M: u32 = 726; //        (sw >> 8) & 0x3F
    const Q5K_MF: u32 = 727; //       m as f32
    const Q5K_CA: u32 = 728; //       4·BB: the activation chunk base (the nibble words are 4 a block)
    const Q5K_CJ: u32 = 729;
    const Q5K_ACCS: u32 = 730; //     accq·sc, the integer ring
    const Q5K_MP: u32 = 731; //       dmin·m (exact f32)
    const Q5K_MN: u32 = 732; //       −(dmin·m)
    const Q5K_T0: u32 = 740; //       per-phase temporaries at 740 + l·4 (l ≤ 1) → ≤ 747
    const Q5K_CMP: u32 = 770; //      the bit compression at 770 + l·8 → ≤ 785
    const Q5K_BOUND: u32 = 800;
    let bound = if q5k {
        Q5K_BOUND
    } else if q3 {
        Q3_BOUND
    } else if iq4 {
        IQ4_BOUND
    } else if iq {
        IQ_BOUND
    } else if two_level {
        TL_BOUND
    } else {
        BOUND
    };
    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, bound, 0];
    // capabilities → extensions → imports → memory model (the spec's logical-layout order)
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_PRODUCT]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_INPUT_4X8_PACKED]);
    let ext = lit_string("SPV_KHR_integer_dot_product");
    w.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
    w.extend(&ext);
    // the two-level face unpacks its per-row super-pair with UnpackHalf2x16 too, so it needs the
    // import even on a `dyn_sx = false` module
    if dyn_sx || two_level {
        let g = lit_string("GLSL.std.450");
        w.push(((2 + g.len() as u32) << 16) | OP_EXT_INST_IMPORT);
        w.push(GLSL);
        w.extend(&g);
    }
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let main = lit_string("main");
    w.push(((3 + main.len() as u32 + 1) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, MAIN]);
    w.extend(&main);
    w.push(GID);
    w.extend([
        (6 << 16) | OP_EXECUTION_MODE,
        MAIN,
        MODE_LOCAL_SIZE,
        local,
        1,
        1,
    ]);
    // decorations
    w.extend([
        (4 << 16) | OP_DECORATE,
        GID,
        DEC_BUILT_IN,
        BUILTIN_GLOBAL_INVOCATION_ID,
    ]);
    w.extend([(4 << 16) | OP_DECORATE, RTA_U, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_U, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_U, 0, DEC_OFFSET, 0]);
    w.extend([(4 << 16) | OP_DECORATE, RTA_F, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_F, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_F, 0, DEC_OFFSET, 0]);
    let mut binds: Vec<(u32, u32)> = vec![(W, 0u32), (XQ, 1), (OUT, 2), (DM, 3), (XS, 4)];
    if dyn_sx {
        binds.push((SXBUF, 5));
    }
    if moe.is_some() {
        binds.push((SEL, 6));
    }
    if weighted {
        binds.push((SWT, 7));
    }
    if iq {
        // the two FORMAT-constant buffers follow every chart binding in bind order (6, 7 dense;
        // 7, 8 with the MoE slot; 8, 9 with the mixture weight): the bind is positional
        let next = binds.len() as u32;
        binds.push((LUTBUF, next));
        binds.push((KSBUF, next + 1));
    }
    for (var, binding) in binds {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    // types
    w.extend([(2 << 16) | OP_TYPE_VOID, VOID]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, FNTY, VOID]);
    w.extend([(4 << 16) | OP_TYPE_INT, UINT, 32, 0]);
    w.extend([(4 << 16) | OP_TYPE_INT, SINT, 32, 1]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, FLOAT, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, BOOL]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, UVEC3, UINT, 3]);
    if dyn_sx {
        w.extend([(4 << 16) | OP_TYPE_VECTOR, VEC2F, FLOAT, 2]);
    }
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_IN_UVEC3, SC_INPUT, UVEC3]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_IN_UVEC3, GID, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_U, UINT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_U, RTA_U]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_BUF_U,
        SC_STORAGE_BUFFER,
        BUF_U,
    ]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_F, FLOAT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_F, RTA_F]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_BUF_F,
        SC_STORAGE_BUFFER,
        BUF_F,
    ]);
    // variables: W, XQ (+ f16-packed DM when dyn) are uint buffers; the rest float
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_U, W, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_U, XQ, SC_STORAGE_BUFFER]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        PTR_SB_BUF_F,
        OUT,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        if dyn_sx { PTR_SB_BUF_U } else { PTR_SB_BUF_F },
        DM,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, XS, SC_STORAGE_BUFFER]);
    if dyn_sx {
        w.extend([
            (4 << 16) | OP_VARIABLE,
            PTR_SB_BUF_F,
            SXBUF,
            SC_STORAGE_BUFFER,
        ]);
    }
    if moe.is_some() {
        w.extend([
            (4 << 16) | OP_VARIABLE,
            PTR_SB_BUF_U,
            SEL,
            SC_STORAGE_BUFFER,
        ]);
    }
    if weighted {
        w.extend([
            (4 << 16) | OP_VARIABLE,
            PTR_SB_BUF_F,
            SWT,
            SC_STORAGE_BUFFER,
        ]);
    }
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_U,
        SC_STORAGE_BUFFER,
        UINT,
    ]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_F,
        SC_STORAGE_BUFFER,
        FLOAT,
    ]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_U, SC_FUNCTION, UINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_S, SC_FUNCTION, SINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_F, SC_FUNCTION, FLOAT]);
    if iq4 {
        // The array length is a constant operand of `OpTypeArray`, defined here in the type section.
        w.extend([(4 << 16) | OP_CONSTANT, UINT, C_I16, 16]);
        w.extend([(4 << 16) | OP_TYPE_ARRAY, LUT_TY, UINT, C_I16]);
        w.extend([
            (4 << 16) | OP_TYPE_POINTER,
            PTR_FN_LUT_ARR,
            SC_FUNCTION,
            LUT_TY,
        ]);
        w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_LUT, SC_FUNCTION, UINT]);
    }
    if iq {
        // The lattice and the sign patterns in WORKGROUP shared memory: two arrays whose lengths
        // are constants of the module, copied from the two bound FORMAT-constant buffers at entry.
        w.extend([
            (4 << 16) | OP_CONSTANT,
            UINT,
            C_I2N,
            carrier.lattice_entries() * carrier.lattice_words_per_entry(),
        ]);
        w.extend([(4 << 16) | OP_TYPE_ARRAY, IQLUT_TY, UINT, C_I2N]);
        w.extend([(4 << 16) | OP_CONSTANT, UINT, C_IKS, 32]);
        w.extend([(4 << 16) | OP_TYPE_ARRAY, KS_TY, UINT, C_IKS]);
        w.extend([
            (4 << 16) | OP_TYPE_POINTER,
            PTR_WG_LUT,
            SC_WORKGROUP,
            IQLUT_TY,
        ]);
        w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_WG_KS, SC_WORKGROUP, KS_TY]);
        w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_WG_U, SC_WORKGROUP, UINT]);
        w.extend([(4 << 16) | OP_VARIABLE, PTR_WG_LUT, LUT_VAR, SC_WORKGROUP]);
        w.extend([(4 << 16) | OP_VARIABLE, PTR_WG_KS, KS_VAR, SC_WORKGROUP]);
        w.extend([
            (4 << 16) | OP_VARIABLE,
            PTR_SB_BUF_U,
            LUTBUF,
            SC_STORAGE_BUFFER,
        ]);
        w.extend([
            (4 << 16) | OP_VARIABLE,
            PTR_SB_BUF_U,
            KSBUF,
            SC_STORAGE_BUFFER,
        ]);
    }
    // constants
    let mut consts: Vec<(u32, u32)> = vec![
        (C_U0, 0),
        (C_U1, 1),
        (C_M, m),
        (C_BLOCKS, blocks),
        (C_CPB, cpb),
    ];
    if split {
        consts.push((C_DOTS, dots_per_word)); //      activation stride = dots per word
        consts.push((C_NIBMASK, byte_mask)); //       per-byte code mask (0F0F… / 0303…)
        for l in 1..dots_per_word {
            consts.push((180 + l, wbits * l)); //     shift amount wbits·l for phase l (ids 181..183)
        }
    }
    if segments > 1 {
        consts.push((C_SEG, blocks.div_ceil(segments)));
    }
    if let Some((wpe, dmpe, _, _)) = moe {
        consts.extend([(C_WPE, wpe), (C_DMPE, dmpe)]);
    }
    if x_slot {
        consts.extend([(C_XPE, k / 4), (C_XBPE, k / 32)]);
    }
    if q3 {
        consts.extend([
            (C_PBOFF, carrier.plane_b_off(m, k)),
            (C_U16, 16),
            (C_0F, 0xF),
            (C_SPREAD, 0x0020_4081),
            (C_ONE8, 0x0101_0101),
            (C_TWO, 2),
            (C_Q3SH, 4),
            (C_Q3SH + 1, 8),
            (C_Q3SH + 2, 12),
        ]);
    }
    if two_level {
        let mrow = m.div_ceil(2);
        consts.extend([
            (C_MROW, mrow),
            (C_SUPOFF, blocks * mrow),
            (C_U4, 4),
            (C_U8, 8),
            (C_FF, 0xff),
            (C_80, 0x80),
            (C_NEG80, 0xffff_ff80),
        ]);
    }
    if iq4 {
        // The lattice bytes, each splatted to the four byte lanes (`0x01010101 · kv`), so a lane
        // of the mapped word is `LUT[code] & (0xFF << 8·lane)`. One table, one definition, both
        // lattice carriers: `IQ4_NL` differs only in its stored sub-scale byte (1).
        for i in 0..16 {
            let byte = crate::format::quant::KVALUES_IQ4NL[i as usize] as i8 as u8 as u32;
            consts.push((C_L0 + i, byte * 0x0101_0101));
        }
        consts.extend([
            (C_IF, 0xf),
            (C_I8, 8),
            (C_I24, 24),
            (C_LM, 0x0000_00ff),
            (C_LM + 1, 0x0000_ff00),
            (C_LM + 2, 0x00ff_0000),
            (C_LM + 3, 0xff00_0000),
            (Q_80, 0x80),
            (Q_NEG80, 0xffff_ff80),
            (Q_FF, 0xff),
            (C_S16, 16),
        ]);
    }
    if iq {
        consts.extend([
            (C_WSTRIDE, m * carrier.words_per_block()),
            (C_LOCAL, local),
            (C_SPRD, 0x0020_4081),
            (C_ONE8B, 0x0101_0101),
            (C_FFB, 0xff),
            (C_FC, 0xf),
            (C_7FC, 0x7f),
            (C_3C, 3),
            (C_4C, 4),
            (C_8C, 8),
            (C_16C, 16),
            (C_24C, 24),
            (C_28C, 28),
            (C_511C, 511),
            (C_300C, 0x300),
            (C_7C, 7),
            (C_F8F8, 0xf8f8_f8f8),
            (C_FEFE, 0xfefe_fefe),
            (C_0101, 0x0101_0101),
            (C_32C, 32),
            (C_2C, 2),
            (C_6C, 6),
            (C_9C, 9),
            (C_14C, 14),
            (C_21C, 21),
            (C_FFFF, 0xffff),
            (C_20C, 20),
            (C_31C, 31),
            (C_5C, 5),
            (C_WGSCOPE, SCOPE_WORKGROUP),
            (C_WGSEM, SEM_WG_ACQREL),
            (C_S16, 16),
            (C_8080, 0x8080_8080),
        ]);
    }
    if q5k {
        consts.extend([
            (C_Q5K_4, 4),
            (C_Q5K_5, 5),
            (C_Q5K_6, 6),
            (C_Q5K_3F, 0x3f),
            (C_Q5K_8, 8),
            (C_Q5K_F, 0xf),
            (C_Q5K_SPREAD, 0x0204_0810),
            (C_Q5K_HIMASK, 0x1010_1010),
            (C_Q5K_55, 0x55),
            (C_Q5K_33, 0x33),
            (C_TWO, 2),
        ]);
    }
    // the IQ3_S ninth index bit and the IQ1_M second scale code's offset: emitted only for the
    // carriers that read them, so the IQ2/IQ1 modules keep their bytes
    if iq3 {
        consts.push((C_100C, 0x100));
    }
    if carrier == Carrier::IQ1_M {
        consts.push((C_19C, 19));
        consts.push((C_12C, 12));
    }
    for (id, v) in consts {
        w.extend([(4 << 16) | OP_CONSTANT, UINT, id, v]);
    }
    if iq4 {
        let mut cc = vec![(19 << 16) | OP_CONSTANT_COMPOSITE, LUT_TY, LUT_CC];
        for i in 0..16 {
            cc.push(C_L0 + i);
        }
        w.extend(cc);
    }
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_F0, 0f32.to_bits()]);
    w.extend([(4 << 16) | OP_CONSTANT, SINT, C_S0, 0]);
    if iq {
        let slope = carrier.slope_factor();
        w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_SLOPE, slope.to_bits()]);
    }
    // main
    w.extend([(5 << 16) | OP_FUNCTION, VOID, MAIN, 0, FNTY]);
    w.extend([(2 << 16) | OP_LABEL, B_ENTRY]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, CVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, JVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_S, ACCQVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCVAR, SC_FUNCTION]);
    if iq4 {
        w.extend([
            (4 << 16) | OP_VARIABLE,
            PTR_FN_LUT_ARR,
            LUT_ARR,
            SC_FUNCTION,
        ]);
        // After every OpVariable: SPIR-V requires all function variables to lead the first block.
        w.extend([(3 << 16) | OP_STORE, LUT_ARR, LUT_CC]);
    }
    if iq {
        // the staging index and the second integer accumulator (IQ2_XS / IQ2_S: groups 2-3)
        w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, SI, SC_FUNCTION]);
        w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_S, IQACC1VAR, SC_FUNCTION]);
        // ── the lattice staging: `gid.x % local`, then two strided copies from the bound FORMAT
        // constants into workgroup shared memory and ONE barrier, before any divergent branch so
        // every invocation of the workgroup reaches it.
        w.extend([(4 << 16) | OP_LOAD, UVEC3, SGID, GID]);
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, SGIDX, SGID, 0]);
        w.extend([(5 << 16) | OP_UMOD, UINT, SLID, SGIDX, C_LOCAL]);
        w.extend([(3 << 16) | OP_STORE, SI, SLID]);
        w.extend([(2 << 16) | OP_BRANCH, SL_HDR]);
        w.extend([(2 << 16) | OP_LABEL, SL_HDR]);
        w.extend([(4 << 16) | OP_LOOP_MERGE, SL_MERGE, SL_CONT, 0]);
        w.extend([(2 << 16) | OP_BRANCH, SL_CHK]);
        w.extend([(2 << 16) | OP_LABEL, SL_CHK]);
        w.extend([(4 << 16) | OP_LOAD, UINT, SV, SI]);
        w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, SCOND, SV, C_I2N]);
        w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, SCOND, SL_BODY, SL_MERGE]);
        w.extend([(2 << 16) | OP_LABEL, SL_BODY]);
        w.extend([
            (6 << 16) | OP_ACCESS_CHAIN,
            PTR_SB_U,
            SPTR,
            LUTBUF,
            C_U0,
            SV,
        ]);
        w.extend([(4 << 16) | OP_LOAD, UINT, SI2, SPTR]);
        w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, SPTRW, LUT_VAR, SV]);
        w.extend([(3 << 16) | OP_STORE, SPTRW, SI2]);
        w.extend([(2 << 16) | OP_BRANCH, SL_CONT]);
        w.extend([(2 << 16) | OP_LABEL, SL_CONT]);
        w.extend([(4 << 16) | OP_LOAD, UINT, SV3, SI]);
        w.extend([(5 << 16) | OP_IADD, UINT, SIN, SV3, C_LOCAL]);
        w.extend([(3 << 16) | OP_STORE, SI, SIN]);
        w.extend([(2 << 16) | OP_BRANCH, SL_HDR]);
        w.extend([(2 << 16) | OP_LABEL, SL_MERGE]);
        w.extend([(3 << 16) | OP_STORE, SI, SLID]);
        w.extend([(2 << 16) | OP_BRANCH, SK_HDR]);
        w.extend([(2 << 16) | OP_LABEL, SK_HDR]);
        w.extend([(4 << 16) | OP_LOOP_MERGE, SK_MERGE, SK_CONT, 0]);
        w.extend([(2 << 16) | OP_BRANCH, SK_CHK]);
        w.extend([(2 << 16) | OP_LABEL, SK_CHK]);
        w.extend([(4 << 16) | OP_LOAD, UINT, SV2, SI]);
        w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, SCOND2, SV2, C_IKS]);
        w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, SCOND2, SK_BODY, SK_MERGE]);
        w.extend([(2 << 16) | OP_LABEL, SK_BODY]);
        w.extend([
            (6 << 16) | OP_ACCESS_CHAIN,
            PTR_SB_U,
            SPTR2,
            KSBUF,
            C_U0,
            SV2,
        ]);
        w.extend([(4 << 16) | OP_LOAD, UINT, SI2B, SPTR2]);
        w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, SPTRW2, KS_VAR, SV2]);
        w.extend([(3 << 16) | OP_STORE, SPTRW2, SI2B]);
        w.extend([(2 << 16) | OP_BRANCH, SK_CONT]);
        w.extend([(2 << 16) | OP_LABEL, SK_CONT]);
        w.extend([(4 << 16) | OP_LOAD, UINT, SV3B, SI]);
        w.extend([(5 << 16) | OP_IADD, UINT, SIN2, SV3B, C_LOCAL]);
        w.extend([(3 << 16) | OP_STORE, SI, SIN2]);
        w.extend([(2 << 16) | OP_BRANCH, SK_HDR]);
        w.extend([(2 << 16) | OP_LABEL, SK_MERGE]);
        w.extend([
            (4 << 16) | OP_CONTROL_BARRIER,
            C_WGSCOPE,
            C_WGSCOPE,
            C_WGSEM,
        ]);
    }
    w.extend([(4 << 16) | OP_LOAD, UVEC3, GIDV, GID]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, R, GIDV, 0]);
    if grid_y {
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, S, GIDV, 1]);
        if segments > 1 {
            w.extend([(5 << 16) | OP_IMUL, UINT, W0, S, C_SEG]);
            w.extend([(5 << 16) | OP_IADD, UINT, WEND_RAW, W0, C_SEG]);
            w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, OVER, C_BLOCKS, WEND_RAW]);
            w.extend([(6 << 16) | OP_SELECT, UINT, WEND, OVER, C_BLOCKS, WEND_RAW]);
        }
        if moe.is_some() {
            // expert = SEL[slot]; chart and scales start at a whole-expert stride
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PSEL, SEL, C_U0, S]);
            w.extend([(4 << 16) | OP_LOAD, UINT, EIDX, PSEL]);
            w.extend([(5 << 16) | OP_IMUL, UINT, WBASE, EIDX, C_WPE]);
            w.extend([(5 << 16) | OP_IMUL, UINT, DMBASE, EIDX, C_DMPE]);
        }
        if x_slot {
            // the activation base is the SLOT's, not the expert's: `silu_mul_q_slot` wrote this
            // slot's SwiGLU output at `slot·(k/4)` words and its scales at `slot·(k/32)`.
            w.extend([(5 << 16) | OP_IMUL, UINT, XBASE, S, C_XPE]);
            w.extend([(5 << 16) | OP_IMUL, UINT, XBBASE, S, C_XBPE]);
        }
        w.extend([(5 << 16) | OP_IMUL, UINT, OI1, S, C_M]);
        w.extend([(5 << 16) | OP_IADD, UINT, OI2, OI1, R]);
    }
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, IN_RANGE, R, C_M]);
    w.extend([(3 << 16) | OP_SELECTION_MERGE, B_ENDIF, 0]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, IN_RANGE, B_THEN, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_THEN]);
    w.extend([
        (3 << 16) | OP_STORE,
        CVAR,
        if segments > 1 { W0 } else { C_U0 },
    ]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, C_F0]);
    if two_level {
        // ── ROW-INVARIANT half of the two-level decode, hoisted out of the block loop ──
        // `sup[R]`, its unpack, and the row-parity shift depend only on R. Emitting them here
        // (B_THEN dominates the loop, so the definitions dominate their uses) takes a dependent
        // GLOBAL LOAD plus eight instructions out of a loop that runs `blocks` times per row —
        // 160 times at the 27B's k = 5120.
        //
        // The first version left them inside, on the argument that decode is bandwidth-bound and
        // the load hits one cache line. Then the 27B went 13.00 -> 11.60 GB (-10.8% of the bytes)
        // and 46.3 -> 46.0 tok/s (FLAT), which is a measurement that argument cannot survive.
        w.extend([(5 << 16) | OP_IADD, UINT, SUPI, C_SUPOFF, R]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PSUP, DM, C_U0, SUPI]);
        w.extend([(4 << 16) | OP_LOAD, UINT, SUPW, PSUP]);
        w.extend([(6 << 16) | OP_EXT_INST, VEC2F, SUPUNP, GLSL, 62, SUPW]);
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, DSUP, SUPUNP, 0]);
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, LOSUP, SUPUNP, 1]);
        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, RH, R, C_U1]);
        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, PAR, R, C_U1]);
        w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, SHF, PAR, C_U4]);
    }
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    // outer loop over 32-blocks
    w.extend([(2 << 16) | OP_LABEL, B_OHDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, B_OMERGE, B_OCONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCHK]);
    w.extend([(2 << 16) | OP_LABEL, B_OCHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, OCHK_C, CVAR]);
    w.extend([
        (5 << 16) | OP_ULESS_THAN,
        BOOL,
        OCOND,
        OCHK_C,
        if segments > 1 { WEND } else { C_BLOCKS },
    ]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, OCOND, B_OBODY, B_OMERGE]);
    w.extend([(2 << 16) | OP_LABEL, B_OBODY]);
    w.extend([(4 << 16) | OP_LOAD, UINT, BB, CVAR]);
    // block prelude: fused (d', m) — dyn: ONE f16-packed word; bench: two f32 slots — and Σx
    w.extend([(5 << 16) | OP_IMUL, UINT, DM1, BB, C_M]);
    w.extend([(5 << 16) | OP_IADD, UINT, DM2, DM1, R]);
    if two_level {
        // **THE TWO-LEVEL FACE** — `d = d8·dsup` with d8 UNSIGNED 0..255, `lo = i8(l8)·losup` with
        // l8 SIGNED, reproducing `fold_scales_two_level` exactly. Half the scale metadata of the
        // `dyn_sx` branch below for values `results/scale-ladder.md` measures as identical to six
        // decimals, which at the 27B is 13.00 -> 11.3 GB (`results/where-the-27b-bits-go.md`).
        //
        // `sup` shares DM's binding at a compile-time offset, so nothing after binding 3 moves.
        // The super-pair is re-read per block rather than hoisted out of the loop: decode is
        // bandwidth- and dispatch-bound (`results/decode-surface-audit.md`), the load hits one
        // cache line every iteration, and hoisting would mean restructuring the loop header for a
        // saving no measurement on this path can see.
        // Only the BB-dependent half is here; `sup`, its unpack and the row-parity shift were
        // hoisted above the loop. sub[BB·mrow + R/2], then the 16-bit half this row owns.
        w.extend([(5 << 16) | OP_IMUL, UINT, SB1, BB, C_MROW]);
        w.extend([(5 << 16) | OP_IADD, UINT, SB2, SB1, RH]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PSUB, DM, C_U0, SB2]);
        w.extend([(4 << 16) | OP_LOAD, UINT, SUBW, PSUB]);
        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, HALF, SUBW, SHF]);
        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, D8, HALF, C_FF]);
        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, HI8, HALF, C_U8]);
        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, L8, HI8, C_FF]);
        // sign-extend the byte with `(x ^ 0x80) + (−0x80)`: wraps in uint to exactly i8's value
        // over 0..255. This emitter has no OpShiftRightArithmetic and no OpISub in scope.
        w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, XR, L8, C_80]);
        w.extend([(5 << 16) | OP_IADD, UINT, SB8, XR, C_NEG80]);
        w.extend([(4 << 16) | OP_BITCAST, SINT, SI8, SB8]);
        w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, D8F, D8]);
        w.extend([(4 << 16) | OP_CONVERT_S_TO_F, FLOAT, L8F, SI8]);
        w.extend([(5 << 16) | OP_FMUL, FLOAT, DV, D8F, DSUP]);
        w.extend([(5 << 16) | OP_FMUL, FLOAT, MV, L8F, LOSUP]);
    } else if iq4 {
        // The STORED scale word, one u32 per (block, row): `f16(d)` in the low half, the signed
        // sub-scale byte at 16 (and 24). `d` is the half's exact f32 (UnpackHalf2x16, .y unused:
        // the sub-scale byte is not an f16); the byte is sign-extended by `(x ^ 0x80) + −0x80`,
        // which wraps in uint to exactly i8's value. The host prepares nothing.
        if moe.is_some() {
            w.extend([(5 << 16) | OP_IADD, UINT, DMIDX2, DM2, DMBASE]);
        }
        w.extend([
            (6 << 16) | OP_ACCESS_CHAIN,
            PTR_SB_U,
            PD,
            DM,
            C_U0,
            if moe.is_some() { DMIDX2 } else { DM2 },
        ]);
        w.extend([(4 << 16) | OP_LOAD, UINT, DMW, PD]);
        w.extend([(6 << 16) | OP_EXT_INST, VEC2F, DMUNP, GLSL, 62, DMW]); // UnpackHalf2x16 → d
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, DV, DMUNP, 0]);
        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, Q_SB, DMW, C_S16]);
        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, Q_SB8, Q_SB, Q_FF]);
        w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, Q_XR, Q_SB8, Q_80]);
        w.extend([(5 << 16) | OP_IADD, UINT, Q_SUBW, Q_XR, Q_NEG80]);
        w.extend([(4 << 16) | OP_BITCAST, SINT, Q_SUBS, Q_SUBW]);
    } else if iq {
        // The STORED dm word (`f16 d` and the scale / high-index bits) and the block's stored code
        // words `A` (and `B`), read ONCE per block: the inner loop then indexes their bytes. The
        // scale codes and the IQ1_S delta are derived here, in registers.
        if moe.is_some() {
            w.extend([(5 << 16) | OP_IADD, UINT, DMIDX2, DM2, DMBASE]);
        }
        w.extend([
            (6 << 16) | OP_ACCESS_CHAIN,
            PTR_SB_U,
            PD,
            DM,
            C_U0,
            if moe.is_some() { DMIDX2 } else { DM2 },
        ]);
        w.extend([(4 << 16) | OP_LOAD, UINT, DMW, PD]);
        w.extend([(6 << 16) | OP_EXT_INST, VEC2F, DMUNP, GLSL, 62, DMW]); // UnpackHalf2x16 → d
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, DV, DMUNP, 0]);
        w.extend([(5 << 16) | OP_IMUL, UINT, IQIDX1, BB, C_WSTRIDE]);
        let a_base = if moe.is_some() {
            w.extend([(5 << 16) | OP_IADD, UINT, IQIDX1T, IQIDX1, WBASE]);
            IQIDX1T
        } else {
            IQIDX1
        };
        w.extend([(5 << 16) | OP_IADD, UINT, IQIDX2, a_base, R]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, IQPA, W, C_U0, IQIDX2]);
        w.extend([(4 << 16) | OP_LOAD, UINT, IQA, IQPA]);
        if carrier.words_per_block() >= 2 {
            // two stored words per block: B follows A in the k-packed chart
            w.extend([(5 << 16) | OP_IADD, UINT, IQIDX2B, IQIDX2, C_M]);
            w.extend([
                (6 << 16) | OP_ACCESS_CHAIN,
                PTR_SB_U,
                IQPB,
                W,
                C_U0,
                IQIDX2B,
            ]);
            w.extend([(4 << 16) | OP_LOAD, UINT, IQB, IQPB]);
        }
        if iq3 {
            // the IQ3 charts' third word: the sign patterns (XXS: with the scale code) or the
            // raw sign bytes (S), two rows over in the k-packed chart
            w.extend([(5 << 16) | OP_IADD, UINT, IQIDX2C, IQIDX2B, C_M]);
            w.extend([
                (6 << 16) | OP_ACCESS_CHAIN,
                PTR_SB_U,
                IQPC,
                W,
                C_U0,
                IQIDX2C,
            ]);
            w.extend([(4 << 16) | OP_LOAD, UINT, IQC, IQPC]);
        }
        match carrier {
            Carrier::IQ2_XXS | Carrier::IQ3_XXS => {
                // one 4-bit scale code for the whole sub-block, in B's (XXS) or C's (IQ3_XXS)
                // top nibble
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    IQLS,
                    if iq3 { IQC } else { IQB },
                    C_28C,
                ]);
            }
            Carrier::IQ2_XS | Carrier::IQ2_S | Carrier::IQ3_S => {
                // two 4-bit scale codes in dm's byte 16: groups 0-1, then 2-3 (IQ3_S carries
                // the one code there; the second is derived and unread)
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    IQSUB0T,
                    DMW,
                    C_S16,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB0, IQSUB0T, C_FC]);
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    IQSUB1T,
                    DMW,
                    C_20C,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB1, IQSUB1T, C_FC]);
            }
            Carrier::IQ1_M => {
                // the two 3-bit scale codes in B bits 16..18 and 19..21; the delta sign is per
                // group (B's bit 4l + 3), derived in the loop
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    IQSUB0T,
                    IQB,
                    C_S16,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB0, IQSUB0T, C_7C]);
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    IQSUB1T,
                    IQB,
                    C_19C,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB1, IQSUB1T, C_7C]);
            }
            _ => {
                // IQ1_S: the 3-bit scale code in dm bits 28..30, the delta sign in bit 31
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    IQSUB0T,
                    DMW,
                    C_28C,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB0, IQSUB0T, C_7C]);
                w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, IQCOND, DMW, C_31C]);
            }
        }
    } else if dyn_sx {
        // f16-packed DM: one u32 word (d16 | lo16<<16) per (block,row), col-major idx = b·M + R (DM2)
        // MoE offsets that by a whole expert's worth of words. This branch is the one the SERVED
        // decode takes (`dyn_sx = true`), so missing it here meant every slot read expert 0's
        // scales while reading its own codes — off by a factor, not by a shape, and the only thing
        // that caught it was grading against the CPU fold.
        if moe.is_some() {
            w.extend([(5 << 16) | OP_IADD, UINT, DMIDX2, DM2, DMBASE]);
        }
        w.extend([
            (6 << 16) | OP_ACCESS_CHAIN,
            PTR_SB_U,
            PD,
            DM,
            C_U0,
            if moe.is_some() { DMIDX2 } else { DM2 },
        ]);
        w.extend([(4 << 16) | OP_LOAD, UINT, DMW, PD]);
        w.extend([(6 << 16) | OP_EXT_INST, VEC2F, DMUNP, GLSL, 62, DMW]); // UnpackHalf2x16 → (d, lo)
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, DV, DMUNP, 0]);
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, MV, DMUNP, 1]);
    } else {
        if moe.is_some() {
            w.extend([(5 << 16) | OP_IADD, UINT, DMIDX2, DM2, DM2]);
            w.extend([(5 << 16) | OP_IADD, UINT, DMIDX, DMIDX2, DMBASE]);
        } else {
            w.extend([(5 << 16) | OP_IADD, UINT, DMIDX, DM2, DM2]);
        }
        w.extend([(5 << 16) | OP_IADD, UINT, DMIDX1, DMIDX, C_U1]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PD, DM, C_U0, DMIDX]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, DV, PD]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PM, DM, C_U0, DMIDX1]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, MV, PM]);
    }
    if q5k {
        // ── THE Q5_K FACE (Orca item 728) — the block's fifth-bit word at `W[(6·BB + 4)·M + R]`
        // and its `(sc, m)` scale word at `W[(6·BB + 5)·M + R]` (the expert's stride added for
        // MoE), read ONCE per block beside `dm`'s `(d, dmin)` f16 pair above. `sc` joins the
        // integer sum in the integer ring as SINT (0..63 bitcasts to its own value); `m` converts
        // to f32 for the intercept `−(dmin·m)`, exact (an f16 times a six-bit integer).
        w.extend([(5 << 16) | OP_IMUL, UINT, Q5K_WB, BB, C_Q5K_6]);
        w.extend([(5 << 16) | OP_IADD, UINT, Q5K_I4, Q5K_WB, C_Q5K_4]);
        w.extend([(5 << 16) | OP_IADD, UINT, Q5K_I5, Q5K_WB, C_Q5K_5]);
        w.extend([(5 << 16) | OP_IMUL, UINT, Q5K_WI4, Q5K_I4, C_M]);
        w.extend([(5 << 16) | OP_IMUL, UINT, Q5K_WI5, Q5K_I5, C_M]);
        w.extend([(5 << 16) | OP_IADD, UINT, Q5K_WI4R, Q5K_WI4, R]);
        w.extend([(5 << 16) | OP_IADD, UINT, Q5K_WI5R, Q5K_WI5, R]);
        let (i4, i5) = if moe.is_some() {
            w.extend([(5 << 16) | OP_IADD, UINT, Q5K_WI4B, Q5K_WI4R, WBASE]);
            w.extend([(5 << 16) | OP_IADD, UINT, Q5K_WI5B, Q5K_WI5R, WBASE]);
            (Q5K_WI4B, Q5K_WI5B)
        } else {
            (Q5K_WI4R, Q5K_WI5R)
        };
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, Q5K_PH, W, C_U0, i4]);
        w.extend([(4 << 16) | OP_LOAD, UINT, Q5K_HW, Q5K_PH]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, Q5K_PS, W, C_U0, i5]);
        w.extend([(4 << 16) | OP_LOAD, UINT, Q5K_SW, Q5K_PS]);
        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, Q5K_SC, Q5K_SW, C_Q5K_3F]);
        w.extend([(4 << 16) | OP_BITCAST, SINT, Q5K_SCS, Q5K_SC]);
        w.extend([
            (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
            UINT,
            Q5K_MT,
            Q5K_SW,
            C_Q5K_8,
        ]);
        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, Q5K_M, Q5K_MT, C_Q5K_3F]);
        w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, Q5K_MF, Q5K_M]);
    }
    // BB stays raw for the DM/weight indices (those are per-EXPERT); only the activation faces
    // take the slot base.
    let bbx = if x_slot {
        w.extend([(5 << 16) | OP_IADD, UINT, BBX, BB, XBBASE]);
        BBX
    } else {
        BB
    };
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PXS, XS, C_U0, bbx]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, XSV, PXS]);
    if dyn_sx {
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PSX, SXBUF, C_U0, bbx]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, SXV, PSX]);
    }
    if q3 {
        // plane B: ONE u32 per (32-block, row), at `C_PBOFF + BB·m + R`
        w.extend([(5 << 16) | OP_IMUL, UINT, BIDX1, BB, C_M]);
        w.extend([(5 << 16) | OP_IADD, UINT, BIDX2, BIDX1, R]);
        w.extend([(5 << 16) | OP_IADD, UINT, BIDX3, BIDX2, C_PBOFF]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PBP, W, C_U0, BIDX3]);
        w.extend([(4 << 16) | OP_LOAD, UINT, BWORD, PBP]);
    }
    if iq_two {
        // the second half's accumulator, cleared per block beside the first
        w.extend([(3 << 16) | OP_STORE, IQACC1VAR, C_S0]);
    }
    w.extend([(3 << 16) | OP_STORE, ACCQVAR, C_S0]);
    w.extend([(3 << 16) | OP_STORE, JVAR, C_U0]);
    w.extend([(2 << 16) | OP_BRANCH, B_IHDR]);
    // inner loop: cpb chunks; each a weight word → 1 (Q8) or 2 (Q4) DP4A (c = b·cpb + cj)
    w.extend([(2 << 16) | OP_LABEL, B_IHDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, B_IMERGE, B_ICONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, B_ICHK]);
    w.extend([(2 << 16) | OP_LABEL, B_ICHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, JJ, JVAR]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, ICOND, JJ, C_CPB]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, ICOND, B_IBODY, B_IMERGE]);
    w.extend([(2 << 16) | OP_LABEL, B_IBODY]);
    if iq {
        // ── the IQ lattice block: no W load (A, B and the IQ3 C are in registers from the
        // prelude); the
        // activation base is 8·BB words (+ the slot's); four 8-lane groups, each two lattice
        // words looked up in shared memory, signed, and dotted against two activation words.
        // Ids are SSA: a running allocator, never a reassigned slot.
        let mut n = IQ_T0;
        let mut id = || {
            let r = n;
            n += 1;
            r
        };
        w.extend([(5 << 16) | OP_IMUL, UINT, IQXQ8T, BB, C_8C]);
        if x_slot {
            w.extend([(5 << 16) | OP_IADD, UINT, IQXQ8, IQXQ8T, XBASE]);
        } else {
            w.extend([(4 << 16) | OP_COPY_OBJECT, UINT, IQXQ8, IQXQ8T]);
        }
        for l in 0..4u32 {
            let sh8 = [C_U0, C_8C, C_16C, C_24C][l as usize];
            // The group's lattice index (ies) and sign source from the stored words. The IQ2/IQ1
            // grids are eight-lane `uint64_t` entries (two words each: ONE index per group); the
            // IQ3 grids are four-lane `uint32_t` entries (one word each: TWO indices per group,
            // lanes 0-3 and 4-7). `cond` is the IQ1 delta sign (IQ1_S: the block's bit 31;
            // IQ1_M: the group's bit 4l + 3 of B).
            let (idx, idx_b, sign, cond): (u32, Option<u32>, Option<u32>, Option<u32>) =
                match carrier {
                    Carrier::IQ2_XXS => {
                        let a = id();
                        let idx = id();
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, a, IQA, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, a, C_FFB]);
                        let b = id();
                        let sign = id();
                        w.extend([
                            (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                            UINT,
                            b,
                            IQB,
                            [C_U0, C_7C, C_14C, C_21C][l as usize],
                        ]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sign, b, C_7FC]);
                        (idx, None, Some(sign), None)
                    }
                    Carrier::IQ2_XS => {
                        // group l reads uint16 lane l: l < 2 of A, else of B (16 bits each)
                        let q = id();
                        let q16 = id();
                        let idx = id();
                        let sign = id();
                        w.extend([
                            (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                            UINT,
                            q,
                            if l < 2 { IQA } else { IQB },
                            [C_U0, C_16C][(l % 2) as usize],
                        ]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, q16, q, C_FFFF]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, q16, C_511C]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, sign, q16, C_9C]);
                        (idx, None, Some(sign), None)
                    }
                    Carrier::IQ2_S => {
                        // 8 index bits of A, 2 of dm's qh byte at (8 − 2l); the sign is B's raw byte l
                        let a = id();
                        let idx = id();
                        let qh = id();
                        let sh = id();
                        let hi_s = id();
                        let hi = id();
                        let idx2 = id();
                        let sb = id();
                        let sign = id();
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, a, IQA, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, a, C_FFB]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, qh, DMW, C_24C]);
                        w.extend([
                            (5 << 16) | OP_SHIFT_LEFT_LOGICAL,
                            UINT,
                            sh,
                            [C_8C, C_6C, C_4C, C_2C][l as usize],
                            C_U0,
                        ]);
                        w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, hi_s, qh, sh]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi, hi_s, C_300C]);
                        w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx2, idx, hi]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, sb, IQB, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sign, sb, C_FFB]);
                        (idx2, None, Some(sign), None)
                    }
                    Carrier::IQ3_XXS => {
                        // entry 2l is byte l of A, entry 2l + 1 byte l of B; the 7-bit sign
                        // pattern index is C's bits 7l..7l + 6
                        let a = id();
                        let idx = id();
                        let b = id();
                        let idx_b = id();
                        let c = id();
                        let sign = id();
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, a, IQA, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, a, C_FFB]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, b, IQB, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx_b, b, C_FFB]);
                        w.extend([
                            (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                            UINT,
                            c,
                            IQC,
                            [C_U0, C_7C, C_14C, C_21C][l as usize],
                        ]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sign, c, C_7FC]);
                        (idx, Some(idx_b), Some(sign), None)
                    }
                    Carrier::IQ3_S => {
                        // entry 2l: byte l of A | qh bit 2l << 8; entry 2l + 1: byte l of B |
                        // qh bit 2l + 1 << 8 (qh is dm's top byte); the sign is C's raw byte l
                        let qh = id();
                        let a = id();
                        let al = id();
                        let sh = id();
                        let hi = id();
                        let idx = id();
                        let b = id();
                        let bl = id();
                        let sh2 = id();
                        let hi2 = id();
                        let idx_b = id();
                        let sb = id();
                        let sign = id();
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, qh, DMW, C_24C]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, a, IQA, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, al, a, C_FFB]);
                        w.extend([
                            (5 << 16) | OP_SHIFT_LEFT_LOGICAL,
                            UINT,
                            sh,
                            qh,
                            [C_8C, C_6C, C_4C, C_2C][l as usize],
                        ]);
                        // the ninth index bit stays at bit 8 of the entry index
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi, sh, C_100C]);
                        w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx, al, hi]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, b, IQB, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, bl, b, C_FFB]);
                        w.extend([
                            (5 << 16) | OP_SHIFT_LEFT_LOGICAL,
                            UINT,
                            sh2,
                            qh,
                            [C_7C, C_5C, C_3C, C_U1][l as usize],
                        ]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi2, sh2, C_100C]);
                        w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx_b, bl, hi2]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, sb, IQC, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sign, sb, C_FFB]);
                        (idx, Some(idx_b), Some(sign), None)
                    }
                    Carrier::IQ1_M => {
                        // 8 index bits of A, 3 of B at 4l; the delta sign is B's bit 4l + 3
                        let a = id();
                        let idx = id();
                        let f = id();
                        let hi_s = id();
                        let hi_m = id();
                        let idx2 = id();
                        let cond = id();
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, a, IQA, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, a, C_FFB]);
                        w.extend([
                            (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                            UINT,
                            f,
                            IQB,
                            [C_U0, C_4C, C_8C, C_12C][l as usize],
                        ]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi_s, f, C_7C]);
                        w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, hi_m, hi_s, C_8C]);
                        w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx2, idx, hi_m]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, cond, f, C_8C]);
                        (idx2, None, None, Some(cond))
                    }
                    _ => {
                        // IQ1_S: 8 index bits of A, 3 of dm's qh at 3l; the delta sign is dm's bit 31
                        let a = id();
                        let idx = id();
                        let qh = id();
                        let hi_s = id();
                        let hi_m = id();
                        let hi = id();
                        let idx2 = id();
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, a, IQA, sh8]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, a, C_FFB]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, qh, DMW, C_16C]);
                        w.extend([
                            (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                            UINT,
                            hi_s,
                            qh,
                            [C_U0, C_3C, C_6C, C_9C][l as usize],
                        ]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi_m, hi_s, C_7C]);
                        w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, hi, hi_m, C_8C]);
                        w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx2, idx, hi]);
                        (idx2, None, None, Some(IQCOND))
                    }
                };
            // the group's two lattice words in shared memory: the eight-lane grids as the
            // little-endian pair of entry `idx`, the four-lane IQ3 grids as entries `idx`, `idx_b`
            let (gl, gh) = if let Some(idx_b) = idx_b {
                let pa = id();
                let gl = id();
                let pb = id();
                let gh = id();
                w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, pa, LUT_VAR, idx]);
                w.extend([(4 << 16) | OP_LOAD, UINT, gl, pa]);
                w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, pb, LUT_VAR, idx_b]);
                w.extend([(4 << 16) | OP_LOAD, UINT, gh, pb]);
                (gl, gh)
            } else {
                let idx2 = id();
                let pa = id();
                let gl = id();
                let idx3 = id();
                let pb = id();
                let gh = id();
                w.extend([(5 << 16) | OP_IADD, UINT, idx2, idx, idx]);
                w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, pa, LUT_VAR, idx2]);
                w.extend([(4 << 16) | OP_LOAD, UINT, gl, pa]);
                w.extend([(5 << 16) | OP_IADD, UINT, idx3, idx2, C_U1]);
                w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, pb, LUT_VAR, idx3]);
                w.extend([(4 << 16) | OP_LOAD, UINT, gh, pb]);
                (gl, gh)
            };
            // the two signed lattice words
            let (lo, hi_w) = if iq1 {
                // `8·g + δ` byte-wise: the {-1, 0, 1} bytes (ff, 00, 01) shifted into f8, 00, 08.
                // δ = +1 is a packed add of 0x01010101 (no byte carries: f8 + 01 stays in byte);
                // δ = −1 cannot be a packed add of 0xffffffff (f8 + ff carries into the next byte)
                // nor a packed subtract of 0x01010101 (00 − 01 borrows), so it is the borrow-free
                // SWAR decrement `((x | 80..) − 01..) ^ ((x ^ fe..) & 80..)`, exact for every byte
                // combination (the Python control in the commit message); the delta sign selects.
                let lo_s = id();
                let lo_m = id();
                let lo_i = id();
                let lo_o = id();
                let lo_d0 = id();
                let lo_d1 = id();
                let lo_x = id();
                let lo_d = id();
                let lo = id();
                let hi_s = id();
                let hi_m = id();
                let hi_i = id();
                let hi_o = id();
                let hi_d0 = id();
                let hi_d1 = id();
                let hi_x = id();
                let hi_d = id();
                let hi_w = id();
                let c0 = id();
                w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, lo_s, gl, C_3C]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, lo_m, lo_s, C_F8F8]);
                w.extend([(5 << 16) | OP_IADD, UINT, lo_i, lo_m, C_0101]);
                w.extend([(5 << 16) | OP_BITWISE_OR, UINT, lo_o, lo_m, C_8080]);
                w.extend([(5 << 16) | OP_ISUB, UINT, lo_d0, lo_o, C_0101]);
                w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, lo_x, lo_m, C_FEFE]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, lo_d1, lo_x, C_8080]);
                w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, lo_d, lo_d0, lo_d1]);
                w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, hi_s, gh, C_3C]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi_m, hi_s, C_F8F8]);
                w.extend([(5 << 16) | OP_IADD, UINT, hi_i, hi_m, C_0101]);
                w.extend([(5 << 16) | OP_BITWISE_OR, UINT, hi_o, hi_m, C_8080]);
                w.extend([(5 << 16) | OP_ISUB, UINT, hi_d0, hi_o, C_0101]);
                w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, hi_x, hi_m, C_FEFE]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi_d1, hi_x, C_8080]);
                w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, hi_d, hi_d0, hi_d1]);
                w.extend([
                    (5 << 16) | OP_I_EQUAL,
                    BOOL,
                    c0,
                    cond.expect("IQ1_S/IQ1_M carry the delta sign"),
                    C_U0,
                ]);
                w.extend([(6 << 16) | OP_SELECT, UINT, lo, c0, lo_i, lo_d]);
                w.extend([(6 << 16) | OP_SELECT, UINT, hi_w, c0, hi_i, hi_d]);
                (lo, hi_w)
            } else {
                // the sign byte: the 7-bit pattern index (XXS/XS) or B's raw byte (S)
                let sbyte = if iq_ksigns {
                    let sign = sign.expect("XXS/XS carry a sign index");
                    let w4 = id();
                    let pk = id();
                    let kw = id();
                    let lane = id();
                    let sh = id();
                    let sb_s = id();
                    let sb = id();
                    // the 7-bit pattern index selects one BYTE of the 32-word table: word = idx >> 2
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, w4, sign, C_2C]);
                    w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, pk, KS_VAR, w4]);
                    w.extend([(4 << 16) | OP_LOAD, UINT, kw, pk]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, lane, sign, C_3C]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, sh, lane, C_3C]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, sb_s, kw, sh]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sb, sb_s, C_FFB]);
                    sb
                } else {
                    sign.expect("IQ2_S carries a raw sign byte")
                };
                // bit j of the sign byte → byte j's 0/1, splatted to 0xff, and the two's-complement
                // negate `(g ^ m) + e` (exact: no lattice byte is 0, so `+ e` never carries)
                let slo = id();
                let elo_s = id();
                let elo = id();
                let shi_t = id();
                let shi = id();
                let ehi_s = id();
                let ehi = id();
                let mlo = id();
                let mhi = id();
                let lo_x = id();
                let lo = id();
                let hi_x = id();
                let hi_w = id();
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, slo, sbyte, C_FC]);
                w.extend([(5 << 16) | OP_IMUL, UINT, elo_s, slo, C_SPRD]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, elo, elo_s, C_ONE8B]);
                w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, shi_t, sbyte, C_4C]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, shi, shi_t, C_FC]);
                w.extend([(5 << 16) | OP_IMUL, UINT, ehi_s, shi, C_SPRD]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, ehi, ehi_s, C_ONE8B]);
                w.extend([(5 << 16) | OP_IMUL, UINT, mlo, elo, C_FFB]);
                w.extend([(5 << 16) | OP_IMUL, UINT, mhi, ehi, C_FFB]);
                w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, lo_x, gl, mlo]);
                w.extend([(5 << 16) | OP_IADD, UINT, lo, lo_x, elo]);
                w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, hi_x, gh, mhi]);
                w.extend([(5 << 16) | OP_IADD, UINT, hi_w, hi_x, ehi]);
                (lo, hi_w)
            };
            // the two activation words XQ[8·BB + 2l], XQ[8·BB + 2l + 1]
            let x0i = id();
            let x0p = id();
            let x0 = id();
            let x1i = id();
            let x1p = id();
            let x1 = id();
            w.extend([
                (5 << 16) | OP_IADD,
                UINT,
                x0i,
                IQXQ8,
                [C_U0, C_2C, C_4C, C_6C][l as usize],
            ]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, x0p, XQ, C_U0, x0i]);
            w.extend([(4 << 16) | OP_LOAD, UINT, x0, x0p]);
            w.extend([
                (5 << 16) | OP_IADD,
                UINT,
                x1i,
                IQXQ8,
                [C_U1, C_3C, C_5C, C_7C][l as usize],
            ]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, x1p, XQ, C_U0, x1i]);
            w.extend([(4 << 16) | OP_LOAD, UINT, x1, x1p]);
            // two signed dots into this half's accumulator (groups 0-1 → accq, 2-3 → accq1 for
            // the two-code carriers)
            let acc = if iq_two && l >= 2 { IQACC1VAR } else { ACCQVAR };
            let a0 = id();
            let d0 = id();
            let s0 = id();
            let a1 = id();
            let d1 = id();
            let s1 = id();
            w.extend([(4 << 16) | OP_LOAD, SINT, a0, acc]);
            w.extend([(6 << 16) | OP_SDOT, SINT, d0, x0, lo, PACKED_VEC_4X8]);
            w.extend([(5 << 16) | OP_IADD, SINT, s0, a0, d0]);
            w.extend([(3 << 16) | OP_STORE, acc, s0]);
            w.extend([(4 << 16) | OP_LOAD, SINT, a1, acc]);
            w.extend([(6 << 16) | OP_SDOT, SINT, d1, x1, hi_w, PACKED_VEC_4X8]);
            w.extend([(5 << 16) | OP_IADD, SINT, s1, a1, d1]);
            w.extend([(3 << 16) | OP_STORE, acc, s1]);
        }
        assert!(
            n <= IQ_BOUND,
            "the IQ lattice arm's ids ran past its bound: {n}"
        );
    } else {
        if q5k {
            // the chart's words are SIX a block (four nibble words, the fifth-bit word, the scale
            // word), so the weight chunk `cj` sits at `(6·BB + JJ)·M + R`; the ACTIVATION keeps
            // Q4's four-chunk stride below (`CDOTS` from `(4·BB + JJ)·dpw`)
            w.extend([(5 << 16) | OP_IMUL, UINT, CBASE, BB, C_Q5K_6]);
        } else {
            w.extend([(5 << 16) | OP_IMUL, UINT, CBASE, BB, C_CPB]);
        }
        w.extend([(5 << 16) | OP_IADD, UINT, CC, CBASE, JJ]);
        // weight word W[c·M + r] (coalesced across r) — one load, 4 (Q8) or 8 (Q4) codes
        w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, CC, C_M]);
        if moe.is_some() {
            w.extend([(5 << 16) | OP_IADD, UINT, WIDX2, WIDX1, R]);
            w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX2, WBASE]);
        } else {
            w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX1, R]);
        }
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PW, W, C_U0, WIDX]);
        w.extend([(4 << 16) | OP_LOAD, UINT, WWORD, PW]);
        // The N-way split: `dots_per_word` DP4A per weight word. Phase l extracts one code per byte
        // via `(WWORD >> wbits·l) & byte_mask` — Q8 (dpw=1) dots the word whole; Q4 (dpw=2) is even/odd
        // nibbles; Q2 (dpw=4) is the four 2-bit phases (the ternary/trit floor). Each phase dots against
        // the deinterleaved activation word XQ[dpw·c + l]; same accumulator, 8 code·MACs per 32-block.
        // Per-phase temporaries live at ids 200 + l·8 + {0:src,1:shifted,2:xqidx,3:pxw,4:xw,5:dot,6,7}.
        let mut xq_cur = CC;
        if split {
            let c_act = if q5k {
                w.extend([(5 << 16) | OP_IMUL, UINT, Q5K_CA, BB, C_CPB]); // 4·BB
                w.extend([(5 << 16) | OP_IADD, UINT, Q5K_CJ, Q5K_CA, JJ]); // + cj
                Q5K_CJ
            } else {
                CC
            };
            w.extend([(5 << 16) | OP_IMUL, UINT, CDOTS, c_act, C_DOTS]); // CDOTS = dpw·c
            xq_cur = CDOTS;
        }
        if x_slot {
            // one add per block-chunk, before the phase chain — every phase index derives from this
            w.extend([(5 << 16) | OP_IADD, UINT, XQIB, xq_cur, XBASE]);
            xq_cur = XQIB;
        }
        for l in 0..dots_per_word {
            let p = 200 + l * 8;
            let xqi = if l == 0 {
                xq_cur
            } else {
                w.extend([(5 << 16) | OP_IADD, UINT, p + 2, xq_cur, C_U1]); // XQ index += 1
                xq_cur = p + 2;
                p + 2
            };
            // SRC: the codes this phase dots (4, one per byte). Q8: the word whole.
            let src = if !split {
                WWORD
            } else if l == 0 {
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, p, WWORD, C_NIBMASK]);
                p
            } else {
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    p + 1,
                    WWORD,
                    180 + l,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, p, p + 1, C_NIBMASK]);
                p
            };
            // Q3: four CONTIGUOUS high bits for phase (JJ, l), expanded one per byte at bit 2.
            // `q3_planes_gpu_chart` permuted plane B so these bits are adjacent; at the natural
            // stride of 4 the multiply's partial products collide and half the lanes come out wrong.
            let src = if q3 {
                let q = 320 + l * 8;
                w.extend([(5 << 16) | OP_IMUL, UINT, q, JJ, C_U16]); // JJ·16
                let sh = if l == 0 {
                    q // 4·l is zero, so no add
                } else {
                    w.extend([(5 << 16) | OP_IADD, UINT, q + 1, q, C_Q3SH + l - 1]);
                    q + 1
                };
                w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, q + 2, BWORD, sh]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, q + 3, q + 2, C_0F]);
                w.extend([(5 << 16) | OP_IMUL, UINT, q + 4, q + 3, C_SPREAD]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, q + 5, q + 4, C_ONE8]);
                w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, q + 6, q + 5, C_TWO]);
                w.extend([(5 << 16) | OP_BITWISE_OR, UINT, q + 7, src, q + 6]);
                q + 7
            } else if q5k {
                // Q5_K: the nibble phase l dots codes 8·JJ + 2i + l (the Q4 deinterleave), so
                // its four fifth bits are bits 8·JJ + {2i + l} of the block's high word, not four
                // contiguous ones. Take that byte, keep the even bits, compress the four to 0..3,
                // then `· 0x0204_0810 & 0x1010_1010` puts bit i at bit 4 of byte lane i beside
                // the phase's low nibbles.
                let q = Q5K_T0 + l * 4;
                w.extend([(5 << 16) | OP_IMUL, UINT, q, JJ, C_Q5K_8]); // 8·JJ
                let sh = if l == 0 {
                    q
                } else {
                    w.extend([(5 << 16) | OP_IADD, UINT, q + 1, q, C_U1]); // + 1: the odd bits
                    q + 1
                };
                let c = Q5K_CMP + l * 8;
                w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, c, Q5K_HW, sh]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, c + 1, c, C_Q5K_55]);
                w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, c + 2, c + 1, C_U1]);
                w.extend([(5 << 16) | OP_BITWISE_OR, UINT, c + 3, c + 1, c + 2]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, c + 4, c + 3, C_Q5K_33]);
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    c + 5,
                    c + 4,
                    C_TWO,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_OR, UINT, c + 6, c + 4, c + 5]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, c + 7, c + 6, C_Q5K_F]);
                w.extend([
                    (5 << 16) | OP_IMUL,
                    UINT,
                    Q5K_T0 + 8 + l * 3,
                    c + 7,
                    C_Q5K_SPREAD,
                ]);
                w.extend([
                    (5 << 16) | OP_BITWISE_AND,
                    UINT,
                    Q5K_T0 + 9 + l * 3,
                    Q5K_T0 + 8 + l * 3,
                    C_Q5K_HIMASK,
                ]);
                w.extend([
                    (5 << 16) | OP_BITWISE_OR,
                    UINT,
                    Q5K_T0 + 10 + l * 3,
                    src,
                    Q5K_T0 + 9 + l * 3,
                ]);
                Q5K_T0 + 10 + l * 3
            } else {
                src
            };
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, p + 3, XQ, C_U0, xqi]);
            w.extend([(4 << 16) | OP_LOAD, UINT, p + 4, p + 3]);
            // IQ4: the four nibbles of `src` (one per byte lane) index the lattice; the table entries
            // are splatted bytes, so lane i of the mapped word is `LUT[c_i] & (0xFF << 8i)`. Four
            // lookups and fourteen ALU ops per four codes — the per-nibble lookup llama.cpp's CUDA
            // `get_int_from_table_16` makes too — then ONE signed dot. |Σ lattice·xq| ≤ 32·127·127
            // and the sub-scale folds in below, so the integer sum stays exact.
            let src = if iq4 {
                let b = IQ4_T0 + l * 24;
                for i in 0..4u32 {
                    let (ptr, idx, ld, msk) =
                        (b + 2 * i, b + 2 * i + 1, b + 8 + 2 * i, b + 9 + 2 * i);
                    if i > 0 {
                        let (shift, shifted) = match i {
                            1 => (C_I8, b + 16),
                            2 => (C_S16, b + 18),
                            _ => (C_I24, b + 20),
                        };
                        w.extend([
                            (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                            UINT,
                            shifted,
                            src,
                            shift,
                        ]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, shifted, C_IF]);
                    } else {
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, src, C_IF]);
                    }
                    w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_FN_LUT, ptr, LUT_ARR, idx]);
                    w.extend([(4 << 16) | OP_LOAD, UINT, ld, ptr]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, msk, ld, C_LM + i]);
                }
                w.extend([(5 << 16) | OP_BITWISE_OR, UINT, b + 17, b + 9, b + 11]);
                w.extend([(5 << 16) | OP_BITWISE_OR, UINT, b + 19, b + 13, b + 15]);
                w.extend([(5 << 16) | OP_BITWISE_OR, UINT, b + 22, b + 17, b + 19]);
                b + 22
            } else {
                src
            };
            // Q8's unsigned codes dot the signed activations (`OpSUDot`); the lattice bytes are
            // signed int8 like the activations (`OpSDot`).
            w.extend([
                (6 << 16) | if iq4 { OP_SDOT } else { OP_SUDOT },
                SINT,
                p + 5,
                p + 4,
                src,
                PACKED_VEC_4X8,
            ]);
            w.extend([(4 << 16) | OP_LOAD, SINT, p + 6, ACCQVAR]);
            w.extend([(5 << 16) | OP_IADD, SINT, p + 7, p + 6, p + 5]);
            w.extend([(3 << 16) | OP_STORE, ACCQVAR, p + 7]);
        }
    }
    w.extend([(2 << 16) | OP_BRANCH, B_ICONT]);
    w.extend([(2 << 16) | OP_LABEL, B_ICONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, J2, JVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, JN, J2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, JVAR, JN]);
    w.extend([(2 << 16) | OP_BRANCH, B_IHDR]);
    // block epilogue: acc += d'·float(Σqx) + m·XS_b
    w.extend([(2 << 16) | OP_LABEL, B_IMERGE]);
    w.extend([(4 << 16) | OP_LOAD, SINT, ACCQF_S, ACCQVAR]);
    // IQ4: the sub-scale joins the integer sum in the integer ring first — |Σ lattice·xq·sub| ≤
    // 32·127·127·32 < 2^24, so the conversion is exact — and there is no min term: `acc += d·sx·that`.
    let accq_src = if q5k {
        // Q5_K: the six-bit scale joins the integer sum in the integer ring first —
        // |Σ q·xq·sc| ≤ 32·31·127·63 < 2^23, so the conversion is exact — then `acc += d·sx·that
        // − (dmin·m)·xs`: the Q6_K slope and the Q4_K intercept, both from the stored fields.
        w.extend([(5 << 16) | OP_IMUL, SINT, Q5K_ACCS, ACCQF_S, Q5K_SCS]);
        Q5K_ACCS
    } else if iq4 {
        w.extend([(5 << 16) | OP_IMUL, SINT, Q_ACCQS, ACCQF_S, Q_SUBS]);
        Q_ACCQS
    } else if iq {
        // the scale codes join the integer sums in the integer ring first: T = (2·sub + 1)·accq
        // [+ (2·sub' + 1)·accq1], |T| ≤ 31·(32·43·127) < 2^31, so the conversion is exact; then
        // `acc += d·0.125·sx·float(T)` — `d·(2·sub + 1)/8 = d·(0.5 + sub)·0.25`, llama.cpp's db.
        let sub0 = if matches!(carrier, Carrier::IQ2_XXS | Carrier::IQ3_XXS) {
            IQLS
        } else {
            IQSUB0
        };
        w.extend([(5 << 16) | OP_IADD, UINT, IQT0T, sub0, sub0]);
        w.extend([(5 << 16) | OP_IADD, UINT, IQT0, IQT0T, C_U1]);
        w.extend([(4 << 16) | OP_BITCAST, SINT, IQT1, IQT0]);
        w.extend([(5 << 16) | OP_IMUL, SINT, IQT, ACCQF_S, IQT1]);
        let t_final = if iq_two {
            w.extend([(5 << 16) | OP_IADD, UINT, IQT0U, IQSUB1, IQSUB1]);
            w.extend([(5 << 16) | OP_IADD, UINT, IQT0V, IQT0U, C_U1]);
            w.extend([(4 << 16) | OP_BITCAST, SINT, IQT1V, IQT0V]);
            w.extend([(4 << 16) | OP_LOAD, SINT, IQACC1, IQACC1VAR]);
            w.extend([(5 << 16) | OP_IMUL, SINT, IQT1T, IQACC1, IQT1V]);
            w.extend([(5 << 16) | OP_IADD, SINT, IQT2, IQT, IQT1T]);
            IQT2
        } else {
            IQT
        };
        t_final
    } else {
        ACCQF_S
    };
    w.extend([(4 << 16) | OP_CONVERT_S_TO_F, FLOAT, ACCQF, accq_src]);
    // the IQ slope carries the `/2^slope_shift`: `d·slope_factor` first (a power of two, exact),
    // then the float(T) product
    let d_src = if iq {
        w.extend([(5 << 16) | OP_FMUL, FLOAT, IQDS, DV, C_SLOPE]);
        IQDS
    } else {
        DV
    };
    w.extend([(5 << 16) | OP_FMUL, FLOAT, DQ, d_src, ACCQF]);
    let dq_final = if dyn_sx {
        w.extend([(5 << 16) | OP_FMUL, FLOAT, DQS, DQ, SXV]);
        DQS
    } else {
        DQ
    };
    let sum2 = if q5k {
        w.extend([(5 << 16) | OP_FMUL, FLOAT, Q5K_MP, MV, Q5K_MF]); // dmin·m, exact
        w.extend([(4 << 16) | OP_FNEG, FLOAT, Q5K_MN, Q5K_MP]);
        w.extend([(5 << 16) | OP_FMUL, FLOAT, MXS, Q5K_MN, XSV]);
        w.extend([(5 << 16) | OP_FADD, FLOAT, SUM2, dq_final, MXS]);
        SUM2
    } else if iq4 || iq {
        dq_final
    } else {
        w.extend([(5 << 16) | OP_FMUL, FLOAT, MXS, MV, XSV]);
        w.extend([(5 << 16) | OP_FADD, FLOAT, SUM2, dq_final, MXS]);
        SUM2
    };
    w.extend([(4 << 16) | OP_LOAD, FLOAT, AB0, ACCVAR]);
    w.extend([(5 << 16) | OP_FADD, FLOAT, AB1, AB0, sum2]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, AB1]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCONT]);
    w.extend([(2 << 16) | OP_LABEL, B_OCONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, CTR2, CVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, CTRN, CTR2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, CVAR, CTRN]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    w.extend([(2 << 16) | OP_LABEL, B_OMERGE]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, ACCF, ACCVAR]);
    // MUL_ROUTED_WEIGHT: one FMUL per output element, once, after the whole k-fold has landed in
    // f32 — never inside the block loop (that would scale `m·XS` per block as well as `d·Σqx`, the
    // same result but `blocks` times the arithmetic). The slot stays its own row of OUT.
    let stored = if weighted {
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PSWT, SWT, C_U0, S]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, SWTV, PSWT]);
        w.extend([(5 << 16) | OP_FMUL, FLOAT, ACCW, SWTV, ACCF]);
        ACCW
    } else {
        ACCF
    };
    w.extend([
        (6 << 16) | OP_ACCESS_CHAIN,
        PTR_SB_F,
        POUT,
        OUT,
        C_U0,
        if grid_y { OI2 } else { R },
    ]);
    w.extend([(3 << 16) | OP_STORE, POUT, stored]);
    w.extend([(2 << 16) | OP_BRANCH, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_ENDIF]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The integer-dot GEMV module as bytes.
pub fn gemv_dp4a_bytes(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u8> {
    gemv_dp4a_module(m, k, local, segments, carrier)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// The dynamic-activation-scale integer-dot GEMV as bytes (binding 5 = `sx[0]`).
pub fn gemv_dp4a_dyn_bytes(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u8> {
    gemv_dp4a_dyn_bytes_sc(m, k, local, segments, carrier, false)
}

/// [`gemv_dp4a_dyn_bytes`] with the **scale face** chosen. `two_level` reads `qsub`/`qsup` off
/// binding 3 in place of `dm` — half the scale metadata for values `results/scale-ladder.md`
/// measures as identical to six decimals. Bindings are UNCHANGED: `sup` shares `dm`'s buffer at a
/// compile-time offset (`crate::gpu::nn::ChartScale::two_level`, and
/// `crate::gpu::nn::two_level_chart_buffer` builds the layout both sides agree on).
pub fn gemv_dp4a_dyn_bytes_sc(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: Carrier,
    two_level: bool,
) -> Vec<u8> {
    gemv_dp4a_module_moe_sc(m, k, local, segments, carrier, true, None, two_level)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// **The batch-tiled integer-dot GEMM — PREFILL's kernel.** `OUT[i·M + r] = Σ_k W[r,k]·X[i,k]` for a
/// tile of `bt` activation columns `i` at once, on the SAME chart layout the decode gemv walks
/// ([`gemv_dp4a_module_dyn`] with `dyn_sx`), so a model packed for decode needs no re-pack.
///
/// **Why this module has to exist.** Prefill is compute-bound; the two modules that could already
/// carry a batch both fail it for a stated reason, measured in `examples/prefill_kernels`:
/// [`gemv_batch_module`] is f32 and re-reads the whole weight per batch element (zero reuse ⇒ DRAM
/// bound: 0.45 TF/s at the 0.5B lm head, 1.1k tok/s whole-stack), and [`coopmat_gemm_module`] has the
/// intensity (10.7 TF/s) but its operands are f16 — it cannot consume the ternary chart, and staging
/// the weights as f16 is 8× the VRAM the DP4A carrier costs. This kernel keeps `OpSUDot` (portable
/// `integerDotProduct4x8BitPacked`, not a vendor path) and gets the intensity from REUSE: one
/// `W[c·M + r]` load feeds `bt·dots_per_word` dots instead of one, so weight traffic falls by `bt`
/// while the arithmetic stays the same. `bt = 1` is byte-equivalent to the decode gemv.
///
/// **Layout.** Bindings as the dyn gemv, with every activation face batch-strided:
/// 0 = W (u32 codes, k-packed `W[c·M + r]`, SHARED — the whole point), 1 = XQ (u32 int8 activations,
/// row `i` at `i·k/4`), 2 = OUT (f32, `i·M + r`), 3 = DM (u32 f16-packed `(d, lo)` at `b·M + r`,
/// SHARED), 4 = XS (f32 `Σ_block x`, `i·blocks + b`), 5 = SX (f32 per-block activation scale,
/// `i·blocks + b`).
///
/// **`Carrier::Q5K` rides this kernel as stored** (Orca item 708): the six-word chart
/// `pack_q5_k_raw` writes — Q4's nibble plane (words `6b+0..=3`), the fifth-bit word (`6b+4`, bit
/// `j` = code `j`'s) and the `(sc, m)` scale word (`6b+5`) — with the `(f16 d, f16 dmin)` pair per
/// 32-block in DM. The phase loop is Q4's (the nibble plane IS Q4's, so the activation keeps the
/// `dpw = 2` deinterleave), the fifth-bit extraction is the row kernel's Q5K arm verbatim (the
/// phase's four bits compressed to 0..3 and spread to bit 4 of the byte lanes, beside the nibble),
/// and the block epilogue is the row kernel's: the six-bit `sc` joins the integer sum in the
/// integer ring BEFORE the f32 conversion (exact — `|Σ q·xq·sc| ≤ 32·31·127·63 < 2^23`), then
/// `acc_j += d·sx·float(that) − (dmin·m)·xs` — the stored fields, nothing rounded, no
/// dequantizing step and no re-chart of the stored face. The weight words sit at the SIX-word
/// block stride (`W[(6·b + jj)·M + r]`) while the activation keeps Q4's four-chunk stride
/// (`XQ[(4·b + jj)·2 + l]`) — the same pair of strides the row kernel's Q5K arm walks.
///
/// **Dispatch** `groups = (ceil(M/local), B/bt)`; `gl_GlobalInvocationId.x` = row, `.y` = tile, so
/// batch element `i = tile·bt + j`. **The caller zero-pads B to a multiple of `bt`** (as
/// [`coopmat_gemm_module`] pads to 16) — the kernel carries no batch guard, and a zero activation row
/// folds to zero, so the padded OUT rows are discardable. No split-K: at prefill the batch already
/// fills the machine, and split-K would need a `bt`-wide partial buffer.
pub fn gemv_dp4a_batch_module(m: u32, k: u32, local: u32, carrier: Carrier, bt: u32) -> Vec<u32> {
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    assert!(carrier.is_chart(), "DP4A is a chart carrier (Q8/Q4/Q2)");
    assert!(
        !carrier.is_lattice(),
        "the batch-tiled DP4A GEMM has no lattice arm: {} through it would dot the nibble as an \
affine Q4 code (a plausible wrong tile); the coopmat batch form carries the lattice",
        carrier.name()
    );
    // Q5_K as stored rides the batch-tiled DP4A GEMM (Orca item 708): the six-word chart with the
    // (f16 d, f16 dmin) dm pair per 32-block — the face `pack_q5_k_raw` writes and the row DP4A
    // kernel reads — so `refuse_q5_k` no longer names this kernel. The two-plane Q5/Q6 and the
    // superblock/RT forms still refuse by name: this is the PLAIN batch path the serving crate's
    // expert pool consumes.
    let q5k = carrier == Carrier::Q5K;
    assert!(bt >= 1, "batch tile must be >= 1");
    let codes_per_word = carrier.pack(); //   Q8 → 4, Q4 → 8, Q2 → 16, Q5K → 8 (the Q4 plane)
    let dots_per_word = codes_per_word / 4; // Q8 → 1, Q4/Q5K → 2, Q2 → 4
    let cpb = 32 / codes_per_word; //          NIBBLE words per 32-block (the activation's stride)
    let wpb = carrier.words_per_block(); //    W words per 32-block: Q5K → 6, the rest → cpb
    let wbits = 32 / codes_per_word; //        bits per code
    let byte_mask = 0x0101_0101u32 * ((1u32 << wbits) - 1);
    let split = dots_per_word > 1;
    let blocks = k / 32;
    let xstride = k / 4; // u32 activation words per batch row (4 int8 per word)

    let mut idc = 0u32;
    macro_rules! id {
        () => {{
            idc += 1;
            idc
        }};
    }
    let void = id!();
    let fnty = id!();
    let uint = id!();
    let sint = id!();
    let float = id!();
    let bool_t = id!();
    let uvec3 = id!();
    let vec2f = id!();
    let ptr_in_uvec3 = id!();
    let gid = id!();
    let rta_u = id!();
    let buf_u = id!();
    let ptr_sb_buf_u = id!();
    let rta_f = id!();
    let buf_f = id!();
    let ptr_sb_buf_f = id!();
    let v_w = id!();
    let v_xq = id!();
    let v_out = id!();
    let v_dm = id!();
    let v_xs = id!();
    let v_sx = id!();
    let ptr_sb_u = id!();
    let ptr_sb_f = id!();
    let ptr_fn_u = id!();
    let ptr_fn_s = id!();
    let ptr_fn_f = id!();
    let glsl = id!();
    let main = id!();

    // constants, deduped by value
    let mut const_words: Vec<u32> = Vec::new();
    let mut cvals: Vec<(u32, u32)> = Vec::new();
    let mut uconst = |v: u32| -> u32 {
        if let Some(&(_, cid)) = cvals.iter().find(|&&(val, _)| val == v) {
            return cid;
        }
        idc += 1;
        let cid = idc;
        cvals.push((v, cid));
        const_words.extend([(4 << 16) | OP_CONSTANT, uint, cid, v]);
        cid
    };
    let c_u0 = uconst(0);
    let c_u1 = uconst(1);
    let c_m = uconst(m);
    let c_blocks = uconst(blocks);
    let c_cpb = uconst(cpb);
    let c_wpb = uconst(wpb); // W words per 32-block: == cpb for the plain charts, 6 at Q5_K
                             // the Q5_K arm's constants — dead (never referenced) when !q5k, so the other carriers' modules
                             // keep their bytes
    let (
        c_q5k_3f,
        c_q5k_4,
        c_q5k_5,
        c_q5k_8,
        c_q5k_55,
        c_q5k_33,
        c_q5k_f,
        c_q5k_spread,
        c_q5k_himask,
        c_two,
    ) = if q5k {
        (
            uconst(0x3f),
            uconst(4),
            uconst(5),
            uconst(8),
            uconst(0x55),
            uconst(0x33),
            uconst(0xf),
            uconst(0x0204_0810),
            uconst(0x1010_1010),
            uconst(2),
        )
    } else {
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    };
    let c_dots = uconst(dots_per_word);
    let c_mask = uconst(byte_mask);
    let c_xstride = uconst(xstride);
    let c_bt = uconst(bt);
    let shifts: Vec<u32> = (1..dots_per_word).map(|l| uconst(wbits * l)).collect();
    let c_jf: Vec<u32> = (0..bt).map(|j| uconst(j)).collect();
    let f32_0 = id!();
    const_words.extend([(4 << 16) | OP_CONSTANT, float, f32_0, 0f32.to_bits()]);
    let sint_0 = id!();
    const_words.extend([(4 << 16) | OP_CONSTANT, sint, sint_0, 0]);

    // body ids
    let b_entry = id!();
    let b_then = id!();
    let b_endif = id!();
    let b_ohdr = id!();
    let b_ochk = id!();
    let b_obody = id!();
    let b_ocont = id!();
    let b_omerge = id!();
    let b_ihdr = id!();
    let b_ichk = id!();
    let b_ibody = id!();
    let b_icont = id!();
    let b_imerge = id!();
    let cvar = id!();
    let jvar = id!();
    let acc: Vec<u32> = (0..bt).map(|_| id!()).collect();
    let accq: Vec<u32> = (0..bt).map(|_| id!()).collect();
    // the Q5_K block face's ids — allocated ONLY at q5k (the ids are a running counter: an
    // unconditional allocation would shift every later id and move the other carriers' modules)
    let (hw, sw, sc, scs, mt, mm, mf) = if q5k {
        (id!(), id!(), id!(), id!(), id!(), id!(), id!())
    } else {
        (0, 0, 0, 0, 0, 0, 0)
    };

    let mut w: Vec<u32> = Vec::new();
    let mut body: Vec<u32> = Vec::new();
    // every instruction after the constant block allocates its ids lazily, so `bound` is only known
    // once the body is emitted — build the body first, then the header.
    macro_rules! e {
        ($($x:expr),* $(,)?) => { body.extend([$($x),*]) };
    }

    e!((2 << 16) | OP_LABEL, b_entry);
    e!((4 << 16) | OP_VARIABLE, ptr_fn_u, cvar, SC_FUNCTION);
    e!((4 << 16) | OP_VARIABLE, ptr_fn_u, jvar, SC_FUNCTION);
    for a in &acc {
        e!((4 << 16) | OP_VARIABLE, ptr_fn_f, *a, SC_FUNCTION);
    }
    for a in &accq {
        e!((4 << 16) | OP_VARIABLE, ptr_fn_s, *a, SC_FUNCTION);
    }
    let gidv = id!();
    let r = id!();
    let tile = id!();
    e!((4 << 16) | OP_LOAD, uvec3, gidv, gid);
    e!((5 << 16) | OP_COMPOSITE_EXTRACT, uint, r, gidv, 0);
    e!((5 << 16) | OP_COMPOSITE_EXTRACT, uint, tile, gidv, 1);
    let in_range = id!();
    e!((5 << 16) | OP_ULESS_THAN, bool_t, in_range, r, c_m);
    e!((3 << 16) | OP_SELECTION_MERGE, b_endif, 0);
    e!((4 << 16) | OP_BRANCH_CONDITIONAL, in_range, b_then, b_endif);
    e!((2 << 16) | OP_LABEL, b_then);
    // per-lane bases: i = tile·bt + j
    let i0 = id!();
    e!((5 << 16) | OP_IMUL, uint, i0, tile, c_bt);
    let (mut xbase, mut sbase, mut obase) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..bt as usize {
        let ij = if j == 0 {
            i0
        } else {
            let t = id!();
            e!((5 << 16) | OP_IADD, uint, t, i0, c_jf[j]);
            t
        };
        let xb = id!();
        e!((5 << 16) | OP_IMUL, uint, xb, ij, c_xstride);
        xbase.push(xb);
        let sb = id!();
        e!((5 << 16) | OP_IMUL, uint, sb, ij, c_blocks);
        sbase.push(sb);
        let ob1 = id!();
        let ob = id!();
        e!((5 << 16) | OP_IMUL, uint, ob1, ij, c_m);
        e!((5 << 16) | OP_IADD, uint, ob, ob1, r);
        obase.push(ob);
        e!((3 << 16) | OP_STORE, acc[j], f32_0);
    }
    e!((3 << 16) | OP_STORE, cvar, c_u0);
    e!((2 << 16) | OP_BRANCH, b_ohdr);
    // ── outer loop over 32-blocks ──
    e!((2 << 16) | OP_LABEL, b_ohdr);
    e!((4 << 16) | OP_LOOP_MERGE, b_omerge, b_ocont, 0);
    e!((2 << 16) | OP_BRANCH, b_ochk);
    e!((2 << 16) | OP_LABEL, b_ochk);
    let ochk_c = id!();
    let ocond = id!();
    e!((4 << 16) | OP_LOAD, uint, ochk_c, cvar);
    e!((5 << 16) | OP_ULESS_THAN, bool_t, ocond, ochk_c, c_blocks);
    e!((4 << 16) | OP_BRANCH_CONDITIONAL, ocond, b_obody, b_omerge);
    e!((2 << 16) | OP_LABEL, b_obody);
    let bb = id!();
    e!((4 << 16) | OP_LOAD, uint, bb, cvar);
    // the block's dm — ONE f16-packed word, shared by every column in the tile: `(d, lo)` for
    // the plain charts, the K-quant `(d, dmin)` pair at Q5_K (pack_q5_k_raw writes it per
    // 32-block, the super-block's pair replicated)
    let dm1 = id!();
    let dm2 = id!();
    let pd = id!();
    let dmw = id!();
    let dmunp = id!();
    let dv = id!();
    let mv = id!();
    e!((5 << 16) | OP_IMUL, uint, dm1, bb, c_m);
    e!((5 << 16) | OP_IADD, uint, dm2, dm1, r);
    e!((6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, pd, v_dm, c_u0, dm2);
    e!((4 << 16) | OP_LOAD, uint, dmw, pd);
    e!((6 << 16) | OP_EXT_INST, vec2f, dmunp, glsl, 62, dmw); // UnpackHalf2x16
    e!((5 << 16) | OP_COMPOSITE_EXTRACT, float, dv, dmunp, 0);
    e!((5 << 16) | OP_COMPOSITE_EXTRACT, float, mv, dmunp, 1);
    if q5k {
        // ── the Q5_K face (Orca item 708): the block's fifth-bit word at `W[(wpb·b + 4)·M + r]`
        // and its `(sc, m)` scale word at `W[(wpb·b + 5)·M + r]`, read ONCE per block beside the
        // dm pair — the row kernel's Q5K block prelude, so the batch shares the same two loads
        // across every column of the tile. `sc` joins the integer sum in the ring as SINT (0..63
        // bitcasts to its own value); `m` converts to f32 for the intercept `−(dmin·m)`, exact
        // (an f16 times a six-bit integer).
        let (wb, i4, i5, w4, w5, w4r, w5r, ph, ps) = (
            id!(),
            id!(),
            id!(),
            id!(),
            id!(),
            id!(),
            id!(),
            id!(),
            id!(),
        );
        e!((5 << 16) | OP_IMUL, uint, wb, bb, c_wpb);
        e!((5 << 16) | OP_IADD, uint, i4, wb, c_q5k_4);
        e!((5 << 16) | OP_IADD, uint, i5, wb, c_q5k_5);
        e!((5 << 16) | OP_IMUL, uint, w4, i4, c_m);
        e!((5 << 16) | OP_IMUL, uint, w5, i5, c_m);
        e!((5 << 16) | OP_IADD, uint, w4r, w4, r);
        e!((5 << 16) | OP_IADD, uint, w5r, w5, r);
        e!((6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, ph, v_w, c_u0, w4r);
        e!((4 << 16) | OP_LOAD, uint, hw, ph);
        e!((6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, ps, v_w, c_u0, w5r);
        e!((4 << 16) | OP_LOAD, uint, sw, ps);
        e!((5 << 16) | OP_BITWISE_AND, uint, sc, sw, c_q5k_3f);
        e!((4 << 16) | OP_BITCAST, sint, scs, sc);
        e!((5 << 16) | OP_SHIFT_RIGHT_LOGICAL, uint, mt, sw, c_q5k_8);
        e!((5 << 16) | OP_BITWISE_AND, uint, mm, mt, c_q5k_3f);
        e!((4 << 16) | OP_CONVERT_U_TO_F, float, mf, mm);
    }
    for a in &accq {
        e!((3 << 16) | OP_STORE, *a, sint_0);
    }
    e!((3 << 16) | OP_STORE, jvar, c_u0);
    e!((2 << 16) | OP_BRANCH, b_ihdr);
    // ── inner loop: cpb weight words per block; each word feeds bt·dots_per_word DP4As ──
    e!((2 << 16) | OP_LABEL, b_ihdr);
    e!((4 << 16) | OP_LOOP_MERGE, b_imerge, b_icont, 0);
    e!((2 << 16) | OP_BRANCH, b_ichk);
    e!((2 << 16) | OP_LABEL, b_ichk);
    let jj = id!();
    let icond = id!();
    e!((4 << 16) | OP_LOAD, uint, jj, jvar);
    e!((5 << 16) | OP_ULESS_THAN, bool_t, icond, jj, c_cpb);
    e!((4 << 16) | OP_BRANCH_CONDITIONAL, icond, b_ibody, b_imerge);
    e!((2 << 16) | OP_LABEL, b_ibody);
    let cbase = id!();
    let cc = id!();
    // the weight chunk `jj` of block `b` sits at `(wpb·b + jj)·M + r` — six words a block at
    // Q5_K (four nibble words, the fifth-bit word, the scale word), `cpb` words for the rest
    e!((5 << 16) | OP_IMUL, uint, cbase, bb, c_wpb);
    e!((5 << 16) | OP_IADD, uint, cc, cbase, jj);
    let widx1 = id!();
    let widx = id!();
    let pw = id!();
    let wword = id!();
    e!((5 << 16) | OP_IMUL, uint, widx1, cc, c_m);
    e!((5 << 16) | OP_IADD, uint, widx, widx1, r);
    e!((6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, pw, v_w, c_u0, widx);
    e!((4 << 16) | OP_LOAD, uint, wword, pw);
    // Q5_K: the ACTIVATION keeps Q4's four-chunk stride (`(4·b + jj)·dpw`) while the weight words
    // sit at the six-word stride above — the row kernel's Q5K_CA/Q5K_CJ pair, term for term
    let c_act = if q5k {
        let t = id!();
        let t2 = id!();
        e!((5 << 16) | OP_IMUL, uint, t, bb, c_cpb); // 4·bb (cpb == 4 at Q5_K)
        e!((5 << 16) | OP_IADD, uint, t2, t, jj);
        t2
    } else {
        cc
    };
    let cdots = if split {
        let t = id!();
        e!((5 << 16) | OP_IMUL, uint, t, c_act, c_dots);
        t
    } else {
        c_act
    };
    // phase l: the codes at bit offset wbits·l, one per byte. THE WEIGHT WORD IS LOADED ONCE and
    // every phase/column below reuses it — that reuse is the whole kernel.
    let mut xq_cur = cdots;
    for l in 0..dots_per_word {
        let xoff = if l == 0 {
            xq_cur
        } else {
            let t = id!();
            e!((5 << 16) | OP_IADD, uint, t, xq_cur, c_u1);
            xq_cur = t;
            t
        };
        let src = if !split {
            wword
        } else if l == 0 {
            let t = id!();
            e!((5 << 16) | OP_BITWISE_AND, uint, t, wword, c_mask);
            t
        } else {
            let sh = id!();
            let t = id!();
            e!(
                (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                uint,
                sh,
                wword,
                shifts[(l - 1) as usize]
            );
            e!((5 << 16) | OP_BITWISE_AND, uint, t, sh, c_mask);
            t
        };
        // Q5_K: the nibble phase l dots codes 8·jj + 2i + l (the Q4 deinterleave), so its four
        // fifth bits are bits 8·jj + {2i + l} of the block's high word, not four contiguous ones.
        // Take that byte, keep the even bits, compress the four to 0..3, then
        // `· 0x0204_0810 & 0x1010_1010` puts bit i at bit 4 of byte lane i beside the phase's
        // low nibbles — the row kernel's Q5K arm, verbatim. THE HIGH WORD IS LOADED ONCE per
        // block and every phase/column below reuses it, exactly as the weight word is reused.
        let src = if q5k {
            let q8v = id!();
            let (c0, c1, c2, c3, c4, c5, c6, c7, t8, t9, t10) = (
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
            );
            e!((5 << 16) | OP_IMUL, uint, q8v, jj, c_q5k_8); // 8·jj
            let sh = if l == 0 {
                q8v
            } else {
                let t = id!();
                e!((5 << 16) | OP_IADD, uint, t, q8v, c_u1); // + 1: the odd bits
                t
            };
            e!((5 << 16) | OP_SHIFT_RIGHT_LOGICAL, uint, c0, hw, sh);
            e!((5 << 16) | OP_BITWISE_AND, uint, c1, c0, c_q5k_55);
            e!((5 << 16) | OP_SHIFT_RIGHT_LOGICAL, uint, c2, c1, c_u1);
            e!((5 << 16) | OP_BITWISE_OR, uint, c3, c1, c2);
            e!((5 << 16) | OP_BITWISE_AND, uint, c4, c3, c_q5k_33);
            e!((5 << 16) | OP_SHIFT_RIGHT_LOGICAL, uint, c5, c4, c_two);
            e!((5 << 16) | OP_BITWISE_OR, uint, c6, c4, c5);
            e!((5 << 16) | OP_BITWISE_AND, uint, c7, c6, c_q5k_f);
            e!((5 << 16) | OP_IMUL, uint, t8, c7, c_q5k_spread);
            e!((5 << 16) | OP_BITWISE_AND, uint, t9, t8, c_q5k_himask);
            e!((5 << 16) | OP_BITWISE_OR, uint, t10, src, t9);
            t10
        } else {
            src
        };
        for j in 0..bt as usize {
            let xi = id!();
            let px = id!();
            let xw = id!();
            let dot = id!();
            let a0 = id!();
            let a1 = id!();
            e!((5 << 16) | OP_IADD, uint, xi, xbase[j], xoff);
            e!((6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, px, v_xq, c_u0, xi);
            e!((4 << 16) | OP_LOAD, uint, xw, px);
            e!((6 << 16) | OP_SUDOT, sint, dot, xw, src, PACKED_VEC_4X8);
            e!((4 << 16) | OP_LOAD, sint, a0, accq[j]);
            e!((5 << 16) | OP_IADD, sint, a1, a0, dot);
            e!((3 << 16) | OP_STORE, accq[j], a1);
        }
    }
    e!((2 << 16) | OP_BRANCH, b_icont);
    e!((2 << 16) | OP_LABEL, b_icont);
    let j2 = id!();
    let jn = id!();
    e!((4 << 16) | OP_LOAD, uint, j2, jvar);
    e!((5 << 16) | OP_IADD, uint, jn, j2, c_u1);
    e!((3 << 16) | OP_STORE, jvar, jn);
    e!((2 << 16) | OP_BRANCH, b_ihdr);
    // ── block epilogue, per column: acc_j += d·float(Σqx_j)·sx[i_j,b] + lo·XS[i_j,b] —
    // at Q5_K: acc_j += d·sx·float(Σqx_j·sc) − (dmin·m)·XS[i_j,b], the row kernel's epilogue ──
    e!((2 << 16) | OP_LABEL, b_imerge);
    for j in 0..bt as usize {
        let (pxs, xsv, psx, sxv) = (id!(), id!(), id!(), id!());
        let idx = id!();
        e!((5 << 16) | OP_IADD, uint, idx, sbase[j], bb);
        e!((6 << 16) | OP_ACCESS_CHAIN, ptr_sb_f, pxs, v_xs, c_u0, idx);
        e!((4 << 16) | OP_LOAD, float, xsv, pxs);
        e!((6 << 16) | OP_ACCESS_CHAIN, ptr_sb_f, psx, v_sx, c_u0, idx);
        e!((4 << 16) | OP_LOAD, float, sxv, psx);
        let (qs, qf, dq, dqs, mxs, sum2, ab0, ab1) =
            (id!(), id!(), id!(), id!(), id!(), id!(), id!(), id!());
        e!((4 << 16) | OP_LOAD, sint, qs, accq[j]);
        // Q5_K: the six-bit scale joins the integer sum in the integer ring FIRST —
        // |Σ q·xq·sc| ≤ 32·31·127·63 < 2^23, so the conversion is exact — then
        // `acc_j += d·sx·float(that) − (dmin·m)·xs`: the Q6_K slope and the Q4_K intercept,
        // both from the stored fields (the row kernel's Q5K epilogue, term for term)
        let qf_src = if q5k {
            let accs = id!();
            e!((5 << 16) | OP_IMUL, sint, accs, qs, scs);
            accs
        } else {
            qs
        };
        e!((4 << 16) | OP_CONVERT_S_TO_F, float, qf, qf_src);
        e!((5 << 16) | OP_FMUL, float, dq, dv, qf);
        e!((5 << 16) | OP_FMUL, float, dqs, dq, sxv);
        // the intercept: `lo·xs` for the plain charts; at Q5_K `−(dmin·m)·xs` (OpFNeg — `dmin·m`
        // is an exact f32, an f16 times a six-bit integer)
        if q5k {
            let (mp, mn) = (id!(), id!());
            e!((5 << 16) | OP_FMUL, float, mp, mv, mf); // dmin·m, exact
            e!((4 << 16) | OP_FNEG, float, mn, mp);
            e!((5 << 16) | OP_FMUL, float, mxs, mn, xsv);
        } else {
            e!((5 << 16) | OP_FMUL, float, mxs, mv, xsv);
        }
        e!((5 << 16) | OP_FADD, float, sum2, dqs, mxs);
        e!((4 << 16) | OP_LOAD, float, ab0, acc[j]);
        e!((5 << 16) | OP_FADD, float, ab1, ab0, sum2);
        e!((3 << 16) | OP_STORE, acc[j], ab1);
    }
    e!((2 << 16) | OP_BRANCH, b_ocont);
    e!((2 << 16) | OP_LABEL, b_ocont);
    let ctr2 = id!();
    let ctrn = id!();
    e!((4 << 16) | OP_LOAD, uint, ctr2, cvar);
    e!((5 << 16) | OP_IADD, uint, ctrn, ctr2, c_u1);
    e!((3 << 16) | OP_STORE, cvar, ctrn);
    e!((2 << 16) | OP_BRANCH, b_ohdr);
    e!((2 << 16) | OP_LABEL, b_omerge);
    for j in 0..bt as usize {
        let accf = id!();
        let pout = id!();
        e!((4 << 16) | OP_LOAD, float, accf, acc[j]);
        e!(
            (6 << 16) | OP_ACCESS_CHAIN,
            ptr_sb_f,
            pout,
            v_out,
            c_u0,
            obase[j]
        );
        e!((3 << 16) | OP_STORE, pout, accf);
    }
    e!((2 << 16) | OP_BRANCH, b_endif);
    e!((2 << 16) | OP_LABEL, b_endif);
    e!((1 << 16) | OP_RETURN);

    let bound = idc + 1;
    w.extend([SPV_MAGIC, SPV_VERSION_1_3, 0, bound, 0]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_PRODUCT]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_INPUT_4X8_PACKED]);
    let ext = lit_string("SPV_KHR_integer_dot_product");
    w.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
    w.extend(&ext);
    let g = lit_string("GLSL.std.450");
    w.push(((2 + g.len() as u32) << 16) | OP_EXT_INST_IMPORT);
    w.push(glsl);
    w.extend(&g);
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let mn = lit_string("main");
    w.push(((3 + mn.len() as u32 + 1) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, main]);
    w.extend(&mn);
    w.push(gid);
    w.extend([
        (6 << 16) | OP_EXECUTION_MODE,
        main,
        MODE_LOCAL_SIZE,
        local,
        1,
        1,
    ]);
    w.extend([
        (4 << 16) | OP_DECORATE,
        gid,
        DEC_BUILT_IN,
        BUILTIN_GLOBAL_INVOCATION_ID,
    ]);
    w.extend([(4 << 16) | OP_DECORATE, rta_u, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, buf_u, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, buf_u, 0, DEC_OFFSET, 0]);
    w.extend([(4 << 16) | OP_DECORATE, rta_f, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, buf_f, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, buf_f, 0, DEC_OFFSET, 0]);
    for (var, binding) in [
        (v_w, 0u32),
        (v_xq, 1),
        (v_out, 2),
        (v_dm, 3),
        (v_xs, 4),
        (v_sx, 5),
    ] {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    w.extend([(2 << 16) | OP_TYPE_VOID, void]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, fnty, void]);
    w.extend([(4 << 16) | OP_TYPE_INT, uint, 32, 0]);
    w.extend([(4 << 16) | OP_TYPE_INT, sint, 32, 1]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, float, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, bool_t]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, uvec3, uint, 3]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, vec2f, float, 2]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_in_uvec3, SC_INPUT, uvec3]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_in_uvec3, gid, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, rta_u, uint]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, buf_u, rta_u]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_buf_u,
        SC_STORAGE_BUFFER,
        buf_u,
    ]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, rta_f, float]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, buf_f, rta_f]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_buf_f,
        SC_STORAGE_BUFFER,
        buf_f,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_u,
        v_w,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_u,
        v_xq,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_f,
        v_out,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_u,
        v_dm,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_f,
        v_xs,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_f,
        v_sx,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_u,
        SC_STORAGE_BUFFER,
        uint,
    ]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_f,
        SC_STORAGE_BUFFER,
        float,
    ]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_fn_u, SC_FUNCTION, uint]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_fn_s, SC_FUNCTION, sint]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_fn_f, SC_FUNCTION, float]);
    w.extend(&const_words);
    w.extend([(5 << 16) | OP_FUNCTION, void, main, 0, fnty]);
    w.extend(&body);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The batch-tiled integer-dot GEMM as bytes.
pub fn gemv_dp4a_batch_bytes(m: u32, k: u32, local: u32, carrier: Carrier, bt: u32) -> Vec<u8> {
    gemv_dp4a_batch_module(m, k, local, carrier, bt)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// **The DP4A roofline probe — measure the instruction's own ceiling, do not infer it.**
///
/// The published arithmetic for a 5080 (10752 lanes × 2.6 GHz × 4 MACs × 2 ops = 223.6 TOPS)
/// assumes every shader lane retires one `IDP4A` per clock. That assumption is exactly what a
/// consumer part is most likely to break (on Ampere/Ada only HALF the "CUDA cores" carry the INT
/// datapath, which would halve it), so the number is measured here, not quoted: a kernel with NO
/// memory in its loop that does nothing but `OpSUDot`.
///
/// Anti-elision, and it took two tries. The `b` operands come from the buffer (unknown at compile
/// time) and the 2 `a` operands advance every iteration, so no dot is loop-invariant and none can be
/// hoisted. The subtler hole is CSE: the first cut reused 8 `b`s across all `unroll` slots as
/// `b[u % 8]`, so at `unroll = 64` each accumulator saw the SAME expression eight times, the driver
/// folded them, and the loop time did not move between `unroll` 16 and 64 — reporting 861 TOPS,
/// 385% of a ceiling that is supposed to be 223.6. A microbenchmark that beats the speed of light
/// is measuring the compiler, not the machine. So there is now **one distinct `b` per unroll slot**
/// (`nb = unroll` operands loaded from the buffer) and every dot in the body is a distinct
/// expression. The 8 accumulators give the dependent chain 8-way ILP. Body cost is `unroll` dots +
/// 2 advances + ~3 loop ops, so the measured rate is a LOWER bound on the ceiling by
/// `unroll/(unroll+5)`.
///
/// Bindings: 0 = params (`[iters, a0, a1, b0..b_{unroll−1}]`), 1 = out (one u32 per invocation, the
/// xor of the accumulators — the sink that keeps every dot live). Dispatch `(threads/local, 1)`.
pub fn dp4a_roofline_module(local: u32, unroll: u32) -> Vec<u32> {
    assert!(
        unroll % 8 == 0,
        "unroll is a multiple of the 8 accumulators"
    );
    let mut idc = 0u32;
    macro_rules! id {
        () => {{
            idc += 1;
            idc
        }};
    }
    let (void, fnty, uint, sint, bool_t, uvec3) = (id!(), id!(), id!(), id!(), id!(), id!());
    let (ptr_in_uvec3, gid) = (id!(), id!());
    let (rta_u, buf_u, ptr_sb_buf_u, v_in, v_out, ptr_sb_u, ptr_fn_u, ptr_fn_s, main) = (
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
    );

    let mut const_words: Vec<u32> = Vec::new();
    let mut cvals: Vec<(u32, u32)> = Vec::new();
    let mut uconst = |v: u32| -> u32 {
        if let Some(&(_, cid)) = cvals.iter().find(|&&(val, _)| val == v) {
            return cid;
        }
        idc += 1;
        let cid = idc;
        cvals.push((v, cid));
        const_words.extend([(4 << 16) | OP_CONSTANT, uint, cid, v]);
        cid
    };
    // params[0] = iters, params[1..3] = the two advancing `a`s, params[3..3+unroll] = the `b`s
    let c_u: Vec<u32> = (0..unroll + 4).map(&mut uconst).collect();
    let sint_0 = id!();
    const_words.extend([(4 << 16) | OP_CONSTANT, sint, sint_0, 0]);

    let (b_entry, b_hdr, b_chk, b_body, b_cont, b_merge) =
        (id!(), id!(), id!(), id!(), id!(), id!());
    let tvar = id!();
    let avar: Vec<u32> = (0..2).map(|_| id!()).collect();
    let acc: Vec<u32> = (0..8).map(|_| id!()).collect();

    let mut body: Vec<u32> = Vec::new();
    macro_rules! e {
        ($($x:expr),* $(,)?) => { body.extend([$($x),*]) };
    }
    e!((2 << 16) | OP_LABEL, b_entry);
    e!((4 << 16) | OP_VARIABLE, ptr_fn_u, tvar, SC_FUNCTION);
    for v in avar.iter().chain(acc.iter()) {
        e!(
            (4 << 16) | OP_VARIABLE,
            if acc.contains(v) { ptr_fn_s } else { ptr_fn_u },
            *v,
            SC_FUNCTION
        );
    }
    let (gidv, lane) = (id!(), id!());
    e!((4 << 16) | OP_LOAD, uvec3, gidv, gid);
    e!((5 << 16) | OP_COMPOSITE_EXTRACT, uint, lane, gidv, 0);
    let ld = |body: &mut Vec<u32>, idc: &mut u32, i: u32| -> u32 {
        *idc += 1;
        let p = *idc;
        *idc += 1;
        let v = *idc;
        body.extend([(6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, p, v_in, c_u[0], i]);
        body.extend([(4 << 16) | OP_LOAD, uint, v, p]);
        v
    };
    let n = ld(&mut body, &mut idc, c_u[0]);
    // one distinct b per unroll slot — the CSE hole the first cut fell into
    let bv: Vec<u32> = (0..unroll as usize)
        .map(|i| ld(&mut body, &mut idc, c_u[3 + i]))
        .collect();
    for (i, av) in avar.iter().enumerate() {
        let raw = ld(&mut body, &mut idc, c_u[1 + i]);
        let s = id!();
        e!((5 << 16) | OP_IADD, uint, s, raw, lane);
        e!((3 << 16) | OP_STORE, *av, s);
    }
    for a in &acc {
        e!((3 << 16) | OP_STORE, *a, sint_0);
    }
    e!((3 << 16) | OP_STORE, tvar, c_u[0]);
    e!((2 << 16) | OP_BRANCH, b_hdr);
    e!((2 << 16) | OP_LABEL, b_hdr);
    e!((4 << 16) | OP_LOOP_MERGE, b_merge, b_cont, 0);
    e!((2 << 16) | OP_BRANCH, b_chk);
    e!((2 << 16) | OP_LABEL, b_chk);
    let (tv, cond) = (id!(), id!());
    e!((4 << 16) | OP_LOAD, uint, tv, tvar);
    e!((5 << 16) | OP_ULESS_THAN, bool_t, cond, tv, n);
    e!((4 << 16) | OP_BRANCH_CONDITIONAL, cond, b_body, b_merge);
    e!((2 << 16) | OP_LABEL, b_body);
    let acur: Vec<u32> = avar
        .iter()
        .map(|v| {
            let t = id!();
            e!((4 << 16) | OP_LOAD, uint, t, *v);
            t
        })
        .collect();
    for u in 0..unroll as usize {
        let (dot, a0, a1) = (id!(), id!(), id!());
        e!(
            (6 << 16) | OP_SUDOT,
            sint,
            dot,
            acur[u % 2],
            bv[u],
            PACKED_VEC_4X8
        );
        e!((4 << 16) | OP_LOAD, sint, a0, acc[u % 8]);
        e!((5 << 16) | OP_IADD, sint, a1, a0, dot);
        e!((3 << 16) | OP_STORE, acc[u % 8], a1);
    }
    for (i, v) in avar.iter().enumerate() {
        let t = id!();
        e!((5 << 16) | OP_IADD, uint, t, acur[i], c_u[1 + 2 * i]);
        e!((3 << 16) | OP_STORE, *v, t);
    }
    e!((2 << 16) | OP_BRANCH, b_cont);
    e!((2 << 16) | OP_LABEL, b_cont);
    let (t2, tn) = (id!(), id!());
    e!((4 << 16) | OP_LOAD, uint, t2, tvar);
    e!((5 << 16) | OP_IADD, uint, tn, t2, c_u[1]);
    e!((3 << 16) | OP_STORE, tvar, tn);
    e!((2 << 16) | OP_BRANCH, b_hdr);
    e!((2 << 16) | OP_LABEL, b_merge);
    let mut x = {
        let t = id!();
        e!((4 << 16) | OP_LOAD, sint, t, acc[0]);
        t
    };
    for a in &acc[1..] {
        let (t, n2) = (id!(), id!());
        e!((4 << 16) | OP_LOAD, sint, t, *a);
        e!((5 << 16) | OP_BITWISE_XOR, sint, n2, x, t);
        x = n2;
    }
    let (xu, pout) = (id!(), id!());
    e!((4 << 16) | OP_BITCAST, uint, xu, x);
    e!(
        (6 << 16) | OP_ACCESS_CHAIN,
        ptr_sb_u,
        pout,
        v_out,
        c_u[0],
        lane
    );
    e!((3 << 16) | OP_STORE, pout, xu);
    e!((1 << 16) | OP_RETURN);

    let bound = idc + 1;
    let mut w: Vec<u32> = Vec::new();
    w.extend([SPV_MAGIC, SPV_VERSION_1_3, 0, bound, 0]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_PRODUCT]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_INPUT_4X8_PACKED]);
    let ext = lit_string("SPV_KHR_integer_dot_product");
    w.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
    w.extend(&ext);
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let mn = lit_string("main");
    w.push(((3 + mn.len() as u32 + 1) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, main]);
    w.extend(&mn);
    w.push(gid);
    w.extend([
        (6 << 16) | OP_EXECUTION_MODE,
        main,
        MODE_LOCAL_SIZE,
        local,
        1,
        1,
    ]);
    w.extend([
        (4 << 16) | OP_DECORATE,
        gid,
        DEC_BUILT_IN,
        BUILTIN_GLOBAL_INVOCATION_ID,
    ]);
    w.extend([(4 << 16) | OP_DECORATE, rta_u, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, buf_u, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, buf_u, 0, DEC_OFFSET, 0]);
    for (var, binding) in [(v_in, 0u32), (v_out, 1)] {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    w.extend([(2 << 16) | OP_TYPE_VOID, void]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, fnty, void]);
    w.extend([(4 << 16) | OP_TYPE_INT, uint, 32, 0]);
    w.extend([(4 << 16) | OP_TYPE_INT, sint, 32, 1]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, bool_t]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, uvec3, uint, 3]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_in_uvec3, SC_INPUT, uvec3]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_in_uvec3, gid, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, rta_u, uint]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, buf_u, rta_u]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_buf_u,
        SC_STORAGE_BUFFER,
        buf_u,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_u,
        v_in,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_u,
        v_out,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_u,
        SC_STORAGE_BUFFER,
        uint,
    ]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_fn_u, SC_FUNCTION, uint]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_fn_s, SC_FUNCTION, sint]);
    w.extend(&const_words);
    w.extend([(5 << 16) | OP_FUNCTION, void, main, 0, fnty]);
    w.extend(&body);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The DP4A roofline probe as bytes.
pub fn dp4a_roofline_bytes(local: u32, unroll: u32) -> Vec<u8> {
    dp4a_roofline_module(local, unroll)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

pub fn gemv_dp4a_pq2_module(m: u32, k: u32, local: u32) -> Vec<u32> {
    assert!(
        k % 128 == 0,
        "PQ2_0 scale groups are 128 weights: k % 128 == 0"
    );
    assert!(m >= 1, "m must be at least 1");
    assert!(local >= 1, "local must be at least 1");
    let mut g = Pg::new(m, k);
    g.emit();
    g.finish(local)
}

pub fn gemv_dp4a_pq2_bytes(m: u32, k: u32, local: u32) -> Vec<u8> {
    gemv_dp4a_pq2_module(m, k, local)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// The emitter of [`gemv_dp4a_pq2_module`]: the three sections of the logical layout plus the
/// function-scope variables spliced at the head of the entry block.
struct Pg {
    deco: Vec<u32>,
    tycon: Vec<u32>,
    fvars: Vec<u32>,
    body: Vec<u32>,
    next: u32,
    void: u32,
    fnty: u32,
    bool_t: u32,
    uint: u32,
    sint: u32,
    float: u32,
    vec2f: u32,
    uvec3: u32,
    ptr_in: u32,
    ptr_buf_u: u32,
    ptr_buf_f: u32,
    ptr_sb_u: u32,
    ptr_sb_f: u32,
    ptr_fn_u: u32,
    ptr_fn_s: u32,
    ptr_fn_f: u32,
    gid: u32,
    main: u32,
    w: u32,
    xq: u32,
    out: u32,
    dm: u32,
    xs: u32,
    sx: u32,
    glsl: u32,
    cvar: u32,
    jvar: u32,
    sbvar: u32,
    accq: u32,
    accv: u32,
    dqv: u32,
    xsv: u32,
    c_u0: u32,
    c_u1: u32,
    c_u2: u32,
    c_u4: u32,
    c_u8: u32,
    c_m: u32,
    c_groups: u32,
    c_mrow: u32,
    c_nibmask: u32,
    c_sh2: u32,
    c_sh4: u32,
    c_sh6: u32,
    c_f0: u32,
    c_s0: u32,
    // ── the dials' types and constants (Orca item 749; zero when the default kernel is emitted) ──
    /// the code word's element type (`uint`, or `uvec2` / `uvec4` spanning the rows)
    w_elem: u32,
    /// the activation word's element type (`uint`, or `uvec4`)
    xq_elem: u32,
    /// the `uvec4` type (the activation word-vector, also the staged form)
    uvec4: u32,
    ptr_sb_w: u32,
    ptr_sb_x: u32,
    /// `LocalInvocationIndex` input variable (the segment / staging lane); 0 when unused
    lid: u32,
    /// the K-split reduction array `float[local·rows·tokens]` in Workgroup memory; 0 when unused
    sh_acc: u32,
    ptr_wg_f: u32,
    /// the staged activation chart (`shared`): `XQ` words as `uint`/`uvec4`, `XS`, `SX`; 0 when unused
    sh_xq: u32,
    sh_xs: u32,
    sh_sx: u32,
    ptr_wg_u: u32,
    ptr_wg_x: u32,
    c_local: u32,
    c_rows: u32,
    c_split: u32,
    c_tokens: u32,
    c_blocks: u32,
    c_kq: u32,
    c_k16: u32,
    c_mr: u32,
    c_per: u32,
}

impl Pg {
    fn new(m: u32, k: u32) -> Pg {
        Pg::new_with(m, k, 1, false)
    }

    /// [`Pg::new`] with the code and activation word types the dials read (Orca item 749).
    fn new_with(m: u32, k: u32, rows: u32, xq_vec: bool) -> Pg {
        let mut g = Pg {
            deco: Vec::new(),
            tycon: Vec::new(),
            fvars: Vec::new(),
            body: Vec::new(),
            next: 1,
            void: 0,
            fnty: 0,
            bool_t: 0,
            uint: 0,
            sint: 0,
            float: 0,
            vec2f: 0,
            uvec3: 0,
            ptr_in: 0,
            ptr_buf_u: 0,
            ptr_buf_f: 0,
            ptr_sb_u: 0,
            ptr_sb_f: 0,
            ptr_fn_u: 0,
            ptr_fn_s: 0,
            ptr_fn_f: 0,
            gid: 0,
            main: 0,
            w: 0,
            xq: 0,
            out: 0,
            dm: 0,
            xs: 0,
            sx: 0,
            glsl: 0,
            cvar: 0,
            jvar: 0,
            sbvar: 0,
            accq: 0,
            accv: 0,
            dqv: 0,
            xsv: 0,
            c_u0: 0,
            c_u1: 0,
            c_u2: 0,
            c_u4: 0,
            c_u8: 0,
            c_m: 0,
            c_groups: 0,
            c_mrow: 0,
            c_nibmask: 0,
            c_sh2: 0,
            c_sh4: 0,
            c_sh6: 0,
            c_f0: 0,
            c_s0: 0,
            w_elem: 0,
            xq_elem: 0,
            uvec4: 0,
            ptr_sb_w: 0,
            ptr_sb_x: 0,
            lid: 0,
            sh_acc: 0,
            ptr_wg_f: 0,
            sh_xq: 0,
            sh_xs: 0,
            sh_sx: 0,
            ptr_wg_u: 0,
            ptr_wg_x: 0,
            c_local: 0,
            c_rows: 0,
            c_split: 0,
            c_tokens: 0,
            c_blocks: 0,
            c_kq: 0,
            c_k16: 0,
            c_mr: 0,
            c_per: 0,
        };
        g.declare_types(rows, xq_vec);
        g.c_u0 = g.const_u32(0);
        g.c_u1 = g.const_u32(1);
        g.c_u2 = g.const_u32(PQ2_WORDS_PER_SUBBLOCK);
        g.c_u4 = g.const_u32(PQ2_SUBBLOCKS);
        g.c_u8 = g.const_u32(PQ2_WORDS_PER_GROUP);
        g.c_m = g.const_u32(m);
        g.c_groups = g.const_u32(k / 128);
        g.c_mrow = g.const_u32((m + 1) / 2);
        g.c_nibmask = g.const_u32(0x0303_0303);
        g.c_sh2 = g.const_u32(2);
        g.c_sh4 = g.const_u32(4);
        g.c_sh6 = g.const_u32(6);
        g.c_s0 = g.const_s32(0);
        g.c_f0 = g.const_f32_bits(0);
        g.fvars.push((4 << 16) | OP_VARIABLE);
        g.fvars.push(g.ptr_fn_u);
        g.cvar = g.id();
        g.fvars.push(g.cvar);
        g.fvars.push(SC_FUNCTION);
        g.fvars.push((4 << 16) | OP_VARIABLE);
        g.fvars.push(g.ptr_fn_u);
        g.jvar = g.id();
        g.fvars.push(g.jvar);
        g.fvars.push(SC_FUNCTION);
        g.fvars.push((4 << 16) | OP_VARIABLE);
        g.fvars.push(g.ptr_fn_u);
        g.sbvar = g.id();
        g.fvars.push(g.sbvar);
        g.fvars.push(SC_FUNCTION);
        g.fvars.push((4 << 16) | OP_VARIABLE);
        g.fvars.push(g.ptr_fn_s);
        g.accq = g.id();
        g.fvars.push(g.accq);
        g.fvars.push(SC_FUNCTION);
        g.fvars.push((4 << 16) | OP_VARIABLE);
        g.fvars.push(g.ptr_fn_f);
        g.accv = g.id();
        g.fvars.push(g.accv);
        g.fvars.push(SC_FUNCTION);
        g.fvars.push((4 << 16) | OP_VARIABLE);
        g.fvars.push(g.ptr_fn_f);
        g.dqv = g.id();
        g.fvars.push(g.dqv);
        g.fvars.push(SC_FUNCTION);
        g.fvars.push((4 << 16) | OP_VARIABLE);
        g.fvars.push(g.ptr_fn_f);
        g.xsv = g.id();
        g.fvars.push(g.xsv);
        g.fvars.push(SC_FUNCTION);
        g
    }

    fn id(&mut self) -> u32 {
        let i = self.next;
        self.next += 1;
        i
    }

    fn put_deco(&mut self, opcode: u32, operands: &[u32]) {
        self.deco
            .push((((operands.len() as u32) + 1) << 16) | opcode);
        pg_push_all(&mut self.deco, operands);
    }

    fn put_ty(&mut self, opcode: u32, operands: &[u32]) {
        self.tycon
            .push((((operands.len() as u32) + 1) << 16) | opcode);
        pg_push_all(&mut self.tycon, operands);
    }

    fn ins(&mut self, opcode: u32, operands: &[u32]) {
        self.body
            .push((((operands.len() as u32) + 1) << 16) | opcode);
        pg_push_all(&mut self.body, operands);
    }

    fn e(&mut self, opcode: u32, ty: u32, args: &[u32]) -> u32 {
        let res = self.id();
        let mut ops = vec![ty, res];
        pg_push_all(&mut ops, args);
        self.ins(opcode, &ops);
        res
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        let id = self.id();
        let ty = self.uint;
        self.put_ty(OP_CONSTANT, &[ty, id, v]);
        id
    }

    fn const_s32(&mut self, v: i32) -> u32 {
        let id = self.id();
        let ty = self.sint;
        self.put_ty(OP_CONSTANT, &[ty, id, v as u32]);
        id
    }

    fn const_f32_bits(&mut self, bits: u32) -> u32 {
        let id = self.id();
        let ty = self.float;
        self.put_ty(OP_CONSTANT, &[ty, id, bits]);
        id
    }

    /// `buf[idx]` as `uint` through a storage-buffer block.
    fn load_u(&mut self, buf: u32, idx: u32) -> u32 {
        let (ptr, ty, c0) = (self.ptr_sb_u, self.uint, self.c_u0);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[buf, c0, idx]);
        self.e(OP_LOAD, ty, &[p])
    }

    fn load_f(&mut self, buf: u32, idx: u32) -> u32 {
        let (ptr, ty, c0) = (self.ptr_sb_f, self.float, self.c_u0);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[buf, c0, idx]);
        self.e(OP_LOAD, ty, &[p])
    }

    /// Opens `for (cvar = 0; cvar < bound; cvar += 1)`; returns the loaded counter of the body
    /// and the loop's `(header, continue, merge)` blocks for [`Pg::loop_close`] (the loops nest).
    fn loop_open(&mut self, cvar: u32, bound: u32) -> (u32, (u32, u32, u32)) {
        let c0 = self.c_u0;
        self.ins(OP_STORE, &[cvar, c0]);
        let hdr = self.id();
        let chk = self.id();
        let bod = self.id();
        let cont = self.id();
        let merge = self.id();
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[hdr]);
        self.ins(OP_LOOP_MERGE, &[merge, cont, 0]);
        self.ins(OP_BRANCH, &[chk]);
        self.ins(OP_LABEL, &[chk]);
        let c = self.e(OP_LOAD, self.uint, &[cvar]);
        let cond = self.e(OP_ULESS_THAN, self.bool_t, &[c, bound]);
        self.ins(OP_BRANCH_CONDITIONAL, &[cond, bod, merge]);
        self.ins(OP_LABEL, &[bod]);
        (c, (hdr, cont, merge))
    }

    fn loop_close(&mut self, cvar: u32, blocks: (u32, u32, u32)) {
        let (hdr, cont, merge, c1) = (blocks.0, blocks.1, blocks.2, self.c_u1);
        self.ins(OP_BRANCH, &[cont]);
        self.ins(OP_LABEL, &[cont]);
        let c = self.e(OP_LOAD, self.uint, &[cvar]);
        let cn = self.e(OP_IADD, self.uint, &[c, c1]);
        self.ins(OP_STORE, &[cvar, cn]);
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[merge]);
    }

    /// The module's types, variables and bindings. `rows` is the code word's row span (1: the
    /// `uint` word of the default kernel; 2 or 4: a `uvec2` / `uvec4` spanning the rows, so a
    /// thread's code read is one wide load) and `xq_vec` the `uvec4` activation word read; at
    /// `(1, false)` the words are the default kernel's, unchanged.
    fn declare_types(&mut self, rows: u32, xq_vec: bool) {
        let (void, fnty, bool_t, uint, sint, float, vec2f, uvec3, ptr_in) = (
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
        );
        self.void = void;
        self.fnty = fnty;
        self.bool_t = bool_t;
        self.uint = uint;
        self.sint = sint;
        self.float = float;
        self.vec2f = vec2f;
        self.uvec3 = uvec3;
        self.ptr_in = ptr_in;
        let (gid, main, glsl) = (self.id(), self.id(), self.id());
        self.gid = gid;
        self.main = main;
        self.glsl = glsl;
        self.put_ty(OP_TYPE_VOID, &[void]);
        self.put_ty(OP_TYPE_FUNCTION, &[fnty, void]);
        self.put_ty(OP_TYPE_BOOL, &[bool_t]);
        self.put_ty(OP_TYPE_INT, &[uint, 32, 0]);
        self.put_ty(OP_TYPE_INT, &[sint, 32, 1]);
        self.put_ty(OP_TYPE_FLOAT, &[float, 32]);
        self.put_ty(OP_TYPE_VECTOR, &[vec2f, float, 2]);
        self.put_ty(OP_TYPE_VECTOR, &[uvec3, uint, 3]);
        // the code and activation word types the dials read (Orca item 749): a `uvec{rows}` code
        // word spanning `rows` rows, a `uvec4` of the four activation words of one code word
        // One declaration per (component, count): SPIR-V §2.8 forbids declaring a non-aggregate
        // type twice, which spirv-val v2026.4 rejects ("Duplicate non-aggregate type declarations
        // are not allowed"; Orca item 909 defect 6), so at `rows = 4` with `xq_vec` the code word
        // and the activation word share the one `uvec4`. Every other `(rows, xq_vec)` keeps its
        // ids and their order: the default kernel's words are unchanged.
        let w_elem = if rows > 1 {
            let v = self.id();
            self.put_ty(OP_TYPE_VECTOR, &[v, uint, rows]);
            v
        } else {
            uint
        };
        let xq_elem = if xq_vec {
            if rows == 4 {
                w_elem
            } else {
                let v = self.id();
                self.put_ty(OP_TYPE_VECTOR, &[v, uint, 4]);
                v
            }
        } else {
            uint
        };
        self.w_elem = w_elem;
        self.xq_elem = xq_elem;
        self.uvec4 = xq_elem;
        self.put_ty(OP_TYPE_POINTER, &[ptr_in, SC_INPUT, uvec3]);
        self.put_ty(OP_VARIABLE, &[ptr_in, gid, SC_INPUT]);
        self.put_deco(
            OP_DECORATE,
            &[gid, DEC_BUILT_IN, BUILTIN_GLOBAL_INVOCATION_ID],
        );
        let (rta_u, buf_u, ptr_buf_u, rta_f, buf_f, ptr_buf_f) = (
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
        );
        self.ptr_buf_u = ptr_buf_u;
        self.ptr_buf_f = ptr_buf_f;
        self.put_ty(OP_TYPE_RUNTIME_ARRAY, &[rta_u, uint]);
        self.put_ty(OP_TYPE_STRUCT, &[buf_u, rta_u]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_buf_u, SC_STORAGE_BUFFER, buf_u]);
        self.put_ty(OP_TYPE_RUNTIME_ARRAY, &[rta_f, float]);
        self.put_ty(OP_TYPE_STRUCT, &[buf_f, rta_f]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_buf_f, SC_STORAGE_BUFFER, buf_f]);
        self.put_deco(OP_DECORATE, &[rta_u, DEC_ARRAY_STRIDE, 4]);
        self.put_deco(OP_DECORATE, &[buf_u, DEC_BLOCK]);
        self.put_deco(OP_MEMBER_DECORATE, &[buf_u, 0, DEC_OFFSET, 0]);
        self.put_deco(OP_DECORATE, &[rta_f, DEC_ARRAY_STRIDE, 4]);
        self.put_deco(OP_DECORATE, &[buf_f, DEC_BLOCK]);
        self.put_deco(OP_MEMBER_DECORATE, &[buf_f, 0, DEC_OFFSET, 0]);
        // The wide-read blocks (Orca item 749): W as `uvec{rows}` words, XQ as `uvec4` words, each
        // its own block type at the default kernel's binding. At `(1, false)` nothing is emitted and
        // the variables below take the shared `uint` block, so the default module is unchanged.
        let (ptr_buf_w, ptr_sb_w) = if rows > 1 {
            self.wide_block(w_elem, 4 * rows)
        } else {
            (ptr_buf_u, 0)
        };
        let (ptr_buf_x, ptr_sb_x) = if xq_vec {
            self.wide_block(xq_elem, 16)
        } else {
            (ptr_buf_u, 0)
        };
        self.ptr_sb_w = ptr_sb_w;
        self.ptr_sb_x = ptr_sb_x;
        let (w, xq, out, dm, xs, sx) = (
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
        );
        self.put_ty(OP_VARIABLE, &[ptr_buf_w, w, SC_STORAGE_BUFFER]);
        self.put_ty(OP_VARIABLE, &[ptr_buf_x, xq, SC_STORAGE_BUFFER]);
        self.put_ty(OP_VARIABLE, &[ptr_buf_f, out, SC_STORAGE_BUFFER]);
        self.put_ty(OP_VARIABLE, &[ptr_buf_u, dm, SC_STORAGE_BUFFER]);
        self.put_ty(OP_VARIABLE, &[ptr_buf_f, xs, SC_STORAGE_BUFFER]);
        self.put_ty(OP_VARIABLE, &[ptr_buf_f, sx, SC_STORAGE_BUFFER]);
        self.put_deco(OP_DECORATE, &[w, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[w, DEC_BINDING, 0]);
        self.put_deco(OP_DECORATE, &[xq, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[xq, DEC_BINDING, 1]);
        self.put_deco(OP_DECORATE, &[out, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[out, DEC_BINDING, 2]);
        self.put_deco(OP_DECORATE, &[dm, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[dm, DEC_BINDING, 3]);
        self.put_deco(OP_DECORATE, &[xs, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[xs, DEC_BINDING, 4]);
        self.put_deco(OP_DECORATE, &[sx, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[sx, DEC_BINDING, 5]);
        self.w = w;
        self.xq = xq;
        self.out = out;
        self.dm = dm;
        self.xs = xs;
        self.sx = sx;
        let (ptr_sb_u, ptr_sb_f, ptr_fn_u, ptr_fn_s, ptr_fn_f) =
            (self.id(), self.id(), self.id(), self.id(), self.id());
        self.ptr_sb_u = ptr_sb_u;
        self.ptr_sb_f = ptr_sb_f;
        self.ptr_fn_u = ptr_fn_u;
        self.ptr_fn_s = ptr_fn_s;
        self.ptr_fn_f = ptr_fn_f;
        self.put_ty(OP_TYPE_POINTER, &[ptr_sb_u, SC_STORAGE_BUFFER, uint]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_sb_f, SC_STORAGE_BUFFER, float]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_fn_u, SC_FUNCTION, uint]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_fn_s, SC_FUNCTION, sint]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_fn_f, SC_FUNCTION, float]);
    }

    /// A storage-buffer block of `elem` words with the given array stride, with the pointer to one
    /// element: `(block pointer type, element pointer type)`.
    fn wide_block(&mut self, elem: u32, stride: u32) -> (u32, u32) {
        let (rta, buf, ptr, p) = (self.id(), self.id(), self.id(), self.id());
        self.put_ty(OP_TYPE_RUNTIME_ARRAY, &[rta, elem]);
        self.put_ty(OP_TYPE_STRUCT, &[buf, rta]);
        self.put_ty(OP_TYPE_POINTER, &[ptr, SC_STORAGE_BUFFER, buf]);
        self.put_ty(OP_TYPE_POINTER, &[p, SC_STORAGE_BUFFER, elem]);
        self.put_deco(OP_DECORATE, &[rta, DEC_ARRAY_STRIDE, stride]);
        self.put_deco(OP_DECORATE, &[buf, DEC_BLOCK]);
        self.put_deco(OP_MEMBER_DECORATE, &[buf, 0, DEC_OFFSET, 0]);
        (ptr, p)
    }

    /// The function body: per row, the groups; per group, four sub-blocks of two code words and
    /// four DP4A phases each, then the one scale multiply of the group.
    fn emit(&mut self) {
        let (uint, sint, float, bool_t, uvec3) =
            (self.uint, self.sint, self.float, self.bool_t, self.uvec3);
        let (gid, c_u0, c_u1, c_u2, c_u4, c_u8, c_m, c_groups, c_mrow) = (
            self.gid,
            self.c_u0,
            self.c_u1,
            self.c_u2,
            self.c_u4,
            self.c_u8,
            self.c_m,
            self.c_groups,
            self.c_mrow,
        );
        let (c_nibmask, c_sh2, c_sh4, c_sh6, c_f0, c_s0, glsl, vec2f) = (
            self.c_nibmask,
            self.c_sh2,
            self.c_sh4,
            self.c_sh6,
            self.c_f0,
            self.c_s0,
            self.glsl,
            self.vec2f,
        );
        let (w, xq, out, dm, xs, sx) = (self.w, self.xq, self.out, self.dm, self.xs, self.sx);
        let (cvar, jvar, sbvar, accq, accv, dqv, xsv) = (
            self.cvar, self.jvar, self.sbvar, self.accq, self.accv, self.dqv, self.xsv,
        );
        let gidv = self.e(OP_LOAD, uvec3, &[gid]);
        let r = self.e(OP_COMPOSITE_EXTRACT, uint, &[gidv, 0]);
        let in_range = self.e(OP_ULESS_THAN, bool_t, &[r, c_m]);
        let (then_l, endif_l) = (self.id(), self.id());
        self.ins(OP_SELECTION_MERGE, &[endif_l, 0]);
        self.ins(OP_BRANCH_CONDITIONAL, &[in_range, then_l, endif_l]);
        self.ins(OP_LABEL, &[then_l]);
        self.ins(OP_STORE, &[cvar, c_u0]);
        self.ins(OP_STORE, &[accv, c_f0]);
        // the group loop
        let (bb, g_blocks) = self.loop_open(cvar, c_groups);
        self.ins(OP_STORE, &[dqv, c_f0]);
        self.ins(OP_STORE, &[xsv, c_f0]);
        // the sub-block loop
        let (sb, s_blocks) = self.loop_open(sbvar, c_u4);
        self.ins(OP_STORE, &[accq, c_s0]);
        // the chunk loop: two code words per 32-wide sub-block
        let (jj, j_blocks) = self.loop_open(jvar, c_u2);
        let t1 = self.e(OP_IMUL, uint, &[bb, c_u8]);
        let t2 = self.e(OP_IMUL, uint, &[sb, c_u2]);
        let t3 = self.e(OP_IADD, uint, &[t1, t2]);
        let cc = self.e(OP_IADD, uint, &[t3, jj]);
        let widx1 = self.e(OP_IMUL, uint, &[cc, c_m]);
        let widx = self.e(OP_IADD, uint, &[widx1, r]);
        let wword = self.load_u(w, widx);
        let xq0 = self.e(OP_IMUL, uint, &[cc, c_u4]);
        // the four 2-bit phases: (W >> 2l) & 0x03030303 against XQ[4c + l]
        let mut xqi = xq0;
        let mut l = 0u32;
        while l < 4 {
            let src = if l == 0 {
                self.e(OP_BITWISE_AND, uint, &[wword, c_nibmask])
            } else {
                let sh = match l {
                    1 => c_sh2,
                    2 => c_sh4,
                    _ => c_sh6,
                };
                let shr = self.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[wword, sh]);
                self.e(OP_BITWISE_AND, uint, &[shr, c_nibmask])
            };
            if l > 0 {
                xqi = self.e(OP_IADD, uint, &[xqi, c_u1]);
            }
            let xw = self.load_u(xq, xqi);
            let dot = self.e(OP_SUDOT, sint, &[xw, src, PACKED_VEC_4X8]);
            let acc0 = self.e(OP_LOAD, sint, &[accq]);
            let acc1 = self.e(OP_IADD, sint, &[acc0, dot]);
            self.ins(OP_STORE, &[accq, acc1]);
            l += 1;
        }
        self.loop_close(jvar, j_blocks);
        // the sub-block epilogue: dq += sx_b · float(Σ₃₂ q·xq); xs += XS_b
        let gb1 = self.e(OP_IMUL, uint, &[bb, c_u4]);
        let gb = self.e(OP_IADD, uint, &[gb1, sb]);
        let accqs = self.e(OP_LOAD, sint, &[accq]);
        let accqf = self.e(OP_CONVERT_S_TO_F, float, &[accqs]);
        let sxv = self.load_f(sx, gb);
        let xsv1 = self.load_f(xs, gb);
        let dq = self.e(OP_FMUL, float, &[sxv, accqf]);
        let dq0 = self.e(OP_LOAD, float, &[dqv]);
        let dq1 = self.e(OP_FADD, float, &[dq0, dq]);
        self.ins(OP_STORE, &[dqv, dq1]);
        let xs0 = self.e(OP_LOAD, float, &[xsv]);
        let xs1 = self.e(OP_FADD, float, &[xs0, xsv1]);
        self.ins(OP_STORE, &[xsv, xs1]);
        self.loop_close(sbvar, s_blocks);
        // the group epilogue: acc += d · (dq − xs), d the file's f16 of this (group, row)
        let rh = self.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[r, c_u1]);
        let dm1 = self.e(OP_IMUL, uint, &[bb, c_mrow]);
        let dmidx = self.e(OP_IADD, uint, &[dm1, rh]);
        let dmw = self.load_u(dm, dmidx);
        let unp = self.e(OP_EXT_INST, vec2f, &[glsl, GLSL_UNPACK_HALF2X16, dmw]);
        // the component index is an immediate, not an id
        let dv0 = self.e(OP_COMPOSITE_EXTRACT, float, &[unp, 0]);
        let dv1 = self.e(OP_COMPOSITE_EXTRACT, float, &[unp, 1]);
        let par = self.e(OP_BITWISE_AND, uint, &[r, c_u1]);
        let odd = self.e(OP_I_EQUAL, bool_t, &[par, c_u1]);
        let dv = self.e(OP_SELECT, float, &[odd, dv1, dv0]);
        let dqg = self.e(OP_LOAD, float, &[dqv]);
        let xsg = self.e(OP_LOAD, float, &[xsv]);
        let diff = self.e(OP_FSUB, float, &[dqg, xsg]);
        let term = self.e(OP_FMUL, float, &[dv, diff]);
        let acc0 = self.e(OP_LOAD, float, &[accv]);
        let acc1 = self.e(OP_FADD, float, &[acc0, term]);
        self.ins(OP_STORE, &[accv, acc1]);
        self.loop_close(cvar, g_blocks);
        // the store
        let accf = self.e(OP_LOAD, float, &[accv]);
        let pout = self.e(OP_ACCESS_CHAIN, self.ptr_sb_f, &[out, c_u0, r]);
        self.ins(OP_STORE, &[pout, accf]);
        self.ins(OP_BRANCH, &[endif_l]);
        self.ins(OP_LABEL, &[endif_l]);
    }

    fn finish(mut self, local: u32) -> Vec<u32> {
        let entry = self.id();
        let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, self.next, 0];
        pg_push_all(&mut w, &[(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
        pg_push_all(&mut w, &[(2 << 16) | OP_CAPABILITY, CAP_DOT_PRODUCT]);
        pg_push_all(
            &mut w,
            &[(2 << 16) | OP_CAPABILITY, CAP_DOT_INPUT_4X8_PACKED],
        );
        let ext = crate::gpu::simt::hadamard::lit_words("SPV_KHR_integer_dot_product");
        w.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
        pg_push_all(&mut w, &ext);
        // the import precedes the memory model (the logical layout's import section)
        let g = crate::gpu::simt::hadamard::lit_words("GLSL.std.450");
        w.push(((2 + g.len() as u32) << 16) | OP_EXT_INST_IMPORT);
        w.push(self.glsl);
        pg_push_all(&mut w, &g);
        pg_push_all(
            &mut w,
            &[(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450],
        );
        let name = crate::gpu::simt::hadamard::lit_words("main");
        let main = self.main;
        // the interface: every Input variable the entry reads - the lane index only when a dial
        // declared it (`split` / `shared`), or the entry point does not wire it and it reads 0
        let iface: Vec<u32> = if self.lid != 0 {
            vec![self.gid, self.lid]
        } else {
            vec![self.gid]
        };
        w.push(((3 + name.len() as u32 + iface.len() as u32) << 16) | OP_ENTRY_POINT);
        pg_push_all(&mut w, &[MODEL_GL_COMPUTE, main]);
        pg_push_all(&mut w, &name);
        pg_push_all(&mut w, &iface);
        pg_push_all(
            &mut w,
            &[
                (6 << 16) | OP_EXECUTION_MODE,
                main,
                MODE_LOCAL_SIZE,
                local,
                1,
                1,
            ],
        );
        pg_push_all(&mut w, &self.deco);
        pg_push_all(&mut w, &self.tycon);
        let (void, fnty) = (self.void, self.fnty);
        pg_push_all(&mut w, &[(5 << 16) | OP_FUNCTION, void, main, 0, fnty]);
        pg_push_all(&mut w, &[(2 << 16) | OP_LABEL, entry]);
        pg_push_all(&mut w, &self.fvars);
        pg_push_all(&mut w, &self.body);
        pg_push_all(&mut w, &[(1 << 16) | OP_RETURN]);
        pg_push_all(&mut w, &[(1 << 16) | OP_FUNCTION_END]);
        w
    }
}

const OP_I_EQUAL: u32 = 170; //        OpIEqual (bool type, result, a, b)
const GLSL_UNPACK_HALF2X16: u32 = 62; // GLSL.std.450 UnpackHalf2x16
const PQ2_WORDS_PER_GROUP: u32 = 8; // weight words per 128-weight scale group (16 codes per word)
const PQ2_SUBBLOCKS: u32 = 4; //      32-wide DP4A sub-sums per scale group
const PQ2_WORDS_PER_SUBBLOCK: u32 = 2;

fn pg_push_all(dst: &mut Vec<u32>, xs: &[u32]) {
    let mut i = 0;
    while i < xs.len() {
        dst.push(xs[i]);
        i += 1;
    }
}

// ── THE DIALS (Orca item 749) ──────────────────────────────────────────────────────────────────
//
// The default kernel above is one thread per row walking the whole k. The dials below are levers on
// that one loop, each emitted by the same emitter, each keeping the stored block as the one face
// (the k-packed code words, the file's `f16 d`, the chain's activation chart) and the integer face
// `Σ q·xq` exactly the default kernel's. A dial that cannot keep the integer face is refused by
// name in [`GemvPq2Dial::check`]. The bindings and the OUT layout `OUT[t·m + r]` are the default
// kernel's (the batch module's for `tokens > 1`).

const OP_UDIV: u32 = 134; //        OpUDiv (type, result, operand 1, operand 2)
const OP_LOGICAL_AND: u32 = 167; // OpLogicalAnd (bool type, result, a, b)
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29; // BuiltIn.LocalInvocationIndex

/// The dials of the PQ2_0 as-stored gemv (Orca item 749).
///
/// | dial | values | changes |
/// |---|---|---|
/// | `local` | `1..=1024` | threads per workgroup (`LocalSize.x`) |
/// | `rows` | `1, 2, 4` | rows per thread: a `uvec2` / `uvec4` code read spanning the rows |
/// | `split` | `1, 2, 4, 8` | K-split segments per row, reduced in segment order in workgroup memory |
/// | `tokens` | `1, 2, 4, 8` | tokens per dispatch (the batch form): `OUT[t·m + r]` |
/// | `unroll` | | the group's 8 code words and activation word-vectors loaded before the dots |
/// | `xq_vec` | | the four activation words of a code word as one `uvec4` load |
/// | `shared` | | the activation chart (XQ, XS, SX) staged in workgroup memory at entry |
///
/// **The integer face is every dial's.** `rows`, `tokens`, `unroll`, `xq_vec`, `shared` and `local`
/// keep the default kernel's per-block arithmetic and its order of f32 accumulation bit for bit;
/// `split` reassociates only the group sum (each segment sums its groups in order, the partials
/// sum in segment order), the reassociation the item 717 oracle's f32 bound covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvPq2Dial {
    pub local: u32,
    pub rows: u32,
    pub split: u32,
    pub tokens: u32,
    pub unroll: bool,
    pub xq_vec: bool,
    pub shared: bool,
}

impl Default for GemvPq2Dial {
    fn default() -> Self {
        Self {
            local: 128,
            rows: 1,
            split: 1,
            tokens: 1,
            unroll: false,
            xq_vec: false,
            shared: false,
        }
    }
}

impl GemvPq2Dial {
    /// The rows one workgroup covers: `local / split` row-groups of `rows` rows.
    pub fn rows_per_wg(&self) -> u32 {
        self.local / self.split * self.rows
    }

    /// The dispatch `(groups_x, groups_y)` for `m` rows.
    pub fn groups(&self, m: u32) -> (u32, u32) {
        (m.div_ceil(self.rows_per_wg()), 1)
    }

    /// The dial's name in a row.
    pub fn label(&self) -> String {
        format!(
            "l{} r{} s{} t{}{}{}{}",
            self.local,
            self.rows,
            self.split,
            self.tokens,
            if self.unroll { " U" } else { "" },
            if self.xq_vec { " X" } else { "" },
            if self.shared { " S" } else { "" }
        )
    }

    fn check(&self, m: u32, k: u32) {
        assert!(
            k % 128 == 0,
            "PQ2_0 scale groups are 128 weights: k % 128 == 0"
        );
        assert!(m >= 1, "m must be at least 1");
        assert!(
            (1..=1024).contains(&self.local),
            "local is a workgroup size, 1..=1024"
        );
        assert!(matches!(self.rows, 1 | 2 | 4), "rows is 1, 2 or 4");
        assert!(matches!(self.split, 1 | 2 | 4 | 8), "split is 1, 2, 4 or 8");
        assert!(
            matches!(self.tokens, 1 | 2 | 4 | 8),
            "tokens is 1, 2, 4 or 8"
        );
        assert!(
            self.local % self.split == 0,
            "a workgroup holds whole row-groups: local % split == 0"
        );
        assert!(
            self.rows == 1 || m % self.rows == 0,
            "a uvec code read spanning `rows` whole rows: m % rows == 0 (refused, not padded), m = {m}, rows = {}",
            self.rows
        );
        assert!(
            !self.shared || self.tokens == 1,
            "the staged activation chart is one token's: shared needs tokens == 1"
        );
        assert!(
            self.local * self.rows * self.tokens <= 4096,
            "the K-split reduction array is local·rows·tokens floats, at most 4096"
        );
    }
}

/// [`gemv_dp4a_pq2_module`] under the dials of [`GemvPq2Dial`]; the default dial's module is the
/// default kernel's arithmetic with its loops unrolled per row and token (one row, one token: the
/// same words in the same order).
pub fn gemv_dp4a_pq2_dial_module(m: u32, k: u32, dial: &GemvPq2Dial) -> Vec<u32> {
    dial.check(m, k);
    let mut g = Pg::new_with(m, k, dial.rows, dial.xq_vec);
    g.declare_dial(dial, m, k);
    g.emit_dial(dial, k);
    g.finish(dial.local)
}

/// [`gemv_dp4a_pq2_dial_module`] as bytes.
pub fn gemv_dp4a_pq2_dial_bytes(m: u32, k: u32, dial: &GemvPq2Dial) -> Vec<u8> {
    gemv_dp4a_pq2_dial_module(m, k, dial)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// The dispatch of [`gemv_dp4a_pq2_dial_module`] for `m` rows: `(ceil(m / rows_per_wg), 1)`.
pub fn gemv_dp4a_pq2_dial_groups(m: u32, dial: &GemvPq2Dial) -> (u32, u32) {
    dial.groups(m)
}

impl Pg {
    /// The dials' types, variables and constants, after [`Pg::new_with`]: the lane index input, the
    /// K-split reduction array, the staged chart, and the constants the body indexes with.
    fn declare_dial(&mut self, dial: &GemvPq2Dial, m: u32, k: u32) {
        if dial.rows == 1 {
            self.ptr_sb_w = self.ptr_sb_u;
        }
        if !dial.xq_vec {
            self.ptr_sb_x = self.ptr_sb_u;
        }
        if dial.split > 1 || dial.shared {
            let (ptr_in_u, lid) = (self.id(), self.id());
            self.put_ty(OP_TYPE_POINTER, &[ptr_in_u, SC_INPUT, self.uint]);
            self.put_ty(OP_VARIABLE, &[ptr_in_u, lid, SC_INPUT]);
            self.put_deco(
                OP_DECORATE,
                &[lid, DEC_BUILT_IN, BUILTIN_LOCAL_INVOCATION_INDEX],
            );
            self.lid = lid;
            // the Workgroup float pointer: the K-split reduction and the staged XS/SX read it
            let pw = self.id();
            self.put_ty(OP_TYPE_POINTER, &[pw, SC_WORKGROUP, self.float]);
            self.ptr_wg_f = pw;
        }
        if dial.split > 1 {
            let len = self.const_u32(dial.local * dial.rows * dial.tokens);
            let (arr, ptr_arr, sh) = (self.id(), self.id(), self.id());
            self.put_ty(OP_TYPE_ARRAY, &[arr, self.float, len]);
            self.put_ty(OP_TYPE_POINTER, &[ptr_arr, SC_WORKGROUP, arr]);
            self.put_ty(OP_VARIABLE, &[ptr_arr, sh, SC_WORKGROUP]);
            self.sh_acc = sh;
        }
        if dial.shared {
            // XQ: `k/4` words as `uint`, or `k/16` as `uvec4`; XS and SX: `k/32` floats each
            let (elem, len) = if dial.xq_vec {
                (self.xq_elem, k / 16)
            } else {
                (self.uint, k / 4)
            };
            let len = self.const_u32(len);
            let lenb = self.const_u32(k / 32);
            let (arr_x, ptr_arr_x, sh_x, pw_x) = (self.id(), self.id(), self.id(), self.id());
            self.put_ty(OP_TYPE_ARRAY, &[arr_x, elem, len]);
            self.put_ty(OP_TYPE_POINTER, &[ptr_arr_x, SC_WORKGROUP, arr_x]);
            self.put_ty(OP_VARIABLE, &[ptr_arr_x, sh_x, SC_WORKGROUP]);
            self.put_ty(OP_TYPE_POINTER, &[pw_x, SC_WORKGROUP, elem]);
            let (arr_s, ptr_arr_s, sh_xs, sh_sx) = (self.id(), self.id(), self.id(), self.id());
            self.put_ty(OP_TYPE_ARRAY, &[arr_s, self.float, lenb]);
            self.put_ty(OP_TYPE_POINTER, &[ptr_arr_s, SC_WORKGROUP, arr_s]);
            self.put_ty(OP_VARIABLE, &[ptr_arr_s, sh_xs, SC_WORKGROUP]);
            self.put_ty(OP_VARIABLE, &[ptr_arr_s, sh_sx, SC_WORKGROUP]);
            self.sh_xq = sh_x;
            self.sh_xs = sh_xs;
            self.sh_sx = sh_sx;
            self.ptr_wg_x = pw_x;
            if !dial.xq_vec {
                self.ptr_wg_u = pw_x;
            } else {
                let pw_u = self.id();
                self.put_ty(OP_TYPE_POINTER, &[pw_u, SC_WORKGROUP, self.uint]);
                self.ptr_wg_u = pw_u;
            }
        }
        self.c_local = self.const_u32(dial.local);
        self.c_rows = self.const_u32(dial.rows);
        self.c_split = self.const_u32(dial.split);
        self.c_tokens = self.const_u32(dial.tokens);
        self.c_blocks = self.const_u32(k / 32);
        self.c_kq = self.const_u32(k / 4);
        self.c_k16 = self.const_u32(k / 16);
        self.c_mr = self.const_u32(m / dial.rows);
        self.c_per = self.const_u32((k / 128).div_ceil(dial.split));
    }

    /// A function-scope variable of the pointer-to-`ty` kind (`ptr_fn_*`), declared at the entry.
    fn fvar(&mut self, ptr_ty: u32) -> u32 {
        let v = self.id();
        self.fvars.push((4 << 16) | OP_VARIABLE);
        self.fvars.push(ptr_ty);
        self.fvars.push(v);
        self.fvars.push(SC_FUNCTION);
        v
    }

    /// `for (cvar = lo; cvar < hi; cvar += 1)` with runtime bounds; as [`Pg::loop_open`].
    fn loop_open_range(&mut self, cvar: u32, lo: u32, hi: u32) -> (u32, (u32, u32, u32)) {
        self.ins(OP_STORE, &[cvar, lo]);
        let (hdr, chk, bod, cont, merge) = (self.id(), self.id(), self.id(), self.id(), self.id());
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[hdr]);
        self.ins(OP_LOOP_MERGE, &[merge, cont, 0]);
        self.ins(OP_BRANCH, &[chk]);
        self.ins(OP_LABEL, &[chk]);
        let c = self.e(OP_LOAD, self.uint, &[cvar]);
        let cond = self.e(OP_ULESS_THAN, self.bool_t, &[c, hi]);
        self.ins(OP_BRANCH_CONDITIONAL, &[cond, bod, merge]);
        self.ins(OP_LABEL, &[bod]);
        (c, (hdr, cont, merge))
    }

    /// One barrier: execution and memory scope Workgroup, AcquireRelease | WorkgroupMemory.
    fn wg_barrier(&mut self) {
        let (sc, sem) = (
            self.const_u32(SCOPE_WORKGROUP),
            self.const_u32(SEM_WG_ACQREL),
        );
        self.ins(OP_CONTROL_BARRIER, &[sc, sc, sem]);
    }

    /// The `l`th 2-bit phase of code word `w`: `(w >> 2l) & 0x03030303`.
    fn phase(&mut self, w: u32, l: u32) -> u32 {
        let uint = self.uint;
        if l == 0 {
            self.e(OP_BITWISE_AND, uint, &[w, self.c_nibmask])
        } else {
            let sh = match l {
                1 => self.c_sh2,
                2 => self.c_sh4,
                _ => self.c_sh6,
            };
            let shr = self.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[w, sh]);
            self.e(OP_BITWISE_AND, uint, &[shr, self.c_nibmask])
        }
    }

    /// The function body under the dials.
    fn emit_dial(&mut self, dial: &GemvPq2Dial, k: u32) {
        let (uint, sint, float, bool_t, uvec3, uvec4) = (
            self.uint,
            self.sint,
            self.float,
            self.bool_t,
            self.uvec3,
            self.uvec4,
        );
        let (gid, c_u0, c_u1, c_u2, c_u4, c_u8, c_m, c_groups, c_mrow, c_f0, c_s0, glsl, vec2f) = (
            self.gid,
            self.c_u0,
            self.c_u1,
            self.c_u2,
            self.c_u4,
            self.c_u8,
            self.c_m,
            self.c_groups,
            self.c_mrow,
            self.c_f0,
            self.c_s0,
            self.glsl,
            self.vec2f,
        );
        let _ = k;
        let (c_local, c_rows, c_split, c_tokens, c_blocks, c_kq, c_k16, c_mr, c_per) = (
            self.c_local,
            self.c_rows,
            self.c_split,
            self.c_tokens,
            self.c_blocks,
            self.c_kq,
            self.c_k16,
            self.c_mr,
            self.c_per,
        );
        let (w, xq, out, dm, xs, sx) = (self.w, self.xq, self.out, self.dm, self.xs, self.sx);
        let (cvar, jvar, sbvar) = (self.cvar, self.jvar, self.sbvar);
        let (rows, split, tokens) = (
            dial.rows as usize,
            dial.split as usize,
            dial.tokens as usize,
        );
        let nt = rows * tokens;
        let (ptr_fn_f, ptr_fn_s) = (self.ptr_fn_f, self.ptr_fn_s);
        // per-(row, token) accumulators, index i·tokens + t
        let accv: Vec<u32> = (0..nt)
            .map(|i| {
                if i == 0 {
                    self.accv
                } else {
                    self.fvar(ptr_fn_f)
                }
            })
            .collect();
        let dqv: Vec<u32> = (0..nt)
            .map(|i| {
                if i == 0 {
                    self.dqv
                } else {
                    self.fvar(ptr_fn_f)
                }
            })
            .collect();
        let xsv: Vec<u32> = (0..nt)
            .map(|i| {
                if i == 0 {
                    self.xsv
                } else {
                    self.fvar(ptr_fn_f)
                }
            })
            .collect();
        // the block accumulators: one set (rolled) or one set per sub-block (unrolled)
        let nsets = if dial.unroll { 4 } else { 1 };
        let accq: Vec<Vec<u32>> = (0..nsets)
            .map(|s| {
                (0..nt)
                    .map(|i| {
                        if s == 0 && i == 0 {
                            self.accq
                        } else {
                            self.fvar(ptr_fn_s)
                        }
                    })
                    .collect()
            })
            .collect();
        // the small index constants (0..=8) the body indexes with, declared once
        let cs: Vec<u32> = (0..=8).map(|v| self.const_u32(v)).collect();
        // the lane's row / token index constants
        let (cs_ref, ct_ref) = (&cs, &cs);
        // the dial constants a given dial does not reach (a lane index only under `split`, the
        // staged length only under `shared`) are read where they are used; none is dead state
        let _ = (
            c_local, c_rows, c_split, c_tokens, c_kq, c_k16, c_mr, c_per, uvec4,
        );

        let gidv = self.e(OP_LOAD, uvec3, &[gid]);
        let g = self.e(OP_COMPOSITE_EXTRACT, uint, &[gidv, 0]);
        let (rg, seg) = if split > 1 {
            let rg = self.e(OP_UDIV, uint, &[g, c_split]);
            let seg = self.e(OP_UMOD, uint, &[g, c_split]);
            (rg, seg)
        } else {
            (g, c_u0)
        };
        let row0 = if rows > 1 {
            self.e(OP_IMUL, uint, &[rg, c_rows])
        } else {
            rg
        };
        let mut row = vec![row0];
        for (i, c) in cs.iter().enumerate().skip(1).take(rows - 1) {
            let _ = i;
            row.push(self.e(OP_IADD, uint, &[row0, *c]));
        }
        let in_range = self.e(OP_ULESS_THAN, bool_t, &[row0, c_m]);

        // ── the staged chart, copied by the whole workgroup, then one barrier ──────────────────
        if dial.shared {
            let l = self.e(OP_LOAD, uint, &[self.lid]);
            let (sh_xq, n_xq, ptr_x) = if dial.xq_vec {
                (self.sh_xq, c_k16, self.ptr_wg_x)
            } else {
                (self.sh_xq, c_kq, self.ptr_wg_u)
            };
            let (i, b) = self.loop_open_range(sbvar, l, n_xq);
            let dst = self.e(OP_ACCESS_CHAIN, ptr_x, &[sh_xq, i]);
            let v = if dial.xq_vec {
                let p = self.e(OP_ACCESS_CHAIN, self.ptr_sb_x, &[xq, c_u0, i]);
                self.e(OP_LOAD, uvec4, &[p])
            } else {
                self.load_u(xq, i)
            };
            self.ins(OP_STORE, &[dst, v]);
            self.loop_close_step(sbvar, b, c_local);
            for (sh, buf) in [(self.sh_xs, xs), (self.sh_sx, sx)] {
                let (i, b) = self.loop_open_range(jvar, l, c_blocks);
                let dst = self.e(OP_ACCESS_CHAIN, self.ptr_wg_f, &[sh, i]);
                let v = self.load_f(buf, i);
                self.ins(OP_STORE, &[dst, v]);
                self.loop_close_step(jvar, b, c_local);
            }
            self.wg_barrier();
        }

        // ── the accumulators, before the range selection: every lane stores a defined value ────
        for v in &accv {
            self.ins(OP_STORE, &[*v, c_f0]);
        }
        let (then_l, endif_l) = (self.id(), self.id());
        self.ins(OP_SELECTION_MERGE, &[endif_l, 0]);
        self.ins(OP_BRANCH_CONDITIONAL, &[in_range, then_l, endif_l]);
        self.ins(OP_LABEL, &[then_l]);

        // the group range of this lane's segment: [seg·per, min(seg·per + per, groups))
        let (g0, g1) = if split > 1 {
            let g0 = self.e(OP_IMUL, uint, &[seg, c_per]);
            let g1a = self.e(OP_IADD, uint, &[g0, c_per]);
            // GLSL.std.450 UMin: the last segment takes the tail, never a group past `groups`
            let g1 = self.e(OP_EXT_INST, uint, &[glsl, GLSL_UMIN, g1a, c_groups]);
            (g0, g1)
        } else {
            (c_u0, c_groups)
        };
        let (bb, g_blocks) = self.loop_open_range(cvar, g0, g1);
        for it in 0..nt {
            self.ins(OP_STORE, &[dqv[it], c_f0]);
            self.ins(OP_STORE, &[xsv[it], c_f0]);
        }
        // the W word of code word `cc` for row i (the `uvec{rows}` spanning the rows, or the word)
        let load_w = |g: &mut Pg, cc: u32, i: usize| -> u32 {
            if rows > 1 {
                let idx = g.e(OP_IMUL, uint, &[cc, c_mr]);
                let idx = g.e(OP_IADD, uint, &[idx, rg]);
                let p = g.e(OP_ACCESS_CHAIN, g.ptr_sb_w, &[w, c_u0, idx]);
                let v = g.e(OP_LOAD, g.w_elem, &[p]);
                g.e(OP_COMPOSITE_EXTRACT, uint, &[v, i as u32])
            } else {
                let widx1 = g.e(OP_IMUL, uint, &[cc, c_m]);
                let widx = g.e(OP_IADD, uint, &[widx1, row0]);
                g.load_u(w, widx)
            }
        };
        // the activation word of token t at code word `cc`, phase l
        let load_x = |g: &mut Pg, t: usize, cc: u32, l: u32| -> u32 {
            let c4 = g.const_u32(4);
            let c_l = g.const_u32(l);
            if dial.shared {
                let idx = if dial.xq_vec {
                    cc
                } else {
                    let i4 = g.e(OP_IMUL, uint, &[cc, c4]);
                    g.e(OP_IADD, uint, &[i4, c_l])
                };
                let ptr = if dial.xq_vec { g.ptr_wg_x } else { g.ptr_wg_u };
                let p = g.e(OP_ACCESS_CHAIN, ptr, &[g.sh_xq, idx]);
                if dial.xq_vec {
                    let v = g.e(OP_LOAD, uvec4, &[p]);
                    g.e(OP_COMPOSITE_EXTRACT, uint, &[v, l])
                } else {
                    g.e(OP_LOAD, uint, &[p])
                }
            } else if dial.xq_vec {
                let p = g.e(OP_ACCESS_CHAIN, g.ptr_sb_x, &[xq, c_u0, cc]);
                let v = g.e(OP_LOAD, uvec4, &[p]);
                g.e(OP_COMPOSITE_EXTRACT, uint, &[v, l])
            } else {
                let tbase = g.e(OP_IMUL, uint, &[c_kq, ct_ref[t]]);
                let i4 = g.e(OP_IMUL, uint, &[cc, c4]);
                let mut xqi = g.e(OP_IADD, uint, &[tbase, i4]);
                if l > 0 {
                    xqi = g.e(OP_IADD, uint, &[xqi, c_l]);
                }
                g.load_u(xq, xqi)
            }
        };
        // the activation word of token t at code word `cc` as a uvec4 (xq_vec, not shared)
        let load_x4 = |g: &mut Pg, t: usize, cc: u32| -> u32 {
            let tbase = g.e(OP_IMUL, uint, &[c_k16, ct_ref[t]]);
            let idx = g.e(OP_IADD, uint, &[tbase, cc]);
            let p = g.e(OP_ACCESS_CHAIN, g.ptr_sb_x, &[xq, c_u0, idx]);
            g.e(OP_LOAD, uvec4, &[p])
        };
        // the sub-block epilogue for block `gb` of the group: dqv += SX·float(accq), xsv += XS
        let epilogue = |g: &mut Pg, gb: u32, set: usize| {
            for t in 0..tokens {
                let tb = g.e(OP_IMUL, uint, &[c_blocks, ct_ref[t]]);
                let idx = g.e(OP_IADD, uint, &[tb, gb]);
                let (sxv, xsv1) = if dial.shared {
                    let ps = g.e(OP_ACCESS_CHAIN, g.ptr_wg_f, &[g.sh_sx, gb]);
                    let px = g.e(OP_ACCESS_CHAIN, g.ptr_wg_f, &[g.sh_xs, gb]);
                    (g.e(OP_LOAD, float, &[ps]), g.e(OP_LOAD, float, &[px]))
                } else {
                    (g.load_f(sx, idx), g.load_f(xs, idx))
                };
                for i in 0..rows {
                    let it = i * tokens + t;
                    let accqs = g.e(OP_LOAD, sint, &[accq[set][it]]);
                    let accqf = g.e(OP_CONVERT_S_TO_F, float, &[accqs]);
                    let dq = g.e(OP_FMUL, float, &[sxv, accqf]);
                    let dq0 = g.e(OP_LOAD, float, &[dqv[it]]);
                    let dq1 = g.e(OP_FADD, float, &[dq0, dq]);
                    g.ins(OP_STORE, &[dqv[it], dq1]);
                    let xs0 = g.e(OP_LOAD, float, &[xsv[it]]);
                    let xs1 = g.e(OP_FADD, float, &[xs0, xsv1]);
                    g.ins(OP_STORE, &[xsv[it], xs1]);
                }
            }
        };

        if dial.unroll {
            // the group's 8 code words per row and 8 activation word-vectors per token, first
            let t1 = self.e(OP_IMUL, uint, &[bb, c_u8]);
            let mut wv: Vec<Vec<u32>> = Vec::new();
            for i in 0..rows {
                let mut v = Vec::new();
                for (jp, cjp) in cs_ref.iter().enumerate().take(8) {
                    let cc = self.e(OP_IADD, uint, &[t1, *cjp]);
                    v.push(load_w(self, cc, i));
                    let _ = jp;
                }
                wv.push(v);
            }
            let mut x4: Vec<Vec<u32>> = Vec::new();
            if dial.xq_vec && !dial.shared {
                for t in 0..tokens {
                    let mut v = Vec::new();
                    for cjp in cs_ref.iter().take(8) {
                        let cc = self.e(OP_IADD, uint, &[t1, *cjp]);
                        v.push(load_x4(self, t, cc));
                    }
                    x4.push(v);
                }
            }
            for sb in 0..4usize {
                for it in 0..nt {
                    self.ins(OP_STORE, &[accq[sb][it], c_s0]);
                }
                for j in 0..2u32 {
                    let jp = (sb * 2) as u32 + j;
                    for l in 0..4u32 {
                        for t in 0..tokens {
                            let xw = if dial.xq_vec && !dial.shared {
                                self.e(OP_COMPOSITE_EXTRACT, uint, &[x4[t][jp as usize], l])
                            } else {
                                let cc = self.e(OP_IADD, uint, &[t1, cs_ref[jp as usize]]);
                                load_x(self, t, cc, l)
                            };
                            for i in 0..rows {
                                let src = self.phase(wv[i][jp as usize], l);
                                let dot = self.e(OP_SUDOT, sint, &[xw, src, PACKED_VEC_4X8]);
                                let it = i * tokens + t;
                                let a0 = self.e(OP_LOAD, sint, &[accq[sb][it]]);
                                let a1 = self.e(OP_IADD, sint, &[a0, dot]);
                                self.ins(OP_STORE, &[accq[sb][it], a1]);
                            }
                        }
                    }
                }
                let gb4 = self.e(OP_IMUL, uint, &[bb, c_u4]);
                let gb = self.e(OP_IADD, uint, &[gb4, cs_ref[sb]]);
                epilogue(self, gb, sb);
            }
        } else {
            // the default kernel's loops, per row and token
            let (sb, s_blocks) = self.loop_open(sbvar, c_u4);
            for it in 0..nt {
                self.ins(OP_STORE, &[accq[0][it], c_s0]);
            }
            let (jj, j_blocks) = self.loop_open(jvar, c_u2);
            let t1 = self.e(OP_IMUL, uint, &[bb, c_u8]);
            let t2 = self.e(OP_IMUL, uint, &[sb, c_u2]);
            let t3 = self.e(OP_IADD, uint, &[t1, t2]);
            let cc = self.e(OP_IADD, uint, &[t3, jj]);
            let wv: Vec<u32> = (0..rows).map(|i| load_w(self, cc, i)).collect();
            for l in 0..4u32 {
                for t in 0..tokens {
                    let xw = load_x(self, t, cc, l);
                    for i in 0..rows {
                        let src = self.phase(wv[i], l);
                        let dot = self.e(OP_SUDOT, sint, &[xw, src, PACKED_VEC_4X8]);
                        let it = i * tokens + t;
                        let a0 = self.e(OP_LOAD, sint, &[accq[0][it]]);
                        let a1 = self.e(OP_IADD, sint, &[a0, dot]);
                        self.ins(OP_STORE, &[accq[0][it], a1]);
                    }
                }
            }
            self.loop_close(jvar, j_blocks);
            let gb4 = self.e(OP_IMUL, uint, &[bb, c_u4]);
            let gb = self.e(OP_IADD, uint, &[gb4, sb]);
            epilogue(self, gb, 0);
            self.loop_close(sbvar, s_blocks);
        }
        // the group epilogue: acc += d·(dq − xs), d the file's f16 of this (group, row)
        for i in 0..rows {
            let rh = self.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[row[i], c_u1]);
            let dm1 = self.e(OP_IMUL, uint, &[bb, c_mrow]);
            let dmidx = self.e(OP_IADD, uint, &[dm1, rh]);
            let dmw = self.load_u(dm, dmidx);
            let unp = self.e(OP_EXT_INST, vec2f, &[glsl, GLSL_UNPACK_HALF2X16, dmw]);
            let dv0 = self.e(OP_COMPOSITE_EXTRACT, float, &[unp, 0]);
            let dv1 = self.e(OP_COMPOSITE_EXTRACT, float, &[unp, 1]);
            let par = self.e(OP_BITWISE_AND, uint, &[row[i], c_u1]);
            let odd = self.e(OP_I_EQUAL, bool_t, &[par, c_u1]);
            let dv = self.e(OP_SELECT, float, &[odd, dv1, dv0]);
            for t in 0..tokens {
                let it = i * tokens + t;
                let dqg = self.e(OP_LOAD, float, &[dqv[it]]);
                let xsg = self.e(OP_LOAD, float, &[xsv[it]]);
                let diff = self.e(OP_FSUB, float, &[dqg, xsg]);
                let term = self.e(OP_FMUL, float, &[dv, diff]);
                let acc0 = self.e(OP_LOAD, float, &[accv[it]]);
                let acc1 = self.e(OP_FADD, float, &[acc0, term]);
                self.ins(OP_STORE, &[accv[it], acc1]);
            }
        }
        self.loop_close(cvar, g_blocks);
        if split == 1 {
            for i in 0..rows {
                for t in 0..tokens {
                    let it = i * tokens + t;
                    let accf = self.e(OP_LOAD, float, &[accv[it]]);
                    let oidx1 = self.e(OP_IMUL, uint, &[c_m, ct_ref[t]]);
                    let oidx = self.e(OP_IADD, uint, &[oidx1, row[i]]);
                    let pout = self.e(OP_ACCESS_CHAIN, self.ptr_sb_f, &[out, c_u0, oidx]);
                    self.ins(OP_STORE, &[pout, accf]);
                }
            }
        }
        self.ins(OP_BRANCH, &[endif_l]);
        self.ins(OP_LABEL, &[endif_l]);
        if split > 1 {
            // every lane publishes its partial; the segment-0 lane sums them in segment order
            let l = self.e(OP_LOAD, uint, &[self.lid]);
            let lr = self.e(OP_IMUL, uint, &[l, c_rows]);
            for i in 0..rows {
                let lri = self.e(OP_IADD, uint, &[lr, cs_ref[i]]);
                let base = self.e(OP_IMUL, uint, &[lri, c_tokens]);
                for t in 0..tokens {
                    let idx = self.e(OP_IADD, uint, &[base, ct_ref[t]]);
                    let p = self.e(OP_ACCESS_CHAIN, self.ptr_wg_f, &[self.sh_acc, idx]);
                    let v = self.e(OP_LOAD, float, &[accv[i * tokens + t]]);
                    self.ins(OP_STORE, &[p, v]);
                }
            }
            self.wg_barrier();
            let seg0 = self.e(OP_I_EQUAL, bool_t, &[seg, c_u0]);
            let cond = self.e(OP_LOGICAL_AND, bool_t, &[in_range, seg0]);
            let (then2, endif2) = (self.id(), self.id());
            self.ins(OP_SELECTION_MERGE, &[endif2, 0]);
            self.ins(OP_BRANCH_CONDITIONAL, &[cond, then2, endif2]);
            self.ins(OP_LABEL, &[then2]);
            for i in 0..rows {
                for t in 0..tokens {
                    let (ct, ci) = (ct_ref[t], cs_ref[i]);
                    // sh_acc[((lane + s)·rows + i)·tokens + t]
                    let slot = |g: &mut Pg, lane: u32| -> u32 {
                        let lr2 = g.e(OP_IMUL, uint, &[lane, c_rows]);
                        let lri = g.e(OP_IADD, uint, &[lr2, ci]);
                        let base = g.e(OP_IMUL, uint, &[lri, c_tokens]);
                        g.e(OP_IADD, uint, &[base, ct])
                    };
                    let sl = slot(self, l);
                    let p = self.e(OP_ACCESS_CHAIN, self.ptr_wg_f, &[self.sh_acc, sl]);
                    let mut acc = self.e(OP_LOAD, float, &[p]);
                    for cse in cs_ref.iter().take(split).skip(1) {
                        let ls = self.e(OP_IADD, uint, &[l, *cse]);
                        let idx = slot(self, ls);
                        let p = self.e(OP_ACCESS_CHAIN, self.ptr_wg_f, &[self.sh_acc, idx]);
                        let v = self.e(OP_LOAD, float, &[p]);
                        acc = self.e(OP_FADD, float, &[acc, v]);
                    }
                    let oidx1 = self.e(OP_IMUL, uint, &[c_m, ct]);
                    let oidx = self.e(OP_IADD, uint, &[oidx1, row[i]]);
                    let pout = self.e(OP_ACCESS_CHAIN, self.ptr_sb_f, &[out, c_u0, oidx]);
                    self.ins(OP_STORE, &[pout, acc]);
                }
            }
            self.ins(OP_BRANCH, &[endif2]);
            self.ins(OP_LABEL, &[endif2]);
        }
    }

    fn loop_close_step(&mut self, cvar: u32, blocks: (u32, u32, u32), step: u32) {
        let (hdr, cont, merge) = (blocks.0, blocks.1, blocks.2);
        self.ins(OP_BRANCH, &[cont]);
        self.ins(OP_LABEL, &[cont]);
        let c = self.e(OP_LOAD, self.uint, &[cvar]);
        let cn = self.e(OP_IADD, self.uint, &[c, step]);
        self.ins(OP_STORE, &[cvar, cn]);
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[merge]);
    }
}
