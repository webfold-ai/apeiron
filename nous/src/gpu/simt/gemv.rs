//! simt::gemv — the float-carrier GEMM family: the carrier-dial GEMV fold, the two training
//! matvecs (batched GEMV, the dW transpose-contract) and the cooperative-matrix (tensor-core)
//! tiled GEMM with its f16 operand cast. Cut verbatim from `simt.rs`.

use super::*;

/// **The GEMV kernel module — one builder, the carrier is the dial.**
/// `y[r] = Σ_k W[k·M + r] · x[k]` (W column-major), one invocation per row, fp32 accumulate.
///
/// The licenses are theorems (sanguine): `SplitReduce.splitk_exact` (the windowed fold at
/// the emitted bounds) · `stage2_is_the_same_fold` · `colmajor_unit_stride` /
/// `colmajor_reads_once` (at M/pack for packed carriers — one u32 word carries `pack`
/// consecutive rows, shared through L1) · `SealChartFold.fold_in_the_seed_chart` (chart
/// carriers: d·(Σ q·x) + m·(Σ x) per block, the FMA at the block boundary only) ·
/// `MemoryLevelParallelism.latency_hidden` (split-K restores in-flight depth) ·
/// `FusionCost.reduce_fusion_serializes` (the REDUCE stays fanned).
///
/// Bindings at set 0 — direct: 0 = W, 1 = x, 2 = y. Chart: 0 = Wq (u32 words),
/// 1 = x, 2 = y, 3 = DM (INTERLEAVED d,m pairs per (block, row) — one cache line per
/// block-param read, the `GroupProbe.fused_payload_from_one_cell` move: split arrays force
/// a second line), 4 = XS (`Σ_block x`, data). The lattice carriers (`IQ4_XS`, `IQ4_NL`)
/// bind DM as u32 words, one per (block, row): `f16(d) | sub<<16 | sub<<24`, the stored
/// block's own scale bits (`pack_iq4_xs_raw`). The kernel unpacks `d` and sign-extends the
/// sub-scale byte itself (`dl = d·(ls − 32)`, llama.cpp `dequantize_row_iq4_xs`); the host
/// prepares no f32 pair. XS stays bound and unread: a lattice block has no min term. `Q5_K` as
/// stored (`Carrier::Q5K`, Orca item 728) binds the same u32 words: six per 32-block (the four
/// nibble words, the fifth-bit word, the `(sc, m)` pair) and `dm = f16(d) | f16(dmin)<<16`, and
/// decodes every weight as `d·sc·q − dmin·m` from those fields — llama.cpp's order, nothing
/// rounded. Chart carriers require `k % 32 == 0`, packed carriers `m % pack == 0`.
///
/// Split-K (`segments > 1`): 2D grid, windows in elements (direct) or blocks (chart, so
/// every block lives in one window); partials at `y[s·M + r]`; stage 2 is THIS module at
/// `(m, segments, local, 1, F32)` over the partials with a ones-vector.
pub fn gemv_module(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u32> {
    gemv_module_impl(m, k, local, segments, carrier, None)
}

/// **The MoE variant: the SAME fold, with the weight base chosen per dispatch-row by a buffer.**
///
/// A decode command buffer is recorded once and replayed every token, so a data-dependent expert
/// choice cannot be a descriptor offset — it has to be resolved inside the shader. This reuses the
/// split-K machinery wholesale rather than adding a second grid convention: `gid.y` is the SLOT
/// (0..n_used) instead of a k-window, the output already lands at `y[s·M + r]` exactly as partials
/// do, and the only new work is two `IADD`s and one indirect load.
///
/// `expert = SEL[gid.y]`, then the chart is read at `expert·words_per_expert + …` and its scales at
/// `expert·dm_per_expert + …`. Each expert's chart is therefore a CONTIGUOUS block — the same
/// layout `load_model_moe` keeps on the host, and the same one an expert cache moves as a single
/// transfer (`results/moe-route-locality.md`: 1.46 MB at 96% of bulk PCIe bandwidth).
///
/// `dm_per_expert` is ONE EXPERT'S scale face, and its size is the carrier's: on the f32 pair
/// face (`Q8`, `Q4`, `Q2`, one `d` and one `m` per (block, row)) it is `2·(k/32)·m` words; for a
/// lattice carrier (`IQ4_XS`, `IQ4_NL`, one u32 per (block, row)) it is `(k/32)·m` words — `n`,
/// not `2n`. Passing the f32 figure for a lattice chart makes every expert but the first read
/// the next expert's scales: a wrong number of the right shape. `tests/iq4_moe_gemv.rs` executes
/// both forms on real blocks against the per-expert CPU carrier.
///
/// Bindings extend the chart set by one: 5 = SEL (u32 runtime array, `n_used` entries).
/// `m` is the per-EXPERT row count, not the concatenated total. Dispatch
/// `groups = (ceil(m/local), n_used)`.
pub fn gemv_moe_module(
    m: u32,
    k: u32,
    local: u32,
    carrier: Carrier,
    words_per_expert: u32,
    dm_per_expert: u32,
) -> Vec<u32> {
    gemv_module_impl(
        m,
        k,
        local,
        1,
        carrier,
        Some((words_per_expert, dm_per_expert)),
    )
}

/// The MoE module as bytes.
pub fn gemv_moe_bytes(
    m: u32,
    k: u32,
    local: u32,
    carrier: Carrier,
    words_per_expert: u32,
    dm_per_expert: u32,
) -> Vec<u8> {
    gemv_moe_module(m, k, local, carrier, words_per_expert, dm_per_expert)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

fn gemv_module_impl(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: Carrier,
    moe: Option<(u32, u32)>,
) -> Vec<u32> {
    let q5k = carrier == Carrier::Q5K; // Q5_K as stored: six words + the (d, dmin) dm per block
    let iq = carrier.is_iq_lattice();
    let iq3 = matches!(carrier, Carrier::IQ3_XXS | Carrier::IQ3_S); // 4-lane entries, a third word
    let iq1m = carrier == Carrier::IQ1_M; // two scale codes, a per-group delta sign
                                          // the IQ charts (and Q5_K) are block-level u32 words (one to six per 32-block per
                                          // row): the row algebra is the dense one (one word per row), the buffer is the packed
                                          // u32 one
    let pack = if iq || q5k { 1 } else { carrier.pack() };
    assert!(
        moe.is_none() || carrier.is_chart(),
        "the MoE gemv indexes a CHART's words and scales; a direct carrier has no per-expert stride"
    );
    // `gid.y` is either the k-window (split-K) or the expert slot (MoE) — never both, because the
    // output index `s·M + r` means one thing at a time.
    assert!(
        moe.is_none() || segments == 1,
        "split-K and MoE both claim gid.y"
    );
    // the 2D-grid prologue is shared: split-K needs the window, MoE needs the slot
    let grid_y = segments > 1 || moe.is_some();
    let chart = carrier.is_chart();
    assert!(m % pack == 0, "m must be divisible by the carrier pack");
    assert!(!chart || k % 32 == 0, "chart carriers need k % 32 == 0");
    let blocks = k / 32;
    // the outer counter's range: elements (direct) or blocks (chart)
    let span = if chart { blocks } else { k };

    // ── ids, hand-laid; `module_walks` + spirv-val gate the layout ──
    const VOID: u32 = 1;
    const FNTY: u32 = 2;
    const UINT: u32 = 3;
    const FLOAT: u32 = 4;
    const BOOL: u32 = 5;
    const UVEC3: u32 = 6;
    const PTR_IN_UVEC3: u32 = 7;
    const GID: u32 = 8;
    const RTA_F: u32 = 9;
    const BUF_F: u32 = 10;
    const PTR_SB_BUF_F: u32 = 11;
    const RTA_U: u32 = 12;
    const BUF_U: u32 = 13;
    const PTR_SB_BUF_U: u32 = 14;
    const W: u32 = 15;
    const X: u32 = 16;
    const OUT: u32 = 17;
    const DM: u32 = 18;
    const XS: u32 = 19;
    const PTR_SB_F: u32 = 20;
    const PTR_SB_U: u32 = 21;
    const PTR_FN_U: u32 = 22;
    const PTR_FN_F: u32 = 23;
    const VEC2F: u32 = 24; //   F16 unpack target
    const GLSL: u32 = 25; //    F16: OpExtInstImport "GLSL.std.450"
    const C_U0: u32 = 26;
    const C_U1: u32 = 27;
    const C_M: u32 = 28;
    const C_WORDS: u32 = 29; // M / pack — the packed row stride
    const C_SPAN: u32 = 30; //  the outer range: K (direct) or K/32 (chart)
    const C_32: u32 = 31;
    const C_LOGP: u32 = 32; //  log2 pack (wordcol shift)
    const C_LMASK: u32 = 33; // pack − 1 (lane mask)
    const C_LOGW: u32 = 34; // log2(32 / pack) (lane → bit-shift multiplier)
    const C_QMASK: u32 = 35;
    const C_F0: u32 = 36;
    const C_SEG: u32 = 37; //   window length (elements or blocks)
    const MAIN: u32 = 38;
    const B_ENTRY: u32 = 39;
    const CVAR: u32 = 40; //    the outer counter (k or b)
    const JVAR: u32 = 41; //    chart inner counter
    const ACCVAR: u32 = 42;
    const ACCQVAR: u32 = 43; // chart code fold
    const GIDV: u32 = 44;
    const R: u32 = 45;
    const WORDCOL: u32 = 46;
    const LANE: u32 = 47;
    const SHAMT: u32 = 48;
    const IN_RANGE: u32 = 49;
    const S: u32 = 50;
    const W0: u32 = 51;
    const WEND_RAW: u32 = 52;
    const OVER: u32 = 53;
    const WEND: u32 = 54;
    const OI1: u32 = 55;
    const OI2: u32 = 56;
    const B_THEN: u32 = 57;
    const B_ENDIF: u32 = 58;
    const B_OHDR: u32 = 59;
    const B_OCHK: u32 = 60;
    const B_OBODY: u32 = 61;
    const B_OCONT: u32 = 62;
    const B_OMERGE: u32 = 63;
    const OCHK_C: u32 = 64;
    const OCOND: u32 = 65;
    const BB: u32 = 66; //      outer counter in the body
                        // chart block prelude (DM fused + XS)
    const DM1: u32 = 67;
    const DM2: u32 = 68;
    const DMIDX: u32 = 69;
    const DMIDX1: u32 = 70;
    const PD: u32 = 71;
    const DV: u32 = 72;
    const PM: u32 = 73;
    const MV: u32 = 74;
    const PXS: u32 = 75;
    const XSV: u32 = 76;
    const B_IHDR: u32 = 77;
    const B_ICHK: u32 = 78;
    const B_IBODY: u32 = 79;
    const B_ICONT: u32 = 80;
    const B_IMERGE: u32 = 81;
    const JJ: u32 = 82;
    const ICOND: u32 = 83;
    const KB: u32 = 84;
    const KKI: u32 = 85; //     chart: element index b·32 + j
                         // the element decode fragment (one site per module)
    const WIDX1: u32 = 86;
    const WIDX: u32 = 87;
    const PW: u32 = 88;
    const WRAW: u32 = 89; //    f32 value (F32) or u32 word (packed)
    const UNPACKED: u32 = 90; // F16: vec2
    const SHIFTED: u32 = 91; // Q: word >> shamt
    const Q: u32 = 92; //       Q: masked code
    const WVAL: u32 = 93; //    the decoded f32 weight
    const PX: u32 = 94;
    const XV: u32 = 95;
    const PROD: u32 = 96;
    const A0: u32 = 97;
    const A1: u32 = 98;
    const CTR2: u32 = 99;
    const CTRN: u32 = 100;
    // chart inner counter inc + block epilogue
    const J2: u32 = 101;
    const JN: u32 = 102;
    const ACCQF: u32 = 103;
    const DQ: u32 = 104;
    const MXS: u32 = 105;
    const SUM2: u32 = 106;
    const AB0: u32 = 107;
    const AB1: u32 = 108;
    const ACCF: u32 = 109;
    const POUT: u32 = 110;
    // MoE-only ids (unused, and un-emitted, when `moe` is None)
    const SEL: u32 = 111; //     binding 5: the selected expert per slot
    const PSEL: u32 = 112;
    const EIDX: u32 = 113; //    SEL[gid.y]
    const WBASE: u32 = 114; //   expert · words_per_expert
    const DMBASE: u32 = 115; //  expert · dm_per_expert
    const C_WPE: u32 = 116;
    const C_DMPE: u32 = 117;
    const WIDX2: u32 = 118; //   chart index before the expert base is added
    const DMIDX2: u32 = 119;
    const BOUND: u32 = 120;
    // IQ4_XS-only ids: the 16-entry lattice as a function-local f32 array, plus its index chain.
    // Emitted only for `Carrier::IQ4_XS`, so every other module keeps its byte-identical layout.
    const FLOAT16: u32 = 121; //  [16 x f32]
    const C_16: u32 = 122;
    const LATTICE: u32 = 123; //  OpConstantComposite of the 16 lattice values
    const PTR_FN_ARR: u32 = 124;
    const ARR: u32 = 125; //      the function-local table
    const PARR: u32 = 126; //     OpAccessChain into it
    const C_L0: u32 = 127; //     127..142: the 16 lattice values
    const LT: u32 = 143; //      the looked-up lattice value before the sub-scale
    const DMW: u32 = 144; //     lattice: the u32 dm word (f16 d | sub<<16 | sub<<24)
    const DMUNP: u32 = 145; //   UnpackHalf2x16(dmw): .x is d, .y is the sub-scale byte (unused)
    const SB: u32 = 146; //     dmw >> 16
    const SB8: u32 = 147; //    SB & 0xFF: the signed sub-scale byte, unsigned
    const XR: u32 = 148; //     SB8 ^ 0x80
    const SUBW: u32 = 149; //   XR + 0xFFFFFF80 (wrapping): the sign-extended i8 as u32
    const SUBS: u32 = 150; //   OpBitcast to SINT
    const SINT: u32 = 151; //   OpTypeInt 32 1 — the sub-scale's signed type
    const C_80: u32 = 152; //    0x80
    const C_NEG80: u32 = 153; // 0xFFFFFF80
    const C_FF: u32 = 154; //   0xFF
    const C_S16: u32 = 155; //  16: the sub-scale byte's bit offset
    const DMIDX3: u32 = 156; // b·M + r + expert·dm_per_expert (the lattice MoE word index)
    const IQ4_BOUND: u32 = 157;
    // IQ-lattice-only ids (160..259): the lattice and sign tables in WORKGROUP shared memory,
    // copied from two bound FORMAT-constant buffers at entry, the per-element index chain and the
    // two 16-lane slopes. Emitted only for an IQ carrier.
    const IQ_BOUND: u32 = 700;
    const IQ_T0: u32 = 250; //   the per-element SSA temporaries, allocated from here (≤ 70)
    const IQLUT_TY: u32 = 160; // [entries·words_per_entry x u32] in Workgroup
    const IQKS_TY: u32 = 161; //  [32 x u32] in Workgroup
    const PTR_WG_LUT: u32 = 162;
    const PTR_WG_KS: u32 = 163;
    const PTR_WG_U: u32 = 164;
    const LUT_VAR: u32 = 165;
    const KS_VAR: u32 = 166;
    const LUTBUF: u32 = 167; //  binding: the lattice constant
    const KSBUF: u32 = 168; //   binding: the 128 sign patterns
    const C_I2N: u32 = 169;
    const C_IKS: u32 = 170;
    const C_LOCAL: u32 = 171;
    const C_WSTRIDE: u32 = 172; // m·words_per_block
    const C_5I: u32 = 173;
    const C_31I: u32 = 174;
    const C_3I: u32 = 175;
    const C_7I: u32 = 176;
    const C_4I: u32 = 177;
    const C_16I: u32 = 178;
    const C_2I: u32 = 179;
    const C_8I: u32 = 180;
    const C_24I: u32 = 181;
    const C_28I: u32 = 182;
    const C_9I: u32 = 183;
    const C_20I: u32 = 184;
    const C_6I: u32 = 185;
    const C_14I: u32 = 186;
    const C_21I: u32 = 187;
    const C_7F: u32 = 188;
    const C_FFFF: u32 = 189;
    const C_511: u32 = 190;
    const C_300: u32 = 191;
    const C_HALF: u32 = 192; //  f32 0.5
    const C_QUART: u32 = 193; // f32 0.25
    const C_8F: u32 = 194; //   f32 8
    const C_1F: u32 = 195; //   f32 1
    const C_2F: u32 = 196; //   f32 2
    const SGID: u32 = 200;
    const SLID: u32 = 201;
    const SI: u32 = 202;
    const SCOND: u32 = 203;
    const SPTR: u32 = 204;
    const SV: u32 = 205;
    const SI2: u32 = 206;
    const SIN: u32 = 207;
    const SL_HDR: u32 = 208;
    const SL_CHK: u32 = 209;
    const SL_BODY: u32 = 210;
    const SL_CONT: u32 = 211;
    const SL_MERGE: u32 = 212;
    const SK_HDR: u32 = 213;
    const SK_CHK: u32 = 214;
    const SK_BODY: u32 = 215;
    const SK_CONT: u32 = 216;
    const SK_MERGE: u32 = 217;
    const SGIDX: u32 = 231; //  gid.x before the modulo (SSA: SLID is the remainder)
    const SCOND2: u32 = 232; // the sign-pattern staging loop's own ids (SSA: the lattice loop's are above)
    const SPTR2: u32 = 233;
    const SV2: u32 = 234;
    const SI2B: u32 = 235;
    const SIN2: u32 = 236;
    const SPTRW: u32 = 237; // the workgroup-side pointer of the lattice loop
    const SPTRW2: u32 = 238; // of the sign-pattern loop
    const SV3: u32 = 239; //  the continue-block's reload of the index (SSA)
    const SV3B: u32 = 240;
    const IQSUB0T: u32 = 241; // the shifted dm word before its mask (SSA)
    const IQSUB1T: u32 = 242;
    const IQSL0T: u32 = 243; // d·(0.5 + sub) before the ·0.25
    const IQSL1T: u32 = 244; // the second slope's
    const IQONET: u32 = 245; // 2·(dm >> 31) before 1 − that (SSA)
    const C_WGSCOPE: u32 = 246; // the Workgroup scope (2) as an id operand of OpControlBarrier
    const C_WGSEM: u32 = 247; //  AcquireRelease | WorkgroupMemory (0x108) as an id operand
    const C_FC: u32 = 248; //    0xf: the two 4-bit scale codes' mask
    const IQSUB0: u32 = 220; // the two scale codes (u32)
    const IQSUB1: u32 = 221;
    const IQSUB0F: u32 = 222; // f32
    const IQSUB1F: u32 = 223;
    const IQSC0: u32 = 224; //  0.5 + sub
    const IQSC1: u32 = 225;
    const IQSL0: u32 = 226; //  d·(0.5 + sub)·0.25 per half
    const IQSL1: u32 = 227;
    const IQCOND: u32 = 228; // dm >> 31 (IQ1_S delta sign)
    const IQCONDF: u32 = 229;
    const IQONE: u32 = 230; //  1 − 2·cond: the kernel-unit delta (±1)
                            // item 724's constants, emitted only for the carrier that reads them (the IQ2/IQ1 modules
                            // keep their bytes): the free ids below the SSA range. The slope's `add`, `mul` and `post`
                            // factors reuse C_HALF, C_1F, C_2F and C_QUART.
    const C_19I: u32 = 197; //  19 (the IQ1_M second scale code's bit offset)
    const C_100I: u32 = 198; // 0x100 (the IQ3_S ninth index bit's mask)
    const C_12I: u32 = 199; // 12 (the IQ1_M group-3 index field's shift)
    const IQSF0: u32 = 218; //  2·sub, the IQ3_S slope's scaled code (per half; SSA)
    const IQSF1: u32 = 219;
    const IQPW2: u32 = 249; //  WIDX + C_M, then IQPW2B = + C_M again: the IQ3_XXS scale word C's
    const IQPW2B: u32 = 159; //   index (the prelude, SSA)
    let iq4 = carrier == Carrier::IQ4_XS || carrier == Carrier::IQ4_NL;
    let lattice_carrier = iq4 || iq;
    // ── Q5_K-only ids (260..299): the block's fifth-bit and (sc, m) words, the two slopes
    // `d·sc` and `dmin·m` formed per block (both exact: an f16 times a six-bit integer), the word
    // index chain and the per-element SSA temporaries. Emitted only for `Carrier::Q5K`.
    const Q5K_WB: u32 = 260; //      6·BB
    const Q5K_WI4: u32 = 261;
    const Q5K_WI5: u32 = 262;
    const Q5K_WI4R: u32 = 263;
    const Q5K_WI5R: u32 = 264;
    const Q5K_WI4B: u32 = 265;
    const Q5K_WI5B: u32 = 266;
    const Q5K_PH: u32 = 267;
    const Q5K_PS: u32 = 268;
    const Q5K_HW: u32 = 269; //      the block's fifth-bit word
    const Q5K_SW: u32 = 270; //      the block's (sc, m) word
    const Q5K_SC: u32 = 271;
    const Q5K_SCF: u32 = 272;
    const Q5K_MT: u32 = 273;
    const Q5K_M: u32 = 274;
    const Q5K_MF: u32 = 275;
    const Q5K_D1: u32 = 276; //      d·sc, the group's slope
    const Q5K_M1: u32 = 277; //      dmin·m, the group's intercept
    const Q5K_DMIDX: u32 = 278; //   b·M + r + expert·dm_per_expert
    const C_Q5K_4I: u32 = 279; //   4: the fifth-bit word's slot
    const C_Q5K_5I: u32 = 281; //   5: the (sc, m) word's slot
    const C_Q5K_6I: u32 = 282; //   6: words per block
    const C_Q5K_3F: u32 = 283; //   0x3f: the six-bit code mask
    const C_Q5K_8I: u32 = 284; //   8: the min code's bit offset
    const Q5K_I4: u32 = 285; //     6·BB + 4
    const Q5K_I5: u32 = 286; //     6·BB + 5
    const Q5K_T0: u32 = 290; //     the per-element SSA temporaries, from here (< 320)
    const Q5K_BOUND: u32 = 320;
    // The id bound is a HEADER word, so widening it unconditionally would change the bytes of
    // every dense module ever emitted. The MoE ids only exist when the MoE arm does, and the
    // dense modules stay byte-identical — which is the whole point of sharing this builder.
    const BOUND_DENSE: u32 = 111;

    let mut w = vec![
        SPV_MAGIC,
        SPV_VERSION_1_3,
        0,
        if iq {
            IQ_BOUND
        } else if q5k {
            Q5K_BOUND
        } else if lattice_carrier {
            IQ4_BOUND
        } else if moe.is_some() {
            BOUND
        } else {
            BOUND_DENSE
        },
        0,
    ];
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    if carrier == Carrier::F16 || lattice_carrier || q5k {
        let glsl = lit_string("GLSL.std.450");
        w.push(((2 + glsl.len() as u32) << 16) | OP_EXT_INST_IMPORT);
        w.push(GLSL);
        w.extend(&glsl);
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
    w.extend([(4 << 16) | OP_DECORATE, RTA_F, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_F, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_F, 0, DEC_OFFSET, 0]);
    if pack > 1 || iq || q5k {
        w.extend([(4 << 16) | OP_DECORATE, RTA_U, DEC_ARRAY_STRIDE, 4]);
        w.extend([(3 << 16) | OP_DECORATE, BUF_U, DEC_BLOCK]);
        w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_U, 0, DEC_OFFSET, 0]);
    }
    let mut bindings: Vec<(u32, u32)> = if moe.is_some() {
        vec![(W, 0), (X, 1), (OUT, 2), (DM, 3), (XS, 4), (SEL, 5)]
    } else if chart {
        vec![(W, 0), (X, 1), (OUT, 2), (DM, 3), (XS, 4)]
    } else {
        vec![(W, 0), (X, 1), (OUT, 2)]
    };
    if iq {
        // the lattice and the sign patterns: bound FORMAT constants, after every chart binding
        let next = bindings.len() as u32;
        bindings.push((LUTBUF, next));
        bindings.push((KSBUF, next + 1));
    }
    for &(var, binding) in &bindings {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    // types / constants / variables
    w.extend([(2 << 16) | OP_TYPE_VOID, VOID]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, FNTY, VOID]);
    w.extend([(4 << 16) | OP_TYPE_INT, UINT, 32, 0]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, FLOAT, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, BOOL]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, UVEC3, UINT, 3]);
    if carrier == Carrier::F16 || lattice_carrier || q5k {
        w.extend([(4 << 16) | OP_TYPE_VECTOR, VEC2F, FLOAT, 2]);
    }
    if lattice_carrier {
        // The sub-scale byte is signed: the sign extension lands in SINT, then converts to f32.
        w.extend([(4 << 16) | OP_TYPE_INT, SINT, 32, 1]);
    }
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_IN_UVEC3, SC_INPUT, UVEC3]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_IN_UVEC3, GID, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_F, FLOAT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_F, RTA_F]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_BUF_F,
        SC_STORAGE_BUFFER,
        BUF_F,
    ]);
    if pack > 1 || iq || q5k {
        w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_U, UINT]);
        w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_U, RTA_U]);
        w.extend([
            (4 << 16) | OP_TYPE_POINTER,
            PTR_SB_BUF_U,
            SC_STORAGE_BUFFER,
            BUF_U,
        ]);
        w.extend([
            (4 << 16) | OP_TYPE_POINTER,
            PTR_SB_U,
            SC_STORAGE_BUFFER,
            UINT,
        ]);
    }
    let w_buf_ptr = if pack > 1 || iq || q5k {
        PTR_SB_BUF_U
    } else {
        PTR_SB_BUF_F
    };
    w.extend([(4 << 16) | OP_VARIABLE, w_buf_ptr, W, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, X, SC_STORAGE_BUFFER]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        PTR_SB_BUF_F,
        OUT,
        SC_STORAGE_BUFFER,
    ]);
    if chart {
        w.extend([
            (4 << 16) | OP_VARIABLE,
            // the lattice carriers (and Q5_K) read the stored scale word; every other chart
            // reads f32 pairs
            if lattice_carrier || q5k {
                PTR_SB_BUF_U
            } else {
                PTR_SB_BUF_F
            },
            DM,
            SC_STORAGE_BUFFER,
        ]);
        w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, XS, SC_STORAGE_BUFFER]);
    }
    if moe.is_some() {
        w.extend([
            (4 << 16) | OP_VARIABLE,
            PTR_SB_BUF_U,
            SEL,
            SC_STORAGE_BUFFER,
        ]);
    }
    if iq {
        // the lattice and the sign patterns in WORKGROUP shared memory (lengths are constants of
        // the module), and the two bound FORMAT-constant buffers they are copied from
        w.extend([
            (4 << 16) | OP_CONSTANT,
            UINT,
            C_I2N,
            carrier.lattice_entries() * carrier.lattice_words_per_entry(),
        ]);
        w.extend([(4 << 16) | OP_TYPE_ARRAY, IQLUT_TY, UINT, C_I2N]);
        w.extend([(4 << 16) | OP_CONSTANT, UINT, C_IKS, 32]);
        w.extend([(4 << 16) | OP_TYPE_ARRAY, IQKS_TY, UINT, C_IKS]);
        w.extend([
            (4 << 16) | OP_TYPE_POINTER,
            PTR_WG_LUT,
            SC_WORKGROUP,
            IQLUT_TY,
        ]);
        w.extend([
            (4 << 16) | OP_TYPE_POINTER,
            PTR_WG_KS,
            SC_WORKGROUP,
            IQKS_TY,
        ]);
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
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_F,
        SC_STORAGE_BUFFER,
        FLOAT,
    ]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_U, SC_FUNCTION, UINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_F, SC_FUNCTION, FLOAT]);
    if iq4 {
        // The array length is a constant operand of `OpTypeArray`, so it is defined here, in
        // the type section, and not in the later constant run.
        w.extend([(4 << 16) | OP_CONSTANT, UINT, C_16, 16]);
        w.extend([(4 << 16) | OP_TYPE_ARRAY, FLOAT16, FLOAT, C_16]);
        w.extend([
            (4 << 16) | OP_TYPE_POINTER,
            PTR_FN_ARR,
            SC_FUNCTION,
            FLOAT16,
        ]);
    }
    let mut consts: Vec<(u32, u32)> = vec![(C_U0, 0), (C_U1, 1), (C_M, m), (C_SPAN, span)];
    if pack > 1 {
        consts.extend([
            (C_WORDS, m / pack),
            (C_LOGP, pack.trailing_zeros()),
            (C_LMASK, pack - 1),
            (C_LOGW, (32 / pack).trailing_zeros()),
        ]);
    }
    if chart {
        consts.extend([(C_32, 32u32), (C_QMASK, carrier.qmask())]);
    }
    if lattice_carrier {
        consts.extend([
            (C_80, 0x80u32),
            (C_NEG80, 0xffff_ff80),
            (C_FF, 0xff),
            (C_S16, 16),
        ]);
    }
    if q5k {
        consts.extend([
            (C_Q5K_4I, 4),
            (C_Q5K_5I, 5),
            (C_Q5K_6I, 6),
            (C_Q5K_3F, 0x3f),
            (C_Q5K_8I, 8),
        ]);
    }
    if iq || q5k {
        // the element index algebra (block, lane, chunk, nibble shift) is the IQ arm's
        consts.extend([
            (C_5I, 5),
            (C_31I, 31),
            (C_3I, 3),
            (C_7I, 7),
            (C_4I, 4),
            (C_2I, 2),
        ]);
    }
    if q5k {
        consts.push((C_FC, 0xf));
    }
    if iq {
        consts.extend([
            (C_WSTRIDE, m * carrier.words_per_block()),
            (C_LOCAL, local),
            (C_31I, 31),
            (C_3I, 3),
            (C_7I, 7),
            (C_4I, 4),
            (C_16I, 16),
            (C_2I, 2),
            (C_8I, 8),
            (C_24I, 24),
            (C_28I, 28),
            (C_9I, 9),
            (C_20I, 20),
            (C_6I, 6),
            (C_14I, 14),
            (C_21I, 21),
            (C_7F, 0x7f),
            (C_FFFF, 0xffff),
            (C_511, 511),
            (C_300, 0x300),
            (C_WGSCOPE, SCOPE_WORKGROUP),
            (C_WGSEM, SEM_WG_ACQREL),
            (C_FC, 0xf),
        ]);
        // the IQ1_M second scale code's offset and group-3 field shift; the IQ3_S ninth index bit
        if iq1m {
            consts.push((C_19I, 19));
            consts.push((C_12I, 12));
        }
        if carrier == Carrier::IQ3_S {
            consts.push((C_100I, 0x100));
        }
    }
    if segments > 1 {
        consts.push((C_SEG, span.div_ceil(segments)));
    }
    if let Some((wpe, dmpe)) = moe {
        consts.extend([(C_WPE, wpe), (C_DMPE, dmpe)]);
    }
    for (id, v) in consts {
        w.extend([(4 << 16) | OP_CONSTANT, UINT, id, v]);
    }
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_F0, 0f32.to_bits()]);
    if iq {
        for (id, v) in [
            (C_HALF, 0.5f32),
            (C_QUART, 0.25f32),
            (C_8F, 8.0f32),
            (C_1F, 1.0f32),
            (C_2F, 2.0f32),
        ] {
            w.extend([(4 << 16) | OP_CONSTANT, FLOAT, id, v.to_bits()]);
        }
    }
    if iq4 {
        let mut i = 0u32;
        while i < 16 {
            let v = f32::from(crate::format::quant::KVALUES_IQ4NL[i as usize]);
            w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_L0 + i, v.to_bits()]);
            i += 1;
        }
        let mut cc = vec![(19 << 16) | OP_CONSTANT_COMPOSITE, FLOAT16, LATTICE];
        let mut i = 0u32;
        while i < 16 {
            cc.push(C_L0 + i);
            i += 1;
        }
        w.extend(cc);
    }
    // main / entry
    w.extend([(5 << 16) | OP_FUNCTION, VOID, MAIN, 0, FNTY]);
    w.extend([(2 << 16) | OP_LABEL, B_ENTRY]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, CVAR, SC_FUNCTION]);
    if chart {
        w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, JVAR, SC_FUNCTION]);
        w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCQVAR, SC_FUNCTION]);
    }
    if iq4 {
        w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_ARR, ARR, SC_FUNCTION]);
    }
    if iq {
        w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, SI, SC_FUNCTION]);
    }
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCVAR, SC_FUNCTION]);
    if iq4 {
        // After every OpVariable: SPIR-V requires all function variables to lead the first block.
        w.extend([(3 << 16) | OP_STORE, ARR, LATTICE]);
    }
    if iq {
        // the lattice staging: `gid.x % local`, two strided copies from the bound FORMAT constants
        // into workgroup shared memory, ONE barrier — before any divergent branch.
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
    if pack > 1 {
        // the pack algebra: r = pack·(r >> log p) + (r & (pack−1)); bit shift = lane·(32/pack)
        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, WORDCOL, R, C_LOGP]);
        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, LANE, R, C_LMASK]);
        w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, SHAMT, LANE, C_LOGW]);
    }
    if grid_y {
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, S, GIDV, 1]);
        if segments > 1 {
            w.extend([(5 << 16) | OP_IMUL, UINT, W0, S, C_SEG]);
            w.extend([(5 << 16) | OP_IADD, UINT, WEND_RAW, W0, C_SEG]);
            w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, OVER, C_SPAN, WEND_RAW]);
            w.extend([(6 << 16) | OP_SELECT, UINT, WEND, OVER, C_SPAN, WEND_RAW]);
        }
        if moe.is_some() {
            // expert = SEL[slot]; its chart and scales start at a whole-expert stride
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PSEL, SEL, C_U0, S]);
            w.extend([(4 << 16) | OP_LOAD, UINT, EIDX, PSEL]);
            w.extend([(5 << 16) | OP_IMUL, UINT, WBASE, EIDX, C_WPE]);
            w.extend([(5 << 16) | OP_IMUL, UINT, DMBASE, EIDX, C_DMPE]);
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
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    // outer loop (over elements for direct, blocks for chart)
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
        if segments > 1 { WEND } else { C_SPAN },
    ]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, OCOND, B_OBODY, B_OMERGE]);
    w.extend([(2 << 16) | OP_LABEL, B_OBODY]);
    w.extend([(4 << 16) | OP_LOAD, UINT, BB, CVAR]);

    // the element decode fragment: weight at element index `kid` → f32 in WVAL
    let decode = |w: &mut Vec<u32>, kid: u32| {
        if iq {
            // ── the IQ lattice element decode: the element's 32-lane block is `kid >> 5`; its
            // stored words A (and B, and the IQ3 C) sit at `(words_per_block·b)·m + r` in the
            // k-packed chart; the group is `(kid & 31) >> 3`, the lane `(kid & 31) & 7`, the
            // 16-lane half `(kid & 31) >> 4`. Ids are SSA: a running allocator from IQ_T0, one
            // definition per value.
            let mut n = IQ_T0;
            let mut id = || {
                let r = n;
                n += 1;
                r
            };
            let b = id();
            let wb = id();
            let wbb = id();
            let wa = id();
            let pa = id();
            let a = id();
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, b, kid, C_5I]);
            w.extend([(5 << 16) | OP_IMUL, UINT, wb, b, C_WSTRIDE]);
            if moe.is_some() {
                w.extend([(5 << 16) | OP_IADD, UINT, wbb, wb, WBASE]);
            } else {
                w.extend([(4 << 16) | OP_COPY_OBJECT, UINT, wbb, wb]);
            }
            w.extend([(5 << 16) | OP_IADD, UINT, wa, wbb, R]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, pa, W, C_U0, wa]);
            w.extend([(4 << 16) | OP_LOAD, UINT, a, pa]);
            let bw = if carrier.words_per_block() >= 2 {
                let w2 = id();
                let p2 = id();
                let b2 = id();
                w.extend([(5 << 16) | OP_IADD, UINT, w2, wa, C_M]);
                w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, p2, W, C_U0, w2]);
                w.extend([(4 << 16) | OP_LOAD, UINT, b2, p2]);
                b2
            } else {
                0
            };
            // the IQ3 charts' third word (the sign patterns, the sign-scale word for XXS)
            let cw = if iq3 {
                let w3 = id();
                let w3b = id();
                let p3 = id();
                let c3 = id();
                w.extend([(5 << 16) | OP_IADD, UINT, w3, wa, C_M]);
                w.extend([(5 << 16) | OP_IADD, UINT, w3b, w3, C_M]);
                w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, p3, W, C_U0, w3b]);
                w.extend([(4 << 16) | OP_LOAD, UINT, c3, p3]);
                c3
            } else {
                0
            };
            let j = id();
            let l = id();
            let jj = id();
            let h = id();
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, j, kid, C_31I]);
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, l, j, C_3I]);
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, jj, j, C_7I]);
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, h, j, C_4I]);
            // the lattice index and the sign source
            let (idx, sign, cond): (u32, Option<u32>, Option<u32>) = match carrier {
                Carrier::IQ2_XXS => {
                    let l8 = id();
                    let idx_s = id();
                    let idx = id();
                    let l7 = id();
                    let si_s = id();
                    let si = id();
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, l8, l, C_3I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, idx_s, a, l8]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, idx_s, C_FF]);
                    w.extend([(5 << 16) | OP_IMUL, UINT, l7, l, C_7I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, si_s, bw, l7]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, si, si_s, C_7F]);
                    (idx, Some(si), None)
                }
                Carrier::IQ2_XS => {
                    // uint16 lane l: of A for l < 2, of B for l >= 2
                    let lhi = id();
                    let low = id();
                    let src = id();
                    let sh = id();
                    let sh4 = id();
                    let q = id();
                    let q16 = id();
                    let idx = id();
                    let si = id();
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, lhi, l, C_U1]);
                    w.extend([(5 << 16) | OP_I_EQUAL, BOOL, low, lhi, C_U0]);
                    w.extend([(6 << 16) | OP_SELECT, UINT, src, low, a, bw]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sh, l, C_U1]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, sh4, sh, C_4I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, q, src, sh4]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, q16, q, C_FFFF]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, idx, q16, C_511]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, si, q16, C_9I]);
                    (idx, Some(si), None)
                }
                Carrier::IQ2_S => {
                    // 8 index bits of A, 2 of dm's qh byte at (8 − 2l); the sign is B's raw byte l
                    let l8 = id();
                    let lo_s = id();
                    let lo = id();
                    let qh = id();
                    let l2 = id();
                    let sh = id();
                    let hi_s = id();
                    let hi = id();
                    let idx = id();
                    let sb = id();
                    let sby = id();
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, l8, l, C_3I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, lo_s, a, l8]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, lo, lo_s, C_FF]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, qh, DMW, C_24I]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, l2, l, C_U1]);
                    w.extend([(5 << 16) | OP_ISUB, UINT, sh, C_8I, l2]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, hi_s, qh, sh]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi, hi_s, C_300]);
                    w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx, lo, hi]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, sb, bw, l8]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sby, sb, C_FF]);
                    (idx, Some(sby), None)
                }
                Carrier::IQ1_S => {
                    // 8 index bits of A, 3 of dm's qh at 3l
                    let l8 = id();
                    let lo_s = id();
                    let lo = id();
                    let l3 = id();
                    let qh = id();
                    let hi_s = id();
                    let hi_m = id();
                    let hi = id();
                    let idx = id();
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, l8, l, C_3I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, lo_s, a, l8]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, lo, lo_s, C_FF]);
                    w.extend([(5 << 16) | OP_IMUL, UINT, l3, l, C_3I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, qh, DMW, C_16I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, hi_s, qh, l3]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi_m, hi_s, C_7I]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, hi, hi_m, C_8I]);
                    w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx, lo, hi]);
                    (idx, None, None)
                }
                Carrier::IQ1_M => {
                    // 8 index bits of A, 3 of B at 4l; the delta sign is B's bit 4l + 3
                    let l8 = id();
                    let lo_s = id();
                    let lo = id();
                    let f4 = id();
                    let hi_s = id();
                    let hi_m = id();
                    let idx = id();
                    let f3 = id();
                    let cond = id();
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, l8, l, C_3I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, lo_s, a, l8]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, lo, lo_s, C_FF]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, f4, l, C_2I]);
                    let f = id();
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, f, bw, f4]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi_s, f, C_7I]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, hi_m, hi_s, C_8I]);
                    w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx, lo, hi_m]);
                    // the delta sign bit, as 0/1 (the decode turns it into 1 − 2·cond)
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, f3, f, C_3I]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, cond, f3, C_U1]);
                    (idx, None, Some(cond))
                }
                Carrier::IQ3_XXS | Carrier::IQ3_S => {
                    // the IQ3 grids are four-lane entries: the element's entry is e = 2l + jj>>2
                    // (the chart's A holds the groups' FIRST entries — byte l — and B their second,
                    // byte l; the entry's lane is jj & 3); the sign is C's 7-bit pattern index 7l
                    // (XXS) or raw byte l (S); IQ3_S's ninth index bit is qh's bit e
                    let q2 = id();
                    let e = id();
                    let e2 = id();
                    let ehi = id();
                    let lo_half = id();
                    let src = id();
                    let sh = id();
                    let lo_s = id();
                    let lo = id();
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, q2, jj, C_2I]);
                    w.extend([(5 << 16) | OP_IMUL, UINT, e, l, C_2I]);
                    w.extend([(5 << 16) | OP_IADD, UINT, e2, e, q2]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, ehi, e2, C_U1]);
                    w.extend([(5 << 16) | OP_I_EQUAL, BOOL, lo_half, ehi, C_U0]);
                    w.extend([(6 << 16) | OP_SELECT, UINT, src, lo_half, a, bw]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, sh, l, C_3I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, lo_s, src, sh]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, lo, lo_s, C_FF]);
                    let idx = if carrier == Carrier::IQ3_S {
                        let qh = id();
                        let sh = id();
                        let sh_e = id();
                        let hi = id();
                        let idx = id();
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, qh, DMW, C_24I]);
                        // llama.cpp: `(qh << (8 − e)) & 256`: entry e's ninth bit is qh's bit e,
                        // moved to bit 8 of the index
                        w.extend([(5 << 16) | OP_ISUB, UINT, sh, C_8I, e2]);
                        w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, sh_e, qh, sh]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, hi, sh_e, C_100I]);
                        w.extend([(5 << 16) | OP_BITWISE_OR, UINT, idx, lo, hi]);
                        idx
                    } else {
                        lo
                    };
                    // the sign source: C's raw byte l (S) or the 7-bit pattern index at 7l (XXS)
                    let ssh = id();
                    let ss = id();
                    let sign = if carrier == Carrier::IQ3_S {
                        let sby = id();
                        w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, ssh, l, C_3I]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, ss, cw, ssh]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sby, ss, C_FF]);
                        sby
                    } else {
                        let si = id();
                        w.extend([(5 << 16) | OP_IMUL, UINT, ssh, l, C_7I]);
                        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, ss, cw, ssh]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, si, ss, C_7F]);
                        si
                    };
                    (idx, Some(sign), None)
                }
                _ => unreachable!("the seven IQ carriers are matched above"),
            };
            // the entry's words in shared memory: the eight-lane grids as the little-endian pair
            // (lane jj takes word jj>>2, byte jj&3), the four-lane IQ3 grids as the one word. The
            // slots are allocated in the item 719 order whatever the carrier, so the IQ2/IQ1
            // scalar modules keep their bytes (an IQ3 module simply never defines the pair's).
            let i2 = id();
            let pg = id();
            let gl = id();
            let i3 = id();
            let ph = id();
            let gh = id();
            let jj2 = id();
            let low = id();
            let gw = id();
            if iq3 {
                w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, pg, LUT_VAR, idx]);
                w.extend([(4 << 16) | OP_LOAD, UINT, gl, pg]);
                w.extend([(4 << 16) | OP_COPY_OBJECT, UINT, gw, gl]);
            } else {
                w.extend([(5 << 16) | OP_IADD, UINT, i2, idx, idx]);
                w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, pg, LUT_VAR, i2]);
                w.extend([(4 << 16) | OP_LOAD, UINT, gl, pg]);
                w.extend([(5 << 16) | OP_IADD, UINT, i3, i2, C_U1]);
                w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, ph, LUT_VAR, i3]);
                w.extend([(4 << 16) | OP_LOAD, UINT, gh, ph]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, jj2, jj, C_4I]);
                w.extend([(5 << 16) | OP_I_EQUAL, BOOL, low, jj2, C_U0]);
                w.extend([(6 << 16) | OP_SELECT, UINT, gw, low, gl, gh]);
            }
            let jj3 = id();
            let sh = id();
            let byte_s = id();
            let byte = id();
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, jj3, jj, C_3I]);
            w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, sh, jj3, C_3I]);
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, byte_s, gw, sh]);
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, byte, byte_s, C_FF]);
            let byte = if iq1m || carrier == Carrier::IQ1_S {
                byte
            } else {
                let sby = if matches!(carrier, Carrier::IQ2_S | Carrier::IQ3_S) {
                    sign.expect("IQ2_S/IQ3_S carry a raw sign byte")
                } else {
                    // the 7-bit sign index selects a byte of the shared pattern table
                    let si = sign.expect("XXS/XS/IQ3_XXS carry a sign index");
                    let w4 = id();
                    let pk = id();
                    let kw = id();
                    let lane = id();
                    let sh = id();
                    let sb_s = id();
                    let sb = id();
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, w4, si, C_2I]);
                    w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_WG_U, pk, KS_VAR, w4]);
                    w.extend([(4 << 16) | OP_LOAD, UINT, kw, pk]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, lane, si, C_3I]);
                    w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, sh, lane, C_3I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, sb_s, kw, sh]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, sb, sb_s, C_FF]);
                    sb
                };
                // bit jj of the sign byte negates the byte: (b ^ m) + e, exact for b != 0
                let neg = id();
                let e = id();
                let m = id();
                let x = id();
                let v = id();
                w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, neg, sby, jj]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, e, neg, C_U1]);
                w.extend([(5 << 16) | OP_IMUL, UINT, m, e, C_FF]);
                w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, x, byte, m]);
                w.extend([(5 << 16) | OP_IADD, UINT, v, x, e]);
                v
            };
            // the signed byte as f32 (the `(x ^ 0x80) + −0x80` sign extension wraps in u32)
            let xr = id();
            let sw = id();
            let ss = id();
            w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, xr, byte, C_80]);
            w.extend([(5 << 16) | OP_IADD, UINT, sw, xr, C_NEG80]);
            w.extend([(4 << 16) | OP_BITCAST, SINT, ss, sw]);
            w.extend([(4 << 16) | OP_CONVERT_S_TO_F, FLOAT, LT, ss]);
            let lat = if iq1m || carrier == Carrier::IQ1_S {
                // 8·g + (1 − 2·cond): the kernel-unit lattice value {−9, −7, −1, 1, 7, 9};
                // IQ1_S's cond is the block's bit 31 (IQONE, the prelude), IQ1_M's the group's
                let one = if iq1m {
                    let cf = id();
                    let t2 = id();
                    let one = id();
                    let c = cond.expect("IQ1_M carries the per-group delta sign");
                    w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, cf, c]);
                    w.extend([(5 << 16) | OP_FMUL, FLOAT, t2, cf, C_2F]);
                    w.extend([(5 << 16) | OP_FSUB, FLOAT, one, C_1F, t2]);
                    one
                } else {
                    IQONE
                };
                let lat8 = id();
                let lat = id();
                w.extend([(5 << 16) | OP_FMUL, FLOAT, lat8, LT, C_8F]);
                w.extend([(5 << 16) | OP_FADD, FLOAT, lat, lat8, one]);
                lat
            } else {
                LT
            };
            // the half's slope d·(2·sub + 1)·2^-slope_shift, in llama.cpp's form: d·(0.5 + sub)·0.25
            // for the IQ2/IQ1 carriers, d·(0.5 + ls)·0.5 for IQ3_XXS, d·(1 + 2·sc) for IQ3_S
            let hlo = id();
            w.extend([(5 << 16) | OP_I_EQUAL, BOOL, hlo, h, C_U0]);
            w.extend([(6 << 16) | OP_SELECT, FLOAT, MV, hlo, IQSL0, IQSL1]);
            w.extend([(5 << 16) | OP_FMUL, FLOAT, WVAL, lat, MV]);
            assert!(
                n <= IQ_BOUND,
                "the IQ lattice decode's ids ran past their bound: {n}"
            );
        } else if q5k {
            // ── THE Q5_K ELEMENT DECODE (Orca item 728): the element's 32-lane block is
            // `kid >> 5`; its chunk `cj = (kid & 31) >> 3` of the four nibble words sits at
            // `(6·b + cj)·m + r` in the k-packed chart (the expert's stride added for MoE); the
            // lane `l = kid & 31` takes nibble `l & 7` of that word and bit `l` of the block's
            // fifth-bit word (read once in the prelude): `q = nib | bit << 4`, UNSIGNED. The weight
            // is `d1·q − m1` with the prelude's exact `d1 = d·sc`, `m1 = dmin·m` — `d1·q` is exact
            // (at most 22 significant bits), so the one rounding is llama.cpp's
            // `dequantize_row_q5_K`, and the fold below is the plain f32 dot. Ids are SSA: a
            // running allocator from Q5K_T0.
            let mut n = Q5K_T0;
            let mut id = || {
                let r = n;
                n += 1;
                r
            };
            let b = id();
            let wb = id();
            let wbb = id();
            let j = id();
            let cj = id();
            let wci = id();
            let wa = id();
            let war = id();
            let pa = id();
            let a = id();
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, b, kid, C_5I]);
            w.extend([(5 << 16) | OP_IMUL, UINT, wb, b, C_Q5K_6I]);
            if moe.is_some() {
                w.extend([(5 << 16) | OP_IADD, UINT, wbb, wb, WBASE]);
            } else {
                w.extend([(4 << 16) | OP_COPY_OBJECT, UINT, wbb, wb]);
            }
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, j, kid, C_31I]);
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, cj, j, C_3I]);
            w.extend([(5 << 16) | OP_IADD, UINT, wci, wbb, cj]);
            w.extend([(5 << 16) | OP_IMUL, UINT, wa, wci, C_M]);
            w.extend([(5 << 16) | OP_IADD, UINT, war, wa, R]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, pa, W, C_U0, war]);
            w.extend([(4 << 16) | OP_LOAD, UINT, a, pa]);
            let l7 = id();
            let sh = id();
            let shifted = id();
            let nib = id();
            let bit = id();
            let bit1 = id();
            let bit2 = id();
            let q = id();
            let qf = id();
            let prod = id();
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, l7, j, C_7I]);
            w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, sh, l7, C_2I]);
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, shifted, a, sh]);
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, nib, shifted, C_FC]);
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, bit, Q5K_HW, j]);
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, bit1, bit, C_U1]);
            w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, bit2, bit1, C_4I]);
            w.extend([(5 << 16) | OP_BITWISE_OR, UINT, q, nib, bit2]);
            w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, qf, q]);
            w.extend([(5 << 16) | OP_FMUL, FLOAT, prod, Q5K_D1, qf]);
            w.extend([(5 << 16) | OP_FSUB, FLOAT, WVAL, prod, Q5K_M1]);
            assert!(
                n <= Q5K_BOUND,
                "the Q5_K decode's ids ran past their bound: {n}"
            );
        } else if pack > 1 {
            w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, kid, C_WORDS]);
            if moe.is_some() {
                w.extend([(5 << 16) | OP_IADD, UINT, WIDX2, WIDX1, WORDCOL]);
                w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX2, WBASE]);
            } else {
                w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX1, WORDCOL]);
            }
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PW, W, C_U0, WIDX]);
            w.extend([(4 << 16) | OP_LOAD, UINT, WRAW, PW]);
        } else {
            w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, kid, C_M]);
            w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX1, R]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PW, W, C_U0, WIDX]);
            w.extend([(4 << 16) | OP_LOAD, FLOAT, WVAL, PW]);
        }
        match carrier {
            Carrier::F32 => {}
            Carrier::F16 => {
                // GLSL.std.450 UnpackHalf2x16 = 62 (extinst grammar); dynamic lane extract
                w.extend([
                    (6 << 16) | OP_EXT_INST,
                    VEC2F,
                    UNPACKED,
                    GLSL,
                    GLSL_UNPACK_HALF2X16,
                    WRAW,
                ]);
                w.extend([
                    (5 << 16) | OP_VECTOR_EXTRACT_DYNAMIC,
                    FLOAT,
                    WVAL,
                    UNPACKED,
                    LANE,
                ]);
            }
            // `Carrier::Q3` is a TWO-PLANE chart (`q3_planes_gpu_chart`): the high bit lives in a
            // second plane at a compile-time offset, and this single-word shift-and-mask decode
            // cannot see it. Reading Q3 here would silently serve the low two bits of every
            // weight — a quarter of the model's magnitude range, and finite logits. Refused.
            Carrier::Q3 => panic!(
                "gemv_module has no two-plane decode: Carrier::Q3 is served by the DP4A path \
(`gemv_dp4a_*`), which folds plane B per phase. Reading it here would use the low 2 bits only."
            ),
            // `Carrier::Q5` is the same shape of two-plane chart as `Carrier::Q3`: plane A is Q4's
            // nibble plane and plane B is the permuted fifth bit, so the single-word decode below
            // sees only the low four bits. Served by the DP4A path. Refused.
            Carrier::Q5 => panic!(
                "gemv_module has no two-plane decode: Carrier::Q5 is served by the DP4A path \
(`gemv_dp4a_*`), which folds plane B per phase. Reading it here would use the low 4 bits only."
            ),
            // `Carrier::Q6` is the same shape of two-plane chart as `Carrier::Q3`/`Carrier::Q5`:
            // plane A is the low 4 bits and plane B holds the high 2 bits, so the single-word decode
            // below sees only the low four bits of every six-bit code. Served by the DP4A path. Refused.
            Carrier::Q6 => panic!(
                "gemv_module has no two-plane decode: Carrier::Q6 is served by the DP4A path \
(`gemv_dp4a_*`), which folds plane B per phase. Reading it here would use the low 4 bits only."
            ),
            Carrier::Q8 | Carrier::Q4 | Carrier::Q2 => {
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    SHIFTED,
                    WRAW,
                    SHAMT,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, Q, SHIFTED, C_QMASK]);
                w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, WVAL, Q]);
            }
            Carrier::IQ2_XXS
            | Carrier::IQ2_XS
            | Carrier::IQ2_S
            | Carrier::IQ1_S
            | Carrier::IQ3_XXS
            | Carrier::IQ3_S
            | Carrier::IQ1_M => {
                // decoded above, from the stored words and the shared lattice
            }
            Carrier::Q5K => {
                // decoded above: the full weight `d·sc·q − dmin·m`, llama.cpp's order
            }
            Carrier::IQ4_XS | Carrier::IQ4_NL => {
                // The same nibble plane as Q4; the code is an index into the lattice table. The
                // 32-block's signed sub-scale is `MV`, derived in the prelude from `dm`'s byte 16
                // (the epilogue's `d` is the super-block scale). IQ4_NL's stored byte is 1, so this
                // one product is exact for it too: `lattice·1.0` is the lattice value.
                w.extend([
                    (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                    UINT,
                    SHIFTED,
                    WRAW,
                    SHAMT,
                ]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, Q, SHIFTED, C_QMASK]);
                w.extend([(5 << 16) | OP_ACCESS_CHAIN, PTR_FN_F, PARR, ARR, Q]);
                w.extend([(4 << 16) | OP_LOAD, FLOAT, LT, PARR]);
                w.extend([(5 << 16) | OP_FMUL, FLOAT, WVAL, LT, MV]);
            }
        }
    };
    // multiply by x[kid] and fold into `acc_var`
    let fma = |w: &mut Vec<u32>, kid: u32, acc_var: u32| {
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PX, X, C_U0, kid]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, XV, PX]);
        w.extend([(5 << 16) | OP_FMUL, FLOAT, PROD, WVAL, XV]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, A0, acc_var]);
        w.extend([(5 << 16) | OP_FADD, FLOAT, A1, A0, PROD]);
        w.extend([(3 << 16) | OP_STORE, acc_var, A1]);
    };

    if chart {
        // block prelude: the FUSED (d, m) pair — adjacent slots, one line
        // (`GroupProbe.fused_payload_from_one_cell`) — and the block's Σx
        w.extend([(5 << 16) | OP_IMUL, UINT, DM1, BB, C_M]);
        w.extend([(5 << 16) | OP_IADD, UINT, DM2, DM1, R]);
        if !lattice_carrier && !q5k {
            if moe.is_some() {
                w.extend([(5 << 16) | OP_IADD, UINT, DMIDX2, DM2, DM2]); // 2·(b·M + r)
                w.extend([(5 << 16) | OP_IADD, UINT, DMIDX, DMIDX2, DMBASE]);
            } else {
                w.extend([(5 << 16) | OP_IADD, UINT, DMIDX, DM2, DM2]); // 2·(b·M + r)
            }
        }
        if iq {
            // The STORED dm word (`f16 d`, the scale / high-index bits) at `b·M + r` (`DM2`; the
            // expert's stride added for MoE), and the two 16-lane slopes derived in registers from
            // the block's scale code(s) — llama.cpp's `db`: `d·(0.5 + sub)·0.25` for IQ2/IQ1 and
            // IQ1_M, `d·(0.5 + ls)·0.5` for IQ3_XXS, `d·(1 + 2·sc)` for IQ3_S. The IQ1_S delta
            // sign rides bit 31; IQ1_M's rides its `qh` word per group. Nothing is expanded on the
            // host; XS is bound, not read.
            let dm_idx = if moe.is_some() {
                w.extend([(5 << 16) | OP_IADD, UINT, DMIDX3, DM2, DMBASE]);
                DMIDX3
            } else {
                DM2
            };
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PD, DM, C_U0, dm_idx]);
            w.extend([(4 << 16) | OP_LOAD, UINT, DMW, PD]);
            w.extend([
                (6 << 16) | OP_EXT_INST,
                VEC2F,
                DMUNP,
                GLSL,
                GLSL_UNPACK_HALF2X16,
                DMW,
            ]);
            w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, DV, DMUNP, 0]);
            match carrier {
                Carrier::IQ2_XXS | Carrier::IQ3_XXS => {
                    // one 4-bit code for both halves, in B's (XXS) or C's (IQ3_XXS) top nibble:
                    // that word is read here once, at +C_M (+2·C_M for C)
                    w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, BB, C_WSTRIDE]);
                    if moe.is_some() {
                        w.extend([(5 << 16) | OP_IADD, UINT, WIDX2, WIDX1, WBASE]);
                    } else {
                        w.extend([(4 << 16) | OP_COPY_OBJECT, UINT, WIDX2, WIDX1]);
                    }
                    w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX2, R]);
                    if iq3 {
                        // C is two rows over: the scale nibble is read from C, not B
                        w.extend([(5 << 16) | OP_IADD, UINT, IQPW2, WIDX, C_M]);
                        w.extend([(5 << 16) | OP_IADD, UINT, IQPW2B, IQPW2, C_M]);
                        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PARR, W, C_U0, IQPW2B]);
                    } else {
                        w.extend([(5 << 16) | OP_IADD, UINT, PW, WIDX, C_M]);
                        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PARR, W, C_U0, PW]);
                    }
                    w.extend([(4 << 16) | OP_LOAD, UINT, SB, PARR]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, IQSUB0, SB, C_28I]);
                }
                Carrier::IQ2_XS | Carrier::IQ2_S | Carrier::IQ3_S => {
                    // two 4-bit scale codes in dm's byte 16 (IQ3_S carries the one code there;
                    // its second slope is the copy below)
                    w.extend([
                        (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                        UINT,
                        IQSUB0T,
                        DMW,
                        C_S16,
                    ]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB0, IQSUB0T, C_FC]);
                    if carrier != Carrier::IQ3_S {
                        w.extend([
                            (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                            UINT,
                            IQSUB1T,
                            DMW,
                            C_20I,
                        ]);
                        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB1, IQSUB1T, C_FC]);
                    }
                }
                Carrier::IQ1_M => {
                    // the two 3-bit codes in B bits 16..18 and 19..21 (B read once, at +C_M);
                    // the delta sign is per group, in the decode
                    w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, BB, C_WSTRIDE]);
                    if moe.is_some() {
                        w.extend([(5 << 16) | OP_IADD, UINT, WIDX2, WIDX1, WBASE]);
                    } else {
                        w.extend([(4 << 16) | OP_COPY_OBJECT, UINT, WIDX2, WIDX1]);
                    }
                    w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX2, R]);
                    w.extend([(5 << 16) | OP_IADD, UINT, PW, WIDX, C_M]);
                    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PARR, W, C_U0, PW]);
                    w.extend([(4 << 16) | OP_LOAD, UINT, SB, PARR]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, IQSUB0T, SB, C_S16]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB0, IQSUB0T, C_7I]);
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, IQSUB1T, SB, C_19I]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB1, IQSUB1T, C_7I]);
                }
                _ => {
                    w.extend([
                        (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                        UINT,
                        IQSUB0T,
                        DMW,
                        C_28I,
                    ]);
                    w.extend([(5 << 16) | OP_BITWISE_AND, UINT, IQSUB0, IQSUB0T, C_7I]);
                    // the kernel-unit delta ±1 from the sign bit: 1 − 2·(dm >> 31)
                    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, IQCOND, DMW, C_31I]);
                    w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, IQCONDF, IQCOND]);
                    w.extend([(5 << 16) | OP_FMUL, FLOAT, IQONET, IQCONDF, C_2F]);
                    w.extend([(5 << 16) | OP_FSUB, FLOAT, IQONE, C_1F, IQONET]);
                }
            }
            // the two slopes, in f32: d·(0.5 + sub)·0.25 for the IQ2/IQ1 carriers, d·(0.5 + ls)·0.5
            // for IQ3_XXS and d·(1 + 2·sc) for IQ3_S (llama.cpp's forms, exact: an f16 times at
            // most 32 needs 21 bits of mantissa). XXS, IQ1_S and IQ3_S carry one code: both slopes
            // are the same.
            if matches!(
                carrier,
                Carrier::IQ2_XXS | Carrier::IQ1_S | Carrier::IQ3_XXS | Carrier::IQ3_S
            ) {
                w.extend([(4 << 16) | OP_COPY_OBJECT, UINT, IQSUB1, IQSUB0]);
            }
            // `add + mul·sub`, then `d·that`, then `·post`: (0.5, 1, 0.25), (0.5, 1, 0.5), (1, 2, 1)
            let (add, post) = match carrier {
                Carrier::IQ3_XXS => (C_HALF, C_HALF),
                Carrier::IQ3_S => (C_1F, 0),
                _ => (C_HALF, C_QUART),
            };
            let slope =
                |w: &mut Vec<u32>, sub: u32, sf: u32, sf2: u32, sc: u32, slt: u32, sl: u32| {
                    w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, sf, sub]);
                    let sf = if carrier == Carrier::IQ3_S {
                        w.extend([(5 << 16) | OP_FMUL, FLOAT, sf2, sf, C_2F]);
                        sf2
                    } else {
                        sf
                    };
                    w.extend([(5 << 16) | OP_FADD, FLOAT, sc, add, sf]);
                    w.extend([(5 << 16) | OP_FMUL, FLOAT, slt, DV, sc]);
                    if post != 0 {
                        w.extend([(5 << 16) | OP_FMUL, FLOAT, sl, slt, post]);
                    } else {
                        w.extend([(4 << 16) | OP_COPY_OBJECT, FLOAT, sl, slt]);
                    }
                };
            slope(&mut w, IQSUB0, IQSUB0F, IQSF0, IQSC0, IQSL0T, IQSL0);
            slope(&mut w, IQSUB1, IQSUB1F, IQSF1, IQSC1, IQSL1T, IQSL1);
        } else if q5k {
            // THE Q5_K FACE (Orca item 728): `dm` is the super-block's `f16(d) | f16(dmin)<<16`
            // at `b·M + r` (the expert's stride added for MoE), unpacked to `(d, dmin)`; the
            // block's fifth-bit word `W[(6·BB + 4)·M + r]` and its `(sc, m)` word
            // `W[(6·BB + 5)·M + r]` are read once here. The two group slopes are formed in f32,
            // both exact: `d1 = d·sc`, `m1 = dmin·m` (an f16 times a six-bit integer needs at most
            // 17 significant bits). Nothing is expanded on the host; XS is bound, not read.
            let dm_idx = if moe.is_some() {
                w.extend([(5 << 16) | OP_IADD, UINT, Q5K_DMIDX, DM2, DMBASE]);
                Q5K_DMIDX
            } else {
                DM2
            };
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PD, DM, C_U0, dm_idx]);
            w.extend([(4 << 16) | OP_LOAD, UINT, DMW, PD]);
            w.extend([
                (6 << 16) | OP_EXT_INST,
                VEC2F,
                DMUNP,
                GLSL,
                GLSL_UNPACK_HALF2X16,
                DMW,
            ]);
            w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, DV, DMUNP, 0]);
            w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, MV, DMUNP, 1]);
            w.extend([(5 << 16) | OP_IMUL, UINT, Q5K_WB, BB, C_Q5K_6I]);
            w.extend([(5 << 16) | OP_IADD, UINT, Q5K_I4, Q5K_WB, C_Q5K_4I]);
            w.extend([(5 << 16) | OP_IMUL, UINT, Q5K_WI4, Q5K_I4, C_M]);
            w.extend([(5 << 16) | OP_IADD, UINT, Q5K_I5, Q5K_WB, C_Q5K_5I]);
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
            w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, Q5K_SCF, Q5K_SC]);
            w.extend([
                (5 << 16) | OP_SHIFT_RIGHT_LOGICAL,
                UINT,
                Q5K_MT,
                Q5K_SW,
                C_Q5K_8I,
            ]);
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, Q5K_M, Q5K_MT, C_Q5K_3F]);
            w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, Q5K_MF, Q5K_M]);
            w.extend([(5 << 16) | OP_FMUL, FLOAT, Q5K_D1, DV, Q5K_SCF]);
            w.extend([(5 << 16) | OP_FMUL, FLOAT, Q5K_M1, MV, Q5K_MF]);
        } else if iq4 {
            // The STORED scale word: `f16(d)` in the low half, the signed sub-scale byte at 16
            // (and 24), ONE u32 per (block, row) at `b·M + r` (`DM2`; the expert's stride added
            // for MoE). `d` is the half's exact f32; the byte is sign-extended by `(x ^ 0x80) +
            // −0x80`, which wraps in u32 to exactly i8's value, then converted. Nothing is
            // expanded on the host; XS is bound for the shared layout and not read.
            let dm_idx = if moe.is_some() {
                w.extend([(5 << 16) | OP_IADD, UINT, DMIDX3, DM2, DMBASE]);
                DMIDX3
            } else {
                DM2
            };
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PD, DM, C_U0, dm_idx]);
            w.extend([(4 << 16) | OP_LOAD, UINT, DMW, PD]);
            w.extend([
                (6 << 16) | OP_EXT_INST,
                VEC2F,
                DMUNP,
                GLSL,
                GLSL_UNPACK_HALF2X16,
                DMW,
            ]);
            w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, DV, DMUNP, 0]);
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, SB, DMW, C_S16]);
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, SB8, SB, C_FF]);
            w.extend([(5 << 16) | OP_BITWISE_XOR, UINT, XR, SB8, C_80]);
            w.extend([(5 << 16) | OP_IADD, UINT, SUBW, XR, C_NEG80]);
            w.extend([(4 << 16) | OP_BITCAST, SINT, SUBS, SUBW]);
            w.extend([(4 << 16) | OP_CONVERT_S_TO_F, FLOAT, MV, SUBS]);
        } else {
            w.extend([(5 << 16) | OP_IADD, UINT, DMIDX1, DMIDX, C_U1]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PD, DM, C_U0, DMIDX]);
            w.extend([(4 << 16) | OP_LOAD, FLOAT, DV, PD]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PM, DM, C_U0, DMIDX1]);
            w.extend([(4 << 16) | OP_LOAD, FLOAT, MV, PM]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PXS, XS, C_U0, BB]);
            w.extend([(4 << 16) | OP_LOAD, FLOAT, XSV, PXS]);
        }
        w.extend([(3 << 16) | OP_STORE, ACCQVAR, C_F0]);
        w.extend([(3 << 16) | OP_STORE, JVAR, C_U0]);
        w.extend([(2 << 16) | OP_BRANCH, B_IHDR]);
        // inner loop: the code fold
        w.extend([(2 << 16) | OP_LABEL, B_IHDR]);
        w.extend([(4 << 16) | OP_LOOP_MERGE, B_IMERGE, B_ICONT, 0]);
        w.extend([(2 << 16) | OP_BRANCH, B_ICHK]);
        w.extend([(2 << 16) | OP_LABEL, B_ICHK]);
        w.extend([(4 << 16) | OP_LOAD, UINT, JJ, JVAR]);
        w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, ICOND, JJ, C_32]);
        w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, ICOND, B_IBODY, B_IMERGE]);
        w.extend([(2 << 16) | OP_LABEL, B_IBODY]);
        w.extend([(5 << 16) | OP_IMUL, UINT, KB, BB, C_32]);
        w.extend([(5 << 16) | OP_IADD, UINT, KKI, KB, JJ]);
        decode(&mut w, KKI);
        fma(&mut w, KKI, ACCQVAR);
        w.extend([(2 << 16) | OP_BRANCH, B_ICONT]);
        w.extend([(2 << 16) | OP_LABEL, B_ICONT]);
        w.extend([(4 << 16) | OP_LOAD, UINT, J2, JVAR]);
        w.extend([(5 << 16) | OP_IADD, UINT, JN, J2, C_U1]);
        w.extend([(3 << 16) | OP_STORE, JVAR, JN]);
        w.extend([(2 << 16) | OP_BRANCH, B_IHDR]);
        // block epilogue: acc += d·(Σ q·x) + m·XS_b (`fold_in_the_seed_chart`)
        w.extend([(2 << 16) | OP_LABEL, B_IMERGE]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, ACCQF, ACCQVAR]);
        if iq || q5k {
            // the IQ element decode already carries the full slope `d·(2·sub + 1)/2^slope_shift`
            // (and Q5_K's the full weight `d·sc·q − dmin·m`): nothing remains to apply
            w.extend([(5 << 16) | OP_FADD, FLOAT, SUM2, ACCQF, C_F0]);
        } else {
            w.extend([(5 << 16) | OP_FMUL, FLOAT, DQ, DV, ACCQF]);
            if iq4 {
                // The lattice lookup already carries the sub-scale: only the super-block `d` remains.
                w.extend([(5 << 16) | OP_FADD, FLOAT, SUM2, DQ, C_F0]);
            } else {
                w.extend([(5 << 16) | OP_FMUL, FLOAT, MXS, MV, XSV]);
                w.extend([(5 << 16) | OP_FADD, FLOAT, SUM2, DQ, MXS]);
            }
        }
        w.extend([(4 << 16) | OP_LOAD, FLOAT, AB0, ACCVAR]);
        w.extend([(5 << 16) | OP_FADD, FLOAT, AB1, AB0, SUM2]);
        w.extend([(3 << 16) | OP_STORE, ACCVAR, AB1]);
        w.extend([(2 << 16) | OP_BRANCH, B_OCONT]);
    } else {
        decode(&mut w, BB);
        fma(&mut w, BB, ACCVAR);
        w.extend([(2 << 16) | OP_BRANCH, B_OCONT]);
    }
    w.extend([(2 << 16) | OP_LABEL, B_OCONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, CTR2, CVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, CTRN, CTR2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, CVAR, CTRN]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    w.extend([(2 << 16) | OP_LABEL, B_OMERGE]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, ACCF, ACCVAR]);
    w.extend([
        (6 << 16) | OP_ACCESS_CHAIN,
        PTR_SB_F,
        POUT,
        OUT,
        C_U0,
        if grid_y { OI2 } else { R },
    ]);
    w.extend([(3 << 16) | OP_STORE, POUT, ACCF]);
    w.extend([(2 << 16) | OP_BRANCH, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_ENDIF]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The GEMV module as bytes.
pub fn gemv_bytes(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u8> {
    gemv_module(m, k, local, segments, carrier)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

// ── The training matvecs: the forward/backward GEMMs as one batched GEMV + one dW reduction. ────
// Training is three matmuls on the metal (nullseed `gemm_nt`/`gemm_nn`/`gemm_tn_add`). Two of them
// are the SAME shape as inference's [`gemv_module`] with a batch axis bolted on — the batched GEMV
// below — and the third is the transpose-contract dW, its own one-invocation-per-output fold. Both
// are f32-only (the chart/carrier dial is an inference concern; the trainer holds master weights in
// f32). Same hand-laid-SSA discipline, same spirv-val gate. New words beyond [`gemv_module`]: none —
// the batch axis is a second `OpCompositeExtract` of the GlobalInvocationId vector (component 1).

/// **Batched GEMV — the training forward/backward matvec, f32.**
/// `Y[b, r] = Σ_{kk} W[kk·M + r] · X[b·K + kk]` (W column-major, stride M, fp32 accumulate),
/// one invocation per `(b, r)`: `gl_GlobalInvocationId.x = r` (guarded `< M`),
/// `gl_GlobalInvocationId.y = b` (the batch, exact from `groups.y = BATCH` with local size
/// `(local, 1, 1)`). Dispatch `groups = (ceil(M/local), BATCH)`. Bindings at set 0:
/// 0 = W, 1 = X, 2 = Y (all f32 runtime arrays).
///
/// **The kernel does NOT transpose** — the caller lays W out column-major. This one module serves
/// both non-dW training GEMMs (nullseed):
/// * forward `gemm_nt(a[m,k], w[n,k], out[m,n])` (`out = a·wᵀ`): pass W = w transposed to
///   column-major `[k,n]` (element `(r=n_idx, kk)` at `kk·n + r`), X = a, Y = out,
///   BATCH = m, M = n, K = k.
/// * backward `gemm_nn(a[m,l], b[l,n], out[m,n])` (`out = a·b`): b is already row-major `[l,n]`,
///   which IS column-major with stride n (element `(r=n_idx, kk)` at `kk·n + r`), so pass W = b
///   directly, X = a, Y = out, BATCH = m, M = n, K = l.
///
/// Inner reduction is byte-identical to [`gemv_module`]'s F32 path (`W[kk·M+r]·x[kk]`, fp32
/// accumulate); the batch just offsets X by `b·K` and Y by `b·M`. SPIR-V ops as gemv_module
/// (spirv.core.grammar.json): OpTypeRuntimeArray 29, OpAccessChain 65, OpCompositeExtract 81,
/// OpFMul 133, OpFAdd 129, OpULessThan 176, OpLoopMerge 246, OpSelectionMerge 247, OpBranch 249,
/// OpBranchConditional 250; BuiltIn.GlobalInvocationId 28.
pub fn gemv_batch_module(m: u32, k: u32, local: u32) -> Vec<u32> {
    const VOID: u32 = 1;
    const FNTY: u32 = 2;
    const UINT: u32 = 3;
    const FLOAT: u32 = 4;
    const BOOL: u32 = 5;
    const UVEC3: u32 = 6;
    const PTR_IN_UVEC3: u32 = 7;
    const GID: u32 = 8;
    const RTA_F: u32 = 9;
    const BUF_F: u32 = 10;
    const PTR_SB_BUF_F: u32 = 11;
    const PTR_SB_F: u32 = 12;
    const PTR_FN_U: u32 = 13;
    const PTR_FN_F: u32 = 14;
    const W: u32 = 15;
    const X: u32 = 16;
    const Y: u32 = 17;
    const C_U0: u32 = 18;
    const C_U1: u32 = 19;
    const C_M: u32 = 20;
    const C_K: u32 = 21;
    const C_F0: u32 = 22;
    const MAIN: u32 = 23;
    const B_ENTRY: u32 = 24;
    const CVAR: u32 = 25; //   the inner counter kk
    const ACCVAR: u32 = 26; // the fp32 accumulator
    const GIDV: u32 = 27;
    const R: u32 = 28; //      GID.x — the output row
    const BID: u32 = 29; //    GID.y — the batch index
    const IN_RANGE: u32 = 30;
    const B_THEN: u32 = 31;
    const B_ENDIF: u32 = 32;
    const XBASE: u32 = 33; //  b·K
    const YBASE1: u32 = 34; // b·M
    const YBASE: u32 = 35; //  b·M + r
    const B_OHDR: u32 = 36;
    const B_OCHK: u32 = 37;
    const B_OBODY: u32 = 38;
    const B_OCONT: u32 = 39;
    const B_OMERGE: u32 = 40;
    const OCHK_C: u32 = 41;
    const OCOND: u32 = 42;
    const KK: u32 = 43;
    const WIDX1: u32 = 44;
    const WIDX: u32 = 45;
    const PW: u32 = 46;
    const WVAL: u32 = 47;
    const XIDX: u32 = 48;
    const PX: u32 = 49;
    const XV: u32 = 50;
    const PROD: u32 = 51;
    const A0: u32 = 52;
    const A1: u32 = 53;
    const CTR2: u32 = 54;
    const CTRN: u32 = 55;
    const ACCF: u32 = 56;
    const POUT: u32 = 57;
    const BOUND: u32 = 58;

    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, BOUND, 0];
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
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
    w.extend([(4 << 16) | OP_DECORATE, RTA_F, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_F, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_F, 0, DEC_OFFSET, 0]);
    for (var, binding) in [(W, 0u32), (X, 1), (Y, 2)] {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    // types / variables / constants
    w.extend([(2 << 16) | OP_TYPE_VOID, VOID]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, FNTY, VOID]);
    w.extend([(4 << 16) | OP_TYPE_INT, UINT, 32, 0]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, FLOAT, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, BOOL]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, UVEC3, UINT, 3]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_IN_UVEC3, SC_INPUT, UVEC3]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_IN_UVEC3, GID, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_F, FLOAT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_F, RTA_F]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_BUF_F,
        SC_STORAGE_BUFFER,
        BUF_F,
    ]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, W, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, X, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, Y, SC_STORAGE_BUFFER]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_F,
        SC_STORAGE_BUFFER,
        FLOAT,
    ]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_U, SC_FUNCTION, UINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_F, SC_FUNCTION, FLOAT]);
    for (id, v) in [(C_U0, 0u32), (C_U1, 1), (C_M, m), (C_K, k)] {
        w.extend([(4 << 16) | OP_CONSTANT, UINT, id, v]);
    }
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_F0, 0f32.to_bits()]);
    // main
    w.extend([(5 << 16) | OP_FUNCTION, VOID, MAIN, 0, FNTY]);
    w.extend([(2 << 16) | OP_LABEL, B_ENTRY]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, CVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_LOAD, UVEC3, GIDV, GID]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, R, GIDV, 0]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, BID, GIDV, 1]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, IN_RANGE, R, C_M]);
    w.extend([(3 << 16) | OP_SELECTION_MERGE, B_ENDIF, 0]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, IN_RANGE, B_THEN, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_THEN]);
    w.extend([(5 << 16) | OP_IMUL, UINT, XBASE, BID, C_K]);
    w.extend([(5 << 16) | OP_IMUL, UINT, YBASE1, BID, C_M]);
    w.extend([(5 << 16) | OP_IADD, UINT, YBASE, YBASE1, R]);
    w.extend([(3 << 16) | OP_STORE, CVAR, C_U0]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, C_F0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    w.extend([(2 << 16) | OP_LABEL, B_OHDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, B_OMERGE, B_OCONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCHK]);
    w.extend([(2 << 16) | OP_LABEL, B_OCHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, OCHK_C, CVAR]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, OCOND, OCHK_C, C_K]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, OCOND, B_OBODY, B_OMERGE]);
    w.extend([(2 << 16) | OP_LABEL, B_OBODY]);
    w.extend([(4 << 16) | OP_LOAD, UINT, KK, CVAR]);
    // W[kk·M + r]
    w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, KK, C_M]);
    w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX1, R]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PW, W, C_U0, WIDX]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, WVAL, PW]);
    // X[b·K + kk]
    w.extend([(5 << 16) | OP_IADD, UINT, XIDX, XBASE, KK]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PX, X, C_U0, XIDX]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, XV, PX]);
    w.extend([(5 << 16) | OP_FMUL, FLOAT, PROD, WVAL, XV]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, A0, ACCVAR]);
    w.extend([(5 << 16) | OP_FADD, FLOAT, A1, A0, PROD]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, A1]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCONT]);
    w.extend([(2 << 16) | OP_LABEL, B_OCONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, CTR2, CVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, CTRN, CTR2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, CVAR, CTRN]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    w.extend([(2 << 16) | OP_LABEL, B_OMERGE]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, ACCF, ACCVAR]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, POUT, Y, C_U0, YBASE]);
    w.extend([(3 << 16) | OP_STORE, POUT, ACCF]);
    w.extend([(2 << 16) | OP_BRANCH, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_ENDIF]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The batched GEMV module as bytes.
pub fn gemv_batch_bytes(m: u32, k: u32, local: u32) -> Vec<u8> {
    gemv_batch_module(m, k, local)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// **The dW reduction — the training weight-gradient contract, f32.**
/// `OUT[i·K + j] += Σ_{b} A[b·N + i] · B[b·K + j]` for `i ∈ 0..N`, `j ∈ 0..K`, contracting the
/// batch `b ∈ 0..M`. This is nullseed `gemm_tn_add(a[m,n], b[m,k], out[n,k])` — `out += aᵀ·b` —
/// exactly (A = a, B = b, OUT = out, M = m, N = n, K = k).
///
/// One invocation per output element `(i, j)`: `gl_GlobalInvocationId.x = j` (guarded `< K`),
/// `gl_GlobalInvocationId.y = i` (exact from `groups.y = N` with local size `(local, 1, 1)`).
/// Dispatch `groups = (ceil(K/local), N)`. The invocation folds `b` over `0..M` in fp32 then
/// **read-modify-writes** OUT (`+=`): since each `(i, j)` is owned by exactly one invocation the
/// accumulate is race-free WITHOUT atomics — OUT must be pre-initialized by the caller (the
/// gradient it adds onto). Bindings at set 0: 0 = A, 1 = B, 2 = OUT (all f32 runtime arrays).
///
/// SPIR-V ops as [`gemv_batch_module`] (spirv.core.grammar.json); the `+=` is an extra
/// OpLoad(OUT)/OpFAdd/OpStore(OUT) at the tail. spirv-val (`--target-env vulkan1.1`) gates it.
pub fn gemm_dw_module(m: u32, n: u32, k: u32, local: u32) -> Vec<u32> {
    const VOID: u32 = 1;
    const FNTY: u32 = 2;
    const UINT: u32 = 3;
    const FLOAT: u32 = 4;
    const BOOL: u32 = 5;
    const UVEC3: u32 = 6;
    const PTR_IN_UVEC3: u32 = 7;
    const GID: u32 = 8;
    const RTA_F: u32 = 9;
    const BUF_F: u32 = 10;
    const PTR_SB_BUF_F: u32 = 11;
    const PTR_SB_F: u32 = 12;
    const PTR_FN_U: u32 = 13;
    const PTR_FN_F: u32 = 14;
    const A: u32 = 15;
    const B: u32 = 16;
    const OUT: u32 = 17;
    const C_U0: u32 = 18;
    const C_U1: u32 = 19;
    const C_N: u32 = 20;
    const C_K: u32 = 21;
    const C_M: u32 = 22;
    const C_F0: u32 = 23;
    const MAIN: u32 = 24;
    const B_ENTRY: u32 = 25;
    const BVAR: u32 = 26; //   the contraction counter b
    const ACCVAR: u32 = 27; // the fp32 accumulator
    const GIDV: u32 = 28;
    const J: u32 = 29; //      GID.x — output column
    const I: u32 = 30; //      GID.y — output row
    const IN_RANGE: u32 = 31;
    const B_THEN: u32 = 32;
    const B_ENDIF: u32 = 33;
    const OUTIDX1: u32 = 34; // i·K
    const OUTIDX: u32 = 35; //  i·K + j
    const B_OHDR: u32 = 36;
    const B_OCHK: u32 = 37;
    const B_OBODY: u32 = 38;
    const B_OCONT: u32 = 39;
    const B_OMERGE: u32 = 40;
    const OCHK_C: u32 = 41;
    const OCOND: u32 = 42;
    const BB: u32 = 43; //     loaded contraction index
    const AIDX1: u32 = 44; //  b·N
    const AIDX: u32 = 45; //   b·N + i
    const PA: u32 = 46;
    const AV: u32 = 47;
    const BIDX1: u32 = 48; //  b·K
    const BIDX: u32 = 49; //   b·K + j
    const PB: u32 = 50;
    const BV: u32 = 51;
    const PROD: u32 = 52;
    const A0: u32 = 53;
    const A1: u32 = 54;
    const CTR2: u32 = 55;
    const CTRN: u32 = 56;
    const ACCF: u32 = 57;
    const POUT: u32 = 58;
    const OLD: u32 = 59;
    const NEW: u32 = 60;
    const BOUND: u32 = 61;

    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, BOUND, 0];
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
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
    w.extend([(4 << 16) | OP_DECORATE, RTA_F, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_F, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_F, 0, DEC_OFFSET, 0]);
    for (var, binding) in [(A, 0u32), (B, 1), (OUT, 2)] {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    // types / variables / constants
    w.extend([(2 << 16) | OP_TYPE_VOID, VOID]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, FNTY, VOID]);
    w.extend([(4 << 16) | OP_TYPE_INT, UINT, 32, 0]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, FLOAT, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, BOOL]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, UVEC3, UINT, 3]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_IN_UVEC3, SC_INPUT, UVEC3]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_IN_UVEC3, GID, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_F, FLOAT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_F, RTA_F]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_BUF_F,
        SC_STORAGE_BUFFER,
        BUF_F,
    ]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, A, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, B, SC_STORAGE_BUFFER]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        PTR_SB_BUF_F,
        OUT,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        PTR_SB_F,
        SC_STORAGE_BUFFER,
        FLOAT,
    ]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_U, SC_FUNCTION, UINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_F, SC_FUNCTION, FLOAT]);
    for (id, v) in [(C_U0, 0u32), (C_U1, 1), (C_N, n), (C_K, k), (C_M, m)] {
        w.extend([(4 << 16) | OP_CONSTANT, UINT, id, v]);
    }
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_F0, 0f32.to_bits()]);
    // main
    w.extend([(5 << 16) | OP_FUNCTION, VOID, MAIN, 0, FNTY]);
    w.extend([(2 << 16) | OP_LABEL, B_ENTRY]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, BVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_LOAD, UVEC3, GIDV, GID]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, J, GIDV, 0]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, I, GIDV, 1]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, IN_RANGE, J, C_K]);
    w.extend([(3 << 16) | OP_SELECTION_MERGE, B_ENDIF, 0]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, IN_RANGE, B_THEN, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_THEN]);
    w.extend([(5 << 16) | OP_IMUL, UINT, OUTIDX1, I, C_K]);
    w.extend([(5 << 16) | OP_IADD, UINT, OUTIDX, OUTIDX1, J]);
    w.extend([(3 << 16) | OP_STORE, BVAR, C_U0]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, C_F0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    w.extend([(2 << 16) | OP_LABEL, B_OHDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, B_OMERGE, B_OCONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCHK]);
    w.extend([(2 << 16) | OP_LABEL, B_OCHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, OCHK_C, BVAR]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, OCOND, OCHK_C, C_M]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, OCOND, B_OBODY, B_OMERGE]);
    w.extend([(2 << 16) | OP_LABEL, B_OBODY]);
    w.extend([(4 << 16) | OP_LOAD, UINT, BB, BVAR]);
    // A[b·N + i]
    w.extend([(5 << 16) | OP_IMUL, UINT, AIDX1, BB, C_N]);
    w.extend([(5 << 16) | OP_IADD, UINT, AIDX, AIDX1, I]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PA, A, C_U0, AIDX]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, AV, PA]);
    // B[b·K + j]
    w.extend([(5 << 16) | OP_IMUL, UINT, BIDX1, BB, C_K]);
    w.extend([(5 << 16) | OP_IADD, UINT, BIDX, BIDX1, J]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PB, B, C_U0, BIDX]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, BV, PB]);
    w.extend([(5 << 16) | OP_FMUL, FLOAT, PROD, AV, BV]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, A0, ACCVAR]);
    w.extend([(5 << 16) | OP_FADD, FLOAT, A1, A0, PROD]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, A1]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCONT]);
    w.extend([(2 << 16) | OP_LABEL, B_OCONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, CTR2, BVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, CTRN, CTR2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, BVAR, CTRN]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    w.extend([(2 << 16) | OP_LABEL, B_OMERGE]);
    // OUT[i·K + j] += acc  (read-modify-write; one owner per element, no atomics)
    w.extend([(4 << 16) | OP_LOAD, FLOAT, ACCF, ACCVAR]);
    w.extend([
        (6 << 16) | OP_ACCESS_CHAIN,
        PTR_SB_F,
        POUT,
        OUT,
        C_U0,
        OUTIDX,
    ]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, OLD, POUT]);
    w.extend([(5 << 16) | OP_FADD, FLOAT, NEW, OLD, ACCF]);
    w.extend([(3 << 16) | OP_STORE, POUT, NEW]);
    w.extend([(2 << 16) | OP_BRANCH, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_ENDIF]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The dW reduction module as bytes.
pub fn gemm_dw_bytes(m: u32, n: u32, k: u32, local: u32) -> Vec<u8> {
    gemm_dw_module(m, n, k, local)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

// ── The cooperative-matrix (tensor-core) tiled GEMM — MILESTONE 3. ───────────────────────────────
// The batched GEMV re-reads the weight per batch row (O(m·n·k) traffic, no reuse) — memory-bound,
// slower than the CPU. The fix is the 16×16×16 MMA (SPV_KHR_cooperative_matrix, confirmed on the
// RTX 5080: M16 N16 K16, A=f16 B=f16 C=f32 — `examples/vk_coopmat_probe.rs`): one instruction folds
// a whole 16×16×16 block on the tensor cores, restoring arithmetic intensity. Mixed precision: f16
// matmul operands, f32 accumulate (the AdamW master weights stay f32 on the host).
//
// ONE builder covers all three trainer GEMMs by mapping each to the canonical `C[M,N] (+)= A[M,K]·
// B[K,N]` with per-operand row/col-major flags (the caller stages each f32 operand into an f16
// buffer, no transpose — the layout flag reads the natural source order) + an accumulate flag:
//   * forward   gemm_nt (out=a·bᵀ):  A=a row-major, B=b COL-major (bᵀ), C store.   M=m N=n K=k
//   * backward  gemm_nn (out=a·b):   A=a row-major, B=b row-major,     C store.   M=m N=n K=l
//   * backward  gemm_tn_add(out+=aᵀ·b): A=a COL-major (aᵀ), B=b row-major, C load+store. M=n N=k K=m
// One subgroup (32 lanes) computes one 16×16 output tile; dispatch `groups = (Np/16, Mp/16)`. All
// dims MUST be multiples of 16 — the caller zero-pads (zero products are exact, extra rows/cols are
// discarded on readback), so the kernel needs no boundary guards.

const OP_COMPOSITE_CONSTRUCT: u32 = 80; //  splat a scalar into a cooperative matrix (zero-init)
const OP_CONSTANT_COMPOSITE: u32 = 44; // OpConstantComposite (result type, result, constituents…)
const OP_PHI: u32 = 245; //                 loop-carried accumulator (structured, no Function spill)
const OP_TYPE_COOPMAT: u32 = 4456; //       OpTypeCooperativeMatrixKHR (comp, scope, rows, cols, use)
const OP_COOPMAT_LOAD: u32 = 4457; //       OpCooperativeMatrixLoadKHR (ty, res, ptr, layout, stride)
const OP_COOPMAT_STORE: u32 = 4458; //      OpCooperativeMatrixStoreKHR (ptr, obj, layout, stride)
const OP_COOPMAT_MULADD: u32 = 4459; //     OpCooperativeMatrixMulAddKHR (ty, res, a, b, c)
const CAP_FLOAT16: u32 = 9; //              gates OpTypeFloat 16 (device shaderFloat16)
const CAP_STORAGE_BUFFER_16BIT: u32 = 4433; // f16 SSBO element (SPV_KHR_16bit_storage)
const CAP_COOPERATIVE_MATRIX: u32 = 6022; // the MMA (SPV_KHR_cooperative_matrix)
const CAP_VULKAN_MEMORY_MODEL: u32 = 5345; // required alongside CooperativeMatrixKHR
const MEM_VULKAN: u32 = 3; //               MemoryModel.Vulkan (coopmat needs it, not GLSL450)
const COOPMAT_SCOPE_SUBGROUP: u32 = 3; //   the 16×16×16 tile is a subgroup-collective object
const COOP_USE_A: u32 = 0;
const COOP_USE_B: u32 = 1;
const COOP_USE_ACC: u32 = 2;
const COOP_LAYOUT_ROW: u32 = 0;
const COOP_LAYOUT_COL: u32 = 1;
const OP_TYPE_RUNTIME_ARRAY_: u32 = OP_TYPE_RUNTIME_ARRAY; // (alias for readability below)

/// **The cooperative-matrix tiled GEMM module** — `C[M,N] (+)= A[M,K]·B[K,N]`, f16 A/B, f32 C.
///
/// `mp`/`np`/`kp` are the padded dims (multiples of 16). `a_col`/`b_col` pick each operand's memory
/// layout (col-major = the transpose read for free — no host reorder); `accumulate` loads the
/// existing C tile as the MMA seed (`+=`, the dW read-modify-write) instead of a zero splat.
///
/// Layout ⇒ stride (leading dim, in elements): A row-major `Kp` / col-major `Mp`; B row-major `Np`
/// / col-major `Kp`; C always row-major `Np`. One subgroup owns one output tile; the K axis is a
/// structured loop over `Kp/16` MMAs with the accumulator carried by `OpPhi`. Gate:
/// `spirv-val --target-env vulkan1.3` (the coopmat capability needs 1.3) + `coopmat_gemm_check`.
pub fn coopmat_gemm_module(
    mp: u32,
    np: u32,
    kp: u32,
    a_col: bool,
    b_col: bool,
    accumulate: bool,
) -> Vec<u32> {
    assert!(
        mp % 16 == 0 && np % 16 == 0 && kp % 16 == 0,
        "coopmat dims must be padded to a multiple of 16"
    );
    let ktiles = kp / 16;
    let stride_a = if a_col { mp } else { kp };
    let stride_b = if b_col { kp } else { np };
    let stride_c = np;
    let layout_a = if a_col {
        COOP_LAYOUT_COL
    } else {
        COOP_LAYOUT_ROW
    };
    let layout_b = if b_col {
        COOP_LAYOUT_COL
    } else {
        COOP_LAYOUT_ROW
    };

    let mut idc = 0u32;
    macro_rules! id {
        () => {{
            idc += 1;
            idc
        }};
    }
    // structural ids
    let void = id!();
    let fnty = id!();
    let uint = id!();
    let f16 = id!();
    let f32t = id!();
    let bool_t = id!();
    let uvec3 = id!();
    let ptr_in_uvec3 = id!();
    let wgid = id!();
    let rta_f16 = id!();
    let buf_ab = id!();
    let ptr_sb_buf_ab = id!();
    let rta_f32 = id!();
    let buf_c = id!();
    let ptr_sb_buf_c = id!();
    let w_a = id!();
    let w_b = id!();
    let w_c = id!();
    let ptr_sb_f16 = id!();
    let ptr_sb_f32 = id!();
    let ty_a = id!();
    let ty_b = id!();
    let ty_c = id!();
    let main = id!();

    // uint constants (deduped by value) + f32 zero
    let mut const_words: Vec<u32> = Vec::new();
    let mut cvals: Vec<(u32, u32)> = Vec::new(); // (value, id)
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
    let c_16 = uconst(16);
    let c_scope = uconst(COOPMAT_SCOPE_SUBGROUP);
    let c_use_a = uconst(COOP_USE_A);
    let c_use_b = uconst(COOP_USE_B);
    let c_use_c = uconst(COOP_USE_ACC);
    let c_lay_a = uconst(layout_a);
    let c_lay_b = uconst(layout_b);
    let c_lay_row = uconst(COOP_LAYOUT_ROW);
    let c_stride_a = uconst(stride_a);
    let c_stride_b = uconst(stride_b);
    let c_stride_c = uconst(stride_c);
    let c_ktiles = uconst(ktiles);
    let c_1 = uconst(1);
    let f32_0 = id!();
    const_words.extend([(4 << 16) | OP_CONSTANT, f32t, f32_0, 0f32.to_bits()]);

    // body ids
    let b_entry = id!();
    let b_header = id!();
    let b_check = id!();
    let b_body = id!();
    let b_cont = id!();
    let b_merge = id!();
    let acc_phi = id!();
    let kk_phi = id!();
    let acc_init = id!();
    let acc_next = id!();
    let wg = id!();
    let colb = id!();
    let rowb = id!();
    let r0 = id!();
    let c0 = id!();
    let rc0 = id!();
    let base_c = id!();
    let p_cinit = id!();
    let kk16 = id!();
    let base_a = id!();
    let a_tmp = id!(); // col-major kk16*stride
    let base_b = id!();
    let b_tmp = id!();
    let p_a = id!();
    let p_b = id!();
    let mat_a = id!();
    let mat_b = id!();
    let p_out = id!();
    let cond = id!();
    let kk_next = id!();
    let bound = idc + 1;

    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, bound, 0];
    // capabilities → extensions → memory model → entry (logical layout order). The cooperative-matrix
    // capability REQUIRES the Vulkan memory model (spirv-val: "…must also be declared").
    for cap in [
        CAP_SHADER,
        CAP_FLOAT16,
        CAP_STORAGE_BUFFER_16BIT,
        CAP_VULKAN_MEMORY_MODEL,
        CAP_COOPERATIVE_MATRIX,
    ] {
        w.extend([(2 << 16) | OP_CAPABILITY, cap]);
    }
    for ext in [
        "SPV_KHR_16bit_storage",
        "SPV_KHR_vulkan_memory_model",
        "SPV_KHR_cooperative_matrix",
    ] {
        let e = lit_string(ext);
        w.push(((1 + e.len() as u32) << 16) | OP_EXTENSION);
        w.extend(&e);
    }
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_VULKAN]);
    let mn = lit_string("main");
    w.push(((3 + mn.len() as u32 + 1) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, main]);
    w.extend(&mn);
    w.push(wgid);
    w.extend([
        (6 << 16) | OP_EXECUTION_MODE,
        main,
        MODE_LOCAL_SIZE,
        32,
        1,
        1,
    ]);
    // decorations
    w.extend([(4 << 16) | OP_DECORATE, wgid, DEC_BUILT_IN, 26]); // BuiltIn.WorkgroupId
    w.extend([(4 << 16) | OP_DECORATE, rta_f16, DEC_ARRAY_STRIDE, 2]);
    w.extend([(3 << 16) | OP_DECORATE, buf_ab, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, buf_ab, 0, DEC_OFFSET, 0]);
    w.extend([(4 << 16) | OP_DECORATE, rta_f32, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, buf_c, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, buf_c, 0, DEC_OFFSET, 0]);
    for (var, binding) in [(w_a, 0u32), (w_b, 1), (w_c, 2)] {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    // scalar types
    w.extend([(2 << 16) | OP_TYPE_VOID, void]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, fnty, void]);
    w.extend([(4 << 16) | OP_TYPE_INT, uint, 32, 0]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, f16, 16]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, f32t, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, bool_t]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, uvec3, uint, 3]);
    // constants (must precede the cooperative-matrix types that reference them)
    w.extend(&const_words);
    // cooperative-matrix types: A/B are f16, the accumulator is f32
    w.extend([
        (7 << 16) | OP_TYPE_COOPMAT,
        ty_a,
        f16,
        c_scope,
        c_16,
        c_16,
        c_use_a,
    ]);
    w.extend([
        (7 << 16) | OP_TYPE_COOPMAT,
        ty_b,
        f16,
        c_scope,
        c_16,
        c_16,
        c_use_b,
    ]);
    w.extend([
        (7 << 16) | OP_TYPE_COOPMAT,
        ty_c,
        f32t,
        c_scope,
        c_16,
        c_16,
        c_use_c,
    ]);
    // input builtin + SSBO types/vars
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_in_uvec3, SC_INPUT, uvec3]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_in_uvec3, wgid, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY_, rta_f16, f16]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, buf_ab, rta_f16]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_buf_ab,
        SC_STORAGE_BUFFER,
        buf_ab,
    ]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY_, rta_f32, f32t]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, buf_c, rta_f32]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_buf_c,
        SC_STORAGE_BUFFER,
        buf_c,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_ab,
        w_a,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_ab,
        w_b,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_c,
        w_c,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_f16,
        SC_STORAGE_BUFFER,
        f16,
    ]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_f32,
        SC_STORAGE_BUFFER,
        f32t,
    ]);

    // ── main ──
    w.extend([(5 << 16) | OP_FUNCTION, void, main, 0, fnty]);
    w.extend([(2 << 16) | OP_LABEL, b_entry]);
    w.extend([(4 << 16) | OP_LOAD, uvec3, wg, wgid]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, uint, colb, wg, 0]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, uint, rowb, wg, 1]);
    w.extend([(5 << 16) | OP_IMUL, uint, r0, rowb, c_16]);
    w.extend([(5 << 16) | OP_IMUL, uint, c0, colb, c_16]);
    // C tile base (row-major, kk-independent): r0·Np + c0
    w.extend([(5 << 16) | OP_IMUL, uint, rc0, r0, c_stride_c]);
    w.extend([(5 << 16) | OP_IADD, uint, base_c, rc0, c0]);
    // accumulator seed: load the current C tile (+=) or splat zero
    if accumulate {
        w.extend([
            (6 << 16) | OP_ACCESS_CHAIN,
            ptr_sb_f32,
            p_cinit,
            w_c,
            c_u0,
            base_c,
        ]);
        w.extend([
            (6 << 16) | OP_COOPMAT_LOAD,
            ty_c,
            acc_init,
            p_cinit,
            c_lay_row,
            c_stride_c,
        ]);
    } else {
        w.extend([(4 << 16) | OP_COMPOSITE_CONSTRUCT, ty_c, acc_init, f32_0]);
    }
    w.extend([(2 << 16) | OP_BRANCH, b_header]);
    // loop header: the accumulator + k-tile counter are loop-carried (OpPhi)
    w.extend([(2 << 16) | OP_LABEL, b_header]);
    w.extend([
        (7 << 16) | OP_PHI,
        ty_c,
        acc_phi,
        acc_init,
        b_entry,
        acc_next,
        b_cont,
    ]);
    w.extend([
        (7 << 16) | OP_PHI,
        uint,
        kk_phi,
        c_u0,
        b_entry,
        kk_next,
        b_cont,
    ]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, b_merge, b_cont, 0]);
    w.extend([(2 << 16) | OP_BRANCH, b_check]);
    w.extend([(2 << 16) | OP_LABEL, b_check]);
    w.extend([(5 << 16) | OP_ULESS_THAN, bool_t, cond, kk_phi, c_ktiles]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, cond, b_body, b_merge]);
    w.extend([(2 << 16) | OP_LABEL, b_body]);
    w.extend([(5 << 16) | OP_IMUL, uint, kk16, kk_phi, c_16]);
    // A tile base: row-major r0·Ka + kk16 ; col-major kk16·Ma + r0
    if a_col {
        w.extend([(5 << 16) | OP_IMUL, uint, a_tmp, kk16, c_stride_a]);
        w.extend([(5 << 16) | OP_IADD, uint, base_a, a_tmp, r0]);
    } else {
        w.extend([(5 << 16) | OP_IMUL, uint, a_tmp, r0, c_stride_a]);
        w.extend([(5 << 16) | OP_IADD, uint, base_a, a_tmp, kk16]);
    }
    // B tile base: row-major kk16·Nb + c0 ; col-major c0·Kb + kk16
    if b_col {
        w.extend([(5 << 16) | OP_IMUL, uint, b_tmp, c0, c_stride_b]);
        w.extend([(5 << 16) | OP_IADD, uint, base_b, b_tmp, kk16]);
    } else {
        w.extend([(5 << 16) | OP_IMUL, uint, b_tmp, kk16, c_stride_b]);
        w.extend([(5 << 16) | OP_IADD, uint, base_b, b_tmp, c0]);
    }
    w.extend([
        (6 << 16) | OP_ACCESS_CHAIN,
        ptr_sb_f16,
        p_a,
        w_a,
        c_u0,
        base_a,
    ]);
    w.extend([
        (6 << 16) | OP_COOPMAT_LOAD,
        ty_a,
        mat_a,
        p_a,
        c_lay_a,
        c_stride_a,
    ]);
    w.extend([
        (6 << 16) | OP_ACCESS_CHAIN,
        ptr_sb_f16,
        p_b,
        w_b,
        c_u0,
        base_b,
    ]);
    w.extend([
        (6 << 16) | OP_COOPMAT_LOAD,
        ty_b,
        mat_b,
        p_b,
        c_lay_b,
        c_stride_b,
    ]);
    w.extend([
        (6 << 16) | OP_COOPMAT_MULADD,
        ty_c,
        acc_next,
        mat_a,
        mat_b,
        acc_phi,
    ]);
    w.extend([(2 << 16) | OP_BRANCH, b_cont]);
    w.extend([(2 << 16) | OP_LABEL, b_cont]);
    w.extend([(5 << 16) | OP_IADD, uint, kk_next, kk_phi, c_1]);
    w.extend([(2 << 16) | OP_BRANCH, b_header]);
    // merge: store the accumulated tile (the header phi holds the final value here)
    w.extend([(2 << 16) | OP_LABEL, b_merge]);
    w.extend([
        (6 << 16) | OP_ACCESS_CHAIN,
        ptr_sb_f32,
        p_out,
        w_c,
        c_u0,
        base_c,
    ]);
    w.extend([
        (5 << 16) | OP_COOPMAT_STORE,
        p_out,
        acc_phi,
        c_lay_row,
        c_stride_c,
    ]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The cooperative-matrix GEMM module as bytes.
pub fn coopmat_gemm_bytes(
    mp: u32,
    np: u32,
    kp: u32,
    a_col: bool,
    b_col: bool,
    accumulate: bool,
) -> Vec<u8> {
    coopmat_gemm_module(mp, np, kp, a_col, b_col, accumulate)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// f32 → IEEE-754 binary16 bits (round-to-nearest-even) — the operand cast at the coopmat buffer
/// boundary (the MMA takes f16 A/B). Handles subnormals, overflow→inf, and inf/nan.
pub fn f16_from_f32(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let e = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if e == 0xff {
        return sign | 0x7c00 | (if mant != 0 { 0x200 } else { 0 }); // inf / nan
    }
    let exp = e - 127 + 15;
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow → inf
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // too small → signed zero
        }
        let m = mant | 0x80_0000; // implicit 1
        let shift = (14 - exp) as u32;
        let mut half = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) == 1) {
            half += 1;
        }
        return sign | half;
    }
    let mut half = ((exp as u16) << 10) | ((mant >> 13) as u16);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1; // carry rolls mantissa into exponent naturally
    }
    sign | half
}
