//! THE Q5_K chart_native PIN — the GSQ-RCO shard's 24 `Q5_K` tensors (`output.weight`, 12 `ssm_out`,
//! 7 `attn_qkv_gate`, 2 `attn_q`, 2 `attn_output`) served straight from their stored 176-byte
//! super-blocks through apeiron's `chart_native` faces, the ones the chain's native row dot calls
//! (`serving/peregrine` `matvec.rs::native_row_dot`: `row_dot_fast` on an AVX2 build,
//! `row_dot_plan` the exact fallback) and the ones its `REFUSED_AS_STORED` derivation probes by
//! type id (`qwen4_load_tests::refused_as_stored_is_derived_from_the_basis`). `Q5_K` is in both
//! family tables, so the chain does not refuse it (Orca item 726: the "unserved" finding read the
//! DP4A pack table, `format::quant::block_geom`, which that derivation does not read; the first
//! test below pins both tables' answers).
//!
//! The oracle is llama.cpp's own `dequantize_row_q5_K` (ggml-quants.c at `af6528e`), run through
//! the box's `libggml-base.so` by `tools/item719-llama-oracle.c` over every `Q5_K` block of the
//! shard (24 tensors, 3,264,512 blocks) and over the synthetic stream of
//! `tools/item726-q5k-synth.py` (65,536 blocks: every six-bit `(scale, min)` pair at every
//! sub-block position, every five-bit code at every lane, nine finite `f16` `d`/`dmin` values in
//! every pairing). The test transcribes `dequantize_row_q5_K` in its operation order (`f32`
//! throughout, no FMA: the box's library emits `mulss`/`subss` only) and must reproduce llama.cpp's
//! order-independent aggregates — the u64 sum, xor and mix of the `f32` bit patterns, the NaN count
//! and max |w| — on both inputs (`evidence/item726/oracle/`). Then every row of every tensor goes
//! through the two faces:
//!
//! - the exact face (`row_dot_plan`, AVX2 and portable twins) is BIT-IDENTICAL to the exact `i128`
//!   fold of the transcription's own fields (`d·sc·q − dmin·m` in Q32.32, every weight an exact
//!   integer: an `f16` times a six-bit times a five-bit code), so the kernels read every stored
//!   field as llama.cpp does and form no rounded weight;
//! - the exact face against llama.cpp's own `f32` weights differs by at most their rounding,
//!   `Σ_j |x̂_j|·(2^-22·|y_j| + 2^-148)` plus the `f64` sum's slack: the stated bound (llama.cpp
//!   rounds `y = d·sc·q − dmin·m` to `f32`; the exact face does not);
//! - the fast face (`row_dot_fast`) sits inside the `fastrows` bound against the exact `f64` fold,
//!   `Σ_b (S_b/2)·Σ_{j∈b}|w_j| + (bound + 1)·2^-32 + 1e-6`, both twins bit-identical.
//!
//! The counter (`format::expand_count`, feature `expand-count`) reads 0 at every stage — the
//! control reads it non-zero on purpose first (`Gguf::dequant` of one `F32` tensor of the same
//! shard) — so the chart_native path forms no `f32` weight across all 835,715,072 stored weights.
//!
//! Run: `Q5_K_RAW=<synth stream> GSQ_IQ_GGUF=<shard> cargo test --release -p nous --features
//! gpu,expand-count --test q5_k_chart_native_pin -- --include-ignored --nocapture`. Without the
//! inputs the shard test SKIPs (counted as a pass by `tools/gpu-correctness-gate.sh`); the table
//! test needs no input.
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "the pin: the printed rows are the artifact, and the reference transcribes llama.cpp's \
              arithmetic in its own operation order, cast for cast"
)]

use nous::engine::chart_native::{
    act_plan_admitted, build_act_plan, row_dot_fast, row_dot_native, row_dot_plan, ActPlan,
    ChartNativeError, GGML_TYPE_Q5_K,
};
use nous::format::gguf::Gguf;
use nous::format::quant::{f16_to_f32, QK_K};

/// Bytes per `block_q5_K` (`ggml-common.h` at `af6528e`: `f16 d`, `f16 dmin`, `scales[12]`,
/// `qh[32]`, `qs[128]`): 2 + 2 + 12 + 32 + 128.
const BB: usize = 176;
const LANES: usize = QK_K;

/// llama.cpp's `get_scale_min_k4` (ggml-quants.c at `af6528e`), transcribed.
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

/// `dequantize_row_q5_K` transcribed in its operation order: `d`, `min` from the `f16` words, then
/// per 64-weight window `d1 = d·sc`, `m1 = min·m`, `y = d1·(lo + qh?16:0) − m1` — `f32` throughout.
fn dequant_row_q5_k_llamacpp(blk: &[u8], y: &mut [f32; LANES]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let min = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let (sc, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..176]);
    let mut is = 0usize;
    let (mut u1, mut u2) = (1u8, 2u8);
    for j in (0..LANES).step_by(64) {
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

/// One stored block's exact fields in Q32.32: `d`, `dmin` as integers (`f16 · 2^32`, always whole),
/// the eight `(sc, m)` pairs, and the 256 five-bit codes in llama.cpp's weight order.
struct Fields {
    d: i64,
    dmin: i64,
    sc: [u8; 8],
    m: [u8; 8],
    q: [u8; LANES],
}

fn f16_to_q32_32(h: u16) -> i64 {
    let v = f64::from(f16_to_f32(h)) * 4_294_967_296.0;
    assert!(v.fract() == 0.0, "every finite f16 is whole in Q32.32");
    v as i64
}

fn fields(blk: &[u8]) -> Fields {
    let mut f = Fields {
        d: f16_to_q32_32(u16::from_le_bytes([blk[0], blk[1]])),
        dmin: f16_to_q32_32(u16::from_le_bytes([blk[2], blk[3]])),
        sc: [0; 8],
        m: [0; 8],
        q: [0; LANES],
    };
    let (sc, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..176]);
    for j in 0..8 {
        let (s, m) = scale_min(sc, j);
        f.sc[j] = s;
        f.m[j] = m;
    }
    for p in 0..4 {
        for l in 0..32 {
            f.q[64 * p + l] = (qs[32 * p + l] & 0xF) | (((qh[l] >> (2 * p)) & 1) << 4);
            f.q[64 * p + 32 + l] = (qs[32 * p + l] >> 4) | (((qh[l] >> (2 * p + 1)) & 1) << 4);
        }
    }
    f
}

/// The exact weight `d·sc·q − dmin·m` of lane `j` of block `f`, in Q32.32 (an `i64`: at most
/// `65504·63·31·2^32 < 2^59`).
#[inline]
fn weight_q32(f: &Fields, j: usize) -> i64 {
    let g = j / 32;
    f.d * i64::from(f.sc[g]) * i64::from(f.q[j]) - f.dmin * i64::from(f.m[g])
}

/// The order-independent aggregates of the `f32` bit patterns (the oracle's five).
#[derive(Default)]
struct Agg {
    blocks: u64,
    nan: u64,
    maxabs: f32,
    sum: u64,
    xor: u64,
    mix: u64,
}

fn fold(agg: &mut Agg, y: &[f32; LANES]) {
    for &w in y {
        let bits = u64::from(w.to_bits());
        agg.sum = agg.sum.wrapping_add(bits);
        agg.xor ^= bits;
        agg.mix = agg
            .mix
            .wrapping_add(bits.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        agg.nan += u64::from(w.is_nan());
        agg.maxabs = agg.maxabs.max(w.abs());
    }
    agg.blocks += 1;
}

/// A deterministic Q32.32 activation in [−8, 8): `x[j] = (splitmix(j) mod 2^16 − 2^15)·2^12`.
fn activation(k: usize) -> Vec<i64> {
    (0..k)
        .map(|j| {
            let mut z = (j as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x719);
            z ^= z >> 31;
            let v = (z % 65_536) as i64 - 32_768;
            v << 12
        })
        .collect()
}

/// The per-row verdicts: the exact face's identity against the exact fold, both twins' identity,
/// the fast face's error against the `f64` fold over the stated bound, and the exact face's gap to
/// llama.cpp's own `f32` weights over their rounding bound. Every maximum is kept.
#[derive(Default)]
struct RowStats {
    rows: u64,
    exact_mismatch: u64,
    twin_mismatch: u64,
    fast_worst: f64,
    fast_ratio: f64,
    fast_twin_mismatch: u64,
    llamacpp_worst: f64,
    llamacpp_ratio: f64,
}

fn one_row(row: &[u8], blocks: usize, plan: &ActPlan, x: &[i64], agg: &mut Agg, st: &mut RowStats) {
    let k = blocks * LANES;
    let mut y = vec![0f32; k];
    let mut fl = Vec::with_capacity(blocks);
    let mut yb = [0f32; LANES];
    for b in 0..blocks {
        let blk = &row[b * BB..(b + 1) * BB];
        fl.push(fields(blk));
        dequant_row_q5_k_llamacpp(blk, &mut yb);
        y[b * LANES..(b + 1) * LANES].copy_from_slice(&yb);
        fold(agg, &yb);
    }
    // the exact fold of the transcription's fields, in units of 2^-64; the f64 reference dot; the
    // fastrows bound; llama.cpp's f32 weights dotted with the quantized activation and their bound
    let mut acc = 0i128;
    let (mut ref_dot, mut bound, mut ydot, mut bound_y, mut ysum_abs) =
        (0f64, 0f64, 0f64, 0f64, 0f64);
    for j in 0..k {
        let w = weight_q32(&fl[j / LANES], j % LANES);
        let s = plan.act_scales[j / 32];
        let xhat = i128::from(s) * i128::from(plan.codes[j]);
        acc += i128::from(w) * xhat;
        let w_r = w as f64 * 2f64.powi(-32);
        let s_r = s as f64 * 2f64.powi(-32);
        let xhat_r = s_r * f64::from(plan.codes[j]);
        ref_dot += w_r * (x[j] as f64 * 2f64.powi(-32));
        bound += w_r.abs() * s_r / 2.0;
        ydot += f64::from(y[j]) * xhat_r;
        ysum_abs += f64::from(y[j]).abs() * xhat_r.abs();
        bound_y += xhat_r.abs() * (2f64.powi(-22) * f64::from(y[j].abs()) + 2f64.powi(-148));
    }
    bound += (bound + 1.0) * 2f64.powi(-32) + 1e-6;
    bound_y += k as f64 * 2f64.powi(-53) * ysum_abs;
    st.rows += 1;
    let ex_avx = row_dot_plan(GGML_TYPE_Q5_K, row, blocks, plan, true).expect("admitted call");
    let ex_por = row_dot_plan(GGML_TYPE_Q5_K, row, blocks, plan, false).expect("admitted call");
    st.twin_mismatch += u64::from(ex_avx != ex_por);
    st.exact_mismatch += u64::from(ex_avx != acc);
    let fa_avx = row_dot_fast(GGML_TYPE_Q5_K, row, blocks, plan, true).expect("finite scales");
    let fa_por = row_dot_fast(GGML_TYPE_Q5_K, row, blocks, plan, false).expect("finite scales");
    st.fast_twin_mismatch += u64::from(fa_avx.to_bits() != fa_por.to_bits());
    let e_fast = (f64::from(fa_avx) - ref_dot).abs();
    st.fast_worst = st.fast_worst.max(e_fast);
    st.fast_ratio = st.fast_ratio.max(e_fast / bound);
    let e_y = (acc as f64 * 2f64.powi(-64) - ydot).abs();
    st.llamacpp_worst = st.llamacpp_worst.max(e_y);
    st.llamacpp_ratio = st.llamacpp_ratio.max(e_y / bound_y);
}

fn report(name: &str, st: &RowStats) {
    println!(
        "{name}: {} rows; exact face vs the exact fold mismatches {}; AVX2/portable twin mismatches exact {} fast {}; \
         fast face vs the f64 fold max {:.3e} ({:.3}% of its bound); exact face vs llama.cpp's f32 weights max {:.3e} ({:.3}% of their rounding bound)",
        st.rows,
        st.exact_mismatch,
        st.twin_mismatch,
        st.fast_twin_mismatch,
        st.fast_worst,
        100.0 * st.fast_ratio,
        st.llamacpp_worst,
        100.0 * st.llamacpp_ratio
    );
    assert_eq!(
        st.exact_mismatch, 0,
        "{name}: the exact face is bit-identical to the fold"
    );
    assert_eq!(st.twin_mismatch, 0, "{name}: the exact twins agree");
    assert_eq!(st.fast_twin_mismatch, 0, "{name}: the fast twins agree");
    assert!(st.fast_ratio <= 1.0, "{name}: the fast face left its bound");
    assert!(
        st.llamacpp_ratio <= 1.0,
        "{name}: the exact face left llama.cpp's rounding bound"
    );
}

fn plan_for(x: &[i64], k: usize) -> ActPlan {
    let xf: Vec<f64> = x.iter().map(|&v| v as f64 * 2f64.powi(-32)).collect();
    let plan = build_act_plan(&xf).expect("bounded activations quantize");
    assert!(
        act_plan_admitted(GGML_TYPE_Q5_K, k, &plan),
        "the Q5_K admission holds for this plan"
    );
    plan
}

/// Both `chart_native` family tables carry `Q5_K` (the chain's two type-id probes answer something
/// other than `UnsupportedType`, so its derivation does not refuse the type), the DP4A pack table
/// carries its stored geometry (`block_geom(13)` is `Some((256, 176))`, the affine carrier
/// `Carrier::Q5K`) and no lattice carrier: the tables' answers, pinned.
#[test]
fn q5_k_is_served_by_both_chart_native_faces_and_carries_the_dp4a_geometry() {
    // The literal id: every probe below is by type id, so any type outside both tables would
    // answer as Q5_K does and a mutated constant would stay green.
    assert_eq!(GGML_TYPE_Q5_K, 13, "ggml Q5_K is type id 13");
    let empty = ActPlan {
        codes: vec![],
        act_scales: vec![],
        xsums: vec![],
    };
    let exact = row_dot_native(GGML_TYPE_Q5_K, &[], 0, &[], &[], &[], false);
    let fast = row_dot_fast(GGML_TYPE_Q5_K, &[], 0, &empty, false);
    println!("Q5_K type-id probes: row_dot_native {exact:?}, row_dot_fast {fast:?}");
    assert!(
        !matches!(exact, Err(ChartNativeError::UnsupportedType { .. })),
        "the exact face must know Q5_K"
    );
    assert!(
        !matches!(fast, Err(ChartNativeError::UnsupportedType { .. })),
        "the fast face must know Q5_K"
    );
    assert!(
        matches!(
            row_dot_native(99, &[], 0, &[], &[], &[], false),
            Err(ChartNativeError::UnsupportedType { .. })
        ),
        "the control: an unknown type is refused as unsupported"
    );
    // d4057b4d gave the DP4A pack table the Q5_K arm: `block_geom` answers the stored block's own
    // geometry, 256 weights (`Q5_K_QK` = `QK_K`) by 176 bytes (`Q5_K_BLOCK_BYTES` =
    // 2 + 2 + 12 + 32 + 128, `sizeof(block_q5_K)` at af6528e). The literals pin that pair the way
    // `format::quant`'s own `block_geom` unit test does (`Some((256, 176))`), so a moved constant
    // fails here too rather than moving both sides together.
    assert_eq!(
        nous::format::quant::block_geom(GGML_TYPE_Q5_K),
        Some((256, 176)),
        "the DP4A pack table carries Q5_K's stored geometry"
    );
    assert_eq!(
        nous::gpu::simt::Carrier::lattice_of_ggml_type(GGML_TYPE_Q5_K),
        None,
        "Q5_K is the affine carrier, not a lattice one"
    );
    let x = activation(2048);
    let plan = plan_for(&x, 2048);
    assert_eq!(plan.codes.len(), 2048);
    assert_eq!(plan.act_scales.len(), 64);
    assert_eq!(plan.xsums.len(), 64, "the affine family's per-group sums");
    let mut blk = [0u8; BB];
    blk[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
    let row = blk.repeat(8);
    let ex = row_dot_plan(GGML_TYPE_Q5_K, &row, 8, &plan, false).expect("an admitted call");
    assert_eq!(ex, 0, "all-zero codes and scales dot to zero");
    let fa = row_dot_fast(GGML_TYPE_Q5_K, &row, 8, &plan, false).expect("finite scales");
    assert_eq!(fa.to_bits(), 0.0f32.to_bits());
}

/// The synthetic stream: the transcription reproduces llama.cpp's aggregates over every block, and
/// 8,192 rows of k = 2048 serve exactly / within the bounds (SKIPs without `Q5_K_RAW`). The real
/// shard: every `Q5_K` block through the transcription against llama.cpp's aggregates, every row
/// through both faces, the counter 0 throughout (SKIPs without `GSQ_IQ_GGUF`).
#[test]
#[ignore = "reads the staged synthetic stream and the GSQ-RCO shard: run with --ignored and the inputs"]
fn q5_k_blocks_agree_with_llama_cpp_and_every_row_serves_exactly() {
    let synth = std::env::var("Q5_K_RAW").ok();
    let real = std::env::var("GSQ_IQ_GGUF").ok();
    if synth.is_none() && real.is_none() {
        println!("SKIP: Q5_K_RAW and GSQ_IQ_GGUF not set");
        return;
    }
    // llama.cpp af6528e, dequantize_row_q5_K through tools/item719-llama-oracle.c: the synthetic
    // stream (65,536 blocks, sha256 6aa7f6a6…bab1) and the real shard d7d93422 (24 tensors,
    // 3,264,512 blocks); evidence/item726/oracle/
    let synth_want = (
        65_536u64,
        0u64,
        0x007f_7112_0beb_e3c7u64,
        0x0000_0000_4e8c_d0ebu64,
        0x463c_263f_cd34_1353u64,
        127_930_176f32,
    );
    let real_want = (
        3_264_512u64,
        0u64,
        0x1836_69a4_0eb0_01f0u64,
        0x0000_0000_f1da_b758u64,
        0x9d03_87d9_14c0_68b0u64,
        2.912_376_4f32,
    );
    if let Some(path) = &synth {
        let raw = std::fs::read(path).expect("read the staged stream");
        assert_eq!(raw.len() % BB, 0, "whole blocks only");
        let blocks = raw.len() / BB;
        let k = 2048;
        let x = activation(k);
        let plan = plan_for(&x, k);
        let mut agg = Agg::default();
        let mut st = RowStats::default();
        let rows = blocks / (k / LANES);
        for r in 0..rows {
            one_row(
                &raw[r * (k / LANES) * BB..(r + 1) * (k / LANES) * BB],
                k / LANES,
                &plan,
                &x,
                &mut agg,
                &mut st,
            );
        }
        println!(
            "synthetic Q5_K: blocks {} nan {} maxabs {} sum {:#018x} xor {:#018x} mix {:#018x}",
            agg.blocks, agg.nan, agg.maxabs, agg.sum, agg.xor, agg.mix
        );
        assert_eq!(agg.blocks, synth_want.0, "synthetic blocks");
        assert_eq!(agg.nan, synth_want.1, "synthetic NaN count");
        assert_eq!(agg.sum, synth_want.2, "synthetic Σ bits");
        assert_eq!(agg.xor, synth_want.3, "synthetic ⊕ bits");
        assert_eq!(agg.mix, synth_want.4, "synthetic mixed bits");
        assert_eq!(
            agg.maxabs.to_bits(),
            synth_want.5.to_bits(),
            "synthetic max |w|"
        );
        report("synthetic Q5_K rows (k = 2048)", &st);
    }

    let Some(shard) = &real else { return };
    let gguf = Gguf::open(shard).expect("gguf open");
    let tensors: Vec<_> = gguf
        .header
        .tensors
        .iter()
        .filter(|t| t.ggml_type == GGML_TYPE_Q5_K)
        .collect();
    assert_eq!(tensors.len(), 24, "the shard's Q5_K tensors");
    // the control: the counter is live
    #[cfg(feature = "expand-count")]
    {
        let t = gguf
            .header
            .tensor("blk.0.ffn_gate_inp.weight")
            .expect("an F32 tensor");
        assert_eq!(t.dims, vec![2048, 256], "the 35B's F32 router tensor");
        assert_eq!(
            nous::format::expand_count::take(),
            0,
            "nothing expanded before"
        );
        let v = gguf
            .dequant_prefix("blk.0.ffn_gate_inp.weight", 2048)
            .expect("dequant F32");
        assert_eq!(v.len(), 2048);
        assert_eq!(
            nous::format::expand_count::take(),
            2048,
            "the counter counts a real f32 expansion"
        );
    }
    let plans: Vec<(usize, Vec<i64>, ActPlan)> = [2048usize, 4096]
        .into_iter()
        .map(|k| {
            let x = activation(k);
            let plan = plan_for(&x, k);
            (k, x, plan)
        })
        .collect();
    let mut total = Agg::default();
    let mut bytes = 0u64;
    for td in &tensors {
        let name = String::from_utf8_lossy(&td.name).into_owned();
        let k = td.dims[0] as usize;
        assert!(k == 2048 || k == 4096, "{name}: k = {k}");
        let rows: usize = td.dims.iter().skip(1).product::<u64>() as usize;
        let blocks = rows * (k / LANES);
        bytes += (blocks * BB) as u64;
        let raw = gguf
            .tensor_bytes_prefix(td, (blocks * BB) as u64)
            .expect("the stored bytes");
        let (_, x, plan) = plans.iter().find(|(kk, _, _)| *kk == k).expect("the plan");
        let mut agg = Agg::default();
        let mut st = RowStats::default();
        let t0 = std::time::Instant::now();
        for r in 0..rows {
            one_row(
                &raw[r * (k / LANES) * BB..(r + 1) * (k / LANES) * BB],
                k / LANES,
                plan,
                x,
                &mut agg,
                &mut st,
            );
        }
        println!(
            "{name}: [{k}, {rows}] {blocks} blocks, {} stored bytes, {:.2} s; aggregates blocks {} nan {} maxabs {} sum {:#018x} xor {:#018x} mix {:#018x}; f32 expansions {}",
            blocks * BB,
            t0.elapsed().as_secs_f64(),
            agg.blocks,
            agg.nan,
            agg.maxabs,
            agg.sum,
            agg.xor,
            agg.mix,
            expand_now()
        );
        assert_eq!(expand_now(), 0, "{name}: chart_native formed an f32 weight");
        total.blocks += agg.blocks;
        total.nan += agg.nan;
        total.sum = total.sum.wrapping_add(agg.sum);
        total.xor ^= agg.xor;
        total.mix = total.mix.wrapping_add(agg.mix);
        total.maxabs = total.maxabs.max(agg.maxabs);
        report(&name, &st);
    }
    assert_eq!(total.blocks, real_want.0, "the real blocks");
    assert_eq!(bytes, 574_554_112, "the stored Q5_K bytes of the shard");
    assert_eq!(total.nan, real_want.1, "real NaN count");
    assert_eq!(total.sum, real_want.2, "real Σ bits");
    assert_eq!(total.xor, real_want.3, "real ⊕ bits");
    assert_eq!(total.mix, real_want.4, "real mixed bits");
    assert_eq!(
        total.maxabs.to_bits(),
        real_want.5.to_bits(),
        "real max |w|"
    );
    println!(
        "real Q5_K: 24 tensors, {} blocks, {bytes} stored bytes; the transcription's aggregates equal llama.cpp's",
        total.blocks
    );
    assert_eq!(
        expand_take(),
        0,
        "THE PIN: every Q5_K tensor of the GSQ-RCO shard through both chart_native faces formed no f32 weight"
    );
}

#[cfg(feature = "expand-count")]
fn expand_now() -> u64 {
    nous::format::expand_count::get()
}

#[cfg(not(feature = "expand-count"))]
fn expand_now() -> u64 {
    0
}

#[cfg(feature = "expand-count")]
fn expand_take() -> u64 {
    nous::format::expand_count::take()
}

#[cfg(not(feature = "expand-count"))]
fn expand_take() -> u64 {
    0
}
