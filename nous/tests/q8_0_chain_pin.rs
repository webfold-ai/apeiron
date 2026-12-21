//! The Q8_0 as-stored carrier on the DP4A decode chain — the identity probe against the previous
//! f32 re-chart, the llama.cpp oracle, the counting pin and the device leg (Orca item 727).
//!
//! The 35B UD-Q4_K_M file (`Qwen4-35B-A3B-UD-Q4_K_M`, shard 1) carries 413 `Q8_0` tensors
//! (2,259,943,424 weights: the shared-expert FFN of every layer, the attention q/k/v/output of
//! ten layers, the hyper-connection injections, `ssm_beta_alpha`, the LM head); the GSQ-RCO shard
//! (`d7d93422…`) carries 280 (463,994,880 weights). Until this item `pack_group` dequantized every
//! one of them to `f32` and re-charted the result at `Carrier::Q8` — a second quantization, since
//! `pack_proj_f32` re-derives `d = (hi − lo)/255`, rounds `lo` to `f16` and re-rounds every code
//! (llama.cpp's `Q8_0` quantizer puts the max-abs code at ±127, so a block's code range is
//! 128..254, never the 255 the chart assumes). Now the stored block IS the chart
//! (`pack_q8_0_raw`): the int8 byte with its sign bit inverted as the carrier's unsigned code, the
//! stored `f16` scale beside `f16(−128·d)`.
//!
//! Four pins, each `--ignored` (they read a 35B shard) and run in release on the box:
//!
//! 1. `the_previous_f32_chart_was_a_lossy_rechart_the_as_stored_chart_is_the_stored_face`: every
//!    Q8_0 tensor of `$Q8_0_GGUF`, block by block, the previous chart against the as-stored chart
//!    and both against the stored face `d·q`. The as-stored face is bit-identical to the stored
//!    face on every weight (asserted); the previous chart's identical-block count, `d`/`lo`/code
//!    equalities and weight error are measured and pinned per file (sha256).
//! 2. `q8_0_blocks_agree_with_llama_cpp`: the stored face's order-independent aggregates (blocks,
//!    NaN count, max |w|, Σ bits, ⊕ bits, Σ bits·0x9E3779B97F4A7C15) over every Q8_0 tensor of
//!    `$Q8_0_GGUF` and over the synthetic stream `$Q8_0_RAW` (`tools/item727-q8-synth.py`: every
//!    finite `f16` scale, every `(lane, code)` pair), equal to `dequantize_row_q8_0` of the box's
//!    `libggml-base.so` at llama.cpp `af6528e` through `tools/item719-llama-oracle.c` (pinned;
//!    `evidence/item727/oracle/`).
//! 3. `q8_0_through_the_chain_loader_expands_nothing`: THE COUNTING PIN — a control first, then
//!    every Q8_0 tensor of the file and the chain-shaped groups through `pack_group` at
//!    `Carrier::Q8` with ZERO `f32` expansions; the mixed group and the ragged `k` refused by name.
//! 4. `q8_0_dp4a_row_against_the_cpu_carrier`: one real group (blk.0 `ffn_gate_shexp` +
//!    `ffn_up_shexp`, 1024 rows × 2048) through the row DP4A decode kernel and the scalar GEMV on
//!    the device (when one is present), against the exact i128 fold of the stored block, within the
//!    f32 epilogue bound.
//!
//! `Q8_0_GGUF=<gguf> [Q8_0_RAW=<stream>] cargo test --release -p nous --features
//! gpu,expand-count --test q8_0_chain_pin -- --ignored --nocapture` (CPU only when no Vulkan
//! device is present), on lavapipe (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`),
//! on the 3060 under the item lease.
#![cfg(all(feature = "gpu", feature = "expand-count"))]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "the pin: the printed rows are the artifact"
)]

use nous::engine::Q8Activation;
use nous::format::expand_count;
use nous::format::gguf::{Gguf, TensorDesc};
use nous::format::quant::{f16_to_f32, q8_0_codes, GGML_TYPE_Q8_0, Q8_0_BLOCK_BYTES, Q8_0_QK};
use nous::gpu::decode::pack::{dmf_of, pack_proj_f32, pack_q8_0_raw, Proj};
use nous::gpu::decode::state::{dequant_rows, pack_group, LayerCfg};
use nous::gpu::decode::upload::head_chart;
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::{Buffer, Dispatch, Gpu};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// ggml's `Q5_K` id. At the item 727 head apeiron had no reader, geometry or constant for the
/// type (the item 726 probe); item 728's carrier adds them, so the pin below measures the group
/// served as stored.
const GGML_TYPE_Q5_K: u32 = 13;

const K: usize = 2048; // the 35B's embedding_length: the shexp rows' width and the head's
const GROUP_ROWS: usize = 2 * 512; // blk.0 ffn_gate_shexp + ffn_up_shexp

fn layer_cfg() -> LayerCfg {
    LayerCfg {
        hidden: K as u32,
        dff: 512,
        nh: 16,
        nkv: 2,
        hd: 256,
        tmax: 16,
        eps: 1e-6,
        theta: 1e7,
        rope_dims: 64,
        carrier: Carrier::Q4,
        lm: Carrier::Q8,
    }
}

fn name_of(t: &TensorDesc) -> String {
    String::from_utf8_lossy(&t.name).to_string()
}

fn rows_of(t: &TensorDesc) -> usize {
    t.dims[1..].iter().product::<u64>().max(1) as usize
}

/// The Q8_0 tensors of the file in directory order.
fn q8_0_tensors(gguf: &Gguf) -> Vec<TensorDesc> {
    let v: Vec<TensorDesc> = gguf
        .header
        .tensors
        .iter()
        .filter(|t| t.ggml_type == GGML_TYPE_Q8_0)
        .cloned()
        .collect();
    assert!(!v.is_empty(), "the file carries no Q8_0 tensor");
    v
}

/// The file's sha256: `$Q8_0_GGUF_SHA256` when the run verified it with `sha256sum` (a 23.6 GB
/// read once per gate rather than once per test), else computed here.
fn file_sha256(path: &str) -> String {
    std::env::var("Q8_0_GGUF_SHA256").unwrap_or_else(|_| sha256_file(path))
}

fn sha256_file(path: &str) -> String {
    let mut f = std::fs::File::open(path).expect("open");
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 24];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf).expect("read");
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The tensor class of a name: the layer index removed (`blk.7.ffn_up_shexp.weight` →
/// `ffn_up_shexp`).
fn class_of(name: &str) -> String {
    let rest = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .map(|(_, rest)| rest)
        .unwrap_or(name);
    rest.trim_end_matches(".weight").to_string()
}

// ── 1. the identity probe ────────────────────────────────────────────────────────────────────

/// Per-block counters of one file.
struct Identity {
    blocks: u64,
    identical: u64,
    d_equal: u64,
    lo_equal: u64,
    words_equal: u64,
    /// the previous chart's face error against the stored face: max abs, max rel (nonzero
    /// weights), and the Σ of squared errors of both charts
    prev_max_abs: f32,
    prev_max_rel: f64,
    prev_sse: f64,
    stored_sse: f64,
    range_hist: [u64; 256],
}

impl Default for Identity {
    fn default() -> Self {
        Self {
            blocks: 0,
            identical: 0,
            d_equal: 0,
            lo_equal: 0,
            words_equal: 0,
            prev_max_abs: 0.0,
            prev_max_rel: 0.0,
            prev_sse: 0.0,
            stored_sse: 0.0,
            range_hist: [0; 256],
        }
    }
}

#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q8_0_GGUF"]
fn the_previous_f32_chart_was_a_lossy_rechart_the_as_stored_chart_is_the_stored_face() {
    let Ok(path) = std::env::var("Q8_0_GGUF") else {
        println!("SKIP: Q8_0_GGUF not set");
        return;
    };
    let limit: usize = std::env::var("Q8_0_LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let gguf = Gguf::open(&path).expect("gguf open");
    let sha = file_sha256(&path);
    println!("file {path}: sha256 {sha}");
    let mut total = Identity::default();
    let mut by_class: BTreeMap<String, Identity> = BTreeMap::new();
    let mut stored_max_err = 0f32;
    for (n, t) in q8_0_tensors(&gguf).into_iter().enumerate() {
        if n >= limit {
            break;
        }
        let name = name_of(&t);
        let k = t.dims[0] as usize;
        let m = rows_of(&t);
        let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
        let stored = pack_q8_0_raw(&raw, m, k).expect("the as-stored pack");
        let rows = dequant_rows(&gguf, &name, 0, m).expect("the f32 dequantization");
        let prev = pack_proj_f32(Carrier::Q8, &[&rows], k, false);
        assert_eq!(stored.words.len(), prev.words.len());
        assert_eq!(stored.dm.len(), prev.dm.len());
        let blocks = k / 32;
        let row_bytes = blocks * Q8_0_BLOCK_BYTES;
        let mut ident = Identity::default();
        for r in 0..m {
            for b in 0..blocks {
                let a = stored.dm[b * m + r];
                let p = prev.dm[b * m + r];
                let (ad, al) = (a as u16, (a >> 16) as u16);
                let (pd, pl) = (p as u16, (p >> 16) as u16);
                let mut w_eq = true;
                for c in 0..8 {
                    if stored.words[(b * 8 + c) * m + r] != prev.words[(b * 8 + c) * m + r] {
                        w_eq = false;
                        break;
                    }
                }
                ident.blocks += 1;
                ident.d_equal += u64::from(ad == pd);
                ident.lo_equal += u64::from(al == pl);
                ident.words_equal += u64::from(w_eq);
                ident.identical += u64::from(ad == pd && al == pl && w_eq);
                let blk = &raw[r * row_bytes + b * Q8_0_BLOCK_BYTES
                    ..r * row_bytes + (b + 1) * Q8_0_BLOCK_BYTES];
                let ds = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let (mut qmin, mut qmax) = (127i32, -128i32);
                for j in 0..Q8_0_QK {
                    let q = i32::from(blk[2 + j] as i8);
                    qmin = qmin.min(q);
                    qmax = qmax.max(q);
                    let want = ds * q as f32;
                    let kk = b * 32 + j;
                    let su = (stored.words[(kk / 4) * m + r] >> ((kk % 4) as u32 * 8)) & 0xff;
                    let got = f16_to_f32(ad) * su as f32 + f16_to_f32(al);
                    let err = (got - want).abs();
                    stored_max_err = stored_max_err.max(err);
                    ident.stored_sse += f64::from(err) * f64::from(err);
                    let pu = (prev.words[(kk / 4) * m + r] >> ((kk % 4) as u32 * 8)) & 0xff;
                    let pgot = f16_to_f32(pd) * pu as f32 + f16_to_f32(pl);
                    let perr = (pgot - want).abs();
                    ident.prev_max_abs = ident.prev_max_abs.max(perr);
                    if want != 0.0 {
                        ident.prev_max_rel = ident.prev_max_rel.max(f64::from(perr / want.abs()));
                    }
                    ident.prev_sse += f64::from(perr) * f64::from(perr);
                }
                ident.range_hist[(qmax - qmin) as usize] += 1;
            }
        }
        let cls = class_of(&name);
        let e = by_class.entry(cls).or_default();
        merge(e, &ident);
        merge(&mut total, &ident);
        println!(
            "{name}: [{k}, {m}] blocks {}: identical {}, d equal {}, lo equal {}, words equal {}; previous chart max abs {:.3e} max rel {:.3e}",
            ident.blocks,
            ident.identical,
            ident.d_equal,
            ident.lo_equal,
            ident.words_equal,
            ident.prev_max_abs,
            ident.prev_max_rel
        );
    }
    println!(
        "TOTAL sha {sha}: blocks {}, identical {} ({:.6}%), d equal {}, lo equal {}, words equal {}; previous chart max abs {:.6e}, max rel {:.6e}, RMSE per weight {:.6e} (stored face RMSE {:.3e})",
        total.blocks,
        total.identical,
        100.0 * total.identical as f64 / total.blocks.max(1) as f64,
        total.d_equal,
        total.lo_equal,
        total.words_equal,
        total.prev_max_abs,
        total.prev_max_rel,
        (total.prev_sse / (total.blocks * 32) as f64).sqrt(),
        (total.stored_sse / (total.blocks * 32) as f64).sqrt()
    );
    for (cls, e) in &by_class {
        println!(
            "  class {cls}: blocks {}, identical {}, previous chart max abs {:.3e} max rel {:.3e}",
            e.blocks, e.identical, e.prev_max_abs, e.prev_max_rel
        );
    }
    let mut hist = String::new();
    for (rg, c) in total.range_hist.iter().enumerate() {
        if *c > 0 {
            hist.push_str(&format!("{rg}:{c} "));
        }
    }
    println!("code range (qmax - qmin) histogram: {hist}");
    println!(
        "code range 255 (the chart's assumption): {} blocks; mean range {:.3}",
        total.range_hist[255],
        total
            .range_hist
            .iter()
            .enumerate()
            .map(|(i, c)| i as f64 * *c as f64)
            .sum::<f64>()
            / total.blocks.max(1) as f64
    );
    // THE AS-STORED FACE IS THE STORED FACE, bit for bit (a zero scale's ±0 aside: the affine
    // face's zero is +0 where `q·d` carries q's sign; both are zero, and no such block is
    // counted as an error by the f32 subtraction `got - want == 0`)
    assert_eq!(
        stored_max_err, 0.0,
        "the as-stored chart reconstructs every stored f32 weight bit for bit"
    );
    if limit == usize::MAX {
        // THE PREVIOUS CHART WAS NOT: pinned per file (the two chain files)
        let (blocks, identical, d_eq, lo_eq) = match sha.as_str() {
            // Qwen4-35B-A3B-UD-Q4_K_M shard 1: 413 tensors, 70,623,232 blocks — the previous
            // chart is the stored block on not one of them
            "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433" => {
                (70_623_232, 0, 85, 0)
            }
            // Qwen4-35B-A3B-GSQ-RCO-IQ2_S shard 1: 280 tensors, 14,499,840 blocks — identical on
            // 15,944 of the 23,768 blocks whose code range is the 255 the chart assumes (the f32
            // `(hi − lo)/255` division rounds `d` off its `f16` in the rest), on no other
            "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11" => {
                (14_499_840, 15_944, 15_944, 967_373)
            }
            _ => {
                println!(
                    "no pinned row for sha {sha}: the previous-chart totals are reported, not pinned"
                );
                return;
            }
        };
        assert_eq!(total.blocks, blocks, "Q8_0 blocks of the file");
        assert_eq!(
            total.identical, identical,
            "previous chart identical blocks"
        );
        assert_eq!(total.d_equal, d_eq, "previous chart d equal");
        assert_eq!(total.lo_equal, lo_eq, "previous chart lo equal");
    }
}

fn merge(into: &mut Identity, from: &Identity) {
    into.blocks += from.blocks;
    into.identical += from.identical;
    into.d_equal += from.d_equal;
    into.lo_equal += from.lo_equal;
    into.words_equal += from.words_equal;
    into.prev_max_abs = into.prev_max_abs.max(from.prev_max_abs);
    into.prev_max_rel = into.prev_max_rel.max(from.prev_max_rel);
    into.prev_sse += from.prev_sse;
    into.stored_sse += from.stored_sse;
    for (a, b) in into.range_hist.iter_mut().zip(from.range_hist.iter()) {
        *a += b;
    }
}

// ── 2. the llama.cpp oracle ─────────────────────────────────────────────────────────────────

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Agg {
    blocks: u64,
    nan: u64,
    maxabs: u32, // f32 bits of max |w|
    sum: u64,
    xor: u64,
    mix: u64,
}

fn fold(a: &mut Agg, w: f32) {
    let bits = w.to_bits() & 0xffff_ffff;
    a.sum = a.sum.wrapping_add(u64::from(bits));
    a.xor ^= u64::from(bits);
    a.mix = a
        .mix
        .wrapping_add(u64::from(bits).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    if w.is_nan() {
        a.nan += 1;
    }
    if w.abs().to_bits() > a.maxabs {
        a.maxabs = w.abs().to_bits();
    }
}

/// The stored face of one Q8_0 block in llama.cpp's op order (`dequantize_row_q8_0`: `y = q·d`),
/// folded into `a`.
fn fold_block(a: &mut Agg, blk: &[u8]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    for j in 0..Q8_0_QK {
        fold(a, f32::from(blk[2 + j] as i8) * d);
    }
    a.blocks += 1;
}

fn aggregate_stream(raw: &[u8]) -> Agg {
    assert_eq!(raw.len() % Q8_0_BLOCK_BYTES, 0, "whole blocks");
    let mut a = Agg::default();
    for blk in raw.chunks_exact(Q8_0_BLOCK_BYTES) {
        fold_block(&mut a, blk);
    }
    a
}

fn aggregate_gguf(gguf: &Gguf) -> Agg {
    let mut a = Agg::default();
    for t in q8_0_tensors(gguf) {
        let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
        let want = rows_of(&t) * (t.dims[0] as usize / 32) * Q8_0_BLOCK_BYTES;
        assert_eq!(raw.len(), want, "{}: whole 32-weight blocks", name_of(&t));
        for blk in raw.chunks_exact(Q8_0_BLOCK_BYTES) {
            fold_block(&mut a, blk);
        }
    }
    a
}

#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q8_0_GGUF / Q8_0_RAW"]
fn q8_0_blocks_agree_with_llama_cpp() {
    if let Ok(path) = std::env::var("Q8_0_RAW") {
        let raw = std::fs::read(&path).expect("read the staged stream");
        // the stream is the one `pack::q8_0_synthetic_stream` builds, byte for byte
        let (built, _) = nous::gpu::decode::pack::q8_0_synthetic_stream();
        assert_eq!(raw, built, "the staged stream is the committed generator's");
        let got = aggregate_stream(&raw);
        println!(
            "Q8_0 synthetic: blocks {} nan {} sum {:#018x} xor {:#018x} mix {:#018x} maxabs {} ({:e})",
            got.blocks,
            got.nan,
            got.sum,
            got.xor,
            got.mix,
            got.maxabs,
            f32::from_bits(got.maxabs)
        );
        // dequantize_row_q8_0 of libggml-base.so at af6528e (evidence/item727/oracle/synth-oracle.txt)
        let want = Agg {
            blocks: 65_536,
            nan: 0,
            maxabs: 0x477f_e000, // 65504
            sum: 0x0010_30a4_0f5f_1700,
            xor: 0x0000_0000_35ba_1e00,
            mix: 0x4a86_b1cc_f7f0_e300,
        };
        assert_eq!(got.blocks, want.blocks, "synthetic blocks");
        assert_eq!(got.nan, want.nan, "synthetic NaN count");
        assert_eq!(got.sum, want.sum, "synthetic Σ bits");
        assert_eq!(got.xor, want.xor, "synthetic ⊕ bits");
        assert_eq!(got.mix, want.mix, "synthetic mixed bits");
        assert_eq!(got.maxabs, want.maxabs, "synthetic max |w|");
    }
    if let Ok(path) = std::env::var("Q8_0_GGUF") {
        let gguf = Gguf::open(&path).expect("gguf open");
        let sha = file_sha256(&path);
        let got = aggregate_gguf(&gguf);
        println!(
            "Q8_0 real {sha}: blocks {} nan {} sum {:#018x} xor {:#018x} mix {:#018x} maxabs {} ({:e})",
            got.blocks,
            got.nan,
            got.sum,
            got.xor,
            got.mix,
            got.maxabs,
            f32::from_bits(got.maxabs)
        );
        // dequantize_row_q8_0 of libggml-base.so at af6528e (evidence/item727/oracle/real-oracle.txt)
        let want = match sha.as_str() {
            // Qwen4-35B-A3B-UD-Q4_K_M, shard 1: 413 tensors, 70,623,232 blocks
            "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433" => Agg {
                blocks: 70_623_232,
                nan: 0,
                maxabs: 7.906_494_14_f32.to_bits(),
                sum: 0x40ce_2dc2_1bb2_8780,
                xor: 0x0000_0000_c733_bb00,
                mix: 0x377c_c4aa_6a47_1d80,
            },
            // Qwen4-35B-A3B-GSQ-RCO-IQ2_S, shard 1: 280 tensors, 14,499,840 blocks
            "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11" => Agg {
                blocks: 14_499_840,
                nan: 0,
                maxabs: 7.894_531_25_f32.to_bits(),
                sum: 0x0d47_b956_3eb2_9a40,
                xor: 0x0000_0000_01d3_8940,
                mix: 0x8e6a_6cd7_fddd_a740,
            },
            _ => {
                println!("no pinned row for sha {sha}: reported, not pinned");
                return;
            }
        };
        assert_eq!(got, want, "the real Q8_0 aggregates against llama.cpp");
    }
}

// ── 3. the counting pin ─────────────────────────────────────────────────────────────────────

#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q8_0_GGUF"]
fn q8_0_through_the_chain_loader_expands_nothing() {
    let Ok(path) = std::env::var("Q8_0_GGUF") else {
        println!("SKIP: Q8_0_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let cfg = layer_cfg();
    let tensors = q8_0_tensors(&gguf);

    // ── the control: the counter is live ───────────────────────────────────────────────────
    let first = name_of(&tensors[0]);
    let before = expand_count::take();
    assert_eq!(before, 0, "nothing expanded before the chain");
    let n: usize = 4;
    let v = dequant_rows(&gguf, &first, 0, n).expect("the control dequant");
    assert_eq!(v.len(), n * tensors[0].dims[0] as usize);
    assert_eq!(
        expand_count::take(),
        (n * tensors[0].dims[0] as usize) as u64,
        "the counter counts a real f32 expansion"
    );

    // ── every Q8_0 tensor as a one-tensor group, and the chain-shaped groups ──────────────
    let mut groups: Vec<(String, Vec<String>, usize)> = Vec::new();
    for t in &tensors {
        groups.push((name_of(t), vec![name_of(t)], t.dims[0] as usize));
    }
    let mut layer = 0usize;
    while gguf
        .header
        .tensor(&format!("blk.{layer}.ffn_gate_shexp.weight"))
        .is_some()
    {
        let names: Vec<String> = [
            format!("blk.{layer}.ffn_gate_shexp.weight"),
            format!("blk.{layer}.ffn_up_shexp.weight"),
        ]
        .to_vec();
        if names.iter().all(|n| {
            gguf.header
                .tensor(n)
                .is_some_and(|t| t.ggml_type == GGML_TYPE_Q8_0)
        }) {
            groups.push((format!("blk.{layer}.shexp gate/up"), names, K));
        }
        let qkv: Vec<String> = [
            format!("blk.{layer}.attn_q.weight"),
            format!("blk.{layer}.attn_k.weight"),
            format!("blk.{layer}.attn_v.weight"),
        ]
        .to_vec();
        if qkv.iter().all(|n| {
            gguf.header
                .tensor(n)
                .is_some_and(|t| t.ggml_type == GGML_TYPE_Q8_0)
        }) {
            groups.push((format!("blk.{layer}.attn q/k/v"), qkv, K));
        }
        layer += 1;
    }
    let mut stored_bytes = 0usize;
    let mut carrier_bytes = 0usize;
    let mut weights = 0u64;
    let mut by_class: BTreeMap<String, usize> = BTreeMap::new();
    for (label, names, k) in &groups {
        for n in names {
            let t = gguf.header.tensor(n).expect("group tensor");
            assert_eq!(t.ggml_type, GGML_TYPE_Q8_0, "{n} is Q8_0");
            let nb = t
                .n_bytes()
                .expect("the byte count")
                .expect("Q8_0 has a geometry");
            stored_bytes += usize::try_from(nb).expect("fits usize");
            *by_class.entry(class_of(n)).or_default() += 1;
        }
        let (p, carrier) = pack_group(&gguf, names, *k, &cfg, true, true)
            .unwrap_or_else(|e| panic!("pack_group {label}: {e}"));
        assert_eq!(
            carrier,
            Carrier::Q8,
            "{label}: the group is the stored Q8_0 block"
        );
        let m: usize = p.m;
        let blocks = k / 32;
        assert_eq!(p.words.len(), blocks * 8 * m, "{label}: four codes a word");
        assert_eq!(p.dm.len(), blocks * m, "{label}: one dm word per 32-block");
        assert!(
            p.dmf.is_empty()
                && p.cpu.is_empty()
                && p.qsub.is_empty()
                && p.qsup.is_empty()
                && p.tldm.is_empty(),
            "{label}: the stored block plus the kind, nothing else"
        );
        for n in names {
            let t = gguf.header.tensor(n).expect("group tensor");
            weights += t.n_elements().expect("elements");
        }
        carrier_bytes += p.words.len() * 4 + p.dm.len() * 4;
        assert_eq!(
            expand_count::get(),
            0,
            "{label}: pack_group expanded f32 weights"
        );
    }
    println!(
        "{} Q8_0 tensors as {} groups through pack_group (one per tensor and the chain's shexp gate/up and attn q/k/v pairs): all Carrier::Q8, stored GGUF bytes {stored_bytes} (1.0625 B/w), carrier {carrier_bytes} B (1.125 B/w: codes + dm), weights {weights}, f32 expansions {}",
        tensors.len(),
        groups.len(),
        expand_count::get()
    );
    for (c, n) in &by_class {
        println!("  class {c}: {n} tensors");
    }
    // stored: 34 B per 32 weights; carrier: 8 code words + 1 dm word per 32-block
    assert_eq!(stored_bytes, (weights / 32) as usize * Q8_0_BLOCK_BYTES);
    assert_eq!(
        carrier_bytes,
        (weights / 4) as usize * 4 + (weights / 32) as usize * 4
    );
    assert_eq!(expand_count::get(), 0);

    // ── the refusals, by name ─────────────────────────────────────────────────────────────
    // a group mixing Q8_0 with another affine type has no one stored chart
    let other = gguf
        .header
        .tensors
        .iter()
        .find(|t| {
            t.ggml_type != GGML_TYPE_Q8_0
                && nous::format::quant::block_geom(t.ggml_type).is_some()
                && Carrier::lattice_of_ggml_type(t.ggml_type).is_none()
                && t.dims[0] as usize == tensors[0].dims[0] as usize
        })
        .map(|t| name_of(&t));
    if let Some(other) = other {
        let names = vec![first.clone(), other.clone()];
        let err = pack_group(&gguf, &names, tensors[0].dims[0] as usize, &cfg, true, true)
            .expect_err("a mixed group is refused");
        println!("mixed group [{first}, {other}] -> refused: {err}");
        assert!(
            err.contains(&first) && err.contains("served only as stored"),
            "{err}"
        );
    } else {
        println!(
            "no affine tensor of another type shares the first Q8_0 tensor's k: the mixed-group refusal is not exercised on this file"
        );
    }
    // a k that is not a whole 32-weight block
    let err = pack_group(
        &gguf,
        &[first.clone()],
        tensors[0].dims[0] as usize + 16,
        &cfg,
        true,
        true,
    )
    .expect_err("a ragged k is refused");
    println!("ragged k -> refused: {err}");
    assert!(
        err.contains(&first) && err.contains("served only as stored"),
        "{err}"
    );
    assert_eq!(
        expand_count::take(),
        0,
        "THE PIN: every Q8_0 tensor of the file through the chain loader's pack_group formed no f32 weight"
    );
}

/// What `pack_group` does with every `Q5_K` tensor of `$Q8_0_GGUF` — measured, not assumed: the
/// UD-Q4_K_M shard carries 66 and the GSQ-RCO shard 24. At this head `block_geom(13)` is the
/// Q5_K super-block (256, 176) and item 728's carrier serves the group as stored: every tensor is
/// served at `Carrier::Q5K` and no `f32` weight is formed.
#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q8_0_GGUF"]
fn q5_k_through_pack_group_is_served_as_stored_not_expanded() {
    let Ok(path) = std::env::var("Q8_0_GGUF") else {
        println!("SKIP: Q8_0_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let cfg = layer_cfg();
    let q5k: Vec<TensorDesc> = gguf
        .header
        .tensors
        .iter()
        .filter(|t| t.ggml_type == GGML_TYPE_Q5_K)
        .cloned()
        .collect();
    assert!(!q5k.is_empty(), "the file carries no Q5_K tensor");
    assert!(nous::format::quant::block_geom(GGML_TYPE_Q5_K).is_some());
    assert_eq!(expand_count::take(), 0);
    let mut messages: BTreeMap<String, usize> = BTreeMap::new();
    for t in &q5k {
        let name = name_of(t);
        let k = t.dims[0] as usize;
        match pack_group(&gguf, &[name.clone()], k, &cfg, true, true) {
            Ok((_, carrier)) => {
                println!(
                    "{name}: SERVED at {carrier:?} through pack_group (f32 expansions {})",
                    expand_count::get()
                );
                *messages
                    .entry(format!("served at {carrier:?}"))
                    .or_default() += 1;
            }
            Err(e) => {
                println!("{name}: refused: {e}");
                *messages.entry(e).or_default() += 1;
            }
        }
    }
    for (m, n) in &messages {
        println!("{n} tensors: {m}");
    }
    assert!(
        messages.keys().all(|m| m.starts_with("served at")),
        "a Q5_K tensor was refused at this head: {messages:?}"
    );
    println!(
        "{} Q5_K tensors through pack_group: {} distinct outcomes, f32 expansions {}",
        q5k.len(),
        messages.len(),
        expand_count::get()
    );
    assert_eq!(
        expand_count::take(),
        0,
        "no Q5_K tensor was expanded to f32 by pack_group"
    );
}

// ── 4. the dense chain's head and embedding: upload_rows ─────────────────────────────────────

/// The face of one `Q8_0` block read from the chart (`d·u + lo`), folded into `a` and checked
/// against the stored face (`d·q`, what `dequantize_row_q8_0` forms) bit for bit. Returns the
/// number of weights whose zero differs in sign (+0 on the affine face where `d·q` is −0: `q = 0`
/// with `d < 0`), the only way the two faces differ as f32 bit patterns.
fn fold_chart_block(a: &mut Agg, p: &Proj, raw: &[u8], m: usize, r: usize, b: usize) -> u64 {
    let row_bytes = (p.k / 32) * Q8_0_BLOCK_BYTES;
    let blk =
        &raw[r * row_bytes + b * Q8_0_BLOCK_BYTES..r * row_bytes + (b + 1) * Q8_0_BLOCK_BYTES];
    let ds = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmw = p.dm[b * m + r];
    let (d, lo) = (f16_to_f32(dmw as u16), f16_to_f32((dmw >> 16) as u16));
    assert_eq!(
        d.to_bits(),
        ds.to_bits(),
        "the stored f16 scale is the chart's d"
    );
    let mut sign_zero = 0u64;
    for j in 0..Q8_0_QK {
        let q = i32::from(blk[2 + j] as i8);
        let want = ds * q as f32; // dequantize_row_q8_0: y = q·d
        let kk = b * 32 + j;
        let u = (p.words[(kk / 4) * m + r] >> ((kk % 4) as u32 * 8)) & 0xff;
        let got = d * u as f32 + lo;
        assert!(
            got == want,
            "block {b} row {r} lane {j}: chart {got:?} != stored {want:?}"
        );
        if got.to_bits() != want.to_bits() {
            assert!(got == 0.0 && want == 0.0, "only a zero's sign may differ");
            sign_zero += 1;
        }
        fold(a, want);
    }
    a.blocks += 1;
    sign_zero
}

/// `head_chart` on the two tensors the dense chain uploads as its embedding and LM head
/// (`token_embd.weight` at `head_carrier`, `output.weight` at `lm`): the STORED `Q8_0` block with
/// ZERO f32 expansions, its face the stored face on every weight, its aggregate equal to
/// `dequantize_row_q8_0` of the box's `libggml-base.so` at llama.cpp `af6528e`; a tensor that is
/// not `Q8_0` is refused by name with no expansion (the geometry named). This is the counting pin
/// of item 727 extended to the head: before item 745 both tensors took `dequant_rows` and
/// `pack_proj_f32`, a second quantization of the stored block.
#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q8_0_GGUF"]
fn the_head_and_embedding_through_upload_rows_are_as_stored_or_refused_by_name() {
    let Ok(path) = std::env::var("Q8_0_GGUF") else {
        println!("SKIP: Q8_0_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let sha = file_sha256(&path);
    let cfg = layer_cfg();
    println!(
        "file {path}: sha256 {sha}; the head carrier {:?}, the LM head carrier {:?}",
        cfg.head_carrier(),
        cfg.lm
    );
    assert_eq!(expand_count::take(), 0);
    let mut refused = 0u64;
    let mut q8_expansions = 0u64;
    let mut q8_heads = 0usize;
    for name in ["token_embd.weight", "output.weight"] {
        let t = gguf
            .header
            .tensor(name)
            .unwrap_or_else(|| panic!("{name} absent"))
            .clone();
        let k = t.dims[0] as usize;
        let m = rows_of(&t);
        assert_eq!(k, K, "{name}: the chain's hidden width");
        let carrier = if name == "token_embd.weight" {
            cfg.head_carrier()
        } else {
            cfg.lm
        };
        let before = expand_count::take();
        let chart = head_chart(&gguf, name, &cfg, m, carrier);
        let expanded = expand_count::take();
        assert_eq!(before, 0, "nothing expanded before {name}");
        println!(
            "{name}: ggml type {} dims {:?} carrier {carrier:?} -> {} (f32 expansions {expanded})",
            t.ggml_type,
            t.dims,
            match &chart {
                Ok(p) => format!("the chart, {} words + {} dm", p.words.len(), p.dm.len()),
                Err(e) => format!("REFUSED: {e}"),
            }
        );
        if t.ggml_type != GGML_TYPE_Q8_0 && chart.is_ok() {
            // A float face (F32 / F16 / BF16): the exact widening to f32 and then the Q8 chart,
            // which the chain has always served and which is not a quantized block re-charted.
            assert!(
                matches!(t.ggml_type, 0 | 1 | 30),
                "{name}: served at ggml type {} - a float face is the only non-Q8_0 head served",
                t.ggml_type
            );
            println!(
                "{name}: the float row face - the loader counted {expanded} f32 weights widened (exact, not a quantized re-chart; the row dequantizer and dequant_rows each count) and packed at {carrier:?}"
            );
            continue;
        }
        match chart {
            Ok(p) => {
                assert_eq!(
                    t.ggml_type, GGML_TYPE_Q8_0,
                    "only a Q8_0 head is served here"
                );
                assert_eq!(
                    carrier,
                    Carrier::Q8,
                    "the stored Q8_0 chart is the Q8 carrier"
                );
                assert_eq!(expanded, 0, "{name}: upload_rows expanded f32 weights");
                q8_expansions += expanded;
                q8_heads += 1;
                let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
                assert_eq!(p.m, m, "{name}: one chart row per vocabulary row");
                assert_eq!(p.k, k, "{name}: the hidden width");
                assert!(
                    p.dmf.is_empty()
                        && p.cpu.is_empty()
                        && p.qsub.is_empty()
                        && p.qsup.is_empty()
                        && p.tldm.is_empty(),
                    "{name}: the stored block plus the kind, nothing else"
                );
                let mut agg = Agg::default();
                let mut sign_zero = 0u64;
                for r in 0..m {
                    for b in 0..k / 32 {
                        sign_zero += fold_chart_block(&mut agg, &p, &raw, m, r, b);
                    }
                }
                println!(
                    "{name}: blocks {} nan {} maxabs {} ({:e}) sum {:#018x} xor {:#018x} mix {:#018x}; zero-sign differences {sign_zero}",
                    agg.blocks,
                    agg.nan,
                    agg.maxabs,
                    f32::from_bits(agg.maxabs),
                    agg.sum,
                    agg.xor,
                    agg.mix
                );
                assert_eq!(
                    sign_zero, 0,
                    "{name}: every weight's f32 bits match the stored face"
                );
                // dequantize_row_q8_0 of libggml-base.so at af6528e, `--only <name>`
                // (evidence/item745/oracle/): the same order-independent aggregates.
                let want = match (sha.as_str(), name) {
                    (
                        "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
                        "output.weight",
                    ) => Agg {
                        blocks: 15_892_480,
                        nan: 0,
                        maxabs: 0.382_728_577_f32.to_bits(),
                        sum: 0x0ea2_262f_f72e_6780,
                        xor: 0x0000_0000_3dff_ef00,
                        mix: 0x5f3e_21ec_2bf0_7d80,
                    },
                    _ => panic!(
                        "no oracle row for {name} in sha {sha}: the Q8_0 head aggregates are pinned only where the tensor is Q8_0"
                    ),
                };
                assert_eq!(agg, want, "{name}: the llama.cpp Q8_0 oracle");
                // THE CONTROL: the path this head took before item 745 is counted when run
                expand_count::take();
                let rows = dequant_rows(&gguf, name, 0, 4).expect("the control dequant");
                assert_eq!(rows.len(), 4 * k);
                assert_eq!(
                    expand_count::take(),
                    (4 * k) as u64,
                    "{name}: the old upload path's dequantization is what the counter counts"
                );
            }
            Err(e) => {
                assert_ne!(
                    t.ggml_type, GGML_TYPE_Q8_0,
                    "a Q8_0 head must never be refused at Q8"
                );
                assert_eq!(expanded, 0, "{name}: the refusal formed no f32 weight: {e}");
                assert!(
                    e.contains(name) && e.contains("served only as stored"),
                    "{name}: the refusal names the tensor and the stored-only ruling: {e}"
                );
                refused += 1;
            }
        }
    }
    if q8_heads == 0 {
        // No head tensor of this file is Q8_0, so the head's Q8_0 expansion pin has nothing to
        // assert on the real head (its types are printed above). The as-stored path is exercised
        // on this file anyway: its first Q8_0 tensor through the same `head_chart`.
        let t = q8_0_tensors(&gguf)
            .into_iter()
            .next()
            .expect("the file carries Q8_0");
        let name = name_of(&t);
        let k = t.dims[0] as usize;
        let m = rows_of(&t);
        let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
        // the tensor's own k: head_chart reads k from the layer config
        let mut c2 = layer_cfg();
        c2.hidden = k as u32;
        let p = head_chart(&gguf, &name, &c2, m, Carrier::Q8).expect("head_chart");
        assert_eq!(
            expand_count::take(),
            0,
            "{name}: head_chart expanded f32 weights"
        );
        let mut agg = Agg::default();
        let mut sign_zero = 0u64;
        for r in 0..m {
            for b in 0..k / 32 {
                sign_zero += fold_chart_block(&mut agg, &p, &raw, m, r, b);
            }
        }
        println!(
            "no Q8_0 head tensor in this file: the Q8_0 head pin is NOT APPLICABLE; the as-stored path on {name} reads 0 f32 expansions over {} blocks, every weight equal to the stored face ({sign_zero} differ only in a zero's sign: +0 on the affine face where d·q is −0)",
            agg.blocks
        );
    } else {
        assert_eq!(
            q8_expansions, 0,
            "THE PIN: a Q8_0 head formed no f32 weight"
        );
    }
    println!(
        "head: {q8_heads} Q8_0 tensor(s) served as stored ({q8_expansions} f32 expansions), {refused} refused by name; the file's other head types are the float faces above"
    );
}

// ── 5. the device leg ──────────────────────────────────────────────────────────────────────

/// A deterministic Q32.32 activation in [−8, 8): `x[j] = (splitmix(j) mod 2^16 − 2^15)·2^12`.
fn activation(k: usize) -> Vec<i64> {
    (0..k)
        .map(|j| {
            let mut z = (j as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x6764);
            z ^= z >> 31;
            let v = (z % 65_536) as i64 - 32_768;
            v << 12
        })
        .collect()
}

/// The exact fold of the STORED blocks against the activation chart, in i128, rounded once as
/// the engine's `round_shift_32` does: `out[r] = Σ_b sx_b·d_b·Σ_j q_bj·xq_j` in Q32.32.
fn exact_rows(raw: &[u8], m: usize, act: &Q8Activation) -> Vec<i64> {
    let blocks = K / 32;
    let row_bytes = blocks * Q8_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(m);
    for r in 0..m {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0i128;
        for b in 0..blocks {
            let blk = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dfixed = (f64::from(d) * 4294967296.0).round() as i64; // f16 → Q32.32 is exact
            let codes = q8_0_codes(row, b).expect("codes");
            let mut dot = 0i64;
            for (j, &q) in codes.iter().enumerate() {
                dot += i64::from(q) * i64::from(act.codes()[b * 32 + j]);
            }
            acc += i128::from(act.scales()[b]) * i128::from(dfixed) * i128::from(dot);
        }
        out.push(((acc + (1i128 << 31)) >> 32) as i64);
    }
    out
}

/// The DP4A epilogue's rounding bound for one row: every block term is `fl(fl(d·dot)·sx) +
/// fl(m·xs)` (the first product rounds once: `d` has 11 significant bits and the dot up to 21),
/// summed with one rounding per block against the running magnitude.
fn epilogue_bound(
    p: &nous::gpu::decode::pack::Proj,
    m: usize,
    act: &Q8Activation,
    r: usize,
) -> f64 {
    let eps = f64::from(f32::EPSILON);
    let mut terms = 0f64;
    for b in 0..K / 32 {
        let dmw = p.dm[b * m + r];
        let d = f64::from(f16_to_f32(dmw as u16));
        let mo = f64::from(f16_to_f32((dmw >> 16) as u16));
        let (mut dot, mut xsum) = (0i64, 0i64);
        for j in 0..32 {
            let kk = b * 32 + j;
            let u = i64::from((p.words[(kk / 4) * m + r] >> ((kk % 4) * 8)) & 0xff);
            let x = i64::from(act.codes()[kk]);
            dot += u * x;
            xsum += x;
        }
        let sx = act.scales()[b] as f64 / 4294967296.0;
        terms += (d * dot as f64).abs() * sx + (mo * xsum as f64).abs() * sx;
    }
    terms * (K / 32 + 2) as f64 * eps
}

fn output_buffer(g: &Gpu, floats: usize) -> Buffer {
    let (buffer, memory) = unsafe {
        g.vk.buffer(
            (floats * 4) as u64,
            nous::gpu::vulkan::BUFFER_USAGE_STORAGE
                | nous::gpu::vulkan::BUFFER_USAGE_TRANSFER_SRC
                | nous::gpu::vulkan::BUFFER_USAGE_TRANSFER_DST,
            nous::gpu::vulkan::MEMORY_DEVICE_LOCAL,
        )
        .expect("output buffer")
    };
    Buffer { buffer, memory }
}

unsafe fn readback(g: &Gpu, src: nous::gpu::vulkan::Handle, n: usize) -> Vec<f32> {
    let (rb, ptr) = g.host_read_buffer(n * 4);
    let cb = g.vk.command_buffer();
    g.vk.begin(cb);
    let region = nous::gpu::vulkan::BufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size: (n * 4) as u64,
    };
    (g.vk.copy_buffer)(cb, src, rb.buffer, 1, &region);
    g.vk.barrier(
        cb,
        nous::gpu::vulkan::STAGE_TRANSFER,
        nous::gpu::vulkan::STAGE_HOST,
        nous::gpu::vulkan::ACCESS_TRANSFER_WRITE,
        nous::gpu::vulkan::ACCESS_HOST_READ,
    );
    nous::gpu::vulkan::check((g.vk.end_cb)(cb), "vkEndCommandBuffer");
    g.vk.submit_wait(cb);
    std::slice::from_raw_parts(ptr.cast::<f32>(), n).to_vec()
}

#[test]
#[ignore = "reads a 35B shard and a Vulkan device: run in release with --ignored and Q8_0_GGUF"]
fn q8_0_dp4a_row_against_the_cpu_carrier() {
    let Ok(path) = std::env::var("Q8_0_GGUF") else {
        println!("SKIP: Q8_0_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let cfg = layer_cfg();
    let names: Vec<String> = [
        "blk.0.ffn_gate_shexp.weight".to_string(),
        "blk.0.ffn_up_shexp.weight".to_string(),
    ]
    .to_vec();
    for n in &names {
        let t = gguf
            .header
            .tensor(n)
            .unwrap_or_else(|| panic!("{n} absent"));
        assert_eq!(t.ggml_type, GGML_TYPE_Q8_0, "{n} is Q8_0");
        assert_eq!(t.dims, vec![K as u64, 512], "{n} is [2048, 512]");
    }
    let (p, carrier) = pack_group(&gguf, &names, K, &cfg, true, true).expect("pack_group");
    assert_eq!(carrier, Carrier::Q8);
    assert_eq!(p.m, GROUP_ROWS);
    // the stored bytes, for the exact fold: the same row concatenation pack_group read
    let mut raw = Vec::with_capacity(GROUP_ROWS * (K / 32) * Q8_0_BLOCK_BYTES);
    for n in &names {
        let t = gguf.header.tensor(n).expect("shexp tensor");
        raw.extend_from_slice(&gguf.tensor_bytes(t).expect("tensor bytes"));
    }
    let x = activation(K);
    let act = Q8Activation::quantize(&x).expect("the activation quantizes");
    assert_eq!(act.len(), K);
    assert_eq!(
        expand_count::get(),
        0,
        "the activation chart expands nothing"
    );

    // the chart IS the stored block: the exact fold read from the chart's words and dm equals
    // the exact fold of the stored bytes (the CPU carrier's arithmetic, in i128)
    let exact = exact_rows(&raw, GROUP_ROWS, &act);
    let mut chart = Vec::with_capacity(GROUP_ROWS);
    for r in 0..GROUP_ROWS {
        let mut acc = 0i128;
        for b in 0..K / 32 {
            let dmw = p.dm[b * GROUP_ROWS + r];
            let d = f16_to_f32(dmw as u16);
            let lo = f16_to_f32((dmw >> 16) as u16);
            let dfixed = (f64::from(d) * 4294967296.0).round() as i64;
            let lofixed = (f64::from(lo) * 4294967296.0).round() as i64;
            let (mut dot, mut xsum) = (0i64, 0i64);
            for j in 0..32 {
                let kk = b * 32 + j;
                let u = i64::from((p.words[(kk / 4) * GROUP_ROWS + r] >> ((kk % 4) * 8)) & 0xff);
                let xc = i64::from(act.codes()[kk]);
                dot += u * xc;
                xsum += xc;
            }
            acc += i128::from(act.scales()[b])
                * (i128::from(dfixed) * i128::from(dot) + i128::from(lofixed) * i128::from(xsum));
        }
        chart.push(((acc + (1i128 << 31)) >> 32) as i64);
    }
    assert_eq!(
        chart, exact,
        "the chart's affine fold is the stored block's fold, exactly"
    );

    // the serving CPU row beside it (chart_native's fast family: f32 block accumulation within
    // its own bound): reported, the exact fold above is the oracle
    let avx = std::env::var("Q8_0_AVX").map(|v| v == "1").unwrap_or(true);
    let blocks = K / 32;
    let row_bytes = blocks * Q8_0_BLOCK_BYTES;
    let mut fast_max = 0f64;
    for r in 0..GROUP_ROWS {
        let acc = nous::engine::chart_native::row_dot_native(
            GGML_TYPE_Q8_0,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            blocks,
            act.codes(),
            act.scales(),
            &[],
            avx,
        )
        .expect("the serving row admits the chart");
        let v = nous::engine::chart_native::native_dot_to_f32(acc);
        fast_max = fast_max.max((f64::from(v) - exact[r] as f64 / 4294967296.0).abs());
    }
    println!(
        "serving CPU row (chart_native fast family) vs the exact fold over {GROUP_ROWS} rows: max abs {fast_max:e}"
    );

    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!(
                "no Vulkan device ({e}): the CPU leg ends here; f32 expansions {}",
                expand_count::get()
            );
            assert_eq!(expand_count::take(), 0);
            return;
        }
    };
    println!("device: {}", g.device_name());

    // ── the row DP4A decode kernel: XQ = four int8 codes a word in k order; XS = sx_b·Σxq_b;
    // SX = sx_b ──────────────────────────────────────────────────────────────────────────────
    let codes = act.codes();
    let mut xq = vec![0u32; K / 4];
    for (c, chunk) in codes.as_chunks::<4>().0.iter().enumerate() {
        let b = |i: usize| u32::from(chunk[i] as u8);
        xq[c] = b(0) | (b(1) << 8) | (b(2) << 16) | (b(3) << 24);
    }
    let sx: Vec<f32> = act
        .scales()
        .iter()
        .map(|&s| (s as f64 / 4294967296.0) as f32)
        .collect();
    let xs: Vec<f32> = (0..K / 32)
        .map(|b| {
            let sum: i64 = codes[b * 32..(b + 1) * 32]
                .iter()
                .map(|&c| i64::from(c))
                .sum();
            sx[b] * sum as f32
        })
        .collect();
    let wb = g.upload(&p.words);
    let dmb = g.upload(&p.dm);
    let xqb = g.upload(&xq);
    let xsb = g.upload(&xs);
    let sxb = g.upload(&sx);
    let out = output_buffer(&g, GROUP_ROWS);
    let pipe = g.pipeline(
        &gemv_dp4a_dyn_bytes_sc(GROUP_ROWS as u32, K as u32, 256, 1, Carrier::Q8, false),
        6,
    );
    let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((GROUP_ROWS as u32).div_ceil(256), 1),
    };
    let t0 = std::time::Instant::now();
    let got = unsafe {
        g.run(&[dispatch]);
        readback(&g, out.buffer, GROUP_ROWS)
    };
    println!(
        "DP4A Q8 decode kernel: {} rows x {K} dispatched and read back in {:.2} s",
        GROUP_ROWS,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(
        expand_count::get(),
        0,
        "the DP4A kernel expanded f32 weights"
    );
    let (mut worst, mut rel, mut bound) = (0f64, 0f64, 0f64);
    let mut nonzero = 0usize;
    for r in 0..GROUP_ROWS {
        let w = exact[r] as f64 / 4294967296.0;
        let diff = (f64::from(got[r]) - w).abs();
        if diff > 0.0 {
            nonzero += 1;
        }
        worst = worst.max(diff);
        rel = rel.max(diff / w.abs().max(1e-30));
        bound = bound.max(epilogue_bound(&p, GROUP_ROWS, &act, r));
    }
    println!(
        "DP4A Q8_0 as stored vs the exact fold over {GROUP_ROWS} rows: max abs {worst:e}, max rel {rel:e}, rows off the exact value {nonzero}, worst epilogue bound {bound:e}"
    );
    assert!(
        worst <= bound,
        "max abs {worst:e} exceeds the epilogue bound {bound:e}: the integer dot is not exact"
    );

    // ── the scalar GEMV on the same chart (the f32 pair face `dmf_of` of the same dm words, the
    // column-major code words, the TRUE f32 activation) against the exact f64 fold ───────────
    let m = GROUP_ROWS;
    let groups = m / 4;
    let mut fwords = vec![0u32; K * groups];
    for kk in 0..K {
        let shift = (kk % 4) as u32 * 8;
        let src = (kk / 4) * m;
        for r0 in 0..groups {
            let mut word = 0u32;
            for l in 0..4 {
                word |= ((p.words[src + r0 * 4 + l] >> shift) & 0xff) << (l as u32 * 8);
            }
            fwords[kk * groups + r0] = word;
        }
    }
    let dmf: Vec<f32> = dmf_of(&p.dm);
    let xf: Vec<f32> = x
        .iter()
        .map(|&v| (v as f64 / 4294967296.0) as f32)
        .collect();
    let xsf: Vec<f32> = (0..K / 32)
        .map(|b| xf[b * 32..(b + 1) * 32].iter().sum())
        .collect();
    let fwb = g.upload(&fwords);
    let xfb = g.upload(&xf);
    let dmfb = g.upload(&dmf);
    let xsfb = g.upload(&xsf);
    let out2 = output_buffer(&g, m);
    let pipe2 = g.pipeline(&gemv_bytes(m as u32, K as u32, 64, 1, Carrier::Q8), 5);
    let dset2 = g.bind(&pipe2, &[&fwb, &xfb, &out2, &dmfb, &xsfb]);
    let got2 = unsafe {
        g.run(&[Dispatch {
            pipe: pipe2,
            dset: dset2,
            groups: ((m as u32).div_ceil(64), 1),
        }]);
        readback(&g, out2.buffer, m)
    };
    let mut worst2 = 0f64;
    let mut bound2 = 0f64;
    for r in 0..m {
        let mut want = 0f64;
        let mut mag = 0f64;
        for b in 0..K / 32 {
            let dmw = p.dm[b * m + r];
            let d = f64::from(f16_to_f32(dmw as u16));
            let lo = f64::from(f16_to_f32((dmw >> 16) as u16));
            for j in 0..32 {
                let kk = b * 32 + j;
                let u = ((p.words[(kk / 4) * m + r] >> ((kk % 4) as u32 * 8)) & 0xff) as f64;
                let w = d * u + lo;
                want += w * f64::from(xf[kk]);
                mag += (w * f64::from(xf[kk])).abs();
            }
        }
        worst2 = worst2.max((f64::from(got2[r]) - want).abs());
        bound2 = bound2.max(mag * K as f64 * f64::from(f32::EPSILON) * 2.0);
    }
    println!(
        "scalar GEMV Q8 (dmf pair of the same dm words) vs the exact f64 fold over {m} rows: max abs {worst2:e}, bound {bound2:e}"
    );
    assert!(
        worst2 <= bound2,
        "scalar GEMV max abs {worst2:e} exceeds {bound2:e}"
    );
    assert_eq!(
        expand_count::get(),
        0,
        "the scalar GEMV expanded f32 weights"
    );
    assert_eq!(
        expand_count::take(),
        0,
        "THE PIN: the as-stored Q8_0 group through the chain loader and both device kernels formed no f32 weight"
    );
}

/// The device leg through [`head_chart`] itself: the first 512 rows of the file's first `Q8_0`
/// head tensor, packed by the same function `upload_rows` uses, the chart's exact i128 fold equal
/// to the stored block's, then the row DP4A decode kernel against that fold within the f32
/// epilogue bound (Orca item 745).
#[test]
#[ignore = "reads a 35B shard and a Vulkan device: run in release with --ignored and Q8_0_GGUF"]
fn the_head_chart_q8_0_dp4a_row_against_the_cpu_carrier() {
    let Ok(path) = std::env::var("Q8_0_GGUF") else {
        println!("SKIP: Q8_0_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let cfg = layer_cfg();
    let Some(t) = ["token_embd.weight", "output.weight"].iter().find_map(|n| {
        let t = gguf.header.tensor(n)?;
        (t.ggml_type == GGML_TYPE_Q8_0).then(|| t.clone())
    }) else {
        println!("SKIP: this file carries no Q8_0 head tensor");
        return;
    };
    let name = name_of(&t);
    const M: usize = 512; // the head's first rows: the same k, a leg that fits a lease
    let p = head_chart(&gguf, &name, &cfg, M, Carrier::Q8).expect("head_chart");
    assert_eq!((p.m, p.k), (M, K));
    let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
    let x = activation(K);
    let act = Q8Activation::quantize(&x).expect("the activation quantizes");
    assert_eq!(act.len(), K);
    assert_eq!(expand_count::take(), 0, "head_chart expanded f32 weights");

    // the chart IS the stored block: the exact i128 fold read from both is equal
    let exact = exact_rows(&raw, M, &act);
    let mut chart = Vec::with_capacity(M);
    for r in 0..M {
        let mut acc = 0i128;
        for b in 0..K / 32 {
            let dmw = p.dm[b * M + r];
            let d = f16_to_f32(dmw as u16);
            let lo = f16_to_f32((dmw >> 16) as u16);
            let dfixed = (f64::from(d) * 4294967296.0).round() as i64;
            let lofixed = (f64::from(lo) * 4294967296.0).round() as i64;
            let (mut dot, mut xsum) = (0i64, 0i64);
            for j in 0..32 {
                let kk = b * 32 + j;
                let u = i64::from((p.words[(kk / 4) * M + r] >> ((kk % 4) as u32 * 8)) & 0xff);
                let xc = i64::from(act.codes()[kk]);
                dot += u * xc;
                xsum += xc;
            }
            acc += i128::from(act.scales()[b])
                * (i128::from(dfixed) * i128::from(dot) + i128::from(lofixed) * i128::from(xsum));
        }
        chart.push(((acc + (1i128 << 31)) >> 32) as i64);
    }
    assert_eq!(
        chart, exact,
        "the chart's affine fold is the stored block's fold, exactly"
    );

    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("no Vulkan device ({e}): the CPU leg ends here");
            assert_eq!(expand_count::take(), 0);
            return;
        }
    };
    println!("device: {} ({name}, first {M} rows)", g.device_name());
    let codes = act.codes();
    let mut xq = vec![0u32; K / 4];
    for (c, chunk) in codes.as_chunks::<4>().0.iter().enumerate() {
        let b = |i: usize| u32::from(chunk[i] as u8);
        xq[c] = b(0) | (b(1) << 8) | (b(2) << 16) | (b(3) << 24);
    }
    let sx: Vec<f32> = act
        .scales()
        .iter()
        .map(|&s| (s as f64 / 4294967296.0) as f32)
        .collect();
    let xs: Vec<f32> = (0..K / 32)
        .map(|b| {
            let sum: i64 = codes[b * 32..(b + 1) * 32]
                .iter()
                .map(|&c| i64::from(c))
                .sum();
            sx[b] * sum as f32
        })
        .collect();
    let wb = g.upload(&p.words);
    let dmb = g.upload(&p.dm);
    let xqb = g.upload(&xq);
    let xsb = g.upload(&xs);
    let sxb = g.upload(&sx);
    let out = output_buffer(&g, M);
    let pipe = g.pipeline(
        &gemv_dp4a_dyn_bytes_sc(M as u32, K as u32, 256, 1, Carrier::Q8, false),
        6,
    );
    let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((M as u32).div_ceil(256), 1),
    };
    let got = unsafe {
        g.run(&[dispatch]);
        readback(&g, out.buffer, M)
    };
    let (mut worst, mut bound) = (0f64, 0f64);
    for r in 0..M {
        let w = exact[r] as f64 / 4294967296.0;
        worst = worst.max((f64::from(got[r]) - w).abs());
        bound = bound.max(epilogue_bound(&p, M, &act, r));
    }
    println!(
        "DP4A Q8_0 head chart vs the exact fold over {M} rows: max abs {worst:e}, worst epilogue bound {bound:e}"
    );
    assert!(
        worst <= bound,
        "max abs {worst:e} exceeds the epilogue bound {bound:e}"
    );
    assert_eq!(
        expand_count::take(),
        0,
        "the head chart's kernel expanded f32 weights"
    );
}
