//! THE Q5_K as-stored carrier on the DP4A decode chain — the llama.cpp oracle, the counting pin and
//! the device leg over every `Q5_K` tensor of a chain file (Orca item 728).
//!
//! Until this item `pack_group` (the chain loader's packer, `nous::gpu::decode::state`) refused
//! every `Q5_K` tensor by name (`block_geom(13)` was `None`), so the device chain served the type
//! on the host `chart_native` face only: a third of the UD-Q4_K_M file's expert down-projections
//! and every `ssm_out` / `attn_qkv_gate` / `attn_q` / `attn_output` / `output` projection of the
//! GSQ-RCO shard were host row-dots. Now the stored block IS the chart (`pack_q5_k_raw`,
//! `Carrier::Q5K`): the four nibble words, the fifth-bit word and the six-bit `(sc, m)` pair of
//! every 32-lane block as six k-packed u32, `dm = f16(d) | f16(dmin)<<16`, nothing formed.
//!
//! Four pins, each `--ignored` (they read a 35B shard) and run in release on the box:
//!
//! 1. `q5_k_chart_face_agrees_with_llama_cpp`: the CHART's face (`(d·sc)·q − dmin·m` reconstructed
//!    from the packed words and `dm`, the quantity the kernels reconstruct) over every `Q5_K`
//!    tensor of `$Q5_K_GGUF` and over the synthetic stream `$Q5_K_RAW` (`tools/item726-q5k-synth.py`:
//!    every six-bit `(scale, min)` pair at every sub-block position, every five-bit code at every
//!    lane, nine finite `f16` `d`/`dmin` in every pairing) reproduces the order-independent
//!    aggregates of `dequantize_row_q5_K` of the box's `libggml-base.so` at llama.cpp `af6528e`
//!    through `tools/item719-llama-oracle.c` (pinned per file sha256; `evidence/item728/oracle/`).
//! 2. `q5_k_through_the_chain_loader_expands_nothing`: THE COUNTING PIN — a control first, then
//!    every `Q5_K` tensor of the file and the chain-shaped groups through `pack_group` at
//!    `Carrier::Q5K` with ZERO `f32` expansions; the mixed group and the ragged `k` refused by name.
//! 3. `q5_k_rows_serve_exactly_on_the_cpu`: every served row's exact `i128` fold of the chart's
//!    fields against the activation chart is `chart_native::row_dot_native`'s value bit for bit
//!    (the serving CPU face and the DP4A carrier read the same stored fields).
//! 4. `q5_k_dp4a_row_against_the_cpu_carrier`: per tensor class, 512 real rows through the row DP4A
//!    decode kernel and the scalar GEMV on the device (when one is present), against the exact
//!    `i128` fold of the stored block, within the f32 epilogue bounds.
//!
//! `Q5_K_GGUF=<gguf> [Q5_K_RAW=<stream>] [Q5_K_GGUF_SHA256=<sha>] [Q5_K_ROWS=<n>] cargo test
//! --release -p nous --features gpu,expand-count --test q5_k_chain_pin -- --ignored --nocapture`
//! (CPU only when no Vulkan device is present), on lavapipe
//! (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`), on the 3060 under the item lease.
#![cfg(all(feature = "gpu", feature = "expand-count"))]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "the pin: the printed rows are the artifact"
)]

use nous::engine::chart_native::{row_dot_native, GGML_TYPE_Q5_K as NATIVE_Q5_K};
use nous::engine::Q8Activation;
use nous::format::expand_count;
use nous::format::gguf::{Gguf, TensorDesc};
use nous::format::quant::{f16_to_f32, GGML_TYPE_Q5_K, Q5_K_BLOCK_BYTES, QK_K};
use nous::gpu::decode::pack::{pack_q5_k_raw, q5_k_synthetic_stream, Proj};
use nous::gpu::decode::state::{dequant_rows, pack_group, LayerCfg};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::{Buffer, Dispatch, Gpu};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// ggml's `Q5_K` id, pinned: the type the carrier reads (`ggml.h` at `af6528e`).
const T: u32 = GGML_TYPE_Q5_K;

const WPB: usize = 6; // Carrier::Q5K.words_per_block(): the chart's words per 32-lane block

fn layer_cfg() -> LayerCfg {
    LayerCfg {
        hidden: 2048,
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

/// The Q5_K tensors of the file in directory order.
fn q5_k_tensors(gguf: &Gguf) -> Vec<TensorDesc> {
    let v: Vec<TensorDesc> = gguf
        .header
        .tensors
        .iter()
        .filter(|t| t.ggml_type == T)
        .cloned()
        .collect();
    assert!(!v.is_empty(), "the file carries no Q5_K tensor");
    v
}

/// The tensor class of a name: the layer index removed (`blk.7.ffn_down_exps.weight` →
/// `ffn_down_exps`).
fn class_of(name: &str) -> String {
    let rest = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .map(|(_, rest)| rest)
        .unwrap_or(name);
    rest.trim_end_matches(".weight").to_string()
}

/// The file's sha256: `$Q5_K_GGUF_SHA256` when the run verified it with `sha256sum` (a 23.6 GB
/// read once per gate rather than once per test), else computed here.
fn file_sha256(path: &str) -> String {
    std::env::var("Q5_K_GGUF_SHA256").unwrap_or_else(|_| sha256_file(path))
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

// ── the chart's face ──────────────────────────────────────────────────────────────────────────

/// One 32-lane block's face parameters as the kernels hold them: `d`, `dmin` from the `dm` word's
/// f16 halves, `(sc, m)` from the scale word's bytes, the fifth-bit word, the four nibble words.
struct BlockFace {
    d: f32,
    dmin: f32,
    sc: u32,
    m: u32,
    hi: u32,
    nib: [u32; 4],
}

#[inline]
fn block_face(p: &Proj, b: usize, r: usize) -> BlockFace {
    let dmw = p.dm[b * p.m + r];
    let sw = p.words[(WPB * b + 5) * p.m + r];
    BlockFace {
        d: f16_to_f32(dmw as u16),
        dmin: f16_to_f32((dmw >> 16) as u16),
        sc: sw & 0x3F,
        m: (sw >> 8) & 0x3F,
        hi: p.words[(WPB * b + 4) * p.m + r],
        nib: [
            p.words[(WPB * b) * p.m + r],
            p.words[(WPB * b + 1) * p.m + r],
            p.words[(WPB * b + 2) * p.m + r],
            p.words[(WPB * b + 3) * p.m + r],
        ],
    }
}

/// The chart's five-bit code `j` of block face `f`: the low nibble from the nibble words, the fifth
/// bit from the high word.
#[inline]
fn code_of(f: &BlockFace, j: usize) -> u32 {
    let nib = (f.nib[j / 8] >> (4 * (j % 8) as u32)) & 0xF;
    nib | (((f.hi >> j) & 1) << 4)
}

/// The chart's WEIGHT `j` of a block face, as the kernels reconstruct it: `d_b·q + lo_b` with
/// `d_b = d·sc` and `lo_b = −(dmin·m)`, both products exact in f32.
#[inline]
fn weight_of(f: &BlockFace, j: usize) -> f32 {
    let d_b = f.d * f.sc as f32;
    let lo_b = -(f.dmin * f.m as f32);
    d_b * code_of(f, j) as f32 + lo_b
}

/// The order-independent aggregates of the f32 bit patterns (the oracle's five).
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
struct Agg {
    blocks: u64,
    nan: u64,
    maxabs: u32,
    sum: u64,
    xor: u64,
    mix: u64,
}

fn fold(a: &mut Agg, w: f32) {
    let bits = u64::from(w.to_bits());
    a.sum = a.sum.wrapping_add(bits);
    a.xor ^= bits;
    a.mix = a.mix.wrapping_add(bits.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    a.nan += u64::from(w.is_nan());
    if w.abs().to_bits() > a.maxabs {
        a.maxabs = w.abs().to_bits();
    }
}

impl Agg {
    fn merge(&mut self, o: &Agg) {
        self.blocks += o.blocks;
        self.nan += o.nan;
        self.maxabs = self.maxabs.max(o.maxabs);
        self.sum = self.sum.wrapping_add(o.sum);
        self.xor ^= o.xor;
        self.mix = self.mix.wrapping_add(o.mix);
    }
}

/// The chart's face over a packed projection, block by block, row by row.
fn aggregate_chart(p: &Proj) -> Agg {
    let mut a = Agg::default();
    let blocks = p.k / 32;
    for r in 0..p.m {
        for b in 0..blocks {
            let f = block_face(p, b, r);
            for j in 0..32 {
                fold(&mut a, weight_of(&f, j));
            }
        }
        // the oracle counts 256-weight super-blocks (eight 32-lane blocks a row-width)
        a.blocks += u64::try_from(p.k / 256).expect("blocks fit");
    }
    a
}

fn report(label: &str, a: &Agg) {
    println!(
        "{label}: blocks {} nan {} maxabs {} ({:e}) sum {:#018x} xor {:#018x} mix {:#018x}",
        a.blocks,
        a.nan,
        a.maxabs,
        f32::from_bits(a.maxabs),
        a.sum,
        a.xor,
        a.mix
    );
}

/// The pinned llama.cpp aggregates (`dequantize_row_q5_K` of libggml-base.so at `af6528e` through
/// `tools/item719-llama-oracle.c`, `evidence/item728/oracle/`): `(blocks, nan, max |w|, Σ, ⊕, mix)`.
fn pinned(sha: &str) -> Option<(u64, u64, f32, u64, u64, u64)> {
    match sha {
        // Qwen4-35B-A3B-GSQ-RCO-IQ2_S, shard 1: 24 tensors (the item 726 oracle run, re-read here)
        "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11" => Some((
            3_264_512,
            0,
            2.912_376_4f32,
            0x1836_69a4_0eb0_01f0,
            0x0000_0000_f1da_b758,
            0x9d03_87d9_14c0_68b0,
        )),
        // Qwen4-35B-A3B-UD-Q4_K_M, shard 1: 66 tensors (evidence/item728/oracle/real-ud.txt:
        // 55,664,896 blocks, 14,250,213,376 weights)
        "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433" => Some((
            55_664_896,
            0,
            13.489_334_1f32,
            0x9cb7_37ce_6167_0210,
            0x0000_0000_f20e_c408,
            0x82e3_da78_6b12_eb50,
        )),
        _ => None,
    }
}

/// 1. The chart's face equals llama.cpp's `dequantize_row_q5_K` on every block: the synthetic
/// stream (the staged `$Q5_K_RAW` is the committed generator's, byte for byte) and every `Q5_K`
/// tensor of `$Q5_K_GGUF`, packed through `pack_q5_k_raw` and reconstructed from the chart's words.
#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q5_K_GGUF / Q5_K_RAW"]
fn q5_k_chart_face_agrees_with_llama_cpp() {
    assert_eq!(T, 13, "ggml.h at af6528e: GGML_TYPE_Q5_K = 13");
    assert_eq!(Q5_K_BLOCK_BYTES, 176, "sizeof(block_q5_K) at af6528e");
    assert_eq!(
        nous::format::quant::block_geom(T),
        Some((QK_K, Q5_K_BLOCK_BYTES)),
        "the DP4A pack table carries the geometry"
    );
    if let Ok(path) = std::env::var("Q5_K_RAW") {
        let raw = std::fs::read(&path).expect("read the staged stream");
        // the stream is the one `pack::q5_k_synthetic_stream` builds, byte for byte
        let (built, blocks) = q5_k_synthetic_stream();
        assert_eq!(raw, built, "the staged stream is the committed generator's");
        // 8 rows of k = 2048: the chart's face over the whole stream
        let (rows, k) = (blocks / 8, 2048usize);
        let mut a = Agg::default();
        let t0 = std::time::Instant::now();
        for r0 in (0..rows).step_by(64) {
            let n = 64.min(rows - r0);
            let p = pack_q5_k_raw(
                &raw[r0 * (k / QK_K) * Q5_K_BLOCK_BYTES..(r0 + n) * (k / QK_K) * Q5_K_BLOCK_BYTES],
                n,
                k,
            )
            .expect("the raw packer");
            a.merge(&aggregate_chart(&p));
        }
        report(
            &format!(
                "Q5_K synthetic, chart face ({:.1} s)",
                t0.elapsed().as_secs_f64()
            ),
            &a,
        );
        assert_eq!(expand_count::get(), 0, "the chart formed no f32 weight");
        // dequantize_row_q5_K of libggml-base.so at af6528e (evidence/item726/oracle/synth-oracle.out,
        // re-run in evidence/item728/oracle/synth-oracle.txt)
        assert_eq!(a.blocks, 65_536, "synthetic blocks");
        assert_eq!(a.nan, 0, "synthetic NaN count");
        assert_eq!(a.maxabs, 127_930_176f32.to_bits(), "synthetic max |w|");
        assert_eq!(a.sum, 0x007f_7112_0beb_e3c7, "synthetic Σ bits");
        assert_eq!(a.xor, 0x0000_0000_4e8c_d0eb, "synthetic ⊕ bits");
        assert_eq!(a.mix, 0x463c_263f_cd34_1353, "synthetic mixed bits");
    }
    let Ok(path) = std::env::var("Q5_K_GGUF") else {
        println!("SKIP: Q5_K_GGUF not set (the real leg)");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let sha = file_sha256(&path);
    let mut total = Agg::default();
    let t0 = std::time::Instant::now();
    for t in q5_k_tensors(&gguf) {
        let k = t.dims[0] as usize;
        assert_eq!(k % QK_K, 0, "{}: whole super-blocks", name_of(&t));
        let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
        let rows = rows_of(&t);
        assert_eq!(
            raw.len(),
            rows * (k / QK_K) * Q5_K_BLOCK_BYTES,
            "{}",
            name_of(&t)
        );
        // in 128-row slabs, so the chart of a 248,320-row head never stands whole beside its bytes
        let mut a = Agg::default();
        for r0 in (0..rows).step_by(128) {
            let n = 128.min(rows - r0);
            let p = pack_q5_k_raw(
                &raw[r0 * (k / QK_K) * Q5_K_BLOCK_BYTES..(r0 + n) * (k / QK_K) * Q5_K_BLOCK_BYTES],
                n,
                k,
            )
            .expect("the raw packer");
            a.merge(&aggregate_chart(&p));
        }
        report(&format!("  {}", name_of(&t)), &a);
        total.merge(&a);
    }
    report(
        &format!(
            "Q5_K real {sha}, chart face over {} tensors ({:.1} s)",
            q5_k_tensors(&gguf).len(),
            t0.elapsed().as_secs_f64()
        ),
        &total,
    );
    assert_eq!(expand_count::take(), 0, "THE CHART FORMED NO f32 WEIGHT");
    match pinned(&sha) {
        Some((blocks, nan, maxabs, sum, xor, mix)) => {
            assert_eq!(total.blocks, blocks, "real blocks");
            assert_eq!(total.nan, nan, "real NaN count");
            assert_eq!(total.maxabs, maxabs.to_bits(), "real max |w|");
            assert_eq!(total.sum, sum, "real Σ bits against llama.cpp");
            assert_eq!(total.xor, xor, "real ⊕ bits against llama.cpp");
            assert_eq!(total.mix, mix, "real mixed bits against llama.cpp");
        }
        None => println!("no pinned row for sha {sha}: reported, not pinned"),
    }
}

// ── 2. the counting pin ───────────────────────────────────────────────────────────────────────

/// 2. Every `Q5_K` tensor of `$Q5_K_GGUF` as a one-tensor group, and the chain-shaped groups
/// (a layer's `ffn_gate_exps` + `ffn_up_exps` when both are Q5_K, its `ffn_gate_shexp` +
/// `ffn_up_shexp`, its `attn_q` + `attn_k` + `attn_v`), through `pack_group`: all `Carrier::Q5K`,
/// the stored fields plus the kind and nothing else, ZERO `f32` expansions; the mixed group and
/// the ragged `k` refused by name.
#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q5_K_GGUF"]
fn q5_k_through_the_chain_loader_expands_nothing() {
    let Ok(path) = std::env::var("Q5_K_GGUF") else {
        println!("SKIP: Q5_K_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let cfg = layer_cfg();
    let tensors = q5_k_tensors(&gguf);

    // ── the control: the counter is live ───────────────────────────────────────────────────
    let f32_tensor = &gguf
        .header
        .tensors
        .iter()
        .find(|t| {
            t.ggml_type == nous::format::quant::GGML_TYPE_F32 && t.dims.len() == 2 && t.dims[1] >= 4
        })
        .expect("a 2-D F32 tensor in the file");
    let first = name_of(&tensors[0]);
    let before = expand_count::take();
    assert_eq!(before, 0, "nothing expanded before the chain");
    let n: usize = 4;
    let f32_k = f32_tensor.dims[0] as usize;
    let f32_all = f32_tensor.n_elements().expect("elements");
    // `dequant_rows` of an F32 tensor materializes the WHOLE tensor then slices four rows
    let v = dequant_rows(&gguf, &name_of(f32_tensor), 0, n).expect("the control dequant");
    assert_eq!(v.len(), n * f32_k);
    assert_eq!(
        expand_count::take(),
        f32_all,
        "the counter counts a real f32 expansion"
    );
    // ── every Q5_K tensor as a one-tensor group, and the chain-shaped groups ──────────────
    let mut groups: Vec<(String, Vec<String>, usize)> = Vec::new();
    for t in &tensors {
        groups.push((name_of(t), vec![name_of(t)], t.dims[0] as usize));
    }
    let mut layer = 0usize;
    let is_q5k = |n: &str| gguf.header.tensor(n).is_some_and(|t| t.ggml_type == T);
    while gguf
        .header
        .tensor(&format!("blk.{layer}.attn_q.weight"))
        .is_some()
        || gguf
            .header
            .tensor(&format!("blk.{layer}.ffn_gate_exps.weight"))
            .is_some()
    {
        let pairs: [(&str, &str, usize); 3] = [
            ("ffn_gate_exps", "ffn_up_exps", 2048),
            ("ffn_gate_shexp", "ffn_up_shexp", 2048),
            ("ffn_gate", "ffn_up", 2048),
        ];
        for (g, u, k) in pairs {
            let (gn, un) = (
                format!("blk.{layer}.{g}.weight"),
                format!("blk.{layer}.{u}.weight"),
            );
            if is_q5k(&gn) && is_q5k(&un) {
                groups.push((format!("blk.{layer}.{g}+{u}"), vec![gn, un], k));
            }
        }
        let qkv: Vec<String> = [
            format!("blk.{layer}.attn_q.weight"),
            format!("blk.{layer}.attn_k.weight"),
            format!("blk.{layer}.attn_v.weight"),
        ]
        .to_vec();
        if qkv.iter().all(|nm| is_q5k(nm)) {
            groups.push((format!("blk.{layer}.attn q/k/v"), qkv, 2048));
        }
        layer += 1;
    }
    let mut stored_bytes = 0usize;
    let mut carrier_bytes = 0usize;
    let mut weights = 0u64;
    let mut by_class: BTreeMap<String, usize> = BTreeMap::new();
    let mut served = 0usize;
    for (label, names, _k) in &groups {
        let mut group_k: Option<usize> = None;
        for nm in names {
            let t = gguf.header.tensor(nm).expect("group tensor");
            assert_eq!(t.ggml_type, T, "{nm} is Q5_K");
            let nb = t
                .n_bytes()
                .expect("the byte count")
                .expect("Q5_K has a geometry");
            stored_bytes += usize::try_from(nb).expect("fits usize");
            *by_class.entry(class_of(nm)).or_default() += 1;
            group_k = Some(t.dims[0] as usize);
        }
        let k = group_k.expect("the group's k");
        let (p, carrier) = pack_group(&gguf, names, k, &cfg, true, true)
            .unwrap_or_else(|e| panic!("pack_group {label}: {e}"));
        assert_eq!(
            carrier,
            Carrier::Q5K,
            "{label}: the group is the stored Q5_K block"
        );
        served += names.len();
        let m: usize = p.m;
        let blocks = k / 32;
        assert_eq!(
            p.words.len(),
            blocks * WPB * m,
            "{label}: six words per 32-block"
        );
        assert_eq!(p.dm.len(), blocks * m, "{label}: one dm word per 32-block");
        assert!(
            p.dmf.is_empty()
                && p.cpu.is_empty()
                && p.qsub.is_empty()
                && p.qsup.is_empty()
                && p.tldm.is_empty(),
            "{label}: the stored block plus the kind, nothing else"
        );
        for nm in names {
            let t = gguf.header.tensor(nm).expect("group tensor");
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
        "{} Q5_K tensors as {} groups ({} tensor-slots) through pack_group (one per tensor and the chain's gate/up, shexp gate/up and attn q/k/v groups): all Carrier::Q5K, stored GGUF bytes {stored_bytes} (0.6875 B/w), carrier {carrier_bytes} B (0.875 B/w: 6 words + dm per 32-block), weights {weights}, f32 expansions {}",
        tensors.len(),
        groups.len(),
        served,
        expand_count::get()
    );
    for (c, n) in &by_class {
        println!("  class {c}: {n} tensors");
    }
    // stored: 176 B per 256 weights; carrier: 6 code words + 1 dm word per 32-block
    assert_eq!(
        stored_bytes as u64,
        weights / QK_K as u64 * Q5_K_BLOCK_BYTES as u64
    );
    assert_eq!(
        carrier_bytes as u64,
        weights / 32 * 7 * 4,
        "the carrier bytes the kernels read"
    );
    assert_eq!(expand_count::get(), 0);

    // ── the refusals, by name ─────────────────────────────────────────────────────────────
    // a group mixing Q5_K with another affine type has no one stored chart
    let first_t = &tensors[0];
    let k0 = first_t.dims[0] as usize;
    let other = gguf
        .header
        .tensors
        .iter()
        .find(|t| {
            t.ggml_type != T
                && nous::format::quant::block_geom(t.ggml_type).is_some()
                && Carrier::lattice_of_ggml_type(t.ggml_type).is_none()
                && t.dims[0] as usize == k0
        })
        .map(|t| name_of(&t));
    if let Some(other) = other {
        let names = vec![first.clone(), other.clone()];
        let err =
            pack_group(&gguf, &names, k0, &cfg, true, true).expect_err("a mixed group is refused");
        println!("mixed group [{first}, {other}] -> refused: {err}");
        assert!(
            err.contains(&first) && err.contains("served only as stored"),
            "{err}"
        );
    } else {
        println!(
            "no affine tensor of another type shares the first Q5_K tensor's k: the mixed-group refusal is not exercised on this file"
        );
    }
    // a k that is a whole 32-weight block but not a whole 256-weight super-block
    let err = pack_group(&gguf, &[first.clone()], k0 + 32, &cfg, true, true)
        .expect_err("a ragged k is refused");
    println!("ragged k = {k0} + 32 -> refused: {err}");
    assert!(
        err.contains(&first) && err.contains("served only as stored"),
        "{err}"
    );
    // the tables the chain reads
    assert_eq!(Carrier::lattice_of_ggml_type(T), None, "not a lattice type");
    assert_eq!(Carrier::Q5K.ggml_type(), T);
    assert_eq!(NATIVE_Q5_K, T, "chart_native's id is the format table's");
    assert_eq!(
        expand_count::take(),
        0,
        "THE PIN: every Q5_K tensor of the file through the chain loader's pack_group formed no f32 weight"
    );
}

// ── 3. the exact fold and the serving CPU face ────────────────────────────────────────────────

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

/// `f32` → Q32.32 for a value that is whole there (an `f16` times at most a six-bit integer), in
/// the i128 units the exact fold uses.
#[inline]
fn q32(v: f32) -> i128 {
    let s = f64::from(v) * 4_294_967_296.0;
    debug_assert!(s.fract() == 0.0, "{v} is whole in Q32.32");
    s as i128
}

/// The exact fold of one row of the STORED blocks against the activation chart, in i128 units of
/// 2^-64: `Σ_b sx_b·(d_b·Σ_j q_j·xq_j + lo_b·Σ_j xq_j)` with `d_b = d·sc`, `lo_b = −dmin·m`.
fn exact_row(raw: &[u8], k: usize, act: &Q8Activation) -> i128 {
    let mut acc = 0i128;
    for b in 0..k / 32 {
        let blk = &raw[b / 8 * Q5_K_BLOCK_BYTES..(b / 8 + 1) * Q5_K_BLOCK_BYTES];
        let (g, l0) = (b % 8, 32 * (b % 8));
        let d = f16_to_f32(nous::format::quant::q5_k_d(blk).expect("d"));
        let dmin = f16_to_f32(nous::format::quant::q5_k_dmin(blk).expect("dmin"));
        let (sc, m) = nous::format::quant::q5_k_scale_mins(blk).expect("pairs")[g];
        let codes = nous::format::quant::q5_k_codes(blk).expect("codes");
        let d_b = q32(d) * i128::from(sc);
        let lo_b = -(q32(dmin) * i128::from(m));
        let (mut dot, mut xsum) = (0i128, 0i128);
        for j in 0..32 {
            dot += i128::from(codes[l0 + j]) * i128::from(act.codes()[b * 32 + j]);
            xsum += i128::from(act.codes()[b * 32 + j]);
        }
        acc += i128::from(act.scales()[b]) * (d_b * dot + lo_b * xsum);
    }
    acc
}

/// The exact fold read from the CHART's words and `dm` (the CPU carrier's arithmetic, in i128).
fn exact_chart_row(p: &Proj, r: usize, act: &Q8Activation) -> i128 {
    let mut acc = 0i128;
    for b in 0..p.k / 32 {
        let f = block_face(p, b, r);
        let d_b = q32(f.d) * i128::from(f.sc);
        let lo_b = -(q32(f.dmin) * i128::from(f.m));
        let (mut dot, mut xsum) = (0i128, 0i128);
        for j in 0..32 {
            dot += i128::from(code_of(&f, j)) * i128::from(act.codes()[b * 32 + j]);
            xsum += i128::from(act.codes()[b * 32 + j]);
        }
        acc += i128::from(act.scales()[b]) * (d_b * dot + lo_b * xsum);
    }
    acc
}

/// 3. Every class of the file's Q5_K tensors, 512 rows each: the chart's exact fold IS the stored
/// block's exact fold, and `chart_native::row_dot_native` (the serving CPU face) returns it bit for
/// bit.
#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q5_K_GGUF"]
fn q5_k_rows_serve_exactly_on_the_cpu() {
    let Ok(path) = std::env::var("Q5_K_GGUF") else {
        println!("SKIP: Q5_K_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let rows_n = std::env::var("Q5_K_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512);
    let mut seen = std::collections::HashSet::new();
    let avx = std::env::var("Q5_K_AVX").map(|v| v == "1").unwrap_or(true);
    let mut total_rows = 0usize;
    let t0 = std::time::Instant::now();
    for t in q5_k_tensors(&gguf) {
        let class = class_of(&name_of(&t));
        if !seen.insert(class.clone()) {
            continue;
        }
        let k = t.dims[0] as usize;
        let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
        let m = rows_n.min(rows_of(&t));
        let p = pack_q5_k_raw(&raw[..m * (k / QK_K) * Q5_K_BLOCK_BYTES], m, k).expect("pack");
        let x = activation(k);
        let act = Q8Activation::quantize(&x).expect("the activation quantizes");
        let xsums: Vec<i32> = (0..k / 32)
            .map(|b| {
                act.codes()[b * 32..(b + 1) * 32]
                    .iter()
                    .map(|&c| i32::from(c))
                    .sum()
            })
            .collect();
        for r in 0..m {
            let row =
                &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
            let stored = exact_row(row, k, &act);
            let chart = exact_chart_row(&p, r, &act);
            assert_eq!(
                chart, stored,
                "{class} row {r}: the chart's fold is the stored block's"
            );
            let native = row_dot_native(
                NATIVE_Q5_K,
                row,
                k / 256,
                act.codes(),
                act.scales(),
                &xsums,
                avx,
            )
            .expect("the serving face admits the row");
            assert_eq!(
                native, stored,
                "{class} row {r}: chart_native's exact face is the stored block's fold"
            );
        }
        total_rows += m;
        println!(
            "{class} [{k}, {}] ({}): {m} rows, chart fold == stored fold == chart_native exact face, f32 expansions {}",
            rows_of(&t),
            name_of(&t),
            expand_count::get()
        );
    }
    println!(
        "{total_rows} rows over {} classes in {:.1} s; f32 expansions {}",
        seen.len(),
        t0.elapsed().as_secs_f64(),
        expand_count::get()
    );
    assert_eq!(expand_count::take(), 0);
}

// ── 4. the device leg ────────────────────────────────────────────────────────────────────────

/// The DP4A epilogue's rounding bound for one row: every block term is `fl(fl(d·(sc·dot))·sx) +
/// fl(−(dmin·m)·xs)` summed with one rounding per block against the running magnitude.
fn epilogue_bound(p: &Proj, r: usize, act: &Q8Activation) -> f64 {
    let eps = f64::from(f32::EPSILON);
    let blocks = p.k / 32;
    let mut terms = 0f64;
    for b in 0..blocks {
        let f = block_face(p, b, r);
        let (mut dot, mut xsum) = (0i64, 0i64);
        for j in 0..32 {
            dot += i64::from(code_of(&f, j)) * i64::from(act.codes()[b * 32 + j]);
            xsum += i64::from(act.codes()[b * 32 + j]);
        }
        let sx = act.scales()[b] as f64 / 4294967296.0;
        let xs = sx * xsum as f64;
        terms += (f64::from(f.d) * f64::from(f.sc) * dot as f64).abs() * sx
            + (f64::from(f.dmin) * f64::from(f.m)).abs() * xs.abs();
    }
    terms * (blocks + 2) as f64 * eps
}

/// The scalar GEMV's rounding bound: `Σ|w·x|·k·eps32`, the k f32 additions each against the
/// running magnitude.
fn scalar_bound(raw: &[u8], k: usize, r: usize, x: &[f32]) -> f64 {
    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
    let mut sum_abs = 0f64;
    let mut y = [0f32; QK_K];
    for b in 0..k / QK_K {
        nous::format::quant::dequant_q5_k_block(
            &row[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES],
            &mut y,
        )
        .expect("the oracle");
        for j in 0..QK_K {
            sum_abs += (f64::from(y[j]) * f64::from(x[b * QK_K + j])).abs();
        }
    }
    sum_abs * k as f64 * f64::from(f32::EPSILON)
}

/// The exact f64 fold of the oracle's weights against the true f32 activation.
fn exact_f64(raw: &[u8], k: usize, r: usize, x: &[f32]) -> f64 {
    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
    let mut acc = 0f64;
    let mut y = [0f32; QK_K];
    for b in 0..k / QK_K {
        nous::format::quant::dequant_q5_k_block(
            &row[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES],
            &mut y,
        )
        .expect("the oracle");
        for j in 0..QK_K {
            acc += f64::from(y[j]) * f64::from(x[b * QK_K + j]);
        }
    }
    acc
}

/// The int8 activation chart in the DP4A phase loop's DEINTERLEAVED word order (the Q4 family,
/// `dpw = 2`, which `Carrier::Q5K` rides): word `2c + l`, lane `i` holds code `8c + 2i + l`, so
/// phase `l` of weight word `c` dots its four nibbles against the codes the chart packed beside
/// them (`Kb::emit_quantize_from_shared`'s per-`dpw` deinterleave). The natural four-codes-a-word
/// order the Q8 and IQ arms read is NOT this one.
fn xq_deinterleaved(codes: &[i8]) -> Vec<u32> {
    let words = codes.len() / 4;
    (0..words)
        .map(|w| {
            let (c, l) = (w / 2, (w % 2) as usize);
            (0..4usize)
                .map(|i| u32::from(codes[8 * c + 2 * i + l] as u8) << (8 * i as u32))
                .sum()
        })
        .collect()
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

/// 4. Per class of the file's Q5_K tensors, 512 real rows through the row DP4A decode kernel
/// (against the exact i128 fold, within the epilogue bound) and the scalar GEMV (against the exact
/// f64 fold), on the device when one is present.
#[test]
#[ignore = "reads a 35B shard and a Vulkan device: run in release with --ignored and Q5_K_GGUF"]
fn q5_k_dp4a_row_against_the_cpu_carrier() {
    let Ok(path) = std::env::var("Q5_K_GGUF") else {
        println!("SKIP: Q5_K_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let rows_n = std::env::var("Q5_K_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512);
    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!(
                "no Vulkan device ({e}): the device leg is NOT RUN here; f32 expansions {}",
                expand_count::get()
            );
            assert_eq!(expand_count::take(), 0);
            return;
        }
    };
    println!("device: {}", g.device_name());
    if let Ok(want) = std::env::var("APEIRON_EXPECT_DEVICE") {
        assert!(
            g.device_name().contains(&want),
            "device '{}' does not match APEIRON_EXPECT_DEVICE='{want}'",
            g.device_name()
        );
    }
    let mut seen = std::collections::HashSet::new();
    let (mut worst_dp4a, mut worst_rel, mut worst_bound) = (0f64, 0f64, 0f64);
    let (mut worst_scalar, mut worst_sbound) = (0f64, 0f64);
    let mut kernel_expansions = 0u64;
    let mut classes = 0usize;
    for t in q5_k_tensors(&gguf) {
        let class = class_of(&name_of(&t));
        if !seen.insert(class.clone()) {
            continue;
        }
        classes += 1;
        let k = t.dims[0] as usize;
        let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
        let m = rows_n.min(rows_of(&t));
        let raw = &raw[..m * (k / QK_K) * Q5_K_BLOCK_BYTES];
        let p = pack_q5_k_raw(raw, m, k).expect("the raw packer pack_group calls");
        assert!(p.dmf.is_empty() && p.cpu.is_empty() && p.tldm.is_empty());
        let x = activation(k);
        let act = Q8Activation::quantize(&x).expect("the activation quantizes");
        assert_eq!(
            expand_count::get(),
            0,
            "the activation chart expands nothing"
        );
        let exact: Vec<i128> = (0..m).map(|r| exact_chart_row(&p, r, &act)).collect();

        // ── the row DP4A decode kernel: XQ = the int8 codes in the phase loop's deinterleaved
        // word order (`dpw = 2`); XS = sx_b·Σxq_b; SX = sx_b; 6 bindings ───────────────────────
        let codes = act.codes();
        let xq = xq_deinterleaved(codes);
        let sx: Vec<f32> = act
            .scales()
            .iter()
            .map(|&s| (s as f64 / 4294967296.0) as f32)
            .collect();
        let xs: Vec<f32> = (0..k / 32)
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
        let out = output_buffer(&g, m);
        let pipe = g.pipeline(
            &gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, 256, 1, Carrier::Q5K, false),
            6,
        );
        let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
        let dispatch = Dispatch {
            pipe,
            dset,
            groups: ((m as u32).div_ceil(256), 1),
        };
        let t0 = std::time::Instant::now();
        let got = unsafe {
            g.run(&[dispatch]);
            readback(&g, out.buffer, m)
        };
        assert_eq!(
            expand_count::get(),
            0,
            "the DP4A kernel expanded f32 weights"
        );
        let (mut w, mut rel, mut bound) = (0f64, 0f64, 0f64);
        let mut nonzero = 0usize;
        for r in 0..m {
            let e = exact[r] as f64 * 2f64.powi(-64);
            let diff = (f64::from(got[r]) - e).abs();
            nonzero += usize::from(diff > 0.0);
            w = w.max(diff);
            rel = rel.max(diff / e.abs().max(1e-30));
            bound = bound.max(epilogue_bound(&p, r, &act));
        }
        println!(
            "{class} [{k}, {}] ({}) DP4A vs the exact fold over {m} rows ({:.2} s): max abs {w:e}, max rel {rel:e}, rows off the exact value {nonzero}, worst epilogue bound {bound:e}",
            rows_of(&t),
            name_of(&t),
            t0.elapsed().as_secs_f64()
        );
        assert!(
            w <= bound,
            "{class}: max abs {w:e} exceeds the epilogue bound {bound:e}: the integer dot is not exact"
        );
        worst_dp4a = worst_dp4a.max(w);
        worst_rel = worst_rel.max(rel);
        worst_bound = worst_bound.max(bound);

        // ── the scalar GEMV on the same chart (the k-packed words, the stored dm) with the TRUE
        // f32 activation, against the exact f64 fold ────────────────────────────────────────
        let xf: Vec<f32> = x
            .iter()
            .map(|&v| (v as f64 / 4294967296.0) as f32)
            .collect();
        let xfb = g.upload(&xf);
        let out2 = output_buffer(&g, m);
        let pipe2 = g.pipeline(&gemv_bytes(m as u32, k as u32, 64, 1, Carrier::Q5K), 5);
        let dset2 = g.bind(&pipe2, &[&wb, &xfb, &out2, &dmb, &xsb]);
        let exp_before = expand_count::get();
        let got2 = unsafe {
            g.run(&[Dispatch {
                pipe: pipe2,
                dset: dset2,
                groups: ((m as u32).div_ceil(64), 1),
            }]);
            readback(&g, out2.buffer, m)
        };
        let exp_after = expand_count::get();
        kernel_expansions += exp_after - exp_before;
        assert_eq!(
            exp_after, exp_before,
            "the scalar GEMV expanded f32 weights"
        );
        let (mut w2, mut bound2) = (0f64, 0f64);
        for r in 0..m {
            let want = exact_f64(raw, k, r, &xf);
            let diff = (f64::from(got2[r]) - want).abs();
            w2 = w2.max(diff);
            bound2 = bound2.max(scalar_bound(raw, k, r, &xf));
        }
        println!(
            "{class} scalar GEMV vs the exact f64 fold over {m} rows: max abs {w2:e}, bound {bound2:e}"
        );
        assert!(
            w2 <= bound2,
            "{class} scalar: max abs {w2:e} exceeds the bound {bound2:e}"
        );
        worst_scalar = worst_scalar.max(w2);
        worst_sbound = worst_sbound.max(bound2);
        // the host oracle above dequantizes; clear its count so the next class starts at zero
        let _ = expand_count::take();
    }
    println!(
        "{classes} classes: DP4A worst max abs {worst_dp4a:e} (max rel {worst_rel:e}) against worst bound {worst_bound:e}; scalar worst max abs {worst_scalar:e} against worst bound {worst_sbound:e}; f32 expansions {}",
        expand_count::get()
    );
    assert_eq!(
        kernel_expansions, 0,
        "THE PIN: both kernels served the Q5_K tensors from the stored fields, no f32 weight formed"
    );
}
