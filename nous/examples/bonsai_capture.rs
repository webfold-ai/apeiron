//! The Bonsai activation capture (Orca item 720): the real rows the per-row kernels of the chain
//! (item 709) and their batch forms are checked on, recorded once from the real artifact.
//!
//! ```text
//! bonsai_capture --model <gguf> --out <file> [--tokens 8] [--ids 760,3841,...] [--layers 0,1,2,3,4]
//! ```
//!
//! A real f32 forward of the artifact's first layers through the chain's laws (omniguous PR 113
//! at `0c16b3b7`, `serve::model::bonsai`): the embedding row un-rotated as the chain un-rotates it
//! (`inverse_lookup_stored`: the PQ2_0 latent row read as the signed fold, never a weight value),
//! then per block the RMS norm, the fold (`fwht_fixed` with the contract's signs), the int8
//! activation chart, the as-stored PQ2 gemv of every projection (`d·(Σ sx·Σ q·xq − Σ xs)`), the
//! GDN tail (conv + SiLU, the L2 norms, the per-head scalars, the delta rule, the gated norm) or
//! the attention read (the QK norms and the rope in f64, `host_attention`, the gate), the residual
//! adds and the SwiGLU — every step the arithmetic of the device kernel the chain dispatches at
//! that site, on the host. The tapped rows are written as f32: the `attn_norm` output (the fold's
//! input at every projection site), the o-projection input (the second fold site), the `SwiGLU`
//! product (the third), the FFN pre-activations, and for the attention layers the post-`RoPE`
//! query, key and value rows — the attention read's inputs. The artifact's sha256 is computed over
//! the file and written into the capture; a test asserts it (and its own copy of the capture's
//! sha256) before any row is read.
//!
//! Why this and not the engine's tap: apeiron's exact engine refuses this artifact by name —
//! `UnsupportedEmbeddingQuant { ggml_type: 0 }` at the GDN blocks' F32 `ssm_beta`/`ssm_alpha`
//! projections, and the `prism.hadamard.version = 2` tied embedding is not executed — and the
//! chain has no capture route at PR 113's head (no activation dump in the diff; its working tree
//! is not reproducible from the PR). So the rows' provenance is this forward: the chain's laws
//! in f32 on the real weights, not the chain's own device run. The GDN tail's inputs are formed by
//! the test from the normed rows by the same laws (stated there).
//!
//! Format (little-endian): the magic line, a version, the 64-hex sha256, the token ids, the
//! geometry (`n_layer`, `hidden`, `dff`, `nh`, `nkv`, the attention `hd`, `n_v_heads`,
//! `n_k_heads`, the GDN head widths, `d_conv`, the fold block and sign table, the per-layer mixer
//! kind), then per recorded layer per stage `0..12`: the column count (0 = the stage is empty for
//! this layer), the width, and the rows.
//!
//! Cost: per token per layer one chart of every projection (the stored bytes read once) —
//! `O(Σ m·k)` f32 multiply-adds a token over the recorded prefix; space the recorded rows.

#![allow(
    clippy::all,
    clippy::pedantic,
    reason = "a capture tool: the forward transcribes the chain's laws (omniguous PR 113) with its \
              short names, its geometry and ids are bounded far below u32, and the elapsed seconds \
              and peak RSS are reports over counters far below 2^53"
)]

#[path = "../tests/support/bonsai_capture.rs"]
mod cap;

use std::error::Error;
use std::process::ExitCode;
use std::time::Instant;

use cap::{fold_chart, host_attention, small_projection, Pq2Tensor};
use nous::engine::loader::Engine;
use nous::format::gguf::{GVal, Gguf};
use nous::format::quant::{f16_to_f32, GGML_TYPE_PQ2_0, PQ2_0_BLOCK_BYTES, PQ2_0_QK};

/// The capture's magic line and version.
const MAGIC: &str = "APEIRON-BONSAI-CAPTURE\n";
const VERSION: u32 = 1;
/// The tap's stage count (`nous::engine::step::tap::STAGE_COUNT`, crate-internal): the rows
/// arrive as `[layer][stage][column][width]` for every one of them.
const STAGE_COUNT: usize = 12;
const STAGE_LN1_OUT: usize = 1;
const STAGE_ATTN_OUT: usize = 2;
const STAGE_LN2_OUT: usize = 3;
const STAGE_M: usize = 4;
const STAGE_Q: usize = 5;
const STAGE_K: usize = 6;
const STAGE_V: usize = 7;
const STAGE_GATE: usize = 8;
const STAGE_UP: usize = 9;
/// The default layers: the first four GDN layers and the first attention layer.
const LAYERS: [usize; 5] = [0, 1, 2, 3, 4];
/// The prompt when no ids are given: common English words, each one BPE token in the Qwen
/// vocabulary (looked up in `tokenizer.ggml.tokens`, the leading space as "Ġ").
const WORDS: [&str; 16] = [
    "The", " quick", " brown", " fox", " jumps", " over", " the", " lazy", " dog", " while",
    " the", " quiet", " river", " winds", " through", " the",
];

struct Args {
    artifact: String,
    out: String,
    tokens: usize,
    ids: Option<Vec<u32>>,
    layers: Vec<usize>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        artifact: String::new(),
        out: String::new(),
        tokens: 8,
        ids: None,
        layers: LAYERS.to_vec(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => a.artifact = val()?,
            "--out" => a.out = val()?,
            "--tokens" => a.tokens = val()?.parse().map_err(|e| format!("--tokens: {e}"))?,
            "--ids" => {
                a.ids = Some(
                    val()?
                        .split(',')
                        .map(|s| s.trim().parse().map_err(|e| format!("--ids: {e}")))
                        .collect::<Result<Vec<u32>, String>>()?,
                );
            }
            "--layers" => {
                a.layers = val()?
                    .split(',')
                    .map(|s| s.trim().parse().map_err(|e| format!("--layers: {e}")))
                    .collect::<Result<Vec<usize>, String>>()?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if a.artifact.is_empty() || a.out.is_empty() {
        return Err("--model and --out are required".into());
    }
    if !(2..=64).contains(&a.tokens) {
        return Err("--tokens is in 2..=64".into());
    }
    Ok(a)
}

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_f32(b: &mut Vec<u8>, v: f32) {
    b.extend_from_slice(&v.to_le_bytes());
}

/// A digest as lowercase hex, by `write!`.
fn hex(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    digest
        .iter()
        .fold(String::with_capacity(2 * digest.len()), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// The process's peak resident set in KiB (`VmHWM`), or `None` off Linux.
fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        line.strip_prefix("VmHWM:")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}

/// The prompt's token ids: the given ones, or the words looked up in the file's vocabulary.
fn token_ids(gguf: &Gguf, a: &Args) -> Result<Vec<u32>, Box<dyn Error>> {
    if let Some(ids) = &a.ids {
        return Ok(ids.clone());
    }
    let Some(GVal::Arr(_, toks)) = gguf.header.meta("tokenizer.ggml.tokens") else {
        return Err("the file carries no tokenizer.ggml.tokens array".into());
    };
    let mut ids = Vec::with_capacity(a.tokens);
    let mut wi = 0usize;
    while ids.len() < a.tokens {
        let word = WORDS[wi % WORDS.len()];
        wi += 1;
        // the GGUF vocabulary spells a leading space as "Ġ" (U+0120), the byte-level BPE's
        let gword = if let Some(rest) = word.strip_prefix(' ') {
            format!("\u{0120}{rest}")
        } else {
            word.to_string()
        };
        let hit = toks.iter().position(|t| match t {
            GVal::Str(s) => s == word.as_bytes() || s == gword.as_bytes(),
            _ => false,
        });
        let Some(id) = hit else {
            return Err(format!("{word:?} is not one token of this vocabulary; pass --ids").into());
        };
        ids.push(u32::try_from(id)?);
    }
    Ok(ids)
}

/// The embedding rows `ids` of width `k`, un-rotated as the chain's `inverse_lookup_stored` does
/// it: per 128-weight sub-block of a rotation block, the signed indicator `χ` of its codes in
/// Q32.32 (`−1` where `q = 0`, `+1` where `q = 2`, `+2` where `q = 3`, `0` where `q = 1`) rotated
/// by the engine's exact `fwht_fixed` (no signs), `d · χ` accumulated in f64 per rotation block,
/// then the fold's signs and one f32 rounding an element.
fn inverse_lookup_rows(
    gguf: &Gguf,
    t: &nous::format::gguf::TensorDesc,
    ids: &[u32],
    k: usize,
    block: usize,
    signs: &[i8],
) -> Vec<Vec<f32>> {
    assert!(
        block.is_multiple_of(PQ2_0_QK) && k.is_multiple_of(block),
        "the rotation block {block} tiles the {k}-wide row in {PQ2_0_QK}-weight sub-blocks"
    );
    let kb = k / PQ2_0_QK;
    let row_bytes = u64::try_from(kb * PQ2_0_BLOCK_BYTES).expect("row bytes");
    ids.iter()
        .map(|&id| {
            let at = gguf.header.data0 + t.offset + u64::from(id) * row_bytes;
            let raw = nous::format::gguf::host_read_at(&gguf.path, at, kb * PQ2_0_BLOCK_BYTES)
                .unwrap_or_else(|e| panic!("token_embd row {id}: {e}"));
            let mut acc = vec![0f64; k];
            let mut chi = vec![0i64; block];
            for b in 0..kb {
                let blk = &raw[b * PQ2_0_BLOCK_BYTES..(b + 1) * PQ2_0_BLOCK_BYTES];
                let d = f64::from(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let (bo, sub) = ((b * PQ2_0_QK) / block, (b * PQ2_0_QK) % block);
                chi.fill(0);
                for m in 0..32 {
                    let byte = blk[2 + m];
                    for l in 0..4 {
                        let q = (byte >> (2 * l)) & 3;
                        chi[sub + 4 * m + l] = match q {
                            0 => -4_294_967_296,
                            2 => 4_294_967_296,
                            3 => 2 * 4_294_967_296,
                            _ => 0,
                        };
                    }
                }
                nous::engine::fwht_fixed(&mut chi, None, block).expect("the indicator rotates");
                let o = bo * block;
                for j in 0..block {
                    acc[o + j] += d * (chi[j] as f64 / 4_294_967_296.0);
                }
            }
            (0..k)
                .map(|j| (acc[j] * f64::from(signs[j])) as f32)
                .collect()
        })
        .collect()
}

/// The metadata the forward reads off the file.
struct Meta {
    hidden: usize,
    dff: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    n_v_heads: usize,
    n_k_heads: usize,
    gdn_hd: usize,
    d_conv: usize,
    block: usize,
    rot_dims: usize,
    theta: f32,
    eps: f32,
    attn_gate: bool,
    gdn_v_grouped: bool,
    n_layer: usize,
    signs: Vec<(usize, Vec<i8>)>,
    mixers: Vec<nous::engine::MixerKind>,
}

impl Meta {
    fn key_dim(&self) -> usize {
        self.gdn_hd * self.n_k_heads
    }
    fn value_dim(&self) -> usize {
        self.gdn_hd * self.n_v_heads
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    fn signs_for(&self, k: usize) -> Vec<i8> {
        self.signs
            .iter()
            .find(|(w, _)| *w == k)
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| vec![1; k])
    }
    fn gdn(&self, l: usize) -> bool {
        self.mixers[l] == nous::engine::MixerKind::Affine
    }
}

fn meta(gguf: &Gguf, artifact: &str) -> Result<Meta, Box<dyn Error>> {
    // the engine's loader resolves and validates the geometry, the mixer schedule and the fold
    // contract; the forward itself is the chain's laws below
    let engine = Engine::open(artifact)?;
    let cfg = &engine.config;
    let aff = cfg
        .affine
        .as_ref()
        .ok_or("the checkpoint has no affine (GDN) mixer")?;
    let fold = engine
        .hadamard()
        .ok_or("the checkpoint carries no prism.hadamard fold contract")?;
    let grouped = gguf
        .header
        .meta_i64("prism.hadamard.gdn_v_grouped")
        .ok_or("prism.hadamard.gdn_v_grouped")?;
    Ok(Meta {
        hidden: cfg.n_embd,
        dff: cfg.n_ff,
        nh: cfg.n_head,
        nkv: cfg.n_head_kv,
        hd: cfg.head_dim,
        n_v_heads: aff.n_v_heads,
        n_k_heads: aff.n_k_heads,
        gdn_hd: aff.head_v,
        d_conv: aff.conv_kernel,
        block: fold.block_size as usize,
        rot_dims: cfg.rot_dims,
        theta: cfg.rope_theta.to_f64() as f32,
        eps: cfg.rms_eps.to_f64() as f32,
        attn_gate: cfg.attn_gate,
        gdn_v_grouped: grouped != 0,
        n_layer: cfg.n_layer,
        signs: fold
            .signs
            .clone()
            .unwrap_or_default()
            .into_iter()
            .map(|(w, v)| (w as usize, v))
            .collect(),
        mixers: cfg.mixers.clone(),
    })
}

// ── the chain's laws on the host, in f32: the device kernels' arithmetic ───────────────────────

/// `rmsnorm_module`: `x·rsqrt(Σx²/n + eps)·g`.
fn rmsnorm(x: &[f32], g: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss * (1.0 / n as f32) + eps).sqrt();
    x.iter().zip(g).map(|(&v, &w)| v * inv * w).collect()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn softplus(t: f32) -> f32 {
    t.max(0.0) + (1.0 + (-t.abs()).exp()).ln()
}

/// `deltanet_conv_silu_module` over one row of `conv_dim` channels, the history `st` carried.
fn conv_silu(x: &[f32], w: &[f32], st: &mut [f32], d_conv: usize, conv_dim: usize) -> Vec<f32> {
    let taps = d_conv - 1;
    let mut y = vec![0f32; conv_dim];
    for ch in 0..conv_dim {
        let mut acc = 0f32;
        for r in 0..taps {
            acc += w[ch * d_conv + r] * st[ch * taps + r];
        }
        acc += w[ch * d_conv + taps] * x[ch];
        y[ch] = silu(acc);
        for r in 0..taps - 1 {
            st[ch * taps + r] = st[ch * taps + r + 1];
        }
        st[ch * taps + taps - 1] = x[ch];
    }
    y
}

/// `deltanet_l2_heads_module` in place over `heads` heads of `hd` at `off`.
fn l2_heads(y: &mut [f32], heads: usize, ghd: usize, off: usize, eps: f32) {
    for h in 0..heads {
        let b = off + h * ghd;
        let mut ss = 0f32;
        for v in &y[b..b + ghd] {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss + eps).sqrt();
        for v in &mut y[b..b + ghd] {
            *v *= inv;
        }
    }
}

/// The chain's QK norm (`rms_heads`) and partial NeoX rope (`rope`) on one head row, in f64.
fn qk_norm_rope(
    x: &mut [f32],
    heads: usize,
    ghd: usize,
    g: &[f32],
    dims: usize,
    pos: usize,
    theta: f32,
    eps: f32,
) {
    let norm = |v: &mut [f32], n: usize, gain: &[f32]| {
        let ms: f64 = v[..n]
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            / n as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        for i in 0..n {
            v[i] = (f64::from(v[i]) * inv * f64::from(gain[i])) as f32;
        }
    };
    for h in 0..heads {
        let b = h * ghd;
        if g.len() == ghd {
            norm(&mut x[b..b + ghd], ghd, g);
        } else {
            norm(&mut x[b..b + ghd], ghd, &g[b..b + ghd]);
        }
    }
    let d2 = dims / 2;
    for h in 0..heads {
        let b = h * ghd;
        for j in 0..d2 {
            let invf = ((-2.0 * j as f32 / dims as f32) * theta.ln()).exp() as f64;
            let ang = pos as f64 * invf;
            let (c, s) = (ang.cos(), ang.sin());
            let (x0, x1) = (f64::from(x[b + j]), f64::from(x[b + j + d2]));
            x[b + j] = (x0 * c - x1 * s) as f32;
            x[b + j + d2] = (x1 * c + x0 * s) as f32;
        }
    }
}

/// The forward's carried state.
struct Carry {
    conv: Vec<Vec<f32>>,
    recur: Vec<Vec<f32>>,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
}

#[allow(clippy::too_many_lines)]
fn run(a: &Args) -> Result<(), Box<dyn Error>> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(&a.artifact)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    let mut len = 0u64;
    loop {
        let n = std::io::Read::read(&mut f, &mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        len += n as u64;
    }
    let sha = hex(&h.finalize());
    let gguf = Gguf::open(&a.artifact)?;
    assert_eq!(
        gguf.file_len, len,
        "the header's file length is the hashed length"
    );
    let ids = token_ids(&gguf, a)?;
    println!(
        "artifact {} ({len} B): sha256 {sha}; prompt {} tokens: {:?}",
        a.artifact,
        ids.len(),
        ids
    );
    let m = meta(&gguf, &a.artifact)?;
    for &l in &a.layers {
        if l >= m.n_layer {
            return Err(format!("layer {l} past the checkpoint's {}", m.n_layer).into());
        }
    }
    let (hidden, dff, vd, cd, kd, ghd, nv) = (
        m.hidden,
        m.dff,
        m.value_dim(),
        m.conv_dim(),
        m.key_dim(),
        m.gdn_hd,
        m.n_v_heads,
    );
    println!(
        "checkpoint: {} layers ({} attention), hidden {hidden}, dff {dff}, {}/{} attention heads of {}, GDN {}/{} heads of {ghd}, d_conv {}; fold block {} with {} sign widths, gdn_v_grouped {}",
        m.n_layer,
        m.mixers.iter().filter(|x| **x == nous::engine::MixerKind::Softmax).count(),
        m.nh,
        m.nkv,
        m.hd,
        nv,
        m.n_k_heads,
        m.d_conv,
        m.block,
        m.signs.len(),
        m.gdn_v_grouped
    );
    let signs_h = m.signs_for(hidden);
    let signs_v = m.signs_for(vd);
    let signs_f = m.signs_for(dff);
    let emb_t = gguf
        .header
        .tensor("token_embd.weight")
        .ok_or("token_embd.weight is in the artifact")?;
    assert_eq!(
        emb_t.ggml_type, GGML_TYPE_PQ2_0,
        "token_embd.weight is PQ2_0 in the rotated basis"
    );
    let emb = inverse_lookup_rows(&gguf, emb_t, &ids, hidden, m.block, &signs_h);
    let f32t = |name: &str| -> Result<Vec<f32>, Box<dyn Error>> {
        let t = gguf
            .header
            .tensor(name)
            .ok_or_else(|| format!("{name} is in the artifact"))?;
        if t.ggml_type == 0 {
            let n: usize = t.dims.iter().product::<u64>() as usize;
            return Ok(gguf.dequant_prefix(name, n)?);
        }
        let n: usize = t.dims.iter().product::<u64>() as usize;
        let raw = gguf.tensor_bytes(t)?;
        Ok((0..n)
            .map(|i| f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])))
            .collect())
    };
    // the recorded rows: `[layer][stage][column][width]`
    let nrec = a.layers.len();
    let mut rows: Vec<Vec<Vec<Vec<f32>>>> = vec![vec![Vec::new(); STAGE_COUNT]; nrec];
    let mut carry = Carry {
        conv: vec![vec![0f32; cd * (m.d_conv - 1)]; m.n_layer],
        recur: vec![vec![0f32; vd * ghd]; m.n_layer],
        kv_k: vec![Vec::new(); m.n_layer],
        kv_v: vec![Vec::new(); m.n_layer],
    };
    let t0 = Instant::now();
    let max_layer = a.layers.iter().copied().max().unwrap_or(0);
    for (pos, &id) in ids.iter().enumerate() {
        let mut res = emb[pos].clone();
        let _ = id;
        for l in 0..=max_layer {
            let rec = a.layers.iter().position(|&x| x == l);
            let mut push = |stage: usize, row: Vec<f32>| {
                if let Some(r) = rec {
                    rows[r][stage].push(row);
                }
            };
            let p = format!("blk.{l}.");
            let ln1 = f32t(&format!("{p}attn_norm.weight"))?;
            let ln2 = f32t(&format!("{p}post_attention_norm.weight"))?;
            let x = rmsnorm(&res, &ln1, m.eps);
            push(STAGE_LN1_OUT, x.clone());
            let (_, chart) = fold_chart(&x, &signs_h, m.block);
            let gdn = m.gdn(l);
            let readout: Vec<f32> = if gdn {
                let qkv_t = Pq2Tensor::open(&gguf, &format!("{p}attn_qkv.weight"));
                let z_t = Pq2Tensor::open(&gguf, &format!("{p}attn_gate.weight"));
                let qkv = qkv_t.gemv_f32(&chart);
                let z = z_t.gemv_f32(&chart);
                let beta_w = f32t(&format!("{p}ssm_beta.weight"))?;
                let alpha_w = f32t(&format!("{p}ssm_alpha.weight"))?;
                let convw = f32t(&format!("{p}ssm_conv1d.weight"))?;
                let dtb = f32t(&format!("{p}ssm_dt.bias"))?;
                let av = f32t(&format!("{p}ssm_a"))?;
                let ng = f32t(&format!("{p}ssm_norm.weight"))?;
                let beta_raw = small_projection(&beta_w, &x, nv);
                let alpha_raw = small_projection(&alpha_w, &x, nv);
                let beta: Vec<f32> = beta_raw.iter().map(|&v| sigmoid(v)).collect();
                let g: Vec<f32> = alpha_raw
                    .iter()
                    .zip(&dtb)
                    .zip(&av)
                    .map(|((&al, &b), &a)| softplus(al + b) * a)
                    .collect();
                let mut y = conv_silu(&qkv, &convw, &mut carry.conv[l], m.d_conv, cd);
                l2_heads(&mut y, m.n_k_heads, ghd, 0, m.eps);
                l2_heads(&mut y, m.n_k_heads, ghd, kd, m.eps);
                // the delta rule, per v-head, the state carried
                let mut o = vec![0f32; vd];
                let st = &mut carry.recur[l];
                let scale = 1.0f32 / (ghd as f32).sqrt();
                for h in 0..nv {
                    let kh = h % m.n_k_heads;
                    let k = &y[kd + kh * ghd..kd + (kh + 1) * ghd];
                    let q = &y[kh * ghd..(kh + 1) * ghd];
                    let v = &y[2 * kd + h * ghd..2 * kd + (h + 1) * ghd];
                    let decay = g[h].exp();
                    for j in 0..ghd {
                        let row = &mut st[h * ghd * ghd + j * ghd..h * ghd * ghd + (j + 1) * ghd];
                        let mut dot_k = 0f32;
                        for i in 0..ghd {
                            row[i] *= decay;
                            dot_k += row[i] * k[i];
                        }
                        let delta = (v[j] - dot_k) * beta[h];
                        let mut dot_q = 0f32;
                        for i in 0..ghd {
                            row[i] += delta * k[i];
                            dot_q += row[i] * q[i];
                        }
                        o[h * ghd + j] = dot_q * scale;
                    }
                }
                // the gated norm
                for h in 0..nv {
                    let b = h * ghd;
                    let mut ss = 0f32;
                    for j in 0..ghd {
                        ss += o[b + j] * o[b + j];
                    }
                    let inv = 1.0f32 / (ss * (1.0 / ghd as f32) + m.eps).sqrt();
                    for j in 0..ghd {
                        o[b + j] = (o[b + j] * inv * ng[j]) * silu(z[b + j]);
                    }
                }
                o
            } else {
                let q_t = Pq2Tensor::open(&gguf, &format!("{p}attn_q.weight"));
                let k_t = Pq2Tensor::open(&gguf, &format!("{p}attn_k.weight"));
                let v_t = Pq2Tensor::open(&gguf, &format!("{p}attn_v.weight"));
                let qg = q_t.gemv_f32(&chart);
                let k = k_t.gemv_f32(&chart);
                let v = v_t.gemv_f32(&chart);
                let qnn = m.nh * m.hd;
                let mut q = vec![0f32; qnn];
                let mut gate = vec![0f32; qnn];
                for hh in 0..m.nh {
                    q[hh * m.hd..(hh + 1) * m.hd]
                        .copy_from_slice(&qg[hh * 2 * m.hd..hh * 2 * m.hd + m.hd]);
                    gate[hh * m.hd..(hh + 1) * m.hd]
                        .copy_from_slice(&qg[hh * 2 * m.hd + m.hd..(hh + 1) * 2 * m.hd]);
                }
                let mut k = k;
                let q_norm = f32t(&format!("{p}attn_q_norm.weight"))?;
                let k_norm = f32t(&format!("{p}attn_k_norm.weight"))?;
                qk_norm_rope(&mut q, m.nh, m.hd, &q_norm, m.rot_dims, pos, m.theta, m.eps);
                qk_norm_rope(
                    &mut k, m.nkv, m.hd, &k_norm, m.rot_dims, pos, m.theta, m.eps,
                );
                push(STAGE_Q, q.clone());
                push(STAGE_K, k.clone());
                push(STAGE_V, v.clone());
                carry.kv_k[l].extend_from_slice(&k);
                carry.kv_v[l].extend_from_slice(&v);
                let mut o =
                    host_attention(&carry.kv_k[l], &carry.kv_v[l], &q, m.nh, m.nkv, m.hd, pos);
                if m.attn_gate {
                    for (oc, gt) in o.chunks_exact_mut(m.hd).zip(gate.chunks_exact(m.hd)) {
                        for (vv, gt) in oc.iter_mut().zip(gt) {
                            *vv *= sigmoid(*gt);
                        }
                    }
                }
                o
            };
            push(STAGE_ATTN_OUT, readout.clone());
            let out_t = Pq2Tensor::open(
                &gguf,
                &format!("{p}{}.weight", if gdn { "ssm_out" } else { "attn_output" }),
            );
            let (_, chart_v) = fold_chart(&readout, &signs_v, m.block);
            let o = out_t.gemv_f32(&chart_v);
            for (r, oo) in res.iter_mut().zip(&o) {
                *r += oo;
            }
            let x2 = rmsnorm(&res, &ln2, m.eps);
            push(STAGE_LN2_OUT, x2.clone());
            let gate_t = Pq2Tensor::open(&gguf, &format!("{p}ffn_gate.weight"));
            let up_t = Pq2Tensor::open(&gguf, &format!("{p}ffn_up.weight"));
            let down_t = Pq2Tensor::open(&gguf, &format!("{p}ffn_down.weight"));
            let (_, chart2) = fold_chart(&x2, &signs_h, m.block);
            let gate = gate_t.gemv_f32(&chart2);
            let up = up_t.gemv_f32(&chart2);
            push(STAGE_GATE, gate.clone());
            push(STAGE_UP, up.clone());
            let gu: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
            push(STAGE_M, gu.clone());
            let (_, chart3) = fold_chart(&gu, &signs_f, m.block);
            let d = down_t.gemv_f32(&chart3);
            for (r, dd) in res.iter_mut().zip(&d) {
                *r += dd;
            }
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    println!(
        "forward: {} layers over {} tokens in {secs:.1} s",
        max_layer + 1,
        ids.len()
    );

    let mut b: Vec<u8> = Vec::new();
    b.extend_from_slice(MAGIC.as_bytes());
    put_u32(&mut b, VERSION);
    b.extend_from_slice(sha.as_bytes());
    put_u32(&mut b, ids.len() as u32);
    for &id in &ids {
        put_u32(&mut b, id);
    }
    put_u32(&mut b, m.n_layer as u32);
    put_u32(&mut b, hidden as u32);
    put_u32(&mut b, dff as u32);
    put_u32(&mut b, m.nh as u32);
    put_u32(&mut b, m.nkv as u32);
    put_u32(&mut b, m.hd as u32);
    put_u32(&mut b, nv as u32);
    put_u32(&mut b, m.n_k_heads as u32);
    put_u32(&mut b, m.gdn_hd as u32);
    put_u32(&mut b, m.gdn_hd as u32);
    put_u32(&mut b, m.d_conv as u32);
    put_u32(&mut b, m.block as u32);
    put_u32(&mut b, m.rot_dims as u32);
    put_f32(&mut b, m.eps);
    put_f32(&mut b, m.theta);
    put_u32(&mut b, u32::from(m.attn_gate));
    put_u32(&mut b, m.signs.len() as u32);
    for (w, v) in &m.signs {
        put_u32(&mut b, *w as u32);
        put_u32(&mut b, v.len() as u32);
        for &s in v {
            b.push(s.cast_unsigned());
        }
    }
    for l in 0..m.n_layer {
        b.push(u8::from(m.gdn(l)));
    }
    put_u32(&mut b, nrec as u32);
    for (r, &l) in a.layers.iter().enumerate() {
        assert_eq!(rows[r].len(), STAGE_COUNT, "the stage count");
        put_u32(&mut b, l as u32);
        for (stage, cols) in rows[r].iter().enumerate() {
            put_u32(&mut b, cols.len() as u32);
            if cols.is_empty() {
                continue;
            }
            let width = cols[0].len();
            assert!(
                cols.iter().all(|c| c.len() == width),
                "layer {l} stage {stage}: ragged rows"
            );
            put_u32(&mut b, width as u32);
            for row in cols {
                for &q in row {
                    put_f32(&mut b, q);
                }
            }
        }
    }
    let mut h = Sha256::new();
    h.update(&b);
    let file_sha = hex(&h.finalize());
    std::fs::write(&a.out, &b)?;
    std::fs::write(
        format!("{}.sha256", a.out),
        format!("{file_sha}  {}\n", a.out),
    )?;
    println!(
        "wrote {} ({} B): sha256 {file_sha}; layers {:?}",
        a.out,
        b.len(),
        a.layers
    );
    if let Some(kib) = peak_rss_kib() {
        println!("peak rss {:.1} MiB", kib as f64 / 1024.0);
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse_args() {
        Ok(args) => match run(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("bonsai_capture: {e}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("bonsai_capture: {e}");
            ExitCode::FAILURE
        }
    }
}
