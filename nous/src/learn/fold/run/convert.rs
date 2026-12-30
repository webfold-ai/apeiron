//! The encoding boundary between the engine's `Q32.32` carrier
//! ([`crate::learn::grad::model::Weights`]) and the fold driver's word weights
//! ([`crate::learn::fold::layer::driver::LayerWeights`]), plus the `GGUF` scalar payloads the
//! transfer run writes: a weight is an `i64` scaled by `2^-32`. [`teacher_from_grad`] lifts a loaded
//! [`Weights`] into a [`Teacher`] the driver consumes with no numeric conversion, [`student_to_grad`]
//! lowers the fitted word layers back, and every elementwise pass over a whole tensor is the one
//! [`Pass`] map split across the engine pool — one contiguous chunk per participant, bit-identical
//! to the serial map.
//!
//! The loader decodes an `f16`/`bf16`/`f32` payload to the same words once, round half-even
//! ([`decode_f16`], [`decode_bf16`], [`decode_f32`]); the writer re-encodes words
//! ([`encode_f16`], [`encode_f32`]), and [`student_gguf_bytes`] writes a whole student image under
//! the teacher's `GGUF` directory with them. Those five functions are the one named decode/encode edge for
//! each payload type; no other body here reads or writes a binary16, binary32 or binary64 field.
//!
//! A binary32 payload is a sign, a biased exponent and a 23-bit significand, and its word is
//! `RNE(±(2^23 + m)·2^(e−118))`: an integer shift of the 24-bit significand, tie to the even word.
//! A binary16 payload is an exact multiple of `2^-24`, so its decode is exact.
//!
//! The floating-point values this file still hands out are the `LayerCfg::eps` and `LayerCfg::theta`
//! fields in [`teacher_from_grad`], a boundary into `stats/parts.rs` whose fields are not this lane's
//! to flip.
//!
//! # Evidence grade
//!
//! `tested`: the gate's `cargo test` on the build path (`nous/tests/learn_fold_run_convert.rs`,
//! `nous/tests/learn_fold_heldout.rs`). The file is translated by the extraction unit
//! (`proof/extract/ports/fold_finish_port.rs`), but no Lean refinement links it, so nothing here is
//! `proved`.
//!
//! # Trust boundary
//!
//! Not covered: the `GGUF` load ([`Weights::from_engine`], the engine's contract), the `GGUF` header
//! write, the driver's fit arithmetic, and rustc/LLVM codegen. No `unsafe`; every weight value on
//! this path is a `Q32.32` word.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    reason = "the bit decode's `m`/`e`/`k` significand-exponent-shift symbols, and narrowing casts \
              bound-checked at the site (`e < 2^11`, a biased exponent in `1..=30`, a rounded \
              significand below `2048`)"
)]
#![allow(
    clippy::cast_possible_wrap,
    clippy::manual_let_else,
    clippy::manual_range_contains,
    reason = "the extraction fragment takes the single-exit match form and the site-guarded \
              `u32` exponent cast; let-else and `Range::contains` rewrites change the MIR the \
              pinned translator accepts"
)]

use crate::engine::chart::pool::{chunks_mut_global, width_global, FirstErr};
use crate::engine::chart::task::ChunkTask;
use crate::engine::f16_to_fixed;
use crate::engine::num::fp::F32;
use crate::format::gguf::{Gguf, GgufError};
use crate::format::quant;
use crate::learn::fold::stats::parts::LayerCfg;
use crate::learn::gguf::write_file;
use crate::learn::grad::model::{Config, LayerWeights, Weights};
use crate::learn::solve::q32::{from_grid, round_f16, rshift_rne, Fx};

/// The biased binary32 exponent of `2^31` (`127 + 31`); `0xff` (`NaN`/infinity) is checked first,
/// so `e >= EXP_2_31` is the `Q32.32` range refusal.
const EXP_2_31: u32 = 158;

/// A refusal from the engine-weights/fold-driver conversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertError {
    /// A tensor length disagrees with the geometry the other side declares.
    Shape(String),
    /// A conversion needs a `Qwen2` attention bias the loaded model does not carry.
    MissingBias(String),
    /// A payload element is at or past `2^31` in magnitude, or a `Q32.32` word has no finite
    /// binary16 encoding.
    Range(String),
    /// A payload element is `NaN` or infinite and cannot be quantized.
    NonFinite(String),
    /// The teacher `GGUF` was refused.
    Gguf(GgufError),
    /// The teacher stores a tensor in a `ggml` type this writer does not re-encode.
    Type(u32),
}

impl core::fmt::Display for ConvertError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape(m) => write!(f, "shape: {m}"),
            Self::MissingBias(m) => write!(f, "missing bias: {m}"),
            Self::Range(m) => write!(f, "range: {m}"),
            Self::NonFinite(m) => write!(f, "non-finite: {m}"),
            Self::Gguf(e) => write!(f, "teacher GGUF: {e}"),
            Self::Type(t) => write!(f, "ggml type {t} has no re-encoder here"),
        }
    }
}

impl std::error::Error for ConvertError {}

impl From<GgufError> for ConvertError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

/// The teacher the fold driver consumes: the per-layer weights in the driver's layout, the final
/// `RMSNorm` gain and the token embedding — all `Q32.32` words — plus the geometry.
#[derive(Clone, Debug)]
pub struct Teacher {
    /// The shared per-layer geometry (all layers have the same shape in `Qwen2`).
    pub layer_cfg: LayerCfg,
    /// One entry per trunk layer, in the driver's [`LayerWeights`] layout.
    pub layers: Vec<LayerWeights>,
    /// The final `RMSNorm` gain `output_norm.weight`, length `hidden`.
    pub fnorm: Vec<i64>,
    /// The token embedding `token_embd.weight`, row-major `[vocab, hidden]`.
    pub embed: Vec<i64>,
    /// Vocabulary size.
    pub vocab: usize,
    /// Trunk layer count.
    pub n_layer: usize,
}

/// The scalar encoding one pooled pass applies: `F16`/`F32` = `Q32.32`→2/4-byte little-endian
/// payload.
#[derive(Clone, Copy)]
enum Map {
    F16,
    F32,
}

/// One elementwise whole-tensor pass, split across the engine pool: `q` the `Q32.32` source, `first`
/// the lowest refused element's offset.
///
/// # Complexity
/// Time `O(n)` per call: one decode and one store per output element, ≈1–3 ns each against a few-µs
/// dispatch. A dense tensor is 10^5–10^8 words = 0.1–100 ms per call, 20×–10^4× its dispatch; the ≤5
/// norm/bias vectors per layer are ≤896 words, ≈3 µs lost each (≈0.4 ms per 24-layer run), so one
/// pooled body serves both. Space `O(n)`.
struct Pass<'a> {
    map: Map,
    q: &'a [i64],
    first: &'a FirstErr<usize, ConvertError>,
}

impl ChunkTask<u8> for Pass<'_> {
    fn run(&self, _c: usize, start: usize, piece: &mut [u8]) {
        if matches!(self.map, Map::F16) {
            for (i, slot) in piece.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                match f16_pair(self.q[start / 2 + i]) {
                    Ok(b) => slot.copy_from_slice(&b),
                    Err(e) => return self.first.record(start / 2 + i, e),
                }
            }
        } else {
            for (i, slot) in piece.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let bits = F32::from_q32(self.q[start / 4 + i]).to_bits();
                slot.copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
}

/// Dispatch one elementwise pass over `out` (`w` bytes per element).
///
/// # Errors
/// The lowest refused element's error; `F32` cannot refuse.
fn pass(map: Map, q: &[i64], w: usize, out: &mut [u8]) -> Result<(), ConvertError> {
    if out.is_empty() {
        return Ok(());
    }
    let first = FirstErr::new();
    let per_task = w * (out.len() / w).div_ceil(width_global()).max(1);
    let task = Pass {
        map,
        q,
        first: &first,
    };
    chunks_mut_global(out, per_task, &task);
    match first.take() {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

/// The little-endian binary16 payload of a whole tensor, one RNE narrowing of the grid value per word.
///
/// # Errors
/// [`ConvertError::Range`] for a rounded magnitude with no finite binary16 encoding.
pub fn encode_f16(v: &[i64]) -> Result<Vec<u8>, ConvertError> {
    let mut out = vec![0u8; v.len() * 2];
    pass(Map::F16, v, 2, &mut out)?;
    Ok(out)
}

/// The little-endian binary32 payload of a whole tensor ([`F32::from_q32`]); no scalar conversion.
#[must_use]
pub fn encode_f32(v: &[i64]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() * 4];
    let _ = pass(Map::F32, v, 4, &mut out);
    out
}

/// Read whole little-endian `f16`s from `raw` into `Q32.32` words; an exact decode, since every
/// finite `f16` is a multiple of `2^-24`.
///
/// # Errors
/// [`ConvertError::Shape`] for a payload that is not a whole number of 2-byte elements;
/// [`ConvertError::NonFinite`] for an `Inf`/`NaN` element.
pub fn decode_f16(raw: &[u8]) -> Result<Vec<i64>, ConvertError> {
    if !raw.len().is_multiple_of(2) {
        return Err(ConvertError::Shape(format!(
            "{} bytes is not a whole number of f16 words",
            raw.len()
        )));
    }
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    let mut err: Option<ConvertError> = None;
    let mut i = 0;
    while i < n && err.is_none() {
        let h = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        match f16_to_fixed(h) {
            Ok(v) => out.push(v),
            Err(_) => err = Some(ConvertError::NonFinite(format!("f16 {h:#06x}"))),
        }
        i += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// Read whole little-endian `bf16`s from `raw` into `Q32.32` words: the top 16 bits of the `f32`
/// bit pattern, widened exactly and rounded half-even at `2^-32`.
///
/// # Errors
/// [`ConvertError::Shape`] for a payload that is not a whole number of 2-byte elements;
/// [`ConvertError::NonFinite`] for an `Inf`/`NaN` element; [`ConvertError::Range`] for a magnitude
/// that leaves the `Q32.32` grid.
pub fn decode_bf16(raw: &[u8]) -> Result<Vec<i64>, ConvertError> {
    if !raw.len().is_multiple_of(2) {
        return Err(ConvertError::Shape(format!(
            "{} bytes is not a whole number of bf16 words",
            raw.len()
        )));
    }
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    let mut err: Option<ConvertError> = None;
    let mut i = 0;
    while i < n && err.is_none() {
        let bits = u32::from(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])) << 16;
        match f32_bits_to_q32(bits) {
            Ok(v) => out.push(v),
            Err(e) => err = Some(e),
        }
        i += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// Read whole little-endian `f32`s from `raw` into `Q32.32` words, rounded half-even at `2^-32`.
///
/// # Errors
/// [`ConvertError::Shape`] for a payload that is not a whole number of 4-byte elements;
/// [`ConvertError::NonFinite`] for an `Inf`/`NaN` element; [`ConvertError::Range`] for a magnitude
/// that leaves the `Q32.32` grid.
pub fn decode_f32(raw: &[u8]) -> Result<Vec<i64>, ConvertError> {
    if !raw.len().is_multiple_of(4) {
        return Err(ConvertError::Shape(format!(
            "{} bytes is not a whole number of f32 words",
            raw.len()
        )));
    }
    let n = raw.len() / 4;
    let mut out = Vec::with_capacity(n);
    let mut err: Option<ConvertError> = None;
    let mut i = 0;
    while i < n && err.is_none() {
        let bits = u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
        match f32_bits_to_q32(bits) {
            Ok(v) => out.push(v),
            Err(e) => err = Some(e),
        }
        i += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// One binary32 bit pattern as a `Q32.32` word: the 24-bit significand `2^23 + m` shifted onto the
/// `2^-32` grid, `RNE(±(2^23 + m)·2^(e−118))`, a tie to the even word. Subnormals are below the
/// half quantum and decode to zero; `Inf`/`NaN` and a magnitude at or past `2^31` refuse.
fn f32_bits_to_q32(bits: u32) -> Result<i64, ConvertError> {
    let e = (bits >> 23) & 0xff;
    if e == 0xff {
        return Err(ConvertError::NonFinite(format!("f32 {bits}")));
    }
    if e == 0 {
        return Ok(0);
    }
    if e >= EXP_2_31 {
        return Err(ConvertError::Range(format!("f32 {bits}")));
    }
    let m = i128::from(u64::from((bits & 0x007f_ffff) | (1 << 23)));
    // `value·2^32 = ±m·2^k`; `e <= 157` bounds the shift so the word stays below `2^63`.
    let k = e as i32 - 118;
    let mag = if k >= 0 {
        m << k
    } else {
        match rshift_rne(m, (-k) as u32) {
            Some(v) => v,
            None => return Err(ConvertError::Range(format!("f32 {bits}"))),
        }
    };
    let y = match i64::try_from(mag) {
        Ok(v) => v,
        Err(_) => return Err(ConvertError::Range(format!("f32 {bits}"))),
    };
    Ok(if bits >> 31 == 0 { y } else { -y })
}

/// The binary16 bit pattern of a rounded [`Fx`] `m · 2^e` ([`round_f16`]'s output): sign, biased
/// exponent and 10-bit significand. A significand that rounded up to `2^11` is the next binade
/// exactly and is renormalised, never refused.
///
/// # Errors
/// [`ConvertError::Range`] for a rounded magnitude with no finite binary16 encoding.
pub(crate) fn f16_bits(x: &Fx) -> Result<u16, ConvertError> {
    let (mut a, mut e) = (x.m.unsigned_abs(), x.e);
    if a == 2048 {
        (a, e) = (1024, e + 1);
    }
    let sign = if x.m < 0 { 0x8000 } else { 0 };
    // `round_f16` uses the subnormal quantum `q = -24` below `2^-14`, where `a < 1024`.
    if a == 0 {
        return Ok(sign);
    }
    if e == -24 && a < 1024 {
        return Ok(sign | (a as u16));
    }
    if !(a >= 1024 && a < 2048 && e + 25 >= 1 && e + 25 <= 30) {
        return Err(ConvertError::Range(format!("f16 {x:?}")));
    }
    Ok(sign | (((e + 25) as u16) << 10) | ((a - 1024) as u16))
}

/// The little-endian binary16 payload of one `Q32.32` word.
fn f16_pair(word: i64) -> Result<[u8; 2], ConvertError> {
    let r = match Fx::from_i128(i128::from(word), -32) {
        Ok(x) => x,
        Err(e) => return Err(ConvertError::Range(format!("{word}: {e:?}"))),
    };
    let r = match round_f16(r) {
        Ok(x) => x,
        Err(e) => return Err(ConvertError::Range(format!("{word}: {e:?}"))),
    };
    match f16_bits(&r) {
        Ok(b) => Ok(b.to_le_bytes()),
        Err(e) => Err(e),
    }
}

/// `a · b` or [`ConvertError::Shape`] when the product leaves `usize`.
fn area(a: usize, b: usize, what: &str) -> Result<usize, ConvertError> {
    match a.checked_mul(b) {
        Some(v) => Ok(v),
        None => Err(ConvertError::Shape(format!("{what}: {a}·{b} overflow"))),
    }
}

/// `actual == expected` or [`ConvertError::Shape`].
fn expect_len(actual: usize, expected: usize, what: &str) -> Result<(), ConvertError> {
    if actual == expected {
        Ok(())
    } else {
        Err(ConvertError::Shape(format!(
            "{what}: {actual} != {expected}"
        )))
    }
}

/// Lift the engine-loaded `Q32.32` [`Weights`] into the word [`Teacher`] the fold driver consumes.
/// Nothing is converted: the engine already carries the words, so the lift is a shape check and a
/// clone. The geometry comes from `cfg` (`eps = cfg.eps / 2^32`, `theta = cfg.rope_theta`) and the
/// per-layer field map is one-to-one (`ln1 = attn_norm`, `ln2 = ffn_norm`, `q/k/v = wq/wk/wv` with
/// their biases, `o = wo`, `gate/up/down = w_gate/w_up/w_down`).
///
/// # Errors
/// [`ConvertError::MissingBias`] for a missing attention bias; [`ConvertError::Shape`] for a layer
/// count, tensor length or `usize` product that disagrees with `cfg`.
///
/// # Complexity
/// Time and space `O(n)` over the whole weight set (`n_layer·(n_embd² + n_embd·n_ff) + vocab·n_embd`
/// words), one shape check per tensor and one clone.
pub fn teacher_from_grad(w: &Weights, cfg: &Config) -> Result<Teacher, ConvertError> {
    let hidden = cfg.n_embd;
    let q_out = area(cfg.n_head, cfg.head_dim, "q_out")?;
    let kv_out = area(cfg.n_head_kv, cfg.head_dim, "kv_out")?;
    let inter = cfg.n_ff;
    let n_layer = w.layers.len();
    expect_len(cfg.n_layer, n_layer, "n_layer")?;
    expect_len(w.output_norm.len(), hidden, "output_norm")?;
    expect_len(
        w.token_embd.len(),
        area(cfg.vocab, hidden, "token_embd")?,
        "token_embd",
    )?;
    expect_len(w.lm_head.len(), w.token_embd.len(), "lm_head")?;

    let layer_cfg = LayerCfg {
        n_head: cfg.n_head,
        n_kv_head: cfg.n_head_kv,
        head_dim: cfg.head_dim,
        hidden,
        inter,
        eps: from_grid(cfg.eps),
        theta: cfg.rope_theta,
    };

    let q = area(q_out, hidden, "wq")?;
    let kv = area(kv_out, hidden, "wk")?;
    let wo = area(hidden, q_out, "wo")?;
    let gate = area(inter, hidden, "w_gate")?;
    let up = area(inter, hidden, "w_up")?;
    let down = area(hidden, inter, "w_down")?;
    let mut layers: Vec<LayerWeights> = Vec::with_capacity(n_layer);
    for (l, lw) in w.layers.iter().enumerate() {
        for (got, want, name) in [
            (lw.attn_norm.len(), hidden, "attn_norm"),
            (lw.wq.len(), q, "attn_q.weight"),
            (lw.wk.len(), kv, "attn_k.weight"),
            (lw.wv.len(), kv, "attn_v.weight"),
            (lw.wo.len(), wo, "attn_output.weight"),
            (lw.ffn_norm.len(), hidden, "ffn_norm"),
            (lw.w_gate.len(), gate, "ffn_gate.weight"),
            (lw.w_up.len(), up, "ffn_up.weight"),
            (lw.w_down.len(), down, "ffn_down.weight"),
        ] {
            expect_len(got, want, &format!("blk.{l}.{name}"))?;
        }
        let bq = lw
            .bq
            .as_deref()
            .ok_or_else(|| ConvertError::MissingBias(format!("blk.{l}.attn_q.bias")))?;
        let bk = lw
            .bk
            .as_deref()
            .ok_or_else(|| ConvertError::MissingBias(format!("blk.{l}.attn_k.bias")))?;
        let bv = lw
            .bv
            .as_deref()
            .ok_or_else(|| ConvertError::MissingBias(format!("blk.{l}.attn_v.bias")))?;
        expect_len(bq.len(), q_out, &format!("blk.{l}.attn_q.bias"))?;
        expect_len(bk.len(), kv_out, &format!("blk.{l}.attn_k.bias"))?;
        expect_len(bv.len(), kv_out, &format!("blk.{l}.attn_v.bias"))?;
        layers.push(lw.clone());
    }

    Ok(Teacher {
        layer_cfg,
        layers,
        fnorm: w.output_norm.clone(),
        embed: w.token_embd.clone(),
        vocab: cfg.vocab,
        n_layer,
    })
}

/// Lower the driver's fitted word layers and final-norm gain back into a `Q32.32` [`Weights`] whose
/// forward is the engine's: the first `layers.len()` layers from `layers` (with `Some` biases),
/// `output_norm` from `fnorm`, and `token_embd`/`lm_head` cloned from `teacher`. No value is
/// converted; the shape checks are the only guard.
///
/// # Errors
/// [`ConvertError::Shape`] for a layer count or tensor length that disagrees with `teacher`.
///
/// # Complexity
/// Time and space `O(n)` over the fitted layers and the final gain: one clone per tensor.
pub fn student_to_grad(
    teacher: &Weights,
    layers: &[LayerWeights],
    fnorm: &[i64],
) -> Result<Weights, ConvertError> {
    if layers.len() != teacher.layers.len() {
        return Err(ConvertError::Shape(format!(
            "layer count {} != {}",
            layers.len(),
            teacher.layers.len()
        )));
    }
    let mut out: Vec<LayerWeights> = Vec::with_capacity(layers.len());
    for (l, (lw, tl)) in layers.iter().zip(&teacher.layers).enumerate() {
        for (got, want, name) in [
            (lw.attn_norm.len(), tl.attn_norm.len(), "attn_norm"),
            (lw.ffn_norm.len(), tl.ffn_norm.len(), "ffn_norm"),
            (lw.wq.len(), tl.wq.len(), "attn_q.weight"),
            (lw.wk.len(), tl.wk.len(), "attn_k.weight"),
            (lw.wv.len(), tl.wv.len(), "attn_v.weight"),
            (lw.wo.len(), tl.wo.len(), "attn_output.weight"),
            (lw.w_gate.len(), tl.w_gate.len(), "ffn_gate.weight"),
            (lw.w_up.len(), tl.w_up.len(), "ffn_up.weight"),
            (lw.w_down.len(), tl.w_down.len(), "ffn_down.weight"),
        ] {
            expect_len(got, want, &format!("blk.{l}.{name}"))?;
        }
        let q_out = tl
            .bq
            .as_ref()
            .map_or(lw.bq.as_ref().map_or(0, Vec::len), Vec::len);
        let kv_out = tl
            .bk
            .as_ref()
            .map_or(lw.bk.as_ref().map_or(0, Vec::len), Vec::len);
        expect_len(
            lw.bq.as_ref().map_or(0, Vec::len),
            q_out,
            &format!("blk.{l}.attn_q.bias"),
        )?;
        expect_len(
            lw.bk.as_ref().map_or(0, Vec::len),
            kv_out,
            &format!("blk.{l}.attn_k.bias"),
        )?;
        expect_len(
            lw.bv.as_ref().map_or(0, Vec::len),
            kv_out,
            &format!("blk.{l}.attn_v.bias"),
        )?;
        out.push(lw.clone());
    }
    let output_norm = fnorm.to_vec();
    expect_len(output_norm.len(), teacher.output_norm.len(), "output_norm")?;
    Ok(Weights {
        layers: out,
        output_norm,
        token_embd: teacher.token_embd.clone(),
        lm_head: teacher.lm_head.clone(),
    })
}

/// The student values of the `GGUF` tensor `name`, or `None` when the teacher carries a tensor the
/// [`Weights`] struct does not ([`student_gguf_bytes`] then copies its teacher payload).
fn student_values<'a>(w: &'a Weights, name: &[u8]) -> Option<&'a [i64]> {
    let s = core::str::from_utf8(name).ok()?;
    match s {
        "token_embd.weight" => Some(&w.token_embd),
        "output_norm.weight" => Some(&w.output_norm),
        "output.weight" => Some(&w.lm_head),
        _ => {
            let rest = s.strip_prefix("blk.")?;
            let (num, suffix) = rest.split_once('.')?;
            let l: usize = num.parse().ok()?;
            let lw = w.layers.get(l)?;
            match suffix {
                "attn_norm.weight" => Some(&lw.attn_norm),
                "attn_q.weight" => Some(&lw.wq),
                "attn_q.bias" => lw.bq.as_deref(),
                "attn_k.weight" => Some(&lw.wk),
                "attn_k.bias" => lw.bk.as_deref(),
                "attn_v.weight" => Some(&lw.wv),
                "attn_v.bias" => lw.bv.as_deref(),
                "attn_output.weight" => Some(&lw.wo),
                "ffn_norm.weight" => Some(&lw.ffn_norm),
                "ffn_gate.weight" => Some(&lw.w_gate),
                "ffn_up.weight" => Some(&lw.w_up),
                "ffn_down.weight" => Some(&lw.w_down),
                _ => None,
            }
        }
    }
}

/// Re-encode `v` into the teacher's `ggml` type.
///
/// # Errors
/// [`ConvertError::Type`] for a type other than F16 or F32; [`ConvertError::Range`] when a word has
/// no finite binary16 encoding.
fn encode(ggml_type: u32, v: &[i64]) -> Result<Vec<u8>, ConvertError> {
    match ggml_type {
        quant::GGML_TYPE_F16 => encode_f16(v),
        quant::GGML_TYPE_F32 => Ok(encode_f32(v)),
        other => Err(ConvertError::Type(other)),
    }
}

/// `student` as a complete `GGUF` image under the teacher's directory at `teacher_path`.
///
/// The teacher header is parsed by [`Gguf::open`]; every tensor keeps its name, dimensions, `ggml`
/// type and offset, so the directory is unchanged. Each tensor the student carries is re-encoded
/// from its `Q32.32` words ([`encode`]) — one pooled pass per tensor — and a tensor name the
/// [`Weights`] struct does not carry copies the teacher payload byte-for-byte.
///
/// This is the one encoder: `run::transfer::write_student_gguf` writes these bytes to disk, and a
/// caller that needs the model in memory (`finish::train`) hands them to the engine instead of a
/// path.
///
/// # Complexity
/// Time and space `O(file bytes)` = `O(2·W)` for an F16 teacher of `W` weights: one pooled encode
/// pass per tensor plus one header pass; the whole image is held once.
///
/// # Errors
/// [`ConvertError::Gguf`] on a teacher refusal; [`ConvertError::Type`] for a source type other
/// than F16/F32 or a tensor with no geometry; [`ConvertError::Shape`] when a tensor's element
/// count, payload size or offset disagrees with the student; [`ConvertError::Range`] for a value
/// outside binary16's finite range.
pub fn student_gguf_bytes(teacher_path: &str, student: &Weights) -> Result<Vec<u8>, ConvertError> {
    let g = Gguf::open(teacher_path)?;
    let data_len = g
        .file_len
        .checked_sub(g.header.data0)
        .ok_or_else(|| ConvertError::Shape("teacher data section".to_string()))?;
    let data_len = usize::try_from(data_len)
        .map_err(|_| ConvertError::Shape("teacher data section".to_string()))?;
    let mut data = vec![0u8; data_len];
    for t in &g.header.tensors {
        let n = t.n_bytes()?.ok_or(ConvertError::Type(t.ggml_type))?;
        let n_el = t.n_elements()?;
        let off = usize::try_from(t.offset)
            .map_err(|_| ConvertError::Shape("tensor offset".to_string()))?;
        let n = usize::try_from(n).map_err(|_| ConvertError::Shape("tensor size".to_string()))?;
        let slot = data
            .get_mut(off..off + n)
            .ok_or_else(|| ConvertError::Shape("tensor past the data section".to_string()))?;
        let name = String::from_utf8_lossy(&t.name).into_owned();
        if let Some(v) = student_values(student, &t.name) {
            if u64::try_from(v.len()).ok() != Some(n_el) {
                return Err(ConvertError::Shape(format!(
                    "{name}: {} weights != {n_el} directory elements",
                    v.len()
                )));
            }
            let bytes = encode(t.ggml_type, v)?;
            if bytes.len() != slot.len() {
                return Err(ConvertError::Shape(format!("{name}: encoded size")));
            }
            slot.copy_from_slice(&bytes);
        } else {
            let raw = g.tensor_bytes(t)?;
            if raw.len() != slot.len() {
                return Err(ConvertError::Shape(format!("{name}: teacher payload size")));
            }
            slot.copy_from_slice(&raw);
        }
    }
    write_file(&g.header, &data).map_err(ConvertError::from)
}
