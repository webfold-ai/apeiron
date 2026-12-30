//! Model-wide uploads for [`super::model::GpuDecode`]: the embedding chart, the output norm and the
//! LM head, plus the dense-attention restriction check.
//!
//! Replaces fold's `Model` loader slice (`bedrock/src/serve/model`) and the head of `GpuDecode::new`
//! (`gpu.rs:1265-1346`): `embed` is one chart over the full vocabulary, packed once; the head is the
//! same chart when the checkpoint has no `output.weight` (tied), else its own chart. Both are
//! packed at the one `Carrier` the layers use, through [`pack_proj_f32`].
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "faithful port of fold's bedrock/src/serve/gpu.rs; lint profile is fold's, not apeiron's"
)]

use super::pack::{pack_proj_f32, pack_q6_k_raw, pack_q8_0_raw};
use super::state::{dequant_rows, LayerCfg};
use super::*;
use crate::engine::loader::{EngineConfig, MixerKind};
use crate::format::gguf::Gguf;
use crate::format::quant::{GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};

/// The layer configuration of `ec`, or the first restriction of fold's generality it violates.
///
/// Restrictions (each a refusal, not a silent reduction): softmax mixers only, no attention output
/// gate, no QK-norm, no MoE experts, `hidden`, `qn` and `dff` multiples of 32, `head_dim` a
/// multiple of 4.
pub fn layer_cfg(
    gguf: &Gguf,
    ec: &EngineConfig,
    tmax: u32,
    carrier: Carrier,
) -> Result<LayerCfg, String> {
    if ec.mixers.iter().any(|m| *m != MixerKind::Softmax) {
        return Err("GpuDecode: affine mixers are not ported".into());
    }
    if ec.attn_gate {
        return Err("GpuDecode: attention output gate is not ported".into());
    }
    if carrier.is_lattice() {
        // The fused decode chain (`gemv_norm`/`gemv_actq`) has no lattice arm; the IQ4 carriers are
        // served by the row DP4A gemv and the scalar GEMV, which this chain does not record.
        return Err(format!(
            "GpuDecode: {carrier:?} is a lattice carrier served by the row DP4A gemv \
(gemv_dp4a_dyn) and the scalar GEMV; the fused decode chain has no lattice arm — an IQ4 group of a \
Q4-mode model is kept as stored by pack_group and refused at record time by GemvSpec::legalize"
        ));
    }
    for t in [
        "attn_q_norm.weight",
        "ffn_gate_exps.weight",
        "ffn_gate_inp.weight",
    ] {
        if gguf.header.tensor(&format!("blk.0.{t}")).is_some() {
            return Err(format!(
                "GpuDecode: blk.0.{t} (QK-norm / MoE) is not ported"
            ));
        }
    }
    let c = LayerCfg {
        hidden: ec.n_embd as u32,
        dff: ec.n_ff as u32,
        nh: ec.n_head as u32,
        nkv: ec.n_head_kv as u32,
        hd: ec.head_dim as u32,
        tmax,
        eps: ec.rms_eps.to_f64() as f32,
        theta: ec.rope_theta.to_f64() as f32,
        rope_dims: ec.rot_dims as u32,
        carrier,
        // The head keeps its own Q6_K blocks when the checkpoint stores an untied `output.weight`
        // as Q6_K: the Q8 re-chart moves 1.125 B/w against 0.875 for the native two-plane chart
        // (`pack_q6_k_raw`), 136 MB/token at the 7B head, with the same `(u − 32)` signed dot the
        // decode fold already runs. A tied head is the embedding chart and stays at `head_carrier`.
        // `DEC_LM_Q6=0` is the Q8 control arm for the paired byte measurement.
        lm: if envu("DEC_LM_Q6", 1) == 1
            && carrier == Carrier::Q4
            && (ec.n_embd as u32) % 256 == 0
            && gguf
                .header
                .tensor("output.weight")
                .is_some_and(|t| t.ggml_type == GGML_TYPE_Q6_K)
        {
            Carrier::Q6
        } else if carrier == Carrier::Q4 {
            Carrier::Q8
        } else {
            carrier
        },
    };
    if c.hidden % 32 != 0 || c.qn() % 32 != 0 || c.dff % 32 != 0 || c.hd % 4 != 0 {
        return Err(format!(
            "GpuDecode: chart carriers need 32-multiples: {c:?}"
        ));
    }
    Ok(c)
}

/// The embedding chart `(words, dm)` over all `vocab` rows; row `params[1]` is the gathered token.
///
/// # Safety
/// Vulkan buffer creation and upload.
pub unsafe fn upload_embed(
    g: &GpuCtx,
    gguf: &Gguf,
    c: &LayerCfg,
    vocab: usize,
) -> Result<(Handle, Handle), String> {
    let p = upload_rows(g, gguf, "token_embd.weight", c, vocab, c.head_carrier())?;
    Ok((p.0, p.1))
}

/// The LM head chart: its own `output.weight` when present, else the embedding chart (tied). The
/// third handle is the chart's two-level scale face when the packer built one (`Carrier::Q6`),
/// which decode binds in place of the single-level `dm`; the tied embedding is Q8 and has none.
///
/// # Safety
/// Vulkan buffer creation and upload.
pub unsafe fn upload_lm_head(
    g: &GpuCtx,
    gguf: &Gguf,
    c: &LayerCfg,
    vocab: usize,
    embed: (Handle, Handle),
) -> Result<(Handle, Handle, Option<Handle>), String> {
    if gguf.header.tensor("output.weight").is_some() {
        upload_rows(g, gguf, "output.weight", c, vocab, c.lm)
    } else {
        Ok((embed.0, embed.1, None))
    }
}

unsafe fn upload_rows(
    g: &GpuCtx,
    gguf: &Gguf,
    name: &str,
    c: &LayerCfg,
    vocab: usize,
    carrier: Carrier,
) -> Result<(Handle, Handle, Option<Handle>), String> {
    let p = head_chart(gguf, name, c, vocab, carrier)?;
    let tl = super::pack::tl_face(&p).then(|| g.up_u32(&p.tldm));
    Ok((g.up_u32(&p.words), g.up_u32(&p.dm), tl))
}

/// The chart `upload_rows` uploads for the embedding / LM head: the STORED block when the tensor
/// is one the chain serves as stored (`Q8_0` at [`Carrier::Q8`] through [`pack_q8_0_raw`], `Q6_K`
/// at [`Carrier::Q6`] through [`pack_q6_k_raw`]), else the f32 dequantization packed at `carrier`.
///
/// A `Q8_0` tensor is served ONLY as stored, in the `Q8` chart (the same ruling `pack_group`
/// makes): a head carrier that is not `Q8` refuses it by name instead of re-charting the stored
/// block through f32, and a `k` that is not a whole 32-weight block refuses it too. The geometry
/// is `k = hidden` weights a row, `vocab` rows, `block_q8_0` = 32 weights / 34 B (f16 `d`, 32
/// int8 codes) at `af6528e`.
///
/// # Errors
/// A missing tensor; a `Q6_K`-only carrier on a non-`Q6_K` tensor or a non-256-multiple `k`; a
/// `Q8_0` tensor at a non-`Q8` carrier or a non-32-multiple `k`; a type the f32 dequantizer does
/// not read.
pub fn head_chart(
    gguf: &Gguf,
    name: &str,
    c: &LayerCfg,
    vocab: usize,
    carrier: Carrier,
) -> Result<Proj, String> {
    let k = c.hidden as usize;
    let t = gguf
        .header
        .tensor(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    if carrier == Carrier::Q6 {
        if t.ggml_type != GGML_TYPE_Q6_K || k % 256 != 0 {
            return Err(format!(
                "{name}: Carrier::Q6 is the native two-plane chart and needs a Q6_K tensor with \
k % 256 == 0"
            ));
        }
        let raw = gguf.tensor_bytes(t).map_err(|e| format!("{name}: {e:?}"))?;
        return pack_q6_k_raw(&raw, vocab, k).map_err(|e| format!("{name}: {e:?}"));
    }
    // THE RULING: a Q8_0 tensor is never expanded to f32. Its stored block is the Q8 chart, and a
    // head recorded at another carrier cannot read it, so it is refused by name.
    if t.ggml_type == GGML_TYPE_Q8_0 {
        if carrier != Carrier::Q8 {
            return Err(format!(
                "{name}: a Q8_0 tensor is served only as stored in the Q8 chart; this head is at \
{carrier:?}"
            ));
        }
        if k % 32 != 0 {
            return Err(format!(
                "{name}: a Q8_0 tensor is 32 weights a block; k = {k} is not a multiple of 32"
            ));
        }
        let raw = gguf.tensor_bytes(t).map_err(|e| format!("{name}: {e:?}"))?;
        return pack_q8_0_raw(&raw, vocab, k).map_err(|e| format!("{name}: {e:?}"));
    }
    // The Q5_K block is served as stored by the DP4A chain loader (`pack_group` at
    // `Carrier::Q5K`, item 728). The head has no Q5K arm, and a quantized weight is never
    // expanded, so it is refused by name rather than re-charted through f32.
    if t.ggml_type == GGML_TYPE_Q5_K {
        return Err(format!(
            "{name}: Q5_K is served only as stored at Carrier::Q5K (the DP4A chain loader); the \
dense chain's head has no Q5K arm (it is {carrier:?})"
        ));
    }
    let rows = dequant_rows(gguf, name, 0, vocab)?;
    Ok(pack_proj_f32(carrier, &[&rows], k, false))
}

/// The output RMSNorm gain as f32.
///
/// # Safety
/// Vulkan buffer creation and upload.
pub unsafe fn upload_final_norm(g: &GpuCtx, gguf: &Gguf) -> Result<Handle, String> {
    Ok(g.up_f32(&dequant_rows(gguf, "output_norm.weight", 0, 1)?))
}
