//! Fused single-column Q8 FFN (`gate` + `up` + `SwiGLU` + `down`) using retained scratch.
//!
//! Combines `V_gate` + `V_up` into one pool dispatch and `U_gate` + `U_up` + `SwiGLU` +
//! `down.s_pre` into one load-balanced pool dispatch writing straight into `scratch.t`, eliminating
//! the three `n_ff`-wide (`96 KiB` at 8B) heap buffers, the separate `swiglu_cols` dispatch and
//! the serial `down.s_pre` loop (7 -> 4 dispatches per layer = -108 dispatches/token).
//!
//! Every emitted word equals calling `gate.project_q8`, `up.project_q8`, `swiglu_cols` and
//! `down.project_q8` separately (`tested` in `nq::tests::fused_single_ffn_equals_separate_path`).

use super::lut::NQ_LUT_ROWS;
use super::pooled::project_scaled;
use super::prologue::{
    aligned_chunk, ensure_len, fused_prologue_enabled, prepare_q8_stage, with_nq_scratch,
};
use super::{NqError, NqLinear};
use crate::engine::chart::ffn::{swiglu_lanes8, swiglu_one_carrier};
use crate::engine::chart::pool::Pool;
use crate::engine::mixer::Carrier;
use crate::engine::num::value::mul_q32;

/// Whether the fused single-column FFN path is enabled (`APEIRON_NQ_FFN_FUSE`, default on;
/// `"0"` disables it for same-binary A/B comparisons).
pub(super) fn ffn_fuse_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("APEIRON_NQ_FFN_FUSE")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Fused single-column Q8 FFN: `down(SwiGLU(gate(x), up(x)))`.
///
/// Returns `Ok(None)` when any linear carries sparse/dense residuals, when either `SwiGLU` or a
/// fixed-point product refuses, or when any Q8 stage refuses (leaving the caller's separate path
/// to own the exact fallback and refusal order).
#[allow(
    clippy::too_many_lines,
    reason = "four-stage fused FFN pipeline sharing one retained scratch borrow"
)]
pub(super) fn project_ffn_q8_fused(
    gate: &NqLinear,
    up: &NqLinear,
    down: &NqLinear,
    x: &[i64],
    carrier: Carrier,
) -> Result<Option<Vec<i64>>, NqError> {
    if !fused_prologue_enabled()
        || !ffn_fuse_enabled()
        || gate.k > 0
        || up.k > 0
        || down.k > 0
        || gate.res_layers > 0
        || up.res_layers > 0
        || down.res_layers > 0
        || gate.out != up.out
        || gate.out != down.inn
        || gate.inn != up.inn
        || x.len() != gate.inn
    {
        return Ok(None);
    }
    let n_ff = gate.out;
    with_nq_scratch(|scratch| {
        // Stage 1: prepare both V inputs and run `V_gate` + `V_up` in one pool dispatch.
        let t_gate =
            match prepare_q8_stage(x, Some(&gate.s_pre), &mut scratch.t, &mut scratch.t_stage) {
                Ok(Some(v)) => v,
                Ok(None) | Err(NqError::Overflow) => return Ok(None),
                Err(e) => return Err(e),
            };
        let t_up = match prepare_q8_stage(x, Some(&up.s_pre), &mut scratch.t, &mut scratch.t2_stage)
        {
            Ok(Some(v)) => v,
            Ok(None) | Err(NqError::Overflow) => return Ok(None),
            Err(e) => return Err(e),
        };
        let pool = Pool::global();
        let width = pool.width().max(1);
        let total_rank = gate.rank + up.rank;
        ensure_len(&mut scratch.z, total_rank, 0);
        let z_chunk = aligned_chunk(total_rank, width);
        let refused = std::sync::atomic::AtomicBool::new(false);
        pool.chunks_mut(&mut scratch.z[..total_rank], z_chunk, &|_, at, zs| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < zs.len() {
                let g = at + d;
                let (lin, view, local, seg_rem) = if g < gate.rank {
                    (gate, &t_gate, g, gate.rank - g)
                } else {
                    (up, &t_up, g - gate.rank, total_rank - g)
                };
                let rem = (zs.len() - d).min(seg_rem);
                let rows = view.dot_tile(
                    &lin.v_repacked,
                    &lin.v,
                    lin.v_words,
                    local,
                    rem,
                    lin.inn,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    let Some(dot) = i64::try_from(dots[r]).ok() else {
                        refused.store(true, std::sync::atomic::Ordering::Relaxed);
                        r += 1;
                        continue;
                    };
                    match mul_q32(dot, lin.s_mid[local + r]) {
                        Some(v) => zs[d + r] = v,
                        None => refused.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if refused.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(None);
        }

        // Stage 2: prepare `z_gate` and `z_up`, then run `U_gate` + `U_up` + `SwiGLU` +
        // `down.s_pre` in one load-balanced dispatch straight into `scratch.t[..n_ff]`.
        let Ok(Some(z_gate)) = prepare_q8_stage(
            &scratch.z[..gate.rank],
            None,
            &mut scratch.t,
            &mut scratch.z_stage,
        ) else {
            return Ok(None);
        };
        let Ok(Some(z_up)) = prepare_q8_stage(
            &scratch.z[gate.rank..total_rank],
            None,
            &mut scratch.t,
            &mut scratch.z2_stage,
        ) else {
            return Ok(None);
        };
        ensure_len(&mut scratch.t, n_ff, 0);
        // Aim for ~2-3 waves of 64-aligned chunks across `width` workers (e.g. 24 chunks of 512
        // rows for `n_ff = 12288` on 8 threads -> 3 full waves, 100% core utilization).
        let u_chunk = aligned_chunk(n_ff, width * 2);
        pool.chunks_mut(&mut scratch.t[..n_ff], u_chunk, &|_, at, ts| {
            let mut gdots = [0i128; 2 * NQ_LUT_ROWS];
            let mut udots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < ts.len() {
                let row0 = at + d;
                let rem = ts.len() - d;
                let grows = z_gate.dot_tile(
                    &gate.u_repacked,
                    &gate.u,
                    gate.u_words,
                    row0,
                    rem,
                    gate.rank,
                    &mut gdots,
                );
                let urows = z_up.dot_tile(
                    &up.u_repacked,
                    &up.u,
                    up.u_words,
                    row0,
                    grows,
                    up.rank,
                    &mut udots,
                );
                // If `z_up` returned fewer rows than `z_gate` (only possible if one plane is
                // un-repacked), advance by `urows` so both agree.
                let tile_rows = grows.min(urows);
                let mut r = 0usize;
                while r + 8 <= tile_rows {
                    let mut g8 = [0i64; 8];
                    let mut u8 = [0i64; 8];
                    let mut h8 = [0i64; 8];
                    let mut ok = true;
                    let mut j = 0usize;
                    while j < 8 {
                        let idx = row0 + r + j;
                        match (
                            project_scaled(gdots[r + j], gate.s_post[idx]),
                            project_scaled(udots[r + j], up.s_post[idx]),
                        ) {
                            (Some(gv), Some(uv)) => {
                                g8[j] = gv;
                                u8[j] = uv;
                            }
                            _ => ok = false,
                        }
                        j += 1;
                    }
                    if !ok || swiglu_lanes8(&g8, &u8, &mut h8, carrier).is_err() {
                        refused.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    let mut j = 0usize;
                    while j < 8 {
                        let idx = row0 + r + j;
                        if let Some(v) = mul_q32(h8[j], down.s_pre[idx]) {
                            ts[d + r + j] = v;
                        } else {
                            refused.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        j += 1;
                    }
                    r += 8;
                }
                while r < tile_rows {
                    let idx = row0 + r;
                    let (Some(gv), Some(uv)) = (
                        project_scaled(gdots[r], gate.s_post[idx]),
                        project_scaled(udots[r], up.s_post[idx]),
                    ) else {
                        refused.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    let Ok(hv) = swiglu_one_carrier(gv, uv, carrier) else {
                        refused.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    if let Some(v) = mul_q32(hv, down.s_pre[idx]) {
                        ts[d + r] = v;
                    } else {
                        refused.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    r += 1;
                }
                d += tile_rows;
            }
        });
        if refused.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(None);
        }

        // Stage 3: `down.s_pre` is already applied in `scratch.t[..n_ff]`; quantize and run `V_down`.
        let Ok(Some(t_down)) = prepare_q8_stage(
            &scratch.t[..n_ff],
            None,
            &mut scratch.z,
            &mut scratch.t_stage,
        ) else {
            return Ok(None);
        };
        ensure_len(&mut scratch.z, down.rank, 0);
        let down_z_chunk = aligned_chunk(down.rank, width);
        pool.chunks_mut(&mut scratch.z[..down.rank], down_z_chunk, &|_, at, zs| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < zs.len() {
                let rows = t_down.dot_tile(
                    &down.v_repacked,
                    &down.v,
                    down.v_words,
                    at + d,
                    zs.len() - d,
                    down.inn,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    let k = at + d + r;
                    let Some(dot) = i64::try_from(dots[r]).ok() else {
                        refused.store(true, std::sync::atomic::Ordering::Relaxed);
                        r += 1;
                        continue;
                    };
                    match mul_q32(dot, down.s_mid[k]) {
                        Some(v) => zs[d + r] = v,
                        None => refused.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if refused.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(None);
        }

        // Stage 4: `U_down` into output vector `y`.
        let Ok(Some(z_down)) = prepare_q8_stage(
            &scratch.z[..down.rank],
            None,
            &mut scratch.t,
            &mut scratch.z_stage,
        ) else {
            return Ok(None);
        };
        let mut y: Vec<i64> = vec![0; down.out];
        let y_chunk = aligned_chunk(down.out, width);
        pool.chunks_mut(&mut y, y_chunk, &|_, at, ys| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < ys.len() {
                let rows = z_down.dot_tile(
                    &down.u_repacked,
                    &down.u,
                    down.u_words,
                    at + d,
                    ys.len() - d,
                    down.rank,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    match project_scaled(dots[r], down.s_post[at + d + r]) {
                        Some(v) => ys[d + r] = v,
                        None => refused.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if refused.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(None);
        }
        Ok(Some(y))
    })
}
