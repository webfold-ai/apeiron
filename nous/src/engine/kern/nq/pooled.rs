//! Multi-column pooled pipeline (`v_stage`, `u_stage`, fused gate/up `SwiGLU`).

use super::code::{nq_act, CodeTerms, NQ_BLOCK, NQ_BLOCK_MAX, NQ_TILE_COLS};
use super::dot::{Terms, TernaryTerms};
use super::{NqError, NqLinear, Reader, Stage};
use crate::engine::chart::ffn::{swiglu_lanes8, swiglu_one_carrier};
use crate::engine::chart::task::Task3;
use crate::engine::chart::QuantAct;
use crate::engine::mixer::Carrier;
use crate::engine::num::value::mul_q32;

/// The columns one weight-word pass folds: `APEIRON_NQ_COLS`, parsed once per process.
///
/// A value of `NQ_TILE_COLS` or more enables the eight-column tile; anything else (`0`, `2`, a
/// malformed value) keeps the two-column pair, which is also what serves a column group the tile
/// refuses. Absent, the tile is the default at four or more participants and the pair below that:
/// the tile's one-row, eight-column pass wins 1.19x at four participants and 1.22x at eight in
/// `1795569181-nq-eight-column.md`, and loses at one and two because its eight accumulators carry
/// less instruction-level parallelism than the pair's sixteen. A same-binary A/B switch, not a
/// quality dial: every arm is exact.
///
/// # Complexity
///
/// `O(1)`: one environment read, one parse and one pool-width read, cached in a `OnceLock`.
pub(super) fn nq_cols() -> usize {
    static COLS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COLS.get_or_init(|| parse_cols(std::env::var("APEIRON_NQ_COLS").ok().as_deref()))
}

/// [`nq_cols`]'s parse, separate so a test can cover every value without the process cache: an
/// explicit value at or above [`NQ_TILE_COLS`] is the tile and anything else is the pair; absent,
/// the tile. The tile was once gated to four or more participants because a band below eight
/// columns sent its leftover to the pair kernel, which measured 0.867× at one participant; the
/// partial group now serves 2..=7 columns on the tile (`the_tile_beats_the_pair_kernel_at_a_verify_width`),
/// so the gate only cost the low-width runs: 1.29× at one participant and 1.22–1.30× at two on
/// `lookup_accept`, 1.54× prefill at width 2 (`bench/cpu/1795774700-nq-tile-all-widths.md`).
///
/// # Complexity
///
/// `O(1)`.
pub(super) fn parse_cols(value: Option<&str>) -> usize {
    match value.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) if n >= NQ_TILE_COLS => NQ_TILE_COLS,
        Some(_) => 2,
        None => NQ_TILE_COLS,
    }
}

/// The factor rows folded per column read: `APEIRON_NQ_BLOCK`, parsed once per process.
///
/// `0` or `1` keeps the per-row order (one row read per dot), a value in `2..=NQ_BLOCK_MAX` folds
/// that many factor rows against one read of a column's codes and shifts, and an absent or
/// malformed value is [`NQ_BLOCK`]. Values above [`NQ_BLOCK_MAX`] clamp: the blocked reader holds
/// two vector accumulators per row (one per activation column), and it needs at least two rows to
/// share a read.
///
/// # Complexity
///
/// `O(1)`: one environment read and one parse, cached in a `OnceLock`.
pub(super) fn nq_block() -> usize {
    static BLOCK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BLOCK.get_or_init(|| parse_block(std::env::var("APEIRON_NQ_BLOCK").ok().as_deref()))
}

/// [`nq_block`]'s parse, separate so a test can cover every value without the process cache: `0`
/// and `1` are the per-row loop, `2..=NQ_BLOCK_MAX` the block, malformed or absent [`NQ_BLOCK`],
/// and a value above the register budget clamps.
///
/// # Complexity
///
/// `O(1)`.
pub(super) fn parse_block(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(NQ_BLOCK, |n| if n == 0 { 0 } else { n.min(NQ_BLOCK_MAX) })
}

/// `round(dot·s / 2^32)` for one output row: the dense branch of [`NqLinear::project_row`]
/// (`k == 0`, `res_layers == 0`), with the same checked product, rounding term and `i64` result.
/// The pooled wide tile calls it eight times per output row, so it is inlined there instead of
/// keeping the shared entry's sparse and residual loops in the hot loop.
///
/// A dot that fits `i64` takes one 64-bit product and one 64-bit rounding addition; whenever both
/// stay inside `i64` the shifted value is word for word the wide body's, so the narrow arm can
/// only shorten the path, never the domain. Everything else — a dot outside `i64`, a product or a
/// rounding term that leaves it — falls through to the wide body, which is the referee for the
/// whole `i128` domain.
///
/// # Complexity
///
/// `O(1)` checked operations; `O(1)` space.
#[inline]
pub(super) fn project_scaled(dot: i128, s: i64) -> Option<i64> {
    if let Ok(narrow) = i64::try_from(dot) {
        if let Some(low) = narrow.checked_mul(s) {
            if let Some(rounded) = low.checked_add(1_i64 << 31) {
                return Some(rounded >> 32);
            }
        }
    }
    let low = dot.checked_mul(i128::from(s))?;
    i64::try_from(low.checked_add(1_i128 << 31)? >> 32).ok()
}

/// The paired linear of the fused gate/up pipeline: `up` is the second linear, `refused` records
/// a `SwiGLU` refusal, and `carrier` selects the epilogue's arithmetic.
pub(super) struct PairArgs<'a> {
    pub(super) up: &'a NqLinear,
    pub(super) refused: &'a std::sync::atomic::AtomicBool,
    pub(super) carrier: Carrier,
}

/// One pooled linear's whole column pipeline as one pool task: the band's `t` words and their
/// readers, the `V` fold into the band's `z` words and their readers, and the `U` fold into the
/// band's output vectors. The three bands are the task's disjoint pieces of `t`, `z` and `out`,
/// so a task reads and writes only its own columns and the stages of one linear need no barrier
/// between them.
///
/// With [`PairArgs`], the same task also owns the second linear of a fused gate/up pair: the `z`
/// piece is two halves (gate, then up), the `V` stage runs once per half, and the `U` stage folds
/// both rank rows against each output row and writes the `SwiGLU` product, so neither projection's
/// full plane is materialized.
pub(super) struct ColPipeline<'a> {
    pub(super) me: &'a NqLinear,
    pub(super) pair: Option<PairArgs<'a>>,
    pub(super) xs: &'a [&'a [i64]],
    pub(super) reader: Reader,
    pub(super) block: usize,
    pub(super) wide: bool,
    pub(super) cols: usize,
    pub(super) overflow: &'a std::sync::atomic::AtomicBool,
}

impl Task3<i64, i64, Vec<i64>, NqError> for ColPipeline<'_> {
    fn run(
        &self,
        task: usize,
        ts: &mut [i64],
        zs: &mut [i64],
        os: &mut [Vec<i64>],
    ) -> Result<(), NqError> {
        let c0 = task * self.cols;
        let ncols = os.len();
        match &self.pair {
            None => {
                v_stage(
                    self.me,
                    self.xs,
                    self.reader,
                    self.block,
                    self.wide,
                    c0,
                    ts,
                    zs,
                    ncols,
                    self.overflow,
                )?;
                u_stage::<false>(
                    self.me,
                    None,
                    self.overflow,
                    Carrier::Q32,
                    self.xs,
                    self.reader,
                    self.block,
                    self.wide,
                    c0,
                    zs,
                    &[],
                    os,
                    self.overflow,
                );
            }
            Some(pair) => {
                // Each task's `z` piece is whole columns, so its two halves are the gate and up
                // bands. The up pass rebuilds `t` in place: the two `s_pre` vectors differ, so the
                // words cannot be shared, and the gate `V` fold has already consumed its readers.
                let (zg, zu) = zs.split_at_mut(zs.len() / 2);
                v_stage(
                    self.me,
                    self.xs,
                    self.reader,
                    self.block,
                    self.wide,
                    c0,
                    ts,
                    zg,
                    ncols,
                    self.overflow,
                )?;
                v_stage(
                    pair.up,
                    self.xs,
                    self.reader,
                    self.block,
                    self.wide,
                    c0,
                    ts,
                    zu,
                    ncols,
                    self.overflow,
                )?;
                u_stage::<true>(
                    self.me,
                    Some(pair.up),
                    pair.refused,
                    pair.carrier,
                    self.xs,
                    self.reader,
                    self.block,
                    self.wide,
                    c0,
                    zg,
                    zu,
                    os,
                    self.overflow,
                );
            }
        }
        Ok(())
    }
}

/// One linear's `t` build and `V` fold over one task's column band: `t_j = round(s_pre_j·x_j/2^32)`
/// for every column, then `z = s_mid ⊙ (V·t)` with the eight-column tile on whole groups and the
/// pair/per-row loop on the leftover columns. `zs` holds `rank·cols` words and the band's `ncols`
/// columns are written.
///
/// # Complexity
///
/// `O(ncols·(inn + rank·inn))` checked terms; `O(1)` space beyond the caller's `t` and `z`.
#[allow(
    clippy::too_many_arguments,
    reason = "the linear, columns, band, scratch planes and refusal flag are the stage's input"
)]
pub(super) fn v_stage(
    me: &NqLinear,
    xs: &[&[i64]],
    reader: Reader,
    block: usize,
    wide: bool,
    c0: usize,
    ts: &mut [i64],
    zs: &mut [i64],
    ncols: usize,
    overflow: &std::sync::atomic::AtomicBool,
) -> Result<(), NqError> {
    // The `t` stage: `t_j = round(s_pre_j · x_j / 2^32)` for every column of the band, and each
    // column's `V` bound.
    let mut narrow_t: Vec<bool> = vec![false; ncols];
    t_build(xs, &me.s_pre, me.inn, c0, ts, &mut narrow_t)?;
    let t_q = quantized_band(ts, me.inn, reader);
    let mut t_masks = ternary_columns(ts, me.inn, reader);
    let t_stages = build_stages(ts.chunks_exact(me.inn), &narrow_t, &t_q, &mut t_masks);
    // The `V` stage: a block of rank rows folded against each column the task owns, so the
    // column's codes and shift vectors are read once per block rather than once per row. The
    // `mul_q32` epilogue is per `(row, column)` and keeps its order.
    let mut dots = [0i128; NQ_BLOCK_MAX];
    let mut dots2 = [0i128; NQ_BLOCK_MAX];
    let mut dots8 = [0i64; 8];
    // The wide tile: up to eight columns per pass, one factor row at a time, so each column's
    // codes and shift vectors are read once per row and the row's bit expansion is shared by the
    // whole group. A partial group of two or more columns takes the same tile — 2.0x the pair
    // kernel at three columns, 1.5x at two (`the_tile_beats_the_pair_kernel_at_a_verify_width`)
    // — and a single leftover column keeps the pair loop below.
    let mut wide_from = 0usize;
    if wide {
        // Group outer, row inner: a group's readers are assembled once for its rank rows, and
        // a group that refuses leaves the previous groups complete.
        let mut base = 0usize;
        while ncols - base >= 2 {
            let n = (ncols - base).min(NQ_TILE_COLS);
            let Some(group) = Stage::cols(&t_stages[base..base + n], me.inn) else {
                break;
            };
            let mut r = 0usize;
            while r < me.rank {
                let row = &me.v[r * me.v_words..];
                if !group.dot_row(row, &mut dots8) {
                    break;
                }
                let mut c = 0usize;
                while c < n {
                    match mul_q32(dots8[c], me.s_mid[r]) {
                        Some(v) => zs[(base + c) * me.rank + r] = v,
                        None => {
                            overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    c += 1;
                }
                r += 1;
            }
            if r < me.rank {
                break;
            }
            wide_from = base + n;
            base += n;
        }
    }
    let mut r0 = 0usize;
    while r0 < me.rank {
        let rows = block.max(1).min(me.rank - r0);
        let plane = &me.v[r0 * me.v_words..];
        let mut store = |col: usize, ds: &[i128]| {
            for (d, &dot) in ds.iter().enumerate() {
                let r = r0 + d;
                let Some(dot) = i64::try_from(dot).ok() else {
                    overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                    continue;
                };
                match mul_q32(dot, me.s_mid[r]) {
                    Some(v) => zs[col * me.rank + r] = v,
                    None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                }
            }
        };
        let mut cc = wide_from;
        while cc < ncols {
            if cc + 1 < ncols
                && t_stages[cc].dot_rows2(
                    &t_stages[cc + 1],
                    plane,
                    me.v_words,
                    rows,
                    me.inn,
                    &mut dots[..rows],
                    &mut dots2[..rows],
                )
            {
                store(cc, &dots[..rows]);
                store(cc + 1, &dots2[..rows]);
                cc += 2;
            } else {
                t_stages[cc].dot_rows(plane, me.v_words, rows, me.inn, &mut dots[..rows]);
                store(cc, &dots[..rows]);
                cc += 1;
            }
        }
        r0 += rows;
    }
    Ok(())
}

/// One linear's `U` fold over one task's column band, with an optional paired gate/up `SwiGLU`
/// epilogue: the band's `z` and `x` readers, then the `z` sign dots into each column's output
/// vector. `zg` holds `rank·cols` words and `hs` the band's columns; only the band's `ncols`
/// columns are read and written. With `PAIRED`, `up`/`zu` hold the second linear and the same row
/// loop folds both linears' rows and writes `SwiGLU(gate, up)` once, so neither projection's full
/// plane is materialized; without it the loop writes the one linear's words. The const parameter
/// specializes the one source loop, so neither arm carries the other's branch.
///
/// A refusal records into `overflow` (a projection product) or `refused` (the epilogue) and may
/// leave the affected words unwritten; a paired caller discards the whole result and reruns the
/// separate path, so no partial word is observed.
///
/// # Complexity
///
/// `O(out·(rank_g + rank_u)·ncols + ncols·(inn + rank_g + rank_u))` terms with `PAIRED` (the
/// second rank is zero without it); `O(1)` space beyond the caller's planes and reader buffers.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "the linear pair, columns, band, scratch planes and refusal flags are the stage's \
              input; the four reader buffers are its gate/up × z/x axes and are named for those \
              axes"
)]
pub(super) fn u_stage<const PAIRED: bool>(
    gate: &NqLinear,
    up: Option<&NqLinear>,
    refused: &std::sync::atomic::AtomicBool,
    carrier: Carrier,
    xs: &[&[i64]],
    reader: Reader,
    block: usize,
    wide: bool,
    c0: usize,
    zg: &[i64],
    zu: &[i64],
    hs: &mut [Vec<i64>],
    overflow: &std::sync::atomic::AtomicBool,
) {
    let ncols = hs.len();
    let band = &xs[c0..c0 + ncols];
    let mut g_z_q: Vec<Option<QuantAct>> = Vec::new();
    let mut g_x_q: Vec<Option<QuantAct>> = Vec::new();
    let (gz, gx) = u_readers(gate, band, zg, reader, &mut g_z_q, &mut g_x_q);
    let mut u_z_q: Vec<Option<QuantAct>> = Vec::new();
    let mut u_x_q: Vec<Option<QuantAct>> = Vec::new();
    let (uz, ux) = if PAIRED {
        u_readers(
            up.expect("a paired stage has its second linear"),
            band,
            zu,
            reader,
            &mut u_z_q,
            &mut u_x_q,
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut gdots = [0i128; NQ_BLOCK_MAX];
    let mut gdots2 = [0i128; NQ_BLOCK_MAX];
    let mut udots = [0i128; NQ_BLOCK_MAX];
    let mut udots2 = [0i128; NQ_BLOCK_MAX];
    let mut g8 = [0i64; 8];
    let mut u8 = [0i64; 8];

    // The `U` stage writes each column's `out` words straight into that column's `Vec`, in the
    // same order the flat buffer took them, so the readout needs no copy.
    for col in hs.iter_mut() {
        col.resize(gate.out, 0);
    }
    // A linear with no salient column and no residual layer has no per-row correction, so the
    // wide loop hoists that test and the row's scale out of the eight-column inner loop and
    // takes [`project_scaled`] directly; the general arm keeps [`NqLinear::project_row`],
    // which is the same arithmetic.
    let gdense = gate.k == 0 && gate.res_layers == 0;
    let udense = up.is_some_and(|u| u.k == 0 && u.res_layers == 0);
    // As in the `V` stage: up to eight columns per pass, a partial group of two or more on the
    // same tile, and a single leftover column in the block's pair loop below.
    let mut wide_from = 0usize;
    if wide {
        // As in the `V` stage: a group's readers are assembled once for its `out` rows, and the
        // pair's two group readers are assembled together so one row loop folds both.
        let mut base = 0usize;
        while ncols - base >= 2 {
            let n = (ncols - base).min(NQ_TILE_COLS);
            let Some(gcols) = Stage::cols(&gz[base..base + n], gate.rank) else {
                break;
            };
            let ucols = if PAIRED {
                let u = up.expect("a paired stage has its second linear");
                match Stage::cols(&uz[base..base + n], u.rank) {
                    Some(cols) => Some(cols),
                    None => break,
                }
            } else {
                None
            };
            let mut i = 0usize;
            while i < gate.out {
                if !gcols.dot_row(&gate.u[i * gate.u_words..], &mut g8) {
                    break;
                }
                if PAIRED {
                    let u = up.expect("a paired stage has its second linear");
                    let cols = ucols.as_ref().expect("the paired group has its readers");
                    if !cols.dot_row(&u.u[i * u.u_words..], &mut u8) {
                        break;
                    }
                }
                let mut gv = [0i64; 8];
                let mut uv = [0i64; 8];
                let mut full = true;
                let mut c = 0usize;
                while c < n {
                    let gdot = i128::from(g8[c]);
                    let gval = if gdense {
                        project_scaled(gdot, gate.s_post[i])
                    } else {
                        gate.project_row(i, gdot, &gx[base + c])
                    };
                    if let Some(v) = gval {
                        gv[c] = v;
                    } else {
                        overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        full = false;
                    }
                    c += 1;
                }
                if PAIRED {
                    let u = up.expect("a paired stage has its second linear");
                    let mut c = 0usize;
                    while c < n {
                        let udot = i128::from(u8[c]);
                        let uval = if udense {
                            project_scaled(udot, u.s_post[i])
                        } else {
                            u.project_row(i, udot, &ux[base + c])
                        };
                        if let Some(v) = uval {
                            uv[c] = v;
                        } else {
                            overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                            full = false;
                        }
                        c += 1;
                    }
                }
                if full {
                    let mut word = gv;
                    if PAIRED {
                        let mut hv = [0i64; 8];
                        if swiglu_lanes8(&gv, &uv, &mut hv, carrier).is_ok() {
                            word = hv;
                        } else {
                            refused.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    }
                    let mut c = 0usize;
                    while c < n {
                        hs[base + c][i] = word[c];
                        c += 1;
                    }
                }
                i += 1;
            }
            if i < gate.out {
                break;
            }
            wide_from = base + n;
            base += n;
        }
    }
    let mut i0 = 0usize;
    while i0 < gate.out {
        let rows = block.max(1).min(gate.out - i0);
        let gplane = &gate.u[i0 * gate.u_words..];
        let uplane = if PAIRED {
            up.map(|u| &u.u[i0 * u.u_words..])
        } else {
            None
        };
        let mut store = |col: usize, gds: &[i128], uds: &[i128]| {
            for d in 0..rows {
                let i = i0 + d;
                let gdot = gds[d];
                let gval = if gdense {
                    project_scaled(gdot, gate.s_post[i])
                } else {
                    gate.project_row(i, gdot, &gx[col])
                };
                if PAIRED {
                    let u = up.expect("a paired stage has its second linear");
                    let uval = if udense {
                        project_scaled(uds[d], u.s_post[i])
                    } else {
                        u.project_row(i, uds[d], &ux[col])
                    };
                    match (gval, uval) {
                        (Some(a), Some(b)) => match swiglu_one_carrier(a, b, carrier) {
                            Ok(v) => hs[col][i] = v,
                            Err(_) => refused.store(true, std::sync::atomic::Ordering::Relaxed),
                        },
                        _ => {
                            overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                } else {
                    match gval {
                        Some(v) => hs[col][i] = v,
                        None => {
                            overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
        };
        let mut cc = wide_from;
        while cc < ncols {
            let paired = cc + 1 < ncols
                && gz[cc].dot_rows2(
                    &gz[cc + 1],
                    gplane,
                    gate.u_words,
                    rows,
                    gate.rank,
                    &mut gdots[..rows],
                    &mut gdots2[..rows],
                )
                && if PAIRED {
                    let u = up.expect("a paired stage has its second linear");
                    uz[cc].dot_rows2(
                        &uz[cc + 1],
                        uplane.expect("a paired stage has its plane"),
                        u.u_words,
                        rows,
                        u.rank,
                        &mut udots[..rows],
                        &mut udots2[..rows],
                    )
                } else {
                    true
                };
            if paired {
                store(cc, &gdots[..rows], &udots[..rows]);
                store(cc + 1, &gdots2[..rows], &udots2[..rows]);
                cc += 2;
            } else {
                gz[cc].dot_rows(gplane, gate.u_words, rows, gate.rank, &mut gdots[..rows]);
                if PAIRED {
                    let u = up.expect("a paired stage has its second linear");
                    uz[cc].dot_rows(
                        uplane.expect("a paired stage has its plane"),
                        u.u_words,
                        rows,
                        u.rank,
                        &mut udots[..rows],
                    );
                }
                store(cc, &gdots[..rows], &udots[..rows]);
                cc += 1;
            }
        }
        i0 += rows;
    }
}

/// The `z` and `x` readers one linear's `U` stage reads, per column of the band. `zs` is the
/// band's `rank·ncols` words; `z_q` and `x_q` are the caller's buffers and outlive the returned
/// stages, which borrow them. A column's `z` reader takes the Q8 or ternary form when the mode's
/// quantizer admits it, and its exact planes only under a residual layer that reads them, exactly
/// as the single-linear stage built them.
///
/// # Complexity
///
/// `O(ncols·(rank + inn))` time and space for the readers.
pub(super) fn u_readers<'a>(
    me: &NqLinear,
    xs: &'a [&'a [i64]],
    zs: &'a [i64],
    reader: Reader,
    z_q: &'a mut Vec<Option<QuantAct>>,
    x_q: &'a mut Vec<Option<QuantAct>>,
) -> (Vec<Stage<'a>>, Vec<Stage<'a>>) {
    let ncols = xs.len();
    let zs = &zs[..ncols * me.rank];
    *z_q = quantized_band(zs, me.rank, reader);
    // The `U` stage's per-column bound: `rank·max|z|` decides the narrow source. The quantizer's
    // group scale is the least power of two covering `absmax/127`, so `127·max S` bounds `max|z|`
    // and the admission costs `O(blocks)` instead of a second pass over every word; a column whose
    // quantization refused has no scales and keeps the exact scan.
    let mut narrow_z: Vec<bool> = vec![false; ncols];
    for (c, slot) in narrow_z.iter_mut().enumerate() {
        let bound = if let Some(q) = &z_q[c] {
            scale_bound(q)
        } else {
            let col = &zs[c * me.rank..(c + 1) * me.rank];
            col.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0)
        };
        *slot = u128::from(bound).saturating_mul(me.rank as u128) <= i64::MAX as u128;
    }
    let mut z_masks = ternary_columns(zs, me.rank, reader);
    let z_stages = build_stages(
        zs.chunks_exact(me.rank),
        &narrow_z,
        z_q.as_slice(),
        &mut z_masks,
    );
    // The dense residual reads `x`; a pack without a residual layer skips that stage. The sparse
    // correction indexes `x` directly and needs no reader at all.
    let residual = me.res_layers > 0;
    *x_q = quantized_slices(xs, reader, residual);
    let x_stages = x_stages(me, xs, x_q.as_slice(), reader);
    (z_stages, x_stages)
}

/// The `x` readers one linear's `U` epilogue reads, from the input quantization the caller already
/// holds. The narrow bound is `inn·max|x| ≤ i64::MAX`, taken from the quantizer's scale when it
/// admitted the column and from the exact scan otherwise; a pack without a dense residual layer
/// reads no `x` and keeps every column exact-empty.
///
/// # Complexity
///
/// `O(ncols·inn)` time and space for the readers.
pub(super) fn x_stages<'a>(
    me: &NqLinear,
    xs: &'a [&'a [i64]],
    x_q: &'a [Option<QuantAct>],
    reader: Reader,
) -> Vec<Stage<'a>> {
    let residual = me.res_layers > 0;
    let mut narrow_x: Vec<bool> = vec![false; xs.len()];
    if residual {
        for (c, x) in xs.iter().enumerate() {
            let max_abs_x = if let Some(q) = &x_q[c] {
                scale_bound(q)
            } else {
                x.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0)
            };
            let bound = u128::from(max_abs_x).saturating_mul(me.inn as u128);
            narrow_x[c] = bound <= i64::MAX as u128;
        }
    }
    let mut x_masks = ternary_slices(xs, reader, residual);
    build_stages(xs.iter().copied(), &narrow_x, x_q, &mut x_masks)
}

/// The largest magnitude a quantized column's words can hold, from its block scales: the
/// quantizer's `S_b` is the least power of two covering `absmax_b/127`, so `127·max S_b` bounds
/// every word of the column and is at most twice its true maximum. An over-estimate can only send
/// the column to the exact reader, which is the same arithmetic, so the bound is safe to admit
/// with; it costs `O(blocks)` where the exact maximum costs a pass over the column.
///
/// # Complexity
///
/// `O(blocks)`.
pub(super) fn scale_bound(q: &QuantAct) -> u64 {
    q.scales()
        .iter()
        .map(|s| s.unsigned_abs())
        .max()
        .unwrap_or(0)
        .saturating_mul(127)
}

/// The `t` stage over one task's band: `t_j = round(s_pre_j·x_j / 2^32)` for column `c0 + c`, and
/// the `inn·max|t| ≤ i64::MAX` bound its `V` stage reads. Each column is written by the task that
/// later folds it, with the per-word checked product and one rounding.
///
/// # Complexity
///
/// `O(narrow.len() · inn)` checked products; `O(1)` space beyond the caller's buffers.
pub(super) fn t_build(
    xs: &[&[i64]],
    s_pre: &[i64],
    inn: usize,
    c0: usize,
    ts: &mut [i64],
    narrow: &mut [bool],
) -> Result<(), NqError> {
    for (c, slot) in narrow.iter_mut().enumerate() {
        let x = xs[c0 + c];
        let at = c * inn;
        let mut max_abs_t = 0u64;
        for j in 0..inn {
            let v = mul_q32(x[j], s_pre[j]).ok_or(NqError::Overflow)?;
            max_abs_t = max_abs_t.max(v.unsigned_abs());
            ts[at + j] = v;
        }
        let bound = u128::from(max_abs_t).saturating_mul(inn as u128);
        *slot = bound <= i64::MAX as u128;
    }
    Ok(())
}

/// The Q8 reader over `flat`'s columns of `n` words each, or one empty slot per column under a
/// reader that does not quantize. The caller passes one task's column band, so the quantization
/// runs on the participant that reads the band instead of on the dispatching thread.
///
/// # Complexity
///
/// `O(k·n)` time and space in the column count `k` and width `n`.
pub(super) fn quantized_band(flat: &[i64], n: usize, reader: Reader) -> Vec<Option<QuantAct>> {
    if reader == Reader::Q8 {
        flat.chunks_exact(n).map(nq_act).collect()
    } else {
        (0..flat.len() / n).map(|_| None).collect()
    }
}

/// The ternary reader over `flat`'s columns of `n` words each, or one empty slot per column under
/// a reader that does not quantize.
///
/// # Complexity
///
/// `O(k·n)` time and `O(k·n/64)` space.
pub(super) fn ternary_columns(flat: &[i64], n: usize, reader: Reader) -> Vec<Option<TernaryTerms>> {
    if reader == Reader::Ternary {
        flat.chunks_exact(n).map(TernaryTerms::new).collect()
    } else {
        (0..flat.len() / n).map(|_| None).collect()
    }
}

/// The Q8 reader over separate column slices, or one empty slot per column when the reader does
/// not quantize or the caller has no residual layer to read.
///
/// # Complexity
///
/// `O(k·n)` time and space.
pub(super) fn quantized_slices(
    xs: &[&[i64]],
    reader: Reader,
    residual: bool,
) -> Vec<Option<QuantAct>> {
    if reader == Reader::Q8 && residual {
        xs.iter().map(|x| nq_act(x)).collect()
    } else {
        (0..xs.len()).map(|_| None).collect()
    }
}

/// The ternary reader over separate column slices, or one empty slot per column when the reader
/// does not quantize or the caller has no residual layer to read.
///
/// # Complexity
///
/// `O(k·n)` time and `O(k·n/64)` space.
pub(super) fn ternary_slices(
    xs: &[&[i64]],
    reader: Reader,
    residual: bool,
) -> Vec<Option<TernaryTerms>> {
    if reader == Reader::Ternary && residual {
        xs.iter().map(|x| TernaryTerms::new(x)).collect()
    } else {
        (0..xs.len()).map(|_| None).collect()
    }
}

/// The readers of a column group: one [`Stage`] per column, its Q8 codes built from `quant`, its
/// ternary masks taken from `masks`, and its exact planes when no block reader applies and the
/// column's narrow bound holds. The slices `quant` and `masks` are indexed by column and are
/// consumed column by column, so the caller keeps owning the quantized words.
///
/// # Complexity
///
/// `O(k·n)` time for the codes, which is the only reader built here; `O(k·n)` space.
pub(super) fn build_stages<'a>(
    cols: impl Iterator<Item = &'a [i64]>,
    narrow: &[bool],
    quant: &'a [Option<QuantAct>],
    masks: &mut [Option<TernaryTerms>],
) -> Vec<Stage<'a>> {
    let mut codes: Vec<Option<CodeTerms<'a>>> = quant
        .iter()
        .map(|q| q.as_ref().and_then(CodeTerms::new))
        .collect();
    let mut stages = Vec::with_capacity(narrow.len());
    for (c, wide) in cols.enumerate() {
        let code = codes[c].take();
        let ternary = masks[c].take();
        let terms = (code.is_none() && ternary.is_none() && narrow[c]).then(|| Terms::new(wide));
        stages.push(Stage {
            wide,
            terms,
            codes: code,
            ternary,
        });
    }
    stages
}
