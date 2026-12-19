//! The `NanoQuant` sign-rank product in Q32.32:
//! `y = s_post ⊙ U (s_mid ⊙ (V (s_pre ⊙ x))) + Σ_j salient[·, j]·x[idx[j]] + Σ_l s_res_l ⊙ (sign_l x)`.
//!
//! [`NqLinear::project`] is the CPU kernel the packed linears run. `x`, `t = s_pre ⊙ x`, `z = V t`
//! and `y` are fixed-point vectors; `U`, `V` and every residual plane are sign matrices stored as
//! bits, so each product is a sum of add/subtracts and never a multiply. The only rounding is the
//! documented Q32.32 epilogues: one [`mul_q32`] per pre-scaled activation, one per mid-scaled
//! rank, and one on the sum of the post-scaled output, the sparse correction and every dense
//! residual. A factor or output that leaves `i64` refuses with [`NqError::Overflow`].
//!
//! **Accumulator width.** A sum of `n` terms each at most `max` in magnitude is at most `n·max`,
//! checked before the pass. When that bound fits `i64` (every real activation), the sums run in
//! `i64`; otherwise the same sign-dot source runs in `i128` so cancellation still decides the
//! result instead of a conservative refusal. The bound is a guard, not a second kernel.
//!
//! **One face.** This is not a second forward and not a dtype-specific copy: the one dispatch
//! point `Engine::step_proj_sched` selects it for a tensor the pack replaces, exactly as it
//! selects the payload kernels for a stored tensor. A fitted tensor has no GGUF row, so the kernel
//! mode chooses the activation reader over the factors: the exact Q32.32 words
//! ([`NqLinear::project`]), the Q8 block codes ([`NqLinear::project_q8`]) or the ternary block masks
//! ([`NqLinear::project_ternary`]), the same quantized activation contract the stored rows read. The
//! pack reader decodes the
//! three scale vectors and every residual row scale once ([`PackedLinear`], `bf16_to_fixed`) and
//! the sparse correction with the `f16_to_fixed` the other `F16` rows use.
//!
//! **Bit convention.** Bit `1` in `U`/`V` is `+1`, bit `0` is `-1` (the exporter's convention; the
//! dense reference words of `nq-ref7` reproduce with it). The trailing bits of the last word are
//! padding and are ignored. [`sign_dot!`] maps bit `1` to `-t`; `U` and `V` are always read as a
//! product, so the shared inversion cancels, while a residual plane is read once and its dot is
//! negated.
//!
//! **Parallelism.** One pooled linear is one dispatch: a task owns up to a band of columns, the
//! band rounded up to a multiple of eight when it holds a group, and runs that band's whole
//! pipeline — the `t` build, `t` quantization, the `z` bound and quantization, the residual
//! readers and the `U` fold — before the pass's barrier, so no per-column work is left on the
//! calling thread between stages. Within a fold the task keeps a group's eight readers assembled
//! for the rank rows and decodes each weight word once for the eight dots; the leftover columns
//! take the pair loop, each column keeping its own codes, shift vectors and `e_min`. The
//! residual's `x` reader is built by the same task that reads it and is absent with no residual.
//!
//! **Cost.** One projection is `O(rank·inn + out·rank + res_layers·out·inn)` additions,
//! `O(out · inn)` weights replaced, `O(rank)` scratch for `z`, `O(inn)` for `t` and `O(out)`
//! output.

#![allow(
    clippy::many_single_char_names,
    reason = "`x`, `t`, `z`, `y`, `U`, `V` are the derivation's names; the section counters are short"
)]

use crate::engine::chart::pool::{for_chunks3, Pool};
use crate::engine::mixer::Carrier;
use crate::engine::num::dequant::{bf16_to_fixed, f16_to_fixed};
use crate::engine::num::value::mul_q32;
use crate::format::nq::{PackedLinear, Plane};

/// A refused sign-rank product or factor decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NqError {
    /// The activation width is not the linear's input width.
    Shape {
        /// Activation length.
        x: usize,
        /// Input width.
        n_in: usize,
    },
    /// A packed factor's field lengths disagree with its dimensions.
    Packed {
        /// Which field.
        field: &'static str,
        /// Length found.
        have: usize,
        /// Length the dimensions require.
        expected: usize,
    },
    /// A 16-bit scale (bfloat16 or binary16) is not finite or leaves the Q32.32 grid.
    Scale {
        /// The raw binary16 bit pattern.
        bits: u16,
    },
    /// A salient index is outside the input width or repeats an earlier index.
    SalientIndex {
        /// Index found.
        index: usize,
        /// Input width.
        inn: usize,
    },
    /// A checked fixed-point product, sum or narrowing left its range.
    Overflow,
}

impl core::fmt::Display for NqError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            NqError::Shape { x, n_in } => {
                write!(f, "nq projection: activation {x}, want {n_in}")
            }
            NqError::Packed {
                field,
                have,
                expected,
            } => write!(f, "nq factor: {field} has {have}, want {expected}"),
            NqError::Scale { bits } => write!(f, "nq scale bits {bits:#06x}"),
            NqError::SalientIndex { index, inn } => {
                write!(f, "nq salient index {index} outside {inn}")
            }
            NqError::Overflow => write!(f, "nq projection: fixed-point overflow"),
        }
    }
}

impl std::error::Error for NqError {}

#[path = "nq/code.rs"]
mod code;
#[path = "nq/dot.rs"]
mod dot;
#[path = "nq/ffn_fused.rs"]
mod ffn_fused;
#[path = "nq/lut.rs"]
mod lut;
#[path = "nq/pooled.rs"]
mod pooled;
#[path = "nq/prologue.rs"]
mod prologue;
#[cfg(test)]
#[path = "nq/tests.rs"]
mod tests;
#[path = "nq/tile.rs"]
mod tile;

use code::{nq_act, CodeTerms, ColRef, NQ_BLOCK_MAX, NQ_ROW_BLOCK, NQ_TILE_COLS};
use dot::{checked_shape, sign_dot, Terms, TernaryTerms};
use lut::{repack_enabled, RepackedPlane, NQ_LUT_ROWS};
use pooled::{nq_block, nq_cols, project_scaled, ColPipeline, PairArgs};
use prologue::{aligned_chunk, project_q8_fast, project_qkv_shared_q8_fast};

/// One stage's activation in the forms [`NqLinear::project_with`] reads: the exact Q32.32 words,
/// their four-plane reader when the narrow bound holds, and the Q8 or ternary block reader when
/// the mode and its bounds admit it.
struct Stage<'a> {
    /// The exact activation, the wide `i128` source's input.
    wide: &'a [i64],
    /// The four-plane source, present when the narrow bound holds, a block reader is absent and a
    /// residual layer reads this stage (the only reader besides the block readers).
    terms: Option<Terms<'a>>,
    /// The Q8 reader, present under [`Reader::Q8`] when its bounds hold.
    codes: Option<CodeTerms<'a>>,
    /// The ternary reader, present under [`Reader::Ternary`] when its quantizer admits the
    /// activation.
    ternary: Option<TernaryTerms>,
}

impl Stage<'_> {
    /// The stage's sign dot over `words`: the ternary reader when present and in range, else the
    /// Q8 reader when present and in range, else the exact plane source, else the wide scalar
    /// source. Each fast form is exact over its own domain: the Q8 form is the quantized sign dot
    /// `Σ x̂ − 2·selected`, the ternary form the trit dot of [`TernaryTerms::dot`].
    fn dot(&self, words: &[u32], len: usize) -> i128 {
        if let Some(ternary) = &self.ternary {
            if let Some(dot) = ternary.dot(words, len) {
                return dot;
            }
        }
        if let Some(codes) = &self.codes {
            if let Some(selected) = codes.selected(words, len) {
                return i128::from(codes.sum) - 2 * i128::from(selected);
            }
        }
        if let Some(terms) = &self.terms {
            i128::from(terms.dot(words, len))
        } else {
            sign_dot!(self.wide, words, len, i128)
        }
    }

    /// Thirty-two sign dots over one contiguous repacked T-MAC panel (`blocks * 128` bytes),
    /// returning `true` when served by the AVX2 nibble-LUT kernel.
    fn dot_repacked_32(&self, panel: &[u8], len: usize, out: &mut [i128]) -> bool {
        if self.ternary.is_none() && out.len() >= NQ_LUT_ROWS {
            if let Some(codes) = &self.codes {
                let mut selected = [0i64; NQ_LUT_ROWS];
                if codes.selected_repacked_32(panel, len, &mut selected) {
                    let sum = i128::from(codes.sum);
                    for (slot, &sel) in out.iter_mut().take(NQ_LUT_ROWS).zip(&selected) {
                        *slot = sum - 2 * i128::from(sel);
                    }
                    return true;
                }
            }
        }
        false
    }

    /// Sixty-four sign dots over two contiguous repacked T-MAC panels (`2 * blocks * 128` bytes),
    /// returning `true` when served by the AVX2 nibble-LUT pair kernel.
    fn dot_repacked_64(&self, panels: &[u8], len: usize, out: &mut [i128]) -> bool {
        if self.ternary.is_none() && out.len() >= 2 * NQ_LUT_ROWS {
            if let Some(codes) = &self.codes {
                let mut selected = [0i64; 2 * NQ_LUT_ROWS];
                if codes.selected_repacked_64(panels, len, &mut selected) {
                    let sum = i128::from(codes.sum);
                    for (slot, &sel) in out.iter_mut().take(2 * NQ_LUT_ROWS).zip(&selected) {
                        *slot = sum - 2 * i128::from(sel);
                    }
                    return true;
                }
            }
        }
        false
    }

    /// Dot up to 64 rows starting at `row_at`: the panel-pair kernel when `row_at` is 64-aligned,
    /// `rem >= 64` and `repacked` holds the pair, else one 32-row panel, else up to
    /// [`NQ_ROW_BLOCK`] rows on `words`. Returns the number of rows written to `out`.
    #[allow(
        clippy::too_many_arguments,
        reason = "repacked panel, un-repacked fallback slice, geometry and output buffer"
    )]
    fn dot_tile(
        &self,
        repacked: &RepackedPlane,
        words: &[u32],
        stride: usize,
        row_at: usize,
        rem: usize,
        len: usize,
        out: &mut [i128],
    ) -> usize {
        if row_at.is_multiple_of(2 * NQ_LUT_ROWS) && rem >= 2 * NQ_LUT_ROWS {
            if let Some(pair) = repacked.panel_pair(row_at / (2 * NQ_LUT_ROWS)) {
                if self.dot_repacked_64(pair, len, out) {
                    return 2 * NQ_LUT_ROWS;
                }
            }
        }
        if row_at.is_multiple_of(NQ_LUT_ROWS) && rem >= NQ_LUT_ROWS {
            if let Some(panel) = repacked.panel(row_at / NQ_LUT_ROWS) {
                if self.dot_repacked_32(panel, len, &mut out[..NQ_LUT_ROWS]) {
                    return NQ_LUT_ROWS;
                }
            }
        }
        let rows = NQ_ROW_BLOCK.min(rem);
        self.dot_rows(
            &words[row_at * stride..],
            stride,
            rows,
            len,
            &mut out[..rows],
        );
        rows
    }

    /// The sign dots of `rows` factor rows against this stage, row `r` reading
    /// `words[r·stride..]`; the Q8 reader folds the whole row block against one read of its codes,
    /// and every other reader takes [`Stage::dot`] row by row, which is the same arithmetic in the
    /// same order.
    ///
    /// # Complexity
    ///
    /// `O(rows·len)` terms. The blocked Q8 source reads `len/32` code and shift words per block
    /// rather than per row; every other reader reads `rows·len/32` words, as its per-row entry
    /// does. `O(rows)` space.
    fn dot_rows(&self, words: &[u32], stride: usize, rows: usize, len: usize, out: &mut [i128]) {
        if rows > 1 && rows <= NQ_ROW_BLOCK && self.ternary.is_none() {
            if let Some(codes) = &self.codes {
                let mut selected = [0i64; NQ_ROW_BLOCK];
                if codes.selected_rows(words, stride, rows, len, &mut selected[..rows]) {
                    for (slot, &sel) in out.iter_mut().take(rows).zip(&selected[..rows]) {
                        *slot = i128::from(codes.sum) - 2 * i128::from(sel);
                    }
                    return;
                }
            }
        }
        for r in 0..rows {
            out[r] = self.dot(&words[r * stride..(r + 1) * stride], len);
        }
    }

    /// The sign dots of `rows` rows against **two** stages at once: the shared weight read and
    /// bit expansion of [`CodeTerms::selected_rows2`]. `true` when both stages are Q8 readers
    /// that served every row; `false` when the caller must take [`Stage::dot_rows`] per stage,
    /// which is the same arithmetic.
    ///
    /// # Complexity
    ///
    /// `O(rows·len)` terms for the pair; `O(1)` space beyond the two outputs.
    #[allow(
        clippy::too_many_arguments,
        reason = "two stages' readers and outputs; the arguments are the pair's input"
    )]
    fn dot_rows2(
        &self,
        other: &Self,
        words: &[u32],
        stride: usize,
        rows: usize,
        len: usize,
        out_a: &mut [i128],
        out_b: &mut [i128],
    ) -> bool {
        if !(2..=NQ_BLOCK_MAX).contains(&rows)
            || out_a.len() < rows
            || out_b.len() < rows
            || self.ternary.is_some()
            || other.ternary.is_some()
        {
            return false;
        }
        let (Some(a), Some(b)) = (self.codes.as_ref(), other.codes.as_ref()) else {
            return false;
        };
        let mut sel_a = [0i64; NQ_BLOCK_MAX];
        let mut sel_b = [0i64; NQ_BLOCK_MAX];
        if !a.selected_rows2(
            b,
            words,
            stride,
            rows,
            len,
            &mut sel_a[..rows],
            &mut sel_b[..rows],
        ) {
            return false;
        }
        for i in 0..rows {
            out_a[i] = i128::from(a.sum) - 2 * i128::from(sel_a[i]);
            out_b[i] = i128::from(b.sum) - 2 * i128::from(sel_b[i]);
        }
        true
    }

    /// Assemble the wide tile's eight readers once per column group: the stages, the views and
    /// the dequantized totals are group properties, and rebuilding them for every output row was
    /// 10.3% of the `apeiron-q8act` worker's instruction stream on the box at width 8, block 256
    /// (`bench/cpu/1795573862-prefill-block-and-group.md`). `None` when a stage is not a Q8
    /// reader; the caller then keeps its pair loop, which is the same arithmetic. The assembly
    /// copies views and checks each reader's length and block bounds once; the admitted `len` is
    /// stored on the group, so [`StageCols::dot_row`] cannot be called with a length the columns
    /// were not checked against.
    ///
    /// # Complexity
    ///
    /// `O(1)`: eight view reads and no work in `len`.
    fn cols(stages: &[Self], len: usize) -> Option<StageCols<'_>> {
        let n = stages.len();
        if n == 0 || n > 8 {
            return None;
        }
        let blocks = len.div_ceil(32);
        let mut cols = [ColRef {
            codes: &[],
            scales: &[],
            shift_vecs: &[],
            e_min: 0,
            vector: false,
            group: 1,
            sum: 0,
        }; 8];
        let mut c = 0usize;
        while c < n {
            let Some(codes) = &stages[c].codes else {
                return None;
            };
            let col = codes.col_ref();
            if col.codes.len() < blocks.saturating_mul(32)
                || col.shift_vecs.len() < blocks
                || col.scales.len() < blocks
            {
                return None;
            }
            cols[c] = col;
            c += 1;
        }
        while c < 8 {
            cols[c] = cols[0];
            c += 1;
        }
        Some(StageCols { cols, n, len })
    }
}

/// Eight adjacent activation readers of the wide tile, assembled once for all of a column
/// group's output rows; see [`Stage::cols`].
struct StageCols<'a> {
    cols: [ColRef<'a>; 8],
    /// Live columns: `cols[..n]`, the rest mirror column 0 and are never read.
    n: usize,
    len: usize,
}

impl StageCols<'_> {
    /// The sign dots of one factor row's `words` against the group's eight columns, one bit
    /// expansion of each 32-term block shared by all of them. `false` leaves `out` partially
    /// written, and the caller keeps its two-column or per-row loop, which is the same
    /// arithmetic.
    ///
    /// Each column's `sum - 2·selected` is formed in the narrow word inside the kernel, where the
    /// fold already holds both terms: a subtraction that would leave `i64` returns `false`, so the
    /// caller's exact loop forms the same value in `i128` rather than this loop wrapping one.
    ///
    /// # Complexity
    ///
    /// `O(8·len)` terms with one word expansion per 32 terms; `O(1)` space beyond `out`.
    fn dot_row(&self, words: &[u32], out: &mut [i64; 8]) -> bool {
        CodeTerms::selected_row_cols_ready(&self.cols, self.n, words, self.len, out)
    }
}

/// The activation reader a projection runs: the exact Q32.32 words, the Q8 block codes, or the
/// ternary block masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reader {
    /// The exact words through [`Terms`].
    Exact,
    /// Int8 block codes through [`CodeTerms`].
    Q8,
    /// Ternary trit masks through [`TernaryTerms`].
    Ternary,
}

/// The activation reader a [`crate::engine::KernelMode`] selects over a fitted linear, matching
/// the reader each single-linear pooled entry passes.
///
/// # Complexity
///
/// `O(1)`.
fn reader_for(mode: crate::engine::KernelMode) -> Reader {
    match mode {
        crate::engine::KernelMode::Exact => Reader::Exact,
        crate::engine::KernelMode::Q8Act => Reader::Q8,
        crate::engine::KernelMode::Ternary => Reader::Ternary,
    }
}

/// The pooled projection's two scratch planes, retained on the calling thread across calls: `t`
/// holds one call's `k · inn` pre-scaled activation words and `z` its `k · rank` intermediate
/// column words. Both are written in full by the stage that owns them before any later stage reads
/// them, so a retained plane needs no zeroing; a call extends a plane only when its shape is larger
/// than every earlier call's.
///
/// The allocation this replaces was three fresh `vec![0; …]` planes per linear, the third of them
/// a flat output that was then copied column by column into the returned vectors, all on the
/// dispatching thread while every pool worker spun. The retained planes remove the per-call
/// allocation of `t` and `z`; the in-place `U` stage removes the flat output and its copy.
struct Planes {
    t: Vec<i64>,
    z: Vec<i64>,
}

/// The largest single plane [`PLANES`] retains, in `i64` words (32 MiB). A larger shape takes
/// [`NqLinear::project_pooled_shape`]'s allocating path, so the retained set stays bounded: the
/// 0.6B
/// pack's widest plane (`down`, 1,024 columns × 3,072 inputs) is 24 MiB and fits, while the 7B
/// pack's `down` plane at the same band is 148 MiB (155 MB) and is refused rather than kept
/// resident.
const PLANE_CAP: usize = 4 << 20;

thread_local! {
    /// The calling thread's retained planes; see [`Planes`]. A borrow spans one
    /// [`NqLinear::project_pooled_shape`] call, which never nests on a thread.
    static PLANES: std::cell::RefCell<Planes> = const {
        std::cell::RefCell::new(Planes {
            t: Vec::new(),
            z: Vec::new(),
        })
    };
}

/// Extend `v` to `len` words, reserving exactly the shortfall first so the capacity does not
/// double past `len`.
fn grow_to(v: &mut Vec<i64>, len: usize) {
    if v.len() < len {
        v.reserve_exact(len - v.len());
        v.resize(len, 0);
    }
}

impl Planes {
    /// The two planes, each exactly `t_len` and `z_len` words. Grows a plane only when the call
    /// needs more words than the retained length; the caller writes every word of both before
    /// reading one, so the retained contents are dead. The growth reserves the exact shortfall
    /// before extending, so a doubling `resize` cannot leave a plane's capacity above the length
    /// this call asked for and the retention bound stays the cap, not twice it.
    ///
    /// # Complexity
    ///
    /// `O(1)` when both planes already cover the call, `O(words grown)` otherwise.
    fn cover(&mut self, t_len: usize, z_len: usize) -> (&mut [i64], &mut [i64]) {
        let Self { t, z } = self;
        grow_to(t, t_len);
        grow_to(z, z_len);
        (&mut t[..t_len], &mut z[..z_len])
    }
}

/// One fitted linear in the form the kernel executes: bits, Q32.32 scales, the sparse residual and
/// the dense sign-residual layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NqLinear {
    out: usize,
    inn: usize,
    rank: usize,
    u_words: usize,
    v_words: usize,
    k: usize,
    u: Plane<u32>,
    v: Plane<u32>,
    /// 32-row repacked `U` panels for single-column T-MAC decode (`APEIRON_NQ_REPACK != "0"`).
    u_repacked: RepackedPlane,
    /// 32-row repacked `V` panels (empty when `shared == true` since `q` owns the shared `V`).
    v_repacked: RepackedPlane,
    s_pre: Box<[i64]>,
    s_mid: Box<[i64]>,
    s_post: Box<[i64]>,
    salient_idx: Box<[u32]>,
    salient: Box<[i64]>,
    res_layers: usize,
    /// The packed section stored no shared block; its `v`, `s_pre`, `s_mid` and `salient_idx`
    /// point at the layer's `q` section in the same mapping.
    shared: bool,
    res_words: usize,
    res: Plane<u32>,
    s_res: Box<[i64]>,
}

impl NqLinear {
    /// Decode a packed linear: every scale word through [`bf16_to_fixed`], every sign word copied.
    ///
    /// # Errors
    ///
    /// [`NqError::Packed`] for a field whose length disagrees with its dimensions, and
    /// [`NqError::Scale`] for a bfloat16 scale that is not finite or does not fit Q32.32.
    pub fn from_packed(p: PackedLinear) -> Result<Self, NqError> {
        let shape = checked_shape(&p)?;
        let mut s_pre = Vec::with_capacity(p.inn);
        for &bits in p.s_pre.iter() {
            s_pre.push(bf16_to_fixed(bits).map_err(|_| NqError::Scale { bits })?);
        }
        let mut s_mid = Vec::with_capacity(p.rank);
        for &bits in p.s_mid.iter() {
            s_mid.push(bf16_to_fixed(bits).map_err(|_| NqError::Scale { bits })?);
        }
        let mut s_post = Vec::with_capacity(p.out);
        for &bits in p.s_post.iter() {
            s_post.push(bf16_to_fixed(bits).map_err(|_| NqError::Scale { bits })?);
        }
        let mut salient = Vec::with_capacity(shape.salient_len);
        for &bits in p.salient.iter() {
            salient.push(f16_to_fixed(bits).map_err(|_| NqError::Scale { bits })?);
        }
        let mut s_res = Vec::with_capacity(p.s_res.len());
        for &bits in p.s_res.iter() {
            s_res.push(bf16_to_fixed(bits).map_err(|_| NqError::Scale { bits })?);
        }
        let mut seen = vec![false; p.inn];
        for &j in p.salient_idx.iter() {
            let j = j as usize;
            if j >= p.inn || seen[j] {
                return Err(NqError::SalientIndex {
                    index: j,
                    inn: p.inn,
                });
            }
            seen[j] = true;
        }
        let repack = repack_enabled();
        let u_repacked = if repack {
            RepackedPlane::from_words(&p.u, p.out, shape.u_words, p.rank.div_ceil(32))
        } else {
            RepackedPlane::default()
        };
        let v_repacked = if repack && !p.shared {
            RepackedPlane::from_words(&p.v, p.rank, shape.v_words, p.inn.div_ceil(32))
        } else {
            RepackedPlane::default()
        };
        Ok(Self {
            out: p.out,
            inn: p.inn,
            rank: p.rank,
            u_words: shape.u_words,
            v_words: shape.v_words,
            k: shape.k,
            u: p.u,
            v: p.v,
            u_repacked,
            v_repacked,
            s_pre: s_pre.into_boxed_slice(),
            s_mid: s_mid.into_boxed_slice(),
            s_post: s_post.into_boxed_slice(),
            salient_idx: p.salient_idx.to_vec().into_boxed_slice(),
            salient: salient.into_boxed_slice(),
            res_layers: shape.res_layers,
            shared: p.shared,
            res_words: shape.res_words,
            res: p.res,
            s_res: s_res.into_boxed_slice(),
        })
    }

    /// Output rows.
    #[must_use]
    pub fn out(&self) -> usize {
        self.out
    }

    /// Input columns.
    #[must_use]
    pub fn inn(&self) -> usize {
        self.inn
    }

    /// The dense weights the linear replaces.
    #[must_use]
    pub fn weights(&self) -> u64 {
        (self.out as u64).saturating_mul(self.inn as u64)
    }

    /// The stored bits: the two sign planes, the three scale vectors, the index list, the sparse
    /// residual and every dense sign-residual layer, omitting the block a shared member takes from
    /// its layer's `q` section.
    #[must_use]
    pub fn stored_bits(&self) -> u64 {
        let (v, pre, mid, idx) = if self.shared {
            (0, 0, 0, 0)
        } else {
            (
                self.v.len(),
                self.s_pre.len(),
                self.s_mid.len(),
                self.salient_idx.len(),
            )
        };
        let signs = self
            .u
            .len()
            .saturating_add(v)
            .saturating_add(self.res.len());
        let scales = pre
            .saturating_add(mid)
            .saturating_add(self.s_post.len())
            .saturating_add(self.salient.len())
            .saturating_add(self.s_res.len());
        (signs as u64)
            .saturating_mul(32)
            .saturating_add((idx as u64).saturating_mul(32))
            .saturating_add((scales as u64).saturating_mul(16))
    }

    /// The exact Q32.32 projection over the exact activation words: the reference reader.
    ///
    /// `round(s_post_i · Σ_k U_ik · z_k / 2^32)` plus `Σ_j salient_ij·x_idx[j]` and
    /// `Σ_l s_res_li·Σ_j sign_lij·x_j`, for every output row, with
    /// `z = s_mid ⊙ (V (s_pre ⊙ x))`.
    ///
    /// # Errors
    ///
    /// [`NqError::Shape`] for an activation of the wrong width and [`NqError::Overflow`] when a
    /// pre-scaled activation, a mid-scaled rank, a rank sum, a dense residual or a post-scaled
    /// output leaves `i64`. No value is clamped.
    ///
    /// # Complexity
    ///
    /// `O(rank·inn + out·rank + out·k + res_layers·out·inn)` additions and products; scratch
    /// `O(inn + rank)` words and `O(out)` output.
    pub fn project(&self, x: &[i64]) -> Result<Vec<i64>, NqError> {
        self.project_with(x, Reader::Exact)
    }

    /// The same projection with the Q8 block reader for the `V`, `U` and dense-residual
    /// activations: each stage activation is quantized to one int8 code per element and one
    /// power-of-two scale per 32 elements, and every sign row folds those codes through
    /// [`code_select_avx2`], the block shape `matvec_q8act` reads for a stored quantized row.
    /// The result is the exact integer projection of the quantized activation, not of the exact
    /// Q32.32 words: this is the fast reader and [`NqLinear::project`] is its oracle. A pack with
    /// no residual layer reads `x` only through the sparse correction, so its `x` stage is not
    /// quantized at all.
    ///
    /// # Errors
    ///
    /// As [`NqLinear::project`]. A stage whose activation cannot be quantized, or whose codes
    /// leave [`CodeTerms`]' domain, keeps the exact reader for that stage; an actual fixed-point
    /// overflow still refuses.
    ///
    /// # Complexity
    ///
    /// As [`NqLinear::project`] plus `O(inn + rank)` quantization work, and `O(inn)` less when the
    /// pack has no residual layer.
    pub fn project_q8(&self, x: &[i64]) -> Result<Vec<i64>, NqError> {
        self.project_with(x, Reader::Q8)
    }

    /// The same projection with the ternary block reader for the `V`, `U` and dense-residual
    /// activations: each stage activation is quantized to one trit per term and one power-of-two
    /// scale per 64 terms, the code residual is dropped, and every sign row folds the trit masks
    /// with the [`ternary_block`] identity. The result is the exact integer projection of the
    /// ternary-quantized activation, not of the exact Q32.32 words: this is the fast carrier and
    /// [`NqLinear::project`] is its oracle.
    ///
    /// # Errors
    ///
    /// As [`NqLinear::project`]. A stage whose activation cannot be quantized keeps the exact
    /// reader for that stage; an actual fixed-point overflow still refuses.
    ///
    /// # Complexity
    ///
    /// As [`NqLinear::project`] plus `O(inn + rank)` quantization work.
    pub fn project_ternary(&self, x: &[i64]) -> Result<Vec<i64>, NqError> {
        self.project_with(x, Reader::Ternary)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the pre-scale, the two blocked stages, their readers and the refusal flag are \
                  one protocol"
    )]
    fn project_with(&self, x: &[i64], reader: Reader) -> Result<Vec<i64>, NqError> {
        if x.len() != self.inn {
            return Err(NqError::Shape {
                x: x.len(),
                n_in: self.inn,
            });
        }
        if reader == Reader::Q8 {
            if let Some(y) = project_q8_fast(self, x)? {
                return Ok(y);
            }
        }
        // t_j = round(s_pre_j · x_j / 2^32).
        let mut t: Vec<i64> = Vec::with_capacity(self.inn);
        let mut max_abs_t = 0u64;
        let mut j = 0usize;
        while j < self.inn {
            match mul_q32(x[j], self.s_pre[j]) {
                Some(v) => {
                    max_abs_t = max_abs_t.max(v.unsigned_abs());
                    t.push(v);
                }
                None => return Err(NqError::Overflow),
            }
            j += 1;
        }
        // Every `V` row sums `inn` terms of at most `max_abs_t`, so `inn·max_abs_t` bounds it.
        // When the bound fits `i64`, every partial sum does too and the narrow source is exact. The
        // product saturates because the factors can leave `u128`; a saturated bound is simply not
        // narrow and takes the wide source.
        let bound_v = u128::from(max_abs_t).saturating_mul(self.inn as u128);
        let narrow_v = bound_v <= i64::MAX as u128;
        let q8 = reader == Reader::Q8;
        let ternary = reader == Reader::Ternary;
        let t_ternary = if ternary { TernaryTerms::new(&t) } else { None };
        let t_q = if q8 { nq_act(&t) } else { None };
        let t_codes = t_q.as_ref().and_then(CodeTerms::with_lut);
        let t_stage = Stage {
            wide: &t,
            terms: (t_codes.is_none() && t_ternary.is_none() && narrow_v).then(|| Terms::new(&t)),
            codes: t_codes,
            ternary: t_ternary,
        };
        let pool = Pool::global();
        let width = pool.width().max(1);
        let mut z: Vec<i64> = vec![0; self.rank];
        let z_chunk = aligned_chunk(self.rank, width);
        let overflow = std::sync::atomic::AtomicBool::new(false);
        pool.chunks_mut(&mut z, z_chunk, &|_, at, zs| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < zs.len() {
                let rows = t_stage.dot_tile(
                    &self.v_repacked,
                    &self.v,
                    self.v_words,
                    at + d,
                    zs.len() - d,
                    self.inn,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    let k = at + d + r;
                    let Some(dot) = i64::try_from(dots[r]).ok() else {
                        overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        r += 1;
                        continue;
                    };
                    match mul_q32(dot, self.s_mid[k]) {
                        Some(v) => zs[d + r] = v,
                        None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        // The mid scale changes the bound: every `U` row sums `rank` terms of at most
        // `max_abs_z`, so `rank·max_abs_z` bounds it. The serial scan is `O(rank)` against the
        // `O(out·rank)` product that follows.
        let mut max_abs_z = 0u64;
        for &v in &z {
            max_abs_z = max_abs_z.max(v.unsigned_abs());
        }
        let bound_u = u128::from(max_abs_z).saturating_mul(self.rank as u128);
        let narrow_u = bound_u <= i64::MAX as u128;
        let z_ternary = if ternary { TernaryTerms::new(&z) } else { None };
        let z_q = if q8 { nq_act(&z) } else { None };
        let z_codes = z_q.as_ref().and_then(CodeTerms::with_lut);
        let z_stage = Stage {
            wide: &z,
            terms: (z_codes.is_none() && z_ternary.is_none() && narrow_u).then(|| Terms::new(&z)),
            codes: z_codes,
            ternary: z_ternary,
        };
        // The dense residual is the only reader of the `x` stage's codes and planes, and the
        // sparse correction indexes `x` directly. A pack with no residual layer therefore skips
        // the whole `x` setup; its stage keeps the exact words as the fallback source.
        let residual = self.res_layers > 0;
        let max_abs_x = if residual {
            x.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0)
        } else {
            0
        };
        // The dense sign dot sums `inn` activation words; it is narrow exactly when that bound is.
        let bound_x = u128::from(max_abs_x).saturating_mul(self.inn as u128);
        let narrow_x = residual && bound_x <= i64::MAX as u128;
        let x_ternary = if ternary && residual {
            TernaryTerms::new(x)
        } else {
            None
        };
        let x_q = if q8 && residual { nq_act(x) } else { None };
        let x_codes = x_q.as_ref().and_then(CodeTerms::new);
        let x_stage = Stage {
            wide: x,
            terms: (x_codes.is_none() && x_ternary.is_none() && narrow_x).then(|| Terms::new(x)),
            codes: x_codes,
            ternary: x_ternary,
        };
        let y = self.project_rows(pool, &z_stage, &x_stage, &overflow);
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        Ok(y)
    }

    /// The exact product of every column in `xs`: [`NqLinear::project`] on each column, with one
    /// pooled dispatch instead of one dispatch pair per column.
    ///
    /// The arithmetic is the single-column kernel's: each column keeps its own pre-scaled words,
    /// reader and accumulation order, and every output equals the per-column call bit for bit.
    /// The pooled pass reads each `V` or `U` row once and folds it against every column its task
    /// owns, so the pack's factor words are read once per column group. A block of
    /// [`nq_block`] factor rows is folded against each column's codes before the next block, so the
    /// column's selector planes are read once per block rather than once per row; the integer
    /// dot is exact under either nesting and the per-row epilogues keep their order.
    ///
    /// # Errors
    ///
    /// As [`NqLinear::project`], for every column. No column is written when any refuses. The group's
    /// widths are checked before the arithmetic, so a group carrying both a wrong width and an
    /// overflow reports the width; the per-column entry would report the earlier column's overflow
    /// first. `proj_cols` never presents columns of differing widths.
    ///
    /// # Complexity
    ///
    /// `O(k·(rank·inn + out·rank + res_layers·out·inn))` additions and products; scratch
    /// `O(k·(inn + rank + out))` words. One pool dispatch per call.
    pub fn project_pooled(&self, xs: &[&[i64]]) -> Result<Vec<Vec<i64>>, NqError> {
        self.project_pooled_with(xs, Reader::Exact)
    }

    /// The Q8 reader over every column in `xs`: [`NqLinear::project_q8`] on each column, pooled
    /// as [`NqLinear::project_pooled`] pools the exact reader.
    ///
    /// # Errors
    ///
    /// As [`NqLinear::project_q8`], for every column.
    ///
    /// # Complexity
    ///
    /// As [`NqLinear::project_pooled`] plus `O(k·(inn + rank))` quantization work.
    pub fn project_q8_pooled(&self, xs: &[&[i64]]) -> Result<Vec<Vec<i64>>, NqError> {
        self.project_pooled_with(xs, Reader::Q8)
    }

    /// The ternary reader over every column in `xs`: [`NqLinear::project_ternary`] on each
    /// column, pooled as [`NqLinear::project_pooled`] pools the exact reader.
    ///
    /// # Errors
    ///
    /// As [`NqLinear::project_ternary`], for every column.
    ///
    /// # Complexity
    ///
    /// As [`NqLinear::project_pooled`] plus `O(k·(inn + rank))` quantization work.
    pub fn project_ternary_pooled(&self, xs: &[&[i64]]) -> Result<Vec<Vec<i64>>, NqError> {
        self.project_pooled_with(xs, Reader::Ternary)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the two stages, their per-column readers and the refusal flag are one protocol"
    )]
    fn project_pooled_with(&self, xs: &[&[i64]], reader: Reader) -> Result<Vec<Vec<i64>>, NqError> {
        self.project_pooled_block(xs, reader, nq_block())
    }

    /// [`NqLinear::project_pooled_with`] under an explicit factor-row block: module-private so the
    /// tests can step every block size in one process, while production takes `APEIRON_NQ_BLOCK`.
    ///
    /// The block selects the loop nesting only. Each column's reader is read once per block of
    /// factor rows instead of once per row, and every per-(row, column) dot, `mul_q32` epilogue and
    /// output-row sum keeps its own order. A block of `0` or `1` is the per-row loop.
    fn project_pooled_block(
        &self,
        xs: &[&[i64]],
        reader: Reader,
        block: usize,
    ) -> Result<Vec<Vec<i64>>, NqError> {
        self.project_pooled_shape(xs, reader, block, nq_cols())
    }

    /// [`NqLinear::project_pooled_block`] under an explicit column tile: `tile` at or above
    /// [`NQ_TILE_COLS`] runs the eight-column wide pass on whole groups of eight columns, and
    /// every remaining column keeps the block's two-column or per-row loop. The tile is a loop
    /// nesting, not an arithmetic: both arms compute each column's dot exactly, so their words
    /// are equal, as `the_pooled_block_is_bit_equal_at_every_block` asserts.
    ///
    /// The two scratch planes are the calling thread's retained [`Planes`] when the call fits
    /// [`PLANE_CAP`], and are allocated for the call otherwise. The body writes every word of
    /// both before a stage reads it, so a retained plane needs no zeroing.
    fn project_pooled_shape(
        &self,
        xs: &[&[i64]],
        reader: Reader,
        block: usize,
        tile: usize,
    ) -> Result<Vec<Vec<i64>>, NqError> {
        self.project_pooled_capped(xs, reader, block, tile, PLANE_CAP)
    }

    /// [`NqLinear::project_pooled_shape`] with the retention cap as a parameter: a call whose `t`
    /// or `z` plane exceeds `cap` words allocates that pair for the call instead of taking the
    /// thread's retained planes. Production passes [`PLANE_CAP`]; the equality test passes `0` so
    /// that the allocating arm runs the same body as the retained one.
    ///
    /// # Complexity
    ///
    /// `O(1)` to choose the arm; the body carries [`NqLinear::project_pooled_body`]'s cost.
    fn project_pooled_capped(
        &self,
        xs: &[&[i64]],
        reader: Reader,
        block: usize,
        tile: usize,
        cap: usize,
    ) -> Result<Vec<Vec<i64>>, NqError> {
        let k = xs.len();
        let (t_len, z_len) = (k * self.inn, k * self.rank);
        if t_len <= cap && z_len <= cap {
            return PLANES.with(|planes| {
                let mut planes = planes.borrow_mut();
                let (t, z) = planes.cover(t_len, z_len);
                self.project_pooled_body(xs, reader, block, tile, t, z, None)
            });
        }
        let mut t: Vec<i64> = vec![0; t_len];
        let mut z: Vec<i64> = vec![0; z_len];
        self.project_pooled_body(xs, reader, block, tile, &mut t, &mut z, None)
    }

    /// [`NqLinear::project_pooled_shape`]'s body over caller-owned scratch: `t` is `k · inn`
    /// pre-scaled activation words and `z` is `k · rank` intermediate column words, both fully
    /// written here before a stage reads them. The `U` stage writes each output column's words
    /// straight into its `Vec`, so no column is copied after the stage. With `pair`, the band's
    /// `z` half is `rank_g + rank_u` words per column — each task's gate half followed by its up
    /// half — and the pipeline writes the pair's `SwiGLU` product instead.
    ///
    /// **One dispatch per linear.** A task owns up to a band of columns, rounded up to a multiple
    /// of eight when it holds a group, and runs that band's whole pipeline: it builds the band's
    /// `t` words, quantizes them, folds them against `V`, quantizes the resulting `z` columns,
    /// builds their residual readers and folds them against `U`. A column's reader is built by
    /// the task that reads it, so no per-column work is left on the dispatching thread, and the
    /// linear has one barrier instead of six. This is llama.cpp's shape for the same phase at
    /// `049326a00`: `ggml_compute_forward_mul_mat` gives each thread a row chunk, the thread
    /// converts its `src1` rows to the `vec_dot` type inside that chunk, calls `llama_sgemm` for
    /// it, and the pass ends on one `ggml_barrier` (defined at `ggml/src/ggml-cpu/ggml-cpu.c:1254`, dispatched from `ops.cpp`).
    ///
    /// # Complexity
    ///
    /// `O(k · (inn · rank + rank · out))` sign terms with `O(k · (inn + rank + out))` words of
    /// scratch, output and per-column readers; every loop is one pass over its plane per stage,
    /// and a task's plane pieces are its own columns' so no two tasks touch the same word.
    #[allow(
        clippy::too_many_arguments,
        reason = "the columns, reader, block, tile, both scratch planes and the optional pair are the call's input"
    )]
    fn project_pooled_body(
        &self,
        xs: &[&[i64]],
        reader: Reader,
        block: usize,
        tile: usize,
        t: &mut [i64],
        z: &mut [i64],
        pair: Option<PairArgs<'_>>,
    ) -> Result<Vec<Vec<i64>>, NqError> {
        let k = xs.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        for x in xs {
            if x.len() != self.inn {
                return Err(NqError::Shape {
                    x: x.len(),
                    n_in: self.inn,
                });
            }
        }
        let width = Pool::global().width().max(1);
        // One task per participant: a band is `k/width` columns, rounded up to a multiple of eight
        // when it holds a group, so the wide tile runs on every column of a band and the last band
        // carries the remainder. Below one group it stays `ceil(k/width)` columns, one when
        // `k <= width`; a shared tile counter measured here lost: 6.74-6.92 s at 1,827 positions
        // and width 8, against 6.63-6.70 s for the static band (`bench/cpu/1795601655-prefill-onedispatch.md`).
        let band = k.div_ceil(width).max(1);
        let cols = if band >= NQ_TILE_COLS {
            band.div_ceil(NQ_TILE_COLS) * NQ_TILE_COLS
        } else {
            band
        };
        let z_cols = pair
            .as_ref()
            .map_or(self.rank, |p| 2 * self.rank.max(p.up.rank));
        let mut out: Vec<Vec<i64>> = (0..k).map(|_| Vec::new()).collect();
        let overflow = std::sync::atomic::AtomicBool::new(false);
        let body = ColPipeline {
            me: self,
            pair,
            xs,
            reader,
            block: block.min(NQ_BLOCK_MAX),
            wide: tile >= NQ_TILE_COLS,
            cols,
            overflow: &overflow,
        };
        for_chunks3(
            &mut t[..],
            self.inn * cols,
            &mut z[..],
            z_cols * cols,
            &mut out[..],
            cols,
            &body,
        )?;
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        Ok(out)
    }

    /// The fused gate/up `SwiGLU` projection over every column in `xs`: `h[c] = SwiGLU(gate·x_c,
    /// up·x_c)` for each column `c`, with the two linears folded inside one pool dispatch and one
    /// band of columns per task. Neither projection's full plane is materialized: a task builds
    /// its band's `t` for gate and then for up (their `s_pre` vectors differ, so the words are not
    /// shared), folds both `V` stages into its two `z` halves, and runs one `U` loop over the gate
    /// and up rows that applies the carrier's [`swiglu_one_carrier`] to the pair and writes `h`
    /// once.
    ///
    /// `None` when the pair is not eligible (different `(out, inn)` or a column of the wrong
    /// width) or when the pass refuses (an `NqError::Overflow` from either stage, or a `SwiGLU`
    /// overflow). The caller then runs the separate gate, up and `swiglu_cols` path, which owns
    /// the refusal and produces the same words when it does not refuse.
    ///
    /// # Complexity
    ///
    /// `O(k·(inn·(rank_g + rank_u) + out·(rank_g + rank_u)))` sign terms in one dispatch, the same
    /// total as the two projections plus the epilogue; scratch `O(k·(inn + rank_g + rank_u))`
    /// words and `O(k·out)` output.
    pub fn project_gate_up_swiglu_pooled(
        &self,
        up: &NqLinear,
        xs: &[&[i64]],
        mode: crate::engine::KernelMode,
        carrier: Carrier,
    ) -> Option<Vec<Vec<i64>>> {
        self.project_gate_up_swiglu_capped(
            up,
            xs,
            reader_for(mode),
            nq_block(),
            nq_cols(),
            PLANE_CAP,
            carrier,
        )
    }

    /// [`NqLinear::project_gate_up_swiglu_pooled`] under an explicit factor-row block, column tile
    /// and retention cap: module-private so the equality test steps the allocating plane arm
    /// (`cap = 0`), the wide tile and the block sizes in one process.
    ///
    /// # Complexity
    ///
    /// `O(1)` to choose the arm; the body carries [`NqLinear::project_pooled_body`]'s cost for both
    /// linears plus the `O(k·out)` epilogue.
    #[allow(
        clippy::too_many_arguments,
        reason = "the paired linear, columns, reader, block, tile, retention cap and carrier are the call's input"
    )]
    fn project_gate_up_swiglu_capped(
        &self,
        up: &NqLinear,
        xs: &[&[i64]],
        reader: Reader,
        block: usize,
        tile: usize,
        cap: usize,
        carrier: Carrier,
    ) -> Option<Vec<Vec<i64>>> {
        if self.out != up.out || self.inn != up.inn {
            return None;
        }
        for x in xs {
            if x.len() != self.inn {
                return None;
            }
        }
        let k = xs.len();
        // A verify pass folds at most eight columns, one per column-band task, so the pair's
        // single dispatch reads both linears' factor planes once per column and leaves the
        // SwiGLU epilogue on the column's critical path. The separate gate, up and SwiGLU path
        // measured faster at those widths (5.71-5.85 ms/token against 5.94-6.04 on the box);
        // prefill's hundreds of columns keeps the fused pair, where neither cost applies.
        if k <= NQ_TILE_COLS {
            return None;
        }
        let max_rank = self.rank.max(up.rank);
        let (t_len, z_len) = (k * self.inn, 2 * k * max_rank);
        if t_len <= cap && z_len <= cap {
            return PLANES.with(|planes| {
                let mut planes = planes.borrow_mut();
                let (t, z) = planes.cover(t_len, z_len);
                self.project_gate_up_swiglu_body(up, xs, reader, block, tile, carrier, t, z)
            });
        }
        let mut t: Vec<i64> = vec![0; t_len];
        let mut z: Vec<i64> = vec![0; z_len];
        self.project_gate_up_swiglu_body(up, xs, reader, block, tile, carrier, &mut t, &mut z)
    }

    /// [`NqLinear::project_gate_up_swiglu_capped`]'s body over caller-owned scratch: the paired
    /// [`ColPipeline`], with the `SwiGLU` refusal flag the epilogue writes and the projection's own
    /// overflow flag read after the barrier.
    ///
    /// # Complexity
    ///
    /// The one dispatch's cost as [`NqLinear::project_pooled_body`], doubled for the two linears.
    #[allow(
        clippy::too_many_arguments,
        reason = "the paired linear, columns, reader, block, tile, carrier and both scratch planes are the call's input"
    )]
    fn project_gate_up_swiglu_body(
        &self,
        up: &NqLinear,
        xs: &[&[i64]],
        reader: Reader,
        block: usize,
        tile: usize,
        carrier: Carrier,
        t: &mut [i64],
        z: &mut [i64],
    ) -> Option<Vec<Vec<i64>>> {
        let refused = std::sync::atomic::AtomicBool::new(false);
        let pair = PairArgs {
            up,
            refused: &refused,
            carrier,
        };
        let out = self
            .project_pooled_body(xs, reader, block, tile, t, z, Some(pair))
            .ok()?;
        if refused.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        Some(out)
    }

    /// The `U` stage of [`NqLinear::project_with`]: `round(s_post_i·Σ_k U_ik·z_k / 2^32)` plus
    /// the sparse residual, one row per output element, parallel over `pool` chunks.
    ///
    /// A refusal sets `overflow` and leaves the row zero rather than unwinding, because the body
    /// runs on pool workers; the first stage shares the flag, so the caller reads it once after
    /// both stages.
    fn project_rows(
        &self,
        pool: &Pool,
        z: &Stage<'_>,
        x: &Stage<'_>,
        overflow: &std::sync::atomic::AtomicBool,
    ) -> Vec<i64> {
        let width = pool.width().max(1);
        let mut y: Vec<i64> = vec![0; self.out];
        let y_chunk = aligned_chunk(self.out, width);
        pool.chunks_mut(&mut y, y_chunk, &|_, at, ys| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < ys.len() {
                let rows = z.dot_tile(
                    &self.u_repacked,
                    &self.u,
                    self.u_words,
                    at + d,
                    ys.len() - d,
                    self.rank,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    match self.project_row(at + d + r, dots[r], x) {
                        Some(v) => ys[d + r] = v,
                        None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        y
    }

    /// Whether `other` shares the exact same `V`, `s_pre`, `s_mid` and `(inn, rank)` as `self`,
    /// so one `V` stage serves both linears bit for bit.
    ///
    /// On a version-4 mapped pack `other.shared` is set and both `Plane::Mapped` slices point at
    /// the same mapping offset, so the check is `O(1)`; otherwise the slices are compared.
    pub(crate) fn shares_v_with(&self, other: &Self) -> bool {
        if self.inn != other.inn || self.rank != other.rank || self.v_words != other.v_words {
            return false;
        }
        if other.shared && core::ptr::eq(self.v.as_ptr(), other.v.as_ptr()) {
            return self.s_pre == other.s_pre && self.s_mid == other.s_mid;
        }
        self.s_pre == other.s_pre && self.s_mid == other.s_mid && self.v == other.v
    }

    /// Project a shared-`V` `[q, k, v]` triple in one `V` pass and one combined `U` dispatch.
    ///
    /// Bit-identical to calling `project` / `project_q8` / `project_ternary` on `q`, `k` and `v`
    /// separately: `t = s_pre ⊙ x` and `z = s_mid ⊙ (V·t)` are identical for all three linears,
    /// so they are built once and fed into one pooled dispatch over `[U_q | U_k | U_v]`. Returns
    /// `Ok(None)` when `k` or `v` does not share `q`'s `V` block, leaving the caller on its
    /// separate path.
    ///
    /// # Errors
    ///
    /// As [`NqLinear::project`].
    ///
    /// # Complexity
    ///
    /// `O(rank·inn + (out_q + out_k + out_v)·rank)` sign terms — saving `2·rank·inn` terms and
    /// four pool dispatches per layer.
    #[allow(
        clippy::too_many_lines,
        reason = "the shared V stage, reader setup and combined U dispatch are one protocol"
    )]
    pub(crate) fn project_qkv_shared(
        q: &Self,
        k: &Self,
        v: &Self,
        x: &[i64],
        mode: crate::engine::KernelMode,
    ) -> Result<Option<[Vec<i64>; 3]>, NqError> {
        if !q.shares_v_with(k) || !q.shares_v_with(v) {
            return Ok(None);
        }
        if x.len() != q.inn {
            return Err(NqError::Shape {
                x: x.len(),
                n_in: q.inn,
            });
        }
        let reader = reader_for(mode);
        if reader == Reader::Q8 {
            if let Some(out) = project_qkv_shared_q8_fast(q, k, v, x)? {
                return Ok(Some(out));
            }
        }
        let mut t: Vec<i64> = Vec::with_capacity(q.inn);
        let mut max_abs_t = 0u64;
        let mut j = 0usize;
        while j < q.inn {
            match mul_q32(x[j], q.s_pre[j]) {
                Some(val) => {
                    max_abs_t = max_abs_t.max(val.unsigned_abs());
                    t.push(val);
                }
                None => return Err(NqError::Overflow),
            }
            j += 1;
        }
        let bound_v = u128::from(max_abs_t).saturating_mul(q.inn as u128);
        let narrow_v = bound_v <= i64::MAX as u128;
        let q8 = reader == Reader::Q8;
        let ternary = reader == Reader::Ternary;
        let t_ternary = if ternary { TernaryTerms::new(&t) } else { None };
        let t_q = if q8 { nq_act(&t) } else { None };
        let t_codes = t_q.as_ref().and_then(CodeTerms::with_lut);
        let t_stage = Stage {
            wide: &t,
            terms: (t_codes.is_none() && t_ternary.is_none() && narrow_v).then(|| Terms::new(&t)),
            codes: t_codes,
            ternary: t_ternary,
        };
        let pool = Pool::global();
        let width = pool.width().max(1);
        let mut z: Vec<i64> = vec![0; q.rank];
        let z_chunk = aligned_chunk(q.rank, width);
        let overflow = std::sync::atomic::AtomicBool::new(false);
        pool.chunks_mut(&mut z, z_chunk, &|_, at, zs| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < zs.len() {
                let rows = t_stage.dot_tile(
                    &q.v_repacked,
                    &q.v,
                    q.v_words,
                    at + d,
                    zs.len() - d,
                    q.inn,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    let row_idx = at + d + r;
                    let Some(dot) = i64::try_from(dots[r]).ok() else {
                        overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        r += 1;
                        continue;
                    };
                    match mul_q32(dot, q.s_mid[row_idx]) {
                        Some(val) => zs[d + r] = val,
                        None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        let mut max_abs_z = 0u64;
        for &val in &z {
            max_abs_z = max_abs_z.max(val.unsigned_abs());
        }
        let bound_u = u128::from(max_abs_z).saturating_mul(q.rank as u128);
        let narrow_u = bound_u <= i64::MAX as u128;
        let z_ternary = if ternary { TernaryTerms::new(&z) } else { None };
        let z_q = if q8 { nq_act(&z) } else { None };
        let z_codes = z_q.as_ref().and_then(CodeTerms::with_lut);
        let z_stage = Stage {
            wide: &z,
            terms: (z_codes.is_none() && z_ternary.is_none() && narrow_u).then(|| Terms::new(&z)),
            codes: z_codes,
            ternary: z_ternary,
        };
        let residual = q.res_layers > 0 || k.res_layers > 0 || v.res_layers > 0;
        let max_abs_x = if residual {
            x.iter().map(|val| val.unsigned_abs()).max().unwrap_or(0)
        } else {
            0
        };
        let bound_x = u128::from(max_abs_x).saturating_mul(q.inn as u128);
        let narrow_x = residual && bound_x <= i64::MAX as u128;
        let x_ternary = if ternary && residual {
            TernaryTerms::new(x)
        } else {
            None
        };
        let x_q = if q8 && residual { nq_act(x) } else { None };
        let x_codes = x_q.as_ref().and_then(CodeTerms::new);
        let x_stage = Stage {
            wide: x,
            terms: (x_codes.is_none() && x_ternary.is_none() && narrow_x).then(|| Terms::new(x)),
            codes: x_codes,
            ternary: x_ternary,
        };
        let qk = q.out + k.out;
        let total = qk + v.out;
        let mut all: Vec<i64> = vec![0; total];
        let y_chunk = aligned_chunk(total, width);
        pool.chunks_mut(&mut all, y_chunk, &|_, at, ys| {
            let mut dots = [0i128; 2 * NQ_LUT_ROWS];
            let mut d = 0usize;
            while d < ys.len() {
                let g = at + d;
                let (lin, local, seg_rem) = if g < q.out {
                    (q, g, q.out - g)
                } else if g < qk {
                    (k, g - q.out, qk - g)
                } else {
                    (v, g - qk, total - g)
                };
                let rem = (ys.len() - d).min(seg_rem);
                let rows = z_stage.dot_tile(
                    &lin.u_repacked,
                    &lin.u,
                    lin.u_words,
                    local,
                    rem,
                    lin.rank,
                    &mut dots,
                );
                let mut r = 0usize;
                while r < rows {
                    match lin.project_row(local + r, dots[r], &x_stage) {
                        Some(val) => ys[d + r] = val,
                        None => overflow.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                    r += 1;
                }
                d += rows;
            }
        });
        if overflow.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(NqError::Overflow);
        }
        let yv = all.split_off(qk);
        let yk = all.split_off(q.out);
        Ok(Some([all, yk, yv]))
    }

    /// Output row `i` from its `U` sign dot: the post-scale, the sparse correction and every dense
    /// residual, rounded once. The pooled `U` stage supplies `dot` from the blocked reader; the
    /// per-column entry supplies [`Stage::dot`]. The order below is the row's, not the block's.
    ///
    /// A wide `U` sum is not a refusal by itself: the post-scale can bring it back into `i64`, so
    /// only the scaled output is checked. The sparse correction lives in the weight's units:
    /// `Σ_j w_ij·x_idx[j]` is a Q64.32 sum like the `U` term, and one rounding decides the row.
    /// Both the term products and the sums are checked, so an extreme factor refuses instead of
    /// wrapping in release. A linear with no salient column and no residual layer has no
    /// correction, so its row is [`project_scaled`]'s one product and rounding.
    ///
    /// # Complexity
    ///
    /// `O(1 + k + res_layers·inn)` checked operations; `O(1)` space.
    fn project_row(&self, i: usize, dot: i128, x: &Stage<'_>) -> Option<i64> {
        if self.k == 0 && self.res_layers == 0 {
            return project_scaled(dot, self.s_post[i]);
        }
        let low = dot.checked_mul(i128::from(self.s_post[i]))?;
        let mut corr: i128 = 0;
        let mut c = 0usize;
        while c < self.k {
            let src = self.salient_idx[c] as usize;
            let term =
                i128::from(self.salient[i * self.k + c]).checked_mul(i128::from(x.wide[src]))?;
            corr = corr.checked_add(term)?;
            c += 1;
        }
        // The dense sign residual: `Σ_l s_res[l,i] · Σ_j sign_lij·x_j` is a Q64.32 sum like
        // `corr`, so the row keeps one rounding after every term is added. The bits in `U` and
        // `V` are consumed as a product, so their shared inversion cancels; a residual plane is
        // read once, and the negated stage dot restores the format's bit-1-is-`+1` convention.
        let mut res: i128 = 0;
        let mut l = 0usize;
        while l < self.res_layers {
            let at = (l * self.out + i) * self.res_words;
            let srow = &self.res[at..at + self.res_words];
            let dot = -x.dot(srow, self.inn);
            res = res.checked_add(dot.checked_mul(i128::from(self.s_res[l * self.out + i]))?)?;
            l += 1;
        }
        let v = low
            .checked_add(corr)?
            .checked_add(res)?
            .checked_add(1_i128 << 31)?;
        i64::try_from(v >> 32).ok()
    }

    /// Fused single-column Q8 FFN: `down(SwiGLU(gate(x), up(x)))`.
    pub(crate) fn project_ffn_q8_fused(
        gate: &Self,
        up: &Self,
        down: &Self,
        x: &[i64],
        carrier: Carrier,
    ) -> Result<Option<Vec<i64>>, NqError> {
        ffn_fused::project_ffn_q8_fused(gate, up, down, x, carrier)
    }
}
