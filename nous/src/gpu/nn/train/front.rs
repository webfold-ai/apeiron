//! The attention front of one softmax layer of the block fit on the device: `q`, `k` and `v` held
//! as binary factors `W = diag(s_post)·sign(U)·sign(V)ᵀ·diag(s_pre)` and trained by Adam through
//! the straight-through sign against the o-projection's input adjoint.
//!
//! This is the part of a block's training graph that [`BlockTune`](super::block::BlockTune) — the
//! o-projection and the `SwiGLU` FFN — does not carry. The reference tunes every linear of a block
//! in one sequential loop, `tune_nonfact` then `tune_fact` (`SamsungLabs/NanoQuant` @ `a9e0a43`,
//! `src/nanoquant/core/compress_block.py:52-98` and `:160-201`), over the slot order
//! `q, v, o, k, gate, up, down` (`src/nanoquant/utils/utils.py:77-88`). This tape is that order's
//! `q`, `k`, `v` slots; the factor form is `src/nanoquant/modules/linear.py:248-257`
//! (`_compute_forward`), the same one `slot::Factor` materialises.
//!
//! The tape over `T = chunks·n_ctx` columns:
//! `n1 = rmsnorm(x, g1)`; `pq = n1·Wqᵀ`, `pk = n1·Wkᵀ`, `pv = n1·Wvᵀ`; then `attn_map`'s prep
//! (ungated, bit 2 of the flag word, `nous/src/gpu/spirv/train/attn_map.comp`) over
//! `[pq, pk, gn, q, gate, k, pv, ao]` — the per-head `q`/`k` RMS norm with gains and the RoPE — and
//! the engine kernel's KD face ([`attn_kd_dispatch`], `nous/src/gpu/spirv/attn_coopmat_kd.spv`) for the
//! causal `GQA` softmax, the same two dispatches a `Mixer::Softmax { gated: false }` layer records
//! (`nous/src/gpu/nn/train/mixer.rs`) — giving `ao` `[T][nh·hd]`.
//!
//! `L = Σ ao ⊙ R` for the caller's fixed `R`, so the output cotangent is `dao = R` and
//! [`FrontTune::backward`] takes it as its input: the three-dispatch ungated backward
//! (`attn_bwd::tape`) gives `dqf`, `dkf`, `dv`; then `dWq = dqfᵀ·n1`, `dWk = dkfᵀ·n1`,
//! `dWv = dvᵀ·n1` and each slot's factor adjoint and Adam step (`slot::factor_bwd`,
//! `slot::adam_factor`). The input adjoint is `dn1 = dqf·Wq + dkf·Wk + dv·Wv`, then
//! `dx = rmsnorm_bwd(x, g1, dn1) + dres`, where `dres` is the caller's residual adjoint — the
//! block's `dh` — held in [`FrontTune::dres`] for a device copy. [`FrontTune::dx`] exposes the
//! result, so two layers chain on the device without a host round trip
//! ([`chain`](super::chain)).
//!
//! # Evidence grade
//!
//! `tested` by `front_tune_matches_host` in this file: the f64 host reference against central
//! differences, the device factor gradients against that reference, and a short Adam run; and by
//! `chain_dx_matches_fd` in `chain.rs`: the chained input adjoint of two layers against central
//! differences of the chained loss.
//!
//! # Trust boundary
//!
//! Not covered: the GPU driver, the SPIR-V compiler, the device's f32 transcendental precision,
//! and the correctness of the caller's `dres` (the block's `dh`), which the caller supplies.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "widths, rows and workgroup counts index u32 invocations; Q32.32 words map to f32"
)]

use crate::gpu::decode::{rec_step, GpuCtx, Step};
use crate::gpu::nn::attn::{attn_kd_dispatch_at, ATTN_KD_HD};
use crate::gpu::nn::fwd::{linear_fwd_dispatch, rmsnorm_fwd_dispatch};
use crate::gpu::nn::{
    adam_scheduled_bias, add_inplace_bytes, linear_bwd_input_dispatch, linear_bwd_weight_dispatch,
    rmsnorm_bwd_dispatch, AdamHyper,
};
use crate::gpu::vulkan::*;

use super::attn_bwd::{tape, AttnBwdShape};
use super::block::{download, host_buffer, stream_buffer, upload, HostBuffer, HostFactor};
use super::mixer::ATTN_MAP_SPV;
use super::slot::{q32, record_factor_swap, upload_dense, upload_factor, Factor};

const MAX_GROUPS_X: usize = 65_535;

/// The attention front's geometry: `chunks` independent sequences of `n_ctx` columns of residual
/// width `d`, `nh` query heads and `nkv` key/value heads `hd` wide, `rot` rotated dims at base
/// `theta`, RMS epsilon `eps`, and the ranks of the `q`, `k`, `v` factors in that order (the
/// reference's `calculate_ranks` gives `q` a wider factor than `k`/`v`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontShape {
    pub chunks: usize,
    pub n_ctx: usize,
    pub d: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub rot: usize,
    pub theta: f32,
    pub eps: f32,
    pub ranks: [usize; 3],
}

impl FrontShape {
    /// The tape's column count.
    #[must_use]
    pub fn t(&self) -> usize {
        self.chunks * self.n_ctx
    }

    /// The query width `nh·hd`.
    #[must_use]
    pub fn qw(&self) -> usize {
        self.nh * self.hd
    }

    /// The key/value width `nkv·hd`.
    #[must_use]
    pub fn kw(&self) -> usize {
        self.nkv * self.hd
    }

    /// The backward's geometry.
    #[must_use]
    pub fn attn(&self) -> AttnBwdShape {
        AttnBwdShape {
            n_ctx: self.n_ctx,
            chunks: self.chunks,
            nh: self.nh,
            nkv: self.nkv,
            hd: self.hd,
            rot: self.rot,
            theta: self.theta,
            eps: self.eps,
        }
    }

    /// `(out, inn)` of slot `k` in the order `[q, k, v]`: every projection reads `n1` (`inn = d`)
    /// and writes its own rows.
    #[must_use]
    pub fn dims(&self, k: usize) -> (usize, usize) {
        if k == 0 {
            (self.qw(), self.d)
        } else {
            (self.kw(), self.d)
        }
    }
}

/// The three recorded tapes: the evaluation pass, the same pass with the backward, and one training
/// step (backward plus Adam).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tape {
    Fwd,
    Bwd,
    Train,
}

/// The buffers sized by the tape width `t`. [`FrontTune::release_tape`] frees them;
/// [`FrontTune::set_t`] allocates a new set at the new width. The factors, Adam moments and the
/// host staging buffers are `t`-independent and stay.
#[derive(Clone, Copy)]
struct TapeBufs {
    x: Handle,
    n1: Handle,
    pq: Handle,
    pk: Handle,
    pv: Handle,
    q: Handle,
    k: Handle,
    ao: Handle,
    klse: Handle,
    dao: Handle,
    dqf: Handle,
    dkf: Handle,
    dv: Handle,
    lse: Handle,
    dsum: Handle,
    da: Handle,
    dq_rot: Handle,
    dk_rot: Handle,
    amax: Handle,
    dn1: [Handle; 3],
    dx: Handle,
    dres: Handle,
    dgr: Handle,
}

impl TapeBufs {
    /// The `t`-sized buffers of `shape` at `t` columns (`t` a multiple of `n_ctx`).
    ///
    /// # Safety
    ///
    /// `g` is a live device context; the caller owns the returned handles.
    ///
    /// # Complexity
    ///
    /// `O(1)` allocations and `O(t·(d + nh·hd + nkv·hd))` device words.
    unsafe fn alloc(g: &GpuCtx, shape: FrontShape, t: usize) -> Self {
        let (d, hd) = (shape.d, shape.hd);
        let (qw, kw) = (shape.qw(), shape.kw());
        let dev = |n: usize| g.dev(n * 4);
        let stream = |n: usize| stream_buffer(g, n);
        let mut at_t = shape;
        at_t.chunks = t / shape.n_ctx;
        let attn = at_t.attn();
        Self {
            x: stream(t * d),
            n1: dev(t * d),
            pq: dev(t * qw),
            pk: dev(t * kw),
            pv: dev(t * kw),
            q: dev(t * qw),
            k: dev(t * kw),
            ao: dev(t * qw),
            klse: dev(t * shape.nh),
            dao: stream(t * qw),
            dqf: dev(t * qw),
            dkf: dev(t * kw),
            dv: dev(t * kw),
            lse: dev(t * shape.nh),
            dsum: dev(t * shape.nh),
            da: dev(t * qw),
            dq_rot: dev(t * qw),
            dk_rot: dev(t * kw),
            amax: dev(super::attn_bwd::amax_len(&attn)),
            dn1: [dev(t * d), dev(t * d), dev(t * d)],
            dx: stream(t * d),
            dres: g.dev_zeroed(t * d * 4),
            dgr: dev(t * d),
        }
    }

    /// The handles in allocation order, for [`Vk::free_handles`].
    fn handles(&self) -> [Handle; 25] {
        [
            self.x,
            self.n1,
            self.pq,
            self.pk,
            self.pv,
            self.q,
            self.k,
            self.ao,
            self.klse,
            self.dao,
            self.dqf,
            self.dkf,
            self.dv,
            self.lse,
            self.dsum,
            self.da,
            self.dq_rot,
            self.dk_rot,
            self.amax,
            self.dn1[0],
            self.dn1[1],
            self.dn1[2],
            self.dx,
            self.dres,
            self.dgr,
        ]
    }
}

/// The device attention front: `q`, `k`, `v` as factors and the tapes that train them.
#[allow(
    dead_code,
    reason = "the handles keep the tape's buffers alive; the tape is the only reader"
)]
pub struct FrontTune {
    shape: FrontShape,
    /// The allocation's column count: the largest `t` [`FrontTune::set_t`] may select.
    max_t: usize,
    /// The width of the tape buffers currently allocated, and whether they are live.
    tape_t: usize,
    tape_live: bool,
    attn: AttnBwdShape,
    /// The three slots in the order `[q, k, v]`.
    factors: [Factor; 3],
    /// Each slot's Adam moments, `[param][m, v]` in the order `[u, vt, s_post, s_pre]`.
    moments: [[[Handle; 2]; 4]; 3],
    /// The block input `T × d` and the two norm gains: `g1` (`d`, the front's norm) and `gn`
    /// (`2·hd`, the per-head q then k gains).
    x: Handle,
    g1: Handle,
    gn: Handle,
    /// `n1 = rmsnorm(x, g1)`, the projections' input.
    n1: Handle,
    /// The projections' outputs, the `attn_map` prep's `qf`, `kf` and `v`.
    pq: Handle,
    pk: Handle,
    pv: Handle,
    /// The prep's outputs: the rotated queries, the gate word (ungated: never read or written) and
    /// the rotated keys.
    q: Handle,
    gate: Handle,
    k: Handle,
    /// The output `[T][nh·hd]` and the caller's output cotangent of the same extent.
    ao: Handle,
    /// The face's logsumexp `[nh][T]`: written by the forward, unread here (the backward recomputes
    /// its row statistics; the ported backward takes this binding).
    klse: Handle,
    dao: Handle,
    /// The backward's outputs: `dqf` (`[T][nh·hd]` ungated), `dkf` and `dv` (`[T][nkv·hd]`).
    dqf: Handle,
    dkf: Handle,
    dv: Handle,
    /// The backward's row statistics and its recompute scratch.
    lse: Handle,
    dsum: Handle,
    da: Handle,
    dq_rot: Handle,
    dk_rot: Handle,
    amax: Handle,
    /// The input adjoint's buffers: `dn1`'s three `[T][d]` accumulators (`q`, `k`, `v`), the
    /// result `dx`, the caller's residual adjoint `dres` (zeroed at construction) and the norm's
    /// thread-local part of `dγ` (dropped: `g1` is frozen).
    dn1: [Handle; 3],
    dx: Handle,
    dres: Handle,
    dgr: Handle,
    /// The `attn_prep` metadata buffers of the committed tapes: one per [`FrontTune::retape`],
    /// freed when the next tape replaces it, since the shader reads it on every dispatch.
    meta: Vec<Handle>,
    /// The materialise tape of each slot: the two signs, `M`, then the scales. Recorded only for a
    /// slot whose `W` is held as a factor.
    materialise: [Vec<Step>; 3],
    forward: Vec<Step>,
    /// The three backward dispatches, then the three dense weight adjoints into each slot's `dw`,
    /// then the input adjoint into `dx`.
    backward: Vec<Step>,
    factor_bwd: [Vec<Step>; 3],
    adam_fact: [Vec<Step>; 3],
    /// Each slot's dense moment pair over `out × inn`, and the Adam step over its dense `W`.
    dense_moments: [[Handle; 2]; 3],
    adam_dense: [Step; 3],
    /// The stage: `factor[k]` holds slot `k`'s `W` in its latents (`true`) or in its `w` buffer
    /// (`false`); `train[k]` puts slot `k` in the trained set.
    factor: [bool; 3],
    train: [bool; 3],
    /// The two base learning rates `[latent, scale]` in real units, the optimiser constants their
    /// steps bake, and the per-step schedule multiplier `c = lr_t/lr_base` (empty: constant rate).
    lr: [f64; 2],
    hyper: AdamHyper,
    sched: Vec<f64>,
    /// Host → device staging, as large as the largest buffer; host ← device readback.
    stage: HostBuffer,
    rb: HostBuffer,
    bias_stage: HostBuffer,
    bias_buf: Handle,
    step_no: u32,
    cb_fwd: CommandBuffer,
    cb_bwd: CommandBuffer,
    cb_train: CommandBuffer,
    xfer: CommandBuffer,
}

impl FrontTune {
    /// Allocate every buffer and build every pipeline for `shape`, with Adam learning rate `lr`
    /// for the two latents and `lr_scale` for the two scale vectors (real units).
    ///
    /// # Safety
    ///
    /// `g` is a live device context that outlives the value.
    ///
    /// # Complexity
    ///
    /// `O(1)` pipelines and `O(T·(d + nh·hd + nkv·hd) + Σ out·inn)` device words.
    #[must_use]
    pub unsafe fn new(g: &GpuCtx, shape: FrontShape, lr: f64, lr_scale: f64) -> Self {
        Self::build(g, shape, lr, lr_scale, None)
    }

    /// [`FrontTune::new`] for a second tape over the same attention front, sharing `like`'s three
    /// factors, their Adam moments and dense moments. Only the new tape's activation buffers and
    /// its own step state are allocated; `like` keeps ownership. See
    /// [`BlockTune::new_sharing`](super::block::BlockTune::new_sharing) for the phase contract.
    ///
    /// # Safety
    ///
    /// `g` is a live device context that outlives the value and `like` was built on it; `like`
    /// outlives the returned value. The value aliases every factor, gradient, work and moment
    /// handle of `like`; the exclusive-operation list in [`BlockTune::new_sharing`] applies to this
    /// value's `load`, `load_factor`, `load_dense`, `set_stage`, `batch`, `train`, `forward`,
    /// `weight` and `factors`.
    ///
    /// [`BlockTune::new_sharing`]: super::block::BlockTune::new_sharing
    ///
    /// # Complexity
    ///
    /// `O(1)` pipelines and `O(t·(d + qw + kw))` device words, no parameter allocation.
    #[must_use]
    pub unsafe fn new_sharing(
        g: &GpuCtx,
        shape: FrontShape,
        lr: f64,
        lr_scale: f64,
        like: &Self,
    ) -> Self {
        for (k, &rank) in shape.ranks.iter().enumerate() {
            let (out, inn) = shape.dims(k);
            let fa = &like.factors[k];
            assert_eq!(
                (fa.out, fa.inn, fa.rank),
                (out, inn, rank),
                "FrontTune::new_sharing: slot {k}"
            );
        }
        Self::build(g, shape, lr, lr_scale, Some(like))
    }

    #[allow(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "one tape; pq/pk/pv and dqf/dkf/dv are the reference's own slot names"
    )]
    unsafe fn build(
        g: &GpuCtx,
        shape: FrontShape,
        lr: f64,
        lr_scale: f64,
        share: Option<&Self>,
    ) -> Self {
        // The attention is the engine kernel's KD face: hd 128, one causal sequence per chunk of
        // `n_ctx` columns. The prep and the norm/rope adjoint read `row % n_ctx`, so a multi-chunk
        // tape's chunks stay independent; the KD face itself runs once per chunk over that chunk's
        // row range (`attn_kd_dispatch_at`). n_ctx past the reference's 2048-token sample is
        // unmeasured and refused, not computed differently.
        assert!(
            shape.hd == ATTN_KD_HD as usize
                && shape.nh % shape.nkv == 0
                && shape.n_ctx <= super::mixer::MAX_N_CTX,
            "FrontTune: hd {ATTN_KD_HD}, nkv | nh and n_ctx <= {}; got {shape:?}",
            super::mixer::MAX_N_CTX
        );
        assert!(
            shape.rot == 0 || shape.rot % 2 == 0,
            "rope pairs must be even"
        );
        let attn = shape.attn();
        let (t, d, hd) = (shape.t(), shape.d, shape.hd);
        let (qw, kw) = (shape.qw(), shape.kw());
        let dev = |n: usize| g.dev(n * 4);
        // The buffers a chained layer copies into or out of (`chain.rs`) carry both transfer bits.
        let stream = |n: usize| stream_buffer(g, n);
        let (factors, moments) = match share {
            Some(src) => (
                [
                    src.factors[0].sharing(),
                    src.factors[1].sharing(),
                    src.factors[2].sharing(),
                ],
                src.moments,
            ),
            None => {
                let (fq, mq) = Factor::new(g, qw, d, shape.ranks[0]);
                let (fk, mk) = Factor::new(g, kw, d, shape.ranks[1]);
                let (fv, mv) = Factor::new(g, kw, d, shape.ranks[2]);
                ([fq, fk, fv], [mq, mk, mv])
            }
        };
        let tape = TapeBufs::alloc(g, shape, t);
        // The gate is read and written only when gated; ungated, one word keeps binding 5 valid
        // without a `T·nh·hd` buffer the shaders never touch.
        let (g1, gn, gate) = (dev(d), dev(2 * hd), dev(1));
        let bias_stage = host_buffer(g, 2, BUFFER_USAGE_TRANSFER_SRC);
        let bias_buf = dev(2);
        // One tape per slot, built by name so the field names below shadow nothing.
        let [f0, f1, f2] = &factors;
        let [m0, m1, m2] = &moments;
        let materialise = [
            super::slot::materialise(g, f0),
            super::slot::materialise(g, f1),
            super::slot::materialise(g, f2),
        ];
        let factor_bwd = [
            super::slot::factor_bwd(g, f0),
            super::slot::factor_bwd(g, f1),
            super::slot::factor_bwd(g, f2),
        ];
        let adam_fact = [
            super::slot::adam_factor(
                g,
                f0,
                m0,
                bias_buf,
                q32(lr),
                q32(lr_scale),
                AdamHyper::ORACLE,
            ),
            super::slot::adam_factor(
                g,
                f1,
                m1,
                bias_buf,
                q32(lr),
                q32(lr_scale),
                AdamHyper::ORACLE,
            ),
            super::slot::adam_factor(
                g,
                f2,
                m2,
                bias_buf,
                q32(lr),
                q32(lr_scale),
                AdamHyper::ORACLE,
            ),
        ];
        let dense_moments = match share {
            Some(src) => src.dense_moments,
            None => [
                super::slot::dense_moments(g, f0),
                super::slot::dense_moments(g, f1),
                super::slot::dense_moments(g, f2),
            ],
        };
        let adam_dense = std::array::from_fn(|k| {
            super::slot::adam_dense(
                g,
                &factors[k],
                &dense_moments[k],
                bias_buf,
                q32(lr),
                AdamHyper::ORACLE,
            )
        });
        let big = [t * d, t * qw, t * kw, d, 2 * hd]
            .into_iter()
            .chain(factors.iter().map(|fa| {
                (fa.out * fa.rank)
                    .max(fa.inn * fa.rank)
                    .max(fa.out * fa.inn)
            }))
            .max()
            .unwrap_or(1);
        let mut s = Self {
            shape,
            max_t: t,
            tape_t: t,
            tape_live: true,
            attn,
            factors,
            moments,
            x: tape.x,
            g1,
            gn,
            n1: tape.n1,
            pq: tape.pq,
            pk: tape.pk,
            pv: tape.pv,
            q: tape.q,
            gate,
            k: tape.k,
            ao: tape.ao,
            klse: tape.klse,
            dao: tape.dao,
            dqf: tape.dqf,
            dkf: tape.dkf,
            dv: tape.dv,
            lse: tape.lse,
            dsum: tape.dsum,
            da: tape.da,
            dq_rot: tape.dq_rot,
            dk_rot: tape.dk_rot,
            amax: tape.amax,
            dn1: tape.dn1,
            dx: tape.dx,
            dres: tape.dres,
            dgr: tape.dgr,
            meta: Vec::new(),
            materialise,
            forward: Vec::new(),
            backward: Vec::new(),
            factor_bwd,
            adam_fact,
            dense_moments,
            adam_dense,
            factor: [true; 3],
            train: [true; 3],
            lr: [lr, lr_scale],
            hyper: AdamHyper::ORACLE,
            sched: Vec::new(),
            stage: host_buffer(g, big, BUFFER_USAGE_TRANSFER_SRC),
            rb: host_buffer(g, big, BUFFER_USAGE_TRANSFER_DST),
            bias_stage,
            bias_buf,
            step_no: 0,
            cb_fwd: g.vk.reusable_command_buffer(),
            cb_bwd: g.vk.reusable_command_buffer(),
            cb_train: g.vk.reusable_command_buffer(),
            xfer: g.vk.reusable_command_buffer(),
        };
        s.retape(g, t);
        for t in [Tape::Fwd, Tape::Bwd, Tape::Train] {
            s.record(g, t);
        }
        s
    }

    /// Build the forward and backward tapes at `t` columns over the buffers allocated for
    /// [`FrontTune::max_t`]. `t` is a whole number of `n_ctx` chunks (asserted), so every buffer
    /// is read and written over a prefix of whole sequences and the causal face never crosses a
    /// sequence boundary.
    ///
    /// # Safety
    ///
    /// No tape is pending on the device; `0 < t ≤ max_t` and `t % n_ctx == 0` (asserted).
    ///
    /// # Complexity
    ///
    /// `O(1)` pipelines and descriptor sets; `O(1)` host work plus one KD-face dispatch per chunk.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        reason = "one tape; the widths index u32 dispatch shapes"
    )]
    unsafe fn retape(&mut self, g: &GpuCtx, t: usize) {
        assert!(
            self.tape_live,
            "FrontTune::retape: tape released (call set_t)"
        );
        assert!(
            t > 0 && t <= self.max_t && t % self.shape.n_ctx == 0,
            "FrontTune::retape: {t} columns not a nonzero multiple of {} below {}",
            self.shape.n_ctx,
            self.max_t
        );
        let chunks = t / self.shape.n_ctx;
        self.shape.chunks = chunks;
        self.attn = self.shape.attn();
        let old_meta = std::mem::take(&mut self.meta);
        let (shape, attn) = (self.shape, self.attn);
        let (d, hd) = (shape.d, shape.hd);
        let (nh, nkv) = (shape.nh, shape.nkv);
        let (qw, kw) = (shape.qw(), shape.kw());
        let (tu, du) = (t as u32, d as u32);
        let (qu, ku) = (qw as u32, kw as u32);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut forward = vec![
            rmsnorm_fwd_dispatch(g, self.x, self.g1, self.n1, tu, du),
            linear_fwd_dispatch(g, self.n1, self.factors[0].w, self.pq, tu, du, qu),
            linear_fwd_dispatch(g, self.n1, self.factors[1].w, self.pk, tu, du, ku),
            linear_fwd_dispatch(g, self.n1, self.factors[2].w, self.pv, tu, du, ku),
            {
                // the prep: the per-head norm with its gains and the rope (bit 2: ungated)
                let wg = t * (nh + nkv);
                let meta = [
                    4u32,
                    shape.n_ctx as u32,
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    shape.rot as u32,
                    shape.theta.to_bits(),
                    shape.eps.to_bits(),
                    wg as u32,
                ];
                let mut all = vec![g.up_u32(&meta)];
                self.meta.push(all[0]);
                all.extend_from_slice(&[
                    self.pq, self.pk, self.gn, self.q, self.gate, self.k, self.pv, self.ao,
                ]);
                let gx = wg.clamp(1, MAX_GROUPS_X);
                let gy = wg.div_ceil(gx).max(1);
                crate::gpu::decode::make_step_named(
                    g,
                    ATTN_MAP_SPV,
                    &all,
                    gx as u32,
                    gy as u32,
                    "attn_prep",
                )
            },
        ];
        // The KD face is one causal sequence per dispatch: run it once per `n_ctx` chunk over that
        // chunk's row range, so the samples of a `tune_nonfact` batch never attend across sample
        // boundaries. `lse` is chunk-major `[chunk][NH][n_ctx]`, matching the face's `[NH][T]` with
        // `T = n_ctx`.
        let q_row = (shape.n_ctx * qw * 4) as u64;
        let kv_row = (shape.n_ctx * kw * 4) as u64;
        let lse_row = (shape.nh * shape.n_ctx * 4) as u64;
        for c in 0..chunks {
            let at = |stride: u64| c as u64 * stride;
            forward.push(attn_kd_dispatch_at(
                g,
                &[
                    (self.q, at(q_row)),
                    (self.k, at(kv_row)),
                    (self.pv, at(kv_row)),
                    (self.gate, 0),
                    (self.ao, at(q_row)),
                    (self.klse, at(lse_row)),
                ],
                nh as u32,
                nkv as u32,
                shape.n_ctx as u32,
                scale,
                false,
            ));
        }
        // The backward is the legacy `attn_map_bwd` tape (dq, dk/dv, prep adjoint): it recomputes
        // its own lse and dsum in mode 0, so the forward's `klse` is not read. The Cutlass KDB face
        // is not used: on the campaign box (RTX 4090, driver 580.173.02) its cooperative-matrix S
        // load returns non-finite fragments while the staged operands and the forward face's same
        // loads are sound, and `attn_kd_bwd_face_matches_f64` fails there on dq, dk and dv.
        let mut backward = tape(
            g,
            attn,
            false,
            [
                self.pq,
                self.pk,
                self.gn,
                self.q,
                self.gate,
                self.k,
                self.pv,
                self.dao,
                self.lse,
                self.dsum,
                self.da,
                self.dq_rot,
                self.dk_rot,
                self.dqf,
                self.dkf,
                self.dv,
                self.amax,
            ],
        );
        for k in 0..3 {
            let (grad, w) = match k {
                0 => (self.dqf, self.factors[0].dw),
                1 => (self.dkf, self.factors[1].dw),
                _ => (self.dv, self.factors[2].dw),
            };
            let wq = if k == 0 { qu } else { ku };
            backward.push(linear_bwd_weight_dispatch(g, grad, self.n1, w, tu, du, wq));
        }
        let add = |dst: Handle, src: Handle| {
            crate::gpu::decode::make_step_named(
                g,
                &add_inplace_bytes((t * d) as u32, 256),
                &[dst, src],
                ((t * d) as u32).div_ceil(256),
                1,
                "add_inplace",
            )
        };
        // The input adjoint: `dn1 = dqf·Wq + dkf·Wk + dv·Wv` (the block's `da = dh·Wo` shape per
        // projection), then `dx = rmsnorm_bwd(x, g1, dn1)`, then `dx += dres`.
        for k in 0..3 {
            let (grad, w) = match k {
                0 => (self.dqf, self.factors[0].w),
                1 => (self.dkf, self.factors[1].w),
                _ => (self.dv, self.factors[2].w),
            };
            let wq = if k == 0 { qu } else { ku };
            backward.push(linear_bwd_input_dispatch(
                g,
                grad,
                w,
                self.dn1[k],
                tu,
                du,
                wq,
            ));
        }
        backward.push(add(self.dn1[0], self.dn1[1]));
        backward.push(add(self.dn1[0], self.dn1[2]));
        backward.push(rmsnorm_bwd_dispatch(
            g,
            self.x,
            self.g1,
            self.dn1[0],
            self.dx,
            self.dgr,
            tu,
            du,
            1e-6,
        ));
        backward.push(add(self.dx, self.dres));
        self.forward = forward;
        self.backward = backward;
        // The replaced tapes are the only readers of the previous retape's metadata; their command
        // buffers are dropped above, so the buffers can go now instead of one per `set_t`.
        if !old_meta.is_empty() {
            g.vk.free_handles(&old_meta);
        }
    }

    /// The tape's buffers as one value, for [`FrontTune::release_tape`].
    fn tape_bufs(&self) -> TapeBufs {
        TapeBufs {
            x: self.x,
            n1: self.n1,
            pq: self.pq,
            pk: self.pk,
            pv: self.pv,
            q: self.q,
            k: self.k,
            ao: self.ao,
            klse: self.klse,
            dao: self.dao,
            dqf: self.dqf,
            dkf: self.dkf,
            dv: self.dv,
            lse: self.lse,
            dsum: self.dsum,
            da: self.da,
            dq_rot: self.dq_rot,
            dk_rot: self.dk_rot,
            amax: self.amax,
            dn1: self.dn1,
            dx: self.dx,
            dres: self.dres,
            dgr: self.dgr,
        }
    }

    /// Free the `t`-sized tape buffers, keeping the factors, the Adam moments and the host staging
    /// buffers. A released tuner accepts no [`forward`](FrontTune::forward),
    /// [`train`](FrontTune::train) or stage change until [`set_t`](FrontTune::set_t) allocates a
    /// tape again.
    ///
    /// # Safety
    ///
    /// No tape of this value is pending on the device; a live tape (asserted).
    ///
    /// # Complexity
    ///
    /// One queue drain and `O(1)` destroys.
    pub unsafe fn release_tape(&mut self, g: &GpuCtx) {
        assert!(self.tape_live, "FrontTune::release_tape: no tape");
        g.vk.free_handles(&self.tape_bufs().handles());
        self.tape_live = false;
        self.forward.clear();
        self.backward.clear();
    }

    /// Allocate the tape buffers at `t` columns after a release; `set_t` calls it.
    ///
    /// # Safety
    ///
    /// `g` is a live device context and no tape is live (asserted).
    ///
    /// # Complexity
    ///
    /// `O(1)` allocations and `O(t·(d + nh·hd + nkv·hd))` device words.
    unsafe fn alloc_tape(&mut self, g: &GpuCtx, t: usize) {
        assert!(!self.tape_live, "FrontTune::alloc_tape: tape live");
        assert!(
            t > 0 && t <= self.max_t && t % self.shape.n_ctx == 0,
            "FrontTune::alloc_tape: {t} columns not a nonzero multiple of {} below {}",
            self.shape.n_ctx,
            self.max_t
        );
        let b = TapeBufs::alloc(g, self.shape, t);
        self.x = b.x;
        self.n1 = b.n1;
        self.pq = b.pq;
        self.pk = b.pk;
        self.pv = b.pv;
        self.q = b.q;
        self.k = b.k;
        self.ao = b.ao;
        self.klse = b.klse;
        self.dao = b.dao;
        self.dqf = b.dqf;
        self.dkf = b.dkf;
        self.dv = b.dv;
        self.lse = b.lse;
        self.dsum = b.dsum;
        self.da = b.da;
        self.dq_rot = b.dq_rot;
        self.dk_rot = b.dk_rot;
        self.amax = b.amax;
        self.dn1 = b.dn1;
        self.dx = b.dx;
        self.dres = b.dres;
        self.dgr = b.dgr;
        self.tape_t = t;
        self.tape_live = true;
    }

    /// Set the tape width: `t` columns per step, a nonzero multiple of `n_ctx` at most the
    /// allocation's [`FrontTune::max_t`]. Allocates the tape at the new width when none is live or
    /// the live one has another width, then rebuilds all three tapes. Every parameter, latent and
    /// Adam moment is untouched, so one tuner serves a `T = batch·seq` non-fact phase and a
    /// `T = seq` fact phase.
    ///
    /// # Safety
    ///
    /// No tape is pending on the device.
    ///
    /// # Complexity
    ///
    /// `O(1)` pipelines and descriptor sets; on a width change `O(t·(d + nh·hd + nkv·hd))` device
    /// words, otherwise no allocation.
    pub unsafe fn set_t(&mut self, g: &GpuCtx, t: usize) {
        assert!(
            t > 0 && t <= self.max_t && t % self.shape.n_ctx == 0,
            "FrontTune::set_t: {t} columns not a nonzero multiple of {} below {}",
            self.shape.n_ctx,
            self.max_t
        );
        if !self.tape_live || self.tape_t != t {
            if self.tape_live {
                self.release_tape(g);
            }
            self.alloc_tape(g, t);
        }
        self.retape(g, t);
        for tape in [Tape::Fwd, Tape::Bwd, Tape::Train] {
            self.record(g, tape);
        }
    }

    /// The tape width in columns.
    #[must_use]
    pub fn t(&self) -> usize {
        self.shape.t()
    }

    /// The allocation's largest tape width; [`FrontTune::set_t`] refuses above it.
    #[must_use]
    pub fn max_t(&self) -> usize {
        self.max_t
    }

    /// Record one of the three tapes; [`FrontTune::run`] resubmits it. The buffer is reset first.
    ///
    /// # Safety
    ///
    /// Called from [`FrontTune::new`]; no tape of this value is pending on the device.
    ///
    /// # Complexity
    ///
    /// `O(1)` host work; the recorded tape carries `O(1)` dispatches.
    unsafe fn record(&self, g: &GpuCtx, tape: Tape) {
        let vk = g.vk;
        assert!(self.tape_live, "FrontTune::record: tape released");
        let cb = match tape {
            Tape::Fwd => self.cb_fwd,
            Tape::Bwd => self.cb_bwd,
            Tape::Train => self.cb_train,
        };
        vk.reset_cb(cb);
        vk.begin(cb);
        if tape == Tape::Train {
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 8,
            };
            (vk.copy_buffer)(cb, self.bias_stage.buf, self.bias_buf, 1, &region);
            vk.barrier(
                cb,
                STAGE_TRANSFER,
                STAGE_COMPUTE,
                ACCESS_TRANSFER_WRITE,
                ACCESS_SHADER_READ,
            );
        }
        for (k, steps) in self.materialise.iter().enumerate() {
            if !self.factor[k] {
                continue;
            }
            for s in steps {
                rec_step(vk, cb, s);
            }
        }
        for s in &self.forward {
            rec_step(vk, cb, s);
        }
        if tape != Tape::Fwd {
            for s in &self.backward {
                rec_step(vk, cb, s);
            }
            for k in 0..3 {
                if self.factor[k] {
                    for s in &self.factor_bwd[k] {
                        rec_step(vk, cb, s);
                    }
                }
                if tape == Tape::Train && self.train[k] {
                    if self.factor[k] {
                        for s in &self.adam_fact[k] {
                            rec_step(vk, cb, s);
                        }
                    } else {
                        rec_step(vk, cb, &self.adam_dense[k]);
                    }
                }
            }
        }
        check((vk.end_cb)(cb), "vkEndCommandBuffer");
    }

    /// Copy `data` into the device buffer `dst` through the staging buffer.
    ///
    /// # Safety
    ///
    /// `dst` holds at least `data.len()` f32.
    unsafe fn put(&self, g: &GpuCtx, dst: Handle, data: &[f32]) {
        upload(g, self.xfer, &self.stage, dst, data);
    }

    /// Read `n` f32 of the device buffer `src`.
    ///
    /// # Safety
    ///
    /// `src` holds at least `n` f32.
    unsafe fn get(&self, g: &GpuCtx, src: Handle, n: usize) -> Vec<f32> {
        download(g, self.xfer, &self.rb, src, n)
    }

    /// Load the three factors (`[q, k, v]`) and the two norm gains, zero every moment and restart
    /// the step count.
    ///
    /// # Safety
    ///
    /// The factors match the shape's dimensions and rank (asserted); no tape is pending.
    ///
    /// # Complexity
    ///
    /// `O(Σ (out + inn)·rank + d)` words copied.
    pub unsafe fn load(&mut self, g: &GpuCtx, factors: &[HostFactor], g1: &[f32], gn: &[f32]) {
        assert_eq!(factors.len(), 3, "front load: three factors");
        assert_eq!(
            (g1.len(), gn.len()),
            (self.shape.d, 2 * self.shape.hd),
            "front load: gains"
        );
        for (k, hf) in factors.iter().enumerate() {
            self.load_factor(g, k, hf);
        }
        self.put(g, self.g1, g1);
        self.put(g, self.gn, gn);
        self.step_no = 0;
    }

    /// Record into `cb` the device form of [`FrontTune::load`]: the three factors and the gains
    /// `g1`, `gn` copied from `store` at word `at` onward, every moment zeroed, the step count
    /// restarted. Returns the word after the front's image.
    ///
    /// # Safety
    ///
    /// `store` holds the image from `at`; `cb` is recording and no tape is pending.
    ///
    /// # Complexity
    ///
    /// `O(1)` host work; `O(Σ (out + inn)·(rank + 1) + d)` words moved on the device.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "word offsets index a u64 byte offset"
    )]
    pub(super) unsafe fn record_swap(
        &mut self,
        vk: &Vk,
        cb: CommandBuffer,
        store: Handle,
        at: usize,
    ) -> usize {
        let mut at = at;
        for k in 0..3 {
            at = record_factor_swap(vk, cb, store, at, &self.factors[k], &self.moments[k]);
        }
        for (dst, n) in [(self.g1, self.shape.d), (self.gn, 2 * self.shape.hd)] {
            let region = BufferCopy {
                src_offset: (at * 4) as u64,
                dst_offset: 0,
                size: (n * 4) as u64,
            };
            (vk.copy_buffer)(cb, store, dst, 1, &region);
            at += n;
        }
        self.step_no = 0;
        at
    }

    /// Put slot `k`'s factor and zero its four moment pairs.
    ///
    /// # Safety
    ///
    /// `hf` matches slot `k`'s dimensions and rank (asserted); no tape is pending.
    ///
    /// # Complexity
    ///
    /// `O((out + inn)·rank + out + inn)` words copied.
    pub unsafe fn load_factor(&mut self, g: &GpuCtx, k: usize, hf: &HostFactor) {
        let fa = &self.factors[k];
        assert_eq!(
            (fa.out, fa.inn, fa.rank),
            (hf.out, hf.inn, hf.rank),
            "front load_factor {k}: shape"
        );
        upload_factor(g, self.xfer, &self.stage, fa, hf, &self.moments[k]);
    }

    /// Put slot `k`'s dense `W` (`out × inn`, row-major) into its `w` buffer and zero that slot's
    /// dense moments. Leaves the stage as it is.
    ///
    /// The reference's still-dense `nn.Linear`s are trained in place (`tune_nonfact`,
    /// `compress_block.py:58-62`), before their own factorisation replaces them.
    ///
    /// # Safety
    ///
    /// `w` has slot `k`'s `out·inn` words (asserted); no tape is pending.
    ///
    /// # Complexity
    ///
    /// `O(out·inn)` words copied, three times.
    pub unsafe fn load_dense(&mut self, g: &GpuCtx, k: usize, w: &[f32]) {
        let fa = &self.factors[k];
        assert_eq!(w.len(), fa.out * fa.inn, "front load_dense {k}: shape");
        upload_dense(g, self.xfer, &self.stage, fa, w, &self.dense_moments[k]);
    }

    /// Set the stage: `factor[k]` places slot `k`'s `W` in its latents (`true`) or in its `w`
    /// buffer (`false`), and `train[k]` puts slot `k` in the trained set — it updates its factor's
    /// latents and scales when `factor[k]`, or its dense `W` when not. A slot outside the set keeps
    /// its parameters and moments bit-identical. Re-records all three tapes.
    ///
    /// # Safety
    ///
    /// No tape is pending on the device.
    ///
    /// # Complexity
    ///
    /// `O(1)` host work; three tapes re-recorded.
    pub unsafe fn set_stage(&mut self, g: &GpuCtx, factor: [bool; 3], train: [bool; 3]) {
        self.factor = factor;
        self.train = train;
        for t in [Tape::Fwd, Tape::Bwd, Tape::Train] {
            self.record(g, t);
        }
    }

    /// Re-record the evaluation tape with the current stage flags — the profiler's hook
    /// ([`crate::gpu::decode::prof_arm`]). Armed, `rec_step` writes a timestamp pair around each
    /// dispatch of this tape; every other tape keeps its unstamped recording.
    ///
    /// # Safety
    ///
    /// No tape of this value is pending on the device.
    ///
    /// # Complexity
    ///
    /// `O(1)` host work; the evaluation tape carries `O(1)` dispatches.
    pub unsafe fn rerecord_fwd(&self, g: &GpuCtx) {
        self.record(g, Tape::Fwd);
    }

    /// As [`FrontTune::rerecord_fwd`], for the backward tape.
    ///
    /// # Safety
    ///
    /// No tape of this value is pending on the device.
    ///
    /// # Complexity
    ///
    /// `O(1)` host work; the backward tape carries `O(1)` dispatches.
    pub unsafe fn rerecord_bwd(&self, g: &GpuCtx) {
        self.record(g, Tape::Bwd);
    }

    /// Set the optimiser constants the Adam steps bake; the moments are kept and the three tapes
    /// are re-recorded. [`AdamHyper::OPTIMI`] is the NanoQuant reference's set.
    ///
    /// # Safety
    ///
    /// No tape is pending on the device.
    ///
    /// # Complexity
    ///
    /// `O(1)` host work; `O(1)` pipelines rebuilt.
    pub unsafe fn set_hyper(&mut self, g: &GpuCtx, h: AdamHyper) {
        self.hyper = h;
        let (lr, ls) = (q32(self.lr[0]), q32(self.lr[1]));
        let [f0, f1, f2] = &self.factors;
        self.adam_fact = [
            super::slot::adam_factor(g, f0, &self.moments[0], self.bias_buf, lr, ls, h),
            super::slot::adam_factor(g, f1, &self.moments[1], self.bias_buf, lr, ls, h),
            super::slot::adam_factor(g, f2, &self.moments[2], self.bias_buf, lr, ls, h),
        ];
        let mut dense = std::array::from_fn(|k| {
            super::slot::adam_dense(
                g,
                &self.factors[k],
                &self.dense_moments[k],
                self.bias_buf,
                lr,
                h,
            )
        });
        std::mem::swap(&mut self.adam_dense, &mut dense);
        for t in [Tape::Fwd, Tape::Bwd, Tape::Train] {
            self.record(g, t);
        }
    }

    /// Set the per-step schedule multiplier `c_t = lr_t/lr_base` every Adam step of a run shares:
    /// entry `t−1` is step `t`'s. An empty vector (the default) keeps each group's base rate.
    ///
    /// # Complexity
    ///
    /// `O(steps)` words held; `O(1)` host work.
    pub fn set_schedule(&mut self, c: Vec<f64>) {
        self.sched = c;
    }

    /// Set the step's columns: the front's input `x` (`T × d`) and the output cotangent `dao`
    /// (`T × nh·hd`), both row-major.
    ///
    /// # Safety
    ///
    /// The slices have the shape's lengths (asserted); no tape is pending.
    ///
    /// # Complexity
    ///
    /// `O(T·(d + nh·hd))` words copied, each through one submission.
    pub unsafe fn batch(&mut self, g: &GpuCtx, x: &[f32], dao: &[f32]) {
        assert!(self.tape_live, "FrontTune::batch: tape released");
        let (t, d, qw) = (self.shape.t(), self.shape.d, self.shape.qw());
        assert_eq!((x.len(), dao.len()), (t * d, t * qw), "front batch");
        self.put(g, self.x, x);
        self.put(g, self.dao, dao);
    }

    /// Resubmit `tape`; the training tape first advances the Adam bias corrections.
    ///
    /// # Safety
    ///
    /// [`FrontTune::load`] and [`FrontTune::batch`] have run; no tape is pending.
    ///
    /// # Complexity
    ///
    /// One submission of the tape's `O(T·n_ctx·nh·hd + T·d·(nh·hd + nkv·hd) + Σ out·inn·rank)`
    /// multiply-adds.
    unsafe fn run(&mut self, g: &GpuCtx, tape: Tape) {
        assert!(self.tape_live, "FrontTune::run: tape released");
        if tape == Tape::Train {
            self.step_no += 1;
            let t = self.step_no;
            let (b1t, rbc2) = match self.sched.get(t as usize - 1) {
                Some(&c) => adam_scheduled_bias(self.hyper, t, c),
                None => self.hyper.bias_corrections(t),
            };
            *self.bias_stage.ptr = b1t;
            *self.bias_stage.ptr.add(1) = rbc2;
        }
        let cb = match tape {
            Tape::Fwd => self.cb_fwd,
            Tape::Bwd => self.cb_bwd,
            Tape::Train => self.cb_train,
        };
        g.vk.submit_wait(cb);
    }

    /// The evaluation pass: materialise the factors, then the forward. Leaves `ao` holding the
    /// attention output.
    ///
    /// # Safety
    ///
    /// [`FrontTune::load`] and [`FrontTune::batch`] have run; no tape is pending.
    pub unsafe fn forward(&mut self, g: &GpuCtx) {
        self.run(g, Tape::Fwd);
    }

    /// The backward from the output cotangent `dao`: materialise, forward, the three backward
    /// dispatches and the three dense weight adjoints, leaving every slot's factor gradients in
    /// its `grad` buffers and touching no parameter.
    ///
    /// # Safety
    ///
    /// `dao` is `T·nh·hd` words (asserted); no tape is pending.
    pub unsafe fn backward(&mut self, g: &GpuCtx, dao: &[f32]) {
        assert!(self.tape_live, "FrontTune::backward: tape released");
        assert_eq!(
            dao.len(),
            self.shape.t() * self.shape.qw(),
            "front backward"
        );
        self.put(g, self.dao, dao);
        self.run(g, Tape::Bwd);
    }

    /// One training step from the `dao` [`FrontTune::batch`] uploaded: the backward, then Adam over
    /// the three slots' latents and scales.
    ///
    /// # Safety
    ///
    /// [`FrontTune::load`] and [`FrontTune::batch`] have run; no tape is pending.
    pub unsafe fn train(&mut self, g: &GpuCtx) {
        self.run(g, Tape::Train);
    }

    /// The attention output `ao` (`T × nh·hd`) buffer, without a download.
    #[must_use]
    pub fn ao(&self) -> Handle {
        self.ao
    }

    /// The front's input `x` (`T × d`) and the output cotangent `dao` (`T × nh·hd`) the tapes read,
    /// for a caller that fills them by a device copy rather than through [`FrontTune::batch`].
    #[must_use]
    pub fn cols(&self) -> (Handle, Handle) {
        (self.x, self.dao)
    }

    /// Slot `k`'s materialised weight, `out × inn`: the dense `W` while `factor[k]` is false and the
    /// materialised factor after a pass, the same buffer [`BlockTune::weight`] reads.
    ///
    /// # Safety
    ///
    /// A pass has completed.
    ///
    /// # Complexity
    ///
    /// `O(out·inn)` words downloaded.
    #[must_use]
    pub unsafe fn weight(&self, g: &GpuCtx, k: usize) -> Vec<f32> {
        let fa = &self.factors[k];
        self.get(g, fa.w, fa.out * fa.inn)
    }

    /// The output cotangent `dao` (`T × nh·hd`) buffer the backward reads.
    #[must_use]
    pub fn dao(&self) -> Handle {
        self.dao
    }

    /// The front's input adjoint `dx` (`T × d`), valid after a backward: `rmsnorm_bwd(x, g1, dn1)`
    /// plus [`FrontTune::dres`]. It is the layer input's cotangent, so it is the previous layer's
    /// `dy` in a chain ([`chain`](super::chain)).
    #[must_use]
    pub fn dx(&self) -> Handle {
        self.dx
    }

    /// The residual adjoint `dres` (`T × d`) the backward adds to `dx`: the block's `dh`, which the
    /// caller copies in by a device copy ([`chain`](super::chain)). Zeroed at construction.
    #[must_use]
    pub fn dres(&self) -> Handle {
        self.dres
    }

    /// Run the backward tape alone, over the `dao` and `dres` buffers a caller filled by device
    /// copies, leaving `dx` holding the input adjoint.
    ///
    /// # Safety
    ///
    /// [`FrontTune::load`] has run and no tape is pending.
    ///
    /// # Complexity
    ///
    /// One submission of the backward's `O(T·n_ctx·nh·hd + T·d·(nh·hd + nkv·hd) + Σ out·inn·rank)`
    /// multiply-adds.
    pub unsafe fn backward_cols(&mut self, g: &GpuCtx) {
        self.run(g, Tape::Bwd);
    }

    /// The attention output `ao` of the last pass, `T × nh·hd`.
    ///
    /// # Safety
    ///
    /// A pass has completed.
    #[must_use]
    pub unsafe fn output(&self, g: &GpuCtx) -> Vec<f32> {
        assert!(self.tape_live, "FrontTune::output: tape released");
        self.get(g, self.ao, self.shape.t() * self.shape.qw())
    }

    /// The three factors' current latents and scales.
    ///
    /// # Safety
    ///
    /// The device is idle.
    #[must_use]
    pub unsafe fn factors(&self, g: &GpuCtx) -> Vec<HostFactor> {
        self.factors
            .iter()
            .map(|fa| HostFactor {
                out: fa.out,
                inn: fa.inn,
                rank: fa.rank,
                u: self.get(g, fa.p[0], fa.out * fa.rank),
                vt: self.get(g, fa.p[1], fa.inn * fa.rank),
                s_post: self.get(g, fa.p[2], fa.out),
                s_pre: self.get(g, fa.p[3], fa.inn),
            })
            .collect()
    }

    /// The two scale gradients of the last backward, `[slot][s_post, s_pre]`, `O(out + inn)` words
    /// each — the KD driver's read, which does not need the latent gradients next to them.
    ///
    /// # Safety
    ///
    /// [`FrontTune::backward_cols`] has completed and no submission is pending.
    ///
    /// # Complexity
    ///
    /// `O(Σ (out + inn))` words downloaded: 22 528 at Qwen3-0.6B's geometry, 90 KiB.
    pub(crate) unsafe fn scale_grads(&self, g: &GpuCtx) -> Vec<[Vec<f32>; 2]> {
        self.factors
            .iter()
            .map(|fa| {
                [
                    self.get(g, fa.grad[2], fa.out),
                    self.get(g, fa.grad[3], fa.inn),
                ]
            })
            .collect()
    }
}

#[cfg(test)]
impl FrontTune {
    /// The factor gradients of the last backward, `[slot][u, vt, s_post, s_pre]`.
    ///
    /// # Safety
    ///
    /// A backward has completed.
    pub(crate) unsafe fn grads(&self, g: &GpuCtx) -> Vec<[Vec<f32>; 4]> {
        self.factors
            .iter()
            .map(|fa| {
                let n = [fa.out * fa.rank, fa.inn * fa.rank, fa.out, fa.inn];
                [0, 1, 2, 3].map(|j| self.get(g, fa.grad[j], n[j]))
            })
            .collect()
    }

    /// The dense `W` of slot `k` (`out × inn`).
    ///
    /// # Safety
    ///
    /// A pass has completed.
    unsafe fn dense_w(&self, g: &GpuCtx, k: usize) -> Vec<f32> {
        let fa = &self.factors[k];
        self.get(g, fa.w, fa.out * fa.inn)
    }

    /// The dense `W` gradient of slot `k` from the last backward, `out × inn`.
    ///
    /// # Safety
    ///
    /// A backward has completed.
    pub(crate) unsafe fn dense_grad(&self, g: &GpuCtx, k: usize) -> Vec<f32> {
        let fa = &self.factors[k];
        self.get(g, fa.dw, fa.out * fa.inn)
    }

    /// Every parameter and moment word of slot `k` in its current form — the four factor buffers
    /// with their moment pairs, or the dense `W` with its pair — as bits.
    ///
    /// # Safety
    ///
    /// The device is idle.
    pub(super) unsafe fn slot_words(&self, g: &GpuCtx, k: usize) -> Vec<u32> {
        let fa = &self.factors[k];
        let n = [fa.out * fa.rank, fa.inn * fa.rank, fa.out, fa.inn];
        let mut src: Vec<(Handle, usize)> = Vec::new();
        if self.factor[k] {
            for j in 0..4 {
                src.push((fa.p[j], n[j]));
                src.push((self.moments[k][j][0], n[j]));
                src.push((self.moments[k][j][1], n[j]));
            }
        } else {
            src.push((fa.w, fa.out * fa.inn));
            src.push((self.dense_moments[k][0], fa.out * fa.inn));
            src.push((self.dense_moments[k][1], fa.out * fa.inn));
        }
        let mut words = Vec::new();
        for (h, len) in src {
            words.extend(self.get(g, h, len).iter().map(|v| v.to_bits()));
        }
        words
    }
}

#[cfg(test)]
mod tests;
