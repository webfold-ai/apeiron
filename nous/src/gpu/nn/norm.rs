//! simt_nn::norm — the norm/GEMV fusion family: the standalone RMSNorm, the rmsnorm-co-reduced
//! GEMV (`gemv_norm`, `gemv_actq`, `gemv_dp4a_norm`, carrier the dial), the quantized SiLU·mul
//! and vector quantizer, and the chart embed gather. Cut verbatim from `simt_nn.rs`.

use super::*;

// ── [DEC-PDL] device-scope completion counters (DECODE-ATTRIB T8/T9) ───────────────────────────
//
// Vulkan has no programmatic dependent launch. The decode path's equivalent is: a producer
// dispatch's workgroups each release-increment one shared counter word after their last store; the
// consumer dispatch's lane 0 spin-waits (CAPPED) on an acquire load of that word before it reads
// the activation the producer wrote. A node carries a *role set* (`Pdl`) — it may produce for one
// edge and consume another at once (T9): `gu` consumes the `o → gu` counter and produces the
// `gu → dn` counter; `dn` consumes `gu → dn` and produces `dn → qkv`. The set is a per-node
// property set by `record_layer`; a node with no role emits byte-identical SPIR-V to the pre-PDL
// path.
//
// Hang safety (desktop GPU): every spin is bounded by `PDL_SPIN_CAP`. A workgroup that trips the
// cap increments `ovf[0]` and lets the kernel retire (following `simt_nn/gridsync.rs`). A tripped
// cap is reported as INVALID, never as a cheap edge.
std::thread_local! {
    static PDL: std::cell::Cell<Pdl> = std::cell::Cell::new(Pdl::NONE);
}

/// `[DEC-PDL]` one node's role set. `flags` names the roles; the handle fields carry the counter
/// buffer for each. `record_layer` fills it in before a dispatcher builds a node; the dispatcher
/// appends the listed buffers in the emitter's binding order (below) and clears it after the build.
#[derive(Clone, Copy)]
pub struct Pdl {
    pub flags: u8,
    /// consumer spin target (the producer's workgroup count).
    pub target: u32,
    /// producer counter.
    pub prod: u64,
    /// consumer counter.
    pub cons: u64,
    /// consumer overflow word (shared across every consumer).
    pub ovf: u64,
    /// first reset counter.
    pub r0: u64,
    /// second reset counter.
    pub r1: u64,
    /// grid-barrier counter (`PDL_GRIDBAR`): one zeroed word, self-resetting.
    pub bar: u64,
}

impl Pdl {
    /// No roles: the pre-PDL kernel.
    pub const NONE: Pdl = Pdl {
        flags: 0,
        target: 0,
        prod: 0,
        cons: 0,
        ovf: 0,
        r0: 0,
        r1: 0,
        bar: 0,
    };
}

/// Role bits for [`Pdl::flags`].
pub const PDL_PRODUCER: u8 = 1;
pub const PDL_CONSUMER: u8 = 2;
pub const PDL_RESET: u8 = 4;
pub const PDL_RESET2: u8 = 8;
/// The node distributes its residual reduce over its workgroups and joins them with an
/// intra-dispatch grid barrier on [`Pdl::bar`] (binding after every other PDL counter).
pub const PDL_GRIDBAR: u8 = 16;

/// Set the role set for the NEXT kernel a dispatcher emits. Every `make_*` (and the tail's
/// `final_norm_step`) clears it after the build, so a node outside these edges emits the unchanged
/// kernel.
pub fn pdl_begin(p: Pdl) {
    PDL.with(|c| c.set(p));
}

/// Clear the role set (used by a dispatcher after its `emit`, and by a caller with no PDL node).
pub fn pdl_clear() {
    PDL.with(|c| c.set(Pdl::NONE));
}

/// The active role set (`record_layer`'s marker, read by a dispatcher to size its binding list).
pub fn pdl_info() -> Pdl {
    PDL.with(|c| c.get())
}

/// The active role bits.
pub fn pdl_flags() -> u8 {
    PDL.with(|c| c.get().flags)
}

// Every counter is the next free SSBO binding of its node, in the node shape's canonical append
// order; an absent role shifts every later one down, and both the host (`make_fused_gemv` /
// `make_actq_gemv`) and the emitter compute the index from the same order and the same role bits:
//
//   node                       shape (base)  append order              binding (full role set)
//   o   (actq FlashCombine)    6             [prod, reset0, reset1]   prod 6, r0 7, r1 8
//   dn  (actq SiluMul, no aux) 4             [reset0, cons, ovf, prod] r0 4, cnt 5, ovf 6, prod 7
//   gu/qkv (fused norm residual) 7           [cons, ovf, prod]         cnt 7, ovf 8, prod 9
//   final_norm (rmsnorm tail)  4             [reset0, reset1]          r0 4, r1 5
//
// The `o` producer (6), the `gu` consumer (7/8) and the old `dn` reset (4) are the T8 pins; the
// other indices are new. See `record_layer` for the reset-owner table.
//
// SPIR-V atomics under the default GLSL450 memory model. `gridsync.rs` emits the same ops on this
// device; the device requests `vulkan_memory_model_device_scope` (`gpu/vulkan.rs`).
const PDL_OP_ATOMIC_LOAD: u32 = 227;
const PDL_OP_ATOMIC_STORE: u32 = 228;
const PDL_OP_ATOMIC_IADD: u32 = 234;
const PDL_SCOPE_DEVICE: u32 = 1;
/// `AcquireRelease | UniformMemory` — the RMW's semantics.
const PDL_SEM_ACQREL: u32 = 0x48;
/// `Acquire | UniformMemory`. `OpAtomicLoad` may not carry Release or AcquireRelease.
const PDL_SEM_ACQ: u32 = 0x42;
/// `Release | UniformMemory`. `OpAtomicStore` may not carry Acquire or AcquireRelease.
const PDL_SEM_REL: u32 = 0x44;
/// Re-reads before a spinning workgroup gives up; a healthy edge resolves in a handful of reads.
const PDL_SPIN_CAP: u32 = 1 << 16;

/// Pointer to `buf[idx]` as a `uint` StorageBuffer pointer.
fn pdl_word_ptr(kb: &mut Kb, buf: u32, idx: u32) -> u32 {
    let p = kb.ptr_sb_u;
    let z = kb.cu(0);
    kb.e(OP_ACCESS_CHAIN, p, &[buf, z, idx])
}

/// Producer: lane 0 of every workgroup release-increments `cnt[0]` after the workgroup's stores.
fn pdl_producer(kb: &mut Kb, cnt: u32, tid: u32) {
    // No workgroup barrier: the release on the RMW orders lane 0's OWN prior store to `out`, and
    // every lane stores the same row value, so lane 0's store carries the workgroup's row.
    let z = kb.cu(0);
    let is0 = kb.e(OP_IEQ, kb.bool_t, &[tid, z]);
    kb.iff(is0, |mut kb| {
        let word = pdl_word_ptr(&mut kb, cnt, z);
        let sc = kb.cu(PDL_SCOPE_DEVICE);
        // AcquireRelease, not Release: the increments form an RMW release sequence, and an acquire
        // that reads the final count must synchronize with every workgroup's store (the same
        // `SEM_DEV_ACQREL` the `gridsync.rs` grid barrier uses for its arrival count).
        let sem = kb.cu(PDL_SEM_ACQREL);
        let one = kb.cu(1);
        let _ = kb.e(PDL_OP_ATOMIC_IADD, kb.uint, &[word, sc, sem, one]);
        kb
    });
}

/// Consumer: lane 0 spin-waits (CAPPED) on an acquire load of `cnt[0]` until it reaches `target`,
/// then a workgroup barrier releases the rest. A give-up increments `ovf[0]` and is INVALID.
fn pdl_consumer(kb: &mut Kb, cnt: u32, ovf: u32, target: u32, tid: u32) {
    let z = kb.cu(0);
    let is0 = kb.e(OP_IEQ, kb.bool_t, &[tid, z]);
    kb.iff(is0, |mut kb| {
        pdl_spin(&mut kb, cnt, ovf, target);
        kb
    });
    kb.wg_barrier();
}

/// The capped acquire-spin on `cnt[0] >= target`, run by one lane; a give-up increments `ovf[0]`.
fn pdl_spin(kb: &mut Kb, cnt: u32, ovf: u32, target: u32) {
    let z = kb.cu(0);
    {
        let word = pdl_word_ptr(kb, cnt, z);
        let sc = kb.cu(PDL_SCOPE_DEVICE);
        let sl = kb.cu(PDL_SEM_ACQ);
        let tgt = kb.cu(target);
        let cap = kb.cu(PDL_SPIN_CAP);
        let ctr = kb.fvar_u();
        kb.store_var(ctr, z);
        let (hdr, chk, bod, cont, merge) = (kb.id(), kb.id(), kb.id(), kb.id(), kb.id());
        kb.ins(OP_BRANCH, &[hdr]);
        kb.ins(OP_LABEL, &[hdr]);
        kb.ins(OP_LOOP_MERGE, &[merge, cont, 0]);
        kb.ins(OP_BRANCH, &[chk]);
        kb.ins(OP_LABEL, &[chk]);
        let i = kb.load_var_u(ctr);
        let got = kb.e(PDL_OP_ATOMIC_LOAD, kb.uint, &[word, sc, sl]);
        let ready = kb.e(OP_UGE, kb.bool_t, &[got, tgt]);
        let over = kb.e(OP_UGE, kb.bool_t, &[i, cap]);
        let stop = kb.e(OP_LOGICAL_OR, kb.bool_t, &[ready, over]);
        let go = kb.e(OP_LOGICAL_NOT, kb.bool_t, &[stop]);
        kb.ins(OP_BRANCH_CONDITIONAL, &[go, bod, merge]);
        kb.ins(OP_LABEL, &[bod]);
        kb.ins(OP_BRANCH, &[cont]);
        kb.ins(OP_LABEL, &[cont]);
        let i2 = kb.load_var_u(ctr);
        let one = kb.cu(1);
        let inext = kb.iadd(i2, one);
        kb.store_var(ctr, inext);
        kb.ins(OP_BRANCH, &[hdr]);
        kb.ins(OP_LABEL, &[merge]);
        // record a give-up: a capped spin is an INVALID edge, not a cheap one
        let i3 = kb.load_var_u(ctr);
        let tripped = kb.e(OP_UGE, kb.bool_t, &[i3, cap]);
        kb.iff(tripped, |mut kb| {
            let ow = pdl_word_ptr(&mut kb, ovf, z);
            let sc2 = kb.cu(PDL_SCOPE_DEVICE);
            let sa = kb.cu(PDL_SEM_ACQREL);
            let one2 = kb.cu(1);
            let _ = kb.e(PDL_OP_ATOMIC_IADD, kb.uint, &[ow, sc2, sa, one2]);
            kb
        });
    }
}

/// Intra-dispatch grid barrier over `w` workgroups on the zeroed word `cnt[0]`: a workgroup
/// barrier orders every lane's prior stores before lane 0's device-scope release-increment
/// (arrive); lane 0 spins until `cnt[0] >= w`; every workgroup then increments again (depart) and
/// the one that reads `2w - 1` release-stores 0, so the word is zero for the next token with no
/// outside reset owner. All `w` workgroups must be co-resident (`w <= 4 x 84` here); a capped spin
/// records `ovf[0]` and is INVALID. O(1) device atomics per workgroup; `w` workgroups join.
fn pdl_grid_barrier(kb: &mut Kb, cnt: u32, ovf: u32, w: u32, tid: u32) {
    kb.wg_barrier();
    let z = kb.cu(0);
    let is0 = kb.e(OP_IEQ, kb.bool_t, &[tid, z]);
    kb.iff(is0, |mut kb| {
        let word = pdl_word_ptr(&mut kb, cnt, z);
        let sc = kb.cu(PDL_SCOPE_DEVICE);
        let sem = kb.cu(PDL_SEM_ACQREL);
        let one = kb.cu(1);
        let _ = kb.e(PDL_OP_ATOMIC_IADD, kb.uint, &[word, sc, sem, one]);
        pdl_spin(&mut kb, cnt, ovf, w);
        let word2 = pdl_word_ptr(&mut kb, cnt, z);
        let sc2 = kb.cu(PDL_SCOPE_DEVICE);
        let sem2 = kb.cu(PDL_SEM_ACQREL);
        let one2 = kb.cu(1);
        let old = kb.e(PDL_OP_ATOMIC_IADD, kb.uint, &[word2, sc2, sem2, one2]);
        let cl = kb.cu(2 * w - 1);
        let last = kb.e(OP_IEQ, kb.bool_t, &[old, cl]);
        kb.iff(last, |mut kb| {
            let word3 = pdl_word_ptr(&mut kb, cnt, z);
            let sc3 = kb.cu(PDL_SCOPE_DEVICE);
            let sr = kb.cu(PDL_SEM_REL);
            kb.ins(PDL_OP_ATOMIC_STORE, &[word3, sc3, sr, z]);
            kb
        });
        kb
    });
    kb.wg_barrier();
}

/// Reset: lane 0 release-stores 0 into `cnt[0]`. The reset owner is ordered after every consumer
/// spin on that counter (see the reset-owner table in `record_layer`), so the next token's producer
/// starts from zero.
fn pdl_reset(kb: &mut Kb, cnt: u32, tid: u32) {
    let z = kb.cu(0);
    let is0 = kb.e(OP_IEQ, kb.bool_t, &[tid, z]);
    kb.iff(is0, |mut kb| {
        let word = pdl_word_ptr(&mut kb, cnt, z);
        let sc = kb.cu(PDL_SCOPE_DEVICE);
        let sr = kb.cu(PDL_SEM_REL);
        kb.ins(PDL_OP_ATOMIC_STORE, &[word, sc, sr, z]);
        kb
    });
}

/// **Parametric RMSNorm — ONE dispatch of ONE workgroup**, the norm node for every decode site.
/// LocalSize 256, dispatched (1,1,1): each thread folds a strided partial sum of squares, a
/// shared-memory tree reduce closes it, every thread computes `1/√(Σ/n+eps)` and scales its
/// strided slice. Three flags select the site:
/// - `residual = Some(res_segs)` first folds the split-K stage-2 residual `Σ_{s<res_segs}
///   res[s·n+i]` into x in place (`SplitReduce.stage2_is_the_same_fold`; `res_segs = 1` is a plain
///   residual vector) — binding 2 = res.
/// - `quantize_out = true` scales into shared `nrm[]` and emits the DP4A activation chart in place
///   (`block_scale`+`actquant_pack` folded in, the f32 never lands in global) → bindings xq,
///   scales, xs; `false` scales `out[i] = x[i]·inv·g[i]` to a global f32 buffer (the f16-carrier
///   path). Bindings, in order: 0 = x, 1 = g, [2 = res if residual], then {out} | {xq, scales, xs}.
pub fn rmsnorm_module(
    n: u32,
    eps: f32,
    dpw: u32,
    residual: Option<u32>,
    quantize_out: bool,
) -> Vec<u32> {
    const WG: u32 = 256;
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let g = k.ssbo_f(1);
    let mut b = 2;
    let res = residual.map(|_| {
        let r = k.ssbo_f(b);
        b += 1;
        r
    });
    let (xq, scales, xs, out) = if quantize_out {
        (k.ssbo_u(b), k.ssbo_f(b + 1), k.ssbo_f(b + 2), 0)
    } else {
        (0, 0, 0, k.ssbo_f(b))
    };
    let (shv, shp) = k.shared_f32(WG);
    let (nrm, nrmp, sint) = if quantize_out {
        let (nrm, nrmp) = k.shared_f32(n);
        (nrm, nrmp, k.sint_ty())
    } else {
        (0, 0, 0)
    };
    let tid = k.gid_comp(0); // one workgroup: gid.x == local id
    let cwg = k.cu(WG);
    let cn = k.cu(n);
    // residual add (the folded stage-2 reduce), in place, same-lane
    if let (Some(res), Some(res_segs)) = (res, residual) {
        k.loop_step(tid, cn, cwg, |k, i| {
            let xv = k.load_f(x, i);
            let rv = if res_segs <= 1 {
                k.load_f(res, i)
            } else {
                let acc = k.fvar_f();
                let z = k.cf(0.0);
                k.store_var(acc, z);
                let c0 = k.cu(0);
                let cseg = k.cu(res_segs);
                k.loop_u(c0, cseg, |mut k, s| {
                    let cnn = k.cu(n);
                    let base = k.imul(s, cnn);
                    let idx = k.iadd(base, i);
                    let p = k.load_f(res, idx);
                    let a0 = k.load_var_f(acc);
                    let a1 = k.fadd(a0, p);
                    k.store_var(acc, a1);
                    k
                });
                k.load_var_f(acc)
            };
            let s = k.fadd(xv, rv);
            k.store_f(x, i, s);
        });
    }
    // strided partial sum of squares → shared tree reduce → inv rms → scale
    if quantize_out {
        k.rmsnorm_wg(x, g, shv, shp, n, eps, tid, WG, NormOut::Shared(nrm, nrmp));
        k.wg_barrier();
        k.emit_quantize_from_shared(nrm, nrmp, xq, scales, xs, n, dpw, sint, tid, WG, None);
    } else {
        k.rmsnorm_wg(x, g, shv, shp, n, eps, tid, WG, NormOut::Global(out));
    }
    // ── [DEC-PDL] the tail reset: `final_norm_step` zeroes the last layer's `gu → dn` (and, when
    //    the E3 edge exists, `dn → qkv`) counters behind the kept `dn → tail` barrier, so the next
    //    token's replay starts them at zero. The binding is the module's next free SSBO. ──
    let pdl = pdl_info();
    if pdl.flags & PDL_RESET != 0 {
        let nbind = if quantize_out { b + 3 } else { b + 1 };
        let r0 = k.ssbo_u(nbind);
        pdl_reset(&mut k, r0, tid);
        if pdl.flags & PDL_RESET2 != 0 {
            let r1 = k.ssbo_u(nbind + 1);
            pdl_reset(&mut k, r1, tid);
        }
    }
    k.finish(WG)
}

/// **The RMSNorm co-reduction folded into the DP4A GEMV — a lone reduction never runs alone**
/// (sanguine `FusionHidesLatency.fusion_hides_the_coreduction`). A standalone `rmsnorm_fused_q`
/// is a degree-2 reduction (`Σxᵢ²`, absmax) dispatched at pipeline depth 1 — `lone_reduction_is_
/// latency_bound` makes it `n·L`, MEASURED at 1 GB/s (159µs, ~11% of the decode step). Folded into
/// the consuming gemv — which runs transport-bound at depth `p ≥ L`, the `latency_hidden` regime —
/// the norm's sumsq/absmax reductions issue into the gemv's already-full weight-transport pipe and
/// the entire dependent stall `n·(L−1)` disappears. The megakernel's value was never fewer barriers;
/// it is that **x-in-shared lets the norm ride the gemv's reads**.
///
/// Each workgroup (LocalSize 256, `m.div_ceil(256)` × `segments` groups) recomputes the whole
/// norm+quant over shared x — redundant across WGs but sub-µs and barrier-free relative to the
/// weight transport (this is the co-reduction, NOT a separate latency-bound dispatch). The reduction
/// is byte-identical to `rmsnorm_module(n,eps,dpw,·,true)` at WG=256 (same strided sumsq + 256-tree)
/// and the quantize byte-identical to `emit_quantize_from_shared`, so the fused logits match the
/// `[rmsnorm_fused_q → gemv_dp4a_dyn]` pair bit-for-bit.
///
/// Bindings — `residual = None`: 0 = W (u32 codes, k-packed), 1 = x (f32 residual stream),
/// 2 = γ (ln gain, f32), 3 = OUT (f32), 4 = DM (u32 f16-packed d,m per block·row). `residual =
/// Some(res_segs)`: + 5 = res (f32 branch, split-K `res_segs` partials at `res[s·n+i]`), 6 = x_out
/// (f32, the updated residual stream `x + Σres`). The residual add persists to x_out **≠ x_in**
/// (every WG writes the identical sum — idempotent, no cross-WG read-after-write on x); the caller
/// ping-pongs x_out ↔ x_in. XQ/XS/SX are internal shared (the old separate bindings dissolve). The
/// DP4A inner loop, DM f16 unpack, and `d'·float(Σqx)·sx + m·Σx` epilogue mirror
/// `simt::gemv_dp4a_module_dyn` (dyn_sx form) exactly.
///
/// **Carrier is the dial — one kernel, every precision.** Chart carriers (Q8/Q4/Q2) fold in the
/// DP4A chart (`k % 32 == 0`, binding 4 = DM). Direct carriers (F16/F32) skip the quantize and
/// [`Kb::direct_fold`] the f32 `nrm` against the weight (F16 = `UnpackHalf2x16`, lane `r % 2`) —
/// no DM binding, so `residual`'s res/x_out shift to bindings 4/5. `m % pack == 0`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_norm_module(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    eps: f32,
    residual: Option<u32>,
) -> Vec<u32> {
    gemv_norm_module_sc(m, k, local, segments, carrier, eps, residual, false)
}

/// [`gemv_norm_module`] with the **scale face** chosen — `two_level` reads `sub`/`sup`
/// (0.375 bits/weight of `dm`'s 1.0) and reconstructs the raw Q4_K `(6-bit code, f16 super)`
/// stream exactly, so no value changes. See [`crate::gpu::nn::ChartScale`] and
/// `results/where-the-27b-bits-go.md`.
///
/// **Every binding is unchanged.** `sup` shares `dm`'s buffer at a compile-time element offset
/// (`ChartScale::two_level`), so binding 4 simply holds a different, smaller layout and the
/// residual pair stays at 5,6. The host's only change is to upload
/// [`crate::gpu::nn::two_level_chart_buffer`]'s concatenation instead of `Proj::dm`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_norm_module_sc(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    eps: f32,
    residual: Option<u32>,
    two_level: bool,
) -> Vec<u32> {
    let (rows, ks) = gemv_norm_tile(m, segments, carrier, residual, two_level);
    gemv_norm_module_ks(
        m, k, local, segments, carrier, eps, residual, two_level, rows, ks,
    )
}

/// Rows per workgroup and k-slices of a fused-norm gemv, `(rows, ks)`. `(256, 1)` is the unsliced
/// kernel. The residual-fed `segments == 1` chart gemv runs `(128, 2)` only while the unsliced grid
/// would UNDERFILL this class of device: `m / 256 < 128` workgroups. There the grid doubles to
/// `m / 128` and the 256 lanes k-slice the rows (`ks = 256 / rows`), which is what the 0.5B `gu`
/// (`m = 9728`: 38 → 76) needs. At the 7B `gu` (`m = 37888`) the unsliced grid is already 148
/// workgroups, so the slice only doubles static shared to 48 512 B (the cross-slice partials) and
/// unrolls the whole block loop — one workgroup per SM where unsliced fits two. Every other node
/// gets `(256, 1)`. Measured: P71; the `m / 256 >= 128` refusal is
/// `bench/gpu/1796245065-7b-coop.md`'s `gu` occupancy mechanism.
pub fn gemv_norm_tile(
    m: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    residual: Option<u32>,
    two_level: bool,
) -> (u32, u32) {
    let chart = matches!(
        carrier,
        crate::gpu::simt::Carrier::Q8
            | crate::gpu::simt::Carrier::Q4
            | crate::gpu::simt::Carrier::Q2
            | crate::gpu::simt::Carrier::Q5
    );
    // A forced k-slice (`DEC_KS`) is refuted and removed: at the 7B `gu` it put 1 184 workgroups
    // at `rows = 32` and cost 4.5 % (137.0 vs 142.9 tok/s) while changing `SEQHASH`, so it was
    // neither a win nor bit-identical. The policy below is the only slice point.
    let sliceable = segments == 1
        && !two_level
        && residual.is_some()
        && m >= 8192
        && m.div_ceil(256) < 128
        && chart;
    if !sliceable {
        return (256, 1);
    }
    (128, 2)
}

/// [`gemv_norm_module_sc`] with the row fold split over `ks` k-slices inside the workgroup.
///
/// At `ks = 1` this is the unsliced kernel, byte-identical. At `ks > 1` (only `segments == 1`
/// on a Q8/Q4/Q2/Q5 chart, either scale face) a workgroup owns `R = 256/ks` rows, lane `tid`
/// takes row `wg·R + tid % R` and k-slice `t = tid / R` (a warp's 32 lanes share `t` and read 32
/// consecutive rows, so every weight load stays coalesced), and the grid is `m / R` workgroups
/// instead of `m / 256`.
///
/// Why: at `gu` (m = 9728, k = 896) the unsliced grid is 38 workgroups on this device's 84 SMs, so
/// 38 SMs carry all 6.54 MB of Q5 codes and scales (24 B per 32-weight block). Measured
/// (`DEC_PROF=7`, a temporary fold-only decomposition): the fold costs 8.6 µs per node, about
/// 760 GB/s, against 6.81 µs at 960 GB/s. `ks = 2` puts 76 workgroups on 76 SMs with half the
/// bytes each.
///
/// Bit-identity: slice `t ≥ 1` computes each block's term `s2_b = (d·float(Σqx))·sx + m·xs` with
/// the same instruction sequence as [`Kb::dp4a_chart_fold`] and stores it to shared; slice 0
/// folds its own blocks `acc = 0 + s2_0 + … + s2_{L-1}`, then, after a barrier, continues
/// `acc + s2_L + … + s2_{blocks-1}` from shared, `b` ascending. Every f32 addition is the one the
/// unsliced fold performs, in its order, so the output is bit-identical (no reassociation).
///
/// Cost per lane: `L = ⌈blocks/ks⌉` blocks of loads and DP4A (`L·(32/pack + 1)` words), plus, on
/// slice 0, `blocks − L` shared loads and f32 adds. Shared: `R·(ks−1)·L` f32 for the terms.
#[allow(clippy::too_many_arguments)]
pub fn gemv_norm_module_ks(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    eps: f32,
    residual: Option<u32>,
    two_level: bool,
    rows: u32,
    ks: u32,
) -> Vec<u32> {
    crate::gpu::simt::refuse_lattice("gemv_norm (the fused-norm DP4A gemv)", carrier);
    assert!(
        (rows == 256 && ks == 1)
            || (segments == 1
                && matches!(
                    carrier,
                    crate::gpu::simt::Carrier::Q8
                        | crate::gpu::simt::Carrier::Q4
                        | crate::gpu::simt::Carrier::Q2
                        | crate::gpu::simt::Carrier::Q5
                )),
        "k-slicing is defined for segments == 1 on a Q8/Q4/Q2/Q5 chart only"
    );
    assert!(matches!(ks, 1 | 2 | 4 | 8), "ks must be 1, 2, 4 or 8");
    assert!(
        rows * ks == 256,
        "rows per workgroup times k-slices must fill the 256 lanes"
    );
    let chart = carrier.is_chart();
    assert!(
        !two_level || chart,
        "the two-level scale face is a CHART face — carrier {} has no (d, lo) to split",
        carrier.name()
    );
    assert!(!chart || k % 32 == 0, "chart carriers need k % 32 == 0");
    assert!(m % carrier.pack() == 0, "m must divide the carrier pack");
    let _ = local; // WG forced to 256 to byte-match rmsnorm_fused's reduction tree
    const WG: u32 = 256;
    let n = k; // the norm/reduction dimension (`k` the builder is captured in closures)
    let dpw = carrier.pack() / 4; // chart dots per word: Q8→1 Q4→2 Q2→4
    let blocks = n / 32;

    let mut kb = Kb::new();
    if chart {
        kb.dp4a = true;
    }
    let uint = kb.uint;
    // bindings: 0=W (u32 codes / f16-packed, or f32 for F32), 1=x, 2=γ, 3=OUT. Chart adds 4=DM;
    // residual adds res + x_out after (index shifts by whether DM is present).
    let w = if carrier == crate::gpu::simt::Carrier::F32 {
        kb.ssbo_f(0)
    } else {
        kb.ssbo_u(0)
    };
    let xin = kb.ssbo_f(1);
    let gain = kb.ssbo_f(2);
    let out = kb.ssbo_f(3);
    let dm = if chart { kb.ssbo_u(4) } else { 0 }; // f16-packed (d, m), col-major idx b·M + r
                                                   // NOTE: the two-level face adds NO binding — its per-row super-pairs live at a compile-time
                                                   // offset inside this same buffer. See `ChartScale`.
    let rbase = if chart { 5 } else { 4 };
    let (res, xout) = match residual {
        Some(_) => (kb.ssbo_f(rbase), kb.ssbo_f(rbase + 1)),
        None => (0, 0),
    };
    // shared: normalized f32 + the reduce tree (both carriers); the DP4A chart (xq/sx/xs) only for
    // chart carriers — never lands in global.
    let (nrm, nrmp) = kb.shared_f32(n);
    let (red, redp) = kb.shared_f32(WG);
    let (sxs, sxsp, xss, xssp, xqs, xqsp) = if chart {
        let (a, ap) = kb.shared_f32(n / 32);
        let (b, bp) = kb.shared_f32(n / 32);
        let (c, cp) = kb.shared_u32(n / 4);
        (a, ap, b, bp, c, cp)
    } else {
        (0, 0, 0, 0, 0, 0)
    };

    let tid = kb.local_index(); // 0..256 within the WG (the cooperative-reduction lane)
    let (r, lr, slice) = if rows == WG {
        (kb.gid_comp(0), 0, 0) // the output row (global)
    } else {
        let g = kb.gid_comp(0);
        let cwg0 = kb.cu(WG);
        let wgi = kb.udiv(g, cwg0);
        let crows = kb.cu(rows);
        let lr = kb.umod(tid, crows);
        let t = kb.udiv(tid, crows);
        let base = kb.imul(wgi, crows);
        let row = kb.iadd(base, lr);
        (row, lr, t)
    };
    let span_blk = n / 32;
    let slice_len = span_blk.div_ceil(ks);
    let (part, partp) = if ks > 1 {
        kb.shared_f32(rows * (ks - 1) * slice_len)
    } else {
        (0, 0)
    };
    let cwg = kb.cu(WG);
    let cn = kb.cu(n);
    let normsrc = if residual.is_some() { xout } else { xin };

    // ── [DEC-PDL] consumer: wait on the incoming edge's completion counter BEFORE reading the
    //    activation it produced (the residual `res` below). The counter and overflow live at
    //    `pdl_base`/`pdl_base + 1`, the outgoing producer counter at `pdl_base + 2`;
    //    `make_fused_gemv` appends them in that order. `pdl_base = 7` for the chart+residual
    //    `gu`/`qkv` nodes; a node with no role emits the unchanged kernel. ──
    let pdl = pdl_info();
    let pdl_base = (if chart { 5u32 } else { 4 }) + if residual.is_some() { 2 } else { 0 };
    if pdl.flags & PDL_CONSUMER != 0 {
        let cnt = kb.ssbo_u(pdl_base);
        let ovf = kb.ssbo_u(pdl_base + 1);
        // Prefetching the weight rows before the wait was measured a net loss (T8: recovery
        // ~35% -> 0-16%) and is not emitted.
        pdl_consumer(&mut kb, cnt, ovf, pdl.target, tid);
    }

    // ── residual add → x_out (x_out ≠ x_in), carrier-independent ──
    //    Default: every WG computes the whole sum (idempotent). With `PDL_GRIDBAR` each WG reduces
    //    its `ceil(n / W)`-element slice (one lane per element, `s` ascending, the same adds) and
    //    the `W` WGs join on a grid barrier: the `res_segs·n` partial words are read once across
    //    the grid instead of once per WG.
    let gridbar = pdl.flags & PDL_GRIDBAR != 0 && residual.is_some_and(|s| s > 1);
    if let Some(res_segs) = residual {
        let elem = |k: &mut Kb, i: u32| {
            let xv = k.load_f(xin, i);
            let rv = if res_segs <= 1 {
                k.load_f(res, i)
            } else {
                let acc = k.fvar_f();
                let z = k.cf(0.0);
                k.store_var(acc, z);
                let c0 = k.cu(0);
                let cseg = k.cu(res_segs);
                k.loop_u(c0, cseg, |mut k, s| {
                    let cnn = k.cu(n);
                    let base = k.imul(s, cnn);
                    let idx = k.iadd(base, i);
                    let p = k.load_f(res, idx);
                    let a0 = k.load_var_f(acc);
                    let a1 = k.fadd(a0, p);
                    k.store_var(acc, a1);
                    k
                });
                k.load_var_f(acc)
            };
            let s = k.fadd(xv, rv);
            k.store_f(xout, i, s);
        };
        if gridbar {
            assert!(
                pdl.flags & PDL_CONSUMER != 0,
                "the grid barrier shares the consumer's overflow word"
            );
            let wgs = m.div_ceil(rows);
            let sl = n.div_ceil(wgs);
            assert!(sl <= WG, "grid-barrier slice must fit one lane per element");
            let g = kb.gid_comp(0);
            let wgi = kb.udiv(g, cwg);
            let csl = kb.cu(sl);
            let base = kb.imul(wgi, csl);
            let i = kb.iadd(base, tid);
            let in_slice = kb.ult(tid, csl);
            let in_n = kb.ult(i, cn);
            kb.iff(in_slice, |mut kb| {
                kb.iff(in_n, |mut kb| {
                    elem(&mut kb, i);
                    kb
                });
                kb
            });
            let bar_b = pdl_base
                + if pdl.flags & PDL_CONSUMER != 0 { 2 } else { 0 }
                + if pdl.flags & PDL_PRODUCER != 0 { 1 } else { 0 };
            let bar = kb.ssbo_u(bar_b);
            let ovf = kb.ssbo_u(pdl_base + 1);
            pdl_grid_barrier(&mut kb, bar, ovf, wgs, tid);
        } else {
            kb.loop_step(tid, cn, cwg, |k, i| elem(k, i));
        }
    }

    // ── fused RMSNorm: normalize x into shared `nrm`. Chart also quantizes it to the DP4A chart
    //    (xq/sx/xs); direct (F16/F32) folds against the f32 `nrm` straight. ──
    if chart {
        kb.rmsnorm_quant_wg(
            normsrc, gain, red, redp, nrm, nrmp, xqs, xqsp, sxs, sxsp, xss, xssp, n, eps, dpw, tid,
            WG,
        );
    } else {
        kb.rmsnorm_wg(
            normsrc,
            gain,
            red,
            redp,
            n,
            eps,
            tid,
            WG,
            NormOut::Shared(nrm, nrmp),
        );
        kb.wg_barrier();
    }

    // ── the gemv fold: chart windows over 32-blocks (DP4A), direct over elements (FMA) ──
    let cm = kb.cu(m);
    let in_range = kb.ult(r, cm);
    let span = if chart { blocks } else { n };
    let (start, bound, out_idx) = if segments > 1 {
        let seg = kb.gid_comp(1);
        let seg_len = span.div_ceil(segments);
        let cseglen = kb.cu(seg_len);
        let w0 = kb.imul(seg, cseglen);
        let wend_raw = kb.iadd(w0, cseglen);
        let cspan = kb.cu(span);
        let over = kb.ult(cspan, wend_raw);
        let wend = kb.e(OP_SELECT, uint, &[over, cspan, wend_raw]);
        let oi1 = kb.imul(seg, cm);
        let oi2 = kb.iadd(oi1, r);
        (w0, wend, oi2)
    } else {
        let cspan = kb.cu(span);
        let c0 = kb.cu(0);
        (c0, cspan, r)
    };
    // The scale face is resolved ONCE: the sliced branch unrolls the block term, and every term
    // must read the scale `dp4a_chart_fold` would have read for that block.
    let sc = if two_level {
        crate::gpu::nn::ChartScale::two_level(dm, m, blocks)
    } else {
        crate::gpu::nn::ChartScale::dm(dm)
    };
    let fold_span = if segments > 1 {
        let sl = span.div_ceil(segments);
        if span % sl == 0 {
            sl
        } else {
            0
        }
    } else {
        span
    };
    if ks > 1 {
        // slice 0 keeps its running sum across the barrier in this variable
        let acc0 = kb.fvar_f();
        let c1 = kb.cu(1);
        let is0 = kb.ult(slice, c1);
        let c0 = kb.cu(0);
        let not0 = kb.ult(c0, slice);
        let crows = kb.cu(rows);
        kb.iff(in_range, |mut kb| {
            let cl = kb.cu(slice_len);
            let b0 = kb.imul(slice, cl);
            let clast = kb.cu(span_blk - 1);
            let mut terms = Vec::with_capacity(slice_len as usize);
            for j in 0..slice_len {
                let cj = kb.cu(j);
                let braw = kb.iadd(b0, cj);
                // an uneven last slice re-reads block `blocks-1`; its term lands past every
                // index slice 0 reads
                let b = if span_blk % ks == 0 {
                    braw
                } else {
                    kb.umin(braw, clast)
                };
                let s2 = kb.dp4a_block_term(
                    w,
                    sc,
                    r,
                    cm,
                    b,
                    [xqs, xqsp, sxs, sxsp, xss, xssp],
                    carrier,
                    true,
                    None,
                    carrier.plane_b_off(m, k),
                );
                terms.push((braw, s2));
            }
            kb.iff(is0, |mut kb| {
                let mut acc = kb.cf(0.0);
                for &(_, s2) in &terms {
                    acc = kb.fadd(acc, s2);
                }
                kb.store_var(acc0, acc);
                kb
            });
            kb.iff(not0, |mut kb| {
                let cl2 = kb.cu(slice_len);
                for &(braw, s2) in &terms {
                    let u = kb.uint;
                    let rel = kb.e(OP_ISUB, u, &[braw, cl2]);
                    let rr = kb.imul(rel, crows);
                    let idx = kb.iadd(rr, lr);
                    kb.shared_store(part, partp, idx, s2);
                }
                kb
            });
            kb
        });
        kb.wg_barrier();
        kb.iff(in_range, |mut kb| {
            kb.iff(is0, |mut kb| {
                let mut acc = kb.load_var_f(acc0);
                for rel in 0..span_blk - slice_len {
                    let crr = kb.cu(rel * rows);
                    let idx = kb.iadd(crr, lr);
                    let s2 = kb.shared_load(part, partp, idx);
                    acc = kb.fadd(acc, s2);
                }
                kb.store_f(out, out_idx, acc);
                kb
            });
            kb
        });
    } else {
        kb.iff(in_range, |mut kb| {
            let outv = if chart {
                kb.dp4a_chart_fold(
                    w,
                    sc,
                    r,
                    cm,
                    start,
                    bound,
                    xqs,
                    xqsp,
                    sxs,
                    sxsp,
                    xss,
                    xssp,
                    carrier,
                    true,
                    None,
                    carrier.plane_b_off(m, k),
                    fold_span,
                )
            } else {
                kb.direct_fold(w, r, start, bound, nrm, nrmp, m, carrier)
            };
            kb.store_f(out, out_idx, outv);
            kb
        });
    }
    // ── [DEC-PDL] producer: after a workgroup barrier, lane 0 of every workgroup
    //    release-increments the outgoing edge's counter. The barrier is what makes lane 0's
    //    release cover the WHOLE workgroup's stores to `out` (the fold store is per-lane
    //    identical but issued by all lanes). Appended by `make_fused_gemv` after the consumer
    //    pair, so its binding is `pdl_base + 2` when the consumer is also present, else
    //    `pdl_base`. ──
    if pdl.flags & PDL_PRODUCER != 0 {
        let pb = pdl_base + if pdl.flags & PDL_CONSUMER != 0 { 2 } else { 0 };
        let cnt = kb.ssbo_u(pb);
        kb.wg_barrier();
        pdl_producer(&mut kb, cnt, tid);
    }
    kb.finish(WG)
}

/// **`DEC_TLI=1`: round the two-level scale product through the f32 mantissa** instead of
/// `OpQuantizeToF16`. A host-side switch read at emission; `std::env` rather than
/// `crate::gpu::decode::envu` because this module compiles without the `gpu` feature.
pub(crate) fn dec_tli() -> bool {
    std::env::var_os("DEC_TLI").is_some_and(|v| v == "1")
}

impl Kb {
    /// Round an f32 to f16 precision and back, bit-for-bit with `OpQuantizeToF16` over the f16
    /// normal range: add the round-to-nearest-even bias to the mantissa and clear the 13 dropped
    /// bits. f16 and f32 share the exponent *value* (only the bias differs), so the f32 exponent
    /// field is left untouched. `DEC_TLI` selects this for the two-level scale product: with
    /// `DEC_TL=1` the 7B reads 166.8 tok/s against 141.4 through `OpQuantizeToF16` and 161.2 on
    /// the single-level face (`tli-*.log`), and the 0.5B pays ~2% for it, so both dials stay off
    /// by default.
    pub(crate) fn f16_round(&mut self, x: u32) -> u32 {
        let u = self.uint;
        let bits = self.e(OP_BITCAST, u, &[x]);
        let c13 = self.cu(13);
        let sh = self.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[bits, c13]);
        let c1 = self.cu(1);
        let odd = self.e(OP_BITWISE_AND, u, &[sh, c1]);
        let bias = self.cu(0x0fff);
        let a1 = self.iadd(bits, bias);
        let a2 = self.iadd(a1, odd);
        let mask = self.cu(0xffff_e000);
        let rounded = self.e(OP_BITWISE_AND, u, &[a2, mask]);
        let f = self.float;
        self.e(OP_BITCAST, f, &[rounded])
    }

    /// One block's term of [`Kb::dp4a_chart_fold`], `(d·float(Σqx))·sx + m·xs`, for the
    /// Q8/Q4/Q2/Q5 chart with the activation chart in shared (unwindowed): the same loads and the
    /// same arithmetic instructions in the same order, so the f32 value is the one the looped fold
    /// adds for block `b`. `scale` is the same [`ChartScale`] the fold resolves once outside its
    /// block loop, so the two-level face decodes identically when it is unrolled: the slice's
    /// shared partials are summed in block order, and a term that read a different scale would
    /// change the sum rather than only the speed. O(32/pack) loads and `32/4` OpSUDot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dp4a_block_term(
        &mut self,
        w: u32,
        scale: crate::gpu::nn::ChartScale,
        r: u32,
        cm: u32,
        b: u32,
        [xq, xqp, sx, sxp, xs, xsp]: [u32; 6],
        carrier: crate::gpu::simt::Carrier,
        act_shared: bool,
        xq_base_blk: Option<u32>,
        plane_b_off: u32,
    ) -> u32 {
        let q3 = carrier == crate::gpu::simt::Carrier::Q3;
        let q5 = carrier == crate::gpu::simt::Carrier::Q5;
        let q6 = carrier == crate::gpu::simt::Carrier::Q6;
        assert!(
            (!q3 && !q5 && !q6) || plane_b_off != 0,
            "a two-plane chart (Carrier::Q3/Q5/Q6) without a plane-B offset would decode only the \
low bits of every weight"
        );
        let two_level = scale.sup_off != 0;
        self.dp4a = true;
        let sint = self.sint_ty();
        let u = self.uint;
        let f = self.float;
        let codes_per_word = carrier.pack();
        let dpw = codes_per_word / 4;
        let cpb = 32 / codes_per_word;
        let wbits = 32 / codes_per_word;
        let byte_mask = 0x0101_0101u32 * ((1u32 << wbits) - 1);
        let split = dpw > 1;
        let dm = scale.dm;
        let mut dmw_q6 = 0;
        let (dval, mval) = if two_level {
            // `r & 1` selects the 16-bit half (shift = par·16), `r >> 1` the word.
            let c1 = self.cu(1);
            let par = self.e(OP_BITWISE_AND, u, &[r, c1]);
            let c4 = self.cu(4);
            let csh = self.e(OP_SHIFT_LEFT_LOGICAL, u, &[par, c4]);
            let rhalf = self.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[r, c1]);
            let cmrow = self.cu(scale.mrow);
            let bm = self.imul(b, cmrow);
            let sidx = self.iadd(bm, rhalf);
            let word = self.load_u(dm, sidx);
            let half = self.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[word, csh]);
            // the super-block's f16 pair, one load per eight blocks
            let c3 = self.cu(3);
            let sb = self.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[b, c3]);
            let sbm = self.imul(sb, cm);
            let srr = self.iadd(sbm, r);
            let coff = self.cu(scale.sup_off);
            let spi = self.iadd(srr, coff);
            let supw = self.load_u(dm, spi);
            let v2 = self.vec2f;
            let g = self.glsl;
            let unp = self.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, supw]);
            if q6 {
                // `Carrier::Q6`: the pair is `(sc_a, sc_b)` (folded into the integer dot by the
                // inner loop) and sup's low half is the checkpoint's f16 `d` — no product is
                // formed or rounded, so this face is exact by construction.
                dmw_q6 = half;
                (self.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]), 0)
            } else {
                let cff = self.cu(0xff);
                let dc = self.e(OP_BITWISE_AND, u, &[half, cff]);
                let c8 = self.cu(8);
                let hi = self.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[half, c8]);
                let mc = self.e(OP_BITWISE_AND, u, &[hi, cff]);
                let ds = self.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]);
                let dms = self.e(OP_COMPOSITE_EXTRACT, f, &[unp, 1]);
                let dcf = self.e(OP_CONVERT_U_TO_F, f, &[dc]);
                let mcf = self.e(OP_CONVERT_U_TO_F, f, &[mc]);
                // `dm` holds `f16(d·code)` and `-f16(dmin·code)` on the single-level face;
                // quantise the same product so the compressed face reproduces it bit for bit.
                // `DEC_TLI=1` rounds through the f32 mantissa on the full-rate ALU pipe instead of
                // `OpQuantizeToF16` on the quarter-rate F2F unit. The product `f16 d · code` is
                // exact in f32 (11-bit mantissa, 6-bit integer) and lands in the f16 normal range
                // for every scale the packer emits, so the two paths agree on every input the
                // chart can hold.
                let intq = dec_tli();
                let dprod = self.fmul(ds, dcf);
                let dv = if intq {
                    self.f16_round(dprod)
                } else {
                    self.e(OP_QUANTIZE_TO_F16, f, &[dprod])
                };
                let mprod = self.fmul(dms, mcf);
                let mq = if intq {
                    self.f16_round(mprod)
                } else {
                    self.e(OP_QUANTIZE_TO_F16, f, &[mprod])
                };
                let mv = self.e(OP_FNEG, f, &[mq]);
                (dv, mv)
            }
        } else {
            let bm = self.imul(b, cm);
            let dmidx = self.iadd(bm, r);
            let dmw = self.load_u(dm, dmidx);
            dmw_q6 = dmw;
            let v2 = self.vec2f;
            let g = self.glsl;
            let unp = self.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, dmw]);
            (
                self.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]),
                self.e(OP_COMPOSITE_EXTRACT, f, &[unp, 1]),
            )
        };
        let rb = match xq_base_blk {
            Some(base) => {
                let u = self.uint;
                self.e(OP_ISUB, u, &[b, base])
            }
            None => b,
        };
        let sxv = if act_shared {
            self.shared_load(sx, sxp, rb)
        } else {
            self.load_f(sx, b)
        };
        let xsv = if act_shared {
            self.shared_load(xs, xsp, rb)
        } else {
            self.load_f(xs, b)
        };
        // Q3/Q5: the high-bit plane, ONE word per (32-block, row) — loop-invariant across `cj`
        // and `l`, so it is fetched here rather than per phase. (Q6 has TWO words per block,
        // selected by `cj >> 1`, fetched per `cj` below.)
        let bword = if q3 || q5 {
            let coff = self.cu(plane_b_off);
            let bm2 = self.imul(b, cm);
            let bi1 = self.iadd(bm2, r);
            let bi = self.iadd(bi1, coff);
            self.load_u(w, bi)
        } else {
            0
        };
        // inner: cpb weight words, each 1 (Q8) / 2 (Q4) / 4 (Q2) phases of OpSUDot
        let accq = self.fvar_s();
        let s0 = self.sconst0();
        self.store_var(accq, s0);
        let ccpb = self.cu(cpb);
        let c0b = self.cu(0);
        self.loop_u(c0b, ccpb, |mut kb, cj| {
            let ccpb2 = kb.cu(cpb);
            let cbase = kb.imul(b, ccpb2);
            let c = kb.iadd(cbase, cj);
            let widx1 = kb.imul(c, cm);
            let widx = kb.iadd(widx1, r);
            let wword = kb.load_u(w, widx);
            // Q6: the block's two plane-B words sit at `plane_b_off + (2b + wi)·m + r`; chart
            // word `cj` reads `wi = cj >> 1`. The int8 sub-block scale for this `cj` is
            // `sc_a` (cj 0..1) or `sc_b` (cj 2..3), sign-extended by `(x ^ 0x80) - 0x80`. On the
            // single-level face the pair is dm bits 16..31; on the two-level face it is the 16-bit
            // sub half, so the shift starts at 0.
            let (bw6, sc6) = if q6 {
                let u = kb.uint;
                let c1 = kb.cu(1);
                let wi = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[cj, c1]);
                let c2 = kb.cu(2);
                let b2 = kb.imul(b, c2);
                let row = kb.iadd(b2, wi);
                let rm = kb.imul(row, cm);
                let coff = kb.cu(plane_b_off);
                let i1 = kb.iadd(rm, r);
                let bi = kb.iadd(i1, coff);
                let bw = kb.load_u(w, bi);
                let c8 = kb.cu(8);
                let sh8 = kb.imul(wi, c8);
                let c16 = kb.cu(if two_level { 0 } else { 16 });
                let shs = kb.iadd(sh8, c16);
                let shifted = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[dmw_q6, shs]);
                let cff = kb.cu(0xff);
                let byte = kb.e(OP_BITWISE_AND, u, &[shifted, cff]);
                let c80 = kb.cu(0x80);
                let xr = kb.e(OP_BITWISE_XOR, u, &[byte, c80]);
                let sb = kb.e(OP_ISUB, u, &[xr, c80]);
                let s = kb.sint_ty();
                (bw, kb.e(OP_BITCAST, s, &[sb]))
            } else {
                (0, 0)
            };
            let xbase = if split {
                let cdp = kb.cu(dpw);
                kb.imul(c, cdp)
            } else {
                c
            };
            let u = kb.uint;
            for l in 0..dpw {
                let src = if !split {
                    wword
                } else if l == 0 {
                    let mask = kb.cu(byte_mask);
                    kb.e(OP_BITWISE_AND, u, &[wword, mask])
                } else {
                    let csh = kb.cu(wbits * l);
                    let shd = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[wword, csh]);
                    let mask = kb.cu(byte_mask);
                    kb.e(OP_BITWISE_AND, u, &[shd, mask])
                };
                // Q3: four CONTIGUOUS high bits for this phase, expanded to one per byte at
                // bit 2. `(x · 0x00204081) & 0x01010101` scatters nibble bit `i` to byte `i`;
                // it is only valid because `q3_planes_gpu_chart` permuted plane B so a phase's
                // bits are adjacent — at the natural stride of 4 the partial products collide.
                let src = if q3 {
                    let cjsh = kb.cu(16);
                    let sh1 = kb.imul(cj, cjsh);
                    let cl4 = kb.cu(4 * l);
                    let sh = kb.iadd(sh1, cl4);
                    let shifted = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[bword, sh]);
                    let cf = kb.cu(0xF);
                    let nib = kb.e(OP_BITWISE_AND, u, &[shifted, cf]);
                    let spread = kb.cu(0x0020_4081);
                    let mul = kb.e(OP_IMUL, u, &[nib, spread]);
                    let one = kb.cu(0x0101_0101);
                    let bits = kb.e(OP_BITWISE_AND, u, &[mul, one]);
                    let c2 = kb.cu(2);
                    let hi = kb.e(OP_SHIFT_LEFT_LOGICAL, u, &[bits, c2]);
                    kb.e(OP_BITWISE_OR, u, &[src, hi])
                } else if q5 {
                    // Q5: the plane-B word holds, contiguously per phase, the fifth bit of this
                    // phase's four codes (`pack_q5_0_raw` permutes them so they are adjacent —
                    // at the natural nibble stride the `0x0204_0810` partial products collide).
                    let cjsh = kb.cu(8);
                    let sh1 = kb.imul(cj, cjsh);
                    let cl4 = kb.cu(4 * l);
                    let sh = kb.iadd(sh1, cl4);
                    let shifted = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[bword, sh]);
                    let cf = kb.cu(0xF);
                    let nib = kb.e(OP_BITWISE_AND, u, &[shifted, cf]);
                    let spread = kb.cu(0x0204_0810);
                    let mul = kb.e(OP_IMUL, u, &[nib, spread]);
                    let hi_mask = kb.cu(0x1010_1010);
                    let hi = kb.e(OP_BITWISE_AND, u, &[mul, hi_mask]);
                    kb.e(OP_BITWISE_OR, u, &[src, hi])
                } else if q6 {
                    // Q6: U = low nibbles | (two high bits << 4), bytes 0..63. The high bits of
                    // this phase's four codes are bits `s..s+1` of each byte of the plane-B word,
                    // `s = 2·(p & 3)`, `p = 2cj + l`, i.e. `4·(cj & 1) + 2l` (`pack_q6_k_raw`).
                    // `(U + 0x60606060) ^ 0x80808080` is the signed byte `u - 32` per lane (no
                    // inter-byte carry: `u + 0x60 <= 0x9F`).
                    let c1 = kb.cu(1);
                    let par = kb.e(OP_BITWISE_AND, u, &[cj, c1]);
                    let c4 = kb.cu(4);
                    let s1 = kb.imul(par, c4);
                    let cl2 = kb.cu(2 * l);
                    let sh = kb.iadd(s1, cl2);
                    let shifted = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[bw6, sh]);
                    let m3 = kb.cu(0x0303_0303);
                    let two = kb.e(OP_BITWISE_AND, u, &[shifted, m3]);
                    let c4b = kb.cu(4);
                    let hi = kb.e(OP_SHIFT_LEFT_LOGICAL, u, &[two, c4b]);
                    let uu = kb.e(OP_BITWISE_OR, u, &[src, hi]);
                    let bias = kb.cu(0x6060_6060);
                    let ub = kb.e(OP_IADD, u, &[uu, bias]);
                    let flip = kb.cu(0x8080_8080);
                    kb.e(OP_BITWISE_XOR, u, &[ub, flip])
                } else {
                    src
                };
                let xqi = if l == 0 {
                    xbase
                } else {
                    let cl = kb.cu(l);
                    kb.iadd(xbase, cl)
                };
                let xw = if act_shared {
                    // words are 8 per 32-block, so the element base is `8 * base_blk`
                    let xqi = match xq_base_blk {
                        Some(base) => {
                            let c8 = kb.cu(8);
                            let woff = kb.imul(base, c8);
                            let u = kb.uint;
                            kb.e(OP_ISUB, u, &[xqi, woff])
                        }
                        None => xqi,
                    };
                    kb.shared_load_u(xq, xqp, xqi)
                } else {
                    kb.load_u(xq, xqi)
                };
                let d4 = if q6 {
                    // signed x signed; `sc6 · d4` summed over all eight phases equals
                    // `sc_a · acc_a + sc_b · acc_b` exactly (|sum| < 2^24, so int32 is exact)
                    let d = kb.e(OP_SDOT, sint, &[xw, src, PACKED_VEC_4X8]);
                    kb.e(OP_IMUL, sint, &[d, sc6])
                } else {
                    kb.e(OP_SUDOT, sint, &[xw, src, PACKED_VEC_4X8])
                };
                let a0 = kb.load_var_s(accq);
                let a1 = kb.e(OP_IADD, sint, &[a0, d4]);
                kb.store_var(accq, a1);
            }
            kb
        });
        // block epilogue: acc += (d·float(Σqx))·sx + m·Σx
        let accqi = self.load_var_s(accq);
        let f2 = self.float;
        let accqf = self.e(OP_CONVERT_S_TO_F, f2, &[accqi]);
        let dq = self.fmul(dval, accqf);
        let dqs = self.fmul(dq, sxv);
        // Q6 has no `lo` term: its dm word's upper half is (sc_a, sc_b), not an f16
        if q6 {
            dqs
        } else {
            let mxs = self.fmul(mval, xsv);
            self.fadd(dqs, mxs)
        }
    }
}

/// Which activation the fused [`gemv_actq_module`] produces before quantizing it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActQ {
    /// `x[i] = src[i]` — the attention output feeding the o-projection (was `quantize_vec`).
    Copy,
    /// `x[i] = silu(src[i]) · src[i + off]` — the SwiGLU gate feeding down (was `silu_mul_q`).
    SiluMul(u32),
    /// `x[i]` = the split-K flash-attention merge over `nsplit` partials for head `i / hd`, dim
    /// `i % hd` (was `flash_combine`). Bindings 1/4/5 = `part_o` / `part_m` / `part_l`.
    /// `(hd, nsplit)`.
    FlashCombine(u32, u32),
}

/// **`[DEC-FUSE]` — the activation producer + its int8 quantize folded INTO the consuming GEMV.**
/// `quantize_vec → gemv(o)` and `silu_mul_q → gemv(down)` were each a dispatch PAIR; this is the
/// same arithmetic as one. The motive is not arithmetic and not bytes — it is that a compute→compute
/// `vkCmdPipelineBarrier` on this box drains the pipeline for a MEASURED 3.71 µs, so at batch 1 the
/// token is barriers, not MACs (`DEC_BAR=9`: the same 268 dispatches run in 398 µs without them and
/// 1393 µs with them). Two dispatches per layer here is 48 barriers per token.
///
/// It is deliberately the SAME shape `gemv_norm_module` already proves: every workgroup redundantly
/// materializes the whole `k`-vector into shared and quantizes it there, then folds only its own
/// row-slab × split-K window. The redundancy is an L2 re-read of ≤ 39 KB per workgroup; the barrier
/// it removes is a full drain of 84 SMs. `dot_plane_sum`/`ternary_dot_two_mask` are untouched — the
/// int8 chart and the DP4A fold are byte-for-byte the ones `quantize_vec_module` and
/// `silu_mul_q_module` emitted, so the result is bit-identical to the pair.
///
/// Bindings: 0 = W, 1 = src (f32; `SiluMul` reads its `u` half at `off` in the SAME buffer, as
/// `silu_mul_q` was already bound), 2 = OUT, 3 = DM (chart only). `segments > 1` writes stage-1
/// partials at `out[seg·m + r]` for the consumer to fold — the `fold` shape, no stage 2.
pub fn gemv_actq_module(
    m: u32,
    k: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    act: ActQ,
) -> Vec<u32> {
    gemv_actq_module_sc(m, k, segments, carrier, act, false)
}

/// [`gemv_actq_module`] with the **scale face** chosen. Bindings are UNCHANGED — `sup` shares
/// `dm`'s buffer at a compile-time offset, so a [`ActQ::FlashCombine`] pair stays at 4,5. See
/// [`gemv_norm_module_sc`] and [`crate::gpu::nn::ChartScale`].
/// **Rows per workgroup of the activation-fused chart gemv.**
///
/// One thread per output row; the grid is `m / WG` in `x` and the split-K segments in `y`. The
/// 7B `qkv` grid is 18 × 4 = 72 workgroups on this device's 128 SMs, so the tile was swept on a
/// temporary dial at 128 and 64 rows (`bench/gpu/1796282969-q6-scale-face.md` §6). The two rounds
/// disagree — 167.7/166.4 at 256 against 167.7/167.9 at 128, and 64 is worse at 164.4/164.7 — so
/// the tile stays at 256 and the dial is not shipped: a half-measured tile is not a result.
pub const ACTQ_WG: u32 = 256;

pub fn gemv_actq_module_sc(
    m: u32,
    k: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    act: ActQ,
    two_level: bool,
) -> Vec<u32> {
    crate::gpu::simt::refuse_lattice(
        "gemv_actq (the fused activation-quantize DP4A gemv)",
        carrier,
    );
    let chart = carrier.is_chart();
    assert!(
        chart,
        "gemv_actq is the chart (DP4A) path — the f16 carrier has no activation chart"
    );
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    let wg = ACTQ_WG;
    let n = k;
    let dpw = carrier.pack() / 4;
    let blocks = n / 32;

    let mut kb = Kb::new();
    kb.dp4a = true;
    let uint = kb.uint;
    let w = kb.ssbo_u(0);
    let src = kb.ssbo_f(1);
    let out = kb.ssbo_f(2);
    let dm = kb.ssbo_u(3);
    // NOTE: the two-level face adds NO binding — see `ChartScale`.
    let (pm, pl) = match act {
        ActQ::FlashCombine(..) => (kb.ssbo_f(4), kb.ssbo_f(5)),
        _ => (0, 0),
    };
    // ── the staging is sized to the SPLIT-K WINDOW, not to all of k ────────────────────────────
    //
    // The work below is already windowed to `[32·start, 32·bound)` — this function's own comment
    // says the fusion costs O(k/segments) per workgroup. The ALLOCATION was not: it reserved all of
    // `k` at **5.25 bytes per element** (4 for `nrm`, 1 for `xqs`, 0.25 for the two scale planes),
    // so `ffn_down` at k=17408 asked for **91 392 B against this device's 49 152 B**
    // `maxComputeSharedMemorySize` — and the driver accepts it silently
    // (`results/gemv-shared-is-over-the-limit.md`).
    //
    // MEASURED cost of that overrun, 27B in-chain, same mapping and same bytes, fused vs unfused:
    // `ffn_down` 536 → 763 GB/s, **1389 µs** (`results/shape-derived-gemv.md`). Unfusing collects it
    // but pays 80 dispatches; sizing the window collects it for nothing.
    //
    // At `segments = 1` this is `blocks` and `n` exactly as before, so every unsegmented kernel is
    // byte-identical rather than merely equivalent.
    // `DEC_GEMVWIN=0` restores the old all-of-`k` allocation. It exists ONLY so the overrun can be
    // A/B'd against itself under the median protocol of `results/best-of-3-is-not-a-measurement.md`
    // — the +5.4 % first recorded for this change was a single best-of-3 draw on a ±8.7 % estimator.
    // It is not a tuning dial: the windowed form is bit-identical, and the wide form is over the
    // device limit at any k > ~9362.
    let win_blocks = if std::env::var_os("DEC_GEMVWIN").is_some_and(|v| v == "0") {
        blocks
    } else {
        blocks.div_ceil(segments)
    };
    let win_n = win_blocks * 32;
    let (nrm, nrmp) = kb.shared_f32(win_n);
    let (sxs, sxsp) = kb.shared_f32(win_blocks);
    let (xss, xssp) = kb.shared_f32(win_blocks);
    let (xqs, xqsp) = kb.shared_u32(win_n / 4);

    let tid = kb.local_index();
    let r = kb.gid_comp(0);
    let cwg = kb.cu(wg);

    // ── this workgroup's split-K window, in 32-blocks. Computed FIRST: it masks the activation it
    //    has to produce, so the fusion costs O(k/segments) per workgroup, not O(k). ──
    let cm = kb.cu(m);
    let (start, bound, out_idx) = if segments > 1 {
        let seg = kb.gid_comp(1);
        let seg_len = blocks.div_ceil(segments);
        let cseglen = kb.cu(seg_len);
        let w0 = kb.imul(seg, cseglen);
        let wend_raw = kb.iadd(w0, cseglen);
        let cspan = kb.cu(blocks);
        let over = kb.ult(cspan, wend_raw);
        let wend = kb.e(OP_SELECT, uint, &[over, cspan, wend_raw]);
        let oi1 = kb.imul(seg, cm);
        let oi2 = kb.iadd(oi1, r);
        (w0, wend, oi2)
    } else {
        let cspan = kb.cu(blocks);
        let c0 = kb.cu(0);
        (c0, cspan, r)
    };

    // ── [DEC-PDL] the `dn` consumer of the `gu → dn` counter: spin BEFORE reading the activation
    //    `src` that the producer `gu` wrote. On the no-aux actq shape the counters are appended
    //    reset-first, so the consumer lands at `4 + (reset ? 1 : 0)`; `make_actq_gemv` appends the
    //    counter and the overflow word in that order. ──
    let pdl = pdl_info();
    let has_aux = matches!(act, ActQ::FlashCombine(..));
    let cons_base = 4 + if pdl.flags & PDL_RESET != 0 { 1 } else { 0 };
    if pdl.flags & PDL_CONSUMER != 0 {
        let cnt = kb.ssbo_u(cons_base);
        let ovf = kb.ssbo_u(cons_base + 1);
        pdl_consumer(&mut kb, cnt, ovf, pdl.target, tid);
    }

    // ── the activation over `[32·start, 32·bound)`, into shared f32 ──
    let c32 = kb.cu(32);
    let e0 = kb.imul(start, c32);
    let e1 = kb.imul(bound, c32);
    let etid = kb.iadd(e0, tid);
    kb.loop_step(etid, e1, cwg, |kb, i| {
        let v = match act {
            ActQ::Copy => kb.load_f(src, i),
            ActQ::SiluMul(off) => {
                let gv = kb.load_f(src, i);
                let coff = kb.cu(off);
                let ui = kb.iadd(i, coff);
                let uv = kb.load_f(src, ui);
                let f = kb.float;
                let ng = kb.e(OP_FNEG, f, &[gv]);
                let eg = kb.ext1(GLSL_EXP, ng);
                let one = kb.cf(1.0);
                let den = kb.fadd(one, eg);
                let sil = kb.fdiv(gv, den);
                kb.fmul(sil, uv)
            }
            // The split-K flash merge, instruction-for-instruction `flash_combine_module`: the same
            // two loops (global max over splits, then Σ w·o / Σ w·l with w = exp(m_sp − M)), the same
            // f32 association, the same `po[(h·nsplit+sp)·hd + d]` indexing. Only the dispatch is gone.
            ActQ::FlashCombine(hd, nsplit) => {
                let chd = kb.cu(hd);
                let h = kb.udiv(i, chd);
                let d = kb.umod(i, chd);
                let cns = kb.cu(nsplit);
                let hbase = kb.imul(h, cns);
                let gm = kb.fvar_f();
                let neg = kb.cf(-1.0e30);
                kb.store_var(gm, neg);
                let c0 = kb.cu(0);
                kb.loop_u(c0, cns, |mut k, sp| {
                    let hs = k.iadd(hbase, sp);
                    let mv = k.load_f(pm, hs);
                    let g0 = k.load_var_f(gm);
                    let g1 = k.ext2(GLSL_FMAX, g0, mv);
                    k.store_var(gm, g1);
                    k
                });
                let gmax = kb.load_var_f(gm);
                let onum = kb.fvar_f();
                let lden = kb.fvar_f();
                let z = kb.cf(0.0);
                kb.store_var(onum, z);
                kb.store_var(lden, z);
                kb.loop_u(c0, cns, |mut k, sp| {
                    let hs = k.iadd(hbase, sp);
                    let mv = k.load_f(pm, hs);
                    let dd = k.fsub(mv, gmax);
                    let wgt = k.ext1(GLSL_EXP, dd);
                    let lv = k.load_f(pl, hs);
                    let wl = k.fmul(wgt, lv);
                    let ld0 = k.load_var_f(lden);
                    let ld1 = k.fadd(ld0, wl);
                    k.store_var(lden, ld1);
                    let ob = k.imul(hs, chd);
                    let oi = k.iadd(ob, d);
                    let ov = k.load_f(src, oi);
                    let wo = k.fmul(wgt, ov);
                    let on0 = k.load_var_f(onum);
                    let on1 = k.fadd(on0, wo);
                    k.store_var(onum, on1);
                    k
                });
                let on = kb.load_var_f(onum);
                let ld = kb.load_var_f(lden);
                kb.fdiv(on, ld)
            }
        };
        // `i` is absolute over `[32·start, 32·bound)`; `nrm` now spans only the window
        let irel = if segments > 1 {
            let u = kb.uint;
            kb.e(OP_ISUB, u, &[i, e0])
        } else {
            i
        };
        kb.shared_store(nrm, nrmp, irel, v);
    });
    kb.wg_barrier();
    kb.emit_quantize_to_shared_win(
        nrm,
        nrmp,
        xqs,
        xqsp,
        sxs,
        sxsp,
        xss,
        xssp,
        dpw,
        tid,
        wg,
        start,
        bound,
        (segments > 1).then_some(start),
    );
    kb.wg_barrier();

    // ── the gemv fold over that same window ──
    let in_range = kb.ult(r, cm);
    // `DEC_UNROLL` needs the block count as a Rust value; a clamped last split-K window cannot be
    // stated, so an uneven split falls back to the one-block loop.
    let fold_span = if segments > 1 {
        let sl = blocks.div_ceil(segments);
        if blocks % sl == 0 {
            sl
        } else {
            0
        }
    } else {
        blocks
    };
    kb.iff(in_range, |mut kb| {
        let sc = if two_level {
            crate::gpu::nn::ChartScale::two_level(dm, m, blocks)
        } else {
            crate::gpu::nn::ChartScale::dm(dm)
        };
        let outv = kb.dp4a_chart_fold(
            w,
            sc,
            r,
            cm,
            start,
            bound,
            xqs,
            xqsp,
            sxs,
            sxsp,
            xss,
            xssp,
            carrier,
            true,
            (segments > 1).then_some(start),
            carrier.plane_b_off(m, k),
            fold_span,
        );
        kb.store_f(out, out_idx, outv);
        kb
    });

    // ── [DEC-PDL] the node's output ends. On the `o` shape (FlashCombine aux at 4/5) the counters
    //    are appended producer-first: producer at 6, then the two counters it resets at 6+1 / 6+2.
    //    On the `dn` shape (no aux) they are appended reset-first, so the producer lands after the
    //    reset (if any) and the consumer pair (if any). `make_actq_gemv` appends them in that
    //    order on each shape. The producer is preceded by a workgroup barrier so lane 0's release
    //    covers every lane's store to `out` — without it the increment can outrun the store and the
    //    consumer reads an unfinished activation (a nondeterministic race, observed on the fresh
    //    E1 default and on E2). ──
    if has_aux {
        if pdl.flags & PDL_PRODUCER != 0 {
            let cnt = kb.ssbo_u(6);
            kb.wg_barrier();
            pdl_producer(&mut kb, cnt, tid);
        }
        let rb = 6 + if pdl.flags & PDL_PRODUCER != 0 { 1 } else { 0 };
        if pdl.flags & PDL_RESET != 0 {
            let cnt = kb.ssbo_u(rb);
            pdl_reset(&mut kb, cnt, tid);
        }
        if pdl.flags & PDL_RESET2 != 0 {
            let r2 = rb + if pdl.flags & PDL_RESET != 0 { 1 } else { 0 };
            let cnt = kb.ssbo_u(r2);
            pdl_reset(&mut kb, cnt, tid);
        }
    } else {
        if pdl.flags & PDL_RESET != 0 {
            let cnt = kb.ssbo_u(4);
            pdl_reset(&mut kb, cnt, tid);
        }
        if pdl.flags & PDL_PRODUCER != 0 {
            let pb = cons_base + if pdl.flags & PDL_CONSUMER != 0 { 2 } else { 0 };
            let cnt = kb.ssbo_u(pb);
            kb.wg_barrier();
            pdl_producer(&mut kb, cnt, tid);
        }
    }
    kb.finish(wg)
}

/// [`gemv_actq_module`] as bytes.
pub fn gemv_actq_bytes(
    m: u32,
    k: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    act: ActQ,
) -> Vec<u8> {
    gemv_actq_bytes_sc(m, k, segments, carrier, act, false)
}

/// [`gemv_actq_bytes`] with the **scale face** chosen — see [`gemv_actq_module_sc`]. Bindings are
/// unchanged; only binding 3's layout differs.
pub fn gemv_actq_bytes_sc(
    m: u32,
    k: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    act: ActQ,
    two_level: bool,
) -> Vec<u8> {
    bytes(gemv_actq_module_sc(m, k, segments, carrier, act, two_level))
}

/// Back-compat alias — the fused-norm gemv is carrier-generic now (F16 direct or chart DP4A);
/// the historical name forwards to [`gemv_norm_module`].
#[allow(clippy::too_many_arguments)]
pub fn gemv_dp4a_norm_module(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: crate::gpu::simt::Carrier,
    eps: f32,
    residual: Option<u32>,
) -> Vec<u32> {
    gemv_norm_module(m, k, local, segments, carrier, eps, residual)
}

/// **SiLU gate fused with the activation quantize — one dispatch, emits the DP4A chart.** The
/// down-proj GEMV read `silu → f32 → block_scale → pack → int8` (3 dispatches, an f32 round-trip);
/// here one workgroup computes `g/(1+e^{−g})·u` into shared and quantizes it in place, so the
/// f32 never lands in global. `u` at binding 1 offset `u_off` (the fused gate/up buffer). Bindings:
/// 0 = g, 1 = u, 2 = XQ, 3 = scales, 4 = XS. Dispatch (1,1,1). n = dff.
pub fn silu_mul_q_module(n: u32, u_off: u32, dpw: u32) -> Vec<u32> {
    const WG: u32 = 256;
    let mut k = Kb::new();
    let g = k.ssbo_f(0);
    let u = k.ssbo_f(1);
    let xq = k.ssbo_u(2);
    let scales = k.ssbo_f(3);
    let xs = k.ssbo_f(4);
    let (nrm, nrmp) = k.shared_f32(n);
    let sint = k.sint_ty();
    let tid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let cn = k.cu(n);
    let cuo = k.cu(u_off);
    k.loop_step(tid, cn, cwg, |k, i| {
        let gv = k.load_f(g, i);
        let ui = k.iadd(i, cuo);
        let uv = k.load_f(u, ui);
        let f = k.float;
        let ng = k.e(OP_FNEG, f, &[gv]);
        let eg = k.ext1(GLSL_EXP, ng);
        let one = k.cf(1.0);
        let den = k.fadd(one, eg);
        let sil = k.fdiv(gv, den);
        let ov = k.fmul(sil, uv);
        k.shared_store(nrm, nrmp, i, ov);
    });
    k.wg_barrier();
    k.emit_quantize_from_shared(nrm, nrmp, xq, scales, xs, n, dpw, sint, tid, WG, None);
    k.finish(WG)
}

/// **Fused vector quantize** — load a vector into shared, then per-32-block absmax→scale + pack
/// to the chart, in ONE workgroup/dispatch (replaces the block_scale + actquant_pack PAIR for the
/// attention output; the producer-fused quant `rmsnorm_fused_q`/`silu_mul_q` shape). Bindings:
/// 0 = in (f32), 1 = xq (packed codes), 2 = scales (sx per block), 3 = xs (block sums). Dispatch 1.
pub fn quantize_vec_module(n: u32, dpw: u32) -> Vec<u32> {
    const WG: u32 = 256;
    let mut k = Kb::new();
    let inp = k.ssbo_f(0);
    let xq = k.ssbo_u(1);
    let scales = k.ssbo_f(2);
    let xs = k.ssbo_f(3);
    let (nrm, nrmp) = k.shared_f32(n);
    let sint = k.sint_ty();
    let tid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let cn = k.cu(n);
    k.loop_step(tid, cn, cwg, |k, i| {
        let v = k.load_f(inp, i);
        k.shared_store(nrm, nrmp, i, v);
    });
    k.wg_barrier();
    k.emit_quantize_from_shared(nrm, nrmp, xq, scales, xs, n, dpw, sint, tid, WG, None);
    k.finish(WG)
}

/// **Embed gather from the chart (q4/q2)** — the tied weight stored ONCE in the DP4A k-packed
/// chart, gathered by row: `x[i] = d·q + lo`, `q = (W[(i/pack)·vocab + tok] >> (i%pack)·width)
/// & mask`, `(d, lo)` the f16-packed word at `DM[(i/32)·vocab + tok]`. Bindings: 0 = W (u32),
/// 1 = DM (u32 f16 pairs), 2 = params (`params[1]` = token), 3 = x out. Dispatch ≥ hidden.
pub fn embed_chart_module(
    hidden: u32,
    vocab: u32,
    local: u32,
    carrier: crate::gpu::simt::Carrier,
) -> Vec<u32> {
    let pack = carrier.pack();
    let width = 32 / pack;
    let mask = carrier.qmask();
    let mut k = Kb::new();
    let w = k.ssbo_u(0);
    let dm = k.ssbo_u(1);
    let params = k.ssbo_u(2);
    let x = k.ssbo_f(3);
    let i = k.gid_comp(0);
    let ch = k.cu(hidden);
    let guard = k.ult(i, ch);
    k.iff(guard, |mut k| {
        let c1 = k.cu(1);
        let tok = k.load_u(params, c1);
        let cv = k.cu(vocab);
        let cp = k.cu(pack);
        let iw = k.udiv(i, cp);
        let widx0 = k.imul(iw, cv);
        let widx = k.iadd(widx0, tok);
        let word = k.load_u(w, widx);
        let lane = k.umod(i, cp);
        let cwd = k.cu(width);
        let sh = k.imul(lane, cwd);
        let u = k.uint;
        let shifted = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[word, sh]);
        let cm = k.cu(mask);
        let q = k.e(OP_BITWISE_AND, u, &[shifted, cm]);
        let qf = k.utof(q);
        let c32 = k.cu(32);
        let b = k.udiv(i, c32);
        // col-major DM: idx = b·vocab + tok, one u32 (d16 | lo16<<16); val = d·q + lo
        let dmi0 = k.imul(b, cv);
        let dmi = k.iadd(dmi0, tok);
        let word2 = k.load_u(dm, dmi);
        let unp = {
            let (v2, g) = (k.vec2f, k.glsl);
            k.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, word2])
        };
        let f = k.float;
        let d = k.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]);
        let lo = k.e(OP_COMPOSITE_EXTRACT, f, &[unp, 1]);
        let dq = k.fmul(d, qf);
        let val = k.fadd(dq, lo);
        k.store_f(x, i, val);
        k
    });
    k.finish(local)
}
