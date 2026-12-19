//! One decoder layer's GPU dispatch sub-graph, ported from fold `bedrock/src/serve/gpu.rs`.
//!
//! Ported verbatim (`gpu.rs:527-797`): `make_moe_gemv`, `make_gemv3`, `make_fused_gemv`,
//! `make_actq_gemv`. `resolve_decode`, `make_step*`, `Step::with_bytes`, `bar_mode`, `step_barrier`
//! and `rec_*` (`gpu.rs:484-526`, `798-944`) are already in [`super`] from the previous slice.
//! [`record_layer`] is the dense-attention layer section of `GpuDecode::new` (`gpu.rs:2300-3160`),
//! fused default path only (`DEC_FOLD`, `DEC_FUSENORM`, `DEC_ACTQFUSE`, `DEC_COMBFUSE`,
//! `DEC_ROPEFUSE` all at their default 1), restricted to a dense layer with no QK-norm, attention
//! gate, knot, compact pool, routed experts or recurrent block.
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "faithful port of fold's bedrock/src/serve/gpu.rs; lint profile is fold's, not apeiron's"
)]

use super::state::{LayerCfg, LayerW, Scratch, Stream};
use super::*;

std::thread_local! {
    /// `[DEC-PDL]` `(c2, c3, dn_target)` of the layer just built: layer `li`'s `o` resets the
    /// previous layer's `gu → dn` / `dn → qkv` counters (bindings 7/8 on the `o` shape) and its
    /// `qkv` consumes the previous `dn → qkv` counter with `c3_target`. After the last
    /// `record_layer` it holds the last layer's counters, which [`final_norm_step`] resets behind
    /// the kept `dn → tail` barrier.
    static PDL_PREV: std::cell::Cell<(u64, u64, u32)> = std::cell::Cell::new((0, 0, 0));
}

/// The scale face and buffer a projection's decode binds: the two-level face when the packer built
/// one (raw Q4_K groups under `DEC_TL`, every raw Q6_K group), else the single-level `dm` it has
/// always bound.
fn proj_scale(tl: Option<Handle>, dm: Handle) -> (Handle, ScaleFace) {
    match tl {
        Some(t) => (t, ScaleFace::TwoLevel),
        None => (dm, ScaleFace::Dm32),
    }
}

/// The one host-visible overflow word, allocated once and mapped so [`crate::gpu::decode::pdl_overflow`]
/// can read it. Written by the device only on a give-up, so its PCIe cost never lands in a healthy run.
unsafe fn pdl_overflow_buf(g: &GpuCtx) -> Handle {
    static OVF: std::sync::OnceLock<Handle> = std::sync::OnceLock::new();
    *OVF.get_or_init(|| unsafe {
        let (buf, mem) =
            g.vk.buffer(
                4,
                crate::gpu::vulkan::BUFFER_USAGE_STORAGE,
                crate::gpu::vulkan::MEMORY_HOST_VISIBLE | crate::gpu::vulkan::MEMORY_HOST_COHERENT,
            )
            .expect("pdl overflow buffer alloc failed");
        let p = g.vk.map(mem).cast::<u32>();
        p.write_volatile(0);
        crate::gpu::decode::pdl_set_overflow_ptr(p);
        buf
    })
}

/// **The ROUTED gemv** — `n_used` slots in ONE dispatch, each folding whichever expert
/// `sel[slot]` names.
///
/// No split-K: `gid.y` is the slot, so the two claims on that axis are mutually exclusive
/// (the kernel asserts it). `bytes` is what a token actually MOVES — `n_used` experts' charts,
/// not the whole concatenated tensor — which is the only figure the roofline row can mean here.
///
/// `weighted` binds `swt` at 7 and multiplies the router's mixture weight into the store
/// (vLLM's `MUL_ROUTED_WEIGHT`). It belongs on the DOWN projection only — the gate/up gemv passes
/// `false`, and `swt` is then unread. The weighted slots stay separate rows of `y`; the seg-reduce
/// that already folds split-K partials sums them, so there is no combine dispatch.
///
/// `x_slot` is the ACTIVATION's twin of the same distinction, and it is the down projection's too:
/// gate/up folds the layer's one normed hidden against `n_used` experts, while down folds `n_used`
/// DIFFERENT vectors — the per-slot SwiGLU outputs `silu_mul_q_slot` wrote at `s·(k/4)` words and
/// `s·(k/32)` blocks. Without it every slot reads slot 0's activation.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_moe_gemv(
    g: &GpuCtx,
    carrier: Carrier,
    w: Handle,
    dm: Handle,
    x: Handle,
    xs_sx: (Handle, Handle),
    sel: Handle,
    swt: Handle,
    y: Handle,
    m: u32,
    k: u32,
    n_used: u32,
    weighted: bool,
    x_slot: bool,
) -> Gemv {
    // `code_words_per_row`, not `k/pack`: `Carrier::Q3`/`Q5` are TWO planes and `pack()` describes
    // only plane A, so `k/pack` under-strides the expert chart for a two-plane carrier.
    let wpe = carrier.code_words_per_row(k) * m;
    let dmpe = (k / 32) * m;
    let mut bufs = vec![w, x, y, dm, xs_sx.0, xs_sx.1, sel];
    if weighted {
        bufs.push(swt);
    }
    let (l1, d1) = g.vk.ssbo_set(&bufs);
    // THROUGH THE SPEC, like the other four. This was the last dispatcher reaching a `gemv_*`
    // emitter directly — the shape `results/shape-derived-gemv.md` describes, where a policy lands
    // on one sibling and another sibling never sees it. `legalize` now names the axis a MoE spec
    // cannot honour instead of the call dropping it in silence.
    let spec = GemvSpec::moe(carrier, wpe, dmpe, weighted, x_slot);
    let pipe = g.vk.pipeline(
        &spec
            .emit(m, k, local_wg())
            .expect("MoE gemv spec is constructed legal by GemvSpec::moe"),
        l1,
    );
    Gemv {
        pipe,
        layout: l1,
        dset: d1,
        groups: (m.div_ceil(local_wg()), n_used),
        stage2: None,
        segs: 1,
        bytes: chart_bytes(m, k, carrier) * n_used as u64,
        m,
        k,
        pdl_skip_barrier: false,
        pdl_layer: u32::MAX,
        pdl_keep_last: false,
    }
}

/// **The 3-trit basis matmul** — three Q2 plane-gemvs (place values {1,3,9} baked into each plane's
/// `dm`) summed into `y` (`dot_plane_sum`). fold=false so each plane fully reduces before the sum;
/// `tmp` is scratch for planes 1–2. The per-node barriers (rec_gemv/rec_step) make the shared
/// `partials`/`tmp` safe. One matmul → 3 gemvs + 2 adds, reusing the proven ternary Q2 kernel.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_gemv3(
    g: &GpuCtx,
    planes: &[(Handle, Handle)],
    x: Handle,
    xs_sx: (Handle, Handle),
    y: Handle,
    tmp: Handle,
    partials: Handle,
    ones: Handle,
    m: u32,
    k: u32,
) -> Vec<Node> {
    let mut out = vec![Node::Gemv(make_gemv(
        g,
        Carrier::Q2,
        planes[0].0,
        planes[0].1,
        x,
        xs_sx,
        y,
        partials,
        ones,
        m,
        k,
        false,
        ScaleFace::Dm32, // planes are their own face; the two-level chart is per-Proj
    ))];
    for pl in &planes[1..] {
        out.push(Node::Gemv(make_gemv(
            g,
            Carrier::Q2,
            pl.0,
            pl.1,
            x,
            xs_sx,
            tmp,
            partials,
            ones,
            m,
            k,
            false,
            ScaleFace::Dm32, // as above
        )));
        out.push(Node::Step(make_step_named(
            g,
            &add_inplace_bytes(m, local_wg()),
            &[y, tmp],
            m.div_ceil(local_wg()),
            1,
            "add_inplace",
        )));
    }
    out
}

/// **The RMSNorm+quant co-reduction folded into the DP4A gemv** (sanguine `FusionHidesLatency`):
/// one dispatch replaces `[rmsnorm_fused_q → gemv_dp4a_dyn]`, the norm's sumsq/absmax hiding behind
/// the gemv's weight transport (the norm rides x-in-shared). `residual = Some(res_segs)` folds the
/// residual branch (split-K partials at `res`) into a NEW stream buffer `x_out` (≠ `x_in`, so every
/// WG writes the identical sum — no cross-WG race); the caller ping-pongs. Grid divisor 256 = the
/// kernel's forced WG (byte-matches rmsnorm's reduction tree). Split-K stage 2 as `make_gemv`.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_fused_gemv(
    g: &GpuCtx,
    carrier: Carrier,
    w: Handle,
    dm: Handle,
    gain: Handle,
    x_in: Handle,
    x_out: Handle,
    res: Handle,
    y: Handle,
    partials: Handle,
    ones: Handle,
    m: u32,
    k: u32,
    eps: f32,
    residual: Option<u32>,
    // **`two_level` = the `qsub`/`qsup` scale face** at binding 4 in place of `dm` (`tl_face`).
    // This path serves `attn_qkv` and `ffn_gateup` whenever `fusenorm` is on — the two largest
    // projections in the stack — so omitting it read a `[sub][sup]` buffer as f16 pairs and the
    // 0.8B emitted token 0 forty times at a healthy tok/s with zero argmax mismatches.
    scale: ScaleFace,
) -> Gemv {
    const FWG: u32 = 256; // the fused kernel forces LocalSize 256 (rmsnorm reduction byte-identity)
    let chart = carrier.is_chart();
    // the third sibling on the same policy — see `make_actq_gemv`
    let spec = resolve_decode(
        g,
        GemvSpec::decode(carrier, false).fused(Fusion::Norm { eps, residual }),
        m,
        k,
        scale,
    );
    let s = spec.reduce.segs();
    let out1 = if s > 1 { partials } else { y };
    // carrier is the dial: chart binds DM at slot 4 (DP4A); direct (F16) has no DM, so res/x_out
    // shift down one. `gemv_norm_bytes` matches this binding layout by carrier.
    let mut bufs: Vec<Handle> = match (chart, residual) {
        (true, Some(_)) => vec![w, x_in, gain, out1, dm, res, x_out],
        (true, None) => vec![w, x_in, gain, out1, dm],
        (false, Some(_)) => vec![w, x_in, gain, out1, res, x_out],
        (false, None) => vec![w, x_in, gain, out1],
    };
    // `[DEC-PDL]` the node's role set. `gu` consumes `o → gu` (counter at 7, overflow 8) and
    // produces `gu → dn` (counter at 9); `qkv` consumes `dn → qkv` (counter 7, overflow 8). The
    // host appends in the emitter's binding order; a node with no role emits the unchanged kernel.
    let pdl = crate::gpu::nn::pdl_info();
    if pdl.flags & crate::gpu::nn::PDL_CONSUMER != 0 {
        bufs.push(pdl.cons);
        bufs.push(pdl.ovf);
    }
    if pdl.flags & crate::gpu::nn::PDL_PRODUCER != 0 {
        bufs.push(pdl.prod);
    }
    if pdl.flags & crate::gpu::nn::PDL_GRIDBAR != 0 {
        bufs.push(pdl.bar);
    }
    let (l1, d1) = g.vk.ssbo_set(&bufs);
    let spv = spec
        .emit(m, k, FWG)
        .unwrap_or_else(|e| panic!("illegal fused gemv spec at {m}x{k}: {e}"));
    crate::gpu::nn::pdl_clear();
    let pipe = g.vk.pipeline(&spv, l1);
    // rows per workgroup of the emitted kernel (`gemv_norm_tile`): the grid must match it
    let (rows, _) = crate::gpu::nn::gemv_norm_tile(
        m,
        s,
        spec.carrier,
        residual,
        spec.scale == ScaleFace::TwoLevel,
    );
    let groups = if rows == FWG {
        spec.groups(m, FWG)
    } else {
        (m.div_ceil(rows), 1)
    };
    let stage2 = (s > 1).then(|| {
        let (l2, d2) = g.vk.ssbo_set(&[partials, ones, y]);
        let p2 =
            g.vk.pipeline(&gemv_bytes(m, s, local_wg(), 1, Carrier::F32), l2);
        (p2, l2, d2, (m.div_ceil(local_wg()), 1u32))
    });
    Gemv {
        pipe,
        layout: l1,
        dset: d1,
        groups,
        stage2,
        segs: 1,
        bytes: spec.chart_bytes(m, k),
        m,
        k,
        pdl_skip_barrier: false,
        pdl_layer: u32::MAX,
        pdl_keep_last: false,
    }
}

/// **`[DEC-FUSE]` the activation-producing gemv** — [`gemv_actq_module`] wired as a `Gemv` node:
/// the f32 activation source `src` is turned into the int8 chart inside the kernel, so the producer
/// dispatch (`quantize_vec` for o, `silu_mul_q` for down) and its barrier are gone. `fold` keeps the
/// stage-1 partials in `y` for the next fused-norm gemv to reduce, exactly as [`make_gemv`] does.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_actq_gemv(
    g: &GpuCtx,
    carrier: Carrier,
    w: Handle,
    dm: Handle,
    src: Handle,
    y: Handle,
    m: u32,
    k: u32,
    act: ActQ,
    // aux = `(part_m, part_l)` — only for `ActQ::FlashCombine`, where `src` is `part_o`
    aux: Option<(Handle, Handle)>,
    // **`two_level` = the `qsub`/`qsup` scale face** at binding 3 in place of `dm` (`tl_face`).
    // This path serves `o`, `ffn_down` and the delta-net `out` — all three of which the packer can
    // put on that face, so omitting it here would read a `[sub][sup]` buffer as though it were
    // f16 pairs: finite logits, wrong model.
    scale: ScaleFace,
) -> Gemv {
    make_actq_gemv_segs(g, carrier, w, dm, src, y, m, k, act, aux, scale, None)
}

/// [`make_actq_gemv`] with the split-K count forced. The terminal LM head has no stage-2
/// consumer — `logits` is one row — so it must be one segment even when `DEC_SPLITK` would give a
/// smaller `m` more; the internal gemvs keep the resolved count and let their norm consumer fold
/// the partials.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn make_actq_gemv_segs(
    g: &GpuCtx,
    carrier: Carrier,
    w: Handle,
    dm: Handle,
    src: Handle,
    y: Handle,
    m: u32,
    k: u32,
    act: ActQ,
    aux: Option<(Handle, Handle)>,
    scale: ScaleFace,
    force_segs: Option<u32>,
) -> Gemv {
    // THE POINT OF THE SPEC: this sibling now resolves through the SAME policy `make_gemv` does.
    // `results/shape-derived-gemv.md` found the coop rule wired into `make_gemv` alone while
    // `actqfuse` routed `ffn_down` here — one policy, two dispatchers, and the shape the policy
    // targeted flowed through the one without it.
    let mut spec = resolve_decode(
        g,
        GemvSpec::decode(carrier, true).fused(Fusion::ActQ(act)),
        m,
        k,
        scale,
    );
    if let Some(segs) = force_segs {
        spec = spec.with_segs(segs);
    }
    let s = spec.reduce.segs();
    let mut bufs = vec![w, src, y, dm];
    if let Some((a, b)) = aux {
        bufs.push(a);
        bufs.push(b);
    }
    // `[DEC-PDL]` append the node's counters in the order the emitter reads them, by shape:
    //   o  (FlashCombine aux at 4/5): [producer 6, reset0 7, reset1 8]
    //   dn (no aux):                  [reset0 4, consumer 5, overflow 6, producer 7]
    let pdl = crate::gpu::nn::pdl_info();
    if aux.is_some() {
        if pdl.flags & crate::gpu::nn::PDL_PRODUCER != 0 {
            bufs.push(pdl.prod);
        }
        if pdl.flags & crate::gpu::nn::PDL_RESET != 0 {
            bufs.push(pdl.r0);
        }
        if pdl.flags & crate::gpu::nn::PDL_RESET2 != 0 {
            bufs.push(pdl.r1);
        }
    } else {
        if pdl.flags & crate::gpu::nn::PDL_RESET != 0 {
            bufs.push(pdl.r0);
        }
        if pdl.flags & crate::gpu::nn::PDL_CONSUMER != 0 {
            bufs.push(pdl.cons);
            bufs.push(pdl.ovf);
        }
        if pdl.flags & crate::gpu::nn::PDL_PRODUCER != 0 {
            bufs.push(pdl.prod);
        }
    }
    let (layout, dset) = g.vk.ssbo_set(&bufs);
    // rows per workgroup of the emitted kernel — the grid must be its divisor, exactly
    let wg = crate::gpu::nn::ACTQ_WG;
    let spv = spec
        .emit(m, k, wg)
        .unwrap_or_else(|e| panic!("illegal actq gemv spec at {m}x{k}: {e}"));
    crate::gpu::nn::pdl_clear();
    let pipe = g.vk.pipeline(&spv, layout);
    Gemv {
        pipe,
        layout,
        dset,
        groups: spec.groups(m, wg),
        stage2: None,
        segs: s,
        bytes: spec.chart_bytes(m, k),
        m,
        k,
        pdl_skip_barrier: false,
        pdl_layer: u32::MAX,
        pdl_keep_last: false,
    }
}

/// One dense attention + SwiGLU layer's dispatch nodes on the fused default path
/// (`gpu.rs:2316-3160`, branches `fusenorm && ropefuse && actqfuse && combfuse`, not routed, not
/// recurrent, no QK-norm/gate/knot). Layer `li > 0` folds the previous layer's `d` partials into
/// the stream inside its qkv gemv; `li == 0` reads the embedding as is. `st` advances to the state
/// the next layer consumes.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
pub unsafe fn record_layer(
    g: &GpuCtx,
    c: &LayerCfg,
    l: &LayerW,
    sc: &Scratch,
    li: usize,
    st: &mut Stream,
) -> Vec<Node> {
    let (hidden, dff, nh, nkv, hd, tmax) = (c.hidden, c.dff, c.nh, c.nkv, c.hd, c.tmax);
    let (qn, qkv_m) = (c.qn(), c.qkv_m());
    let (s_qkv, nsplit) = (c.s_qkv(), c.nsplit());
    let mut nodes: Vec<Node> = Vec::new();
    // `[DEC-PDL]` bitmask dial (T9): bit0 = `o → gu`, bit1 = `gu → dn`, bit2 = `dn → qkv`. An
    // enabled edge carries a device-scope completion counter and no pipeline barrier. The default
    // `DEC_PDL=3` is `o → gu` and `gu → dn` (T9: 905.8 -> 928.9 tok/s tg128, every paired round
    // above `DEC_PDL=1`, same SEQHASH); bit2 is a dial, its gain over 3 inside the spread;
    // `DEC_PDL=0` restores every barrier,
    // byte-identical to the pre-PDL chain. `DEC_PDL_NOBAR` is the same bitmask with the barrier
    // removed and NO counter — the per-edge ceiling arm (wrong output, timing only). The old
    // `DEC_PDL=2` arm is now `DEC_PDL=0 DEC_PDL_NOBAR=1`.
    let pdl = envu("DEC_PDL", 3);
    let nob = envu("DEC_PDL_NOBAR", 0);
    let e1 = pdl & 1 != 0;
    let e2 = pdl & 2 != 0;
    let e3 = pdl & 4 != 0;
    let n1 = nob & 1 != 0;
    let n2 = nob & 2 != 0;
    let n3 = nob & 4 != 0;
    // `record_layer` does not see `n_layer`, so the `dn → qkv` counter is allocated on EVERY layer:
    // on the last layer it has no `qkv` consumer, but `dn` still produces it and the tail resets it.
    // `pdl_set_last_layer` records the ordinal each call; after the loop it holds `n_layer - 1`.
    if li == 0 {
        PDL_PREV.with(|p| p.set((0, 0, 0)));
    }
    crate::gpu::decode::pdl_set_last_layer(li as u32);
    let (prev_c2, prev_c3, prev_dn_target) = PDL_PREV.with(|p| p.get());
    let ovf = if e1 || e2 || e3 {
        pdl_overflow_buf(g)
    } else {
        0
    };
    let c1 = if e1 { g.dev_zeroed(4) } else { 0 };
    let c2 = if e2 { g.dev_zeroed(4) } else { 0 };
    let c3 = if e3 { g.dev_zeroed(4) } else { 0 };
    // qkv: the RMSNorm rides the projection's weight transport; the split-K stage 2 and the bias
    // move into the rope kernel's prologue (`gm.stage2 = None`, `qkvp` holds the partials).
    // qkv(li) consumes the previous layer's `dn → qkv` counter (bindings 7/8 on the residual
    // fused-norm shape); qkv(0) has no such predecessor.
    if li == 0 {
        let (qkv_dm, qkv_scale) = proj_scale(l.qkv_tl, l.qkv_dm);
        let mut gm = make_fused_gemv(
            g, l.qkv_c, l.qkv_w, qkv_dm, l.ln1, st.cur, st.alt, st.cur, sc.qkvp, sc.qkvp, sc.ones,
            qkv_m, hidden, c.eps, None, qkv_scale,
        );
        gm.stage2 = None;
        nodes.push(Node::Gemv(gm));
    } else {
        let mut qkv_role = crate::gpu::nn::Pdl::NONE;
        if e3 {
            qkv_role.flags = crate::gpu::nn::PDL_CONSUMER;
            qkv_role.cons = prev_c3;
            qkv_role.ovf = ovf;
            qkv_role.target = prev_dn_target;
        }
        crate::gpu::nn::pdl_begin(qkv_role);
        let (qkv_dm, qkv_scale) = proj_scale(l.qkv_tl, l.qkv_dm);
        let mut gm = make_fused_gemv(
            g,
            l.qkv_c,
            l.qkv_w,
            qkv_dm,
            l.ln1,
            st.cur,
            st.alt,
            sc.d,
            sc.qkvp,
            sc.qkvp,
            sc.ones,
            qkv_m,
            hidden,
            c.eps,
            Some(st.prev_ffn_segs),
            qkv_scale,
        );
        gm.stage2 = None;
        nodes.push(Node::Gemv(gm));
        std::mem::swap(&mut st.cur, &mut st.alt);
    }
    let mut bufs = vec![sc.qkv, l.kcq, l.vc, sc.params, l.sk, sc.qkvp];
    if let Some(b) = l.qkv_b {
        bufs.push(b);
    }
    // the K plane's width: `APEIRON_KV_BITS` (Orca item 673) selects the int4 chart's kernel
    // forms; `l.kcq`/`l.sk` are sized to it by `LayerW::load`
    let k4 = kv4();
    let rot = kv_hadamard();
    let flash_spv: Vec<u8> = if k4 {
        flash_partial_k4_bytes(
            nh,
            nkv,
            hd,
            tmax,
            c.scale(),
            nsplit,
            64,
            false,
            false,
            false,
            0,
            rot,
        )
    } else {
        flash_partial_bytes(
            nh,
            nkv,
            hd,
            tmax,
            c.scale(),
            nsplit,
            64,
            false,
            false,
            false,
            0,
        )
    };
    if envu("DEC_ROPEFLASH", 1) == 1 {
        // `DEC_ROPEFLASH` (default 1; 0 records the two-Step path): the `fused_rope_kv_fold` Step
        // and its pipeline barrier are folded into `flash_partial`'s prologue — one dispatch
        // instead of two. `sc.qkv` is written by neither
        // step on this path and nothing downstream reads it (only `flash_partial` did), so the
        // prologue computes q straight into workgroup memory.
        let mut bufs = vec![
            l.kcq, l.vc, sc.part_o, sc.part_m, sc.part_l, sc.params, l.sk, sc.qkvp,
        ];
        if let Some(b) = l.qkv_b {
            bufs.push(b);
        }
        let spv: Vec<u8> = if k4 {
            flash_partial_fold_k4_bytes(
                nh,
                nkv,
                hd,
                tmax,
                c.scale(),
                nsplit,
                64,
                c.theta,
                s_qkv,
                l.qkv_b.is_some(),
                c.rope_dims,
                rot,
            )
        } else {
            flash_partial_fold_bytes(
                nh,
                nkv,
                hd,
                tmax,
                c.scale(),
                nsplit,
                64,
                c.theta,
                s_qkv,
                l.qkv_b.is_some(),
                c.rope_dims,
            )
        };
        nodes.push(Node::Step(make_step_named(
            g,
            &spv,
            &bufs,
            nh * nsplit,
            1,
            "flash_partial_fold",
        )));
    } else {
        let rope_spv: Vec<u8> = if k4 {
            fused_rope_kv_fold_k4_bytes(
                nh,
                nkv,
                hd,
                tmax,
                c.theta,
                0,
                s_qkv,
                l.qkv_b.is_some(),
                c.rope_dims,
                false,
                rot,
            )
        } else {
            fused_rope_kv_fold_bytes(
                nh,
                nkv,
                hd,
                tmax,
                c.theta,
                0,
                s_qkv,
                l.qkv_b.is_some(),
                c.rope_dims,
                false,
            )
        };
        nodes.push(Node::Step(make_step_named(
            g,
            &rope_spv,
            &bufs,
            nh + nkv,
            1,
            "fused_rope_kv_fold",
        )));
        nodes.push(Node::Step(make_step_named(
            g,
            &flash_spv,
            &[
                sc.qkv, l.kcq, l.vc, sc.part_o, sc.part_m, sc.part_l, sc.params, l.sk,
            ],
            nh * nsplit,
            1,
            "flash_partial",
        )));
    }
    // the split-K attention merge IS the o-projection's activation
    // `o` produces the `o → gu` counter and resets the previous layer's `gu → dn` / `dn → qkv`
    // counters (bindings 6/7/8 on the FlashCombine-aux shape).
    let mut o_role = crate::gpu::nn::Pdl::NONE;
    if e1 {
        o_role.flags |= crate::gpu::nn::PDL_PRODUCER;
        o_role.prod = c1;
    }
    if e2 && li > 0 {
        o_role.flags |= crate::gpu::nn::PDL_RESET;
        o_role.r0 = prev_c2;
    }
    if e3 && li > 0 {
        o_role.flags |= crate::gpu::nn::PDL_RESET2;
        o_role.r1 = prev_c3;
    }
    crate::gpu::nn::pdl_begin(o_role);
    let (o_dm, o_scale) = proj_scale(l.o_tl, l.o_dm);
    let mut o_gm = make_actq_gemv(
        g,
        l.o_c,
        l.o_w,
        o_dm,
        sc.part_o,
        sc.o,
        hidden,
        qn,
        ActQ::FlashCombine(hd, nsplit),
        Some((sc.part_m, sc.part_l)),
        o_scale,
    );
    // the producer's workgroup count is the consumer's target: every `o` workgroup increments once
    let o_target = o_gm.groups.0 * o_gm.groups.1;
    o_gm.pdl_skip_barrier = e1 || n1;
    nodes.push(Node::Gemv(o_gm));
    // residual + FFN RMSNorm ride the gate/up projection's transport. `gu` consumes `o → gu`
    // (counter 7 / overflow 8) and produces `gu → dn` (counter 9) on the residual fused-norm shape.
    let mut gu_role = crate::gpu::nn::Pdl::NONE;
    if e1 {
        gu_role.flags |= crate::gpu::nn::PDL_CONSUMER;
        gu_role.cons = c1;
        gu_role.ovf = ovf;
        gu_role.target = o_target;
    }
    if e2 {
        gu_role.flags |= crate::gpu::nn::PDL_PRODUCER;
        gu_role.prod = c2;
    }
    // `gu` reduces the residual once across its workgroups and joins them on a grid barrier (needs
    // the `o → gu` consumer for the shared overflow word)
    if e1 {
        gu_role.flags |= crate::gpu::nn::PDL_GRIDBAR;
        gu_role.bar = g.dev_zeroed(4);
    }
    crate::gpu::nn::pdl_begin(gu_role);
    let (gu_dm, gu_scale) = proj_scale(l.gu_tl, l.gu_dm);
    let mut gu_gm = make_fused_gemv(
        g,
        l.gu_c,
        l.gu_w,
        gu_dm,
        l.ln2,
        st.cur,
        st.alt,
        sc.o,
        sc.gu,
        sc.partials,
        sc.ones,
        2 * dff,
        hidden,
        c.eps,
        Some(c.segs_o()),
        gu_scale,
    );
    gu_gm.pdl_skip_barrier = e2 || n2;
    let gu_target = gu_gm.groups.0 * gu_gm.groups.1;
    nodes.push(Node::Gemv(gu_gm));
    std::mem::swap(&mut st.cur, &mut st.alt);
    // `dn` resets the `o → gu` counter (binding 4), consumes `gu → dn` (counter 5 / overflow 6)
    // and produces `dn → qkv` (counter 7) on the no-aux actq shape. The `dn → qkv` barrier is kept
    // on the last layer (`pdl_keep_last`), where no `qkv` successor exists. The `o → gu` reset is
    // issued only when `dn` is provably ordered after `gu`'s spin — E2 a counter (`e2`, ordered by
    // the spin) or its barrier kept (not `n2`, ordered by the barrier); on the E2 ceiling arm
    // (`n2`, no barrier, no counter) no node orders after `gu`, so `c1` is left unmaintained
    // (wrong output, no cap trip) rather than reset into the spin.
    let mut dn_role = crate::gpu::nn::Pdl::NONE;
    if e1 && (e2 || !n2) {
        dn_role.flags |= crate::gpu::nn::PDL_RESET;
        dn_role.r0 = c1;
    }
    if e2 {
        dn_role.flags |= crate::gpu::nn::PDL_CONSUMER;
        dn_role.cons = c2;
        dn_role.ovf = ovf;
        dn_role.target = gu_target;
    }
    if e3 {
        dn_role.flags |= crate::gpu::nn::PDL_PRODUCER;
        dn_role.prod = c3;
    }
    crate::gpu::nn::pdl_begin(dn_role);
    let (dn_dm, dn_scale) = proj_scale(l.dn_tl, l.dn_dm);
    let mut dn_gm = make_actq_gemv(
        g,
        l.dn_c,
        l.dn_w,
        dn_dm,
        sc.gu,
        sc.d,
        hidden,
        dff,
        ActQ::SiluMul(dff),
        None,
        dn_scale,
    );
    dn_gm.pdl_skip_barrier = e3 || n3;
    dn_gm.pdl_layer = li as u32;
    dn_gm.pdl_keep_last = true;
    let dn_target = dn_gm.groups.0 * dn_gm.groups.1;
    nodes.push(Node::Gemv(dn_gm));
    st.prev_ffn_segs = c.segs_d();
    PDL_PREV.with(|p| p.set((c2, c3, dn_target)));
    nodes
}

/// The embedding gather node (`gpu.rs:2295-2301`): `x[i]` from the chart row named by
/// `params[1]`.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
pub unsafe fn embed_step(
    g: &GpuCtx,
    c: &LayerCfg,
    vocab: u32,
    embed_w: Handle,
    embed_dm: Handle,
    sc: &Scratch,
) -> Step {
    make_step_named(
        g,
        &embed_chart_bytes(c.hidden, vocab, local_wg(), c.head_carrier()),
        &[embed_w, embed_dm, sc.params, sc.x],
        c.hidden.div_ceil(local_wg()),
        1,
        "embed_chart",
    )
}

/// The final norm node (`gpu.rs:3213-3221`, `final_rms_f32`): writes the normed f32 vector to
/// `out`, optionally folding the last layer's split-K `d` partials through `residual = Some(segs)`.
///
/// The decode graph passes `None`: its `final_rms` chart norm runs immediately before this node and
/// already adds `sc.d` into `st.cur` in place. A graph that records only the layer (the GPU tests)
/// passes `Some(segs)` and lets this node do that add, exactly as the old signature did.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
pub unsafe fn final_norm_step(
    g: &GpuCtx,
    c: &LayerCfg,
    st: &Stream,
    sc: &Scratch,
    gain: Handle,
    out: Handle,
    residual: Option<u32>,
) -> Step {
    // `[DEC-PDL]` the tail reset: the last layer's `gu → dn` (and `dn → qkv`) counters are zeroed
    // here, behind the kept `dn → tail` barrier, so the next token's replay starts them at zero.
    // This node runs after `final_rms` (also behind that barrier), hence after every `dn(23)` spin.
    let (lc2, lc3) = PDL_PREV.with(|p| {
        let (a, b, _) = p.get();
        (a, b)
    });
    let mut role = crate::gpu::nn::Pdl::NONE;
    if lc2 != 0 {
        role.flags |= crate::gpu::nn::PDL_RESET;
        role.r0 = lc2;
    }
    if lc3 != 0 {
        role.flags |= crate::gpu::nn::PDL_RESET2;
        role.r1 = lc3;
    }
    crate::gpu::nn::pdl_begin(role);
    // `Some(segs)` is the standalone graph's fold (the tests); `None` is the decode graph, whose
    // `final_rms` already added `sc.d` into `st.cur` in place. Adding it twice would normalize
    // `x + 2·res` and hand the fused Q6 head the wrong activation.
    let bytes = match residual {
        Some(segs) => crate::gpu::nn::rmsnorm_add_seg_bytes(c.hidden, c.eps, segs),
        None => crate::gpu::nn::rmsnorm_fused_bytes(c.hidden, c.eps),
    };
    let mut bufs = vec![st.cur, gain];
    if residual.is_some() {
        bufs.push(sc.d);
    }
    bufs.push(out);
    if role.flags & crate::gpu::nn::PDL_RESET != 0 {
        bufs.push(lc2);
    }
    if role.flags & crate::gpu::nn::PDL_RESET2 != 0 {
        bufs.push(lc3);
    }
    crate::gpu::nn::pdl_clear();
    let name = if residual.is_some() {
        "rmsnorm_add_seg"
    } else {
        "rmsnorm_fused"
    };
    make_step_named(g, &bytes, &bufs, 1, 1, name)
}

/// Records every node of `nodes` into `cb`; returns the dispatch count.
///
/// # Safety
/// Records into a command buffer in the recording state.
pub unsafe fn rec_nodes(vk: &Vk, cb: CommandBuffer, nodes: &[Node]) -> u32 {
    nodes
        .iter()
        .map(|n| match n {
            Node::Step(s) => rec_step(vk, cb, s),
            Node::Gemv(gm) => rec_gemv(vk, cb, gm),
        })
        .sum()
}
