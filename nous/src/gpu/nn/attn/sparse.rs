//! simt_nn::sparse — the knot (sparse-attention) kernels: the theta scan / e-score / theta
//! select block chooser and the flash partial/combine split-softmax pair.
//! Cut verbatim from `simt_nn.rs`.

use super::*;

/// **The SELECTOR, scan stage — the degree-1 half of attention** (sanguine `SpinorFold.one_half_
/// decides`: the block box is the boundary coordinate that decides relevance without touching the
/// keys). One WG per (q-head, slice) folds `ub_b = scale·(⟨q⁺,max_b⟩ + ⟨q⁻,min_b⟩) ≥ ⟪q,k⟫`
/// (`SparseSelection.dot_ball_bound`; `q⁺=max(q,0)`, `q⁻=min(q,0)` split the sign-select into two
/// straight dots) over its slice of the ⌈len/blk⌉ blocks, caches every `ub` and tree-maxes a
/// per-slice partial. The dots ride the int8 SDot planes `fused_rope_kv` packs (4 dims/inst, 4×
/// less traffic, 16-deep chain vs the f16 form's 64 — the same `fold_in_the_seed_chart` atom as
/// the score). Fanned at `nh·nsplit` WGs — one-WG-per-head was the `lone_reduction_is_latency_
/// bound` starvation (969µs at 64k). Bindings: 0=q 1=boxq(u32 planes) 2=sb 3=params
/// 4=pmax(nh·nsplit) 5=ub(nh·nblocks). Dispatch (nh·nsplit,1).
pub fn theta_scan_module(
    nh: u32,
    nkv: u32,
    hd: u32,
    tmax: u32,
    scale: f32,
    blk: u32,
    nsplit: u32,
) -> Vec<u32> {
    const WG: u32 = 64;
    let group = nh / nkv.max(1);
    let nblocks = tmax.div_ceil(blk);
    let hd4 = hd / 4;
    let mut k = Kb::new();
    k.dp4a = true;
    let q = k.ssbo_f(0);
    let bxq = k.ssbo_u(1); // int8 CENTROID plane: bxq[(kvh·(hd/4)+w)·nblocks+b]
    let sbb = k.ssbo_f(2); // per-block centroid scale sc[kvh·nblocks+b]
    let params = k.ssbo_u(3);
    let pmax = k.ssbo_f(4);
    let ubo = k.ssbo_f(5); // ub[h·nblocks + b] — theta_select compacts it, flash never re-reads it
    let rho = k.ssbo_f(6); // per-block covering radius ρ[kvh·nblocks+b]
    let (qq, qqp) = k.shared_u32(hd4); // packed int8 q (single plane) for ⟪q,c⟫
    let (red, redp) = k.shared_f32(WG);
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let hs = k.udiv(gid, cwg); // h·nsplit + slice
    let lane = k.umod(gid, cwg);
    let cns = k.cu(nsplit);
    let h = k.udiv(hs, cns);
    let sp = k.umod(hs, cns);
    let ctot = k.cu(nh * nsplit);
    let guard = k.ult(hs, ctot);
    k.iff(guard, |mut k| {
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        let pos = k.load_u(params, c0);
        let len = k.iadd(pos, c1);
        let cg = k.cu(group);
        let kvh = k.udiv(h, cg);
        let chd4 = k.cu(hd4);
        let cnb = k.cu(nblocks);
        let chd = k.cu(hd);
        let qbase = k.imul(h, chd);
        // int8-quantize q into ONE shared plane (scale sq), and compute ‖q‖ (L2) for the ball term.
        k.absmax_reduce_global(q, qbase, red, redp, hd, WG, lane);
        let qamax = k.shared_load(red, redp, c0);
        let inv127 = k.cf(1.0 / 127.0);
        let sq = k.fmul(qamax, inv127);
        k.loop_step(lane, chd4, cwg, |k, w| {
            let c4 = k.cu(4);
            let w4 = k.imul(w, c4);
            let base4 = k.iadd(qbase, w4);
            let word = k.pack_int8_global(q, base4, sq);
            k.shared_store_u(qq, qqp, w, word);
        });
        // ‖q‖ = sqrt(Σ q²): each lane sums its strided dims, tree-reduce
        let sq2 = k.fvar_f();
        let zf0 = k.cf(0.0);
        k.store_var(sq2, zf0);
        k.loop_step(lane, chd, cwg, |k, i| {
            let qi = k.iadd(qbase, i);
            let v = k.load_f(q, qi);
            let vv = k.fmul(v, v);
            let a0 = k.load_var_f(sq2);
            let a1 = k.fadd(a0, vv);
            k.store_var(sq2, a1);
        });
        let sq2v = k.load_var_f(sq2);
        k.wg_barrier();
        k.shared_store(red, redp, lane, sq2v);
        k.wg_barrier();
        k.tree_reduce(red, redp, WG, lane, false);
        let qn2 = k.shared_load(red, redp, c0);
        let qnorm = k.ext1(GLSL_SQRT, qn2); // ‖q‖ (L2) — the ball bound's radius coefficient
        k.wg_barrier();
        // this slice's block range [b0,b1) of the nba = ⌈len/blk⌉ active blocks
        let cblk = k.cu(blk);
        let blkm1 = k.cu(blk - 1);
        let lp = k.iadd(len, blkm1);
        let nba = k.udiv(lp, cblk);
        let nsm1 = k.cu(nsplit - 1);
        let bnum = k.iadd(nba, nsm1);
        let bslice = k.udiv(bnum, cns);
        let b0 = k.imul(sp, bslice);
        let b0e = k.iadd(b0, bslice);
        let bover = k.ult(nba, b0e);
        let b1 = k.e(OP_SELECT, k.uint, &[bover, nba, b0e]);
        let lub = k.fvar_f();
        let negu = k.cf(-1.0e30);
        k.store_var(lub, negu);
        let bstart = k.iadd(b0, lane);
        let sint = k.sint_ty();
        k.loop_step(bstart, b1, cwg, |k, b| {
            // BALL bound (`dot_ball_bound` + mirror): scale·⟪q,k⟫ ∈ [t1 − w, t1 + w] where
            // t1 = scale·sq·sc·⟨q_packed, c_packed⟩ (one dp4a, not the box's 4 SDOTs) and
            // w = scale·‖q‖·ρ. ub = t1 + w is the keep test; max_lb (t1 − w folded) is the exact
            // anchor ≤ m_true. Tighter than the axis box by ~√hd — the L2 radius, not the L1 corner.
            let iacc = k.fvar_s();
            let sz = k.sconst0();
            k.store_var(iacc, sz);
            let crow = k.imul(kvh, chd4); // centroid plane row base (kvh·(hd/4)+w)·nblocks
            let c0w = k.cu(0);
            k.loop_u(c0w, chd4, |mut k, w| {
                let qw = k.shared_load_u(qq, qqp, w);
                let cr0 = k.iadd(crow, w);
                let cr1 = k.imul(cr0, cnb);
                let cidx = k.iadd(cr1, b);
                let cw = k.load_u(bxq, cidx);
                let d0 = k.e(OP_SDOT, sint, &[qw, cw, PACKED_VEC_4X8]);
                let a0 = k.load_var_s(iacc);
                let a1 = k.e(OP_IADD, sint, &[a0, d0]);
                k.store_var(iacc, a1);
                k
            });
            let f = k.float;
            let sbrow = k.imul(kvh, cnb);
            let sbi = k.iadd(sbrow, b);
            let scv = k.load_f(sbb, sbi); // centroid scale sc
            let csc = k.cf(scale);
            let t0 = k.fmul(csc, sq);
            let tsc = k.fmul(t0, scv); // scale·sq·sc
            let isum = k.load_var_s(iacc);
            let fdot = k.e(OP_CONVERT_S_TO_F, f, &[isum]);
            let t1 = k.fmul(tsc, fdot); // scale·⟪q,c⟫ — the block's centroid score
                                        // The ball's UPPER and LOWER bounds (`dot_ball_bound` / `dot_ball_lower_bound`):
                                        // scale·⟪q,k⟫ ∈ [t1 − w, t1 + w], w = scale·‖q‖·ρ. theta_select does NOT rank/cut by
                                        // the bound distribution (that is `heavy_cut_is_score_threshold` fed BOUNDS, whose
                                        // argmax ≠ the score argmax — `ub_rank_is_not_score_rank`, the measured needle miss).
                                        // Instead it runs `score_anchored_gather_keeps_argmax`: keep block b iff ub_b > θ with
                                        // θ = mlb − L SCORE-anchored (mlb = the max LOWER bound ≤ the true max score). So the
                                        // scan emits ub_b (the keep test) and anchors on the max lb_b (the score floor mlb).
            let rhov = k.load_f(rho, sbi); // ρ shares the (kvh·nblocks+b) layout with sc
            let w = k.fmul(csc, qnorm); // scale·‖q‖
            let w2 = k.fmul(w, rhov); // scale·‖q‖·ρ = the covering-radius slack
            let ub = k.fadd(t1, w2); // ⟪q,k⟫ ≤ ub (sound upper bound — the keep test)
            let ubrow = k.imul(h, cnb);
            let ubi = k.iadd(ubrow, b);
            k.store_f(ubo, ubi, ub);
            // Anchor mlb on the CENTROID score t1 = ⟪q,c⟫ = MEAN member score (inner product is
            // linear ⇒ ⟪q, mean(k)⟫ = mean⟪q,k⟫). mean ≤ max, so max_b t1_b ≤ the global max true
            // score — a VALID lower bound (`score_anchored_gather_keeps_argmax` holds for any such
            // mlb) yet far TIGHTER than the ball lower bound ⟪q,c⟫−‖q‖ρ (which floored θ so low the
            // cut kept every block). Tighter mlb ⇒ higher θ ⇒ real sparsity, needle still kept.
            let m0 = k.load_var_f(lub);
            let m1 = k.ext2(GLSL_FMAX, m0, t1);
            k.store_var(lub, m1);
        });
        let lubv = k.load_var_f(lub);
        k.shared_store(red, redp, lane, lubv);
        k.wg_barrier();
        k.tree_reduce(red, redp, WG, lane, true);
        let mlb = k.shared_load(red, redp, c0);
        let isz = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
        k.iff(isz, |mut k| {
            k.store_f(pmax, hs, mlb); // pmax now carries the per-slice max lower bound
            k
        });
        k
    });
    k.finish(WG)
}

/// **DEBUG: exact per-block MAX score** — the bound-vs-truth instrument. One WG per head; lane owns
/// blocks `b = lane, lane+64, …`; `escore[h·nblocks+b]` = max over the block's valid keys of the
/// EXACT score `scale·sq·sk[s]·⟨q,K[s]⟩` (the same `dp4a_score` the flash folds). Placed next to the
/// selector's `ub` it shows whether the bound RANKS by score (`ub_rank_is_not_score_rank` on metal).
/// Bindings: 0=q 1=kcq(int8) 2=params 3=sk 4=escore(f32 nh·nblocks). Dispatch (nh,1,1) at WG.
pub fn escore_module(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, blk: u32) -> Vec<u32> {
    escore_impl(nh, nkv, hd, tmax, scale, blk, false)
}

/// [`escore_module`] over the int4 K plane (Orca item 673): binding 1 is `kcq[(kvh·(hd/8)+w)·tmax+s]`
/// and binding 3 the group scale plane `sk[(kvh·tmax+s)·G + g]`; the score is
/// `scale·sq·Σ_g sk_g·⟨q, K_g⟩`, the same [`Kb::dp4a_score_i4`] the flash folds.
pub fn escore_k4_module(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, blk: u32) -> Vec<u32> {
    escore_impl(nh, nkv, hd, tmax, scale, blk, true)
}

/// One body for both K planes; `k4 = false` emits [`escore_module`]'s module word for word.
fn escore_impl(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, blk: u32, k4: bool) -> Vec<u32> {
    assert!(
        !k4 || hd % I4_GROUP == 0,
        "the int4 K plane needs a head width in whole {I4_GROUP}s, got {hd}"
    );
    const WG: u32 = 64;
    let group = nh / nkv.max(1);
    let nblocks = tmax.div_ceil(blk);
    let hd4 = hd / 4;
    let mut k = Kb::new();
    k.dp4a = true;
    let q = k.ssbo_f(0);
    let kcq = k.ssbo_u(1);
    let params = k.ssbo_u(2);
    let sk = k.ssbo_f(3);
    let esc = k.ssbo_f(4);
    let (qq, qqp) = k.shared_u32(hd4);
    let (red, redp) = k.shared_f32(WG);
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let h = k.udiv(gid, cwg);
    let lane = k.umod(gid, cwg);
    let cnh = k.cu(nh);
    let guard = k.ult(h, cnh);
    k.iff(guard, |mut k| {
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        let pos = k.load_u(params, c0);
        let len = k.iadd(pos, c1);
        let cg = k.cu(group);
        let kvh = k.udiv(h, cg);
        let chd = k.cu(hd);
        let chd4 = k.cu(hd4);
        let ct = k.cu(tmax);
        let cnb = k.cu(nblocks);
        let cblk = k.cu(blk);
        let qbase = k.imul(h, chd);
        k.absmax_reduce_global(q, qbase, red, redp, hd, WG, lane);
        let qamax = k.shared_load(red, redp, c0);
        let inv127 = k.cf(1.0 / 127.0);
        let sq = k.fmul(qamax, inv127);
        k.loop_step(lane, chd4, cwg, |k, w| {
            let c4 = k.cu(4);
            let w4 = k.imul(w, c4);
            let base4 = k.iadd(qbase, w4);
            let word = k.pack_int8_global(q, base4, sq);
            k.shared_store_u(qq, qqp, w, word);
        });
        k.wg_barrier();
        let chd8 = k4.then(|| k.cu(hd / 8));
        let kbase_w = match chd8 {
            Some(c8) => k.imul(kvh, c8),
            None => k.imul(kvh, chd4),
        };
        // The int8 scale plane's 8-dim blocks per row, `NB`: NOT `cnb`, which is the scan's
        // block count (`nblocks`) and indexes `esc[h·nblocks + b]` below — under the shadowing
        // name the block maxima landed at `h·NB + b` (measured on lavapipe through Orca item
        // 673's per-key read of the int4 twin: every read departed the chart by 1.0).
        let nb = if hd % 8 == 0 { hd / 8 } else { 1 };
        let cnb8 = k.cu(nb);
        let nct = k.imul(cnb8, ct);
        // int4 K: the scale row is `kvh·tmax` (G scales per position); int8: `(kvh·NB)·tmax`,
        // block b at skrow + b·tmax
        let skrow = if k4 {
            k.imul(kvh, ct)
        } else {
            k.imul(kvh, nct)
        };
        let blkm1 = k.cu(blk - 1);
        let lp = k.iadd(len, blkm1);
        let nba = k.udiv(lp, cblk);
        k.loop_step(lane, nba, cwg, |k, b| {
            let bmax = k.fvar_f();
            let neg = k.cf(-1.0e30);
            k.store_var(bmax, neg);
            let s0 = k.imul(b, cblk);
            let s0e = k.iadd(s0, cblk);
            let over = k.ult(len, s0e);
            let s1 = k.e(OP_SELECT, k.uint, &[over, len, s0e]);
            k.loop_u(s0, s1, |mut k, s| {
                let sc = if k4 {
                    let cg = k.cu(hd / I4_GROUP);
                    let skidx = k.iadd(skrow, s);
                    let sb = k.imul(skidx, cg);
                    let fsum = k.dp4a_score_i4(kcq, qq, qqp, kbase_w, s, ct, hd / 8, sk, sb);
                    let csc = k.cf(scale);
                    let t0 = k.fmul(csc, sq);
                    k.fmul(t0, fsum)
                } else {
                    let wblk = hd4 / nb;
                    let acc = k.fvar_f();
                    let zf = k.cf(0.0);
                    k.store_var(acc, zf);
                    for b in 0..nb {
                        let w0b = k.cu(b * wblk);
                        let wbn = k.cu(wblk);
                        let part = k.dp4a_score(kcq, qq, qqp, kbase_w, s, ct, w0b, wbn);
                        let cb = k.cu(b);
                        let bct = k.imul(cb, ct);
                        let skt = k.iadd(skrow, bct);
                        let skidx = k.iadd(skt, s);
                        let skv = k.load_f(sk, skidx);
                        let t1 = k.fmul(sq, skv);
                        let term = k.fmul(t1, part);
                        let a0 = k.load_var_f(acc);
                        let a1 = k.fadd(a0, term);
                        k.store_var(acc, a1);
                    }
                    let csc = k.cf(scale);
                    let raw = k.load_var_f(acc);
                    k.fmul(csc, raw)
                };
                let m0 = k.load_var_f(bmax);
                let m1 = k.ext2(GLSL_FMAX, m0, sc);
                k.store_var(bmax, m1);
                k
            });
            let bm = k.load_var_f(bmax);
            let erow = k.imul(h, cnb);
            let ei = k.iadd(erow, b);
            k.store_f(esc, ei, bm);
        });
        k
    });
    k.finish(WG)
}

/// **The SELECTOR, select stage — the three faces {sink, local, content} and the DERIVED cut.**
/// One WG per q-head. The keep set is three disjoint regions (`SparseAttentionBudget.
/// sparse_attention_route_derived`, `Polymorphic.three_constructor_exhaustiveness`):
///   • **sink** — the first `n_sink` blocks (the softmax-mass drain, position 0), kept always;
///   • **local** — the last `n_local` blocks (the residual/self/recent home,
///     `home(c)=c`), kept always — never the bound's to judge;
///   • **content** — the tail between them, judged by the DERIVED heavy cut.
/// The content budget is NOT a dialed band. It is the participation-ratio heavy cut
/// (`heavy_count_le_PR`, `budget_ceil_ppl_valid`): keep block `i` iff its softmax prob `p_i ≥
/// ∑ p_j²`, the heavy set whose count is `≤ PR = 1/∑p²` — read off the geometry, self-adjusting to
/// concentration (peaked head → few kept, diffuse → many; uniform → keep all, no false sparsity).
/// Realized as a closed-form SCORE threshold (`heavy_cut_is_score_threshold`): with `e_i =
/// exp(ub_i − m)`, `Se = Σe`, `Se2 = Σe²` over content, `p_i ≥ ∑p² ⟺ ub_i ≥ m + ln(Se2/Se)` — one
/// pass, no band, no top-k search, exactly the proven cut. `m` is any shift (θ is shift-invariant);
/// we reuse the scan's whole-cone max. `cut=false` keeps every content block ⇒ the list-fold is
/// byte-identical to dense (the equivalence gate). MEASURED (superseded band, 2026-07-08): pure
/// ub-ranking evicted the current-token block (`ub_rank_is_not_score_rank`) because the bound is a
/// content instrument reaching into the local face; the local exemption is that face made explicit.
/// Bindings: 0=pmax 1=ub 2=params 3=kept(u32 nh·nblocks) 4=nkept(u32 nh). Dispatch (nh,1).
pub fn theta_select_module(
    nh: u32,
    tmax: u32,
    blk: u32,
    nsplit: u32,
    n_sink: u32,
    n_local: u32,
    lslack: f32,
    cut: bool,
    budget: u32,
    iters: u32,
) -> Vec<u32> {
    const WG: u32 = 64;
    // `budget` is the compact pool's slot count `P`. Sink and local ride UNCONDITIONALLY, so no
    // threshold can bring the selection under a budget smaller than their floor — asserted here
    // rather than discovered as a bisection that converges to a set the pool cannot hold.
    assert!(
        budget == 0 || budget >= n_sink + n_local,
        "theta_select budget {budget} is below the unconditional sink+local floor {} — no \
threshold can satisfy it",
        n_sink + n_local
    );
    let nblocks = tmax.div_ceil(blk);
    let chunk = nblocks.div_ceil(WG);
    let _ = nh; // dispatch is exactly (nh,1,1); h = wg index, no guard (barriers stay uniform)
    let mut k = Kb::new();
    let pmax = k.ssbo_f(0);
    let ubo = k.ssbo_f(1);
    let params = k.ssbo_u(2);
    let kept = k.ssbo_u(3);
    let nkept = k.ssbo_u(4);
    let (cnt, cntp) = k.shared_u32(WG);
    let (red, redp) = k.shared_f32(WG); // Se / Se2 reduction for the participation cut
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let h = k.udiv(gid, cwg);
    let lane = k.umod(gid, cwg);
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let _ = pmax; // the anchor is now the EXACT max read off ub (escore), not theta_scan's pmax
    let _ = nsplit;
    // nba = ⌈len/blk⌉; my contiguous chunk [lo,hi)
    let pos = k.load_u(params, c0);
    let len = k.iadd(pos, c1);
    let cblk = k.cu(blk);
    let blkm1 = k.cu(blk - 1);
    let lp = k.iadd(len, blkm1);
    let nba = k.udiv(lp, cblk);
    let cchunk = k.cu(chunk);
    let lo = k.imul(lane, cchunk);
    let hie = k.iadd(lo, cchunk);
    let hover = k.ult(nba, hie);
    let hi = k.e(OP_SELECT, k.uint, &[hover, nba, hie]);
    let cnb = k.cu(nblocks);
    let ubrow = k.imul(h, cnb);
    let csink = k.cu(n_sink);
    let clocal = k.cu(n_local);
    // **m = the EXACT global max score**, read off `ub` (which `escore` fills with the per-block
    // MAX key score, `quantized_glance_complete`): each lane maxes its chunk of `ub`, a tree-reduce
    // closes the whole-cone max. Unlike the centroid/ball BOUND (a q-independent block summary that
    // dilutes a lone needle and inflates uniformly — `ub_rank_is_not_score_rank`, the measured miss
    // AND the keep-all), the per-block max IS the block's true relevance, so its argmax is the score
    // argmax and the anchor is TIGHT.
    let mv = k.fvar_f();
    let neg = k.cf(-1.0e30);
    k.store_var(mv, neg);
    k.loop_u(lo, hi, |mut k, b| {
        let ubi = k.iadd(ubrow, b);
        let ub = k.load_f(ubo, ubi);
        let m0 = k.load_var_f(mv);
        let m1 = k.ext2(GLSL_FMAX, m0, ub);
        k.store_var(mv, m1);
        k
    });
    let mmine = k.load_var_f(mv);
    k.shared_store(red, redp, lane, mmine);
    k.wg_barrier();
    k.tree_reduce(red, redp, WG, lane, true); // max reduction over lanes → whole-cone max
    let m = k.shared_load(red, redp, c0);
    k.wg_barrier();
    // **The cut is the participation ratio — over the EXACT scores (escore), where it is proven.**
    // `SparseAttentionBudget.heavy_cut_is_score_threshold` / `argmax_is_heavy` keep the heavy set
    // `p_b ≥ Σp²` = `ub_b ≥ m + ln(Se2/Se)` — but that guarantee is about the argmax of the FED
    // distribution. The bug was feeding it per-block BOUNDS, whose argmax ≠ the score argmax
    // (`ub_rank_is_not_score_rank`) — a lone needle's block bound is dominated by its neighbours, so
    // it was cut, and a looser bound cut it earlier (the box/ball inversion; the fixed-margin form
    // was non-adaptive and failed across depth). Fed `escore` (the block's TRUE max key score) the
    // argmax IS the needle block, so it is heavy ⇒ kept, ADAPTIVELY (peaked → few, diffuse → many,
    // `heavy_count_le_PR`). `m` is the exact whole-cone max (the exp shift; θ is shift-invariant).
    // `lslack` (DEC_LSLACK) is the additive keep-more margin. Sink/local ride unconditionally.
    let se = k.fvar_f();
    let se2 = k.fvar_f();
    let zf0 = k.cf(0.0);
    k.store_var(se, zf0);
    k.store_var(se2, zf0);
    k.loop_u(lo, hi, |mut k, b| {
        let sink = k.ult(b, csink);
        let bl = k.iadd(b, clocal);
        let local = k.e(OP_UGE, k.bool_t, &[bl, nba]);
        let s_or_l = k.e(OP_LOGICAL_OR, k.bool_t, &[sink, local]);
        let ubi = k.iadd(ubrow, b);
        let ub = k.load_f(ubo, ubi);
        let d = k.fsub(ub, m);
        let e = k.ext1(GLSL_EXP, d);
        let ce = k.e(OP_SELECT, k.float, &[s_or_l, zf0, e]); // content-only (sink/local → 0)
        let s0 = k.load_var_f(se);
        let s1 = k.fadd(s0, ce);
        k.store_var(se, s1);
        let ee = k.fmul(ce, ce);
        let q0 = k.load_var_f(se2);
        let q1 = k.fadd(q0, ee);
        k.store_var(se2, q1);
        k
    });
    let sev = k.load_var_f(se);
    k.wg_barrier();
    k.shared_store(red, redp, lane, sev);
    k.wg_barrier();
    k.tree_reduce(red, redp, WG, lane, false);
    let se_tot = k.shared_load(red, redp, c0);
    k.wg_barrier();
    let se2v = k.load_var_f(se2);
    k.shared_store(red, redp, lane, se2v);
    k.wg_barrier();
    k.tree_reduce(red, redp, WG, lane, false);
    let se2_tot = k.shared_load(red, redp, c0);
    let tiny = k.cf(1.0e-30);
    let sed = k.ext2(GLSL_FMAX, se_tot, tiny);
    let ratio = k.fdiv(se2_tot, sed);
    let lnr = k.ext1(GLSL_LOG, ratio);
    let th0 = k.fadd(m, lnr); // m + ln(Se2/Se) — the participation heavy cut over escore
    let clsl = k.cf(lslack); // additive keep-more margin, 0 = pure derived cut
    let th = k.fsub(th0, clsl);
    let _ = len;
    // ── THE BUDGET: `|kept| ≤ P`, made a HARD bound rather than a hope ──────────────────────────
    // `ColdTierDecode.victims_suffice_iff_pool_covers_shortlist` is an IFF: a pool of `P` slots can
    // serve the selection **exactly when** `sel.card ≤ P`. The participation cut above has no such
    // bound — `heavy_count_le_PR` bounds the heavy set by the participation ratio, and PR is data
    // dependent, running to the whole content set on a flat distribution. So a compact pool smaller
    // than `nblocks` was unsound, and it was MEASURED unsound: gpugate 5/6 at the full pool, 0/6 at
    // 12 and at 8. That refusal is what pins the pool to the full block count, which at 1M is the
    // VRAM line that does not fit.
    //
    // The fix is a bisection on the threshold, not a different rule. `count(θ)` is monotone
    // non-increasing in θ; `count(th)` may exceed the budget and `count(m)` is exactly the
    // unconditional sink+local floor. Bisect on `[th, m]` keeping the invariant **`hi` always
    // satisfies the bound**, and return `hi`. Two consequences worth stating:
    //
    //   * the result is a SUBSET of the unbounded heavy set (θ' ≥ th), so the budget never ADDS a
    //     block the participation rule rejected — it only drops the lowest-scoring ones it kept;
    //   * it is a no-op by construction when the cut is already under budget (`hi` starts at `th`),
    //     so this cannot move a run that did not need it.
    //
    // Every lane runs every iteration and the loop count is a CONSTANT, because the barriers inside
    // `count_at` must stay workgroup-uniform. The cost is `iters` extra passes over the block list;
    // it is a dial (`DEC_KNOT_BUDGET_ITERS`) and it is measured rather than assumed.
    let th = if cut && budget > 0 {
        let count_at = move |k: &mut Kb, thv: u32| -> u32 {
            let cv = k.fvar_f();
            let zc = k.cf(0.0);
            k.store_var(cv, zc);
            k.loop_u(lo, hi, |mut k, b| {
                let sink = k.ult(b, csink);
                let bl = k.iadd(b, clocal);
                let local = k.e(OP_UGE, k.bool_t, &[bl, nba]);
                let s_or_l = k.e(OP_LOGICAL_OR, k.bool_t, &[sink, local]);
                let ubi = k.iadd(ubrow, b);
                let ub = k.load_f(ubo, ubi);
                let heavy = k.e(OP_FORD_GREATER_THAN, k.bool_t, &[ub, thv]);
                let kp = k.e(OP_LOGICAL_OR, k.bool_t, &[s_or_l, heavy]);
                let one = k.cf(1.0);
                let zz = k.cf(0.0);
                // counted in f32 and exact: a count is at most `nblocks`, far under 2^24, and it
                // rides the f32 `red` scratch the reductions above already own.
                let add = k.e(OP_SELECT, k.float, &[kp, one, zz]);
                let a0 = k.load_var_f(cv);
                let a1 = k.fadd(a0, add);
                k.store_var(cv, a1);
                k
            });
            let mine = k.load_var_f(cv);
            k.wg_barrier();
            k.shared_store(red, redp, lane, mine);
            k.wg_barrier();
            k.tree_reduce(red, redp, WG, lane, false);
            let tot = k.shared_load(red, redp, c0);
            k.wg_barrier();
            tot
        };
        let bud = k.cf(budget as f32);
        let c_th = count_at(&mut k, th);
        let over = k.e(OP_FORD_GREATER_THAN, k.bool_t, &[c_th, bud]);
        // `hi` is the threshold known to satisfy the bound. Under budget already ⇒ hi = lo = th and
        // every iteration below re-tests `th` and leaves it, which is the no-op.
        let lov = k.fvar_f();
        let hiv = k.fvar_f();
        k.store_var(lov, th);
        let h0 = k.e(OP_SELECT, k.float, &[over, m, th]);
        k.store_var(hiv, h0);
        for _ in 0..iters.max(1) {
            let l0 = k.load_var_f(lov);
            let h0 = k.load_var_f(hiv);
            let sum = k.fadd(l0, h0);
            let half = k.cf(0.5);
            let mid = k.fmul(sum, half);
            let cm = count_at(&mut k, mid);
            let still = k.e(OP_FORD_GREATER_THAN, k.bool_t, &[cm, bud]);
            let l1 = k.e(OP_SELECT, k.float, &[still, mid, l0]);
            let h1 = k.e(OP_SELECT, k.float, &[still, h0, mid]);
            k.store_var(lov, l1);
            k.store_var(hiv, h1);
        }
        k.load_var_f(hiv)
    } else {
        th
    };
    // keep = sink ∨ local ∨ (content ∧ ub ≥ θ). By absorption (content = ¬(sink∨local)) this is
    // exactly (sink∨local) ∨ (ub ≥ θ). cut=false ⇒ keep every block ⇒ dense-equivalent.
    let keepp = move |k: &mut Kb, b: u32| -> u32 {
        let sink = k.ult(b, csink);
        let bl = k.iadd(b, clocal);
        let local = k.e(OP_UGE, k.bool_t, &[bl, nba]);
        let s_or_l = k.e(OP_LOGICAL_OR, k.bool_t, &[sink, local]);
        let heavy = if cut {
            let ubi = k.iadd(ubrow, b);
            let ub = k.load_f(ubo, ubi);
            k.e(OP_FORD_GREATER_THAN, k.bool_t, &[ub, th])
        } else {
            k.ult(c0, c1) // true: keep all content ⇒ dense
        };
        k.e(OP_LOGICAL_OR, k.bool_t, &[s_or_l, heavy])
    };
    // count my chunk's kept blocks
    let cntv = k.fvar_u();
    let z = k.cu(0);
    k.store_var(cntv, z);
    k.loop_u(lo, hi, |mut k, b| {
        let kp = keepp(&mut k, b);
        k.iff(kp, |mut k| {
            let c0v = k.load_var_u(cntv);
            let one = k.cu(1);
            let c1v = k.iadd(c0v, one);
            k.store_var(cntv, c1v);
            k
        });
        k
    });
    let myc = k.load_var_u(cntv);
    k.shared_store_u(cnt, cntp, lane, myc);
    k.wg_barrier();
    // inclusive Hillis-Steele scan over cnt[0..WG] (barrier splits read from write — no hazard)
    let mut stride = 1;
    while stride < WG {
        let cs = k.cu(stride);
        let ge = k.e(OP_UGE, k.bool_t, &[lane, cs]);
        let lm = k.e(OP_ISUB, k.uint, &[lane, cs]);
        let idx = k.e(OP_SELECT, k.uint, &[ge, lm, lane]);
        let tv = k.shared_load_u(cnt, cntp, idx);
        let z2 = k.cu(0);
        let t = k.e(OP_SELECT, k.uint, &[ge, tv, z2]);
        k.wg_barrier();
        let cur = k.shared_load_u(cnt, cntp, lane);
        let nv = k.iadd(cur, t);
        k.shared_store_u(cnt, cntp, lane, nv);
        k.wg_barrier();
        stride *= 2;
    }
    // exclusive offset = inclusive − mine; write my chunk's kept blocks in order
    let inc = k.shared_load_u(cnt, cntp, lane);
    let off0 = k.e(OP_ISUB, k.uint, &[inc, myc]);
    let wv = k.fvar_u();
    k.store_var(wv, off0);
    k.loop_u(lo, hi, |mut k, b| {
        let kp = keepp(&mut k, b);
        k.iff(kp, |mut k| {
            let w0 = k.load_var_u(wv);
            let ki = k.iadd(ubrow, w0); // kept row base = ub row base = h·nblocks
            k.store_u(kept, ki, b);
            let one = k.cu(1);
            let w1 = k.iadd(w0, one);
            k.store_var(wv, w1);
            k
        });
        k
    });
    let cwm1 = k.cu(WG - 1);
    let isl = k.e(OP_IEQ, k.bool_t, &[lane, cwm1]);
    k.iff(isl, |mut k| {
        let tot = k.shared_load_u(cnt, cntp, cwm1);
        k.store_u(nkept, h, tot);
        k
    });
    k.finish(WG)
}

/// **Flash-attention partial (split-K) — the FOLD over the kept-block list, the degree-2 half.**
/// One WG per (head, slice) folds its slice of the kept list into an un-normalized partial
/// (o, m, l); `flash_combine` merges the `nsplit` slices in the log-sum-exp chart (`osFuse_is_
/// add`), exact by ℝ associativity (`osFuse_grouping_free` — any slicing of the list denotes the
/// same drag). ONE drive for dense and sparse: the fold walks list positions `j`, and
/// `blockAt(j)` is `kept[h·nblocks+j]` under the selector (`knot`) or the identity `j` (dense =
/// the degenerate selector that keeps every cone block). Slices split the LIST, not positions —
/// kept blocks distribute evenly across WGs however concentrated the relevance, and a dead block
/// is never touched (no per-block test in any pass; the old `ub>θ` re-check is gone with the θ/ub
/// bindings). Bindings: 0=q 1=K(int8) 2=V(f16, or int8 under `v8`) 3=partial_o 4=partial_m 5=partial_l
/// 6=params 7=sk [knot: 8=kept 9=nkept] [compact: 10=slot]. The int8 V's per-token scale is the
/// next free binding — 8 dense, 10 knot, 11 compact — and under `compact` it is the POOL's scale
/// plane `psv` (Orca item 646: `pool_fill_v8_module` writes it). Dispatch `(nh·nsplit, 1, 1)` at
/// LocalSize WG. `blk > 0` always.
#[allow(clippy::too_many_arguments)]
pub fn flash_partial_module(
    nh: u32,
    nkv: u32,
    hd: u32,
    tmax: u32,
    scale: f32,
    nsplit: u32,
    blk: u32,
    knot: bool,
    compact: bool,
    v8: bool,
    nb_list: u32,
) -> Vec<u32> {
    flash_partial_impl(
        nh, nkv, hd, tmax, scale, nsplit, blk, knot, compact, v8, nb_list, false,
    )
}

/// [`flash_partial_module`] over the int4 K plane (Orca item 673, `APEIRON_KV_BITS = 4`): binding
/// 1 is `kcq[(kvh·(hd/8)+w)·tmax + s]` (8 codes per word, the DP4A phase order) and binding 7 the
/// group scale plane `sk[(kvh·tmax + s)·G + g]`, `G = hd/32` (the pool's `psk` under `compact`, at
/// the pool's stride, as the int8 scale was). The score is `scale·sq·Σ_g sk_g·⟨qq, K_g⟩`
/// ([`Kb::dp4a_score_i4`]); every other fetch, binding and pass is the int8 kernel's.
#[allow(clippy::too_many_arguments)]
pub fn flash_partial_k4_module(
    nh: u32,
    nkv: u32,
    hd: u32,
    tmax: u32,
    scale: f32,
    nsplit: u32,
    blk: u32,
    knot: bool,
    compact: bool,
    v8: bool,
    nb_list: u32,
) -> Vec<u32> {
    flash_partial_impl(
        nh, nkv, hd, tmax, scale, nsplit, blk, knot, compact, v8, nb_list, true,
    )
}

/// One body for both K planes; `k4 = false` emits [`flash_partial_module`]'s module word for word
/// (the `tests/gpu_kv_int8v_footprint.rs` fingerprints).
#[allow(clippy::too_many_arguments)]
fn flash_partial_impl(
    nh: u32,
    nkv: u32,
    hd: u32,
    tmax: u32,
    scale: f32,
    nsplit: u32,
    blk: u32,
    knot: bool,
    compact: bool,
    v8: bool,
    nb_list: u32,
    k4: bool,
) -> Vec<u32> {
    assert!(
        !k4 || hd % I4_GROUP == 0,
        "the int4 K plane needs a head width in whole {I4_GROUP}s, got {hd}"
    );
    const WG: u32 = 64;
    assert!(
        knot || !compact,
        "compact addressing is meaningless without the kept list"
    );
    // COMPACT + int8 V (Orca item 646). The pool's V plane is `pool_fill_v8_module`'s: the int8
    // codes, position-major at the pool's stride — `pv8[(kvh·ppos + s)·(hd/4) + w]`, a
    // byte-for-byte copy of the cache's — and binding 11 is the pool's V-scale plane
    // `psv[kvh·ppos + s]`, the twin of `psk` on binding 7. Every fetch below is the cache's own
    // index expression with `tmax = ppos`, so the compact form reads the same bytes the
    // non-compact one reads and the two are bit-identical (`tests/gpu_kv_int8v_compact.rs`).
    // Before this the pair was refused by name — `pool_fill` had no `psv` plane to write — and
    // the device chain kept V at f16 beside the int8 K: 1544 against 1040 B per position per
    // layer at its geometry (nkv 2, hd 256). Bindings are positional: a caller that binds no
    // `psv` reads an unbound descriptor, which is the caller's contract, stated here by name.
    let group = nh / nkv.max(1);
    let nblocks = tmax.div_ceil(blk);
    // ── THE KEPT LIST'S ROW STRIDE IS NOT THIS KERNEL'S BLOCK COUNT ────────────────────────────
    // Under COMPACT the caller passes `tmax = ppos` (the pool's position count), because every
    // PLANE this kernel fetches is the pool's and the row pitch must be the pool's. But `kept` and
    // `slot` are not planes — they are the SELECTOR's output, written by `theta_select` and
    // `pool_alloc` at `h·nb_knot + j` with `nb_knot` the real context's block count. Deriving their
    // stride from `ppos` instead made head `h` read row `h·pblk`, so every head but 0 addressed
    // another head's list the moment `pblk ≠ nb_knot`.
    //
    // That is what "gpugate 5/6 at the full pool, 0/6 at 12 and at 8" was: at the full pool the two
    // strides COINCIDE and the bug is invisible. It was recorded as the participation cut being
    // unbudgeted — a real defect, and not this one. A wrong diagnosis that reproduces is the
    // expensive kind.
    //
    // `nb_list == 0` means "same as this kernel's own count", which is exactly the non-compact case
    // and keeps that path byte-identical.
    let nb_list = if nb_list == 0 { nblocks } else { nb_list };
    let slice_max = nblocks.div_ceil(nsplit) * blk; // worst-case keys a slice owns (kept ≤ all)
    let mut k = Kb::new();
    let q = k.ssbo_f(0);
    let kcq = k.ssbo_u(1); // int8 K cache (word-i-major, 4 codes/word) — the DP4A scoring lever
                           // `v8`: int8 V, position-major 4 codes/word, Vq[(kvh·tmax + pos)·(hd/4) + w], with its scale
                           // on binding 11. Otherwise f16 at hd per position.
    let vc = if v8 { k.ssbo_u(2) } else { k.ssbo_f16(2) };
    let po = k.ssbo_f(3);
    let pm = k.ssbo_f(4);
    let pl = k.ssbo_f(5);
    let params = k.ssbo_u(6);
    let sk = k.ssbo_f(7); // per-8-block K absmax scales sk[((kvh·NB)+b)·tmax + s], NB = hd/8 (1 when hd % 8 != 0)
    let kept = knot.then(|| k.ssbo_u(8)); // the selector's compacted block list kept[h·nblocks+j]
    let nkeptb = knot.then(|| k.ssbo_u(9)); // list length nkept[h]
                                            // COMPACT: the pool slot holding kept[h·nblocks+j], same shape as `kept`. Written by the
                                            // caller's `KvPool::plan` (bedrock::serve::model::kvpool), which is what makes the slot a
                                            // free variable at all — without a pool the slot IS the list position and this is the
                                            // identity. Preloaded into shared beside the block ids below, for the reason the kept
                                            // preload gives: a per-key GLOBAL load measured 2x the dense per-key cost.
    let slotb = compact.then(|| k.ssbo_u(10));
    // COMPUTED, for the reason `fused_rope_kv_fold_module`'s twin gives: bindings are positional
    // and 8-10 are optional, so a fixed number mis-addresses every buffer with the knot off.
    // Under compact the plane is the pool's `psv`, at the pool's stride (the note above).
    let vsc_bind = if compact {
        11
    } else if knot {
        10
    } else {
        8
    };
    let vsc = v8.then(|| k.ssbo_f(vsc_bind)); // per-token V absmax scale vsc[kvh·tmax + pos]; the pool's psv under compact
    let (qq, qqp) = k.shared_u32(hd / 4); // the packed int8 query (DP4A vec1), built once per WG
    let kseg = knot.then(|| k.shared_u32(slice_max / blk + 2)); // the slice's kept range, preloaded
    let sseg = compact.then(|| k.shared_u32(slice_max / blk + 2)); // ...and its pool slots
    let (psh, pshp) = k.shared_f32(slice_max);
    let (red, redp) = k.shared_f32(WG);
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let hs = k.udiv(gid, cwg); // h·nsplit + split
    let lane = k.umod(gid, cwg);
    let cns = k.cu(nsplit);
    let h = k.udiv(hs, cns);
    let split = k.umod(hs, cns);
    let ctot = k.cu(nh * nsplit);
    let guard = k.ult(hs, ctot);
    k.iff(guard, |mut k| {
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        let pos = k.load_u(params, c0);
        let len = k.iadd(pos, c1);
        let cg = k.cu(group);
        let kvh = k.udiv(h, cg);
        let chd = k.cu(hd);
        let ct = k.cu(tmax);
        let qbase = k.imul(h, chd);
        let vbase0 = k.imul(kvh, ct); // V row base: (kvh·Tmax + s)·hd + i (K base is word-i-major, below)
                                      // int8-quantize the query into shared packed codes qq + scale sq — the DP4A vec1, built
                                      // once per WG (the gemv's activation chart, reused). Score = scale·sq·sk[s]·⟨qq,Kq⟩.
        k.absmax_reduce_global(q, qbase, red, redp, hd, WG, lane);
        let qamax = k.shared_load(red, redp, c0);
        let inv127 = k.cf(1.0 / 127.0);
        let sq = k.fmul(qamax, inv127);
        let chd4 = k.cu(hd / 4);
        let chd8 = k4.then(|| k.cu(hd / 8));
        let kbase_w = match chd8 {
            Some(c8) => k.imul(kvh, c8), // int4 K: (kvh·(hd/8)+w)·tmax + s
            None => k.imul(kvh, chd4),   // K word-row base: (kvh·(hd/4)+w)·tmax + s
        };
        let nb = if hd % 8 == 0 { hd / 8 } else { 1 };
        let cnb = k.cu(nb);
        let nct = k.imul(cnb, ct);
        // int4 K: the scale row is `kvh·tmax`; int8: `(kvh·NB)·tmax`, block b at skbase + b·tmax
        let skbase = if k4 {
            k.imul(kvh, ct)
        } else {
            k.imul(kvh, nct)
        };
        k.loop_step(lane, chd4, cwg, |k, w| {
            let c4 = k.cu(4);
            let w4 = k.imul(w, c4);
            let base4 = k.iadd(qbase, w4);
            let word = k.pack_int8_global(q, base4, sq);
            k.shared_store_u(qq, qqp, w, word);
        });
        k.wg_barrier();
        // the kept VIRTUAL KEY STREAM: nk blocks × blk keys, sliced at KEY granularity. (Block-
        // granular slicing idled WGs whenever nk < nsplit — measured 3.5× vs the position-sliced
        // legacy at 2k.) Virtual key v ∈ [0, nk·blk): list index j = v/blk, block b = kept[j] (or
        // j dense), real key s = b·blk + v%blk, valid iff s < len (only the final cone block is
        // partial). psh slot = v − v0 — contiguous; invalid tail slots are never written nor read.
        let cblk = k.cu(blk);
        let cnb = k.cu(nblocks);
        let blkm1 = k.cu(blk - 1);
        let lp = k.iadd(len, blkm1);
        let nba = k.udiv(lp, cblk);
        // dense: the virtual stream IS the position stream — vtot = len, s = v, no validity test
        // (nba·blk would re-add a per-key guard the legacy drive never paid). knot: nk·blk.
        // NOTE (measured 2026-07-08): vtot_knot=nk·blk vs vtot_dense=len gives DIFFERENT slice
        // boundaries whenever ⌈nk·blk/nsplit⌉ ≠ ⌈len/nsplit⌉ → different f32 fold grouping →
        // ulp-level output drift, which the int8 requant chart amplifies chaotically across
        // layers (KNOTCMP keep-all rel dev ~1e0, argmax 15/16 — DEC_FLASHSPLIT=1 → 0.000e0
        // bit-identical). Benign (same class as the q4 carrier deviation), deterministic;
        // token-exactness is the MARGIN statement (SparseSelection.sparse_emits_same_token),
        // not bit-exactness. The pf=4096 0.000e0 of 2026-07-08 was a vlen coincidence (33=33).
        let vtot = if knot {
            let nk = k.load_u(nkeptb.unwrap(), h);
            let raw = k.imul(nk, cblk);
            // ── THE CONE BLOCK IS PARTIAL, AND COUNTING IT FULL IS WHAT MOVED THE BOUNDARY ──────
            // `nk·blk` counts the final block as `blk` keys when it holds only `len − (nba−1)·blk`.
            // With every block kept that makes vtot = nba·blk ≠ len, so `vlen = ⌈vtot/nsplit⌉`
            // differs from dense's and the split-K partials group different keys — the ~1e0 keep-all
            // deviation this file recorded on 2026-07-08 and called benign. It is not benign if the
            // cold read has to MATCH dense: subtracting the pad makes keep-all give vtot = len
            // EXACTLY, the boundaries coincide, and keep-all is bit-identical to dense at every
            // nsplit rather than only at nsplit=1.
            // `kept` is ascending, so the cone block is the last entry; block ids are `< nba`, so
            // `last ≥ nba−1` IS `last == nba−1` and needs no equality op.
            let one = k.cu(1);
            let nkm1 = k.e(OP_ISUB, k.uint, &[nk, one]);
            let cnbl0 = k.cu(nb_list);
            let krow0 = k.imul(h, cnbl0);
            let lastix = k.iadd(krow0, nkm1);
            let lastb = k.load_u(kept.unwrap(), lastix);
            let nbam1 = k.e(OP_ISUB, k.uint, &[nba, one]);
            let has_cone = k.e(OP_UGE, k.bool_t, &[lastb, nbam1]);
            let full = k.imul(nba, cblk);
            let pad = k.e(OP_ISUB, k.uint, &[full, len]);
            let zeru = k.cu(0);
            let padsel = k.e(OP_SELECT, k.uint, &[has_cone, pad, zeru]);
            k.e(OP_ISUB, k.uint, &[raw, padsel])
        } else {
            let _ = nba;
            len
        };
        let nsm1 = k.cu(nsplit - 1);
        let vnum = k.iadd(vtot, nsm1);
        let vlen = k.udiv(vnum, cns);
        let v0 = k.imul(split, vlen);
        let v0e = k.iadd(v0, vlen);
        let vover = k.ult(vtot, v0e);
        let v1 = k.e(OP_SELECT, k.uint, &[vover, vtot, v0e]);
        let cnbl = k.cu(nb_list);
        let krow = k.imul(h, cnbl); // the SELECTOR's stride, not this kernel's — see `nb_list`
                                    // EMPTY slices (v0 ≥ vtot: nsplit finer than the fold — a sparse cut folds only nkept blocks,
                                    // so high nsplit leaves trailing slices with no keys) trap the driver if they run the drive.
                                    // MEASURED (2026-07-08, qwen q4 sparse cut nk=3): a SINGLE empty slice → DEVICE_LOST (fs=96
                                    // no-empty clean, fs=97 one-empty crashes) — the degenerate v0≥vtot execution traps below the
                                    // SPIR-V (passes are provably empty-loop no-ops on paper). osFuse_grouping_free makes an empty
                                    // slice a clean no-op: write the neutral partial (m=−1e30 ⇒ combine weights it 0, l=0, o=0)
                                    // and SKIP preload+passes. v0 is WG-uniform ⇒ the guarded wg_barriers stay uniform (a whole
                                    // WG enters `haswork` or a whole WG takes the neutral branch).
        let haswork = k.ult(v0, vtot);
        let mt = k.e(OP_UGE, k.bool_t, &[v0, vtot]);
        k.iff(mt, |mut k| {
            k.loop_step(lane, chd, cwg, |k, i| {
                let ob = k.imul(hs, chd);
                let oidx = k.iadd(ob, i);
                let z = k.cf(0.0);
                k.store_f(po, oidx, z);
            });
            let is0e = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
            k.iff(is0e, |mut k| {
                let ng = k.cf(-1.0e30);
                let z = k.cf(0.0);
                k.store_f(pm, hs, ng);
                k.store_f(pl, hs, z);
                k
            });
            k
        });
        k.iff(haswork, |mut k| {
            // knot: preload the slice's kept range [v0/blk, ⌈v1/blk⌉] into shared — a per-key GLOBAL
            // kept load put a memory dependency in front of every score's address chain (measured 2×
            // the dense per-key cost); from shared it is off the critical path.
            let klo = k.udiv(v0, cblk);
            if knot {
                let v1p = k.iadd(v1, blkm1);
                let khi = k.udiv(v1p, cblk);
                let nkw = k.e(OP_ISUB, k.uint, &[khi, klo]);
                k.loop_step(lane, nkw, cwg, |k, w| {
                    let jw = k.iadd(klo, w);
                    let ki = k.iadd(krow, jw);
                    let b = k.load_u(kept.unwrap(), ki);
                    let (ksv, ksp) = kseg.unwrap();
                    k.shared_store_u(ksv, ksp, w, b);
                    if compact {
                        let sl = k.load_u(slotb.unwrap(), ki);
                        let (ssv, ssp) = sseg.unwrap();
                        k.shared_store_u(ssv, ssp, w, sl);
                    }
                });
                k.wg_barrier();
            }
            // virtual key v → (clamped key s, psh slot, valid). Dense: s = v (identity — the legacy
            // drive, always valid). Knot: via the preloaded shared kept segment; an overhanging key
            // (final partial block / synthetic fill) is CLAMPED to `pos` (a safe address) and its
            // score poisoned to −1e30 in pass 1 — exp gives exact 0, so passes stay BRANCHLESS
            // (a guard `iff` around the score loop measured ~4× per-key: it wrecks the schedule).
            let key_of = move |k: &mut Kb, v: u32| -> (u32, u32, Option<u32>) {
                let soff = k.e(OP_ISUB, k.uint, &[v, v0]);
                if knot {
                    let j = k.udiv(v, cblk);
                    let jrel = k.e(OP_ISUB, k.uint, &[j, klo]);
                    let (ks, ksp) = kseg.unwrap();
                    let b = k.shared_load_u(ks, ksp, jrel);
                    let off = k.umod(v, cblk);
                    let bb = k.imul(b, cblk);
                    let s = k.iadd(bb, off);
                    let valid = k.ult(s, len);
                    // ── COMPACT: the KV address is the LIST slot, not the block id ───────────────
                    // This is what lets the device hold `nkept·blk` positions instead of `tmax`.
                    // With a scattered upload writing kept block `j` into staging slot `j`, key
                    // `v` lives at `j·blk + off`, so the resident K/V is O(budget) and flat in
                    // context — the 104 GiB of KV an 8B needs at 1M becomes ~113 MB of hot window.
                    // `s` is still the REAL position and is still what decides validity (`s < len`)
                    // and what the caller's bookkeeping means; only the fetch address moves.
                    // compact=false ⇒ `addr = s`, byte-identical to the pre-compact kernel (D3).
                    //
                    // The slot is NOT the list position `j`. It was, while the only filler
                    // re-uploaded every kept block every step and could therefore choose to write
                    // block j at j. A delta filler cannot: a block that survives from the previous
                    // step keeps the slot it already occupies, wherever the selection has since
                    // moved it in the list. So the caller supplies the mapping and the fetch reads
                    // it — `ColdTierDecode.delta_serve_is_exact` is what says the bytes there are
                    // still the right bytes.
                    let addr = if compact {
                        let (ssv, ssp) = sseg.unwrap();
                        let sl = k.shared_load_u(ssv, ssp, jrel);
                        let jb = k.imul(sl, cblk);
                        k.iadd(jb, off)
                    } else {
                        s
                    };
                    // The invalid-key clamp must land INSIDE the buffer being addressed. Under
                    // compact that buffer is the pool, whose position count is far below `pos`,
                    // so clamping to `pos` would read out of bounds. Slot 0 is always in range and
                    // the score is poisoned to -1e30 either way.
                    let safe = if compact { k.cu(0) } else { pos };
                    let sc = k.e(OP_SELECT, k.uint, &[valid, addr, safe]);
                    (sc, soff, Some(valid))
                } else {
                    (v, soff, None)
                }
            };
            // pass 1: score → psh[v−v0], local max (valid keys only)
            let lmax = k.fvar_f();
            let neg = k.cf(-1.0e30);
            k.store_var(lmax, neg);
            let v0l = k.iadd(v0, lane);
            k.loop_step(v0l, v1, cwg, |k, v| {
                let (s, soff, valid) = key_of(k, v);
                // the score dot in the DP4A chart: ⟨qq, Kq[·,s]⟩ integer, ×scale·sq·sk[s] (4×
                // throughput + K one byte not two). `fold_in_the_seed_chart` on the SCORE. At int4
                // the scale is per 32-code group, inside `dp4a_score_i4` (`sk[(kvh·tmax+s)·G+g]`);
                // at int8 per 8-dim block, block b's words under block b's scale.
                let sc0 = if k4 {
                    let skrow = k.imul(kvh, ct);
                    let skidx = k.iadd(skrow, s);
                    let cg = k.cu(hd / I4_GROUP);
                    let sbase = k.imul(skidx, cg);
                    let fsum = k.dp4a_score_i4(kcq, qq, qqp, kbase_w, s, ct, hd / 8, sk, sbase);
                    let csc = k.cf(scale);
                    let t0 = k.fmul(csc, sq);
                    k.fmul(t0, fsum)
                } else {
                    let wblk = (hd / 4) / nb;
                    let acc = k.fvar_f();
                    let zf = k.cf(0.0);
                    k.store_var(acc, zf);
                    for b in 0..nb {
                        let w0b = k.cu(b * wblk);
                        let wbn = k.cu(wblk);
                        let part = k.dp4a_score(kcq, qq, qqp, kbase_w, s, ct, w0b, wbn);
                        let cb = k.cu(b);
                        let bct = k.imul(cb, ct);
                        let skt = k.iadd(skbase, bct);
                        let skidx = k.iadd(skt, s);
                        let skv = k.load_f(sk, skidx);
                        let t1 = k.fmul(sq, skv);
                        let term = k.fmul(t1, part);
                        let a0 = k.load_var_f(acc);
                        let a1 = k.fadd(a0, term);
                        k.store_var(acc, a1);
                    }
                    let csc = k.cf(scale);
                    let raw = k.load_var_f(acc);
                    k.fmul(csc, raw)
                };
                let sc = if let Some(vd) = valid {
                    let neg9 = k.cf(-1.0e30);
                    k.e(OP_SELECT, k.float, &[vd, sc0, neg9])
                } else {
                    sc0
                };
                k.shared_store(psh, pshp, soff, sc);
                let m0 = k.load_var_f(lmax);
                let m1 = k.ext2(GLSL_FMAX, m0, sc);
                k.store_var(lmax, m1);
            });
            let lm = k.load_var_f(lmax);
            k.shared_store(red, redp, lane, lm);
            k.wg_barrier();
            k.tree_reduce(red, redp, WG, lane, true);
            let m = k.shared_load(red, redp, c0);
            // THE red[0] REUSE BARRIER (Orca item 633, apeiron PR 88): every lane has now read m
            // out of red[0]; pass 2 below ends with each lane storing its partial sum into
            // red[lane] — lane 0's into red[0] — and without this barrier a lane of a
            // later-scheduled warp can read m AFTER that store and exponentiate against a partial
            // sum. MEASURED on the build box's RTX 3060 (driver 580.196.07): 12-14 of 512 (head,
            // split) workgroups per dispatch at the serving chain's shape, the slice max exact
            // (lane 0 writes it from its own, program-ordered read) and the slice sum impossible;
            // 0 of 144 differing reads over 48 dispatches x 2 positions x 3 runs with this
            // barrier. The sync merge 727c8dee (Orca item 663) dropped it; re-measured on
            // lavapipe at the 1024-key shape with 8 splits: every slice's max exact, every
            // slice's sum a third of the chart's, the row off by 1.0; with the barrier, 3.0e-7.
            k.wg_barrier();
            // pass 2: exp(score − m) into psh, local sum — the same virtual drive
            let lsum = k.fvar_f();
            let z2 = k.cf(0.0);
            k.store_var(lsum, z2);
            k.loop_step(v0l, v1, cwg, |k, v| {
                let (_s, soff, valid) = key_of(k, v);
                let sv = k.shared_load(psh, pshp, soff);
                let dd = k.fsub(sv, m);
                let e0 = k.ext1(GLSL_EXP, dd);
                // FORCE poison → 0, not via underflow: an ALL-poison slice has m = −1e30 = the poison
                // value, so exp(psh − m) = exp(0) = 1 (the underflow assumption fails). The SELECT is
                // branchless and unconditional-correct.
                let e = if let Some(vd) = valid {
                    let zf = k.cf(0.0);
                    k.e(OP_SELECT, k.float, &[vd, e0, zf])
                } else {
                    e0
                };
                // ── int8 V: the per-POSITION scale rides in `psh`, not in the pass-3 inner loop ──
                // `Σ_s p_s·(v̂_{s,i}·λ_s) = Σ_s (p_s·λ_s)·v̂_{s,i}` — the scale depends on the key,
                // not the dim, so folding it here costs ONE multiply per key and folding it in
                // pass 3 would cost one per (key, dim) plus a global load per element. Pass 3 then
                // reads raw codes and multiplies by nothing.
                //
                // Reassociation, and it is not free: the products are formed as `(p·λ)·v̂` rather
                // than `p·(v̂·λ)`. The ADDITION order into each accumulator is untouched — which is
                // the invariant `tier.rs` keeps and the one that matters — but the roundings differ,
                // so this is not bit-identical to the f16 path and is not claimed to be.
                let stored = match vsc {
                    // `e0`, not `e`: an invalid key's scale may be uninitialised, and `0·NaN` is
                    // NaN. The SELECT below zeroes the product outright, which a multiply cannot.
                    Some(vsc) => {
                        let si = k.iadd(vbase0, _s);
                        let lam = k.load_f(vsc, si);
                        let p0 = k.fmul(e0, lam);
                        if let Some(vd) = valid {
                            let zf = k.cf(0.0);
                            k.e(OP_SELECT, k.float, &[vd, p0, zf])
                        } else {
                            p0
                        }
                    }
                    None => e,
                };
                k.shared_store(psh, pshp, soff, stored);
                // the DENOMINATOR is the unscaled Σ exp — `λ` belongs to V, not to the softmax
                let s0v = k.load_var_f(lsum);
                let s1v = k.fadd(s0v, e);
                k.store_var(lsum, s1v);
            });
            let ls = k.load_var_f(lsum);
            k.shared_store(red, redp, lane, ls);
            k.wg_barrier();
            k.tree_reduce(red, redp, WG, lane, false);
            let d = k.shared_load(red, redp, c0);
            // pass 3: o_i = Σ_s psh·V[s,i] (UN-normalized). Dim per lane, serial over the slice's keys.
            k.loop_step(lane, chd, cwg, |k, i| {
                let acc = k.fvar_f();
                let z = k.cf(0.0);
                k.store_var(acc, z);
                k.loop_u(v0, v1, |mut k, v| {
                    let (s, soff, valid) = key_of(&mut k, v);
                    let p = k.shared_load(psh, pshp, soff); // 0 for poisoned slots (pass 2)
                    let vi1 = k.iadd(vbase0, s);
                    // int8: Vq[(kvh·tmax + s)·(hd/4) + i/4], byte i%4. The scale is already in `p`.
                    let vv0 = if vsc.is_some() {
                        let c4v = k.cu(4);
                        let chd4v = k.cu(hd / 4);
                        let vr = k.imul(vi1, chd4v);
                        let w = k.udiv(i, c4v);
                        let widx = k.iadd(vr, w);
                        let word = k.load_u(vc, widx);
                        let sub = k.umod(i, c4v);
                        k.int8_lane_f(word, sub)
                    } else {
                        let vi2 = k.imul(vi1, chd);
                        let vidx = k.iadd(vi2, i);
                        k.load_f16(vc, vidx)
                    };
                    // poison V is UNINITIALIZED (may be Inf/NaN); p=0 but 0·Inf=NaN, so zero the V too.
                    let vv = if let Some(vd) = valid {
                        let zf = k.cf(0.0);
                        k.e(OP_SELECT, k.float, &[vd, vv0, zf])
                    } else {
                        vv0
                    };
                    let pr = k.fmul(p, vv);
                    let a0 = k.load_var_f(acc);
                    let a1 = k.fadd(a0, pr);
                    k.store_var(acc, a1);
                    k
                });
                let af = k.load_var_f(acc);
                let ob = k.imul(hs, chd);
                let oidx = k.iadd(ob, i);
                k.store_f(po, oidx, af);
            });
            // lane 0 writes this slice's m and l
            let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
            k.iff(is0, |mut k| {
                k.store_f(pm, hs, m);
                k.store_f(pl, hs, d);
                k
            });
            k
        }); // end iff(haswork) — empty slices skipped the drive above
        k
    });
    k.finish(WG)
}

// ══════════════════════ the fused rope-fold prologue (`DEC_ROPEFLASH`) ══════════════════════

/// `absmax_{i<n} |src[i]|` over a **Workgroup-shared** f32 array into `red[0]` (floored at 1e-12),
/// by the same `loop_step` fold + [`Kb::tree_reduce`] [`Kb::absmax_reduce_global`] uses. The shared
/// twin exists because the fused kernel holds q and the current K/V in workgroup memory, never a
/// storage buffer, so the `fused_rope_kv_fold` → `flash_partial` hand-off needs no pipeline barrier.
fn absmax_reduce_shared(
    k: &mut Kb,
    src: u32,
    srcp: u32,
    red: u32,
    redp: u32,
    n: u32,
    wg: u32,
    tid: u32,
) {
    let cwg = k.cu(wg);
    let cn = k.cu(n);
    let mxv = k.fvar_f();
    let tiny = k.cf(1.0e-12);
    k.store_var(mxv, tiny);
    k.loop_step(tid, cn, cwg, |k, i| {
        let v = k.shared_load(src, srcp, i);
        let f = k.float;
        let g = k.glsl;
        let av = k.e(OP_EXT_INST, f, &[g, GLSL_FABS, v]);
        let m0 = k.load_var_f(mxv);
        let m1 = k.ext2(GLSL_FMAX, m0, av);
        k.store_var(mxv, m1);
    });
    let a = k.load_var_f(mxv);
    k.shared_store(red, redp, tid, a);
    k.wg_barrier();
    k.tree_reduce(red, redp, wg, tid, true);
}

/// Per-8-block K scales of a **Workgroup-shared** f32 array into `red[0..nb]`
/// (`red[b] = max_{8b ≤ i < 8b+8} |src[i]| / 127`, floored at 1e-12 like
/// [`absmax_reduce_shared`]). Every lane folds every block serially from shared —
/// `nb·8` shared loads per lane, exact because max is order-free — and lane 0 stores
/// the scales (the caller barriers before any read). `nb = 1` degenerates to the
/// whole-array absmax scale in `red[0]`.
fn k_block_scales_shared(k: &mut Kb, src: u32, srcp: u32, red: u32, redp: u32, nb: u32, lane: u32) {
    let inv127 = k.cf_bits(0x3c01_0204);
    let tiny = k.cf(1.0e-12);
    let c8w = k.cu(8);
    let c0 = k.cu(0);
    for b in 0..nb {
        let acc = k.fvar_f();
        k.store_var(acc, tiny);
        let b32 = k.cu(b * 8);
        k.loop_u(c0, c8w, |mut k, j| {
            let idx = k.iadd(b32, j);
            let v = k.shared_load(src, srcp, idx);
            let f = k.float;
            let g = k.glsl;
            let av = k.e(OP_EXT_INST, f, &[g, GLSL_FABS, v]);
            let a0 = k.load_var_f(acc);
            let m1 = k.ext2(GLSL_FMAX, a0, av);
            k.store_var(acc, m1);
            k
        });
        let am = k.load_var_f(acc);
        let sc = k.fmul(am, inv127);
        let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
        k.iff(is0, |mut k| {
            let cb = k.cu(b);
            k.shared_store(red, redp, cb, sc);
            k
        });
    }
}

/// Pack 4 f32 values `src[base..base+4]` of a **Workgroup-shared** array into one int8 word with
/// `scale` — [`Kb::pack_int8_global`]'s shared-memory twin (identical `int8_code`).
fn pack_int8_shared(k: &mut Kb, src: u32, srcp: u32, base: u32, scale: u32) -> u32 {
    let word = k.fvar_u();
    let z = k.cu(0);
    k.store_var(word, z);
    let c0 = k.cu(0);
    let four = k.cu(4);
    k.loop_u(c0, four, |mut k, b| {
        let idx = k.iadd(base, b);
        let v = k.shared_load(src, srcp, idx);
        let byte = k.int8_code(v, scale);
        let u = k.uint;
        let c8 = k.cu(8);
        let sh = k.imul(b, c8);
        let shifted = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[byte, sh]);
        let w0 = k.load_var_u(word);
        let w1 = k.e(OP_BITWISE_OR, u, &[w0, shifted]);
        k.store_var(word, w1);
        k
    });
    k.load_var_u(word)
}

/// `dst[i] = Σ_{s<segs} src[s·n + i] (+ bias[i])` as a **register** value — [`Kb::fold_bias_store`]
/// with the store dropped. Same ascending-`s` summation order (so the f32 association is
/// unchanged), used by the fused prologue to keep the folded value in a register rather than
/// round-tripping it through a storage buffer.
fn fold_bias_reg(k: &mut Kb, src: u32, bias: Option<u32>, i: u32, n: u32, segs: u32) -> u32 {
    let v = if segs <= 1 {
        k.load_f(src, i)
    } else {
        let acc = k.fvar_f();
        let z = k.cf(0.0);
        k.store_var(acc, z);
        let c0 = k.cu(0);
        let cseg = k.cu(segs);
        k.loop_u(c0, cseg, |mut k, s| {
            let cn = k.cu(n);
            let b = k.imul(s, cn);
            let idx = k.iadd(b, i);
            let p = k.load_f(src, idx);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, p);
            k.store_var(acc, a1);
            k
        });
        k.load_var_f(acc)
    };
    match bias {
        Some(b) => {
            let bv = k.load_f(b, i);
            k.fadd(v, bv)
        }
        None => v,
    }
}

/// **The RoPE pass over a head's workgroup array** — rotate `src[0..rope_dims]` (partner exchange
/// through the shared array itself, read into registers before `dst` is written) and pass the tail
/// `rope_dims..hd` through unchanged. The arithmetic is byte-for-byte the rotation inside
/// [`crate::gpu::nn::fused_rope_kv_fold_module`] (same angle, same range reduction, same operation
/// order), per dim; only the lane→dim mapping differs (this walks `d = lane, lane+wg, …`).
#[allow(clippy::too_many_arguments)]
fn rope_shared(
    k: &mut Kb,
    src: u32,
    srcp: u32,
    dst: u32,
    dstp: u32,
    hd: u32,
    rope_dims: u32,
    d2: u32,
    two_over_hd: u32,
    pos: u32,
    lane: u32,
    wg: u32,
) {
    let chd = k.cu(hd);
    let cwg = k.cu(wg);
    let cd2 = k.cu(d2);
    let crot = k.cu(rope_dims);
    let inv2pi = k.cf(1.0 / (2.0 * std::f32::consts::PI));
    let c1 = k.cf(6.283_203_125_f32); // 2π high part, exact in f32 (13 bits)
    let c2 = k.cf(2.0 * std::f32::consts::PI - 6.283_203_125_f32); // 2π low part
    let f = k.float;
    k.loop_step(lane, chd, cwg, |k, d| {
        let jl = k.umod(d, cd2);
        let is_hi = k.e(OP_UGE, k.bool_t, &[d, cd2]);
        let jf = k.utof(jl);
        let expo = k.fmul(jf, two_over_hd);
        let invf = k.ext1(GLSL_EXP, expo);
        let posf = k.utof(pos);
        let ang0 = k.fmul(posf, invf);
        let nr0 = k.fmul(ang0, inv2pi);
        let n = k.ext1(GLSL_ROUND, nr0);
        let nc1 = k.fmul(n, c1);
        let a1 = k.fsub(ang0, nc1);
        let nc2 = k.fmul(n, c2);
        let ang = k.fsub(a1, nc2);
        let c = k.ext1(GLSL_COS, ang);
        let sn = k.ext1(GLSL_SIN, ang);
        let j2 = k.iadd(jl, cd2);
        let x0 = k.shared_load(src, srcp, jl);
        let x1 = k.shared_load(src, srcp, j2);
        let a = k.fmul(x0, c);
        let b = k.fmul(x1, sn);
        let r_lo = k.fsub(a, b);
        let cc = k.fmul(x1, c);
        let dd = k.fmul(x0, sn);
        let r_hi = k.fadd(cc, dd);
        let rot = k.e(OP_SELECT, f, &[is_hi, r_hi, r_lo]);
        let is_rot = k.ult(d, crot);
        let xsrc = k.shared_load(src, srcp, d);
        let out = k.e(OP_SELECT, f, &[is_rot, rot, xsrc]);
        k.shared_store(dst, dstp, d, out);
    });
}

/// The integer q·k of the **in-shared** current position over words `w0 .. w0+nwords`:
/// `Σ OpSDot(qq[w], kqs[w])` — identical
/// to [`Kb::dp4a_score`]'s sum over the cache words (`Σ` is over `i32`, so the grouping is exact).
fn dp4a_score_shared(
    k: &mut Kb,
    qq: u32,
    qqp: u32,
    kqs: u32,
    kqsp: u32,
    w0: u32,
    nwords: u32,
) -> u32 {
    k.dp4a = true;
    let sint = k.sint_ty();
    let iacc = k.fvar_s();
    let z = k.sconst0();
    k.store_var(iacc, z);
    let c0 = k.cu(0);
    k.loop_u(c0, nwords, |mut k, j| {
        let w = k.iadd(w0, j);
        let qw = k.shared_load_u(qq, qqp, w);
        let kw = k.shared_load_u(kqs, kqsp, w);
        let d4 = k.e(OP_SDOT, sint, &[qw, kw, PACKED_VEC_4X8]);
        let a0 = k.load_var_s(iacc);
        let a1 = k.e(OP_IADD, sint, &[a0, d4]);
        k.store_var(iacc, a1);
        k
    });
    let isum = k.load_var_s(iacc);
    let f = k.float;
    k.e(OP_CONVERT_S_TO_F, f, &[isum])
}

/// The workgroup `max` of each lane value in `vs`, one `(value, sg, sgp)` per reduction (`sg` a
/// WG-sized shared f32 array, one per reduction): every lane stores its `subgroupMax` at
/// `sg[lane]`, one barrier serves all of them, then each lane folds `sg[j]` for `j = 0, s, 2s, …`
/// with `s = subgroupAdd(1)` the subgroup size. Exact (max is order-free). Assumes the subgroups
/// tile the local index contiguously (1-D workgroup of whole subgroups). Time: one subgroup op per
/// value, one barrier, `wg/s` shared loads per value.
fn wg_fmax_sg(k: &mut Kb, vs: &[(u32, u32, u32)], lane: u32, wg: u32) -> Vec<u32> {
    const OP_GROUP_NON_UNIFORM_IADD: u32 = 349;
    const OP_GROUP_NON_UNIFORM_FMAX: u32 = 358;
    k.sg_arith = true;
    let f = k.float;
    let ui = k.uint;
    let scope = k.cu(3);
    let c1 = k.cu(1);
    let sgsize = k.e(OP_GROUP_NON_UNIFORM_IADD, ui, &[scope, 0, c1]);
    for &(v, sg, sgp) in vs {
        let m = k.e(OP_GROUP_NON_UNIFORM_FMAX, f, &[scope, 0, v]);
        k.shared_store(sg, sgp, lane, m);
    }
    k.wg_barrier();
    let c0 = k.cu(0);
    let cwg = k.cu(wg);
    let mut out = Vec::with_capacity(vs.len());
    for &(_, sg, sgp) in vs {
        let acc = k.fvar_f();
        let a0 = k.shared_load(sg, sgp, c0);
        k.store_var(acc, a0);
        k.loop_step(sgsize, cwg, sgsize, |k, j| {
            let b = k.shared_load(sg, sgp, j);
            let a = k.load_var_f(acc);
            let m = k.ext2(GLSL_FMAX, a, b);
            k.store_var(acc, m);
        });
        out.push(k.load_var_f(acc));
    }
    out
}

/// The per-lane half of [`absmax_reduce_shared`]: `max(1e-12, max_{i ≡ tid mod wg} |src[i]|)`.
fn absmax_local_shared(k: &mut Kb, src: u32, srcp: u32, n: u32, wg: u32, tid: u32) -> u32 {
    let cwg = k.cu(wg);
    let cn = k.cu(n);
    let mxv = k.fvar_f();
    let tiny = k.cf(1.0e-12);
    k.store_var(mxv, tiny);
    k.loop_step(tid, cn, cwg, |k, i| {
        let v = k.shared_load(src, srcp, i);
        let f = k.float;
        let g = k.glsl;
        let av = k.e(OP_EXT_INST, f, &[g, GLSL_FABS, v]);
        let m0 = k.load_var_f(mxv);
        let m1 = k.ext2(GLSL_FMAX, m0, av);
        k.store_var(mxv, m1);
    });
    k.load_var_f(mxv)
}

/// The pass-3 key chunk of [`flash_partial_fold_module`]: `DEC_FLASH_UNROLL` (default 8; 1 is the
/// serial one-key-per-iteration walk). Read once per module build.
fn flash_unroll() -> u32 {
    std::env::var("DEC_FLASH_UNROLL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8u32)
        .max(1)
}

/// **The `fused_rope_kv_fold` prologue folded into `flash_partial`** — one dispatch where the decode
/// path records `fused_rope_kv_fold` and `flash_partial` as two. Dense decode only (`knot = compact =
/// v8 = false`), the configuration [`super::super::gpu::decode::layer::record_layer`] runs under
/// `DEC_ROPEFLASH = 1`.
///
/// Each WG is one (q-head `h`, split). The prologue folds the qkv split-K partials (`segs`) + bias
/// and applies RoPE into **workgroup memory** exactly as [`fused_rope_kv_fold_module`] does (same f32
/// operations, same order), so the q and the quantized K are bit-identical to the two-dispatch path.
/// The current position `pos` is the last key. Every WG whose slice covers it recomputes that
/// position's K (int8 codes + scale, the identical `int8_code` chart) and V (rounded to f16, exactly
/// as the f16 cache would hold it) in shared, and uses those values for `pos` instead of reading the
/// cache — so no read races the one designated writer. The first q-head of each KV group (`h %
/// group == 0`) in the covering split is the sole writer of the cache for `pos`; the others
/// recompute the same bits but store nothing (concurrent identical stores are still a race).
///
/// Bindings: 0 = `kcq` (int8 K cache), 1 = `vc` (f16 V cache), 2 = `partial_o`, 3 = `partial_m`,
/// 4 = `partial_l`, 5 = `params`, 6 = `sk` (K scale plane), 7 = qkv split-K partials (`segs·qkvm`),
/// 8 = qkv bias (only when `bias`). Dispatch `(nh·nsplit, 1, 1)` at LocalSize [`WG`].
///
/// [`fused_rope_kv_fold_module`]: crate::gpu::nn::fused_rope_kv_fold_module
/// [`super::super::gpu::decode::layer::record_layer`]: crate::gpu::decode::layer::record_layer
#[allow(clippy::too_many_arguments)]
pub fn flash_partial_fold_module(
    nh: u32,
    nkv: u32,
    hd: u32,
    tmax: u32,
    scale: f32,
    nsplit: u32,
    blk: u32,
    theta: f32,
    segs: u32,
    bias: bool,
    rope_dims: u32,
) -> Vec<u32> {
    flash_partial_fold_impl(
        nh, nkv, hd, tmax, scale, nsplit, blk, theta, segs, bias, rope_dims, false,
    )
}

/// [`flash_partial_fold_module`] with the K plane at int4 (Orca item 673, `APEIRON_KV_BITS = 4`):
/// the covering workgroup's current K is quantised by the CPU `KvCarrier::Q4` chart
/// ([`Kb::i4_scales_shared`] / [`Kb::pack_int4_shared`]) into `kqs[0..hd/8]` and the shared group
/// scales, the designated writer stores them as `kcq[(kvh·(hd/8)+w)·tmax + pos]` and
/// `sk[(kvh·tmax + pos)·G + g]`, and both the in-shared score ([`Kb::dp4a_score_i4_shared`]) and
/// the cache reads ([`Kb::dp4a_score_i4`]) take the group scale inside the dot. Bindings as the
/// int8 kernel's.
#[allow(clippy::too_many_arguments)]
pub fn flash_partial_fold_k4_module(
    nh: u32,
    nkv: u32,
    hd: u32,
    tmax: u32,
    scale: f32,
    nsplit: u32,
    blk: u32,
    theta: f32,
    segs: u32,
    bias: bool,
    rope_dims: u32,
) -> Vec<u32> {
    flash_partial_fold_impl(
        nh, nkv, hd, tmax, scale, nsplit, blk, theta, segs, bias, rope_dims, true,
    )
}

/// One body for both K planes; `k4 = false` emits [`flash_partial_fold_module`]'s module word for
/// word.
#[allow(clippy::too_many_arguments)]
fn flash_partial_fold_impl(
    nh: u32,
    nkv: u32,
    hd: u32,
    tmax: u32,
    scale: f32,
    nsplit: u32,
    blk: u32,
    theta: f32,
    segs: u32,
    bias: bool,
    rope_dims: u32,
    k4: bool,
) -> Vec<u32> {
    assert!(
        !k4 || hd % I4_GROUP == 0,
        "the int4 K plane needs a head width in whole {I4_GROUP}s, got {hd}"
    );
    const WG: u32 = 64;
    assert!(
        !(blk == 0),
        "the rope-fold prologue is the dense decode path; blk > 0"
    );
    assert!(
        rope_dims <= hd && rope_dims % 2 == 0,
        "rope_dims {rope_dims} must be even and at most hd {hd}"
    );
    let group = nh / nkv.max(1);
    let qn = nh * hd;
    let kn = nkv * hd;
    let qkvm = qn + 2 * kn;
    let d2 = rope_dims / 2;
    let nblocks = tmax.div_ceil(blk);
    let slice_max = nblocks.div_ceil(nsplit) * blk;
    let mut k = Kb::new();
    let kcq = k.ssbo_u(0);
    let vc = k.ssbo_f16(1);
    let po = k.ssbo_f(2);
    let pm = k.ssbo_f(3);
    let pl = k.ssbo_f(4);
    let params = k.ssbo_u(5);
    let sk = k.ssbo_f(6);
    let qkvp = k.ssbo_f(7);
    let qkvb = bias.then(|| k.ssbo_f(8));
    let two_over_hd = k.cf(-2.0 / rope_dims as f32 * theta.ln());
    // workgroup scratch: q (un-roped exchange + roped), the current K (roped), the current V
    // (f16-rounded), the packed current-K codes and the packed q codes; `qun` is reused for the K
    // exchange once the roped q lives in `qsh`.
    let (qun, qunp) = k.shared_f32(hd);
    let (qsh, qshp) = k.shared_f32(hd);
    let (ksh, kshp) = k.shared_f32(hd);
    let (vsh, vshp) = k.shared_f32(hd);
    let (qq, qqp) = k.shared_u32(hd / 4);
    // the current K's packed codes: hd/4 int8 words, or hd/8 int4 words with their G group
    // scales beside them (k4)
    let (kqs, kqsp) = if k4 {
        k.shared_u32(hd / 8)
    } else {
        k.shared_u32(hd / 4)
    };
    let (skg, skgp) = if k4 {
        k.shared_f32(hd / I4_GROUP)
    } else {
        (0, 0)
    };
    let (psh, pshp) = k.shared_f32(slice_max);
    let (red, redp) = k.shared_f32(WG);
    // `v2` (`DEC_FLASH_V2`, default 1; 0 builds the previous kernel): the covering WG's K/V
    // prologue shares the q prologue's load, rope and absmax phases, the three max reductions
    // run on subgroups, and pass 3 walks the keys in chunks of `UNROLL` loads.
    let v2 = std::env::var("DEC_FLASH_V2").map_or(true, |v| v != "0");
    let (kun, kunp) = k.shared_f32(hd);
    let (sgr, sgrp) = k.shared_f32(WG);
    let (sgk, sgkp) = k.shared_f32(WG);
    let chd = k.cu(hd);
    let cwg = k.cu(WG);
    let chd4 = k.cu(hd / 4);
    let gid = k.gid_comp(0);
    let hs = k.udiv(gid, cwg); // h·nsplit + split
    let lane = k.umod(gid, cwg);
    let cns = k.cu(nsplit);
    let h = k.udiv(hs, cns);
    let split = k.umod(hs, cns);
    let ctot = k.cu(nh * nsplit);
    let guard = k.ult(hs, ctot);
    k.iff(guard, |mut k| {
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        let pos = k.load_u(params, c0);
        let len = k.iadd(pos, c1);
        let cg = k.cu(group);
        let kvh = k.udiv(h, cg);
        let ct = k.cu(tmax);
        let cqn = k.cu(qn);
        let ckn = k.cu(kn);
        let kvbase = k.imul(kvh, chd);
        let kbase = k.iadd(cqn, kvbase);
        let vbase = k.iadd(kbase, ckn);
        // ── the virtual-key slice (dense: the position stream itself) ─────────────────────────
        let nsm1 = k.cu(nsplit - 1);
        let vnum = k.iadd(len, nsm1);
        let vlen = k.udiv(vnum, cns);
        let v0 = k.imul(split, vlen);
        let v0e = k.iadd(v0, vlen);
        let vover = k.ult(len, v0e);
        let v1 = k.e(OP_SELECT, k.uint, &[vover, len, v0e]);
        let kbase_w = if k4 {
            let chd8 = k.cu(hd / 8);
            k.imul(kvh, chd8)
        } else {
            k.imul(kvh, chd4)
        };
        let vbase0 = k.imul(kvh, ct);
        let nb = if hd % 8 == 0 { hd / 8 } else { 1 };
        let wblk = (hd / 4) / nb;
        let cnb = k.cu(nb);
        let skbase = k.imul(vbase0, cnb); // (kvh·NB)·tmax: block b at skbase + b·tmax
                                          // the WG whose slice holds `pos` recomputes that position's K/V in shared; the first
                                          // q-head of the KV group (`h % group == 0`) is the designated cache writer.
        let posge = k.e(OP_UGE, k.bool_t, &[pos, v0]);
        let poslt = k.ult(pos, v1);
        let covering = k.e(OP_LOGICAL_AND, k.bool_t, &[posge, poslt]);
        let hmod = k.umod(h, cg);
        let designated = k.e(OP_IEQ, k.bool_t, &[hmod, c0]);
        let inv127 = k.cf(1.0 / 127.0);
        let scposv = k.fvar_f();
        let zf0 = k.cf(0.0);
        k.store_var(scposv, zf0);
        let bq = k.imul(h, chd);
        // V (un-roped), rounded to f16 so the in-shared value is exactly what the cache holds.
        let fold_v = |k: &mut Kb, d: u32| {
            let iq = k.iadd(vbase, d);
            let vval = fold_bias_reg(k, qkvp, qkvb, iq, qkvm, segs);
            let hb = k.e(OP_FCONVERT, k.float16, &[vval]);
            let back = k.e(OP_FCONVERT, k.float, &[hb]);
            k.shared_store(vsh, vshp, d, back);
            k.iff(designated, |mut k| {
                let vrow = k.imul(kvh, ct);
                let vpos = k.iadd(vrow, pos);
                let vb = k.imul(vpos, chd);
                let vidx = k.iadd(vb, d);
                k.store_f16(vc, vidx, vval);
                k
            });
        };
        // the packed int8 K chart into shared, the designated writer also storing it to the cache.
        let pack_k = |k: &mut Kb, skpos: u32| {
            k.loop_step(lane, chd4, cwg, |k, w| {
                let c4 = k.cu(4);
                let l4 = k.imul(w, c4);
                let scw = if nb == 1 {
                    skpos
                } else {
                    // word `w` lies in block `w/wblk`; its scale is `red[w/wblk]` (published by
                    // `k_block_scales_shared` before this pack runs)
                    let cwb = k.cu(wblk);
                    let sidx = k.udiv(w, cwb);
                    k.shared_load(red, redp, sidx)
                };
                let word = pack_int8_shared(k, ksh, kshp, l4, scw);
                k.shared_store_u(kqs, kqsp, w, word);
                k.iff(designated, |mut k| {
                    let wrow0 = k.imul(kvh, chd4);
                    let wrow = k.iadd(wrow0, w);
                    let w1 = k.imul(wrow, ct);
                    let kidx = k.iadd(w1, pos);
                    k.store_u(kcq, kidx, word);
                    k
                });
            });
        };
        let store_sk = |k: &mut Kb, skpos: u32| {
            let isz = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
            let st = k.e(OP_LOGICAL_AND, k.bool_t, &[designated, isz]);
            k.iff(st, |mut k| {
                if nb == 1 {
                    let skidx = k.iadd(vbase0, pos);
                    k.store_f(sk, skidx, skpos);
                } else {
                    let cnb = k.cu(nb);
                    k.loop_u(c0, cnb, |mut k, b| {
                        let scb = k.shared_load(red, redp, b);
                        let bct = k.imul(b, ct);
                        let skt = k.iadd(skbase, bct);
                        let skidx = k.iadd(skt, pos);
                        k.store_f(sk, skidx, scb);
                        k
                    });
                }
                k
            });
        };
        // the int4 K chart (k4): the roped K's group scales from shared (the barrier publishes
        // them), 8 codes/word in the DP4A phase order into `kqs`, and the designated writer's two
        // planes — `kcq[(kvh·(hd/8)+w)·tmax + pos]` and `sk[(kvh·tmax + pos)·G + g]`.
        let scales_k4 = |k: &mut Kb| {
            k.i4_scales_shared(ksh, kshp, skg, skgp, hd / I4_GROUP, lane);
            k.wg_barrier();
        };
        let pack_k4 = |k: &mut Kb| {
            let chd8 = k.cu(hd / 8);
            k.loop_step(lane, chd8, cwg, |k, w| {
                let c8 = k.cu(8);
                let l8 = k.imul(w, c8);
                let word = k.pack_int4_shared(ksh, kshp, l8, skg, skgp);
                k.shared_store_u(kqs, kqsp, w, word);
                k.iff(designated, |mut k| {
                    let wrow0 = k.imul(kvh, chd8);
                    let wrow = k.iadd(wrow0, w);
                    let w1 = k.imul(wrow, ct);
                    let kidx = k.iadd(w1, pos);
                    k.store_u(kcq, kidx, word);
                    k
                });
            });
        };
        let store_sk4 = |k: &mut Kb| {
            let cg = k.cu(hd / I4_GROUP);
            let isg = k.ult(lane, cg);
            let st = k.e(OP_LOGICAL_AND, k.bool_t, &[designated, isg]);
            k.iff(st, |mut k| {
                let scg = k.shared_load(skg, skgp, lane);
                let skrow = k.imul(kvh, ct);
                let skpos = k.iadd(skrow, pos);
                let skidx = k.imul(skpos, cg);
                let sidx = k.iadd(skidx, lane);
                k.store_f(sk, sidx, scg);
                k
            });
        };
        let rope = |k: &mut Kb, src: u32, srcp: u32, dst: u32, dstp: u32| {
            rope_shared(
                k,
                src,
                srcp,
                dst,
                dstp,
                hd,
                rope_dims,
                d2,
                two_over_hd,
                pos,
                lane,
                WG,
            );
        };
        let sq = if v2 {
            // one load phase, one rope phase and one max exchange serve q and the covering K:
            // three barriers where the sequential prologue paid eleven-plus-two absmax trees.
            k.loop_step(lane, chd, cwg, |k, d| {
                let iq = k.iadd(bq, d);
                let v = fold_bias_reg(k, qkvp, qkvb, iq, qkvm, segs);
                k.shared_store(qun, qunp, d, v);
                k.iff(covering, |mut k| {
                    let ik = k.iadd(kbase, d);
                    let kv = fold_bias_reg(&mut k, qkvp, qkvb, ik, qkvm, segs);
                    k.shared_store(kun, kunp, d, kv);
                    fold_v(&mut k, d);
                    k
                });
            });
            k.wg_barrier();
            rope(&mut k, qun, qunp, qsh, qshp);
            k.iff(covering, |mut k| {
                rope(&mut k, kun, kunp, ksh, kshp);
                k
            });
            k.wg_barrier();
            let lq = absmax_local_shared(&mut k, qsh, qshp, hd, WG, lane);
            let sq = if k4 {
                // int4 K: no row absmax — the group scales come from the roped K itself
                let mx = wg_fmax_sg(&mut k, &[(lq, sgr, sgrp)], lane, WG);
                let sq = k.fmul(mx[0], inv127);
                k.loop_step(lane, chd4, cwg, |k, w| {
                    let c4 = k.cu(4);
                    let l4 = k.imul(w, c4);
                    let word = pack_int8_shared(k, qsh, qshp, l4, sq);
                    k.shared_store_u(qq, qqp, w, word);
                });
                k.iff(covering, |mut k| {
                    scales_k4(&mut k);
                    store_sk4(&mut k);
                    pack_k4(&mut k);
                    k
                });
                k.wg_barrier();
                k.iff(covering, |mut k| {
                    let fsum_pos = k.dp4a_score_i4_shared(qq, qqp, kqs, kqsp, hd / 8, skg, skgp);
                    let csc = k.cf(scale);
                    let t0 = k.fmul(csc, sq);
                    let scpv = k.fmul(t0, fsum_pos);
                    k.store_var(scposv, scpv);
                    k
                });
                sq
            } else {
                let lkv = k.fvar_f();
                let tiny = k.cf(1.0e-12);
                k.store_var(lkv, tiny);
                k.iff(covering, |mut k| {
                    let l = absmax_local_shared(&mut k, ksh, kshp, hd, WG, lane);
                    k.store_var(lkv, l);
                    k
                });
                let lk = k.load_var_f(lkv);
                let mx = wg_fmax_sg(&mut k, &[(lq, sgr, sgrp), (lk, sgk, sgkp)], lane, WG);
                let sq = k.fmul(mx[0], inv127);
                let skpos = k.fmul(mx[1], inv127);
                k.loop_step(lane, chd4, cwg, |k, w| {
                    let c4 = k.cu(4);
                    let l4 = k.imul(w, c4);
                    let word = pack_int8_shared(k, qsh, qshp, l4, sq);
                    k.shared_store_u(qq, qqp, w, word);
                });
                k.iff(covering, |mut k| {
                    if nb > 1 {
                        k_block_scales_shared(&mut k, ksh, kshp, red, redp, nb, lane);
                        k.wg_barrier();
                    }
                    store_sk(&mut k, skpos);
                    pack_k(&mut k, skpos);
                    k
                });
                k.wg_barrier();
                k.iff(covering, |mut k| {
                    if nb == 1 {
                        let cz = k.cu(0);
                        let wbn = k.cu(wblk);
                        let fsum_pos = dp4a_score_shared(&mut k, qq, qqp, kqs, kqsp, cz, wbn);
                        let csc = k.cf(scale);
                        let t0 = k.fmul(csc, sq);
                        let t1 = k.fmul(t0, skpos);
                        let scpv = k.fmul(t1, fsum_pos);
                        k.store_var(scposv, scpv);
                    } else {
                        let accp = k.fvar_f();
                        let zp = k.cf(0.0);
                        k.store_var(accp, zp);
                        for b in 0..nb {
                            let w0b = k.cu(b * wblk);
                            let wbn = k.cu(wblk);
                            let part = dp4a_score_shared(&mut k, qq, qqp, kqs, kqsp, w0b, wbn);
                            let cb2 = k.cu(b);
                            let scb = k.shared_load(red, redp, cb2);
                            let t1 = k.fmul(sq, scb);
                            let term = k.fmul(t1, part);
                            let a0 = k.load_var_f(accp);
                            let a1 = k.fadd(a0, term);
                            k.store_var(accp, a1);
                        }
                        let cscp = k.cf(scale);
                        let rawp = k.load_var_f(accp);
                        let scpv = k.fmul(cscp, rawp);
                        k.store_var(scposv, scpv);
                    }
                    k
                });
                sq
            };
            sq
        } else {
            // the sequential prologue: q, then (covering) K, V, K absmax, pack.
            k.loop_step(lane, chd, cwg, |k, d| {
                let iq = k.iadd(bq, d);
                let v = fold_bias_reg(k, qkvp, qkvb, iq, qkvm, segs);
                k.shared_store(qun, qunp, d, v);
            });
            k.wg_barrier();
            rope(&mut k, qun, qunp, qsh, qshp);
            k.wg_barrier();
            absmax_reduce_shared(&mut k, qsh, qshp, red, redp, hd, WG, lane);
            let qamax = k.shared_load(red, redp, c0);
            let sq = k.fmul(qamax, inv127);
            k.loop_step(lane, chd4, cwg, |k, w| {
                let c4 = k.cu(4);
                let l4 = k.imul(w, c4);
                let word = pack_int8_shared(k, qsh, qshp, l4, sq);
                k.shared_store_u(qq, qqp, w, word);
            });
            k.wg_barrier();
            k.iff(covering, |mut k| {
                k.loop_step(lane, chd, cwg, |k, d| {
                    let iq = k.iadd(kbase, d);
                    let v = fold_bias_reg(k, qkvp, qkvb, iq, qkvm, segs);
                    k.shared_store(qun, qunp, d, v);
                });
                k.wg_barrier();
                rope(&mut k, qun, qunp, ksh, kshp);
                k.wg_barrier();
                k.loop_step(lane, chd, cwg, fold_v);
                k.wg_barrier();
                let skpos = if k4 {
                    scales_k4(&mut k);
                    0
                } else if nb == 1 {
                    absmax_reduce_shared(&mut k, ksh, kshp, red, redp, hd, WG, lane);
                    let skamax = k.shared_load(red, redp, c0);
                    k.fmul(skamax, inv127)
                } else {
                    k_block_scales_shared(&mut k, ksh, kshp, red, redp, nb, lane);
                    k.wg_barrier();
                    k.cf(0.0)
                };
                if k4 {
                    store_sk4(&mut k);
                    pack_k4(&mut k);
                } else {
                    store_sk(&mut k, skpos);
                    pack_k(&mut k, skpos);
                }
                k.wg_barrier();
                if k4 {
                    let fsum_pos = k.dp4a_score_i4_shared(qq, qqp, kqs, kqsp, hd / 8, skg, skgp);
                    let csc = k.cf(scale);
                    let t0 = k.fmul(csc, sq);
                    let scpv = k.fmul(t0, fsum_pos);
                    k.store_var(scposv, scpv);
                } else if nb == 1 {
                    let cz = k.cu(0);
                    let wbn = k.cu(wblk);
                    let fsum_pos = dp4a_score_shared(&mut k, qq, qqp, kqs, kqsp, cz, wbn);
                    let csc = k.cf(scale);
                    let t0 = k.fmul(csc, sq);
                    let t1 = k.fmul(t0, skpos);
                    let scpv = k.fmul(t1, fsum_pos);
                    k.store_var(scposv, scpv);
                } else {
                    let accp = k.fvar_f();
                    let zp = k.cf(0.0);
                    k.store_var(accp, zp);
                    for b in 0..nb {
                        let w0b = k.cu(b * wblk);
                        let wbn = k.cu(wblk);
                        let part = dp4a_score_shared(&mut k, qq, qqp, kqs, kqsp, w0b, wbn);
                        let cb2 = k.cu(b);
                        let scb = k.shared_load(red, redp, cb2);
                        let t1 = k.fmul(sq, scb);
                        let term = k.fmul(t1, part);
                        let a0 = k.load_var_f(accp);
                        let a1 = k.fadd(a0, term);
                        k.store_var(accp, a1);
                    }
                    let cscp = k.cf(scale);
                    let rawp = k.load_var_f(accp);
                    let scpv = k.fmul(cscp, rawp);
                    k.store_var(scposv, scpv);
                }
                k
            });
            sq
        };
        // ── the fold (passes 1–3), reading the cache for earlier keys and shared for `pos` ────
        let haswork = k.ult(v0, len);
        let mt = k.e(OP_UGE, k.bool_t, &[v0, len]);
        k.iff(mt, |mut k| {
            k.loop_step(lane, chd, cwg, |k, i| {
                let ob = k.imul(hs, chd);
                let oidx = k.iadd(ob, i);
                let z = k.cf(0.0);
                k.store_f(po, oidx, z);
            });
            let is0e = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
            k.iff(is0e, |mut k| {
                let ng = k.cf(-1.0e30);
                let z = k.cf(0.0);
                k.store_f(pm, hs, ng);
                k.store_f(pl, hs, z);
                k
            });
            k
        });
        k.iff(haswork, |mut k| {
            let scpos = k.load_var_f(scposv);
            let dummy = k.umod(len, ct);
            let v0l = k.iadd(v0, lane);
            // pass 1: score → psh[v−v0], local max. At `pos` the score is the in-shared one; the
            // global dp4a/sk reads for that lane are redirected to `dummy` (never written this
            // dispatch) so they cannot race the designated store, and the result is discarded.
            let lmax = k.fvar_f();
            let neg = k.cf(-1.0e30);
            k.store_var(lmax, neg);
            k.loop_step(v0l, v1, cwg, |k, v| {
                let soff = k.e(OP_ISUB, k.uint, &[v, v0]);
                let is_pos = k.e(OP_IEQ, k.bool_t, &[v, pos]);
                let s_addr = k.e(OP_SELECT, k.uint, &[is_pos, dummy, v]);
                let sc0 = if k4 {
                    let skidx = k.iadd(vbase0, s_addr);
                    let cg = k.cu(hd / I4_GROUP);
                    let sbase = k.imul(skidx, cg);
                    let fsum =
                        k.dp4a_score_i4(kcq, qq, qqp, kbase_w, s_addr, ct, hd / 8, sk, sbase);
                    let csc = k.cf(scale);
                    let t0 = k.fmul(csc, sq);
                    k.fmul(t0, fsum)
                } else {
                    let acc = k.fvar_f();
                    let zf = k.cf(0.0);
                    k.store_var(acc, zf);
                    for b in 0..nb {
                        let w0b = k.cu(b * wblk);
                        let wbn = k.cu(wblk);
                        let part = k.dp4a_score(kcq, qq, qqp, kbase_w, s_addr, ct, w0b, wbn);
                        let cb = k.cu(b);
                        let bct = k.imul(cb, ct);
                        let skt = k.iadd(skbase, bct);
                        let skidx = k.iadd(skt, s_addr);
                        let skv = k.load_f(sk, skidx);
                        let t1 = k.fmul(sq, skv);
                        let term = k.fmul(t1, part);
                        let a0 = k.load_var_f(acc);
                        let a1 = k.fadd(a0, term);
                        k.store_var(acc, a1);
                    }
                    let csc = k.cf(scale);
                    let raw = k.load_var_f(acc);
                    k.fmul(csc, raw)
                };
                let sc = k.e(OP_SELECT, k.float, &[is_pos, scpos, sc0]);
                k.shared_store(psh, pshp, soff, sc);
                let m0 = k.load_var_f(lmax);
                let m1 = k.ext2(GLSL_FMAX, m0, sc);
                k.store_var(lmax, m1);
            });
            let lm = k.load_var_f(lmax);
            let m = if v2 {
                wg_fmax_sg(&mut k, &[(lm, sgr, sgrp)], lane, WG)[0]
            } else {
                k.shared_store(red, redp, lane, lm);
                k.wg_barrier();
                k.tree_reduce(red, redp, WG, lane, true);
                k.shared_load(red, redp, c0)
            };
            // pass 2: exp(score − m) into psh, local sum (v8 = false ⇒ the unscaled exp).
            let lsum = k.fvar_f();
            let z2 = k.cf(0.0);
            k.store_var(lsum, z2);
            k.loop_step(v0l, v1, cwg, |k, v| {
                let soff = k.e(OP_ISUB, k.uint, &[v, v0]);
                let sv = k.shared_load(psh, pshp, soff);
                let dd = k.fsub(sv, m);
                let e = k.ext1(GLSL_EXP, dd);
                k.shared_store(psh, pshp, soff, e);
                let s0v = k.load_var_f(lsum);
                let s1v = k.fadd(s0v, e);
                k.store_var(lsum, s1v);
            });
            let ls = k.load_var_f(lsum);
            k.shared_store(red, redp, lane, ls);
            k.wg_barrier();
            k.tree_reduce(red, redp, WG, lane, false);
            let d = k.shared_load(red, redp, c0);
            // pass 3: o_i = Σ_s psh·V[s,i]; the `pos` key's V is the in-shared f16-rounded value.
            // `v2`: the keys walk in chunks of `unroll`; a chunk issues its `unroll` V loads before
            // its first accumulate, so one chunk pays one L2 round trip where the serial walk paid
            // one per key (DEC_PROF=7: 0.144 µs per key per WG). The remainder (< `unroll` keys)
            // issues its loads clamped to `v0` together, each accumulate under a WG-uniform branch.
            // Every accumulate is one explicit `fma(p, v, acc)` in ascending key order, which is
            // the contraction the driver applies to the serial `acc + p·v`: the partial is
            // bit-identical (SEQHASH 9092dbbaff119a2e at unroll 1, 4, 8).
            // Time O(vlen) fma and loads per lane, O(⌈vlen/unroll⌉ + unroll) dependent round trips.
            let unroll = if v2 { flash_unroll() } else { 1 };
            let fma_acc = v2;
            k.loop_step(lane, chd, cwg, |k, i| {
                let acc = k.fvar_f();
                let z = k.cf(0.0);
                k.store_var(acc, z);
                // the full chunks [v0, vf) unrolled, then the remainder [vf, v1) as one batch.
                if unroll > 1 {
                    let vshv = k.shared_load(vsh, vshp, i);
                    let cu = k.cu(unroll);
                    let n = k.e(OP_ISUB, k.uint, &[v1, v0]);
                    let nc = k.udiv(n, cu);
                    let nf = k.imul(nc, cu);
                    let vf = k.iadd(v0, nf);
                    k.loop_step(v0, vf, cu, |k, vb| {
                        let mut terms = Vec::with_capacity(unroll as usize);
                        for u in 0..unroll {
                            let cuu = k.cu(u);
                            let v = k.iadd(vb, cuu);
                            let soff = k.e(OP_ISUB, k.uint, &[v, v0]);
                            let p = k.shared_load(psh, pshp, soff);
                            let is_pos = k.e(OP_IEQ, k.bool_t, &[v, pos]);
                            let s_addr = k.e(OP_SELECT, k.uint, &[is_pos, dummy, v]);
                            let vi1 = k.iadd(vbase0, s_addr);
                            let vi2 = k.imul(vi1, chd);
                            let vidx = k.iadd(vi2, i);
                            let vv0 = k.load_f16(vc, vidx);
                            let vv = k.e(OP_SELECT, k.float, &[is_pos, vshv, vv0]);
                            terms.push((p, vv));
                        }
                        for (p, vv) in terms {
                            let a0 = k.load_var_f(acc);
                            let a1 = if fma_acc {
                                k.fma(p, vv, a0)
                            } else {
                                let pr = k.fmul(p, vv);
                                k.fadd(a0, pr)
                            };
                            k.store_var(acc, a1);
                        }
                    });
                    // the remainder (< unroll keys): loads clamped to `v0` and issued together, each
                    // add under a WG-uniform branch so the in-slice adds keep the serial form.
                    let mut terms = Vec::with_capacity(unroll as usize);
                    for u in 0..unroll - 1 {
                        let cuu = k.cu(u);
                        let v = k.iadd(vf, cuu);
                        let inb = k.ult(v, v1);
                        let vcl = k.e(OP_SELECT, k.uint, &[inb, v, v0]);
                        let soff = k.e(OP_ISUB, k.uint, &[vcl, v0]);
                        let p = k.shared_load(psh, pshp, soff);
                        let is_pos = k.e(OP_IEQ, k.bool_t, &[vcl, pos]);
                        let s_addr = k.e(OP_SELECT, k.uint, &[is_pos, dummy, vcl]);
                        let vi1 = k.iadd(vbase0, s_addr);
                        let vi2 = k.imul(vi1, chd);
                        let vidx = k.iadd(vi2, i);
                        let vv0 = k.load_f16(vc, vidx);
                        let vv = k.e(OP_SELECT, k.float, &[is_pos, vshv, vv0]);
                        terms.push((inb, p, vv));
                    }
                    for (inb, p, vv) in terms {
                        k.iff(inb, |mut k| {
                            let a0 = k.load_var_f(acc);
                            let a1 = if fma_acc {
                                k.fma(p, vv, a0)
                            } else {
                                let pr = k.fmul(p, vv);
                                k.fadd(a0, pr)
                            };
                            k.store_var(acc, a1);
                            k
                        });
                    }
                } else {
                    k.loop_u(v0, v1, |mut k, v| {
                        let soff = k.e(OP_ISUB, k.uint, &[v, v0]);
                        let p = k.shared_load(psh, pshp, soff);
                        let is_pos = k.e(OP_IEQ, k.bool_t, &[v, pos]);
                        let s_addr = k.e(OP_SELECT, k.uint, &[is_pos, dummy, v]);
                        let vi1 = k.iadd(vbase0, s_addr);
                        let vi2 = k.imul(vi1, chd);
                        let vidx = k.iadd(vi2, i);
                        let vv0 = k.load_f16(vc, vidx);
                        let vshv = k.shared_load(vsh, vshp, i);
                        let vv = k.e(OP_SELECT, k.float, &[is_pos, vshv, vv0]);
                        let a0 = k.load_var_f(acc);
                        let a1 = if fma_acc {
                            k.fma(p, vv, a0)
                        } else {
                            let pr = k.fmul(p, vv);
                            k.fadd(a0, pr)
                        };
                        k.store_var(acc, a1);
                        k
                    });
                }
                let af = k.load_var_f(acc);
                let ob = k.imul(hs, chd);
                let oidx = k.iadd(ob, i);
                k.store_f(po, oidx, af);
            });
            let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
            k.iff(is0, |mut k| {
                k.store_f(pm, hs, m);
                k.store_f(pl, hs, d);
                k
            });
            k
        });
        k
    });
    k.finish(WG)
}

/// **Flash-attention split-K — COMBINE the per-slice partials.** One WG per head merges the
/// `nsplit` partials in the log-sum-exp chart (`osFuse_is_add`): `gm = max_split m`, then
/// `out_i = Σ_split e^{m_split−gm}·o_i^{split} / Σ_split e^{m_split−gm}·l_split`. Bindings:
/// 0=partial_o 1=partial_m 2=partial_l 3=out. Dispatch `(nh, 1, 1)` at LocalSize `hd`.
pub fn flash_combine_module(nh: u32, hd: u32, nsplit: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let po = k.ssbo_f(0);
    let pm = k.ssbo_f(1);
    let pl = k.ssbo_f(2);
    let out = k.ssbo_f(3);
    let chd = k.cu(hd);
    let gid = k.gid_comp(0);
    let h = k.udiv(gid, chd);
    let i = k.umod(gid, chd);
    let cnh = k.cu(nh);
    let guard = k.ult(h, cnh);
    k.iff(guard, |mut k| {
        let cns = k.cu(nsplit);
        let hbase = k.imul(h, cns); // h·nsplit
                                    // global max over splits
        let gm = k.fvar_f();
        let neg = k.cf(-1.0e30);
        k.store_var(gm, neg);
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        k.loop_u(c0, cns, |mut k, sp| {
            let hs = k.iadd(hbase, sp);
            let mv = k.load_f(pm, hs);
            let g0 = k.load_var_f(gm);
            let g1 = k.ext2(GLSL_FMAX, g0, mv);
            k.store_var(gm, g1);
            k
        });
        let g = k.load_var_f(gm);
        // O = Σ w·o_i ; L = Σ w·l ; w = exp(m_split − gm)
        let onum = k.fvar_f();
        let lden = k.fvar_f();
        let z = k.cf(0.0);
        k.store_var(onum, z);
        k.store_var(lden, z);
        k.loop_u(c0, cns, |mut k, sp| {
            let hs = k.iadd(hbase, sp);
            let mv = k.load_f(pm, hs);
            let dd = k.fsub(mv, g);
            let w = k.ext1(GLSL_EXP, dd);
            let lv = k.load_f(pl, hs);
            let wl = k.fmul(w, lv);
            let ld0 = k.load_var_f(lden);
            let ld1 = k.fadd(ld0, wl);
            k.store_var(lden, ld1);
            let ob = k.imul(hs, chd);
            let oi = k.iadd(ob, i);
            let ov = k.load_f(po, oi);
            let wo = k.fmul(w, ov);
            let on0 = k.load_var_f(onum);
            let on1 = k.fadd(on0, wo);
            k.store_var(onum, on1);
            k
        });
        let on = k.load_var_f(onum);
        let ld = k.load_var_f(lden);
        let res = k.fdiv(on, ld);
        let ob = k.imul(h, chd);
        let oidx = k.iadd(ob, i);
        k.store_f(out, oidx, res);
        let _ = c1;
        k
    });
    k.finish(hd)
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// THE QSA INDEXER's KERNEL BUILDERS — ported from the serving crate's vendored copy of this module
// (Orca item 578: the qwen4exp device chain consumes the basis only). Additive: nothing above
// changes. The emitter style is this module's (`FnOnce(Kb) -> Kb` closures; `loop_step` keeps its
// `&mut Kb` form); the emitted words are byte-identical to the vendored builders' for the same
// arguments — the serving crate's `basis_identity` gate measures that, and `tests/gpu_qsa_idx.rs`
// pins the kernels against CPU references here.
// ═══════════════════════════════════════════════════════════════════════════════════════════════
// ── THE QSA INDEXER (qwen4exp) ─────────────────────────────────────────────────────────────────
//
// The sparse indexer of the Qwen4 `qwen4exp` stacks: one raw `index_k_proj` key per cached
// position, pooled in cache order into pools of `kpool` positions, scored per token against this
// token's `index_q_proj` queries, and the top `indexer_top_k / kpool` pools (plus the incomplete
// tail, always) are the positions the layer attends. The reference is bedrock
// `serve::model::qsa_select` / `qsa_pooled_key`, itself transcribed from llama.cpp qwen4exp.cpp's
// `build_qsa_sel`. These four kernels are the device form of that selection: append the raw key,
// build each pool's pooled key once at completion, prepare the queries, score every complete
// pool into a scratch row, and cut the kept pools the flash pair folds — at `blk = kpool`, the
// kept entry a POOL id acting as a block id.
//
// The split is not taste, it is the real file's shape: the 35B indexes at kpool 4 with top_k
// 2048, so a 49k context holds 12 288 pools and the per-token score list is 48 KiB — a shared
// memory tenant the selection workgroup cannot afford, and does not need: the scores live in a
// per-layer scratch row, the queries prepare once into their own tiny buffer, and the cut is a
// split two-stage argmax over the scratch: a 64-lane per-lane scan into pairs, then a one-lane
// fold across the dispatch barrier (`idx_pair_scan_module` / `idx_pair_fold_module` — the
// reads all L2-resident).

fn idx_words_to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// **The indexer raw key's append** — one token's `index_k_proj` row into the layer's plane, at
/// the row this step's position owns. The reference writes the ubatch's keys into the indexer
/// cache BEFORE pooling (llama-memory-hybrid-idx.cpp step 1-3), and the pool completing on this
/// token must include it — `qsa_select`'s caller extends `idx_k` before selecting for the same
/// reason. The gemv cannot write at an offset, so a copy stage moves `idx_dim` f32s.
///
/// Bindings: 0 = `plane` (f32, `tmax·idx_dim`, read-write), 1 = `row` (f32, `idx_dim`), 2 =
/// `params` (u32, `[0]` = pos). Dispatch ≥ `idx_dim` lanes.
pub fn idx_key_append_module(d: u32) -> Vec<u32> {
    const LOCAL: u32 = 64;
    let mut k = Kb::new();
    let plane = k.ssbo_f(0);
    let row = k.ssbo_f(1);
    let params = k.ssbo_u(2);
    let i = k.gid_comp(0);
    let cd = k.cu(d);
    let guard = k.ult(i, cd);
    k.iff(guard, |mut k| {
        let c0 = k.cu(0);
        let pos = k.load_u(params, c0);
        let rowbase = k.imul(pos, cd);
        let base = k.iadd(rowbase, i);
        let v = k.load_f(row, i);
        k.store_f(plane, base, v);
        k
    });
    k.finish(LOCAL)
}

/// [`idx_key_append_module`] as bytes.
pub fn idx_key_append_bytes(d: u32) -> Vec<u8> {
    idx_words_to_bytes(&idx_key_append_module(d))
}

/// **One pool's pooled key, built the token its pool completes.** Pool `p` builds ONLY ON THE
/// TOKEN IT COMPLETES (`(p+1)·kpool == pos+1`); its members never change after that, so the row
/// is written ONCE and re-read by every later step's scorer — the mean (the per-token
/// `n·idx_dim` walk) runs once per pool, not once per token. (Until the basis port the guard
/// read `≤`: every COMPLETE pool was re-built every token — at 49k positions 12288 workgroups of
/// idempotent rewrite per token, the `box-gpu-profile` receipt's score class. The build is
/// forward-only exact: the hc chain's state machine cannot rewind, so a completed pool's row is
/// never re-derived.) The pooled key is the mean of the RAW indexer keys over the pool's
/// members, RMS with `index_k_norm`, then rope AT THE POOL'S FIRST MEMBER POSITION
/// (`qsa_pooled_key` verbatim; "pooling precedes norm and rotation, so the raw key gets
/// neither"). The rope is the attention's own walk — NeoX pairs over the first `rope_dims`, with
/// the range-reduced trig the fused KV append carries (GPU sin/cos lose all range past ~2¹² rad;
/// the highest-frequency dim's angle IS the position).
///
/// Bindings: 0 = `plane` (f32, `tmax·idx_dim`), 1 = `k_norm` (f32, `idx_dim`), 2 = `pooled` (f32,
/// `nb·idx_dim`, `nb = ceil(tmax/kpool)`, row stride `idx_dim`), 3 = `params` (u32, `[0]` = pos).
/// Dispatch ≥ `nb` workgroups (each guards itself), 64 lanes.
pub fn idx_pool_build_module(d: u32, kpool: u32, eps: f32, rope_dims: u32, theta: f32) -> Vec<u32> {
    const LOCAL: u32 = 64;
    // the rope pairs are walked by lane: half a workgroup per pair, so a head wider than
    // `2·LOCAL` would silently leave its outer pairs unrotated (the chain's heads are 128)
    assert!(
        rope_dims <= 2 * LOCAL,
        "idx_pool_build_module: rope_dims {rope_dims} exceeds the 2·{LOCAL} lanes that rotate it"
    );
    let mut k = Kb::new();
    let plane = k.ssbo_f(0);
    let kn = k.ssbo_f(1);
    let pooled = k.ssbo_f(2);
    let params = k.ssbo_u(3);
    // the POOL is the workgroup (the vendored form read `GlobalInvocationId.x`, which in a
    // 64-lane workgroup is `64·wg + lane`: its guard admitted one thread per dispatch and the
    // pooled row was one lane's stride — `tests/gpu_qsa_idx.rs` pins the whole row)
    let p = k.wg_index();
    let lane = k.local_index();
    let cl = k.cu(LOCAL);
    let cd = k.cu(d);
    let ckp = k.cu(kpool);
    let (red, redp) = k.shared_f32(LOCAL);
    let one = k.cu(1);
    let c0 = k.cu(0);
    let z = k.cf(0.0);
    let pos = k.load_u(params, c0);
    let n = k.iadd(pos, one);
    // this pool builds ONLY on the token it completes: (p+1)·kpool == pos+1 exactly (the
    // already-complete pools keep the row their completing token wrote)
    let pend = k.iadd(p, one);
    let end = k.imul(pend, ckp);
    let guard = k.e(OP_IEQ, k.bool_t, &[end, n]);
    k.iff(guard, |mut k| {
        let pbase = k.imul(p, ckp); // the pool's FIRST member's position (the plane and rope base)
        let rowbase = k.imul(pbase, cd); // ... in the PLANE (one row per position)
                                         // THE POOLED ROW is pool `p`'s own (`nb·idx_dim` rows, stride `idx_dim`): the row the
                                         // scorer reads and the vendored buffer layout sizes. The vendored form addressed it by
                                         // the pool's first-member POSITION (`pbase·idx_dim` = `p·kpool` rows down): every pool
                                         // past the first landed in another pool's row, and past `nb/kpool` pools PAST the
                                         // buffer's end — an out-of-bounds storage write on every attention layer at long
                                         // contexts. The plane reads keep the position base; only the pooled row moves.
        let prow = k.imul(p, cd);
        // pass A: per owned element, sum the pool's members and store the MEAN as a temp; the
        // row's Σx² accumulates per lane for the RMS
        let sumsq = k.fvar_f();
        k.store_var(sumsq, z);
        let kpoolf = k.cf(kpool as f32);
        k.loop_step(lane, cd, cl, |k, i| {
            let acc = k.fvar_f();
            k.store_var(acc, z);
            k.loop_u(c0, ckp, |mut k, m| {
                let mbase = k.imul(m, cd);
                let mi = k.iadd(mbase, i);
                let idx = k.iadd(rowbase, mi);
                let v = k.load_f(plane, idx);
                let a0 = k.load_var_f(acc);
                let a1 = k.fadd(a0, v);
                k.store_var(acc, a1);
                k
            });
            let s = k.load_var_f(acc);
            let mean = k.fdiv(s, kpoolf);
            let dst = k.iadd(prow, i);
            k.store_f(pooled, dst, mean);
            let q0 = k.load_var_f(sumsq);
            let msq = k.fmul(mean, mean);
            let q1 = k.fadd(q0, msq);
            k.store_var(sumsq, q1);
        });
        // Σx² across the lanes, then the inv every lane reads back
        let invd = k.cf(1.0 / d as f32);
        let ce = k.cf(eps);
        let ss = k.load_var_f(sumsq);
        k.shared_store(red, redp, lane, ss);
        k.wg_barrier();
        let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
        k.iff(is0, |mut k| {
            let tot = k.fvar_f();
            k.store_var(tot, z);
            k.loop_u(c0, cl, |mut k, l| {
                let v = k.shared_load(red, redp, l);
                let t0 = k.load_var_f(tot);
                let t1 = k.fadd(t0, v);
                k.store_var(tot, t1);
                k
            });
            let t = k.load_var_f(tot);
            let tm = k.fmul(t, invd);
            let me = k.fadd(tm, ce);
            let inv = k.ext1(GLSL_INVERSE_SQRT, me);
            k.shared_store(red, redp, c0, inv);
            k
        });
        k.wg_barrier();
        let inv = k.shared_load(red, redp, c0);
        // pass B: RMS with the gain — the row is now the POOLED KEY pre-rope
        k.loop_step(lane, cd, cl, |k, i| {
            let dst = k.iadd(prow, i);
            let v = k.load_f(pooled, dst);
            let g = k.load_f(kn, i);
            let vi = k.fmul(v, inv);
            let out = k.fmul(vi, g);
            k.store_f(pooled, dst, out);
        });
        // the rope, pair-leader lanes over the first rope_dims, AT THE POOL'S FIRST position
        if rope_dims > 0 {
            k.wg_barrier();
            let chalf = k.cu(rope_dims / 2);
            let is_leader = k.ult(lane, chalf);
            let pbasef = k.utof(pbase);
            k.iff(is_leader, |mut k| {
                let jf = k.utof(lane);
                let two_over = k.cf(-2.0 / rope_dims as f32 * theta.ln());
                let expo = k.fmul(jf, two_over);
                let invf = k.ext1(GLSL_EXP, expo);
                let ang0 = k.fmul(pbasef, invf);
                // the range-reduced trig of `fused_rope_kv` — GPU sin/cos collapse past ~2¹² rad
                let inv2pi = k.cf(1.0 / (2.0 * std::f32::consts::PI));
                let nr0 = k.fmul(ang0, inv2pi);
                let nr = k.ext1(GLSL_ROUND, nr0);
                let c1 = k.cf(6.283203125_f32);
                let c2 = k.cf(2.0 * std::f32::consts::PI - 6.283203125_f32);
                let nc1 = k.fmul(nr, c1);
                let a1 = k.fsub(ang0, nc1);
                let nc2 = k.fmul(nr, c2);
                let ang = k.fsub(a1, nc2);
                let co = k.ext1(GLSL_COS, ang);
                let sn = k.ext1(GLSL_SIN, ang);
                let i0 = k.iadd(prow, lane);
                let i1 = k.iadd(i0, chalf);
                let x0 = k.load_f(pooled, i0);
                let x1 = k.load_f(pooled, i1);
                let b0 = k.fmul(x0, co);
                let b1 = k.fmul(x1, sn);
                let r0 = k.fsub(b0, b1);
                let cc = k.fmul(x1, co);
                let dd = k.fmul(x0, sn);
                let r1 = k.fadd(cc, dd);
                k.store_f(pooled, i0, r0);
                k.store_f(pooled, i1, r1);
                k
            });
        }
        k
    });
    k.finish(LOCAL)
}

/// [`idx_pool_build_module`] as bytes.
pub fn idx_pool_build_bytes(d: u32, kpool: u32, eps: f32, rope_dims: u32, theta: f32) -> Vec<u8> {
    idx_words_to_bytes(&idx_pool_build_module(d, kpool, eps, rope_dims, theta))
}

/// **The indexer queries' prepare** — `index_q_proj`'s raw rows, RMS with `index_q_norm` per
/// head, then rope at the CURRENT token's position, in place (`qsa_select`'s query walk; the
/// rope is the layer's ordinary partial width, NOT a special indexer rope). One workgroup, 64
/// lanes, per-head reduce in shared — `nqh·idx_dim` numbers, a few hundred at the real file.
///
/// Bindings: 0 = `iq` (f32, `nqh·idx_dim`, read-write: raw in, normed+roped out), 1 = `q_norm`
/// (f32, `idx_dim`), 2 = `params` (u32, `[0]` = pos). Dispatch (1, 1, 1).
pub fn idx_q_prepare_module(nqh: u32, d: u32, eps: f32, rope_dims: u32, theta: f32) -> Vec<u32> {
    const LOCAL: u32 = 64;
    // the rope pairs are walked by lane: half a workgroup per pair, so a head wider than
    // `2·LOCAL` would silently leave its outer pairs unrotated (the chain's heads are 128)
    assert!(
        rope_dims <= 2 * LOCAL,
        "idx_q_prepare_module: rope_dims {rope_dims} exceeds the 2·{LOCAL} lanes that rotate it"
    );
    let mut k = Kb::new();
    let iq = k.ssbo_f(0);
    let qn = k.ssbo_f(1);
    let params = k.ssbo_u(2);
    let (red, redp) = k.shared_f32(LOCAL);
    let lane = k.local_index();
    let cl = k.cu(LOCAL);
    let cd = k.cu(d);
    let cnqh = k.cu(nqh);
    let c0 = k.cu(0);
    let z = k.cf(0.0);
    // THE WORKGROUP, not the global id: this kernel is ONE 64-lane workgroup, and the extra
    // workgroups a caller may dispatch must no-op as a whole. The vendored form read
    // `GlobalInvocationId.x` here, which inside a 64-lane workgroup is `64·wg + lane` — so
    // `gid.x < 1` admitted ONE lane (lane 0) of the one workgroup and the other 63 never ran
    // (the query rows stayed raw on 62 of every 64 lanes; `tests/gpu_qsa_idx.rs` measures the
    // prepared row against its reference and is what caught it).
    let wg = k.wg_index();
    let c1g = k.cu(1);
    let guard = k.ult(wg, c1g);
    k.iff(guard, |mut k| {
        let invd = k.cf(1.0 / d as f32);
        let ce = k.cf(eps);
        k.loop_u(c0, cnqh, |mut k, h| {
            let hbase = k.imul(h, cd);
            // Σx² across the lanes for this head
            let ssq = k.fvar_f();
            k.store_var(ssq, z);
            k.loop_step(lane, cd, cl, |k, i| {
                let idx = k.iadd(hbase, i);
                let v = k.load_f(iq, idx);
                let sq = k.fmul(v, v);
                let a0 = k.load_var_f(ssq);
                let a1 = k.fadd(a0, sq);
                k.store_var(ssq, a1);
            });
            let s = k.load_var_f(ssq);
            k.shared_store(red, redp, lane, s);
            k.wg_barrier();
            let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
            k.iff(is0, |mut k| {
                let tot = k.fvar_f();
                k.store_var(tot, z);
                k.loop_u(c0, cl, |mut k, l| {
                    let v = k.shared_load(red, redp, l);
                    let t0 = k.load_var_f(tot);
                    let t1 = k.fadd(t0, v);
                    k.store_var(tot, t1);
                    k
                });
                let t = k.load_var_f(tot);
                let tm = k.fmul(t, invd);
                let me = k.fadd(tm, ce);
                let inv = k.ext1(GLSL_INVERSE_SQRT, me);
                k.shared_store(red, redp, c0, inv);
                k
            });
            k.wg_barrier();
            let inv = k.shared_load(red, redp, c0);
            // RMS with the gain, in place
            k.loop_step(lane, cd, cl, |k, i| {
                let idx = k.iadd(hbase, i);
                let v = k.load_f(iq, idx);
                let g = k.load_f(qn, i);
                let vi = k.fmul(v, inv);
                let out = k.fmul(vi, g);
                k.store_f(iq, idx, out);
            });
            // the rope at pos, pair-leader lanes
            if rope_dims > 0 {
                k.wg_barrier();
                let chalf = k.cu(rope_dims / 2);
                let is_leader = k.ult(lane, chalf);
                let pos = k.load_u(params, c0);
                let posf = k.utof(pos);
                k.iff(is_leader, |mut k| {
                    let jf = k.utof(lane);
                    let two_over = k.cf(-2.0 / rope_dims as f32 * theta.ln());
                    let expo = k.fmul(jf, two_over);
                    let invf = k.ext1(GLSL_EXP, expo);
                    let ang0 = k.fmul(posf, invf);
                    // range-reduced trig, `fused_rope_kv`'s walk
                    let inv2pi = k.cf(1.0 / (2.0 * std::f32::consts::PI));
                    let nr0 = k.fmul(ang0, inv2pi);
                    let nr = k.ext1(GLSL_ROUND, nr0);
                    let c1 = k.cf(6.283203125_f32);
                    let c2 = k.cf(2.0 * std::f32::consts::PI - 6.283203125_f32);
                    let nc1 = k.fmul(nr, c1);
                    let a1 = k.fsub(ang0, nc1);
                    let nc2 = k.fmul(nr, c2);
                    let ang = k.fsub(a1, nc2);
                    let co = k.ext1(GLSL_COS, ang);
                    let sn = k.ext1(GLSL_SIN, ang);
                    let i0 = k.iadd(hbase, lane);
                    let i1 = k.iadd(i0, chalf);
                    let x0 = k.load_f(iq, i0);
                    let x1 = k.load_f(iq, i1);
                    let b0 = k.fmul(x0, co);
                    let b1 = k.fmul(x1, sn);
                    let r0 = k.fsub(b0, b1);
                    let cc = k.fmul(x1, co);
                    let dd = k.fmul(x0, sn);
                    let r1 = k.fadd(cc, dd);
                    k.store_f(iq, i0, r0);
                    k.store_f(iq, i1, r1);
                    k
                });
                k.wg_barrier();
            }
            k
        });
        k
    });
    k.finish(LOCAL)
}

/// [`idx_q_prepare_module`] as bytes.
pub fn idx_q_prepare_bytes(nqh: u32, d: u32, eps: f32, rope_dims: u32, theta: f32) -> Vec<u8> {
    idx_words_to_bytes(&idx_q_prepare_module(nqh, d, eps, rope_dims, theta))
}

/// **One score per COMPLETE pool** — `Σ_h relu(q_h · k_pool) / √idx_dim`, one POOL per workgroup.
/// The old form ran one lane per pool — `nqh·idx_dim` serial MACs on one accumulator chain (the
/// real file: 4·128 = 512; measured 208 µs isolated against 21 µs of pooled bytes on the box's
/// 3060 — the same latency-serial disease as the delta rule's dot). Now the workgroup's 64 lanes
/// split each pool's MACs: `64/nqh` lanes per score head, lane `l` of head `h` owning the
/// contiguous slice of `q_h · k_pool` (`idx_dim/(64/nqh)` elements when that divides — the real
/// file: 16 lanes × 8 = 128 — else ceil, with per-element guards on the overhang); each head's
/// dot is its lanes' partials combined by a stride-halving tree over the shared array (fixed by
/// lane id — no atomics on floats, no scheduling-dependent order, so a run reproduces bit for
/// bit on the same card), and lane 0 relus each head's dot and sums them in head order `0..nqh`
/// — the OLD order for everything above one head's dot; only the grouping INSIDE each head's dot
/// changed, the last-bit change the serving chain's device tests bound (5 % of the row scale)
/// and its profiler measures. Incomplete pools never SCORE: the guard reads
/// `n_pool = (pos+1)/kpool` out of `params`, the same count the CPU's `n / kpool` walk scores,
/// and everything the pool's lanes compute otherwise lands in shared slots only the guarded
/// store writes out. Scores land in the layer's scratch row, NOT shared — at kpool 4 and tmax
/// 49 152 the list is 12 288 f32 = 48 KiB, and the cut below walks it in L2.
///
/// **Why four pools per workgroup, with the query STAGED:** the query is the expensive operand
/// per workgroup — one pool per 64-lane workgroup read the whole 2 KB `iq` row set per pool
/// (12 289 × 2 KB = 25 MB through L2, four times the pooled stream), and the earlier cut that
/// amortised the query by putting four pools on a 64-lane workgroup WITHOUT staging measured
/// SLOWER (145-157 µs against 132 µs): it bought the traffic saving with a 4× longer per-lane
/// chain (8 → 32 serial MACs). The staged form takes both: `LOCAL=256` lanes, FOUR pools, the
/// query copied into SHARED memory once per workgroup (512 f32 = 2 KB, ≤ 2 guarded passes),
/// and each pool's 64 lanes — `64/nqh` per score head, back at the 8-element slice — walk
/// pooled rows against the shared copy. Query traffic drops to 3 073 × 2 KB = 6.3 MB, at the
/// pooled stream's own size; the per-lane chain is unchanged at 8 serial MACs; the reduction
/// tree per head (below) is the old one unchanged, run by all four pools' lane groups in
/// lockstep (one staging barrier + the tree's stride barriers per workgroup, 1.25 per pool
/// instead of 5). Everything above one head's dot keeps the OLD order; only what the previous
/// cuts already changed stays changed, and the arithmetic is bit-identical to the 64-lane
/// form (same loads, same grouping — the query now reads through an exact f32 copy).
/// **No OpSelect and no UMin in this module**: the first parallel cut clamped overhanging
/// element indices and masked their products (OpSelect + GLSL UMin); this driver refused that
/// module outright (vkCreateComputePipelines, VkResult -13 VK_ERROR_INVALID_SHADER), while the
/// same module with guarded loads instead of clamp+mask validates and runs — so the overhang
/// (idx_dim narrower than its lane group: the pool's tiny fixture scores idx_dim 8 with 64
/// lanes per pool) is guarded per-element loads, and the exact-slice shape — every shape where
/// `idx_dim % (64/nqh) == 0`, including the real file and the profile run — has no guard at
/// all: straight-line loads.
///
/// Bindings: 0 = `iq` (f32, `nqh·idx_dim`, PREPARED), 1 = `pooled` (f32, `nb·idx_dim`), 2 =
/// `params` (u32), 3 = `scores` (f32, `nb`, write). Dispatch ≥ `ceil(nb/4)` workgroups of 256
/// lanes ([`idx_score_groups`]; four pools per workgroup; guards against the live `n_pool`).
///
/// **MEASURED, and the honest stop:** the staged form does NOT move the segment. On the box's
/// 3060 (isolation bench, min of 3×30 round-means, ~48 µs submit round trip in every number):
/// the 64-lane one-pool form 137.8-140.3 µs, this staged form 140.6 µs, a 512-lane 8-pool
/// variant 161.7 µs (occupancy: a 512-lane block drops resident workgroups per SM). The
/// "query re-read is 25 MB" premise of the bytes rule does not survive: 12 289 workgroups
/// re-reading the same 2 KB hit the same L2 lines, so the re-read was never DRAM traffic —
/// which is also why the earlier no-staging 4-pool cut was flat. The scorer is bound by its
/// per-lane chain and barrier structure, not by bytes moved; going further is a DIFFERENT
/// algorithm or layout (warp-per-pool with shuffle reduction, fusing the score into
/// `idx_pool_build`, a pooled-count two-level scheme), which is beyond this profile's stop
/// rule. The staged form ships anyway: scores are BIT-IDENTICAL (the bench's first-scores
/// print equals the 64-lane form's, and the query read is an exact f32 copy), kernel-side it
/// is marginally ahead, and it cuts the query's L2 traffic 25 MB → 6.3 MB a token.
pub fn idx_score_module(nqh: u32, d: u32, kpool: u32) -> Vec<u32> {
    const LOCAL: u32 = 256;
    // `lph = LOCAL / nqh` lanes per head: in a release build an `nqh` above LOCAL makes it 0
    // and the shader divides by zero — refused here, where the caller reads it
    assert!(
        nqh <= LOCAL,
        "idx_score_module: nqh {nqh} exceeds the {LOCAL} lanes per workgroup"
    );
    const POOLS: u32 = 4;
    debug_assert!(
        nqh >= 1 && (LOCAL / POOLS) % nqh == 0,
        "nqh {nqh} must divide the scorer's {} lanes per pool (a power of two does)",
        LOCAL / POOLS
    );
    assert!(
        nqh * d <= 4096,
        "the staged query needs {} f32 of shared memory — the walk cap is 4096 (16 KiB)",
        nqh * d
    );
    let lpp: u32 = LOCAL / POOLS; // lanes per pool — the old LOCAL
    let lph: u32 = lpp / nqh; // lanes per score head — unchanged from the 64-lane form
    let exact = d % lph == 0;
    let slice = (if exact { d / lph } else { d.div_ceil(lph) }) as usize;
    let qe = (nqh * d) as usize; // the staged query's length in f32
    let mut k = Kb::new();
    let iq = k.ssbo_f(0);
    let pooled = k.ssbo_f(1);
    let params = k.ssbo_u(2);
    let scores = k.ssbo_f(3);
    let (red, redp) = k.shared_f32(LOCAL);
    let (sq, sqp) = k.shared_f32(qe as u32); // the staged query — one copy per workgroup
    let gx = k.gid_comp(0);
    let lane = k.local_index();
    let clpp = k.cu(lpp);
    let clph = k.cu(lph);
    let c0 = k.cu(0);
    let z = k.cf(0.0);
    let pos = k.load_u(params, c0);
    let cone = k.cu(1);
    let n = k.iadd(pos, cone);
    let ckp = k.cu(kpool);
    let n_pool = k.udiv(n, ckp);
    // stage the query: sq[i] = iq[i] for i < nqh·d — LOCAL elements per pass, guarded on the
    // overhang (iq is never written by this kernel, so the copies cannot alias anything)
    let passes = qe.div_ceil(LOCAL as usize);
    let cqe = k.cu(qe as u32);
    for i in 0..passes {
        let off = k.cu((i * LOCAL as usize) as u32);
        let si = k.iadd(lane, off);
        if qe % LOCAL as usize == 0 {
            let qv = k.load_f(iq, si);
            k.shared_store(sq, sqp, si, qv);
        } else {
            let inb = k.ult(si, cqe);
            k.iff(inb, |mut k| {
                let qv = k.load_f(iq, si);
                k.shared_store(sq, sqp, si, qv);
                k
            });
        }
    }
    k.wg_barrier();
    // THE WORKGROUP, not the global invocation id: `gx` is `workgroup·LOCAL + lane`, so the
    // pool base divides OUT the local size — the previous cut took `gx` itself and every pool
    // then scored by ONE lane's partial (the bench's first-scores print caught it: s[1..3]
    // landed 0 against the fill's ground truth, the same disease the 64-lane cut documented)
    let clocal = k.cu(LOCAL);
    let wg = k.udiv(gx, clocal);
    let cpools = k.cu(POOLS);
    let p0 = k.imul(wg, cpools);
    let slot = k.udiv(lane, clpp); // this lane's pool within the workgroup (0..POOLS)
    let lp = k.umod(lane, clpp); // this lane's position within its pool — the old `lane`
    let h = k.udiv(lp, clph); // this lane's score head (< nqh: lp < lpp = nqh·lph)
    let l = k.umod(lp, clph); // this lane's position within the head's group
    let p = k.iadd(p0, slot); // the pool this lane scores
    let cd = k.cu(d);
    let cslice = k.cu(slice as u32);
    let guard = k.ult(p, n_pool);
    // this lane's slice of q_h · k_pool off the SHARED query and the global pooled row. An
    // inactive pool's lanes (p ≥ n_pool) read nothing here and their products never leave
    // shared (the store below is inside this guard).
    k.iff(guard, |mut k| {
        let pbase = k.imul(p, cd);
        let qbase = k.imul(h, cd);
        let lslice = k.imul(l, cslice);
        let acc = k.fvar_f();
        k.store_var(acc, z);
        if exact {
            for i in 0..slice {
                let si = k.cu(i as u32);
                let so = k.iadd(lslice, si);
                let qi = k.iadd(qbase, so);
                let qv = k.shared_load(sq, sqp, qi);
                let ki = k.iadd(pbase, so);
                let kv = k.load_f(pooled, ki);
                let prod = k.fmul(qv, kv);
                let a0 = k.load_var_f(acc);
                let a1 = k.fadd(a0, prod);
                k.store_var(acc, a1);
            }
        } else {
            // overhang rows (idx_dim narrower than its lane group): per-element guards, the
            // accumulator VARIABLE carrying across them legally (it is a load/store variable,
            // not an SSA id)
            for i in 0..slice {
                let si = k.cu(i as u32);
                let eidx = k.iadd(lslice, si);
                let inb = k.ult(eidx, cd);
                k.iff(inb, |mut k| {
                    let qi = k.iadd(qbase, eidx);
                    let qv = k.shared_load(sq, sqp, qi);
                    let ki = k.iadd(pbase, eidx);
                    let kv = k.load_f(pooled, ki);
                    let prod = k.fmul(qv, kv);
                    let a0 = k.load_var_f(acc);
                    let a1 = k.fadd(a0, prod);
                    k.store_var(acc, a1);
                    k
                });
            }
        }
        let av = k.load_var_f(acc);
        k.shared_store(red, redp, lane, av);
        k
    });
    k.wg_barrier();
    // per-head tree over the lph lane partials: stride lph/2 down to 1, lane l adds slot
    // l+stride iff l < stride, one barrier per stride — the pairing is fixed by the lane id.
    // All four pools' lane groups run this in lockstep: `l` is the lane's offset within its
    // head group in every pool, and lane+stride stays inside the same pool's 64-lane block.
    let mut st = lph / 2;
    while st >= 1 {
        let cs = k.cu(st);
        let act = k.ult(l, cs);
        k.iff(act, |mut k| {
            let a = k.shared_load(red, redp, lane);
            let bidx = k.iadd(lane, cs);
            let b = k.shared_load(red, redp, bidx);
            let r = k.fadd(a, b);
            k.shared_store(red, redp, lane, r);
            k
        });
        k.wg_barrier();
        st /= 2;
    }
    // each pool's lane 0: relu each head's dot (a negative q·k contributes nothing — the
    // lightning indexer's max(qk, 0)), sum them in head order 0..nqh, scale, store — guarded
    // by the live pool count, so an inactive pool's workgroup stores nothing.
    k.iff(guard, |mut k| {
        let lead = k.e(OP_IEQ, k.bool_t, &[lp, c0]);
        k.iff(lead, |mut k| {
            let lbase = k.imul(slot, clpp);
            let tot = k.fvar_f();
            k.store_var(tot, z);
            for hh in 0..nqh {
                let hhoff = k.cu(hh * lph);
                let slot_h = k.iadd(lbase, hhoff);
                let dv = k.shared_load(red, redp, slot_h);
                let rel = k.ext2(GLSL_FMAX, dv, z);
                let t0 = k.load_var_f(tot);
                let t1 = k.fadd(t0, rel);
                k.store_var(tot, t1);
            }
            let s = k.load_var_f(tot);
            let inv_scale = k.cf(1.0 / (d as f32).sqrt());
            let sc = k.fmul(s, inv_scale);
            k.store_f(scores, p, sc);
            k
        });
        k
    });
    k.finish(LOCAL)
}

/// The scorer's workgroup count for a scores row of `nb` pools — FOUR pools per workgroup of
/// 256 lanes ([`idx_score_module`]). The dispatch and the module must agree on this or the
/// tail pools never score, so the count comes from HERE, not from the caller's arithmetic.
pub fn idx_score_groups(nb: u32) -> u32 {
    nb.div_ceil(4)
}

/// [`idx_score_module`] as bytes.
pub fn idx_score_bytes(nqh: u32, d: u32, kpool: u32) -> Vec<u8> {
    idx_words_to_bytes(&idx_score_module(nqh, d, kpool))
}

/// **The cut** — the top `top_pools` pools by score, ties to the LOWER pool index
/// (`qsa_select`'s stable descending sort), then the tail: positions past the last complete
/// pool are never pooled and are ALWAYS kept, so with a non-empty tail the kept list gains the
/// pool id `n_pool` (whose block is partial and masked by `s < len` inside the flash fold), and
/// with NO complete pool the tail IS the whole prefix (pool 0). `nkept[h]` is the list length.
/// The kept entry is a POOL id acting as a block id at `blk = kpool`, written for EVERY head —
/// the selection is head-shared. `nb` is the kept list's row stride: `ceil(tmax/kpool)`, the
/// SAME count `flash_partial` derives from `(tmax, blk)`, so its addressing holds.
///
/// ONE-LANE form, kept ONLY for the serving chain's timing comparison against the split cut
/// (the chain's cut-timing and fold-sentinel tests build it from here) — the chain never
/// dispatches it on the serving path. `ntop · n_pool` serial reads: the shape the split cut must
/// beat.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn idx_topk_serial_bytes(nh: u32, nb: u32, top_pools: u32, kpool: u32) -> Vec<u8> {
    let mut k = Kb::new();
    let scores = k.ssbo_f(0);
    let params = k.ssbo_u(1);
    let kept = k.ssbo_u(2);
    let nkept = k.ssbo_u(3);
    let cnb = k.cu(nb);
    let cnh = k.cu(nh);
    let ckp = k.cu(kpool);
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let neg = k.cf(-1.0e30);
    let pos = k.load_u(params, c0);
    let n = k.iadd(pos, c1);
    let n_pool = k.udiv(n, ckp);
    let ctp = k.cu(top_pools);
    let is_small = k.ult(n_pool, ctp);
    let ntop = k.e(OP_SELECT, k.uint, &[is_small, n_pool, ctp]);
    k.loop_u(c0, ntop, |mut k, j| {
        let wbest = k.fvar_f();
        let widx = k.fvar_u();
        k.store_var(wbest, neg);
        k.store_var(widx, c0);
        k.loop_u(c0, n_pool, |mut k, p| {
            let v = k.load_f(scores, p);
            let wb = k.load_var_f(wbest);
            let gt = k.e(OP_FORD_GREATER_THAN, k.bool_t, &[v, wb]);
            k.iff(gt, |mut k| {
                k.store_var(wbest, v);
                k.store_var(widx, p);
                k
            });
            k
        });
        let win = k.load_var_u(widx);
        k.loop_u(c0, cnh, |mut k, h| {
            let hbase = k.imul(h, cnb);
            let slot = k.iadd(hbase, j);
            k.store_u(kept, slot, win);
            k
        });
        k.store_f(scores, win, neg);
        k
    });
    let npk = k.imul(n_pool, ckp);
    let has_tail = k.ult(npk, n);
    k.loop_u(c0, cnh, |mut k, h| {
        let extra = k.e(OP_SELECT, k.uint, &[has_tail, c1, c0]);
        let nk = k.iadd(ntop, extra);
        k.store_u(nkept, h, nk);
        let hbase = k.imul(h, cnb);
        let slot = k.iadd(hbase, ntop);
        k.iff(has_tail, |mut k| {
            k.store_u(kept, slot, n_pool);
            k
        });
        k
    });
    idx_words_to_bytes(&k.finish(1))
}

/// **The cut, SCAN stage** — 64 lanes in ONE workgroup, each argmaxing its strided share of
/// `scores` (strict `>`, so a lane's first maximum — the lowest pool id — wins its internal
/// tie) and storing its `(best, index)` pair into the global scratch; lane 0 sets
/// `pairu[64] = 0`. THE DISPATCHED FORM AT EVERY POOL COUNT.
///
/// MEASURED on the build box's RTX 3060 (the fold-sentinel test + a buffer probe, 5 of 5
/// runs): an in-kernel ONE-LANE branch — the one-lane walk below `IDX_SPLIT_MIN_POOLS` — is
/// NOT dispatchable on this driver. With the walk's
/// stores coming from one lane of the workgroup, the FOLD dispatch's loads raced past BOTH
/// recorded pipeline barriers and read PRE-SENTINEL memory: kept came back 0xFFFFFFFF from
/// the poison pairs, and a buffer probe showed the scan's own stores correct on the host
/// while the fold computed over the buffers' pre-sentinel content. Two in-kernel repairs —
/// a workgroup barrier plus a full-workgroup re-store of lane 0's results, then an
/// all-lanes relay-exclusion walk — failed identically, while the pairs branch's
/// full-workgroup handoff has never raced (it is the shape the two-dispatch cut was proven
/// with). The pairs form is EXACT at every pool count (the chain's cut-timing test:
/// kept/nkept/strikes equal to the one-lane form at 128-1024 pools), so the dispatched
/// scan is the pairs form everywhere and the crossover stays where it is measured — in the
/// printed table. The one-lane form lives on as `idx_topk_serial_bytes` (LocalSize 1,
/// whose cross-dispatch stores have always been visible) and remains the timing table's
/// serial arm.
///
/// No barrier, no fold here: the handoff to the fold stage rides the recorded pipeline
/// barrier between the two dispatches — the same mechanism every other kernel handoff in
/// this file uses. A ONE-KERNEL fold (over a shared array AND over global scratch) was
/// built and measured, and is WRONG on this driver: its early fold loads race
/// the scan's stores past the workgroup barrier (the chain's probe dump: the pos-7 fold
/// picked pool 1 over pool 0 while the final scratch held pool 0's pair all along — the
/// loads read pre-store values; the slot-rotated and UniformMemory-barrier variants failed
/// identically). The fold reads the flag and returns immediately when the serial path
/// already wrote kept/nkept — with the pairs-only scan the flag is always 0 and the fold
/// always combines (and always strikes the winners itself).
///
/// Bindings (the FOLD'S OWN LAYOUT — one 6-handle list serves both dispatches): 0 =
/// `scores` (f32, `nb`, read-write: struck by the fold), 1 = `params` (u32), 2 = `kept`
/// (u32, `nh·nb`, write), 3 = `nkept` (u32, `nh`, write), 4 = `pairf` (f32, 64, write),
/// 5 = `pairu` (u32, 65, write: 64 pairs + the flag word). Dispatch (1, 1, 1).
pub fn idx_pair_scan_module(_nh: u32, _nb: u32, _top_pools: u32, kpool: u32) -> Vec<u32> {
    const LOCAL: u32 = 64;
    let mut k = Kb::new();
    let scores = k.ssbo_f(0);
    let params = k.ssbo_u(1);
    let _kept = k.ssbo_u(2);
    let _nkept = k.ssbo_u(3);
    let pairf = k.ssbo_f(4);
    let pairu = k.ssbo_u(5);
    let lane = k.gid_comp(0);
    let cl = k.cu(LOCAL);
    let cflag = k.cu(64);
    let ckp = k.cu(kpool);
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let neg = k.cf(-1.0e30);
    let pos = k.load_u(params, c0);
    let n = k.iadd(pos, c1);
    let n_pool = k.udiv(n, ckp);
    let is0 = k.ult(lane, c1);
    let best = k.fvar_f();
    let bidx = k.fvar_u();
    k.store_var(best, neg);
    k.store_var(bidx, c0);
    k.loop_step(lane, n_pool, cl, |k, p| {
        let v = k.load_f(scores, p);
        let b0 = k.load_var_f(best);
        let gt = k.e(OP_FORD_GREATER_THAN, k.bool_t, &[v, b0]);
        k.iff(gt, |mut k| {
            k.store_var(best, v);
            k.store_var(bidx, p);
            k
        });
    });
    let bv = k.load_var_f(best);
    let bi = k.load_var_u(bidx);
    k.store_f(pairf, lane, bv);
    k.store_u(pairu, lane, bi);
    k.iff(is0, |mut k| {
        k.store_u(pairu, cflag, c0);
        k
    });
    k.finish(LOCAL)
}

/// [`idx_pair_scan_module`] as bytes.
#[allow(clippy::too_many_arguments)]
pub fn idx_pair_scan_bytes(nh: u32, nb: u32, top_pools: u32, kpool: u32) -> Vec<u8> {
    idx_words_to_bytes(&idx_pair_scan_module(nh, nb, top_pools, kpool))
}

/// The MEASURED crossover between the one-lane serial cut and the 64-lane pair split — the
/// pool count above which the split form wins on the build box's RTX 3060 (read off the
/// chain's cut-timing table with the owner's 25% margin toward the serial
/// side: the forms tie at ~384 pools, 384 × 0.75 = 288). MEASURED to also be
/// the pool count BELOW which the dispatched scan must NOT take the one-lane form: with
/// the walk's stores coming from one lane of the workgroup, the fold dispatch's loads
/// raced past both recorded pipeline barriers and read pre-sentinel memory (the
/// fold-sentinel test, 5/5 runs — see `idx_pair_scan_module`'s doc), so the dispatched
/// scan is the pairs form at every pool count and this constant stands as the crossover
/// record the timing table checks against.
pub const IDX_SPLIT_MIN_POOLS: u32 = 288;

/// **The cut, FOLD stage** — ONE lane, `n_top` passes, three phases each (every op here is
/// battle-tested on this driver: OpFOrdGreaterThan, OpULessThan, OpSelect, plain loads and
/// stores — the shared-array and global-scratch one-kernel folds died on the tie ops and the
/// post-barrier load ordering; see idx_pair_scan_module's doc):
///
/// * **Phase A** — the max score `M` over the 64 pairs (strict `>`, order-free: only the
///   value survives).
/// * **Phase B** — the winning pool: the LOWEST pool id whose pair score equals `M`, via
///   nested selections (`M > v` skips; else `pi < best` takes). `v > M` cannot happen (M is
///   the max), so "not `M > v`" is exactly equality for these finite scores — no OpFOrdEqual,
///   no logical ops, and the tie goes to the lower pool: `qsa_select`'s stable descending
///   order.
/// * kept writes for EVERY head, then the strike `scores[win] = −inf`.
/// * **Phase C** — refresh the winning LANE: re-scan its own stride of `scores` (strict `>`,
///   ascending, so its internal ties keep the lower pool) — the strike already removed the
///   winner, so the lane's pair becomes its next best, and the next pass is exact without
///   re-scanning the other 63 lanes.
///
/// Single-lane by construction — every load and store is program-ordered per invocation,
/// the one-lane shape's safety at `n_top · (128 + n_pool/64)` reads instead of its
/// `n_top · n_pool`. LocalSize 1, dispatch (1, 1, 1), a SECOND dispatch after the scan's.
///
/// Bindings: 0 = `scores` (f32, `nb`, read-write: scratched), 1 = `params` (u32), 2 = `kept`
/// (u32, `nh·nb`, write), 3 = `nkept` (u32, `nh`, write), 4 = `pairf` (f32, 64, read-write),
/// 5 = `pairu` (u32, 65, read-write: 64 pairs + the scan's flag word at [64]).
#[allow(clippy::too_many_arguments)]
pub fn idx_pair_fold_module(nh: u32, nb: u32, top_pools: u32, kpool: u32) -> Vec<u32> {
    const LOCAL: u32 = 64;
    let mut k = Kb::new();
    let scores = k.ssbo_f(0);
    let params = k.ssbo_u(1);
    let kept = k.ssbo_u(2);
    let nkept = k.ssbo_u(3);
    let pairf = k.ssbo_f(4);
    let pairu = k.ssbo_u(5);
    let cl = k.cu(LOCAL);
    let c64 = k.cu(LOCAL);
    let cnb = k.cu(nb);
    let cnh = k.cu(nh);
    let ckp = k.cu(kpool);
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let cdead = k.cu(0xFFFF_FFFF);
    let neg = k.cf(-1.0e30);
    let pos = k.load_u(params, c0);
    let n = k.iadd(pos, c1);
    let n_pool = k.udiv(n, ckp);
    let ctp = k.cu(top_pools);
    let is_small = k.ult(n_pool, ctp);
    let ntop = k.e(OP_SELECT, k.uint, &[is_small, n_pool, ctp]);
    // the scan stage's flag: pairu[64] = 1 means the small-pool serial path already wrote
    // kept/nkept and struck the scores — this dispatch exits without touching anything
    let cflag = k.cu(64);
    let flag = k.load_u(pairu, cflag);
    let done = k.ult(c0, flag);
    k.iff_else(
        done,
        |k| {
            // the scan's serial pass already decided the cut
            k
        },
        |mut k| {
            k.loop_u(c0, ntop, |mut k, j| {
                // Phases A+B — the max score over the pairs AND the lowest pool id at it, one walk:
                // `m > v` skips, `v > m` takes a new max, else the tie takes the lower pool id. No
                // OpFOrdEqual, no logical ops, and the tie goes to the lower pool: `qsa_select`'s
                // stable descending order.
                let m = k.fvar_f();
                let bestp = k.fvar_u();
                let lstar = k.fvar_u();
                k.store_var(m, neg);
                k.store_var(bestp, cdead);
                k.store_var(lstar, c0);
                k.loop_u(c0, cl, |mut k, l| {
                    let v = k.load_f(pairf, l);
                    let pi = k.load_u(pairu, l);
                    let m0 = k.load_var_f(m);
                    let bp = k.load_var_u(bestp);
                    let lt = k.e(OP_FORD_GREATER_THAN, k.bool_t, &[m0, v]);
                    k.iff_else(
                        lt,
                        |k| {
                            // v < m — not this pass's score
                            k
                        },
                        |mut k| {
                            let gt = k.e(OP_FORD_GREATER_THAN, k.bool_t, &[v, m0]);
                            k.iff_else(
                                gt,
                                |mut k| {
                                    // v > m — a new max
                                    k.store_var(m, v);
                                    k.store_var(bestp, pi);
                                    k.store_var(lstar, l);
                                    k
                                },
                                |mut k| {
                                    // v == m (v > m is impossible here): the tie is the LOWER pool
                                    let low = k.ult(pi, bp);
                                    k.iff(low, |mut k| {
                                        k.store_var(bestp, pi);
                                        k.store_var(lstar, l);
                                        k
                                    });
                                    k
                                },
                            );
                            k
                        },
                    );
                    k
                });
                let win = k.load_var_u(bestp);
                // the winner's list slot, for EVERY head (the selection is head-shared)...
                k.loop_u(c0, cnh, |mut k, h| {
                    let hbase = k.imul(h, cnb);
                    let slot = k.iadd(hbase, j);
                    k.store_u(kept, slot, win);
                    k
                });
                // ...and out of the running
                k.store_f(scores, win, neg);
                // Phase C — refresh the winning lane's pair from its own stride of the struck scores
                let l0 = k.load_var_u(lstar);
                let best2 = k.fvar_f();
                let bidx2 = k.fvar_u();
                k.store_var(best2, neg);
                k.store_var(bidx2, c0);
                k.loop_step(l0, n_pool, c64, |k, p| {
                    let v = k.load_f(scores, p);
                    let b0 = k.load_var_f(best2);
                    let gt = k.e(OP_FORD_GREATER_THAN, k.bool_t, &[v, b0]);
                    k.iff(gt, |mut k| {
                        k.store_var(best2, v);
                        k.store_var(bidx2, p);
                        k
                    });
                });
                let bv = k.load_var_f(best2);
                let bi = k.load_var_u(bidx2);
                k.store_f(pairf, l0, bv);
                k.store_u(pairu, l0, bi);
                k
            });
            let npk = k.imul(n_pool, ckp);
            let has_tail = k.ult(npk, n);
            k.loop_u(c0, cnh, |mut k, h| {
                let extra = k.e(OP_SELECT, k.uint, &[has_tail, c1, c0]);
                let nk = k.iadd(ntop, extra);
                k.store_u(nkept, h, nk);
                let hbase = k.imul(h, cnb);
                let slot = k.iadd(hbase, ntop);
                k.iff(has_tail, |mut k| {
                    k.store_u(kept, slot, n_pool);
                    k
                });
                k
            });
            k
        },
    );
    k.finish(1)
}

/// [`idx_pair_fold_module`] as bytes.
#[allow(clippy::too_many_arguments)]
pub fn idx_pair_fold_bytes(nh: u32, nb: u32, top_pools: u32, kpool: u32) -> Vec<u8> {
    idx_words_to_bytes(&idx_pair_fold_module(nh, nb, top_pools, kpool))
}

/// **The cut's fold-scratch SENTINEL** — test aid for
/// `idx_topk_fold_sentinel_before_dispatch`, never dispatched by the chain. One workgroup of
/// `lanes` lanes writes (f32::MAX, 0xFFFF_FFFF) into the cut's own fold-handoff scratch
/// (bindings 0/1, `lanes` f32 + `lanes` u32 — the exact buffers the cut's fold reads) and
/// stores one sentinel word through binding 2 so the descriptor is materialised; no barrier —
/// the stores are invocation-ordered. Dispatched immediately before the cut in the same
/// command buffer, it seeds the scratch with the worst possible value: any pair the cut's
/// fold reads without the cut's scan having written it holds (f32::MAX, 0xFFFF_FFFF), which
/// beats every real score and hands the fold a dead index — an undefined or stale read
/// cannot pass the test. Bindings: 0 = `pairf` (f32, `lanes`), 1 = `pairu` (u32, `lanes`),
/// 2 = a 4-byte scratch f32 buffer.
pub fn idx_pair_sentinel_bytes(lanes: u32) -> Vec<u8> {
    let mut k = Kb::new();
    let pairf = k.ssbo_f(0);
    let pairu = k.ssbo_u(1);
    let scratch = k.ssbo_f(2);
    let lane = k.gid_comp(0);
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let c64 = k.cu(64);
    let cmax = k.cf(f32::MAX);
    let cdead = k.cu(0xFFFF_FFFF);
    k.store_f(pairf, lane, cmax);
    k.store_u(pairu, lane, cdead);
    let is0 = k.ult(lane, c1);
    k.iff(is0, |mut k| {
        k.store_f(scratch, c0, cmax);
        // the scan's flag word, poisoned too: a lost store→load on it skips the whole fold,
        // which leaves the marker kept list behind and fails the test loudly
        k.store_u(pairu, c64, cdead);
        k
    });
    idx_words_to_bytes(&k.finish(lanes))
}
