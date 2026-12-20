//! **The GDN tail over a chunk's rows** (Orca item 720): the row-batched forms of the five per-token
//! kernels the Bonsai chain (item 709) dispatches once per row of a chunk — the causal conv + SiLU,
//! the two per-head L2 norms, the per-head gate scalars and the gated output norm are token-parallel
//! and become one dispatch each over the whole chunk window; the delta rule is sequential across
//! tokens and becomes ONE dispatch whose workgroup walks the chunk's rows in order, each token's
//! arithmetic the per-row kernel's.
//!
//! The oracle for every kernel here is the per-row kernel of [`super::deltanet`] run as the chain
//! runs it (one dispatch per row through the dynamic-offset entry): the batched form reproduces it
//! bit for bit per token on the real Bonsai rows (`nous/tests/gpu_gdn_tail_batch.rs`). Each kernel
//! is the per-row body with the row index added to its addresses — the arithmetic, its order and
//! its emitted operations are unchanged, so the values are the same.
//!
//! **The boundary, in dispatches.** A chunk of `C` rows costs the chain `6·C` dispatches of the
//! tail today (conv, l2q, l2k, gk, rule, gn per row); on these forms it costs `6`: five over
//! `(x, C)` grids and the rule once. The rule's sequential part is not removed — a token's state
//! depends on the previous token's — it is moved into one workgroup's loop over `C` rows with a
//! barrier a token; measured, that one dispatch costs about what the `C` per-row dispatches cost
//! (the rows of `nous/tests/gpu_gdn_tail_batch.rs`: the five token-parallel kernels gain 5–15×
//! each, the rule breaks even, and the tail as a whole halves). The PHOTON-line chunk monoid (the
//! WY form of `engine::mixer`) would make the rule token-parallel but is a different arithmetic
//! (its rank-`C` correction is not the per-token rank-1 sequence rounded as this is), so it is
//! not a batch form of the chain's kernel and is not offered here.
//!
//! **The two state buffers the conv needs.** The per-row conv reads its history from the state and
//! shifts it in place; over a chunk the history of row `t` is the chunk rows `t − taps .. t − 1`
//! (and the carried state before row 0), so the batched conv reads the chunk window itself and
//! writes its output to a second window (`y`), never in place over rows a later row still reads as
//! history; and the new state (the last `taps` inputs) is written by the last row's threads to
//! `state_out`, never over the state the early rows read. The chain alternates the two state
//! buffers between chunks (two dynamic sets per layer) or copies back; the rule needs no such
//! care — its state is touched by one workgroup per head, in token order.
//!
//! **The row count.** The kernels that need it (the conv's last row, the rule's token loop) read
//! it from one `u32` binding the caller writes per chunk; the `(x, C)` kernels take it as their
//! grid's `y` and need no word.

use super::*;

/// The per-row kernel's local size for the conv (one thread per channel).
const CONV_LOCAL: u32 = 64;

/// **The causal depthwise conv + SiLU over a chunk window's rows** — the row-batched
/// [`super::deltanet_conv_silu_module`]. Thread `(ch, t)` of the `(ceil(conv_dim / 64), rows)` grid
/// forms row `t`'s channel `ch`: the `taps = d_conv − 1` history taps oldest first — row
/// `t − taps + r` of the window, or the carried state's slot `t + r` when that row precedes the
/// chunk — then this row's pre-conv value as the last tap, SiLU, into `y[t·stride + ch]`. The
/// arithmetic and its order are the per-row kernel's.
///
/// The new state (the last `taps` inputs of the chunk, the carried state's tail when the chunk is
/// shorter than `taps`) is written by the LAST row's threads to `state_out`: the per-row kernel's
/// shift, after the last row.
///
/// Bindings: 0 = `x` (f32, the chunk window, row stride `stride`), 1 = `w` (f32,
/// `conv_dim·d_conv`), 2 = `state` (f32, `conv_dim·taps`, read), 3 = `y` (f32, the chunk window,
/// written), 4 = `state_out` (f32, `conv_dim·taps`, written), 5 = `nr` (u32, at least one word:
/// the rows present). Dispatch `(ceil(conv_dim / 64), rows_present)`.
pub fn deltanet_conv_silu_rows_module(conv_dim: u32, d_conv: u32, stride: u32) -> Vec<u32> {
    let taps = d_conv - 1;
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let ww = k.ssbo_f(1);
    let st = k.ssbo_f(2);
    let yy = k.ssbo_f(3);
    let sto = k.ssbo_f(4);
    let nr = k.ssbo_u(5);
    let ch = k.gid_comp(0);
    let t = k.gid_comp(1);
    let ccd = k.cu(conv_dim);
    let guard_ch = k.ult(ch, ccd);
    let c0 = k.cu(0);
    let n = k.load_u(nr, c0);
    let guard_t = k.ult(t, n);
    let guard = k.e(OP_LOGICAL_AND, k.bool_t, &[guard_ch, guard_t]);
    k.iff(guard, |mut k| {
        let c0 = k.cu(0);
        let cdc = k.cu(d_conv);
        let ctaps = k.cu(taps);
        let kb = k.imul(ch, cdc);
        let sb = k.imul(ch, ctaps);
        let cstride = k.cu(stride);
        let tbase = k.imul(t, cstride);

        let acc = k.fvar_f();
        let z = k.cf(0.0);
        k.store_var(acc, z);
        // the history taps, oldest first: row theta = t - taps + r of the window, or the carried
        // state's slot theta + taps when theta precedes the chunk. Both addresses are kept inside
        // their buffers whichever side of the chunk edge theta falls on (the unused load is
        // discarded by the select); an out-of-range read is not a value.
        k.loop_u(c0, ctaps, |mut k, r| {
            let tr = k.iadd(t, r);
            let before = k.ult(tr, ctaps);
            let ss = k.usel(before, tr, c0);
            let sidx = k.iadd(sb, ss);
            let xr = k.usub(tr, ctaps);
            let xs = k.usel(before, c0, xr);
            let xm = k.imul(xs, cstride);
            let xidx = k.iadd(xm, ch);
            let sv = k.load_f(st, sidx);
            let xv = k.load_f(x, xidx);
            let v = k.fsel(before, sv, xv);
            let wi = k.iadd(kb, r);
            let w = k.load_f(ww, wi);
            let p = k.fmul(w, v);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, p);
            k.store_var(acc, a1);
            k
        });
        // and this row's own value, the LAST tap
        let xi = k.iadd(tbase, ch);
        let xv = k.load_f(x, xi);
        let wl = {
            let i = k.iadd(kb, ctaps);
            k.load_f(ww, i)
        };
        let p = k.fmul(wl, xv);
        let a0 = k.load_var_f(acc);
        let a = k.fadd(a0, p);

        // SiLU: a / (1 + exp(-a))
        let f = k.float;
        let na = k.e(OP_FNEG, f, &[a]);
        let ea = k.ext1(GLSL_EXP, na);
        let one = k.cf(1.0);
        let den = k.fadd(one, ea);
        let sil = k.fdiv(a, den);
        let yi = k.iadd(tbase, ch);
        k.store_f(yy, yi, sil);

        // the new state, by the LAST row's threads: slot r holds the input at row n - taps + r
        let one = k.cu(1);
        let nm1 = k.usub(n, one);
        let last = k.e(OP_IEQ, k.bool_t, &[t, nm1]);
        k.iff(last, |mut k| {
            let c0 = k.cu(0);
            let ctaps = k.cu(taps);
            let cstride = k.cu(stride);
            let sb = k.imul(ch, ctaps);
            let n = k.load_u(nr, c0);
            k.loop_u(c0, ctaps, |mut k, r| {
                let nr_r = k.iadd(n, r);
                let before = k.ult(nr_r, ctaps);
                let ss = k.usel(before, nr_r, c0);
                let sidx = k.iadd(sb, ss);
                let xr = k.usub(nr_r, ctaps);
                let xs = k.usel(before, c0, xr);
                let xm = k.imul(xs, cstride);
                let xidx = k.iadd(xm, ch);
                let sv = k.load_f(st, sidx);
                let xv = k.load_f(x, xidx);
                let v = k.fsel(before, sv, xv);
                let oidx = k.iadd(sb, r);
                k.store_f(sto, oidx, v);
                k
            });
            k
        });
        k
    });
    k.finish(CONV_LOCAL)
}

/// [`deltanet_conv_silu_rows_module`] as bytes.
pub fn deltanet_conv_silu_rows_bytes(conv_dim: u32, d_conv: u32, stride: u32) -> Vec<u8> {
    words_to_bytes(&deltanet_conv_silu_rows_module(conv_dim, d_conv, stride))
}

/// **Per-head L2 normalise over the chunk window, in place** — the row-batched
/// [`super::deltanet_l2_heads_module`]. Thread `(h, t)` of the `(heads, rows)` grid walks head `h`
/// of row `t` (`base = t·stride + h·hd + off`) exactly as the per-row kernel walks it.
///
/// Bindings: 0 = `x` (f32, read-write). Dispatch `(heads, rows_present)`.
pub fn deltanet_l2_heads_rows_module(
    heads: u32,
    hd: u32,
    eps: f32,
    off: u32,
    stride: u32,
) -> Vec<u32> {
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let h = k.gid_comp(0);
    let t = k.gid_comp(1);
    let ch = k.cu(heads);
    let guard = k.ult(h, ch);
    k.iff(guard, |mut k| {
        let chd = k.cu(hd);
        let coff = k.cu(off);
        let base = {
            let b0 = k.imul(h, chd);
            let cs = k.cu(stride);
            let tb = k.imul(t, cs);
            let tb0 = k.iadd(tb, b0);
            k.iadd(tb0, coff)
        };
        let c0 = k.cu(0);
        let acc = k.fvar_f();
        let z = k.cf(0.0);
        k.store_var(acc, z);
        k.loop_u(c0, chd, |mut k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(x, idx);
            let sq = k.fmul(v, v);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, sq);
            k.store_var(acc, a1);
            k
        });
        let ss = k.load_var_f(acc);
        let ce = k.cf(eps);
        let se = k.fadd(ss, ce);
        let inv = k.ext1(GLSL_INVERSE_SQRT, se);
        k.loop_u(c0, chd, |mut k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(x, idx);
            let o = k.fmul(v, inv);
            k.store_f(x, idx, o);
            k
        });
        k
    });
    k.finish(1)
}

/// [`deltanet_l2_heads_rows_module`] as bytes.
pub fn deltanet_l2_heads_rows_bytes(
    heads: u32,
    hd: u32,
    eps: f32,
    off: u32,
    stride: u32,
) -> Vec<u8> {
    words_to_bytes(&deltanet_l2_heads_rows_module(heads, hd, eps, off, stride))
}

/// **The two per-head scalars over the chunk window** — the row-batched
/// [`super::deltanet_gk_module`]. Thread `(h, t)` of the `(n_v_heads, rows)` grid reads and writes
/// `h + t·stride` of `beta` and `g` exactly as the per-row kernel reads and writes `h`.
///
/// Bindings: 0 = `beta`, 1 = `g` (read-write), 2 = `dt_bias`, 3 = `a`. Dispatch
/// `(n_v_heads, rows_present)`.
pub fn deltanet_gk_rows_module(n_v_heads: u32, stride: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let bb = k.ssbo_f(0);
    let gg = k.ssbo_f(1);
    let dt = k.ssbo_f(2);
    let aa = k.ssbo_f(3);
    let h = k.gid_comp(0);
    let t = k.gid_comp(1);
    let cnv = k.cu(n_v_heads);
    let guard = k.ult(h, cnv);
    k.iff(guard, |mut k| {
        let f = k.float;
        let one = k.cf(1.0);
        let zero = k.cf(0.0);
        let cs = k.cu(stride);
        let ts = k.imul(t, cs);
        let hi = k.iadd(ts, h);

        // beta = sigmoid(beta_raw)
        let braw = k.load_f(bb, hi);
        let nb = k.e(OP_FNEG, f, &[braw]);
        let eb = k.ext1(GLSL_EXP, nb);
        let db = k.fadd(one, eb);
        let beta = k.fdiv(one, db);
        k.store_f(bb, hi, beta);

        // g = softplus(alpha + dt_bias) · a
        let al = k.load_f(gg, hi);
        let bias = k.load_f(dt, h);
        let tt = k.fadd(al, bias);
        let at = k.ext1(GLSL_FABS, tt);
        let nat = k.e(OP_FNEG, f, &[at]);
        let ent = k.ext1(GLSL_EXP, nat);
        let l1 = k.fadd(one, ent);
        let lg = k.ext1(GLSL_LOG, l1);
        let pos = k.ext2(GLSL_FMAX, tt, zero);
        let sp = k.fadd(pos, lg);
        let av = k.load_f(aa, h);
        let g = k.fmul(sp, av);
        k.store_f(gg, hi, g);
        k
    });
    k.finish(1)
}

/// [`deltanet_gk_rows_module`] as bytes.
pub fn deltanet_gk_rows_bytes(n_v_heads: u32, stride: u32) -> Vec<u8> {
    words_to_bytes(&deltanet_gk_rows_module(n_v_heads, stride))
}

/// **The gated output norm over the chunk window, in place** — the row-batched
/// [`super::deltanet_gate_norm_module`]. Thread `(h, t)` of the `(n_v_heads, rows)` grid norms
/// head `h` of row `t` of `o` (`t·o_stride + h·hd`) against the gate `z` at `t·z_stride + h·hd`.
///
/// Bindings: 0 = `o` (read-write), 1 = `z`, 2 = `norm` (f32, `hd`). Dispatch
/// `(n_v_heads, rows_present)`.
pub fn deltanet_gate_norm_rows_module(
    hd: u32,
    n_v_heads: u32,
    eps: f32,
    o_stride: u32,
    z_stride: u32,
) -> Vec<u32> {
    let mut k = Kb::new();
    let oo = k.ssbo_f(0);
    let zz = k.ssbo_f(1);
    let nn = k.ssbo_f(2);
    let h = k.gid_comp(0);
    let t = k.gid_comp(1);
    let cnv = k.cu(n_v_heads);
    let guard = k.ult(h, cnv);
    k.iff(guard, |mut k| {
        let f = k.float;
        let chd = k.cu(hd);
        let hh = k.imul(h, chd);
        let co = k.cu(o_stride);
        let to = k.imul(t, co);
        let base = k.iadd(to, hh);
        let cz = k.cu(z_stride);
        let tz = k.imul(t, cz);
        let zbase = k.iadd(tz, hh);
        let c0 = k.cu(0);
        let acc = k.fvar_f();
        let z0 = k.cf(0.0);
        k.store_var(acc, z0);
        k.loop_u(c0, chd, |mut k, j| {
            let idx = k.iadd(base, j);
            let v = k.load_f(oo, idx);
            let sq = k.fmul(v, v);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, sq);
            k.store_var(acc, a1);
            k
        });
        let ss = k.load_var_f(acc);
        let invn = k.cf(1.0 / hd as f32);
        let mean = k.fmul(ss, invn);
        let ce = k.cf(eps);
        let me = k.fadd(mean, ce);
        let inv = k.ext1(GLSL_INVERSE_SQRT, me);
        let one = k.cf(1.0);
        k.loop_u(c0, chd, |mut k, j| {
            let idx = k.iadd(base, j);
            let v = k.load_f(oo, idx);
            let gain = k.load_f(nn, j);
            let zidx = k.iadd(zbase, j);
            let zv = k.load_f(zz, zidx);
            let nz = k.e(OP_FNEG, f, &[zv]);
            let ez = k.ext1(GLSL_EXP, nz);
            let dz = k.fadd(one, ez);
            let sz = k.fdiv(zv, dz);
            let t0 = k.fmul(v, inv);
            let t1 = k.fmul(t0, gain);
            let out = k.fmul(t1, sz);
            k.store_f(oo, idx, out);
            k
        });
        k
    });
    k.finish(1)
}

/// [`deltanet_gate_norm_rows_module`] as bytes.
pub fn deltanet_gate_norm_rows_bytes(
    hd: u32,
    n_v_heads: u32,
    eps: f32,
    o_stride: u32,
    z_stride: u32,
) -> Vec<u8> {
    words_to_bytes(&deltanet_gate_norm_rows_module(
        hd, n_v_heads, eps, o_stride, z_stride,
    ))
}

/// **The delta rule over a chunk's rows in ONE dispatch** — [`super::deltanet_rule_module`] with the
/// token loop inside the workgroup. Workgroup `h` (of `(1, n_v_heads)`) walks the rows `0..nr[0]` in
/// order; token `t` reads its decay and beta at `t·s_stride + h`, its `k`, `q` and `v` at
/// `t·x_stride + off` and writes its readout at `t·o_stride + h·hd`, every operation the per-row
/// kernel's, with a workgroup barrier after each token (the per-row form's inter-dispatch barrier).
/// The state `M` is carried across the tokens as the per-row dispatches carry it.
///
/// Bindings: 0 = `M`, 1 = `k`, 2 = `q`, 3 = `v`, 4 = `g`, 5 = `beta`, 6 = `o` as the per-row
/// kernel's, each now a chunk window; 7 = `nr` (u32: the rows present). Dispatch `(1, n_v_heads)`.
/// The sequential boundary: `nr` tokens × the per-token two passes, one workgroup a head.
pub fn deltanet_rule_rows_module(
    hd: u32,
    n_v_heads: u32,
    n_k_heads: u32,
    off: (u32, u32, u32),
    x_stride: u32,
    s_stride: u32,
    o_stride: u32,
) -> Vec<u32> {
    const WG: u32 = 256;
    let mut k = Kb::new();
    let mm = k.ssbo_f(0);
    let kk = k.ssbo_f(1);
    let qq = k.ssbo_f(2);
    let vv = k.ssbo_f(3);
    let gg = k.ssbo_f(4);
    let bb = k.ssbo_f(5);
    let oo = k.ssbo_f(6);
    let nr = k.ssbo_u(7);
    let (shk, shkp) = k.shared_f32(hd);
    let (shq, shqp) = k.shared_f32(hd);

    let tid = k.gid_comp(0);
    let h = k.gid_comp(1);

    let c0 = k.cu(0);
    let chd = k.cu(hd);
    let cxs = k.cu(x_stride);
    let css = k.cu(s_stride);
    let cos = k.cu(o_stride);

    // q/k heads are fewer than v heads and the map is MODULO, not divide.
    let cnk = k.cu(n_k_heads);
    let kh = k.umod(h, cnk);
    let hbase = k.imul(kh, chd);
    let vhead = k.imul(h, chd);
    let c0o = k.cu(off.0);
    let qbase = k.iadd(hbase, c0o);
    let c1o = k.cu(off.1);
    let kbase = k.iadd(hbase, c1o);
    let c2o = k.cu(off.2);
    let vbase = k.iadd(vhead, c2o);
    // `o` is its own buffer and is NOT offset — the readout is the layer's product, not a window
    // into the fused activation.
    let obase = vhead;
    let chdhd = k.cu(hd * hd);
    let mbase = k.imul(h, chdhd);
    let n = k.load_u(nr, c0);
    // `1/sqrt(hd)` is a compile-time constant — no reason to compute it per invocation
    let scale = k.cf(1.0f32 / (hd as f32).sqrt());

    // token t, in order
    k.loop_u(c0, n, |mut k, t| {
        let c0 = k.cu(0);
        let chd = k.cu(hd);
        let cwg = k.cu(WG);
        let tx = k.imul(t, cxs);
        let ts = k.imul(t, css);
        let to = k.imul(t, cos);
        // one scalar per head: the decay is exp(g), the correction step is beta
        let ghi = k.iadd(ts, h);
        let gv = k.load_f(gg, ghi);
        let decay = k.ext1(GLSL_EXP, gv);
        let bhi = k.iadd(ts, h);
        let beta = k.load_f(bb, bhi);
        // stage this token's k and q once; every row below reads all of both
        k.loop_step(tid, chd, cwg, |k, i| {
            let kt = k.iadd(kbase, tx);
            let ki = k.iadd(kt, i);
            let kvv = k.load_f(kk, ki);
            k.shared_store(shk, shkp, i, kvv);
            let qt = k.iadd(qbase, tx);
            let qi = k.iadd(qt, i);
            let qvv = k.load_f(qq, qi);
            k.shared_store(shq, shqp, i, qvv);
        });
        k.wg_barrier();

        k.loop_step(tid, chd, cwg, |k, j| {
            let jrow = k.imul(j, chd);
            let rowbase = k.iadd(mbase, jrow);

            // pass 1: decay the row in place, and dot it with k
            let acc = k.fvar_f();
            let z = k.cf(0.0);
            k.store_var(acc, z);
            k.loop_u(c0, chd, |mut k, i| {
                let idx = k.iadd(rowbase, i);
                let m0 = k.load_f(mm, idx);
                let m1 = k.fmul(m0, decay);
                k.store_f(mm, idx, m1);
                let kv = k.shared_load(shk, shkp, i);
                let p = k.fmul(m1, kv);
                let a0 = k.load_var_f(acc);
                let a1 = k.fadd(a0, p);
                k.store_var(acc, a1);
                k
            });
            let dot_k = k.load_var_f(acc);
            let vt = k.iadd(vbase, tx);
            let vj_i = k.iadd(vt, j);
            let vj = k.load_f(vv, vj_i);
            let diff = k.fsub(vj, dot_k);
            let delta = k.fmul(diff, beta);

            // pass 2: rank-1 update, and dot the UPDATED row with q
            let acc2 = k.fvar_f();
            k.store_var(acc2, z);
            k.loop_u(c0, chd, |mut k, i| {
                let idx = k.iadd(rowbase, i);
                let m0 = k.load_f(mm, idx);
                let kv = k.shared_load(shk, shkp, i);
                let dk = k.fmul(delta, kv);
                let m1 = k.fadd(m0, dk);
                k.store_f(mm, idx, m1);
                let qv = k.shared_load(shq, shqp, i);
                let p = k.fmul(m1, qv);
                let a0 = k.load_var_f(acc2);
                let a1 = k.fadd(a0, p);
                k.store_var(acc2, a1);
                k
            });
            let dot_q = k.load_var_f(acc2);
            let ov = k.fmul(dot_q, scale);
            let ot = k.iadd(obase, to);
            let oi = k.iadd(ot, j);
            k.store_f(oo, oi, ov);
        });
        // the per-row form's inter-dispatch barrier: the next token's staging must not overwrite
        // k/q while a lane still reads them
        k.wg_barrier();
        k
    });

    k.finish(WG)
}

/// [`deltanet_rule_rows_module`] as bytes.
pub fn deltanet_rule_rows_bytes(
    hd: u32,
    n_v_heads: u32,
    n_k_heads: u32,
    off: (u32, u32, u32),
    x_stride: u32,
    s_stride: u32,
    o_stride: u32,
) -> Vec<u8> {
    words_to_bytes(&deltanet_rule_rows_module(
        hd, n_v_heads, n_k_heads, off, x_stride, s_stride, o_stride,
    ))
}

fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Kb {
    /// `a - b` on `u32` (OpISub, wrapping).
    fn usub(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_ISUB, u, &[a, b])
    }
    /// `cond ? a : b` on `u32`.
    fn usel(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_SELECT, u, &[cond, a, b])
    }
    /// `cond ? a : b` on f32.
    fn fsel(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        let f = self.float;
        self.e(OP_SELECT, f, &[cond, a, b])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every rows module's instruction stream walks (word counts self-consistent) at the Bonsai
    /// GDN shape: conv_dim 10240, d_conv 4, 16 k-heads, 48 v-heads, head_dim 128.
    #[test]
    fn rows_modules_walk() {
        let mods: Vec<(&str, Vec<u32>)> = vec![
            (
                "conv_silu_rows",
                deltanet_conv_silu_rows_module(10240, 4, 10240),
            ),
            (
                "l2_heads_rows",
                deltanet_l2_heads_rows_module(16, 128, 1e-6, 0, 10240),
            ),
            ("gk_rows", deltanet_gk_rows_module(48, 48)),
            (
                "gate_norm_rows",
                deltanet_gate_norm_rows_module(128, 48, 1e-6, 6144, 6144),
            ),
            (
                "rule_rows",
                deltanet_rule_rows_module(128, 48, 16, (0, 2048, 4096), 10240, 48, 6144),
            ),
        ];
        for (name, m) in mods {
            assert_eq!(m[0], SPV_MAGIC, "{name}");
            assert_eq!(m[1], SPV_VERSION_1_3, "{name}");
            let mut i = 5;
            while i < m.len() {
                let wc = (m[i] >> 16) as usize;
                assert!(wc >= 1, "{name}: zero word count at {i}");
                i += wc;
            }
            assert_eq!(i, m.len(), "{name}: instruction stream misaligned");
        }
    }
}
