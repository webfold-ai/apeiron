//! **The ParaTTT memory on the device** - one token of the exact recurrence in one launch.
//!
//! The memory of one head is a two-layer MLP whose fast weights are the recurrent state. Per
//! head, one token decays both fast weights, takes one gradient step on `1/2 |f_W(k) - v|^2` in
//! both layers, and reads the query from the updated weights. The CPU definition is
//! [`crate::numeric::parattt::recurrent_step`] in Q32.32; this kernel is its f32 emission on the
//! SIMT substrate, the same operation order, so the two agree up to the carrier's rounding.
//!
//! **The mapping is one workgroup per HEAD.** The hidden width `D`, the key width `K` and the
//! value width `V` are each walked by the workgroup's lanes (strided when wider than the
//! workgroup), and every vector-wide reduction (the unit-ball norms and the `h_hat.g` of the
//! readout Jacobian) is the shared-memory tree of [`Kb::tree_reduce`].
//!
//! The state is stored transposed as in the reference: `S` is `D x V` (feature x value), `M_k`
//! and `M_q` are `K x D` (key x hidden), so every read is `sum_i state[i*out + j] * x[i]`.

use super::*;

/// The workgroup width of the decode kernel: a power of two for the tree reduction.
const WG: u32 = 128;

/// `max(a, b)` on f32.
fn fmax(k: &mut Kb, a: u32, b: u32) -> u32 {
    let __t1 = k.ext2(GLSL_FMAX, a, b);
    __t1
}

/// `a > b` on f32.
fn fgt(k: &mut Kb, a: u32, b: u32) -> u32 {
    let bt = k.bool_t;
    let __t2 = k.e(OP_FORD_GREATER_THAN, bt, &[a, b]);
    __t2
}

/// A workgroup sum: `val` is the lane's partial, the result is the tree sum in `red[0]`.
fn wg_sum(k: &mut Kb, red: u32, redp: u32, tid: u32, val: u32) -> u32 {
    let __t3 = k.shared_store(red, redp, tid, val);
    let __t4 = k.wg_barrier();
    let __t5 = k.tree_reduce(red, redp, WG, tid, false);
    let __t6 = k.wg_barrier();
    let c0 = k.cu(0);
    let __t7 = k.shared_load(red, redp, c0);
    let r = __t7;
    let __t8 = k.wg_barrier();
    r
}

/// `h = silu(z)` for a shared vector of `n` entries.
fn silu_shared(k: &mut Kb, z: u32, zp: u32, h: u32, hp: u32, tid: u32, n: u32, cwg: u32) {
    let __t9 = k.cf(1.0);
    let one = __t9;
    k.loop_step(tid, n, cwg, |k, j| {
        let __t10 = k.shared_load(z, zp, j);
        let zv = __t10;
        let nz = k.e(OP_FNEG, k.float, &[zv]);
        let __t11 = k.ext1(GLSL_EXP, nz);
        let ez = __t11;
        let __t12 = k.fadd(one, ez);
        let den = __t12;
        let __t13 = k.fdiv(zv, den);
        let __t14 = k.shared_store(h, hp, j, __t13);
    });
    let __t15 = k.wg_barrier();
}

/// Project a shared vector of `n` entries onto the unit ball (`x / max(1, |x|)`), returning
/// `max(|x|, 1)`.
fn project_shared(
    k: &mut Kb,
    h: u32,
    hp: u32,
    red: u32,
    redp: u32,
    tid: u32,
    n: u32,
    cwg: u32,
) -> u32 {
    let __t16 = k.cf(1.0);
    let one = __t16;
    let __t17 = k.fvar_f();
    let acc = __t17;
    let __t18 = k.cf(0.0);
    let z = __t18;
    let __t19 = k.store_var(acc, z);
    k.loop_step(tid, n, cwg, |k, j| {
        let __t20 = k.shared_load(h, hp, j);
        let hv = __t20;
        let __t21 = k.fmul(hv, hv);
        let p = __t21;
        let __t22 = k.load_var_f(acc);
        let a0 = __t22;
        let __t23 = k.fadd(a0, p);
        let __t24 = k.store_var(acc, __t23);
    });
    let __t25 = k.load_var_f(acc);
    let ss = wg_sum(k, red, redp, tid, __t25);
    let __t26 = k.ext1(GLSL_SQRT, ss);
    let r = __t26;
    let big = fmax(k, r, one);
    let __t27 = k.fdiv(one, big);
    let inv = __t27;
    k.loop_step(tid, n, cwg, |k, j| {
        let __t28 = k.shared_load(h, hp, j);
        let hv = __t28;
        let __t29 = k.fmul(hv, inv);
        let __t30 = k.shared_store(h, hp, j, __t29);
    });
    let __t31 = k.wg_barrier();
    big
}

/// One token of the ParaTTT memory, one workgroup per head.
///
/// Bindings (all f32 unless noted):
/// 0 `S` (`H*D*V`, read-write), 1 `M_k`, 2 `M_q` (`H*K*D`, read-write),
/// 3 `W1` (`H*D*K`), 4 `b1` (`H*D`), 5 `W2` (`H*D*V`),
/// 6 `gain` (`H`), 7 `k` (`H*K`), 8 `q` (`H*K`), 9 `v` (`H*V`),
/// 10 `g` (`H`, the log decay), 11 `lr_readout` (`H`), 12 `lr_hidden` (`H`),
/// 13 `o` (`H*V`, written).
///
/// Dispatch `(1, H, 1)`.
#[allow(
    clippy::too_many_lines,
    reason = "the reference step, one section per stage"
)]
pub fn parattt_decode_module(dk: u32, d: u32, dv: u32, n_heads: u32) -> Vec<u32> {
    let _ = n_heads;
    let mut k = Kb::new();
    let __t32 = k.ssbo_f(0);
    let ss = __t32;
    let __t33 = k.ssbo_f(1);
    let mk = __t33;
    let __t34 = k.ssbo_f(2);
    let mq = __t34;
    let __t35 = k.ssbo_f(3);
    let w1 = __t35;
    let __t36 = k.ssbo_f(4);
    let b1 = __t36;
    let __t37 = k.ssbo_f(5);
    let w2 = __t37;
    let __t38 = k.ssbo_f(6);
    let gain_b = __t38;
    let __t39 = k.ssbo_f(7);
    let kb = __t39;
    let __t40 = k.ssbo_f(8);
    let qb = __t40;
    let __t41 = k.ssbo_f(9);
    let vb = __t41;
    let __t42 = k.ssbo_f(10);
    let gb = __t42;
    let __t43 = k.ssbo_f(11);
    let lrr = __t43;
    let __t44 = k.ssbo_f(12);
    let lrh = __t44;
    let __t45 = k.ssbo_f(13);
    let ob = __t45;

    let __t46 = k.shared_f32(dk);
    let (sh_k, sh_kp) = __t46;
    let __t47 = k.shared_f32(d);
    let (sh_z0k, sh_z0kp) = __t47;
    let __t48 = k.shared_f32(d);
    let (sh_z0q, sh_z0qp) = __t48;
    let __t49 = k.shared_f32(d);
    let (sh_phi0k, sh_phi0kp) = __t49;
    let __t50 = k.shared_f32(d);
    let (sh_phi0q, sh_phi0qp) = __t50;
    let __t51 = k.shared_f32(d);
    let (sh_hk, sh_hkp) = __t51;
    let __t52 = k.shared_f32(d);
    let (sh_zk, sh_zkp) = __t52;
    let __t53 = k.shared_f32(d);
    let (sh_rk, sh_rkp) = __t53;
    let __t54 = k.shared_f32(d);
    let (sh_phik, sh_phikp) = __t54;
    let __t55 = k.shared_f32(d);
    let (sh_phq, sh_phqp) = __t55;
    let __t56 = k.shared_f32(dv);
    let (sh_u, sh_up) = __t56;
    let __t57 = k.shared_f32(d);
    let (sh_e, sh_ep) = __t57;
    let __t58 = k.shared_f32(d);
    let (sh_p, sh_pp) = __t58;
    let __t59 = k.shared_f32(d);
    let (sh_rdq, sh_rdqp) = __t59;
    let __t60 = k.shared_f32(WG);
    let (sh_red, sh_redp) = __t60;

    let __t61 = k.gid_comp(0);
    let tid = __t61;
    let __t62 = k.gid_comp(1);
    let h = __t62;
    let __t63 = k.cu(WG);
    let cwg = __t63;
    let __t64 = k.cu(0);
    let c0 = __t64;
    let __t65 = k.cf(1.0);
    let one = __t65;
    let __t66 = k.cf(0.0);
    let zero = __t66;

    let __t67 = k.cu(dk);
    let cdk = __t67;
    let __t68 = k.cu(d);
    let cd = __t68;
    let __t69 = k.cu(dv);
    let cdv = __t69;
    let __t70 = k.imul(h, cd);
    let khd = __t70;
    let __t71 = k.imul(h, cdv);
    let kdv = __t71;
    let __t72 = k.imul(cdk, cd);
    let __t73 = k.imul(h, __t72);
    let mhd = __t73;
    let __t74 = k.imul(cd, cdv);
    let __t75 = k.imul(h, __t74);
    let hvd = __t75;
    let __t76 = k.imul(cd, cdk);
    let __t77 = k.imul(h, __t76);
    let w1h = __t77;
    let __t78 = k.imul(cd, cdv);
    let __t79 = k.imul(h, __t78);
    let sbase = __t79;
    let __t80 = k.load_f(gb, h);
    let gv = __t80;
    let __t81 = k.ext1(GLSL_EXP, gv);
    let decay = __t81;
    let __t82 = k.load_f(gain_b, h);
    let kappa = __t82;
    let __t83 = k.load_f(lrr, h);
    let lr_r = __t83;
    let __t84 = k.load_f(lrh, h);
    let lr_h = __t84;

    // ── stage 0: n = |k|, k_hat, the slow features of k and q, their projected silu ──
    let __t85 = k.fvar_f();
    let acc = __t85;
    let __t86 = k.store_var(acc, zero);
    k.loop_step(tid, cdk, cwg, |k, i| {
        let __t87 = k.iadd(kdv, i);
        let __t88 = k.load_f(kb, __t87);
        let x = __t88;
        let __t89 = k.fmul(x, x);
        let p = __t89;
        let __t90 = k.load_var_f(acc);
        let a0 = __t90;
        let __t91 = k.fadd(a0, p);
        let __t92 = k.store_var(acc, __t91);
    });
    let __t93 = k.load_var_f(acc);
    let n2 = wg_sum(&mut k, sh_red, sh_redp, tid, __t93);
    let __t94 = k.ext1(GLSL_SQRT, n2);
    let n = __t94;
    let __t95 = k.fdiv(one, n);
    let inv_n = __t95;
    k.loop_step(tid, cdk, cwg, |k, i| {
        let __t96 = k.iadd(kdv, i);
        let __t97 = k.load_f(kb, __t96);
        let x = __t97;
        let __t98 = k.fmul(x, inv_n);
        let __t99 = k.shared_store(sh_k, sh_kp, i, __t98);
    });
    let __t100 = k.wg_barrier();
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t101 = k.imul(j, cdk);
        let __t102 = k.iadd(w1h, __t101);
        let row = __t102;
        let __t103 = k.fvar_f();
        let ak = __t103;
        let __t104 = k.fvar_f();
        let aq = __t104;
        let __t105 = k.store_var(ak, zero);
        let __t106 = k.store_var(aq, zero);
        k.loop_u(c0, cdk, |mut k, i| {
            let __t107 = k.iadd(row, i);
            let __t108 = k.load_f(w1, __t107);
            let wv = __t108;
            let __t109 = k.iadd(kdv, i);
            let __t110 = k.load_f(kb, __t109);
            let kv = __t110;
            let __t111 = k.fmul(wv, kv);
            let p = __t111;
            let __t112 = k.load_var_f(ak);
            let a0 = __t112;
            let __t113 = k.fadd(a0, p);
            let __t114 = k.store_var(ak, __t113);
            let __t115 = k.iadd(kdv, i);
            let __t116 = k.load_f(qb, __t115);
            let qv = __t116;
            let __t117 = k.fmul(wv, qv);
            let pq = __t117;
            let __t118 = k.load_var_f(aq);
            let a1 = __t118;
            let __t119 = k.fadd(a1, pq);
            let __t120 = k.store_var(aq, __t119);
            k
        });
        let __t121 = k.iadd(khd, j);
        let __t122 = k.load_f(b1, __t121);
        let bj = __t122;
        let __t123 = k.load_var_f(ak);
        let __t124 = k.fadd(__t123, bj);
        let __t125 = k.shared_store(sh_z0k, sh_z0kp, j, __t124);
        let __t126 = k.load_var_f(aq);
        let __t127 = k.fadd(__t126, bj);
        let __t128 = k.shared_store(sh_z0q, sh_z0qp, j, __t127);
    });
    let __t129 = k.wg_barrier();
    silu_shared(&mut k, sh_z0k, sh_z0kp, sh_phi0k, sh_phi0kp, tid, cd, cwg);
    let _ = project_shared(&mut k, sh_phi0k, sh_phi0kp, sh_red, sh_redp, tid, cd, cwg);
    silu_shared(&mut k, sh_z0q, sh_z0qp, sh_phi0q, sh_phi0qp, tid, cd, cwg);
    let _ = project_shared(&mut k, sh_phi0q, sh_phi0qp, sh_red, sh_redp, tid, cd, cwg);

    // ── stage 1: decay M_k, r_k, z_k, phi_k ──
    let __t130 = k.imul(cdk, cd);
    k.loop_step(tid, __t130, cwg, |k, idx| {
        let __t131 = k.iadd(mhd, idx);
        let i = __t131;
        let __t132 = k.load_f(mk, i);
        let x = __t132;
        let __t133 = k.fmul(x, decay);
        let __t134 = k.store_f(mk, i, __t133);
    });
    let __t135 = k.wg_barrier();
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t136 = k.fvar_f();
        let a = __t136;
        let __t137 = k.store_var(a, zero);
        k.loop_u(c0, cdk, |mut k, i| {
            let __t138 = k.imul(i, cd);
            let __t139 = k.iadd(__t138, j);
            let __t140 = k.iadd(mhd, __t139);
            let __t141 = k.load_f(mk, __t140);
            let m = __t141;
            let __t142 = k.shared_load(sh_k, sh_kp, i);
            let kv = __t142;
            let __t143 = k.fmul(m, kv);
            let p = __t143;
            let __t144 = k.load_var_f(a);
            let a0 = __t144;
            let __t145 = k.fadd(a0, p);
            let __t146 = k.store_var(a, __t145);
            k
        });
        let __t147 = k.load_var_f(a);
        let rk = __t147;
        let __t148 = k.shared_store(sh_rk, sh_rkp, j, rk);
        let __t149 = k.shared_load(sh_z0k, sh_z0kp, j);
        let z0 = __t149;
        let __t150 = k.fmul(n, rk);
        let __t151 = k.fmul(kappa, __t150);
        let ns = __t151;
        let __t152 = k.fadd(z0, ns);
        let __t153 = k.shared_store(sh_zk, sh_zkp, j, __t152);
    });
    let __t154 = k.wg_barrier();
    silu_shared(&mut k, sh_zk, sh_zkp, sh_hk, sh_hkp, tid, cd, cwg);
    let hr = project_shared(&mut k, sh_hk, sh_hkp, sh_red, sh_redp, tid, cd, cwg);
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t155 = k.shared_load(sh_hk, sh_hkp, j);
        let hv = __t155;
        let __t156 = k.shared_store(sh_phik, sh_phikp, j, hv);
    });
    let __t157 = k.wg_barrier();

    // ── stage 2: decay S, the readout write u ──
    let __t158 = k.imul(cd, cdv);
    k.loop_step(tid, __t158, cwg, |k, idx| {
        let __t159 = k.iadd(sbase, idx);
        let i = __t159;
        let __t160 = k.load_f(ss, i);
        let x = __t160;
        let __t161 = k.fmul(x, decay);
        let __t162 = k.store_f(ss, i, __t161);
    });
    let __t163 = k.wg_barrier();
    k.loop_step(tid, cdv, cwg, |k, jv| {
        let __t164 = k.fvar_f();
        let rd = __t164;
        let __t165 = k.store_var(rd, zero);
        k.loop_u(c0, cd, |mut k, j| {
            let __t166 = k.imul(j, cdv);
            let __t167 = k.iadd(__t166, jv);
            let __t168 = k.iadd(sbase, __t167);
            let __t169 = k.load_f(ss, __t168);
            let sv = __t169;
            let __t170 = k.shared_load(sh_phik, sh_phikp, j);
            let ph = __t170;
            let __t171 = k.fmul(sv, ph);
            let p = __t171;
            let __t172 = k.load_var_f(rd);
            let a0 = __t172;
            let __t173 = k.fadd(a0, p);
            let __t174 = k.store_var(rd, __t173);
            k
        });
        let __t175 = k.fvar_f();
        let slow = __t175;
        let __t176 = k.store_var(slow, zero);
        k.loop_u(c0, cd, |mut k, j| {
            let __t177 = k.imul(j, cdv);
            let __t178 = k.iadd(__t177, jv);
            let __t179 = k.iadd(hvd, __t178);
            let __t180 = k.load_f(w2, __t179);
            let wv = __t180;
            let __t181 = k.shared_load(sh_phik, sh_phikp, j);
            let ph = __t181;
            let __t182 = k.shared_load(sh_phi0k, sh_phi0kp, j);
            let p0 = __t182;
            let __t183 = k.fsub(ph, p0);
            let diff = __t183;
            let __t184 = k.fmul(wv, diff);
            let p = __t184;
            let __t185 = k.load_var_f(slow);
            let a0 = __t185;
            let __t186 = k.fadd(a0, p);
            let __t187 = k.store_var(slow, __t186);
            k
        });
        let __t188 = k.iadd(kdv, jv);
        let __t189 = k.load_f(vb, __t188);
        let vv = __t189;
        let __t190 = k.load_var_f(slow);
        let __t191 = k.fsub(vv, __t190);
        let vt = __t191;
        let __t192 = k.load_var_f(rd);
        let __t193 = k.fsub(vt, __t192);
        let diff = __t193;
        let __t194 = k.fmul(lr_r, diff);
        let __t195 = k.shared_store(sh_u, sh_up, jv, __t194);
    });
    let __t196 = k.wg_barrier();

    // ── stage 3: e = -(S + W2)^T u ──
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t197 = k.fvar_f();
        let a = __t197;
        let __t198 = k.store_var(a, zero);
        k.loop_u(c0, cdv, |mut k, jv| {
            let __t199 = k.imul(j, cdv);
            let __t200 = k.iadd(__t199, jv);
            let __t201 = k.iadd(sbase, __t200);
            let __t202 = k.load_f(ss, __t201);
            let sv = __t202;
            let __t203 = k.imul(j, cdv);
            let __t204 = k.iadd(__t203, jv);
            let __t205 = k.iadd(hvd, __t204);
            let __t206 = k.load_f(w2, __t205);
            let wv = __t206;
            let __t207 = k.fadd(sv, wv);
            let sw = __t207;
            let __t208 = k.shared_load(sh_u, sh_up, jv);
            let uu = __t208;
            let __t209 = k.fmul(sw, uu);
            let p = __t209;
            let __t210 = k.load_var_f(a);
            let a0 = __t210;
            let __t211 = k.fadd(a0, p);
            let __t212 = k.store_var(a, __t211);
            k
        });
        let __t213 = k.load_var_f(a);
        let ne = k.e(OP_FNEG, k.float, &[__t213]);
        let __t214 = k.shared_store(sh_e, sh_ep, j, ne);
    });
    let __t215 = k.wg_barrier();

    // ── stage 4: the readout Jacobian, p = -lr_h * hidden_grad(e, z_k, lr_r) ──
    let __t216 = k.cf(1e-4);
    let lr_min = __t216;
    let lr_clamped = fmax(&mut k, lr_r, lr_min);
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t217 = k.shared_load(sh_e, sh_ep, j);
        let ev = __t217;
        let __t218 = k.fdiv(ev, lr_clamped);
        let __t219 = k.shared_store(sh_e, sh_ep, j, __t218);
    });
    let __t220 = k.wg_barrier();
    let __t221 = k.fvar_f();
    let hdot = __t221;
    let __t222 = k.store_var(hdot, zero);
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t223 = k.shared_load(sh_hk, sh_hkp, j);
        let hv = __t223;
        let __t224 = k.fdiv(hv, hr);
        let hhat = __t224;
        let __t225 = k.shared_load(sh_e, sh_ep, j);
        let gv = __t225;
        let __t226 = k.fmul(hhat, gv);
        let p = __t226;
        let __t227 = k.load_var_f(hdot);
        let a0 = __t227;
        let __t228 = k.fadd(a0, p);
        let __t229 = k.store_var(hdot, __t228);
    });
    let __t230 = k.load_var_f(hdot);
    let hg_sum = wg_sum(&mut k, sh_red, sh_redp, tid, __t230);
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t231 = k.shared_load(sh_zk, sh_zkp, j);
        let zv = __t231;
        let __t232 = k.shared_load(sh_hk, sh_hkp, j);
        let hv = __t232;
        let __t233 = k.fdiv(hv, hr);
        let hhat = __t233;
        let __t234 = k.shared_load(sh_e, sh_ep, j);
        let gv = __t234;
        let __t235 = k.fmul(hhat, hg_sum);
        let proj = __t235;
        let __t236 = k.fsub(gv, proj);
        let diff = __t236;
        let __t237 = k.fdiv(diff, hr);
        let gproj = __t237;
        let __t238 = k.fvar_f();
        let sel = __t238;
        let __t239 = k.store_var(sel, gv);
        let cond = fgt(k, hr, one);
        k.iff(cond, |mut k| {
            let __t240 = k.store_var(sel, gproj);
            k
        });
        let __t241 = k.load_var_f(sel);
        let s = __t241;
        // silu'(z) = s (1 + z (1 - s))
        let nz = k.e(OP_FNEG, k.float, &[zv]);
        let __t242 = k.ext1(GLSL_EXP, nz);
        let ez = __t242;
        let __t243 = k.fadd(one, ez);
        let den = __t243;
        let __t244 = k.fdiv(one, den);
        let sig = __t244;
        let __t245 = k.fsub(one, sig);
        let oms = __t245;
        let __t246 = k.fmul(zv, oms);
        let zz = __t246;
        let __t247 = k.fadd(one, zz);
        let fac = __t247;
        let __t248 = k.fmul(sig, fac);
        let ds = __t248;
        let __t249 = k.fmul(s, ds);
        let hgrad = __t249;
        let nlh = k.e(OP_FNEG, k.float, &[lr_h]);
        let __t250 = k.fmul(nlh, hgrad);
        let __t251 = k.shared_store(sh_p, sh_pp, j, __t250);
    });
    let __t252 = k.wg_barrier();

    // ── stage 5: decay M_q, the query-copy read, then both rank-1 writes ──
    let __t253 = k.imul(cdk, cd);
    k.loop_step(tid, __t253, cwg, |k, idx| {
        let __t254 = k.iadd(mhd, idx);
        let i = __t254;
        let __t255 = k.load_f(mq, i);
        let x = __t255;
        let __t256 = k.fmul(x, decay);
        let __t257 = k.store_f(mq, i, __t256);
    });
    let __t258 = k.wg_barrier();
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t259 = k.fvar_f();
        let a = __t259;
        let __t260 = k.store_var(a, zero);
        k.loop_u(c0, cdk, |mut k, i| {
            let __t261 = k.imul(i, cd);
            let __t262 = k.iadd(__t261, j);
            let __t263 = k.iadd(mhd, __t262);
            let __t264 = k.load_f(mq, __t263);
            let m = __t264;
            let __t265 = k.shared_load(sh_k, sh_kp, i);
            let kv = __t265;
            let __t266 = k.fmul(m, kv);
            let p = __t266;
            let __t267 = k.load_var_f(a);
            let a0 = __t267;
            let __t268 = k.fadd(a0, p);
            let __t269 = k.store_var(a, __t268);
            k
        });
        let __t270 = k.load_var_f(a);
        let __t271 = k.shared_store(sh_rdq, sh_rdqp, j, __t270);
    });
    let __t272 = k.wg_barrier();
    let __t273 = k.imul(cdk, cd);
    k.loop_step(tid, __t273, cwg, |k, idx| {
        let __t274 = k.udiv(idx, cd);
        let ii = __t274;
        let __t275 = k.umod(idx, cd);
        let j = __t275;
        let __t276 = k.shared_load(sh_k, sh_kp, ii);
        let kh = __t276;
        let __t277 = k.shared_load(sh_p, sh_pp, j);
        let pp = __t277;
        let __t278 = k.fmul(n, pp);
        let wk = __t278;
        let __t279 = k.iadd(mhd, idx);
        let base = __t279;
        let __t280 = k.load_f(mk, base);
        let m = __t280;
        let __t281 = k.fmul(kh, wk);
        let __t282 = k.fadd(m, __t281);
        let __t283 = k.store_f(mk, base, __t282);
        let __t284 = k.shared_load(sh_rk, sh_rkp, j);
        let rk = __t284;
        let __t285 = k.shared_load(sh_rdq, sh_rdqp, j);
        let read = __t285;
        let __t286 = k.ext2(GLSL_FMIN, lr_h, one);
        let beta = __t286;
        let __t287 = k.fsub(rk, read);
        let corr = __t287;
        let __t288 = k.fmul(beta, corr);
        let __t289 = k.fadd(wk, __t288);
        let wq = __t289;
        let __t290 = k.load_f(mq, base);
        let m2 = __t290;
        let __t291 = k.fmul(kh, wq);
        let __t292 = k.fadd(m2, __t291);
        let __t293 = k.store_f(mq, base, __t292);
    });
    let __t294 = k.wg_barrier();

    // ── stage 6: z_q, phi_q ──
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t295 = k.fvar_f();
        let a = __t295;
        let __t296 = k.store_var(a, zero);
        k.loop_u(c0, cdk, |mut k, i| {
            let __t297 = k.imul(i, cd);
            let __t298 = k.iadd(__t297, j);
            let __t299 = k.iadd(mhd, __t298);
            let __t300 = k.load_f(mq, __t299);
            let m = __t300;
            let __t301 = k.iadd(kdv, i);
            let __t302 = k.load_f(qb, __t301);
            let qv = __t302;
            let __t303 = k.fmul(m, qv);
            let p = __t303;
            let __t304 = k.load_var_f(a);
            let a0 = __t304;
            let __t305 = k.fadd(a0, p);
            let __t306 = k.store_var(a, __t305);
            k
        });
        let __t307 = k.shared_load(sh_z0q, sh_z0qp, j);
        let z0 = __t307;
        let __t308 = k.load_var_f(a);
        let __t309 = k.fmul(kappa, __t308);
        let __t310 = k.fadd(z0, __t309);
        let __t311 = k.shared_store(sh_zk, sh_zkp, j, __t310);
    });
    let __t312 = k.wg_barrier();
    silu_shared(&mut k, sh_zk, sh_zkp, sh_hk, sh_hkp, tid, cd, cwg);
    let _ = project_shared(&mut k, sh_hk, sh_hkp, sh_red, sh_redp, tid, cd, cwg);
    k.loop_step(tid, cd, cwg, |k, j| {
        let __t313 = k.shared_load(sh_hk, sh_hkp, j);
        let hv = __t313;
        let __t314 = k.shared_store(sh_phq, sh_phqp, j, hv);
    });
    let __t315 = k.wg_barrier();

    // ── stage 7: the readout write and read ──
    let __t316 = k.imul(cd, cdv);
    k.loop_step(tid, __t316, cwg, |k, idx| {
        let __t317 = k.udiv(idx, cdv);
        let j = __t317;
        let __t318 = k.umod(idx, cdv);
        let jv = __t318;
        let __t319 = k.shared_load(sh_phik, sh_phikp, j);
        let ph = __t319;
        let __t320 = k.shared_load(sh_u, sh_up, jv);
        let uu = __t320;
        let __t321 = k.iadd(sbase, idx);
        let base = __t321;
        let __t322 = k.load_f(ss, base);
        let sv = __t322;
        let __t323 = k.fmul(ph, uu);
        let __t324 = k.fadd(sv, __t323);
        let __t325 = k.store_f(ss, base, __t324);
    });
    let __t326 = k.wg_barrier();
    k.loop_step(tid, cdv, cwg, |k, jv| {
        let __t327 = k.fvar_f();
        let a = __t327;
        let __t328 = k.store_var(a, zero);
        k.loop_u(c0, cd, |mut k, j| {
            let __t329 = k.imul(j, cdv);
            let __t330 = k.iadd(__t329, jv);
            let __t331 = k.iadd(sbase, __t330);
            let __t332 = k.load_f(ss, __t331);
            let sv = __t332;
            let __t333 = k.shared_load(sh_phq, sh_phqp, j);
            let ph = __t333;
            let __t334 = k.fmul(sv, ph);
            let p = __t334;
            let __t335 = k.load_var_f(a);
            let a0 = __t335;
            let __t336 = k.fadd(a0, p);
            let __t337 = k.store_var(a, __t336);
            k
        });
        let __t338 = k.fvar_f();
        let slow = __t338;
        let __t339 = k.store_var(slow, zero);
        k.loop_u(c0, cd, |mut k, j| {
            let __t340 = k.imul(j, cdv);
            let __t341 = k.iadd(__t340, jv);
            let __t342 = k.iadd(hvd, __t341);
            let __t343 = k.load_f(w2, __t342);
            let wv = __t343;
            let __t344 = k.shared_load(sh_phq, sh_phqp, j);
            let ph = __t344;
            let __t345 = k.shared_load(sh_phi0q, sh_phi0qp, j);
            let p0 = __t345;
            let __t346 = k.fsub(ph, p0);
            let diff = __t346;
            let __t347 = k.fmul(wv, diff);
            let p = __t347;
            let __t348 = k.load_var_f(slow);
            let a0 = __t348;
            let __t349 = k.fadd(a0, p);
            let __t350 = k.store_var(slow, __t349);
            k
        });
        let __t351 = k.load_var_f(a);
        let __t352 = k.load_var_f(slow);
        let __t353 = k.fadd(__t351, __t352);
        let sum = __t353;
        let cdf = k.utof(cd);
        let __t354 = k.ext1(GLSL_INVERSE_SQRT, cdf);
        let scale = __t354;
        let __t355 = k.iadd(kdv, jv);
        let __t356 = k.fmul(sum, scale);
        let __t357 = k.store_f(ob, __t355, __t356);
    });

    let _ = (hvd, kdv);
    let __t358 = k.finish(WG);
    __t358
}

/// [`parattt_decode_module`] as bytes.
pub fn parattt_decode_bytes(dk: u32, d: u32, dv: u32, n_heads: u32) -> Vec<u8> {
    bytes(parattt_decode_module(dk, d, dv, n_heads))
}

/// Host wrapper: build and record the ParaTTT decode step. Every buffer is `f32`; the geometry is
/// the head's `(dk, d, dv)`, and the grid is `(1, n_heads, 1)`, LocalSize [`WG`].
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles; every buffer holds the words
/// its binding documents.
#[cfg(feature = "gpu")]
pub unsafe fn parattt_decode_dispatch(
    g: &crate::gpu::decode::GpuCtx,
    bufs: &[crate::gpu::vulkan::Handle],
    dk: u32,
    d: u32,
    dv: u32,
    n_heads: u32,
) -> crate::gpu::decode::Step {
    crate::gpu::decode::make_step_named(
        g,
        &parattt_decode_bytes(dk, d, dv, n_heads),
        bufs,
        1,
        n_heads,
        "parattt_decode",
    )
}
