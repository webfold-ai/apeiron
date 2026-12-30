//! simt_nn::prefill_glue — the two kernels that join the batched prefill family to the decode
//! serving buffers: the batched embed gather and the KV re-layout.
//!
//! Not ported from fold: fold's prefill hands its KV back to the host (`GpuPrefillStack::run`
//! folds the readback mirrors into `CpuState`) and seeds the decode cache from the host
//! (`GpuDecode::seed_kv`). Here both stay on the device: [`kv_seed_module`] is `seed_kv`'s body
//! (K codes packed 4/word dim-axis, scales transposed `[pos][kvh]` -> `[kvh][pos]`, V
//! `code·scale -> f16`) as one dispatch per layer.

use super::*;

/// **Batched embed gather from the chart** — [`embed_chart_module`] over a chunk of tokens.
/// Bindings: 0 = W (u32), 1 = DM (u32 f16 pairs), 2 = toks (u32, `toks[i]` = token of position
/// `i`), 3 = x out (f32, `hidden` per position). Dispatch `(ceil(hidden/local), B)`;
/// `gl_GlobalInvocationId.y` is the position.
pub fn embed_chart_batch_module(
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
    let toks = k.ssbo_u(2);
    let x = k.ssbo_f(3);
    let i = k.gid_comp(0);
    let p = k.gid_comp(1);
    let ch = k.cu(hidden);
    let guard = k.ult(i, ch);
    k.iff(guard, |mut k| {
        let tok = k.load_u(toks, p);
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
        let ch2 = k.cu(hidden);
        let xo = k.imul(p, ch2);
        let xi = k.iadd(xo, i);
        k.store_f(x, xi, val);
        k
    });
    k.finish(local)
}

/// **KV re-layout, prefill cache -> decode cache** — one layer, positions `pos0 .. pos0+B`.
///
/// Prefill layout ([`qkv_rope_batch_module`]): `kc` f32 codes `[(kvh·hd+d)·tmax + s]`, `ks` f32
/// per-8-block scales `[((s·nkv)+kvh)·NB + b]` (NB = hd/8, 1 when hd % 8 != 0), `vc` f32 codes
/// `[(kvh·tmax+s)·hd + d]`, `vs` f32 `[s·nkv + kvh]`.
/// Decode layout ([`fused_rope_kv_fold_module`], `v8 = false`): `kcq` u32, 4 int8 codes along the
/// dim axis per word `[(kvh·(hd/4)+w)·tmax + s]`; `sk` f32 `[((kvh·NB)+b)·tmax + s]`; `vdec` f16
/// `[(kvh·tmax+s)·hd + d]` holding `code·vs`.
///
/// Bindings: 0 = kc, 1 = ks, 2 = vc, 3 = vs, 4 = params (`params[0]` = `pos0`), 5 = kcq, 6 = sk,
/// 7 = vdec. Dispatch `(nkv, B)` at LocalSize `hd`.
pub fn kv_seed_module(nkv: u32, hd: u32, tmax: u32) -> Vec<u32> {
    kv_seed_impl(nkv, hd, tmax, false)
}

/// [`kv_seed_module`] with the K plane at int4 (Orca item 673): the key values `kc·ks` of the
/// prefill cache are quantised as the CPU `KvCarrier::Q4` does — per-32-group `max/7` scale,
/// `round_ties_even`, clamp `-8..=7` — into `kcq[(kvh·(hd/8)+w)·tmax + s]` (the DP4A phase
/// order) and `sk[(kvh·tmax + s)·G + g]`, `G = hd/32`. The V plane is the int8 kernel's.
pub fn kv_seed_k4_module(nkv: u32, hd: u32, tmax: u32) -> Vec<u32> {
    kv_seed_impl(nkv, hd, tmax, true)
}

/// The prefill cache's key value at dim `d` of `(kvh, pos)`: `kc[(kvh·hd + d)·tmax + pos] · ksrow`,
/// the int8 chart dequantised — what the int4 pack quantises.
fn key_value(
    k: &mut Kb,
    kc: u32,
    ksrow: u32,
    kvh: u32,
    chd: u32,
    ct: u32,
    pos: u32,
    d: u32,
) -> u32 {
    let kh0 = k.imul(kvh, chd);
    let row = k.iadd(kh0, d);
    let rt = k.imul(row, ct);
    let src = k.iadd(rt, pos);
    let cv = k.load_f(kc, src);
    k.fmul(cv, ksrow)
}

/// One body for both K planes; `k4 = false` emits [`kv_seed_module`]'s module word for word.
fn kv_seed_impl(nkv: u32, hd: u32, tmax: u32, k4: bool) -> Vec<u32> {
    assert!(hd % 4 == 0, "K words pack 4 codes along the head dim");
    assert!(
        !k4 || hd % I4_GROUP == 0,
        "the int4 K plane needs a head width in whole {I4_GROUP}s, got {hd}"
    );
    let mut k = Kb::new();
    let kc = k.ssbo_f(0);
    let ks = k.ssbo_f(1);
    let vc = k.ssbo_f(2);
    let vs = k.ssbo_f(3);
    let params = k.ssbo_u(4);
    let kcq = k.ssbo_u(5);
    let sk = k.ssbo_f(6);
    let vdec = k.ssbo_f16(7);
    let chd = k.cu(hd);
    let gid = k.gid_comp(0);
    let i = k.gid_comp(1);
    let kvh = k.udiv(gid, chd);
    let lane = k.umod(gid, chd);
    let c0 = k.cu(0);
    let pos0 = k.load_u(params, c0);
    let pos = k.iadd(pos0, i);
    let ct = k.cu(tmax);
    let cnkv = k.cu(nkv);
    let sidx0 = k.imul(pos, cnkv);
    let sidx = k.iadd(sidx0, kvh); // scale slot [pos·nkv + kvh]
    let kvt = k.imul(kvh, ct);
    if k4 {
        // int4 K (Orca item 673): lane `g < G` takes the per-group scale of `kc·ks` over its
        // 32 dims (the CPU quantiser's rule), publishes it in shared and in the scale plane;
        // then lanes `< hd/8` pack 8 codes/word in the DP4A phase order.
        let groups = hd / I4_GROUP;
        let (skg, skgp) = k.shared_f32(groups);
        let ksrow = k.load_f(ks, sidx);
        let cg = k.cu(groups);
        let ing = k.ult(lane, cg);
        k.iff(ing, |mut k| {
            let c32 = k.cu(I4_GROUP);
            let base = k.imul(lane, c32);
            let mxv = k.fvar_f();
            let z = k.cf(0.0);
            k.store_var(mxv, z);
            let c0 = k.cu(0);
            k.loop_u(c0, c32, |mut k, j| {
                let d = k.iadd(base, j);
                let v = key_value(&mut k, kc, ksrow, kvh, chd, ct, pos, d);
                let f = k.float;
                let g = k.glsl;
                let av = k.e(OP_EXT_INST, f, &[g, GLSL_FABS, v]);
                let m0 = k.load_var_f(mxv);
                let m1 = k.ext2(GLSL_FMAX, m0, av);
                k.store_var(mxv, m1);
                k
            });
            let mx = k.load_var_f(mxv);
            let scale = k.i4_scale_rule(mx);
            k.shared_store(skg, skgp, lane, scale);
            let srow0 = k.iadd(kvt, pos);
            let srow = k.imul(srow0, cg);
            let skidx = k.iadd(srow, lane);
            k.store_f(sk, skidx, scale);
            k
        });
        k.wg_barrier();
        let chd8 = k.cu(hd / 8);
        let packer = k.ult(lane, chd8);
        k.iff(packer, |mut k| {
            let c4 = k.cu(4);
            let g = k.udiv(lane, c4);
            let sc = k.shared_load(skg, skgp, g);
            let u = k.uint;
            let mut word = k.cu(0);
            for i in 0..8u32 {
                let c8 = k.cu(8);
                let d0 = k.imul(lane, c8);
                let ci = k.cu(i);
                let d = k.iadd(d0, ci);
                let v = key_value(&mut k, kc, ksrow, kvh, chd, ct, pos, d);
                let nib = k.int4_code(v, sc);
                let (byte, shift) = crate::engine::attn::i8::i4_nibble_slot(i as usize);
                let sh = k.cu(8 * byte as u32 + u32::from(shift));
                let shifted = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[nib, sh]);
                word = k.e(OP_BITWISE_OR, u, &[word, shifted]);
            }
            let wr0 = k.imul(kvh, chd8);
            let wr1 = k.iadd(wr0, lane);
            let wr2 = k.imul(wr1, ct);
            let dst = k.iadd(wr2, pos);
            k.store_u(kcq, dst, word);
            k
        });
    } else {
        // K word: lanes < hd/4 each pack dims 4w..4w+3
        let chd4 = k.cu(hd / 4);
        let packer = k.ult(lane, chd4);
        k.iff(packer, |mut k| {
            let u = k.uint;
            let one = k.cf(1.0);
            let mut word = k.cu(0);
            for j in 0..4u32 {
                let c4 = k.cu(4);
                let l4 = k.imul(lane, c4);
                let cj = k.cu(j);
                let d = k.iadd(l4, cj);
                let kh0 = k.imul(kvh, chd);
                let row = k.iadd(kh0, d);
                let rt = k.imul(row, ct);
                let src = k.iadd(rt, pos);
                let v = k.load_f(kc, src);
                let byte = k.int8_code(v, one);
                let csh = k.cu(8 * j);
                let sh = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[byte, csh]);
                word = k.e(OP_BITWISE_OR, u, &[word, sh]);
            }
            let wr0 = k.imul(kvh, chd4);
            let wr1 = k.iadd(wr0, lane);
            let wr2 = k.imul(wr1, ct);
            let dst = k.iadd(wr2, pos);
            k.store_u(kcq, dst, word);
            k
        });
        let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
        k.iff(is0, |mut k| {
            // per-block scales: ks[((pos·nkv)+kvh)·NB + b] → sk[((kvh·NB)+b)·tmax + pos]
            let nb = if hd % 8 == 0 { hd / 8 } else { 1 };
            for b in 0..nb {
                let cnb = k.cu(nb);
                let snb = k.imul(sidx, cnb);
                let cb = k.cu(b);
                let si = k.iadd(snb, cb);
                let s = k.load_f(ks, si);
                let cnb2 = k.cu(nb);
                let kvnb = k.imul(kvh, cnb2);
                let cb2 = k.cu(b);
                let kb = k.iadd(kvnb, cb2);
                let kbt = k.imul(kb, ct);
                let di = k.iadd(kbt, pos);
                k.store_f(sk, di, s);
            }
            k
        });
    }
    // V: f16(code · scale)
    let vi0 = k.iadd(kvt, pos);
    let vi1 = k.imul(vi0, chd);
    let vi = k.iadd(vi1, lane);
    let code = k.load_f(vc, vi);
    let sc = k.load_f(vs, sidx);
    let val = k.fmul(code, sc);
    k.store_f16(vdec, vi, val);
    k.finish(hd)
}

/// [`embed_chart_batch_module`] as bytes.
pub fn embed_chart_batch_bytes(
    hidden: u32,
    vocab: u32,
    local: u32,
    carrier: crate::gpu::simt::Carrier,
) -> Vec<u8> {
    bytes(embed_chart_batch_module(hidden, vocab, local, carrier))
}
/// [`kv_seed_module`] as bytes.
pub fn kv_seed_bytes(nkv: u32, hd: u32, tmax: u32) -> Vec<u8> {
    bytes(kv_seed_module(nkv, hd, tmax))
}
/// [`kv_seed_k4_module`] as bytes.
pub fn kv_seed_k4_bytes(nkv: u32, hd: u32, tmax: u32) -> Vec<u8> {
    bytes(kv_seed_k4_module(nkv, hd, tmax))
}
