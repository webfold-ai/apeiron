//! **The attention read on the device, in the chain's own arithmetic** (Orca item 720): the
//! Bonsai chain (item 709) reads the K/V cache of an attention block on the HOST — `host_attention`
//! of `serve::model::bonsai::gpu` (omnigenous PR 113 at `0c16b3b7`): per head, the scores in f64
//! against the cached keys, a global max, `exp(s − mx)` in f64, the global sum in f64 in key
//! order, the weights cast to f32 and the output accumulated in f32 in key order. That read grows
//! with the context and runs between the device submits; this module is the same read as one
//! dispatch over the chain's f32 K/V carrier, every IEEE operation the host's (`nous/tests/
//! gpu_attn_read_exact.rs`, on the real Bonsai rows): f64 is carried on the device for exactly
//! that reason — the scores, the max, the sum and the f64 → f32 casts are the host's values, and
//! the output chain is the host's f32 `oh[i] += a·v[i]` with the multiply and the add pinned apart
//! (`NoContraction`, SPIR-V Decoration 42), in key order.
//!
//! **The verdict, measured: BOUNDED, NOT BIT-IDENTICAL — refused by name; the residual is the
//! `exp` alone.** The one library function in the read, the f64 `exp`, is the driver's on the
//! device and libm's on the host, and the driver's is a binary32-class `exp` (its relative error
//! against libm's over the capture's values, δ, asserted ≤ 2^-20 by the test; not the 2^-52 of a
//! binary64 one): 168 / 2,688 / 43,302 of 192 / 3,072 / 49,488 f64 exponentials differ at 8 / 128 /
//! 2,062 positions, 69 / 1,104 / 17,273 of the f32 weights differ where the cast straddles a
//! rounding boundary, and the output differs in 1,678 / 1,152 / 378 of 6,144 words, by 1 / 3.5 /
//! 24.5 ulp of its largest magnitude — within the bound the test states per element, `(2·δ +
//! 2^-23 + 2n·2^-24)·Σ_pp |a_pp·v_pp,i|` (δ the exp's relative error, the f32 cast's half ulp,
//! the f32 accumulation's drift a step). Under the first commit's `Decoration` 18 the output
//! chain was contracted (FMA) and read 2,500 / 2,031 / 738 words at 2 / 4 / 100 ulp, the exp and
//! weight counts the same: the 18 masked nothing of the exp and added the contraction's own
//! differences. **Every other operation is the
//! host's, and the test attributes the residual:** fed the device's exp values, the host's
//! arithmetic reproduces the device's sum, weights and output bit for bit — the `fed` count,
//! asserted 0 and read 0 of every word on both cards (`evidence/item720/dec42/`) — so what
//! separates the read from the host's libm read is the exp library and nothing else. The owner law
//! admits bit-identical or refused by name: this is the second, and the remedy is a pinned
//! software `exp` the chain's host read and the kernel both compute — which changes the host
//! oracle and is the chain's decision; under Decoration 42 it makes the read bit-identical by
//! construction (item 723's PR 132 measures that identity on both cards). The QK norms and the
//! rope stay on the host (they are `O(hd)` a row; their f64 `cos`/`sin` are the same class of
//! library transcendental and are not reproduced here).
//!
//! **The decoration, and the defect it corrects.** `NoContraction` is SPIR-V Decoration **42**;
//! Decoration 18 is `Invariant`. This module's first form carried 18 under the name
//! `DEC_NO_CONTRACTION`, and the NVIDIA driver reads an `Invariant` id as no constraint at all:
//! under 18 it contracted every product feeding a sum into a fused multiply-add on both cards
//! (the item 723 probe: 4,096 of 4,096 inputs where the separately rounded and the fused forms
//! differ, binary32 and binary64 alike; under 42 both cards keep every rounding). So that form's
//! f64 score sum and its f32 output accumulation were never the host's bit for bit — the `fed`
//! count is non-zero under 18 (the control: this test against the kernel at 18,
//! `evidence/item720/dec42/`) — and the refusal above, which named the exp, was hiding a second
//! mechanism. Under 42 the separate roundings are the host's, and the `fed` count is 0. The module
//! carries 42 on exactly those six results and 18 on none (`attn_read_exact_module_carries_
//! no_contraction_as_42`); the control's module differs in those six words and no other.
//!
//! **The carrier.** The chain's K/V carrier at PR 113 is f32 (`HostKv { k: Vec<f32>, v:
//! Vec<f32> }`, position-major `K[(pp·nkv + kvh)·hd + i]`); this kernel reads THAT carrier, with
//! no conversion. An int8 or int4 K carrier (items 646 / 673's `i4_nibble_slot` chart, the Qwen4
//! chain's KV path) is a different arithmetic from the host's f64 read over f32 keys — a quantized
//! dot is not the read the chain's oracle states — and the test prints its deviation beside the
//! exact read's, refused by name.

use super::*;

/// `NoContraction`: SPIR-V `Decoration` 42. The first commit of this module wrote 18, which is
/// `Invariant` — under it the NVIDIA driver contracted every product feeding a sum on both cards
/// (the item 723 lane's probe: 4,096 of 4,096 inputs differing, both precisions), so the pinned
/// roundings were not pinned and the measured differences mixed two mechanisms; 42 keeps every
/// rounding on both cards (`nous/tests/gpu_attn_read_exact.rs`, the decoration scan and the
/// measured counts).
const DEC_NO_CONTRACTION: u32 = 42;
// MemorySemantics: AcquireRelease (0x8) | UniformMemory (0x40: the StorageBuffer class) | WorkgroupMemory (0x100)
const SEM_WG_ACQREL_UNIFORM: u32 = 0x148;

/// **The exact attention read** of one query row over `n` cached positions, in the chain's host
/// arithmetic (the module doc). One workgroup of `wg` lanes per query head; dispatch `(nh, 1)`.
///
/// Bindings: 0 = `q` (f32, `nh·hd`, the normed, rotated query row), 1 = `K` (f32, the carrier:
/// `K[(pp·nkv + kvh)·hd + i]` for `pp < n`), 2 = `V` (f32, the same shape), 3 = `out` (f32,
/// `nh·hd`), 4 = `scores` (f64 scratch, `n·nh`: `s[pp·nh + h]`, overwritten by `exp(s − mx)`),
/// 5 = `weights` (f32 scratch, `n·nh`: `(exp / z)` cast), 6 = `params` (u32, at least one word:
/// `params[0] = n`, the positions). The two scratch buffers are one per chain, reused by every
/// layer and row (the dispatches are ordered); `n` is read on the device so one pipeline serves a
/// growing context.
///
/// The law, per head `h` (`kvh = h / (nh / nkv)`, the chain's grouping):
/// `s_pp = (Σ_i f64(q_i)·f64(K_pp,i)) · scale` with `scale = 1/√hd` in f64; `mx = max_pp s_pp`;
/// `e_pp = exp(s_pp − mx)`; `z = Σ_pp e_pp` in key order; `a_pp = f32(e_pp / z)`;
/// `out_i = Σ_pp a_pp · V_pp,i` in f32 in key order, each multiply and add rounded on its own.
///
/// # Panics
///
/// On `hd == 0`, `nh == 0`, `nkv == 0`, `nh % nkv != 0`, or a `wg` that is not a power of two.
pub fn attn_read_exact_module(hd: u32, nh: u32, nkv: u32, wg: u32) -> Vec<u32> {
    attn_read_exact_module_decorated(DEC_NO_CONTRACTION, hd, nh, nkv, wg)
}

/// [`attn_read_exact_module`] with the value of the six `NoContraction` decorations given: 42, the
/// module's, or — for the control test only — 18 (`Invariant`, the first form's value), which gives
/// the same module word for word except those six operands. Not a dispatch the chain wires: the
/// entry is [`attn_read_exact_bytes`]; this one exists so the oracle's control
/// (`nous/tests/gpu_attn_read_exact.rs`, the kernel at 18 on the same rows) is runnable as a test.
///
/// # Panics
///
/// As [`attn_read_exact_module`].
#[doc(hidden)]
pub fn attn_read_exact_module_decorated(
    decoration: u32,
    hd: u32,
    nh: u32,
    nkv: u32,
    wg: u32,
) -> Vec<u32> {
    assert!(hd > 0 && nh > 0 && nkv > 0, "hd, nh and nkv are positive");
    assert!(
        nh % nkv == 0,
        "the query heads group over the key heads: nh % nkv == 0"
    );
    assert!(
        wg >= 2 && wg & (wg - 1) == 0,
        "the workgroup is a power of two of at least 2 lanes (the max tree)"
    );
    let mut k = Kb::new();
    let q = k.ssbo_f(0);
    let kk = k.ssbo_f(1);
    let vv = k.ssbo_f(2);
    let out = k.ssbo_f(3);
    let sc = k.ssbo_f64(4);
    let wa = k.ssbo_f(5);
    let params = k.ssbo_u(6);
    let (shm, shmp) = k.shared_f64(wg);
    let (shz, shzp) = k.shared_f64(1);
    // the lane is the LOCAL index and the head the workgroup's: the grid is (nh, 1), so the head
    // is GlobalInvocationId.x / wg and GlobalInvocationId.y is 0 for every workgroup
    let tid = k.local_index();
    let gx = k.gid_comp(0);
    let c0 = k.cu(0);
    let chd = k.cu(hd);
    let cnh = k.cu(nh);
    let cnkv = k.cu(nkv);
    let cwg = k.cu(wg);
    let h = k.udiv(gx, cwg);
    let n = k.load_u(params, c0);
    let group = k.udiv(cnh, cnkv);
    let kvh = k.udiv(h, group);
    let qb = k.imul(h, chd);
    // the key/value base of position pp, head kvh: (pp·nkv + kvh)·hd
    let kvh_base = k.imul(kvh, chd);
    let kv_stride = k.imul(cnkv, chd);
    let scale = k.cf64(1.0f64 / f64::from(hd).sqrt());
    let neg_big = k.cf64(-1.0e30);
    let f64z = k.cf64(0.0);

    // ── phase A: the scores in f64, the thread's local max ────────────────────────────────────
    let mx_t = k.fvar_f64();
    k.store_var_f64(mx_t, neg_big);
    k.loop_step(tid, n, cwg, |k, pp| {
        let acc = k.fvar_f64();
        k.store_var_f64(acc, f64z);
        let kbase = k.kbase(pp, kv_stride, kvh_base);
        k.loop_u(c0, chd, |mut k, i| {
            let qi = k.iadd(qb, i);
            let ki = k.iadd(kbase, i);
            let qv = k.load_f(q, qi);
            let qf = k.to_f64(qv);
            let kv = k.load_f(kk, ki);
            let kf = k.to_f64(kv);
            let pr = k.fmul64(qf, kf);
            let p = k.no_contract_as(pr, decoration);
            let a0 = k.load_var_f64(acc);
            let a1r = k.fadd64(a0, p);
            let a1 = k.no_contract_as(a1r, decoration);
            k.store_var_f64(acc, a1);
            k
        });
        let dot = k.load_var_f64(acc);
        let sr = k.fmul64(dot, scale);
        let s = k.no_contract_as(sr, decoration);
        let sidx = k.sidx(pp, cnh, h);
        k.store_f64(sc, sidx, s);
        let m0 = k.load_var_f64(mx_t);
        let m1 = k.fmax64(m0, s);
        k.store_var_f64(mx_t, m1);
    });
    k.wg_barrier_uniform();

    // ── phase B1: the global max, the log₂(wg) tree over the lanes' maxima (exact) ─────────────
    let mx0 = k.load_var_f64(mx_t);
    k.store_shared_f64(shm, shmp, tid, mx0);
    k.wg_barrier();
    let mut stride = wg / 2;
    while stride >= 1 {
        let cs = k.cu(stride);
        let act = k.ult(tid, cs);
        k.iff(act, |mut k| {
            let a = k.load_shared_f64(shm, shmp, tid);
            let ti = k.iadd(tid, cs);
            let b = k.load_shared_f64(shm, shmp, ti);
            let r = k.fmax64(a, b);
            k.store_shared_f64(shm, shmp, tid, r);
            k
        });
        k.wg_barrier();
        stride /= 2;
    }
    let mx = k.load_shared_f64(shm, shmp, c0);

    // ── phase B2: exp(s − mx) in f64, over the score ──────────────────────────────────────────
    k.loop_step(tid, n, cwg, |k, pp| {
        let sidx = k.sidx(pp, cnh, h);
        let s = k.load_f64(sc, sidx);
        let d = k.fsub64(s, mx);
        let e = k.exp64(d);
        k.store_f64(sc, sidx, e);
    });
    k.wg_barrier_uniform();

    // ── phase B3: z = Σ e_pp in key order, by lane 0 ───────────────────────────────────────────
    let lane0 = k.e(OP_IEQ, k.bool_t, &[tid, c0]);
    k.iff(lane0, |mut k| {
        let zacc = k.fvar_f64();
        k.store_var_f64(zacc, f64z);
        let c0 = k.cu(0);
        k.loop_u(c0, n, |mut k, pp| {
            let sidx = k.sidx(pp, cnh, h);
            let e = k.load_f64(sc, sidx);
            let a0 = k.load_var_f64(zacc);
            let a1r = k.fadd64(a0, e);
            let a1 = k.no_contract_as(a1r, decoration);
            k.store_var_f64(zacc, a1);
            k
        });
        let z = k.load_var_f64(zacc);
        k.store_shared_f64(shz, shzp, c0, z);
        k
    });
    k.wg_barrier();
    let z = k.load_shared_f64(shz, shzp, c0);

    // ── phase B4: a_pp = f32(e_pp / z) ────────────────────────────────────────────────────────
    k.loop_step(tid, n, cwg, |k, pp| {
        let sidx = k.sidx(pp, cnh, h);
        let e = k.load_f64(sc, sidx);
        let r = k.fdiv64(e, z);
        let a = k.to_f32(r);
        k.store_f(wa, sidx, a);
    });
    k.wg_barrier_uniform();

    // ── phase C: out_i = Σ_pp a_pp · V_pp,i in f32, key order, the multiply and the add apart ───
    k.loop_step(tid, chd, cwg, |k, i| {
        let acc = k.fvar_f();
        let fz = k.cf_bits(0x0000_0000);
        k.store_var(acc, fz);
        let c0 = k.cu(0);
        let vi = i;
        k.loop_u(c0, n, |mut k, pp| {
            let sidx = k.sidx(pp, cnh, h);
            let a = k.load_f(wa, sidx);
            let vbase = k.kbase(pp, kv_stride, kvh_base);
            let vidx = k.iadd(vbase, vi);
            let v = k.load_f(vv, vidx);
            let pr = k.fmul(a, v);
            let p = k.no_contract_as(pr, decoration);
            let a0 = k.load_var_f(acc);
            let a1r = k.fadd(a0, p);
            let a1 = k.no_contract_as(a1r, decoration);
            k.store_var(acc, a1);
            k
        });
        let o = k.load_var_f(acc);
        let oidx = k.iadd(qb, vi);
        k.store_f(out, oidx, o);
    });

    k.finish(wg)
}

/// [`attn_read_exact_module`] as bytes.
pub fn attn_read_exact_bytes(hd: u32, nh: u32, nkv: u32, wg: u32) -> Vec<u8> {
    attn_read_exact_module(hd, nh, nkv, wg)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// [`attn_read_exact_module_decorated`] as bytes (the control's build).
#[doc(hidden)]
pub fn attn_read_exact_bytes_decorated(
    decoration: u32,
    hd: u32,
    nh: u32,
    nkv: u32,
    wg: u32,
) -> Vec<u8> {
    attn_read_exact_module_decorated(decoration, hd, nh, nkv, wg)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// The f64 type's `OpTypeFloat 64` declared for the SSBO block the scores live in; the layout of
/// the two scratch buffers, in elements: `scores` is `n·nh` f64, `weights` `n·nh` f32.
///
/// # Complexity
///
/// `O(1)`.
pub fn attn_read_exact_scratch(n: usize, nh: usize) -> (usize, usize) {
    (n * nh * 8, n * nh * 4)
}

/// The f64 side of [`Kb`]: the double type, its storage buffer, its arithmetic (every product and
/// sum decorated `NoContraction`, the host's separate roundings), the GLSL.std.450 `Exp` on it and
/// the f32 ↔ f64 conversions. The two f64 pointer types (the storage-buffer element, the shared
/// element) are singletons, stashed in the u32-constant cache's sentinel slots as `sint_ty`'s type
/// is (`u32::MAX - 1` and `u32::MAX - 2`; no constant of those values is ever requested).
impl Kb {
    /// `pp·stride + base` (a position's index into a position-major buffer).
    fn sidx(&mut self, pp: u32, stride: u32, base: u32) -> u32 {
        let p = self.imul(pp, stride);
        self.iadd(p, base)
    }
    fn kbase(&mut self, pp: u32, stride: u32, base: u32) -> u32 {
        self.sidx(pp, stride, base)
    }
    /// The `OpTypePointer StorageBuffer double`, created on first use.
    fn f64_sb_ptr(&mut self) -> u32 {
        let d = self.double_ty();
        self.sentinel_type(u32::MAX - 1, |k| {
            let id = k.id();
            k.ty(OP_TYPE_POINTER, &[id, SC_STORAGE_BUFFER, d]);
            id
        })
    }
    /// The `OpTypePointer Workgroup double`, created on first use.
    fn f64_wg_ptr(&mut self) -> u32 {
        let d = self.double_ty();
        self.sentinel_type(u32::MAX - 2, |k| {
            let id = k.id();
            k.ty(OP_TYPE_POINTER, &[id, SC_WORKGROUP, d]);
            id
        })
    }
    /// A type id stashed in the u32 cache under a sentinel key, made on first use.
    fn sentinel_type(&mut self, key: u32, make: impl FnOnce(&mut Kb) -> u32) -> u32 {
        let mut hit: Option<u32> = None;
        let mut i = 0usize;
        while i < self.ucache.len() {
            if self.ucache[i].0 == key {
                hit = Some(self.ucache[i].1);
            }
            i += 1;
        }
        match hit {
            Some(id) => id,
            None => {
                let id = make(self);
                self.ucache.push((key, id));
                id
            }
        }
    }
    /// The SSBO block of f64 at `binding`: `{ double[] }` with an 8-byte stride.
    fn ssbo_f64(&mut self, binding: u32) -> u32 {
        let d = self.double_ty();
        let (rta, buf, pb) = (self.id(), self.id(), self.id());
        self.ty(OP_TYPE_RUNTIME_ARRAY, &[rta, d]);
        self.ty(OP_TYPE_STRUCT, &[buf, rta]);
        self.ty(OP_TYPE_POINTER, &[pb, SC_STORAGE_BUFFER, buf]);
        self.deco(&[OP_DECORATE, rta, DEC_ARRAY_STRIDE, 8]);
        self.deco(&[OP_DECORATE, buf, DEC_BLOCK]);
        self.deco(&[OP_MEMBER_DECORATE, buf, 0, DEC_OFFSET, 0]);
        let _ = self.f64_sb_ptr();
        let var = self.id();
        self.ty(OP_VARIABLE, &[pb, var, SC_STORAGE_BUFFER]);
        self.deco(&[OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        self.deco(&[OP_DECORATE, var, DEC_BINDING, binding]);
        var
    }
    /// `buf[idx]` as f64.
    fn load_f64(&mut self, buf: u32, idx: u32) -> u32 {
        let pel = self.f64_sb_ptr();
        let d = self.double_ty();
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, pel, &[buf, c0, idx]);
        self.e(OP_LOAD, d, &[p])
    }
    /// Store f64 `val` to `buf[idx]`.
    fn store_f64(&mut self, buf: u32, idx: u32, val: u32) {
        let pel = self.f64_sb_ptr();
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, pel, &[buf, c0, idx]);
        self.ins(OP_STORE, &[p, val]);
    }
    /// A function-scope f64 variable.
    fn fvar_f64(&mut self) -> u32 {
        let d = self.double_ty();
        let pf = self.id();
        self.ty(OP_TYPE_POINTER, &[pf, SC_FUNCTION, d]);
        self.fvar(pf)
    }
    fn load_var_f64(&mut self, var: u32) -> u32 {
        let d = self.double_ty();
        self.e(OP_LOAD, d, &[var])
    }
    fn store_var_f64(&mut self, var: u32, val: u32) {
        self.ins(OP_STORE, &[var, val]);
    }
    /// An f64 constant (two operand words: low, high).
    fn cf64(&mut self, v: f64) -> u32 {
        let t = self.double_ty();
        let id = self.id();
        let bits = v.to_bits();
        self.ty(OP_CONSTANT, &[t, id, bits as u32, (bits >> 32) as u32]);
        id
    }
    fn fadd64(&mut self, a: u32, b: u32) -> u32 {
        let d = self.double_ty();
        self.e(OP_FADD, d, &[a, b])
    }
    fn fsub64(&mut self, a: u32, b: u32) -> u32 {
        let d = self.double_ty();
        self.e(OP_FSUB, d, &[a, b])
    }
    fn fmul64(&mut self, a: u32, b: u32) -> u32 {
        let d = self.double_ty();
        self.e(OP_FMUL, d, &[a, b])
    }
    fn fdiv64(&mut self, a: u32, b: u32) -> u32 {
        let d = self.double_ty();
        self.e(OP_FDIV, d, &[a, b])
    }
    /// `max(a, b)` on f64 (GLSL.std.450 FMax: the IEEE maxNum, NaN-ignoring).
    fn fmax64(&mut self, a: u32, b: u32) -> u32 {
        let d = self.double_ty();
        let g = self.glsl;
        self.e(OP_EXT_INST, d, &[g, GLSL_FMAX, a, b])
    }
    /// `exp(x)` on f64 (GLSL.std.450 Exp).
    fn exp64(&mut self, x: u32) -> u32 {
        let d = self.double_ty();
        let g = self.glsl;
        self.e(OP_EXT_INST, d, &[g, GLSL_EXP, x])
    }
    /// f32 → f64, exact.
    fn to_f64(&mut self, a: u32) -> u32 {
        let d = self.double_ty();
        self.e(OP_FCONVERT, d, &[a])
    }
    /// f64 → f32, round to nearest even (the host's `as f32`).
    fn to_f32(&mut self, a: u32) -> u32 {
        let f = self.float;
        self.e(OP_FCONVERT, f, &[a])
    }
    /// Decorate a multiply's or an add's result with `decoration`: 42, `NoContraction`, the driver
    /// may not fuse it into an FMA, so the two roundings are the host's; the value is the caller's
    /// (42 from [`attn_read_exact_module`], 18 from the control's build) so that the two modules are
    /// one source. Not 18 (`Invariant`) by default: it names a value the driver may not
    /// reassociate across invocations and leaves FMA contraction free.
    fn no_contract_as(&mut self, res: u32, decoration: u32) -> u32 {
        self.deco(&[OP_DECORATE, res, decoration]);
        res
    }
    /// A Workgroup-scope shared f64 array of `len`: (var id, element pointer type id).
    fn shared_f64(&mut self, len: u32) -> (u32, u32) {
        let d = self.double_ty();
        let clen = self.cu(len);
        let (arr, ptr_arr, var) = (self.id(), self.id(), self.id());
        self.ty(OP_TYPE_ARRAY, &[arr, d, clen]);
        self.ty(OP_TYPE_POINTER, &[ptr_arr, SC_WORKGROUP, arr]);
        self.ty(OP_VARIABLE, &[ptr_arr, var, SC_WORKGROUP]);
        (var, self.f64_wg_ptr())
    }
    fn load_shared_f64(&mut self, var: u32, _ptr_el: u32, idx: u32) -> u32 {
        let pel = self.f64_wg_ptr();
        let d = self.double_ty();
        let p = self.e(OP_ACCESS_CHAIN, pel, &[var, idx]);
        self.e(OP_LOAD, d, &[p])
    }
    fn store_shared_f64(&mut self, var: u32, _ptr_el: u32, idx: u32, val: u32) {
        let pel = self.f64_wg_ptr();
        let p = self.e(OP_ACCESS_CHAIN, pel, &[var, idx]);
        self.ins(OP_STORE, &[p, val]);
    }
    /// `OpControlBarrier` at Workgroup scope making this workgroup's STORAGE-BUFFER writes visible
    /// to its other lanes: AcquireRelease over Uniform (the StorageBuffer class) and Workgroup
    /// memory.
    fn wg_barrier_uniform(&mut self) {
        let sc = self.cu(SCOPE_WORKGROUP);
        let sem = self.cu(SEM_WG_ACQREL_UNIFORM);
        self.ins(OP_CONTROL_BARRIER, &[sc, sc, sem]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The module walks and carries the Float64 capability at the Bonsai attention shape
    /// (48 heads over 16 key heads, head_dim 128).
    #[test]
    fn attn_read_exact_module_walks_with_float64() {
        let m = attn_read_exact_module(128, 48, 16, 256);
        assert_eq!(m[0], SPV_MAGIC);
        assert_eq!(m[1], SPV_VERSION_1_3);
        let mut i = 5;
        let mut cap64 = false;
        while i < m.len() {
            let wc = (m[i] >> 16) as usize;
            assert!(wc >= 1, "zero word count at {i}");
            if (m[i] & 0xffff) == OP_CAPABILITY && m[i + 1] == CAP_FLOAT64 {
                cap64 = true;
            }
            i += wc;
        }
        assert_eq!(i, m.len(), "instruction stream misaligned");
        assert!(cap64, "the Float64 capability");
        assert_eq!(
            attn_read_exact_scratch(2062, 48),
            (2062 * 48 * 8, 2062 * 48 * 4)
        );
    }

    /// Writes the Bonsai-shape module to `ITEM720_SPV_OUT` when set, for `spirv-val` off-tree.
    #[test]
    fn attn_read_exact_module_dump() {
        if let Ok(path) = std::env::var("ITEM720_SPV_OUT") {
            let bytes = attn_read_exact_bytes(256, 24, 4, 256);
            std::fs::write(&path, &bytes).expect("write the module");
            println!("wrote {} words to {path}", bytes.len() / 4);
        }
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn attn_read_exact_refuses_a_strange_workgroup() {
        let _ = attn_read_exact_module(128, 48, 16, 100);
    }

    /// The module carries `NoContraction` as SPIR-V Decoration **42** on exactly the six products
    /// and sums the law rounds apart (the score dot's multiply and add, the scale, the z sum's add,
    /// the output's multiply and add), and Decoration 18 — `Invariant`, the value the first form
    /// shipped under the name `DEC_NO_CONTRACTION`, which the driver reads as no constraint — on
    /// nothing. The other `OpDecorate`s are the builder's own: Block, ArrayStride, BuiltIn,
    /// Binding, DescriptorSet. The control's module (the same builder at 18) differs from this one
    /// in exactly those six words.
    #[test]
    fn attn_read_exact_module_carries_no_contraction_as_42() {
        let m = attn_read_exact_module(128, 48, 16, 256);
        let (mut dec42, mut dec18, mut other, mut sites) = (0usize, 0usize, Vec::new(), Vec::new());
        let mut i = 5;
        while i < m.len() {
            let wc = (m[i] >> 16) as usize;
            if (m[i] & 0xffff) == OP_DECORATE {
                match m[i + 2] {
                    DEC_NO_CONTRACTION => {
                        dec42 += 1;
                        sites.push(i + 2);
                    }
                    18 => dec18 += 1,
                    d => other.push(d),
                }
            }
            i += wc;
        }
        other.sort_unstable();
        other.dedup();
        let c18 = attn_read_exact_module_decorated(18, 128, 48, 16, 256);
        assert_eq!(
            c18.len(),
            m.len(),
            "the control is the same module in the same length"
        );
        let differing: Vec<usize> = (0..m.len()).filter(|&j| m[j] != c18[j]).collect();
        assert_eq!(
            differing, sites,
            "the control differs in the six decoration words and no other"
        );
        assert!(sites.iter().all(|&j| m[j] == 42 && c18[j] == 18));
        assert_eq!(dec42, 6, "the six NoContraction sites");
        assert_eq!(dec18, 0, "Invariant (18) under any name");
        assert_eq!(
            other,
            vec![
                DEC_BLOCK,
                DEC_ARRAY_STRIDE,
                DEC_BUILT_IN,
                DEC_BINDING,
                DEC_DESCRIPTOR_SET
            ]
        );
    }
}
