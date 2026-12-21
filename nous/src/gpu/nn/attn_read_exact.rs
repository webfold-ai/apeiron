//! **The attention read on the device, in the chain's own arithmetic, with the pinned `exp` on
//! both sides** (Orca item 723; the item 720 kernel, which was refused by name for its library
//! `exp` alone). The Bonsai chain (item 709) reads the K/V cache of an attention block on the
//! HOST — `host_attention` of `serve::model::bonsai::gpu` (omnigenous PR 113 at `0c16b3b7`, PR 115
//! at `bee8c5a8`): per head, the scores in f64 against the cached keys, a global max, `exp(s −
//! mx)`, the global sum in f64 in key order, the weights cast to f32 and the output accumulated
//! in f32 in key order. That read grows with the context and runs between the device submits.
//!
//! This module is that read as ONE dispatch over a K/V carrier, every IEEE operation the host's
//! and the one transcendental PINNED: [`super::exp_pinned`], computed on the device by
//! [`Kb::exp_pinned_f`] and on the host by [`exp_pinned`], bit for bit (the specification and its
//! two implementations are in [`super::exp_pinned`]; the oracle over the binary32 range and the
//! read's identity on the real Bonsai rows are `nous/tests/gpu_attn_read_exact.rs`). The law, per
//! head `h` (`kvh = h / (nh / nkv)`, the chain's grouping):
//!
//! ```text
//! s_pp = (Σ_i f64(q_i)·f64(K_pp,i)) · scale          scale = 1/√hd in f64, each product and sum
//!                                                    rounded on its own (NoContraction), i order
//! mx   = max_pp s_pp
//! e_pp = f64(exp_pinned(f32(s_pp − mx)))             THE PIN: the f64 difference narrowed to f32
//!                                                    (round to nearest even), the pinned exp,
//!                                                    widened back — the chain's host read's one
//!                                                    libm call replaced by this
//! z    = Σ_pp e_pp                                   in f64 in key order
//! a_pp = f32(e_pp / z)
//! out_i = Σ_pp a_pp · V_pp,i                         in f32 in key order, the multiply and the add
//!                                                    rounded apart (NoContraction)
//! ```
//!
//! **Every operation is the chain's, and the host read changes one line.** The kernel's every
//! `OpFMul`/`OpFAdd`/`OpFSub` carries `NoContraction` — Decoration 42, which both drivers honor
//! (measured: 4,096 of 4,096 `a·b + c` inputs kept apart in binary32 and binary64). The item 720
//! kernel carried Decoration 18 (`Invariant`) under that name, so the driver contracted its
//! products into fused multiply-adds: its f64 score sum and its f32 output accumulation were
//! never the host's bit for bit (hidden by the f32 narrowing and by the exp differences the
//! refusal named). With the decoration right, the chain's `host_attention` changes exactly one
//! line, `(s − mx).exp()` → `f64::from(exp_pinned((s − mx) as f32))`, and nothing else.
//!
//! **The host twin** is [`attn_read_host`] (the chain's `host_attention` with the pin), the safe
//! form the kernel is checked against; the chain's change is one line: `(s − mx).exp()` becomes
//! `f64::from(nous::gpu::nn::exp_pinned((s − mx) as f32))`. **The carriers** are a dial on the one
//! loop, not a second kernel ([`KeyCarrier`], [`ValCarrier`]): the chain's f32 rows (position-major
//! `K[(pp·nkv + kvh)·hd + i]`, today's carrier), and apeiron's device K/V planes as they stand —
//! the int8 K plane with its per-8-block absmax scales (`kcq[(kvh·(hd/4) + w)·tmax + pp]`,
//! `sk[((kvh·NB) + b)·tmax + pp]`, the `fused_rope_kv` writer's), the int4 K plane (item 673's
//! `i4_nibble_slot` words, one f32 scale per 32 codes: `sk[(kvh·tmax + pp)·G + g]`), the f16 V
//! plane (`vc[(kvh·tmax + pp)·hd + i]`) and the int8 V plane (`Vq[(kvh·tmax + pp)·(hd/4) + w]`,
//! `vsc[kvh·tmax + pp]`). A carrier element is decoded IN REGISTERS by ONE rounded f32 multiply
//! (`f32(code)·scale`; the f16 exactly) and enters the law above as the f32 row it stands for — the
//! host twin decodes the same words by the same multiply ([`k8_plane_row`], [`k4_plane_row`],
//! [`v8_plane_row`], [`v16_plane_row`]) — so the read is bit-identical over a carrier by
//! construction and the carrier's quantisation is the carrier's, not the read's (the int8 K
//! carrier's read stands `0.047` relative from the f32 K read on the capture's rows, item 720's
//! number, inherent). No f32 copy of a carrier is written anywhere: the counting pin reads 0.
//!
//! The QK norms and the rope stay on the host (they are `O(hd)` a row; their f64 `cos`/`sin` are
//! library transcendentals of the same class and are not reproduced here).

use super::exp_pinned::*;
use super::*;

// MemorySemantics: AcquireRelease (0x8) | UniformMemory (0x40: the StorageBuffer class) | WorkgroupMemory (0x100)
const SEM_WG_ACQREL_UNIFORM: u32 = 0x148;
/// The int8 plane writer's `1/127`, the binary32 nearest (`glue::fused_rope_kv`'s `inv127`).
const INV127: u32 = 0x3c01_0204;
/// The int8 plane writer's absmax floor `1e-12` (bits `0x2b8c_bccc`).
const ABSMAX_FLOOR: u32 = 0x2b8c_bccc;

/// The K rows the read walks: a dial on the one loop (the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyCarrier {
    /// f32 rows, position-major `K[(pp·nkv + kvh)·hd + i]` — the chain's carrier today.
    F32,
    /// The device int8 K plane: `kcq[(kvh·(hd/4) + w)·tmax + pp]` (4 codes a word) with the
    /// per-8-block absmax scales `sk[((kvh·NB) + b)·tmax + pp]`, `NB = hd/8`; `k_i = f32(code)·s`.
    K8,
    /// The device int4 K plane (item 673): `kcq[(kvh·(hd/8) + w)·tmax + pp]` in `i4_nibble_slot`
    /// order with one scale per 32 codes `sk[(kvh·tmax + pp)·G + g]`, `G = hd/32`; `k_i =
    /// f32(sign4(nib))·s`.
    K4,
}

/// The V rows the read walks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValCarrier {
    /// f32 rows, position-major `V[(pp·nkv + kvh)·hd + i]` — the chain's carrier today.
    F32,
    /// The device f16 V plane: `vc[(kvh·tmax + pp)·hd + i]`, converted exactly.
    F16,
    /// The device int8 V plane: `Vq[(kvh·tmax + pp)·(hd/4) + w]` with the per-(kv-head, position)
    /// absmax scale `vsc[kvh·tmax + pp]`; `v_i = f32(code)·s`.
    V8,
}

/// The geometry of one attention-read module: the head shape, the workgroup and the carriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnRead {
    pub hd: u32,
    pub nh: u32,
    pub nkv: u32,
    pub wg: u32,
    pub key: KeyCarrier,
    pub val: ValCarrier,
}

impl AttnRead {
    /// The chain's carrier: f32 K and V, one workgroup of `wg` lanes a head.
    ///
    /// # Complexity
    ///
    /// `O(1)`.
    pub fn f32(hd: u32, nh: u32, nkv: u32, wg: u32) -> AttnRead {
        AttnRead {
            hd,
            nh,
            nkv,
            wg,
            key: KeyCarrier::F32,
            val: ValCarrier::F32,
        }
    }
    /// The device planes: `key` and `val` as the serving path stores them.
    ///
    /// # Complexity
    ///
    /// `O(1)`.
    pub fn with_carriers(
        hd: u32,
        nh: u32,
        nkv: u32,
        wg: u32,
        key: KeyCarrier,
        val: ValCarrier,
    ) -> AttnRead {
        AttnRead {
            hd,
            nh,
            nkv,
            wg,
            key,
            val,
        }
    }
    /// The bindings the module declares (the count `Gpu::pipeline(spv, n)` takes): `q`, the K
    /// carrier's one or two buffers, the V carrier's one or two, `out`, `scores`, `weights`,
    /// `params`.
    ///
    /// # Complexity
    ///
    /// `O(1)`.
    pub fn bindings(&self) -> u32 {
        let k = u32::from(matches!(self.key, KeyCarrier::K8 | KeyCarrier::K4)) + 1;
        let v = u32::from(matches!(self.val, ValCarrier::V8)) + 1;
        1 + k + v + 4
    }
    /// The binding slot of each buffer, in `Gpu::bind`'s order: `q`, the K words, [the K scales],
    /// the V buffer, [the V scales], `out`, `scores`, `weights`, `params`. A slot the carrier does
    /// not use carries the binding before it (the struct's doc).
    ///
    /// # Complexity
    ///
    /// `O(1)`.
    pub fn slots(&self) -> AttnReadSlots {
        let k_plane = matches!(self.key, KeyCarrier::K8 | KeyCarrier::K4);
        let v8 = matches!(self.val, ValCarrier::V8);
        let k_words = 1;
        let k_scales = k_words + u32::from(k_plane);
        let v_buf = k_scales + 1;
        let v_scales = v_buf + u32::from(v8);
        let out = v_scales + 1;
        AttnReadSlots {
            q: 0,
            k_words,
            k_scales,
            v_buf,
            v_scales,
            out,
            scores: out + 1,
            weights: out + 2,
            params: out + 3,
        }
    }
}

/// The binding slots of an [`AttnRead`] module (its `params`: `params[0] = n`, the positions
/// present; `params[1] = tmax`, the planes' position stride — unused by the f32 carrier, still
/// bound). `k_scales` equals `k_words` when the K carrier is f32 and `v_scales` equals `v_buf`
/// when the V carrier is not int8: those slots carry no binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnReadSlots {
    pub q: u32,
    /// The K rows (f32) or the K code words (u32).
    pub k_words: u32,
    /// The K scales; equal to `k_words` when the carrier is f32 (no binding).
    pub k_scales: u32,
    /// The V rows (f32, f16) or the V code words (u32).
    pub v_buf: u32,
    /// The V scales; equal to `v_buf` when the carrier is not int8.
    pub v_scales: u32,
    pub out: u32,
    pub scores: u32,
    pub weights: u32,
    pub params: u32,
}

/// **The attention read** as one dispatch `(nh, 1, 1)` — the module doc's law, a workgroup of
/// `wg` lanes a head, over the carriers of `g`. [`attn_read_bytes`] is the module as bytes;
/// [`AttnRead::slots`] the binding order; [`attn_read_params`] the params words.
///
/// # Panics
///
/// On `hd == 0`, `nh == 0`, `nkv == 0`, `nh % nkv != 0`, a `wg` that is not a power of two, an
/// int8 K plane at an `hd` not a multiple of 8, an int4 K plane at an `hd` not a multiple of 32,
/// or an int8 V plane at an `hd` not a multiple of 4.
pub fn attn_read_module(g: &AttnRead) -> Vec<u32> {
    attn_read_module_decorated(g, DEC_NO_CONTRACTION)
}

/// [`attn_read_module`] with the value of the `NoContraction` decorations given: 42, the module's,
/// or - for the control test only - 18 (`Invariant`, the item 720 kernel's first value), which gives
/// the same module word for word except those operands (`nous/tests/gpu_attn_read_exact.rs`, the
/// control on the same rows). Not a dispatch the chain wires; it exists so the control is runnable.
///
/// # Panics
///
/// As [`attn_read_module`].
#[doc(hidden)]
pub fn attn_read_module_decorated(g: &AttnRead, decoration: u32) -> Vec<u32> {
    let (hd, nh, nkv, wg) = (g.hd, g.nh, g.nkv, g.wg);
    assert!(hd > 0 && nh > 0 && nkv > 0, "hd, nh and nkv are positive");
    assert!(
        nh % nkv == 0,
        "the query heads group over the key heads: nh % nkv == 0"
    );
    assert!(
        wg >= 2 && wg & (wg - 1) == 0,
        "the workgroup is a power of two of at least 2 lanes (the max tree)"
    );
    assert!(
        !matches!(g.key, KeyCarrier::K8) || hd % 8 == 0,
        "the int8 K plane's per-8-block scales need hd % 8 == 0"
    );
    assert!(
        !matches!(g.key, KeyCarrier::K4) || hd % 32 == 0,
        "the int4 K plane's per-32-code scales need hd % 32 == 0"
    );
    assert!(
        !matches!(g.val, ValCarrier::V8) || hd % 4 == 0,
        "the int8 V plane packs 4 codes a word: hd % 4 == 0"
    );
    let mut k = Kb::new();
    let s = g.slots();
    let q = k.ssbo_f(s.q);
    let kk = match g.key {
        KeyCarrier::F32 => k.ssbo_f(s.k_words),
        KeyCarrier::K8 | KeyCarrier::K4 => k.ssbo_u(s.k_words),
    };
    let ks = match g.key {
        KeyCarrier::F32 => 0,
        KeyCarrier::K8 | KeyCarrier::K4 => k.ssbo_f(s.k_scales),
    };
    let vv = match g.val {
        ValCarrier::F32 => k.ssbo_f(s.v_buf),
        ValCarrier::F16 => k.ssbo_f16(s.v_buf),
        ValCarrier::V8 => k.ssbo_u(s.v_buf),
    };
    let vs = match g.val {
        ValCarrier::V8 => k.ssbo_f(s.v_scales),
        _ => 0,
    };
    let out = k.ssbo_f(s.out);
    let sc = k.ssbo_f64(s.scores);
    let wa = k.ssbo_f(s.weights);
    let params = k.ssbo_u(s.params);
    let key = KeySrc {
        buf: kk,
        scales: ks,
        carrier: g.key,
    };
    let val = ValSrc {
        buf: vv,
        scales: vs,
        carrier: g.val,
    };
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
    let c1 = k.cu(1);
    let tmax = k.load_u(params, c1);
    let group = k.udiv(cnh, cnkv);
    let kvh = k.udiv(h, group);
    let qb = k.imul(h, chd);
    // the key/value base of position pp, head kvh: (pp·nkv + kvh)·hd (the f32 carriers)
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
            let qv = k.load_f(q, qi);
            let qf = k.to_f64(qv);
            let kv = k.key_elem(key, pp, kvh, i, tmax, chd, cnkv, kbase, decoration);
            let kf = k.to_f64(kv);
            let pr = k.fmul64(qf, kf);
            let p = k.deco_f(decoration, pr);
            let a0 = k.load_var_f64(acc);
            let a1r = k.fadd64(a0, p);
            let a1 = k.deco_f(decoration, a1r);
            k.store_var_f64(acc, a1);
            k
        });
        let dot = k.load_var_f64(acc);
        let sr = k.fmul64(dot, scale);
        let s = k.deco_f(decoration, sr);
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

    // ── phase B2: exp(s − mx) in f64 with THE PINNED EXP ────────────────────────────────────────
    k.loop_step(tid, n, cwg, |k, pp| {
        let sidx = k.sidx(pp, cnh, h);
        let s = k.load_f64(sc, sidx);
        let dr = k.fsub64(s, mx);
        let d = k.deco_f(decoration, dr);
        let d32 = k.to_f32(d);
        let e32 = k.exp_pinned_f(d32);
        let e = k.to_f64(e32);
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
            let a1 = k.deco_f(decoration, a1r);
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
            let v = k.val_elem(val, pp, kvh, vi, tmax, chd, cnkv, vbase, decoration);
            let pr = k.fmul(a, v);
            let p = k.deco_f(decoration, pr);
            let a0 = k.load_var_f(acc);
            let a1r = k.fadd(a0, p);
            let a1 = k.deco_f(decoration, a1r);
            k.store_var(acc, a1);
            k
        });
        let o = k.load_var_f(acc);
        let oidx = k.iadd(qb, vi);
        k.store_f(out, oidx, o);
    });

    k.finish(wg)
}

/// [`attn_read_module`] as bytes.
///
/// # Panics
///
/// As [`attn_read_module`].
pub fn attn_read_bytes(g: &AttnRead) -> Vec<u8> {
    bytes(attn_read_module(g))
}

/// The chain's carrier (f32 K and V) at the Bonsai attention shape — the item 720 entry, kept.
///
/// # Panics
///
/// As [`attn_read_module`].
pub fn attn_read_exact_module(hd: u32, nh: u32, nkv: u32, wg: u32) -> Vec<u32> {
    attn_read_module(&AttnRead::f32(hd, nh, nkv, wg))
}

/// [`attn_read_exact_module`] as bytes.
///
/// # Panics
///
/// As [`attn_read_module`].
pub fn attn_read_exact_bytes(hd: u32, nh: u32, nkv: u32, wg: u32) -> Vec<u8> {
    bytes(attn_read_exact_module(hd, nh, nkv, wg))
}

/// [`attn_read_exact_module`] at another decoration: 18 (`Invariant`) for the control test, which
/// shows that fed the device's own exp values the host's arithmetic does not reproduce the
/// device's output under it. Not a dispatch the chain wires.
///
/// # Panics
///
/// As [`attn_read_module`].
#[doc(hidden)]
pub fn attn_read_exact_module_decorated(
    decoration: u32,
    hd: u32,
    nh: u32,
    nkv: u32,
    wg: u32,
) -> Vec<u32> {
    attn_read_module_decorated(&AttnRead::f32(hd, nh, nkv, wg), decoration)
}

/// [`attn_read_exact_module_decorated`] as bytes.
///
/// # Panics
///
/// As [`attn_read_module`].
#[doc(hidden)]
pub fn attn_read_exact_bytes_decorated(
    decoration: u32,
    hd: u32,
    nh: u32,
    nkv: u32,
    wg: u32,
) -> Vec<u8> {
    bytes(attn_read_exact_module_decorated(
        decoration, hd, nh, nkv, wg,
    ))
}

/// The scratch the module writes beside its output: `scores` is `n·nh` f64 and `weights` `n·nh`
/// f32 (one pair per chain, reused by every layer and row; the dispatches are ordered), in bytes.
///
/// # Complexity
///
/// `O(1)`.
pub fn attn_read_scratch(n: usize, nh: usize) -> (usize, usize) {
    (n * nh * 8, n * nh * 4)
}

/// [`attn_read_scratch`] (the item 720 name).
///
/// # Complexity
///
/// `O(1)`.
pub fn attn_read_exact_scratch(n: usize, nh: usize) -> (usize, usize) {
    attn_read_scratch(n, nh)
}

/// The params words: `params[0] = n` (the positions present), `params[1] = tmax` (the planes'
/// position stride; any value for the f32 carrier).
///
/// # Complexity
///
/// `O(1)`.
pub fn attn_read_params(n: u32, tmax: u32) -> [u32; 2] {
    [n, tmax]
}

/// The dispatch of the read: `(nh, 1)` workgroups.
///
/// # Complexity
///
/// `O(1)`.
pub fn attn_read_groups(g: &AttnRead) -> (u32, u32) {
    (g.nh, 1)
}

impl Kb {
    /// Decorate a float result with `decoration` (the diagnostic kernels' A/B: `Invariant`, 18,
    /// against `NoContraction`, 42, on the same three operations).
    fn deco_f(&mut self, decoration: u32, res: u32) -> u32 {
        self.deco(&[OP_DECORATE, res, decoration]);
        res
    }
}

/// The K carrier's buffers as the module reads them.
#[derive(Clone, Copy)]
struct KeySrc {
    buf: u32,
    scales: u32,
    carrier: KeyCarrier,
}

/// The V carrier's buffers as the module reads them.
#[derive(Clone, Copy)]
struct ValSrc {
    buf: u32,
    scales: u32,
    carrier: ValCarrier,
}

/// The f64 side of [`Kb`]: the double type, its storage buffer, its arithmetic (every product and
/// sum decorated `NoContraction`, the host's separate roundings), the f32 ↔ f64 conversions. The
/// two f64 pointer types (the storage-buffer element, the shared element) are singletons, stashed
/// in the u32-constant cache's sentinel slots as `sint_ty`'s type is (`u32::MAX - 1` and
/// `u32::MAX - 2`; no constant of those values is ever requested). No library instruction is
/// emitted on f64 here — the `exp` is [`Kb::exp_pinned_f`]; the one `OpExtInst` the module carries
/// is the maxima's `FMax`.
impl Kb {
    /// `pp·stride + base` (a position's index into a position-major buffer).
    fn sidx(&mut self, pp: u32, stride: u32, base: u32) -> u32 {
        let p = self.imul(pp, stride);
        self.iadd(p, base)
    }
    fn kbase(&mut self, pp: u32, stride: u32, base: u32) -> u32 {
        self.sidx(pp, stride, base)
    }
    /// The K element `(pp, kvh, i)` as f32, by the carrier: the f32 row at `base + i`, or the
    /// plane's code decoded by ONE rounded multiply with its stored scale. `kbase` is the f32
    /// row's base (unused by a plane).
    #[allow(
        clippy::too_many_arguments,
        reason = "the carrier's geometry is the call"
    )]
    fn key_elem(
        &mut self,
        src: KeySrc,
        pp: u32,
        kvh: u32,
        i: u32,
        tmax: u32,
        chd: u32,
        _cnkv: u32,
        kbase: u32,
        decoration: u32,
    ) -> u32 {
        match src.carrier {
            KeyCarrier::F32 => {
                let idx = self.iadd(kbase, i);
                self.load_f(src.buf, idx)
            }
            KeyCarrier::K8 => {
                // the word of codes 4w..4w+3 at kcq[(kvh·(hd/4) + w)·tmax + pp]
                let c4 = self.cu(4);
                let w = self.udiv(i, c4);
                let sub = self.umod(i, c4);
                let words_per_head = self.udiv(chd, c4);
                let kw = self.imul(kvh, words_per_head);
                let row = self.iadd(kw, w);
                let rt = self.imul(row, tmax);
                let idx = self.iadd(rt, pp);
                let word = self.load_u(src.buf, idx);
                let code = self.int8_lane_f(word, sub);
                // the per-8-block scale: sk[((kvh·NB) + i/8)·tmax + pp]
                let c8 = self.cu(8);
                let nb = self.udiv(chd, c8);
                let b = self.udiv(i, c8);
                let kb = self.imul(kvh, nb);
                let sb = self.iadd(kb, b);
                let st = self.imul(sb, tmax);
                let sidx = self.iadd(st, pp);
                let sc = self.load_f(src.scales, sidx);
                let p = self.fmul(code, sc);
                self.deco_f(decoration, p)
            }
            KeyCarrier::K4 => {
                let c8 = self.cu(8);
                let w = self.udiv(i, c8);
                let words_per_head = self.udiv(chd, c8);
                let kw = self.imul(kvh, words_per_head);
                let row = self.iadd(kw, w);
                let rt = self.imul(row, tmax);
                let idx = self.iadd(rt, pp);
                let word = self.load_u(src.buf, idx);
                let code = self.int4_lane_f(word, i);
                // the per-32-code scale: sk[(kvh·tmax + pp)·G + i/32]
                let c32 = self.cu(crate::engine::attn::i8::I4_GROUP as u32);
                let groups = self.udiv(chd, c32);
                let g = self.udiv(i, c32);
                let kt = self.imul(kvh, tmax);
                let srow = self.iadd(kt, pp);
                let sg = self.imul(srow, groups);
                let sidx = self.iadd(sg, g);
                let sc = self.load_f(src.scales, sidx);
                let p = self.fmul(code, sc);
                self.deco_f(decoration, p)
            }
        }
    }
    /// Code `i` of the int4 word (8 codes, `i4_nibble_slot`): code `j = i % 8` of the word sits
    /// in byte `j % 4`, nibble `j / 4` (the low nibble for `j < 4`), sign-extended `(nib ^ 8) − 8`,
    /// as f32 — every index formed on the device's values, never on the builder's ids.
    fn int4_lane_f(&mut self, word: u32, i: u32) -> u32 {
        let u = self.uint;
        let c8 = self.cu(8);
        let c4 = self.cu(4);
        let j = self.umod(i, c8);
        let byte = self.umod(i, c4);
        let half = self.udiv(j, c4);
        let byte8 = self.imul(byte, c8);
        let half4 = self.imul(half, c4);
        let sh = self.iadd(byte8, half4);
        let sd = self.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[word, sh]);
        let c15 = self.cu(0xF);
        let nib = self.e(OP_BITWISE_AND, u, &[sd, c15]);
        let xr = self.e(OP_BITWISE_XOR, u, &[nib, c8]);
        let sb = self.e(OP_ISUB, u, &[xr, c8]);
        let sint = self.sint_ty();
        let si = self.e(OP_BITCAST, sint, &[sb]);
        let f = self.float;
        self.e(OP_CONVERT_S_TO_F, f, &[si])
    }
    /// The V element `(pp, kvh, i)` as f32, by the carrier (as [`Self::key_elem`], plus the exact
    /// f16 conversion).
    #[allow(
        clippy::too_many_arguments,
        reason = "the carrier's geometry is the call"
    )]
    fn val_elem(
        &mut self,
        src: ValSrc,
        pp: u32,
        kvh: u32,
        i: u32,
        tmax: u32,
        chd: u32,
        _cnkv: u32,
        vbase: u32,
        decoration: u32,
    ) -> u32 {
        match src.carrier {
            ValCarrier::F32 => {
                let idx = self.iadd(vbase, i);
                self.load_f(src.buf, idx)
            }
            ValCarrier::F16 => {
                let kt = self.imul(kvh, tmax);
                let row = self.iadd(kt, pp);
                let ri = self.imul(row, chd);
                let idx = self.iadd(ri, i);
                self.load_f16(src.buf, idx)
            }
            ValCarrier::V8 => {
                let c4 = self.cu(4);
                let w = self.udiv(i, c4);
                let sub = self.umod(i, c4);
                let chd4 = self.udiv(chd, c4);
                let kt = self.imul(kvh, tmax);
                let row = self.iadd(kt, pp);
                let rw = self.imul(row, chd4);
                let idx = self.iadd(rw, w);
                let word = self.load_u(src.buf, idx);
                let code = self.int8_lane_f(word, sub);
                let sidx = row;
                let sc = self.load_f(src.scales, sidx);
                let p = self.fmul(code, sc);
                self.deco_f(decoration, p)
            }
        }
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

/// DIAGNOSTIC kernel: `out[0] = Σ_{pp<n} a_pp · v_pp` in f32 in key order, the read's phase C
/// with its `NoContraction` multiply and add — the probe that tells whether a device contracts
/// them anyway. Bindings: 0 = `a` (f32, `n`), 1 = `v` (f32, `n`), 2 = `params` (`params[0] = n`),
/// 3 = `out` (f32, 1). One workgroup, lane 0.
pub fn accum_probe_module() -> Vec<u32> {
    let mut k = Kb::new();
    let a = k.ssbo_f(0);
    let v = k.ssbo_f(1);
    let params = k.ssbo_u(2);
    let out = k.ssbo_f(3);
    let c0 = k.cu(0);
    let n = k.load_u(params, c0);
    let acc = k.fvar_f();
    let fz = k.cf_bits(0x0000_0000);
    k.store_var(acc, fz);
    k.loop_u(c0, n, |mut k, pp| {
        let av = k.load_f(a, pp);
        let vv = k.load_f(v, pp);
        let pr = k.fmul(av, vv);
        let p = k.no_contract(pr);
        let a0 = k.load_var_f(acc);
        let a1r = k.fadd(a0, p);
        let a1 = k.no_contract(a1r);
        k.store_var(acc, a1);
        k
    });
    let s = k.load_var_f(acc);
    k.store_f(out, c0, s);
    k.finish(1)
}

/// DIAGNOSTIC kernel — does the device honor `NoContraction`? f32: `out[0] = a·b + c` with the
/// multiply and the add each decorated `NoContraction` (the separate roundings), `out[1] =
/// GLSL.std.450 `Fma`(a, b, c)` (the one rounding), `out[2] = z + M` with `z = x·LOG2E` decorated
/// (`out[3] = z`). f64 (the read's score dot): `out64[0] = A·B + C` decorated, `out64[1] =
/// `Fma`(A, B, C)`; `out[4] = x_sub·2^100` (denormal inputs: read, or flushed to zero on read);
/// `out[5] = (x·LOG2E + M) − M` with every product and sum `NoContraction` (the exact
/// round-to-nearest-even of the product if the device keeps the roundings, the product if it
/// simplifies); `out[6]` the same three operations decorated `Invariant` (18), the item 720
/// constant, for the A/B. Bindings: 0 = `in` (f32: a, b, c, x), 1 = `out` (f32, 7), 2 = `in64`
/// (f64: A, B, C), 3 = `out64` (f64, 2). One workgroup.
pub fn contract_probe_module() -> Vec<u32> {
    let mut k = Kb::new();
    let src = k.ssbo_f(0);
    let dst = k.ssbo_f(1);
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let c2 = k.cu(2);
    let c3 = k.cu(3);
    let a = k.load_f(src, c0);
    let b = k.load_f(src, c1);
    let c = k.load_f(src, c2);
    let x = k.load_f(src, c3);
    let pr = k.fmul(a, b);
    let p = k.no_contract(pr);
    let yr = k.fadd(p, c);
    let y = k.no_contract(yr);
    k.store_f(dst, c0, y);
    let f = k.fma(a, b, c);
    k.store_f(dst, c1, f);
    let log2e = k.cf_bits(super::exp_pinned::EXP_LOG2E);
    let zr = k.fmul(x, log2e);
    let z = k.no_contract(zr);
    let m = k.cf_bits(0x4b40_0000);
    let tr = k.fadd(z, m);
    let t = k.no_contract(tr);
    k.store_f(dst, c2, t);
    k.store_f(dst, c3, z);
    let src64 = k.ssbo_f64(2);
    let dst64 = k.ssbo_f64(3);
    let ca = k.load_f64(src64, c0);
    let cb = k.load_f64(src64, c1);
    let cc = k.load_f64(src64, c2);
    let p64r = k.fmul64(ca, cb);
    let p64 = k.no_contract(p64r);
    let y64r = k.fadd64(p64, cc);
    let y64 = k.no_contract(y64r);
    k.store_f64(dst64, c0, y64);
    let d = k.double_ty();
    let g = k.glsl;
    let f64 = k.e(OP_EXT_INST, d, &[g, GLSL_FMA, ca, cb, cc]);
    k.store_f64(dst64, c1, f64);
    // out[4] = x_sub · 2^100 with x_sub the smallest subnormal (bits 1): 2^-49 if denormal INPUTS
    // are read, 0 if they are flushed to zero on read (DAZ)
    let one = f32::from_bits(1).to_bits();
    let xsub = k.cf_bits(one);
    let big = k.cf_bits(103u32 << 23);
    let dz = k.fmul(xsub, big);
    let c4 = k.cu(4);
    k.store_f(dst, c4, dz);
    // out[5] = (z + M) − M with z = x·LOG2E, every product and sum NoContraction: the exact
    // round-to-nearest-even of z if the device keeps the two roundings, z itself if it simplifies
    let zr = k.fmul(x, log2e);
    let zp = k.no_contract(zr);
    let tr = k.fadd(zp, m);
    let tp = k.no_contract(tr);
    let nr = k.fsub(tp, m);
    let np = k.no_contract(nr);
    let c5 = k.cu(5);
    k.store_f(dst, c5, np);
    // out[6] = the same (z + M) − M with the three operations decorated INVARIANT (18) — the
    // decoration the item 720 kernel carried under the name NoContraction: the A/B in one kernel
    let zi = k.fmul(x, log2e);
    let zi = k.deco_f(18, zi);
    let ti = k.fadd(zi, m);
    let ti = k.deco_f(18, ti);
    let ni = k.fsub(ti, m);
    let ni = k.deco_f(18, ni);
    let c6 = k.cu(6);
    k.store_f(dst, c6, ni);
    k.finish(1)
}

/// [`contract_probe_module`] as bytes.
pub fn contract_probe_bytes() -> Vec<u8> {
    bytes(contract_probe_module())
}

/// [`accum_probe_module`] as bytes.
pub fn accum_probe_bytes() -> Vec<u8> {
    bytes(accum_probe_module())
}

// ── the host side: the twin and the carriers' decodes ──────────────────────────────────────────

/// **The host twin**: the chain's `host_attention` (omniguous PR 113 `0c16b3b7` / PR 115
/// `bee8c5a8`) with THE PIN — the one line the chain changes: `(s − mx).exp()` is
/// `f64::from(exp_pinned((s − mx) as f32))`. Scores in f64 in `i` order, a global max, the pinned
/// exp, the global sum in f64 in key order, the weights cast to f32, the output in f32 in key
/// order, heads sequential (the chain's rayon split is over heads and changes no head's
/// arithmetic). `kv_k`/`kv_v` are position-major `[(pp·nkv + kvh)·hd + i]`, `pos + 1` rows.
/// Every operation is the chain's but the exp line: the products and sums of the score and of
/// the output are rounded on their own, as `host_attention` rounds them.
///
/// # Panics
///
/// On a `q` shorter than `nh·hd` or K/V shorter than `(pos + 1)·nkv·hd`.
pub fn attn_read_host(
    kv_k: &[f32],
    kv_v: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
) -> Vec<f32> {
    let scale = 1.0 / (hd as f64).sqrt();
    let group = nh / nkv;
    let n = pos + 1;
    assert!(q.len() >= nh * hd, "the query row is nh·hd");
    assert!(
        kv_k.len() >= n * nkv * hd && kv_v.len() >= n * nkv * hd,
        "the K/V rows cover pos + 1"
    );
    let mut out = vec![0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let oh = &mut out[h * hd..(h + 1) * hd];
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0f64; n];
        let mut mx = -1.0e30f64;
        for (pp, sc) in scores.iter_mut().enumerate() {
            let kp = &kv_k[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let s = (0..hd)
                .map(|i| f64::from(qh[i]) * f64::from(kp[i]))
                .sum::<f64>()
                * scale;
            *sc = s;
            mx = mx.max(s);
        }
        let ex: Vec<f64> = scores
            .iter()
            .map(|s| f64::from(exp_pinned((s - mx) as f32)))
            .collect();
        let z: f64 = ex.iter().sum();
        for (pp, &ee) in ex.iter().enumerate() {
            let vp = &kv_v[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let a = (ee / z) as f32;
            for i in 0..hd {
                oh[i] += a * vp[i];
            }
        }
    }
    out
}

/// The int8 code of byte `sub` of `word` (0..3), sign-extended.
fn int8_lane(word: u32, sub: u32) -> i8 {
    ((word >> (8 * sub)) & 0xff) as u8 as i8
}

/// The int8 K plane's position `pp` of kv head `kvh` decoded: `k_i = f32(code_i)·sk_b` — the
/// kernel's [`Kb::key_elem`] on the host, element for element. `kcq[(kvh·(hd/4) + w)·tmax + pp]`,
/// `sk[((kvh·NB) + b)·tmax + pp]`.
///
/// # Complexity
///
/// `O(hd)` time, `O(hd)` space.
pub fn k8_plane_row(
    kcq: &[u32],
    sk: &[f32],
    tmax: usize,
    kvh: usize,
    hd: usize,
    pp: usize,
) -> Vec<f32> {
    let nb = hd / 8;
    (0..hd)
        .map(|i| {
            let w = i / 4;
            let word = kcq[(kvh * (hd / 4) + w) * tmax + pp];
            let code = f32::from(int8_lane(word, (i % 4) as u32));
            let sc = sk[((kvh * nb) + i / 8) * tmax + pp];
            code * sc
        })
        .collect()
}

/// The int4 K plane's position `pp` of kv head `kvh` decoded: `k_i = f32(sign4(nib_i))·sk_g` —
/// the kernel's decode on the host. `kcq[(kvh·(hd/8) + w)·tmax + pp]` in `i4_nibble_slot` order,
/// `sk[(kvh·tmax + pp)·G + g]`, `G = hd/32`.
///
/// # Complexity
///
/// `O(hd)` time, `O(hd)` space.
pub fn k4_plane_row(
    kcq: &[u32],
    sk: &[f32],
    tmax: usize,
    kvh: usize,
    hd: usize,
    pp: usize,
) -> Vec<f32> {
    use crate::engine::attn::i8::{i4_nibble_slot, sign4, I4_GROUP};
    let groups = hd / I4_GROUP;
    (0..hd)
        .map(|i| {
            let w = i / 8;
            let word = kcq[(kvh * (hd / 8) + w) * tmax + pp];
            let (_, shift) = i4_nibble_slot(i % 8);
            let nib = ((word >> (8 * (i % 4) as u32 + u32::from(shift))) & 0xF) as u8;
            let sc = sk[(kvh * tmax + pp) * groups + i / I4_GROUP];
            f32::from(sign4(nib)) * sc
        })
        .collect()
}

/// The f16 V plane's position `pp` of kv head `kvh` decoded exactly: `vc[(kvh·tmax + pp)·hd + i]`.
///
/// # Complexity
///
/// `O(hd)` time, `O(hd)` space.
pub fn v16_plane_row(vc: &[u16], tmax: usize, kvh: usize, hd: usize, pp: usize) -> Vec<f32> {
    use crate::engine::attn::f32_core::f16_to_f32;
    (0..hd)
        .map(|i| f32::from_bits(f16_to_f32(vc[(kvh * tmax + pp) * hd + i]).to_bits()))
        .collect()
}

/// The int8 V plane's position `pp` of kv head `kvh` decoded: `v_i = f32(code_i)·vsc` — the
/// kernel's [`Kb::val_elem`] on the host. `Vq[(kvh·tmax + pp)·(hd/4) + w]`, `vsc[kvh·tmax + pp]`.
///
/// # Complexity
///
/// `O(hd)` time, `O(hd)` space.
pub fn v8_plane_row(
    vq: &[u32],
    vsc: &[f32],
    tmax: usize,
    kvh: usize,
    hd: usize,
    pp: usize,
) -> Vec<f32> {
    let sc = vsc[kvh * tmax + pp];
    (0..hd)
        .map(|i| {
            let w = i / 4;
            let word = vq[(kvh * tmax + pp) * (hd / 4) + w];
            f32::from(int8_lane(word, (i % 4) as u32)) * sc
        })
        .collect()
}

/// The int8 code of one value against a scale — the plane writer's `int8_code` law
/// (`glue::fused_rope_kv`, `Kb::int8_code`): `q = v/s`, `q + (q > 0 ? 1/2 : −1/2)` (half away
/// from zero), clamped to `[-127, 127]`, truncated to the integer.
fn int8_code(v: f32, scale: f32) -> i8 {
    let q = v / scale;
    let qa = q + if q > 0.0 { 0.5 } else { -0.5 };
    qa.clamp(-127.0, 127.0) as i8
}

/// One f32 K row packed as the device int8 K plane stores it (`fused_rope_kv`'s blockwise arm):
/// per 8-block `amax = max(|k_j|, 1e-12)`, the scale `amax·(1/127)` (one rounded multiply with
/// `0x3c01_0204`), the codes by [`int8_code`]. Returns `hd` codes and `hd/8` scales.
///
/// # Panics
///
/// On `hd % 8 != 0`.
///
/// # Complexity
///
/// `O(hd)` time and space.
pub fn pack_k8_row(k: &[f32]) -> (Vec<i8>, Vec<f32>) {
    assert!(
        k.len() % 8 == 0,
        "the int8 K plane's per-8-block scales need hd % 8 == 0"
    );
    let inv127 = f32::from_bits(INV127);
    let floor = f32::from_bits(ABSMAX_FLOOR);
    let mut codes = vec![0i8; k.len()];
    let mut scales = Vec::with_capacity(k.len() / 8);
    for (b, blk) in k.chunks_exact(8).enumerate() {
        let amax = blk.iter().fold(floor, |a, &v| a.max(v.abs()));
        let sc = amax * inv127;
        scales.push(sc);
        for (j, &v) in blk.iter().enumerate() {
            codes[b * 8 + j] = int8_code(v, sc);
        }
    }
    (codes, scales)
}

/// One f32 V row packed as the device int8 V plane stores it: one absmax scale `max(|v|,
/// 1e-12)·(1/127)` for the row, the codes by [`int8_code`].
///
/// # Complexity
///
/// `O(hd)` time and space.
pub fn pack_v8_row(v: &[f32]) -> (Vec<i8>, f32) {
    let inv127 = f32::from_bits(INV127);
    let floor = f32::from_bits(ABSMAX_FLOOR);
    let amax = v.iter().fold(floor, |a, &x| a.max(x.abs()));
    let sc = amax * inv127;
    (v.iter().map(|&x| int8_code(x, sc)).collect(), sc)
}

/// One f32 K row packed as the device int4 K plane stores it (the CPU `quantise_row_i4`'s law on
/// the f32 values, the writer's `i4_scales_shared`/`int4_code`): per 32-code group `scale =
/// max|k|/7` (the unit scale where that is not positive and finite), the codes
/// `clamp(rne(k/scale), −8, 7)` two to a byte in `i4_nibble_slot` order. Returns `hd/2` bytes and
/// `hd/32` scales.
///
/// # Panics
///
/// On `hd % 32 != 0`.
///
/// # Complexity
///
/// `O(hd)` time and space.
pub fn pack_k4_row(k: &[f32]) -> (Vec<u8>, Vec<f32>) {
    use crate::engine::attn::i8::{i4_nibble_slot, CODE_MAX_I4, CODE_MIN_I4, I4_GROUP};
    let hd = k.len();
    assert!(
        hd % I4_GROUP == 0,
        "the int4 K plane's per-32-code scales need hd % 32 == 0"
    );
    let mut packed = vec![0u8; hd / 2];
    let mut scales = Vec::with_capacity(hd / I4_GROUP);
    for (g, grp) in k.chunks_exact(I4_GROUP).enumerate() {
        let max = grp.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let mut sc = if max <= 0.0 { 1.0 } else { max / 7.0 };
        if !(sc > 0.0 && sc.is_finite()) {
            sc = 1.0;
        }
        scales.push(sc);
        for (j, &x) in grp.iter().enumerate() {
            let i = g * I4_GROUP + j;
            let q = (x / sc).round_ties_even() as i32;
            let code = q.clamp(CODE_MIN_I4, CODE_MAX_I4);
            let nib = (code & 0xF) as u8;
            let (at, shift) = i4_nibble_slot(i);
            packed[at] |= nib << shift;
        }
    }
    (packed, scales)
}

/// One f32 V row rounded to binary16 as the device f16 V plane stores it (`vc[(kvh·tmax +
/// pp)·hd + i]`, the writer's `OpFConvert` f32 → f16, round to nearest even); `None` where the
/// value is not finite or rounds above the largest half — the carrier refuses it, so the pack
/// panics with the row's index.
///
/// # Panics
///
/// On a non-finite value or one that rounds above 65504.
///
/// # Complexity
///
/// `O(hd)` time and space.
pub fn pack_v16_row(v: &[f32]) -> Vec<u16> {
    let mut out = Vec::with_capacity(v.len());
    for (i, &x) in v.iter().enumerate() {
        match crate::engine::attn::f32_core::f32_to_f16_bits(crate::engine::F32::from_bits(
            x.to_bits(),
        )) {
            Some(h) => out.push(h),
            None => panic!("the V value at {i} ({x:e}) is not a binary16 word the plane stores"),
        }
    }
    out
}

/// `hd/2` bytes as the plane's little-endian words (4 bytes a word).
///
/// # Panics
///
/// On a length not a multiple of 4.
///
/// # Complexity
///
/// `O(len)` time and space.
pub fn plane_words_of(bytes: &[u8]) -> Vec<u32> {
    assert!(bytes.len() % 4 == 0, "the plane's words are 4 bytes");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// `hd` int8 codes as the plane's words (4 codes a word, the first code in the low byte).
///
/// # Panics
///
/// On a length not a multiple of 4.
///
/// # Complexity
///
/// `O(len)` time and space.
pub fn plane_words_of_i8(codes: &[i8]) -> Vec<u32> {
    assert!(codes.len() % 4 == 0, "the plane's words are 4 codes");
    codes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every carrier's module walks and carries the Float64 capability at the Bonsai attention
    /// shape (48 heads over 16 key heads, head_dim 128) and at the capture's (24/4 × 256).
    #[test]
    fn attn_read_module_walks_with_float64() {
        for key in [KeyCarrier::F32, KeyCarrier::K8, KeyCarrier::K4] {
            for val in [ValCarrier::F32, ValCarrier::F16, ValCarrier::V8] {
                let g = AttnRead::with_carriers(128, 48, 16, 256, key, val);
                let m = attn_read_module(&g);
                assert_eq!(m[0], SPV_MAGIC, "{key:?}/{val:?}");
                assert_eq!(m[1], SPV_VERSION_1_3, "{key:?}/{val:?}");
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
                    g.bindings(),
                    7 + u32::from(key != KeyCarrier::F32) + u32::from(val == ValCarrier::V8)
                );
                let s = g.slots();
                let k_plane = u32::from(key != KeyCarrier::F32);
                let v8 = u32::from(val == ValCarrier::V8);
                let want = AttnReadSlots {
                    q: 0,
                    k_words: 1,
                    k_scales: 1 + k_plane,
                    v_buf: 2 + k_plane,
                    v_scales: 2 + k_plane + v8,
                    out: 3 + k_plane + v8,
                    scores: 4 + k_plane + v8,
                    weights: 5 + k_plane + v8,
                    params: 6 + k_plane + v8,
                };
                assert_eq!(s, want, "{key:?}/{val:?}");
                assert_eq!(s.params + 1, g.bindings(), "the params binding is the last");
                let used: Vec<u32> = [
                    s.q, s.k_words, s.v_buf, s.out, s.scores, s.weights, s.params,
                ]
                .into_iter()
                .chain((key != KeyCarrier::F32).then_some(s.k_scales))
                .chain((v8 == 1).then_some(s.v_scales))
                .collect();
                let mut distinct = used.clone();
                distinct.sort_unstable();
                distinct.dedup();
                assert_eq!(
                    distinct.len(),
                    used.len(),
                    "{key:?}/{val:?}: two buffers share a binding: {used:?}"
                );
            }
        }
        let m = attn_read_exact_module(256, 24, 4, 256);
        assert_eq!(m[0], SPV_MAGIC);
        assert_eq!(
            attn_read_exact_scratch(2062, 48),
            (2062 * 48 * 8, 2062 * 48 * 4)
        );
        assert_eq!(attn_read_params(8, 2048), [8, 2048]);
    }

    /// THE MODULE HAS NO TRANSCENDENTAL: the only `OpExtInst` is the maxima's `FMax` — no `Exp`,
    /// no `Fma`; every float multiply, add and difference in the module is `NoContraction`
    /// (Decoration 42, never 18).
    #[test]
    fn the_read_module_calls_no_library_but_fmax() {
        for key in [KeyCarrier::F32, KeyCarrier::K8, KeyCarrier::K4] {
            for val in [ValCarrier::F32, ValCarrier::F16, ValCarrier::V8] {
                let g = AttnRead::with_carriers(128, 48, 16, 256, key, val);
                let m = attn_read_module(&g);
                let calls = ext_inst_calls(&m);
                assert!(
                    !calls.is_empty() && calls.iter().all(|&c| c == GLSL_FMAX),
                    "{key:?}/{val:?}: {calls:?}"
                );
                let counts = opcode_counts(&m, &[OP_FMUL, OP_FADD, OP_FSUB, OP_EXT_INST]);
                let (mul, add, sub) = (counts[0].1, counts[1].1, counts[2].1);
                assert_eq!(counts[3].1, calls.len());
                let mut no_contract = 0usize;
                let mut j = 5;
                while j < m.len() {
                    let wc = (m[j] >> 16) as usize;
                    if (m[j] & 0xffff) == OP_DECORATE && m[j + 2] == DEC_NO_CONTRACTION {
                        no_contract += 1;
                    }
                    j += wc;
                }
                assert_eq!(
                    no_contract,
                    mul + add + sub,
                    "{key:?}/{val:?}: every float product, sum and difference is NoContraction ({mul} mul, {add} add, {sub} sub)"
                );
                let mut inv18 = 0usize;
                let mut j = 5;
                while j < m.len() {
                    let wc = (m[j] >> 16) as usize;
                    if (m[j] & 0xffff) == OP_DECORATE && m[j + 2] == 18 {
                        inv18 += 1;
                    }
                    j += wc;
                }
                assert_eq!(
                    inv18, 0,
                    "{key:?}/{val:?}: no Invariant decoration (NoContraction is 42)"
                );
            }
        }
    }

    /// Writes the capture-shape modules to `ITEM723_SPV_OUT` when set, for `spirv-val` off-tree;
    /// and the f32 carrier's at Decoration 42 and 18 to `ITEM720_SPV_OUT` when set, for the
    /// decoration read of `evidence/item720/dec42/spv_decorations.py`.
    #[test]
    fn attn_read_module_dump() {
        if let Ok(dir) = std::env::var("ITEM723_SPV_OUT") {
            std::fs::create_dir_all(&dir).expect("the dump directory");
            for (key, val) in [
                (KeyCarrier::F32, ValCarrier::F32),
                (KeyCarrier::K8, ValCarrier::V8),
                (KeyCarrier::K4, ValCarrier::F16),
            ] {
                let name = format!("{dir}/attn_read_{key:?}_{val:?}.spv");
                std::fs::write(
                    &name,
                    attn_read_bytes(&AttnRead::with_carriers(256, 24, 4, 256, key, val)),
                )
                .expect("write the module");
                println!("wrote {name}");
            }
        }
        if let Ok(dir) = std::env::var("ITEM720_SPV_OUT") {
            std::fs::create_dir_all(&dir).expect("the dump directory");
            let g = AttnRead::f32(256, 24, 4, 256);
            // 42, the law's pin; 18, `Invariant`, the control's dial (the item 720 kernel's first
            // value under the name `NoContraction`).
            for dec in [DEC_NO_CONTRACTION, 18] {
                let name = format!("{dir}/attn_read_exact-dec{dec}.spv");
                std::fs::write(&name, bytes(attn_read_module_decorated(&g, dec)))
                    .expect("write the module");
                println!("wrote {name}");
            }
        }
    }

    #[test]
    fn accum_probe_module_dump() {
        if let Ok(dir) = std::env::var("ITEM723_SPV_OUT") {
            std::fs::create_dir_all(&dir).expect("the dump directory");
            let name = format!("{dir}/accum_probe.spv");
            std::fs::write(&name, bytes(accum_probe_module())).expect("write the module");
            println!("wrote {name}");
        }
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn attn_read_refuses_a_strange_workgroup() {
        let _ = attn_read_exact_module(128, 48, 16, 100);
    }

    /// The int8 K plane's pack and decode are inverses up to the carrier's quantisation, and the
    /// decode is one multiply: `decode(pack(k))` is `f32(code)·scale` with `|k − decoded| ≤ s/2`.
    #[test]
    fn the_int8_plane_round_trips_within_half_a_scale() {
        let k: Vec<f32> = (0..256)
            .map(|i| ((i * 7919) % 1000) as f32 / 250.0 - 2.0)
            .collect();
        let (codes, scales) = pack_k8_row(&k);
        let kcq = plane_words_of_i8(&codes);
        let row = k8_plane_row(&kcq, &scales, 1, 0, 256, 0);
        for (i, (&x, &d)) in k.iter().zip(&row).enumerate() {
            let s = scales[i / 8];
            assert!(
                (x - d).abs() <= s * 0.5 + 1e-9,
                "element {i}: {x} vs {d} (scale {s})"
            );
        }
        let (vcodes, vsc) = pack_v8_row(&k);
        let vq = plane_words_of_i8(&vcodes);
        let vrow = v8_plane_row(&vq, &[vsc], 1, 0, 256, 0);
        for (i, (&x, &d)) in k.iter().zip(&vrow).enumerate() {
            assert!((x - d).abs() <= vsc * 0.5 + 1e-9, "element {i}: {x} vs {d}");
        }
    }

    /// The int4 K plane's pack and decode round-trip within half a scale, and the nibble order is
    /// `i4_nibble_slot`'s (the CPU `quantise_row_i4`'s).
    #[test]
    fn the_int4_plane_round_trips_within_half_a_scale() {
        let k: Vec<f32> = (0..256)
            .map(|i| ((i * 104729) % 997) as f32 / 300.0 - 1.6)
            .collect();
        let (packed, scales) = pack_k4_row(&k);
        let kcq = plane_words_of(&packed);
        let row = k4_plane_row(&kcq, &scales, 1, 0, 256, 0);
        for (i, (&x, &d)) in k.iter().zip(&row).enumerate() {
            let s = scales[i / 32];
            assert!(
                (x - d).abs() <= s * 0.5 + 1e-9,
                "element {i}: {x} vs {d} (scale {s})"
            );
        }
    }

    /// The host twin's pin: it is the chain's `host_attention` with the one line changed, so it
    /// differs from the libm form by the exp class only (here on a small synthetic row: the
    /// outputs are within `2^-20` relative).
    #[test]
    fn the_host_twin_is_the_chain_read_with_the_pin() {
        let (nh, nkv, hd, n) = (4usize, 2usize, 32usize, 37usize);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 33) as f32 / 2_147_483_648.0) - 1.0
        };
        let q: Vec<f32> = (0..nh * hd).map(|_| next()).collect();
        let kv_k: Vec<f32> = (0..n * nkv * hd).map(|_| next()).collect();
        let kv_v: Vec<f32> = (0..n * nkv * hd).map(|_| next()).collect();
        let got = attn_read_host(&kv_k, &kv_v, &q, nh, nkv, hd, n - 1);
        // the libm form, verbatim
        let scale = 1.0 / (hd as f64).sqrt();
        let mut want = vec![0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores = vec![0f64; n];
            for (pp, sc) in scores.iter_mut().enumerate() {
                let kp = &kv_k[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
                *sc = (0..hd)
                    .map(|i| f64::from(qh[i]) * f64::from(kp[i]))
                    .sum::<f64>()
                    * scale;
            }
            let mx = scores.iter().cloned().fold(-1.0e30, f64::max);
            let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for (pp, &ee) in ex.iter().enumerate() {
                let a = (ee / z) as f32;
                for i in 0..hd {
                    want[h * hd + i] += a * kv_v[(pp * nkv + kvh) * hd + i];
                }
            }
        }
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 2e-6 * w.abs().max(1.0), "{g:e} vs {w:e}");
        }
    }
}
