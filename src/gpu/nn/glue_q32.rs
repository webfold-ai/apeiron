//! The Q32.32 glue: f32 → Q32.32 and back on the device, and the two-pass residual quantizer.
//!
//! The device `fwht_fixed` ([`crate::gpu::simt::hadamard`]) folds `i64` Q32.32 words, and the
//! engine's fixed-point boundary conversions already exist ([`crate::engine::num::f32_convert`]`::f32_to_fixed`,
//! [`crate::engine::num::fp::F32::from_q32`]). This module adds the device side of that pair so an
//! f32 activation can enter the fixed-point fold and leave it without a host round trip:
//!
//! * [`f32_to_q32_module`] — `i64 = round_half_away(x · 2^32)`, refusing (through a status word)
//!   exactly where [`f32_to_fixed`] refuses: non-finite, or a rounded value outside `i64`. No
//!   clamp. Each Q32.32 word is two `u32` words (`lo`, `hi`) in the output SSBO, because the
//!   storage-buffer chart this tree carries is 32-bit; the arithmetic is 64-bit.
//! * [`q32_to_f32_module`] — `f32 = rne(x) / 2^32`, the same value as [`F32::from_q32`]: one
//!   `OpConvertSToF` (round-to-nearest-even) and one exact power-of-two scale.
//!
//! The CPU twins below call those two existing conversions; they do not restate them. They are
//! the extraction roots (`word_f32_to_q32`, `word_q32_to_f32`), so the Lean bridge talks about
//! the same bodies the library runs.
//!
//! The residual quantizer is the two-pass activation chart the item-523 lane measured at 3.2e-4:
//! the int8 chart of `x` (per-32 absmax scale and sum, the one-pass `quantize_vec` chart), then
//! the int8 chart of its residual `x − sx·xq`. The device kernel reuses
//! [`Kb::emit_quantize_from_shared_taps`] for both passes; the CPU reference is
//! [`quantize_residual_ref`]. The two-pass GEMV form is `y = gemv(chart_x) + gemv(chart_r)`.

use super::*;
use crate::engine::num::fp::F32;
use crate::engine::{f32_to_fixed, F32Error};

// ── SPIR-V words this module needs beyond the ones `super::*` carries ──────────────────────────
const OP_LOGICAL_NOT: u32 = 168; //      OpLogicalNot (bool type, result, operand)
const OP_LOGICAL_OR: u32 = 166; //       OpLogicalOr (bool type, result, a, b)
const OP_INOT_EQUAL: u32 = 171; //       OpINotEqual (bool type, result, a, b)
const OP_ULESS_THAN_EQUAL: u32 = 178; // OpULessThanEqual (bool type, result, a, b)
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194; // OpShiftRightLogical (type, result, base, shift)
const OP_U_CONVERT: u32 = 113; //        OpUConvert (type, result, operand): zero-extends

impl Kb {
    fn shr(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_SHIFT_RIGHT_LOGICAL, u, &[a, b])
    }
    fn shl(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_SHIFT_LEFT_LOGICAL, u, &[a, b])
    }
    fn band(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_BITWISE_AND, u, &[a, b])
    }
    fn bor(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_BITWISE_OR, u, &[a, b])
    }
    fn isub(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_ISUB, u, &[a, b])
    }
    fn ieq(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_IEQ, t, &[a, b])
    }
    fn ine(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_INOT_EQUAL, t, &[a, b])
    }
    fn uge(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_UGE, t, &[a, b])
    }
    fn ule(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_ULESS_THAN_EQUAL, t, &[a, b])
    }
    fn lor(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_LOGICAL_OR, t, &[a, b])
    }
    fn lnot(&mut self, a: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_LOGICAL_NOT, t, &[a])
    }
    /// `cond ? a : b` on `u32`.
    fn sel_u(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_SELECT, u, &[cond, a, b])
    }
    /// `cond ? a : b` on `bool`.
    fn sel_b(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_SELECT, t, &[cond, a, b])
    }
}

// ═══════════════ the CPU twins (the extraction references) ═══════════════

/// The CPU twin of [`f32_to_q32_module`]: the existing Q32.32 load-boundary conversion.
///
/// `Ok(q)` is `q = round_half_away(x · 2^32)`; `Err` is the same refusal the device reports
/// through its status word ([`F32Error::NonFinite`], [`F32Error::OutOfRange`]), and no value is
/// clamped. Complexity: O(1) time and space.
pub fn word_f32_to_q32(bits: u32) -> Result<i64, F32Error> {
    f32_to_fixed(F32::from_bits(bits))
}

/// The CPU twin of [`q32_to_f32_module`]: the existing Q32.32 readout, `rne(x) / 2^32`.
///
/// Complexity: O(1) time and space.
pub fn word_q32_to_f32(x: i64) -> u32 {
    F32::from_q32(x).to_bits()
}

/// One int8 activation chart, exactly as `quantize_vec_module`/`emit_quantize_from_shared`
/// produce it: per-32-block scale and sum, and the phase-deinterleaved packed int8 words.
#[derive(Clone, Debug)]
pub struct ActChart {
    /// The packed int8 activation words, `dpw`-deinterleaved (`n / 4` words).
    pub xq: Vec<u32>,
    /// The per-32-block scale `max(|x|, 1e-12) / 127`, as its binary32 bit pattern.
    pub scale: Vec<u32>,
    /// The per-32-block sum `Σ x`, as its binary32 bit pattern.
    pub sum: Vec<u32>,
    /// The rounded code per element, as the binary32 bit pattern of the integer.
    pub code: Vec<u32>,
}

/// The int8 activation chart of `x`, the arithmetic of `emit_quantize_from_shared`.
///
/// Per 32-block: `amax = max(|x_j|, 1e-12)`, `s = amax · (1/127)`, `sum = Σ x_j`, and
/// `code_j = clamp(trunc(x_j/s + sign(x_j/s)·0.5), -127, 127)` (round half away from zero). Word
/// `4c + l` holds the four codes at `k = 16c + 4j + l`, byte `j` (the DP4A phase order).
///
/// Complexity: O(n) time and O(n) space.
pub fn quantize_chart_ref(x: &[u32], dpw: u32) -> ActChart {
    let n = x.len();
    let blocks = n / 32;
    let mut scale: Vec<u32> = Vec::with_capacity(blocks);
    let mut sum: Vec<u32> = Vec::with_capacity(blocks);
    // pushed in element order (`vec![0.0; n]` is an f32 constant the pinned Aeneas refuses)
    let mut code: Vec<u32> = Vec::with_capacity(n);
    // All arithmetic is the engine's `F32` carrier: the pinned Aeneas translates its operations
    // (as the listed boundary primitives) and refuses raw f32 binops. The conversions at the
    // edges are bit reinterpretations.
    let inv127: F32 = F32::from_bits(0x3c01_0204);
    let tiny: F32 = F32::from_bits(0x2b8c_bccc);
    let zero: F32 = F32::from_bits(0x0000_0000);
    let half: F32 = F32::from_bits(0x3f00_0000);
    let nhalf: F32 = F32::from_bits(0xbf00_0000);
    let hi: F32 = F32::from_bits(0x42fe_0000);
    let lo: F32 = F32::from_bits(0xc2fe_0000);
    let mut b = 0usize;
    while b < blocks {
        let base = 32 * b;
        let mut amax: F32 = zero;
        let mut ssum: F32 = zero;
        let mut j = 0usize;
        while j < 32 {
            let v = F32::from_bits(x[base + j]);
            let a = v.abs();
            if a.gt(amax) {
                amax = a;
            }
            ssum = ssum + v;
            j += 1;
        }
        if amax.lt(tiny) {
            amax = tiny;
        }
        let s = amax * inv127;
        scale.push(s.to_bits());
        sum.push(ssum.to_bits());
        let mut j = 0usize;
        while j < 32 {
            let v = F32::from_bits(x[base + j]);
            let q = v / s;
            let adj = if q.gt(zero) { half } else { nhalf };
            let qa = q + adj;
            let qc = if qa.gt(hi) {
                hi
            } else if qa.lt(lo) {
                lo
            } else {
                qa
            };
            let qi = qc.to_i32_sat();
            code.push(F32::from_i64(i64::from(qi)).to_bits());
            j += 1;
        }
        b += 1;
    }
    let words = n / 4;
    let mut xq: Vec<u32> = vec![0; words];
    let cdpw = dpw.max(1) as usize;
    let mut c = 0usize;
    while c < words {
        let cc = c / cdpw;
        let ll = c % cdpw;
        let base0 = cc * 4 * cdpw;
        let mut word: u32 = 0;
        let mut j = 0usize;
        while j < 4 {
            let idx = base0 + ll + j * cdpw;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the code is an integer in [-127, 127]; the low byte is the int8 image"
            )]
            let byte = (F32::from_bits(code[idx]).to_i32_sat()) as u8;
            word |= u32::from(byte) << (8 * j);
            j += 1;
        }
        xq[c] = word;
        c += 1;
    }
    ActChart {
        xq,
        scale,
        sum,
        code,
    }
}

/// The two-pass activation chart: [`quantize_chart_ref`] of `x`, then of its residual
/// `x − sx·xq`, plus the residual vector itself.
///
/// This is the CPU reference of `quantize_residual_module` and the two-pass reconstruction
/// `x ≈ sx·xq + rx·rq` the GEMV form sums. Complexity: O(n) time and O(n) space.
pub fn quantize_residual_ref(x: &[u32], dpw: u32) -> (ActChart, ActChart, Vec<u32>) {
    let first = quantize_chart_ref(x, dpw);
    let n = x.len();
    let mut resid: Vec<u32> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        let s = F32::from_bits(first.scale[i / 32]);
        let c = F32::from_bits(first.code[i]);
        let v = F32::from_bits(x[i]);
        let r = v - s * c;
        resid.push(r.to_bits());
        i += 1;
    }
    let second = quantize_chart_ref(&resid, dpw);
    (first, second, resid)
}

// ═══════════════ the kernels ═══════════════

/// **f32 → Q32.32** — `out[i] = round_half_away(x[i] · 2^32)` as an `i64` in two `u32` words
/// (`out[2i] = lo`, `out[2i+1] = hi`), with a refusal status.
///
/// The rounding is the CPU conversion's, bit for bit: split the binary32 into sign, exponent `ee`
/// and 24-bit mantissa `m` (the hidden bit restored, subnormals at `ee = 1`), then
/// `m · 2^(ee-118)` rounded half away from zero. `ee >= 118` is an exact left shift; `ee < 118` is
/// `(m + 2^(sh-1)) >> sh` with `sh = 118 - ee` (zero when `sh > 24`). The magnitude is range
/// checked against `2^63` in the two words (positive strictly below it, negative at or below), and
/// the sign is applied as two's complement. `status[0]` is `1` for a non-finite input and `2` for
/// an out-of-range magnitude (`0` when both words are valid); nothing is clamped.
///
/// Bindings: 0 = x (f32, n), 1 = out (u32, 2n), 2 = status (u32, 1). Dispatch ≥ n.
pub fn f32_to_q32_module(n: u32, local: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let xin = k.ssbo_f(0);
    let out = k.ssbo_u(1);
    let status = k.ssbo_u(2);
    let i = k.gid_comp(0);
    let cn = k.cu(n);
    let guard = k.ult(i, cn);
    k.iff(guard, |mut k| {
        let bt = k.bool_t;
        let v = k.load_f(xin, i);
        let bits = k.e(OP_BITCAST, k.uint, &[v]);
        let c0 = k.cu(0);
        let c31 = k.cu(31);
        let sign = k.shr(bits, c31);
        let c23 = k.cu(23);
        let e0 = k.shr(bits, c23);
        let cff = k.cu(0xFF);
        let expo = k.band(e0, cff);
        let cfrac = k.cu(0x007f_ffff);
        let frac = k.band(bits, cfrac);
        let is_sub = k.ieq(expo, c0);
        let one = k.cu(1);
        let ee = k.sel_u(is_sub, one, expo);
        let c80 = k.cu(0x0080_0000);
        let mfull = k.bor(frac, c80);
        let m = k.sel_u(is_sub, frac, mfull);
        // the refusal flag: non-finite first, range after
        let bad = k.fvar_u();
        k.store_var(bad, c0);
        let c255 = k.cu(255);
        let isnf = k.ieq(expo, c255);
        k.iff(isnf, |mut k| {
            let one = k.cu(1);
            k.store_var(bad, one);
            k
        });
        // the magnitude in two words
        let mlo = k.fvar_u();
        let mhi = k.fvar_u();
        k.store_var(mlo, c0);
        k.store_var(mhi, c0);
        let c118 = k.cu(118);
        let ge = k.uge(ee, c118);
        k.iff(ge, |mut k| {
            let bt = k.bool_t;
            let c118 = k.cu(118);
            let kk = k.isub(ee, c118);
            let c40 = k.cu(40);
            let over = k.ult(c40, kk);
            k.iff(over, |mut k| {
                let c0 = k.cu(0);
                let bv = k.load_var_u(bad);
                let clean = k.ieq(bv, c0);
                k.iff(clean, |mut k| {
                    let two = k.cu(2);
                    k.store_var(bad, two);
                    k
                });
                k
            });
            let ok = k.ule(kk, c40);
            k.iff(ok, |mut k| {
                let bt = k.bool_t;
                let c32 = k.cu(32);
                let lt = k.ult(kk, c32);
                k.iff(lt, |mut k| {
                    let lo = k.shl(m, kk);
                    k.store_var(mlo, lo);
                    let c0 = k.cu(0);
                    let is0 = k.ieq(kk, c0);
                    k.iff(is0, |mut k| {
                        let c0 = k.cu(0);
                        k.store_var(mhi, c0);
                        k
                    });
                    let nz = k.ine(kk, c0);
                    k.iff(nz, |mut k| {
                        let c32 = k.cu(32);
                        let d = k.isub(c32, kk);
                        let hi = k.shr(m, d);
                        k.store_var(mhi, hi);
                        k
                    });
                    k
                });
                let ge32 = k.uge(kk, c32);
                k.iff(ge32, |mut k| {
                    let c0 = k.cu(0);
                    k.store_var(mlo, c0);
                    let c32 = k.cu(32);
                    let d = k.isub(kk, c32);
                    let hi = k.shl(m, d);
                    k.store_var(mhi, hi);
                    k
                });
                k
            });
            k
        });
        let not_ge = k.lnot(ge);
        k.iff(not_ge, |mut k| {
            let bt = k.bool_t;
            let c118 = k.cu(118);
            let sh = k.isub(c118, ee);
            let c24 = k.cu(24);
            let le = k.ule(sh, c24);
            k.iff(le, |mut k| {
                let one = k.cu(1);
                let c1 = k.cu(1);
                let sm1 = k.isub(sh, c1);
                let half = k.shl(one, sm1);
                let sum = k.iadd(m, half);
                let r = k.shr(sum, sh);
                k.store_var(mlo, r);
                let c0 = k.cu(0);
                k.store_var(mhi, c0);
                k
            });
            k
        });
        // range: positive needs |mag| < 2^63; negative also admits exactly 2^63
        let lo = k.load_var_u(mlo);
        let hi = k.load_var_u(mhi);
        let c2p63 = k.cu(0x8000_0000);
        let hi_ok = k.ult(hi, c2p63);
        let hi_eq = k.ieq(hi, c2p63);
        let c0 = k.cu(0);
        let lo_eq = k.ieq(lo, c0);
        let edge = k.e(OP_LOGICAL_AND, bt, &[hi_eq, lo_eq]);
        let neg_ok = k.lor(hi_ok, edge);
        let is_neg = k.ine(sign, c0);
        let in_range = k.sel_b(is_neg, neg_ok, hi_ok);
        let out_range = k.lnot(in_range);
        k.iff(out_range, |mut k| {
            let c0 = k.cu(0);
            let bv = k.load_var_u(bad);
            let clean = k.ieq(bv, c0);
            k.iff(clean, |mut k| {
                let two = k.cu(2);
                k.store_var(bad, two);
                k
            });
            k
        });
        // two's complement for a negative word
        k.iff(is_neg, |mut k| {
            let c0 = k.cu(0);
            let lo = k.load_var_u(mlo);
            let hi = k.load_var_u(mhi);
            let nlo = k.isub(c0, lo);
            let nz = k.ine(lo, c0);
            let one = k.cu(1);
            let brw = k.sel_u(nz, one, c0);
            let nhi0 = k.isub(c0, hi);
            let nhi = k.isub(nhi0, brw);
            k.store_var(mlo, nlo);
            k.store_var(mhi, nhi);
            k
        });
        let c2 = k.cu(2);
        let i2 = k.imul(i, c2);
        let lo = k.load_var_u(mlo);
        k.store_u(out, i2, lo);
        let c1 = k.cu(1);
        let i2p = k.iadd(i2, c1);
        let hi = k.load_var_u(mhi);
        k.store_u(out, i2p, hi);
        let bv = k.load_var_u(bad);
        let c0 = k.cu(0);
        let bnz = k.ine(bv, c0);
        k.iff(bnz, |mut k| {
            let c0 = k.cu(0);
            let bv = k.load_var_u(bad);
            k.store_u(status, c0, bv);
            k
        });
        k
    });
    k.finish(local)
}

/// [`f32_to_q32_module`] as bytes.
pub fn f32_to_q32_bytes(n: u32, local: u32) -> Vec<u8> {
    bytes(f32_to_q32_module(n, local))
}

/// **Q32.32 → f32** — `out[i] = rne(x) / 2^32` for the `i64` `x` assembled from `in[2i]` (lo) and
/// `in[2i+1]` (hi).
///
/// `rne` is `OpConvertSToF`, the single correctly-rounded integer→binary32 conversion; dividing by
/// `2^32` is exact (the result is normal for every nonzero word). This is [`F32::from_q32`]'s
/// value on the device. Bindings: 0 = in (u32, 2n), 1 = out (f32, n). Dispatch ≥ n.
pub fn q32_to_f32_module(n: u32, local: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let xin = k.ssbo_u(0);
    let out = k.ssbo_f(1);
    let i = k.gid_comp(0);
    let cn = k.cu(n);
    let guard = k.ult(i, cn);
    k.iff(guard, |mut k| {
        let c2 = k.cu(2);
        let i2 = k.imul(i, c2);
        let lo = k.load_u(xin, i2);
        let c1 = k.cu(1);
        let i2p = k.iadd(i2, c1);
        let hi = k.load_u(xin, i2p);
        let ul = k.ulong_ty();
        let lo64 = k.e(OP_U_CONVERT, ul, &[lo]);
        let hi64w = k.e(OP_U_CONVERT, ul, &[hi]);
        let c32 = k.cu64(32);
        let hi64 = k.e(OP_SHIFT_LEFT_LOGICAL, ul, &[hi64w, c32]);
        let mag = k.e(OP_BITWISE_OR, ul, &[hi64, lo64]);
        let sl = k.slong_ty();
        let s = k.e(OP_BITCAST, sl, &[mag]);
        let f = k.float;
        let fv = k.e(OP_CONVERT_S_TO_F, f, &[s]);
        let inv = k.cf_bits(0x2f80_0000); // 2^-32
        let o = k.fmul(fv, inv);
        k.store_f(out, i, o);
        k
    });
    k.finish(local)
}

/// [`q32_to_f32_module`] as bytes.
pub fn q32_to_f32_bytes(n: u32, local: u32) -> Vec<u8> {
    bytes(q32_to_f32_module(n, local))
}

/// **The two-pass residual quantizer** — the int8 chart of `x` and the int8 chart of
/// `x − sx·xq`.
///
/// One workgroup stages `x` in shared memory, runs the one-pass chart into `xq`/`sx`/`xs` while
/// keeping each element's code and residual in shared, then runs the SAME chart on the residual
/// into `rq`/`rx`/`rs`. Both passes are [`Kb::emit_quantize_from_shared_taps`], the guarded
/// round-strided form of the one-pass emitter (the shape the extraction admits); the residual is
/// `x − sx·code`, computed where both are in registers.
///
/// Bindings: 0 = x (f32, n), 1 = xq (u32, n/4), 2 = sx (f32, n/32), 3 = xs (f32, n/32),
/// 4 = rq (u32, n/4), 5 = rx (f32, n/32), 6 = rs (f32, n/32). Dispatch (1,1,1) at `WG = 256`;
/// `n % 32 == 0` and `n % 4 == 0` (the chart's own shape).
pub fn quantize_residual_module(n: u32, dpw: u32) -> Vec<u32> {
    const WG: u32 = 256;
    let mut k = Kb::new();
    let inp = k.ssbo_f(0);
    let xq = k.ssbo_u(1);
    let scales = k.ssbo_f(2);
    let xs = k.ssbo_f(3);
    let rq = k.ssbo_u(4);
    let rscales = k.ssbo_f(5);
    let rs = k.ssbo_f(6);
    let (nrm, nrmp) = k.shared_f32(n);
    let (qbuf, qbufp) = k.shared_f32(n);
    let sint = k.sint_ty();
    let tid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let cn = k.cu(n);
    let _ = (cn, cwg);
    let iters = k.cu((n + WG - 1) / WG);
    let czero = k.cu(0);
    k.loop_u(czero, iters, |mut k, t| {
        let cwg = k.cu(WG);
        let off = k.imul(t, cwg);
        let i = k.iadd(tid, off);
        let v = k.load_f(inp, i);
        k.shared_store(nrm, nrmp, i, v);
        k
    });
    k.wg_barrier();
    k.emit_quantize_from_shared_taps(
        nrm,
        nrmp,
        xq,
        scales,
        xs,
        n,
        dpw,
        sint,
        tid,
        WG,
        None,
        Some((qbuf, qbufp)),
        Some((qbuf, qbufp)),
    );
    k.wg_barrier();
    k.emit_quantize_from_shared_taps(
        qbuf, qbufp, rq, rscales, rs, n, dpw, sint, tid, WG, None, None, None,
    );
    k.finish(WG)
}

/// [`quantize_residual_module`] as bytes.
pub fn quantize_residual_bytes(n: u32, dpw: u32) -> Vec<u8> {
    bytes(quantize_residual_module(n, dpw))
}

#[cfg(feature = "gpu")]
pub mod q32_device {
    use super::{add_inplace_bytes, f32_to_q32_bytes, q32_to_f32_bytes, quantize_residual_bytes};
    use crate::engine::F32Error;
    use crate::gpu::runtime::{Dispatch, Gpu};
    use crate::gpu::simt::dp4a::gemv_dp4a_pq2_bytes;

    /// The device `f32_to_q32` over `x`, refusing exactly where [`crate::engine::num::f32_convert::f32_to_fixed`]
    /// refuses. The status word is the kernel's: 1 = non-finite, 2 = out of range.
    pub fn f32_to_q32_device(gpu: &Gpu, x: &[f32]) -> Result<Vec<i64>, F32Error> {
        let n = x.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let xb = gpu.upload(x);
        let (ob, op) = gpu.host_read_buffer(2 * n * 4);
        let (sb, sp) = gpu.host_buffer(4);
        unsafe { std::ptr::write(sp.cast::<u32>(), 0) };
        let local = 256u32.min(n as u32);
        let pipe = gpu.pipeline(&f32_to_q32_bytes(n as u32, local), 3);
        let dset = gpu.bind(&pipe, &[&xb, &ob, &sb]);
        gpu.run(&[Dispatch {
            pipe,
            dset,
            groups: ((n as u32).div_ceil(local), 1),
        }]);
        let status = unsafe { std::ptr::read(sp.cast::<u32>()) };
        match status {
            1 => return Err(F32Error::NonFinite),
            2 => return Err(F32Error::OutOfRange),
            _ => {}
        }
        let words = unsafe { std::slice::from_raw_parts(op.cast::<u32>(), 2 * n) };
        let mut out = Vec::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            let lo = u64::from(words[2 * i]);
            let hi = u64::from(words[2 * i + 1]);
            out.push(((hi << 32) | lo) as i64);
            i += 1;
        }
        Ok(out)
    }

    /// The device `q32_to_f32` over `x`, as binary32 bit patterns: the same values as
    /// [`F32::from_q32`].
    pub fn q32_to_f32_device(gpu: &Gpu, x: &[i64]) -> Vec<u32> {
        let n = x.len();
        if n == 0 {
            return Vec::new();
        }
        let mut words: Vec<u32> = Vec::with_capacity(2 * n);
        for &v in x {
            words.push(v as u32);
            words.push((v >> 32) as u32);
        }
        let xb = gpu.upload(&words);
        let (ob, op) = gpu.host_read_buffer(n * 4);
        let local = 256u32.min(n as u32);
        let pipe = gpu.pipeline(&q32_to_f32_bytes(n as u32, local), 2);
        let dset = gpu.bind(&pipe, &[&xb, &ob]);
        gpu.run(&[Dispatch {
            pipe,
            dset,
            groups: ((n as u32).div_ceil(local), 1),
        }]);
        unsafe { std::slice::from_raw_parts(op.cast::<u32>(), n).to_vec() }
    }

    /// The device residual quantizer: the two charts plus the residual vector.
    #[allow(clippy::type_complexity)]
    pub fn quantize_residual_device(
        gpu: &Gpu,
        x: &[f32],
        dpw: u32,
    ) -> (Vec<u32>, Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>) {
        let n = x.len();
        assert!(n % 32 == 0, "the chart needs n % 32 == 0");
        let xb = gpu.upload(x);
        let (xqb, xqp) = gpu.host_read_buffer(n / 4 * 4);
        let (scb, scp) = gpu.host_read_buffer(n / 32 * 4);
        let (xsb, xsp) = gpu.host_read_buffer(n / 32 * 4);
        let (rqb, rqp) = gpu.host_read_buffer(n / 4 * 4);
        let (rscb, rscp) = gpu.host_read_buffer(n / 32 * 4);
        let (rsb, rsp) = gpu.host_read_buffer(n / 32 * 4);
        let pipe = gpu.pipeline(&quantize_residual_bytes(n as u32, dpw), 7);
        let dset = gpu.bind(&pipe, &[&xb, &xqb, &scb, &xsb, &rqb, &rscb, &rsb]);
        gpu.run(&[Dispatch {
            pipe,
            dset,
            groups: (1, 1),
        }]);
        unsafe {
            (
                std::slice::from_raw_parts(xqp.cast::<u32>(), n / 4).to_vec(),
                std::slice::from_raw_parts(scp.cast::<f32>(), n / 32).to_vec(),
                std::slice::from_raw_parts(xsp.cast::<f32>(), n / 32).to_vec(),
                std::slice::from_raw_parts(rqp.cast::<u32>(), n / 4).to_vec(),
                std::slice::from_raw_parts(rscp.cast::<f32>(), n / 32).to_vec(),
                std::slice::from_raw_parts(rsp.cast::<f32>(), n / 32).to_vec(),
            )
        }
    }

    /// The two-pass GEMV form `y = gemv(W, chart_x) + gemv(W, chart_r)`.
    ///
    /// Each chart is `(xq, sx, xs)` as the quantizer writes it. The PQ2 fold subtracts the
    /// activation sum it is given, so the first pass is handed `xs - rs` (the sum of
    /// `sx·xq = x - r`) and the second `rs`: the two subtractions then total `Σ x` while the
    /// code terms are the two reconstruction halves, i.e. the exact fold over
    /// `x ≈ sx·xq + rx·rq`. Bindings and tolerance of the device test are the ones in
    /// `tests/gpu_dp4a_pq2.rs`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_two_pass_device(
        gpu: &Gpu,
        w: &[u32],
        dm: &[u32],
        m: u32,
        k: u32,
        local: u32,
        xq: &[u32],
        sx: &[f32],
        xs: &[f32],
        rq: &[u32],
        rx: &[f32],
        rs: &[f32],
    ) -> Vec<f32> {
        let wb = gpu.upload(w);
        let dmb = gpu.upload(dm);
        let xqb = gpu.upload(xq);
        let sxb = gpu.upload(sx);
        let xsb = gpu.upload(xs);
        let rqb = gpu.upload(rq);
        let rxb = gpu.upload(rx);
        let rsb = gpu.upload(rs);
        let (y1b, y1p) = gpu.host_read_buffer(m as usize * 4);
        let (y2b, _) = gpu.host_read_buffer(m as usize * 4);
        let pipe = gpu.pipeline(&gemv_dp4a_pq2_bytes(m, k, local), 6);
        let d1 = gpu.bind(&pipe, &[&wb, &xqb, &y1b, &dmb, &xsb, &sxb]);
        let d2 = gpu.bind(&pipe, &[&wb, &rqb, &y2b, &dmb, &rsb, &rxb]);
        let groups = (m.div_ceil(local), 1);
        gpu.run(&[
            Dispatch {
                pipe,
                dset: d1,
                groups,
            },
            Dispatch {
                pipe,
                dset: d2,
                groups,
            },
        ]);
        let apipe = gpu.pipeline(&add_inplace_bytes(m, local), 2);
        let ad = gpu.bind(&apipe, &[&y1b, &y2b]);
        gpu.run(&[Dispatch {
            pipe: apipe,
            dset: ad,
            groups,
        }]);
        unsafe { std::slice::from_raw_parts(y1p.cast::<f32>(), m as usize).to_vec() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every module's instruction stream walks (word counts self-consistent).
    #[test]
    fn modules_walk() {
        let mods: Vec<(&str, Vec<u32>)> = vec![
            ("f32_to_q32", f32_to_q32_module(896, 256)),
            ("q32_to_f32", q32_to_f32_module(896, 256)),
            ("quantize_residual", quantize_residual_module(896, 2)),
        ];
        for (name, m) in mods {
            assert_eq!(m[0], SPV_MAGIC, "{name}");
            let mut i = 5;
            while i < m.len() {
                let wc = (m[i] >> 16) as usize;
                assert!(wc >= 1, "{name}: zero word count at {i}");
                i += wc;
            }
            assert_eq!(i, m.len(), "{name}: instruction stream misaligned");
        }
    }

    /// The CPU twins agree with the engine conversions they call, on the boundary set.
    #[test]
    fn cpu_twins_are_the_engine_conversions() {
        for bits in [
            0u32,
            0x8000_0000,
            1,
            0x3f80_0000,
            0xbf80_0000,
            0x4f80_0000,
            0xcf00_0000,
            0x7f7f_ffff,
            0x7f80_0000,
            0x7fc0_0000,
        ] {
            let v = F32::from_bits(bits);
            assert_eq!(word_f32_to_q32(bits), f32_to_fixed(v), "{bits:#x}");
        }
        let cases = [0i64, 1, -1, 1 << 32, -(1 << 32), i64::MAX, i64::MIN];
        for &x in &cases {
            assert_eq!(word_q32_to_f32(x), F32::from_q32(x).to_bits());
        }
    }

    /// The residual reference reconstructs `x` within the two chart half-steps, and the second
    /// chart is the chart of the residual it returns.
    #[test]
    fn residual_reference_reconstructs() {
        let x: Vec<u32> = (0..256)
            .map(|i| (((i * 37 % 101) as f32 - 50.0) * 0.017).to_bits())
            .collect();
        let (a, b, r) = quantize_residual_ref(&x, 2);
        assert_eq!(a.scale.len(), 8);
        assert_eq!(b.scale.len(), 8);
        let mut i = 0usize;
        while i < x.len() {
            let xv = f32::from_bits(x[i]);
            let rec = f32::from_bits(a.scale[i / 32]) * f32::from_bits(a.code[i])
                + f32::from_bits(b.scale[i / 32]) * f32::from_bits(b.code[i]);
            let one_pass = f32::from_bits(a.scale[i / 32]) * f32::from_bits(a.code[i]);
            // the residual pass never reconstructs worse than the one-pass chart
            assert!(
                (xv - rec).abs() <= (xv - one_pass).abs() + 1e-6,
                "i={i}: x={xv} rec={rec} one={one_pass}"
            );
            assert!((xv - one_pass - f32::from_bits(r[i])).abs() < 1e-6);
            i += 1;
        }
    }
}
