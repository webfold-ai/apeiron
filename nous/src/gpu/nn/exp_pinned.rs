//! **THE PINNED SOFTWARE `exp`** (Orca item 723): one specification, written here, implemented
//! twice from it — [`exp_pinned`] on the host (Rust) and [`Kb::exp_pinned_f`] in the kernel's
//! SPIR-V — and bit-identical over the binary32 range by test (`nous/tests/gpu_attn_read_exact.rs`
//! on a device, over EVERY binary32 pattern once; the `#[test]`s here on the host, over the
//! sample). The attention read ([`super::attn_read_exact`]) is the first consumer: the Bonsai
//! chain (item 709) reads its K/V cache on the host with libm's f64 `exp` and the device read was
//! refused by name at item 720 — bounded, not bit-identical, because the driver's f64 `exp` is a
//! binary32-class `exp` (2 / 4 / 100 ulp of the row max at 8 / 128 / 2,062 positions). The
//! owner's acceptance is the same kernel on two backends with identical outputs; so the
//! transcendental is pinned and BOTH sides compute it: the host read adopts it (the chain's
//! `host_attention` replaces `(s − mx).exp()` with `f64::from(nous::gpu::nn::exp_pinned((s − mx)
//! as f32))`), the device computes the same words, and the read is bit-identical by construction.
//!
//! # The specification
//!
//! IEEE 754 binary32 in and out, round-to-nearest-even, **every product and sum rounded on its
//! own** (no fused multiply-add, no contraction — on the device every `OpFMul`/`OpFAdd`/`OpFSub`
//! decorated `NoContraction`, Decoration 42), no library call, no hardware `exp`, and one flush:
//! a denormal RESULT is `+0` (step 4 — the device's mode, measured). In order:
//!
//! 1. **Classify** `x` by ordered compares:
//!    * `x` is NaN → the canonical quiet NaN `0x7fc0_0000` (NaN in, NaN out; the payload is not
//!      carried, which is what the engine's exp does).
//!    * `x > 88.72283935546875` (`0x42b1_7218`, Cephes's `MAXLOGF`) → `+inf` (so `exp(+inf)` is
//!      `+inf`).
//!    * `x < -88.0` (`0xc2b0_0000`) → `+0` (so `exp(-inf)` is `0`).
//! 2. **Reduce** `x = n·ln 2 + r`: `z = x·LOG2E` with `LOG2E = 0x3fb8_aa3b` (the binary32 nearest
//!    1.44269504088896341), one rounding; `n = rne(z)`, the integer nearest `z`, ties to even —
//!    `|z| ≤ 128`, so `n ∈ [-127, 128]`. The rounding is IEEE arithmetic, not a library call:
//!    `t = z + M` with `M = 0x4b40_0000` (3·2²², one rounded add; `[2²³, 2²⁴)` has spacing 1, so
//!    `t = M + n` exactly), `n = bits(t) − 0x4b40_0000` in two's complement, `n_f = f32(n)` the
//!    exact conversion. Then `a = n_f·C1`, `b = x − a`, `c = n_f·C2`, `r = b − c` with `C1 =
//!    0x3f31_8000` (355/512, exact) and `C2 = 0xb95e_8083` (−2.12194440e-4), each rounded on
//!    its own: `|r| ≤ ln2/2` up to the roundings.
//! 3. **The polynomial**, degree 7 in `r`: `exp(r) ≈ 1 + r + r²·p(r)` with Horner's form
//!    `p = P0; p = p·r + P1; …; p = p·r + P5` (each product and sum rounded on its own) and
//!    `r2 = r·r`, `one_r = 1 + r`, `r2p = r2·p`, `y = one_r + r2p`:
//!
//!    | coefficient | bits | value | Taylor term of `(e^r − 1 − r)/r²` |
//!    |---|---|---|---|
//!    | `P0` | `0x3950_6967` | `1.9875691500E-4` | `1/5040 = 1.98413E-4` |
//!    | `P1` | `0x3ab7_43ce` | `1.3981999507E-3` | `1/720 = 1.38889E-3` |
//!    | `P2` | `0x3c08_8908` | `8.3334519073E-3` | `1/120` |
//!    | `P3` | `0x3d2a_a9c1` | `4.1665795894E-2` | `1/24` |
//!    | `P4` | `0x3e2a_aaaa` | `1.6666665459E-1` | `1/6` |
//!    | `P5` | `0x3f00_0000` | `5.0000001201E-1` | `1/2` |
//!
//!    (the three lowest terms are the fitted values, within 0.7 % of Taylor's; the three
//!    highest are Taylor's rounded).
//! 4. **Scale by `2^n` through the exponent bits**: `n1 = n >> 1` (the floor half), `n2 = n − n1`,
//!    so each of `s1 = bits((n1 + 127) << 23)` and `s2 = bits((n2 + 127) << 23)` is a normal
//!    power of two (`|n1|, |n2| ≤ 64`); `ys1 = y·s1` (exact), and the result is `ys1·s2` —
//!    overflowing to `+inf` above the format and **flushed to `+0` when the exact product is
//!    below `2^-126`**: MEASURED, the NVIDIA driver flushes a denormal result to zero and reads a
//!    denormal input as zero on both cards (`does_the_device_honor_no_contraction`:
//!    `DenormPreserve` is not asked — a 1.4 module carrying it returned NaN for every input on
//!    the RTX 3090 Ti's driver), so the specification states the flush and the host applies it on
//!    the exact product (`s2` is a power of two, so `ys1·s2` is exact in f64). No other product
//!    of the specification can produce a subnormal on an input the classifier admits except
//!    `r2` and `r2p` for `|r| < 2^-63`, whose flush changes no bit of `y` (the term is below half
//!    an ulp of `1 + r`).
//!
//! Twelve multiplies, eight sums, two differences: 22 float operations.
//!
//! **Provenance.** The constants, the reduction and the polynomial are Cephes's single-precision
//! `expf` (S. L. Moshier, Cephes Mathematical Library, `expf.c`; transcribed verbatim, literals
//! and all, in Eigen 3.4.0's `Eigen/src/Core/arch/Default/GenericPacketMathFunctions.h`,
//! `pexp_float`, the six `cst_cephes_exp_p*` and the two `cst_cephes_exp_C*`). apeiron carries
//! them in `engine::exp_f32_scalar` (`engine::mixer::f32_carrier::exp_f32_scalar`, the extracted
//! body the f32 attention core and the SiLU use, at main `16c65413`), and THIS MODULE PINS THAT
//! FUNCTION: the specification above is `exp_f32_scalar`'s arithmetic step for step — the same
//! separate roundings, the same thresholds (`−88.0` / `88.72283935546875`), `n` by the exact add
//! where `exp_f32_scalar` calls `f32::round_ties_even` (the same integer on every `z` the step
//! sees, `the_reduction_rounds_like_round_ties_even`) — plus the one flush the device forces.
//! `exp_pinned_is_the_engine_exp`: over the sample the two differ on exactly the inputs whose
//! output `exp_f32_scalar` leaves subnormal and this specification flushes. Where Cephes and
//! Eigen differ from this pin, so nobody "fixes" it toward them: Eigen rounds `z` by `floor(z +
//! 0.5)` (half up), fuses every product into its add, and clamps `x` into `[-88.723, 88.723]`
//! instead of classifying it; Cephes's `MINLOGF` is `−88.7228`, apeiron's flush at `−88.0` is the
//! one threshold that is apeiron's. The stated accuracy (`accuracy_against_libm`, [measured] on
//! the host): the maximum relative error against a correctly rounded `exp` over the normal
//! outputs is under `2^-22` (Cephes's own table: 1.7e-7 peak) — the binary32 class the item 720
//! refusal named.
//!
//! # The two implementations
//!
//! * Host: [`exp_pinned`]`(x: f32) -> f32`, the early-return form of the four cases; `exp_f32_scalar`'s
//!   body with the exact-add rounding of `n` and the flush.
//! * Device: [`Kb::exp_pinned_f`]`(x) -> id`, the straight-line form — the normal path is always
//!   computed and the three class tests select its result away (`OpSelect`), every float product
//!   and sum `NoContraction`, and the module carries no `OpExtInst` at all ([`exp_pinned_module`],
//!   read word by word by `the_device_exp_is_the_spec_s_operations`; `nous/tests/
//!   attn_read_spirv_val.rs` validates it). [`exp_pinned_bytes`] is that module over a buffer (the
//!   oracle test's kernel). The decoration is read back from the words because the first form
//!   carried Decoration 18 — `Invariant` — under this name (the item 720 kernel's constant):
//!   a variable-only decoration the driver ignores, under which it contracted every product into
//!   a fused multiply-add (measured: 4,096 of 4,096 `a·b + c` inputs, binary32 and binary64). With
//!   42 the same device keeps the roundings (4,096 of 4,096) — `does_the_device_honor_no_
//!   contraction` is the record.

use super::*;

// ── the constants of the specification, as bit patterns ────────────────────────────────────────
/// `LOG2E`, the binary32 nearest `1.44269504088896341`.
pub const EXP_LOG2E: u32 = 0x3fb8_aa3b;
/// `C1 = 355/512`, exact; the high part of ln 2.
pub const EXP_LN2_C1: u32 = 0x3f31_8000;
/// `C2 = −2.12194440e-4`, the low part of ln 2.
pub const EXP_LN2_C2: u32 = 0xb95e_8083;
/// The polynomial's coefficients `P0..P5` (the table in the module doc).
pub const EXP_P: [u32; 6] = [
    0x3950_6967,
    0x3ab7_43ce,
    0x3c08_8908,
    0x3d2a_a9c1,
    0x3e2a_aaaa,
    0x3f00_0000,
];
/// `exp(x) = 0` strictly below: `-88.0`.
pub const EXP_UNDERFLOW: u32 = 0xc2b0_0000;
/// `exp(x) = +inf` strictly above: `88.72283935546875` (Cephes's `MAXLOGF`).
pub const EXP_OVERFLOW: u32 = 0x42b1_7218;
/// The round-to-nearest-integer bias `3·2²²`: its binade `[2²³, 2²⁴)` has spacing 1.
const RNE_BIAS: u32 = 0x4b40_0000;
/// The canonical quiet NaN the specification returns for a NaN input.
pub const EXP_NAN: u32 = 0x7fc0_0000;

/// **The pinned `exp` on binary32** — the specification in the module doc, in the early-return
/// form: `engine::exp_f32_scalar`'s arithmetic, `n` formed by the exact add, the denormal result
/// flushed as the device does.
///
/// # Complexity
///
/// `O(1)`: three compares, twelve multiplies, eight sums and two differences — 22 IEEE
/// operations — no branch on data but the three class tests.
#[must_use]
pub fn exp_pinned(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(EXP_NAN);
    }
    if x < f32::from_bits(EXP_UNDERFLOW) {
        return 0.0;
    }
    if x > f32::from_bits(EXP_OVERFLOW) {
        return f32::INFINITY;
    }
    let z = x * f32::from_bits(EXP_LOG2E);
    let t = z + f32::from_bits(RNE_BIAS);
    let n = t.to_bits().wrapping_sub(RNE_BIAS);
    let n_f = (n as i32) as f32;
    let n1 = (n >> 1) | (n & 0x8000_0000);
    let n2 = n.wrapping_sub(n1);
    let a = n_f * f32::from_bits(EXP_LN2_C1);
    let b = x - a;
    let c = n_f * f32::from_bits(EXP_LN2_C2);
    let r = b - c;
    let r2 = r * r;
    let mut p = f32::from_bits(EXP_P[0]);
    let mut i = 1;
    while i < EXP_P.len() {
        let m = p * r;
        p = m + f32::from_bits(EXP_P[i]);
        i += 1;
    }
    let one_r = 1.0f32 + r;
    let r2p = r2 * p;
    let y = one_r + r2p;
    let s1 = f32::from_bits(n1.wrapping_add(127) << 23);
    let s2 = f32::from_bits(n2.wrapping_add(127) << 23);
    let ys1 = y * s1;
    // step 4's flush: the device flushes a denormal result by the exact product's magnitude
    // (measured on both cards); `s2` is a power of two, so `ys1·s2` is exact in f64
    let exact = f64::from(ys1) * f64::from(s2);
    if exact.abs() < f64::from(f32::MIN_POSITIVE) {
        f32::copysign(0.0, ys1)
    } else {
        ys1 * s2
    }
}

/// The binary32 values of chunk `c` (of 256) of the EXHAUSTIVE range: the bit patterns
/// `[c·2²⁴, (c+1)·2²⁴)`, little-endian, every pattern of the format once. `2²⁴` values, 64 MiB.
///
/// # Complexity
///
/// `O(2²⁴)` time and space (64 MiB of f32).
pub fn range_chunk(c: u8) -> Vec<f32> {
    let base = u32::from(c) << 24;
    (0..1u32 << 24).map(|i| f32::from_bits(base | i)).collect()
}

/// The binary32 values of the SAMPLE range (the host suite's, `≥ 2²⁴` values): every bit pattern
/// whose low mantissa byte is zero — both signs, every exponent (subnormal, normal, inf, NaN),
/// the top 15 mantissa bits — plus the specification's edges.
///
/// # Complexity
///
/// `O(2²⁴)` time and space.
pub fn sample_range() -> Vec<f32> {
    let mut v: Vec<f32> = (0..1u32 << 24).map(|i| f32::from_bits(i << 8)).collect();
    for b in [
        0x0000_0000u32,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0000,
        0x7f80_0001,
        0x0000_0001,
        0x8000_0001,
        0x007f_ffff,
        0x0080_0000,
        EXP_OVERFLOW,
        EXP_OVERFLOW.wrapping_add(1),
        EXP_UNDERFLOW,
        EXP_UNDERFLOW.wrapping_add(1),
        0x3f80_0000,
        0xbf80_0000,
        0x42b1_7217,
        0xc2ae_ac4f,
        0xc2ae_ac50,
    ] {
        v.push(f32::from_bits(b));
    }
    v
}

// ── the device implementation: the same specification as SPIR-V ────────────────────────────────
// spirv.core.grammar.json: the instructions the builder's alphabet does not carry yet.
const OP_IS_NAN: u32 = 156; //            OpIsNan (bool type, result, operand)
const OP_SHIFT_RIGHT_LOGICAL_EXP: u32 = 194; // OpShiftRightLogical (type, result, base, shift)
/// `NoContraction` (Decoration 42, spirv.core.grammar.json): the driver may not fuse this
/// multiply's or add's rounding into a neighbour's — the SPIR-V form of `precise`. Decoration 18
/// is `Invariant`, a variable-only decoration: under it the driver contracted every product
/// (measured, Orca item 723), and the item 720 kernel carried 18 under this name.
pub(super) const DEC_NO_CONTRACTION: u32 = 42;

impl Kb {
    /// Decorate a multiply's, an add's or a subtract's result `NoContraction`.
    pub(super) fn no_contract(&mut self, res: u32) -> u32 {
        self.deco(&[OP_DECORATE, res, DEC_NO_CONTRACTION]);
        res
    }
    /// `exp_pinned(x)` on the device: the specification's straight-line form, `x` a binary32
    /// value id. Every `OpFMul`/`OpFAdd`/`OpFSub` is decorated `NoContraction`; nothing here is
    /// an `OpExtInst`; the three class tests are ordered compares and `OpIsNan`, and the result is
    /// chosen by three `OpSelect`s (a classified input's normal-path values are computed and
    /// discarded, which IEEE permits: no trap, no flag the kernel reads).
    ///
    /// # Complexity
    ///
    /// `O(1)`: the specification's 22 float operations, 11 integer operations, one int-to-float
    /// conversion and 4 selects.
    pub(super) fn exp_pinned_f(&mut self, x: u32) -> u32 {
        self.exp_pinned_f_taps(x, None)
    }
    /// [`Self::exp_pinned_f`] with every intermediate recorded in `taps` when `Some` (a
    /// diagnostic kernel writes them out): `z, t, n_f, r, r2, p, one_r, r2p, y, s1, s2, ys1,
    /// normal, result` — the specification's own intermediates in order.
    pub(crate) fn exp_pinned_f_taps(&mut self, x: u32, taps: Option<&mut Vec<u32>>) -> u32 {
        let (f, u, bt) = (self.float, self.uint, self.bool_t);
        let nan = self.e(OP_IS_NAN, bt, &[x]);
        let over_at = self.cf_bits(EXP_OVERFLOW);
        let over = self.e(OP_FORD_GREATER_THAN, bt, &[x, over_at]);
        let under_at = self.cf_bits(EXP_UNDERFLOW);
        let under = self.e(OP_FORD_LESS_THAN, bt, &[x, under_at]);
        // step 2: z = x·LOG2E; t = z + M; n = bits(t) − M; n_f = f32(n)
        let log2e = self.cf_bits(EXP_LOG2E);
        let zm = self.fmul(x, log2e);
        let z = self.no_contract(zm);
        let bias = self.cf_bits(RNE_BIAS);
        let t0 = self.fadd(z, bias);
        let t = self.no_contract(t0);
        let tb = self.e(OP_BITCAST, u, &[t]);
        let cb = self.cu(RNE_BIAS);
        let n = self.e(OP_ISUB, u, &[tb, cb]);
        let sint = self.sint_ty();
        let ns = self.e(OP_BITCAST, sint, &[n]);
        let n_f = self.e(OP_CONVERT_S_TO_F, f, &[ns]);
        // step 4's halves: n1 = (n >> 1) | sign, n2 = n − n1 (two's complement, wrapping)
        let one = self.cu(1);
        let nshr = self.e(OP_SHIFT_RIGHT_LOGICAL_EXP, u, &[n, one]);
        let sign = self.cu(0x8000_0000);
        let nsign = self.e(OP_BITWISE_AND, u, &[n, sign]);
        let n1 = self.e(OP_BITWISE_OR, u, &[nshr, nsign]);
        let n2 = self.e(OP_ISUB, u, &[n, n1]);
        // step 2: a = n_f·C1; b = x − a; c = n_f·C2; r = b − c
        let c1 = self.cf_bits(EXP_LN2_C1);
        let am = self.fmul(n_f, c1);
        let a = self.no_contract(am);
        let b0 = self.fsub(x, a);
        let b = self.no_contract(b0);
        let c2 = self.cf_bits(EXP_LN2_C2);
        let cm = self.fmul(n_f, c2);
        let c = self.no_contract(cm);
        let r0 = self.fsub(b, c);
        let r = self.no_contract(r0);
        // step 3: the polynomial, Horner, each product and sum on its own
        let r2m = self.fmul(r, r);
        let r2 = self.no_contract(r2m);
        let mut p = self.cf_bits(EXP_P[0]);
        let mut i = 1;
        while i < EXP_P.len() {
            let m = self.fmul(p, r);
            let m = self.no_contract(m);
            let pi = self.cf_bits(EXP_P[i]);
            let a = self.fadd(m, pi);
            p = self.no_contract(a);
            i += 1;
        }
        let one_c = self.cf_bits(0x3f80_0000);
        let one_r0 = self.fadd(one_c, r);
        let one_r = self.no_contract(one_r0);
        let r2pm = self.fmul(r2, p);
        let r2p = self.no_contract(r2pm);
        let y0 = self.fadd(one_r, r2p);
        let y = self.no_contract(y0);
        // step 4: s1 = bits((n1 + 127) << 23), s2 likewise; ys1 = y·s1; normal = ys1·s2 (the
        // device flushes a denormal result: the flush is the device's, not an instruction here)
        let c127 = self.cu(127);
        let c23 = self.cu(23);
        let e1 = self.e(OP_IADD, u, &[n1, c127]);
        let e2 = self.e(OP_IADD, u, &[n2, c127]);
        let s1b = self.e(OP_SHIFT_LEFT_LOGICAL, u, &[e1, c23]);
        let s2b = self.e(OP_SHIFT_LEFT_LOGICAL, u, &[e2, c23]);
        let s1 = self.e(OP_BITCAST, f, &[s1b]);
        let s2 = self.e(OP_BITCAST, f, &[s2b]);
        let ys1m = self.fmul(y, s1);
        let ys1 = self.no_contract(ys1m);
        let nm = self.fmul(ys1, s2);
        let normal = self.no_contract(nm);
        // step 1: the class tests choose the result
        let zero = self.cf_bits(0x0000_0000);
        let r0 = self.e(OP_SELECT, f, &[under, zero, normal]);
        let inf = self.cf_bits(0x7f80_0000);
        let r1 = self.e(OP_SELECT, f, &[over, inf, r0]);
        let qnan = self.cf_bits(EXP_NAN);
        let res = self.e(OP_SELECT, f, &[nan, qnan, r1]);
        if let Some(taps) = taps {
            for v in [z, t, n_f, r, r2, p, one_r, r2p, y, s1, s2, ys1, normal, res] {
                taps.push(v);
            }
        }
        res
    }
}

/// The diagnostic kernel: for each input `in[i]`, the 14 taps of [`Kb::exp_pinned_f_taps`] to
/// `out[14·i..14·i + 14]`, so a device's every intermediate of the pinned exp can be read against
/// the host's. Bindings: 0 = `in` (f32, `n`), 1 = `out` (f32, `14·n`), 2 = `params`
/// (`params[0] = n`).
///
/// # Panics
///
/// On `local == 0`.
pub fn exp_probe_module(local: u32) -> Vec<u32> {
    assert!(local > 0, "the workgroup is non-empty");
    let mut k = Kb::new();
    let src = k.ssbo_f(0);
    let dst = k.ssbo_f(1);
    let params = k.ssbo_u(2);
    let i = k.gid_comp(0);
    let c0 = k.cu(0);
    let n = k.load_u(params, c0);
    let inb = k.ult(i, n);
    k.iff(inb, |mut k| {
        let x = k.load_f(src, i);
        let mut taps = Vec::new();
        k.exp_pinned_f_taps(x, Some(&mut taps));
        let c14 = k.cu(14);
        let base = k.imul(i, c14);
        let mut j = 0u32;
        while j < 14 {
            let cj = k.cu(j);
            let idx = k.iadd(base, cj);
            k.store_f(dst, idx, taps[j as usize]);
            j += 1;
        }
        k
    });
    k.finish(local)
}

/// **The pinned `exp` over a buffer**, the oracle test's kernel: one invocation per element,
/// `out[i] = exp_pinned(in[i])` for `i < params[0] = n`. Bindings: 0 = `in` (f32, `n`), 1 = `out`
/// (f32, `n`), 2 = `params` (u32, at least one word). Dispatch `ceil(n / local)`.
///
/// # Panics
///
/// On `local == 0`.
pub fn exp_pinned_module(local: u32) -> Vec<u32> {
    assert!(local > 0, "the workgroup is non-empty");
    let mut k = Kb::new();
    let src = k.ssbo_f(0);
    let dst = k.ssbo_f(1);
    let params = k.ssbo_u(2);
    let i = k.gid_comp(0);
    let c0 = k.cu(0);
    let n = k.load_u(params, c0);
    let inb = k.ult(i, n);
    k.iff(inb, |mut k| {
        let x = k.load_f(src, i);
        let e = k.exp_pinned_f(x);
        k.store_f(dst, i, e);
        k
    });
    k.finish(local)
}

/// [`exp_probe_module`] as bytes.
///
/// # Panics
///
/// On `local == 0`.
pub fn exp_probe_bytes(local: u32) -> Vec<u8> {
    bytes(exp_probe_module(local))
}

/// [`exp_pinned_module`] as bytes.
///
/// # Panics
///
/// On `local == 0`.
pub fn exp_pinned_bytes(local: u32) -> Vec<u8> {
    bytes(exp_pinned_module(local))
}

/// Walk a module's words and count the instructions of each opcode in `ops`: `(opcode, count)`.
///
/// # Complexity
///
/// `O(words)` time, `O(1)` space.
pub fn opcode_counts(module: &[u32], ops: &[u32]) -> Vec<(u32, usize)> {
    let mut counts = ops.iter().map(|&o| (o, 0usize)).collect::<Vec<_>>();
    let mut i = 5;
    while i < module.len() {
        let wc = (module[i] >> 16) as usize;
        assert!(wc >= 1, "zero word count at {i}");
        let op = module[i] & 0xffff;
        for (o, c) in &mut counts {
            if *o == op {
                *c += 1;
            }
        }
        i += wc;
    }
    counts
}

/// Walk a module's words and collect the instruction numbers of every `OpExtInst` in it (the
/// GLSL.std.450 enumerants called): the "what library did the kernel call" list.
///
/// # Complexity
///
/// `O(words)` time, `O(calls)` space.
pub fn ext_inst_calls(module: &[u32]) -> Vec<u32> {
    let mut calls = Vec::new();
    let mut i = 5;
    while i < module.len() {
        let wc = (module[i] >> 16) as usize;
        assert!(wc >= 1, "zero word count at {i}");
        let op = module[i] & 0xffff;
        if op == OP_EXT_INST {
            // (type, result, set, instruction, operands…) — the instruction is word 4 of the op
            calls.push(module[i + 4]);
        }
        i += wc;
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::exp_f32_scalar;
    use crate::engine::num::fp::F32;

    /// The four edges and the two thresholds, as the specification states them.
    #[test]
    fn the_edge_cases() {
        assert_eq!(exp_pinned(0.0).to_bits(), 0x3f80_0000, "exp(0) = 1");
        assert_eq!(exp_pinned(-0.0).to_bits(), 0x3f80_0000, "exp(-0) = 1");
        assert_eq!(exp_pinned(f32::INFINITY), f32::INFINITY, "exp(+inf) = +inf");
        assert_eq!(exp_pinned(f32::NEG_INFINITY).to_bits(), 0, "exp(-inf) = +0");
        for bits in [0x7fc0_0001u32, 0xff80_0000 + 7, 0x7f80_0001] {
            assert_eq!(
                exp_pinned(f32::from_bits(bits)).to_bits(),
                EXP_NAN,
                "a NaN input ({bits:#x}) is the canonical NaN out"
            );
        }
        assert_eq!(exp_pinned(f32::from_bits(EXP_OVERFLOW + 1)), f32::INFINITY);
        // at exactly MAXLOGF the reduced value rounds to 1 and the scaling is 2^128, above the
        // format's largest finite (2 - 2^-23)·2^127: the IEEE overflow, +inf, by the last multiply
        assert_eq!(
            exp_pinned(f32::from_bits(EXP_OVERFLOW)),
            f32::INFINITY,
            "exp(MAXLOGF) overflows"
        );
        let below = exp_pinned(f32::from_bits(EXP_OVERFLOW - 1));
        assert!(
            below.is_finite() && below > 3.4e38,
            "exp(MAXLOGF - ulp) = {below:e} is finite"
        );
        // the next binary32 below -88 (the negative side counts up in bits): +0
        assert_eq!(exp_pinned(f32::from_bits(EXP_UNDERFLOW + 1)).to_bits(), 0);
        // the smallest normal output: just above the exact product's flush line; below it +0
        let smallest_normal = f32::from_bits(0xc2ae_ac4f);
        let at = exp_pinned(smallest_normal);
        assert!(
            at >= f32::MIN_POSITIVE && at < f32::MIN_POSITIVE * 1.001,
            "exp(x) = {at:e} just above the flush line is normal"
        );
        let flushed = exp_pinned(f32::from_bits(0xc2ae_ac50));
        assert_eq!(
            flushed.to_bits(),
            0,
            "exp(-87.33655) = {flushed:e}: the exact product is below 2^-126, flushed"
        );
        assert_eq!(
            exp_pinned(f32::from_bits(EXP_UNDERFLOW)).to_bits(),
            0,
            "exp(-88) is flushed"
        );
    }

    /// `exp(1)` against the correctly rounded value (libm, in a test only): within 2 ulp.
    #[test]
    fn exp_one_is_within_two_ulp_of_e() {
        let e = exp_pinned(1.0);
        let libm = 2.718281828459045f32;
        assert!(
            (e - libm).abs() <= 2.0 * f32::EPSILON * libm,
            "exp(1) = {e:e}"
        );
    }

    /// THE PIN: `exp_pinned` is the engine's `exp_f32_scalar` bit for bit over the sample range
    /// (2²⁴ + 20 values: every sign, every exponent, the top 15 mantissa bits, the edges) except
    /// on the inputs whose output the engine leaves SUBNORMAL and the device's flush makes `0`:
    /// every difference is exactly that, and nothing else differs.
    #[test]
    fn exp_pinned_is_the_engine_exp() {
        let xs = sample_range();
        assert!(xs.len() >= 1 << 24, "{} values", xs.len());
        let mut differing = 0usize;
        let mut flushed = 0usize;
        for &x in &xs {
            let a = exp_pinned(x);
            let b = f32::from_bits(exp_f32_scalar(F32::from_bits(x.to_bits())).to_bits());
            if a.to_bits() == b.to_bits() {
                continue;
            }
            differing += 1;
            let is_the_flush = a.to_bits() == 0 && b != 0.0 && b.abs() < f32::MIN_POSITIVE;
            assert!(
                is_the_flush,
                "exp_pinned({x:e}) = {a:e} ({:#x}), engine {b:e} ({:#x}): not the flush",
                a.to_bits(),
                b.to_bits()
            );
            flushed += 1;
        }
        println!(
            "exp_pinned against the engine's exp_f32_scalar over {} inputs: {differing} differ, all {flushed} of them the device's flush of a subnormal output",
            xs.len()
        );
        assert_eq!(differing, flushed);
    }

    /// The reduction's rounding is round-to-nearest-even: `n` from the exact add equals
    /// `f32::round_ties_even` of the rounded product on every `z` the step sees (the engine's
    /// call), both signs, on the sample.
    #[test]
    fn the_reduction_rounds_like_round_ties_even() {
        let mut checked = 0usize;
        for &x in &sample_range() {
            if x.is_nan() || x < f32::from_bits(EXP_UNDERFLOW) || x > f32::from_bits(EXP_OVERFLOW) {
                continue;
            }
            let z = x * f32::from_bits(EXP_LOG2E);
            let t = z + f32::from_bits(RNE_BIAS);
            let n = t.to_bits().wrapping_sub(RNE_BIAS) as i32;
            let n_f = n as f32;
            assert_eq!(n_f, z.round_ties_even(), "z = {z:e}");
            checked += 1;
        }
        assert!(checked > 1 << 23, "{checked} values");
    }

    /// The stated accuracy: against a correctly rounded `exp` (libm's f64, here in a test only),
    /// the maximum relative error over the normal outputs of the sample is under 2^-22 (the
    /// binary32 class); the maximum distance in ulp of binary32 is printed.
    #[test]
    fn accuracy_against_libm() {
        let mut worst = 0f64;
        let mut worst_ulp = 0f64;
        let mut worst_at = 0f32;
        let mut normal = 0usize;
        for &x in &sample_range() {
            if !(x >= f32::from_bits(EXP_UNDERFLOW) && x <= f32::from_bits(EXP_OVERFLOW)) {
                continue;
            }
            let a = exp_pinned(x);
            if !(a >= f32::MIN_POSITIVE) || !a.is_finite() {
                continue;
            }
            let reference = f64::from(x).exp();
            let rel = ((f64::from(a) - reference) / reference).abs();
            if rel > worst {
                worst = rel;
                worst_at = x;
                worst_ulp = rel / 2f64.powi(-23);
            }
            normal += 1;
        }
        println!(
            "exp_pinned against libm over {normal} normal outputs of the sample: max relative {worst:e} = {worst_ulp:.2} ulp of binary32, at x = {worst_at:e}"
        );
        assert!(
            worst < 2f64.powi(-22),
            "max relative {worst:e} at {worst_at:e}"
        );
    }

    /// The device module walks, carries no `OpExtInst` of any kind (no `Exp`, and no `Fma`:
    /// SPIR-V has no core Fma, GLSL.std.450's 50 is the only one), and decorates EVERY float
    /// product, sum and difference `NoContraction` — Decoration 42, never 18 — the spec read from
    /// the words.
    #[test]
    fn the_device_exp_is_the_spec_s_operations() {
        let m = exp_pinned_module(256);
        assert_eq!(m[0], SPV_MAGIC);
        assert_eq!(m[1], SPV_VERSION_1_3);
        let mut i = 5;
        let mut end = 0usize;
        let mut ops = 0usize;
        while i < m.len() {
            let wc = (m[i] >> 16) as usize;
            assert!(wc >= 1, "zero word count at {i}");
            ops += 1;
            i += wc;
            end = i;
        }
        assert_eq!(end, m.len(), "instruction stream misaligned");
        assert!(
            ext_inst_calls(&m).is_empty(),
            "no library call: {:?}",
            ext_inst_calls(&m)
        );
        let counts = opcode_counts(&m, &[OP_FMUL, OP_FADD, OP_FSUB, OP_EXT_INST]);
        let (mul, add, sub) = (counts[0].1, counts[1].1, counts[2].1);
        assert_eq!(counts[3].1, 0, "no OpExtInst");
        // the specification's count: products 1 (z) + 2 (a, c) + 1 (r2) + 5 (Horner) + 1 (r2p) +
        // 2 (scales) = 12; sums 1 (t) + 5 (Horner) + 1 (1+r) + 1 (y) = 8; differences 2 (b, r)
        assert_eq!((mul, add, sub), (12, 8, 2));
        let mut no_contract = 0usize;
        let mut invariant = 0usize;
        let mut j = 5;
        while j < m.len() {
            let wc = (m[j] >> 16) as usize;
            if (m[j] & 0xffff) == OP_DECORATE {
                if m[j + 2] == DEC_NO_CONTRACTION {
                    no_contract += 1;
                } else if m[j + 2] == 18 {
                    invariant += 1;
                }
            }
            j += wc;
        }
        assert_eq!(
            invariant, 0,
            "no Invariant decoration: NoContraction is 42, not 18"
        );
        assert_eq!(
            no_contract,
            mul + add + sub,
            "every float product, sum and difference is NoContraction (Decoration 42)"
        );
        println!("{ops} instructions, {mul} products, {add} sums, {sub} differences, {no_contract} NoContraction, no OpExtInst");
    }

    /// The modules' every operand id is a defined id: the fixed header ids (the types, the
    /// import, the entry, the built-ins — the first ids the builder allocates) are never an
    /// operand of a body instruction; a Rust `u32` handed where an id belongs (the probe's first
    /// form: `iadd(base, j)` with `j` a count) is the defect this catches.
    #[test]
    fn the_modules_operand_ids_are_defined() {
        for m in [exp_pinned_module(256), exp_probe_module(256)] {
            let header_end = 22u32; // ids %1..%21 are the builder's fixed header (types, import, entry, built-ins, the two SSBO blocks)
            let mut i = 5;
            while i < m.len() {
                let wc = (m[i] >> 16) as usize;
                let op = m[i] & 0xffff;
                // OpFAdd/OpFMul/OpFSub/OpIAdd/OpISub/OpIMul: (type, result, a, b) — a and b at +3, +4
                if matches!(
                    op,
                    OP_FADD | OP_FSUB | OP_FMUL | OP_IADD | OP_ISUB | OP_IMUL
                ) {
                    for &o in &m[i + 3..i + 5] {
                        assert!(
                            o >= header_end,
                            "op {op} at word {i} takes operand %{o}, a header id"
                        );
                    }
                }
                i += wc;
            }
        }
    }

    /// Writes the oracle kernel to `ITEM723_SPV_OUT` when set, for `spirv-val` off-tree.
    #[test]
    fn exp_pinned_module_dump() {
        if let Ok(dir) = std::env::var("ITEM723_SPV_OUT") {
            std::fs::create_dir_all(&dir).expect("the dump directory");
            std::fs::write(format!("{dir}/exp_pinned.spv"), exp_pinned_bytes(256))
                .expect("write the module");
            println!("wrote {dir}/exp_pinned.spv");
        }
    }
}
