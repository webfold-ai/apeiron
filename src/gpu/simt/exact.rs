//! The exact fixed-point chart fold in SPIR-V: the one definition
//! [`crate::numeric::exact_fold`] states, emitted for the DP4A kernels.
//!
//! The accumulator is 128 bits of two's complement at scale `2^-48`: two `i64` words
//! `(hi, lo)`. The width bound in `numeric::exact_fold` shows the integer magnitude is below
//! `2^109`, inside `2^127`. A block's contribution is
//!
//! ```text
//! d = m_d·2^e_d,  sx = m_sx·2^e_sx,  lo = m_lo·2^e_lo   (f16, |m| ≤ 2^11)
//! acc += (m_d·m_sx·q) << (e_d + e_sx + 48)  +  (m_lo·xs) << (e_lo + 48)
//! ```
//!
//! The products are at most 43 and 23 bits, the shifts are in `[0, 58]` and `[24, 53]` (both
//! below 64), and every operand is an integer: no float op is on the accumulation path, so the
//! sum is exact and order-free, and the only rounding is the final 128-bit scaled value to `f32`.
//!
//! The helpers allocate temporaries from [`ExactCtx::next`] and constants into
//! [`ExactCtx::consts`], so an emitter with fixed ids (`dp4a.rs`) and one with a lazy allocator
//! (`superblock.rs`) call the same body.

use super::*;

/// OpUConvert.
pub(crate) const OP_U_CONVERT: u32 = 113;
/// OpSConvert.
pub(crate) const OP_S_CONVERT: u32 = 114;
/// OpISub.
pub(crate) const OP_ISUB: u32 = 130;
/// OpLogicalOr.
pub(crate) const OP_LOGICAL_OR: u32 = 166;
/// OpLogicalNot.
pub(crate) const OP_LOGICAL_NOT: u32 = 168;
/// OpLogicalAnd.
pub(crate) const OP_LOGICAL_AND: u32 = 167;
/// OpIEqual.
pub(crate) const OP_I_EQUAL: u32 = 170;
/// OpINotEqual.
pub(crate) const OP_INOT_EQUAL: u32 = 171;
/// OpUGreaterThan.
pub(crate) const OP_UGREATER_THAN: u32 = 172;
/// OpSGreaterThanEqual.
pub(crate) const OP_SGREATER_THAN_EQUAL: u32 = 175;
/// OpULessThan.
pub(crate) const OP_ULESS_THAN: u32 = 176;
/// OpSLessThanEqual.
pub(crate) const OP_SLESS_THAN_EQUAL: u32 = 179;
/// OpShiftRightArithmetic.
pub(crate) const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
/// OpConvertFToS.
pub(crate) const OP_CONVERT_F_TO_S: u32 = 110;
/// The type and id plumbing one emitter gives the exact-fold helpers.
pub(crate) struct ExactCtx {
    /// The 32-bit unsigned integer type (the f32 bitcast's target).
    pub u32_ty: u32,
    /// The 64-bit signed integer type.
    pub s64: u32,
    /// The 64-bit unsigned integer type (unsigned compare for the carry).
    pub u64: u32,
    /// The boolean type.
    pub bool_t: u32,
    /// The 32-bit float type.
    pub f32_ty: u32,
    /// A float zero constant of `f32_ty`.
    pub f32_zero: u32,
    /// The next free result id (the caller reads it back to size the bound).
    pub next: u32,
    /// Constant instructions, spliced into the types/constants section.
    pub consts: Vec<u32>,
    cache: Vec<(i64, u32)>,
    frozen: bool,
}

impl ExactCtx {
    /// A context starting its temporaries at `first_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        u32_ty: u32,
        s64: u32,
        u64: u32,
        bool_t: u32,
        f32_ty: u32,
        f32_zero: u32,
        first_id: u32,
    ) -> Self {
        ExactCtx {
            u32_ty,
            s64,
            u64,
            bool_t,
            f32_ty,
            f32_zero,
            next: first_id,
            consts: Vec::new(),
            cache: Vec::new(),
            frozen: false,
        }
    }

    /// Emit every constant the helpers can ask for, so a caller that splices [`Self::consts`]
    /// into the module before emitting the body cannot lose a constant minted mid-body.
    pub fn prewarm(&mut self) {
        for v in [
            -24i64,
            -10,
            -1,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            8,
            10,
            13,
            14,
            15,
            16,
            23,
            24,
            25,
            31,
            32,
            40,
            41,
            46,
            48,
            63,
            64,
            79,
            87,
            112,
            127,
            149,
            150,
            173,
            255,
            1023,
            1024,
            0x3ff,
            0x7c00,
            0x8000,
            0x80_0000,
            0x7f_ffff,
            1 << 23,
            (1 << 23) - 1,
            1 << 24,
            0x7f80_0000,
        ] {
            self.c(v);
        }
        self.frozen = true;
    }

    fn id(&mut self) -> u32 {
        let i = self.next;
        self.next += 1;
        i
    }

    /// An `s64` constant, deduplicated.
    pub fn c(&mut self, v: i64) -> u32 {
        if let Some(&(_, id)) = self.cache.iter().find(|&&(val, _)| val == v) {
            return id;
        }
        debug_assert!(!self.frozen, "constant {v} minted after prewarm");
        let id = self.id();
        let bits = v as u64;
        self.consts.extend([
            (5 << 16) | OP_CONSTANT,
            self.s64,
            id,
            bits as u32,
            (bits >> 32) as u32,
        ]);
        self.cache.push((v, id));
        id
    }

    fn bin(&mut self, body: &mut Vec<u32>, op: u32, ty: u32, a: u32, b: u32) -> u32 {
        let r = self.id();
        body.extend([(5 << 16) | op, ty, r, a, b]);
        r
    }

    fn un(&mut self, body: &mut Vec<u32>, op: u32, ty: u32, a: u32) -> u32 {
        let r = self.id();
        body.extend([(4 << 16) | op, ty, r, a]);
        r
    }

    fn select(&mut self, body: &mut Vec<u32>, cond: u32, then: u32, other: u32) -> u32 {
        let r = self.id();
        body.extend([(6 << 16) | OP_SELECT, self.s64, r, cond, then, other]);
        r
    }

    fn slt(&mut self, body: &mut Vec<u32>, a: u32, b: u32) -> u32 {
        self.bin(body, OP_SLESS_THAN, self.bool_t, a, b)
    }

    fn ult(&mut self, body: &mut Vec<u32>, a: u32, b: u32) -> u32 {
        self.bin(body, OP_ULESS_THAN, self.bool_t, a, b)
    }

    fn ine(&mut self, body: &mut Vec<u32>, a: u32, b: u32) -> u32 {
        self.bin(body, OP_INOT_EQUAL, self.bool_t, a, b)
    }

    fn ieq(&mut self, body: &mut Vec<u32>, a: u32, b: u32) -> u32 {
        self.bin(body, OP_I_EQUAL, self.bool_t, a, b)
    }

    /// `OpSConvert` a 32-bit signed value to `s64`.
    pub fn widen_s(&mut self, body: &mut Vec<u32>, v: u32) -> u32 {
        self.un(body, OP_S_CONVERT, self.s64, v)
    }

    /// `OpUConvert` a 32-bit unsigned value to `s64` (zero-extended).
    pub fn widen_u(&mut self, body: &mut Vec<u32>, v: u32) -> u32 {
        // UConvert's result type must be unsigned: widen in u64, then reinterpret as s64.
        let wide = self.un(body, OP_U_CONVERT, self.u64, v);
        self.un(body, OP_BITCAST, self.s64, wide)
    }

    /// Decode an f16 bit pattern (in an `s64`) to `(m, e)` with `value = m·2^e`.
    ///
    /// Normals: `m = frac + 1024`, `e = exp − 25`; subnormals: `m = frac`, `e = −24`; the sign is
    /// on `m`. `±0`, `Inf` and `NaN` are not chart scales (the plan refuses them).
    pub fn f16_parts(&mut self, body: &mut Vec<u32>, h: u32) -> (u32, u32) {
        let c0 = self.c(0);
        let c1 = self.c(1);
        let c10 = self.c(10);
        let c15 = self.c(15);
        let c24 = self.c(24);
        let c25 = self.c(25);
        let c31 = self.c(31);
        let c1023 = self.c(1023);
        let c1024 = self.c(1024);
        let sign = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, h, c15);
        let sign = self.bin(body, OP_BITWISE_AND, self.s64, sign, c1);
        let exp = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, h, c10);
        let exp = self.bin(body, OP_BITWISE_AND, self.s64, exp, c31);
        let frac = self.bin(body, OP_BITWISE_AND, self.s64, h, c1023);
        let normal = self.ine(body, exp, c0);
        let implicit = self.select(body, normal, c1024, c0);
        let m_abs = self.bin(body, OP_IADD, self.s64, frac, implicit);
        let e_norm = self.bin(body, OP_ISUB, self.s64, exp, c25);
        let e_sub = self.bin(body, OP_ISUB, self.s64, c0, c24);
        let e = self.select(body, normal, e_norm, e_sub);
        let neg = self.bin(body, OP_ISUB, self.s64, c0, m_abs);
        let is_neg = self.ieq(body, sign, c1);
        let m = self.select(body, is_neg, neg, m_abs);
        (m, e)
    }

    /// `f32` to f16 bit pattern (round-to-nearest-even), returned as an `s64` holding the 16
    /// bits. The integer body is `numeric::exact_fold::f32_to_f16`, op for op.
    pub fn f32_to_f16_bits(&mut self, body: &mut Vec<u32>, x: u32) -> u32 {
        let b = self.un(body, OP_BITCAST, self.u32_ty, x);
        let b = self.widen_u(body, b);
        let c0 = self.c(0);
        let c1 = self.c(1);
        let c10 = self.c(10);
        let c13 = self.c(13);
        let c14 = self.c(14);
        let c16 = self.c(16);
        let c23 = self.c(23);
        let c31 = self.c(31);
        let c112 = self.c(112);
        let c255 = self.c(255);
        let c8000 = self.c(0x8000);
        let c7c00 = self.c(0x7c00);
        let c80 = self.c(0x80_0000);
        let c3ff = self.c(0x3ff);
        let cm10 = self.c(-10);
        let c7f = self.c(0x7f_ffff);
        let s = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, b, c16);
        let s = self.bin(body, OP_BITWISE_AND, self.s64, s, c8000);
        let e = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, b, c23);
        let e = self.bin(body, OP_BITWISE_AND, self.s64, e, c255);
        let m = self.bin(body, OP_BITWISE_AND, self.s64, b, c7f);
        let e16 = self.bin(body, OP_ISUB, self.s64, e, c112); // e − 127 + 15
        let is_nan = self.ieq(body, e, c255);
        let big = self.bin(body, OP_SGREATER_THAN_EQUAL, self.bool_t, e16, c31);
        let sub = self.bin(body, OP_SLESS_THAN_EQUAL, self.bool_t, e16, c0);
        let tiny = self.slt(body, e16, cm10);
        let shift = {
            let a = self.bin(body, OP_ISUB, self.s64, c14, e16);
            self.select(body, sub, a, c13)
        };
        let mant = {
            let a = self.bin(body, OP_BITWISE_OR, self.s64, m, c80);
            self.select(body, sub, a, m)
        };
        let base = {
            let a = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, e16, c10);
            self.select(body, sub, c0, a)
        };
        let kept = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, mant, shift);
        let mshift = {
            let one = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, c1, shift);
            self.bin(body, OP_ISUB, self.s64, one, c1)
        };
        let rem = self.bin(body, OP_BITWISE_AND, self.s64, mant, mshift);
        let half = {
            let sh = self.bin(body, OP_ISUB, self.s64, shift, c1);
            self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, c1, sh)
        };
        let gt = self.bin(body, OP_UGREATER_THAN, self.bool_t, rem, half);
        let eq = self.ieq(body, rem, half);
        let odd = {
            let low = self.bin(body, OP_BITWISE_AND, self.s64, kept, c1);
            self.ieq(body, low, c1)
        };
        let tie = self.bin(body, OP_LOGICAL_AND, self.bool_t, eq, odd);
        let round_up = self.bin(body, OP_LOGICAL_OR, self.bool_t, gt, tie);
        let up = self.select(body, round_up, c1, c0);
        let kept10 = self.bin(body, OP_BITWISE_AND, self.s64, kept, c3ff);
        let base_kept = self.bin(body, OP_BITWISE_OR, self.s64, base, kept10);
        let rounded = self.bin(body, OP_IADD, self.s64, base_kept, up);
        let normal = self.bin(body, OP_BITWISE_OR, self.s64, s, rounded);
        let inf = self.bin(body, OP_BITWISE_OR, self.s64, s, c7c00);
        let nan_v = {
            let nonzero = self.ine(body, m, c0);
            let nz = self.select(body, nonzero, c1, c0);
            self.bin(body, OP_BITWISE_OR, self.s64, inf, nz)
        };
        let r = self.select(body, big, inf, normal);
        let r = self.select(body, tiny, s, r);
        self.select(body, is_nan, nan_v, r)
    }

    /// Index of the most significant set bit of `x` (0 for zero, which the caller filters).
    /// A fixed six-step binary search: no 64-bit `GLSL.std.450` instruction, which some drivers
    /// do not implement (a 64-bit `FindSMsb` crashed the NVIDIA pipeline compiler).
    fn msb64(&mut self, body: &mut Vec<u32>, x: u32) -> u32 {
        let mut y = x;
        let mut r = self.c(0);
        let c0 = self.c(0);
        for sh in [32i64, 16, 8, 4, 2, 1] {
            let csh = self.c(sh);
            let t = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, y, csh);
            let nz = self.ine(body, t, c0);
            y = self.select(body, nz, t, y);
            let rp = self.bin(body, OP_IADD, self.s64, r, csh);
            r = self.select(body, nz, rp, r);
        }
        r
    }

    fn load(&mut self, body: &mut Vec<u32>, ptr: u32) -> u32 {
        let v = self.id();
        body.extend([(4 << 16) | OP_LOAD, self.s64, v, ptr]);
        v
    }

    fn store(&mut self, body: &mut Vec<u32>, ptr: u32, v: u32) {
        body.extend([(3 << 16) | OP_STORE, ptr, v]);
    }

    /// `acc += p << s` on the `(hi, lo)` pair of `s64` function variables, for `0 ≤ s < 64`.
    pub fn add_shifted(&mut self, body: &mut Vec<u32>, acc_lo: u32, acc_hi: u32, p: u32, s: u32) {
        let c1 = self.c(1);
        let c63 = self.c(63);
        let old_lo = self.load(body, acc_lo);
        let shifted_lo = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, p, s);
        let new_lo = self.bin(body, OP_IADD, self.s64, old_lo, shifted_lo);
        // shifted_hi = P >> (64 − s), via (P >> (63 − s)) >> 1 so s = 0 is defined.
        let inv = self.bin(body, OP_ISUB, self.s64, c63, s);
        let top = self.bin(body, OP_SHIFT_RIGHT_ARITHMETIC, self.s64, p, inv);
        let shifted_hi = self.bin(body, OP_SHIFT_RIGHT_ARITHMETIC, self.s64, top, c1);
        // carry = (new_lo as u64) < (old_lo as u64)
        let nlu = self.un(body, OP_BITCAST, self.u64, new_lo);
        let olu = self.un(body, OP_BITCAST, self.u64, old_lo);
        let carry_b = self.ult(body, nlu, olu);
        let c0 = self.c(0);
        let carry = self.select(body, carry_b, c1, c0);
        let old_hi = self.load(body, acc_hi);
        let tmp = self.bin(body, OP_IADD, self.s64, old_hi, shifted_hi);
        let new_hi = self.bin(body, OP_IADD, self.s64, tmp, carry);
        self.store(body, acc_lo, new_lo);
        self.store(body, acc_hi, new_hi);
    }

    /// The 64-bit word `(hi32 << 32) | lo32`, as `s64` (a bit pattern, not a magnitude).
    pub fn join_words(&mut self, body: &mut Vec<u32>, lo32: u32, hi32: u32) -> u32 {
        let c32 = self.c(32);
        let lo = self.widen_u(body, lo32);
        let hi = self.widen_u(body, hi32);
        let hi = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, hi, c32);
        self.bin(body, OP_BITWISE_OR, self.s64, lo, hi)
    }

    /// One block's `d·q·sx + lo·xs` into `(acc_hi, acc_lo)`.
    pub fn block(
        &mut self,
        body: &mut Vec<u32>,
        acc_lo: u32,
        acc_hi: u32,
        d_bits: u32,
        lo_bits: u32,
        sx: u32,
        q: u32,
        xs: u32,
    ) {
        let c48 = self.c(48);
        let d = self.widen_u(body, d_bits);
        let lo = self.widen_u(body, lo_bits);
        let sx = self.f32_to_f16_bits(body, sx);
        let (md, ed) = self.f16_parts(body, d);
        let (ms, es) = self.f16_parts(body, sx);
        let (ml, el) = self.f16_parts(body, lo);
        let q = self.widen_s(body, q);
        let xs = self.widen_s(body, xs);
        let mds = self.bin(body, OP_IMUL, self.s64, md, ms);
        let p = self.bin(body, OP_IMUL, self.s64, mds, q);
        let s = self.bin(body, OP_IADD, self.s64, ed, es);
        let s = self.bin(body, OP_IADD, self.s64, s, c48);
        self.add_shifted(body, acc_lo, acc_hi, p, s);
        let l = self.bin(body, OP_IMUL, self.s64, ml, xs);
        let s2 = self.bin(body, OP_IADD, self.s64, el, c48);
        self.add_shifted(body, acc_lo, acc_hi, l, s2);
    }

    /// The single rounding: the 128-bit accumulator at scale `2^-48` to `f32`, nearest-even.
    ///
    /// The integer magnitude is below `2^109`, so the result's exponent is in `[−48, 61]`,
    /// inside the f32 normal range. The body is `numeric::exact_fold::round_scaled_to_f32`.
    #[allow(clippy::too_many_lines)]
    pub fn round_to_f32(&mut self, body: &mut Vec<u32>, acc_lo: u32, acc_hi: u32) -> u32 {
        let c0 = self.c(0);
        let c1 = self.c(1);
        let c23 = self.c(23);
        let c31 = self.c(31);
        let c63 = self.c(63);
        let c64 = self.c(64);
        let c79 = self.c(79);
        let c7f = self.c(0x7f_ffff);
        let a_lo = self.load(body, acc_lo);
        let a_hi = self.load(body, acc_hi);
        let neg = self.slt(body, a_hi, c0);
        // magnitude: (hi, lo) = 0 − (a_hi, a_lo)
        let nlo = self.bin(body, OP_ISUB, self.s64, c0, a_lo);
        let nz = self.ine(body, a_lo, c0);
        let borrow = self.select(body, nz, c1, c0);
        let nhi0 = self.bin(body, OP_ISUB, self.s64, c0, a_hi);
        let nhi = self.bin(body, OP_ISUB, self.s64, nhi0, borrow);
        let mag_lo = self.select(body, neg, nlo, a_lo);
        let mag_hi = self.select(body, neg, nhi, a_hi);
        // h = 64 + FindSMsb(hi) when hi != 0, else FindSMsb(lo)
        let hi_nz = self.ine(body, mag_hi, c0);
        let msb_hi = self.msb64(body, mag_hi);
        let msb_hi64 = self.bin(body, OP_IADD, self.s64, msb_hi, c64);
        let msb_lo = self.msb64(body, mag_lo);
        let h = self.select(body, hi_nz, msb_hi64, msb_lo);
        let lt23 = self.slt(body, h, c23);
        let sh_r = self.bin(body, OP_ISUB, self.s64, h, c23);
        let ge64 = self.bin(body, OP_SGREATER_THAN_EQUAL, self.bool_t, sh_r, c64);
        let sr = self.bin(body, OP_BITWISE_AND, self.s64, sh_r, c63);
        // right shift of (hi:lo) by sr, for sh_r < 64
        let lo_a_hi = {
            let t = self.bin(body, OP_ISUB, self.s64, c63, sr);
            let t = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, mag_hi, t);
            self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, t, c1)
        };
        let lo_a = {
            let t = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, mag_lo, sr);
            self.bin(body, OP_BITWISE_OR, self.s64, t, lo_a_hi)
        };
        let hi_a = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, mag_hi, sr);
        // for sh_r >= 64
        let lo_b = {
            let t = self.bin(body, OP_ISUB, self.s64, sh_r, c64);
            self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, mag_hi, t)
        };
        let m_lo = self.select(body, ge64, lo_b, lo_a);
        let _ = hi_a;
        // 24 bits: the implicit leading 1 at bit 23 and the 23 fraction bits. Kept whole so the
        // round-to-even overflow (mant == 2^24) is visible; only the assembly masks the fraction.
        let mant_r = m_lo;
        // guard and sticky at bit sh_r − 1
        let gpos = self.bin(body, OP_ISUB, self.s64, sh_r, c1);
        let g_ge64 = self.bin(body, OP_SGREATER_THAN_EQUAL, self.bool_t, gpos, c64);
        let g_sr = self.bin(body, OP_BITWISE_AND, self.s64, gpos, c63);
        let g_word = self.select(body, g_ge64, mag_hi, mag_lo);
        let g_shifted = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, g_word, g_sr);
        let guard_r = self.bin(body, OP_BITWISE_AND, self.s64, g_shifted, c1);
        let mask = {
            let one = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, c1, g_sr);
            self.bin(body, OP_ISUB, self.s64, one, c1)
        };
        let s_word = self.bin(body, OP_BITWISE_AND, self.s64, g_word, mask);
        let low_word = self.select(body, g_ge64, mag_lo, c0);
        let s_all = self.bin(body, OP_BITWISE_OR, self.s64, s_word, low_word);
        let mut sticky_r = self.ine(body, s_all, c0);
        let no_frac = self.ieq(body, sh_r, c0);
        let zero64 = self.c(0);
        let guard_r = self.select(body, no_frac, zero64, guard_r);
        let not_no_frac = self.un(body, OP_LOGICAL_NOT, self.bool_t, no_frac);
        sticky_r = self.bin(body, OP_LOGICAL_AND, self.bool_t, not_no_frac, sticky_r);
        // h < 23: shift the low word left, no guard/sticky
        let sh_l = self.bin(body, OP_ISUB, self.s64, c23, h);
        let mant_l = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, mag_lo, sh_l);
        let mant = self.select(body, lt23, mant_l, mant_r);
        let guard = self.select(body, lt23, c0, guard_r);
        let not_lt = self.un(body, OP_LOGICAL_NOT, self.bool_t, lt23);
        let sticky = self.bin(body, OP_LOGICAL_AND, self.bool_t, not_lt, sticky_r);
        let lowbit = self.bin(body, OP_BITWISE_AND, self.s64, mant, c1);
        let odd = self.ine(body, lowbit, c0);
        let any = self.bin(body, OP_LOGICAL_OR, self.bool_t, sticky, odd);
        let guard_nz = self.ine(body, guard, c0);
        let round_up = self.bin(body, OP_LOGICAL_AND, self.bool_t, guard_nz, any);
        let inc = self.select(body, round_up, c1, c0);
        let mant2 = self.bin(body, OP_IADD, self.s64, mant, inc);
        let e = self.bin(body, OP_IADD, self.s64, h, c79);
        let c24 = self.c(1 << 24);
        let overflow = self.ieq(body, mant2, c24);
        let mant3 = {
            let shifted = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, mant2, c1);
            self.select(body, overflow, shifted, mant2)
        };
        let bump = self.select(body, overflow, c1, c0);
        let e2 = self.bin(body, OP_IADD, self.s64, e, bump);
        let mant_frac = self.bin(body, OP_BITWISE_AND, self.s64, mant3, c7f);
        let sign = {
            let s = self.select(body, neg, c1, c0);
            self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, s, c31)
        };
        let e23 = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, e2, c23);
        let bits = self.bin(body, OP_BITWISE_OR, self.s64, sign, e23);
        let bits = self.bin(body, OP_BITWISE_OR, self.s64, bits, mant_frac);
        let bits32 = self.un(body, OP_U_CONVERT, self.u32_ty, bits);
        let out = self.id();
        body.extend([(4 << 16) | OP_BITCAST, self.f32_ty, out, bits32]);
        let mag_zero = self.ieq(body, mag_hi, c0);
        let mag_zero2 = self.ieq(body, mag_lo, c0);
        let is_zero = self.bin(body, OP_LOGICAL_AND, self.bool_t, mag_zero, mag_zero2);
        let r = self.id();
        body.extend([
            (6 << 16) | OP_SELECT,
            self.f32_ty,
            r,
            is_zero,
            self.f32_zero,
            out,
        ]);
        r
    }
    /// Decode a finite f32 (in an `s64` bit pattern) to `(m, e)` with `value = m·2^e`.
    pub fn f32_parts(&mut self, body: &mut Vec<u32>, h: u32) -> (u32, u32) {
        let c0 = self.c(0);
        let c1 = self.c(1);
        let c23 = self.c(23);
        let c31 = self.c(31);
        let c255 = self.c(255);
        let c127 = self.c(127);
        let c150 = self.c(150);
        let c149 = self.c(149);
        let c7f = self.c(0x7f_ffff);
        let sign = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, h, c31);
        let exp = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, h, c23);
        let exp = self.bin(body, OP_BITWISE_AND, self.s64, exp, c255);
        let frac = self.bin(body, OP_BITWISE_AND, self.s64, h, c7f);
        let normal = self.ine(body, exp, c0);
        let c23m = self.c(1 << 23);
        let implicit = self.select(body, normal, c23m, c0);
        let m_abs = self.bin(body, OP_IADD, self.s64, frac, implicit);
        let e_norm = self.bin(body, OP_ISUB, self.s64, exp, c150);
        let e_sub = self.bin(body, OP_ISUB, self.s64, c0, c149);
        let e = self.select(body, normal, e_norm, e_sub);
        let neg = self.bin(body, OP_ISUB, self.s64, c0, m_abs);
        let is_neg = self.ieq(body, sign, c1);
        let m = self.select(body, is_neg, neg, m_abs);
        let _ = c127;
        (m, e)
    }

    /// `acc[0..6] += p << s` on six `s64` function variables, `0 ≤ s < 64·6 − 64`.
    ///
    /// Six words are unrolled (no dynamic indexing): word `j` receives `p`'s low part at `wi`,
    /// its sign-extended high part at `wi+1`, and the sign extension above that; the carry chain
    /// runs through all six.
    pub fn add_shifted6(&mut self, body: &mut Vec<u32>, acc: &[u32; 6], p: u32, s: u32) {
        let c0 = self.c(0);
        let c1 = self.c(1);
        let c63 = self.c(63);
        let c6 = self.c(6);
        let wi = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, s, c6);
        let bit = self.bin(body, OP_BITWISE_AND, self.s64, s, c63);
        let low = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, p, bit);
        let inv = self.bin(body, OP_ISUB, self.s64, c63, bit);
        let top = self.bin(body, OP_SHIFT_RIGHT_ARITHMETIC, self.s64, p, inv);
        let high = self.bin(body, OP_SHIFT_RIGHT_ARITHMETIC, self.s64, top, c1);
        let sign = self.bin(body, OP_SHIFT_RIGHT_ARITHMETIC, self.s64, p, c63);
        let mut carry = c0;
        for j in 0..6u32 {
            let cj = self.c(i64::from(j));
            let eq = self.ieq(body, wi, cj);
            let addend = if j == 0 {
                let zero = c0;
                self.select(body, eq, low, zero)
            } else {
                let cj1 = self.c(i64::from(j - 1));
                let eq1 = self.ieq(body, wi, cj1);
                let lt = self.slt(body, wi, cj1);
                let above = self.select(body, lt, sign, c0);
                let at1 = self.select(body, eq1, high, above);
                self.select(body, eq, low, at1)
            };
            let a = self.load(body, acc[j as usize]);
            let t1 = self.bin(body, OP_IADD, self.s64, a, addend);
            let au = self.un(body, OP_BITCAST, self.u64, a);
            let t1u = self.un(body, OP_BITCAST, self.u64, t1);
            let cb1 = self.ult(body, t1u, au);
            let t2 = self.bin(body, OP_IADD, self.s64, t1, carry);
            let t2u = self.un(body, OP_BITCAST, self.u64, t2);
            let cb2 = self.ult(body, t2u, t1u);
            let c1i = self.select(body, cb1, c1, c0);
            let c2i = self.select(body, cb2, c1, c0);
            carry = self.bin(body, OP_IADD, self.s64, c1i, c2i);
            self.store(body, acc[j as usize], t2);
        }
    }

    /// `acc[0..6] += addend[0..6]`, a full 384-bit two's-complement addend.
    pub fn add_words6(&mut self, body: &mut Vec<u32>, acc: &[u32], addend: &[u32; 6]) {
        let c0 = self.c(0);
        let c1 = self.c(1);
        let mut carry = c0;
        for j in 0..6 {
            let a = self.load(body, acc[j]);
            let t1 = self.bin(body, OP_IADD, self.s64, a, addend[j]);
            let au = self.un(body, OP_BITCAST, self.u64, a);
            let t1u = self.un(body, OP_BITCAST, self.u64, t1);
            let cb1 = self.ult(body, t1u, au);
            let t2 = self.bin(body, OP_IADD, self.s64, t1, carry);
            let t2u = self.un(body, OP_BITCAST, self.u64, t2);
            let cb2 = self.ult(body, t2u, t1u);
            let c1i = self.select(body, cb1, c1, c0);
            let c2i = self.select(body, cb2, c1, c0);
            carry = self.bin(body, OP_IADD, self.s64, c1i, c2i);
            self.store(body, acc[j], t2);
        }
    }

    /// One block's `d·q·sx + lo·xs` into the six-word accumulator, with `xs` the exact f32 sum.
    pub fn block6(
        &mut self,
        body: &mut Vec<u32>,
        acc: &[u32; 6],
        d_bits: u32,
        lo_bits: u32,
        sx: u32,
        q: u32,
        xs: u32,
    ) {
        let c173 = self.c(i64::from(crate::numeric::exact_fold::SCALE_BITS));
        let d = self.widen_u(body, d_bits);
        let lo = self.widen_u(body, lo_bits);
        let sx = self.f32_to_f16_bits(body, sx);
        let (md, ed) = self.f16_parts(body, d);
        let (ms, es) = self.f16_parts(body, sx);
        let (ml, el) = self.f16_parts(body, lo);
        let xs_bits = self.un(body, OP_BITCAST, self.u32_ty, xs);
        let xs64 = self.widen_u(body, xs_bits);
        let (mx, ex) = self.f32_parts(body, xs64);
        let q = self.widen_s(body, q);
        let mds = self.bin(body, OP_IMUL, self.s64, md, ms);
        let p = self.bin(body, OP_IMUL, self.s64, mds, q);
        let s = self.bin(body, OP_IADD, self.s64, ed, es);
        let s = self.bin(body, OP_IADD, self.s64, s, c173);
        self.add_shifted6(body, acc, p, s);
        let l = self.bin(body, OP_IMUL, self.s64, ml, mx);
        let s2 = self.bin(body, OP_IADD, self.s64, el, ex);
        let s2 = self.bin(body, OP_IADD, self.s64, s2, c173);
        self.add_shifted6(body, acc, l, s2);
    }

    /// Select `words[index]` among six SSA words by comparing the dynamic index to 0..5.
    fn pick6(&mut self, body: &mut Vec<u32>, words: &[u32; 6], index: u32) -> u32 {
        let c0 = self.c(0);
        let mut out = c0;
        for (j, &word) in words.iter().enumerate() {
            let cj = self.c(j as i64);
            let eq = self.ieq(body, index, cj);
            out = self.select(body, eq, word, out);
        }
        out
    }

    /// The single rounding of the six-word accumulator at scale `2^-173` to `f32`, nearest-even,
    /// including the subnormal range (`h ≤ 46`) and overflow.
    pub fn round6_to_f32(&mut self, body: &mut Vec<u32>, acc: &[u32]) -> u32 {
        let c0 = self.c(0);
        let c1 = self.c(1);
        let c6 = self.c(6);
        let c23 = self.c(23);
        let c24 = self.c(24);
        let c31 = self.c(31);
        let c46 = self.c(46);
        let c63 = self.c(63);
        let c64 = self.c(64);
        let c7f = self.c(0x7f_ffff);
        let c255 = self.c(255);
        let mut a = [0u32; 6];
        for j in 0..6 {
            a[j] = self.load(body, acc[j]);
        }
        let neg = self.slt(body, a[5], c0);
        // magnitude = 0 - a, by inverting and adding one
        let mut mag = [0u32; 6];
        let mut borrow = c1;
        for j in 0..6 {
            let cneg1 = self.c(-1);
            let inv = self.bin(body, OP_BITWISE_XOR, self.s64, a[j], cneg1);
            let sum = self.bin(body, OP_IADD, self.s64, inv, borrow);
            let invu = self.un(body, OP_BITCAST, self.u64, inv);
            let sumu = self.un(body, OP_BITCAST, self.u64, sum);
            let cb = self.ult(body, sumu, invu);
            mag[j] = self.select(body, neg, sum, a[j]);
            borrow = self.select(body, cb, c1, c0);
        }
        let or_prefix = {
            let mut out = [c0; 6];
            let mut run = c0;
            for j in 0..6 {
                run = self.bin(body, OP_BITWISE_OR, self.s64, run, mag[j]);
                out[j] = run;
            }
            out
        };
        let mut top = c0;
        let mut top_word = c0;
        for j in 0..6 {
            let nz = self.ine(body, mag[j], c0);
            let cj = self.c(j as i64);
            top = self.select(body, nz, cj, top);
            top_word = self.select(body, nz, mag[j], top_word);
        }
        let msb = self.msb64(body, top_word);
        let h = self.bin(body, OP_IMUL, self.s64, top, c64);
        let h = self.bin(body, OP_IADD, self.s64, h, msb);
        let e = self.bin(body, OP_ISUB, self.s64, h, c46);
        let is_sub = self.bin(body, OP_SLESS_THAN_EQUAL, self.bool_t, e, c0);

        // ── subnormal: the significand is A·2^-24, a 23-bit field at exponent 0 ──
        let sub_mant = {
            let w0 = mag[0];
            let w1 = mag[1];
            let lo = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, w0, c24);
            let c40 = self.c(40);
            let t = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, w1, c40);
            let field = self.bin(body, OP_BITWISE_OR, self.s64, lo, t);
            let mut m = self.bin(body, OP_BITWISE_AND, self.s64, field, c7f);
            let c23m = self.c(1 << 23);
            let guard = self.bin(body, OP_BITWISE_AND, self.s64, w0, c23m);
            let guard_nz = self.ine(body, guard, c0);
            let lowmask = self.c((1 << 23) - 1);
            let low = self.bin(body, OP_BITWISE_AND, self.s64, w0, lowmask);
            let sticky = self.ine(body, low, c0);
            let lowbit = self.bin(body, OP_BITWISE_AND, self.s64, m, c1);
            let odd = self.ine(body, lowbit, c0);
            let any = self.bin(body, OP_LOGICAL_OR, self.bool_t, sticky, odd);
            let up = self.bin(body, OP_LOGICAL_AND, self.bool_t, guard_nz, any);
            let inc = self.select(body, up, c1, c0);
            m = self.bin(body, OP_IADD, self.s64, m, inc);
            m
        };

        // ── normal: pos = h − 23 ──
        let pos = self.bin(body, OP_ISUB, self.s64, h, c23);
        let wi = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, pos, c6);
        let bit = self.bin(body, OP_BITWISE_AND, self.s64, pos, c63);
        let w0 = self.pick6(body, &mag, wi);
        let wi1 = self.bin(body, OP_IADD, self.s64, wi, c1);
        let w1 = self.pick6(body, &mag, wi1);
        let field = {
            let lo = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, w0, bit);
            let inv = self.bin(body, OP_ISUB, self.s64, c63, bit);
            let t = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, w1, inv);
            let t = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, t, c1);
            self.bin(body, OP_BITWISE_OR, self.s64, lo, t)
        };
        // 24 bits (implicit leading 1 at bit 23), so a round-to-even overflow is visible.
        let mant_r = field;
        let gpos = self.bin(body, OP_ISUB, self.s64, pos, c1);
        let gwi = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, gpos, c6);
        let gbit = self.bin(body, OP_BITWISE_AND, self.s64, gpos, c63);
        let gw = self.pick6(body, &mag, gwi);
        let gw_shifted = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, gw, gbit);
        let guard_r = self.bin(body, OP_BITWISE_AND, self.s64, gw_shifted, c1);
        let gmask = {
            let one = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, c1, gbit);
            self.bin(body, OP_ISUB, self.s64, one, c1)
        };
        let g_low = self.bin(body, OP_BITWISE_AND, self.s64, gw, gmask);
        let below = {
            let gwi_m1 = self.bin(body, OP_ISUB, self.s64, gwi, c1);
            let mut out = c0;
            for j in 0..6 {
                let cj = self.c(j as i64);
                let eq = self.ieq(body, gwi_m1, cj);
                out = self.select(body, eq, or_prefix[j], out);
            }
            let is_zero = self.ieq(body, gwi, c0);
            self.select(body, is_zero, c0, out)
        };
        let s_all = self.bin(body, OP_BITWISE_OR, self.s64, g_low, below);
        let sticky_r = self.ine(body, s_all, c0);
        let lowbit_r = self.bin(body, OP_BITWISE_AND, self.s64, mant_r, c1);
        let odd_r = self.ine(body, lowbit_r, c0);
        let any_r = self.bin(body, OP_LOGICAL_OR, self.bool_t, sticky_r, odd_r);
        let guard_nz = self.ine(body, guard_r, c0);
        let up = self.bin(body, OP_LOGICAL_AND, self.bool_t, guard_nz, any_r);
        let inc = self.select(body, up, c1, c0);
        let mant2 = self.bin(body, OP_IADD, self.s64, mant_r, inc);
        let c24b = self.c(1 << 24);
        let ovf = self.ieq(body, mant2, c24b);
        let mant3 = {
            let sh = self.bin(body, OP_SHIFT_RIGHT_LOGICAL, self.s64, mant2, c1);
            self.select(body, ovf, sh, mant2)
        };
        let bump = self.select(body, ovf, c1, c0);
        let e2 = self.bin(body, OP_IADD, self.s64, e, bump);

        let normal_field = {
            let ee = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, e2, c23);
            let mm = self.bin(body, OP_BITWISE_AND, self.s64, mant3, c7f);
            self.bin(body, OP_BITWISE_OR, self.s64, ee, mm)
        };
        let field = self.select(body, is_sub, sub_mant, normal_field);
        let sign = self.select(body, neg, c1, c0);
        let sign = self.bin(body, OP_SHIFT_LEFT_LOGICAL, self.s64, sign, c31);
        let bits = self.bin(body, OP_BITWISE_OR, self.s64, sign, field);
        let inf_field = self.c(0x7f80_0000);
        let overflow = self.bin(body, OP_SGREATER_THAN_EQUAL, self.bool_t, e2, c255);
        let not_sub = self.un(body, OP_LOGICAL_NOT, self.bool_t, is_sub);
        let overflow = self.bin(body, OP_LOGICAL_AND, self.bool_t, overflow, not_sub);
        let inf_bits = self.bin(body, OP_BITWISE_OR, self.s64, sign, inf_field);
        let bits = self.select(body, overflow, inf_bits, bits);
        let bits32 = self.un(body, OP_U_CONVERT, self.u32_ty, bits);
        let out = self.id();
        body.extend([(4 << 16) | OP_BITCAST, self.f32_ty, out, bits32]);
        let all = {
            let mut any = c0;
            for j in 0..6 {
                any = self.bin(body, OP_BITWISE_OR, self.s64, any, mag[j]);
            }
            self.ieq(body, any, c0)
        };
        let r = self.id();
        body.extend([
            (6 << 16) | OP_SELECT,
            self.f32_ty,
            r,
            all,
            self.f32_zero,
            out,
        ]);
        r
    }
}
