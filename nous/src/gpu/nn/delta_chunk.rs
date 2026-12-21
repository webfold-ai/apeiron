//! **The chunk affine monoid on the device** (Orca item 748): the WY/UT chunk of
//! `engine::mixer::delta_head_chunk`, its affine pair and the monoid's product and action, in the
//! same Q32.32 arithmetic and the same fixed bracketing as the host form, so the two are
//! bit-identical rather than close.
//!
//! **What is exact and why it can be.** The host form carries `i64` Q32.32 words and rounds every
//! product to `2^-40` (eight guard bits) in a checked `i128` accumulator. SPIR-V under Vulkan has
//! no 128-bit integer, so this module reproduces the `i128` value exactly from two 64-bit limbs
//! (`hi`, `lo`): a product `a·b` is the exact `(mulhi, mullo)` pair of 64-bit multiplies
//! (Hacker's Delight's `mulhs`/`mulhu` over 32-bit halves), a sum is `(hi₁+hi₂+carry, lo₁+lo₂)`,
//! and the one rounding is `(v + 2^{shift-1}) >> shift` with the carry into the high limb and the
//! arithmetic shift assembled from a logical shift of the low limb and a left shift of the high
//! one. Every operation is the host's, in the host's order, so the rounded word is the same word:
//! the test `nous/tests/gpu_delta_chunk.rs` asserts ZERO differing words, not a bound.
//!
//! **The three kernels.**
//!
//! * [`delta_chunk_module`] is [`crate::engine::delta_head_chunk`] for one head in one
//!   workgroup: the entry decode at `CHUNK_PREC`, the cumulative decays, the forward substitution
//!   `u`, the readouts and the composed exit state. Thread `j < dv` owns column `j` of the state
//!   and of `u`; the dots over the key width are re-walked by every thread in the host's `i`
//!   order, so each lane's value is the host's (redundant, not reduced: a tree reduction would be
//!   a different bracketing).
//! * [`delta_chunk_compose_module`] is [`crate::engine::delta_chunk_compose`]:
//!   `(A₂,B₂)∘(A₁,B₁) = (A₂A₁, A₂B₁ + B₂)`, one `round_shift_32` per word over the exact sum.
//! * [`delta_chunk_apply_module`] is [`crate::engine::delta_chunk_apply`]: `A·S + B`.
//!
//! The pair `(A, B)` itself is the host's definition - `dk + 1` runs of the chunk kernel on the
//! basis entries - so the driver runs [`delta_chunk_module`] `dk + 1` times; there is no second
//! formula to disagree with.
//!
//! **The refusal channel.** A kernel cannot return `Err`: binding `status` is one `u32` the host
//! zeroes before dispatch and the kernel sets to `1` from a lane whose composed state word leaves
//! `STATE_BOUND`, exactly where the host form returns `StepError::Overflow`. The `i128` width
//! itself is the host's derivation (`CHUNK_MAX`'s doc), not a device check.
//!
//! **The storage.** Words are `i64` in the storage buffer (the 64-bit chart `simt::hadamard`
//! already ships, with the `Int64` capability and the device's `shaderInt64` feature). Every
//! buffer is per head, the head index the high product of the layout each binding documents.

use super::*;
use crate::engine::STATE_BOUND;

// Opcodes this module needs beyond `super::*` (spirv.core.grammar.json).
const OP_BITCAST: u32 = 124; //             OpBitcast (type, result, operand)
const OP_ISUB: u32 = 130; //                OpISub (type, result, a, b)
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194; // OpShiftRightLogical (type, result, base, shift)
const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195; // OpShiftRightArithmetic (type, result, base, shift)
const OP_BITWISE_OR: u32 = 197; //          OpBitwiseOr (type, result, a, b)
const OP_I_EQUAL: u32 = 170; //             OpIEqual (bool type, result, a, b)
const OP_ULESS_THAN: u32 = 176; //          OpULessThan (bool type, result, a, b)
const OP_SGREATER_THAN: u32 = 173; //       OpSGreaterThan (bool type, result, a, b)
const OP_SLESS_THAN: u32 = 177; //          OpSLessThan (bool type, result, a, b)
const OP_LOGICAL_OR: u32 = 166; //          OpLogicalOr (bool type, result, a, b)

/// The four words of an `i64`-word module as bytes, little endian.
fn words_to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Kb {
    /// The signed 64-bit type.
    fn lt(&mut self) -> u32 {
        self.slong_ty()
    }
    /// The unsigned 64-bit type.
    fn ut(&mut self) -> u32 {
        self.ulong_ty()
    }
    /// An `i64` constant.
    fn lc(&mut self, v: i64) -> u32 {
        let t = self.lt();
        let id = self.id();
        let u = v as u64;
        self.ty(OP_CONSTANT, &[t, id, u as u32, (u >> 32) as u32]);
        id
    }
    /// A `u64` constant.
    fn uc(&mut self, v: u64) -> u32 {
        self.cu64(v)
    }
    /// `a · c` on the unsigned 32-bit index type with `c` a Rust constant (one borrow).
    fn imul_c(&mut self, a: u32, c: u32) -> u32 {
        let cc = self.cu(c);
        self.imul(a, cc)
    }
    fn bitcast_u(&mut self, v: u32) -> u32 {
        let t = self.ut();
        self.e(OP_BITCAST, t, &[v])
    }
    fn bitcast_l(&mut self, v: u32) -> u32 {
        let t = self.lt();
        self.e(OP_BITCAST, t, &[v])
    }
    fn l_add(&mut self, a: u32, b: u32) -> u32 {
        let t = self.lt();
        self.e(OP_IADD, t, &[a, b])
    }
    fn l_sub(&mut self, a: u32, b: u32) -> u32 {
        let t = self.lt();
        self.e(OP_ISUB, t, &[a, b])
    }
    fn u_add(&mut self, a: u32, b: u32) -> u32 {
        let t = self.ut();
        self.e(OP_IADD, t, &[a, b])
    }
    fn u_mul(&mut self, a: u32, b: u32) -> u32 {
        let t = self.ut();
        self.e(OP_IMUL, t, &[a, b])
    }
    fn u_shr(&mut self, a: u32, sh: u32) -> u32 {
        let t = self.ut();
        self.e(OP_SHIFT_RIGHT_LOGICAL, t, &[a, sh])
    }
    fn u_shl(&mut self, a: u32, sh: u32) -> u32 {
        let t = self.ut();
        self.e(OP_SHIFT_LEFT_LOGICAL, t, &[a, sh])
    }
    fn u_and(&mut self, a: u32, b: u32) -> u32 {
        let t = self.ut();
        self.e(OP_BITWISE_AND, t, &[a, b])
    }
    fn u_or(&mut self, a: u32, b: u32) -> u32 {
        let t = self.ut();
        self.e(OP_BITWISE_OR, t, &[a, b])
    }
    fn u_lt(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_ULESS_THAN, t, &[a, b])
    }
    fn u_eq(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_I_EQUAL, t, &[a, b])
    }
    fn l_gt(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_SGREATER_THAN, t, &[a, b])
    }
    fn l_lt(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_SLESS_THAN, t, &[a, b])
    }
    fn lor_b(&mut self, a: u32, b: u32) -> u32 {
        let t = self.bool_t;
        self.e(OP_LOGICAL_OR, t, &[a, b])
    }
    fn select_u64(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        let t = self.ut();
        self.e(OP_SELECT, t, &[cond, a, b])
    }
    fn select_i64(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        let t = self.lt();
        self.e(OP_SELECT, t, &[cond, a, b])
    }
    fn l_mul(&mut self, a: u32, b: u32) -> u32 {
        let t = self.lt();
        self.e(OP_IMUL, t, &[a, b])
    }
    fn l_ashr(&mut self, a: u32, sh: u32) -> u32 {
        let t = self.lt();
        self.e(OP_SHIFT_RIGHT_ARITHMETIC, t, &[a, sh])
    }
    fn u_sub(&mut self, a: u32, b: u32) -> u32 {
        let t = self.uint;
        self.e(OP_ISUB, t, &[a, b])
    }
    /// A function-scope variable of the signed 64-bit type.
    fn fvar_l(&mut self) -> u32 {
        if self.ptr_fn_l == 0 {
            let ptr = self.id();
            let l = self.lt();
            self.ty(OP_TYPE_POINTER, &[ptr, SC_FUNCTION, l]);
            self.ptr_fn_l = ptr;
        }
        let t = self.ptr_fn_l;
        self.fvar(t)
    }
    /// A function-scope variable of the unsigned 64-bit type.
    fn fvar_ul(&mut self) -> u32 {
        if self.ptr_fn_ul == 0 {
            let ptr = self.id();
            let u = self.ut();
            self.ty(OP_TYPE_POINTER, &[ptr, SC_FUNCTION, u]);
            self.ptr_fn_ul = ptr;
        }
        let t = self.ptr_fn_ul;
        self.fvar(t)
    }
    fn load_l(&mut self, buf: u32, idx: u32) -> u32 {
        let (ptr, l) = (self.ptr_sb_l, self.lt());
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[buf, c0, idx]);
        self.e(OP_LOAD, l, &[p])
    }
    fn store_l(&mut self, buf: u32, idx: u32, v: u32) {
        let ptr = self.ptr_sb_l;
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[buf, c0, idx]);
        self.ins(OP_STORE, &[p, v]);
    }
    fn store_u32(&mut self, buf: u32, idx: u32, v: u32) {
        let ptr = self.ptr_sb_u;
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[buf, c0, idx]);
        self.ins(OP_STORE, &[p, v]);
    }
    /// `OpControlBarrier` at Workgroup scope, acquire-release over storage-buffer and workgroup
    /// memory (0x148 = AcquireRelease | UniformMemory | WorkgroupMemory): a lane's status-word
    /// write in the storage buffer is visible to the workgroup's other lanes after it.
    fn wg_barrier_refusal(&mut self) {
        let sc = self.cu(2); // Workgroup
        let sem = self.cu(0x148);
        self.ins(OP_CONTROL_BARRIER, &[sc, sc, sem]);
    }
    /// An SSBO of `i64` at (set 0, `binding`).
    fn ssbo_l(&mut self, binding: u32) -> u32 {
        if self.ptr_sb_l == 0 {
            let rta = self.id();
            let buf = self.id();
            let ptr_buf = self.id();
            let ptr_el = self.id();
            let l = self.lt();
            self.ty(OP_TYPE_RUNTIME_ARRAY, &[rta, l]);
            self.ty(OP_TYPE_STRUCT, &[buf, rta]);
            self.ty(OP_TYPE_POINTER, &[ptr_buf, SC_STORAGE_BUFFER, buf]);
            self.ty(OP_TYPE_POINTER, &[ptr_el, SC_STORAGE_BUFFER, l]);
            self.deco(&[OP_DECORATE, rta, DEC_ARRAY_STRIDE, 8]);
            self.deco(&[OP_DECORATE, buf, DEC_BLOCK]);
            self.deco(&[OP_MEMBER_DECORATE, buf, 0, DEC_OFFSET, 0]);
            self.ptr_sb_l = ptr_el;
            self.ptr_sb_buf_l = ptr_buf;
        }
        let pbl = self.ptr_sb_buf_l;
        let var = self.id();
        self.ty(OP_VARIABLE, &[pbl, var, SC_STORAGE_BUFFER]);
        self.deco(&[OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        self.deco(&[OP_DECORATE, var, DEC_BINDING, binding]);
        var
    }

    fn load_var_l(&mut self, var: u32) -> u32 {
        let l = self.lt();
        self.e(OP_LOAD, l, &[var])
    }
    fn load_var_ul(&mut self, var: u32) -> u32 {
        let u = self.ut();
        self.e(OP_LOAD, u, &[var])
    }

    /// The exact signed product `a·b` as `(hi, lo)` limbs (`hi` signed, `lo` unsigned):
    /// Hacker's Delight's `mulhs`/`mulhu` over the 32-bit halves, the high halves SIGNED (an
    /// arithmetic shift), the low ones unsigned.
    fn mul64(&mut self, a: u32, b: u32) -> (u32, u32) {
        let au = self.bitcast_u(a);
        let bu = self.bitcast_u(b);
        let c32 = self.uc(32);
        let mask = self.uc(0xFFFF_FFFF);
        let alo = self.u_and(au, mask);
        let ahi = self.l_ashr(a, c32);
        let blo = self.u_and(bu, mask);
        let bhi = self.l_ashr(b, c32);
        let w0 = self.u_mul(alo, blo);
        let w0_hi = self.u_shr(w0, c32);
        let blo_l = self.bitcast_l(blo);
        let ahi_blo = self.l_mul(ahi, blo_l);
        let w0_hi_l = self.bitcast_l(w0_hi);
        let t = self.l_add(ahi_blo, w0_hi_l);
        let t_u = self.bitcast_u(t);
        let w1 = self.u_and(t_u, mask);
        let w2 = self.l_ashr(t, c32);
        let alo_l = self.bitcast_l(alo);
        let alo_bhi = self.l_mul(alo_l, bhi);
        let w1_l = self.bitcast_l(w1);
        let w1b = self.l_add(alo_bhi, w1_l);
        let hi_a = self.l_mul(ahi, bhi);
        let hi_b = self.l_add(hi_a, w2);
        let w1b_hi = self.l_ashr(w1b, c32);
        let hi = self.l_add(hi_b, w1b_hi);
        let w1b_u = self.bitcast_u(w1b);
        let w1b_lo = self.u_shl(w1b_u, c32);
        let w0_lo = self.u_and(w0, mask);
        let lo = self.u_add(w1b_lo, w0_lo);
        (hi, lo)
    }

    /// `(hi, lo) + (hi2, lo2)` on the 128-bit value, with the carry out of the low limb.
    fn add128(&mut self, hi: u32, lo: u32, hi2: u32, lo2: u32) -> (u32, u32) {
        let lo3 = self.u_add(lo, lo2);
        let carry = self.u_lt(lo3, lo);
        let c1 = self.uc(1);
        let c0 = self.uc(0);
        let carry64 = self.select_u64(carry, c1, c0);
        let carry_s = self.bitcast_l(carry64);
        let hi_a = self.l_add(hi, hi2);
        let hi3 = self.l_add(hi_a, carry_s);
        (hi3, lo3)
    }

    /// `round((hi:lo) / 2^shift)`, ties upward, `1 ≤ shift < 64`: the host's
    /// `(v + 2^{shift-1}) >> shift` on the exact 128-bit value, the result in `i64`.
    fn round128(&mut self, hi: u32, lo: u32, shift: u32) -> u32 {
        let half = self.uc(1u64 << (shift - 1));
        let lo2 = self.u_add(lo, half);
        let carry = self.u_lt(lo2, lo);
        let c1 = self.uc(1);
        let c0 = self.uc(0);
        let carry64 = self.select_u64(carry, c1, c0);
        let carry_s = self.bitcast_l(carry64);
        let hi2 = self.l_add(hi, carry_s);
        let cshift = self.uc(u64::from(shift));
        let ccompl = self.uc(u64::from(64 - shift));
        let rlo = self.u_shr(lo2, cshift);
        let hi_u = self.bitcast_u(hi2);
        let rhi = self.u_shl(hi_u, ccompl);
        let r = self.u_or(rlo, rhi);
        self.bitcast_l(r)
    }

    /// `round(a·b / 2^shift)` - the host's one rounding of one exact product.
    fn narrow_mul(&mut self, a: u32, b: u32, shift: u32) -> u32 {
        let (hi, lo) = self.mul64(a, b);
        self.round128(hi, lo, shift)
    }
    /// `round(a·b / 2^{64-CHUNK_PREC})`: two Q32.32 words at the chunk precision.
    fn mul_q32_prec(&mut self, a: u32, b: u32) -> u32 {
        self.narrow_mul(a, b, 64 - 40)
    }
    /// `round(a·b / 2^32)`: a precision word times a Q32.32 word, or two Q32.32 words.
    fn mul_prec_q32(&mut self, a: u32, b: u32) -> u32 {
        self.narrow_mul(a, b, 32)
    }
    /// `round(a·b / 2^40)`: two precision words.
    fn mul_prec(&mut self, a: u32, b: u32) -> u32 {
        self.narrow_mul(a, b, 40)
    }

    /// The exact `Σ_i a[abase + i·astride]·b[bbase + i]` over `n` terms (`n` a Rust constant:
    /// the loop is unrolled into one SSA chain, no function variable and no loop), accumulated in
    /// the `(hi, lo)` limbs in ascending `i` order (the host's one bracketing), then narrowed by
    /// `shift`.
    #[allow(
        clippy::too_many_arguments,
        reason = "two buffers, two bases, a stride, a length and a shift"
    )]
    fn dot_narrow(
        &mut self,
        a: u32,
        abase: u32,
        astride: u32,
        b: u32,
        bbase: u32,
        n: u32,
        shift: u32,
    ) -> u32 {
        let mut hi = self.lc(0);
        let mut lo = self.uc(0);
        for i in 0..n {
            let ioff = self.imul_c(astride, i);
            let ai = self.iadd(abase, ioff);
            let ci = self.cu(i);
            let bi = self.iadd(bbase, ci);
            let x = self.load_l(a, ai);
            let y = self.load_l(b, bi);
            let (ph, pl) = self.mul64(x, y);
            let (h1, l1) = self.add128(hi, lo, ph, pl);
            hi = h1;
            lo = l1;
        }
        self.round128(hi, lo, shift)
    }
}

/// The workgroup width is one lane per value column, `dv`; the Vulkan limit is the refusal.

fn local(dv: u32) {
    assert!(dv >= 1 && dv <= 1024, "the value width is 1..=1024");
}

/// **The WY/UT chunk for one head** - [`crate::engine::delta_head_chunk`], bit-identical.
///
/// Thread `j` of the workgroup owns column `j` of the `dk × dv` state and of the substitution's
/// `u`; the dots over `dk` are re-walked by every thread in the host's ascending order (the
/// value is the host's; a reduction tree would be another bracketing). The workgroup is
/// dispatched once per head, `(dv, heads)`.
///
/// Bindings, every word `i64` Q32.32 and every buffer per head (head `h` at `h·stride`):
/// 0 = `s` (`dk × dv`, row major, read and written), 1 = `c` (one word, the deferred decay,
/// read only: the exit state is real, so the caller sets `c = 1` after the dispatch), 2 = `q` (`chunk × dk`), 3 = `k` (`chunk × dk`), 4 = `v` (`chunk × dv`),
/// 5 = `decay` (`chunk`), 6 = `beta` (`chunk`), 7 = `out` (`chunk × dv`, written), 8 = `u`
/// (`chunk × dv` scratch), 9 = `nr` (`u32`, the rows present, `2..=chunk`), 10 = `status`
/// (`u32`, ONE WORD PER HEAD, zeroed by the host, set to 1 on a refusal), 11 = `s0`
/// (`dk × dv` scratch, the entry decode at `CHUNK_PREC`).
///
/// **The refusal channel.** The host form returns `Err` before it writes the state when `c <= 0`,
/// when an entry state word is beyond `STATE_BOUND`, or when an exit state word is. `status[h]`
/// is set for each of those, and `s` is left untouched on a refusal (the exit words go to the
/// `s0` scratch and are copied to `s` only when the whole workgroup reports 0; `out` is undefined
/// on a refusal, as the host returns no readout). The host's checked intermediate widths are
/// unreachable for an admissible geometry (`CHUNK_MAX`'s derivation), so they have no device
/// check.
///
/// `chunk == 1` is outside the form: [`crate::engine::delta_head_chunk`] delegates it to
/// [`crate::engine::delta_head_step_ref`], a different arithmetic with no composition to
/// amortise. A dispatch with `nr < 2` is refused (`status[h] = 1`, no state write); the caller
/// runs the per-token rule for a 1-row tail.
///
/// # Panics
///
/// At module construction when `chunk < 2`, or `dv` outside `1..=1024`.
#[allow(
    clippy::too_many_lines,
    reason = "one kernel; the loop nests are the host form's"
)]
pub fn delta_chunk_module(dk: u32, dv: u32, chunk: u32) -> Vec<u32> {
    assert!(chunk >= 2 && chunk <= 1024, "the chunk is 2..=1024 rows");
    local(dv);
    let mut k = Kb::new();
    let s = k.ssbo_l(0);
    let cbuf = k.ssbo_l(1);
    let q = k.ssbo_l(2);
    let kb = k.ssbo_l(3);
    let vb = k.ssbo_l(4);
    let dec = k.ssbo_l(5);
    let bet = k.ssbo_l(6);
    let out = k.ssbo_l(7);
    let u = k.ssbo_l(8);
    let nr = k.ssbo_u(9);
    let status = k.ssbo_u(10);
    let s0b = k.ssbo_l(11);

    let tid = k.gid_comp(0);
    let h = k.gid_comp(1);
    let c0 = k.cu(0);
    let n = k.load_u(nr, c0);
    let hdv = k.imul_c(h, dv);
    let hdd = k.imul_c(h, dk * dv);
    let hcq = k.imul_c(h, chunk * dk);
    let hcv = k.imul_c(h, chunk * dv);
    let hcc = k.imul_c(h, chunk);
    let one = k.lc(1i64 << 40);
    // the refusal flag: every bound the host checks accumulates here (0 or 1), and one status
    // write follows the loop; a per-word branch and store in the loops overflowed the driver's
    // shader compiler on the wide module (vkCreateComputePipelines VK_ERROR_UNKNOWN)
    let badf = k.fvar_l();
    let l0 = k.lc(0);
    k.store_var(badf, l0);

    // the entry state decoded to the chunk precision: s0[i][j] = round(s[i][j]·c / 2^32)
    // `c` is one word per head, so its index is the head itself (not the chunk's row stride)
    let chi = k.iadd(h, c0);
    let cv = k.load_l(cbuf, chi);
    // the host's entry refusals, before any write: `c <= 0` and a 1-row chunk (the host
    // delegates it to the per-token rule, a different arithmetic) set this head's status, and the
    // exit-state copy at the end is skipped
    let c1 = k.lc(1);
    let cbad = k.l_lt(cv, c1);
    let n2 = k.cu(2);
    let nbad = k.u_lt(n, n2);
    let cn = k.lor_b(cbad, nbad);
    let prev = k.load_var_l(badf);
    let l1 = k.lc(1);
    let next = k.select_i64(cn, l1, prev);
    k.store_var(badf, next);
    let cdv = k.cu(dv);
    let cdk = k.cu(dk);
    k.loop_u(c0, cdk, |mut k, i| {
        let cdv = k.cu(dv);
        let off = k.imul(i, cdv);
        let idx = k.iadd(hdd, off);
        let idx = k.iadd(idx, tid);
        let sv = k.load_l(s, idx);
        // the host checks the entry state against the bound before it decodes a word
        let bound = k.lc(STATE_BOUND);
        let nbound = k.lc(-STATE_BOUND);
        let over = k.l_gt(sv, bound);
        let under = k.l_lt(sv, nbound);
        let bad = k.lor_b(over, under);
        let prev = k.load_var_l(badf);
        let l1 = k.lc(1);
        let next = k.select_i64(bad, l1, prev);
        k.store_var(badf, next);
        let s0 = k.mul_q32_prec(sv, cv);
        k.store_l(s0b, idx, s0);
        k
    });

    // the cumulative decay G_t, carried in a local word as the host's `g` vector is walked
    let gprev = k.fvar_l();
    k.store_var(gprev, one);
    k.loop_u(c0, n, |mut k, t| {
        let c0 = k.cu(0);
        let cdv = k.cu(dv);
        let cdk = k.cu(dk);
        let one = k.lc(1i64 << 40);
        let g_prev = k.load_var_l(gprev);
        let ti = k.iadd(hcc, t);
        let alpha = k.load_l(dec, ti);
        let g_t = k.mul_prec_q32(g_prev, alpha);
        k.store_var(gprev, g_t);

        // α_t β_t and β_t G_{t−1}
        let beta = k.load_l(bet, ti);
        let ab = k.mul_q32_prec(beta, alpha);
        let bg = k.mul_prec(ab, g_prev);

        let toff = k.imul(t, cdk);
        let kt = k.iadd(hcq, toff);
        let col = k.iadd(hdd, tid);
        let tv = k.imul(t, cdv);
        let vrow = k.iadd(hcv, tv);
        let vi = k.iadd(vrow, tid);
        // the entry read S0ᵀ k_t, column j
        let s0k = k.dot_narrow(s0b, col, cdv, kb, kt, dk, 32);

        // u_t = β v_t − β G_{t−1} (S0ᵀk_t)
        let vt = k.load_l(vb, vi);
        let bv = k.mul_q32_prec(beta, vt);
        let bgk = k.mul_prec(bg, s0k);
        let ut = k.fvar_l();
        let rhs = k.l_sub(bv, bgk);
        k.store_var(ut, rhs);

        // forward substitution, D(t−1←t−1) = 1 walking j downward
        let d = k.fvar_l();
        k.store_var(d, one);
        let jj = k.fvar_u();
        k.store_var(jj, t);
        k.loop_u(c0, t, |mut k, _| {
            let cdk = k.cu(dk);
            let cdv = k.cu(dv);
            let jv = k.load_var_u(jj);
            let c1 = k.cu(1);
            let j2 = k.u_sub(jv, c1);
            k.store_var(jj, j2);
            let jo = k.imul(j2, cdk);
            let kj = k.iadd(hcq, jo);
            let c1 = k.cu(1);
            let dot = k.dot_narrow(kb, kj, c1, kb, kt, dk, 64 - 40);
            let dvv = k.load_var_l(d);
            let ab_d = k.mul_prec(ab, dvv);
            let coef = k.mul_prec(ab_d, dot);
            let jo2 = k.imul(j2, cdv);
            let uj0 = k.iadd(hcv, jo2);
            let uj = k.iadd(uj0, tid);
            let ujv = k.load_l(u, uj);
            let term = k.mul_prec(coef, ujv);
            let cur = k.load_var_l(ut);
            let next = k.l_sub(cur, term);
            k.store_var(ut, next);
            let di = k.iadd(hcc, j2);
            let alphaj = k.load_l(dec, di);
            let dnext = k.mul_prec_q32(dvv, alphaj);
            k.store_var(d, dnext);
            k
        });
        let utv = k.load_var_l(ut);
        k.store_l(u, vi, utv);

        // the readout o_t = G_t(S0ᵀq_t) + Σ_{j≤t} D(t←j)(k_jᵀq_t) u_j
        let qt = k.iadd(hcq, toff);
        let s0q = k.dot_narrow(s0b, col, cdv, q, qt, dk, 32);
        let ot = k.fvar_l();
        let o0 = k.mul_prec(g_t, s0q);
        k.store_var(ot, o0);
        let d2 = k.fvar_l();
        k.store_var(d2, one);
        let jj2 = k.fvar_u();
        let c1 = k.cu(1);
        let tp1 = k.iadd(t, c1);
        k.store_var(jj2, tp1);
        k.loop_u(c0, tp1, |mut k, _| {
            let cdk = k.cu(dk);
            let jv = k.load_var_u(jj2);
            let c1 = k.cu(1);
            let j2 = k.u_sub(jv, c1);
            k.store_var(jj2, j2);
            let jo = k.imul(j2, cdk);
            let kj = k.iadd(hcq, jo);
            let c1 = k.cu(1);
            let dot = k.dot_narrow(kb, kj, c1, q, qt, dk, 64 - 40);
            let dvv = k.load_var_l(d2);
            let coef = k.mul_prec(dvv, dot);
            let jo2 = k.imul(j2, cdv);
            let uj0 = k.iadd(hcv, jo2);
            let uj = k.iadd(uj0, tid);
            let ujv = k.load_l(u, uj);
            let term = k.mul_prec(coef, ujv);
            let cur = k.load_var_l(ot);
            let next = k.l_add(cur, term);
            k.store_var(ot, next);
            // the host rounds d only between the terms (j > 0)
            let c0 = k.cu(0);
            let is_j0 = k.u_eq(j2, c0);
            let di = k.iadd(hcc, j2);
            let alphaj = k.load_l(dec, di);
            let dnext = k.mul_prec_q32(dvv, alphaj);
            let chosen = k.select_i64(is_j0, dvv, dnext);
            k.store_var(d2, chosen);
            k
        });
        let otv = k.load_var_l(ot);
        // the readout is narrowed once to Q32.32, as the host's `next_o` is
        let c63 = k.uc(63);
        let o_hi = k.l_ashr(otv, c63);
        let o_lo = k.bitcast_u(otv);
        let o = k.round128(o_hi, o_lo, 8);
        k.store_l(out, vi, o);
        k
    });

    // the exit state: S_C = G_{C−1}S_0 + Σ_j D(C−1←j) k_j u_jᵀ, narrowed once. The sum is the
    // host's `i128` (terms of up to 2^56 over 128 rows overflow `i64`), carried as two limbs.
    let glast = k.load_var_l(gprev);
    let cdk2 = k.cu(dk);
    k.loop_u(c0, cdk2, |mut k, i| {
        let c0 = k.cu(0);
        let cdv = k.cu(dv);
        let one = k.lc(1i64 << 40);
        let ioff = k.imul(i, cdv);
        let idx0 = k.iadd(hdd, ioff);
        let idx = k.iadd(idx0, tid);
        let s0v = k.load_l(s0b, idx);
        let acc_h = k.fvar_l();
        let acc_l = k.fvar_ul();
        let a0 = k.mul_prec(glast, s0v);
        let c63 = k.uc(63);
        let a0_hi = k.l_ashr(a0, c63);
        let a0_lo = k.bitcast_u(a0);
        k.store_var(acc_h, a0_hi);
        k.store_var(acc_l, a0_lo);
        let d = k.fvar_l();
        k.store_var(d, one);
        let jj = k.fvar_u();
        // the host is called with its chunk equal to the rows present: the walk starts at `n`
        k.store_var(jj, n);
        k.loop_u(c0, n, |mut k, _| {
            let cdk = k.cu(dk);
            let cdv = k.cu(dv);
            let jv = k.load_var_u(jj);
            let c1 = k.cu(1);
            let j2 = k.u_sub(jv, c1);
            k.store_var(jj, j2);
            let ki0 = k.imul(j2, cdk);
            let ki1 = k.iadd(hcq, ki0);
            let ki = k.iadd(ki1, i);
            let kv = k.load_l(kb, ki);
            let uj0 = k.imul(j2, cdv);
            let uj1 = k.iadd(hcv, uj0);
            let uj = k.iadd(uj1, tid);
            let uv = k.load_l(u, uj);
            let p = k.mul_prec_q32(kv, uv);
            let dvv = k.load_var_l(d);
            let term = k.mul_prec(dvv, p);
            let c63 = k.uc(63);
            let term_hi = k.l_ashr(term, c63);
            let term_lo = k.bitcast_u(term);
            let h0 = k.load_var_l(acc_h);
            let l0 = k.load_var_ul(acc_l);
            let (h1, l1) = k.add128(h0, l0, term_hi, term_lo);
            k.store_var(acc_h, h1);
            k.store_var(acc_l, l1);
            let di = k.iadd(hcc, j2);
            let alphaj = k.load_l(dec, di);
            let dnext = k.mul_prec_q32(dvv, alphaj);
            k.store_var(d, dnext);
            k
        });
        let ah = k.load_var_l(acc_h);
        let al = k.load_var_ul(acc_l);
        // one narrowing to Q32.32: round(a / 2^8); a word beyond the bound sets the status
        let v = k.round128(ah, al, 8);
        let bound = k.lc(STATE_BOUND);
        let nbound = k.lc(-STATE_BOUND);
        let over = k.l_gt(v, bound);
        let under = k.l_lt(v, nbound);
        let bad = k.lor_b(over, under);
        let prev = k.load_var_l(badf);
        let l1 = k.lc(1);
        let next = k.select_i64(bad, l1, prev);
        k.store_var(badf, next);
        // the exit word goes to the scratch, not to `s`: the host leaves `s` untouched on a
        // refusal, and whether any lane refused is known only after the barrier below
        k.store_l(s0b, idx, v);
        k
    });
    // the host writes the exit state only when every word fits: the workgroup agrees on the
    // status first, then each lane copies its column of the scratch into the state
    let bv = k.load_var_l(badf);
    let l0 = k.lc(0);
    let anybad = k.l_gt(bv, l0);
    k.iff(anybad, |mut k| {
        let c1 = k.cu(1);
        k.store_u32(status, h, c1);
        k
    });
    k.wg_barrier_refusal();
    let st = k.load_u(status, h);
    let c0 = k.cu(0);
    let ok = k.u_eq(st, c0);
    k.iff(ok, |mut k| {
        let c0 = k.cu(0);
        let cdk = k.cu(dk);
        k.loop_u(c0, cdk, |mut k, i| {
            let cdv = k.cu(dv);
            let ioff = k.imul(i, cdv);
            let idx0 = k.iadd(hdd, ioff);
            let idx = k.iadd(idx0, tid);
            let x = k.load_l(s0b, idx);
            k.store_l(s, idx, x);
            k
        });
        k
    });
    k.finish(dv)
}

/// [`delta_chunk_module`] as bytes.
pub fn delta_chunk_bytes(dk: u32, dv: u32, chunk: u32) -> Vec<u8> {
    words_to_bytes(&delta_chunk_module(dk, dv, chunk))
}

/// **The monoid's product** - [`crate::engine::delta_chunk_compose`], bit-identical:
/// `(A₂,B₂)∘(A₁,B₁) = (A₂A₁, A₂B₁ + B₂)`, every product `round(·/2^32)` over the exact sum.
///
/// Thread `j` computes `A[r][j]` and `B[r][j]` for every row, the sums over `m < dk` in
/// ascending order. Bindings, every word `i64`, per head: 0 = `A₂.lin` (`dk²`), 1 = `A₂.off`
/// (`dk·dv`), 2 = `A₁.lin`, 3 = `A₁.off`, 4 = `out.lin` (written), 5 = `out.off` (written).
///
/// # Panics
///
/// At module construction when `dv` is outside `1..=1024`.
pub fn delta_chunk_compose_module(dk: u32, dv: u32) -> Vec<u32> {
    local(dv);
    let mut k = Kb::new();
    let a2l = k.ssbo_l(0);
    let a2o = k.ssbo_l(1);
    let a1l = k.ssbo_l(2);
    let a1o = k.ssbo_l(3);
    let ol = k.ssbo_l(4);
    let oo = k.ssbo_l(5);
    let tid = k.gid_comp(0);
    let h = k.gid_comp(1);
    let c0 = k.cu(0);
    let cdk = k.cu(dk);
    let cdv = k.cu(dv);
    let hdk = k.imul_c(h, dk * dk);
    let hdv = k.imul_c(h, dk * dv);
    // A = A₂·A₁, one column a lane, strided so every column of the dk-wide map is covered
    k.loop_step(tid, cdk, cdv, |k, cidx| {
        let c0 = k.cu(0);
        let cdk = k.cu(dk);
        k.loop_u(c0, cdk, |mut k, r| {
            let cdk = k.cu(dk);
            let rdk = k.imul(r, cdk);
            let row2 = k.iadd(hdk, rdk);
            let acc_h = k.fvar_l();
            let acc_l = k.fvar_ul();
            let z = k.lc(0);
            let uz = k.uc(0);
            k.store_var(acc_h, z);
            k.store_var(acc_l, uz);
            k.loop_u(c0, cdk, |mut k, m| {
                let cdk = k.cu(dk);
                let xidx = k.iadd(row2, m);
                let x = k.load_l(a2l, xidx);
                let mr = k.imul(m, cdk);
                let mrow = k.iadd(hdk, mr);
                let mcol = k.iadd(mrow, cidx);
                let y = k.load_l(a1l, mcol);
                let (ph, pl) = k.mul64(x, y);
                let h0 = k.load_var_l(acc_h);
                let l0 = k.load_var_ul(acc_l);
                let (h1, l1) = k.add128(h0, l0, ph, pl);
                k.store_var(acc_h, h1);
                k.store_var(acc_l, l1);
                k
            });
            let ah = k.load_var_l(acc_h);
            let al = k.load_var_ul(acc_l);
            let v = k.round128(ah, al, 32);
            let outidx = k.iadd(row2, cidx);
            k.store_l(ol, outidx, v);
            k
        });
    });
    // B = A₂·B₁ + B₂, column tid
    k.loop_u(c0, cdk, |mut k, r| {
        let c0 = k.cu(0);
        let cdk = k.cu(dk);
        let cdv = k.cu(dv);
        let rdk = k.imul(r, cdk);
        let row2 = k.iadd(hdk, rdk);
        let acc_h = k.fvar_l();
        let acc_l = k.fvar_ul();
        let z = k.lc(0);
        let uz = k.uc(0);
        k.store_var(acc_h, z);
        k.store_var(acc_l, uz);
        k.loop_u(c0, cdk, |mut k, m| {
            let cdv = k.cu(dv);
            let xidx = k.iadd(row2, m);
            let x = k.load_l(a2l, xidx);
            let mr = k.imul(m, cdv);
            let mrow = k.iadd(hdv, mr);
            let mcol = k.iadd(mrow, tid);
            let y = k.load_l(a1o, mcol);
            let (ph, pl) = k.mul64(x, y);
            let h0 = k.load_var_l(acc_h);
            let l0 = k.load_var_ul(acc_l);
            let (h1, l1) = k.add128(h0, l0, ph, pl);
            k.store_var(acc_h, h1);
            k.store_var(acc_l, l1);
            k
        });
        let ah = k.load_var_l(acc_h);
        let al = k.load_var_ul(acc_l);
        let scaled = k.round128(ah, al, 32);
        let roff = k.imul(r, cdv);
        let b0 = k.iadd(hdv, roff);
        let bidx = k.iadd(b0, tid);
        let b2 = k.load_l(a2o, bidx);
        let sum = k.l_add(scaled, b2);
        k.store_l(oo, bidx, sum);
        k
    });
    k.finish(dv)
}

/// [`delta_chunk_compose_module`] as bytes.
pub fn delta_chunk_compose_bytes(dk: u32, dv: u32) -> Vec<u8> {
    words_to_bytes(&delta_chunk_compose_module(dk, dv))
}

/// **The monoid's action** - [`crate::engine::delta_chunk_apply`], bit-identical:
/// `S_out = A·S_in + B`, one `round(·/2^32)` per word.
///
/// Thread `j` owns column `j`; bindings, every word `i64`, per head: 0 = `A.lin` (`dk²`),
/// 1 = `A.off` (`dk·dv`), 2 = `S_in` (`dk·dv`), 3 = `out` (`dk·dv`, written).
///
/// # Panics
///
/// At module construction when `dv` is outside `1..=1024`.
pub fn delta_chunk_apply_module(dk: u32, dv: u32) -> Vec<u32> {
    local(dv);
    let mut k = Kb::new();
    let al = k.ssbo_l(0);
    let ao = k.ssbo_l(1);
    let si = k.ssbo_l(2);
    let out = k.ssbo_l(3);
    let tid = k.gid_comp(0);
    let h = k.gid_comp(1);
    let c0 = k.cu(0);
    let cdk = k.cu(dk);
    let hdk = k.imul_c(h, dk * dk);
    let hdv = k.imul_c(h, dk * dv);
    k.loop_u(c0, cdk, |mut k, r| {
        let c0 = k.cu(0);
        let cdk = k.cu(dk);
        let acc_h = k.fvar_l();
        let acc_l = k.fvar_ul();
        let z = k.lc(0);
        let uz = k.uc(0);
        k.store_var(acc_h, z);
        k.store_var(acc_l, uz);
        k.loop_u(c0, cdk, |mut k, m| {
            let cdv = k.cu(dv);
            let rdk = k.imul(r, cdk);
            let ridx = k.iadd(hdk, rdk);
            let aidx = k.iadd(ridx, m);
            let x = k.load_l(al, aidx);
            let mcdv = k.imul(m, cdv);
            let srow = k.iadd(hdv, mcdv);
            let sidx = k.iadd(srow, tid);
            let y = k.load_l(si, sidx);
            let (ph, pl) = k.mul64(x, y);
            let h0 = k.load_var_l(acc_h);
            let l0 = k.load_var_ul(acc_l);
            let (h1, l1) = k.add128(h0, l0, ph, pl);
            k.store_var(acc_h, h1);
            k.store_var(acc_l, l1);
            k
        });
        let ah = k.load_var_l(acc_h);
        let alv = k.load_var_ul(acc_l);
        let scaled = k.round128(ah, alv, 32);
        let cdv = k.cu(dv);
        let rdk = k.imul(r, cdk);
        let ridx = k.iadd(hdk, rdk);
        // the offset is dk × dv, not dk × dk: its index is the value-column base
        let roff = k.imul(r, cdv);
        let b0 = k.iadd(hdv, roff);
        let bidx = k.iadd(b0, tid);
        let off = k.load_l(ao, bidx);
        let sum = k.l_add(scaled, off);
        let oidx0 = k.imul(r, cdv);
        let oidx1 = k.iadd(hdv, oidx0);
        let oidx = k.iadd(oidx1, tid);
        k.store_l(out, oidx, sum);
        k
    });
    k.finish(dv)
}

/// [`delta_chunk_apply_module`] as bytes.
pub fn delta_chunk_apply_bytes(dk: u32, dv: u32) -> Vec<u8> {
    words_to_bytes(&delta_chunk_apply_module(dk, dv))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every module's instruction stream walks (word counts self-consistent) at a small shape
    /// and at the Bonsai GDN shape (`dk = dv = 128`, chunk 32).
    #[test]
    fn chunk_modules_walk() {
        let mods: Vec<(&str, Vec<u32>)> = vec![
            ("chunk 4x8x2", delta_chunk_module(4, 8, 2)),
            ("chunk 8x4x7", delta_chunk_module(8, 4, 7)),
            ("chunk 128x128x32", delta_chunk_module(128, 128, 32)),
            ("compose 8x4", delta_chunk_compose_module(8, 4)),
            ("apply 8x4", delta_chunk_apply_module(8, 4)),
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
