//! simt::hadamard — the device form of the exact-integer Walsh–Hadamard rotation
//! `crate::engine::ops::hadamard::fwht_fixed`, in the integer arithmetic that kernel defines.
//!
//! The CPU kernel multiplies each block by its sign vector (a checked negation), runs `k` checked
//! butterfly stages, and normalizes once with `round(x · C[k] / 2^32)`, the product formed in
//! `i128` and narrowed to `i64` with a range check; it refuses with `HadamardError::Overflow` when
//! a negation, a butterfly or that narrowing leaves `i64`. This module emits the same three steps
//! for one block per workgroup: the block is staged in shared memory, the `log₂(block)` butterfly
//! stages run with a workgroup barrier between them, and each element is normalized and stored.
//! That schedule is the one the float FWHT of the PrismML fold uses; the arithmetic here is the
//! CPU kernel's, and the self-test (`tests/gpu_fwht_fixed.rs`) holds the two bit-identical.
//!
//! **64-bit arithmetic, no 128-bit type.** SPIR-V has no 128-bit integer under Vulkan, so the
//! normalization reproduces the `i128` product exactly from 32-bit limbs: with `c = C[k] < 2^32`
//! and `|v| < 2^63`, `|v| · c = (hi·c)·2³² + (lo·c)` for `|v| = hi·2³² + lo`, each limb product
//! exact in `u64`; the result is below `2⁹⁶`, so `hi·c + (lo·c >> 32)` does not wrap. The rounding
//! is the CPU's: magnitude `(m + 2³¹) >> 32`, the sign reapplied, and the answer refused unless it
//! fits `i64` (a negative magnitude of exactly `2⁶³` is `i64::MIN` and fits). The butterflies and
//! the negation wrap, and the overflow is detected by the sign rule `(a ⊕ s) ∧ (b ⊕ s) < 0` for
//! `s = a + b` (and `(a ⊕ b) ∧ (a ⊕ d) < 0` for `d = a − b`, `v = i64::MIN` for the negation).
//!
//! **The refusal channel.** A kernel cannot return `Err`: binding 2 is one `u32` the host zeroes
//! before dispatch and the kernel sets to `1` from any lane that hits one of the three overflow
//! conditions; the host wrapper turns it into `HadamardError::Overflow`. The refusals that read no
//! data (`NotPowerOfTwo`, `LengthMismatch`, `BadSign`) happen on the host before dispatch.
//!
//! Bindings: 0 = `x` (`i64`, `n` words, transformed in place), 1 = the sign vector (`u32` words,
//! four signs per word in [`pack_signs`]'s layout), 2 = `status` (`u32`, at least one word). Dispatch
//! `(n / block, 1, 1)` at `LocalSize (local, 1, 1)`: `WorkgroupId.x` names the block,
//! `LocalInvocationId.x` the lane, and lanes stride the block (`local ≤ block`, both powers of two).
//! Shared memory is `8 · block` bytes; the host wrapper refuses a block or local size beyond the
//! device's limits before any pipeline is built.

use super::*;
#[cfg(feature = "gpu")]
use crate::engine::ops::hadamard::{block_exponent, HadamardError};
use crate::engine::ops::hadamard::{C, MAX_K};
#[cfg(feature = "gpu")]
use crate::gpu::runtime::{Dispatch, Gpu};

// Opcodes this module needs beyond `super::*`, from spirv.core.grammar.json.
const OP_ISUB: u32 = 130; //             OpISub (type, result, a, b)
const OP_U_CONVERT: u32 = 113; //        OpUConvert (type, result, operand): zero-extends and truncates
const OP_I_EQUAL: u32 = 170; //          OpIEqual (bool type, result, a, b)
const OP_U_LESS_THAN_EQUAL: u32 = 178; // OpULessThanEqual (bool type, result, a, b)
const OP_LOGICAL_AND: u32 = 167; //      OpLogicalAnd (bool type, result, a, b)
const OP_LOGICAL_OR: u32 = 166; //       OpLogicalOr (bool type, result, a, b)
const OP_PHI: u32 = 245; //             OpPhi (type, result, (value, parent block)…)

/// The sign vector in the kernel's binding-1 layout: four signs per `u32` word, little-endian byte
/// `j % 4` of word `j / 4` holding sign `j` as `0xFF` for `-1` and `0x01` otherwise (the `i8` file
/// form widened; a sign outside `{-1, 1}` is refused before this by the caller's validation, which
/// is `fwht_fixed`'s `BadSign` rule). The last word is zero-padded.
///
/// Temporal: O(`signs.len()`) byte steps. Spatial: O(1) beyond the output.
pub fn pack_signs(signs: &[i8]) -> Vec<u32> {
    let words = signs.len().div_ceil(4);
    let mut out = vec![0u32; words];
    let mut j = 0usize;
    while j < signs.len() {
        let byte: u8 = if signs[j] == -1 { 0xFF } else { 0x01 };
        out[j / 4] |= u32::from(byte) << (8 * (j % 4));
        j += 1;
    }
    out
}

/// The device `fwht_fixed` for one block per workgroup (see the module doc). `block = 2^k` with
/// `1 ≤ k ≤ MAX_K` and `local` a power of two with `local ≤ block`; both are asserted.
///
/// Temporal: O(k) emitted instructions (the stage loop is unrolled at build time). Spatial: O(1)
/// beyond the emitted module.
///
/// # Panics
///
/// On a `block` outside `2^k`, `1 ≤ k ≤ MAX_K`, or a `local` that is not a power of two in
/// `1..=block`.
pub fn fwht_fixed_module(block: u32, local: u32) -> Vec<u32> {
    // the power-of-two test in the bit form the pinned Aeneas models (`is_power_of_two` is an
    // unmodeled external there)
    assert!(
        block >= 2 && block & (block - 1) == 0,
        "block must be a power of two >= 2"
    );
    assert!(
        block <= 1 << MAX_K,
        "block exceeds 2^16, the CPU rotation's largest block"
    );
    assert!(
        local >= 1 && local & (local - 1) == 0 && local <= block,
        "local must be a power of two in 1..=block"
    );
    let k = block.trailing_zeros();
    let coeff = C[k as usize];
    assert!(
        coeff > 0 && coeff <= u32::MAX as i64,
        "C[k] must be a positive 32-bit constant"
    );
    let mut f = Fw::new(block, local, coeff as u32);
    f.emit(k);
    f.finish(local)
}

/// [`fwht_fixed_module`] as bytes, for the runtime's pipeline loader.
pub fn fwht_fixed_bytes(block: u32, local: u32) -> Vec<u8> {
    fwht_fixed_module(block, local)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// A NUL-terminated LE-packed literal string padded to the word, in the loop form the extracted
/// emitters use (`super::lit_string`'s `chunks`/`map` is an iterator the pinned Aeneas has no
/// information for; the `nn` tree's copy of this function is the same loop).
pub(crate) fn lit_words(s: &str) -> Vec<u32> {
    let sb = s.as_bytes();
    let mut bytes: Vec<u8> = Vec::new();
    let mut j = 0;
    while j < sb.len() {
        bytes.push(sb[j]);
        j += 1;
    }
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    let mut out: Vec<u32> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let w = (bytes[i] as u32)
            | ((bytes[i + 1] as u32) << 8)
            | ((bytes[i + 2] as u32) << 16)
            | ((bytes[i + 3] as u32) << 24);
        out.push(w);
        i += 4;
    }
    out
}

fn push_all(dst: &mut Vec<u32>, xs: &[u32]) {
    let mut i = 0;
    while i < xs.len() {
        dst.push(xs[i]);
        i += 1;
    }
}

/// The emitter: decorations, types/constants/global variables and the function body in the three
/// sections SPIR-V's logical layout orders. Loops are SSA (`OpPhi`), so the function declares no
/// variable.
struct Fw {
    deco: Vec<u32>,
    tycon: Vec<u32>,
    body: Vec<u32>,
    next: u32,
    // types
    void: u32,
    fnty: u32,
    bool_t: u32,
    uint: u32,
    slong: u32,
    ulong: u32,
    uvec3: u32,
    ptr_sb_slong: u32,
    ptr_sb_uint: u32,
    ptr_wg_slong: u32,
    // global variables and the entry point
    wgid: u32,
    lid: u32,
    main: u32,
    x: u32,
    s: u32,
    st: u32,
    sh: u32,
    // constants
    c_u0: u32,
    c_u1: u32,
    c_u2: u32,
    c_u3: u32,
    c_u8: u32,
    c_u255: u32,
    c_local: u32,
    c_block: u32,
    c_half: u32,
    c_c: u32,
    c_scope: u32,
    c_sem: u32,
    c_l0: u32,
    c_lmin: u32,
    c_ul0: u32,
    c_ul1: u32,
    c_ul32: u32,
    c_ul2p31: u32,
    c_ulmax: u32,
    c_ul2p63: u32,
    // the strided-loop counter (one function variable, reused by every loop) and the open loop's
    // blocks, passed from `strided_open` to `strided_close`
    entry: u32,
    phi: u32,
    inc: u32,
    cur_block: u32,
    hdr: u32,
    cont: u32,
    merge: u32,
}

impl Fw {
    fn new(block: u32, local: u32, coeff: u32) -> Fw {
        let mut f = Fw {
            deco: Vec::new(),
            tycon: Vec::new(),
            body: Vec::new(),
            next: 1,
            void: 0,
            fnty: 0,
            bool_t: 0,
            uint: 0,
            slong: 0,
            ulong: 0,
            uvec3: 0,
            ptr_sb_slong: 0,
            ptr_sb_uint: 0,
            ptr_wg_slong: 0,
            wgid: 0,
            lid: 0,
            main: 0,
            x: 0,
            s: 0,
            st: 0,
            sh: 0,
            c_u0: 0,
            c_u1: 0,
            c_u2: 0,
            c_u3: 0,
            c_u8: 0,
            c_u255: 0,
            c_local: 0,
            c_block: 0,
            c_half: 0,
            c_c: 0,
            c_scope: 0,
            c_sem: 0,
            c_l0: 0,
            c_lmin: 0,
            c_ul0: 0,
            c_ul1: 0,
            c_ul32: 0,
            c_ul2p31: 0,
            c_ulmax: 0,
            c_ul2p63: 0,
            entry: 0,
            phi: 0,
            inc: 0,
            cur_block: 0,
            hdr: 0,
            cont: 0,
            merge: 0,
        };
        f.declare_types();
        f.c_u0 = f.const_u32(0);
        f.c_u1 = f.const_u32(1);
        f.c_u2 = f.const_u32(2);
        f.c_u3 = f.const_u32(3);
        f.c_u8 = f.const_u32(8);
        f.c_u255 = f.const_u32(0xFF);
        f.c_local = f.const_u32(local);
        f.c_block = f.const_u32(block);
        f.c_half = f.const_u32(block / 2);
        f.c_c = f.const_u32(coeff);
        f.c_scope = f.const_u32(SCOPE_WORKGROUP);
        f.c_sem = f.const_u32(SEM_WG_ACQREL);
        f.c_l0 = f.const_s64(0);
        f.c_lmin = f.const_s64(i64::MIN);
        f.c_ul0 = f.const_u64(0);
        f.c_ul1 = f.const_u64(1);
        f.c_ul32 = f.const_u64(32);
        f.c_ul2p31 = f.const_u64(1 << 31);
        f.c_ulmax = f.const_u64(i64::MAX as u64);
        f.c_ul2p63 = f.const_u64(1 << 63);
        f.declare_shared();
        // the entry block's label, before any loop: the first OpPhi names it as predecessor
        f.entry = f.id();
        f.cur_block = f.entry;
        f
    }

    fn id(&mut self) -> u32 {
        let i = self.next;
        self.next += 1;
        i
    }

    fn put_deco(&mut self, opcode: u32, operands: &[u32]) {
        self.deco
            .push((((operands.len() as u32) + 1) << 16) | opcode);
        push_all(&mut self.deco, operands);
    }

    fn put_ty(&mut self, opcode: u32, operands: &[u32]) {
        self.tycon
            .push((((operands.len() as u32) + 1) << 16) | opcode);
        push_all(&mut self.tycon, operands);
    }

    fn ins(&mut self, opcode: u32, operands: &[u32]) {
        self.body
            .push((((operands.len() as u32) + 1) << 16) | opcode);
        push_all(&mut self.body, operands);
        if opcode == OP_LABEL {
            self.cur_block = operands[0];
        }
    }

    /// `res = op ty a b …` into the body; returns `res`.
    fn e(&mut self, opcode: u32, ty: u32, args: &[u32]) -> u32 {
        let res = self.id();
        let mut ops = vec![ty, res];
        push_all(&mut ops, args);
        self.ins(opcode, &ops);
        res
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        let id = self.id();
        let ty = self.uint;
        self.put_ty(OP_CONSTANT, &[ty, id, v]);
        id
    }

    /// An `OpConstant` of the 64-bit unsigned type: the value as two little-endian words.
    fn const_u64(&mut self, v: u64) -> u32 {
        let id = self.id();
        let ty = self.ulong;
        self.put_ty(OP_CONSTANT, &[ty, id, v as u32, (v >> 32) as u32]);
        id
    }

    /// An `OpConstant` of the 64-bit signed type, by bit pattern.
    fn const_s64(&mut self, v: i64) -> u32 {
        let id = self.id();
        let ty = self.slong;
        let u = v as u64;
        self.put_ty(OP_CONSTANT, &[ty, id, u as u32, (u >> 32) as u32]);
        id
    }

    fn barrier(&mut self) {
        let (sc, sem) = (self.c_scope, self.c_sem);
        self.ins(OP_CONTROL_BARRIER, &[sc, sc, sem]);
    }

    /// `x[idx]` as `slong`.
    fn load_x(&mut self, idx: u32) -> u32 {
        let (ptr, ty, var, c0) = (self.ptr_sb_slong, self.slong, self.x, self.c_u0);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[var, c0, idx]);
        self.e(OP_LOAD, ty, &[p])
    }

    fn store_x(&mut self, idx: u32, v: u32) {
        let (ptr, var, c0) = (self.ptr_sb_slong, self.x, self.c_u0);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[var, c0, idx]);
        self.ins(OP_STORE, &[p, v]);
    }

    /// `s[idx]` as `uint` (the packed sign words).
    fn load_s(&mut self, idx: u32) -> u32 {
        let (ptr, ty, var, c0) = (self.ptr_sb_uint, self.uint, self.s, self.c_u0);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[var, c0, idx]);
        self.e(OP_LOAD, ty, &[p])
    }

    /// `status[0] = 1`: the refusal flag.
    fn set_status(&mut self) {
        let (ptr, var, c0, c1) = (self.ptr_sb_uint, self.st, self.c_u0, self.c_u1);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[var, c0, c0]);
        self.ins(OP_STORE, &[p, c1]);
    }

    fn load_sh(&mut self, idx: u32) -> u32 {
        let (ptr, ty, var) = (self.ptr_wg_slong, self.slong, self.sh);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[var, idx]);
        self.e(OP_LOAD, ty, &[p])
    }

    fn store_sh(&mut self, idx: u32, v: u32) {
        let (ptr, var) = (self.ptr_wg_slong, self.sh);
        let p = self.e(OP_ACCESS_CHAIN, ptr, &[var, idx]);
        self.ins(OP_STORE, &[p, v]);
    }

    /// `if c { then }` with an empty else arm.
    fn when(&mut self, c: u32, then: impl FnOnce(&mut Fw)) {
        let (then_l, end_l) = (self.id(), self.id());
        self.ins(OP_SELECTION_MERGE, &[end_l, 0]);
        self.ins(OP_BRANCH_CONDITIONAL, &[c, then_l, end_l]);
        self.ins(OP_LABEL, &[then_l]);
        then(self);
        self.ins(OP_BRANCH, &[end_l]);
        self.ins(OP_LABEL, &[end_l]);
    }

    /// Opens `for (p = start; p < bound; p += local)` in SSA form: the counter is an `OpPhi` in
    /// the loop header and the increment an `OpIAdd` in the continue block, the shape glslang
    /// emits (no function-storage variable). Returns the counter id of the body.
    /// [`Fw::strided_close`] closes the same loop.
    fn strided_open(&mut self, start: u32, bound: u32) -> u32 {
        let hdr = self.id();
        let bod = self.id();
        let cont = self.id();
        let merge = self.id();
        let phi = self.id();
        let inc = self.id();
        self.hdr = hdr;
        self.cont = cont;
        self.merge = merge;
        self.phi = phi;
        self.inc = inc;
        let pre = self.cur_block;
        self.ins(OP_BRANCH, &[hdr]);
        // the header is also the check block: it holds the phi and the conditional branch, and
        // its two predecessors are the pre-header and the continue block
        self.ins(OP_LABEL, &[hdr]);
        self.ins(OP_PHI, &[self.uint, phi, start, pre, inc, cont]);
        let cond = self.e(OP_ULESS_THAN, self.bool_t, &[phi, bound]);
        self.ins(OP_LOOP_MERGE, &[merge, cont, 0]);
        self.ins(OP_BRANCH_CONDITIONAL, &[cond, bod, merge]);
        self.ins(OP_LABEL, &[bod]);
        phi
    }

    fn strided_close(&mut self) {
        let (phi, inc, local, hdr, cont, merge) = (
            self.phi,
            self.inc,
            self.c_local,
            self.hdr,
            self.cont,
            self.merge,
        );
        self.ins(OP_BRANCH, &[cont]);
        self.ins(OP_LABEL, &[cont]);
        self.ins(OP_IADD, &[self.uint, inc, phi, local]);
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[merge]);
    }

    /// The types, the two built-ins and the three storage-buffer variables.
    fn declare_types(&mut self) {
        let (void, fnty, bool_t, uint, slong, ulong, uvec3, ptr_in) = (
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
        );
        self.void = void;
        self.fnty = fnty;
        self.bool_t = bool_t;
        self.uint = uint;
        self.slong = slong;
        self.ulong = ulong;
        self.uvec3 = uvec3;
        let (wgid, lid, main) = (self.id(), self.id(), self.id());
        self.wgid = wgid;
        self.lid = lid;
        self.main = main;
        self.put_ty(OP_TYPE_VOID, &[void]);
        self.put_ty(OP_TYPE_FUNCTION, &[fnty, void]);
        self.put_ty(OP_TYPE_BOOL, &[bool_t]);
        self.put_ty(OP_TYPE_INT, &[uint, 32, 0]);
        self.put_ty(OP_TYPE_INT, &[slong, 64, 1]);
        self.put_ty(OP_TYPE_INT, &[ulong, 64, 0]);
        self.put_ty(OP_TYPE_VECTOR, &[uvec3, uint, 3]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_in, SC_INPUT, uvec3]);
        self.put_ty(OP_VARIABLE, &[ptr_in, wgid, SC_INPUT]);
        self.put_ty(OP_VARIABLE, &[ptr_in, lid, SC_INPUT]);
        self.put_deco(OP_DECORATE, &[wgid, DEC_BUILT_IN, BUILTIN_WORKGROUP_ID]);
        self.put_deco(
            OP_DECORATE,
            &[lid, DEC_BUILT_IN, BUILTIN_LOCAL_INVOCATION_ID],
        );
        let (rta_s, buf_s, ptr_buf_s, rta_u, buf_u, ptr_buf_u) = (
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
            self.id(),
        );
        self.put_ty(OP_TYPE_RUNTIME_ARRAY, &[rta_s, slong]);
        self.put_ty(OP_TYPE_STRUCT, &[buf_s, rta_s]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_buf_s, SC_STORAGE_BUFFER, buf_s]);
        self.put_ty(OP_TYPE_RUNTIME_ARRAY, &[rta_u, uint]);
        self.put_ty(OP_TYPE_STRUCT, &[buf_u, rta_u]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_buf_u, SC_STORAGE_BUFFER, buf_u]);
        self.put_deco(OP_DECORATE, &[rta_s, DEC_ARRAY_STRIDE, 8]);
        self.put_deco(OP_DECORATE, &[buf_s, DEC_BLOCK]);
        self.put_deco(OP_MEMBER_DECORATE, &[buf_s, 0, DEC_OFFSET, 0]);
        self.put_deco(OP_DECORATE, &[rta_u, DEC_ARRAY_STRIDE, 4]);
        self.put_deco(OP_DECORATE, &[buf_u, DEC_BLOCK]);
        self.put_deco(OP_MEMBER_DECORATE, &[buf_u, 0, DEC_OFFSET, 0]);
        let (x, s, st) = (self.id(), self.id(), self.id());
        self.put_ty(OP_VARIABLE, &[ptr_buf_s, x, SC_STORAGE_BUFFER]);
        self.put_ty(OP_VARIABLE, &[ptr_buf_u, s, SC_STORAGE_BUFFER]);
        self.put_ty(OP_VARIABLE, &[ptr_buf_u, st, SC_STORAGE_BUFFER]);
        self.put_deco(OP_DECORATE, &[x, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[x, DEC_BINDING, 0]);
        self.put_deco(OP_DECORATE, &[s, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[s, DEC_BINDING, 1]);
        self.put_deco(OP_DECORATE, &[st, DEC_DESCRIPTOR_SET, 0]);
        self.put_deco(OP_DECORATE, &[st, DEC_BINDING, 2]);
        self.x = x;
        self.s = s;
        self.st = st;
        let (ptr_sb_s, ptr_sb_u) = (self.id(), self.id());
        self.ptr_sb_slong = ptr_sb_s;
        self.ptr_sb_uint = ptr_sb_u;
        self.put_ty(OP_TYPE_POINTER, &[ptr_sb_s, SC_STORAGE_BUFFER, slong]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_sb_u, SC_STORAGE_BUFFER, uint]);
    }

    /// The shared block (`block` `i64` entries) after the constants, since `OpTypeArray`'s length
    /// is one of them.
    fn declare_shared(&mut self) {
        let (arr, ptr_arr, sh, ptr_el) = (self.id(), self.id(), self.id(), self.id());
        let (slong, c_block) = (self.slong, self.c_block);
        self.put_ty(OP_TYPE_ARRAY, &[arr, slong, c_block]);
        self.put_ty(OP_TYPE_POINTER, &[ptr_arr, SC_WORKGROUP, arr]);
        self.put_ty(OP_VARIABLE, &[ptr_arr, sh, SC_WORKGROUP]);
        self.ptr_wg_slong = ptr_el;
        self.put_ty(OP_TYPE_POINTER, &[ptr_el, SC_WORKGROUP, slong]);
        self.sh = sh;
    }

    /// The one normalization of `fwht_fixed`: `round(v · c / 2^32)` with the product exact.
    /// Returns `(ok, res)`: `res` is the `slong` answer when `ok`.
    fn normalize(&mut self, v: u32) -> (u32, u32) {
        let (uint, bool_t, slong, ulong) = (self.uint, self.bool_t, self.slong, self.ulong);
        let (c_l0, c_ul0, c_ul1, c_ul32, c_ul2p31, c_ulmax, c_ul2p63, c_c) = (
            self.c_l0,
            self.c_ul0,
            self.c_ul1,
            self.c_ul32,
            self.c_ul2p31,
            self.c_ulmax,
            self.c_ul2p63,
            self.c_c,
        );
        // the magnitude as u64 (i64::MIN negates to itself, whose bit pattern is 2^63)
        let neg = self.e(OP_SLESS_THAN, bool_t, &[v, c_l0]);
        let nv = self.e(OP_ISUB, slong, &[c_l0, v]);
        let ax_s = self.e(OP_SELECT, slong, &[neg, nv, v]);
        let ax = self.e(OP_BITCAST, ulong, &[ax_s]);
        let ax_hi = self.e(OP_SHIFT_RIGHT_LOGICAL, ulong, &[ax, c_ul32]);
        let hi = self.e(OP_U_CONVERT, uint, &[ax_hi]);
        let lo = self.e(OP_U_CONVERT, uint, &[ax]);
        let hi64 = self.e(OP_U_CONVERT, ulong, &[hi]);
        let lo64 = self.e(OP_U_CONVERT, ulong, &[lo]);
        let c64 = self.e(OP_U_CONVERT, ulong, &[c_c]);
        let a = self.e(OP_IMUL, ulong, &[hi64, c64]);
        let b = self.e(OP_IMUL, ulong, &[lo64, c64]);
        let b_hi = self.e(OP_SHIFT_RIGHT_LOGICAL, ulong, &[b, c_ul32]);
        let bhi = b_hi;
        let blo = self.e(OP_U_CONVERT, uint, &[b]);
        let blo64 = self.e(OP_U_CONVERT, ulong, &[blo]);
        let sum = self.e(OP_IADD, ulong, &[a, bhi]);
        // the 96-bit magnitude m = sum·2^32 + blo as (hi64, lo64)
        let mhi = self.e(OP_SHIFT_RIGHT_LOGICAL, ulong, &[sum, c_ul32]);
        let mlo_s = self.e(OP_SHIFT_LEFT_LOGICAL, ulong, &[sum, c_ul32]);
        let mlo = self.e(OP_BITWISE_OR, ulong, &[mlo_s, blo64]);
        // (m + 2^31) >> 32, with the carry out of the low word
        let lo2 = self.e(OP_IADD, ulong, &[mlo, c_ul2p31]);
        let carry = self.e(OP_ULESS_THAN, bool_t, &[lo2, mlo]);
        // a bool is not an integer: the carry becomes 0 or 1 by selection
        let carry64 = self.e(OP_SELECT, ulong, &[carry, c_ul1, c_ul0]);
        let hi2 = self.e(OP_IADD, ulong, &[mhi, carry64]);
        let rlo_s = self.e(OP_SHIFT_RIGHT_LOGICAL, ulong, &[lo2, c_ul32]);
        let rhi_s = self.e(OP_SHIFT_LEFT_LOGICAL, ulong, &[hi2, c_ul32]);
        let rlo = self.e(OP_BITWISE_OR, ulong, &[rlo_s, rhi_s]);
        let rhi = self.e(OP_SHIFT_RIGHT_LOGICAL, ulong, &[hi2, c_ul32]);
        // it fits i64 when the high word is zero and the magnitude is at most i64::MAX, or
        // exactly 2^63 and negative (i64::MIN)
        let hi_ok = self.e(OP_I_EQUAL, bool_t, &[rhi, c_ul0]);
        let lo_ok = self.e(OP_U_LESS_THAN_EQUAL, bool_t, &[rlo, c_ulmax]);
        let is_min = self.e(OP_I_EQUAL, bool_t, &[rlo, c_ul2p63]);
        let min_ok = self.e(OP_LOGICAL_AND, bool_t, &[neg, is_min]);
        let mag_ok = self.e(OP_LOGICAL_OR, bool_t, &[lo_ok, min_ok]);
        let ok = self.e(OP_LOGICAL_AND, bool_t, &[hi_ok, mag_ok]);
        let nres = self.e(OP_ISUB, ulong, &[c_ul0, rlo]);
        let res_u = self.e(OP_SELECT, ulong, &[neg, nres, rlo]);
        let res = self.e(OP_BITCAST, slong, &[res_u]);
        (ok, res)
    }

    /// The function body: load and sign the block, `k` butterfly stages, normalize and store.
    fn emit(&mut self, k: u32) {
        let (uint, uvec3, bool_t, slong) = (self.uint, self.uvec3, self.bool_t, self.slong);
        let (wgid, lid, c_u2, c_u3, c_u8, c_u255) = (
            self.wgid,
            self.lid,
            self.c_u2,
            self.c_u3,
            self.c_u8,
            self.c_u255,
        );
        let (c_block, c_half, c_l0, c_lmin) = (self.c_block, self.c_half, self.c_l0, self.c_lmin);
        let wg = self.e(OP_LOAD, uvec3, &[wgid]);
        // the component index is an immediate, not an id
        let b = self.e(OP_COMPOSITE_EXTRACT, uint, &[wg, 0]);
        let l = self.e(OP_LOAD, uvec3, &[lid]);
        let t = self.e(OP_COMPOSITE_EXTRACT, uint, &[l, 0]);
        let base = self.e(OP_IMUL, uint, &[b, c_block]);
        // load and sign: sh[i] = s[i] < 0 ? 0 − x[base + i] : x[base + i], refusing i64::MIN
        let i = self.strided_open(t, c_block);
        let gi = self.e(OP_IADD, uint, &[base, i]);
        let v = self.load_x(gi);
        // the sign of GLOBAL element `base + i`, four per word
        let wi = self.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[gi, c_u2]);
        let w = self.load_s(wi);
        let lane = self.e(OP_BITWISE_AND, uint, &[gi, c_u3]);
        // `8·lane` as a multiply, not `lane << 8`: the shift of a variable base miscompiled on the
        // box's driver (every lane read byte 0); the product is the same integer
        let sh = self.e(OP_IMUL, uint, &[lane, c_u8]);
        let byte_s = self.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[w, sh]);
        let byte = self.e(OP_BITWISE_AND, uint, &[byte_s, c_u255]);
        let is_neg = self.e(OP_I_EQUAL, bool_t, &[byte, c_u255]);
        let is_min = self.e(OP_I_EQUAL, bool_t, &[v, c_lmin]);
        let refuse = self.e(OP_LOGICAL_AND, bool_t, &[is_neg, is_min]);
        self.when(refuse, |f| {
            f.set_status();
        });
        let nv = self.e(OP_ISUB, slong, &[c_l0, v]);
        let sv = self.e(OP_SELECT, slong, &[is_neg, nv, v]);
        self.store_sh(i, sv);
        self.strided_close();
        self.barrier();
        // the k butterfly stages, unrolled: stage st pairs (i0, i0 + len) inside 2·len segments
        let mut st = 0u32;
        while st < k {
            let c_st = self.const_u32(st);
            let len = 1u32 << st;
            let c_len = self.const_u32(len);
            let c_len2 = self.const_u32(len * 2);
            let c_lenm1 = self.const_u32(len - 1);
            let p = self.strided_open(t, c_half);
            let seg = self.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[p, c_st]);
            let j = self.e(OP_BITWISE_AND, uint, &[p, c_lenm1]);
            let seg2 = self.e(OP_IMUL, uint, &[seg, c_len2]);
            let i0 = self.e(OP_IADD, uint, &[seg2, j]);
            let i1 = self.e(OP_IADD, uint, &[i0, c_len]);
            let a = self.load_sh(i0);
            let bb = self.load_sh(i1);
            let sum = self.e(OP_IADD, slong, &[a, bb]);
            let dif = self.e(OP_ISUB, slong, &[a, bb]);
            let xs1 = self.e(OP_BITWISE_XOR, slong, &[a, sum]);
            let xs2 = self.e(OP_BITWISE_XOR, slong, &[bb, sum]);
            let ands = self.e(OP_BITWISE_AND, slong, &[xs1, xs2]);
            let ov_s = self.e(OP_SLESS_THAN, bool_t, &[ands, c_l0]);
            let xd1 = self.e(OP_BITWISE_XOR, slong, &[a, bb]);
            let xd2 = self.e(OP_BITWISE_XOR, slong, &[a, dif]);
            let andd = self.e(OP_BITWISE_AND, slong, &[xd1, xd2]);
            let ov_d = self.e(OP_SLESS_THAN, bool_t, &[andd, c_l0]);
            let ov = self.e(OP_LOGICAL_OR, bool_t, &[ov_s, ov_d]);
            self.when(ov, |f| {
                f.set_status();
            });
            self.store_sh(i0, sum);
            self.store_sh(i1, dif);
            self.strided_close();
            self.barrier();
            st += 1;
        }
        // normalize and store: x[base + i] = round(sh[i] · C[k] / 2^32), or refuse
        let i = self.strided_open(t, c_block);
        let v = self.load_sh(i);
        let (ok, res) = self.normalize(v);
        let gi = self.e(OP_IADD, uint, &[base, i]);
        let (then_l, else_l, end_l) = (self.id(), self.id(), self.id());
        self.ins(OP_SELECTION_MERGE, &[end_l, 0]);
        self.ins(OP_BRANCH_CONDITIONAL, &[ok, then_l, else_l]);
        self.ins(OP_LABEL, &[then_l]);
        self.store_x(gi, res);
        self.ins(OP_BRANCH, &[end_l]);
        self.ins(OP_LABEL, &[else_l]);
        self.set_status();
        self.ins(OP_BRANCH, &[end_l]);
        self.ins(OP_LABEL, &[end_l]);
        self.strided_close();
    }

    /// Assemble the module: header, capabilities, memory model, entry point, then the sections.
    fn finish(self, local: u32) -> Vec<u32> {
        let entry = self.entry;
        let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, self.next, 0];
        push_all(&mut w, &[(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
        push_all(&mut w, &[(2 << 16) | OP_CAPABILITY, CAP_INT64]);
        push_all(
            &mut w,
            &[(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450],
        );
        let name = lit_words("main");
        let main = self.main;
        // OpEntryPoint: opcode, execution model, entry id, the name, the two interface ids
        w.push(((5 + name.len() as u32) << 16) | OP_ENTRY_POINT);
        push_all(&mut w, &[MODEL_GL_COMPUTE, main]);
        push_all(&mut w, &name);
        push_all(&mut w, &[self.wgid, self.lid]);
        push_all(
            &mut w,
            &[
                (6 << 16) | OP_EXECUTION_MODE,
                main,
                MODE_LOCAL_SIZE,
                local,
                1,
                1,
            ],
        );
        push_all(&mut w, &self.deco);
        push_all(&mut w, &self.tycon);
        let (void, fnty) = (self.void, self.fnty);
        push_all(&mut w, &[(5 << 16) | OP_FUNCTION, void, main, 0, fnty]);
        push_all(&mut w, &[(2 << 16) | OP_LABEL, entry]);
        push_all(&mut w, &self.body);
        push_all(&mut w, &[(1 << 16) | OP_RETURN]);
        push_all(&mut w, &[(1 << 16) | OP_FUNCTION_END]);
        w
    }
}

/// A refusal of the device rotation: the CPU kernel's own refusal, or a block the device cannot
/// stage (`8 · block` bytes of shared memory, or a local size above the workgroup limit).
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceFwhtError {
    /// `fwht_fixed`'s refusal of the same inputs (the four `HadamardError` classes).
    Hadamard(HadamardError),
    /// The block's shared memory (`8 · block` bytes) exceeds the device's `maxComputeSharedMemorySize`.
    DeviceLimit {
        /// The shared bytes the block needs (`8 · block`).
        shared_bytes: u32,
        /// The local size the dispatch would have declared.
        local: u32,
    },
}

/// `fwht_fixed` on the device, in place, with the CPU kernel's refusals: the data-free refusals
/// (`NotPowerOfTwo`, `LengthMismatch`, `BadSign`) are decided on the host before dispatch with the
/// real `block_exponent`, and a kernel overflow flag comes back as `HadamardError::Overflow`.
/// `x` holds the transformed row on `Ok(())` and is untouched otherwise. The local size is
/// `min(block, 256)`, the workgroup width every kernel in this tree assumes; a block whose
/// shared memory exceeds the device's `maxComputeSharedMemorySize` is refused before any
/// pipeline is built (`DeviceLimit`).
///
/// Temporal: O(n) host bytes moved twice (upload and readback) plus one dispatch of
/// `O(block · log block)` device work per block. Spatial: O(n) for the sign words. The buffers
/// created here are leaked, the runtime's contract.
#[cfg(feature = "gpu")]
pub fn fwht_fixed_device(
    gpu: &Gpu,
    x: &mut [i64],
    signs: Option<&[i8]>,
    block: usize,
) -> Result<(), DeviceFwhtError> {
    if block_exponent(block).is_none() {
        return Err(DeviceFwhtError::Hadamard(HadamardError::NotPowerOfTwo));
    }
    let sign_len = match signs {
        Some(s) => s.len(),
        None => x.len(),
    };
    if !x.len().is_multiple_of(block) || sign_len != x.len() {
        return Err(DeviceFwhtError::Hadamard(HadamardError::LengthMismatch));
    }
    if let Some(s) = signs {
        let mut i = 0usize;
        while i < s.len() {
            if s[i] != 1 && s[i] != -1 {
                return Err(DeviceFwhtError::Hadamard(HadamardError::BadSign));
            }
            i += 1;
        }
    }
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let local = (block as u32).min(256);
    let shared_bytes = 8 * block as u32;
    if shared_bytes > gpu.vk.max_shared {
        return Err(DeviceFwhtError::DeviceLimit {
            shared_bytes,
            local,
        });
    }
    let packed = match signs {
        Some(s) => pack_signs(s),
        None => vec![0x0101_0101u32; n.div_ceil(4)],
    };
    let (xb, xp) = gpu.host_buffer(n * 8);
    unsafe {
        std::ptr::copy_nonoverlapping(x.as_ptr(), xp.cast::<i64>(), n);
    }
    let sb = gpu.upload(&packed);
    let (stb, stp) = gpu.host_buffer(4);
    unsafe {
        std::ptr::write(stp.cast::<u32>(), 0);
    }
    let pipe = gpu.pipeline(&fwht_fixed_bytes(block as u32, local), 3);
    let dset = gpu.bind(&pipe, &[&xb, &sb, &stb]);
    gpu.run(&[Dispatch {
        pipe,
        dset,
        groups: ((n / block) as u32, 1),
    }]);
    let status = unsafe { std::ptr::read(stp.cast::<u32>()) };
    if status != 0 {
        return Err(DeviceFwhtError::Hadamard(HadamardError::Overflow));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(xp.cast::<i64>(), x.as_mut_ptr(), n);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Walks the instruction stream: every word count is positive and the stream lands exactly on
    /// the module's end, at every block the CPU rotation admits and at strided local sizes.
    #[test]
    fn module_walks() {
        let shapes: [(u32, u32); 7] = [
            (2, 1),
            (2, 2),
            (64, 64),
            (256, 128),
            (4096, 256),
            (65536, 1024),
            (1 << 14, 64),
        ];
        let mut idx = 0usize;
        while idx < shapes.len() {
            let (block, local) = shapes[idx];
            let w = fwht_fixed_module(block, local);
            assert_eq!(w[0], SPV_MAGIC, "block {block}");
            assert_eq!(w[1], SPV_VERSION_1_3, "block {block}");
            assert!(w[3] > 1, "block {block}: bound");
            let mut i = 5usize;
            while i < w.len() {
                let wc = (w[i] >> 16) as usize;
                assert!(wc >= 1, "block {block}: zero word count at {i}");
                i += wc;
            }
            assert_eq!(i, w.len(), "block {block}: misaligned");
            // the bytes form is the words little-endian
            assert_eq!(fwht_fixed_bytes(block, local).len(), w.len() * 4);
            idx += 1;
        }
    }

    /// The Int64 capability and the two compute built-ins are declared, and the bound is the
    /// one past the largest id the stream names.
    #[test]
    fn module_declares_int64_and_bound_is_tight() {
        let w = fwht_fixed_module(64, 64);
        let mut has_int64 = false;
        let mut has_wgid = false;
        let mut has_lid = false;
        let mut max_id = 0u32;
        let mut i = 5usize;
        while i < w.len() {
            let wc = (w[i] >> 16) as usize;
            let op = w[i] & 0xFFFF;
            if op == OP_CAPABILITY && w[i + 1] == CAP_INT64 {
                has_int64 = true;
            }
            if op == OP_DECORATE {
                if w[i + 2] == DEC_BUILT_IN && w[i + 3] == BUILTIN_WORKGROUP_ID {
                    has_wgid = true;
                }
                if w[i + 2] == DEC_BUILT_IN && w[i + 3] == BUILTIN_LOCAL_INVOCATION_ID {
                    has_lid = true;
                }
            }
            assert!(wc >= 1, "zero word count at {i}");
            // every result id is below the bound; result ids sit at word 1 (types, constants,
            // labels, variables without storage class) or word 2 (variables with one)
            let mut j = 1usize;
            while j + i < i + wc {
                if w[i + j] > max_id && w[i + j] < w[3] {
                    max_id = w[i + j];
                }
                j += 1;
            }
            i += wc;
        }
        assert!(has_int64 && has_wgid && has_lid);
        assert_eq!(w[3], max_id + 1, "bound is one past the largest id named");
    }

    /// Four signs per word, `0xFF` for `-1`, `0x01` otherwise, the tail zero-padded.
    #[test]
    fn pack_signs_layout() {
        assert_eq!(pack_signs(&[1, -1, -1, 1]), vec![0x01_FF_FF_01u32]);
        assert_eq!(pack_signs(&[-1, 1]), vec![0x0000_01FFu32]);
        assert_eq!(pack_signs(&[]), Vec::<u32>::new());
    }

    /// The builder refuses what the CPU rotation refuses: a non-power of two, `block > 2^16` and
    /// a local size that is not a power of two in `1..=block`.
    #[test]
    #[should_panic(expected = "power of two")]
    fn refuses_non_power_of_two_block() {
        fwht_fixed_module(3, 1);
    }

    #[test]
    #[should_panic(expected = "exceeds")]
    fn refuses_block_over_max_k() {
        fwht_fixed_module(1 << 17, 1);
    }

    #[test]
    #[should_panic(expected = "local")]
    fn refuses_bad_local() {
        fwht_fixed_module(64, 48);
    }
}
