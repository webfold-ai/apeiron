//! Pure-Rust SPIR-V 1.3 compute kernel builders for batched INT8 `OpSDot` (DP4A) and native
//! `f32`/`f64` tiled GEMM baselines, plus the committed GLSL cooperative-matrix INT8 kernel.
//!
//! All modules use 4 storage-buffer bindings (`0 = A`, `1 = B`, `2 = C`, `3 = meta = [m_pad,
//! n_pad, k_lim, 0]`), `LocalSize = (16, 16, 1)`, a `64 × 64` output tile (`4 × 4` register tile
//! per thread), and workgroup shared staging (`BK = 8`). Dispatch is `(n_pad / 64, m_pad / 64,
//! planes)`.

/// SPIR-V magic word, little-endian (`0x07230203`).
const SPV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.3 version word.
const SPV_VERSION_1_3: u32 = 0x0001_0300;

/// The GLSL cooperative-matrix INT8 kernel `src/gpu/spirv/crt_i8_coopmat.comp`, compiled by
/// `tools/regen-spirv.sh` with the `GLSLC_ARGS` of the GPU stack's `nn` module (now in `nous`).
///
/// Its layout is the CRT plane layout of [`super::ops`]: `a` is `[planes][m_pad][k_pad]`,
/// `b` is `[planes][n_pad][k_pad]`, `c` is `[planes][m_pad][n_pad]`, and `meta` is
/// `[m_pad, n_pad, k_blocks, 0]` with `k_pad = k_blocks * 32`. Dispatch
/// `(m_pad / 64, n_pad / 64, planes)`.
pub static CRT_I8_COOPMAT_SPV: &[u8] = include_bytes!("crt_i8_coopmat.spv");

const OP_EXTENSION: u32 = 10;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_IADD: u32 = 128;
const OP_FADD: u32 = 129;
const OP_IMUL: u32 = 132;
const OP_FMUL: u32 = 133;
const OP_ULESS_THAN: u32 = 176;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_BITWISE_AND: u32 = 199;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;
const OP_SDOT: u32 = 4450;

const CAP_SHADER: u32 = 1;
const CAP_FLOAT64: u32 = 10;
const CAP_DOT_INPUT_4X8_PACKED: u32 = 6018;
const CAP_DOT_PRODUCT: u32 = 6019;

const MODEL_GL_COMPUTE: u32 = 5;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const MODE_LOCAL_SIZE: u32 = 17;

const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

const SCOPE_WORKGROUP: u32 = 2;
const SEM_WG_ACQREL: u32 = 0x108;
const PACKED_VEC_4X8: u32 = 0;

/// Pack a NUL-terminated UTF-8 literal string into little-endian SPIR-V words.
fn lit_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Mode parameterizing the shared `64 × 64` SPIR-V 1.3 GEMM emitter.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GemmSpvKind {
    Dp4aI8,
    F32,
    F64,
}

struct SpvBuilder {
    next: u32,
    deco: Vec<u32>,
    tycon: Vec<u32>,
    fvars: Vec<u32>,
    body: Vec<u32>,
    uint: u32,
    bool_t: u32,
    ucache: Vec<(u32, u32)>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next: 1,
            deco: Vec::new(),
            tycon: Vec::new(),
            fvars: Vec::new(),
            body: Vec::new(),
            uint: 0,
            bool_t: 0,
            ucache: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let i = self.next;
        self.next += 1;
        i
    }

    fn deco(&mut self, opcode: u32, operands: &[u32]) {
        self.deco.push(((operands.len() as u32 + 1) << 16) | opcode);
        self.deco.extend_from_slice(operands);
    }

    fn ty(&mut self, opcode: u32, operands: &[u32]) {
        self.tycon
            .push(((operands.len() as u32 + 1) << 16) | opcode);
        self.tycon.extend_from_slice(operands);
    }

    fn fvar(&mut self, ptr_ty: u32) -> u32 {
        let v = self.id();
        self.fvars
            .extend([(4 << 16) | OP_VARIABLE, ptr_ty, v, SC_FUNCTION]);
        v
    }

    fn ins(&mut self, opcode: u32, operands: &[u32]) {
        self.body.push(((operands.len() as u32 + 1) << 16) | opcode);
        self.body.extend_from_slice(operands);
    }

    fn e(&mut self, opcode: u32, ty: u32, args: &[u32]) -> u32 {
        let res = self.id();
        self.body.push(((args.len() as u32 + 3) << 16) | opcode);
        self.body.push(ty);
        self.body.push(res);
        self.body.extend_from_slice(args);
        res
    }

    fn cu(&mut self, v: u32) -> u32 {
        if let Some(&(_, id)) = self.ucache.iter().find(|&&(val, _)| val == v) {
            return id;
        }
        let id = self.id();
        let u = self.uint;
        self.ty(OP_CONSTANT, &[u, id, v]);
        self.ucache.push((v, id));
        id
    }

    fn iadd(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_IADD, u, &[a, b])
    }

    fn imul(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_IMUL, u, &[a, b])
    }

    fn ult(&mut self, a: u32, b: u32) -> u32 {
        let bt = self.bool_t;
        self.e(OP_ULESS_THAN, bt, &[a, b])
    }

    fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        self.e(OP_LOAD, ty, &[ptr])
    }

    fn store(&mut self, ptr: u32, val: u32) {
        self.ins(OP_STORE, &[ptr, val]);
    }

    fn ssbo_ptr(&mut self, ptr_ty: u32, buf: u32, idx: u32) -> u32 {
        let c0 = self.cu(0);
        self.e(OP_ACCESS_CHAIN, ptr_ty, &[buf, c0, idx])
    }

    fn wg_ptr(&mut self, ptr_ty: u32, arr: u32, idx: u32) -> u32 {
        self.e(OP_ACCESS_CHAIN, ptr_ty, &[arr, idx])
    }

    fn wg_barrier(&mut self) {
        let sc = self.cu(SCOPE_WORKGROUP);
        let sem = self.cu(SEM_WG_ACQREL);
        self.ins(OP_CONTROL_BARRIER, &[sc, sc, sem]);
    }
}

/// Builds a SPIR-V 1.3 `64 × 64` shared-memory tiled batched GEMM module (`dp4a`, `f32`, or `f64`).
fn emit_tiled_gemm_spv(kind: GemmSpvKind) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let main_id = b.id();
    let void_t = b.id();
    let fnty = b.id();
    b.uint = b.id();
    let sint = b.id();
    b.bool_t = b.id();
    let uint = b.uint;
    let bool_t = b.bool_t;
    let uvec3 = b.id();

    b.ty(OP_TYPE_VOID, &[void_t]);
    b.ty(OP_TYPE_FUNCTION, &[fnty, void_t]);
    b.ty(OP_TYPE_INT, &[uint, 32, 0]);
    b.ty(OP_TYPE_INT, &[sint, 32, 1]);
    b.ty(OP_TYPE_BOOL, &[bool_t]);
    b.ty(OP_TYPE_VECTOR, &[uvec3, uint, 3]);

    let (elem_ty, zero_val, elem_stride): (u32, u32, u32) = match kind {
        GemmSpvKind::Dp4aI8 => {
            let z = b.id();
            b.ty(OP_CONSTANT, &[sint, z, 0]);
            (uint, z, 4)
        }
        GemmSpvKind::F32 => {
            let f = b.id();
            b.ty(OP_TYPE_FLOAT, &[f, 32]);
            let z = b.id();
            b.ty(OP_CONSTANT, &[f, z, 0]);
            (f, z, 4)
        }
        GemmSpvKind::F64 => {
            let f = b.id();
            b.ty(OP_TYPE_FLOAT, &[f, 64]);
            let z = b.id();
            b.ty(OP_CONSTANT, &[f, z, 0, 0]);
            (f, z, 8)
        }
    };
    let acc_ty = if kind == GemmSpvKind::Dp4aI8 {
        sint
    } else {
        elem_ty
    };
    let stg_zero = if kind == GemmSpvKind::Dp4aI8 {
        b.cu(0)
    } else {
        zero_val
    };

    // BuiltIn inputs: WorkgroupId (26) and LocalInvocationId (27).
    let ptr_in_uvec3 = b.id();
    b.ty(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, uvec3]);
    let v_wgid = b.id();
    let v_lid = b.id();
    b.ty(OP_VARIABLE, &[ptr_in_uvec3, v_wgid, SC_INPUT]);
    b.ty(OP_VARIABLE, &[ptr_in_uvec3, v_lid, SC_INPUT]);
    b.deco(OP_DECORATE, &[v_wgid, DEC_BUILT_IN, BUILTIN_WORKGROUP_ID]);
    b.deco(
        OP_DECORATE,
        &[v_lid, DEC_BUILT_IN, BUILTIN_LOCAL_INVOCATION_ID],
    );

    // SSBO types: uint[] for meta (and A/B in dp4a), sint[] for C in dp4a, elem_ty[] for fp.
    let ptr_sb_u = b.id();
    b.ty(OP_TYPE_POINTER, &[ptr_sb_u, SC_STORAGE_BUFFER, uint]);
    let ptr_sb_acc = b.id();
    b.ty(OP_TYPE_POINTER, &[ptr_sb_acc, SC_STORAGE_BUFFER, acc_ty]);
    let ptr_sb_in = if kind == GemmSpvKind::Dp4aI8 {
        ptr_sb_u
    } else {
        ptr_sb_acc
    };

    let (rta_u, buf_u, ptr_sb_buf_u) = (b.id(), b.id(), b.id());
    b.ty(OP_TYPE_RUNTIME_ARRAY, &[rta_u, uint]);
    b.ty(OP_TYPE_STRUCT, &[buf_u, rta_u]);
    b.ty(OP_TYPE_POINTER, &[ptr_sb_buf_u, SC_STORAGE_BUFFER, buf_u]);
    b.deco(OP_DECORATE, &[rta_u, DEC_ARRAY_STRIDE, 4]);
    b.deco(OP_DECORATE, &[buf_u, DEC_BLOCK]);
    b.deco(OP_MEMBER_DECORATE, &[buf_u, 0, DEC_OFFSET, 0]);

    let (ptr_sb_buf_in, ptr_sb_buf_c) = if kind == GemmSpvKind::Dp4aI8 {
        let (rta_s, buf_s, ptr_sb_buf_s) = (b.id(), b.id(), b.id());
        b.ty(OP_TYPE_RUNTIME_ARRAY, &[rta_s, sint]);
        b.ty(OP_TYPE_STRUCT, &[buf_s, rta_s]);
        b.ty(OP_TYPE_POINTER, &[ptr_sb_buf_s, SC_STORAGE_BUFFER, buf_s]);
        b.deco(OP_DECORATE, &[rta_s, DEC_ARRAY_STRIDE, 4]);
        b.deco(OP_DECORATE, &[buf_s, DEC_BLOCK]);
        b.deco(OP_MEMBER_DECORATE, &[buf_s, 0, DEC_OFFSET, 0]);
        (ptr_sb_buf_u, ptr_sb_buf_s)
    } else {
        let (rta_f, buf_f, ptr_sb_buf_f) = (b.id(), b.id(), b.id());
        b.ty(OP_TYPE_RUNTIME_ARRAY, &[rta_f, elem_ty]);
        b.ty(OP_TYPE_STRUCT, &[buf_f, rta_f]);
        b.ty(OP_TYPE_POINTER, &[ptr_sb_buf_f, SC_STORAGE_BUFFER, buf_f]);
        b.deco(OP_DECORATE, &[rta_f, DEC_ARRAY_STRIDE, elem_stride]);
        b.deco(OP_DECORATE, &[buf_f, DEC_BLOCK]);
        b.deco(OP_MEMBER_DECORATE, &[buf_f, 0, DEC_OFFSET, 0]);
        (ptr_sb_buf_f, ptr_sb_buf_f)
    };

    let v_a = b.id();
    let v_b = b.id();
    let v_c = b.id();
    let v_meta = b.id();
    for (var, ptr_ty, bind) in [
        (v_a, ptr_sb_buf_in, 0u32),
        (v_b, ptr_sb_buf_in, 1),
        (v_c, ptr_sb_buf_c, 2),
        (v_meta, ptr_sb_buf_u, 3),
    ] {
        b.ty(OP_VARIABLE, &[ptr_ty, var, SC_STORAGE_BUFFER]);
        b.deco(OP_DECORATE, &[var, DEC_DESCRIPTOR_SET, 0]);
        b.deco(OP_DECORATE, &[var, DEC_BINDING, bind]);
    }

    // Workgroup shared arrays: sA[512], sB[512] of `elem_ty` (uint for dp4a, f32/f64 for fp).
    let c512 = b.cu(512);
    let wg_arr_ty = b.id();
    b.ty(OP_TYPE_ARRAY, &[wg_arr_ty, elem_ty, c512]);
    let ptr_wg_arr = b.id();
    b.ty(OP_TYPE_POINTER, &[ptr_wg_arr, SC_WORKGROUP, wg_arr_ty]);
    let ptr_wg_el = b.id();
    b.ty(OP_TYPE_POINTER, &[ptr_wg_el, SC_WORKGROUP, elem_ty]);
    let s_a = b.id();
    let s_b = b.id();
    b.ty(OP_VARIABLE, &[ptr_wg_arr, s_a, SC_WORKGROUP]);
    b.ty(OP_VARIABLE, &[ptr_wg_arr, s_b, SC_WORKGROUP]);

    let ptr_fn_u = b.id();
    b.ty(OP_TYPE_POINTER, &[ptr_fn_u, SC_FUNCTION, uint]);
    let ptr_fn_acc = b.id();
    b.ty(OP_TYPE_POINTER, &[ptr_fn_acc, SC_FUNCTION, acc_ty]);

    // Constants used inside body (placed in tycon).
    let c0 = b.cu(0);
    let c1 = b.cu(1);
    let c2 = b.cu(2);
    let c6 = b.cu(6);
    let c8 = b.cu(8);
    let c16 = b.cu(16);
    let c63 = b.cu(63);
    let c64 = b.cu(64);
    let c256 = b.cu(256);

    // Function variables.
    let ctr_k0 = b.fvar(ptr_fn_u);
    let ctr_t = b.fvar(ptr_fn_u);
    let acc_vars: Vec<u32> = (0..16).map(|_| b.fvar(ptr_fn_acc)).collect();

    // Entry block setup.
    let entry = b.id();
    b.ins(OP_LABEL, &[entry]);
    // Pre-allocate body splice after fvars, emitted below.
    let mut fvars_moved = core::mem::take(&mut b.fvars);
    b.body.append(&mut fvars_moved);

    let wgidv = b.load(uvec3, v_wgid);
    let lidv = b.load(uvec3, v_lid);
    let wg_x = b.e(OP_COMPOSITE_EXTRACT, uint, &[wgidv, 0]);
    let wg_y = b.e(OP_COMPOSITE_EXTRACT, uint, &[wgidv, 1]);
    let plane = b.e(OP_COMPOSITE_EXTRACT, uint, &[wgidv, 2]);
    let lx = b.e(OP_COMPOSITE_EXTRACT, uint, &[lidv, 0]);
    let ly = b.e(OP_COMPOSITE_EXTRACT, uint, &[lidv, 1]);

    let pm0 = b.ssbo_ptr(ptr_sb_u, v_meta, c0);
    let m_pad = b.load(uint, pm0);
    let pm1 = b.ssbo_ptr(ptr_sb_u, v_meta, c1);
    let n_pad = b.load(uint, pm1);
    let pm2 = b.ssbo_ptr(ptr_sb_u, v_meta, c2);
    let k_lim = b.load(uint, pm2);

    let ly16 = b.imul(ly, c16);
    let tid0 = b.iadd(ly16, lx);
    let tid1 = b.iadd(tid0, c256);
    let t0 = b.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[tid0, c6]);
    let l0 = b.e(OP_BITWISE_AND, uint, &[tid0, c63]);
    let t1 = b.e(OP_SHIFT_RIGHT_LOGICAL, uint, &[tid1, c6]);
    let l1 = b.e(OP_BITWISE_AND, uint, &[tid1, c63]);

    let row_wg = b.imul(wg_y, c64);
    let col_wg = b.imul(wg_x, c64);
    let row0_ld = b.iadd(row_wg, l0);
    let row1_ld = b.iadd(row_wg, l1);
    let col0_ld = b.iadd(col_wg, l0);
    let col1_ld = b.iadd(col_wg, l1);

    let km = b.imul(k_lim, m_pad);
    let kn = b.imul(k_lim, n_pad);
    let mn = b.imul(m_pad, n_pad);
    let base_a_plane = b.imul(plane, km);
    let base_b_plane = b.imul(plane, kn);
    let base_c_plane = b.imul(plane, mn);

    for &av in &acc_vars {
        b.store(av, zero_val);
    }
    b.store(ctr_k0, c0);

    // Outer loop: for (k0 = 0; k0 < k_lim; k0 += 8)
    let o_hdr = b.id();
    let o_chk = b.id();
    let o_body = b.id();
    let o_cont = b.id();
    let o_merge = b.id();
    b.ins(OP_BRANCH, &[o_hdr]);
    b.ins(OP_LABEL, &[o_hdr]);
    b.ins(OP_LOOP_MERGE, &[o_merge, o_cont, 0]);
    b.ins(OP_BRANCH, &[o_chk]);
    b.ins(OP_LABEL, &[o_chk]);
    let k0_cur = b.load(uint, ctr_k0);
    let o_cond = b.ult(k0_cur, k_lim);
    b.ins(OP_BRANCH_CONDITIONAL, &[o_cond, o_body, o_merge]);
    b.ins(OP_LABEL, &[o_body]);
    let k0_val = b.load(uint, ctr_k0);

    // Stage 2 global elements per thread into sA and sB.
    for (tid_x, t_x, row_x, col_x) in [(tid0, t0, row0_ld, col0_ld), (tid1, t1, row1_ld, col1_ld)] {
        let kw = b.iadd(k0_val, t_x);
        let in_k = b.ult(kw, k_lim);
        let l_then = b.id();
        let l_else = b.id();
        let l_end = b.id();
        b.ins(OP_SELECTION_MERGE, &[l_end, 0]);
        b.ins(OP_BRANCH_CONDITIONAL, &[in_k, l_then, l_else]);

        b.ins(OP_LABEL, &[l_then]);
        let kw_m = b.imul(kw, m_pad);
        let ai_1 = b.iadd(base_a_plane, kw_m);
        let ai = b.iadd(ai_1, row_x);
        let pa = b.ssbo_ptr(ptr_sb_in, v_a, ai);
        let va = b.load(elem_ty, pa);
        let psa_t = b.wg_ptr(ptr_wg_el, s_a, tid_x);
        b.store(psa_t, va);

        let kw_n = b.imul(kw, n_pad);
        let bi_1 = b.iadd(base_b_plane, kw_n);
        let bi = b.iadd(bi_1, col_x);
        let pb = b.ssbo_ptr(ptr_sb_in, v_b, bi);
        let vb = b.load(elem_ty, pb);
        let psb_t = b.wg_ptr(ptr_wg_el, s_b, tid_x);
        b.store(psb_t, vb);
        b.ins(OP_BRANCH, &[l_end]);

        b.ins(OP_LABEL, &[l_else]);
        let psa_z = b.wg_ptr(ptr_wg_el, s_a, tid_x);
        b.store(psa_z, stg_zero);
        let psb_z = b.wg_ptr(ptr_wg_el, s_b, tid_x);
        b.store(psb_z, stg_zero);
        b.ins(OP_BRANCH, &[l_end]);

        b.ins(OP_LABEL, &[l_end]);
    }

    b.wg_barrier();

    // Inner loop: for (t = 0; t < 8; ++t)
    b.store(ctr_t, c0);
    let i_hdr = b.id();
    let i_chk = b.id();
    let i_body = b.id();
    let i_cont = b.id();
    let i_merge = b.id();
    b.ins(OP_BRANCH, &[i_hdr]);
    b.ins(OP_LABEL, &[i_hdr]);
    b.ins(OP_LOOP_MERGE, &[i_merge, i_cont, 0]);
    b.ins(OP_BRANCH, &[i_chk]);
    b.ins(OP_LABEL, &[i_chk]);
    let t_cur = b.load(uint, ctr_t);
    let i_cond = b.ult(t_cur, c8);
    b.ins(OP_BRANCH_CONDITIONAL, &[i_cond, i_body, i_merge]);
    b.ins(OP_LABEL, &[i_body]);
    let t_val = b.load(uint, ctr_t);
    let t64 = b.imul(t_val, c64);
    let t64_ly = b.iadd(t64, ly);
    let t64_lx = b.iadd(t64, lx);

    let mut a_frag = [0u32; 4];
    let mut b_frag = [0u32; 4];
    for idx in 0..4 {
        let off = b.cu(idx as u32 * 16);
        let sa_i = b.iadd(t64_ly, off);
        let psa = b.wg_ptr(ptr_wg_el, s_a, sa_i);
        a_frag[idx] = b.load(elem_ty, psa);

        let sb_i = b.iadd(t64_lx, off);
        let psb = b.wg_ptr(ptr_wg_el, s_b, sb_i);
        b_frag[idx] = b.load(elem_ty, psb);
    }

    for ir in 0..4 {
        for jc in 0..4 {
            let av = acc_vars[ir * 4 + jc];
            let prev = b.load(acc_ty, av);
            let next = match kind {
                GemmSpvKind::Dp4aI8 => {
                    let dot = b.e(OP_SDOT, sint, &[a_frag[ir], b_frag[jc], PACKED_VEC_4X8]);
                    b.e(OP_IADD, sint, &[prev, dot])
                }
                GemmSpvKind::F32 | GemmSpvKind::F64 => {
                    let prod = b.e(OP_FMUL, elem_ty, &[a_frag[ir], b_frag[jc]]);
                    b.e(OP_FADD, elem_ty, &[prev, prod])
                }
            };
            b.store(av, next);
        }
    }

    b.ins(OP_BRANCH, &[i_cont]);
    b.ins(OP_LABEL, &[i_cont]);
    let t2 = b.load(uint, ctr_t);
    let tn = b.iadd(t2, c1);
    b.store(ctr_t, tn);
    b.ins(OP_BRANCH, &[i_hdr]);
    b.ins(OP_LABEL, &[i_merge]);

    b.wg_barrier();

    b.ins(OP_BRANCH, &[o_cont]);
    b.ins(OP_LABEL, &[o_cont]);
    let k0_2 = b.load(uint, ctr_k0);
    let k0_n = b.iadd(k0_2, c8);
    b.store(ctr_k0, k0_n);
    b.ins(OP_BRANCH, &[o_hdr]);
    b.ins(OP_LABEL, &[o_merge]);

    // Store 4×4 register tile to C[base_c_plane + r * n_pad + c].
    let r_base = b.iadd(row_wg, ly);
    let c_base = b.iadd(col_wg, lx);
    for ir in 0..4 {
        let roff = b.cu(ir as u32 * 16);
        let r = b.iadd(r_base, roff);
        let rn = b.imul(r, n_pad);
        let cr = b.iadd(base_c_plane, rn);
        for jc in 0..4 {
            let coff = b.cu(jc as u32 * 16);
            let col = b.iadd(c_base, coff);
            let cidx = b.iadd(cr, col);
            let pout = b.ssbo_ptr(ptr_sb_acc, v_c, cidx);
            let val = b.load(acc_ty, acc_vars[ir * 4 + jc]);
            b.store(pout, val);
        }
    }

    b.ins(OP_RETURN, &[]);
    b.ins(OP_FUNCTION_END, &[]);

    // Assemble final SPIR-V module.
    let bound = b.next;
    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, bound, 0];
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    if kind == GemmSpvKind::Dp4aI8 {
        w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_PRODUCT]);
        w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_INPUT_4X8_PACKED]);
        let ext = lit_string("SPV_KHR_integer_dot_product");
        w.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
        w.extend(ext);
    } else if kind == GemmSpvKind::F64 {
        w.extend([(2 << 16) | OP_CAPABILITY, CAP_FLOAT64]);
    }
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let main_name = lit_string("main");
    w.push(((5 + main_name.len() as u32) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, main_id]);
    w.extend(main_name);
    w.extend([v_wgid, v_lid]);
    w.extend([
        (6 << 16) | OP_EXECUTION_MODE,
        main_id,
        MODE_LOCAL_SIZE,
        16,
        16,
        1,
    ]);
    w.extend(b.deco);
    w.extend(b.tycon);
    w.extend([(5 << 16) | OP_FUNCTION, void_t, main_id, 0, fnty]);
    w.extend(b.body);
    w
}

/// Batched signed INT8 `OpSDot` (DP4A) `64 × 64` shared-memory tiled GEMM module (SPIR-V 1.3 words).
///
/// # Complexity
///
/// `O(1)` time and space (fixed ~350-word SPIR-V module).
#[must_use]
pub fn crt_i8_gemm_dp4a_module() -> Vec<u32> {
    emit_tiled_gemm_spv(GemmSpvKind::Dp4aI8)
}

/// [`crt_i8_gemm_dp4a_module`] encoded as little-endian bytes for the GPU stack's pipeline builder.
///
/// # Complexity
///
/// `O(1)` time and space.
#[must_use]
pub fn crt_i8_gemm_dp4a_bytes() -> Vec<u8> {
    crt_i8_gemm_dp4a_module()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// Native `f32` `64 × 64` shared-memory tiled GEMM module (SPIR-V 1.3 words) for Vulkan baseline.
///
/// # Complexity
///
/// `O(1)` time and space.
#[must_use]
pub fn gemm_f32_tiled_module() -> Vec<u32> {
    emit_tiled_gemm_spv(GemmSpvKind::F32)
}

/// [`gemm_f32_tiled_module`] encoded as little-endian bytes.
///
/// # Complexity
///
/// `O(1)` time and space.
#[must_use]
pub fn gemm_f32_tiled_bytes() -> Vec<u8> {
    gemm_f32_tiled_module()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// Native `f64` `64 × 64` shared-memory tiled GEMM module (SPIR-V 1.3 words, requires
/// `shaderFloat64`) for Vulkan baseline.
///
/// # Complexity
///
/// `O(1)` time and space.
#[must_use]
pub fn gemm_f64_tiled_module() -> Vec<u32> {
    emit_tiled_gemm_spv(GemmSpvKind::F64)
}

/// [`gemm_f64_tiled_module`] encoded as little-endian bytes.
///
/// # Complexity
///
/// `O(1)` time and space.
#[must_use]
pub fn gemm_f64_tiled_bytes() -> Vec<u8> {
    gemm_f64_tiled_module()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}
