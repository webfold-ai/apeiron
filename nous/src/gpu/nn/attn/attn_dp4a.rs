//! The DP4A attention lever: `Kb` builders for int8 q·k scores via `OpSDot`, moved verbatim out of
//! `simt_nn/mod.rs` (fold `modelfold/src/simt_nn/mod.rs`) to keep each file under 1500 lines.

use super::*;

impl Kb {
    /// A Workgroup-scope shared u32 array (the packed int8 query codes); returns (var, elem ptr).
    pub(crate) fn shared_u32(&mut self, len: u32) -> (u32, u32) {
        let clen = self.cu(len);
        let (arr, ptr_arr, var, ptr_el) = (self.id(), self.id(), self.id(), self.id());
        let u = self.uint;
        self.ty(OP_TYPE_ARRAY, &[arr, u, clen]);
        self.ty(OP_TYPE_POINTER, &[ptr_arr, SC_WORKGROUP, arr]);
        self.ty(OP_VARIABLE, &[ptr_arr, var, SC_WORKGROUP]);
        self.ty(OP_TYPE_POINTER, &[ptr_el, SC_WORKGROUP, u]);
        (var, ptr_el)
    }
    pub(crate) fn shared_load_u(&mut self, var: u32, ptr_el: u32, idx: u32) -> u32 {
        let u = self.uint;
        let p = self.e(OP_ACCESS_CHAIN, ptr_el, &[var, idx]);
        self.e(OP_LOAD, u, &[p])
    }
    pub(crate) fn shared_store_u(&mut self, var: u32, ptr_el: u32, idx: u32, val: u32) {
        let p = self.e(OP_ACCESS_CHAIN, ptr_el, &[var, idx]);
        self.ins(OP_STORE, &[p, val]);
    }
    /// Store f32 `val` reinterpreted into `buf[idx]` of a u32 SSBO (the int8 K cache word).
    pub(crate) fn store_u(&mut self, buf: u32, idx: u32, val: u32) {
        let psu = self.ptr_sb_u;
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, psu, &[buf, c0, idx]);
        self.ins(OP_STORE, &[p, val]);
    }
    /// A function-scope signed-i32 variable (the DP4A accumulator).
    pub(crate) fn fvar_s(&mut self) -> u32 {
        let s = self.sint_ty();
        if self.ptr_fn_s == 0 {
            self.ptr_fn_s = self.id();
            let p = self.ptr_fn_s;
            self.ty(OP_TYPE_POINTER, &[p, SC_FUNCTION, s]);
        }
        let t = self.ptr_fn_s;
        self.fvar(t)
    }
    pub(crate) fn sconst0(&mut self) -> u32 {
        if self.sint0 == 0 {
            let s = self.sint_ty();
            self.sint0 = self.id();
            let z = self.sint0;
            self.ty(OP_CONSTANT, &[s, z, 0]);
        }
        self.sint0
    }
    pub(crate) fn load_var_s(&mut self, var: u32) -> u32 {
        let s = self.sint_ty();
        self.e(OP_LOAD, s, &[var])
    }
    /// The int8 code of `round(v/scale)` clamped ±127, as the low byte (two's-complement u32) —
    /// the SAME chart the activation quantizer packs (`emit_quantize_from_shared`), one element.
    pub(crate) fn int8_code(&mut self, v: u32, scale: u32) -> u32 {
        let q = self.fdiv(v, scale);
        let half = self.cf(0.5);
        let nhalf = self.cf(-0.5);
        let zf = self.cf(0.0);
        let bt = self.bool_t;
        let pos = self.e(OP_FORD_GREATER_THAN, bt, &[q, zf]);
        let f = self.float;
        let adj = self.e(OP_SELECT, f, &[pos, half, nhalf]);
        let qa = self.fadd(q, adj);
        let hi = self.cf(127.0);
        let lo = self.cf(-127.0);
        let g = self.glsl;
        let q1 = self.e(OP_EXT_INST, f, &[g, GLSL_FMIN, qa, hi]);
        let q2 = self.e(OP_EXT_INST, f, &[g, GLSL_FMAX2, q1, lo]);
        let s = self.sint_ty();
        let si = self.e(OP_CONVERT_F_TO_S, s, &[q2]);
        let u = self.uint;
        let ub = self.e(OP_BITCAST, u, &[si]);
        let cff = self.cu(0xFF);
        self.e(OP_BITWISE_AND, u, &[ub, cff])
    }
    /// **The inverse of [`Self::int8_code`]**: byte `sub` of `word`, sign-extended, as f32.
    ///
    /// Sign extension without `OpShiftRightArithmetic`: `(x ^ 0x80) − 0x80` wraps in uint and
    /// bitcasts to exactly `i8`'s value over the whole `0..255` range. This is the THIRD site
    /// needing it — `dp4a_chart_fold`'s two-level prelude has the other — so it is a helper rather
    /// than a fourth transcription of a five-instruction idiom whose failure mode is a silently
    /// wrong sign on half the codes.
    pub(crate) fn int8_lane_f(&mut self, word: u32, sub: u32) -> u32 {
        let u = self.uint;
        let c8 = self.cu(8);
        let sh = self.imul(sub, c8);
        let sd = self.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[word, sh]);
        let cff = self.cu(0xff);
        let b = self.e(OP_BITWISE_AND, u, &[sd, cff]);
        let c80 = self.cu(0x80);
        let xr = self.e(OP_BITWISE_XOR, u, &[b, c80]);
        let sb = self.e(OP_ISUB, u, &[xr, c80]);
        let s = self.sint_ty();
        let si = self.e(OP_BITCAST, s, &[sb]);
        let f = self.float;
        self.e(OP_CONVERT_S_TO_F, f, &[si])
    }
    /// Pack 4 f32 values `buf[base..base+4]` into one int8 word (4 codes) with `scale`.
    pub(crate) fn pack_int8_global(&mut self, buf: u32, base: u32, scale: u32) -> u32 {
        let word = self.fvar_u();
        let z = self.cu(0);
        self.store_var(word, z);
        let c0 = self.cu(0);
        let four = self.cu(4);
        self.loop_u(c0, four, |mut k, b| {
            let idx = k.iadd(base, b);
            let v = k.load_f(buf, idx);
            let byte = k.int8_code(v, scale);
            let u = k.uint;
            let c8 = k.cu(8);
            let sh = k.imul(b, c8);
            let shifted = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[byte, sh]);
            let w0 = k.load_var_u(word);
            let w1 = k.e(OP_BITWISE_OR, u, &[w0, shifted]);
            k.store_var(word, w1);
            k
        });
        self.load_var_u(word)
    }
    /// Reduce `absmax_{i<n} |buf[base+i]|` into `red[0]` (shared, power-of-two `wg`); each lane
    /// folds its strided slice, a shared tree-reduce closes the max. Floor `red[0] ≥ 1e-12`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn absmax_reduce_global(
        &mut self,
        buf: u32,
        base: u32,
        red: u32,
        redp: u32,
        n: u32,
        wg: u32,
        tid: u32,
    ) {
        let cwg = self.cu(wg);
        let cn = self.cu(n);
        let mxv = self.fvar_f();
        let tiny = self.cf(1.0e-12);
        self.store_var(mxv, tiny);
        self.loop_step(tid, cn, cwg, |k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(buf, idx);
            let f = k.float;
            let g = k.glsl;
            let av = k.e(OP_EXT_INST, f, &[g, GLSL_FABS, v]);
            let m0 = k.load_var_f(mxv);
            let m1 = k.ext2(GLSL_FMAX, m0, av);
            k.store_var(mxv, m1);
        });
        let a = self.load_var_f(mxv);
        self.shared_store(red, redp, tid, a);
        self.wg_barrier();
        self.tree_reduce(red, redp, wg, tid, true);
    }
    /// The integer q·k for position `s` over words `w0 .. w0+nwords`:
    /// `Σ OpSDot(qq[w], Kq[(kbase_w+w)·ct+s])` → i32 → f32. `qq` is the shared
    /// packed-int8 query, `kcq` the packed-int8 K cache (word-i-major). This
    /// is the gemv's `SealChartFold` on the SCORE — 4 code·MACs/instruction, K one byte not two.
    /// The word range is one 8-dim K-scale block when the caller scores blockwise
    /// (`w0 = b·2`, `nwords = 2` at any `hd` divisible by 8), the whole head otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dp4a_score(
        &mut self,
        kcq: u32,
        qq: u32,
        qqp: u32,
        kbase_w: u32,
        s: u32,
        ct: u32,
        w0: u32,
        nwords: u32,
    ) -> u32 {
        self.dp4a = true;
        let sint = self.sint_ty();
        let iacc = self.fvar_s();
        let z = self.sconst0();
        self.store_var(iacc, z);
        let c0 = self.cu(0);
        self.loop_u(c0, nwords, |mut k, j| {
            let w = k.iadd(w0, j);
            let qw = k.shared_load_u(qq, qqp, w);
            let krow = k.iadd(kbase_w, w);
            let kw1 = k.imul(krow, ct);
            let kidx = k.iadd(kw1, s);
            let kw = k.load_u(kcq, kidx);
            let d4 = k.e(OP_SDOT, sint, &[qw, kw, PACKED_VEC_4X8]);
            let a0 = k.load_var_s(iacc);
            let a1 = k.e(OP_IADD, sint, &[a0, d4]);
            k.store_var(iacc, a1);
            k
        });
        let isum = self.load_var_s(iacc);
        let f = self.float;
        self.e(OP_CONVERT_S_TO_F, f, &[isum])
    }
    /// One output row's affine-chart DP4A dot: `Σ_{b<blocks} d_b·(Σ q·x)_b·sx_b + m_b·xs_b`,
    /// `w` k-packed col-major (`widx = (b·cpb+cj)·cm + r`), `dm` f16-packed `(d,m)` at `b·cm+r`.
    /// `act_shared` selects the activation-chart source — shared `(xq,sx,xs)` (the fused-norm
    /// gemv's in-kernel chart) when true, else global buffers (a megakernel's cross-barrier
    /// chart) when false; `xqp/sxp/xsp` are the shared array's byte-offset id, ignored when
    /// global. Literal extraction of `gemv_dp4a_norm_module`'s inlined block loop — same emission
    /// order, so results stay bit-identical to the pre-refactor kernel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dp4a_chart_fold(
        &mut self,
        w: u32,
        scale: ChartScale,
        r: u32,
        cm: u32,
        start_blk: u32,
        bound_blk: u32,
        xq: u32,
        xqp: u32,
        sx: u32,
        sxp: u32,
        xs: u32,
        xsp: u32,
        carrier: crate::gpu::simt::Carrier,
        act_shared: bool,
        // **Block offset the STAGED activation is zero-based against**, `None` when the shared
        // arrays span the whole `k` (every caller but the windowed `gemv_actq`).
        //
        // Split-K already windows the WORK to `[start_blk, bound_blk)`, but the arrays were still
        // allocated for all of `k` — 5.25 B per k element, which is 91 392 B at k=17408 against
        // this device's 49 152 B `maxComputeSharedMemorySize`
        // (`results/gemv-shared-is-over-the-limit.md`). Sizing them to the WINDOW and re-basing the
        // reads is what takes that back. `None` emits no subtraction at all, so the SPIR-V of every
        // other kernel is byte-identical rather than merely equivalent.
        xq_base_blk: Option<u32>,
        // **`Carrier::Q3`'s plane-B element offset within `w`**, 0 for every single-plane carrier.
        // Three bits do not divide 32, so Q3 rides Q2's phase loop for the low two bits and folds
        // the high bit in from a second plane appended to the SAME buffer — see
        // `q3_planes_gpu_chart` for the layout and why plane B is bit-permuted.
        plane_b_off: u32,
        // **Compile-time block count of `[start_blk, bound_blk)`**, or 0 when the caller cannot
        // state one (the refuted `Mapping::Coop`, whose last lane's window is clamped at runtime).
        // It exists only for `DEC_UNROLL`: an unrolled iteration computes `u` terms, so the loop
        // must run a whole number of chunks and must not read past a clamped window.
        span: u32,
    ) -> u32 {
        self.dp4a = true;
        let q3 = carrier == crate::gpu::simt::Carrier::Q3;
        let q5 = carrier == crate::gpu::simt::Carrier::Q5;
        let q6 = carrier == crate::gpu::simt::Carrier::Q6;
        assert!(
            (!q3 && !q5 && !q6) || plane_b_off != 0,
            "a two-plane chart (Carrier::Q3/Q5/Q6) without a plane-B offset would decode only the low \
bits of every weight"
        );
        let sint = self.sint_ty();
        let codes_per_word = carrier.pack();
        let dpw = codes_per_word / 4;
        let cpb = 32 / codes_per_word;
        let wbits = 32 / codes_per_word;
        let byte_mask = 0x0101_0101u32 * ((1u32 << wbits) - 1);
        let split = dpw > 1;

        // ── the row's scale source, resolved ONCE outside the block loop ──
        //
        // SINGLE-LEVEL (`sup == 0`): `dm[b·cm + r]` is an f16 `(d, lo)` pair — **1.0 bits/weight**
        // of metadata, which `results/where-the-27b-bits-go.md` measures as the largest single
        // quality lever on the 27B: at a fixed budget it is 0.5 bits/weight that the CODES could
        // have had, worth ~2x MSE by the ladder in `results/quantiser-rung-ladder.md`.
        //
        // TWO-LEVEL (`sup != 0`): `sup[sb·m + r]` is the super-block's f16 `(d, dmin)` and
        // `sub[b·mrow + r/2]` packs TWO rows' `(scale code, min code)` bytes per word. Decode must
        // reproduce llama.cpp exactly: `d = f16(d)·code`, `lo = -(f16(dmin)·code)`, both products
        // in f32. The codes are the 6-bit Q4_K values, so no value changes; reading them as signed
        // bytes or pairing the wrong row still emits plausible logits, which is why
        // `two_level_face_reconstructs_llama_cpp_scales_exactly` decodes the real buffer and
        // `two_level_gpu_chart_is_a_permutation_of_the_row_chart` pins the pairing.
        let two_level = scale.sup_off != 0;
        let dm = scale.dm;
        let (csh, rhalf, cmrow) = if two_level {
            let u = self.uint;
            // `r & 1` selects the 16-bit half (shift = par·16), `r >> 1` the word.
            let c1 = self.cu(1);
            let par = self.e(OP_BITWISE_AND, u, &[r, c1]);
            let c4 = self.cu(4);
            let sh = self.e(OP_SHIFT_LEFT_LOGICAL, u, &[par, c4]);
            let rh = self.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[r, c1]);
            (sh, rh, self.cu(scale.mrow))
        } else {
            (0, 0, 0)
        };
        let coff = if two_level { self.cu(scale.sup_off) } else { 0 };

        // ── `DEC_UNROLL` (default 2): blocks per loop iteration ─────────────────────────────────
        //
        // The loop below is a dependent chain per block — load the code word, unpack, two OpSUDot,
        // convert, one f32 add — and at 4-5 warps/SM (the 7B `o`/`qkv`/`dn` grids) one chain per
        // thread leaves the HBM pipe idle. Computing `u` terms before adding them gives `u`
        // independent load chains in flight and keeps the f32 sum in block order, so the value is
        // the one the one-at-a-time loop produces. `span` is required for the chunk count and for
        // not reading past a clamped window.
        //
        // Measured at the 7B on the 4090 (`DEC_PDL=0`, `DEC_TL=0`, 128 tokens): `u = 1` 144.0,
        // `u = 2` 154.0, `u = 4` 153.4, `u = 8` 142.4 tok/s; `SEQHASH` is `283fd73ceaa84db5` at
        // every arm, so the reassociation-free form is confirmed against the shipped token
        // stream, not only against the unit tests. `u = 2` is the default because the win is the
        // `dn`/`o` grids (2 007 → 1 660 µs and 447 → 381 µs) and `u = 8` spills.
        // `crate::gpu::decode` is behind the `gpu` feature, and this file is compiled by the
        // extraction crate with that feature off (`proof/extract` mounts `nous/src/gpu` for the `Kb`
        // port), so the dial is read with `std::env` here rather than through `decode::envu`.
        let unroll = std::env::var_os("DEC_UNROLL")
            .and_then(|v| v.to_str().and_then(|s| s.parse::<u32>().ok()))
            .unwrap_or(2);
        let u = if unroll > 1 && span > 0 && span % unroll == 0 {
            unroll
        } else {
            1
        };
        if u > 1 {
            let accf = self.fvar_f();
            let z = self.cf(0.0);
            self.store_var(accf, z);
            let c0 = self.cu(0);
            let cn = self.cu(span / u);
            self.loop_u(c0, cn, |mut kb, ci| {
                let ccu = kb.cu(u);
                let base = kb.imul(ci, ccu);
                let b0 = kb.iadd(start_blk, base);
                let mut terms = Vec::with_capacity(u as usize);
                for j in 0..u {
                    let cj = kb.cu(j);
                    let b = kb.iadd(b0, cj);
                    terms.push(kb.dp4a_block_term(
                        w,
                        scale,
                        r,
                        cm,
                        b,
                        [xq, xqp, sx, sxp, xs, xsp],
                        carrier,
                        act_shared,
                        xq_base_blk,
                        plane_b_off,
                    ));
                }
                let mut acc = kb.load_var_f(accf);
                for t in terms {
                    acc = kb.fadd(acc, t);
                }
                kb.store_var(accf, acc);
                kb
            });
            return self.load_var_f(accf);
        }

        let accf = self.fvar_f();
        let zf = self.cf(0.0);
        self.store_var(accf, zf);
        self.loop_u(start_blk, bound_blk, |mut kb, b| {
            // block prelude: the block's (d, lo) off whichever scale face is bound, and its sx / Σx
            let mut dmw_q6 = 0;
            let (dval, mval) = if two_level {
                let u = kb.uint;
                let bm = kb.imul(b, cmrow);
                let sidx = kb.iadd(bm, rhalf);
                let word = kb.load_u(dm, sidx);
                let half = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[word, csh]);
                // the super-block's f16 pair, one load per eight blocks
                let c3 = kb.cu(3);
                let sb = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[b, c3]);
                let sbm = kb.imul(sb, cm);
                let srr = kb.iadd(sbm, r);
                let spi = kb.iadd(srr, coff);
                let supw = kb.load_u(dm, spi);
                let v2 = kb.vec2f;
                let g = kb.glsl;
                let unp = kb.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, supw]);
                let f = kb.float;
                if q6 {
                    // `Carrier::Q6`: the 16-bit half is `(sc_a, sc_b)`, folded into the integer
                    // dot by the inner loop; sup's low half is the checkpoint's f16 `d`, so no
                    // product is formed or rounded.
                    dmw_q6 = half;
                    (kb.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]), 0)
                } else {
                    let cff = kb.cu(0xff);
                    let dc = kb.e(OP_BITWISE_AND, u, &[half, cff]);
                    let c8 = kb.cu(8);
                    let hi = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[half, c8]);
                    let mc = kb.e(OP_BITWISE_AND, u, &[hi, cff]);
                    let ds = kb.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]);
                    let dms = kb.e(OP_COMPOSITE_EXTRACT, f, &[unp, 1]);
                    let dcf = kb.e(OP_CONVERT_U_TO_F, f, &[dc]);
                    let mcf = kb.e(OP_CONVERT_U_TO_F, f, &[mc]);
                    // `dm` holds `f16(d·code)` and `-f16(dmin·code)` on the single-level face;
                    // quantise the same product so the compressed face reproduces it bit for bit.
                    // `DEC_TLI=1` rounds through the f32 mantissa on the full-rate ALU pipe
                    // instead of `OpQuantizeToF16` on the quarter-rate F2F unit (see `f16_round`).
                    let intq = crate::gpu::nn::norm::dec_tli();
                    let dprod = kb.fmul(ds, dcf);
                    let dv = if intq {
                        kb.f16_round(dprod)
                    } else {
                        kb.e(OP_QUANTIZE_TO_F16, f, &[dprod])
                    };
                    let mprod = kb.fmul(dms, mcf);
                    let mq = if intq {
                        kb.f16_round(mprod)
                    } else {
                        kb.e(OP_QUANTIZE_TO_F16, f, &[mprod])
                    };
                    let mv = kb.e(OP_FNEG, f, &[mq]);
                    (dv, mv)
                }
            } else {
                let bm = kb.imul(b, cm);
                let dmidx = kb.iadd(bm, r);
                let dmw = kb.load_u(dm, dmidx);
                dmw_q6 = dmw;
                let v2 = kb.vec2f;
                let g = kb.glsl;
                let unp = kb.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, dmw]);
                let f = kb.float;
                (
                    kb.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]),
                    kb.e(OP_COMPOSITE_EXTRACT, f, &[unp, 1]),
                )
            };
            let sxv = if act_shared {
                let b = match xq_base_blk {
                    Some(base) => {
                        let u = kb.uint;
                        kb.e(OP_ISUB, u, &[b, base])
                    }
                    None => b,
                };
                kb.shared_load(sx, sxp, b)
            } else {
                kb.load_f(sx, b)
            };
            let xsv = if act_shared {
                let b = match xq_base_blk {
                    Some(base) => {
                        let u = kb.uint;
                        kb.e(OP_ISUB, u, &[b, base])
                    }
                    None => b,
                };
                kb.shared_load(xs, xsp, b)
            } else {
                kb.load_f(xs, b)
            };
            // Q3/Q5: the high-bit plane, ONE word per (32-block, row) — loop-invariant across `cj`
            // and `l`, so it is fetched here rather than per phase. (Q6 has TWO words per block,
            // selected by `cj >> 1`, fetched per `cj` below.)
            let bword = if q3 || q5 {
                let coff = kb.cu(plane_b_off);
                let bm2 = kb.imul(b, cm);
                let bi1 = kb.iadd(bm2, r);
                let bi = kb.iadd(bi1, coff);
                kb.load_u(w, bi)
            } else {
                0
            };
            // inner: cpb weight words, each 1 (Q8) / 2 (Q4) / 4 (Q2) phases of OpSUDot
            let accq = kb.fvar_s();
            let s0 = kb.sconst0();
            kb.store_var(accq, s0);
            let ccpb = kb.cu(cpb);
            let c0b = kb.cu(0);
            kb.loop_u(c0b, ccpb, |mut kb, cj| {
                let ccpb2 = kb.cu(cpb);
                let cbase = kb.imul(b, ccpb2);
                let c = kb.iadd(cbase, cj);
                let widx1 = kb.imul(c, cm);
                let widx = kb.iadd(widx1, r);
                let wword = kb.load_u(w, widx);
                // Q6: the block's two plane-B words sit at `plane_b_off + (2b + wi)·m + r`; chart
                // word `cj` reads `wi = cj >> 1`. The int8 sub-block scale for this `cj` is
                // `sc_a` (cj 0..1) or `sc_b` (cj 2..3), sign-extended by `(x ^ 0x80) - 0x80`. On
                // the single-level face the pair is dm bits 16..31; on the two-level face it is
                // the 16-bit sub half, so the shift starts at 0.
                let (bw6, sc6) = if q6 {
                    let u = kb.uint;
                    let c1 = kb.cu(1);
                    let wi = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[cj, c1]);
                    let c2 = kb.cu(2);
                    let b2 = kb.imul(b, c2);
                    let row = kb.iadd(b2, wi);
                    let rm = kb.imul(row, cm);
                    let coff = kb.cu(plane_b_off);
                    let i1 = kb.iadd(rm, r);
                    let bi = kb.iadd(i1, coff);
                    let bw = kb.load_u(w, bi);
                    let c8 = kb.cu(8);
                    let sh8 = kb.imul(wi, c8);
                    let c16 = kb.cu(if two_level { 0 } else { 16 });
                    let shs = kb.iadd(sh8, c16);
                    let shifted = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[dmw_q6, shs]);
                    let cff = kb.cu(0xff);
                    let byte = kb.e(OP_BITWISE_AND, u, &[shifted, cff]);
                    let c80 = kb.cu(0x80);
                    let xr = kb.e(OP_BITWISE_XOR, u, &[byte, c80]);
                    let sb = kb.e(OP_ISUB, u, &[xr, c80]);
                    let s = kb.sint_ty();
                    (bw, kb.e(OP_BITCAST, s, &[sb]))
                } else {
                    (0, 0)
                };
                let xbase = if split {
                    let cdp = kb.cu(dpw);
                    kb.imul(c, cdp)
                } else {
                    c
                };
                let u = kb.uint;
                for l in 0..dpw {
                    let src = if !split {
                        wword
                    } else if l == 0 {
                        let mask = kb.cu(byte_mask);
                        kb.e(OP_BITWISE_AND, u, &[wword, mask])
                    } else {
                        let csh = kb.cu(wbits * l);
                        let shd = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[wword, csh]);
                        let mask = kb.cu(byte_mask);
                        kb.e(OP_BITWISE_AND, u, &[shd, mask])
                    };
                    // Q3: four CONTIGUOUS high bits for this phase, expanded to one per byte at
                    // bit 2. `(x · 0x00204081) & 0x01010101` scatters nibble bit `i` to byte `i`;
                    // it is only valid because `q3_planes_gpu_chart` permuted plane B so a phase's
                    // bits are adjacent — at the natural stride of 4 the partial products collide.
                    let src = if q3 {
                        let cjsh = kb.cu(16);
                        let sh1 = kb.imul(cj, cjsh);
                        let cl4 = kb.cu(4 * l);
                        let sh = kb.iadd(sh1, cl4);
                        let shifted = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[bword, sh]);
                        let cf = kb.cu(0xF);
                        let nib = kb.e(OP_BITWISE_AND, u, &[shifted, cf]);
                        let spread = kb.cu(0x0020_4081);
                        let mul = kb.e(OP_IMUL, u, &[nib, spread]);
                        let one = kb.cu(0x0101_0101);
                        let bits = kb.e(OP_BITWISE_AND, u, &[mul, one]);
                        let c2 = kb.cu(2);
                        let hi = kb.e(OP_SHIFT_LEFT_LOGICAL, u, &[bits, c2]);
                        kb.e(OP_BITWISE_OR, u, &[src, hi])
                    } else if q5 {
                        // Q5: the plane-B word holds, contiguously per phase, the fifth bit of this
                        // phase's four codes (`pack_q5_0_raw` permutes them so they are adjacent —
                        // at the natural nibble stride the `0x0204_0810` partial products collide).
                        // `x · 0x0204_0810 & 0x1010_1010` scatters nibble bit `i` to bit 4 of byte
                        // `i`, exactly the lane plane A placed the nibble's low four bits in.
                        let cjsh = kb.cu(8);
                        let sh1 = kb.imul(cj, cjsh);
                        let cl4 = kb.cu(4 * l);
                        let sh = kb.iadd(sh1, cl4);
                        let shifted = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[bword, sh]);
                        let cf = kb.cu(0xF);
                        let nib = kb.e(OP_BITWISE_AND, u, &[shifted, cf]);
                        let spread = kb.cu(0x0204_0810);
                        let mul = kb.e(OP_IMUL, u, &[nib, spread]);
                        let hi_mask = kb.cu(0x1010_1010);
                        let hi = kb.e(OP_BITWISE_AND, u, &[mul, hi_mask]);
                        kb.e(OP_BITWISE_OR, u, &[src, hi])
                    } else if q6 {
                        // Q6: U = low nibbles | (two high bits << 4), bytes 0..63. The high bits of
                        // this phase's four codes are bits `s..s+1` of each byte of the plane-B word,
                        // `s = 2·(p & 3)`, `p = 2cj + l`, i.e. `4·(cj & 1) + 2l` (`pack_q6_k_raw`).
                        // `(U + 0x60606060) ^ 0x80808080` is the signed byte `u - 32` per lane (no
                        // inter-byte carry: `u + 0x60 <= 0x9F`).
                        let c1 = kb.cu(1);
                        let par = kb.e(OP_BITWISE_AND, u, &[cj, c1]);
                        let c4 = kb.cu(4);
                        let s1 = kb.imul(par, c4);
                        let cl2 = kb.cu(2 * l);
                        let sh = kb.iadd(s1, cl2);
                        let shifted = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[bw6, sh]);
                        let m3 = kb.cu(0x0303_0303);
                        let two = kb.e(OP_BITWISE_AND, u, &[shifted, m3]);
                        let c4b = kb.cu(4);
                        let hi = kb.e(OP_SHIFT_LEFT_LOGICAL, u, &[two, c4b]);
                        let uu = kb.e(OP_BITWISE_OR, u, &[src, hi]);
                        let bias = kb.cu(0x6060_6060);
                        let ub = kb.e(OP_IADD, u, &[uu, bias]);
                        let flip = kb.cu(0x8080_8080);
                        kb.e(OP_BITWISE_XOR, u, &[ub, flip])
                    } else {
                        src
                    };
                    let xqi = if l == 0 {
                        xbase
                    } else {
                        let cl = kb.cu(l);
                        kb.iadd(xbase, cl)
                    };
                    let xw = if act_shared {
                        // words are 8 per 32-block, so the element base is `8 * base_blk`
                        let xqi = match xq_base_blk {
                            Some(base) => {
                                let c8 = kb.cu(8);
                                let woff = kb.imul(base, c8);
                                let u = kb.uint;
                                kb.e(OP_ISUB, u, &[xqi, woff])
                            }
                            None => xqi,
                        };
                        kb.shared_load_u(xq, xqp, xqi)
                    } else {
                        kb.load_u(xq, xqi)
                    };
                    let d4 = if q6 {
                        // signed x signed; `sc6 · d4` summed over all eight phases equals
                        // `sc_a · acc_a + sc_b · acc_b` exactly (|sum| < 2^24, so int32 is exact)
                        let d = kb.e(OP_SDOT, sint, &[xw, src, PACKED_VEC_4X8]);
                        kb.e(OP_IMUL, sint, &[d, sc6])
                    } else {
                        kb.e(OP_SUDOT, sint, &[xw, src, PACKED_VEC_4X8])
                    };
                    let a0 = kb.load_var_s(accq);
                    let a1 = kb.e(OP_IADD, sint, &[a0, d4]);
                    kb.store_var(accq, a1);
                }
                kb
            });
            // block epilogue: acc += (d·float(Σqx))·sx + m·Σx
            let accqi = kb.load_var_s(accq);
            let f2 = kb.float;
            let accqf = kb.e(OP_CONVERT_S_TO_F, f2, &[accqi]);
            let dq = kb.fmul(dval, accqf);
            let dqs = kb.fmul(dq, sxv);
            // Q6 has no `lo` term: its dm word's upper half is (sc_a, sc_b), not an f16
            let s2 = if q6 {
                dqs
            } else {
                let mxs = kb.fmul(mval, xsv);
                kb.fadd(dqs, mxs)
            };
            let a0 = kb.load_var_f(accf);
            let a1 = kb.fadd(a0, s2);
            kb.store_var(accf, a1);
            kb
        });
        self.load_var_f(accf)
    }

    /// The direct (F16 / F32) gemv fold — the non-chart sibling of [`Kb::dp4a_chart_fold`].
    /// Accumulates `Σ_k W[k·M+r] · x̂[k]` over the element window `[start_k, bound_k)`, reading the
    /// normalized activation `x̂` from **shared** `nrm` (the fused rmsnorm's output — no global
    /// round-trip). F16 weights are 2 rows per u32 word (`UnpackHalf2x16`, dynamic lane `r % 2`),
    /// byte-matching `simt::gemv_module`'s F16 layout; F32 is a direct load. `m % pack == 0`.
    pub(crate) fn direct_fold(
        &mut self,
        w: u32,
        r: u32,
        start_k: u32,
        bound_k: u32,
        nrm: u32,
        nrmp: u32,
        m: u32,
        carrier: crate::gpu::simt::Carrier,
    ) -> u32 {
        let pack = carrier.pack(); // F16 → 2, F32 → 1
        let f = self.float;
        let accf = self.fvar_f();
        let zf = self.cf(0.0);
        self.store_var(accf, zf);
        // per-invocation: the row's word column (r / pack) and F16 unpack lane (r % pack)
        let (wcol, lane) = if pack > 1 {
            let cpack = self.cu(pack);
            (self.udiv(r, cpack), self.umod(r, cpack))
        } else {
            (r, 0)
        };
        let words_per_col = m / pack;
        self.loop_u(start_k, bound_k, |mut kb, kid| {
            let wval = if pack > 1 {
                let cwords = kb.cu(words_per_col);
                let wi1 = kb.imul(kid, cwords);
                let widx = kb.iadd(wi1, wcol);
                let wraw = kb.load_u(w, widx);
                let v2 = kb.vec2f;
                let g = kb.glsl;
                let unp = kb.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, wraw]);
                kb.e(OP_VECTOR_EXTRACT_DYNAMIC, f, &[unp, lane])
            } else {
                let cm = kb.cu(m);
                let wi1 = kb.imul(kid, cm);
                let widx = kb.iadd(wi1, r);
                kb.load_f(w, widx)
            };
            let xv = kb.shared_load(nrm, nrmp, kid);
            let prod = kb.fmul(wval, xv);
            let a0 = kb.load_var_f(accf);
            let a1 = kb.fadd(a0, prod);
            kb.store_var(accf, a1);
            kb
        });
        self.load_var_f(accf)
    }
}

// ── the int4 K plane (Orca item 673): `KvCarrier::Q4`'s chart on the device ────────────────────
//
// At `APEIRON_KV_BITS = 4` the device K plane is the CPU carrier's (`crate::engine::attn::i8`):
// int4 two's-complement codes, one f32 scale per [`I4_GROUP`] codes, the scale `max |x| / 7` of
// the group (the unit scale where that is not a positive finite number), the code
// `round_ties_even(x / scale)` clamped to `-8..=7`. [`Kb::int4_code`] and [`Kb::i4_scales_shared`]
// ARE that quantiser, instruction for instruction, so the plane the writers store is the CPU
// `quantise_row_i4` pack value for value (`src/gpu/nn/attn/kv4_tests.rs`: byte for byte once the
// nibble permutation is undone, the scales bit for bit).
//
// The nibble order is the host's `engine::attn::i8::i4_nibble_slot`, the one layout (`docs/design/
// item673-device-q4-kv.md`): code `8w+i` of word `w` sits in nibble `2·(i mod 4) + i/4`, so the
// even nibbles are codes `8w..8w+3` and the odd ones `8w+4..8w+7`. Phase 0 dots `qq[2w]` (query dims `8w..8w+3`,
// the sequential packing every query packer already emits) against `(W << 4) & 0xF0F0F0F0` and
// phase 1 `qq[2w+1]` against `W & 0xF0F0F0F0`: each nibble is read from the HIGH half of its byte,
// where `OpSDot` takes it for the signed lane `16·code` (the sign bit lands on bit 7). Each dot
// is therefore `16·Σ q·code`, an exact power of two, and [`Kb::dp4a_score_i4`] scales it out once
// per key.

/// GLSL.std.450 `RoundEven` (enumerant 2): nearest integer, ties to the even one — the CPU
/// quantiser's `round_ties_even`. `Round` (1) leaves the tie to the implementation.
const GLSL_ROUND_EVEN: u32 = 2;

/// The int4 chart's group width in codes: the CPU carrier's own constant.
pub(crate) const I4_GROUP: u32 = crate::engine::attn::i8::I4_GROUP as u32;

impl Kb {
    /// The int4 code of `v / scale` as a two's-complement nibble (`0..=15`): the CPU
    /// `quantise_row_i4` code map — binary32 division, round to nearest with ties to even, clamp
    /// to `-8..=7` (`FMin`/`FMax`), one conversion to `i32` whose low four bits are the nibble.
    pub(crate) fn int4_code(&mut self, v: u32, scale: u32) -> u32 {
        let q = self.fdiv(v, scale);
        let r = self.ext1(GLSL_ROUND_EVEN, q);
        let f = self.float;
        let g = self.glsl;
        let hi = self.cf(crate::engine::attn::i8::CODE_MAX_I4 as f32);
        let q1 = self.e(OP_EXT_INST, f, &[g, GLSL_FMIN, r, hi]);
        let lo = self.cf(crate::engine::attn::i8::CODE_MIN_I4 as f32);
        let q2 = self.e(OP_EXT_INST, f, &[g, GLSL_FMAX2, q1, lo]);
        let s = self.sint_ty();
        let si = self.e(OP_CONVERT_F_TO_S, s, &[q2]);
        let u = self.uint;
        let ub = self.e(OP_BITCAST, u, &[si]);
        let c15 = self.cu(0xF);
        self.e(OP_BITWISE_AND, u, &[ub, c15])
    }

    /// Pack `src[base..base+8]` of a Workgroup-shared f32 row into one int4 word in the
    /// permuted nibble order, against the group scale `skg[base / 32]` (shared, written by
    /// [`Self::i4_scales_shared`]).
    ///
    /// # Complexity
    ///
    /// 8 shared loads, 8 codes and 8 shift/ORs: `O(1)` per word.
    pub(crate) fn pack_int4_shared(
        &mut self,
        src: u32,
        srcp: u32,
        base: u32,
        skg: u32,
        skgp: u32,
    ) -> u32 {
        let c32 = self.cu(I4_GROUP);
        let g = self.udiv(base, c32);
        let sc = self.shared_load(skg, skgp, g);
        let word = self.fvar_u();
        let z = self.cu(0);
        self.store_var(word, z);
        for i in 0..8u32 {
            let ci = self.cu(i);
            let idx = self.iadd(base, ci);
            let v = self.shared_load(src, srcp, idx);
            let nib = self.int4_code(v, sc);
            let u = self.uint;
            let (byte, shift) = crate::engine::attn::i8::i4_nibble_slot(i as usize);
            let sh = self.cu(8 * byte as u32 + u32::from(shift));
            let shifted = self.e(OP_SHIFT_LEFT_LOGICAL, u, &[nib, sh]);
            let w0 = self.load_var_u(word);
            let w1 = self.e(OP_BITWISE_OR, u, &[w0, shifted]);
            self.store_var(word, w1);
        }
        self.load_var_u(word)
    }

    /// The per-group scales of the Workgroup-shared row `src[0..groups·32]` into the shared
    /// `skg[0..groups]`, one lane per group (`lane < groups`): the CPU `quantise_row_i4` scale —
    /// `max |x| / 7` by binary32 division, the unit scale where the maximum is not positive or the
    /// quotient is not positive and finite. Publishes nothing itself: the caller's `wg_barrier`
    /// after this stores orders the scales before the pack reads them.
    ///
    /// # Complexity
    ///
    /// 32 shared loads, 32 `fabs` and 31 `fmax` per group: `O(1)` per lane.
    #[allow(
        clippy::too_many_arguments,
        reason = "the three shared arrays and the two lane bounds are the call"
    )]
    pub(crate) fn i4_scales_shared(
        &mut self,
        src: u32,
        srcp: u32,
        skg: u32,
        skgp: u32,
        groups: u32,
        lane: u32,
    ) {
        let cgroups = self.cu(groups);
        let inr = self.ult(lane, cgroups);
        self.iff(inr, |mut k| {
            let c32 = k.cu(I4_GROUP);
            let base = k.imul(lane, c32);
            let mxv = k.fvar_f();
            let z = k.cf(0.0);
            k.store_var(mxv, z);
            let c0 = k.cu(0);
            k.loop_u(c0, c32, |mut k, j| {
                let idx = k.iadd(base, j);
                let v = k.shared_load(src, srcp, idx);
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
            k
        });
    }

    /// The normalised fast Walsh-Hadamard transform in place over the Workgroup-shared f32 row
    /// `src[base..base+n]` (`n` a power of two): `log2 n` butterfly stages, each pair `(i, i+s)` at
    /// stride `s` becoming `((a + b)·0.5, (a − b)·0.5)` in binary32, so the result is `H·x / n`
    /// for the Sylvester Hadamard `H` (`HᵀH = n·I`): an orthogonal transform, which keeps `q·k`
    /// when both vectors take it. The butterfly's two loads precede its two stores, and one
    /// Workgroup barrier closes each stage; the caller places the call where a barrier is
    /// uniform (`n / 2` pairs over `wg` lanes; lanes past the last pair idle).
    ///
    /// # Complexity
    ///
    /// `O(n log n)` shared loads and stores over the Workgroup: `log2 n` stages of `n / 2`
    /// pairs, `ceil(n / (2·wg))` pairs per lane per stage.
    #[allow(
        clippy::too_many_arguments,
        reason = "the row, its base, its length and the two lane bounds are the call"
    )]
    pub(crate) fn fwht_shared(
        &mut self,
        src: u32,
        srcp: u32,
        base: u32,
        n: u32,
        lane: u32,
        wg: u32,
    ) {
        let cwg = self.cu(wg);
        let half = self.cf(0.5);
        let mut s = 1u32;
        while s < n {
            let cpairs = self.cu(n / 2);
            let cs = self.cu(s);
            let c2s = self.cu(2 * s);
            self.loop_step(lane, cpairs, cwg, |k, t| {
                let blk = k.udiv(t, cs);
                let pr = k.umod(t, cs);
                let i0 = k.imul(blk, c2s);
                let i1 = k.iadd(i0, pr);
                let i = k.iadd(base, i1);
                let j = k.iadd(i, cs);
                let a = k.shared_load(src, srcp, i);
                let b = k.shared_load(src, srcp, j);
                let add = k.fadd(a, b);
                let sum = k.fmul(add, half);
                let sub = k.fsub(a, b);
                let dif = k.fmul(sub, half);
                k.shared_store(src, srcp, i, sum);
                k.shared_store(src, srcp, j, dif);
            });
            self.wg_barrier();
            s *= 2;
        }
    }

    /// The CPU `quantise_row_i4` scale rule on a group maximum `mx` (= `max |x|`, `0` for an
    /// all-zero group): `mx / 7` by binary32 division, and the unit scale where `mx` is not
    /// positive or the quotient is not positive and finite.
    ///
    /// # Complexity
    ///
    /// `O(1)`: one division, three ordered compares, two ands, one select.
    pub(crate) fn i4_scale_rule(&mut self, mx: u32) -> u32 {
        let f = self.float;
        let seven = self.cf(7.0);
        let sc = self.fdiv(mx, seven);
        let zero = self.cf(0.0);
        let bt = self.bool_t;
        let mxpos = self.e(OP_FORD_GREATER_THAN, bt, &[mx, zero]);
        let scpos = self.e(OP_FORD_GREATER_THAN, bt, &[sc, zero]);
        let inf = self.cf(f32::INFINITY);
        let scfin = self.e(OP_FORD_LESS_THAN, bt, &[sc, inf]);
        let ok1 = self.e(OP_LOGICAL_AND, bt, &[mxpos, scpos]);
        let ok = self.e(OP_LOGICAL_AND, bt, &[ok1, scfin]);
        let one = self.cf(1.0);
        self.e(OP_SELECT, f, &[ok, sc, one])
    }

    /// The signed integer dot of one 32-code group: words `w0..w0+4`, two `OpSDot` phases each
    /// (`qq[2w]` against the even nibbles moved to the high half, `qq[2w+1]` against the odd
    /// ones already there), summed in `i32` — exact, since `|lane| ≤ 128` and `|q| ≤ 127` bound
    /// the eight dots by `8·4·127·128 = 520 448`. `word_of` is the word source: the cache or the
    /// current position's shared copy. Returns the `i32` sum.
    ///
    /// # Complexity
    ///
    /// 4 words × (1 shift, 2 ands, 2 dots, 2 adds): `O(1)`.
    fn i4_group_dot(
        &mut self,
        qq: u32,
        qqp: u32,
        w0: u32,
        word_of: impl Fn(&mut Kb, u32) -> u32,
    ) -> u32 {
        let sint = self.sint_ty();
        let iacc = self.fvar_s();
        let z = self.sconst0();
        self.store_var(iacc, z);
        let c0 = self.cu(0);
        let four = self.cu(4);
        self.loop_u(c0, four, |mut k, j| {
            let w = k.iadd(w0, j);
            let kw = word_of(&mut k, w);
            let c2 = k.cu(2);
            let w2 = k.imul(w, c2);
            let qw0 = k.shared_load_u(qq, qqp, w2);
            let one = k.cu(1);
            let w2a = k.iadd(w2, one);
            let qw1 = k.shared_load_u(qq, qqp, w2a);
            let u = k.uint;
            let c4 = k.cu(4);
            let hi = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[kw, c4]);
            let mhi = k.cu(0xF0F0_F0F0);
            let p0 = k.e(OP_BITWISE_AND, u, &[hi, mhi]);
            let p1 = k.e(OP_BITWISE_AND, u, &[kw, mhi]);
            let d0 = k.e(OP_SDOT, sint, &[qw0, p0, PACKED_VEC_4X8]);
            let a0 = k.load_var_s(iacc);
            let a1 = k.e(OP_IADD, sint, &[a0, d0]);
            k.store_var(iacc, a1);
            let d1 = k.e(OP_SDOT, sint, &[qw1, p1, PACKED_VEC_4X8]);
            let a2 = k.load_var_s(iacc);
            let a3 = k.e(OP_IADD, sint, &[a2, d1]);
            k.store_var(iacc, a3);
            k
        });
        self.load_var_s(iacc)
    }

    /// The int4 q·k of one key: per 32-code group `g`, [`Self::i4_group_dot`] (exact `i32`),
    /// converted to f32 once and multiplied by the group's scale; the group products are summed
    /// in f32 in ascending group order and the total is scaled by `1/16` once — each lane carries
    /// `16·code`, and the power of two commutes exactly with the additions. `nwords` is the
    /// key's word count (`hd / 8`). `word_of`/`scale_of` are the two sources.
    ///
    /// # Complexity
    ///
    /// `nwords / 4` groups of one [`Self::i4_group_dot`] plus 2 loads and 2 float ops: `O(hd)`
    /// per key, counted in dots and loads.
    fn dp4a_score_i4_with(
        &mut self,
        qq: u32,
        qqp: u32,
        nwords: u32,
        word_of: impl Fn(&mut Kb, u32) -> u32,
        scale_of: impl Fn(&mut Kb, u32) -> u32,
    ) -> u32 {
        self.dp4a = true;
        let fsum = self.fvar_f();
        let zf = self.cf(0.0);
        self.store_var(fsum, zf);
        let c0 = self.cu(0);
        let cng = self.cu(nwords / 4);
        self.loop_u(c0, cng, |mut k, g| {
            let c4 = k.cu(4);
            let gbase = k.imul(g, c4);
            let acc = k.i4_group_dot(qq, qqp, gbase, &word_of);
            let f = k.float;
            let fs = k.e(OP_CONVERT_S_TO_F, f, &[acc]);
            let skg = scale_of(&mut k, g);
            let prod = k.fmul(fs, skg);
            let a0 = k.load_var_f(fsum);
            let a1 = k.fadd(a0, prod);
            k.store_var(fsum, a1);
            k
        });
        let t = self.load_var_f(fsum);
        let inv16 = self.cf(0.0625);
        self.fmul(t, inv16)
    }

    /// [`Self::dp4a_score`] over the int4 K cache: `kcq[(kbase_w + w)·ct + s]` (`kbase_w =
    /// kvh·(hd/8)`), the scales `sk[sbase + g]` (`sbase = (kvh·tmax + s)·(hd/32)`), `nwords =
    /// hd / 8`. The value is `Σ_g sk_g · Σ_{i∈g} q_i·code_i`, the CPU `dot_codes_i4` with the
    /// group's integer sum taken exactly instead of accumulated in f32.
    #[allow(
        clippy::too_many_arguments,
        reason = "the cache, its two strides and the scale plane are the call"
    )]
    pub(crate) fn dp4a_score_i4(
        &mut self,
        kcq: u32,
        qq: u32,
        qqp: u32,
        kbase_w: u32,
        s: u32,
        ct: u32,
        nwords: u32,
        sk: u32,
        sbase: u32,
    ) -> u32 {
        self.dp4a_score_i4_with(
            qq,
            qqp,
            nwords,
            |k, w| {
                let row = k.iadd(kbase_w, w);
                let kw = k.imul(row, ct);
                let idx = k.iadd(kw, s);
                k.load_u(kcq, idx)
            },
            |k, g| {
                let gi = k.iadd(sbase, g);
                k.load_f(sk, gi)
            },
        )
    }

    /// [`Self::dp4a_score_shared`] over the current position's int4 K held in Workgroup memory:
    /// the words `kqs[0..nwords]` and the group scales `skg[0..nwords/4]`, both shared.
    pub(crate) fn dp4a_score_i4_shared(
        &mut self,
        qq: u32,
        qqp: u32,
        kqs: u32,
        kqsp: u32,
        nwords: u32,
        skg: u32,
        skgp: u32,
    ) -> u32 {
        self.dp4a_score_i4_with(
            qq,
            qqp,
            nwords,
            |k, w| k.shared_load_u(kqs, kqsp, w),
            |k, g| k.shared_load(skg, skgp, g),
        )
    }
}
