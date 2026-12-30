//! Offset-capable bindings for the IQ3_XXS / IQ3_S / IQ1_M as-stored kernels (Orca item 724, the
//! item 714 entry; `gpu_iq2_iq1_offset` is the item 719 form for the other four carriers).
//!
//! The chain's chunked prefill binds rows `[r0, r0+n)` of the weight, chart-scale and activation
//! buffers it already holds through Vulkan DYNAMIC storage-buffer descriptors (`Gpu::pipeline_offset`,
//! `Gpu::bind_ranges`, `Gpu::run_offsets`). The IQ kernels bind two more buffers than the affine
//! charts — the lattice and the sign-pattern FORMAT constants (the last two bindings) — which are
//! never offset. This file proves, for each of the three carriers:
//!
//! (i)   at zero offset the dynamic path is bit-identical to the static one, for the row DP4A
//!       decode kernel (`gemv_dp4a_dyn_bytes_sc`, 8 bindings) and the scalar GEMV (`gemv_bytes`,
//!       7 bindings);
//! (ii)  a chunk of rows `[r0, r0+n)` of the k-packed chart bound through offsets (the module
//!       compiled at the FULL `m`, only the chunk's rows dispatched) equals the same chunk
//!       physically copied into compact buffers through a module of width `n`, bit for bit, for
//!       both kernels — and the copied chunk equals the CPU carrier within the epilogue bound.
//!
//! The chart is `pack_iq3_xxs_raw` / `pack_iq3_s_raw` / `pack_iq1_m_raw` over synthetic stored
//! blocks (every lattice index reachable, a finite `d`). The device tests are `#[ignore]`d and run through
//! `tools/gpu-correctness-gate.sh` on a host with a Vulkan device; `APEIRON_EXPECT_DEVICE`
//! asserts which device a run is evidence for.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the SPIR-V buffer layouts are constants the code mirrors, as in the other GPU tests; the lint profile is theirs, not apeiron's"
)]

use nous::gpu::decode::pack::{pack_iq1_m_raw, pack_iq3_s_raw, pack_iq3_xxs_raw, Proj};
use nous::gpu::runtime::{Buffer, Dispatch, DispatchOffset, Gpu};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};

/// The row's terms through the carrier view: `w_j = d_b·(2·sub_b + 1)·2^-slope_shift·lat_j`,
/// folded against `x` (`abs` sums the magnitudes, for the rounding bound), and the epilogue scale
/// `Σ_b |sx_b·d_b·(2·sub_b + 1)·2^-slope_shift·dot_b|·(k/32)·eps32` against the Q8 chart's codes. A row
/// whose exact value is near zero has no relative tolerance to speak of, so every comparison
/// against it is `|Δ| ≤ 1e-4·|want| + scale`.
fn fold(carrier: Carrier, raw: &[u8], k: usize, r: usize, x: &[f32], abs: bool) -> f64 {
    use nous::format::quant::{block_geom, f16_to_f32, iq_d, iq_group};
    let t = carrier.ggml_type();
    let (_, bb) = block_geom(t).unwrap();
    let row = &raw[r * (k / 256) * bb..(r + 1) * (k / 256) * bb];
    let mut acc = 0f64;
    for b in 0..k / 32 {
        let blk = &row[b / 8 * bb..(b / 8 + 1) * bb];
        let g = iq_group(t, blk, b % 8).expect("group");
        let d = f64::from(f16_to_f32(iq_d(t, blk).expect("d")));
        for j in 0..32 {
            let w = d
                * (2.0 * f64::from(g.sub[j / 16]) + 1.0)
                * f64::from(g.slope_factor())
                * f64::from(g.lattice[j]);
            let term = w * f64::from(x[b * 32 + j]);
            acc += if abs { term.abs() } else { term };
        }
    }
    acc
}

fn epilogue_floor(
    carrier: Carrier,
    raw: &[u8],
    k: usize,
    r: usize,
    act: &nous::engine::Q8Activation,
) -> f64 {
    // the chart's face as f32: code·S_b, the quantity the DP4A epilogue folds in f32
    let (codes, scales) = (act.codes(), act.scales());
    let xf: Vec<f32> = (0..k)
        .map(|j| codes[j] as f32 * (scales[j / 32] as f64 / 4294967296.0) as f32)
        .collect();
    fold(carrier, raw, k, r, &xf, true) * (k as f64 / 32.0) * f64::from(f32::EPSILON)
}

// ── the device ───────────────────────────────────────────────────────────────────────────────

/// The device, or a printed SKIP. The device name is asserted against `APEIRON_EXPECT_DEVICE`
/// when the run sets it, so a log says which device its rows are evidence for.
fn device() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => {
            println!("device: {}", g.device_name());
            if let Ok(want) = std::env::var("APEIRON_EXPECT_DEVICE") {
                assert!(
                    g.device_name().contains(&want),
                    "device '{}' does not match APEIRON_EXPECT_DEVICE='{want}'",
                    g.device_name()
                );
            }
            Some(g)
        }
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            None
        }
    }
}

fn align(gpu: &Gpu) -> u32 {
    u32::try_from(gpu.storage_offset_alignment())
        .unwrap_or(u32::MAX)
        .max(1)
}

fn read_u32(ptr: *const u8, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n).to_vec() }
}

fn run_kernel(
    gpu: &Gpu,
    spv: &[u8],
    bindings: u32,
    buffers: &[(&Buffer, u64)],
    groups: (u32, u32),
    offsets: Option<&[u32]>,
) {
    match offsets {
        Some(off) => {
            let pipe = gpu.pipeline_offset(spv, bindings);
            let dset = gpu.bind_ranges(&pipe, buffers);
            gpu.run_offsets(&[DispatchOffset {
                pipe,
                dset,
                groups,
                offsets: off,
            }]);
        }
        None => {
            let pipe = gpu.pipeline(spv, bindings);
            let refs: Vec<&Buffer> = buffers.iter().map(|(b, _)| *b).collect();
            let dset = gpu.bind(&pipe, &refs);
            gpu.run(&[Dispatch { pipe, dset, groups }]);
        }
    }
}

/// Synthetic stored blocks of `carrier`'s type: random bytes, `d` cycling four finite `f16` values.
fn stored_rows(carrier: Carrier, m: usize, k: usize) -> Vec<u8> {
    let (qk, bb) = nous::format::quant::block_geom(carrier.ggml_type()).unwrap();
    let blocks = m * (k / qk);
    let mut s = 0x719u64 ^ u64::from(carrier.ggml_type()) << 8;
    let mut raw: Vec<u8> = (0..blocks * bb)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 33) as u8
        })
        .collect();
    for b in 0..blocks {
        const D: [u16; 4] = [0x3800, 0x3c00, 0x3400, 0x2c00];
        let (o, d) = (b * bb, D[b % D.len()]);
        if carrier == Carrier::IQ1_M {
            // no `d` field: the f16 scale rides the high nibbles of the odd `scales` bytes
            let base = o + 48;
            for (i, nib) in [(1usize, 0u32), (3, 4), (5, 8), (7, 12)] {
                raw[base + i] =
                    (raw[base + i] & 0x0f) | ((((u32::from(d) >> nib) & 0xf) as u8) << 4);
            }
        } else {
            raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    raw
}

fn pack(carrier: Carrier, raw: &[u8], m: usize, k: usize) -> Proj {
    match carrier {
        Carrier::IQ3_XXS => pack_iq3_xxs_raw(raw, m, k),
        Carrier::IQ3_S => pack_iq3_s_raw(raw, m, k),
        _ => pack_iq1_m_raw(raw, m, k),
    }
    .expect("pack")
}

/// The int8 activation chart in the NATURAL word order the IQ arm reads, from the engine's
/// quantizer; plus `SX` and the zero `XS`.
fn activation(k: usize) -> (Vec<i64>, Vec<u32>, Vec<f32>, Vec<f32>) {
    let x: Vec<i64> = (0..k)
        .map(|j| {
            let mut z = (j as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x6764);
            z ^= z >> 31;
            ((z % 65_536) as i64 - 32_768) << 12
        })
        .collect();
    let act = nous::engine::Q8Activation::quantize(&x).expect("the activation quantizes");
    let codes = act.codes();
    let mut xq = vec![0u32; k / 4];
    for (w, chunk) in codes.as_chunks::<4>().0.iter().enumerate() {
        let b = |i: usize| u32::from(chunk[i] as u8);
        xq[w] = b(0) | (b(1) << 8) | (b(2) << 16) | (b(3) << 24);
    }
    let sx = act
        .scales()
        .iter()
        .map(|&s| (s as f64 / 4294967296.0) as f32)
        .collect();
    let xs = vec![0f32; k / 32];
    (x, xq, sx, xs)
}

const CARRIERS: [Carrier; 3] = [Carrier::IQ3_XXS, Carrier::IQ3_S, Carrier::IQ1_M];

// ── (i) zero offset: the dynamic path is the static path ────────────────────────────────────

/// The row DP4A decode kernel and the scalar GEMV at zero dynamic offsets are the static bind,
/// bit for bit, for every IQ3_XXS / IQ3_S / IQ1_M carrier.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn zero_offset_matches_static() {
    let Some(gpu) = device() else { return };
    let (m, k) = (256usize, 512usize);
    let (x, xq, sx, xs) = activation(k);
    let ks = Carrier::ksigns_words();
    let ksb = gpu.upload(&ks);
    for carrier in CARRIERS {
        let raw = stored_rows(carrier, m, k);
        let p = pack(carrier, &raw, m, k);
        let wb = gpu.upload(&p.words);
        let dmb = gpu.upload(&p.dm);
        let xqb = gpu.upload(&xq);
        let xsb = gpu.upload(&xs);
        let sxb = gpu.upload(&sx);
        let lutb = gpu.upload(&carrier.lattice_words());
        let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, 256, 1, carrier, false);
        let (o1, p1) = gpu.host_read_buffer(m * 4);
        let (o2, p2) = gpu.host_read_buffer(m * 4);
        let groups = ((m as u32).div_ceil(256), 1);
        let (nw, ndm, nxq, nxs, nsx, nlut, nks) = (
            p.words.len() as u64 * 4,
            p.dm.len() as u64 * 4,
            xq.len() as u64 * 4,
            xs.len() as u64 * 4,
            sx.len() as u64 * 4,
            carrier.lattice_words().len() as u64 * 4,
            ks.len() as u64 * 4,
        );
        let bufs1 = [
            (&wb, nw),
            (&xqb, nxq),
            (&o1, m as u64 * 4),
            (&dmb, ndm),
            (&xsb, nxs),
            (&sxb, nsx),
            (&lutb, nlut),
            (&ksb, nks),
        ];
        let bufs2 = [
            (&wb, nw),
            (&xqb, nxq),
            (&o2, m as u64 * 4),
            (&dmb, ndm),
            (&xsb, nxs),
            (&sxb, nsx),
            (&lutb, nlut),
            (&ksb, nks),
        ];
        run_kernel(&gpu, &spv, 8, &bufs1, groups, None);
        run_kernel(&gpu, &spv, 8, &bufs2, groups, Some(&[0; 8]));
        let a = read_u32(p1, m);
        let b = read_u32(p2, m);
        assert_eq!(
            a, b,
            "{carrier:?}: the DP4A kernel at zero offsets differs from the static bind"
        );
        // the static bind equals the CPU carrier within the epilogue's rounding (a sanity row)
        let want = nous::engine::lattice_rows(
            carrier.ggml_type(),
            &raw,
            m,
            k,
            &nous::engine::Q8Activation::quantize(&x).unwrap(),
        )
        .unwrap();
        let act = nous::engine::Q8Activation::quantize(&x).unwrap();
        let rel = |dev: &[u32]| -> f64 {
            let mut worst = 0f64;
            for r in 0..m {
                let w = want[r] as f64 / 4294967296.0;
                let floor = epilogue_floor(carrier, &raw, k, r, &act);
                let delta = (f32::from_bits(dev[r]) as f64 - w).abs();
                worst = worst.max(delta / (w.abs() + floor));
            }
            worst
        };
        let worst = rel(&a);
        println!(
            "{carrier:?}: DP4A zero-offset identity bit for bit; vs CPU carrier max rel {worst:e}"
        );
        assert!(
            worst < 1e-4,
            "{carrier:?}: the device row is not the carrier's (max rel {worst:e})"
        );

        // the scalar GEMV: the true f32 activation, 7 bindings
        let xf: Vec<f32> = x
            .iter()
            .map(|&v| (v as f64 / 4294967296.0) as f32)
            .collect();
        let xfb = gpu.upload(&xf);
        let spv2 = gemv_bytes(m as u32, k as u32, 64, 1, carrier);
        let (s1, q1) = gpu.host_read_buffer(m * 4);
        let (s2, q2) = gpu.host_read_buffer(m * 4);
        let groups2 = ((m as u32).div_ceil(64), 1);
        let nxf = xf.len() as u64 * 4;
        let sb1 = [
            (&wb, nw),
            (&xfb, nxf),
            (&s1, m as u64 * 4),
            (&dmb, ndm),
            (&xsb, nxs),
            (&lutb, nlut),
            (&ksb, nks),
        ];
        let sb2 = [
            (&wb, nw),
            (&xfb, nxf),
            (&s2, m as u64 * 4),
            (&dmb, ndm),
            (&xsb, nxs),
            (&lutb, nlut),
            (&ksb, nks),
        ];
        run_kernel(&gpu, &spv2, 7, &sb1, groups2, None);
        run_kernel(&gpu, &spv2, 7, &sb2, groups2, Some(&[0; 7]));
        let a2 = read_u32(q1, m);
        let b2 = read_u32(q2, m);
        assert_eq!(
            a2, b2,
            "{carrier:?}: the scalar GEMV at zero offsets differs from the static bind"
        );
        // The scalar GEMV reads the TRUE f32 activation while the DP4A kernel reads the Q8
        // chart's codes, so the two kernels are not compared with each other (a cancelling row
        // separates them by the quantisation, legitimately): the scalar's row is the exact f64
        // fold of the true activation within `Σ|w·x|·k·eps32`, as in the identity harness.
        let mut worst2 = 0f64;
        let mut worst_scale = 0f64;
        for r in 0..m {
            let w = fold(carrier, &raw, k, r, &xf, false);
            let bound = fold(carrier, &raw, k, r, &xf, true) * k as f64 * f64::from(f32::EPSILON);
            let delta = (f64::from(f32::from_bits(a2[r])) - w).abs();
            worst_scale = worst_scale.max(bound);
            worst2 = worst2.max(delta / (w.abs() + bound));
        }
        println!(
            "{carrier:?}: scalar GEMV zero-offset identity bit for bit; vs the exact f64 fold max rel {worst2:e}, bound {worst_scale:e}"
        );
        assert!(
            worst2 < 1e-4,
            "{carrier:?}: the scalar GEMV diverges from the exact fold (max rel {worst2:e})"
        );
    }
}

// ── (ii) a row chunk through offsets equals the copied chunk ────────────────────────────────

/// For every IQ3_XXS / IQ3_S / IQ1_M carrier, rows `[r0, r0+n)` of the k-packed chart bound through offsets (the
/// module at the FULL `m`, the chunk's rows dispatched) equal the same rows copied into compact
/// buffers through a module of width `n`, bit for bit, for the row DP4A kernel and the scalar
/// GEMV. The two FORMAT-constant buffers are never offset.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn a_row_chunk_through_offsets_equals_the_copied_chunk() {
    let Some(gpu) = device() else { return };
    let a = align(&gpu);
    let (m, k, n) = (256usize, 512usize, 32usize);
    let r0 = ((a / 4).max(2) as usize).next_multiple_of(2); // in words; 4·r0 bytes is aligned
    assert_eq!((r0 * 4) % a as usize, 0);
    assert!(r0 + n <= m);
    let (x, xq, sx, xs) = activation(k);
    let xf: Vec<f32> = x
        .iter()
        .map(|&v| (v as f64 / 4294967296.0) as f32)
        .collect();
    let ks = Carrier::ksigns_words();
    let ksb = gpu.upload(&ks);
    let xqb = gpu.upload(&xq);
    let sxb = gpu.upload(&sx);
    let xsb = gpu.upload(&xs);
    let xfb = gpu.upload(&xf);
    for carrier in CARRIERS {
        let wpb = carrier.words_per_block() as usize;
        let raw = stored_rows(carrier, m, k);
        let p = pack(carrier, &raw, m, k);
        let wb = gpu.upload(&p.words);
        let dmb = gpu.upload(&p.dm);
        let lutb = gpu.upload(&carrier.lattice_words());
        // (a) the chunk through offsets: W and DM based at row r0 (r0 words), the module at m
        let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, 256, 1, carrier, false);
        let (of, opf) = gpu.host_read_buffer(m * 4);
        let bufs = [
            (&wb, p.words.len() as u64 * 4),
            (&xqb, xq.len() as u64 * 4),
            (&of, m as u64 * 4),
            (&dmb, p.dm.len() as u64 * 4),
            (&xsb, xs.len() as u64 * 4),
            (&sxb, sx.len() as u64 * 4),
            (&lutb, carrier.lattice_words().len() as u64 * 4),
            (&ksb, ks.len() as u64 * 4),
        ];
        let r0b = (r0 * 4) as u32;
        run_kernel(
            &gpu,
            &spv,
            8,
            &bufs,
            ((n as u32).div_ceil(256), 1),
            Some(&[r0b, 0, r0b, r0b, 0, 0, 0, 0]),
        );
        let (sf, spf) = gpu.host_read_buffer(m * 4);
        let spv2 = gemv_bytes(m as u32, k as u32, 64, 1, carrier);
        let bufs2 = [
            (&wb, p.words.len() as u64 * 4),
            (&xfb, xf.len() as u64 * 4),
            (&sf, m as u64 * 4),
            (&dmb, p.dm.len() as u64 * 4),
            (&xsb, xs.len() as u64 * 4),
            (&lutb, carrier.lattice_words().len() as u64 * 4),
            (&ksb, ks.len() as u64 * 4),
        ];
        run_kernel(
            &gpu,
            &spv2,
            7,
            &bufs2,
            ((n as u32).div_ceil(64), 1),
            Some(&[r0b, 0, r0b, r0b, 0, 0, 0]),
        );
        // (b) the copy-based reference: rows [r0, r0+n) of W and DM in compact buffers, width n
        let chunks = k / 32 * wpb;
        let mut wc = vec![0u32; chunks * n];
        for c in 0..chunks {
            for r in 0..n {
                wc[c * n + r] = p.words[c * m + r0 + r];
            }
        }
        let mut dmc = vec![0u32; (k / 32) * n];
        for b in 0..k / 32 {
            for r in 0..n {
                dmc[b * n + r] = p.dm[b * m + r0 + r];
            }
        }
        let wcb = gpu.upload(&wc);
        let dmcb = gpu.upload(&dmc);
        let spvc = gemv_dp4a_dyn_bytes_sc(n as u32, k as u32, 256, 1, carrier, false);
        let (oc, opc) = gpu.host_read_buffer(n * 4);
        let bufc = [
            (&wcb, wc.len() as u64 * 4),
            (&xqb, xq.len() as u64 * 4),
            (&oc, n as u64 * 4),
            (&dmcb, dmc.len() as u64 * 4),
            (&xsb, xs.len() as u64 * 4),
            (&sxb, sx.len() as u64 * 4),
            (&lutb, carrier.lattice_words().len() as u64 * 4),
            (&ksb, ks.len() as u64 * 4),
        ];
        run_kernel(&gpu, &spvc, 8, &bufc, ((n as u32).div_ceil(256), 1), None);
        let full: Vec<u32> = read_u32(opf, m);
        assert_eq!(
            full[r0..r0 + n].to_vec(),
            read_u32(opc, n),
            "{carrier:?}: the DP4A offset chunk differs from the copied chunk"
        );
        let spv2c = gemv_bytes(n as u32, k as u32, 64, 1, carrier);
        let (sc, spc) = gpu.host_read_buffer(n * 4);
        let bufc2 = [
            (&wcb, wc.len() as u64 * 4),
            (&xfb, xf.len() as u64 * 4),
            (&sc, n as u64 * 4),
            (&dmcb, dmc.len() as u64 * 4),
            (&xsb, xs.len() as u64 * 4),
            (&lutb, carrier.lattice_words().len() as u64 * 4),
            (&ksb, ks.len() as u64 * 4),
        ];
        run_kernel(&gpu, &spv2c, 7, &bufc2, ((n as u32).div_ceil(64), 1), None);
        let full2: Vec<u32> = read_u32(spf, m);
        assert_eq!(
            full2[r0..r0 + n].to_vec(),
            read_u32(spc, n),
            "{carrier:?}: the scalar GEMV offset chunk differs from the copied chunk"
        );
        // the copied chunk is the CPU carrier's chunk within the epilogue's rounding
        let row_bytes = (k / 256)
            * nous::format::quant::block_geom(carrier.ggml_type())
                .unwrap()
                .1;
        let rawc = raw[r0 * row_bytes..(r0 + n) * row_bytes].to_vec();
        let want = nous::engine::lattice_rows(
            carrier.ggml_type(),
            &rawc,
            n,
            k,
            &nous::engine::Q8Activation::quantize(&x).unwrap(),
        )
        .unwrap();
        let mut worst = 0f64;
        for r in 0..n {
            let w = want[r] as f64 / 4294967296.0;
            worst = worst.max((f32::from_bits(full[r0 + r]) as f64 - w).abs() / w.abs().max(1e-30));
        }
        println!(
            "{carrier:?}: rows [{r0}, {}) through offsets == the copied chunk, bit for bit (DP4A and scalar); vs CPU carrier max rel {worst:e}",
            r0 + n
        );
        assert!(
            worst < 1e-4,
            "{carrier:?}: the chunk is not the carrier's (max rel {worst:e})"
        );
    }
}
