//! Offset-capable bindings for the Q5_K as-stored kernels (Orca item 728, the item 714 entry;
//! `gpu_iq3_iq1m_offset` is the item 724 form for the lattice carriers).
//!
//! The chain's chunked prefill binds rows `[r0, r0+n)` of the weight, chart-scale and activation
//! buffers it already holds through Vulkan DYNAMIC storage-buffer descriptors (`Gpu::pipeline_offset`,
//! `Gpu::bind_ranges`, `Gpu::run_offsets`). The Q5_K chart is six k-packed u32 per (32-block, row)
//! — every index `(chunk·m + r)` — and one `dm` word per (block, row), so a row offset is `r0`
//! words on both. This file proves:
//!
//! (i)   at zero offset the dynamic path is bit-identical to the static one, for the row DP4A
//!       decode kernel (`gemv_dp4a_dyn_bytes_sc`, 6 bindings) and the scalar GEMV (`gemv_bytes`,
//!       5 bindings);
//! (ii)  a chunk of rows `[r0, r0+n)` of the k-packed chart bound through offsets (the module
//!       compiled at the FULL `m`, only the chunk's rows dispatched) equals the same chunk
//!       physically copied into compact buffers through a module of width `n`, bit for bit, for
//!       both kernels — and the copied chunk is within the epilogue bounds of the exact fold.
//!
//! The chart is `pack_q5_k_raw` over synthetic stored blocks (`q5_k_synthetic_stream`: every
//! `(scale, min)` pair, every five-bit code at every lane, nine finite `f16` `d`/`dmin`). The
//! device tests are `#[ignore]`d and run through `tools/gpu-correctness-gate.sh` on a host with a
//! Vulkan device; `APEIRON_EXPECT_DEVICE` asserts which device a run is evidence for.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the SPIR-V buffer layouts are constants the code mirrors, as in the other GPU tests; the lint profile is theirs, not apeiron's"
)]

use nous::engine::Q8Activation;
use nous::format::quant::{dequant_q5_k_block, f16_to_f32, Q5_K_BLOCK_BYTES, QK_K};
use nous::gpu::decode::pack::{pack_q5_k_raw, q5_k_synthetic_stream, Proj};
use nous::gpu::runtime::{Buffer, Dispatch, DispatchOffset, Gpu};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};

const WPB: usize = 6;

/// The exact f64 fold of one stored row against `x` (f32 values) through the oracle's weights
/// (`abs` sums the magnitudes, for the rounding bound).
fn fold(raw: &[u8], k: usize, r: usize, x: &[f32], abs: bool) -> f64 {
    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
    let mut y = [0f32; QK_K];
    let mut acc = 0f64;
    for b in 0..k / QK_K {
        dequant_q5_k_block(
            &row[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES],
            &mut y,
        )
        .expect("the oracle");
        for j in 0..QK_K {
            let term = f64::from(y[j]) * f64::from(x[b * QK_K + j]);
            acc += if abs { term.abs() } else { term };
        }
    }
    acc
}

/// The DP4A epilogue's rounding bound against the Q8 chart's codes and scales (the stored row's
/// weights through the oracle).
fn epilogue_floor(raw: &[u8], k: usize, r: usize, act: &Q8Activation) -> f64 {
    let eps = f64::from(f32::EPSILON);
    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
    let mut y = [0f32; QK_K];
    let mut terms = 0f64;
    for b in 0..k / 32 {
        dequant_q5_k_block(
            &row[b / 8 * Q5_K_BLOCK_BYTES..(b / 8 + 1) * Q5_K_BLOCK_BYTES],
            &mut y,
        )
        .expect("the oracle");
        let sx = act.scales()[b] as f64 / 4294967296.0;
        // the block's term is `sx·Σ_j w_j·xq_j` exactly (`d_b·dot + lo_b·xsum`), so its magnitude
        // is the oracle's weights against the chart's codes
        let mut t = 0f64;
        for j in 0..32 {
            t += (f64::from(y[(b % 8) * 32 + j]) * f64::from(act.codes()[b * 32 + j])).abs();
        }
        terms += t * sx;
    }
    terms * (k as f64 / 32.0 + 2.0) * eps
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

/// Synthetic stored rows: the first `m·(k/256)` blocks of the committed Q5_K synthetic stream
/// (every `(scale, min)` pair, every code at every lane, nine finite `f16` `d`/`dmin`).
fn stored_rows(m: usize, k: usize) -> Vec<u8> {
    let (raw, _) = q5_k_synthetic_stream();
    raw[..m * (k / QK_K) * Q5_K_BLOCK_BYTES].to_vec()
}

/// The int8 activation chart in the DP4A phase loop's DEINTERLEAVED word order (the Q4 family,
/// `dpw = 2`, which `Carrier::Q5K` rides): word `2c + l`, lane `i` holds code `8c + 2i + l`, so
/// phase `l` of weight word `c` dots its four nibbles against the codes the chart packed beside
/// them (`Kb::emit_quantize_from_shared`'s per-`dpw` deinterleave). The natural four-codes-a-word
/// order the Q8 and IQ arms read is NOT this one.
fn xq_deinterleaved(codes: &[i8]) -> Vec<u32> {
    let words = codes.len() / 4;
    (0..words)
        .map(|w| {
            let (c, l) = (w / 2, (w % 2) as usize);
            (0..4usize)
                .map(|i| u32::from(codes[8 * c + 2 * i + l] as u8) << (8 * i as u32))
                .sum()
        })
        .collect()
}

/// The activation faces: `XQ` in the DP4A phase loop's deinterleaved word order (`xq_deinterleaved`);
/// `SX` is `S_b / 2^32`; `XS` is `sx_b·Σxq_b` (the affine intercept's term).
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
    let act = Q8Activation::quantize(&x).expect("the activation quantizes");
    let codes = act.codes();
    let xq = xq_deinterleaved(codes);
    let sx: Vec<f32> = act
        .scales()
        .iter()
        .map(|&s| (s as f64 / 4294967296.0) as f32)
        .collect();
    let xs: Vec<f32> = (0..k / 32)
        .map(|b| {
            let sum: i64 = codes[b * 32..(b + 1) * 32]
                .iter()
                .map(|&c| i64::from(c))
                .sum();
            sx[b] * sum as f32
        })
        .collect();
    (x, xq, sx, xs)
}

/// The exact i128 fold of the chart's row `r` against the Q8 chart (units of 2^-64), rounded once
/// to Q32.32 as the engine does.
fn exact_row(p: &Proj, r: usize, act: &Q8Activation) -> i64 {
    let mut acc = 0i128;
    for b in 0..p.k / 32 {
        let dmw = p.dm[b * p.m + r];
        let d = f16_to_f32(dmw as u16);
        let dmin = f16_to_f32((dmw >> 16) as u16);
        let sw = p.words[(WPB * b + 5) * p.m + r];
        let (sc, m) = (sw & 0x3F, (sw >> 8) & 0x3F);
        let hi = p.words[(WPB * b + 4) * p.m + r];
        let d_b = (f64::from(d) * 4294967296.0) as i128 * i128::from(sc);
        let lo_b = -((f64::from(dmin) * 4294967296.0) as i128 * i128::from(m));
        let (mut dot, mut xsum) = (0i128, 0i128);
        for j in 0..32 {
            let l = j % 32;
            let nib = (p.words[(WPB * b + l / 8) * p.m + r] >> (4 * (l % 8) as u32)) & 0xF;
            let q = nib | (((hi >> l) & 1) << 4);
            dot += i128::from(q) * i128::from(act.codes()[b * 32 + j]);
            xsum += i128::from(act.codes()[b * 32 + j]);
        }
        acc += i128::from(act.scales()[b]) * (d_b * dot + lo_b * xsum);
    }
    ((acc + (1i128 << 31)) >> 32) as i64
}

// ── (i) zero offset: the dynamic path is the static path ────────────────────────────────────

/// The row DP4A decode kernel and the scalar GEMV at zero dynamic offsets are the static bind,
/// bit for bit, for `Carrier::Q5K`.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn zero_offset_matches_static() {
    let Some(gpu) = device() else { return };
    let (m, k) = (256usize, 512usize);
    let (x, xq, sx, xs) = activation(k);
    let raw = stored_rows(m, k);
    let p = pack_q5_k_raw(&raw, m, k).expect("pack");
    let act = Q8Activation::quantize(&x).unwrap();
    let wb = gpu.upload(&p.words);
    let dmb = gpu.upload(&p.dm);
    let xqb = gpu.upload(&xq);
    let xsb = gpu.upload(&xs);
    let sxb = gpu.upload(&sx);
    let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, 256, 1, Carrier::Q5K, false);
    let (o1, p1) = gpu.host_read_buffer(m * 4);
    let (o2, p2) = gpu.host_read_buffer(m * 4);
    let groups = ((m as u32).div_ceil(256), 1);
    let (nw, ndm, nxq, nxs, nsx) = (
        p.words.len() as u64 * 4,
        p.dm.len() as u64 * 4,
        xq.len() as u64 * 4,
        xs.len() as u64 * 4,
        sx.len() as u64 * 4,
    );
    let bufs1 = [
        (&wb, nw),
        (&xqb, nxq),
        (&o1, m as u64 * 4),
        (&dmb, ndm),
        (&xsb, nxs),
        (&sxb, nsx),
    ];
    let bufs2 = [
        (&wb, nw),
        (&xqb, nxq),
        (&o2, m as u64 * 4),
        (&dmb, ndm),
        (&xsb, nxs),
        (&sxb, nsx),
    ];
    run_kernel(&gpu, &spv, 6, &bufs1, groups, None);
    run_kernel(&gpu, &spv, 6, &bufs2, groups, Some(&[0; 6]));
    let a = read_u32(p1, m);
    let b = read_u32(p2, m);
    assert_eq!(
        a, b,
        "Q5K: the DP4A kernel at zero offsets differs from the static bind"
    );
    // the static bind is the exact fold within the epilogue's rounding
    let mut worst = 0f64;
    let mut floor = 0f64;
    for r in 0..m {
        let w = exact_row(&p, r, &act) as f64 / 4294967296.0;
        let fl = epilogue_floor(&raw, k, r, &act);
        let delta = (f32::from_bits(a[r]) as f64 - w).abs();
        floor = floor.max(fl);
        worst = worst.max(delta);
        assert!(
            delta <= fl,
            "{carrier:?} row {r}: {delta:e} > {fl:e}",
            carrier = Carrier::Q5K
        );
    }
    println!(
        "Q5K: DP4A zero-offset identity bit for bit; vs the exact fold max abs {worst:e}, worst floor {floor:e}"
    );

    // the scalar GEMV: the true f32 activation, 5 bindings
    let xf: Vec<f32> = x
        .iter()
        .map(|&v| (v as f64 / 4294967296.0) as f32)
        .collect();
    let xfb = gpu.upload(&xf);
    let spv2 = gemv_bytes(m as u32, k as u32, 64, 1, Carrier::Q5K);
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
    ];
    let sb2 = [
        (&wb, nw),
        (&xfb, nxf),
        (&s2, m as u64 * 4),
        (&dmb, ndm),
        (&xsb, nxs),
    ];
    run_kernel(&gpu, &spv2, 5, &sb1, groups2, None);
    run_kernel(&gpu, &spv2, 5, &sb2, groups2, Some(&[0; 5]));
    let a2 = read_u32(q1, m);
    let b2 = read_u32(q2, m);
    assert_eq!(
        a2, b2,
        "Q5K: the scalar GEMV at zero offsets differs from the static bind"
    );
    let mut worst2 = 0f64;
    let mut bound2 = 0f64;
    for r in 0..m {
        let w = fold(&raw, k, r, &xf, false);
        let bound = fold(&raw, k, r, &xf, true) * k as f64 * f64::from(f32::EPSILON);
        let delta = (f64::from(f32::from_bits(a2[r])) - w).abs();
        worst2 = worst2.max(delta);
        bound2 = bound2.max(bound);
        assert!(delta <= bound, "scalar row {r}: {delta:e} > {bound:e}");
    }
    println!(
        "Q5K: scalar GEMV zero-offset identity bit for bit; vs the exact f64 fold max abs {worst2:e}, bound {bound2:e}"
    );
}

// ── (ii) a row chunk through offsets equals the copied chunk ────────────────────────────────

/// Rows `[r0, r0+n)` of the k-packed chart bound through offsets (the module at the FULL `m`,
/// the chunk's rows dispatched) equal the same rows copied into compact buffers through a module of
/// width `n`, bit for bit, for the row DP4A kernel and the scalar GEMV.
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
    let xqb = gpu.upload(&xq);
    let sxb = gpu.upload(&sx);
    let xsb = gpu.upload(&xs);
    let xfb = gpu.upload(&xf);
    let raw = stored_rows(m, k);
    let p = pack_q5_k_raw(&raw, m, k).expect("pack");
    let wb = gpu.upload(&p.words);
    let dmb = gpu.upload(&p.dm);
    // (a) the chunk through offsets: W and DM based at row r0 (r0 words), the module at m
    let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, 256, 1, Carrier::Q5K, false);
    let (of, opf) = gpu.host_read_buffer(m * 4);
    let bufs = [
        (&wb, p.words.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&of, m as u64 * 4),
        (&dmb, p.dm.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    let r0b = (r0 * 4) as u32;
    run_kernel(
        &gpu,
        &spv,
        6,
        &bufs,
        ((n as u32).div_ceil(256), 1),
        Some(&[r0b, 0, r0b, r0b, 0, 0]),
    );
    let (sf, spf) = gpu.host_read_buffer(m * 4);
    let spv2 = gemv_bytes(m as u32, k as u32, 64, 1, Carrier::Q5K);
    let bufs2 = [
        (&wb, p.words.len() as u64 * 4),
        (&xfb, xf.len() as u64 * 4),
        (&sf, m as u64 * 4),
        (&dmb, p.dm.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
    ];
    run_kernel(
        &gpu,
        &spv2,
        5,
        &bufs2,
        ((n as u32).div_ceil(64), 1),
        Some(&[r0b, 0, r0b, r0b, 0]),
    );
    // (b) the copy-based reference: rows [r0, r0+n) of W and DM in compact buffers, width n
    let chunks = k / 32 * WPB;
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
    let spvc = gemv_dp4a_dyn_bytes_sc(n as u32, k as u32, 256, 1, Carrier::Q5K, false);
    let (oc, opc) = gpu.host_read_buffer(n * 4);
    let bufc = [
        (&wcb, wc.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&oc, n as u64 * 4),
        (&dmcb, dmc.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spvc, 6, &bufc, ((n as u32).div_ceil(256), 1), None);
    let full: Vec<u32> = read_u32(opf, m);
    assert_eq!(
        full[r0..r0 + n].to_vec(),
        read_u32(opc, n),
        "Q5K: the DP4A offset chunk differs from the copied chunk"
    );
    let spv2c = gemv_bytes(n as u32, k as u32, 64, 1, Carrier::Q5K);
    let (sc, spc) = gpu.host_read_buffer(n * 4);
    let bufc2 = [
        (&wcb, wc.len() as u64 * 4),
        (&xfb, xf.len() as u64 * 4),
        (&sc, n as u64 * 4),
        (&dmcb, dmc.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spv2c, 5, &bufc2, ((n as u32).div_ceil(64), 1), None);
    let full2: Vec<u32> = read_u32(spf, m);
    assert_eq!(
        full2[r0..r0 + n].to_vec(),
        read_u32(spc, n),
        "Q5K: the scalar GEMV offset chunk differs from the copied chunk"
    );
    // the chunk is the exact fold's within the epilogue's rounding
    let act = Q8Activation::quantize(&x).unwrap();
    let pc = pack_q5_k_raw(&raw[r0 * (k / QK_K) * Q5_K_BLOCK_BYTES..], n, k).unwrap();
    let mut worst = 0f64;
    for r in 0..n {
        let w = exact_row(&pc, r, &act) as f64 / 4294967296.0;
        let fl = epilogue_floor(&raw[r0 * (k / QK_K) * Q5_K_BLOCK_BYTES..], k, r, &act);
        let delta = (f32::from_bits(full[r0 + r]) as f64 - w).abs();
        assert!(delta <= fl, "chunk row {r}: {delta:e} > {fl:e}");
        worst = worst.max(delta);
    }
    println!(
        "Q5K: rows [{r0}, {}) through offsets == the copied chunk, bit for bit (DP4A and scalar); vs the exact fold max abs {worst:e}",
        r0 + n
    );
}
