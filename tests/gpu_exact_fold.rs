#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_dp4a_sweep test"
)]
//! **The exact fixed-point chart fold, Vulkan against the CPU fastrow.**
//!
//! One Q8 chart of `m` rows and `k` columns is packed with arbitrary finite f16 `(d, lo)`
//! scales, arbitrary f32 activation scales (so the kernel's f32→f16 scale conversion runs on
//! values that are not f16-exact), and random codes. The raw `simt` DP4A gemv runs it at
//! `segments = 1`, and every output is compared BIT FOR BIT against
//! [`apeiron::numeric::exact_fold::fold_row`], the CPU fastrow of the same definition.
//!
//! This is the backend half of the identity claim; `exact_fold`'s unit tests are the
//! segmentation half (the exact integer sum is order-free) and the mutation control is a
//! one-bit change in the definition.

use apeiron::gpu::nn::{gemv_actq_bytes_sc, ActQ as ChainActQ};
use apeiron::gpu::runtime::{Dispatch, Gpu};
use apeiron::gpu::simt::dp4a::{gemv_dp4a_dyn_bytes_sc, gemv_i64_reduce_bytes};
use apeiron::gpu::simt::gemv_dp4a_batch_rt_seg_bytes;
use apeiron::gpu::simt::Carrier;
use apeiron::numeric::exact_fold::{f32_to_f16, fold_row, ChartBlock};

const QK: usize = 32;
const INV127: u32 = 0x3c01_0204;

fn next_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 33) as u32
}

fn finite_f16(state: &mut u64) -> u16 {
    loop {
        let h = (next_u32(state) & 0xffff) as u16;
        if (h & 0x7c00) != 0x7c00 {
            return h;
        }
    }
}

/// The chart in the layout the DP4A gemv reads: k-packed Q8 weight words, f16 `(d, lo)` pairs,
/// the activation words, the block sums and the f32 block scales.
struct Chart {
    m: usize,
    blocks: usize,
    w: Vec<u32>,
    dm: Vec<u32>,
    xq: Vec<u32>,
    xs: Vec<f32>,
    sx: Vec<f32>,
    /// `(d, lo)` f16 per (block, row) as the CPU fastrow reads them.
    d: Vec<u16>,
    lo: Vec<u16>,
    /// the activation code at `k`.
    act: Vec<i8>,
}

fn build(m: usize, k: usize, seed: u64) -> Chart {
    let blocks = k / QK;
    let cpb = 8; // Q8: 32 codes / 4 codes per word
    let mut state = seed;
    let mut ch = Chart {
        m,
        blocks,
        w: vec![0u32; blocks * cpb * m],
        dm: vec![0u32; blocks * m],
        xq: vec![0u32; k / 4],
        xs: vec![0.0; blocks],
        sx: vec![0.0; blocks],
        d: vec![0u16; blocks * m],
        lo: vec![0u16; blocks * m],
        act: vec![0i8; k],
    };
    for a in &mut ch.act {
        *a = ((next_u32(&mut state) % 255) as i32 - 127) as i8;
    }
    for b in 0..blocks {
        ch.xs[b] = ch.act[b * QK..(b + 1) * QK]
            .iter()
            .map(|&c| f32::from(c))
            .sum();
        // arbitrary f32 scale, deliberately NOT f16-exact
        ch.sx[b] = 0.001_234_567_f32 * (b as f32 + 1.0);
        for r in 0..m {
            let dh = finite_f16(&mut state);
            let lh = finite_f16(&mut state);
            ch.dm[b * m + r] = u32::from(dh) | (u32::from(lh) << 16);
            ch.d[b * m + r] = dh;
            ch.lo[b * m + r] = lh;
            for c in 0..cpb {
                let mut word = 0u32;
                for byte in 0..4 {
                    let code = (next_u32(&mut state) & 0xff) as u32;
                    word |= code << (8 * byte);
                }
                ch.w[(b * cpb + c) * m + r] = word;
            }
        }
    }
    for c in 0..k / 4 {
        let mut word = 0u32;
        for byte in 0..4 {
            word |= u32::from(ch.act[4 * c + byte] as u8) << (8 * byte);
        }
        ch.xq[c] = word;
    }
    ch
}

impl Chart {
    /// The CPU fastrow of row `r`, from the same block values the kernel reads.
    fn cpu_row(&self, r: usize) -> f32 {
        fold_row(&self.blocks_of(r))
    }

    /// Row `r` as the block values the kernel reads.
    fn blocks_of(&self, r: usize) -> Vec<ChartBlock> {
        let mut row = Vec::with_capacity(self.blocks);
        for b in 0..self.blocks {
            let mut q = 0i32;
            for j in 0..QK {
                let code = (self.w[(b * 8 + j / 4) * self.m + r] >> (8 * (j % 4)) & 0xff) as i32;
                q += code * i32::from(self.act[b * QK + j]);
            }
            let xs = self.xs[b];
            row.push(ChartBlock {
                d: self.d[b * self.m + r],
                lo: self.lo[b * self.m + r],
                sx: f32_to_f16(self.sx[b]),
                q,
                xs,
            });
        }
        row
    }
}

/// One 32-block with controlled scales: reads the two-word accumulator back through the
/// split-K store, so a wrong significand, exponent or shift is visible as a number.
#[test]
fn exact_one_block_is_the_integer_value() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let (m, k, local) = (1usize, 32usize, 256u32);
    // (d, lo, sx, weight word, activation word, xs) -> expected d*q*sx + lo*xs
    let cases: [(u16, u16, f32, u32, u32, f32, i128); 10] = [
        (0x3c00, 0x0000, 1.0, 1, 1, 0.0, 1 << 48),
        (0x4000, 0x0000, 1.0, 1, 1, 0.0, 2 << 48),
        (0x3800, 0x0000, 1.0, 1, 1, 0.0, 1 << 47),
        (0x3c00, 0x0000, 2.0, 1, 1, 0.0, 2 << 48),
        (0x3c00, 0x0000, 0.5, 1, 1, 0.0, 1 << 47),
        (0x0000, 0x3c00, 1.0, 0, 1, 1.0, 1 << 48),
        (0xbc00, 0x0000, 1.0, 1, 1, 0.0, -(1 << 48)),
        (0x3c00, 0x0000, -1.0, 1, 1, 0.0, -(1 << 48)),
        (0x0001, 0x0000, 1.0, 1, 1, 0.0, 1 << 24),
        (0x3c00, 0xbc00, 1.0, 0, 1, 1.0, -(1 << 48)),
    ];
    let mut bad = 0;
    for (ci, (dh, lh, sxv, ww, xw, xsv, want)) in cases.into_iter().enumerate() {
        let mut w = vec![0u32; 8 * m];
        w[0] = ww;
        let xq = vec![xw];
        let dm = vec![u32::from(dh) | (u32::from(lh) << 16)];
        let xs = vec![xsv];
        let sx = vec![sxv];
        let bw = gpu.upload(&w);
        let bxq = gpu.upload(&xq);
        let bdm = gpu.upload(&dm);
        let bxs = gpu.upload(&xs);
        let bsx = gpu.upload(&sx);
        let (out, op) = gpu.host_read_buffer(m * 2 * 12 * 4);
        let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, local, 2, Carrier::Q8, false);
        let pipe = gpu.pipeline(&spv, 6);
        let dset = gpu.bind(&pipe, &[&bw, &bxq, &out, &bdm, &bxs, &bsx]);
        gpu.run(&[Dispatch {
            pipe,
            dset,
            groups: (1, 2),
        }]);
        let words = unsafe { std::slice::from_raw_parts(op.cast::<u32>(), 24) };
        let got = wide_at(&words, 0);
        // `want` is stated at the old 2^-48 scale in the case table; the value is want·2^-48.
        let expect = (want as f64 / 2f64.powi(48)) as f32;
        let got_f32 = apeiron::numeric::exact_fold::Wide::from_words(got).round_to_f32();
        if got_f32.to_bits() != expect.to_bits() {
            bad += 1;
            println!("case {ci}: got {got:?} -> {got_f32:e} want {expect:e}");
        }
    }
    assert_eq!(bad, 0, "{bad} controlled cases differ");
}

/// A fully-maximal block: the exact integer is past `2^63`, so the high accumulator word
/// carries the value. The CPU `ExactFold` is the oracle for the raw accumulator.
#[test]
fn exact_large_block_uses_the_high_word() {
    use apeiron::numeric::exact_fold::ExactFold;
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let (m, k, local) = (1usize, 32usize, 256u32);
    let w = vec![0xFFFF_FFFFu32; 8 * m];
    let xq = vec![0x7f7f_7f7fu32; 8];
    let dh = 0x7bffu16; // 65504
    let dm = vec![u32::from(dh) | (u32::from(dh) << 16)];
    let xs = vec![4064.0f32]; // 32·127
    let sx = vec![65504.0f32];
    let q = 32 * 255 * 127;
    let mut oracle = ExactFold::new();
    oracle.accumulate_block(dh, dh, dh, q, 4064.0);
    let want = oracle.raw();
    let bw = gpu.upload(&w);
    let bxq = gpu.upload(&xq);
    let bdm = gpu.upload(&dm);
    let bxs = gpu.upload(&xs);
    let bsx = gpu.upload(&sx);
    let (out, op) = gpu.host_read_buffer(m * 2 * 12 * 4);
    let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, local, 2, Carrier::Q8, false);
    let pipe = gpu.pipeline(&spv, 6);
    let dset = gpu.bind(&pipe, &[&bw, &bxq, &out, &bdm, &bxs, &bsx]);
    gpu.run(&[Dispatch {
        pipe,
        dset,
        groups: (1, 2),
    }]);
    let words = unsafe { std::slice::from_raw_parts(op.cast::<u32>(), 24) };
    // segment 0 carries the block; segment 1 is empty
    let acc = low128(&words, 0);
    let want_lo = (i128::from(want[1]) << 64) | i128::from(want[0] as u64);
    println!("large block: acc {acc} want {want_lo}");
    assert_eq!(acc, want_lo);
}

#[test]
fn i64_reduce_runs_on_the_device() {
    use apeiron::numeric::exact_fold::Wide;
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let m = 64usize;
    let (out, op) = gpu.host_read_buffer(m * 4);
    let spv = gemv_i64_reduce_bytes(m as u32, 1, 256);
    let pipe = gpu.pipeline(&spv, 2);
    let cases: [i128; 10] = [
        0,
        1i128 << 23,
        1i128 << 24,
        1i128 << 47,
        1i128 << 48,
        1i128 << 49,
        -(1i128 << 48),
        1i128 << 63,
        1i128 << 64,
        -3_999_558_363_437_768_075_264,
    ];
    let mut bad = 0;
    for v in cases {
        let mut words = vec![0u32; 12 * m];
        let mut wide = [0i64; 6];
        for (j, word) in wide.iter_mut().enumerate() {
            // the i128 sign-extended into the six-word grid
            *word = (v >> (64 * j.min(1))) as i64;
            if j >= 2 {
                *word = if v < 0 { -1 } else { 0 };
            }
        }
        for (j, word) in wide.iter().enumerate() {
            words[2 * j] = *word as u32;
            words[2 * j + 1] = (*word as u64 >> 32) as u32;
        }
        let part = gpu.upload(&words);
        let dset = gpu.bind(&pipe, &[&part, &out]);
        gpu.run(&[Dispatch {
            pipe: pipe.clone(),
            dset,
            groups: (1, 1),
        }]);
        let y = unsafe { std::slice::from_raw_parts(op.cast::<f32>(), m) };
        let cpu = Wide::from_words(wide).round_to_f32();
        println!(
            "v 2^{}: gpu {:#010x} ({:e}) cpu {:#010x} ({:e})",
            v.trailing_zeros(),
            y[0].to_bits(),
            y[0],
            cpu.to_bits(),
            cpu
        );
        if y[0].to_bits() != cpu.to_bits() {
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{bad} values round differently");
}

/// The same chart at segmentations 1, 2, 4 and 8: exact partials plus the exact i64 reduce
/// give every output the same bits, which no f32-per-segment chain can do.
#[test]
fn exact_is_segmentation_invariant_on_the_device() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let (m, k, local) = (64usize, 256usize, 256u32);
    let ch = build(m, k, 0x6190_0003);
    let cpu: Vec<u32> = (0..m).map(|r| ch.cpu_row(r).to_bits()).collect();
    let w = gpu.upload(&ch.w);
    let xq = gpu.upload(&ch.xq);
    let dm = gpu.upload(&ch.dm);
    let xs = gpu.upload(&ch.xs);
    let sx = gpu.upload(&ch.sx);
    let groups = (m as u32).div_ceil(local);
    for segs in [1u32, 2, 4, 8] {
        let (out, op) = gpu.host_read_buffer(m * 4);
        let (part, _) = gpu.host_read_buffer(if segs > 1 { m * segs as usize * 48 } else { 4 });
        let target = if segs > 1 { &part } else { &out };
        let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, local, segs, Carrier::Q8, false);
        let pipe = gpu.pipeline(&spv, 6);
        let dset = gpu.bind(&pipe, &[&w, &xq, target, &dm, &xs, &sx]);
        gpu.run(&[Dispatch {
            pipe,
            dset,
            groups: (groups, segs),
        }]);
        if segs > 1 {
            let rspv = gemv_i64_reduce_bytes(m as u32, segs, local);
            let rpipe = gpu.pipeline(&rspv, 2);
            let rdset = gpu.bind(&rpipe, &[&part, &out]);
            gpu.run(&[Dispatch {
                pipe: rpipe,
                dset: rdset,
                groups: (groups, 1),
            }]);
        }
        let y = unsafe { std::slice::from_raw_parts(op.cast::<f32>(), m) };
        let mut bad = 0usize;
        for r in 0..m {
            if y[r].to_bits() != cpu[r] {
                bad += 1;
            }
        }
        println!("segs {segs}: {} of {m} differ", bad);
        assert_eq!(bad, 0, "segs {segs}");
    }
}

#[test]
fn exact_fold_gpu_equals_cpu_fastrow() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let (m, k, local) = (64usize, 256usize, 256u32);
    let ch = build(m, k, 0x6190_0001);
    let w = gpu.upload(&ch.w);
    let xq = gpu.upload(&ch.xq);
    let dm = gpu.upload(&ch.dm);
    let xs = gpu.upload(&ch.xs);
    let sx = gpu.upload(&ch.sx);
    let (out, op) = gpu.host_read_buffer(m * 4);
    let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, local, 1, Carrier::Q8, false);
    let pipe = gpu.pipeline(&spv, 6);
    let dset = gpu.bind(&pipe, &[&w, &xq, &out, &dm, &xs, &sx]);
    gpu.run(&[Dispatch {
        pipe,
        dset,
        groups: ((m as u32).div_ceil(local), 1),
    }]);
    let gpu_out = unsafe { std::slice::from_raw_parts(op.cast::<f32>(), m) };

    // The batch GEMM is the same definition: bt = rt = 1, one token, one segment.
    let bspv = gemv_dp4a_batch_rt_seg_bytes(m as u32, k as u32, local, Carrier::Q8, 1, 1, 1, 1);
    let bpipe = gpu.pipeline(&bspv, 6);
    let (bout, bop) = gpu.host_read_buffer(m * 4);
    let bdset = gpu.bind(&bpipe, &[&w, &xq, &bout, &dm, &xs, &sx]);
    gpu.run(&[Dispatch {
        pipe: bpipe,
        dset: bdset,
        groups: ((m as u32).div_ceil(local), 1),
    }]);
    let batch_out = unsafe { std::slice::from_raw_parts(bop.cast::<f32>(), m) };

    let mut differing = 0usize;
    let mut batch_differing = 0usize;
    for r in 0..m {
        if batch_out[r].to_bits() != ch.cpu_row(r).to_bits() {
            batch_differing += 1;
        }
        let cpu = ch.cpu_row(r);
        // Independent f64 oracle of the same block terms.
        let mut f64acc = 0.0f64;
        for b in 0..ch.blocks {
            let mut q = 0i32;
            for j in 0..QK {
                let code = (ch.w[(b * 8 + j / 4) * ch.m + r] >> (8 * (j % 4)) & 0xff) as i32;
                q += code * i32::from(ch.act[b * QK + j]);
            }
            let xsum: i32 = ch.act[b * QK..(b + 1) * QK]
                .iter()
                .map(|&c| i32::from(c))
                .sum();
            f64acc += f64::from(apeiron::format::quant::f16_to_f32(ch.d[b * ch.m + r]))
                * f64::from(q)
                * f64::from(apeiron::format::quant::f16_to_f32(f32_to_f16(ch.sx[b])))
                + f64::from(apeiron::format::quant::f16_to_f32(ch.lo[b * ch.m + r]))
                    * f64::from(xsum);
        }
        let f64r = f64acc as f32;
        if gpu_out[r].to_bits() != cpu.to_bits() {
            println!(
                "row {r} oracle f64 {f64acc:e} -> {f64r:e} (gpu {:e} cpu {:e})",
                gpu_out[r], cpu
            );
            differing += 1;
            if differing <= 8 {
                println!(
                    "row {r}: gpu {:#010x} ({:e}) cpu {:#010x} ({:e})",
                    gpu_out[r].to_bits(),
                    gpu_out[r],
                    cpu.to_bits(),
                    cpu
                );
            }
        }
    }
    assert_eq!(
        differing, 0,
        "{differing} of {m} rows differ between the gemv and the CPU fastrow"
    );
    assert_eq!(
        batch_differing, 0,
        "{batch_differing} of {m} rows differ between the batch GEMM and the CPU fastrow"
    );
    println!(
        "exact fold: {m}/{m} rows bit-identical, gemv and batch GEMM, across Vulkan and the CPU fastrow"
    );
}

/// Dispatch the exact gemv and read back the raw 128-bit partial words (segments = 2 so the
/// kernel stores them instead of rounding).
#[allow(clippy::too_many_arguments)]
fn run_raw(
    gpu: &Gpu,
    m: usize,
    k: usize,
    w: &[u32],
    xq: &[u32],
    dm: &[u32],
    xs: &[f32],
    sx: &[f32],
) -> Vec<u32> {
    let bw = gpu.upload(w);
    let bxq = gpu.upload(xq);
    let bdm = gpu.upload(dm);
    let bxs = gpu.upload(xs);
    let bsx = gpu.upload(sx);
    let (out, op) = gpu.host_read_buffer(m * 2 * 12 * 4);
    let spv = gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, 256, 2, Carrier::Q8, false);
    let pipe = gpu.pipeline(&spv, 6);
    let dset = gpu.bind(&pipe, &[&bw, &bxq, &out, &bdm, &bxs, &bsx]);
    gpu.run(&[Dispatch {
        pipe,
        dset,
        groups: (m as u32, 2),
    }]);
    let n = m * 24;
    unsafe { std::slice::from_raw_parts(op.cast::<u32>(), n).to_vec() }
}

/// The six i64 words of the partial at `at` (12 u32 words per partial).
fn wide_at(words: &[u32], at: usize) -> [i64; 6] {
    let mut out = [0i64; 6];
    for j in 0..6 {
        out[j] = ((u64::from(words[at + 2 * j + 1]) << 32) | u64::from(words[at + 2 * j])) as i64;
    }
    out
}

/// The low 128 bits of the 6-word partial at `at` (12 u32 words per partial).
fn low128(words: &[u32], at: usize) -> i128 {
    let lo = (u64::from(words[at + 1]) << 32) | u64::from(words[at]);
    let hi = (u64::from(words[at + 3]) << 32) | u64::from(words[at + 2]);
    (i128::from(hi as i64) << 64) | i128::from(lo)
}

/// Two blocks of the same simple shape: the block loop must add both, not just one.
#[test]
fn exact_two_blocks_add() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let (m, k) = (1usize, 64usize);
    let mut w = vec![0u32; (k / 4) * m];
    w[0] = 1;
    w[8] = 1; // block 1's first chunk
    let mut xq = vec![0u32; k / 4];
    xq[0] = 1;
    xq[8] = 1;
    let dm = vec![0x3c00u32 | (0x3c00 << 16); 2];
    let xs = vec![0.0f32; 2];
    let sx = vec![1.0f32; 2];
    let words = run_raw(&gpu, m, k, &w, &xq, &dm, &xs, &sx);
    // Each segment owns one block: d·q·sx = 1, i.e. 2^173 on the grid.
    let mut want = [0i64; 6];
    want[2] = 1 << (173 - 128);
    for seg in 0..2 {
        let mut got = [0i64; 6];
        for j in 0..6 {
            got[j] = ((u64::from(words[seg * 12 + 2 * j + 1]) << 32)
                | u64::from(words[seg * 12 + 2 * j])) as i64;
        }
        assert_eq!(got, want, "segment {seg}: {got:?}");
    }
}

/// The served fused-actq gemv (the `Kb` builder) against the CPU fastrow: the chain's own
/// quantizer produces the block scales, the kernel's exact fold must reproduce them.
#[test]
fn actq_exact_fold_gpu_equals_cpu_fastrow() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    let local = 256u32;
    for (m, k) in [(64usize, 32usize), (64, 64), (64, 96), (64, 256)] {
        let ch = build(m, k, 0x6190_0004);
        let mut st = 0x6190_0005u64;
        let x: Vec<f32> = (0..k)
            .map(|_| f32::from(((next_u32(&mut st) % 255) as i32 - 127) as i8) * (1.0 / 128.0))
            .collect();
        let (act_codes, sx, xs_f32) = host_quantize(&x);
        let bw = gpu.upload(&ch.w);
        let bsrc = gpu.upload(&x);
        let bdm = gpu.upload(&ch.dm);
        let (out, op) = gpu.host_read_buffer(m * 4);
        let spv = gemv_actq_bytes_sc(m as u32, k as u32, 1, Carrier::Q8, ChainActQ::Copy, false);
        let pipe = gpu.pipeline(&spv, 4);
        let dset = gpu.bind(&pipe, &[&bw, &bsrc, &out, &bdm]);
        gpu.run(&[Dispatch {
            pipe,
            dset,
            groups: ((m as u32).div_ceil(local), 1),
        }]);
        let y = unsafe { std::slice::from_raw_parts(op.cast::<f32>(), m) };
        let blocks = k / QK;
        let mut bad = 0usize;
        for r in 0..m {
            let mut row = Vec::with_capacity(blocks);
            for b in 0..blocks {
                let mut q = 0i32;
                for j in 0..QK {
                    q += i32::from(chart_code(&ch, r, b * QK + j))
                        * i32::from(act_codes[b * QK + j]);
                }
                row.push(ChartBlock {
                    d: ch.d[b * m + r],
                    lo: ch.lo[b * m + r],
                    sx: f32_to_f16(sx[b]),
                    q,
                    xs: xs_f32[b],
                });
            }
            let cpu = fold_row(&row);
            if y[r].to_bits() != cpu.to_bits() {
                bad += 1;
                if bad <= 5 {
                    println!("actq row {r}: gpu {:e} cpu {:e}", y[r], cpu);
                }
            }
        }
        assert_eq!(bad, 0, "{bad} of {m} actq rows differ at k={k}");
        println!("actq exact fold: {m}/{m} rows bit-identical at k={k}");
    }
}

fn chart_code(ch: &Chart, r: usize, kk: usize) -> u8 {
    (ch.w[(kk / 4) * ch.m + r] >> ((kk % 4) as u32 * 8) & 0xff) as u8
}

/// Host restatement of the served quantizer (`Kb::emit_quantize_from_shared`).
fn host_quantize(x: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let blocks = x.len() / QK;
    let mut codes = vec![0i8; x.len()];
    let mut sx = vec![0.0f32; blocks];
    let mut xs = vec![0.0f32; blocks];
    for b in 0..blocks {
        let mut mx = f32::from_bits(0x2b8c_bccc);
        let mut sum = 0.0f32;
        for &v in &x[b * QK..(b + 1) * QK] {
            mx = mx.max(v.abs());
            sum += v;
        }
        let sc = mx * f32::from_bits(INV127);
        sx[b] = sc;
        xs[b] = sum;
        for (j, &v) in x[b * QK..(b + 1) * QK].iter().enumerate() {
            let q = v / sc;
            let adj = if q > 0.0 { 0.5 } else { -0.5 };
            let qa = (q + adj).min(127.0).max(-127.0);
            codes[b * QK + j] = ((qa as i32) as u32 & 0xff) as u8 as i8;
        }
    }
    (codes, sx, xs)
}
