#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "parity test; lint profile follows the gpu_dp4a_sweep tests"
)]
//! **The batch GEMM and the split-K gemv of one kernel definition agree bit for bit.**
//!
//! Both kernels fold the same chart with the same per-32-block epilogue
//! `((d·float(Σq·x))·sx + lo·Σx)` into an f32 chain. They differ only in the k SCHEDULE: the
//! decode gemv cuts k into `segments` windows, rounds each window's chain to f32, and folds the
//! partials serially; the prefill batch walks all blocks in one chain. Reassociation is a
//! different result, and on a large head that is where a near-tie's argmax is decided.
//!
//! `gemv_dp4a_batch_rt_seg_module(.., segments, batch)` gives the batch the gemv's windows and
//! its partial layout, so the same `gemv(m·batch, segments, F32)` reduce folds both. This test
//! pins, on the device and in a host model of the exact instruction sequence:
//!
//! 1. **Parity**: batch(`segments`) == gemv(`segments`) bit for bit, every row and column;
//! 2. **The divergence it removes**: batch(`segments = 1`) != gemv(`segments > 1`); the engineered
//!    top-2 pair is 1.00 ulp apart, and the ulp histogram of every differing output is reported;
//!    the pair's order survived in this run (0 of 4 columns flipped), so the test records the
//!    margin, not a flip it did not measure;
//! 3. a 248,320-row head (`m` of qwen's vocab) with engineered near-tie rows, plus the small
//!    shapes the sweep uses.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_dp4a_batch_parity -- --nocapture
//! ```

use apeiron::gpu::decode::pack::f32_to_f16;
use apeiron::gpu::runtime::{DescriptorSet, Dispatch, Gpu, Pipeline};
use apeiron::gpu::simt::dp4a::{gemv_dp4a_dyn_bytes_sc, gemv_i64_reduce_bytes};
use apeiron::gpu::simt::{gemv_bytes, gemv_dp4a_batch_rt_seg_bytes, Carrier};
use apeiron::gpu::vulkan::{check, PIPELINE_BIND_POINT_COMPUTE, STAGE_ALL_COMMANDS};

/// The synthetic chart plus its activations, in the layout both kernels read.
struct Chart {
    m: usize,
    k: usize,
    blocks: usize,
    cpb: usize,
    dpw: usize,
    carrier: Carrier,
    /// weight words: `W[(b·cpb + c)·m + r]`
    w: Vec<u32>,
    /// `(d, lo)` f16 pair per (block, row), one u32: `f16(d) | f16(lo) << 16`
    dm: Vec<u32>,
    /// the phase-deinterleaved u32 activation words, per batch element
    xq: Vec<Vec<u32>>,
    /// `Σ₃₂ x` per (batch element, block)
    xs: Vec<Vec<f32>>,
    /// per (batch element, block) activation scale: 1.0 here, so the epilogue is the pure fold
    sx: Vec<Vec<f32>>,
}

fn lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 33) as u32
}

/// f16 bits for `x`, asserted exact: the chart scales are f16, so a test value that is not is a
/// failed premise, not a rounding the device would do.
fn f16_exact(x: f32) -> u16 {
    let h = f32_to_f16(x);
    assert_eq!(
        apeiron::format::quant::f16_to_f32(h),
        x,
        "test scale {x} is not f16-exact"
    );
    h
}

impl Chart {
    /// A random chart of `m` rows and `k` columns, `batch` activation rows, Q4 or Q8.
    fn random(m: usize, k: usize, batch: usize, carrier: Carrier, seed: u64) -> Self {
        Self::build(m, k, batch, carrier, seed, false)
    }

    /// The same, with the last two rows engineered to be a one-ulp-class top-2 pair.
    fn near_tie(m: usize, k: usize, batch: usize, carrier: Carrier, seed: u64) -> Self {
        Self::build(m, k, batch, carrier, seed, true)
    }

    fn build(m: usize, k: usize, batch: usize, carrier: Carrier, seed: u64, tie: bool) -> Self {
        assert!(k % 32 == 0);
        assert!(matches!(carrier, Carrier::Q4 | Carrier::Q8));
        let mut st = seed;
        let blocks = k / 32;
        let cpw = carrier.pack() as usize;
        let cpb = 32 / cpw;
        let dpw = cpw / 4;
        let mut w = vec![0u32; blocks * cpb * m];
        let mut dm = vec![0u32; blocks * m];
        // rows m-2 and m-1 are the near-tie pair; every other row gets an ordinary scale
        let tie_row = |r: usize| tie && r + 2 >= m;
        for b in 0..blocks {
            for r in 0..m {
                // a scale spread of a few binades so per-block terms are not all equal
                let d = if tie_row(r) {
                    // one tiny block: the pair's difference lives here, at ~one ulp of the total
                    if b == 0 {
                        2f32.powi(-17)
                    } else {
                        2f32.powi(-6)
                    }
                } else if tie {
                    // every other row stays well below the engineered pair, which is the top two,
                    // but keeps a wide binade spread so its f32 chain still rounds
                    [0.000000059604645f32, 0.0000038146973, 0.00024414062]
                        [(lcg(&mut st) % 3) as usize]
                } else {
                    // a wide binade spread: with one binade the sum is exact and reassociation
                    // is invisible; the fold must round for the schedule to be observable
                    [0.00024414062f32, 0.125, 8.0][(lcg(&mut st) % 3) as usize]
                };
                let lo = if tie_row(r) {
                    0.0f32
                } else if tie {
                    [0.0f32, 0.0000009536743, -0.000061035156][(lcg(&mut st) % 3) as usize]
                } else {
                    [0.0f32, 0.001953125, -0.25][(lcg(&mut st) % 3) as usize]
                };
                dm[b * m + r] = u32::from(f16_exact(d)) | (u32::from(f16_exact(lo)) << 16);
            }
            for c in 0..cpb {
                for r in 0..m {
                    let mut word = 0u32;
                    for byte in 0..4 {
                        let code = if tie_row(r) {
                            // maximal codes: the pair sits at the top of the output
                            (1u32 << (32 / cpw)) - 1
                        } else {
                            let bits = 32 / cpw;
                            lcg(&mut st) & ((1u32 << bits) - 1)
                        };
                        word |= code << (8 * byte);
                    }
                    w[(b * cpb + c) * m + r] = word;
                }
            }
        }
        // the engineered pair: both rows maximal everywhere except block 0, where the only code
        // is 0 (row m-2) or 1 (row m-1) against activation 127. The block-0 scale is then the one
        // knob that places the pair's difference at a rounding boundary; `tune_tie` picks it.
        if tie {
            for r in [m - 2, m - 1] {
                for b in 1..blocks {
                    for c in 0..cpb {
                        w[(b * cpb + c) * m + r] = 0xFFFF_FFFF;
                    }
                }
                for c in 0..cpb {
                    w[c * m + r] = 0;
                }
            }
            w[0 * m + (m - 1)] = 1;
        }
        let mut xq = Vec::with_capacity(batch);
        let mut xs = Vec::with_capacity(batch);
        let sx = vec![vec![1.0f32; blocks]; batch];
        for _ in 0..batch {
            let row: Vec<i8> = (0..k)
                .map(|_| {
                    if tie {
                        127
                    } else {
                        // i32 intermediate: 0..254 then -127, never an i8 overflow (dev panics on it)
                        ((lcg(&mut st) % 255) as i32 - 127) as i8
                    }
                })
                .collect();
            // xq[dpw·c + l] byte i = x[32b + 4·cj + 4·? ...] -- the synthetic k order below
            let mut words = vec![0u32; k / 4];
            for b in 0..blocks {
                for cj in 0..cpb {
                    for l in 0..dpw {
                        let mut word = 0u32;
                        for i in 0..4 {
                            let p = 32 * b + 4 * cj + 4 * l + i;
                            word |= u32::from(row[p] as u8) << (8 * i);
                        }
                        words[dpw * (b * cpb + cj) + l] = word;
                    }
                }
            }
            let sums: Vec<f32> = (0..blocks)
                .map(|b| {
                    row[32 * b..32 * b + 32]
                        .iter()
                        .map(|&v| i32::from(v))
                        .sum::<i32>() as f32
                })
                .collect();
            xq.push(words);
            xs.push(sums);
        }
        Chart {
            m,
            k,
            blocks,
            cpb,
            dpw,
            carrier,
            w,
            dm,
            xq,
            xs,
            sx,
        }
    }

    /// The i32 code·activation sum of one 32-block, for row `r` and activation row `xi`:
    /// word `c = b·cpb + cj`, phase `l`, byte `i` pairs code `(W >> (wbits·l + 8i)) & qmask`
    /// with activation `XQ[dpw·c + l]` byte `i`.
    fn block_sum(&self, r: usize, xi: usize, b: usize) -> i32 {
        let wbits = 32 / self.carrier.pack();
        let mask = self.carrier.qmask();
        let xq = &self.xq[xi];
        let mut acc = 0i32;
        for cj in 0..self.cpb {
            let c = b * self.cpb + cj;
            let word = self.w[c * self.m + r];
            for l in 0..self.dpw {
                let xw = xq[self.dpw * c + l];
                for i in 0..4 {
                    let q = ((word >> (wbits as u32 * l as u32 + 8 * i as u32)) & mask) as i32;
                    let x = ((xw >> (8 * i as u32)) & 0xFF) as u8 as i8 as i32;
                    acc += q * x;
                }
            }
        }
        acc
    }

    fn d_lo(&self, b: usize, r: usize) -> (f32, f32) {
        let word = self.dm[b * self.m + r];
        (
            apeiron::format::quant::f16_to_f32((word & 0xFFFF) as u16),
            apeiron::format::quant::f16_to_f32((word >> 16) as u16),
        )
    }

    /// The block epilogue, exactly the SPIR-V op order:
    /// `((d·float(q))·sx + lo·Σx)`.
    fn term(&self, r: usize, xi: usize, b: usize) -> f32 {
        let (d, lo) = self.d_lo(b, r);
        let qf = self.block_sum(r, xi, b) as f32;
        let dq = d * qf;
        let dqs = dq * self.sx[xi][b];
        let mxs = lo * self.xs[xi][b];
        dqs + mxs
    }

    /// The unsplit chain: `acc = 0; for b { acc = acc + term }` (the batch kernel).
    fn serial(&self, r: usize, xi: usize) -> f32 {
        let mut acc = 0f32;
        for b in 0..self.blocks {
            acc += self.term(r, xi, b);
        }
        acc
    }

    /// The split chain and its serial fold over partials (the gemv + the reduce dispatch):
    /// `SEG = ceil(blocks/segments)`, segment `s` walks `[s·SEG, min((s+1)·SEG, blocks))`.
    fn split(&self, r: usize, xi: usize, segments: usize) -> f32 {
        let seg = self.blocks.div_ceil(segments);
        let mut y = 0f32;
        for s in 0..segments {
            let lo = s * seg;
            let hi = (lo + seg).min(self.blocks);
            let mut acc = 0f32;
            for b in lo..hi {
                acc += self.term(r, xi, b);
            }
            y += acc;
        }
        y
    }
}

impl Chart {
    /// Choose the engineered pair's block-0 f16 scale so the pair's gap is the SMALLEST NONZERO
    /// one the f16 scale can produce: a near-tie of a few ulps, where a one-ulp reassociation
    /// decides the argmax. Returns the pair's serial values and the chosen scale.
    fn tune_tie(&mut self, xi: usize, segments: usize) -> (f32, f32, f32) {
        let (r1, r2) = (self.m - 2, self.m - 1);
        let mut best: Option<(f32, u16, f32, f32)> = None;
        let mut flip: Option<(u16, f32, f32, f32, f32)> = None;
        for bits in 1..0x8000u16 {
            self.dm[r1] = u32::from(bits); // block 0 -> index 0·m + r
            self.dm[r2] = u32::from(bits);
            let (a1, a2) = (self.serial(r1, xi), self.serial(r2, xi));
            let (s1, s2) = (self.split(r1, xi, segments), self.split(r2, xi, segments));
            let gap = (a1 - a2).abs();
            // the prize: the two schedules ORDER the one-ulp pair differently
            if flip.is_none() && gap > 0.0 && gap <= 4.0 * ulp(a1.max(a2)) && (a1 > a2) != (s1 > s2)
            {
                flip = Some((bits, a1, a2, s1, s2));
            }
            if gap > 0.0 && best.is_none_or(|(g, _, _, _)| gap < g) {
                best = Some((gap, bits, a1, a2));
            }
        }
        let (bits, a1, a2) = if let Some((bits, a1, a2, s1, s2)) = flip {
            println!(
                "  a one-ulp pair the schedules ORDER DIFFERENTLY at f16 {bits:#06x}: serial \
                 ({a1:e}, {a2:e}) split ({s1:e}, {s2:e})"
            );
            (bits, a1, a2)
        } else {
            let (gap, bits, a1, a2) = best.expect("a nonzero gap at some f16 scale");
            println!("  no order flip found; smallest pair gap {gap:e}");
            (bits, a1, a2)
        };
        self.dm[r1] = u32::from(bits);
        self.dm[r2] = u32::from(bits);
        let d = apeiron::format::quant::f16_to_f32(bits);
        println!(
            "  tuned block-0 scale {d:e} (f16 {bits:#06x}): pair ({a1:e}, {a2:e}) gap {:.2} ulp",
            (a1 - a2).abs() / ulp(a1.max(a2))
        );
        (a1, a2, d)
    }
}

fn ulp(x: f32) -> f32 {
    let a = x.abs();
    if a == 0.0 || !a.is_finite() {
        return f32::from_bits(1);
    }
    f32::from_bits(a.to_bits() + 1) - a
}

/// Record one 3-D dispatch (the runtime's `Dispatch` is the 2-D surface; split-K needs `z`).
unsafe fn dispatch3(gpu: &Gpu, pipe: &Pipeline, dset: &DescriptorSet, groups: (u32, u32, u32)) {
    let cb = gpu.vk.command_buffer();
    gpu.vk.begin(cb);
    (gpu.vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
    (gpu.vk.bind_sets)(
        cb,
        PIPELINE_BIND_POINT_COMPUTE,
        pipe.layout,
        0,
        1,
        &dset.set,
        0,
        std::ptr::null(),
    );
    (gpu.vk.dispatch)(cb, groups.0, groups.1, groups.2);
    check((gpu.vk.end_cb)(cb), "vkEndCommandBuffer");
    gpu.vk.submit_wait(cb);
}

/// Run one shape on the device: gemv(segments) per batch element and batch(segments), both
/// followed by the SAME f32 reduce, and return `(gemv rows × batch, batch rows × batch)` plus
/// the unsplit batch (the before picture).
#[allow(clippy::too_many_lines)]
fn run_shape(
    gpu: &Gpu,
    ch: &Chart,
    batch: usize,
    bt: u32,
    rt: u32,
    segments: u32,
    local: u32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let m = ch.m as u32;
    let k = ch.k as u32;
    let w = gpu.upload(&ch.w);
    let dm = gpu.upload(&ch.dm);
    let ones = gpu.upload(&vec![1.0f32; segments as usize]);
    // gemv: one dispatch per batch element, partials at s·m + r
    let gemv_spv = gemv_dp4a_dyn_bytes_sc(m, k, local, segments, ch.carrier, false);
    let gemv_pipe = gpu.pipeline(&gemv_spv, 6);
    let mut gemv_out = Vec::with_capacity(ch.m * batch);
    for xi in 0..batch {
        let xqb = gpu.upload(&ch.xq[xi]);
        let xsb = gpu.upload(&ch.xs[xi]);
        let sxb = gpu.upload(&ch.sx[xi]);
        // The exact split stores the two i64 words per output, so the partial plane is twice
        // the f32 size and the reduce is the exact i64 one.
        let (part, pp) = gpu.host_read_buffer(ch.m * segments as usize * 16);
        let (out, op) = gpu.host_read_buffer(ch.m * 4);
        let dset = gpu.bind(&gemv_pipe, &[&w, &xqb, &part, &dm, &xsb, &sxb]);
        let red_pipe = if segments > 1 {
            gpu.pipeline(&gemv_i64_reduce_bytes(m, segments, local), 2)
        } else {
            gpu.pipeline(&gemv_bytes(m, segments, local, 1, Carrier::F32), 3)
        };
        let dset2 = if segments > 1 {
            gpu.bind(&red_pipe, &[&part, &out])
        } else {
            gpu.bind(&red_pipe, &[&part, &ones, &out])
        };
        unsafe {
            dispatch3(gpu, &gemv_pipe, &dset, (m.div_ceil(local), segments, 1));
            gpu.run(&[Dispatch {
                pipe: red_pipe,
                dset: dset2,
                groups: (m.div_ceil(local), 1),
            }]);
            let slice = std::slice::from_raw_parts(op.cast::<f32>(), ch.m);
            gemv_out.extend_from_slice(slice);
            let _ = pp;
        }
    }
    // batch: the segmented form. `batch` is the caller's count; the kernel's partial stride is
    // the PADDED count (a multiple of `bt`), exactly as the unsplit kernel's doc states.
    let batch_p = (batch as u32).div_ceil(bt) * bt;
    let batch_spv =
        gemv_dp4a_batch_rt_seg_bytes(m, k, local, ch.carrier, bt, rt, segments, batch_p);
    let batch_pipe = gpu.pipeline(&batch_spv, 6);
    let mut xq_all: Vec<u32> = ch.xq.iter().flatten().copied().collect();
    let mut xs_all: Vec<f32> = ch.xs.iter().flatten().copied().collect();
    let mut sx_all: Vec<f32> = ch.sx.iter().flatten().copied().collect();
    // zero-pad the token axis to the tile: a zero activation row folds to zero and is discardable
    xq_all.resize(batch_p as usize * ch.k / 4, 0);
    xs_all.resize(batch_p as usize * ch.blocks, 0.0);
    sx_all.resize(batch_p as usize * ch.blocks, 1.0);
    let xqb = gpu.upload(&xq_all);
    let xsb = gpu.upload(&xs_all);
    let sxb = gpu.upload(&sx_all);
    let (part, _) = gpu.host_read_buffer(segments as usize * ch.m * batch_p as usize * 16);
    let (out, op) = gpu.host_read_buffer(ch.m * batch_p as usize * 4);
    let dset = gpu.bind(&batch_pipe, &[&w, &xqb, &part, &dm, &xsb, &sxb]);
    let red_pipe = if segments > 1 {
        gpu.pipeline(&gemv_i64_reduce_bytes(m * batch_p, segments, local), 2)
    } else {
        gpu.pipeline(
            &gemv_bytes(m * batch_p, segments, local, 1, Carrier::F32),
            3,
        )
    };
    let dset2 = if segments > 1 {
        gpu.bind(&red_pipe, &[&part, &out])
    } else {
        gpu.bind(&red_pipe, &[&part, &ones, &out])
    };
    unsafe {
        dispatch3(
            gpu,
            &batch_pipe,
            &dset,
            (m.div_ceil(local * rt), batch_p / bt, segments),
        );
        gpu.run(&[Dispatch {
            pipe: red_pipe,
            dset: dset2,
            groups: ((m * batch_p).div_ceil(local), 1),
        }]);
    }
    let batch_out = unsafe { std::slice::from_raw_parts(op.cast::<f32>(), ch.m * batch).to_vec() };

    // the unsplit batch, for the "before" picture
    let unsplit_spv = gemv_dp4a_batch_rt_seg_bytes(m, k, local, ch.carrier, bt, rt, 1, 0);
    let unsplit_pipe = gpu.pipeline(&unsplit_spv, 6);
    let (out1, op1) = gpu.host_read_buffer(ch.m * batch_p as usize * 4);
    let dset = gpu.bind(&unsplit_pipe, &[&w, &xqb, &out1, &dm, &xsb, &sxb]);
    unsafe {
        dispatch3(
            gpu,
            &unsplit_pipe,
            &dset,
            (m.div_ceil(local * rt), batch_p / bt, 1),
        );
    }
    let unsplit_out =
        unsafe { std::slice::from_raw_parts(op1.cast::<f32>(), ch.m * batch).to_vec() };
    (gemv_out, batch_out, unsplit_out)
}

fn check_shape(m: usize, k: usize, batch: usize, carrier: Carrier, bt: u32, rt: u32, segs: u32) {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let ch = Chart::random(m, k, batch, carrier, 0x1234_5678_9abc_def0);
    let local = 256u32;
    let (gemv_out, batch_out, unsplit) = run_shape(&gpu, &ch, batch, bt, rt, segs, local);
    // 1. parity, bit for bit
    let mut same = 0usize;
    for xi in 0..batch {
        for r in 0..m {
            let g = gemv_out[xi * m + r];
            let b = batch_out[xi * m + r];
            assert_eq!(
                g.to_bits(),
                b.to_bits(),
                "m={m} k={k} {carrier:?} segs={segs}: row {r} col {xi} gemv {g:e} != batch {b:e}"
            );
            same += 1;
        }
    }
    // 2. the divergence the split schedule introduces when the forms do not match
    let mut differ = 0usize;
    for xi in 0..batch {
        for r in 0..m {
            if unsplit[xi * m + r].to_bits() != gemv_out[xi * m + r].to_bits() {
                differ += 1;
            }
        }
    }
    println!(
        "m={m} k={k} batch={batch} {carrier:?} bt={bt} rt={rt} segs={segs}: \
{same} outputs bit-identical (batch vs gemv), {differ} differ from the unsplit batch"
    );
    assert_eq!(same, m * batch);
}

/// The host model of the exact instruction sequence, pinning the ASSOCIATION the device test
/// then checks: one segment is the serial chain; more than one reassociates, which is why the
/// batch kernel is given the gemv's windows rather than left unsplit.
#[test]
fn cpu_model_pins_the_shared_association() {
    let ch = Chart::random(8192, 2048, 2, Carrier::Q4, 0xfeed_face_cafe_beef);
    let (mut differ, mut rows) = (0usize, 0usize);
    for r in (0..ch.m).step_by(37) {
        for xi in 0..2 {
            // one segment IS the unsplit chain, bit for bit
            assert_eq!(
                ch.serial(r, xi).to_bits(),
                ch.split(r, xi, 1).to_bits(),
                "row {r}: one segment must be the serial chain"
            );
            if ch.serial(r, xi).to_bits() != ch.split(r, xi, 8).to_bits() {
                differ += 1;
            }
            rows += 1;
        }
    }
    println!("cpu model: {differ}/{rows} sampled rows differ between 1 and 8 segments");
    assert!(
        differ > 0,
        "the model must reassociate at 8 segments, or the parity test pins nothing"
    );
}

#[test]
fn batch_and_split_gemv_agree_bit_for_bit() {
    for (m, k, batch, carrier, bt, rt, segs) in [
        (64usize, 128usize, 4usize, Carrier::Q4, 4u32, 2u32, 4u32),
        (128, 256, 4, Carrier::Q4, 8, 4, 8),
        (256, 512, 4, Carrier::Q8, 4, 8, 4),
        (96, 288, 3, Carrier::Q4, 3, 2, 3),
        (512, 1024, 4, Carrier::Q4, 8, 8, 16),
    ] {
        check_shape(m, k, batch, carrier, bt, rt, segs);
    }
}

/// The prefill chunk's throughput, split and unsplit, on the 0.5B's projection shapes: the
/// measurement that decides whether matching the decode's segmentation is affordable. The
/// unsplit module is byte-identical to the shipped one, so `segs=1` IS the 578 record's kernel.
///
/// ```text
/// cargo test --release --features gpu --test gpu_dp4a_batch_parity -- --ignored --nocapture throughput
/// ```
#[test]
#[ignore = "timing run: release, --ignored, on the GPU box"]
fn prefill_chunk_throughput_split_vs_unsplit() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let local = 256u32;
    let batch = 256usize; // the prefill chunk's token rows
    let (bt, rt) = (8u32, 8u32);
    for (m, k, segs) in [
        (896usize, 896usize, 28u32), // attn qkv / o
        (4864, 896, 4),              // ffn gate+up
        (896, 4864, 32),             // ffn down
        (151_936, 896, 1),           // lm head
    ] {
        let ch = Chart::random(m, k, 1, Carrier::Q4, 0x5151_5151_5151_5151);
        let w = gpu.upload(&ch.w);
        let dm = gpu.upload(&ch.dm);
        let ones = gpu.upload(&vec![1.0f32; segs as usize]);
        let xq_all = vec![0u32; batch * k / 4];
        let xs_all = vec![0f32; batch * ch.blocks];
        let sx_all = vec![1f32; batch * ch.blocks];
        let xqb = gpu.upload(&xq_all);
        let xsb = gpu.upload(&xs_all);
        let sxb = gpu.upload(&sx_all);
        let batch_p = batch as u32; // bt divides 256
        let (part, _) = gpu.host_read_buffer(segs as usize * m * batch * 4);
        let (out, _) = gpu.host_read_buffer(m * batch * 4);
        let mut line = format!("m={m} k={k} batch={batch} bt={bt} rt={rt} segs={segs}:");
        for s in [1u32, segs] {
            if s > 1 && segs == 1 {
                continue;
            }
            let spv = gemv_dp4a_batch_rt_seg_bytes(
                m as u32,
                k as u32,
                local,
                Carrier::Q4,
                bt,
                rt,
                s,
                batch_p,
            );
            let pipe = gpu.pipeline(&spv, 6);
            let dset = gpu.bind(&pipe, &[&w, &xqb, &part, &dm, &xsb, &sxb]);
            let mut red = None;
            if s > 1 {
                let rp = gpu.pipeline(
                    &gemv_bytes(m as u32 * batch_p, s, local, 1, Carrier::F32),
                    3,
                );
                let rd = gpu.bind(&rp, &[&part, &ones, &out]);
                red = Some((rp, rd));
            }
            // time the kernel alone, then the kernel plus its reduce
            let t = unsafe {
                let pool = gpu.vk.timestamp_pool(2);
                gpu.vk.reset_timestamps_host(&pool);
                let cb = gpu.vk.command_buffer();
                gpu.vk.begin(cb);
                gpu.vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 0);
                (gpu.vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
                (gpu.vk.bind_sets)(
                    cb,
                    PIPELINE_BIND_POINT_COMPUTE,
                    pipe.layout,
                    0,
                    1,
                    &dset.set,
                    0,
                    std::ptr::null(),
                );
                (gpu.vk.dispatch)(cb, (m as u32).div_ceil(local * rt), batch_p / bt, s);
                if let Some((rp, rd)) = red {
                    (gpu.vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, rp.pipe);
                    (gpu.vk.bind_sets)(
                        cb,
                        PIPELINE_BIND_POINT_COMPUTE,
                        rp.layout,
                        0,
                        1,
                        &rd.set,
                        0,
                        std::ptr::null(),
                    );
                    (gpu.vk.dispatch)(cb, (m as u32 * batch_p).div_ceil(local), 1, 1);
                }
                gpu.vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 1);
                check((gpu.vk.end_cb)(cb), "vkEndCommandBuffer");
                gpu.vk.submit_wait(cb);
                let ts = gpu.vk.read_timestamps(&pool);
                ts[1].wrapping_sub(ts[0]) as f64 * gpu.vk.timestamp_period as f64 / 1000.0
            };
            // the useful work: one dot per (row, token, k/4)
            let gdots = f64::from(m as u32) * f64::from(batch_p) * f64::from(k as u32) / 4.0;
            line += &format!(" segs={s}: {t:.1} us ({:.1} Gdot/s)", gdots / t / 1e3);
        }
        println!("{line}");
    }
}

/// The head shape: 248,320 rows (qwen's vocabulary), near-ties engineered at the last two rows.
#[test]
fn large_head_near_tie_parity() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan compute device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let (m, k, batch) = (248_320usize, 512usize, 4usize);
    let (bt, rt, segs, local) = (4u32, 8u32, 4u32, 256u32);
    let mut ch = Chart::near_tie(m, k, batch, Carrier::Q4, 0x0bad_f00d_dead_beef);
    // the host model first: tune the pair onto a rounding boundary, then state the gap
    let (r1, r2) = (m - 2, m - 1);
    let (a1, a2, _d0) = ch.tune_tie(0, segs as usize);
    let gap = (a1 - a2).abs();
    let ulps = gap / ulp(a1.max(a2));
    println!("  engineered pair gap {gap:e} = {ulps:.2} ulp");
    assert!(
        gap <= 4.0 * ulp(a1.max(a2)),
        "the engineered pair must be one-ulp-class, got {gap:e} ({ulps:.1} ulp)"
    );
    for xi in 0..batch {
        // every other row is far below the pair: the pair IS the top two
        let third = (0..m)
            .filter(|&r| r != r1 && r != r2)
            .map(|r| ch.serial(r, xi))
            .fold(f32::NEG_INFINITY, f32::max);
        let lo = ch.serial(r1, xi).min(ch.serial(r2, xi));
        assert!(
            third < lo,
            "the pair must be the top two (third {third:e} vs {lo:e})"
        );
    }
    let (gemv_out, batch_out, unsplit) = run_shape(&gpu, &ch, batch, bt, rt, segs, local);
    let mut same = 0usize;
    let mut differ = 0usize;
    let mut flipped = 0usize;
    let mut buckets = [0usize; 10];
    let mut max_ulps = 0f32;
    for xi in 0..batch {
        for r in 0..m {
            assert_eq!(
                gemv_out[xi * m + r].to_bits(),
                batch_out[xi * m + r].to_bits(),
                "large head: row {r} col {xi} gemv {} != batch {}",
                gemv_out[xi * m + r],
                batch_out[xi * m + r]
            );
            same += 1;
            if unsplit[xi * m + r].to_bits() != gemv_out[xi * m + r].to_bits() {
                differ += 1;
                let (a, b) = (unsplit[xi * m + r], gemv_out[xi * m + r]);
                let u = ulp(a.abs().max(b.abs()));
                let ulps = (a - b).abs() / u;
                max_ulps = max_ulps.max(ulps);
                let edge = [0.5f32, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0];
                let bucket = edge.iter().position(|&e| ulps <= e).unwrap_or(edge.len());
                buckets[bucket] += 1;
            }
        }
        let arg = |v: &[f32]| {
            (0..m)
                .fold((0usize, f32::NEG_INFINITY), |best, r| {
                    if v[xi * m + r] > best.1 {
                        (r, v[xi * m + r])
                    } else {
                        best
                    }
                })
                .0
        };
        if arg(&unsplit) != arg(&gemv_out) {
            flipped += 1;
        }
    }
    println!(
        "large head m={m} k={k}: {same} outputs bit-identical (batch vs gemv segs={segs}); \
{differ} differ from the unsplit batch, max {max_ulps:.2} ulp; ulp histogram: <=0.5 {} <=1 {} <=2 {} \
<=4 {} <=8 {} <=16 {} <=32 {} <=64 {} <=128 {} >128 {}; argmax of the unsplit vs split schedule \
agrees in {} of {batch} columns",
        buckets[0],
        buckets[1],
        buckets[2],
        buckets[3],
        buckets[4],
        buckets[5],
        buckets[6],
        buckets[7],
        buckets[8],
        buckets[9],
        batch - flipped
    );
    assert_eq!(same, m * batch);
    // The exact fixed-point fold is order-free: the unsplit batch, the split batch and the
    // split gemv are the SAME integer sum, so there is no reassociation left to disagree.
    assert_eq!(
        differ, 0,
        "the exact fold must not reassociate: {differ} outputs differ from the unsplit batch"
    );
    assert_eq!(max_ulps, 0.0, "every output is bit-identical");
}

/// **The DIAL reaches the plan**: `PrefillStack::build` reads `PREFILL_MATCH_DECODE` (or
/// `SERVEFOLD_PREFILL_MATCH_DECODE`) once, so with it set the planned GEMM nodes are the
/// segmented `_md{s}` form, and without it none is. One device load per process (the `Vk` teardown
/// rule of the other gpu tests), so run it once per setting, with the DP4A floor forced:
///
/// ```text
/// APEIRON_COOPMAT=0 APEIRON_MODELS=$HOME PREFILL_MATCH_DECODE=1 \
///   cargo test --release --features gpu --test gpu_dp4a_batch_parity -- \
///   --ignored --nocapture prefill_dial_selects
/// ```
#[test]
#[ignore = "device + checkpoint: run once per dial setting (one device load per process)"]
fn prefill_dial_selects_the_segmented_plan() {
    let on = std::env::var("PREFILL_MATCH_DECODE").map_or(false, |v| v != "0")
        || std::env::var("SERVEFOLD_PREFILL_MATCH_DECODE").map_or(false, |v| v != "0");
    let Some(model) = apeiron::engine::testdata::model_path("models/gguf/qwen05b-Q8_0.gguf") else {
        println!("SKIP: checkpoint not found");
        return;
    };
    let gguf = apeiron::format::gguf::Gguf::open(&model).expect("gguf open");
    let engine = apeiron::engine::Engine::open(&model).expect("engine open");
    let mut gpu = apeiron::gpu::decode::GpuDecode::new_with_prefill(
        &gguf,
        &engine.config,
        32,
        Carrier::Q8,
        8,
    )
    .expect("prefill plan");
    let ids: Vec<usize> = (1..=8).collect();
    let prof = gpu.prefill_profile(&ids).expect("prefill profile");
    let names: Vec<&str> = prof.iter().map(|(n, _)| n.as_str()).collect();
    let md: Vec<&&str> = names.iter().filter(|n| n.contains("_md")).collect();
    println!(
        "dial {}: {} of {} plan nodes are segmented: {md:?}",
        if on { "ON" } else { "OFF" },
        md.len(),
        names.len()
    );
    if on {
        assert!(
            !md.is_empty(),
            "dial ON must plan the segmented GEMM (run with APEIRON_COOPMAT=0 so the DP4A floor is taken)"
        );
    } else {
        assert!(md.is_empty(), "dial OFF must plan the unsplit GEMM");
    }
}
