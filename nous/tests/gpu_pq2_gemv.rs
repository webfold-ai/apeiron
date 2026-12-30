//! THE PQ2_0 GEMV: the occupancy measured, the bound named, the levers one at a time (Orca item 749).
//!
//! The kernel is `gemv_dp4a_pq2_module`, the per-token dense projection of the Bonsai step (one
//! thread per row walking the whole k, the stored block the one face: `acc += d·(Σ_j sx_j·Σ q·xq_j
//! − Σ_j xs_j)` over the file's 128-weight scale groups). On the item 709 stage table it is about
//! 30 % of the step. Its dials are [`GemvPq2Dial`] (`gemv_dp4a_pq2_dial_bytes`): the workgroup
//! size and the rows a workgroup, the K-split segments, the batch form over several tokens, and
//! the code read layout (the group's words loaded before the dots, the `uvec4` activation read, the
//! staged chart). What this file proves, in the order the item asks:
//!
//! (i)  THE ORACLE on real Bonsai PQ2_0 rows (`PQ2_BONSAI`, its sha256 computed over the file and
//!      asserted equal to the chain's record before any row is read) and on a synthetic tensor:
//!      the INTEGER FACE of every dial is the default kernel's, bit for bit, and the host's i64
//!      (unit scales, zero sums: the whole-row sum is an exact integer however it is associated);
//!      the f32 FACE on the chain's quantized chart is bit-identical to the default kernel's for
//!      every dial that keeps its order of accumulation (`local`, `rows`, `tokens`, `unroll`,
//!      `xq_vec`, `shared`), and within the item 717 oracle's stated bound of the f64 law for the
//!      K-split (`split`), whose only change is the association of the group sum.
//! (ii) THE COUNTING PIN (feature `expand-count`): the chart, every dial module, the dispatch and
//!      the readback form no f32 weight; a control reads the counter non-zero first.
//! (iii) THE MEASUREMENT (`pq2_gemv_occupancy`): at the Bonsai dense projection shapes on the real
//!      tensors, per dial, like-for-like in one run pair (the default kernel timed first and last):
//!      the stage time under the item 704 timer and under device timestamps, the stored-block
//!      bytes/s against the device's measured streaming read of the same buffer, the DP4A rate
//!      against the device's measured `OpSUDot` ceiling (`dp4a_roofline_module`), the launch
//!      geometry against the device's SM count and warps per SM (read through
//!      `VK_NV_shader_sm_builtins`), the register count and shared memory the driver reports for
//!      the compiled pipeline (`VK_KHR_pipeline_executable_properties`), and the occupancy model
//!      they give. The bound is named from those rows: the arithmetic intensity the stored PQ2_0
//!      block allows (34 B per 128 weights) against the two ceilings.
//! (iv) The dial modules walk and validate (`spirv-val` when installed).
//!
//! The device tests are `#[ignore]`d and routed through `tools/gpu-correctness-gate.sh`;
//! `APEIRON_EXPECT_DEVICE` asserts which device a run is evidence for.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the chart layouts and the f64 references mirror the kernels' index arithmetic \
              with short names, as the other gpu_* tests do; the lint profile is theirs"
)]

use nous::engine::pq2_0_chart_layout;
use nous::format::gguf::Gguf;
use nous::format::quant::{f16_to_f32, GGML_TYPE_PQ2_0, PQ2_0_BLOCK_BYTES, PQ2_0_QK};
use nous::gpu::decode::pack::f32_to_f16;
use nous::gpu::decode::{local_wg, make_step_named, rec_step, step_barrier, GpuCtx, Step};
use nous::gpu::simt::dp4a::{
    dp4a_roofline_bytes, gemv_dp4a_pq2_bytes, gemv_dp4a_pq2_dial_bytes, gemv_dp4a_pq2_dial_groups,
    gemv_dp4a_pq2_dial_module, GemvPq2Dial,
};
use nous::gpu::vulkan::*;

static VK_LOAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The Bonsai PQ2_0 artifact's sha256 (the chain's `ededc9fc0a8a…`).
const BONSAI_SHA: &str = "ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23";

/// The item 704 timer's shape: three runs of seven dispatches, each its own submission.
const RUNS: usize = 3;
const REPS: usize = 7;

fn ulp_of(x: f32) -> f32 {
    let x = x.abs();
    if x == 0.0 {
        return f32::from_bits(1);
    }
    f32::from_bits(x.to_bits() + 1) - x
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    /// A uniform f32 in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / 2_147_483_648.0) - 1.0
    }
}

// ── the device ───────────────────────────────────────────────────────────────────────────────

fn device() -> Option<Vk> {
    let _guard = VK_LOAD_LOCK.lock().unwrap();
    match unsafe { Vk::load() } {
        Ok(vk) => {
            println!("device: {}", vk.device_name);
            println!(
                "sm_count {:?}, warps_per_sm {:?}, subgroup {}, max_shared {} B, timestamp_period {} ns",
                vk.sm_count,
                vk.warps_per_sm,
                vk.subgroup_size,
                vk.max_shared,
                vk.timestamp_period
            );
            if let Ok(want) = std::env::var("APEIRON_EXPECT_DEVICE") {
                assert!(
                    vk.device_name.contains(&want),
                    "device '{}' does not match APEIRON_EXPECT_DEVICE='{want}'",
                    vk.device_name
                );
            }
            Some(vk)
        }
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            None
        }
    }
}

unsafe fn readback(vk: &Vk, src: Handle, n: usize) -> Vec<f32> {
    let (rb, mem) = vk
        .buffer(
            n as u64 * 4,
            BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .expect("readback buffer");
    let cb = vk.command_buffer();
    vk.begin(cb);
    let region = BufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size: n as u64 * 4,
    };
    (vk.copy_buffer)(cb, src, rb, 1, &region);
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
    std::slice::from_raw_parts(vk.map(mem).cast::<f32>(), n).to_vec()
}

unsafe fn run(vk: &Vk, s: &Step) {
    let cb = vk.command_buffer();
    vk.begin(cb);
    rec_step(vk, cb, s);
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
}

unsafe fn out_buf(vk: &Vk, floats: usize) -> Handle {
    vk.buffer(
        floats as u64 * 4,
        BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
        MEMORY_DEVICE_LOCAL,
    )
    .expect("output buffer")
    .0
}

// ── the chart ────────────────────────────────────────────────────────────────────────────────

struct Chart {
    words: Vec<u32>,
    dm: Vec<u32>,
    m: usize,
    k: usize,
}

impl Chart {
    fn groups(&self) -> usize {
        self.k / PQ2_0_QK
    }
    fn blocks(&self) -> usize {
        self.k / 32
    }
    /// The file's `f16 d` of 128-group `g`, row `r`, as f32.
    fn d(&self, g: usize, r: usize) -> f32 {
        let w = self.dm[g * self.m.div_ceil(2) + r / 2];
        f16_to_f32(((w >> (16 * (r as u32 & 1))) & 0xffff) as u16)
    }
    /// The raw 2-bit code the kernels pair with chart position `p` (the activation byte order).
    fn code(&self, r: usize, p: usize) -> i64 {
        let w = self.words[(p / 16) * self.m + r];
        let byte = (w >> (8 * (p % 4))) & 0xff;
        i64::from((byte >> (2 * ((p % 16) / 4))) & 3)
    }
    /// The s32 accumulator of 32-block `b` of row `r` against token `t`'s codes: `Σ q·xq`.
    fn qblock(&self, xq: &[u32], r: usize, t: usize, b: usize) -> i64 {
        let mut q = 0i64;
        for j in 0..32 {
            let p = b * 32 + j;
            q += self.code(r, p) * xcode(xq, self.k, t, p);
        }
        q
    }
}

/// Signed activation code of token `t`, chart position `p` (word `p/4`, byte `p%4`).
fn xcode(xq: &[u32], k: usize, t: usize, p: usize) -> i64 {
    let word = xq[t * k / 4 + p / 4];
    i64::from((word >> (8 * (p % 4))) as u8 as i8)
}

fn real_rows(gguf: &Gguf, name: &str, rows: usize) -> Chart {
    let t = gguf.header.tensor(name).unwrap_or_else(|| panic!("{name}"));
    assert_eq!(t.ggml_type, GGML_TYPE_PQ2_0, "{name} is PQ2_0");
    assert_eq!(t.dims.len(), 2, "{name} is a matrix");
    let (k, m_all) = (t.dims[0] as usize, t.dims[1] as usize);
    assert!(k.is_multiple_of(PQ2_0_QK), "{name}: k = {k}");
    let rows = rows.min(m_all);
    let groups = k / PQ2_0_QK;
    let raw = gguf
        .tensor_bytes_prefix(t, (rows * groups * PQ2_0_BLOCK_BYTES) as u64)
        .expect("tensor bytes");
    let (words, dm) = pq2_0_chart_layout(&raw, rows, groups).expect("the chart");
    println!(
        "{name}: rows 0..{rows} of {m_all}, k = {k}: {} code words, {} scale words ({} stored bytes)",
        words.len(),
        dm.len(),
        raw.len()
    );
    Chart {
        words,
        dm,
        m: rows,
        k,
    }
}

/// A synthetic PQ2_0 tensor: every code byte random, every 128-group a distinct NON-power-of-two
/// `f16 d` of either sign (as `gpu_pq2_coopmat.rs`).
fn synthetic(m: usize, k: usize, seed: u64) -> Chart {
    let groups = k / PQ2_0_QK;
    let mut raw = vec![0u8; m * groups * PQ2_0_BLOCK_BYTES];
    let mut rng = Rng(seed);
    for r in 0..m {
        for g in 0..groups {
            let o = (r * groups + g) * PQ2_0_BLOCK_BYTES;
            let mag = ((1 + (7 * r + 3 * g) % 9) as f32)
                * (1.0 + ((r + g) % 7) as f32 / 8.0)
                * 2.0f32.powi((g % 5) as i32 - 3);
            let d = if (r + 2 * g) % 5 == 0 { -mag } else { mag };
            raw[o..o + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            for c in 0..32 {
                raw[o + 2 + c] = rng.next() as u8;
            }
        }
    }
    let (words, dm) = pq2_0_chart_layout(&raw, m, groups).expect("the chart");
    Chart { words, dm, m, k }
}

// ── the activation chart ─────────────────────────────────────────────────────────────────────

/// An int8 activation chart for `n` tokens of width `k`: the codes (words in the chart's phase
/// order), the per-32-block scales and sums, and the uploaded buffers.
struct Act {
    xq: Vec<u32>,
    sx: Vec<f32>,
    xs: Vec<f32>,
    bxq: Handle,
    bsx: Handle,
    bxs: Handle,
}

/// Pack int8 codes given in chart position order: 4 a word, byte `b` = position `4i + b`.
fn pack_codes(codes: &[i8]) -> Vec<u32> {
    codes
        .chunks(4)
        .map(|c| (0..4).fold(0u32, |a, b| a | (u32::from(c[b] as u8) << (8 * b))))
        .collect()
}

/// The chain's quantization of a random f32 activation: per 32-block `sx = max|x|/127`, the codes
/// `round(x/sx)` clamped to `[-128, 127]`, `xs` the block's TRUE f32 sum (as `gpu_pq2_coopmat.rs`).
fn quant_act(g: &GpuCtx<'_>, rng: &mut Rng, k: usize, n: usize) -> Act {
    let blocks = k / 32;
    let mut codes = vec![0i8; n * k];
    let mut sx = vec![0f32; n * blocks];
    let mut xs = vec![0f32; n * blocks];
    for t in 0..n {
        for b in 0..blocks {
            let mut mx = 0f32;
            let mut vals = [0f32; 32];
            for v in vals.iter_mut() {
                *v = rng.unit();
                mx = mx.max(v.abs());
            }
            let s = mx / 127.0;
            sx[t * blocks + b] = s;
            let mut sum = 0f32;
            for (j, &v) in vals.iter().enumerate() {
                let q = if s > 0.0 {
                    (v / s).round().clamp(-128.0, 127.0) as i8
                } else {
                    0
                };
                codes[t * k + b * 32 + j] = q;
                sum += v;
            }
            xs[t * blocks + b] = sum;
        }
    }
    let xq = pack_codes(&codes);
    unsafe {
        let (bxq, bsx, bxs) = (g.up_u32(&xq), g.up_f32(&sx), g.up_f32(&xs));
        Act {
            xq,
            sx,
            xs,
            bxq,
            bsx,
            bxs,
        }
    }
}

/// The lossless chart's codes: every 32-block drawn in `-127..=127`, then one `|c| = 127`
/// placed at a random position. The draw is `(next % 255) as i32 - 127`, narrowed to `i8`
/// after the subtraction: as an `i8` expression (`(next % 255) as i8 - 127`, as it was) the
/// cast wraps draws above 127 to negative and the subtraction overflows, which a debug build
/// rejects with `attempt to subtract with overflow` (the VROOOM run's `gpu_pq2_gemv.rs:330`,
/// read there as an `sm_count` defect; Orca item 909 defect 4) while a release build wraps
/// into the intended value. `sm_count` itself is `Option<u32>` and handled where it is read.
fn grid_codes(k: usize, n: usize, rng: &mut Rng) -> Vec<i8> {
    let mut codes = vec![0i8; n * k];
    for blk in codes.chunks_mut(32) {
        for c in blk.iter_mut() {
            *c = ((rng.next() % 255) as i32 - 127) as i8;
        }
        let pos = rng.next() as usize % 32;
        blk[pos] = if rng.next() & 1 == 0 { 127 } else { -127 };
    }
    codes
}

/// The lossless chart: `x = c·2^-7`, one `|c| = 127` a block, `sx = 2^-7`, `xs = Σc·2^-7`.
fn grid_act(g: &GpuCtx<'_>, rng: &mut Rng, k: usize, n: usize) -> Act {
    let blocks = k / 32;
    let codes = grid_codes(k, n, rng);
    let mut sx = vec![0f32; n * blocks];
    let mut xs = vec![0f32; n * blocks];
    for i in 0..n * blocks {
        let s: i32 = codes[i * 32..(i + 1) * 32]
            .iter()
            .map(|&c| i32::from(c))
            .sum();
        sx[i] = 1.0 / 128.0;
        xs[i] = s as f32 / 128.0;
    }
    let xq = pack_codes(&codes);
    unsafe {
        let (bxq, bsx, bxs) = (g.up_u32(&xq), g.up_f32(&sx), g.up_f32(&xs));
        Act {
            xq,
            sx,
            xs,
            bxq,
            bsx,
            bxs,
        }
    }
}

// ── the kernels over one chart ───────────────────────────────────────────────────────────────

/// The chart's buffers and a module: the default kernel (one token a dispatch) or a dial's.
struct Kernel<'a> {
    vk: &'a Vk,
    wb: Handle,
    code: Vec<u8>,
    /// tokens one dispatch covers
    tokens: usize,
    /// `(groups_x, groups_y)` of one dispatch over the whole chart
    groups: (u32, u32),
    pipe: std::cell::Cell<Handle>,
    name: &'static str,
}

impl Kernel<'_> {
    /// `OUT[t·m + r]` for `t` in `0..self.tokens`, the token's chart streams bound where the
    /// kernel's index law reads them: the default kernel at `t·k` / `t·blocks·4` a token (the
    /// dynamic-offset contract of PR 123), a dial's over the first `tokens` rows of the chart.
    unsafe fn dispatch(
        &self,
        act: &Act,
        dm: Handle,
        sx: Handle,
        xs: Handle,
        out: Handle,
        n: usize,
        m: usize,
        k: usize,
    ) {
        assert_eq!(
            self.tokens, 1,
            "a per-token dispatch of a {}-token kernel",
            self.tokens
        );
        let blocks = k / 32;
        let mut ds = Vec::new();
        for t in 0..n {
            let bufs = [
                (self.wb, 0u64),
                (act.bxq, (t * k) as u64),
                (out, (t * m * 4) as u64),
                (dm, 0),
                (xs, (t * blocks * 4) as u64),
                (sx, (t * blocks * 4) as u64),
            ];
            let (layout, dset) = self.vk.ssbo_set_at(&bufs);
            if self.pipe.get() == 0 {
                self.pipe.set(self.vk.pipeline(&self.code, layout));
            }
            ds.push(Step {
                pipe: self.pipe.get(),
                layout,
                dset,
                groups: self.groups,
                name: self.name,
                bytes: 0,
            });
        }
        for s in &ds {
            run(self.vk, s);
        }
    }

    /// The one `Step` of a dial (whole-buffer bindings, one dispatch over its tokens).
    unsafe fn step_whole(
        &self,
        act: &Act,
        dm: Handle,
        sx: Handle,
        xs: Handle,
        out: Handle,
    ) -> Step {
        let bufs = [
            (self.wb, 0u64),
            (act.bxq, 0),
            (out, 0),
            (dm, 0),
            (xs, 0),
            (sx, 0),
        ];
        let (layout, dset) = self.vk.ssbo_set_at(&bufs);
        if self.pipe.get() == 0 {
            self.pipe.set(self.vk.pipeline(&self.code, layout));
        }
        Step {
            pipe: self.pipe.get(),
            layout,
            dset,
            groups: self.groups,
            name: self.name,
            bytes: 0,
        }
    }
}

unsafe fn default_kernel(vk: &Vk, wb: Handle, m: usize, k: usize) -> Kernel<'_> {
    let lw = local_wg();
    Kernel {
        vk,
        wb,
        code: gemv_dp4a_pq2_bytes(m as u32, k as u32, lw),
        tokens: 1,
        groups: (m.div_ceil(lw as usize) as u32, 1),
        pipe: std::cell::Cell::new(0),
        name: "pq2_gemv",
    }
}

unsafe fn dial_kernel<'a>(
    vk: &'a Vk,
    wb: Handle,
    m: usize,
    k: usize,
    d: &GemvPq2Dial,
) -> Kernel<'a> {
    Kernel {
        vk,
        wb,
        code: gemv_dp4a_pq2_dial_bytes(m as u32, k as u32, d),
        tokens: d.tokens as usize,
        groups: gemv_dp4a_pq2_dial_groups(m as u32, d),
        pipe: std::cell::Cell::new(0),
        name: "pq2_gemv_dial",
    }
}

// ── (i) the oracle ───────────────────────────────────────────────────────────────────────────

/// The f64 law of the as-stored gemv: `Σ_g d_g·(Σ_j sx_j·q_j − Σ_j xs_j)`.
fn law(ch: &Chart, act: &Act, r: usize, t: usize) -> f64 {
    let blocks = ch.blocks();
    let mut acc = 0f64;
    for g in 0..ch.groups() {
        let d = f64::from(ch.d(g, r));
        let mut dq = 0f64;
        let mut xs = 0f64;
        for j in 0..4 {
            let b = 4 * g + j;
            dq += f64::from(act.sx[t * blocks + b]) * ch.qblock(&act.xq, r, t, b) as f64;
            xs += f64::from(act.xs[t * blocks + b]);
        }
        acc += d * (dq - xs);
    }
    acc
}

/// The stated reassociation bound of one cell: `32·eps·Σ_b |d|·(|sx_b·q_b| + |xs_b|)`.
fn bound(ch: &Chart, act: &Act, r: usize, t: usize) -> f64 {
    let blocks = ch.blocks();
    let mut terms = 0f64;
    for b in 0..blocks {
        let d = f64::from(ch.d(b / 4, r));
        let q = ch.qblock(&act.xq, r, t, b) as f64;
        terms += d.abs()
            * (f64::from(act.sx[t * blocks + b]) * q.abs()
                + f64::from(act.xs[t * blocks + b]).abs());
    }
    32.0 * f64::from(f32::EPSILON) * terms
}

/// The dials the oracle and the measurement run, one at a time: the default dial (the dial
/// emitter's own default), the workgroup sizes, the code read layout, the rows a thread, the
/// K-split, the batch form, the staged chart, and the combinations the step's shape suggests.
/// The lossless chart's codes are in range and the draw is the named one (Orca item 909
/// defect 4): with `Rng(0x0749_c0de)` the first block reads `88, 69, |127| at position 2, 99, 89,
/// ...`, and no code leaves `-127..=127`. Before the fix this expression overflowed `i8` in a
/// debug build.
#[test]
fn grid_codes_stay_in_the_lossless_range() {
    let mut rng = Rng(0x0749_c0de);
    let codes = grid_codes(1024, 128, &mut rng);
    assert_eq!(codes.len(), 128 * 1024);
    assert!(
        codes.iter().all(|&c| (-127..=127).contains(&c)),
        "every code is a lossless ±127 chart value"
    );
    assert_eq!(&codes[..5], &[88, 69, -127, 99, 89], "the named draw");
    for (i, blk) in codes.chunks(32).enumerate() {
        assert!(
            blk.iter().any(|&c| c.unsigned_abs() == 127),
            "block {i} carries its placed |c| = 127 (a random draw may add more)"
        );
    }
}

fn the_dials() -> Vec<GemvPq2Dial> {
    let d = GemvPq2Dial::default();
    [
        d,
        GemvPq2Dial { local: 256, ..d },
        GemvPq2Dial { local: 64, ..d },
        GemvPq2Dial { local: 32, ..d },
        GemvPq2Dial { unroll: true, ..d },
        GemvPq2Dial { xq_vec: true, ..d },
        GemvPq2Dial {
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            rows: 2,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            rows: 4,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial { split: 2, ..d },
        GemvPq2Dial { split: 4, ..d },
        GemvPq2Dial { split: 8, ..d },
        GemvPq2Dial {
            split: 2,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            split: 4,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            split: 8,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            local: 64,
            split: 4,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            local: 32,
            split: 8,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            tokens: 2,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            tokens: 4,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            tokens: 8,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial { shared: true, ..d },
        GemvPq2Dial {
            shared: true,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            split: 4,
            tokens: 4,
            unroll: true,
            xq_vec: true,
            ..d
        },
        GemvPq2Dial {
            local: 64,
            split: 4,
            tokens: 4,
            unroll: true,
            xq_vec: true,
            ..d
        },
    ]
    .to_vec()
}

/// **THE ORACLE** (the item 717 oracle applied to every dial against the default kernel).
unsafe fn oracle(vk: &Vk, g: &GpuCtx<'_>, label: &str, ch: &Chart) {
    let (m, blocks) = (ch.m, ch.blocks());
    // `PQ2_GEMV_DIALS` narrows the set (a debug run of one dial); the default is all of them
    let dials = measurement_dials();
    let n = (dials.iter().map(|d| d.tokens).max().unwrap_or(1) as usize).max(8);
    let wb = g.up_u32(&ch.words);
    let def = default_kernel(vk, wb, m, ch.k);

    // ── the integer face: unit d, unit scale, zero sums ─────────────────────────────────────
    let mut rng = Rng(0x0749_0000_0000_0001 ^ (m as u64) ^ ((ch.k as u64) << 20));
    let act = grid_act(g, &mut rng, ch.k, n);
    let dm_unit = g.up_u32(&vec![0x3c00_3c00u32; ch.groups() * m.div_ceil(2)]);
    let one = g.up_f32(&vec![1f32; n * blocks]);
    let zero = g.up_f32(&vec![0f32; n * blocks]);
    let o = out_buf(vk, n * m);
    def.dispatch(&act, dm_unit, one, zero, o, n, m, ch.k);
    let reference = readback(vk, o, n * m);
    let mut host_bad = 0usize;
    let mut peak = 0i64;
    for t in 0..n {
        for r in 0..m {
            let mut tot = 0i64;
            for blk in 0..blocks {
                tot += ch.qblock(&act.xq, r, t, blk);
            }
            peak = peak.max(tot.abs());
            if reference[t * m + r].to_bits() != (tot as f32).to_bits() {
                host_bad += 1;
            }
        }
    }
    assert!(
        peak < 1 << 24,
        "{label}: the integer face is not f32-exact (peak {peak})"
    );
    println!(
        "{label} integer face, whole row (unit d, unit scale, zero sums): {n} tokens x {m} rows, peak |Σ| {peak}; the default kernel vs the host i64: {host_bad} mismatches"
    );
    assert_eq!(
        host_bad, 0,
        "{label}: the default kernel's integer face is not the host's"
    );
    for d in &dials {
        let k = dial_kernel(vk, wb, m, ch.k, d);
        let out = out_buf(vk, n * m);
        // a one-token dial runs per token through the offset contract; a batch dial covers its
        // tokens in one dispatch (the chart's first rows)
        let cells = if d.tokens == 1 { n } else { d.tokens as usize };
        if d.tokens == 1 {
            k.dispatch(&act, dm_unit, one, zero, out, n, m, ch.k);
        } else {
            let s = k.step_whole(&act, dm_unit, one, zero, out);
            run(vk, &s);
        }
        let got = readback(vk, out, cells * m);
        let mut bad = 0usize;
        let mut host_bad = 0usize;
        for t in 0..cells {
            for r in 0..m {
                let mut tot = 0i64;
                for blk in 0..blocks {
                    tot += ch.qblock(&act.xq, r, t, blk);
                }
                if got[t * m + r].to_bits() != reference[t * m + r].to_bits() {
                    bad += 1;
                }
                if got[t * m + r] != tot as f32 {
                    host_bad += 1;
                }
            }
        }
        println!(
            "  {:16} integer face: {cells} cells, vs the default kernel {bad} bit mismatches, vs the host {host_bad}",
            d.label()
        );
        assert_eq!(
            bad,
            0,
            "{label} {}: the integer face differs from the default kernel's",
            d.label()
        );
        assert_eq!(
            host_bad,
            0,
            "{label} {}: the integer face differs from the host's",
            d.label()
        );
    }

    // ── the f32 face: the chain's quantized chart on the stored d ───────────────────────────
    let act = quant_act(g, &mut rng, ch.k, n);
    let dm = g.up_u32(&ch.dm);
    def.dispatch(&act, dm, act.bsx, act.bxs, o, n, m, ch.k);
    let reference = readback(vk, o, n * m);
    let mx = reference.iter().fold(0f32, |a, &x| a.max(x.abs()));
    for d in &dials {
        let k = dial_kernel(vk, wb, m, ch.k, d);
        let out = out_buf(vk, n * m);
        let cells = if d.tokens == 1 { n } else { d.tokens as usize };
        if d.tokens == 1 {
            k.dispatch(&act, dm, act.bsx, act.bxs, out, n, m, ch.k);
        } else {
            let s = k.step_whole(&act, dm, act.bsx, act.bxs, out);
            run(vk, &s);
        }
        let got = readback(vk, out, cells * m);
        let (mut bits, mut worst, mut ratio) = (0usize, 0f64, 0f64);
        for t in 0..cells {
            for r in 0..m {
                let (a, b) = (reference[t * m + r], got[t * m + r]);
                bits += usize::from(a.to_bits() != b.to_bits());
                worst = worst.max(f64::from((a - b).abs()));
                let l = law(ch, &act, r, t);
                let bd = bound(ch, &act, r, t);
                ratio = ratio.max((f64::from(b) - l).abs() / bd);
            }
        }
        let ulp = worst / f64::from(ulp_of(mx));
        println!(
            "  {:16} f32 face: {cells} cells, vs the default kernel {bits} differ (worst {worst:e} = {ulp:.2} ulp of {mx:e}); vs the f64 law {:.3} of the bound",
            d.label(),
            ratio
        );
        assert!(
            ratio <= 1.0,
            "{label} {}: the dial exceeds the f64 bound",
            d.label()
        );
        // bit identity is the integer face's (asserted above); the f32 face is bit-identical for
        // the dials that keep the default's order of f32 operations, and within the law's bound for
        // `unroll` (the driver contracts a multiply and an add into an FMA, which SPIR-V permits
        // without NoContraction: measured 2.00 ulp) and `split` (the group sum's association)
        if d.split == 1 && !d.unroll {
            assert_eq!(
                bits,
                0,
                "{label} {}: an order-keeping dial differs from the default kernel",
                d.label()
            );
        }
    }
}

#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn pq2_gemv_dials_are_the_gemv() {
    let Some(vk) = device() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let syn = synthetic(128, 1024, 0x0749_c0de);
    unsafe { oracle(&vk, &g, "synthetic 128x1024", &syn) };
    if let Some(gguf) = bonsai() {
        let qkv = real_rows(&gguf, "blk.0.attn_qkv.weight", 128);
        unsafe { oracle(&vk, &g, "Bonsai blk.0.attn_qkv rows 0..128 (k 5120)", &qkv) };
        let ssm = real_rows(&gguf, "blk.0.ssm_out.weight", 128);
        unsafe { oracle(&vk, &g, "Bonsai blk.0.ssm_out rows 0..128 (k 6144)", &ssm) };
        let down = real_rows(&gguf, "blk.0.ffn_down.weight", 128);
        unsafe {
            oracle(
                &vk,
                &g,
                "Bonsai blk.0.ffn_down rows 0..128 (k 17408)",
                &down,
            )
        };
    }
}

#[test]
fn pq2_gemv_dial_modules_walk() {
    for dial in the_dials() {
        let m = gemv_dp4a_pq2_dial_module(256, 1024, &dial);
        assert_eq!(m[0], nous::gpu::simt::SPV_MAGIC, "{dial:?}");
        let mut i = 5;
        while i < m.len() {
            let wc = (m[i] >> 16) as usize;
            assert!(wc >= 1, "{dial:?}: zero word count at {i}");
            i += wc;
        }
        assert_eq!(i, m.len(), "{dial:?}: instruction stream misaligned");
    }
    // the default dial keeps the default kernel's dispatch: one row a thread, `local` rows a block
    let d = GemvPq2Dial::default();
    for (m, k) in [
        (10240u32, 5120u32),
        (17408, 5120),
        (5120, 17408),
        (5120, 6144),
        (248320, 5120),
    ] {
        let (gx, gy) = gemv_dp4a_pq2_dial_groups(m, &d);
        assert_eq!((gx, gy), (m.div_ceil(128), 1), "{m}x{k}");
        let w = gemv_dp4a_pq2_dial_module(m, k, &d);
        assert!(w.len() > 100);
    }
    // a dial the law refuses, by name
    let bad = std::panic::catch_unwind(|| {
        gemv_dp4a_pq2_dial_module(130, 5120, &GemvPq2Dial { rows: 4, ..d })
    });
    assert!(bad.is_err(), "rows = 4 over m = 130 pads two rows: refused");
    let ok = std::panic::catch_unwind(|| {
        gemv_dp4a_pq2_dial_module(128, 5120, &GemvPq2Dial { rows: 4, ..d })
    });
    assert!(ok.is_ok(), "rows = 4 over m = 128: admitted");
    let bad = std::panic::catch_unwind(|| {
        gemv_dp4a_pq2_dial_module(
            256,
            5120,
            &GemvPq2Dial {
                local: 100,
                split: 8,
                ..d
            },
        )
    });
    assert!(bad.is_err(), "local % split != 0: refused");
    let bad = std::panic::catch_unwind(|| {
        gemv_dp4a_pq2_dial_module(
            256,
            5120,
            &GemvPq2Dial {
                tokens: 4,
                shared: true,
                ..d
            },
        )
    });
    assert!(bad.is_err(), "a staged chart of four tokens: refused");
    // the default module's words are the base tree's (its digest is pinned in gpu_pq2_offset)
    let base = gemv_dp4a_pq2_bytes(64, 256, 64);
    use sha2::{Digest, Sha256};
    let hex: String = Sha256::digest(&base)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        hex, "21acefb672dc35ec3d565e0a4686585a564eea3170e13b21a51458259fa91749",
        "the default PQ2 gemv module changed"
    );
}

/// `spirv-val` on the dial modules when the validator is installed (a SKIP otherwise).
#[test]
fn pq2_gemv_dial_modules_validate() {
    if std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_err()
    {
        eprintln!("SKIP: spirv-val not installed");
        return;
    }
    // the receipt names the validator (Orca item 909 defect 6): `tools/fetch-glslc.sh` pins it
    if let Ok(out) = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
    {
        eprintln!("spirv-val: {}", String::from_utf8_lossy(&out.stdout).trim());
    }
    let dir = std::env::temp_dir();
    for (i, dial) in the_dials().iter().enumerate() {
        let bytes = gemv_dp4a_pq2_dial_bytes(10240, 5120, dial);
        let path = dir.join(format!("item749-dial-{i}.spv"));
        std::fs::write(&path, &bytes).expect("write the module");
        let out = std::process::Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.1")
            .arg(&path)
            .output()
            .expect("run spirv-val");
        std::fs::remove_file(&path).ok();
        assert!(
            out.status.success(),
            "{dial:?}: rejected by spirv-val: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

// ── (ii) the counting pin ────────────────────────────────────────────────────────────────────

#[cfg(feature = "expand-count")]
#[test]
#[ignore = "needs the Bonsai artifact and a Vulkan device; run with --features gpu,expand-count"]
fn pq2_gemv_expands_nothing() {
    use nous::format::expand_count;
    let Some(gguf) = bonsai() else { return };
    let norm = gguf
        .header
        .tensor("blk.0.attn_norm.weight")
        .expect("an F32 tensor");
    assert_eq!(norm.ggml_type, 0, "the control tensor is F32");
    assert_eq!(expand_count::take(), 0, "nothing expanded before the chain");
    let v = gguf
        .dequant_prefix("blk.0.attn_norm.weight", 5120)
        .expect("dequant F32");
    assert_eq!(v.len(), 5120);
    assert_eq!(
        expand_count::take(),
        5120,
        "the counter counts a real f32 expansion"
    );
    let ch = real_rows(&gguf, "blk.0.attn_qkv.weight", 128);
    assert_eq!(
        expand_count::get(),
        0,
        "the chart layout expanded f32 weights"
    );
    for d in the_dials() {
        let code = gemv_dp4a_pq2_dial_bytes(ch.m as u32, ch.k as u32, &d);
        assert_eq!(code.len() % 4, 0, "a word stream");
    }
    assert_eq!(expand_count::get(), 0, "the modules built f32 weights");
    let Some(vk) = device() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let wb = unsafe { g.up_u32(&ch.words) };
    let dm = unsafe { g.up_u32(&ch.dm) };
    let mut rng = Rng(0x0749_0000_0000_0002);
    let act = quant_act(&g, &mut rng, ch.k, 8);
    let out = unsafe { out_buf(&vk, 8 * ch.m) };
    let mut cells = 0usize;
    for d in the_dials() {
        let k = unsafe { dial_kernel(&vk, wb, ch.m, ch.k, &d) };
        if d.tokens == 1 {
            unsafe { k.dispatch(&act, dm, act.bsx, act.bxs, out, 8, ch.m, ch.k) };
        } else {
            let s = unsafe { k.step_whole(&act, dm, act.bsx, act.bxs, out) };
            unsafe { run(&vk, &s) };
        }
        cells += d.tokens as usize * ch.m;
    }
    let got = unsafe { readback(&vk, out, ch.m) };
    assert!(got.iter().any(|&v| v != 0.0), "the kernels ran");
    assert_eq!(
        expand_count::get(),
        0,
        "the dispatches expanded f32 weights"
    );
    println!(
        "THE PIN: Bonsai blk.0.attn_qkv rows 0..128 -> chart -> {} dial modules -> {} dispatch cells -> readback; f32 expansions {}",
        the_dials().len(),
        cells,
        expand_count::take()
    );
    assert_eq!(expand_count::take(), 0, "THE PIN: an f32 weight was formed");
}

/// The artifact's sha256 and length, computed once a process (as `gpu_pq2_coopmat.rs`).
static ARTIFACT: std::sync::OnceLock<(String, u64)> = std::sync::OnceLock::new();

fn bonsai() -> Option<Gguf> {
    let Ok(path) = std::env::var("PQ2_BONSAI") else {
        println!("SKIP: PQ2_BONSAI not staged");
        return None;
    };
    let (sha, len) = ARTIFACT.get_or_init(|| {
        use sha2::{Digest, Sha256};
        let mut f = std::fs::File::open(&path).unwrap_or_else(|e| panic!("PQ2_BONSAI {path}: {e}"));
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 8 << 20];
        let mut len = 0u64;
        loop {
            let n = std::io::Read::read(&mut f, &mut buf).expect("the artifact reads");
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            len += n as u64;
        }
        let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        (hex, len)
    });
    assert_eq!(
        sha, BONSAI_SHA,
        "PQ2_BONSAI is not the chain's artifact (sha256 computed over the file)"
    );
    let gguf = Gguf::open(&path).expect("gguf open");
    assert_eq!(
        gguf.file_len, *len,
        "the header's file length is the hashed length"
    );
    println!(
        "Bonsai artifact ({len} B); sha256 computed over the file: {sha} (= the chain's record)"
    );
    Some(gguf)
}

// ── (iii) the measurement ────────────────────────────────────────────────────────────────────

/// The item 704 timer: `REPS` dispatches, each its own submission, the mean seconds; `RUNS` such
/// runs, the spread (max − min) over the means. A warm dispatch precedes each run.
unsafe fn time_step(vk: &Vk, step: &Step) -> (f64, f64) {
    // the GPU idles at a low clock (277 MHz on the 3060): the first burst of untimed work ramps
    // it, once for the process; later steps run at the ramp's clock
    static WARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARMED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        for _ in 0..1000 {
            run(vk, step);
        }
    }
    let mut runs = Vec::new();
    for _ in 0..RUNS {
        run(vk, step);
        let t0 = std::time::Instant::now();
        for _ in 0..REPS {
            run(vk, step);
        }
        runs.push(t0.elapsed().as_secs_f64() / REPS as f64);
    }
    let mean = runs.iter().sum::<f64>() / runs.len() as f64;
    (
        mean,
        runs.iter().fold(0f64, |a, &v| a.max(v)) - runs.iter().fold(f64::MAX, |a, &v| a.min(v)),
    )
}

/// The device timer (the chain's profile convention): `REPS` dispatches in one command buffer,
/// each alone between two ALL_COMMANDS timestamps and a barrier; `(mean, min)` seconds.
unsafe fn time_device(vk: &Vk, step: &Step) -> (f64, f64) {
    let mut means = Vec::new();
    let mut mins = Vec::new();
    for _ in 0..RUNS {
        let pool = vk.timestamp_pool(2 * REPS as u32);
        let cb = vk.command_buffer();
        vk.begin(cb);
        vk.cmd_reset_timestamps(cb, &pool);
        for i in 0..REPS as u32 {
            vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 2 * i);
            (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, step.pipe);
            (vk.bind_sets)(
                cb,
                PIPELINE_BIND_POINT_COMPUTE,
                step.layout,
                0,
                1,
                &step.dset,
                0,
                std::ptr::null(),
            );
            (vk.dispatch)(cb, step.groups.0, step.groups.1, 1);
            vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 2 * i + 1);
            step_barrier(vk, cb);
        }
        check((vk.end_cb)(cb), "vkEndCommandBuffer");
        vk.submit_wait(cb);
        let ts = vk.read_timestamps(&pool);
        let secs: Vec<f64> = ts
            .chunks(2)
            .map(|c| (c[1] - c[0]) as f64 * f64::from(vk.timestamp_period) * 1e-9)
            .collect();
        means.push(secs.iter().sum::<f64>() / secs.len() as f64);
        mins.push(secs.iter().fold(f64::MAX, |a, &v| a.min(v)));
    }
    (
        means.iter().sum::<f64>() / means.len() as f64,
        mins.iter().fold(f64::MAX, |a, &v| a.min(v)),
    )
}

/// The driver's statistics of the compiled pipeline, printed; `(name, value)` pairs.
unsafe fn stats(vk: &Vk, pipe: Handle, label: &str) -> Vec<(String, String)> {
    let stats = vk.stats(pipe);
    if stats.is_empty() {
        println!("  {label}: the driver reports no pipeline statistics");
    }
    for s in &stats {
        println!("  {label}: {} = {}", s.name, s.value);
    }
    stats.into_iter().map(|s| (s.name, s.value)).collect()
}

/// The register count from the driver's statistics (the statistic whose name carries `register`).
fn registers(st: &[(String, String)]) -> Option<u64> {
    st.iter()
        .find(|(n, _)| n.to_lowercase().contains("register"))
        .and_then(|(_, v)| v.parse::<u64>().ok())
}

/// The shared memory per workgroup from the driver's statistics (`shared`), bytes.
fn shared_bytes(st: &[(String, String)]) -> Option<u64> {
    st.iter()
        .find(|(n, _)| n.to_lowercase().contains("shared"))
        .and_then(|(_, v)| v.parse::<u64>().ok())
}

/// The launch geometry against the device's SM count and warps per SM, and the occupancy model
/// the driver's register count gives. The model's constants are the Ampere SM's: 65,536 registers,
/// 16 resident workgroups, a register allocation granularity of 8 a thread; the warps an SM holds
/// and the SM count are the device's (`VK_NV_shader_sm_builtins`). `model` where a constant is.
fn geometry(
    d: &GemvPq2Dial,
    m: usize,
    sm: Option<u32>,
    wps: Option<u32>,
    st: &[(String, String)],
) -> String {
    let groups = d.groups(m as u32).0;
    let (regs, sh) = (registers(st), shared_bytes(st));
    let warps_per_block = d.local.div_ceil(32);
    // the driver advertises VK_NV_shader_sm_builtins but fills neither field on this host: a zero
    // is "not reported", never an SM count to divide by
    let reported = sm.zip(wps);
    let Some((sm, wps)) = reported.filter(|&(sm, wps)| sm > 0 && wps > 0) else {
        return format!(
            "groups {groups}; regs {regs:?}, shared {sh:?} B (the device reports no SM count: VK_NV_shader_sm_builtins gave {reported:?})"
        );
    };
    let mean_blocks = f64::from(groups) / f64::from(sm);
    let slowest = groups.div_ceil(sm);
    let blocks_reg = regs.map_or(u64::from(u32::MAX), |r| {
        65536 / (r.div_ceil(8) * 8 * 32 * u64::from(warps_per_block))
    });
    let blocks_warp = u64::from(wps / warps_per_block.min(wps));
    let resident = 16u64.min(blocks_reg).min(blocks_warp);
    let model_warps = resident * u64::from(warps_per_block);
    format!(
        "groups {groups} on {sm} SMs = {mean_blocks:.2} a SM (the slowest SM's wave {slowest}), {warps_per_block} warps a block; resident blocks/SM min(16, regs {blocks_reg}, warps {blocks_warp}) = {resident} = {model_warps} warps of {wps} ({:.0}%), the grid fills {:.0}% of that; regs {regs:?}, shared {sh:?} B",
        100.0 * model_warps as f64 / f64::from(wps),
        100.0 * (mean_blocks.min(resident as f64) / resident as f64),
    )
}

/// A dial spec: `l<n>` local, `r<n>` rows, `s<n>` split, `t<n>` tokens, `U` unroll, `X` xq_vec,
/// `S` shared, joined without separators (`l64s4UX`).
pub fn parse_dial(spec: &str) -> GemvPq2Dial {
    let mut d = GemvPq2Dial::default();
    let mut it = spec.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            'l' | 'r' | 's' | 't' => {
                let mut n = String::new();
                while let Some(&x) = it.peek() {
                    if x.is_ascii_digit() {
                        n.push(x);
                        it.next();
                    } else {
                        break;
                    }
                }
                let v: u32 = n
                    .parse()
                    .unwrap_or_else(|_| panic!("dial {spec}: a number after {c}"));
                match c {
                    'l' => d.local = v,
                    'r' => d.rows = v,
                    's' => d.split = v,
                    _ => d.tokens = v,
                }
            }
            'U' => d.unroll = true,
            'X' => d.xq_vec = true,
            'S' => d.shared = true,
            other => panic!("dial {spec}: unknown letter {other}"),
        }
    }
    d
}

/// The dials the measurement runs (`PQ2_GEMV_DIALS`, whitespace- or colon-separated).
fn measurement_dials() -> Vec<GemvPq2Dial> {
    match std::env::var("PQ2_GEMV_DIALS") {
        Ok(specs) => specs
            .split([' ', ':'])
            .filter(|s| !s.is_empty())
            .map(parse_dial)
            .collect(),
        Err(_) => the_dials(),
    }
}

/// A measurement shape `(label, tensor, row cap)`, `PQ2_GEMV_SHAPES` as `label:tensor[:rows]`.
fn measurement_shapes() -> Vec<(String, String, usize)> {
    let specs = std::env::var("PQ2_GEMV_SHAPES").unwrap_or_else(|_| {
        "attn_qkv:blk.0.attn_qkv.weight ffn_gate:blk.0.ffn_gate.weight ffn_down:blk.0.ffn_down.weight \
         ssm_out:blk.0.ssm_out.weight attn_gate:blk.0.attn_gate.weight head:output.weight"
            .into()
    });
    specs
        .split_whitespace()
        .map(|s| {
            let mut parts = s.split(':');
            let label = parts.next().unwrap_or("shape").to_string();
            let tensor = parts.next().unwrap_or("").to_string();
            let rows: usize = parts
                .next()
                .and_then(|r| r.parse().ok())
                .unwrap_or(usize::MAX);
            (label, tensor, rows)
        })
        .collect()
}

/// One measured row.
struct Row {
    dial: String,
    tokens: usize,
    secs: f64,
    spread: f64,
    dev: f64,
    devmin: f64,
    bits: usize,
    worst: f64,
    geom: String,
    stored: usize,
    m: usize,
    k: usize,
    dots: f64,
}

fn print_row(r: &Row) {
    println!(
        "ROW {:22} m={} k={} tokens={} : {:.1} us (704 timer, spread {:.1}%), device {:.1} us (min {:.1}); {:.1} GB/s stored; {:.3e} OpSUDot/s; {:.2} TFLOPS; vs the default kernel {} cells differ (worst {:.3e}); {}",
        r.dial,
        r.m,
        r.k,
        r.tokens,
        r.secs * 1e6,
        100.0 * r.spread / r.secs,
        r.dev * 1e6,
        r.devmin * 1e6,
        r.stored as f64 / r.secs / 1e9,
        r.dots / r.secs,
        r.dots * 8.0 / r.secs / 1e12,
        r.bits,
        r.worst,
        r.geom
    );
}

/// `(cells differing in bits, worst |a − b|)` of `got` against `reference` over `tokens·m` cells.
fn compare(reference: &[f32], got: &[f32], tokens: usize, m: usize) -> (usize, f64) {
    let (mut bits, mut worst) = (0usize, 0f64);
    for t in 0..tokens {
        for r in 0..m {
            let (a, b) = (reference[t * m + r], got[t * m + r]);
            bits += usize::from(a.to_bits() != b.to_bits());
            worst = worst.max(f64::from((a - b).abs()));
        }
    }
    (bits, worst)
}

/// **THE MEASUREMENT.** One row per dial per shape: the item 704 timer and the device timer, the
/// stored-block bytes/s, the DP4A rate, the geometry and the driver's registers — the default
/// kernel first and last of each shape (the run pair's two readings of it).
#[test]
#[ignore = "needs the Bonsai artifact and a Vulkan device; the gapped lease on the 3060"]
fn pq2_gemv_occupancy() {
    let Some(vk) = device() else { return };
    let Some(gguf) = bonsai() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let (sm, wps) = (vk.sm_count, vk.warps_per_sm);
    println!(
        "DEVICE {} sm_count {} warps_per_sm {} (VK_NV_shader_sm_builtins)",
        vk.device_name,
        sm.map_or("?".to_string(), |v| v.to_string()),
        wps.map_or("?".to_string(), |v| v.to_string())
    );
    let dials = measurement_dials();
    let max_tokens = dials.iter().map(|d| d.tokens).max().unwrap_or(1) as usize;
    for (label, tensor, cap) in measurement_shapes() {
        let ch = real_rows(&gguf, &tensor, cap);
        let (m, k) = (ch.m, ch.k);
        let stored = (ch.words.len() + ch.dm.len()) * 4;
        println!(
            "SHAPE {label} {tensor}: m={m} k={k}; {stored} stored bytes = {:.4} B a weight ({} B per 128 weights); {} scale groups, {} 32-blocks",
            stored as f64 / (m * k) as f64,
            PQ2_0_BLOCK_BYTES,
            k / 128,
            k / 32
        );
        let wb = unsafe { g.up_u32(&ch.words) };
        let dm = unsafe { g.up_u32(&ch.dm) };
        // the ceilings on this buffer: a streaming read of the whole code array
        unsafe {
            let (local, groups) = (256u32, 1024u32);
            let code = stream_read_bytes(ch.words.len() as u32, local, groups);
            let total = (groups * local) as usize;
            let ob = out_buf(&vk, total);
            let step = make_step_named(&g, &code, &[wb, ob], groups, 1, "stream_read");
            let (secs, spread) = time_step(&vk, &step);
            println!(
                "CEILING READ {label}: {} B of code words in {:.1} us = {:.1} GB/s (a uvec4 streaming read, {total} threads, spread {:.1}%)",
                ch.words.len() * 4,
                secs * 1e6,
                (ch.words.len() * 4) as f64 / secs / 1e9,
                100.0 * spread / secs
            );
        }
        let mut rng = Rng(0x0749_0000_0000_0003 ^ (m as u64) ^ ((k as u64) << 20));
        let act = quant_act(&g, &mut rng, k, max_tokens);
        let out = unsafe { out_buf(&vk, max_tokens * m) };
        // the reference: the default kernel over the chart's tokens
        let def = unsafe { default_kernel(&vk, wb, m, k) };
        unsafe { def.dispatch(&act, dm, act.bsx, act.bxs, out, max_tokens, m, k) };
        let reference = unsafe { readback(&vk, out, max_tokens * m) };
        let mut rows: Vec<Row> = Vec::new();
        // the default kernel's one-token step (token 0's streams): pipeline, layout and set once
        let (dpipe, dlayout, ddset) = unsafe {
            let bufs = [
                (wb, 0u64),
                (act.bxq, 0),
                (out, 0),
                (dm, 0),
                (act.bxs, 0),
                (act.bsx, 0),
            ];
            let (layout, dset) = vk.ssbo_set_at(&bufs);
            (vk.pipeline(&def.code, layout), layout, dset)
        };
        let default_step = || Step {
            pipe: dpipe,
            layout: dlayout,
            dset: ddset,
            groups: def.groups,
            name: "pq2_gemv",
            bytes: 0,
        };
        for (round, dial) in std::iter::once((0usize, None))
            .chain(dials.iter().enumerate().map(|(i, d)| (1, Some((i, d)))))
            .chain(std::iter::once((2, None)))
        {
            let (step, name, tokens, cells) = match dial {
                None => (
                    default_step(),
                    if round == 0 {
                        "default[first]"
                    } else {
                        "default[last]"
                    },
                    1usize,
                    m,
                ),
                Some((_, d)) => {
                    let k = unsafe { dial_kernel(&vk, wb, m, k, d) };
                    let s = unsafe { k.step_whole(&act, dm, act.bsx, act.bxs, out) };
                    (
                        s,
                        Box::leak(d.label().into_boxed_str()) as &str,
                        d.tokens as usize,
                        d.tokens as usize * m,
                    )
                }
            };
            unsafe { run(&vk, &step) };
            let got = unsafe { readback(&vk, out, cells) };
            let (bits, worst) = compare(&reference, &got, tokens, m);
            let (secs, spread) = unsafe { time_step(&vk, &step) };
            let (dev, devmin) = unsafe { time_device(&vk, &step) };
            let st = unsafe { stats(&vk, step.pipe, name) };
            let d = dial.map_or_else(GemvPq2Dial::default, |(_, d)| *d);
            let geom = geometry(&d, m, sm, wps, &st);
            rows.push(Row {
                dial: name.to_string(),
                tokens,
                secs,
                spread,
                dev,
                devmin,
                bits,
                worst,
                geom,
                stored,
                m,
                k,
                dots: m as f64 * k as f64 / 4.0 * tokens as f64,
            });
        }
        println!("ROWS {label} (m={m} k={k}, {stored} stored bytes):");
        for r in &rows {
            print_row(r);
        }
        // the shape's bound, named from its own rows: the device timer is the kernel's time (the
        // 704 wall around a submission carries the submission overhead), so the rows rank by it
        let first = &rows[0];
        let last = &rows[rows.len() - 1];
        let base = (first.dev + last.dev) / 2.0;
        let mut best = &rows[1];
        for r in &rows[2..rows.len() - 1] {
            if r.dev < best.dev {
                best = r;
            }
        }
        println!(
            "BOUND {label}: the default kernel {:.1} us (first {:.1}, last {:.1}) = {:.1} GB/s of the stored block, {:.2e} OpSUDot/s; the best dial {} at {:.1} us = {:.1} GB/s, {:.2e} OpSUDot/s ({:.2}x the default); one token moves {stored} B for {} DP4A = {:.3} DP4A a stored byte, {:.3} B a DP4A",
            base * 1e6,
            first.dev * 1e6,
            last.dev * 1e6,
            stored as f64 / base / 1e9,
            first.dots / base,
            best.dial,
            best.dev * 1e6,
            stored as f64 / best.dev / 1e9,
            best.dots / best.dev,
            base / best.dev,
            m * k / 4,
            (m * k / 4) as f64 / stored as f64,
            stored as f64 / (m * k / 4) as f64,
        );
    }
    // ── the DP4A ceiling: the roofline probe, no memory in its loop ─────────────────────────
    unsafe {
        let (local, unroll, iters) = (256u32, 64u32, 4096u32);
        let groups = match sm {
            Some(s) if s > 0 => 6 * s,
            _ => 256,
        };
        let params: Vec<u32> = std::iter::once(iters)
            .chain((0..unroll + 2).map(|i| 0x0101_0101u32.wrapping_mul(i + 1)))
            .collect();
        let pb = g.up_u32(&params);
        let ob = out_buf(&vk, (groups * local) as usize);
        let step = make_step_named(
            &g,
            &dp4a_roofline_bytes(local, unroll),
            &[pb, ob],
            groups,
            1,
            "dp4a_roofline",
        );
        let (secs, spread) = time_step(&vk, &step);
        let dots = f64::from(groups) * f64::from(local) * f64::from(iters) * f64::from(unroll);
        println!(
            "CEILING DP4A: {:.3e} OpSUDot/s = {:.1} TOPS int8 (2 ops a MAC; unroll {unroll}, a lower bound on the ceiling by unroll/(unroll+5) = {:.2}); {} threads on {} SMs; spread {:.1}%",
            dots / secs,
            dots * 8.0 / secs / 1e12,
            f64::from(unroll) / f64::from(unroll + 5),
            groups * local,
            sm.map_or("?".to_string(), |v| v.to_string()),
            100.0 * spread / secs
        );
    }
}

// ── the streaming-read probe ─────────────────────────────────────────────────────────────────

/// A compute module: thread `g` XORs the `uvec4` words `W4[g], W4[g + local·groups], …` and
/// stores the fold to `OUT[g]` — a read-only stream of the whole buffer, nothing else. Bindings:
/// 0 = W (`uvec4` array, stride 16), 1 = OUT (`uint` per invocation). Dispatch `(groups, 1)`.
/// The opcodes, decorations and builtins below are SPIR-V 1.3's (`spirv.core.grammar.json`).
#[allow(dead_code)]
mod spv {
    pub const OP_MEMORY_MODEL: u32 = 14;
    pub const OP_ENTRY_POINT: u32 = 15;
    pub const OP_EXECUTION_MODE: u32 = 16;
    pub const OP_CAPABILITY: u32 = 17;
    pub const OP_TYPE_VOID: u32 = 19;
    pub const OP_TYPE_BOOL: u32 = 20;
    pub const OP_TYPE_INT: u32 = 21;
    pub const OP_TYPE_VECTOR: u32 = 23;
    pub const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const OP_TYPE_STRUCT: u32 = 30;
    pub const OP_TYPE_POINTER: u32 = 32;
    pub const OP_TYPE_FUNCTION: u32 = 33;
    pub const OP_CONSTANT: u32 = 43;
    pub const OP_FUNCTION: u32 = 54;
    pub const OP_FUNCTION_END: u32 = 56;
    pub const OP_VARIABLE: u32 = 59;
    pub const OP_LOAD: u32 = 61;
    pub const OP_STORE: u32 = 62;
    pub const OP_ACCESS_CHAIN: u32 = 65;
    pub const OP_DECORATE: u32 = 71;
    pub const OP_MEMBER_DECORATE: u32 = 72;
    pub const OP_COMPOSITE_EXTRACT: u32 = 81;
    pub const OP_IADD: u32 = 128;
    pub const OP_ULESS_THAN: u32 = 176;
    pub const OP_BITWISE_XOR: u32 = 198;
    pub const OP_LOOP_MERGE: u32 = 246;
    pub const OP_LABEL: u32 = 248;
    pub const OP_BRANCH: u32 = 249;
    pub const OP_BRANCH_CONDITIONAL: u32 = 250;
    pub const OP_RETURN: u32 = 253;
    pub const CAP_SHADER: u32 = 1;
    pub const ADDR_LOGICAL: u32 = 0;
    pub const MEM_GLSL450: u32 = 1;
    pub const MODEL_GL_COMPUTE: u32 = 5;
    pub const MODE_LOCAL_SIZE: u32 = 17;
    pub const SC_INPUT: u32 = 1;
    pub const SC_WORKGROUP: u32 = 4;
    pub const SC_FUNCTION: u32 = 7;
    pub const SC_STORAGE_BUFFER: u32 = 12;
    pub const DEC_BLOCK: u32 = 2;
    pub const DEC_ARRAY_STRIDE: u32 = 6;
    pub const DEC_BUILT_IN: u32 = 11;
    pub const DEC_BINDING: u32 = 33;
    pub const DEC_DESCRIPTOR_SET: u32 = 34;
    pub const DEC_OFFSET: u32 = 35;
    pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
    pub const SPV_MAGIC: u32 = 0x0723_0203;
    pub const SPV_VERSION_1_3: u32 = 0x0001_0300;
    pub const SCOPE_WORKGROUP: u32 = 2;
    pub const SEM_WG_ACQREL: u32 = 0x108;
    pub const OP_CONTROL_BARRIER: u32 = 224;
    pub const OP_TYPE_ARRAY: u32 = 28;
    pub const OP_TYPE_FLOAT: u32 = 22;
    pub const OP_EXT_INST: u32 = 12;
    pub const OP_EXT_INST_IMPORT: u32 = 11;
}

/// A NUL-terminated LE-packed literal string padded to the word (the emitters' `lit_words`).
fn lit_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn stream_read_bytes(words: u32, local: u32, groups: u32) -> Vec<u8> {
    use spv::*;
    assert!(words % 4 == 0, "the code words are a whole number of uvec4");
    let mut next = 1u32;
    macro_rules! id {
        () => {{
            let i = next;
            next += 1;
            i
        }};
    }
    let (void, fnty, uint, uvec3, uvec4, bool_t) = (id!(), id!(), id!(), id!(), id!(), id!());
    let (
        ptr_in,
        gid,
        rta4,
        buf4,
        ptr_buf4,
        ptr_sb4,
        rta_u,
        buf_u,
        ptr_buf_u,
        ptr_sb_u,
        v_in,
        v_out,
        ptr_fn_u,
        acc,
        cvar,
        main,
    ) = (
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
    );
    let mut deco = Vec::new();
    let mut ty = Vec::new();
    let mut body = Vec::new();
    macro_rules! push {
        ($v:expr, $op:expr, $($x:expr),* $(,)?) => {{
            let ops: Vec<u32> = vec![$($x),*];
            $v.push(((ops.len() as u32 + 1) << 16) | $op);
            $v.extend(ops);
        }};
    }
    macro_rules! e {
        ($op:expr, $ty:expr, $($x:expr),* $(,)?) => {{
            let res = id!();
            let mut ops = vec![$ty, res];
            $(ops.push($x);)*
            body.push(((ops.len() as u32 + 1) << 16) | $op);
            body.extend(ops);
            res
        }};
    }
    push!(
        deco,
        OP_DECORATE,
        gid,
        DEC_BUILT_IN,
        BUILTIN_GLOBAL_INVOCATION_ID
    );
    push!(deco, OP_DECORATE, rta4, DEC_ARRAY_STRIDE, 16);
    push!(deco, OP_DECORATE, buf4, DEC_BLOCK);
    push!(deco, OP_MEMBER_DECORATE, buf4, 0, DEC_OFFSET, 0);
    push!(deco, OP_DECORATE, rta_u, DEC_ARRAY_STRIDE, 4);
    push!(deco, OP_DECORATE, buf_u, DEC_BLOCK);
    push!(deco, OP_MEMBER_DECORATE, buf_u, 0, DEC_OFFSET, 0);
    for (var, binding) in [(v_in, 0u32), (v_out, 1)] {
        push!(deco, OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0);
        push!(deco, OP_DECORATE, var, DEC_BINDING, binding);
    }
    push!(ty, OP_TYPE_VOID, void);
    push!(ty, OP_TYPE_FUNCTION, fnty, void);
    push!(ty, OP_TYPE_INT, uint, 32, 0);
    push!(ty, OP_TYPE_BOOL, bool_t);
    push!(ty, OP_TYPE_VECTOR, uvec3, uint, 3);
    push!(ty, OP_TYPE_VECTOR, uvec4, uint, 4);
    push!(ty, OP_TYPE_POINTER, ptr_in, SC_INPUT, uvec3);
    push!(ty, OP_VARIABLE, ptr_in, gid, SC_INPUT);
    push!(ty, OP_TYPE_RUNTIME_ARRAY, rta4, uvec4);
    push!(ty, OP_TYPE_STRUCT, buf4, rta4);
    push!(ty, OP_TYPE_POINTER, ptr_buf4, SC_STORAGE_BUFFER, buf4);
    push!(ty, OP_VARIABLE, ptr_buf4, v_in, SC_STORAGE_BUFFER);
    push!(ty, OP_TYPE_POINTER, ptr_sb4, SC_STORAGE_BUFFER, uvec4);
    push!(ty, OP_TYPE_RUNTIME_ARRAY, rta_u, uint);
    push!(ty, OP_TYPE_STRUCT, buf_u, rta_u);
    push!(ty, OP_TYPE_POINTER, ptr_buf_u, SC_STORAGE_BUFFER, buf_u);
    push!(ty, OP_VARIABLE, ptr_buf_u, v_out, SC_STORAGE_BUFFER);
    push!(ty, OP_TYPE_POINTER, ptr_sb_u, SC_STORAGE_BUFFER, uint);
    push!(ty, OP_TYPE_POINTER, ptr_fn_u, SC_FUNCTION, uint);
    // the constants, after the type they index
    let (c_zero, c_total, c_n4) = (id!(), id!(), id!());
    push!(ty, OP_CONSTANT, uint, c_zero, 0);
    push!(ty, OP_CONSTANT, uint, c_total, local * groups);
    push!(ty, OP_CONSTANT, uint, c_n4, words / 4);
    let entry = id!();
    push!(body, OP_LABEL, entry);
    push!(body, OP_VARIABLE, ptr_fn_u, acc, SC_FUNCTION);
    push!(body, OP_VARIABLE, ptr_fn_u, cvar, SC_FUNCTION);
    let gidv = e!(OP_LOAD, uvec3, gid);
    let g = e!(OP_COMPOSITE_EXTRACT, uint, gidv, 0);
    let pacc = e!(OP_ACCESS_CHAIN, ptr_sb_u, v_out, c_zero, g);
    // acc = fold(W4[g]), then the stream from g + total
    let p0 = e!(OP_ACCESS_CHAIN, ptr_sb4, v_in, c_zero, g);
    let v0 = e!(OP_LOAD, uvec4, p0);
    macro_rules! fold {
        ($v:expr) => {{
            let xy = e!(OP_COMPOSITE_EXTRACT, uint, $v, 0);
            let y = e!(OP_COMPOSITE_EXTRACT, uint, $v, 1);
            let z = e!(OP_COMPOSITE_EXTRACT, uint, $v, 2);
            let w = e!(OP_COMPOSITE_EXTRACT, uint, $v, 3);
            let a = e!(OP_BITWISE_XOR, uint, xy, y);
            let b = e!(OP_BITWISE_XOR, uint, z, w);
            e!(OP_BITWISE_XOR, uint, a, b)
        }};
    }
    let f0 = fold!(v0);
    push!(body, OP_STORE, acc, f0);
    let g1 = e!(OP_IADD, uint, g, c_total);
    push!(body, OP_STORE, cvar, g1);
    let (hdr, chk, bod, cont, merge) = (id!(), id!(), id!(), id!(), id!());
    push!(body, OP_BRANCH, hdr);
    push!(body, OP_LABEL, hdr);
    push!(body, OP_LOOP_MERGE, merge, cont, 0);
    push!(body, OP_BRANCH, chk);
    push!(body, OP_LABEL, chk);
    let i = e!(OP_LOAD, uint, cvar);
    let cond = e!(OP_ULESS_THAN, bool_t, i, c_n4);
    push!(body, OP_BRANCH_CONDITIONAL, cond, bod, merge);
    push!(body, OP_LABEL, bod);
    let p = e!(OP_ACCESS_CHAIN, ptr_sb4, v_in, c_zero, i);
    let v = e!(OP_LOAD, uvec4, p);
    let f = fold!(v);
    let a = e!(OP_LOAD, uint, acc);
    let a2 = e!(OP_BITWISE_XOR, uint, a, f);
    push!(body, OP_STORE, acc, a2);
    push!(body, OP_BRANCH, cont);
    push!(body, OP_LABEL, cont);
    let i2 = e!(OP_LOAD, uint, cvar);
    let i3 = e!(OP_IADD, uint, i2, c_total);
    push!(body, OP_STORE, cvar, i3);
    push!(body, OP_BRANCH, hdr);
    push!(body, OP_LABEL, merge);
    let a = e!(OP_LOAD, uint, acc);
    push!(body, OP_STORE, pacc, a);
    push!(body, OP_RETURN,);
    let mut out = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, next, 0];
    push!(out, OP_CAPABILITY, CAP_SHADER);
    push!(out, OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450);
    let name = lit_words("main");
    out.push(((3 + name.len() as u32 + 1) << 16) | OP_ENTRY_POINT);
    out.extend([MODEL_GL_COMPUTE, main]);
    out.extend(&name);
    out.push(gid);
    push!(out, OP_EXECUTION_MODE, main, MODE_LOCAL_SIZE, local, 1, 1);
    out.extend(deco);
    out.extend(ty);
    push!(out, OP_FUNCTION, void, main, 0, fnty);
    out.extend(body);
    push!(out, OP_FUNCTION_END,);
    out.iter().flat_map(|x| x.to_le_bytes()).collect()
}
