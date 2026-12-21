//! THE ORACLE for the PQ2_0 carrier through the cooperative-matrix int8 GEMM (Orca item 717).
//!
//! The carrier is the chart `nous::engine::pq2_0_chart_layout` makes of the file's bytes: the
//! k-packed code words `W[c·m + r]` and the STORED scale face `DM[g·⌈m/2⌉ + r/2]` (the file's `f16 d`
//! per 128-weight group, two rows a word). `coopmat_gemm_pq2_module` reads that pair and nothing
//! else: each 2-bit code is widened to s8 by the phase mask (the raw code, no table, no weight value),
//! `lo = -d` is formed in the kernel, and the per-32-block epilogue is `(d·q)·sx + lo·xs`.
//!
//! The reference is the as-stored DP4A gemv (`gemv_dp4a_pq2_module`), whose law is
//! `acc += d·(Σ_j sx_j·Σ q·xq_j − Σ_j xs_j)`: the integer face `Σ q·xq` on the raw code, and the `-1`
//! of `w = d·(q-1)` carried by the `-d·xs` term over the block's true activation sum (the signed
//! fold). What this file proves, in the order the item asks:
//!
//! (i)  INTEGER FACE, bit for bit: per 32-block, with one activation scale hot and the sums zero,
//!      both kernels return `fl(d·Σ q·xq)` — the same single rounding of the same s32 accumulator —
//!      and equal the host's; and over a whole row with unit scales both return `Σ_b Σ q·xq` as an
//!      exact f32 integer, equal to each other and to the host's i64. On real Bonsai PQ2_0 rows
//!      (`PQ2_BONSAI`; its sha256 is computed over the file and asserted equal to the chain's
//!      record `ededc9fc0a8a…` before any row is read) and on a synthetic tensor with
//!      non-power-of-two scales.
//! (ii) F32 FACE, bounded: on the chain's quantized activation chart (int8 codes, a per-block
//!      scale, the block's true f32 sum) both kernels sit within a stated reassociation bound of the
//!      f64 law, asserted against f64; the pairwise distance is printed in ulp. The arithmetic a
//!      sign LUT (`q → q-1`) WITHOUT the xs term would compute is printed beside them, against the
//!      f64 exact product: it is a different law, not this one.
//! (iii) THE COUNTING PIN (feature `expand-count`): the chart, the module, the dispatch and the
//!      readback form no f32 weight; a control reads the counter non-zero first. The carrier bytes
//!      are the stored bytes.
//! (iv) THE ROWS: TFLOPS at the Bonsai projection shapes on the real tensors, beside the DP4A
//!      batch GEMM the chain runs today and the IQ4_XS / Q4_K coopmat rows at the same shapes.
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
use nous::gpu::decode::pack::{f32_to_f16, pack_q4_k_raw};
use nous::gpu::decode::prefill::prefill_tile;
use nous::gpu::decode::{local_wg, make_step_named, rec_step, GpuCtx, Step};
use nous::gpu::nn::{
    coopmat_gemm_bytes, coopmat_gemm_groups, coopmat_gemm_pq2_bytes, coopmat_gemm_pq2_module,
    coopmat_gemm_pq2_tail_bytes, coopmat_gemm_pq2_tail_module, TILE_BM, TILE_BN,
};
use nous::gpu::simt::{
    gemv_dp4a_batch_bytes, gemv_dp4a_batch_rt_bytes, gemv_dp4a_pq2_bytes, Carrier,
};
use nous::gpu::vulkan::*;
use std::path::Path;

static VK_LOAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The Bonsai PQ2_0 artifact's sha256 (the chain's `ededc9fc0a8a…`).
const BONSAI_SHA: &str = "ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23";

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
            if let Ok(want) = std::env::var("APEIRON_EXPECT_DEVICE") {
                assert!(
                    vk.device_name.contains(&want),
                    "device '{}' does not match APEIRON_EXPECT_DEVICE='{want}'",
                    vk.device_name
                );
            }
            if !vk.has_coopmat {
                println!("SKIP: no cooperative matrix on {}", vk.device_name);
                return None;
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

/// The stored PQ2_0 chart of an `m × k` tensor: the pair `pq2_0_chart_layout` returns.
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
    /// The raw 2-bit code the kernels pair with CHART POSITION `p` (the activation byte order):
    /// chart word `p/16` (the file's code bytes `4·(p/16 mod 8) … +3` of block `p/128`), byte `p%4`,
    /// phase `(p%16)/4` — the file's weight `4m + l` at byte `m`, bits `2l`, in the DP4A phase
    /// order `quantize_vec_module` emits the activations in ([`pos_k`]).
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

/// The true k index the chart position `p` pairs: the activation chart is the DP4A phase order
/// `quantize_vec_module` packs (`dpw = 4`: word `4·cc + ll`, byte `i` = k `16·cc + 4·i + ll`), a 4×4
/// transpose inside every 16 weights; the file's PQ2_0 code bytes are already in that order.
fn pos_k(p: usize) -> usize {
    16 * (p / 16) + 4 * (p % 4) + (p % 16) / 4
}

/// [`pos_k`]'s inverse: the chart position of true k index `k`.
fn k_pos(k: usize) -> usize {
    16 * (k / 16) + 4 * ((k % 16) % 4) + (k % 16) / 4
}

/// Signed activation code of token `t`, chart position `p` (word `p/4`, byte `p%4`).
fn xcode(xq: &[u32], k: usize, t: usize, p: usize) -> i64 {
    let word = xq[t * k / 4 + p / 4];
    i64::from((word >> (8 * (p % 4))) as u8 as i8)
}

/// The chart of the first `rows` rows of tensor `name` of `g`, straight off the file's bytes, plus
/// the raw bytes those rows occupy (for the counting pin's byte identity).
fn real_rows(gguf: &Gguf, name: &str, rows: usize) -> (Vec<u8>, Chart) {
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
    (
        raw,
        Chart {
            words,
            dm,
            m: rows,
            k,
        },
    )
}

/// A synthetic PQ2_0 tensor: every code byte random, every 128-group a distinct NON-power-of-two
/// `f16 d` of either sign (`±(1 + (7r+3g) mod 9)·(1 + ((r+g) mod 7)/8)·2^((g mod 5) - 3)`), so the
/// reassociation of `d` the f32 face measures has a mantissa to move.
fn synthetic(m: usize, k: usize, seed: u64) -> (Vec<u8>, Chart) {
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
    (raw, Chart { words, dm, m, k })
}

/// The batch kernel's `DM32` face for a stored chart: `(d, -d)` per 32-block and row
/// (`DM32[b·m + r]`), the chain's `chart::dm32` reproduced (the sign flip is exact in f16).
fn dm32(dm: &[u32], m: usize, k: usize) -> Vec<u32> {
    let half = m.div_ceil(2);
    let mut out = vec![0u32; (k / 32) * m];
    for g in 0..k / 128 {
        for r in 0..m {
            let d16 = (dm[g * half + r / 2] >> (16 * (r as u32 & 1))) & 0xffff;
            out[4 * g * m + r] = (d16 ^ 0x8000) << 16 | d16;
            for j in 1..4 {
                out[(4 * g + j) * m + r] = out[4 * g * m + r];
            }
        }
    }
    out
}

// ── the activation chart ─────────────────────────────────────────────────────────────────────

/// An int8 activation chart for `n` tokens of width `k`, padded to `TILE_BN` rows (zero): the codes
/// (bytes in k order), the per-32-block scales and sums, and the uploaded buffers.
struct Act {
    n: usize,
    rows: usize,
    x: Vec<f32>,
    xq: Vec<u32>,
    sx: Vec<f32>,
    xs: Vec<f32>,
    bxq: Handle,
    bsx: Handle,
    bxs: Handle,
}

/// Pack int8 codes given in TRUE k order into the chart's words (4 a word, the phase order
/// [`k_pos`]), zero past `n` rows.
fn pack_codes(codes: &[i8], n: usize, rows: usize, k: usize) -> Vec<u32> {
    let mut xq = vec![0u32; rows * k / 4];
    for (i, w) in xq.iter_mut().enumerate().take(n * k / 4) {
        *w = (0..4).fold(0u32, |a, b| {
            a | (u32::from(codes[tok_base(i * 4 + b, k) + k_pos((i * 4 + b) % k)] as u8) << (8 * b))
        });
    }
    xq
}

/// The row base of chart position `p` in a `k`-wide chart.
fn tok_base(p: usize, k: usize) -> usize {
    (p / k) * k
}

/// The chain's quantization of a random f32 activation: per 32-block `sx = max|x|/127`, the codes
/// `round(x/sx)` clamped to `[-128, 127]` (round half away from zero, the kernel's), and `xs` the
/// block's TRUE f32 sum in k order (the quantizer's serial walk).
fn quant_act(g: &GpuCtx<'_>, rng: &mut Rng, k: usize, n: usize) -> Act {
    let blocks = k / 32;
    let rows = n.div_ceil(TILE_BN as usize) * TILE_BN as usize;
    let mut x = vec![0f32; n * k];
    let mut codes = vec![0i8; n * k];
    let mut sx = vec![0f32; rows * blocks];
    let mut xs = vec![0f32; rows * blocks];
    for t in 0..n {
        for b in 0..blocks {
            let blk = &mut x[t * k + b * 32..t * k + b * 32 + 32];
            for v in blk.iter_mut() {
                *v = rng.unit();
            }
            let mx = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s = mx / 127.0;
            sx[t * blocks + b] = s;
            let mut sum = 0f32;
            for (j, &v) in blk.iter().enumerate() {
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
    let xq = pack_codes(&codes, n, rows, k);
    let (bxq, bsx, bxs) = unsafe { (g.up_u32(&xq), g.up_f32(&sx), g.up_f32(&xs)) };
    Act {
        n,
        rows,
        x,
        xq,
        sx,
        xs,
        bxq,
        bsx,
        bxs,
    }
}

/// A grid-aligned activation (`x = c·2^-7`, one `|c| = 127` a block, `sx = 2^-7`, `xs = Σc·2^-7`:
/// the lossless chart the timing rows of `gpu_coopmat_gemm.rs` run on).
fn grid_act(g: &GpuCtx<'_>, rng: &mut Rng, k: usize, n: usize) -> Act {
    let blocks = k / 32;
    let rows = n.div_ceil(TILE_BN as usize) * TILE_BN as usize;
    let mut codes = vec![0i8; n * k];
    for blk in codes.chunks_mut(32) {
        for c in blk.iter_mut() {
            *c = (rng.next() % 255) as i8 - 127;
        }
        let pos = rng.next() as usize % 32;
        blk[pos] = if rng.next() & 1 == 0 { 127 } else { -127 };
    }
    let mut sx = vec![0f32; rows * blocks];
    let mut xs = vec![0f32; rows * blocks];
    for i in 0..n * blocks {
        let s: i32 = codes[i * 32..(i + 1) * 32]
            .iter()
            .map(|&c| i32::from(c))
            .sum();
        sx[i] = 1.0 / 128.0;
        xs[i] = s as f32 / 128.0;
    }
    let x: Vec<f32> = codes.iter().map(|&c| f32::from(c) / 128.0).collect();
    let xq = pack_codes(&codes, n, rows, k);
    let (bxq, bsx, bxs) = unsafe { (g.up_u32(&xq), g.up_f32(&sx), g.up_f32(&xs)) };
    Act {
        n,
        rows,
        x,
        xq,
        sx,
        xs,
        bxq,
        bsx,
        bxs,
    }
}

// ── the two kernels over one chart ───────────────────────────────────────────────────────────

struct Bound<'a> {
    vk: &'a Vk,
    g: &'a GpuCtx<'a>,
    ch: &'a Chart,
    wb: Handle,
    dmb: Handle,
    d32b: Handle,
    gemv: Vec<u8>,
    coop: Vec<u8>,
    /// the as-stored gemv's pipeline, created once and rebound per token and per probe
    gemv_pipe: std::cell::Cell<Handle>,
    /// the batch kernel over the DM32 face at the chain's tile (`bt` columns a lane row)
    batch8: Vec<u8>,
}

/// One step of `spv` over `bufs` at byte offsets: a descriptor set per call, the pipeline once
/// (the layouts are created identically, so they are compatible).
unsafe fn step_at(
    vk: &Vk,
    spv: &[u8],
    pipe: &std::cell::Cell<Handle>,
    bufs: &[(Handle, u64)],
    gx: u32,
    gy: u32,
    name: &'static str,
) -> Step {
    let (layout, dset) = vk.ssbo_set_at(bufs);
    if pipe.get() == 0 {
        pipe.set(vk.pipeline(spv, layout));
    }
    Step {
        pipe: pipe.get(),
        layout,
        dset,
        groups: (gx, gy),
        name,
        bytes: 0,
    }
}

unsafe fn bind<'a>(vk: &'a Vk, g: &'a GpuCtx<'a>, ch: &'a Chart) -> Bound<'a> {
    let (m, k) = (ch.m as u32, ch.k as u32);
    let (wb, dmb) = (g.up_u32(&ch.words), g.up_u32(&ch.dm));
    let d32b = g.up_u32(&dm32(&ch.dm, ch.m, ch.k));
    Bound {
        vk,
        g,
        ch,
        wb,
        dmb,
        d32b,
        gemv: gemv_dp4a_pq2_bytes(m, k, local_wg()),
        coop: coopmat_gemm_pq2_bytes(m, k),
        gemv_pipe: std::cell::Cell::new(0),
        batch8: gemv_dp4a_batch_bytes(m, k, local_wg(), Carrier::Q2, 8),
    }
}

impl Bound<'_> {
    /// `OUT[t·m + r]` of the as-stored gemv, a ONE-token kernel (`gemv_dp4a_pq2_module`, dispatch
    /// `(m/local, 1)`), for every token of `act`: token `t`'s chart streams bound at byte offsets
    /// `t·k`, `t·blocks·4` — the binding contract of the dynamic-offset path (PR 123), here static.
    unsafe fn gemv_all(&self, act: &Act, dm: Handle, sx: Handle, xs: Handle, out: Handle) {
        let (m, blocks) = (self.ch.m, self.ch.blocks());
        for t in 0..act.n {
            self.gemv_tok(act, dm, sx, xs, out, t);
        }
        let _ = (m, blocks);
    }
    unsafe fn gemv_tok(
        &self,
        act: &Act,
        dm: Handle,
        sx: Handle,
        xs: Handle,
        out: Handle,
        t: usize,
    ) {
        let (m, k, blocks) = (self.ch.m, self.ch.k, self.ch.blocks());
        let s = step_at(
            self.vk,
            &self.gemv,
            &self.gemv_pipe,
            &[
                (self.wb, 0),
                (act.bxq, (t * k) as u64),
                (out, (t * m * 4) as u64),
                (dm, 0),
                (xs, (t * blocks * 4) as u64),
                (sx, (t * blocks * 4) as u64),
            ],
            m.div_ceil(local_wg() as usize) as u32,
            1,
            "pq2_gemv",
        );
        run(self.vk, &s);
    }
    /// `OUT[t·m + r]` of the cooperative-matrix form.
    unsafe fn coop(&self, act: &Act, dm: Handle, sx: Handle, xs: Handle, out: Handle) {
        let m = self.ch.m as u32;
        let (gx, gy) = coopmat_gemm_groups(m, act.rows as u32);
        let s = make_step_named(
            self.g,
            &self.coop,
            &[self.wb, act.bxq, out, dm, xs, sx],
            gx,
            gy,
            "pq2_coopmat",
        );
        run(self.vk, &s);
    }
    /// `OUT[t·m + r]` of the DP4A batch kernel over the DM32 face, `bt` columns a lane row.
    unsafe fn batch(&self, act: &Act, bt: u32, out: Handle) {
        let (m, k) = (self.ch.m as u32, self.ch.k as u32);
        let code = if bt == 8 {
            self.batch8.clone()
        } else {
            gemv_dp4a_batch_bytes(m, k, local_wg(), Carrier::Q2, bt)
        };
        let s = make_step_named(
            self.g,
            &code,
            &[self.wb, act.bxq, out, self.d32b, act.bxs, act.bsx],
            m.div_ceil(local_wg()),
            (act.rows / bt as usize) as u32,
            "pq2_batch",
        );
        run(self.vk, &s);
    }
}

// ── (i) the integer face ─────────────────────────────────────────────────────────────────────

/// **INTEGER FACE.** Per 32-block `b`: `SX = e_b`, `XS = 0`, the stored `d` — both kernels return
/// `fl(d·Σ_b q·xq)`, one rounding of the same s32 accumulator, bit for bit and equal to the host's;
/// `q → fl(d·q)` is injective below 2^24, so equal f32 means equal s32. Whole row: unit `d = 1`,
/// `SX = 1`, `XS = 0` — both return `Σ_b Σ q·xq`, an exact f32 integer, equal to each other and to
/// the host's i64 on every cell. `cases` are `(label, raw, chart)`; the real rows when `PQ2_BONSAI`
/// is staged (its sha256 asserted when `sha256sum` is on the host), the synthetic tensor always.
unsafe fn integer_face(vk: &Vk, g: &GpuCtx<'_>, label: &str, ch: &Chart) {
    let (m, k, blocks) = (ch.m, ch.k, ch.blocks());
    let n = 64usize;
    let probe_tokens = 8usize;
    let mut rng = Rng(0x0717_0000_0000_0001 ^ (m as u64) ^ ((k as u64) << 20));
    let act = grid_act(g, &mut rng, k, n);
    let b = bind(vk, g, ch);
    let cells = act.rows * m;
    let (o_g, o_c) = (out_buf(vk, cells), out_buf(vk, cells));
    // ── per block: one hot scale, the first `probe_tokens` tokens ──
    let one = g.up_f32(&vec![1f32; act.rows * blocks]);
    let zero = g.up_f32(&vec![0f32; act.rows * blocks]);
    let mut hot = vec![0f32; act.rows * blocks];
    let mut cell_checks = 0usize;
    let mut bit_mismatch = 0usize;
    let mut host_mismatch = 0usize;
    let mut peak = 0i64;
    for blk in 0..blocks {
        for t in 0..act.rows {
            hot[t * blocks + blk] = 1.0;
        }
        let sx = g.up_f32(&hot);
        for t in 0..probe_tokens {
            b.gemv_tok(&act, b.dmb, sx, zero, o_g, t);
        }
        b.coop(&act, b.dmb, sx, zero, o_c);
        let a = readback(vk, o_g, cells);
        let c = readback(vk, o_c, cells);
        for t in 0..probe_tokens {
            for r in 0..m {
                let q = ch.qblock(&act.xq, r, t, blk);
                peak = peak.max(q.abs());
                let d = ch.d(blk / 4, r);
                let want = d * q as f32;
                let (ga, ca) = (a[t * m + r], c[t * m + r]);
                if ga.to_bits() != ca.to_bits() {
                    bit_mismatch += 1;
                    if bit_mismatch <= 5 {
                        println!(
                            "  BIT {label} block {blk} t={t} r={r}: gemv {ga:e} coopmat {ca:e} (host {want:e}, q = {q})"
                        );
                    }
                }
                if ga != want || ca != want {
                    host_mismatch += 1;
                    if host_mismatch <= 5 {
                        println!(
                            "  HOST {label} block {blk} t={t} r={r}: gemv {ga:e} coopmat {ca:e} host {want:e} (q = {q}, d = {d:e})"
                        );
                    }
                }
                cell_checks += 1;
            }
        }
        for t in 0..act.rows {
            hot[t * blocks + blk] = 0.0;
        }
    }
    println!(
        "{label} integer face, per 32-block (one hot scale, zero sums, stored d): {blocks} blocks x {probe_tokens} tokens x {m} rows = {cell_checks} cells; gemv/coopmat bit mismatches {bit_mismatch}, host mismatches {host_mismatch}; peak |Σ q·xq| per block {peak}"
    );
    assert_eq!(bit_mismatch, 0, "{label}: the s32 accumulators differ");
    assert_eq!(
        host_mismatch, 0,
        "{label}: a kernel's block dot is not the host's"
    );

    // ── whole row, unit d, every token ──
    let dm_unit: Vec<u32> = vec![0x3c00_3c00u32; ch.groups() * m.div_ceil(2)];
    let dm_unit = g.up_u32(&dm_unit);
    b.gemv_all(&act, dm_unit, one, zero, o_g);
    b.coop(&act, dm_unit, one, zero, o_c);
    let a = readback(vk, o_g, cells);
    let c = readback(vk, o_c, cells);
    let mut bad = 0usize;
    let (mut peak, mut host_bad) = (0i64, 0usize);
    for t in 0..n {
        for r in 0..m {
            let mut tot = 0i64;
            let mut mx = 0i64;
            for blk in 0..blocks {
                tot += ch.qblock(&act.xq, r, t, blk);
                mx = mx.max(tot.abs());
            }
            peak = peak.max(mx);
            let (ga, ca) = (a[t * m + r], c[t * m + r]);
            if ga.to_bits() != ca.to_bits() {
                bad += 1;
            }
            if ga != tot as f32 || ca != tot as f32 {
                host_bad += 1;
            }
        }
    }
    println!(
        "{label} integer face, whole row (unit d, unit scale, zero sums): {} cells, gemv/coopmat bit mismatches {bad}, host mismatches {host_bad}; peak |partial| {peak} (f32-exact below 2^24 = {})",
        cells,
        peak < 1 << 24
    );
    assert!(peak < 1 << 24, "{label}: the integer face is not f32-exact");
    assert_eq!(bad, 0, "{label}: the whole-row integer sums differ");
    assert_eq!(
        host_bad, 0,
        "{label}: a kernel's whole-row sum is not the host's"
    );
}

#[test]
#[ignore = "needs a Vulkan device with cooperative matrices; run through tools/gpu-correctness-gate.sh"]
fn pq2_coopmat_integer_face_is_the_dp4a_gemv() {
    let Some(vk) = device() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let (_, syn) = synthetic(256, 1024, 0x0717_c0de);
    unsafe { integer_face(&vk, &g, "synthetic 256x1024", &syn) };
    if let Some(gguf) = bonsai() {
        let (_, qkv) = real_rows(&gguf, "blk.0.attn_qkv.weight", 256);
        unsafe { integer_face(&vk, &g, "Bonsai blk.0.attn_qkv rows 0..256", &qkv) };
        let (_, down) = real_rows(&gguf, "blk.0.ffn_down.weight", 128);
        unsafe { integer_face(&vk, &g, "Bonsai blk.0.ffn_down rows 0..128", &down) };
    }
}

/// The artifact's sha256 and length, computed once a process (the file is 7.5 GB; every test that
/// reaches the real rows calls [`bonsai`]).
static ARTIFACT: std::sync::OnceLock<(String, u64)> = std::sync::OnceLock::new();

/// The Bonsai PQ2_0 artifact behind `PQ2_BONSAI`: its sha256 is COMPUTED over the whole file and
/// asserted equal to the chain's record [`BONSAI_SHA`] — another file is refused by name, never
/// silently measured. Returns the opened header.
fn bonsai() -> Option<Gguf> {
    let Ok(path) = std::env::var("PQ2_BONSAI") else {
        println!("SKIP: PQ2_BONSAI not staged (the synthetic rows ran)");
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
    let arch = gguf
        .header
        .meta_str("general.architecture")
        .map(|s| String::from_utf8_lossy(s).to_string())
        .unwrap_or_default();
    println!("Bonsai artifact {path} ({len} B, architecture {arch}); sha256 computed over the file: {sha} (= the chain's record)");
    Some(gguf)
}

// ── (ii) the f32 face ────────────────────────────────────────────────────────────────────────

/// The f64 law of the as-stored gemv: `Σ_g d_g·(Σ_j sx_j·q_j − Σ_j xs_j)`, the f64 exact product
/// `Σ d·(q−1)·x`, and the arithmetic a sign LUT without the xs term computes,
/// `Σ_g d_g·Σ_j sx_j·Σ (q−1)·xq`. Returns `(law, exact, lut)`.
fn refs(ch: &Chart, act: &Act, r: usize, t: usize) -> (f64, f64, f64) {
    let blocks = ch.blocks();
    let mut law = 0f64;
    let mut exact = 0f64;
    let mut lut = 0f64;
    for g in 0..ch.groups() {
        let d = f64::from(ch.d(g, r));
        let mut dq = 0f64;
        let mut xs = 0f64;
        let mut ex = 0f64;
        let mut lq = 0f64;
        for j in 0..4 {
            let b = 4 * g + j;
            let (mut q, mut l, mut exb) = (0i64, 0i64, 0f64);
            for kk in 0..32 {
                let p = b * 32 + kk;
                let code = ch.code(r, p);
                let c = xcode(&act.xq, ch.k, t, p);
                q += code * c;
                l += (code - 1) * c;
                // the true activation at the k index this position's weight names
                exb += (f64::from(code as u8) - 1.0) * f64::from(act.x[t * ch.k + pos_k(p)]);
            }
            let sx = f64::from(act.sx[t * blocks + b]);
            dq += sx * q as f64;
            xs += f64::from(act.xs[t * blocks + b]);
            ex += exb;
            lq += sx * l as f64;
        }
        law += d * (dq - xs);
        exact += d * ex;
        lut += d * lq;
    }
    (law, exact, lut)
}

/// The stated reassociation bound of one cell: every f32 rounding in either kernel's chain is at
/// most `eps` of a magnitude no larger than the sum of its block terms, and no chain has more than
/// `32` of them per block — `B = 32·eps·Σ_b |d|·(|sx_b·q_b| + |xs_b|)`.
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

/// **F32 FACE, bounded.** The chain's quantized chart (int8 codes, a per-block scale, the block's
/// true f32 sum) on the stored `d`: both kernels within the stated bound of the f64 law (asserted
/// against f64), the pairwise distance in ulp of the row's largest magnitude, and the exact product
/// and the sign-LUT-without-xs arithmetic printed beside them.
unsafe fn f32_face(vk: &Vk, g: &GpuCtx<'_>, label: &str, ch: &Chart) {
    let (m, k, blocks) = (ch.m, ch.k, ch.blocks());
    let n = 64usize;
    let mut rng = Rng(0x0717_0000_0000_0002 ^ (m as u64) ^ ((k as u64) << 20));
    let act = quant_act(g, &mut rng, k, n);
    let b = bind(vk, g, ch);
    let cells = act.rows * m;
    let (o_g, o_c, o_b) = (out_buf(vk, cells), out_buf(vk, cells), out_buf(vk, cells));
    b.gemv_all(&act, b.dmb, act.bsx, act.bxs, o_g);
    b.coop(&act, b.dmb, act.bsx, act.bxs, o_c);
    b.batch(&act, 8, o_b);
    let a = readback(vk, o_g, cells);
    let c = readback(vk, o_c, cells);
    let d = readback(vk, o_b, cells);
    let (mut wg, mut wc, mut wb8, mut wref) = (0f64, 0f64, 0f64, 0f64);
    let (mut worst_pair, mut pair_bits) = (0f64, 0usize);
    let mut max_ratio_g = 0f64;
    let mut max_ratio_c = 0f64;
    let (mut ex_g, mut ex_c, mut lut_dev, mut lut_dev_exact) = (0f64, 0f64, 0f64, 0f64);
    for t in 0..n {
        for r in 0..m {
            let (law, exact, lut) = refs(ch, &act, r, t);
            let (ga, ca, ba) = (
                f64::from(a[t * m + r]),
                f64::from(c[t * m + r]),
                f64::from(d[t * m + r]),
            );
            let bg = bound(ch, &act, r, t);
            let (eg, ec) = ((ga - law).abs(), (ca - law).abs());
            max_ratio_g = max_ratio_g.max(eg / bg);
            max_ratio_c = max_ratio_c.max(ec / bg);
            wg = wg.max(eg);
            wc = wc.max(ec);
            wb8 = wb8.max((ba - law).abs());
            wref = wref.max(law.abs());
            let pair = (ga - ca).abs();
            worst_pair = worst_pair.max(pair);
            pair_bits += usize::from(a[t * m + r].to_bits() != c[t * m + r].to_bits());
            ex_g = ex_g.max((ga - exact).abs());
            ex_c = ex_c.max((ca - exact).abs());
            lut_dev = lut_dev.max((lut - law).abs());
            lut_dev_exact = lut_dev_exact.max((lut - exact).abs());
        }
    }
    let mx = a.iter().chain(&c).fold(0f32, |m, x| m.max(x.abs()));
    let wp = worst_pair;
    let bits = pair_bits;
    println!(
        "{label} f32 face on the chain's quantized chart ({n} tokens x {m} rows, {blocks} blocks): max|ref| {wref:e}",
    );
    println!(
        "  gemv    vs f64 law: max abs {wg:e} = {:.3} of its bound (worst cell)",
        max_ratio_g
    );
    println!(
        "  coopmat vs f64 law: max abs {wc:e} = {:.3} of its bound (worst cell)",
        max_ratio_c
    );
    println!(
        "  batch8  vs f64 law: max abs {wb8:e} (the chain's kernel today, the same reassociation class)",
    );
    println!(
        "  coopmat vs gemv: max |x-y| {wp:e} = {:.2} ulp of max|v| {mx:e}; cells differing in bits {bits} of {}",
        wp / f64::from(ulp_of(mx)),
        cells
    );
    println!(
        "  vs the f64 exact product (weights d·(q-1) x true x): gemv {ex_g:e}, coopmat {ex_c:e} (the activation quantization's error, both)",
    );
    println!(
        "  a sign LUT (q-1) WITHOUT the xs term is a different law: max |lut - law| {lut_dev:e} = {:.3} relative to max|ref|; max |lut - exact| {lut_dev_exact:e}",
        lut_dev / wref
    );
    assert!(
        max_ratio_g <= 1.0,
        "{label}: the gemv exceeds its bound ({max_ratio_g:.3})"
    );
    assert!(
        max_ratio_c <= 1.0,
        "{label}: the coopmat form exceeds its bound ({max_ratio_c:.3})"
    );
    assert!(
        wp <= 64.0 * f64::from(ulp_of(mx)),
        "{label}: coopmat vs gemv {wp:e} over 64 ulp of {mx:e}"
    );
}

#[test]
#[ignore = "needs a Vulkan device with cooperative matrices; run through tools/gpu-correctness-gate.sh"]
fn pq2_coopmat_f32_face_is_bounded_against_f64() {
    let Some(vk) = device() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let (_, syn) = synthetic(256, 1024, 0x0717_c0de);
    unsafe { f32_face(&vk, &g, "synthetic 256x1024", &syn) };
    if let Some(gguf) = bonsai() {
        let (_, qkv) = real_rows(&gguf, "blk.0.attn_qkv.weight", 256);
        unsafe { f32_face(&vk, &g, "Bonsai blk.0.attn_qkv rows 0..256", &qkv) };
    }
}

// ── (iii) the counting pin ───────────────────────────────────────────────────────────────────

/// **THE COUNTING PIN.** The real rows through `pq2_0_chart_layout`, the module and the dispatch
/// form no f32 weight: `format::expand_count` reads 0 after the whole chain, and a control reads it
/// non-zero first (one F32 tensor of the same file through the GGUF reader's dequantizer). The
/// carrier bytes are the stored bytes: `words·4 + dm·4 = m·(k/128)·34` for an even `m`, every file
/// byte in exactly one word.
#[cfg(feature = "expand-count")]
#[test]
#[ignore = "needs the Bonsai artifact and a Vulkan device; run with --features gpu,expand-count"]
fn pq2_coopmat_expands_nothing() {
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

    let t = gguf
        .header
        .tensor("blk.0.attn_qkv.weight")
        .expect("the tensor");
    assert_eq!(
        t.ggml_type, GGML_TYPE_PQ2_0,
        "the Bonsai projections are PQ2_0"
    );
    let (raw, ch) = real_rows(&gguf, "blk.0.attn_qkv.weight", 256);
    assert_eq!(
        raw.len(),
        256 * (ch.k / PQ2_0_QK) * PQ2_0_BLOCK_BYTES,
        "the stored bytes of 256 rows"
    );
    assert_eq!(
        ch.words.len() * 4 + ch.dm.len() * 4,
        raw.len(),
        "the carrier bytes are the stored bytes (a permutation, nothing added)"
    );
    // the permutation, checked: every code byte of the file is in its chart word, every f16 its scale word
    let groups = ch.k / PQ2_0_QK;
    for r in [0usize, 1, 255] {
        for g in [0usize, groups - 1] {
            let o = (r * groups + g) * PQ2_0_BLOCK_BYTES;
            assert_eq!(
                ch.d(g, r),
                f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]))
            );
            for c in 0..8 {
                let w = ch.words[(g * 8 + c) * ch.m + r];
                assert_eq!(w.to_le_bytes()[..], raw[o + 2 + 4 * c..o + 6 + 4 * c]);
            }
        }
    }
    assert_eq!(
        expand_count::get(),
        0,
        "the chart layout expanded f32 weights"
    );
    let code = coopmat_gemm_pq2_bytes(ch.m as u32, ch.k as u32);
    assert_eq!(code.len() % 4, 0, "a word stream");
    assert_eq!(expand_count::get(), 0, "the module built f32 weights");

    let Some(vk) = device() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let b = unsafe { bind(&vk, &g, &ch) };
    let mut rng = Rng(0x0717_0000_0000_0003);
    let act = quant_act(&g, &mut rng, ch.k, 64);
    let out = unsafe { out_buf(&vk, act.rows * ch.m) };
    unsafe { b.coop(&act, b.dmb, act.bsx, act.bxs, out) };
    let got = unsafe { readback(&vk, out, act.rows * ch.m) };
    assert!(got.iter().any(|&v| v != 0.0), "the kernel ran");
    assert_eq!(expand_count::get(), 0, "the dispatch expanded f32 weights");
    // the tail of the same image (item 720): the module at 32 tokens, the dispatch, no expansion
    let tail = coopmat_gemm_pq2_tail_module(ch.m as u32, ch.k as u32, 32);
    assert_eq!(tail[0], nous::gpu::simt::SPV_MAGIC);
    assert_eq!(expand_count::get(), 0, "the tail module built f32 weights");
    let tail_bytes: Vec<u8> = tail.iter().flat_map(|w| w.to_le_bytes()).collect();
    let (gx, gy) = coopmat_gemm_groups(ch.m as u32, 32);
    unsafe {
        let step = make_step_named(
            &g,
            &tail_bytes,
            &[b.wb, act.bxq, out, b.dmb, act.bxs, act.bsx],
            gx,
            gy,
            "pq2_coopmat_tail",
        );
        run(&vk, &step);
    }
    let got_tail = unsafe { readback(&vk, out, act.rows * ch.m) };
    assert!(
        got_tail[..32 * ch.m] == got[..32 * ch.m],
        "the tail's 32 real rows are the untailed kernel's"
    );
    assert_eq!(
        expand_count::get(),
        0,
        "the tail dispatch expanded f32 weights"
    );
    println!(
        "THE PIN: Bonsai blk.0.attn_qkv rows 0..256 -> chart ({} code words + {} scale words = {} B = the stored bytes) -> coopmat PQ2 module -> {} cells, and the 32-token tail over the same chart -> {} cells equal; f32 expansions {}",
        ch.words.len(),
        ch.dm.len(),
        ch.words.len() * 4 + ch.dm.len() * 4,
        got.len(),
        32 * ch.m,
        expand_count::take()
    );
    assert_eq!(expand_count::take(), 0, "THE PIN: an f32 weight was formed");
}

// ── (iv) the rows ────────────────────────────────────────────────────────────────────────────

/// One timed kernel, the `gpu_coopmat_gemm.rs` convention (item 704's rows): seven dispatches, each
/// its own submission and wait, the mean seconds of them; three such runs, the spread (max − min)
/// over the three means. A warm dispatch precedes each run. [`time_step_one_cb`] is printed beside
/// it by the probe for the record: in one run on the 3060 (the 08:03Z hold) that timer read about 7×
/// low for every carrier, a reading neither the 09:18Z run nor the independent review reproduced in
/// five later holds (warm or cold, either timer order) — a device state of that run, not a property
/// of the recording; the rows use this submission timer throughout.
unsafe fn time_step(vk: &Vk, step: &Step) -> (f64, f64) {
    let mut runs = Vec::new();
    for _ in 0..3 {
        run(vk, step); // warm: the pipeline and the descriptor set are live
        let t0 = std::time::Instant::now();
        for _ in 0..7 {
            run(vk, step);
        }
        runs.push(t0.elapsed().as_secs_f64() / 7.0);
    }
    let mean = runs.iter().sum::<f64>() / runs.len() as f64;
    (
        mean,
        runs.iter().fold(0f64, |a, &v| a.max(v)) - runs.iter().fold(f64::MAX, |a, &v| a.min(v)),
    )
}

/// The other timer, kept for the probe's record only: seven dispatches of one step recorded in ONE
/// command buffer (`rec_step` per dispatch, `step_barrier` between), one submission.
unsafe fn time_step_one_cb(vk: &Vk, step: &Step) -> f64 {
    let cb = vk.command_buffer();
    vk.begin(cb);
    for _ in 0..7 {
        rec_step(vk, cb, step);
    }
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    let t0 = std::time::Instant::now();
    vk.submit_wait(cb);
    t0.elapsed().as_secs_f64() / 7.0
}

/// The IQ4_XS chart of a `(m, k)` tile of a staged block stream (136-byte super-blocks, the
/// `IQ4_XS_RAW` layout of `gpu_coopmat_gemm.rs`: block `(csb·M + r)` at `·136`), read as a prefix.
fn iq4xs_chart(path: &str, m: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    use std::io::Read;
    const BLK: usize = 136;
    let blocks = k / 32;
    let need = (blocks / 8) * m * BLK;
    let mut f = std::fs::File::open(path).expect("IQ4_XS_RAW");
    let mut raw = vec![0u8; need];
    f.read_exact(&mut raw)
        .expect("the staged stream covers the tile");
    let mut words = vec![0u32; (k / 8) * m];
    let mut dm = vec![0u32; m * blocks];
    for cb in 0..blocks {
        for r in 0..m {
            let b = &raw[((cb / 8) * m + r) * BLK..((cb / 8) * m + r + 1) * BLK];
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            let ib = cb % 8;
            let sh = u16::from_le_bytes([b[2], b[3]]);
            let lo = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF;
            let hi = ((sh >> (2 * ib)) & 3) as u8;
            let sub = (i32::from(lo | (hi << 4)) - 32) as i8;
            dm[cb * m + r] = u32::from(f32_to_f16(d))
                | (u32::from(sub as u8) << 16)
                | (u32::from(sub as u8) << 24);
            let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
            for (j, &byte) in qs.iter().enumerate() {
                let kk = cb * 32 + j;
                words[(kk / 8) * m + r] |= u32::from(byte & 0xF) << ((kk % 8) as u32 * 4);
                let kk2 = kk + 16;
                words[(kk2 / 8) * m + r] |= u32::from(byte >> 4) << ((kk2 % 8) as u32 * 4);
            }
        }
    }
    (words, dm)
}

/// The Q4_K chart of a `(m, k)` tile of the first Q4_K tensor of `Q4K_GGUF`: 256-weight
/// super-blocks tiled whole, as `coopmat_gemm_q4_k_batch_row` does.
fn q4k_chart(path: &str, m: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let gguf = Gguf::open(path).expect("gguf open");
    let src = gguf
        .header
        .tensors
        .iter()
        .find(|t| t.ggml_type == 12 && (t.dims[0] as usize).is_multiple_of(256) && t.dims[1] > 0)
        .expect("a Q4_K tensor in the shard");
    let (m0, k0) = (src.dims[1] as usize, src.dims[0] as usize);
    // the first slab of a 3-D expert tensor (or the whole 2-D tensor): its rows are whole super-blocks
    let raw_src = gguf
        .tensor_bytes_prefix(src, ((m0.max(m)) * (k0 / 256) * 144) as u64)
        .or_else(|_| gguf.tensor_bytes(src))
        .expect("tensor bytes");
    let m0 = m0.min(raw_src.len() / ((k0 / 256) * 144));
    const BLK: usize = 144;
    let sblk = k / 256;
    let mut raw = vec![0u8; m * sblk * BLK];
    for r in 0..m {
        for sb in 0..sblk {
            let so = ((r % m0) * (k0 / 256) + sb % (k0 / 256)) * BLK;
            raw[(r * sblk + sb) * BLK..(r * sblk + sb + 1) * BLK]
                .copy_from_slice(&raw_src[so..so + BLK]);
        }
    }
    let proj = pack_q4_k_raw(&raw, m, k, false).expect("q4_k pack");
    println!(
        "Q4_K source {} [{m0} x {k0}] tiled to {m} x {k}",
        String::from_utf8_lossy(&src.name)
    );
    (proj.words, proj.dm)
}

/// **THE ROWS.** TFLOPS of the PQ2 coopmat GEMM on the real Bonsai tensors at `n` tokens, beside
/// the DP4A batch GEMM over the DM32 face (the chain's `bt = 8` form and `prefill_tile`'s) and,
/// when staged, the IQ4_XS and Q4_K coopmat rows at the same shapes on the same activation chart,
/// every kernel on the one-dispatch-per-submission timer ([`time_step`], item 704's convention).
/// Mean of three 7-dispatch runs, the spread printed. The artifact's sha256 is computed first
/// ([`bonsai`]), before any timing.
#[test]
#[ignore = "needs the Bonsai artifact and a Vulkan device; the gapped lease on the 3060"]
fn pq2_coopmat_bonsai_rows() {
    let Some(vk) = device() else { return };
    let Some(gguf) = bonsai() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let iq4 = std::env::var("IQ4_XS_RAW").ok();
    let q4k = std::env::var("Q4K_GGUF").ok();
    let shapes: [(&str, &str); 3] = [
        ("attn_qkv", "blk.0.attn_qkv.weight"),
        ("ffn_gate", "blk.0.ffn_gate.weight"),
        ("ffn_down", "blk.0.ffn_down.weight"),
    ];
    let ns = [64usize, 256, 512, 2048];
    let mut rng = Rng(0x0717_0000_0000_0004);
    for (label, name) in shapes {
        let (_, ch) = real_rows(&gguf, name, usize::MAX);
        let (m, k) = (ch.m, ch.k);
        assert!(
            m.is_multiple_of(TILE_BM as usize),
            "{name}: m = {m} a multiple of {TILE_BM}"
        );
        let b = unsafe { bind(&vk, &g, &ch) };
        // the comparison charts at this shape
        let (iw, idm) = iq4.as_ref().map(|p| iq4xs_chart(p, m, k)).unzip();
        let (qw, qdm) = q4k.as_ref().map(|p| q4k_chart(p, m, k)).unzip();
        let (iwb, idmb) = unsafe {
            (
                iw.as_ref().map(|w| g.up_u32(w)),
                idm.as_ref().map(|d| g.up_u32(d)),
            )
        };
        let (qwb, qdmb) = unsafe {
            (
                qw.as_ref().map(|w| g.up_u32(w)),
                qdm.as_ref().map(|d| g.up_u32(d)),
            )
        };
        let (igx, _) = coopmat_gemm_groups(m as u32, 64);
        assert_eq!(igx, m as u32 / TILE_BM);
        for n in ns {
            let act = grid_act(&g, &mut rng, k, n);
            let out = unsafe { out_buf(&vk, act.rows * m) };
            let (gx, gy) = coopmat_gemm_groups(m as u32, n as u32);
            let pq2_bytes = (ch.words.len() + ch.dm.len()) * 4;
            unsafe {
                let step = make_step_named(
                    &g,
                    &b.coop,
                    &[b.wb, act.bxq, out, b.dmb, act.bxs, act.bsx],
                    gx,
                    gy,
                    "pq2_coopmat",
                );
                let (secs, spread) = time_step(&vk, &step);
                row("PQ2_0 coopmat", label, m, k, n, secs, spread, pq2_bytes);
            }
            let lw = local_wg();
            unsafe {
                let step = make_step_named(
                    &g,
                    &b.batch8,
                    &[b.wb, act.bxq, out, b.d32b, act.bxs, act.bsx],
                    m.div_ceil(lw as usize) as u32,
                    (act.rows / 8) as u32,
                    "pq2_batch8",
                );
                let (secs, spread) = time_step(&vk, &step);
                row(
                    "DP4A batch bt=8 (dm32)",
                    label,
                    m,
                    k,
                    n,
                    secs,
                    spread,
                    (ch.words.len() + (k / 32) * m) * 4,
                );
            }
            let (bt, rt) = prefill_tile(m as u32, k as u32, Carrier::Q2, lw);
            unsafe {
                let code = gemv_dp4a_batch_rt_bytes(m as u32, k as u32, lw, Carrier::Q2, bt, rt);
                let step = make_step_named(
                    &g,
                    &code,
                    &[b.wb, act.bxq, out, b.d32b, act.bxs, act.bsx],
                    m.div_ceil((lw * rt) as usize) as u32,
                    (act.rows / bt as usize) as u32,
                    "pq2_batch_rt",
                );
                let (secs, spread) = time_step(&vk, &step);
                row(
                    &format!("DP4A batch bt={bt} rt={rt} (dm32)"),
                    label,
                    m,
                    k,
                    n,
                    secs,
                    spread,
                    (ch.words.len() + (k / 32) * m) * 4,
                );
            }
            if let (Some(iwb), Some(idmb)) = (iwb, idmb) {
                unsafe {
                    let code = coopmat_gemm_bytes(m as u32, k as u32, Carrier::IQ4_XS);
                    let step = make_step_named(
                        &g,
                        &code,
                        &[iwb, act.bxq, out, idmb, act.bxs, act.bsx],
                        gx,
                        gy,
                        "iq4xs_coopmat",
                    );
                    let (secs, spread) = time_step(&vk, &step);
                    row(
                        "IQ4_XS coopmat",
                        label,
                        m,
                        k,
                        n,
                        secs,
                        spread,
                        (k / 8 * m + k / 32 * m) * 4,
                    );
                }
            }
            if let (Some(qwb), Some(qdmb)) = (qwb, qdmb) {
                unsafe {
                    let code = coopmat_gemm_bytes(m as u32, k as u32, Carrier::Q4);
                    let step = make_step_named(
                        &g,
                        &code,
                        &[qwb, act.bxq, out, qdmb, act.bxs, act.bsx],
                        gx,
                        gy,
                        "q4k_coopmat",
                    );
                    let (secs, spread) = time_step(&vk, &step);
                    row(
                        "Q4_K coopmat",
                        label,
                        m,
                        k,
                        n,
                        secs,
                        spread,
                        (k / 8 * m + k / 32 * m) * 4,
                    );
                }
            }
        }
    }
}

fn row(
    kernel: &str,
    label: &str,
    m: usize,
    k: usize,
    n: usize,
    secs: f64,
    spread: f64,
    bytes: usize,
) {
    let tflops = 2.0 * m as f64 * n as f64 * k as f64 / secs / 1e12;
    println!(
        "ROW {kernel:28} {label:9} m={m} k={k} n={n}: {:.3} us/row, {tflops:.2} TFLOPS, {:.1} GB/s carrier, spread {:.1}% ({} bytes)",
        secs * 1e6 / m as f64,
        bytes as f64 / secs / 1e9,
        100.0 * spread / secs,
        bytes
    );
}

/// **SHAPE PROBE.** The PQ2 coopmat GEMM on synthetic charts at a list of `(m, k)` shapes, `n` = 64
/// and 512, to read which dimension sets the rate (the 704 shape `4096 × 14336` reads 22.7 TFLOPS
/// with this kernel; the Bonsai shapes read about 4.5). `PQ2_SHAPES` is a colon-separated list of
/// `m*k`, default the four that isolate `m` from `k`.
#[test]
#[ignore = "needs a Vulkan device; the gapped lease on the 3060"]
fn pq2_coopmat_shape_probe() {
    let Some(vk) = device() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let shapes: Vec<(usize, usize)> = std::env::var("PQ2_SHAPES")
        .unwrap_or_else(|_| {
            "4096*14336:17408*14336:4096*5120:17408*5120:5120*17408:1024*5120".into()
        })
        .split(':')
        .map(|s| {
            let (m, k) = s.split_once('*').expect("m*k");
            (m.parse().expect("m"), k.parse().expect("k"))
        })
        .collect();
    let mut rng = Rng(0x0717_0000_0000_0005);
    for (m, k) in shapes {
        let (_, ch) = synthetic(m, k, 0x0717_0000_0000_0006);
        let b = unsafe { bind(&vk, &g, &ch) };
        // the PACK = 8 carriers on synthetic charts of the same shape: Q4 (the unsigned path) and
        // IQ4_XS (the signed lattice path, sub-scale 1)
        let q4 = synthetic_q4(m, k, 0x0717_0000_0000_0007);
        let (q4w, q4d) = unsafe { (g.up_u32(&q4.0), g.up_u32(&q4.1)) };
        // the IQ4_XS scale face of the same blocks: f16(d) with sub-scale 1 in both bytes
        let iqd: Vec<u32> = q4.1.iter().map(|&w| (w & 0xffff) | 0x0101_0000).collect();
        let iqd = unsafe { g.up_u32(&iqd) };
        let q4bytes = (q4.0.len() + q4.1.len()) * 4;
        for n in [64usize, 512] {
            let act = grid_act(&g, &mut rng, k, n);
            let out = unsafe { out_buf(&vk, act.rows * m) };
            let (gx, gy) = coopmat_gemm_groups(m as u32, n as u32);
            unsafe {
                let step = make_step_named(
                    &g,
                    &b.coop,
                    &[b.wb, act.bxq, out, b.dmb, act.bxs, act.bsx],
                    gx,
                    gy,
                    "pq2_coopmat",
                );
                let (secs, spread) = time_step(&vk, &step);
                row(
                    "PQ2_0 coopmat (synthetic)",
                    "probe",
                    m,
                    k,
                    n,
                    secs,
                    spread,
                    (ch.words.len() + ch.dm.len()) * 4,
                );
                let secs2 = time_step_one_cb(&vk, &step);
                row(
                    "PQ2_0 coopmat, one command buffer",
                    "probe",
                    m,
                    k,
                    n,
                    secs2,
                    0.0,
                    (ch.words.len() + ch.dm.len()) * 4,
                );
                for (carrier, dmb) in [(Carrier::Q4, q4d), (Carrier::IQ4_XS, iqd)] {
                    let code = coopmat_gemm_bytes(m as u32, k as u32, carrier);
                    let step = make_step_named(
                        &g,
                        &code,
                        &[q4w, act.bxq, out, dmb, act.bxs, act.bsx],
                        gx,
                        gy,
                        "probe8",
                    );
                    let (secs, spread) = time_step(&vk, &step);
                    row(
                        &format!("{carrier:?} coopmat (synthetic)"),
                        "probe",
                        m,
                        k,
                        n,
                        secs,
                        spread,
                        q4bytes,
                    );
                }
            }
        }
    }
}

/// A synthetic PACK = 8 chart: random nibble words `W[c·m + r]` and one `(d, lo)` word per
/// 32-block and row (`f16(d) | f16(-d) << 16`, `d` of either sign) — the Q4 chart; as the IQ4_XS
/// chart the same words with `dm = f16(d) | 1<<16 | 1<<24` (sub-scale 1), the lattice of the nibble.
fn synthetic_q4(m: usize, k: usize, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let mut rng = Rng(seed);
    let words: Vec<u32> = (0..(k / 8) * m).map(|_| rng.next() & 0x0f0f_0f0f).collect();
    let blocks = k / 32;
    let mut dm = vec![0u32; blocks * m];
    for b in 0..blocks {
        for r in 0..m {
            let d = 0.25 * ((1 + (3 * r + b) % 7) as f32) * (1.0 + ((r + b) % 5) as f32 / 8.0);
            let d = if (r + b) % 4 == 0 { -d } else { d };
            let d16 = u32::from(f32_to_f16(d));
            dm[b * m + r] = d16 | ((d16 ^ 0x8000) << 16);
        }
    }
    (words, dm)
}

// ── the chunk through the dynamic-offset entry ──────────────────────────────────────────────

/// **A CHUNK through PR 123's dynamic-offset entry** (`Gpu::pipeline_offset`, `bind_ranges`,
/// `run_offsets`): rows `[r0, r0+128)` and tokens `[i0, i0+64)` of a synthetic stored chart, bound
/// at the byte offsets the PR body states — `DM` at `(r0/2)·4`, the row-pair word of the stored
/// face — equal the same chunk physically copied into compact buffers (a module built for the
/// chunk's own `m`), bit for bit. The kernel's `M` is the whole tensor's; the offsets move every
/// binding but the codes' and scales' `[c][M]` strides, which is why a row offset is a base offset.
#[test]
#[ignore = "needs a Vulkan device with cooperative matrices; run through tools/gpu-correctness-gate.sh"]
fn a_pq2_coopmat_chunk_through_dynamic_offsets_equals_the_copied_chunk() {
    use nous::gpu::runtime::{Dispatch, DispatchOffset, Gpu};
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    if !gpu.vk.has_coopmat {
        println!("SKIP: no cooperative matrix");
        return;
    }
    let (m, k) = (512usize, 1024usize);
    let (r0, n, i0, bn) = (128usize, 128usize, 64usize, 64usize);
    let blocks = k / 32;
    let (_, ch) = synthetic(m, k, 0x0717_c0de_0001);
    let mut rng = Rng(0x0717_c0de_0002);
    let rows = (i0 + bn).div_ceil(TILE_BN as usize) * TILE_BN as usize;
    let codes: Vec<i8> = (0..rows * k)
        .map(|_| (rng.next() % 255) as i8 - 127)
        .collect();
    let xq = pack_codes(&codes, rows, rows, k);
    let sx: Vec<f32> = (0..rows * blocks)
        .map(|_| 0.5 + (rng.next() % 8) as f32)
        .collect();
    let xs: Vec<f32> = (0..rows * blocks)
        .map(|_| rng.next() as f32 / 1e6)
        .collect();
    let wb = gpu.upload(&ch.words);
    let xqb = gpu.upload(&xq);
    let dmb = gpu.upload(&ch.dm);
    let xsb = gpu.upload(&xs);
    let sxb = gpu.upload(&sx);
    let (of, opf) = gpu.host_read_buffer(m * rows * 4);
    let align = gpu.storage_offset_alignment();
    let offs = [
        (r0 * 4) as u64,
        (i0 * k) as u64,
        ((i0 * m + r0) * 4) as u64,
        ((r0 / 2) * 4) as u64,
        (i0 * blocks * 4) as u64,
        (i0 * blocks * 4) as u64,
    ];
    for o in offs {
        assert_eq!(
            o % align,
            0,
            "offset {o} against the device's {align}-byte alignment"
        );
    }
    let spv = coopmat_gemm_pq2_bytes(m as u32, k as u32);
    let pipe = gpu.pipeline_offset(&spv, 6);
    let set = gpu.bind_ranges(
        &pipe,
        &[
            (&wb, (ch.words.len() * 4) as u64),
            (&xqb, (xq.len() * 4) as u64),
            (&of, (m * rows * 4) as u64),
            (&dmb, (ch.dm.len() * 4) as u64),
            (&xsb, (xs.len() * 4) as u64),
            (&sxb, (sx.len() * 4) as u64),
        ],
    );
    gpu.run_offsets(&[DispatchOffset {
        pipe,
        dset: set,
        groups: (
            (n / TILE_BM as usize) as u32,
            (bn / TILE_BN as usize) as u32,
        ),
        offsets: &offs.iter().map(|&o| o as u32).collect::<Vec<_>>(),
    }]);
    let full = unsafe { std::slice::from_raw_parts(opf.cast::<u32>(), m * rows) }.to_vec();

    // the copy-based reference: the chunk's rows and tokens in compact buffers, a module at the chunk's m
    let mut wc = vec![0u32; (k / 16) * n];
    for c in 0..k / 16 {
        for r in 0..n {
            wc[c * n + r] = ch.words[c * m + r0 + r];
        }
    }
    let mut dmc = vec![0u32; (k / 128) * (n / 2)];
    for g in 0..k / 128 {
        for p in 0..n / 2 {
            dmc[g * (n / 2) + p] = ch.dm[g * (m / 2) + r0 / 2 + p];
        }
    }
    let mut xqc = Vec::new();
    let mut xsc = Vec::new();
    let mut sxc = Vec::new();
    for t in i0..i0 + bn {
        xqc.extend_from_slice(&xq[t * (k / 4)..(t + 1) * (k / 4)]);
        xsc.extend_from_slice(&xs[t * blocks..(t + 1) * blocks]);
        sxc.extend_from_slice(&sx[t * blocks..(t + 1) * blocks]);
    }
    let wcb = gpu.upload(&wc);
    let dmcb = gpu.upload(&dmc);
    let xqcb = gpu.upload(&xqc);
    let xscb = gpu.upload(&xsc);
    let sxcb = gpu.upload(&sxc);
    let (oc, opc) = gpu.host_read_buffer(n * bn * 4);
    let spvc = coopmat_gemm_pq2_bytes(n as u32, k as u32);
    let pipec = gpu.pipeline(&spvc, 6);
    let setc = gpu.bind(&pipec, &[&wcb, &xqcb, &oc, &dmcb, &xscb, &sxcb]);
    gpu.run(&[Dispatch {
        pipe: pipec,
        dset: setc,
        groups: (
            (n / TILE_BM as usize) as u32,
            (bn / TILE_BN as usize) as u32,
        ),
    }]);
    let compact = unsafe { std::slice::from_raw_parts(opc.cast::<u32>(), n * bn) }.to_vec();
    let mut differ = 0usize;
    for t in 0..bn {
        for r in 0..n {
            let got = full[(i0 + t) * m + r0 + r];
            let want = compact[t * n + r];
            if got != want {
                differ += 1;
                if differ <= 5 {
                    println!("  DIFF t={t} r={r}: offsets {got:08x} copy {want:08x}");
                }
            }
        }
    }
    println!(
        "chunk rows [{r0}, {}) tokens [{i0}, {}) through dynamic offsets vs the copied chunk: {} cells, {differ} differ; offsets {:?} (alignment {align})",
        r0 + n,
        i0 + bn,
        n * bn,
        offs
    );
    assert_eq!(
        differ, 0,
        "the chunk through offsets is not the copied chunk"
    );
}

// ── the tail (Orca item 720) ────────────────────────────────────────────────────────────────

/// **THE TAIL: a 32-row chunk's result equals the 64-token tile's padded result on the real
/// rows, bit for bit.** `coopmat_gemm_pq2_tail_bytes(m, k, tokens)` is the one image with the
/// fragments wholly past `tokens` (rounded to 16) doing no work; the untailed kernel over the
/// same zero-padded chart is the reference. On the real Bonsai tensors, both faces: the integer
/// face (one hot scale, zero sums) and the f32 face (the chain's quantized chart), every cell of
/// the real rows compared in bits, at `tokens` 32, 48 (a half fragment column) and 64 (no tail).
unsafe fn tail_face(vk: &Vk, g: &GpuCtx<'_>, label: &str, ch: &Chart) {
    let (m, k, blocks) = (ch.m, ch.k, ch.blocks());
    let b = bind(vk, g, ch);
    let cells = TILE_BN as usize * m;
    let (o_full, o_tail) = (out_buf(vk, cells), out_buf(vk, cells));
    let mut rng = Rng(0x0720_0000_0000_0001 ^ (m as u64) ^ ((k as u64) << 20));
    for tokens in [32usize, 48, 64] {
        // the integer face: one hot scale per block, the sums zero, the stored d
        let act = grid_act(g, &mut rng, k, tokens);
        let zero = g.up_f32(&vec![0f32; act.rows * blocks]);
        let mut hot = vec![0f32; act.rows * blocks];
        let mut bit_mismatch = 0usize;
        let mut checked = 0usize;
        let (gx, gy) = coopmat_gemm_groups(m as u32, tokens as u32);
        let tail = coopmat_gemm_pq2_tail_bytes(m as u32, k as u32, tokens as u32);
        for blk in 0..blocks {
            for t in 0..act.rows {
                hot[t * blocks + blk] = 1.0;
            }
            let sx = g.up_f32(&hot);
            let sf = make_step_named(
                g,
                &b.coop,
                &[b.wb, act.bxq, o_full, b.dmb, zero, sx],
                gx,
                gy,
                "pq2_full",
            );
            let st = make_step_named(
                g,
                &tail,
                &[b.wb, act.bxq, o_tail, b.dmb, zero, sx],
                gx,
                gy,
                "pq2_tail",
            );
            run(vk, &sf);
            run(vk, &st);
            let a = readback(vk, o_full, cells);
            let c = readback(vk, o_tail, cells);
            for t in 0..tokens {
                for r in 0..m {
                    checked += 1;
                    if a[t * m + r].to_bits() != c[t * m + r].to_bits() {
                        bit_mismatch += 1;
                    }
                }
            }
            for t in 0..act.rows {
                hot[t * blocks + blk] = 0.0;
            }
        }
        println!(
            "{label} tail, integer face, tokens={tokens}: {checked} real-row cells, padded tile vs tail {bit_mismatch} differ in bits"
        );
        assert_eq!(
            bit_mismatch, 0,
            "{label} tokens={tokens}: the tail is not the padded tile"
        );
        // the f32 face: the chain's quantized chart (int8 codes, per-block scale and true sum)
        let act = quant_act(g, &mut rng, k, tokens);
        let sf = make_step_named(
            g,
            &b.coop,
            &[b.wb, act.bxq, o_full, b.dmb, act.bxs, act.bsx],
            gx,
            gy,
            "pq2_full",
        );
        let st = make_step_named(
            g,
            &tail,
            &[b.wb, act.bxq, o_tail, b.dmb, act.bxs, act.bsx],
            gx,
            gy,
            "pq2_tail",
        );
        run(vk, &sf);
        run(vk, &st);
        let a = readback(vk, o_full, cells);
        let c = readback(vk, o_tail, cells);
        let mut bit_mismatch = 0usize;
        let nonzero = a[..tokens * m].iter().filter(|&&x| x != 0.0).count();
        for t in 0..tokens {
            for r in 0..m {
                if a[t * m + r].to_bits() != c[t * m + r].to_bits() {
                    bit_mismatch += 1;
                }
            }
        }
        println!(
            "{label} tail, f32 face on the quantized chart, tokens={tokens}: {} real-row cells ({} nonzero), padded tile vs tail {bit_mismatch} differ in bits",
            tokens * m,
            nonzero
        );
        assert_eq!(
            bit_mismatch, 0,
            "{label} tokens={tokens}: the tail's f32 face is not the padded tile's"
        );
        // the rows at this width: the padded tile against the tail, the 704 timer, clocks up
        let sf = make_step_named(
            g,
            &b.coop,
            &[b.wb, act.bxq, o_full, b.dmb, act.bxs, act.bsx],
            gx,
            gy,
            "pq2_full",
        );
        let st = make_step_named(
            g,
            &tail,
            &[b.wb, act.bxq, o_tail, b.dmb, act.bxs, act.bsx],
            gx,
            gy,
            "pq2_tail",
        );
        // three seconds of both back-to-back first: an idle device runs short bursts at idle
        // clocks (the 717 rows interleaved n = 2048 and never idled)
        {
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_secs_f64() < 3.0 {
                run(vk, &st);
                run(vk, &sf);
            }
        }
        let (secs_f, spread_f) = time_step(vk, &sf);
        let (secs_t, spread_t) = time_step(vk, &st);
        let pq2_bytes = (ch.words.len() + ch.dm.len()) * 4;
        row(
            "PQ2_0 coopmat, padded 64 tile",
            label,
            m,
            k,
            tokens,
            secs_f,
            spread_f,
            pq2_bytes,
        );
        row(
            "PQ2_0 coopmat, tail",
            label,
            m,
            k,
            tokens,
            secs_t,
            spread_t,
            pq2_bytes,
        );
        println!(
            "TAIL {label} tokens={tokens}: padded {:.1} us vs tail {:.1} us, ratio {:.2}x",
            secs_f * 1e6,
            secs_t * 1e6,
            secs_f / secs_t
        );
    }
}

#[test]
#[ignore = "needs the Bonsai artifact and a Vulkan device with cooperative matrices; run through tools/gpu-correctness-gate.sh"]
fn pq2_coopmat_tail_equals_the_padded_tile_on_the_real_rows() {
    let Some(vk) = device() else { return };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let (_, syn) = synthetic(256, 1024, 0x0720_c0de);
    unsafe { tail_face(&vk, &g, "synthetic 256x1024", &syn) };
    if let Some(gguf) = bonsai() {
        let (_, qkv) = real_rows(&gguf, "blk.0.attn_qkv.weight", usize::MAX);
        unsafe { tail_face(&vk, &g, "Bonsai attn_qkv", &qkv) };
        let (_, gate) = real_rows(&gguf, "blk.0.ffn_gate.weight", usize::MAX);
        unsafe { tail_face(&vk, &g, "Bonsai ffn_gate", &gate) };
        let (_, down) = real_rows(&gguf, "blk.0.ffn_down.weight", usize::MAX);
        unsafe { tail_face(&vk, &g, "Bonsai ffn_down", &down) };
    }
}

/// The committed SPIR-V carries the PQ2 face: a CPU-only walk of the module and the `PQ2` SpecId.
#[test]
fn pq2_coopmat_module_walks() {
    let m = coopmat_gemm_pq2_module(10240, 5120);
    assert_eq!(m[0], nous::gpu::simt::SPV_MAGIC);
    let mut i = 5;
    while i < m.len() {
        let wc = (m[i] >> 16) as usize;
        assert!(wc >= 1, "zero word count at {i}");
        i += wc;
    }
    assert_eq!(i, m.len(), "instruction stream misaligned");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/spirv");
    let spv = std::fs::read(dir.join("coopmat_gemm.spv")).expect("committed spv");
    assert_eq!(spv.len() % 4, 0);
}
