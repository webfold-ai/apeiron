//! THE Q5_K batch-tiled DP4A GEMM — the pins (Orca item 708).
//!
//! [`Carrier::Q5K`] now rides `gemv_dp4a_batch` — the batch-tiled DP4A GEMM the serving crate's
//! expert pool consumes for the plain charts — as the Q8_0 batch kernel's sibling: the six-word
//! as-stored chart (`pack_q5_k_raw`, Orca item 728), the `(f16 d, f16 dmin)` dm pair per
//! 32-block, the Q4 nibble plane with the row kernel's fifth-bit extraction, and the row kernel's
//! block epilogue (the six-bit `sc` in the integer ring, the `−(dmin·m)` intercept). The largest
//! expert tensor class of the 35B UD-Q4_K_M file (the 33 Q5_K `ffn_down_exps`) enters the batch.
//!
//! Five pins:
//!
//! 1. `plain_chart_carrier_modules_are_byte_identical`: the Q8/Q4/Q2 batch modules' sha256 at the
//!    chain's shapes, captured from the v0.5.0 emitter BEFORE the Q5_K arm — the arm must not
//!    move one byte of the other carriers' modules (the constants are dead when `!q5k`).
//! 2. `q5_k_batch_pins_the_host_fold` (the synthetic stream, `k % 256 == 0`): the oracle is the
//!    HOST Q5_K fold — the exact `i128` fold of the chart's fields against the activation chart
//!    (`exact_chart_row`'s form, Q64.64) — with the **integer face bit-exact** (unit `(d, dmin)`
//!    and `sx = 1`, `xs = 0`: every output the exact integer dot, asserted equal, the running
//!    partial guarded `< 2^24` as the Q8_0 batch kernel's own test does) and the **float face
//!    within the epilogue bound** (`fl(fl(d·(sc·dot))·sx) + fl(−(dmin·m)·xs)` per block, the
//!    q5_k row pin's bound, `terms·(blocks+2)·eps32`); the **same-input-twice determinism**
//!    (zero differing cells); and the **negative control** — the module's spread constant
//!    `0x0204_0810` zeroed (the high-bit plane read dies) must turn the pin red.
//! 3. The two-backend acceptance: `chart_native::row_dot_native` (the serving CPU fastrow) equals
//!    the exact fold **bit for bit** (i128) on the same inputs, and the device row names its
//!    backend beside it — Vulkan on this machine, the CPU fastrow as the second backend.
//! 4. `q5_k_batch_pins_the_real_file_rows` (`Q5_K_GGUF`, `--ignored`): the same pin over real
//!    `ffn_down_exps` rows of the 35B file.
//! 5. `q5_k_batch_bench_rows` (`--ignored`, the GPU lease): the 33 down projections' shape
//!    (`m = hidden`, `k = moe dff`) — the batched device kernel beside the per-row device path
//!    (the MoE row gemv the pool's Rows arm runs) and the host fastrow, microseconds per
//!    64-row expert chunk (the pool's `BATCH_ROWS`), the submit floor beside, plus the peak
//!    scratch of each path.
//!
//! `Q5_K_GGUF=<gguf> cargo test --release -p nous --features gpu --test q5_k_batch_pin -- --ignored
//! --nocapture` (CPU legs only when no Vulkan device is present), on the 3060 under the item
//! lease. No `expand-count`: nothing here expands.
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "the pin: the printed rows are the artifact"
)]

use nous::engine::chart_native::{row_dot_native, GGML_TYPE_Q5_K as NATIVE_Q5_K};
use nous::engine::Q8Activation;
use nous::format::gguf::Gguf;
use nous::format::quant::{f16_to_f32, GGML_TYPE_Q5_K, Q5_K_BLOCK_BYTES, QK_K};
use nous::gpu::decode::local_wg;
use nous::gpu::decode::pack::{pack_q5_k_raw, Proj};
use nous::gpu::simt::{gemv_dp4a_batch_bytes, gemv_dp4a_moe_bytes, Carrier};
use nous::gpu::{Buffer, Dispatch, Gpu};
use sha2::{Digest, Sha256};

const WPB: usize = 6; // Carrier::Q5K.words_per_block(): the chart's words per 32-lane block

// ── 1. the plain carriers' modules are byte-identical through the Q5_K arm ────────────────────

/// `(carrier, m, k, bt, sha256)` at `local = 128` (the chain's `local_wg()` default), captured
/// from the v0.5.0 emitter (deref `5d25d4a8`) before the Q5_K arm was written.
const PINNED: &[(&str, u32, u32, u32, &str)] = &[
    (
        "q8",
        2048,
        512,
        1,
        "6df779d049beafd17ea4c7ed2b823830f696e830417ea52f299188205df85b6a",
    ),
    (
        "q8",
        2048,
        512,
        8,
        "1f32dba9755887521b99239aef53f6aeb1ba475b71a68cf58caa70294030dfbf",
    ),
    (
        "q8",
        2048,
        512,
        16,
        "624e30599403b908a75f89c7b63529a122efe5ed20add4b2eb1b04325a2ced74",
    ),
    (
        "q4",
        2048,
        512,
        1,
        "441bee08ac1af9f1892088f98f6d430e5c2823e1536b1f8a76ae656f9df1ba37",
    ),
    (
        "q4",
        2048,
        512,
        8,
        "e3aaa4b7e6af07581021961fb01602ebeda36811f0c9d0346c4b2e6bae609d96",
    ),
    (
        "q4",
        2048,
        512,
        16,
        "29ca276a97abe2ea21633897d53c4dcf912ce53ea621599cd38ef3850b9abd92",
    ),
    (
        "q2",
        2048,
        512,
        1,
        "436a3bd58cdfcd40ead2fee08adda0a32bd6b844959326645e0e67cd51cb7746",
    ),
    (
        "q2",
        2048,
        512,
        8,
        "f96e854270b5ed6eb47e44c6d191afdee6652ae65dd61912b8da943a5596187e",
    ),
    (
        "q2",
        2048,
        512,
        16,
        "0e69cb0c1d512dc7aa63bdd1608b12dc0addf23f3c8ccf79157eefd02abcf8df",
    ),
    (
        "q8",
        1024,
        2048,
        1,
        "e13bc986ef365c8b1eae2a04adda81c0ade7d74b0e2c7b0a508a0df46c3767db",
    ),
    (
        "q8",
        1024,
        2048,
        8,
        "2e2807e43b31d64096e777047307e3dc9998316acf377b637b9777ab84ae9aa2",
    ),
    (
        "q8",
        1024,
        2048,
        16,
        "3bbc6f49c59ebdb2f6eccd83f9fb8d015a5ffb630f6a197989127b698721921b",
    ),
    (
        "q4",
        1024,
        2048,
        1,
        "263a6a9122bb513a00c4c58e4eadf02d667bb77551177e036d2a37a749e31188",
    ),
    (
        "q4",
        1024,
        2048,
        8,
        "f124acb5edcab829e3534f03b68fe6bde262122bff6a69b1a23935e852bef1e5",
    ),
    (
        "q4",
        1024,
        2048,
        16,
        "52911e91f62392b424ec9b77d4a6b7383bb63a6639adcdfbadee76fa56316615",
    ),
    (
        "q2",
        1024,
        2048,
        1,
        "7c68e44615569072f882151cecf99d4e8250179b7707c257001c1961ad40047b",
    ),
    (
        "q2",
        1024,
        2048,
        8,
        "ca4ee5f2fc2645f0c5845a6d1c61d2b4f697336f11ebb728c131106a3c59ee42",
    ),
    (
        "q2",
        1024,
        2048,
        16,
        "34f6af16cc486d75a3705db2130a02cbc4faecda87bede39c2e356af6303e05b",
    ),
    (
        "q8",
        64,
        128,
        1,
        "dfa2adccebbf97d4a975716441c0e049791217a04f0b1177f3aa837bac2b9db0",
    ),
    (
        "q8",
        64,
        128,
        8,
        "039dd9e85b7e8e095e84e08e96f6b0640504ec5ea5519ac05750264a3f5bfb67",
    ),
    (
        "q8",
        64,
        128,
        16,
        "ea1e09eacc215dcc2a67dfd04b36f2c9c40cdf8da660ed89fb60e6ba79c9fd05",
    ),
    (
        "q4",
        64,
        128,
        1,
        "2058e0778022ae3dfce48c3eae4087b0b20c9ea9d74d2128024f8ee8eaa0da32",
    ),
    (
        "q4",
        64,
        128,
        8,
        "c851778e94ca2144f13c3145e6a021e532c4cd744d9eddc8ff0ff4d79dd9d374",
    ),
    (
        "q4",
        64,
        128,
        16,
        "e10600f3dc71f5ba04c40b173f6581d131bbe975c585bbe08b1fcd00c23a219a",
    ),
    (
        "q2",
        64,
        128,
        1,
        "2f40c748cc5a5974d2878639f32fc24e4b91e3eedc9a56f230f58c014d2dcbe1",
    ),
    (
        "q2",
        64,
        128,
        8,
        "a5ac146ef078b368c9dfe13356aa7dcd04cadf00def21f016adf8a04609e1311",
    ),
    (
        "q2",
        64,
        128,
        16,
        "6940579fec5ccab566529a6e7edbbf81c888a35e496307445b2902c119ba5df1",
    ),
];

fn sha256_bytes(b: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b);
    h.finalize().iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn plain_chart_carrier_modules_are_byte_identical() {
    for &(name, m, k, bt, want) in PINNED {
        let carrier = match name {
            "q8" => Carrier::Q8,
            "q4" => Carrier::Q4,
            "q2" => Carrier::Q2,
            _ => unreachable!(),
        };
        let got = sha256_bytes(&gemv_dp4a_batch_bytes(m, k, 128, carrier, bt));
        assert_eq!(got, want, "{name} {m}x{k} bt={bt}: the module moved");
    }
    // the Q5_K module EMITS for the same shapes (the refusal is gone)
    for &(m, k) in &[(2048u32, 512u32), (1024, 2048), (64, 128)] {
        for bt in [1u32, 8, 16] {
            let b = gemv_dp4a_batch_bytes(m, k, 128, Carrier::Q5K, bt);
            assert!(!b.is_empty(), "q5_k {m}x{k} bt={bt} emitted nothing");
        }
    }
    println!(
        "plain carriers: {} module digests pinned; q5_k emits at every shape",
        PINNED.len()
    );
}

// ── the chart's face (the row pin's helpers, verbatim) ────────────────────────────────────────

/// One 32-lane block's face parameters as the kernels hold them.
struct BlockFace {
    d: f32,
    dmin: f32,
    sc: u32,
    m: u32,
    hi: u32,
    nib: [u32; 4],
}

fn block_face(p: &Proj, b: usize, r: usize) -> BlockFace {
    let dmw = p.dm[b * p.m + r];
    let sw = p.words[(WPB * b + 5) * p.m + r];
    BlockFace {
        d: f16_to_f32(dmw as u16),
        dmin: f16_to_f32((dmw >> 16) as u16),
        sc: sw & 0x3F,
        m: (sw >> 8) & 0x3F,
        hi: p.words[(WPB * b + 4) * p.m + r],
        nib: [
            p.words[(WPB * b) * p.m + r],
            p.words[(WPB * b + 1) * p.m + r],
            p.words[(WPB * b + 2) * p.m + r],
            p.words[(WPB * b + 3) * p.m + r],
        ],
    }
}

/// The chart's five-bit code `j` of a block face.
#[inline]
fn code_of(f: &BlockFace, j: usize) -> u32 {
    let nib = (f.nib[j / 8] >> (4 * (j % 8) as u32)) & 0xF;
    nib | (((f.hi >> j) & 1) << 4)
}

fn q32(v: f32) -> i128 {
    let s = f64::from(v) * 4_294_967_296.0;
    debug_assert!(s.fract() == 0.0, "{v} is whole in Q32.32");
    s as i128
}

// ── the inputs ────────────────────────────────────────────────────────────────────────────────

/// A deterministic synthetic `Q5_K` stream of `m` rows x `k` (k a whole number of 256-weight
/// super-blocks): the `q5_k_synthetic_stream` field logic at a small scale — the nine `f16`
/// `(d, dmin)` rounding classes, every six-bit `(sc, m)` pair, pseudo-random `qh`/`qs` bytes.
fn synth_raw(m: usize, k: usize) -> Vec<u8> {
    assert!(k % QK_K == 0);
    let sbs = k / QK_K;
    // d / dmin as f16 bits: 0.5, the smallest subnormal, -1.0, the largest finite, 2^-14 (the
    // smallest normal), 0.33325, -14.0, 1024.0, 1.0
    const D_BITS: [u16; 9] = [
        0x3800, 0x0001, 0xbc00, 0x7bff, 0x0400, 0x3555, 0xcb00, 0x6800, 0x3c00,
    ];
    let mut raw = vec![0u8; m * sbs * Q5_K_BLOCK_BYTES];
    let mut s = 0x5ead_5eed_5a5b_1eafu64;
    let mut next = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (s >> 33) as u8
    };
    for i in 0..m * sbs {
        let blk = &mut raw[i * Q5_K_BLOCK_BYTES..(i + 1) * Q5_K_BLOCK_BYTES];
        let c = (i & 4095) as u32;
        blk[0..2].copy_from_slice(&D_BITS[(c % 9) as usize].to_le_bytes());
        blk[2..4].copy_from_slice(&D_BITS[((c / 9) % 9) as usize].to_le_bytes());
        // `pack_scale_min`: the packing quantize_row_q5_K_impl writes into `scales[12]`
        for j in 0..8usize {
            let (sc, mn) = (((c + j as u32) & 63) as u8, ((c >> 6) & 63) as u8);
            if j < 4 {
                blk[4 + j] = sc;
                blk[4 + j + 4] = mn;
            } else {
                blk[4 + j + 4] = (sc & 0xF) | ((mn & 0xF) << 4);
                blk[4 + j - 4] |= (sc >> 4) << 6;
                blk[4 + j] |= (mn >> 4) << 6;
            }
        }
        for byte in &mut blk[16..] {
            *byte = next();
        }
    }
    raw
}

/// One activation column (Q32.32), the row pin's `activation` shape seeded per column.
fn activation_col(k: usize, seed: u64) -> Vec<i64> {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 33) as u64
    };
    (0..k)
        .map(|j| {
            let z = next().wrapping_add((j as u64) / 7);
            let v = (z % 65_536) as i64 - 32_768;
            v << 12
        })
        .collect()
}

/// The int8 activation chart in the DP4A phase loop's DEINTERLEAVED word order (`dpw = 2`).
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

/// One column's SX (f32 per block, the Q32.32 scale exact — the scales are powers of two).
fn sx_faces(act: &Q8Activation, blocks: usize) -> Vec<f32> {
    (0..blocks)
        .map(|b| (act.scales()[b] as f64 / 4294967296.0) as f32)
        .collect()
}

// ── the oracle: the HOST Q5_K fold ────────────────────────────────────────────────────────────

/// The exact `i128` fold of the chart's fields against one activation column (Q64.64: the
/// `i128` the row pin's `exact_chart_row` returns, the value is `acc·2^-64`).
fn exact_chart(p: &Proj, r: usize, act: &Q8Activation, k: usize) -> i128 {
    let mut acc = 0i128;
    for b in 0..k / 32 {
        let f = block_face(p, b, r);
        let d_b = q32(f.d) * i128::from(f.sc);
        let lo_b = -(q32(f.dmin) * i128::from(f.m));
        let (mut dot, mut xsum) = (0i128, 0i128);
        for j in 0..32 {
            dot += i128::from(code_of(&f, j)) * i128::from(act.codes()[b * 32 + j]);
            xsum += i128::from(act.codes()[b * 32 + j]);
        }
        acc += i128::from(act.scales()[b]) * (d_b * dot + lo_b * xsum);
    }
    acc
}

/// The DP4A epilogue's rounding bound for one (row, column): the row pin's derivation.
fn epilogue_bound(p: &Proj, r: usize, act: &Q8Activation, k: usize) -> f64 {
    let eps = f64::from(f32::EPSILON);
    let blocks = k / 32;
    let mut terms = 0f64;
    for b in 0..blocks {
        let f = block_face(p, b, r);
        let (mut dot, mut xsum) = (0i64, 0i64);
        for j in 0..32 {
            dot += i64::from(code_of(&f, j)) * i64::from(act.codes()[b * 32 + j]);
            xsum += i64::from(act.codes()[b * 32 + j]);
        }
        let sx = act.scales()[b] as f64 / 4294967296.0;
        let xs = sx * xsum as f64;
        terms += (f64::from(f.d) * f64::from(f.sc) * dot as f64).abs() * sx
            + (f64::from(f.dmin) * f64::from(f.m)).abs() * xs.abs();
    }
    terms * (blocks + 2) as f64 * eps
}

/// The integer face's exact dot: `Σ_b sc_b·(Σ_j q_j·xq_j)` with the running peak, for the
/// `d = 1, dmin = 0, sx = 1` dispatch (the guard the Q8_0 batch kernel's own test asserts).
fn integer_face(p: &Proj, r: usize, codes: &[i8], k: usize) -> (i64, i64) {
    let (mut total, mut peak) = (0i64, 0i64);
    for b in 0..k / 32 {
        let f = block_face(p, b, r);
        let mut dot = 0i64;
        for j in 0..32 {
            dot += i64::from(code_of(&f, j)) * i64::from(codes[b * 32 + j]);
        }
        total += i64::from(f.sc) * dot;
        peak = peak.max(total.abs());
    }
    (total, peak)
}

// ── the device plumbing (the row pin's, verbatim) ─────────────────────────────────────────────

fn output_buffer(g: &Gpu, floats: usize) -> Buffer {
    let (buffer, memory) = unsafe {
        g.vk.buffer(
            (floats * 4) as u64,
            nous::gpu::vulkan::BUFFER_USAGE_STORAGE
                | nous::gpu::vulkan::BUFFER_USAGE_TRANSFER_SRC
                | nous::gpu::vulkan::BUFFER_USAGE_TRANSFER_DST,
            nous::gpu::vulkan::MEMORY_DEVICE_LOCAL,
        )
        .expect("output buffer")
    };
    Buffer { buffer, memory }
}

unsafe fn readback(g: &Gpu, src: nous::gpu::vulkan::Handle, n: usize) -> Vec<f32> {
    let (rb, ptr) = g.host_read_buffer(n * 4);
    let cb = g.vk.command_buffer();
    g.vk.begin(cb);
    let region = nous::gpu::vulkan::BufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size: (n * 4) as u64,
    };
    (g.vk.copy_buffer)(cb, src, rb.buffer, 1, &region);
    g.vk.barrier(
        cb,
        nous::gpu::vulkan::STAGE_TRANSFER,
        nous::gpu::vulkan::STAGE_HOST,
        nous::gpu::vulkan::ACCESS_TRANSFER_WRITE,
        nous::gpu::vulkan::ACCESS_HOST_READ,
    );
    nous::gpu::vulkan::check((g.vk.end_cb)(cb), "vkEndCommandBuffer");
    g.vk.submit_wait(cb);
    std::slice::from_raw_parts(ptr.cast::<f32>(), n).to_vec()
}

// ── 2/3. the pin ──────────────────────────────────────────────────────────────────────────────

/// The whole pin over one `(raw, m, k)` face: `n` activation columns, `bt` the batch tile,
/// `local` the workgroup width. Runs the CPU legs always and the device legs when a Vulkan
/// device is present; returns the printed rows' worst numbers for the caller to aggregate.
fn run_pin(
    g: Option<&Gpu>,
    raw: &[u8],
    m: usize,
    k: usize,
    n: usize,
    bt: u32,
    local: u32,
    tag: &str,
) {
    let p = pack_q5_k_raw(raw, m, k).expect("the raw packer pack_group calls");
    assert!(p.dmf.is_empty() && p.cpu.is_empty() && p.tldm.is_empty());
    let blocks = k / 32;
    let cols: Vec<Q8Activation> = (0..n)
        .map(|i| {
            Q8Activation::quantize(&activation_col(k, 0x708_0000 + i as u64 * 977))
                .expect("the activation quantizes")
        })
        .collect();
    // the exact oracle per (column, row)
    let t0 = std::time::Instant::now();
    let exact: Vec<Vec<i128>> = cols
        .iter()
        .map(|act| (0..m).map(|r| exact_chart(&p, r, act, k)).collect())
        .collect();
    // ── the second backend: the CPU fastrow equals the exact fold BIT FOR BIT (i128) ──
    let avx = std::env::var("Q5_K_AVX").map(|v| v == "1").unwrap_or(true);
    let mut native_rows = 0usize;
    for (ci, act) in cols.iter().enumerate() {
        let xsums: Vec<i32> = (0..blocks)
            .map(|b| {
                act.codes()[b * 32..(b + 1) * 32]
                    .iter()
                    .map(|&c| i32::from(c))
                    .sum()
            })
            .collect();
        for r in 0..m.min(16) {
            let row =
                &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
            let native = row_dot_native(
                NATIVE_Q5_K,
                row,
                k / 256,
                act.codes(),
                act.scales(),
                &xsums,
                avx,
            )
            .expect("the serving face admits the row");
            assert_eq!(
                native, exact[ci][r],
                "{tag} col {ci} row {r}: the CPU fastrow is not the exact fold"
            );
            native_rows += 1;
        }
    }
    println!(
        "{tag} [{m}x{k}, {n} cols, bt={bt}]: the exact fold over {n}x{m} cells in {:.2} s; the CPU \
fastrow (chart_native::row_dot_native, avx={avx}) equals it bit for bit on {native_rows} sampled rows",
        t0.elapsed().as_secs_f64()
    );
    let Some(g) = g else {
        println!("{tag}: no Vulkan device: the device legs are NOT RUN here");
        return;
    };
    // ── the device faces ──
    let wb = g.upload(&p.words);
    let dmb = g.upload(&p.dm);
    let xq: Vec<u32> = cols
        .iter()
        .flat_map(|a| xq_deinterleaved(a.codes()))
        .collect();
    let sx: Vec<f32> = cols.iter().flat_map(|a| sx_faces(a, blocks)).collect();
    let xs: Vec<f32> = cols
        .iter()
        .flat_map(|a| {
            let sx = sx_faces(a, blocks);
            (0..blocks).map(move |b| {
                let sum: i64 = a.codes()[b * 32..(b + 1) * 32]
                    .iter()
                    .map(|&c| i64::from(c))
                    .sum();
                sx[b] * sum as f32
            })
        })
        .collect();
    let xqb = g.upload(&xq);
    let sxb = g.upload(&sx);
    let xsb = g.upload(&xs);
    let module = gemv_dp4a_batch_bytes(m as u32, k as u32, local, Carrier::Q5K, bt);
    let pipe = g.pipeline(&module, 6);
    let out = output_buffer(g, n * m);
    let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((m as u32).div_ceil(local), (n / bt as usize) as u32),
    };
    let got = unsafe {
        g.run(&[dispatch]);
        readback(g, out.buffer, n * m)
    };
    // the float face: within the epilogue bound on every cell
    let (mut w, mut rel, mut bound, mut off) = (0f64, 0f64, 0f64, 0usize);
    for (ci, act) in cols.iter().enumerate() {
        for r in 0..m {
            let e = exact[ci][r] as f64 * 2f64.powi(-64);
            let diff = (f64::from(got[ci * m + r]) - e).abs();
            off += usize::from(diff > 0.0);
            w = w.max(diff);
            rel = rel.max(diff / e.abs().max(1e-30));
            bound = bound.max(epilogue_bound(&p, r, act, k));
        }
    }
    println!(
        "{tag} float face (backend: {}): max abs {w:e}, max rel {rel:e}, cells off the exact value \
{off} of {}, worst epilogue bound {bound:e}",
        g.device_name(),
        n * m
    );
    assert!(
        w <= bound,
        "{tag}: max abs {w:e} exceeds the epilogue bound {bound:e}: the integer dot is not exact"
    );
    // the INTEGER face: unit (d, dmin), sx = 1, xs = 0 — every output the exact integer dot
    {
        let unit_dm = vec![0x0000_3c00u32; m * blocks]; // f16(1.0) | f16(0.0)
        let ones = vec![1f32; n * blocks];
        let zeros = vec![0f32; n * blocks];
        let unit_dmb = g.upload(&unit_dm);
        let oneb = g.upload(&ones);
        let zerob = g.upload(&zeros);
        let out2 = output_buffer(g, n * m);
        let dset2 = g.bind(&pipe, &[&wb, &xqb, &out2, &unit_dmb, &zerob, &oneb]);
        let dispatch2 = Dispatch {
            pipe,
            dset: dset2,
            groups: dispatch.groups,
        };
        let got2 = unsafe {
            g.run(&[dispatch2]);
            readback(g, out2.buffer, n * m)
        };
        let (mut peak, mut bad) = (0i64, 0usize);
        for (ci, act) in cols.iter().enumerate() {
            for r in 0..m {
                let (tot, pk) = integer_face(&p, r, act.codes(), k);
                peak = peak.max(pk);
                if got2[ci * m + r] as i64 != tot {
                    bad += 1;
                }
            }
        }
        assert!(
            peak < 1 << 24,
            "{tag}: the integer face's running partial {peak} is not f32-exact — narrow the \
activation codes (a fixture problem, not a kernel claim)"
        );
        assert_eq!(
            bad,
            0,
            "{tag}: {bad} of {} integer-face cells off the exact integer dot",
            n * m
        );
        println!(
            "{tag} integer face: bit-exact on all {} cells (peak running partial {peak} < 2^24)",
            n * m
        );
    }
    // the DETERMINISM pin: the same dispatch twice, bit for bit
    let again = unsafe {
        g.run(&[dispatch]);
        readback(g, out.buffer, n * m)
    };
    let differing = got
        .iter()
        .zip(&again)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "{tag}: the same input twice read {differing} differing cells"
    );
    println!(
        "{tag} determinism: 0 differing cells of {} on the same input twice",
        n * m
    );
    // the NEGATIVE CONTROL: the spread constant zeroed (the high-bit plane read dies) — the pin
    // must turn red: the mutated output differs from the oracle. If the kernel ignored the
    // fifth-bit plane the mutated module would read the same and this control would fail.
    {
        let mut words: Vec<u32> = module
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let hits: Vec<usize> = words
            .iter()
            .enumerate()
            .filter(|&(_, &x)| x == 0x0204_0810)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            hits.len(),
            1,
            "the spread constant must occur exactly once in the module (found {})",
            hits.len()
        );
        words[hits[0]] = 0;
        let mutated: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mpipe = g.pipeline(&mutated, 6);
        let mout = output_buffer(g, n * m);
        let mdset = g.bind(&mpipe, &[&wb, &xqb, &mout, &dmb, &xsb, &sxb]);
        let mdisp = Dispatch {
            pipe: mpipe,
            dset: mdset,
            groups: dispatch.groups,
        };
        let mgot = unsafe {
            g.run(&[mdisp]);
            readback(g, mout.buffer, n * m)
        };
        let red = mgot
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(
            red > 0,
            "{tag}: the mutated (high-bit plane dead) module read the SAME output — the pin \
would not catch a dead fifth-bit read"
        );
        println!(
            "{tag} mutation control (spread constant zeroed): {red} of {} cells differ — the pin \
turns red",
            n * m
        );
    }
}

#[test]
fn q5_k_batch_pins_the_host_fold() {
    let g = match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            println!("no Vulkan device ({e})");
            None
        }
    };
    if let Some(g) = g.as_ref() {
        println!("device: {}", g.device_name());
        if let Ok(want) = std::env::var("APEIRON_EXPECT_DEVICE") {
            assert!(
                g.device_name().contains(&want),
                "device '{}' does not match APEIRON_EXPECT_DEVICE='{want}'",
                g.device_name()
            );
        }
    }
    // the down shape (m = hidden rows, k = moe dff) and a wide-k shape; bt = 8 (the chain's
    // prefill_tile choice at this chart size), n a multiple of bt
    let raw = synth_raw(48, 512);
    run_pin(g.as_ref(), &raw, 48, 512, 16, 8, local_wg(), "synth-48x512");
    let raw2 = synth_raw(16, 2048);
    run_pin(
        g.as_ref(),
        &raw2,
        16,
        2048,
        16,
        8,
        local_wg(),
        "synth-16x2048",
    );
}

// ── 4. the real file rows ─────────────────────────────────────────────────────────────────────

#[test]
#[ignore = "reads a 35B shard; run on the box under the item lease"]
fn q5_k_batch_pins_the_real_file_rows() {
    let Ok(path) = std::env::var("Q5_K_GGUF") else {
        println!("SKIP: Q5_K_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let rows_n = std::env::var("Q5_K_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512);
    let g = match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            println!("no Vulkan device ({e}): the device legs are NOT RUN here");
            None
        }
    };
    if let Some(g) = g.as_ref() {
        println!("device: {}", g.device_name());
    }
    // the down projection's class: the 33 Q5_K ffn_down_exps tensors of the UD file, one per
    // class as the row pin walks them
    let mut seen = std::collections::HashSet::new();
    for t in gguf
        .header
        .tensors
        .iter()
        .filter(|t| t.ggml_type == GGML_TYPE_Q5_K)
    {
        let name = String::from_utf8_lossy(&t.name).to_string();
        let class = name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .map(|(_, rest)| rest)
            .unwrap_or(&name)
            .trim_end_matches(".weight")
            .to_string();
        if !seen.insert(class.clone()) {
            continue;
        }
        let k = t.dims[0] as usize;
        let raw = gguf.tensor_bytes(t).expect("tensor bytes");
        let rows = t.dims[1..].iter().product::<u64>().max(1) as usize;
        let m = rows_n.min(rows);
        run_pin(
            g.as_ref(),
            &raw[..m * (k / QK_K) * Q5_K_BLOCK_BYTES],
            m,
            k,
            16,
            8,
            local_wg(),
            &format!("real-{class}"),
        );
    }
    println!("real-file classes pinned: {}", seen.len());
}

// ── 5. the bench rows (the 33 down projections' shape) ────────────────────────────────────────

#[test]
#[ignore = "timed dispatches; run on the box under the item lease (flock item523-bench.lock)"]
fn q5_k_batch_bench_rows() {
    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("no Vulkan device ({e}): the bench is NOT RUN here");
            return;
        }
    };
    println!("device: {}", g.device_name());
    // the 35B UD-Q4_K_M file's expert down shape: m = hidden (2048), k = moe dff (512) — the 33
    // Q5_K ffn_down_exps tensors; real rows when Q5_K_GGUF is set, else the synthetic stream
    let (m, k, n) = (2048usize, 512usize, 64usize); // n = the pool's BATCH_ROWS
    let (lw, bt) = (local_wg(), 8u32);
    let blocks = k / 32;
    let raw: Vec<u8> = match std::env::var("Q5_K_GGUF") {
        Ok(path) => {
            let gguf = Gguf::open(&path).expect("gguf open");
            let t = gguf
                .header
                .tensors
                .iter()
                .find(|t| {
                    let name = String::from_utf8_lossy(&t.name).to_string();
                    name.contains("ffn_down_exps") && t.ggml_type == GGML_TYPE_Q5_K
                })
                .expect("a Q5_K ffn_down_exps tensor")
                .clone();
            let raw = gguf.tensor_bytes(&t).expect("tensor bytes");
            let rows = t.dims[1..].iter().product::<u64>().max(1) as usize;
            assert!(
                rows >= m,
                "the tensor carries {rows} rows, the bench wants {m}"
            );
            raw[..m * (k / QK_K) * Q5_K_BLOCK_BYTES].to_vec()
        }
        Err(_) => {
            println!("Q5_K_GGUF unset: the synthetic stream stands in (same shape)");
            synth_raw(m, k)
        }
    };
    let p = pack_q5_k_raw(&raw, m, k).expect("pack");
    let cols: Vec<Q8Activation> = (0..n)
        .map(|i| {
            Q8Activation::quantize(&activation_col(k, 0x708_0000 + i as u64 * 977))
                .expect("the activation quantizes")
        })
        .collect();
    let xq: Vec<u32> = cols
        .iter()
        .flat_map(|a| xq_deinterleaved(a.codes()))
        .collect();
    let sx: Vec<f32> = cols.iter().flat_map(|a| sx_faces(a, blocks)).collect();
    let xs: Vec<f32> = cols
        .iter()
        .flat_map(|a| {
            let sx = sx_faces(a, blocks);
            (0..blocks).map(move |b| {
                let sum: i64 = a.codes()[b * 32..(b + 1) * 32]
                    .iter()
                    .map(|&c| i64::from(c))
                    .sum();
                sx[b] * sum as f32
            })
        })
        .collect();
    let wb = g.upload(&p.words);
    let dmb = g.upload(&p.dm);
    let xqb = g.upload(&xq);
    let sxb = g.upload(&sx);
    let xsb = g.upload(&xs);
    const WARM: usize = 3;
    const REPS: usize = 10;
    // ── the submit floor: an empty command buffer, begin through wait ──
    let floor = {
        let mut ts = Vec::new();
        for _ in 0..REPS {
            let t0 = std::time::Instant::now();
            unsafe {
                let cb = g.vk.command_buffer();
                g.vk.begin(cb);
                nous::gpu::vulkan::check((g.vk.end_cb)(cb), "vkEndCommandBuffer");
                g.vk.submit_wait(cb);
            }
            ts.push(t0.elapsed());
        }
        ts
    };
    let fmt = |ts: &[std::time::Duration]| {
        let us: Vec<f64> = ts.iter().map(|t| t.as_secs_f64() * 1e6).collect();
        let (mn, mx) = (
            us.iter().cloned().fold(f64::INFINITY, f64::min),
            us.iter().cloned().fold(0.0, f64::max),
        );
        let mean = us.iter().sum::<f64>() / us.len() as f64;
        format!("mean {mean:.0} us, min {mn:.0}, max {mx:.0}")
    };
    println!(
        "submit floor (empty command buffer, {REPS} reps): {}",
        fmt(&floor)
    );
    // ── the batched device kernel ──
    let module = gemv_dp4a_batch_bytes(m as u32, k as u32, lw, Carrier::Q5K, bt);
    let pipe = g.pipeline(&module, 6);
    let out = output_buffer(&g, n * m);
    let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((m as u32).div_ceil(lw), (n / bt as usize) as u32),
    };
    let mut got: Option<Vec<f32>> = None;
    let batch_ts = {
        let mut ts = Vec::new();
        for rep in 0..WARM + REPS {
            let t0 = std::time::Instant::now();
            g.run(&[dispatch]);
            let el = t0.elapsed();
            if rep >= WARM {
                ts.push(el);
            }
            if rep == WARM {
                got = Some(unsafe { readback(&g, out.buffer, n * m) });
            }
        }
        ts
    };
    println!(
        "batch dp4a ({m}x{k}, bt={bt}, {n} rows/chunk, {REPS} reps): {}",
        fmt(&batch_ts)
    );
    // ── the per-row device path: the MoE row gemv the pool's Rows arm runs, n_used = n slots ──
    let row_ts = {
        let wpe = (WPB * k / 32 * m) as u32;
        let dmpe = (k / 32 * m) as u32;
        let spv = gemv_dp4a_moe_bytes(m as u32, k as u32, lw, Carrier::Q5K, wpe, dmpe, false, true);
        let rpipe = g.pipeline(&spv, 7);
        let sel = g.upload(&vec![0u32; n]);
        let rout = output_buffer(&g, n * m);
        let rdset = g.bind(&rpipe, &[&wb, &xqb, &rout, &dmb, &xsb, &sxb, &sel]);
        let rdisp = Dispatch {
            pipe: rpipe,
            dset: rdset,
            groups: ((m as u32).div_ceil(lw), n as u32),
        };
        let mut ts = Vec::new();
        for rep in 0..WARM + REPS {
            let t0 = std::time::Instant::now();
            g.run(&[rdisp]);
            let el = t0.elapsed();
            if rep >= WARM {
                ts.push(el);
            }
            if rep == WARM {
                let row_got = unsafe { readback(&g, rout.buffer, n * m) };
                // the same face the batch serves: the row path reads slot-strided activations of
                // the SAME columns — the outputs agree within the pin's epilogue bound (the
                // paths are not required to be bit-equal: different accumulation orders)
                let mut wd = 0f64;
                for (i, x) in row_got.iter().enumerate() {
                    wd = wd.max((f64::from(*x) - f64::from(got.as_ref().expect("read")[i])).abs());
                }
                println!(
                    "row-moe vs batch over the {n}x{m} face: max abs diff {wd:e} (the two \
accumulation orders beside each other)"
                );
            }
        }
        ts
    };
    println!(
        "row moe gemv ({m}x{k}, n_used={n}, {REPS} reps): {}",
        fmt(&row_ts)
    );
    // ── the host fastrow: row_dot_native over the whole n x m face (the host seam's cost) ──
    let host_ts = {
        let avx = std::env::var("Q5_K_AVX").map(|v| v == "1").unwrap_or(true);
        let mut ts = Vec::new();
        for rep in 0..1 + REPS {
            let t0 = std::time::Instant::now();
            for act in &cols {
                let xsums: Vec<i32> = (0..blocks)
                    .map(|b| {
                        act.codes()[b * 32..(b + 1) * 32]
                            .iter()
                            .map(|&c| i32::from(c))
                            .sum()
                    })
                    .collect();
                for r in 0..m {
                    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES
                        ..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
                    let _ = row_dot_native(
                        NATIVE_Q5_K,
                        row,
                        k / 256,
                        act.codes(),
                        act.scales(),
                        &xsums,
                        avx,
                    )
                    .expect("the serving face admits the row");
                }
            }
            let el = t0.elapsed();
            if rep >= 1 {
                ts.push(el);
            }
        }
        ts
    };
    println!(
        "host fastrow (row_dot_native, {n}x{m} row-dots, {REPS} reps): {}",
        fmt(&host_ts)
    );
    // ── the derived rows and the peak scratch ──
    let mean_us = |ts: &[std::time::Duration]| {
        ts.iter().map(|t| t.as_secs_f64()).sum::<f64>() / ts.len() as f64 * 1e6
    };
    let rows_s = |us: f64| n as f64 / (us * 1e-6);
    println!(
        "derived: expert-rows/s batch {:.0}, row-moe {:.0}, host {:.0} (a {n}-row chunk)",
        rows_s(mean_us(&batch_ts)),
        rows_s(mean_us(&row_ts)),
        rows_s(mean_us(&host_ts))
    );
    let chart_b = (WPB * blocks * m * 4) as u64;
    let dm_b = (blocks * m * 4) as u64;
    let batch_scratch =
        chart_b + dm_b + (n * k / 4 * 4) as u64 + 2 * (n * blocks * 4) as u64 + (n * m * 4) as u64;
    let row_scratch = chart_b
        + dm_b
        + (n * k / 4 * 4) as u64
        + 2 * (n * blocks * 4) as u64
        + (n * m * 4) as u64
        + (n * 4) as u64;
    println!(
        "peak scratch: batch {batch_scratch} B (chart {chart_b} + dm {dm_b} + act xq/sx/xs + out), \
row-moe {row_scratch} B (+ sel), host 0 B beyond the raw file bytes and the activation chart"
    );
}
