//! The Q5_K MoE DP4A kernel on REAL expert rows (Orca item 758; the kernel is item 728's).
//!
//! `gemv_dp4a_moe_bytes` carries the Q5_K arm (`Carrier::Q5K`) since PR 136, and until this test
//! it had only the SPIR-V validity check: a numerically unmeasured kernel that item 708's
//! experts-on-device wiring will use for the Q5_K expert down-projections of the UD file. This
//! file scores it on the real Q5_K expert rows of the UD-Q4_K_M shard 1 (`d37d1909…`, the
//! `ffn_down_exps` tensors, 512-row slabs) against three oracles, per expert:
//!
//! 1. the exact `i128` fold of the STORED block (`Σ_b sx_b·(d·sc_b·dot_b − dmin·m_b·xsum_b)`,
//!    every factor whole in Q32.32) within the DP4A epilogue's rounding bound;
//! 2. the serving CPU carrier `chart_native::row_dot_native`, bit for bit (it returns the fold);
//! 3. the DENSE Q5_K DP4A kernel (`gemv_dp4a_dyn_bytes_sc`) on the same expert's chart, bit for
//!    bit: the MoE dispatch of one expert IS the dense kernel on that expert's weight.
//!
//! The routed chart is the host loader's layout: each expert's chart is a contiguous run of
//! `words_per_expert` code words and `dm_per_expert` scale words, and `SEL = [1, 0]` binds the
//! slots to the experts out of order, so an expert stride that landed on the neighbour would read
//! the right shape and the wrong scales. The MoE output's bit pattern is folded into a FNV-1a
//! digest: it is a real assertion on the RTX 3060 and the RTX 3090 Ti (the same digits on both
//! cards is the requirement; the two cards must print the pinned value) and is printed, not
//! asserted, on another device (llvmpipe's f32 epilogue is allowed to differ).
//!
//! `Q5_K_GGUF=<UD shard 1> [Q5_K_GGUF_SHA256=<sha>] cargo test --release --locked -p nous
//! --features gpu[,expand-count] --test q5_k_moe_gemv -- --ignored --nocapture --test-threads 1`
//! Routed through `tools/gpu-correctness-gate.sh` beside the Q5_K pins. The counting pin (0 f32
//! expansions through both kernels) is asserted when the `expand-count` feature is on.
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the printed rows are the artifact, as in the other GPU tests"
)]

use nous::engine::chart_native::{row_dot_native, GGML_TYPE_Q5_K as NATIVE_Q5_K};
use nous::engine::Q8Activation;
use nous::format::gguf::{host_read_at, Gguf, TensorDesc};
use nous::format::quant::{f16_to_f32, GGML_TYPE_Q5_K, Q5_K_BLOCK_BYTES, QK_K};
use nous::gpu::decode::pack::{pack_q5_k_raw, Proj};
use nous::gpu::simt::{gemv_dp4a_dyn_bytes_sc, gemv_dp4a_moe_bytes, Carrier};
use nous::gpu::vulkan::{
    BufferCopy, Handle, ACCESS_HOST_READ, ACCESS_TRANSFER_WRITE, STAGE_HOST, STAGE_TRANSFER,
};
use nous::gpu::{Buffer, Dispatch, Gpu};

/// The UD-Q4_K_M shard 1 (`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`): the real expert rows.
const UD_SHA: &str = "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433";
/// The 512-row slab: the chain pin's row count, one `Q5_K_ROWS` of an expert.
const M: usize = 512;
const LOCAL: u32 = 256;
const WPB: usize = 6; // Carrier::Q5K.words_per_block()

// The counting pin is real only when the counter is compiled in (the gate's PINS run passes
// `expand-count`); without it the reads are a constant 0 and the assertion is the ordinary one.
#[cfg(feature = "expand-count")]
fn expansions() -> u64 {
    nous::format::expand_count::get()
}
#[cfg(not(feature = "expand-count"))]
fn expansions() -> u64 {
    0
}
#[cfg(feature = "expand-count")]
fn take_expansions() -> u64 {
    nous::format::expand_count::take()
}
#[cfg(not(feature = "expand-count"))]
fn take_expansions() -> u64 {
    0
}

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

unsafe fn readback(g: &Gpu, src: Handle, n: usize) -> Vec<f32> {
    let (rb, ptr) = g.host_read_buffer(n * 4);
    let cb = g.vk.command_buffer();
    g.vk.begin(cb);
    let region = BufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size: (n * 4) as u64,
    };
    (g.vk.copy_buffer)(cb, src, rb.buffer, 1, &region);
    g.vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
    nous::gpu::vulkan::check((g.vk.end_cb)(cb), "vkEndCommandBuffer");
    g.vk.submit_wait(cb);
    std::slice::from_raw_parts(ptr.cast::<f32>(), n).to_vec()
}

/// The device, or a printed SKIP. `APEIRON_EXPECT_DEVICE` asserts which device a run is evidence
/// for (the gate sets `3060` on the box).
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

/// A deterministic Q32.32 activation in [−8, 8): `x[j] = (splitmix(j) mod 2^16 − 2^15)·2^12`.
fn activation(k: usize) -> Vec<i64> {
    (0..k)
        .map(|j| {
            let mut z = (j as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x6764);
            z ^= z >> 31;
            let v = (z % 65_536) as i64 - 32_768;
            v << 12
        })
        .collect()
}

/// The int8 activation chart in the DP4A phase loop's DEINTERLEAVED word order (the Q4 family,
/// `dpw = 2`, which `Carrier::Q5K` rides): word `2c + l`, lane `i` holds code `8c + 2i + l`.
fn xq_deinterleaved(codes: &[i8]) -> Vec<u32> {
    let words = codes.len() / 4;
    (0..words)
        .map(|w| {
            let (c, l) = (w / 2, w % 2);
            (0..4usize)
                .map(|i| u32::from(codes[8 * c + 2 * i + l] as u8) << (8 * i as u32))
                .sum()
        })
        .collect()
}

/// The activation faces: `XQ` in the phase loop's deinterleaved order; `SX = S_b / 2^32`;
/// `XS = sx_b·Σxq_b` (the affine intercept's term).
fn faces(act: &Q8Activation) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let codes = act.codes();
    let xq = xq_deinterleaved(codes);
    let sx: Vec<f32> = act
        .scales()
        .iter()
        .map(|&s| (s as f64 / 4294967296.0) as f32)
        .collect();
    let xs = (0..codes.len() / 32)
        .map(|b| {
            let sum: i64 = codes[b * 32..(b + 1) * 32]
                .iter()
                .map(|&c| i64::from(c))
                .sum();
            sx[b] * sum as f32
        })
        .collect();
    (xq, sx, xs)
}

/// `f32` → Q32.32 for a value whole there (`f16` times at most a six-bit integer), i128 units.
#[inline]
fn q32(v: f32) -> i128 {
    let s = f64::from(v) * 4_294_967_296.0;
    debug_assert!(s.fract() == 0.0, "{v} is whole in Q32.32");
    s as i128
}

/// The exact fold of one row of the STORED blocks against the activation chart, in units of
/// 2^-64: `Σ_b sx_b·(d_b·Σ_j q_j·xq_j + lo_b·Σ_j xq_j)` with `d_b = d·sc`, `lo_b = −dmin·m`.
fn exact_row(raw: &[u8], k: usize, r: usize, act: &Q8Activation) -> i128 {
    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
    let mut acc = 0i128;
    for b in 0..k / 32 {
        let blk = &row[b / 8 * Q5_K_BLOCK_BYTES..(b / 8 + 1) * Q5_K_BLOCK_BYTES];
        let (g, l0) = (b % 8, 32 * (b % 8));
        let d = f16_to_f32(nous::format::quant::q5_k_d(blk).expect("d"));
        let dmin = f16_to_f32(nous::format::quant::q5_k_dmin(blk).expect("dmin"));
        let (sc, m) = nous::format::quant::q5_k_scale_mins(blk).expect("pairs")[g];
        let codes = nous::format::quant::q5_k_codes(blk).expect("codes");
        let d_b = q32(d) * i128::from(sc);
        let lo_b = -(q32(dmin) * i128::from(m));
        let (mut dot, mut xsum) = (0i128, 0i128);
        for j in 0..32 {
            dot += i128::from(codes[l0 + j]) * i128::from(act.codes()[b * 32 + j]);
            xsum += i128::from(act.codes()[b * 32 + j]);
        }
        acc += i128::from(act.scales()[b]) * (d_b * dot + lo_b * xsum);
    }
    acc
}

/// One 32-lane block's stored face as the chart holds it.
struct BlockFace {
    d: f32,
    dmin: f32,
    sc: u32,
    m: u32,
    hi: u32,
    nib: [u32; 4],
}

#[inline]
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

#[inline]
fn code_of(f: &BlockFace, j: usize) -> u32 {
    let nib = (f.nib[j / 8] >> (4 * (j % 8) as u32)) & 0xF;
    nib | (((f.hi >> j) & 1) << 4)
}

/// The exact fold read from the CHART's words and `dm` (the CPU carrier's arithmetic, in i128).
fn exact_chart_row(p: &Proj, r: usize, act: &Q8Activation) -> i128 {
    let mut acc = 0i128;
    for b in 0..p.k / 32 {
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

/// The DP4A epilogue's rounding bound for one row: every block term is `fl(fl(d·(sc·dot))·sx) +
/// fl(−(dmin·m)·xs)`, summed with one rounding per block against the running magnitude.
fn epilogue_bound(p: &Proj, r: usize, act: &Q8Activation) -> f64 {
    let eps = f64::from(f32::EPSILON);
    let blocks = p.k / 32;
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

fn class_of(t: &TensorDesc) -> String {
    let name = String::from_utf8_lossy(&t.name);
    let rest = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .map(|(_, rest)| rest)
        .unwrap_or(&name);
    rest.trim_end_matches(".weight").to_string()
}

fn sha256_file(path: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path).expect("open");
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 24];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf).expect("read");
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// FNV-1a over the u32 bit patterns, in order: the digits the two cards must share.
fn digest_word(h: &mut u64, w: u32) {
    for byte in w.to_le_bytes() {
        *h ^= u64::from(byte);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// The MoE digest pinned from the RTX 3060 run; the RTX 3090 Ti must print the same value.
/// (0xafda241ae4a7fec7, 33,792 routed rows over the 33 Q5_K `ffn_down_exps` tensors of the UD
/// shard 1 at d37d1909; llvmpipe prints a different digest, its f32 epilogue.)
const MOE_DIGEST_NVIDIA: u64 = 0xafda_241a_e4a7_fec7;

#[test]
#[ignore = "reads a 35B shard and a Vulkan device: run in release with --ignored and Q5_K_GGUF"]
fn q5_k_moe_dp4a_against_the_exact_fold_and_the_dense_kernel() {
    let Ok(path) = std::env::var("Q5_K_GGUF") else {
        println!("SKIP: Q5_K_GGUF not set");
        return;
    };
    let Some(g) = device() else { return };
    let gguf = Gguf::open(&path).expect("gguf open");
    let sha = std::env::var("Q5_K_GGUF_SHA256").unwrap_or_else(|_| sha256_file(&path));
    assert_eq!(
        sha, UD_SHA,
        "the real expert rows are the UD-Q4_K_M shard 1"
    );
    let tensors: Vec<TensorDesc> = gguf
        .header
        .tensors
        .iter()
        .filter(|t| t.ggml_type == GGML_TYPE_Q5_K && class_of(t) == "ffn_down_exps")
        .cloned()
        .collect();
    assert_eq!(tensors.len(), 33, "the UD file's 33 Q5_K ffn_down_exps");
    let mut price = 0usize;
    let mut worst = (0f64, 0f64); // DP4A max abs, its epilogue bound
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let t0 = std::time::Instant::now();
    for t in &tensors {
        let k = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let per_expert = t.dims[1] as usize; // expert stride in rows
        let blocks = k / QK_K;
        let raw_row = blocks * Q5_K_BLOCK_BYTES;
        assert!(rows >= 2 * per_expert && per_expert >= M);
        // two experts' first 512 rows, read straight from the shard
        let slab = |e: usize| -> Vec<u8> {
            host_read_at(
                &path,
                gguf.header.data0 + t.offset + (e * per_expert * raw_row) as u64,
                M * raw_row,
            )
            .expect("read the expert slab")
        };
        let packs: Vec<Proj> = (0..2)
            .map(|e| pack_q5_k_raw(&slab(e), M, k).expect("the raw packer pack_group calls"))
            .collect();
        let x = activation(k);
        let act = Q8Activation::quantize(&x).expect("the activation quantizes");
        let xsums: Vec<i32> = (0..k / 32)
            .map(|b| {
                act.codes()[b * 32..(b + 1) * 32]
                    .iter()
                    .map(|&c| i32::from(c))
                    .sum()
            })
            .collect();
        // 1/2: the exact i128 fold of the stored block, the chart's fold and the CPU carrier
        let mut exact: Vec<Vec<i128>> = Vec::new();
        for (e, p) in packs.iter().enumerate() {
            let raw = slab(e);
            let mut rows_e = Vec::with_capacity(M);
            for r in 0..M {
                let stored = exact_row(&raw, k, r, &act);
                let chart = exact_chart_row(p, r, &act);
                assert_eq!(
                    chart, stored,
                    "expert {e} row {r}: the chart is the stored block"
                );
                let row = &raw[r * raw_row..(r + 1) * raw_row];
                let native = row_dot_native(
                    NATIVE_Q5_K,
                    row,
                    k / 256,
                    act.codes(),
                    act.scales(),
                    &xsums,
                    true,
                )
                .expect("the serving face admits the row");
                assert_eq!(
                    native, stored,
                    "expert {e} row {r}: the CPU carrier is the fold"
                );
                rows_e.push(stored);
            }
            exact.push(rows_e);
        }
        let _ = take_expansions();
        let (xq, sx, xs) = faces(&act);
        let xqb = g.upload(&xq);
        let xsb = g.upload(&xs);
        let sxb = g.upload(&sx);
        // the routed chart: expert e's chart contiguous, as the host loader keeps it
        let words: Vec<u32> = packs.iter().flat_map(|p| p.words.iter().copied()).collect();
        let dm: Vec<u32> = packs.iter().flat_map(|p| p.dm.iter().copied()).collect();
        let wpe = packs[0].words.len() as u32;
        let dmpe = packs[0].dm.len() as u32;
        let wb = g.upload(&words);
        let dmb = g.upload(&dm);
        let sel = g.upload(&[1u32, 0u32]);
        let out = output_buffer(&g, 2 * M);
        let pipe = g.pipeline(
            &gemv_dp4a_moe_bytes(
                M as u32,
                k as u32,
                LOCAL,
                Carrier::Q5K,
                wpe,
                dmpe,
                false,
                false,
            ),
            7,
        );
        let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb, &sel]);
        let exp_before = expansions();
        let got = unsafe {
            g.run(&[Dispatch {
                pipe,
                dset,
                groups: ((M as u32).div_ceil(LOCAL), 2),
            }]);
            readback(&g, out.buffer, 2 * M)
        };
        assert_eq!(
            expansions(),
            exp_before,
            "the Q5_K MoE kernel expanded f32 weights"
        );
        for (s, &e) in [1usize, 0usize].iter().enumerate() {
            // 3: the DENSE Q5_K kernel on this expert's chart, bit for bit
            let p = &packs[e];
            let dwb = g.upload(&p.words);
            let ddmb = g.upload(&p.dm);
            let dout = output_buffer(&g, M);
            let dpipe = g.pipeline(
                &gemv_dp4a_dyn_bytes_sc(M as u32, k as u32, LOCAL, 1, Carrier::Q5K, false),
                6,
            );
            let ddset = g.bind(&dpipe, &[&dwb, &xqb, &dout, &ddmb, &xsb, &sxb]);
            let dense = unsafe {
                g.run(&[Dispatch {
                    pipe: dpipe,
                    dset: ddset,
                    groups: ((M as u32).div_ceil(LOCAL), 1),
                }]);
                readback(&g, dout.buffer, M)
            };
            let mut off = 0usize;
            let mut w = 0f64;
            let mut bound = 0f64;
            for r in 0..M {
                if got[s * M + r].to_bits() != dense[r].to_bits() {
                    off += 1;
                }
                let want = exact[e][r] as f64 * 2f64.powi(-64);
                let delta = (f64::from(got[s * M + r]) - want).abs();
                w = w.max(delta);
                bound = bound.max(epilogue_bound(p, r, &act));
            }
            assert_eq!(
                off, 0,
                "slot {s} (expert {e}): the MoE dispatch differs from the dense kernel on {off} of {M} rows"
            );
            assert!(
                w <= bound,
                "slot {s} (expert {e}): max abs {w:e} exceeds the epilogue bound {bound:e}"
            );
            worst = (worst.0.max(w), worst.1.max(bound));
        }
        for &v in &got {
            digest_word(&mut digest, v.to_bits());
        }
        price += 2 * M;
        println!(
            "{} [{k}, {} rows, {per_expert}/expert]: 2 x {M} rows, MoE == dense bit for bit on both slots, within the epilogue bound; digest so far {digest:#018x}",
            String::from_utf8_lossy(&t.name),
            t.dims[1..]
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("*"),
        );
    }
    println!(
        "{price} routed rows over {} Q5_K ffn_down_exps tensors in {:.1} s: worst max abs {:e} against worst bound {:e}; f32 expansions {}",
        tensors.len(),
        t0.elapsed().as_secs_f64(),
        worst.0,
        worst.1,
        expansions()
    );
    println!(
        "Q5_K MoE digest {digest:#018x} (device: {})",
        g.device_name()
    );
    assert_eq!(
        take_expansions(),
        0,
        "THE PIN: the Q5_K MoE and dense kernels formed no f32 weight"
    );
    // The same digits on the two cards is the requirement: both NVIDIA devices must print the
    // pinned digest. llvmpipe's f32 epilogue may differ, so it is printed, not asserted.
    if g.device_name().contains("RTX 3060") || g.device_name().contains("RTX 3090 Ti") {
        assert_eq!(
            digest, MOE_DIGEST_NVIDIA,
            "the RTX 3060 / RTX 3090 Ti MoE digits moved"
        );
    }
}
