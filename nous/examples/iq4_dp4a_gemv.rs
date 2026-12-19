//! CPU/device identity for the IQ4 lattice carriers through the DP4A decode kernel
//! (`gemv_dp4a_dyn_bytes_sc(Carrier::IQ4_XS | IQ4_NL)`), beside the scalar GEMV at the same shape.
//!
//! REAL stored blocks: `IQ4_XS_RAW` is the staged stream of 136-byte `IQ4_XS` blocks (the 16
//! `ffn_{gate,up}_exps` tensors of layers 0-7 of the 35B); `m` rows of `k` weights each take
//! their `k/256` consecutive blocks, so row `r` is the real row of an expert. The activation is a
//! deterministic Q32.32 vector quantized ONCE by the engine's chart quantizer (`Q8Activation`), and
//! the same codes and scales go to the device (`XQ`, `SX`) and to the CPU carrier (`iq4_rows`, the
//! `KernelMode::Q8Act` row, exact in Q32.32). The device folds each 32-block's lattice·code dot in
//! int32, multiplies by the stored sub-scale byte in the integer ring, then by `d·sx` in f32 and
//! accumulates in f32: the integer sum is exact and the epilogue is the only rounding, so the max
//! abs and rel differences are stated, never asserted to zero. `IQ4_NL_RAW` runs the 18-byte form
//! the same way.
//!
//! Timing: the median of 21 device timings of one dispatch (decode shape, batch 1) for the DP4A
//! kernel and for the scalar GEMV over the same chart, as µs per row — the `tg128` decode reads
//! exactly this shape once per token.
//!
//! Run on a Vulkan host:
//! `IQ4_XS_RAW=<staged blocks> cargo run --release -p nous --features gpu,engine --locked --example iq4_dp4a_gemv`

#![cfg(feature = "gpu")]
#![allow(
    clippy::pedantic,
    missing_docs,
    reason = "GPU identity harness: the printed row is the artifact"
)]

use nous::engine::{iq4_rows, Q8Activation};
use nous::format::quant::{f16_to_f32, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, KVALUES_IQ4NL};
use nous::gpu::decode::pack::pack_iq4_xs_raw;
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::vulkan::{
    BufferCopy, Handle, ACCESS_HOST_READ, ACCESS_TRANSFER_WRITE, STAGE_HOST, STAGE_TRANSFER,
};
use nous::gpu::{Buffer, Dispatch, Gpu};

const LOCAL: u32 = 256;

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

/// A deterministic Q32.32 activation: `x[j] = (splitmix(j) mod 2^16 − 2^15)·2^12`, in [−8, 8);
/// `IQ4_DEBUG=onehot` puts `2^16` at lane 0 and 0 elsewhere, so a row's value is block 0's
/// `sx·d·sub·lattice[code_0]·xq_0` alone and nothing else.
fn activation(k: usize) -> Vec<i64> {
    if std::env::var("IQ4_DEBUG").as_deref() == Ok("onehot") {
        let mut x = vec![0i64; k];
        x[0] = 1 << 16;
        return x;
    }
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

/// The device activation faces from one chart: `XQ` (four int8 codes per u32, DEINTERLEAVED the
/// way the Q4 phase loop reads its nibbles — word `2c` holds codes `8c+{0,2,4,6}`, word `2c+1`
/// codes `8c+{1,3,5,7}`, the bench's `xq_q4_of`), `SX` (`S_b / 2^32` per block, exact: `S_b` is a
/// power of two) and `XS` (zeros: a lattice block has no min term, the kernel binds it and never
/// reads it).
fn faces(act: &Q8Activation) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let codes = act.codes();
    let mut xq = vec![0u32; codes.len().div_ceil(4)];
    for (c, chunk) in codes.as_chunks::<8>().0.iter().enumerate() {
        let b = |i: usize| u32::from(chunk[i] as u8);
        xq[2 * c] = b(0) | (b(2) << 8) | (b(4) << 16) | (b(6) << 24);
        xq[2 * c + 1] = b(1) | (b(3) << 8) | (b(5) << 16) | (b(7) << 24);
    }
    let sx = act
        .scales()
        .iter()
        .map(|&s| (s as f64 / 4294967296.0) as f32)
        .collect();
    (xq, sx, vec![0f32; act.scales().len()])
}

/// The DP4A identity at `[m, k]` on one chart: dispatch, read back, compare with the CPU carrier.
/// Prints the max abs and rel differences and the integer-exactness bound (every rounding is in
/// the epilogue: `|Σ_b fl(sx_b·fl(d_b·(sub_b·dot_b))) − Σ_b sx_b·d_b·sub_b·dot_b|`).
fn dp4a_identity(
    g: &Gpu,
    label: &str,
    ggml_type: u32,
    carrier: Carrier,
    raw: &[u8],
    m: usize,
    k: usize,
) {
    let row_bytes = if ggml_type == GGML_TYPE_IQ4_XS {
        (k / 256) * 136
    } else {
        (k / 32) * 18
    };
    assert!(
        raw.len() >= m * row_bytes,
        "{label}: the stream has {} bytes, {m} rows need {}",
        raw.len(),
        m * row_bytes
    );
    let pack = if ggml_type == GGML_TYPE_IQ4_XS {
        pack_iq4_xs_raw(&raw[..m * row_bytes], m, k).expect("pack IQ4_XS")
    } else {
        nous::gpu::decode::pack::pack_iq4_nl_raw(&raw[..m * row_bytes], m, k).expect("pack IQ4_NL")
    };
    assert!(
        pack.dmf.is_empty() && pack.cpu.is_empty(),
        "the stored block forms no f32"
    );
    let x = activation(k);
    let act = Q8Activation::quantize(&x).expect("the activation quantizes");
    let (xq, sx, xs) = faces(&act);
    let want = iq4_rows(ggml_type, &raw[..m * row_bytes], m, k, &act).expect("the CPU carrier");
    assert_eq!(want.len(), m);

    let wb = g.upload(&pack.words);
    let dmb = g.upload(&pack.dm);
    let xqb = g.upload(&xq);
    let xsb = g.upload(&xs);
    let sxb = g.upload(&sx);
    let out = output_buffer(g, m);
    let pipe = g.pipeline(
        &gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, LOCAL, 1, carrier, false),
        6,
    );
    let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((m as u32).div_ceil(LOCAL), 1),
    };
    let got = unsafe {
        g.run(&[dispatch]);
        readback(g, out.buffer, m)
    };
    let (mut worst, mut rel, mut bound) = (0f64, 0f64, 0f64);
    let debug = std::env::var_os("IQ4_DEBUG").is_some();
    for r in 0..m {
        let w = want[r] as f64 / 4294967296.0;
        let diff = (f64::from(got[r]) - w).abs();
        if debug && r < 8 {
            // the kernel's own arithmetic, emulated on the host in f32 block by block: the integer
            // dot, the sub-scale in the ring, then d, then sx, then the f32 accumulate
            let mut emu = 0f32;
            for (b, &sxb) in sx.iter().enumerate() {
                let dmw = pack.dm[b * m + r];
                let mut dot = 0i64;
                for j in 0..32 {
                    let kk = b * 32 + j;
                    let c =
                        ((pack.words[(kk / 8) * m + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                    dot += i64::from(KVALUES_IQ4NL[c]) * i64::from(act.codes()[kk]);
                }
                let sub = (dmw >> 16) as u8 as i8 as i32;
                emu += f16_to_f32(dmw as u16) * ((sub * dot as i32) as f32) * sxb;
            }
            eprintln!("row {r}: gpu {:e} emu {:e} cpu {:e}", got[r], emu, w);
        }
        worst = worst.max(diff);
        rel = rel.max(diff / w.abs().max(1e-30));
        // the epilogue's bound: three f32 roundings per block on terms of magnitude |sx·d·sub·dot|
        let mut terms = 0f64;
        let codes = act.codes();
        for (b, &scale) in act.scales().iter().enumerate() {
            let dmw = pack.dm[b * m + r];
            let d = f64::from(f16_to_f32(dmw as u16));
            let sub = f64::from((dmw >> 16) as u8 as i8);
            let mut dot = 0i64;
            for j in 0..32 {
                let kk = b * 32 + j;
                let c = ((pack.words[(kk / 8) * m + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                dot += i64::from(KVALUES_IQ4NL[c]) * i64::from(codes[kk]);
            }
            terms += (scale as f64 / 4294967296.0) * d * sub * dot as f64;
        }
        // the running f32 sum rounds once per block against its own magnitude, which the
        // triangle inequality bounds by the summed term magnitudes
        bound += terms.abs() * (k as f64 / 32.0) * f64::from(f32::EPSILON);
    }
    if debug {
        // the affine Q4 kernel on the SAME chart and activation (the lo term is 0: XS is zero):
        // d·sx·Σ nibble·xq, through the Q4 phase loop — isolates the block plumbing from the arm
        let pipe_q4 = g.pipeline(
            &gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, LOCAL, 1, Carrier::Q4, false),
            6,
        );
        let out_q4 = output_buffer(g, m);
        let dset_q4 = g.bind(&pipe_q4, &[&wb, &xqb, &out_q4, &dmb, &xsb, &sxb]);
        let got_q4 = unsafe {
            g.run(&[Dispatch {
                pipe: pipe_q4,
                dset: dset_q4,
                groups: ((m as u32).div_ceil(LOCAL), 1),
            }]);
            readback(g, out_q4.buffer, m)
        };
        for (r, &g4) in got_q4.iter().enumerate().take(8) {
            let mut emu = 0f32;
            for (b, &sxb) in sx.iter().enumerate() {
                let dmw = pack.dm[b * m + r];
                let mut dot = 0i64;
                for j in 0..32 {
                    let kk = b * 32 + j;
                    let c =
                        ((pack.words[(kk / 8) * m + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                    dot += c as i64 * i64::from(act.codes()[kk]);
                }
                emu += f16_to_f32(dmw as u16) * (dot as f32) * sxb;
            }
            eprintln!("row {r}: q4 gpu {g4:e} emu {emu:e}");
        }
    }
    println!(
        "{label}: m={m} k={k} DP4A vs CPU carrier (Q8Act chart): max abs {worst:e}, max rel {rel:e}, epilogue bound {bound:e}"
    );
    assert!(
        worst <= bound,
        "{label}: max abs {worst:e} exceeds the epilogue bound {bound:e}"
    );
    // timing: the DP4A decode kernel and the scalar GEMV over the same chart, median of 21
    let mut us = Vec::with_capacity(21);
    for _ in 0..21 {
        us.push(g.time(&[dispatch]));
    }
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let dp4a_med = us[us.len() / 2];
    // the scalar GEMV reads the chart column-major (8 rows per word) and the TRUE f32 activation
    let groups = m / 8;
    let mut fwords = vec![0u32; k * groups];
    for kk in 0..k {
        let shift = (kk % 8) as u32 * 4;
        let src = (kk / 8) * m;
        for r0 in 0..groups {
            let mut word = 0u32;
            for l in 0..8 {
                word |= ((pack.words[src + r0 * 8 + l] >> shift) & 0xF) << (l as u32 * 4);
            }
            fwords[kk * groups + r0] = word;
        }
    }
    let xf: Vec<f32> = x
        .iter()
        .map(|&v| (v as f64 / 4294967296.0) as f32)
        .collect();
    let xzeros = vec![0f32; k / 32];
    let fwb = g.upload(&fwords);
    let xfb = g.upload(&xf);
    let xszb = g.upload(&xzeros);
    let out2 = output_buffer(g, m);
    let pipe2 = g.pipeline(&gemv_bytes(m as u32, k as u32, 64, 1, carrier), 5);
    let dset2 = g.bind(&pipe2, &[&fwb, &xfb, &out2, &dmb, &xszb]);
    let dispatch2 = Dispatch {
        pipe: pipe2,
        dset: dset2,
        groups: ((m as u32).div_ceil(64), 1),
    };
    let mut us = Vec::with_capacity(21);
    for _ in 0..21 {
        us.push(g.time(&[dispatch2]));
    }
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let scalar_med = us[us.len() / 2];
    let bytes = (pack.words.len() * 4 + pack.dm.len() * 4) as f64;
    println!(
        "{label}: m={m} k={k} decode shape (batch 1): DP4A {:.3} us/row ({:.1} GB/s chart read), scalar GEMV {:.3} us/row ({:.1} GB/s); median of 21",
        dp4a_med / m as f64,
        bytes / dp4a_med * 1e-3,
        scalar_med / m as f64,
        bytes / scalar_med * 1e-3,
    );
}

fn main() {
    let g = Gpu::new().expect("Vulkan device");
    println!("device: {}", g.device_name());
    if let Ok(path) = std::env::var("IQ4_XS_RAW") {
        let raw = std::fs::read(path).expect("read IQ4_XS_RAW");
        println!(
            "IQ4_XS staged stream: {} bytes, {} blocks",
            raw.len(),
            raw.len() / 136
        );
        if std::env::var("IQ4_DEBUG").as_deref() == Ok("onehot") {
            // one 256-super-block a row: every term of the fold is visible
            let m = 8usize;
            let k = 256usize;
            let pack = pack_iq4_xs_raw(&raw[..m * 136 * 8], m, k).expect("pack");
            let x = activation(k);
            let act = Q8Activation::quantize(&x).expect("quantize");
            let want = iq4_rows(GGML_TYPE_IQ4_XS, &raw[..m * 136 * 8], m, k, &act).expect("cpu");
            let (xq, sx, xs) = faces(&act);
            let wb = g.upload(&pack.words);
            let dmb = g.upload(&pack.dm);
            let xqb = g.upload(&xq);
            let xsb = g.upload(&xs);
            let sxb = g.upload(&sx);
            let out = output_buffer(&g, m);
            let pipe = g.pipeline(
                &gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, LOCAL, 1, Carrier::IQ4_XS, false),
                6,
            );
            let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
            let got = unsafe {
                g.run(&[Dispatch {
                    pipe,
                    dset,
                    groups: (1, 1),
                }]);
                readback(&g, out.buffer, m)
            };
            // the affine Q4 kernel on the SAME chart and activation: d·sx·Σ code·xq (the lo term
            // is 0: XS is zero) — the lattice-free expectation, through OpSUDot
            let pipe_q4 = g.pipeline(
                &gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, LOCAL, 1, Carrier::Q4, false),
                6,
            );
            let dset_q4 = g.bind(&pipe_q4, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
            let got_q4 = unsafe {
                g.run(&[Dispatch {
                    pipe: pipe_q4,
                    dset: dset_q4,
                    groups: (1, 1),
                }]);
                readback(&g, out.buffer, m)
            };
            for r in 0..m {
                let dmw = pack.dm[r];
                let c0 = (pack.words[r] & 0xF) as usize;
                let d = f64::from(f16_to_f32(dmw as u16));
                let sub = f64::from((dmw >> 16) as u8 as i8);
                let sxf = sx[0] as f64;
                let want_q4 = d * sxf * (c0 as f64) * 64.0;
                let want_iq4 = want_q4 * sub * f64::from(KVALUES_IQ4NL[c0]) / c0 as f64;
                println!(
                    "row {r}: iq4 got {:e} want {:e} ({:.4}x) | q4 got {:e} want {:e} ({:.4}x) | code0 {c0} lattice {} d {d:e} sub {sub} xq0 64",
                    got[r],
                    want[r] as f64 / 4294967296.0,
                    f64::from(got[r]) / (want[r] as f64 / 4294967296.0),
                    got_q4[r],
                    want_q4,
                    f64::from(got_q4[r]) / want_q4,
                    KVALUES_IQ4NL[c0],
                );
                let _ = want_iq4;
            }
            return;
        }
        // one expert's gate/up at a time: m = 512 rows of k = 2048 (8 blocks a row), 8 experts
        dp4a_identity(
            &g,
            "IQ4_XS real blocks (expert 0)",
            GGML_TYPE_IQ4_XS,
            Carrier::IQ4_XS,
            &raw,
            512,
            2048,
        );
        dp4a_identity(
            &g,
            "IQ4_XS real blocks (experts 0-7)",
            GGML_TYPE_IQ4_XS,
            Carrier::IQ4_XS,
            &raw,
            4096,
            2048,
        );
    }
    if let Ok(path) = std::env::var("IQ4_NL_RAW") {
        let raw = std::fs::read(path).expect("read IQ4_NL_RAW");
        println!(
            "IQ4_NL staged stream: {} bytes, {} blocks",
            raw.len(),
            raw.len() / 18
        );
        dp4a_identity(
            &g,
            "IQ4_NL real blocks",
            GGML_TYPE_IQ4_NL,
            Carrier::IQ4_NL,
            &raw,
            512,
            2048,
        );
    }
}
