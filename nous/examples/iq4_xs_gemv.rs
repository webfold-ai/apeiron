//! CPU/Vulkan identity for the `IQ4_XS` carrier in the one GEMV builder.
//!
//! A small `[m, k]` chart is packed from f32 by the real `pack_iq4_xs_f32` (the Q4 nibble plane
//! indexing the fixed `IQ4_NL` lattice, with `(d, sub)` per 32-block), dispatched through
//! `gemv_bytes(Carrier::IQ4_XS)` on the Vulkan device, and read back. The reference is the exact
//! f64 evaluation of the same chart (`d·sub·lattice[code]·x`); `d` is a power of two and `x` a
//! small integer, so every f32 partial is exact and the identity is asserted bit for bit.
//!
//! `dm` is bound as u32 words in the STORED layout — `f16(d) | sub<<16 | sub<<24` (`pack_iq4_xs_raw`,
//! `IQ4_SHAPE` blocks from `IQ4_XS_RAW`) — and the kernel derives `d` and the signed sub-scale
//! itself; no f32 scale pair exists on the host. `IQ4_NL_RAW` runs the 18-byte form the same way.
//!
//! Run on a Vulkan host: `cargo run --release --features gpu --locked --example iq4_xs_gemv`.

#![cfg(feature = "gpu")]
#![allow(
    clippy::pedantic,
    missing_docs,
    reason = "GPU identity harness: the printed row is the artifact"
)]

use nous::gpu::decode::pack::pack_iq4_xs_f32;
use nous::gpu::simt::{gemv_bytes, Carrier};
use nous::gpu::vulkan::{
    check, BufferCopy, Handle, ACCESS_HOST_READ, ACCESS_TRANSFER_WRITE, STAGE_HOST, STAGE_TRANSFER,
};
use nous::gpu::{Buffer, Dispatch, Gpu};

const M: usize = 8;
const K: usize = 256;
const LOCAL: u32 = 64;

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
    check((g.vk.end_cb)(cb), "vkEndCommandBuffer");
    g.vk.submit_wait(cb);
    std::slice::from_raw_parts(ptr.cast::<f32>(), n).to_vec()
}

fn main() {
    let g = Gpu::new().expect("Vulkan device");
    println!("device: {}", g.device_name());

    // Deterministic small integer weights, so the lattice codes cover the whole table.
    let weights: Vec<f32> = (0..M * K)
        .map(|i| (((i * 37 + 11) % 251) as f32) - 125.0)
        .collect();
    let rows: Vec<&[f32]> = (0..M).map(|r| &weights[r * K..(r + 1) * K]).collect();
    let proj = pack_iq4_xs_f32(&rows, K, true);
    assert_eq!(proj.words.len(), M * K / 8);
    assert_eq!(proj.dm.len(), M * K / 32);
    assert!(
        proj.dmf.is_empty(),
        "the f32 re-chart forms no f32 scale pair"
    );

    // Element-major repack: `gemv_module`'s chart decode walks one element at a time.
    let groups = M / 8;
    let mut fwords = vec![0u32; K * groups];
    for kk in 0..K {
        let shift = (kk % 8) as u32 * 4;
        let src = (kk / 8) * M;
        for r0 in 0..groups {
            let mut word = 0u32;
            for l in 0..8 {
                let q = (proj.words[src + r0 * 8 + l] >> shift) & 0xF;
                word |= q << (l as u32 * 4);
            }
            fwords[kk * groups + r0] = word;
        }
    }

    let x: Vec<f32> = (0..K).map(|j| ((j % 9) as f32) - 4.0).collect();
    let xs = vec![0f32; K / 32];

    let wb = g.upload(&fwords);
    let xb = g.upload(&x);
    let dmb = g.upload(&proj.dm);
    let xsb = g.upload(&xs);
    let out = output_buffer(&g, M);

    let pipe = g.pipeline(
        &gemv_bytes(M as u32, K as u32, LOCAL, 1, Carrier::IQ4_XS),
        5,
    );
    let dset = g.bind(&pipe, &[&wb, &xb, &out, &dmb, &xsb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((M as u32).div_ceil(LOCAL), 1),
    };
    g.run(&[dispatch]);
    let got = unsafe { readback(&g, out.buffer, M) };

    let mut worst = 0f64;
    for (r, &gv) in got.iter().enumerate().take(M) {
        let want: f64 = (0..K)
            .map(|j| f64::from(proj.cpu[r * K + j]) * f64::from(x[j]))
            .sum();
        let diff = (f64::from(gv) - want).abs();
        worst = worst.max(diff);
        println!("row {r}: got {:e} want {:e}", gv, want);
        assert_eq!(gv, want as f32, "row {r} is not the exact chart fold");
    }
    println!("CPU/Vulkan identity: max abs diff {worst:e} over {M} rows, k={K}");
    if let Ok(path) = std::env::var("IQ4_XS_RAW") {
        let raw = std::fs::read(path).expect("read IQ4_XS_RAW");
        let shape: Vec<usize> = std::env::var("IQ4_SHAPE")
            .ok()
            .map(|v| {
                v.split_whitespace()
                    .filter_map(|t| t.parse().ok())
                    .collect()
            })
            .filter(|v: &Vec<usize>| v.len() == 2)
            .unwrap_or_else(|| vec![8, 8192]);
        real_rows(&g, &raw, shape[0], shape[1]);
    }
    if let Ok(path) = std::env::var("IQ4_NL_RAW") {
        let raw = std::fs::read(path).expect("read IQ4_NL_RAW");
        real_rows_nl(&g, &raw, 8, 256);
    }
    bench(&g, 8, 8192);
    bench(&g, 512, 2048);
}

/// The same identity over REAL stored blocks: `m` rows, `k/32` 32-lane chart blocks each,
/// built from the staged `IQ4_XS` stream. Row `r` takes block `(cb/8)·m + r` of each group of
/// eight, so every row reads real `d`, signed sub-scales and codes. `dm` is the stored word
/// (`f16(d) | sub<<16 | sub<<24`, the sign-extended byte), and the kernel derives the sub-scale.
/// Prints the median GPU time per row, the effective weight-read GB/s, the TFLOP/s, and the max
/// abs and rel diffs against the exact f64 fold.
fn real_rows(g: &Gpu, raw: &[u8], m: usize, k: usize) {
    use nous::format::quant::{f16_to_f32, KVALUES_IQ4NL};
    assert!(m.is_multiple_of(8), "the carrier packs eight rows per word");
    assert!(k.is_multiple_of(32));
    let cb_n = k / 32;
    let need_blocks = (cb_n / 8) * m;
    assert!(raw.len() / 136 >= need_blocks, "the stream has the blocks");
    let mut words = vec![0u32; (k / 8) * m];
    let mut dm = vec![0u32; m * cb_n];
    let (mut dmax, mut submax) = (0f64, 0f64);
    for cb in 0..cb_n {
        let (rb, ib) = (cb / 8, cb % 8);
        for r in 0..m {
            let o = (rb * m + r) * 136;
            let blk = &raw[o..o + 136];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let sh = u16::from_le_bytes([blk[2], blk[3]]);
            let lo = (blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF;
            let hi = ((sh >> (2 * ib)) & 3) as u8;
            let sub = i32::from(lo | (hi << 4)) - 32;
            let qs = &blk[8 + 16 * ib..8 + 16 * ib + 16];
            let sub_b = u32::from(sub as i8 as u8);
            dm[cb * m + r] =
                u32::from(nous::gpu::decode::pack::f32_to_f16(d)) | (sub_b << 16) | (sub_b << 24);
            dmax = dmax.max(d as f64);
            submax = submax.max(sub as f64);
            for (j, &byte) in qs.iter().enumerate() {
                let c0 = usize::from(byte & 0xF);
                let c1 = usize::from(byte >> 4);
                let kk = cb * 32 + j;
                words[(kk / 8) * m + r] |= (c0 as u32) << ((kk % 8) as u32 * 4);
                let kk2 = kk + 16;
                words[(kk2 / 8) * m + r] |= (c1 as u32) << ((kk2 % 8) as u32 * 4);
            }
        }
    }
    // element-major repack
    let groups = m / 8;
    let mut fwords = vec![0u32; k * groups];
    for kk in 0..k {
        let shift = (kk % 8) as u32 * 4;
        let src = (kk / 8) * m;
        for r0 in 0..groups {
            let mut word = 0u32;
            for l in 0..8 {
                word |= ((words[src + r0 * 8 + l] >> shift) & 0xF) << (l as u32 * 4);
            }
            fwords[kk * groups + r0] = word;
        }
    }
    let x: Vec<f32> = (0..k).map(|j| ((j % 9) as f32) - 4.0).collect();
    let xs = vec![0f32; k / 32];
    let wb = g.upload(&fwords);
    let xb = g.upload(&x);
    let dmb = g.upload(&dm);
    let xsb = g.upload(&xs);
    let out = output_buffer(g, m);
    let pipe = g.pipeline(
        &gemv_bytes(m as u32, k as u32, LOCAL, 1, Carrier::IQ4_XS),
        5,
    );
    let dset = g.bind(&pipe, &[&wb, &xb, &out, &dmb, &xsb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((m as u32).div_ceil(LOCAL), 1),
    };
    let got = unsafe {
        g.run(&[dispatch]);
        readback(g, out.buffer, m)
    };
    let mut us = Vec::with_capacity(5);
    for _ in 0..5 {
        us.push(g.time(&[dispatch]));
    }
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = us[us.len() / 2];
    let bytes = (m * k / 8 * 4 + m * k / 32 * 2 * 4) as f64;
    let gbs = if med > 0.0 { bytes / med * 1e-3 } else { 0.0 };
    let tflops = if med > 0.0 {
        2.0 * (m as f64) * (k as f64) / (med * 1e-6) / 1e12
    } else {
        0.0
    };
    let mut worst = 0f64;
    let mut rel = 0f64;
    for (r, &gv) in got.iter().enumerate().take(m) {
        let mut want = 0f64;
        for cb in 0..cb_n {
            let dmw = dm[cb * m + r];
            let d = f64::from(f16_to_f32(dmw as u16));
            let sub = f64::from((dmw >> 16) as u8 as i8);
            for j in 0..32 {
                let kk = cb * 32 + j;
                let c = ((words[(kk / 8) * m + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                want += d * sub * f64::from(KVALUES_IQ4NL[c]) * f64::from(x[kk]);
            }
        }
        let diff = (f64::from(gv) - want).abs();
        worst = worst.max(diff);
        rel = rel.max(diff / want.abs().max(1e-30));
    }
    println!(
        "real blocks m={m} k={k} (|d| <= {dmax}, |sub| <= {submax}): {:.3} us/row, {gbs:.3} GB/s effective, {tflops:.3} TFLOPS, max abs {worst:e}, max rel {rel:e}",
        med / m as f64
    );
}

/// One measured row: the Vulkan kernel at `[m, k]`, its microseconds per row and effective
/// weight-read GB/s, plus the two max abs diffs against the exact f64 chart fold and against
/// llama.cpp's dequantized f32 weights summed in f64.
fn bench(g: &Gpu, m: usize, k: usize) {
    use nous::format::quant::KVALUES_IQ4NL;
    let weights: Vec<f32> = (0..m * k)
        .map(|i| (((i * 37 + 11) % 251) as f32) - 125.0)
        .collect();
    let rows: Vec<&[f32]> = (0..m).map(|r| &weights[r * k..(r + 1) * k]).collect();
    let proj = pack_iq4_xs_f32(&rows, k, true);
    let groups = m / 8;
    let mut fwords = vec![0u32; k * groups];
    for kk in 0..k {
        let shift = (kk % 8) as u32 * 4;
        let src = (kk / 8) * m;
        for r0 in 0..groups {
            let mut word = 0u32;
            for l in 0..8 {
                word |= ((proj.words[src + r0 * 8 + l] >> shift) & 0xF) << (l as u32 * 4);
            }
            fwords[kk * groups + r0] = word;
        }
    }
    let x: Vec<f32> = (0..k).map(|j| ((j % 9) as f32) - 4.0).collect();
    let xs = vec![0f32; k / 32];
    let wb = g.upload(&fwords);
    let xb = g.upload(&x);
    let dmb = g.upload(&proj.dm);
    let xsb = g.upload(&xs);
    let out = output_buffer(g, m);
    let pipe = g.pipeline(
        &gemv_bytes(m as u32, k as u32, LOCAL, 1, Carrier::IQ4_XS),
        5,
    );
    let dset = g.bind(&pipe, &[&wb, &xb, &out, &dmb, &xsb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((m as u32).div_ceil(LOCAL), 1),
    };
    let got = unsafe {
        g.run(&[dispatch]);
        readback(g, out.buffer, m)
    };
    let mut us = Vec::with_capacity(21);
    for _ in 0..21 {
        us.push(g.time(&[dispatch]));
    }
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = us[us.len() / 2];
    let bytes = (m * k / 8 * 4 + m * k / 32 * 2 * 4) as f64;
    let gbs = if med > 0.0 { bytes / med * 1e-3 } else { 0.0 };
    let mut d_exact = 0f64;
    let mut d_oracle = 0f64;
    for (r, &gv) in got.iter().enumerate() {
        let mut want = 0f64;
        let mut oracle = 0f64;
        for cb in 0..k / 32 {
            let dmw = proj.dm[cb * m + r];
            let d = f64::from(nous::format::quant::f16_to_f32(dmw as u16));
            let sub = f64::from((dmw >> 16) as u8 as i8);
            for j in 0..32 {
                let kk = cb * 32 + j;
                let c = ((proj.words[(kk / 8) * m + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                let xv = f64::from(x[kk]);
                want += d * sub * f64::from(KVALUES_IQ4NL[c]) * xv;
                let wl = (d as f32 * sub as f32) * f32::from(KVALUES_IQ4NL[c]);
                oracle += f64::from(wl) * xv;
            }
        }
        d_exact = d_exact.max((f64::from(gv) - want).abs());
        d_oracle = d_oracle.max((f64::from(gv) - oracle).abs());
    }
    println!(
        "shape m={m} k={k}: {:.3} us/row, {gbs:.2} GB/s effective, max abs diff vs exact {d_exact:e}, vs llama.cpp dequant {d_oracle:e}",
        med / m as f64
    );
}

/// The `IQ4_NL` identity on real 18-byte blocks: `m` rows, `k/32` chart blocks each, row `r`
/// taking block `cb·m + r`. `dm` is the stored word `f16(d) | 1<<16 | 1<<24`: the derived
/// sub-scale is 1, so the block scale is the only factor.
fn real_rows_nl(g: &Gpu, raw: &[u8], m: usize, k: usize) {
    use nous::format::quant::{f16_to_f32, KVALUES_IQ4NL};
    const BLK: usize = 18;
    assert!(m.is_multiple_of(8), "the carrier packs eight rows per word");
    assert!(k.is_multiple_of(32));
    let cb_n = k / 32;
    assert!(raw.len() / BLK >= cb_n * m, "the stream has the blocks");
    let mut words = vec![0u32; (k / 8) * m];
    let mut dm = vec![0u32; m * cb_n];
    for cb in 0..cb_n {
        for r in 0..m {
            let o = (cb * m + r) * BLK;
            let blk = &raw[o..o + BLK];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            dm[cb * m + r] =
                u32::from(nous::gpu::decode::pack::f32_to_f16(d)) | (1 << 16) | (1 << 24);
            for (j, &byte) in blk[2..].iter().enumerate() {
                let kk = cb * 32 + j;
                words[(kk / 8) * m + r] |= u32::from(byte & 0xF) << ((kk % 8) as u32 * 4);
                let kk2 = kk + 16;
                words[(kk2 / 8) * m + r] |= u32::from(byte >> 4) << ((kk2 % 8) as u32 * 4);
            }
        }
    }
    let groups = m / 8;
    let mut fwords = vec![0u32; k * groups];
    for kk in 0..k {
        let shift = (kk % 8) as u32 * 4;
        let src = (kk / 8) * m;
        for r0 in 0..groups {
            let mut word = 0u32;
            for l in 0..8 {
                word |= ((words[src + r0 * 8 + l] >> shift) & 0xF) << (l as u32 * 4);
            }
            fwords[kk * groups + r0] = word;
        }
    }
    let x: Vec<f32> = (0..k).map(|j| ((j % 9) as f32) - 4.0).collect();
    let xs = vec![0f32; k / 32];
    let wb = g.upload(&fwords);
    let xb = g.upload(&x);
    let dmb = g.upload(&dm);
    let xsb = g.upload(&xs);
    let out = output_buffer(g, m);
    let pipe = g.pipeline(
        &gemv_bytes(m as u32, k as u32, LOCAL, 1, Carrier::IQ4_NL),
        5,
    );
    let dset = g.bind(&pipe, &[&wb, &xb, &out, &dmb, &xsb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((m as u32).div_ceil(LOCAL), 1),
    };
    let got = unsafe {
        g.run(&[dispatch]);
        readback(g, out.buffer, m)
    };
    let mut worst = 0f64;
    for (r, &gv) in got.iter().enumerate().take(m) {
        let mut want = 0f64;
        for cb in 0..cb_n {
            let d = f64::from(f16_to_f32(dm[cb * m + r] as u16));
            for j in 0..32 {
                let kk = cb * 32 + j;
                let c = ((words[(kk / 8) * m + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                want += d * f64::from(KVALUES_IQ4NL[c]) * f64::from(x[kk]);
            }
        }
        worst = worst.max((f64::from(gv) - want).abs());
    }
    println!("IQ4_NL real blocks m={m} k={k}: CPU/Vulkan max abs diff {worst:e}");
}
