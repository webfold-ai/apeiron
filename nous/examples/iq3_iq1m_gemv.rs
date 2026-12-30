//! CPU/device identity for the three remaining IQ as-stored carriers of the GSQ-RCO shard (Orca
//! item 724) through the row DP4A decode kernel (`gemv_dp4a_dyn_bytes_sc(Carrier::IQ3_XXS |
//! IQ3_S | IQ1_M)`), beside the scalar GEMV at the same shape: the item 719 harness
//! (`iq2_iq1_gemv`) for the IQ3_XXS / IQ3_S / IQ1_M expert tensors.
//!
//! REAL stored rows: `GSQ_IQ_GGUF` is the GSQ-RCO main shard
//! (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`); per type, `IQ_ROWS` rows (default 512) of
//! the FIRST tensor of that type (`ffn_{gate,up}_exps`: k = 2048; a `ffn_down_exps` tensor is
//! k = 512 and is read the same way, row for row). Without it a SYNTHETIC stream of random blocks
//! with a finite `d` is generated in-process (every lattice index and scale code reachable) and
//! labelled so. The activation is a deterministic Q32.32 vector quantized ONCE by the engine's
//! chart quantizer (`Q8Activation`); the same codes and scales go to the device (`XQ` in the
//! NATURAL four-codes-a-word order — the IQ lattice arm reads `XQ[8·BB + 2l + {0, 1}]`, so the
//! activation chart is the Q8 layout, not Q4's deinterleaved one — and `SX`) and to the CPU
//! carrier (`lattice_rows`, the `KernelMode::Q8Act` row, exact in Q32.32). The device folds each
//! 8-lane group's lattice·code dot in int32, scales by `(2·sub + 1)` in the integer ring, then by
//! `d·slope_factor·sx` in f32 (`IqGroup::slope_factor`: 0.25 for IQ3_XXS, 1 for IQ3_S, 0.125 for
//! IQ1_M) and accumulates in f32: the integer sum is exact and the epilogue is the only rounding,
//! so the max abs and rel differences are stated against a bound, never asserted to zero. The scalar GEMV reads the same chart (k-packed words) with the TRUE f32 activation and is
//! compared with the exact f64 fold.
//!
//! The lattice and the 128 sign patterns are the crate's FORMAT constants
//! (`Carrier::lattice_words`, `Carrier::ksigns_words`): two small buffers bound once per module,
//! staged into workgroup shared memory at kernel entry. Nothing per-file is expanded.
//!
//! Timing: the median of 21 device timings of one dispatch (decode shape, batch 1) for the DP4A
//! kernel and for the scalar GEMV over the same chart, as µs per row.
//!
//! Run on a Vulkan host:
//! `GSQ_IQ_GGUF=<shard> cargo run --release -p nous --features gpu,engine --locked --example iq3_iq1m_gemv`

#![cfg(feature = "gpu")]
#![allow(
    clippy::pedantic,
    missing_docs,
    reason = "GPU identity harness: the printed row is the artifact"
)]

use nous::engine::{lattice_rows, Q8Activation};
use nous::format::gguf::{host_read_at, Gguf};
use nous::format::quant::{iq_d, iq_group, GGML_TYPE_IQ1_M, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS};
use nous::gpu::decode::pack::{pack_iq1_m_raw, pack_iq3_s_raw, pack_iq3_xxs_raw, Proj};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::vulkan::{
    BufferCopy, Handle, ACCESS_HOST_READ, ACCESS_TRANSFER_WRITE, STAGE_HOST, STAGE_TRANSFER,
};
use nous::gpu::{Buffer, Dispatch, Gpu};

const LOCAL: u32 = 256;
const CASES: [(u32, Carrier); 3] = [
    (GGML_TYPE_IQ3_XXS, Carrier::IQ3_XXS),
    (GGML_TYPE_IQ3_S, Carrier::IQ3_S),
    (GGML_TYPE_IQ1_M, Carrier::IQ1_M),
];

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
/// `IQ_DEBUG=onehot` puts `2^16` at lane 0 and 0 elsewhere, so a row's value is block 0's first
/// lattice value alone.
fn activation(k: usize) -> Vec<i64> {
    if let Ok(v) = std::env::var("IQ_DEBUG") {
        if let Some(n) = v.strip_prefix("onehot") {
            // `onehot` or `onehot:N`: 2^16 at lane N (default 0), 0 elsewhere; `onehotb:N`: 2^28
            // (the Q32.32 carrier rounds a 2^16 probe of a small weight to 0)
            let (n, mag) = match n.strip_prefix('b') {
                Some(rest) => (
                    rest.trim_start_matches(':').parse::<usize>().unwrap_or(0),
                    28,
                ),
                None => (n.trim_start_matches(':').parse::<usize>().unwrap_or(0), 16),
            };
            let mut x = vec![0i64; k];
            x[n] = 1 << mag;
            return x;
        }
    }
    (0..k)
        .map(|j| {
            let mut z = (j as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x719);
            z ^= z >> 31;
            let v = (z % 65_536) as i64 - 32_768;
            v << 12
        })
        .collect()
}

/// The activation faces in the NATURAL word order the IQ lattice arm reads: word `w` holds codes
/// `4w..4w+3`; `SX` is `S_b / 2^32` (exact: a power of two); `XS` is zeros (bound, never read).
fn faces(act: &Q8Activation) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let codes = act.codes();
    let mut xq = vec![0u32; codes.len().div_ceil(4)];
    for (w, chunk) in codes.as_chunks::<4>().0.iter().enumerate() {
        let b = |i: usize| u32::from(chunk[i] as u8);
        xq[w] = b(0) | (b(1) << 8) | (b(2) << 16) | (b(3) << 24);
    }
    let sx = act
        .scales()
        .iter()
        .map(|&s| (s as f64 / 4294967296.0) as f32)
        .collect();
    (xq, sx, vec![0f32; act.scales().len()])
}

/// The stored rows of one type: real (the first tensor of the type in `GSQ_IQ_GGUF`, `m` rows from
/// its start, k the tensor's first dim) or synthetic (random blocks, `d` cycling nine finite `f16`
/// values). Returns `(raw, m, k, label)`.
fn rows(t: u32, m: usize) -> (Vec<u8>, usize, usize, String) {
    let (_, bb) = nous::format::quant::block_geom(t).expect("geometry");
    if let Ok(path) = std::env::var("GSQ_IQ_GGUF") {
        let g = Gguf::open(&path).expect("gguf open");
        let td = g
            .header
            .tensors
            .iter()
            .find(|td| td.ggml_type == t)
            .expect("the shard carries the type");
        let k = td.dims[0] as usize;
        let n_bytes = td.n_bytes().unwrap().unwrap() as usize;
        let m = m.min(n_bytes / (k / 256 * bb));
        let raw =
            host_read_at(&path, g.header.data0 + td.offset, m * (k / 256) * bb).expect("read");
        let label = format!(
            "real {} ({} rows x k={k})",
            String::from_utf8_lossy(&td.name),
            m
        );
        return (raw, m, k, label);
    }
    let k = 2048;
    let blocks = m * (k / 256);
    let mut s = 0x0719_u64.wrapping_add(u64::from(t));
    let mut raw: Vec<u8> = (0..blocks * bb)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 33) as u8
        })
        .collect();
    const D: [u16; 9] = [
        0x3800, 0x0001, 0xbc00, 0x7bff, 0x0400, 0x3555, 0xcb00, 0x6800, 0x3c00,
    ];
    for b in 0..blocks {
        let o = b * bb;
        let d = D[b % D.len()];
        if t == GGML_TYPE_IQ1_M {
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
    (raw, m, k, format!("synthetic ({m} rows x k={k})"))
}

fn pack(t: u32, raw: &[u8], m: usize, k: usize) -> Proj {
    match t {
        GGML_TYPE_IQ3_XXS => pack_iq3_xxs_raw(raw, m, k),
        GGML_TYPE_IQ3_S => pack_iq3_s_raw(raw, m, k),
        _ => pack_iq1_m_raw(raw, m, k),
    }
    .expect("pack")
}

/// The per-row epilogue bound: the f32 epilogue's rounding, `Σ_b |sx_b·d_b·slope_b·dot_b|·blocks·eps`,
/// with `slope·dot` the block's integer sum over its two scale codes
/// (`(2·sub + 1)·2^-slope_shift·dot`), read from the stored blocks through the carrier view.
fn epilogue_bound(t: u32, raw: &[u8], k: usize, r: usize, act: &Q8Activation) -> f64 {
    let (_, bb) = nous::format::quant::block_geom(t).unwrap();
    let row = &raw[r * (k / 256) * bb..(r + 1) * (k / 256) * bb];
    let codes = act.codes();
    let mut terms = 0f64;
    for b in 0..k / 32 {
        let blk = &row[b / 8 * bb..(b / 8 + 1) * bb];
        let g = iq_group(t, blk, b % 8).expect("group");
        let d = f64::from(nous::format::quant::f16_to_f32(iq_d(t, blk).unwrap()));
        let mut acc = 0i64;
        for h in 0..2 {
            let mut dot = 0i64;
            for j in 0..16 {
                dot += i64::from(g.lattice[16 * h + j]) * i64::from(codes[b * 32 + 16 * h + j]);
            }
            acc += i64::from(2 * u32::from(g.sub[h]) + 1) * dot;
        }
        terms +=
            (act.scales()[b] as f64 / 4294967296.0) * d * f64::from(g.slope_factor()) * acc as f64;
    }
    // the running f32 sum rounds once per block against its own magnitude (the triangle
    // inequality bounds it by the summed term magnitudes)
    terms.abs() * (k as f64 / 32.0) * f64::from(f32::EPSILON)
}

/// The exact f64 fold of one stored row against `x` (f32 values), through the carrier view.
fn exact_f64(t: u32, raw: &[u8], k: usize, r: usize, x: &[f32]) -> f64 {
    let (_, bb) = nous::format::quant::block_geom(t).unwrap();
    let row = &raw[r * (k / 256) * bb..(r + 1) * (k / 256) * bb];
    let mut acc = 0f64;
    for b in 0..k / 32 {
        let blk = &row[b / 8 * bb..(b / 8 + 1) * bb];
        let g = iq_group(t, blk, b % 8).expect("group");
        let d = f64::from(nous::format::quant::f16_to_f32(iq_d(t, blk).unwrap()));
        for j in 0..32 {
            let w = d
                * (2.0 * f64::from(g.sub[j / 16]) + 1.0)
                * f64::from(g.slope_factor())
                * f64::from(g.lattice[j]);
            acc += w * f64::from(x[b * 32 + j]);
        }
    }
    acc
}

fn sum_abs_terms(t: u32, raw: &[u8], k: usize, r: usize, x: &[f32]) -> f64 {
    let (_, bb) = nous::format::quant::block_geom(t).unwrap();
    let row = &raw[r * (k / 256) * bb..(r + 1) * (k / 256) * bb];
    let mut sum_abs = 0f64;
    for b in 0..k / 32 {
        let blk = &row[b / 8 * bb..(b / 8 + 1) * bb];
        let g = iq_group(t, blk, b % 8).expect("group");
        let d = f64::from(nous::format::quant::f16_to_f32(iq_d(t, blk).unwrap()));
        for j in 0..32 {
            let w = d
                * (2.0 * f64::from(g.sub[j / 16]) + 1.0)
                * f64::from(g.slope_factor())
                * f64::from(g.lattice[j]);
            sum_abs += (w * f64::from(x[b * 32 + j])).abs();
        }
    }
    sum_abs
}

fn main() {
    let g = Gpu::new().expect("a Vulkan device");
    println!("device: {}", g.device_name());
    let m = std::env::var("IQ_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512);
    let ks = Carrier::ksigns_words();
    let only = std::env::var("IQ_ONLY").ok();
    for (t, carrier) in CASES {
        if let Some(o) = &only {
            if *o != carrier.name() {
                continue;
            }
        }
        let (raw, m, k, label) = rows(t, m);
        let p = pack(t, &raw, m, k);
        assert!(
            p.dmf.is_empty() && p.cpu.is_empty() && p.tldm.is_empty(),
            "no f32 face"
        );
        let x = activation(k);
        let act = Q8Activation::quantize(&x).expect("the activation quantizes");
        let want = lattice_rows(t, &raw, m, k, &act).expect("the CPU carrier");
        // the relative measure's floor: a row within 1e-3 of the largest magnitude is judged absolutely
        let scale = want
            .iter()
            .map(|&v| (v as f64 / 4294967296.0).abs())
            .fold(0f64, f64::max);
        let (xq, sx, xs) = faces(&act);
        let lutb = g.upload(&carrier.lattice_words());
        let ksb = g.upload(&ks);
        let wb = g.upload(&p.words);
        let dmb = g.upload(&p.dm);
        let xqb = g.upload(&xq);
        let xsb = g.upload(&xs);
        let sxb = g.upload(&sx);
        let out = output_buffer(&g, m);
        let pipe = g.pipeline(
            &gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, LOCAL, 1, carrier, false),
            8,
        );
        let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb, &lutb, &ksb]);
        let dispatch = Dispatch {
            pipe,
            dset,
            groups: ((m as u32).div_ceil(LOCAL), 1),
        };
        let got = unsafe {
            g.run(&[dispatch]);
            readback(&g, out.buffer, m)
        };
        let (mut worst, mut rel, mut bound) = (0f64, 0f64, 0f64);
        for (r, &gr) in got.iter().enumerate() {
            let w = want[r] as f64 / 4294967296.0;
            let diff = (f64::from(gr) - w).abs();
            if std::env::var_os("IQ_DEBUG").is_some() && r < 2 {
                let wpb = carrier.words_per_block() as usize;
                let a0 = p.words[r];
                let b0 = if wpb >= 2 { p.words[m + r] } else { 0 };
                let blk0 = &raw[r * (k / 256) * nous::format::quant::block_geom(t).unwrap().1..]
                    [..nous::format::quant::block_geom(t).unwrap().1];
                let g000 = iq_group(t, blk0, 0).unwrap();
                eprintln!(
                    "  row {r}: block0 A={a0:08x} B={b0:08x} dm={:08x} lattice={:?} sub={:?}",
                    p.dm[r], g000.lattice, g000.sub
                );
                eprintln!(
                    "  row {r}: gpu {:e} cpu {:e} (f64 fold {:e})",
                    got[r],
                    w,
                    exact_f64(
                        t,
                        &raw,
                        k,
                        r,
                        &x.iter()
                            .map(|&v| (v as f64 / 4294967296.0) as f32)
                            .collect::<Vec<_>>()
                    )
                );
            }
            worst = worst.max(diff);
            rel = rel.max(diff / w.abs().max(scale * 1e-3));
            bound = bound.max(epilogue_bound(t, &raw, k, r, &act));
        }
        println!(
            "{} DP4A vs CPU carrier (Q8Act chart) [{}]: max abs {worst:e}, max rel {rel:e}, epilogue bound {bound:e}",
            carrier.name(),
            label
        );
        assert!(
            worst <= bound,
            "{}: max abs {worst:e} exceeds the epilogue bound {bound:e}",
            carrier.name()
        );
        let mut us = Vec::with_capacity(21);
        for _ in 0..21 {
            us.push(g.time(&[dispatch]));
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let dp4a_med = us[us.len() / 2];

        // the scalar GEMV: the SAME k-packed chart, the TRUE f32 activation, 7 bindings
        let xf: Vec<f32> = x
            .iter()
            .map(|&v| (v as f64 / 4294967296.0) as f32)
            .collect();
        let xfb = g.upload(&xf);
        let out2 = output_buffer(&g, m);
        let pipe2 = g.pipeline(&gemv_bytes(m as u32, k as u32, 64, 1, carrier), 7);
        let dset2 = g.bind(&pipe2, &[&wb, &xfb, &out2, &dmb, &xsb, &lutb, &ksb]);
        let dispatch2 = Dispatch {
            pipe: pipe2,
            dset: dset2,
            groups: ((m as u32).div_ceil(64), 1),
        };
        let got2 = unsafe {
            g.run(&[dispatch2]);
            readback(&g, out2.buffer, m)
        };
        let (mut worst2, mut rel2, mut bound2) = (0f64, 0f64, 0f64);
        for (r, &gr) in got2.iter().enumerate() {
            let w = exact_f64(t, &raw, k, r, &xf);
            let diff = (f64::from(gr) - w).abs();
            worst2 = worst2.max(diff);
            rel2 = rel2.max(diff / w.abs().max(1e-30));
            // k fma roundings, each against the running sum (bounded by the summed term magnitudes)
            bound2 =
                bound2.max(sum_abs_terms(t, &raw, k, r, &xf) * k as f64 * f64::from(f32::EPSILON));
        }
        println!(
            "{} scalar GEMV vs the exact f64 fold: max abs {worst2:e}, max rel {rel2:e}, bound {bound2:e}",
            carrier.name()
        );
        assert!(
            worst2 <= bound2,
            "{} scalar: max abs {worst2:e} exceeds the bound {bound2:e}",
            carrier.name()
        );
        let mut us2 = Vec::with_capacity(21);
        for _ in 0..21 {
            us2.push(g.time(&[dispatch2]));
        }
        us2.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let scalar_med = us2[us2.len() / 2];
        println!(
            "{} decode shape m={m} k={k}: DP4A {:.3} us/row, scalar GEMV {:.3} us/row (median of 21)",
            carrier.name(),
            dp4a_med / m as f64,
            scalar_med / m as f64
        );
    }
}
