//! CPU/device identity for the `Q5_K` as-stored carrier (Orca item 728) through the row DP4A decode
//! kernel (`gemv_dp4a_dyn_bytes_sc(Carrier::Q5K)`) beside the scalar GEMV at the same shape: the
//! item 724 harness (`iq3_iq1m_gemv`) for the K-quant.
//!
//! REAL stored rows: `Q5_K_GGUF` is a chain file (the UD-Q4_K_M shard `d37d1909…` or the GSQ-RCO
//! shard `d7d93422…`); per tensor CLASS (the layer index removed), `Q5_K_ROWS` rows (default 512)
//! of the first tensor of the class. Without it a SYNTHETIC stream (`pack::q5_k_synthetic_stream`:
//! every `(scale, min)` pair, every code at every lane, nine finite `f16` `d`/`dmin`) is packed and
//! labelled so. The activation is a deterministic Q32.32 vector quantized ONCE by the engine's
//! chart quantizer (`Q8Activation`); the same codes and scales go to the device (`XQ` in the
//! DP4A phase loop's deinterleaved word order — the Q4 family's `dpw = 2` chart —, `XS = sx·Σxq`,
//! `SX`) and to the exact `i128` fold of the
//! stored block (`Σ_b sx_b·(d·sc_b·dot_b − dmin·m_b·xsum_b)`, every factor whole in Q32.32), which
//! the serving CPU face `chart_native::row_dot_native` returns bit for bit. The DP4A device folds
//! `Σ q·xq` in int32, scales by `sc` in the integer ring, by `d·sx` in f32 and adds `−(dmin·m)·xs`:
//! the integer sum is exact and the epilogue is the only rounding, so the max abs is stated
//! against a bound, never asserted to zero. The scalar GEMV decodes each weight as
//! `d·sc·q − dmin·m` (llama.cpp's `dequantize_row_q5_K`, one rounding) and dots the TRUE f32
//! activation; it is compared with the exact f64 fold.
//!
//! Timing: the median of 21 device timings of one dispatch (decode shape, batch 1) for the DP4A
//! kernel and for the scalar GEMV over the same chart, as µs per row — a per-dispatch microbench,
//! not a rate claim.
//!
//! Run on a Vulkan host:
//! `Q5_K_GGUF=<gguf> cargo run --release -p nous --features gpu,engine --locked --example q5_k_gemv`

#![cfg(feature = "gpu")]
#![allow(
    clippy::pedantic,
    missing_docs,
    reason = "GPU identity harness: the printed row is the artifact"
)]

use nous::engine::chart_native::{row_dot_native, GGML_TYPE_Q5_K};
use nous::engine::Q8Activation;
use nous::format::gguf::{host_read_at, Gguf};
use nous::format::quant::{
    dequant_q5_k_block, f16_to_f32, q5_k_codes, q5_k_d, q5_k_dmin, q5_k_scale_mins,
    GGML_TYPE_Q5_K as T, Q5_K_BLOCK_BYTES, QK_K,
};
use nous::gpu::decode::pack::{pack_q5_k_raw, q5_k_synthetic_stream, Proj};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::vulkan::{
    BufferCopy, Handle, ACCESS_HOST_READ, ACCESS_TRANSFER_WRITE, STAGE_HOST, STAGE_TRANSFER,
};
use nous::gpu::{Buffer, Dispatch, Gpu};

const LOCAL: u32 = 256;
const WPB: usize = 6;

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

/// A deterministic Q32.32 activation: `x[j] = (splitmix(j) mod 2^16 − 2^15)·2^12`, in [−8, 8).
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
/// `dpw = 2`, which `Carrier::Q5K` rides): word `2c + l`, lane `i` holds code `8c + 2i + l`, so
/// phase `l` of weight word `c` dots its four nibbles against the codes the chart packed beside
/// them (`Kb::emit_quantize_from_shared`'s per-`dpw` deinterleave). The natural four-codes-a-word
/// order the Q8 and IQ arms read is NOT this one.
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

/// The activation faces: `XQ` in the DP4A phase loop's deinterleaved word order
/// (`xq_deinterleaved`: the Q4 family's `dpw = 2` chart, which `Carrier::Q5K` rides); `SX` is
/// `S_b / 2^32`; `XS` is `sx_b·Σxq_b`.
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

/// The exact `i128` fold of one stored row against the activation chart (units of 2^-64), rounded
/// once to Q32.32 as the engine's `round_shift_32` does.
fn exact_row(raw: &[u8], k: usize, r: usize, act: &Q8Activation) -> i64 {
    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
    let mut acc = 0i128;
    for b in 0..k / 32 {
        let blk = &row[b / 8 * Q5_K_BLOCK_BYTES..(b / 8 + 1) * Q5_K_BLOCK_BYTES];
        let (g, l0) = (b % 8, 32 * (b % 8));
        let d = f16_to_f32(q5_k_d(blk).unwrap());
        let dmin = f16_to_f32(q5_k_dmin(blk).unwrap());
        let (sc, m) = q5_k_scale_mins(blk).unwrap()[g];
        let codes = q5_k_codes(blk).unwrap();
        let d_b = (f64::from(d) * 4294967296.0) as i128 * i128::from(sc);
        let lo_b = -((f64::from(dmin) * 4294967296.0) as i128 * i128::from(m));
        let (mut dot, mut xsum) = (0i128, 0i128);
        for j in 0..32 {
            dot += i128::from(codes[l0 + j]) * i128::from(act.codes()[b * 32 + j]);
            xsum += i128::from(act.codes()[b * 32 + j]);
        }
        acc += i128::from(act.scales()[b]) * (d_b * dot + lo_b * xsum);
    }
    ((acc + (1i128 << 31)) >> 32) as i64
}

/// The DP4A epilogue's rounding bound for one row: every block term is `fl(fl(d·(sc·dot))·sx) +
/// fl(−(dmin·m)·xs)`, summed with one rounding per block against the running magnitude.
fn epilogue_bound(raw: &[u8], k: usize, r: usize, act: &Q8Activation) -> f64 {
    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
    let mut y = [0f32; QK_K];
    let mut terms = 0f64;
    for b in 0..k / 32 {
        dequant_q5_k_block(
            &row[b / 8 * Q5_K_BLOCK_BYTES..(b / 8 + 1) * Q5_K_BLOCK_BYTES],
            &mut y,
        )
        .unwrap();
        let sx = act.scales()[b] as f64 / 4294967296.0;
        let mut t = 0f64;
        for j in 0..32 {
            t += (f64::from(y[(b % 8) * 32 + j]) * f64::from(act.codes()[b * 32 + j])).abs();
        }
        terms += t * sx;
    }
    terms * (k as f64 / 32.0 + 2.0) * f64::from(f32::EPSILON)
}

/// `(Σ w·x, Σ|w·x|)` of one stored row against the true f32 activation, through the oracle.
fn f64_fold(raw: &[u8], k: usize, r: usize, x: &[f32]) -> (f64, f64) {
    let row = &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
    let mut y = [0f32; QK_K];
    let (mut acc, mut abs) = (0f64, 0f64);
    for b in 0..k / QK_K {
        dequant_q5_k_block(
            &row[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES],
            &mut y,
        )
        .unwrap();
        for j in 0..QK_K {
            let term = f64::from(y[j]) * f64::from(x[b * QK_K + j]);
            acc += term;
            abs += term.abs();
        }
    }
    (acc, abs)
}

/// The class of a tensor name (`blk.7.ffn_down_exps.weight` → `ffn_down_exps`).
fn class_of(name: &[u8]) -> String {
    let name = String::from_utf8_lossy(name);
    let rest = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .map(|(_, rest)| rest)
        .unwrap_or(&name);
    rest.trim_end_matches(".weight").to_string()
}

/// The stored rows: per class of `Q5_K_GGUF`, the first tensor's first `m` rows (k its first dim);
/// else the synthetic stream. Returns `(raw, m, k, label)` per class.
fn rows_per_class(m: usize) -> Vec<(Vec<u8>, usize, usize, String)> {
    let mut out = Vec::new();
    if let Ok(path) = std::env::var("Q5_K_GGUF") {
        let g = Gguf::open(&path).expect("gguf open");
        let mut seen = std::collections::HashSet::new();
        for td in g.header.tensors.iter().filter(|td| td.ggml_type == T) {
            let class = class_of(&td.name);
            if !seen.insert(class.clone()) {
                continue;
            }
            let k = td.dims[0] as usize;
            let rows: u64 = td.dims[1..].iter().product::<u64>().max(1);
            let m = m.min(rows as usize);
            let raw = host_read_at(
                &path,
                g.header.data0 + td.offset,
                m * (k / QK_K) * Q5_K_BLOCK_BYTES,
            )
            .expect("read");
            out.push((
                raw,
                m,
                k,
                format!(
                    "real {} ({class}, {m} rows x k={k})",
                    String::from_utf8_lossy(&td.name)
                ),
            ));
        }
        return out;
    }
    let (stream, _) = q5_k_synthetic_stream();
    let k = 2048;
    let m = m.min(stream.len() / ((k / QK_K) * Q5_K_BLOCK_BYTES));
    out.push((
        stream[..m * (k / QK_K) * Q5_K_BLOCK_BYTES].to_vec(),
        m,
        k,
        format!("synthetic ({m} rows x k={k})"),
    ));
    out
}

fn face(p: &Proj, b: usize, r: usize, j: usize) -> f32 {
    let dmw = p.dm[b * p.m + r];
    let sw = p.words[(WPB * b + 5) * p.m + r];
    let hi = p.words[(WPB * b + 4) * p.m + r];
    let nib = (p.words[(WPB * b + j / 8) * p.m + r] >> (4 * (j % 8) as u32)) & 0xF;
    let q = nib | (((hi >> j) & 1) << 4);
    (f16_to_f32(dmw as u16) * (sw & 0x3F) as f32) * q as f32
        - f16_to_f32((dmw >> 16) as u16) * ((sw >> 8) & 0x3F) as f32
}

fn main() {
    let g = Gpu::new().expect("a Vulkan device");
    println!("device: {}", g.device_name());
    if let Ok(want) = std::env::var("APEIRON_EXPECT_DEVICE") {
        assert!(
            g.device_name().contains(&want),
            "device '{}' does not match APEIRON_EXPECT_DEVICE='{want}'",
            g.device_name()
        );
    }
    let m = std::env::var("Q5_K_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512);
    let only = std::env::var("Q5_K_ONLY").ok();
    let mut worst_all = (0f64, 0f64, 0f64, 0f64);
    for (raw, m, k, label) in rows_per_class(m) {
        if let Some(o) = &only {
            if !label.contains(o.as_str()) {
                continue;
            }
        }
        let p = pack_q5_k_raw(&raw, m, k).expect("pack");
        assert!(
            p.dmf.is_empty() && p.cpu.is_empty() && p.tldm.is_empty(),
            "no f32 face"
        );
        let x = activation(k);
        let act = Q8Activation::quantize(&x).expect("the activation quantizes");
        let exact: Vec<i64> = (0..m).map(|r| exact_row(&raw, k, r, &act)).collect();
        // the serving CPU face is the exact fold, bit for bit (a sanity row per class)
        let xsums: Vec<i32> = (0..k / 32)
            .map(|b| {
                act.codes()[b * 32..(b + 1) * 32]
                    .iter()
                    .map(|&c| i32::from(c))
                    .sum()
            })
            .collect();
        let mut face_off = 0usize;
        for r in 0..m {
            let row =
                &raw[r * (k / QK_K) * Q5_K_BLOCK_BYTES..(r + 1) * (k / QK_K) * Q5_K_BLOCK_BYTES];
            let native = row_dot_native(
                GGML_TYPE_Q5_K,
                row,
                k / 256,
                act.codes(),
                act.scales(),
                &xsums,
                true,
            )
            .expect("the serving face admits the row");
            face_off += usize::from(((native + (1i128 << 31)) >> 32) as i64 != exact[r]);
        }
        assert_eq!(
            face_off, 0,
            "{label}: chart_native's exact face differs from the fold"
        );
        let (xq, sx, xs) = faces(&act);
        let wb = g.upload(&p.words);
        let dmb = g.upload(&p.dm);
        let xqb = g.upload(&xq);
        let xsb = g.upload(&xs);
        let sxb = g.upload(&sx);
        let out = output_buffer(&g, m);
        let pipe = g.pipeline(
            &gemv_dp4a_dyn_bytes_sc(m as u32, k as u32, LOCAL, 1, Carrier::Q5K, false),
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
            readback(&g, out.buffer, m)
        };
        let (mut worst, mut rel, mut bound) = (0f64, 0f64, 0f64);
        for (r, &gr) in got.iter().enumerate() {
            let w = exact[r] as f64 / 4294967296.0;
            let diff = (f64::from(gr) - w).abs();
            worst = worst.max(diff);
            rel = rel.max(diff / w.abs().max(1e-30));
            bound = bound.max(epilogue_bound(&raw, k, r, &act));
        }
        println!(
            "q5_k DP4A vs the exact fold [{}]: max abs {worst:e}, max rel {rel:e}, epilogue bound {bound:e}",
            label
        );
        assert!(
            worst <= bound,
            "{label}: max abs {worst:e} exceeds the epilogue bound {bound:e}"
        );
        let mut us = Vec::with_capacity(21);
        for _ in 0..21 {
            us.push(g.time(&[dispatch]));
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let dp4a_med = us[us.len() / 2];

        // the scalar GEMV: the SAME k-packed chart, the TRUE f32 activation, 5 bindings
        let xf: Vec<f32> = x
            .iter()
            .map(|&v| (v as f64 / 4294967296.0) as f32)
            .collect();
        let xfb = g.upload(&xf);
        let out2 = output_buffer(&g, m);
        let pipe2 = g.pipeline(&gemv_bytes(m as u32, k as u32, 64, 1, Carrier::Q5K), 5);
        let dset2 = g.bind(&pipe2, &[&wb, &xfb, &out2, &dmb, &xsb]);
        let dispatch2 = Dispatch {
            pipe: pipe2,
            dset: dset2,
            groups: ((m as u32).div_ceil(64), 1),
        };
        let got2 = unsafe {
            g.run(&[dispatch2]);
            readback(&g, out2.buffer, m)
        };
        let (mut worst2, mut bound2) = (0f64, 0f64);
        for (r, &gr) in got2.iter().enumerate() {
            let (want, abs) = f64_fold(&raw, k, r, &xf);
            let diff = (f64::from(gr) - want).abs();
            worst2 = worst2.max(diff);
            bound2 = bound2.max(abs * k as f64 * f64::from(f32::EPSILON));
        }
        println!("q5_k scalar GEMV vs the exact f64 fold: max abs {worst2:e}, bound {bound2:e}");
        assert!(
            worst2 <= bound2,
            "scalar: max abs {worst2:e} exceeds the bound {bound2:e}"
        );
        let mut us2 = Vec::with_capacity(21);
        for _ in 0..21 {
            us2.push(g.time(&[dispatch2]));
        }
        us2.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let scalar_med = us2[us2.len() / 2];
        println!(
            "q5_k decode shape m={m} k={k}: DP4A {:.3} us/row, scalar GEMV {:.3} us/row (median of 21)",
            dp4a_med / m as f64,
            scalar_med / m as f64
        );
        // the chart's face on block 0 of row 0, printed beside the oracle's (a one-line identity)
        let mut y = [0f32; QK_K];
        dequant_q5_k_block(&raw[..Q5_K_BLOCK_BYTES], &mut y).unwrap();
        let same = (0..32).all(|j| face(&p, 0, 0, j).to_bits() == y[j].to_bits());
        assert!(
            same,
            "{label}: the chart's face is not the oracle's on block 0"
        );
        worst_all.0 = worst_all.0.max(worst);
        worst_all.1 = worst_all.1.max(rel);
        worst_all.2 = worst_all.2.max(worst2);
        worst_all.3 = worst_all.3.max(bound2);
    }
    println!(
        "q5_k all classes: DP4A worst max abs {:e} (rel {:e}), scalar worst max abs {:e} (bound {:e}); the chart face == dequantize_row_q5_K on every probed block",
        worst_all.0, worst_all.1, worst_all.2, worst_all.3
    );
}
