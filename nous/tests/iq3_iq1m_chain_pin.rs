//! THE COUNTING PIN for the IQ3_XXS / IQ3_S / IQ1_M as-stored carriers (Orca item 724; the item
//! 719 pin `iq2_iq1_chain_pin` covers the shard's other four lattice types) — the GSQ-RCO shard's
//! `IQ3_XXS`, `IQ3_S` and `IQ1_M` tensors through the chain loader's own packer, served through the
//! lattice arm of the row DP4A decode kernel, with ZERO `f32` weight expansions.
//!
//! Every tensor of the three types in `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (sha256
//! `d7d93422…`; the `IQ3_XXS`, `IQ3_S`, `IQ1_M` tensors, all `ffn_{gate,up,down}_exps`)
//! goes through `gpu::decode::state::pack_group` — the function `LayerW::load` calls for every
//! projection of the decode chain, here as the loader groups them: a layer's `gate`,`up` pair when
//! both are one lattice type, each `down` alone — and comes out the STORED fields
//! (`Carrier::IQ3_XXS`/`IQ3_S`/`IQ1_M`: the stored words `A`, `B` (and `C` for IQ3) plus the one `dm`
//! word per 32-lane block, `f16(d)` with the scale / index bits as stored), nothing else: no `dmf`,
//! no `cpu` mirror, no f32 row. Per type, the first gate/up pair is then served: on the device (when
//! one is present) through the DP4A decode kernel's lattice arm over every row, and through the
//! scalar GEMV over expert 0; on the host through the CPU carrier (`lattice_rows`, the
//! `KernelMode::Q8Act` row). Both device kernels are compared with the CPU carrier / the exact f64
//! fold: the integer dots are exact and the f32 epilogue is the bound (asserted).
//!
//! The counter (`format::expand_count`, feature `expand-count`) is read at every stage and must be
//! 0 after the whole chain — and a control reads it non-zero on purpose first (`Gguf::dequant` of
//! one F32 tensor of the same shard), so a dead counter cannot pass.
//!
//! Two byte counts per type, kept apart: the STORED GGUF bytes (98/110/56 B per 256 weights:
//! 0.3828/0.4297/0.2188 B/w) and the CARRIER the kernels read (the stored words re-laid whole per
//! 32-lane block plus one `dm` word: 16 B per 32 weights for the two IQ3 charts, 12 B for `IQ1_M`
//! — 0.5/0.375 B/w, LARGER than the stored bytes, as the IQ4 carrier's is). The pin is that no
//! f32 weight is formed on the way from one to the other.
//!
//! Run: `GSQ_IQ_GGUF=<shard> cargo test --release -p nous --features gpu,expand-count
//! --test iq3_iq1m_chain_pin -- --ignored --nocapture` on the box (CPU only when no Vulkan device is
//! present), on lavapipe (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`), on the 3060
//! under the item lease.

#![cfg(all(feature = "gpu", feature = "expand-count"))]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "the counting pin: the printed rows are the artifact"
)]

use nous::engine::{lattice_rows, Q8Activation};
use nous::format::expand_count;
use nous::format::gguf::Gguf;
use nous::format::quant::{
    block_geom, iq_d, iq_group, GGML_TYPE_IQ1_M, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
};
use nous::gpu::decode::pack::{pack_iq1_m_raw, pack_iq3_s_raw, pack_iq3_xxs_raw};
use nous::gpu::decode::state::{pack_group, LayerCfg};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::{Buffer, Dispatch, Gpu};

const K_GATE: usize = 2048; // the 35B's embedding_length: a gate/up expert row's width
const K_DOWN: usize = 512; //  a down expert row's width
const EXPERTS: usize = 256;
const ROWS_PER_EXPERT_GATE: usize = 512;
const GROUP_ROWS: usize = 2 * EXPERTS * ROWS_PER_EXPERT_GATE; // a gate/up pair: 262 144 rows
                                                              // the shard's directory by type (`tools/item719-gguf-dir.py`, fixed for ids 24-29) and the
                                                              // llama.cpp oracle's block counts (`evidence/item724/oracle/real-oracle.txt`)
const IQ3_XXS_TENSORS: usize = 2;
const IQ3_XXS_BLOCKS: u64 = 2_097_152;
const IQ3_S_TENSORS: usize = 30;
const IQ3_S_BLOCKS: u64 = 31_457_280;
const IQ1_M_TENSORS: usize = 6;
const IQ1_M_BLOCKS: u64 = 6_291_456;

/// `(ggml type, carrier, tensors, stored blocks)` from the shard's directory and the llama.cpp
/// oracle run (`evidence/item724/oracle/real-oracle.txt`).
const TYPES: [(u32, Carrier, usize, u64); 3] = [
    (
        GGML_TYPE_IQ3_XXS,
        Carrier::IQ3_XXS,
        IQ3_XXS_TENSORS,
        IQ3_XXS_BLOCKS,
    ),
    (GGML_TYPE_IQ3_S, Carrier::IQ3_S, IQ3_S_TENSORS, IQ3_S_BLOCKS),
    (GGML_TYPE_IQ1_M, Carrier::IQ1_M, IQ1_M_TENSORS, IQ1_M_BLOCKS),
];

fn bb_of(t: u32) -> usize {
    block_geom(t).unwrap().1
}

fn layer_cfg() -> LayerCfg {
    LayerCfg {
        hidden: K_GATE as u32,
        dff: ROWS_PER_EXPERT_GATE as u32,
        nh: 16,
        nkv: 2,
        hd: 256,
        tmax: 16,
        eps: 1e-6,
        theta: 1e7,
        rope_dims: 64,
        carrier: Carrier::Q4,
        lm: Carrier::Q8,
    }
}

/// A deterministic Q32.32 activation in [−8, 8): `x[j] = (splitmix(j) mod 2^16 − 2^15)·2^12`.
fn activation(k: usize) -> Vec<i64> {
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

/// The per-row epilogue bound: the f32 epilogue's rounding,
/// `Σ_b |sx_b·d_b·(2·sub + 1)·2^-slope_shift·dot_b|·blocks·eps`, the block's integer sum read from
/// the stored blocks through the carrier view.
fn epilogue_bound(t: u32, raw: &[u8], k: usize, r: usize, act: &Q8Activation) -> f64 {
    let (_, bb) = block_geom(t).unwrap();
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
    terms.abs() * (k as f64 / 32.0) * f64::from(f32::EPSILON)
}

/// The exact f64 fold of one stored row against `x` (f32 values) and the summed term magnitudes.
fn exact_f64(t: u32, raw: &[u8], k: usize, r: usize, x: &[f32]) -> (f64, f64) {
    let (_, bb) = block_geom(t).unwrap();
    let row = &raw[r * (k / 256) * bb..(r + 1) * (k / 256) * bb];
    let (mut acc, mut sum_abs) = (0f64, 0f64);
    for b in 0..k / 32 {
        let blk = &row[b / 8 * bb..(b / 8 + 1) * bb];
        let g = iq_group(t, blk, b % 8).expect("group");
        let d = f64::from(nous::format::quant::f16_to_f32(iq_d(t, blk).unwrap()));
        for j in 0..32 {
            let w = d
                * (2.0 * f64::from(g.sub[j / 16]) + 1.0)
                * f64::from(g.slope_factor())
                * f64::from(g.lattice[j]);
            let term = w * f64::from(x[b * 32 + j]);
            acc += term;
            sum_abs += term.abs();
        }
    }
    (acc, sum_abs)
}

#[test]
#[ignore = "reads the GSQ-RCO shard: run in release with --ignored and GSQ_IQ_GGUF"]
fn iq3_iq1m_tensors_through_the_chain_loader_expand_nothing() {
    let Ok(shard) = std::env::var("GSQ_IQ_GGUF") else {
        println!("SKIP: GSQ_IQ_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&shard).expect("gguf open");
    let cfg = layer_cfg();

    // ── the control: the counter is live ───────────────────────────────────────────────────
    let f32_tensor = "blk.0.ffn_gate_inp.weight";
    let t = gguf.header.tensor(f32_tensor).expect("an F32 tensor");
    assert_eq!(t.dims, vec![2048, 256], "the 35B's F32 router tensor");
    assert_eq!(expand_count::take(), 0, "nothing expanded before the chain");
    let v = gguf.dequant_prefix(f32_tensor, 2048).expect("dequant F32");
    assert_eq!(v.len(), 2048);
    assert_eq!(
        expand_count::take(),
        2048,
        "the counter counts a real f32 expansion"
    );

    // ── every tensor of the four types through pack_group: the stored fields, nothing else ────
    let mut first_group: Vec<(u32, Carrier, Vec<String>, usize, Vec<u8>)> = Vec::new();
    for (t, carrier, n_tensors, blocks) in TYPES {
        let (qk, bb) = block_geom(t).unwrap();
        let mut stored_bytes = 0u64;
        let mut carrier_bytes = 0usize;
        let mut seen = 0usize;
        let mut li = 0usize;
        let mut served_pair: Option<(String, String)> = None;
        while li < 64 {
            let gate = format!("blk.{li}.ffn_gate_exps.weight");
            let up = format!("blk.{li}.ffn_up_exps.weight");
            let down = format!("blk.{li}.ffn_down_exps.weight");
            let g = gguf.header.tensor(&gate);
            let u = gguf.header.tensor(&up);
            let d = gguf.header.tensor(&down);
            // the loader's groups: gate+up when both are this type, down alone
            let mut groups: Vec<(Vec<String>, usize)> = Vec::new();
            if g.is_some_and(|td| td.ggml_type == t) && u.is_some_and(|td| td.ggml_type == t) {
                groups.push((vec![gate.clone(), up.clone()], K_GATE));
                if served_pair.is_none() {
                    served_pair = Some((gate.clone(), up.clone()));
                }
            }
            if d.is_some_and(|td| td.ggml_type == t) {
                groups.push((vec![down.clone()], K_DOWN));
            }
            for (names, k) in &groups {
                let mut rows_total = 0usize;
                for n in names {
                    let td = gguf.header.tensor(n).expect("expert tensor");
                    assert_eq!(td.ggml_type, t, "{n} is {}", carrier.name());
                    let nb = td
                        .n_bytes()
                        .expect("the tensor's byte count")
                        .expect("a geometry");
                    stored_bytes += nb;
                    let rows: u64 = td.dims.iter().skip(1).product::<u64>().max(1);
                    rows_total += rows as usize;
                    seen += 1;
                }
                let (p, got) = pack_group(&gguf, names, *k, &cfg, true, true).expect("pack_group");
                assert_eq!(
                    got, carrier,
                    "{names:?}: the group is the stored {carrier:?} fields"
                );
                assert_eq!(p.m, rows_total);
                assert_eq!(p.k, *k);
                assert_eq!(
                    p.words.len(),
                    rows_total * (k / 32) * carrier.words_per_block() as usize,
                    "{names:?}: the stored words, {} per 32-block",
                    carrier.words_per_block()
                );
                assert_eq!(
                    p.dm.len(),
                    rows_total * (k / 32),
                    "{names:?}: one dm word per 32-block"
                );
                assert!(
                    p.dmf.is_empty() && p.cpu.is_empty() && p.qsub.is_empty() && p.tldm.is_empty(),
                    "{names:?}: the stored fields plus the kind, nothing else"
                );
                // every dm word carries the stored f16 d: a finite half
                for b in 0..k / 32 {
                    let w = p.dm[b * rows_total];
                    assert!(
                        w as u16 & 0x7c00 != 0x7c00,
                        "{names:?}: dm carries a non-finite f16"
                    );
                }
                carrier_bytes += p.words.len() * 4 + p.dm.len() * 4;
                assert_eq!(
                    expand_count::get(),
                    0,
                    "{names:?}: pack_group expanded f32 weights"
                );
            }
            li += 1;
        }
        assert_eq!(
            seen, n_tensors,
            "{carrier:?}: every tensor of the type went through pack_group"
        );
        assert_eq!(
            stored_bytes,
            blocks * bb as u64,
            "{carrier:?}: the stored GGUF bytes"
        );
        let weights = blocks * qk as u64;
        assert_eq!(stored_bytes, weights / qk as u64 * bb as u64);
        assert_eq!(
            carrier_bytes as u64,
            weights / 32 * 4 * (u64::from(carrier.words_per_block()) + 1),
            "{carrier:?}: the carrier bytes the kernels read"
        );
        println!(
            "{carrier:?}: {seen} tensors through pack_group, stored GGUF bytes {stored_bytes} ({:.4} B/w), carrier {carrier_bytes} B ({:.4} B/w: {} words + dm per 32-block), f32 expansions {}",
            stored_bytes as f64 / weights as f64,
            carrier_bytes as f64 / weights as f64,
            carrier.words_per_block(),
            expand_count::get()
        );
        // the served group: the gate/up pair, or the first GROUP_ROWS rows of the first `down`
        // tensor (a type the shard stores only as `ffn_down_exps`, k = 512) through the one
        // packer `pack_group` calls
        let mut served: Option<(Vec<String>, usize, Vec<u8>)> = None;
        if let Some((gate, up)) = served_pair {
            let names = vec![gate.clone(), up.clone()];
            let mut raw = Vec::with_capacity(GROUP_ROWS * (K_GATE / 256) * bb);
            for n in &names {
                let td = gguf.header.tensor(n).expect("expert tensor");
                raw.extend_from_slice(&gguf.tensor_bytes(td).expect("tensor bytes"));
            }
            served = Some((names, K_GATE, raw));
        } else {
            let mut li = 0usize;
            while li < 64 && served.is_none() {
                let down = format!("blk.{li}.ffn_down_exps.weight");
                if gguf
                    .header
                    .tensor(&down)
                    .is_some_and(|td| td.ggml_type == t)
                {
                    let td = gguf.header.tensor(&down).expect("down tensor");
                    let bytes = gguf.tensor_bytes(td).expect("tensor bytes");
                    let row_bytes = (K_DOWN / 256) * bb;
                    served = Some((vec![down], K_DOWN, bytes[..GROUP_ROWS * row_bytes].to_vec()));
                }
                li += 1;
            }
        }
        let (names, k, raw) = served.expect("the shard carries the type");
        first_group.push((t, carrier, names, k, raw));
    }
    assert_eq!(expand_count::take(), 0);

    // the chart of each served group through the one raw packer (the packer behind pack_group)
    let first_group: Vec<(
        u32,
        Carrier,
        Vec<String>,
        usize,
        nous::gpu::decode::pack::Proj,
        Vec<u8>,
    )> = first_group
        .into_iter()
        .map(|(t, carrier, names, k, raw)| {
            let rows = raw.len() / ((k / 256) * bb_of(t));
            let p = match carrier {
                Carrier::IQ3_XXS => pack_iq3_xxs_raw(&raw, rows, k),
                Carrier::IQ3_S => pack_iq3_s_raw(&raw, rows, k),
                _ => pack_iq1_m_raw(&raw, rows, k),
            }
            .expect("the raw packer");
            assert!(p.dmf.is_empty() && p.cpu.is_empty() && p.tldm.is_empty());
            assert_eq!(
                expand_count::get(),
                0,
                "the raw packer expanded f32 weights"
            );
            (t, carrier, names, k, p, raw)
        })
        .collect();
    let _ = (&gguf, &cfg);

    // ── per type, serve the first group: a gate/up pair (IQ3_S, IQ1_M: k = 2048) or, for the
    // type the shard stores only as `ffn_down_exps` (IQ3_XXS: k = 512), the first GROUP_ROWS rows
    // of the first down tensor through the same packer `pack_group` calls ──────────────────
    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!(
                "no Vulkan device ({e}): the CPU leg ends here; f32 expansions {}",
                expand_count::get()
            );
            assert_eq!(expand_count::take(), 0);
            return;
        }
    };
    println!("device: {}", g.device_name());
    let ks = Carrier::ksigns_words();
    for (t, carrier, names, k, p, raw) in &first_group {
        let (t, carrier, k) = (*t, *carrier, *k);
        let names: Vec<String> = names.clone();
        let (_, bb) = block_geom(t).unwrap();
        let rows = raw.len() / ((k / 256) * bb);
        println!("{carrier:?} serving {names:?} at k = {k}: {rows} rows");
        let x = activation(k);
        let act = Q8Activation::quantize(&x).expect("the activation quantizes");
        let t0 = std::time::Instant::now();
        let cpu = lattice_rows(t, raw, rows, k, &act).expect("the CPU carrier");
        println!(
            "{carrier:?} CPU carrier (lattice_rows): {rows} rows x {k} in {:.2} s; f32 expansions {}",
            t0.elapsed().as_secs_f64(),
            expand_count::get()
        );
        assert_eq!(
            expand_count::get(),
            0,
            "the CPU carrier expanded f32 weights"
        );

        // the device: XQ in the natural order, SX, XS zeros, the lattice and the sign patterns
        let codes = act.codes();
        let mut xq = vec![0u32; k / 4];
        for (w, chunk) in codes.as_chunks::<4>().0.iter().enumerate() {
            let b = |i: usize| u32::from(chunk[i] as u8);
            xq[w] = b(0) | (b(1) << 8) | (b(2) << 16) | (b(3) << 24);
        }
        let sx: Vec<f32> = act
            .scales()
            .iter()
            .map(|&s| (s as f64 / 4294967296.0) as f32)
            .collect();
        let xs = vec![0f32; k / 32];
        let lutb = g.upload(&carrier.lattice_words());
        let ksb = g.upload(&ks);
        let wb = g.upload(&p.words);
        let dmb = g.upload(&p.dm);
        let xqb = g.upload(&xq);
        let xsb = g.upload(&xs);
        let sxb = g.upload(&sx);
        let out = output_buffer(&g, rows);
        let pipe = g.pipeline(
            &gemv_dp4a_dyn_bytes_sc(rows as u32, k as u32, 256, 1, carrier, false),
            8,
        );
        let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb, &lutb, &ksb]);
        let t0 = std::time::Instant::now();
        let got = unsafe {
            g.run(&[Dispatch {
                pipe,
                dset,
                groups: ((rows as u32).div_ceil(256), 1),
            }]);
            readback(&g, out.buffer, rows)
        };
        println!(
            "{carrier:?} DP4A decode kernel: {rows} rows x {k} dispatched and read back in {:.2} s",
            t0.elapsed().as_secs_f64()
        );
        assert_eq!(
            expand_count::get(),
            0,
            "the DP4A kernel expanded f32 weights"
        );
        let (mut worst, mut rel, mut bound) = (0f64, 0f64, 0f64);
        let mut nonzero = 0usize;
        for (r, &gr) in got.iter().enumerate() {
            let w = cpu[r] as f64 / 4294967296.0;
            let diff = (f64::from(gr) - w).abs();
            nonzero += usize::from(diff > 0.0);
            worst = worst.max(diff);
            rel = rel.max(diff / w.abs().max(1e-30));
            bound = bound.max(epilogue_bound(t, raw, k, r, &act));
        }
        println!(
            "{carrier:?} DP4A vs CPU carrier over {rows} rows: max abs {worst:e}, max rel {rel:e}, rows off the exact value {nonzero}, worst epilogue bound {bound:e}"
        );
        assert!(
            worst <= bound,
            "{carrier:?}: max abs {worst:e} exceeds the epilogue bound {bound:e}: the integer dot is not exact"
        );

        // the scalar GEMV over expert 0 (512 rows) of the same k-packed chart
        let m = ROWS_PER_EXPERT_GATE;
        let wpb = carrier.words_per_block() as usize;
        let mut fw = vec![0u32; m * (k / 32) * wpb];
        let mut fdm = vec![0u32; m * (k / 32)];
        for b in 0..k / 32 {
            for w in 0..wpb {
                for r in 0..m {
                    fw[(b * wpb + w) * m + r] = p.words[(b * wpb + w) * rows + r];
                }
            }
            for r in 0..m {
                fdm[b * m + r] = p.dm[b * rows + r];
            }
        }
        let xf: Vec<f32> = x
            .iter()
            .map(|&v| (v as f64 / 4294967296.0) as f32)
            .collect();
        let xfb = g.upload(&xf);
        let xszb = g.upload(&vec![0f32; k / 32]);
        let fwb = g.upload(&fw);
        let dmfb = g.upload(&fdm);
        let out2 = output_buffer(&g, m);
        let pipe2 = g.pipeline(&gemv_bytes(m as u32, k as u32, 64, 1, carrier), 7);
        let dset2 = g.bind(&pipe2, &[&fwb, &xfb, &out2, &dmfb, &xszb, &lutb, &ksb]);
        let got2 = unsafe {
            g.run(&[Dispatch {
                pipe: pipe2,
                dset: dset2,
                groups: ((m as u32).div_ceil(64), 1),
            }]);
            readback(&g, out2.buffer, m)
        };
        let (mut worst2, mut bound2) = (0f64, 0f64);
        for (r, &gr) in got2.iter().enumerate() {
            let row_off = r * (k / 256) * bb;
            let (want, sum_abs) = exact_f64(t, &raw[row_off..row_off + (k / 256) * bb], k, 0, &xf);
            let diff = (f64::from(gr) - want).abs();
            worst2 = worst2.max(diff);
            bound2 = bound2.max(sum_abs * k as f64 * f64::from(f32::EPSILON));
        }
        println!(
            "{carrier:?} scalar GEMV vs the exact f64 fold over expert 0 ({m} rows): max abs {worst2:e}, bound {bound2:e}"
        );
        assert!(
            worst2 <= bound2,
            "{carrier:?} scalar: max abs {worst2:e} exceeds the bound {bound2:e}"
        );
        assert_eq!(
            expand_count::get(),
            0,
            "the scalar GEMV expanded f32 weights"
        );
    }
    assert_eq!(
        expand_count::take(),
        0,
        "THE PIN: every IQ3_XXS / IQ3_S / IQ1_M tensor of the GSQ-RCO shard through the chain loader and both device kernels formed no f32 weight"
    );
}
