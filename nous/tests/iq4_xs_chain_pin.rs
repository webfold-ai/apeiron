//! THE COUNTING PIN — the 35B UD-Q4_K_M shard's layers 0-7 gate/up through the chain loader's own
//! packer, served through the IQ4 carriers, with ZERO `f32` weight expansions.
//!
//! The 16 `ffn_{gate,up}_exps` tensors of layers 0-7 of `Qwen4-35B-A3B-UD-Q4_K_M` shard 1 (sha256
//! `d37d1909…`) are the model's `IQ4_XS` tensors: `[256 experts, 512, 2048]`, 136-byte blocks. Each
//! layer's `gate`,`up` pair goes through `gpu::decode::state::pack_group` — the function
//! `LayerW::load` calls for every projection of the decode chain — and comes out the STORED block
//! (`Carrier::IQ4_XS`: the nibble plane plus the one `dm` word per block, `f16(d) | sub<<16 |
//! sub<<24`), nothing else: no `dmf`, no `cpu` mirror, no f32 row. Layer 0's group is then served:
//! on the device (when one is present) through the DP4A decode kernel's lattice arm over every
//! row, and through the scalar GEMV over expert 0; on the host through the CPU carrier
//! (`iq4_rows`, the `KernelMode::Q8Act` row). Both device kernels are compared with the CPU
//! carrier on the same int8 activation chart: the integer dot is exact and the f32 epilogue is the
//! bound (asserted), and the scalar GEMV against the exact f64 fold of the same chart.
//!
//! The counter (`format::expand_count`, feature `expand-count`) is read at every stage and must be
//! 0 after the whole chain — and a control reads it non-zero on purpose first (`Gguf::dequant`
//! of one F32 tensor of the same shard), so a dead counter cannot pass.
//!
//! Two byte counts, kept apart: the STORED GGUF bytes of the 16 tensors are 2,281,701,376
//! (0.53125 B/w: 136 B per 256 weights); the CARRIER the kernels read is 2,684,354,560 B
//! (0.625 B/w: the 0.5 B/w nibble plane plus the 0.125 B/w `dm` word per 32-block). The pin is
//! that no f32 weight is formed on the way from one to the other.
//!
//! Run: `IQ4_35B_SHARD1=<shard 1> cargo test --release -p nous --features gpu,expand-count
//! --test iq4_xs_chain_pin -- --ignored --nocapture` on the box (CPU only when no Vulkan device is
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

use nous::engine::{iq4_rows, Q8Activation};
use nous::format::expand_count;
use nous::format::gguf::Gguf;
use nous::format::quant::{f16_to_f32, GGML_TYPE_IQ4_XS, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL, QK_K};
use nous::gpu::decode::state::{pack_group, LayerCfg};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::{Buffer, Dispatch, Gpu};

const K: usize = 2048; // the 35B's embedding_length: every expert row's width
const EXPERTS: usize = 256;
const ROWS_PER_EXPERT: usize = 512;
const ROWS: usize = EXPERTS * ROWS_PER_EXPERT; // 131 072 rows a tensor, 262 144 a gate/up group
const GROUP_ROWS: usize = 2 * ROWS;
const BLOCKS_PER_ROW: usize = K / QK_K; // 256-weight super-blocks a row (the stored block)
const DM_PER_ROW: usize = K / 32; // one dm word per 32-block a row (the packer's scale face)

fn layer_cfg() -> LayerCfg {
    LayerCfg {
        hidden: K as u32,
        dff: ROWS_PER_EXPERT as u32,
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
                .wrapping_add(0x6764);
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

/// The per-row epilogue bound: the f32 epilogue's rounding, `Σ_b |sx_b·d_b·sub_b·dot_b|·blocks·eps`.
fn epilogue_bound(words: &[u32], dm: &[u32], m: usize, act: &Q8Activation, r: usize) -> f64 {
    let codes = act.codes();
    let mut terms = 0f64;
    for b in 0..K / 32 {
        let dmw = dm[b * m + r];
        let d = f64::from(f16_to_f32(dmw as u16));
        let sub = f64::from((dmw >> 16) as u8 as i8);
        let mut dot = 0i64;
        for j in 0..32 {
            let kk = b * 32 + j;
            let c = ((words[(kk / 8) * m + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
            dot += i64::from(KVALUES_IQ4NL[c]) * i64::from(codes[kk]);
        }
        terms += (act.scales()[b] as f64 / 4294967296.0) * d * sub * dot as f64;
    }
    // the running f32 sum rounds once per block against its own magnitude (the triangle
    // inequality bounds it by the summed term magnitudes)
    terms.abs() * (K as f64 / 32.0) * f64::from(f32::EPSILON)
}

#[test]
#[ignore = "reads the 35B shard: run in release with --ignored and IQ4_35B_SHARD1"]
fn iq4_xs_layers0_7_gateup_through_the_chain_loader_expand_nothing() {
    let Ok(shard) = std::env::var("IQ4_35B_SHARD1") else {
        println!("SKIP: IQ4_35B_SHARD1 not set");
        return;
    };
    let gguf = Gguf::open(&shard).expect("gguf open");
    let cfg = layer_cfg();

    // ── the control: the counter is live ───────────────────────────────────────────────────
    // One F32 tensor of the same shard through the GGUF reader's dequantizer counts its weights.
    let f32_tensor = "blk.0.ffn_gate_inp.weight";
    let t = gguf.header.tensor(f32_tensor).expect("an F32 tensor");
    assert_eq!(t.dims, vec![2048, 256], "the 35B's F32 router tensor");
    let before = expand_count::take();
    assert_eq!(before, 0, "nothing expanded before the chain");
    let v = gguf.dequant_prefix(f32_tensor, 2048).expect("dequant F32");
    assert_eq!(v.len(), 2048);
    assert_eq!(
        expand_count::take(),
        2048,
        "the counter counts a real f32 expansion"
    );

    // ── layers 0-7 gate/up through pack_group: the stored block, nothing else ─────────────
    let mut total_bytes = 0usize;
    let mut stored_bytes = 0usize;
    for li in 0..8 {
        let names: Vec<String> = [
            format!("blk.{li}.ffn_gate_exps.weight"),
            format!("blk.{li}.ffn_up_exps.weight"),
        ]
        .to_vec();
        for n in &names {
            let t = gguf.header.tensor(n).expect("expert tensor");
            assert_eq!(t.ggml_type, GGML_TYPE_IQ4_XS, "{n} is IQ4_XS");
            assert_eq!(t.dims, vec![2048, 512, 256], "{n} is [2048, 512, 256]");
            let nb = t
                .n_bytes()
                .expect("the tensor's byte count")
                .expect("IQ4_XS has a geometry");
            stored_bytes += usize::try_from(nb).expect("the byte count fits usize");
        }
        let (p, carrier) = pack_group(&gguf, &names, K, &cfg, true, true).expect("pack_group");
        assert_eq!(
            carrier,
            Carrier::IQ4_XS,
            "layer {li}: the group is the stored IQ4_XS block"
        );
        assert_eq!(p.m, GROUP_ROWS);
        assert_eq!(p.k, K);
        assert_eq!(
            p.words.len(),
            GROUP_ROWS * K / 8,
            "the nibble plane, 8 codes a word"
        );
        assert_eq!(
            p.dm.len(),
            GROUP_ROWS * DM_PER_ROW,
            "one dm word per 32-block"
        );
        assert!(
            p.dmf.is_empty() && p.cpu.is_empty() && p.qsub.is_empty() && p.tldm.is_empty(),
            "layer {li}: the stored block plus the kind, nothing else"
        );
        // every dm word is the stored scale bits: f16(d) and the sign-extended byte twice
        for b in 0..DM_PER_ROW {
            let w = p.dm[b * GROUP_ROWS];
            assert_eq!(
                (w >> 16) as u8,
                (w >> 24) as u8,
                "the sub-scale byte in both halves"
            );
            let _ = f16_to_f32(w as u16);
        }
        total_bytes += p.words.len() * 4 + p.dm.len() * 4;
        assert_eq!(
            expand_count::get(),
            0,
            "layer {li}: pack_group expanded f32 weights"
        );
        println!(
            "layer {li}: pack_group gate/up -> Carrier::IQ4_XS, {} words, {} dm words, {} B carrier, f32 expansions {}",
            p.words.len(),
            p.dm.len(),
            p.words.len() * 4 + p.dm.len() * 4,
            expand_count::get()
        );
        drop(p);
    }
    // the two byte counts, from the geometry: 16 tensors of 256·512·2048 weights
    const WEIGHTS: usize = 16 * 256 * 512 * 2048;
    // stored: 136 B per 256 weights (0.53125 B/w)
    assert_eq!(
        stored_bytes, 2_281_701_376,
        "the stored GGUF bytes of the 16 tensors"
    );
    assert_eq!(stored_bytes, WEIGHTS / 256 * IQ4_XS_BLOCK_BYTES);
    // carrier: the nibble plane (0.5 B/w) plus one dm word per 32-block (0.125 B/w) = 0.625 B/w
    assert_eq!(
        total_bytes, 2_684_354_560,
        "the carrier bytes the kernels read"
    );
    assert_eq!(total_bytes, WEIGHTS / 8 * 4 + WEIGHTS / 32 * 4);
    println!(
        "layers 0-7 gate/up through the chain loader: 16 IQ4_XS tensors, stored GGUF bytes {stored_bytes} (0.53125 B/w), carrier {total_bytes} B (0.625 B/w: nibble plane + dm), f32 expansions {}",
        expand_count::get()
    );
    assert_eq!(expand_count::get(), 0);

    // ── serve layer 0's gate/up ───────────────────────────────────────────────────────────
    let names: Vec<String> = [
        "blk.0.ffn_gate_exps.weight".to_string(),
        "blk.0.ffn_up_exps.weight".to_string(),
    ]
    .to_vec();
    let (p, carrier) = pack_group(&gguf, &names, K, &cfg, true, true).expect("pack_group");
    assert_eq!(carrier, Carrier::IQ4_XS);
    // the stored bytes, for the CPU carrier: the same row concatenation pack_group read
    let mut raw = Vec::with_capacity(GROUP_ROWS * BLOCKS_PER_ROW * IQ4_XS_BLOCK_BYTES);
    for n in &names {
        let t = gguf.header.tensor(n).expect("expert tensor");
        raw.extend_from_slice(&gguf.tensor_bytes(t).expect("tensor bytes"));
    }
    let x = activation(K);
    let act = Q8Activation::quantize(&x).expect("the activation quantizes");
    assert_eq!(act.len(), K);
    assert_eq!(
        expand_count::get(),
        0,
        "the activation chart expands nothing"
    );

    // the CPU carrier (KernelMode::Q8Act's row) over every row of the group
    let t0 = std::time::Instant::now();
    let cpu = iq4_rows(GGML_TYPE_IQ4_XS, &raw, GROUP_ROWS, K, &act).expect("the CPU carrier");
    assert_eq!(cpu.len(), GROUP_ROWS);
    println!(
        "CPU carrier (iq4_rows): {} rows x {K} in {:.2} s; f32 expansions {}",
        GROUP_ROWS,
        t0.elapsed().as_secs_f64(),
        expand_count::get()
    );
    assert_eq!(
        expand_count::get(),
        0,
        "the CPU carrier expanded f32 weights"
    );
    // a spot check of the carrier against the block oracle's arithmetic in i128 (one row, Q32)
    {
        let r = 7usize;
        let mut acc = 0i128;
        for b in 0..K / 32 {
            let dmw = p.dm[b * GROUP_ROWS + r];
            let df = f16_to_f32(dmw as u16);
            let sub = i64::from((dmw >> 16) as u8 as i8);
            let dfixed = (df as f64 * 4294967296.0).round() as i64;
            let mut dot = 0i64;
            for j in 0..32 {
                let kk = b * 32 + j;
                let c =
                    ((p.words[(kk / 8) * GROUP_ROWS + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                dot += i64::from(KVALUES_IQ4NL[c]) * i64::from(act.codes()[kk]);
            }
            acc += i128::from(act.scales()[b]) * i128::from(dfixed * sub) * i128::from(dot);
        }
        // f16 → f32 → Q32.32 is exact (11-bit mantissa), so this is the carrier's own arithmetic,
        // closed by the engine's single `round_shift_32` epilogue (ties upward)
        let closed = ((acc + (1i128 << 31)) >> 32) as i64;
        assert_eq!(
            closed, cpu[r],
            "row {r}: the carrier is the per-block Q32.32 fold"
        );
    }

    // ── the device, when one is present ───────────────────────────────────────────────────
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
    // XQ as the Q4 phase loop reads it: word 2c holds codes 8c+{0,2,4,6}, word 2c+1 codes
    // 8c+{1,3,5,7} (the even nibbles are phase 0), as the bench's `xq_q4_of` packs them.
    let codes = act.codes();
    let mut xq = vec![0u32; K / 4];
    for (c, chunk) in codes.as_chunks::<8>().0.iter().enumerate() {
        let b = |i: usize| u32::from(chunk[i] as u8);
        xq[2 * c] = b(0) | (b(2) << 8) | (b(4) << 16) | (b(6) << 24);
        xq[2 * c + 1] = b(1) | (b(3) << 8) | (b(5) << 16) | (b(7) << 24);
    }
    let sx: Vec<f32> = act
        .scales()
        .iter()
        .map(|&s| (s as f64 / 4294967296.0) as f32)
        .collect();
    let xs = vec![0f32; K / 32];
    let wb = g.upload(&p.words);
    let dmb = g.upload(&p.dm);
    let xqb = g.upload(&xq);
    let xsb = g.upload(&xs);
    let sxb = g.upload(&sx);
    let out = output_buffer(&g, GROUP_ROWS);
    let pipe = g.pipeline(
        &gemv_dp4a_dyn_bytes_sc(GROUP_ROWS as u32, K as u32, 256, 1, Carrier::IQ4_XS, false),
        6,
    );
    let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb]);
    let dispatch = Dispatch {
        pipe,
        dset,
        groups: ((GROUP_ROWS as u32).div_ceil(256), 1),
    };
    let t0 = std::time::Instant::now();
    let got = unsafe {
        g.run(&[dispatch]);
        readback(&g, out.buffer, GROUP_ROWS)
    };
    println!(
        "DP4A IQ4_XS decode kernel: {} rows x {K} dispatched and read back in {:.2} s",
        GROUP_ROWS,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(
        expand_count::get(),
        0,
        "the DP4A kernel expanded f32 weights"
    );
    let (mut worst, mut rel, mut bound) = (0f64, 0f64, 0f64);
    let mut nonzero = 0usize;
    for r in 0..GROUP_ROWS {
        let w = cpu[r] as f64 / 4294967296.0;
        let diff = (f64::from(got[r]) - w).abs();
        if diff > 0.0 {
            nonzero += 1;
        }
        worst = worst.max(diff);
        rel = rel.max(diff / w.abs().max(1e-30));
        bound = bound.max(epilogue_bound(&p.words, &p.dm, GROUP_ROWS, &act, r));
    }
    println!(
        "DP4A IQ4_XS vs CPU carrier over {GROUP_ROWS} rows: max abs {worst:e}, max rel {rel:e}, rows off the exact value {nonzero}, worst epilogue bound {bound:e}"
    );
    assert!(
        worst <= bound,
        "max abs {worst:e} exceeds the epilogue bound {bound:e}: the integer dot is not exact"
    );

    // the scalar GEMV over expert 0 (512 rows): the chart column-major, the TRUE f32 activation
    let m = ROWS_PER_EXPERT;
    let groups = m / 8;
    let mut fwords = vec![0u32; K * groups];
    let mut fdm = vec![0u32; m * DM_PER_ROW];
    for b in 0..DM_PER_ROW {
        for r in 0..m {
            fdm[b * m + r] = p.dm[b * GROUP_ROWS + r];
        }
    }
    for kk in 0..K {
        let shift = (kk % 8) as u32 * 4;
        let src = (kk / 8) * GROUP_ROWS;
        for r0 in 0..groups {
            let mut word = 0u32;
            for l in 0..8 {
                word |= ((p.words[src + r0 * 8 + l] >> shift) & 0xF) << (l as u32 * 4);
            }
            fwords[kk * groups + r0] = word;
        }
    }
    let xf: Vec<f32> = x
        .iter()
        .map(|&v| (v as f64 / 4294967296.0) as f32)
        .collect();
    let fwb = g.upload(&fwords);
    let xfb = g.upload(&xf);
    let xszb = g.upload(&vec![0f32; K / 32]);
    let dmfb = g.upload(&fdm);
    let out2 = output_buffer(&g, m);
    let pipe2 = g.pipeline(&gemv_bytes(m as u32, K as u32, 64, 1, Carrier::IQ4_XS), 5);
    let dset2 = g.bind(&pipe2, &[&fwb, &xfb, &out2, &dmfb, &xszb]);
    let got2 = unsafe {
        g.run(&[Dispatch {
            pipe: pipe2,
            dset: dset2,
            groups: ((m as u32).div_ceil(64), 1),
        }]);
        readback(&g, out2.buffer, m)
    };
    let mut worst2 = 0f64;
    for r in 0..m {
        let mut want = 0f64;
        for b in 0..DM_PER_ROW {
            let dmw = fdm[b * m + r];
            let d = f64::from(f16_to_f32(dmw as u16));
            let sub = f64::from((dmw >> 16) as u8 as i8);
            for j in 0..32 {
                let kk = b * 32 + j;
                let c =
                    ((p.words[(kk / 8) * GROUP_ROWS + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                want += d * sub * f64::from(KVALUES_IQ4NL[c]) * f64::from(xf[kk]);
            }
        }
        worst2 = worst2.max((f64::from(got2[r]) - want).abs());
    }
    println!(
        "scalar GEMV IQ4_XS (dm as u32, sub-scale in-kernel) vs the exact f64 fold over expert 0 ({m} rows): max abs {worst2:e}"
    );
    assert_eq!(
        expand_count::get(),
        0,
        "the scalar GEMV expanded f32 weights"
    );
    assert_eq!(
        expand_count::take(),
        0,
        "THE PIN: the 35B layers 0-7 gate/up through the chain loader and both IQ4 carriers formed no f32 weight"
    );
}
