//! The MoE forms of the IQ4 carriers on REAL blocks: the routed DP4A gemv (`gemv_dp4a_moe_bytes`)
//! and the scalar GEMV's MoE form (`gemv_moe_bytes`) with two experts' charts concatenated as the
//! host loader keeps them, each expert's scale face at the carrier's own stride — `dm_per_expert`
//! is `(k/32)·m` words for a lattice carrier, `n` and not the f32 pair face's `2n` — and the
//! slots bound to the experts out of order (`SEL = [1, 0]`), so a stride that landed on the
//! neighbouring expert would read the right shape and the wrong scales.
//!
//! The DP4A form folds the same int8 activation chart as the CPU carrier (`engine::iq4_rows`):
//! the integer dot is exact and the f32 epilogue is the bound. The scalar form takes the TRUE
//! f32 activation and is compared against the exact f64 fold of each expert's chart.
//!
//! `IQ4_XS_RAW` stages the 136-byte blocks (the 35B's layers 0-7 expert tensors): expert `e`
//! takes rows `e·m .. (e+1)·m` of the stream, `m = 512` rows of `k = 2048`. Skipped without a
//! Vulkan device or the staged stream. Run on lavapipe with
//! `VK_ICD_FILENAMES=VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device identity harness: the printed row is the artifact"
)]

use nous::engine::{iq4_rows, Q8Activation};
use nous::format::quant::{f16_to_f32, GGML_TYPE_IQ4_XS, KVALUES_IQ4NL};
use nous::gpu::decode::pack::pack_iq4_xs_raw;
use nous::gpu::simt::{gemv_dp4a_moe_bytes, gemv_moe_bytes, Carrier};
use nous::gpu::vulkan::{
    BufferCopy, Handle, ACCESS_HOST_READ, ACCESS_TRANSFER_WRITE, STAGE_HOST, STAGE_TRANSFER,
};
use nous::gpu::{Buffer, Dispatch, Gpu};

const M: usize = 512; // rows an expert (the 35B's expert_feed_forward_length)
const K: usize = 2048; // the 35B's embedding_length
const ROW_BYTES: usize = (K / 256) * 136;
const DP4A_LOCAL: u32 = 256;
const SCALAR_LOCAL: u32 = 64;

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

#[test]
#[ignore = "needs a Vulkan device and IQ4_XS_RAW (the staged 35B expert blocks)"]
fn iq4_xs_moe_forms_read_each_experts_scale_face_at_the_carrier_stride() {
    let Ok(path) = std::env::var("IQ4_XS_RAW") else {
        println!("SKIP: IQ4_XS_RAW not set");
        return;
    };
    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device ({e})");
            return;
        }
    };
    println!("device: {}", g.device_name());
    let raw = std::fs::read(path).expect("read IQ4_XS_RAW");
    assert!(raw.len() >= 2 * M * ROW_BYTES, "two experts' rows");
    // two experts' charts, each packed alone and concatenated as the host loader keeps them:
    // expert e's rows e·m..(e+1)·m of the stream, its chart contiguous (words, then dm)
    let experts = &raw[..2 * M * ROW_BYTES];
    let packs: Vec<_> = (0..2)
        .map(|e| {
            pack_iq4_xs_raw(&experts[e * M * ROW_BYTES..(e + 1) * M * ROW_BYTES], M, K)
                .expect("pack")
        })
        .collect();
    let words: Vec<u32> = packs.iter().flat_map(|q| q.words.iter().copied()).collect();
    let dm: Vec<u32> = packs.iter().flat_map(|q| q.dm.iter().copied()).collect();
    let blocks = K / 32;
    let wpe = (K / 8) * M; // one expert's nibble plane
    let dmpe = blocks * M; // one expert's dm face: n words per (block, row), NOT 2n
    let x = activation(K);
    let act = Q8Activation::quantize(&x).expect("the activation quantizes");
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
    let want: Vec<Vec<i64>> = (0..2)
        .map(|e| {
            iq4_rows(
                GGML_TYPE_IQ4_XS,
                &experts[e * M * ROW_BYTES..(e + 1) * M * ROW_BYTES],
                M,
                K,
                &act,
            )
            .expect("the CPU carrier")
        })
        .collect();
    // the code of expert e, row r, element kk in the concatenated chart
    let code = |e: usize, r: usize, kk: usize| -> usize {
        ((words[e * (K / 8) * M + (kk / 8) * M + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize
    };
    let scale_word = |e: usize, r: usize, b: usize| dm[e * blocks * M + b * M + r];

    // ── the routed DP4A form: SEL = [1, 0], slot s folds expert SEL[s] ─────────────────────
    let wb = g.upload(&words);
    let dmb = g.upload(&dm);
    let xqb = g.upload(&xq);
    let xsb = g.upload(&vec![0f32; blocks]);
    let sxb = g.upload(&sx);
    let selb = g.upload(&[1u32, 0u32]);
    let out = output_buffer(&g, 2 * M);
    let pipe = g.pipeline(
        &gemv_dp4a_moe_bytes(
            M as u32,
            K as u32,
            DP4A_LOCAL,
            Carrier::IQ4_XS,
            wpe as u32,
            dmpe as u32,
            false,
            false,
        ),
        7,
    );
    let dset = g.bind(&pipe, &[&wb, &xqb, &out, &dmb, &xsb, &sxb, &selb]);
    let got = unsafe {
        g.run(&[Dispatch {
            pipe,
            dset,
            groups: ((M as u32).div_ceil(DP4A_LOCAL), 2),
        }]);
        readback(&g, out.buffer, 2 * M)
    };
    for (s, &e) in [1usize, 0usize].iter().enumerate() {
        let (mut worst, mut bound) = (0f64, 0f64);
        for r in 0..M {
            let w = want[e][r] as f64 / 4294967296.0;
            worst = worst.max((f64::from(got[s * M + r]) - w).abs());
            let mut terms = 0f64;
            for b in 0..blocks {
                let dmw = scale_word(e, r, b);
                let d = f64::from(f16_to_f32(dmw as u16));
                let sub = f64::from((dmw >> 16) as u8 as i8);
                let mut dot = 0i64;
                for j in 0..32 {
                    let kk = b * 32 + j;
                    dot += i64::from(KVALUES_IQ4NL[code(e, r, kk)]) * i64::from(codes[kk]);
                }
                terms += (act.scales()[b] as f64 / 4294967296.0) * d * sub * dot as f64;
            }
            bound += terms.abs() * (K as f64 / 32.0) * f64::from(f32::EPSILON);
        }
        println!(
            "DP4A MoE slot {s} (expert {e}): max abs {worst:e} against the CPU carrier, epilogue bound {bound:e}"
        );
        assert!(worst <= bound, "slot {s}: {worst:e} exceeds {bound:e}");
    }

    // ── the scalar GEMV's MoE form: the chart column-major (8 rows a word), dm_per_expert = n ──
    let groups = M / 8;
    let mut fwords = vec![0u32; K * groups * 2];
    for (e, q) in packs.iter().enumerate() {
        for kk in 0..K {
            let shift = (kk % 8) as u32 * 4;
            let src = (kk / 8) * M;
            for r0 in 0..groups {
                let mut word = 0u32;
                for l in 0..8 {
                    word |= ((q.words[src + r0 * 8 + l] >> shift) & 0xF) << (l as u32 * 4);
                }
                fwords[e * K * groups + kk * groups + r0] = word;
            }
        }
    }
    // the scalar form's dm face is the same per-expert `dm[b·M + r]`: n words per expert
    let fdm = dm.clone();
    let xf: Vec<f32> = x
        .iter()
        .map(|&v| (v as f64 / 4294967296.0) as f32)
        .collect();
    let fwb = g.upload(&fwords);
    let xfb = g.upload(&xf);
    let xszb = g.upload(&vec![0f32; blocks]);
    let dmfb = g.upload(&fdm);
    let out2 = output_buffer(&g, 2 * M);
    let pipe2 = g.pipeline(
        &gemv_moe_bytes(
            M as u32,
            K as u32,
            SCALAR_LOCAL,
            Carrier::IQ4_XS,
            (K * groups) as u32,
            dmpe as u32,
        ),
        6,
    );
    let dset2 = g.bind(&pipe2, &[&fwb, &xfb, &out2, &dmfb, &xszb, &selb]);
    let got2 = unsafe {
        g.run(&[Dispatch {
            pipe: pipe2,
            dset: dset2,
            groups: ((M as u32).div_ceil(SCALAR_LOCAL), 2),
        }]);
        readback(&g, out2.buffer, 2 * M)
    };
    let mut worst2 = 0f64;
    for (s, &e) in [1usize, 0usize].iter().enumerate() {
        for r in 0..M {
            let mut want2 = 0f64;
            for b in 0..blocks {
                let dmw = scale_word(e, r, b);
                let d = f64::from(f16_to_f32(dmw as u16));
                let sub = f64::from((dmw >> 16) as u8 as i8);
                for j in 0..32 {
                    let kk = b * 32 + j;
                    want2 += d * sub * f64::from(KVALUES_IQ4NL[code(e, r, kk)]) * f64::from(xf[kk]);
                }
            }
            worst2 = worst2.max((f64::from(got2[s * M + r]) - want2).abs());
        }
    }
    println!(
        "scalar GEMV MoE (dm_per_expert = {dmpe} words, SEL = [1, 0]): max abs {worst2:e} against the exact f64 fold over both slots"
    );
    assert!(worst2 < 1e-2, "scalar MoE max abs {worst2:e}");
}
