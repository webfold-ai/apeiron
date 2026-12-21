//! THE ORACLE for the pinned exp and the device attention read (Orca item 723).
//!
//! 1. **The pinned `exp`, device against host, over EVERY binary32 pattern once** (256 chunks of
//!    `2²⁴`: every sign, every exponent, every mantissa; the subnormals, the infinities, every NaN
//!    payload), `exp_pinned_module` against `exp_pinned` — a test that fails on any differing bit
//!    (`the_device_exp_is_the_host_exp_over_every_binary32`; `ITEM723_EXP_SAMPLE=1` runs the
//!    `2²⁴` sample instead, the host suite's range).
//! 2. **The read, device against the host twin, on the real Bonsai rows of the capture** (the
//!    attention layer's post-RoPE query, key and value rows, cycled to 8 / 128 / 2,062 positions —
//!    the values real, the count the context's): the chain's f32 K/V carrier, and apeiron's device
//!    K/V planes as they stand — the int8 K plane with its per-8-block scales, the int4 K plane
//!    (`i4_nibble_slot`, one scale per 32 codes), the f16 V plane, the int8 V plane — packed from
//!    the same rows by the plane writers' own law and decoded on the host by the kernel's decode
//!    (`k8_plane_row`, …) before the twin reads them. Every f64 exponential, every f32 weight and
//!    every f32 output word is compared bit for bit (`the_device_attention_read_is_the_host_read`);
//!    the deviation of a carrier's read from the f32 K read is stated as the carrier's (item 720's
//!    `0.047` relative, inherent), and the counting pin reads 0 f32 expansions.
//! 3. **The host reference's change** (the owner's two-backend acceptance: identical outputs, not
//!    closest-to-libm): the twin with the pin against the chain's libm form on the same rows, in
//!    ulp of the row max — the item 720 class (2 / 4 / 100 at 8 / 128 / 2,062), now the same on
//!    both sides.
//! 4. **The ROW**: the read's time at 8 / 128 / 2,062 positions on both carriers — the device
//!    (one dispatch) against the host twin (sequential, and heads across threads) — and the
//!    projection of the 2K prefill step's reads from the read's own rows (16 attention layers ×
//!    positions `1..=2048`), marked [projection].
//!
//! The device tests are `#[ignore]`d and routed through `tools/gpu-correctness-gate.sh`.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the read and the planes are exercised with short names, as the other gpu_* tests do"
)]

#[path = "support/bonsai_capture.rs"]
mod cap;

use cap::{host_attention_libm, Capture, STAGE_K, STAGE_Q, STAGE_V};
use nous::gpu::nn::{
    attn_read_exact_module, attn_read_groups, attn_read_host, attn_read_module_decorated,
    attn_read_params, attn_read_scratch, AttnRead, KeyCarrier, ValCarrier,
};
use nous::gpu::nn::{
    exp_pinned, exp_pinned_bytes, k4_plane_row, k8_plane_row, pack_k4_row, pack_k8_row,
    pack_v16_row, pack_v8_row, plane_words_of, plane_words_of_i8, range_chunk, sample_range,
    v16_plane_row, v8_plane_row,
};
use nous::gpu::runtime::Gpu;
use nous::gpu::simt::SPV_MAGIC;

const LOCAL: u32 = 256;
const WG: u32 = 256;

fn ulp_f32(x: f32) -> f32 {
    if x == 0.0 {
        return f32::from_bits(1);
    }
    f32::from_bits(x.abs().to_bits() + 1) - x.abs()
}

/// The exp kernel over preallocated, REUSED buffers (`Buffer` leaks its handles on drop, so the
/// exhaustive oracle uploads into and reads back from one pair): `xs` into `xb`, one dispatch, the
/// results copied out of `op`. `pb` carries `params[0] = n`.
unsafe fn device_exp_into(
    gpu: &Gpu,
    pipe: &nous::gpu::runtime::Pipeline,
    xb: &nous::gpu::runtime::Buffer,
    ob: &nous::gpu::runtime::Buffer,
    op: *mut u8,
    pb: &nous::gpu::runtime::Buffer,
    pp: *mut u8,
    xs: &[f32],
) -> Vec<u32> {
    gpu.write_into(xb, xs);
    std::ptr::write(pp.cast::<u32>(), xs.len() as u32);
    let dset = gpu.bind(pipe, &[xb, ob, pb]);
    let groups = (xs.len().div_ceil(LOCAL as usize) as u32, 1);
    gpu.run(&[nous::gpu::runtime::Dispatch {
        pipe: *pipe,
        dset,
        groups,
    }]);
    std::slice::from_raw_parts(op.cast::<u32>(), xs.len()).to_vec()
}

/// THE ORACLE: `exp_pinned` on the device is `exp_pinned` on the host for every binary32 pattern.
/// Exhaustive by default (256 chunks of 2²⁴, 64 MiB a buffer; the host reference over scoped
/// threads); `ITEM723_EXP_SAMPLE=1` runs the `2²⁴` sample of the host suite's range.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn the_device_exp_is_the_host_exp_over_every_binary32() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    assert_eq!(attn_read_exact_module(256, 24, 4, 256)[0], SPV_MAGIC);
    let sample_only = std::env::var("ITEM723_EXP_SAMPLE").is_ok();
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let chunks: Vec<Vec<f32>> = if sample_only {
        println!("ITEM723_EXP_SAMPLE: the 2^24 sample range");
        vec![sample_range()]
    } else {
        (0..=255u8).map(range_chunk).collect()
    };
    // the one pair of buffers every chunk reuses (64 MiB in, 64 MiB out; `Buffer` leaks on drop)
    let pipe = gpu.pipeline(&exp_pinned_bytes(LOCAL), 3);
    let xb = gpu.upload(&chunks[0]);
    let (ob, op) = gpu.host_read_buffer(1 << 26);
    let (pb, pp) = gpu.host_buffer(4);
    let mut checked = 0u64;
    let mut differing = 0u64;
    let mut nan_in = 0u64;
    let mut subnormal_out = 0u64;
    let mut zero_out = 0u64;
    let mut inf_out = 0u64;
    let t0 = std::time::Instant::now();
    for (ci, xs) in chunks.iter().enumerate() {
        let n = xs.len();
        let got = unsafe { device_exp_into(&gpu, &pipe, &xb, &ob, op, &pb, pp, xs) };
        // the host reference, `threads` slices of the chunk
        let want: Vec<u32> = {
            let mut want = vec![0u32; n];
            std::thread::scope(|s| {
                let per = n.div_ceil(threads);
                for (t, out) in want.chunks_mut(per).enumerate() {
                    let src = &xs[t * per..(t * per + out.len()).min(n)];
                    s.spawn(move || {
                        for (w, &x) in out.iter_mut().zip(src) {
                            *w = exp_pinned(x).to_bits();
                        }
                    });
                }
            });
            want
        };
        let mut first_diff = None;
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            if xs[i].is_nan() {
                nan_in += 1;
            }
            let g32 = f32::from_bits(g);
            if g32 == 0.0 {
                zero_out += 1;
            } else if g32.is_infinite() {
                inf_out += 1;
            } else if g32.abs() < f32::MIN_POSITIVE {
                subnormal_out += 1;
            }
            if g != w {
                differing += 1;
                if first_diff.is_none() {
                    first_diff = Some((xs[i], g32, f32::from_bits(w)));
                }
            }
        }
        checked += n as u64;
        if let Some((x, g, w)) = first_diff {
            panic!(
                "chunk {ci}: the device exp differs from the host's at x = {x:e} (bits {:#010x}): device {g:e} ({:#010x}), host {w:e} ({:#010x}); {} of {} checked so far, {differing} differing",
                x.to_bits(),
                g.to_bits(),
                w.to_bits(),
                checked,
                checked
            );
        }
        if ci % 16 == 0 || ci + 16 >= chunks.len() {
            println!(
                "exp chunk {ci}/{}: {} values checked, {differing} differing, {:.1}s",
                chunks.len(),
                checked,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    assert_eq!(
        differing, 0u64,
        "{differing} of {checked} binary32 patterns differ"
    );
    println!(
        "VERDICT exp: the device's exp_pinned is the host's bit for bit over {checked} binary32 patterns ({} NaN inputs; outputs: {zero_out} zero, {subnormal_out} subnormal, {inf_out} infinite); {:.1}s",
        nan_in,
        t0.elapsed().as_secs_f64()
    );
}

/// The host's 14 taps of the specification (the order of [`nous::gpu::nn::exp_probe_module`]).
fn host_taps(x: f32) -> [f32; 14] {
    let log2e = f32::from_bits(nous::gpu::nn::EXP_LOG2E);
    let c1 = f32::from_bits(nous::gpu::nn::EXP_LN2_C1);
    let c2 = f32::from_bits(nous::gpu::nn::EXP_LN2_C2);
    let bias = f32::from_bits(0x4b40_0000);
    let z = x * log2e;
    let t = z + bias;
    let n = t.to_bits().wrapping_sub(0x4b40_0000);
    let n_f = n as i32 as f32;
    let n1 = (n >> 1) | (n & 0x8000_0000);
    let n2 = n.wrapping_sub(n1);
    let a = n_f * c1;
    let b = x - a;
    let c = n_f * c2;
    let r = b - c;
    let r2 = r * r;
    let mut p = f32::from_bits(nous::gpu::nn::EXP_P[0]);
    for pc in &nous::gpu::nn::EXP_P[1..] {
        p = p * r + f32::from_bits(*pc);
    }
    let one_r = 1.0f32 + r;
    let r2p = r2 * p;
    let y = one_r + r2p;
    let s1 = f32::from_bits(n1.wrapping_add(127) << 23);
    let s2 = f32::from_bits(n2.wrapping_add(127) << 23);
    let ys1 = y * s1;
    // the device flushes a denormal result by the exact product's magnitude (step 4's rule)
    let exact = f64::from(ys1) * f64::from(s2);
    let normal = if exact.abs() < f64::from(f32::MIN_POSITIVE) {
        f32::copysign(0.0, ys1)
    } else {
        ys1 * s2
    };
    [
        z,
        t,
        n_f,
        r,
        r2,
        p,
        one_r,
        r2p,
        y,
        s1,
        s2,
        ys1,
        normal,
        exp_pinned(x),
    ]
}

/// DIAGNOSTIC: the device's every intermediate of the pinned exp against the host's, over a set of
/// inputs chosen where the exhaustive oracle found its first difference (just above 2^-24) and
/// across the range; every differing tap is printed with both values' bits.
#[test]
#[ignore = "needs a Vulkan device; a diagnostic, run through the gate when the oracle fails"]
fn the_device_exp_taps_are_the_host_taps() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let mut xs: Vec<f32> = Vec::new();
    for b in [
        0x3380_0000u32,
        0x3380_0001,
        0x3380_0002,
        0x3380_0100,
        0x33c0_0000,
        0x3400_0000,
        0x3480_0000,
        0x3500_0000,
        0x3580_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x3fc0_0000,
        0xbfc0_0000,
        0x3f00_0000,
        0xbf00_0000,
        0x0000_0000,
        0x8000_0000,
        0x3f80_0001,
        0x3f80_0002,
        0x3fffffff,
        0x3f7fffff,
        0x3eaaaaab,
        0x42400000,
        0xc2ae0000,
        0x7f7fffff,
    ] {
        xs.push(f32::from_bits(b));
    }
    for b in [
        0x3380_0001u32,
        0x3380_8001,
        0x3381_0001,
        0x3390_0001,
        0x33a0_0001,
        0x33f0_0001,
    ] {
        xs.push(f32::from_bits(b));
    }
    // the exhaustive oracle's first difference on the 3090 Ti (the chunk 58 report): 1 ulp of y
    for b in [
        0x3aaf3b6fu32,
        0x3aaf3b6e,
        0x3aaf3b70,
        0x3aaf3b6c,
        0x3aaf3b73,
        0x3aaf0000,
        0x3ab00000,
        0x3ac00000,
    ] {
        xs.push(f32::from_bits(b));
    }
    // the subnormal-output range (the exhaustive oracle's chunk 194 report on both cards): the
    // agreeing prefix of the chunk, the first difference, the boundary of the normal range
    for b in [
        0xc2ae0000u32,
        0xc2ae2000,
        0xc2ae4000,
        0xc2ae6000,
        0xc2ae8000,
        0xc2aeaa00,
        0xc2aeac4f,
        0xc2aeac50,
        0xc2aeac51,
        0xc2aeb000,
        0xc2af0000,
        0xc2afffff,
        0xc2b00000,
        0xc2adfff0,
    ] {
        xs.push(f32::from_bits(b));
    }
    let n = xs.len();
    let pipe = gpu.pipeline(&nous::gpu::nn::exp_probe_bytes(LOCAL), 3);
    let xb = gpu.upload(&xs);
    let (ob, op) = gpu.host_read_buffer(n * 14 * 4);
    let (pb, pp) = gpu.host_buffer(4);
    let dset = gpu.bind(&pipe, &[&xb, &ob, &pb]);
    unsafe {
        std::ptr::write(pp.cast::<u32>(), n as u32);
        gpu.run(&[nous::gpu::runtime::Dispatch {
            pipe,
            dset,
            groups: (n.div_ceil(LOCAL as usize) as u32, 1),
        }]);
    }
    let got = unsafe { std::slice::from_raw_parts(op.cast::<u32>(), n * 14) };
    let names = [
        "z", "t", "n_f", "r", "r2", "p", "one_r", "r2p", "y", "s1", "s2", "ys1", "normal", "result",
    ];
    let mut differing = 0usize;
    for (i, &x) in xs.iter().enumerate() {
        let want = host_taps(x);
        let mut line = String::new();
        for (j, w) in want.iter().enumerate() {
            let g = f32::from_bits(got[i * 14 + j]);
            if g.to_bits() != w.to_bits() {
                differing += 1;
                line.push_str(&format!(
                    " {}: device {g:e} ({:#x}) host {w:e} ({:#x});",
                    names[j],
                    g.to_bits(),
                    w.to_bits()
                ));
            }
        }
        println!(
            "x = {x:e} ({:#010x}):{}",
            x.to_bits(),
            if line.is_empty() {
                " all 14 taps equal".to_string()
            } else {
                line
            }
        );
    }
    println!("PROBE: {differing} taps differ");
}

/// DIAGNOSTIC: the read's phase C — `Σ a_pp·v_pp,i` in f32 in key order with `NoContraction`
/// (Decoration 42) on the multiply and the add — on the device against the host's separate and
/// fused forms, over the capture's real weights and value rows at n = 8 and n = 128 (every (head,
/// i) cell classified).
#[test]
#[ignore = "needs a Vulkan device and the item 720 capture; a diagnostic, run through the gate"]
fn the_device_accumulation_is_the_host_accumulation() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let Some(c) = Capture::load() else {
        println!("SKIP: ITEM720_CAPTURE not staged");
        return;
    };
    let l = c
        .layers
        .iter()
        .find(|l| !l.gdn)
        .expect("a recorded attention layer");
    let q = l.stages[STAGE_Q].as_ref().expect("the tapped query rows");
    let k = l.stages[STAGE_K].as_ref().expect("the tapped key rows");
    let v = l.stages[STAGE_V].as_ref().expect("the tapped value rows");
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let cols = q.rows.len() / q.width;
    let qrow = q.row(cols - 1).to_vec();
    let pipe = gpu.pipeline(&nous::gpu::nn::accum_probe_bytes(), 4);
    for n in [cols, 128usize] {
        let (kv_k, kv_v) = (cycle(k, n, cols), cycle(v, n, cols));
        let (_hex, hwa) = host_parts(&kv_k, &qrow, nh, nkv, hd, n);
        let mut first = None;
        let mut counts: std::collections::BTreeMap<&str, usize> = Default::default();
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let a: Vec<f32> = (0..n).map(|pp| f32::from_bits(hwa[pp * nh + h])).collect();
            for i in 0..hd.min(32) {
                let vv: Vec<f32> = (0..n).map(|pp| kv_v[(pp * nkv + kvh) * hd + i]).collect();
                let ab = gpu.upload(&a);
                let vb = gpu.upload(&vv);
                let (ob, op) = gpu.host_read_buffer(4);
                let (pb, pp) = gpu.host_buffer(4);
                let dset = gpu.bind(&pipe, &[&ab, &vb, &pb, &ob]);
                unsafe {
                    std::ptr::write(pp.cast::<u32>(), n as u32);
                    gpu.run(&[nous::gpu::runtime::Dispatch {
                        pipe,
                        dset,
                        groups: (1, 1),
                    }]);
                }
                let got = unsafe { *op.cast::<u32>() };
                let mut want = 0f32;
                let mut fused = 0f32;
                for pp in 0..n {
                    want += a[pp] * vv[pp];
                    fused = a[pp].mul_add(vv[pp], fused);
                }
                let same = want.to_bits() == fused.to_bits();
                let hits = if got == fused.to_bits() && !same {
                    "fused"
                } else if got == want.to_bits() && !same {
                    "separate"
                } else if same && got == want.to_bits() {
                    "indistinguishable"
                } else {
                    "neither"
                };
                *counts.entry(hits).or_insert(0usize) += 1;
                if hits != "separate" && hits != "indistinguishable" && first.is_none() {
                    first = Some((h, i, f32::from_bits(got), fused, got, fused.to_bits(), hits));
                }
            }
        }
        println!(
            "ACCUM n={n} (the read's phase C written with separate roundings under NoContraction, read against the host's separate and fused forms): of {} cells where the two host forms differ the device keeps the separate roundings in {}, contracts to the fused form in {}, neither in {}; {} cells where the two forms coincide{}",
            counts.get("fused").unwrap_or(&0)
                + counts.get("separate").unwrap_or(&0)
                + counts.get("neither").unwrap_or(&0),
            counts.get("separate").unwrap_or(&0),
            counts.get("fused").unwrap_or(&0),
            counts.get("neither").unwrap_or(&0),
            counts.get("indistinguishable").unwrap_or(&0),
            match first {
                Some((h, i, g, w, gb, wb, hits)) => format!(
                    "; first non-separate: head {h} i {i}: device {g:e} ({gb:#x}) = {hits}, fused {w:e} ({wb:#x})"
                ),
                None => String::new(),
            }
        );
    }
}

/// THE DEVICE FACTS, MEASURED: does the device honor `NoContraction` (Decoration 42)? `a·b + c`
/// with the separate roundings decorated, against the host's separate roundings and the host's
/// explicit `mul_add`, in binary32 and binary64; the range reduction `(z + M) − M`; a denormal
/// input read and scaled (DAZ). The first form of this probe ran with Decoration 18 (`Invariant`,
/// the item 720 constant) and every product came back fused; with 42 every one comes back apart.
#[test]
#[ignore = "needs a Vulkan device; a diagnostic, run through the gate when the oracle fails"]
fn does_the_device_honor_no_contraction() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let log2e = f32::from_bits(nous::gpu::nn::EXP_LOG2E);
    let m = f32::from_bits(0x4b40_0000);
    // inputs where fma(a, b, c) != rne(rne(a·b) + c): search a fixed grid
    let mut triples: Vec<[f32; 4]> = Vec::new();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed ^ (seed >> 29)
    };
    // a mantissa-random value in [1, 2): the form where rne(rne(a·b) + c) and fma(a, b, c) part ways
    let in_1_2 = |u: u64| f32::from_bits(0x3f80_0000 | (u as u32 & 0x007f_ffff));
    let mut next = || in_1_2(next_u64());
    let mut checked_pairs = 0;
    while triples.len() < 4096 && checked_pairs < 2_000_000 {
        let a = next();
        let b = next();
        let c = next();
        checked_pairs += 1;
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            continue;
        }
        let sep = a * b + c;
        let fused = a.mul_add(b, c);
        if sep.to_bits() != fused.to_bits() {
            // the fourth slot: an x whose range reduction differs between the two roundings
            triples.push([a, b, c, 0.0]);
        }
    }
    println!(
        "{} (a, b, c) with rne(rne(a·b) + c) != fma(a, b, c) found in {checked_pairs} draws",
        triples.len()
    );
    // the x's: search for x with rne(rne(x·LOG2E) + M) != fma(x, LOG2E, M)
    let mut xs = Vec::new();
    let mut draws = 0;
    while xs.len() < triples.len().min(64) && draws < 4_000_000 {
        let x = next();
        draws += 1;
        if !x.is_finite() || x.abs() > 88.0 {
            continue;
        }
        let z = x * log2e;
        let t = z + m;
        let tf = x.mul_add(log2e, m);
        if t.to_bits() != tf.to_bits() {
            xs.push(x);
        }
    }
    println!(
        "{} x with rne(rne(x·LOG2E) + M) != fma(x, LOG2E, M) found in {draws} draws",
        xs.len()
    );
    for (i, x) in xs.iter().enumerate() {
        if let Some(t) = triples.get_mut(i) {
            t[3] = *x;
        }
    }
    // every row carries an x for the reduction check: a fixed ladder across the admitted range
    // (the fma-differing x's above are rare — none in 4 M draws — and the ladder is the sample)
    // bits from 0.001 to MAXLOGF on both signs: a ladder the specification admits
    let (lo, hi) = (0x3a83_126eu32, 0x42b1_7217u32);
    let ladder: Vec<f32> = (0..triples.len())
        .map(|i| {
            let half = triples.len() / 2;
            let j = i % half.max(1);
            let bits = lo + (hi - lo) / half.max(1) as u32 * j as u32;
            f32::from_bits(if i < half { bits } else { bits | 0x8000_0000 })
        })
        .collect();
    for (i, x) in ladder.iter().enumerate() {
        if triples[i][3] == 0.0 {
            triples[i][3] = *x;
        }
    }
    let n = triples.len();
    let flat: Vec<f32> = triples.iter().flat_map(|t| t.iter().copied()).collect();
    let pipe = gpu.pipeline(&nous::gpu::nn::contract_probe_bytes(), 4);
    let _ = &flat;
    let (ob, op) = gpu.host_read_buffer(n * 6 * 4);
    // f64 rows: A, B in [1, 2), C in [0.5, 2) with random mantissas — where rne(rne(A·B) + C) and
    // fma(A, B, C) part ways
    let mut f64rows: Vec<[f64; 3]> = Vec::new();
    let mut dchecked = 0;
    while f64rows.len() < 4096 && dchecked < 2_000_000 {
        let a = f64::from_bits(0x3ff0_0000_0000_0000 | (next_u64() & 0x000f_ffff_ffff_ffff));
        let b = f64::from_bits(0x3ff0_0000_0000_0000 | (next_u64() & 0x000f_ffff_ffff_ffff));
        let c = f64::from_bits(0x3fe0_0000_0000_0000 | (next_u64() & 0x000f_ffff_ffff_ffff));
        dchecked += 1;
        if (a * b + c).to_bits() != a.mul_add(b, c).to_bits() {
            f64rows.push([a, b, c]);
        }
    }
    println!(
        "{} (A, B, C) f64 with rne(rne(A·B) + C) != fma(A, B, C) found in {dchecked} draws",
        f64rows.len()
    );
    let mut f64_sep = 0usize;
    let mut f64_fma = 0usize;
    let mut f64_neither = 0usize;
    for (i, r) in f64rows.iter().enumerate() {
        let rb = gpu.upload(r);
        let (ob64, op64) = gpu.host_read_buffer(16);
        let dset = gpu.bind(&pipe, &[&rb, &ob64, &rb, &ob64]);
        unsafe {
            gpu.run(&[nous::gpu::runtime::Dispatch {
                pipe,
                dset,
                groups: (1, 1),
            }]);
            let out = std::slice::from_raw_parts(op64.cast::<u64>(), 2);
            let [a, b, c] = *r;
            let sep = a * b + c;
            let fused = a.mul_add(b, c);
            let got = f64::from_bits(out[0]);
            if got.to_bits() == sep.to_bits() {
                f64_sep += 1;
            } else if got.to_bits() == fused.to_bits() {
                f64_fma += 1;
            } else {
                f64_neither += 1;
                println!(
                    "  f64 row {i}: device {got:e} ({:#x}), separate {sep:e}, fma {fused:e}",
                    got.to_bits()
                );
            }
            let gf = f64::from_bits(out[1]);
            if gf.to_bits() != fused.to_bits() {
                println!(
                    "  f64 row {i}: the explicit Fma {gf:e} is not the host's mul_add {fused:e}"
                );
            }
        }
    }
    println!(
        "CONTRACT f64 A·B + C over {} differing rows: device == separate {f64_sep}, device == fma {f64_fma}, neither {f64_neither}",
        f64rows.len()
    );
    // the kernel reads in[0..4]: one upload and one dispatch a row
    let mut sep_matches = 0usize;
    let mut fma_matches = 0usize;
    let mut neither = 0usize;
    let mut t_sep = 0usize;
    let mut t_fma = 0usize;
    let mut z_ok = 0usize;
    let mut reduction_ok = 0usize;
    let mut reduction_simplified = 0usize;
    let mut reduction_other = 0usize;
    let mut inv_ok = 0usize;
    let mut inv_simplified = 0usize;
    let mut inv_other = 0usize;
    for (i, t) in triples.iter().enumerate() {
        let row: Vec<f32> = t.to_vec();
        let rb = gpu.upload(&row);
        let (ob64r, _op64r) = gpu.host_read_buffer(16);
        let dset = gpu.bind(&pipe, &[&rb, &ob, &rb, &ob64r]);
        unsafe {
            gpu.run(&[nous::gpu::runtime::Dispatch {
                pipe,
                dset,
                groups: (1, 1),
            }]);
            let out = std::slice::from_raw_parts(op.cast::<u32>(), 7);
            let [a, b, c, x] = *t;
            let sep = a * b + c;
            let fused = a.mul_add(b, c);
            let got = f32::from_bits(out[0]);
            if got.to_bits() == sep.to_bits() {
                sep_matches += 1;
            } else if got.to_bits() == fused.to_bits() {
                fma_matches += 1;
            } else {
                neither += 1;
                println!(
                    "  row {i}: a={a:e} b={b:e} c={c:e}: device {got:e} ({:#x}), separate {sep:e}, fma {fused:e}",
                    got.to_bits()
                );
            }
            let gf = f32::from_bits(out[1]);
            if gf.to_bits() != fused.to_bits() {
                println!("  row {i}: the explicit Fma {gf:e} is not the host's mul_add {fused:e}");
            }
            if x != 0.0 {
                let z = x * log2e;
                let ts = z + m;
                let tf = x.mul_add(log2e, m);
                // the reduction under NoContraction (42): the exact n_f (t − M) or the product z
                let nf_host = ts - m;
                let g5 = f32::from_bits(out[5]);
                if g5.to_bits() == nf_host.to_bits() {
                    reduction_ok += 1;
                } else if g5.to_bits() == z.to_bits() {
                    reduction_simplified += 1;
                } else {
                    reduction_other += 1;
                }
                // the same three operations under Invariant (18), the item 720 constant
                let g6 = f32::from_bits(out[6]);
                if g6.to_bits() == nf_host.to_bits() {
                    inv_ok += 1;
                } else if g6.to_bits() == z.to_bits() {
                    inv_simplified += 1;
                } else {
                    inv_other += 1;
                }
                let gz = f32::from_bits(out[3]);
                let gt = f32::from_bits(out[2]);
                if gz.to_bits() == z.to_bits() {
                    z_ok += 1;
                }
                if gt.to_bits() == ts.to_bits() {
                    t_sep += 1;
                } else if gt.to_bits() == tf.to_bits() {
                    t_fma += 1;
                } else {
                    println!(
                        "  row {i}: x={x:e}: device t {gt:e} ({:#x}) is neither separate {ts:e} nor fma {tf:e}",
                        gt.to_bits()
                    );
                }
            }
        }
    }
    let xs_len = xs.len();
    println!(
        "CONTRACT f32 a·b + c over {n} differing rows under NoContraction (Decoration 42): device == separate roundings {sep_matches}, device == fma {fma_matches}, neither {neither}; the range reduction t = rne(x·LOG2E) + M: device == separate {t_sep}, == fma {t_fma} (z exact in {z_ok}); (z + M) − M over the {xs_len} x rows: under NoContraction (42) the exact round-to-nearest-even in {reduction_ok}, simplified to z in {reduction_simplified}, other in {reduction_other}; under Invariant (18, the item 720 constant) exact in {inv_ok}, simplified to z in {inv_simplified}, other in {inv_other}"
    );
    // denormal INPUTS: out[4] = 2^-149·2^100 = 2^-49 if read, 0 if flushed on read (DAZ)
    {
        let rb = gpu.upload(&[0f32; 4]);
        let (ob, op) = gpu.host_read_buffer(28);
        let (ob64, _) = gpu.host_read_buffer(16);
        let dset = gpu.bind(&pipe, &[&rb, &ob, &rb, &ob64]);
        unsafe {
            gpu.run(&[nous::gpu::runtime::Dispatch {
                pipe,
                dset,
                groups: (1, 1),
            }]);
            let got = f32::from_bits(*op.cast::<u32>().add(4));
            println!(
                "DENORMAL INPUT: the smallest subnormal read and scaled by 2^100 gives {got:e} on the device ({}); 2^-49 if denormal inputs are read, 0 if flushed on read",
                if got == 0.0 {
                    "flushed on read (DAZ)"
                } else {
                    "read"
                }
            );
        }
    }
}

/// The int8 K plane of `n` positions cycled from the capture's key rows, at position stride `tmax`.
struct K8Plane {
    kcq: Vec<u32>,
    sk: Vec<f32>,
    tmax: usize,
}

fn pack_k8_plane(rows: &[f32], n: usize, nkv: usize, hd: usize, tmax: usize) -> K8Plane {
    let mut kcq = vec![0u32; nkv * (hd / 4) * tmax];
    let mut sk = vec![0f32; nkv * (hd / 8) * tmax];
    for pp in 0..n {
        for kvh in 0..nkv {
            let row = &rows[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let (codes, scales) = pack_k8_row(row);
            let words = plane_words_of_i8(&codes);
            for (w, &word) in words.iter().enumerate() {
                kcq[(kvh * (hd / 4) + w) * tmax + pp] = word;
            }
            for (b, &sc) in scales.iter().enumerate() {
                sk[((kvh * (hd / 8)) + b) * tmax + pp] = sc;
            }
        }
    }
    K8Plane { kcq, sk, tmax }
}

struct K4Plane {
    kcq: Vec<u32>,
    sk: Vec<f32>,
    tmax: usize,
}

fn pack_k4_plane(rows: &[f32], n: usize, nkv: usize, hd: usize, tmax: usize) -> K4Plane {
    let groups = hd / 32;
    let mut kcq = vec![0u32; nkv * (hd / 8) * tmax];
    let mut sk = vec![0f32; nkv * tmax * groups];
    for pp in 0..n {
        for kvh in 0..nkv {
            let row = &rows[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let (packed, scales) = pack_k4_row(row);
            let words = plane_words_of(&packed);
            for (w, &word) in words.iter().enumerate() {
                kcq[(kvh * (hd / 8) + w) * tmax + pp] = word;
            }
            for (g, &sc) in scales.iter().enumerate() {
                sk[(kvh * tmax + pp) * groups + g] = sc;
            }
        }
    }
    K4Plane { kcq, sk, tmax }
}

/// The f16 V plane: `vc[(kvh·tmax + pp)·hd + i]`, each value rounded to f16 by the host writer's
/// `f32_to_f16_bits` (round to nearest even), decoded exactly on the device.
struct V16Plane {
    vc: Vec<u16>,
    tmax: usize,
}

fn pack_v16_plane(rows: &[f32], n: usize, nkv: usize, hd: usize, tmax: usize) -> V16Plane {
    let mut vc = vec![0u16; nkv * tmax * hd];
    for pp in 0..n {
        for kvh in 0..nkv {
            let row = &rows[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let halves = pack_v16_row(row);
            vc[(kvh * tmax + pp) * hd..(kvh * tmax + pp) * hd + hd].copy_from_slice(&halves);
        }
    }
    V16Plane { vc, tmax }
}

struct V8Plane {
    vq: Vec<u32>,
    vsc: Vec<f32>,
    tmax: usize,
}

fn pack_v8_plane(rows: &[f32], n: usize, nkv: usize, hd: usize, tmax: usize) -> V8Plane {
    let mut vq = vec![0u32; nkv * tmax * (hd / 4)];
    let mut vsc = vec![0f32; nkv * tmax];
    for pp in 0..n {
        for kvh in 0..nkv {
            let row = &rows[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let (codes, sc) = pack_v8_row(row);
            let words = plane_words_of_i8(&codes);
            for (w, &word) in words.iter().enumerate() {
                vq[(kvh * tmax + pp) * (hd / 4) + w] = word;
            }
            vsc[kvh * tmax + pp] = sc;
        }
    }
    V8Plane { vq, vsc, tmax }
}

/// The decoded rows of the int8 K plane in the f32 carrier's position-major layout.
fn decode_k8(p: &K8Plane, n: usize, nkv: usize, hd: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * nkv * hd);
    for pp in 0..n {
        for kvh in 0..nkv {
            out.extend(k8_plane_row(&p.kcq, &p.sk, p.tmax, kvh, hd, pp));
        }
    }
    out
}

fn decode_k4(p: &K4Plane, n: usize, nkv: usize, hd: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * nkv * hd);
    for pp in 0..n {
        for kvh in 0..nkv {
            out.extend(k4_plane_row(&p.kcq, &p.sk, p.tmax, kvh, hd, pp));
        }
    }
    out
}

fn decode_v16(p: &V16Plane, n: usize, nkv: usize, hd: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * nkv * hd);
    for pp in 0..n {
        for kvh in 0..nkv {
            out.extend(v16_plane_row(&p.vc, p.tmax, kvh, hd, pp));
        }
    }
    out
}

fn decode_v8(p: &V8Plane, n: usize, nkv: usize, hd: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * nkv * hd);
    for pp in 0..n {
        for kvh in 0..nkv {
            out.extend(v8_plane_row(&p.vq, &p.vsc, p.tmax, kvh, hd, pp));
        }
    }
    out
}

/// The host twin's parts: the f64 exponentials and the f32 weights, for the bit comparison.
fn host_parts(
    kv_k: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    n: usize,
) -> (Vec<u64>, Vec<u32>) {
    let scale = 1.0 / (hd as f64).sqrt();
    let group = nh / nkv;
    let mut ex = vec![0u64; n * nh];
    let mut wa = vec![0u32; n * nh];
    for h in 0..nh {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0f64; n];
        for (pp, sc) in scores.iter_mut().enumerate() {
            let kp = &kv_k[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            *sc = (0..hd)
                .map(|i| f64::from(qh[i]) * f64::from(kp[i]))
                .sum::<f64>()
                * scale;
        }
        let mx = scores.iter().cloned().fold(cap::NEG_BIG, f64::max);
        for (pp, &s) in scores.iter().enumerate() {
            let e = f64::from(exp_pinned((s - mx) as f32));
            ex[pp * nh + h] = e.to_bits();
        }
        let z: f64 = (0..n).map(|pp| f64::from_bits(ex[pp * nh + h])).sum();
        for pp in 0..n {
            wa[pp * nh + h] = ((f64::from_bits(ex[pp * nh + h]) / z) as f32).to_bits();
        }
    }
    (ex, wa)
}

/// The host twin over heads across threads — the chain's rayon split, `std::thread::scope` here:
/// `attn_read_host`'s body over a head range `h0..h1` a thread (a head's arithmetic unchanged).
fn host_read_heads(
    kv_k: &[f32],
    kv_v: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    n: usize,
    h0: usize,
    h1: usize,
    out: &mut [f32],
) {
    let scale = 1.0 / (hd as f64).sqrt();
    let group = nh / nkv;
    for h in h0..h1 {
        let kvh = h / group;
        let oh = &mut out[(h - h0) * hd..(h - h0 + 1) * hd];
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0f64; n];
        let mut mx = cap::NEG_BIG;
        for (pp, sc) in scores.iter_mut().enumerate() {
            let kp = &kv_k[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let s = (0..hd)
                .map(|i| f64::from(qh[i]) * f64::from(kp[i]))
                .sum::<f64>()
                * scale;
            *sc = s;
            mx = mx.max(s);
        }
        let ex: Vec<f64> = scores
            .iter()
            .map(|s| f64::from(exp_pinned((s - mx) as f32)))
            .collect();
        let z: f64 = ex.iter().sum();
        for (pp, &ee) in ex.iter().enumerate() {
            let vp = &kv_v[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let a = (ee / z) as f32;
            for i in 0..hd {
                oh[i] += a * vp[i];
            }
        }
    }
}

fn host_read_threads(
    kv_k: &[f32],
    kv_v: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    n: usize,
) -> Vec<f32> {
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let per = nh.div_ceil(threads);
    let mut out = vec![0f32; nh * hd];
    let mut lo = 0usize;
    std::thread::scope(|s| {
        for oh in out.chunks_mut(per * hd) {
            let hi = (lo + oh.len() / hd).min(nh);
            let l0 = lo;
            s.spawn(move || host_read_heads(kv_k, kv_v, q, nh, nkv, hd, n, l0, hi, oh));
            lo = hi;
        }
    });
    out
}

/// A carrier's buffer as the test hands it to the device: f32 rows, u32 code words or f16 words.
enum Rows<'a> {
    F32(&'a [f32]),
    U32(&'a [u32]),
    F16(&'a [u16]),
}

impl Rows<'_> {
    fn upload(&self, gpu: &Gpu) -> nous::gpu::runtime::Buffer {
        match self {
            Rows::F32(v) => gpu.upload(v),
            Rows::U32(v) => gpu.upload(v),
            Rows::F16(v) => gpu.upload(v),
        }
    }
}

/// The device read's static run over host-visible output and scratch, returning the output, the
/// f64 exponentials and the f32 weights as bits, and the pipeline plus buffers for the timed runs.
struct Run<'a> {
    gpu: &'a Gpu,
    pipe: nous::gpu::runtime::Pipeline,
    /// The input buffers in binding order (q, K, [K scales], V, [V scales]) and the params.
    inputs: Vec<nous::gpu::runtime::Buffer>,
    params: nous::gpu::runtime::Buffer,
}

#[allow(
    clippy::too_many_arguments,
    reason = "the read's bindings are the call"
)]
unsafe fn run_read<'a>(
    gpu: &'a Gpu,
    g: &AttnRead,
    tmax: u32,
    q: &[f32],
    k: Rows<'a>,
    k_scales: &[f32],
    v: Rows<'a>,
    v_scales: &[f32],
    n: usize,
    nh: usize,
    hd: usize,
    decoration: u32,
) -> (Vec<u32>, Vec<u64>, Vec<u32>, Run<'a>) {
    let s = g.slots();
    let mut inputs: Vec<nous::gpu::runtime::Buffer> = vec![gpu.upload(q), k.upload(gpu)];
    if s.k_scales != s.k_words {
        inputs.push(gpu.upload(k_scales));
    }
    inputs.push(v.upload(gpu));
    if s.v_scales != s.v_buf {
        inputs.push(gpu.upload(v_scales));
    }
    let (ob, op) = gpu.host_read_buffer(nh * hd * 4);
    let (sb, sp) = gpu.host_read_buffer(attn_read_scratch(n, nh).0);
    let (wb, wp) = gpu.host_read_buffer(attn_read_scratch(n, nh).1);
    let (pb, pp) = gpu.host_buffer(8);
    let params = attn_read_params(n as u32, tmax);
    std::ptr::copy_nonoverlapping(params.as_ptr(), pp.cast::<u32>(), 2);
    let module = attn_read_module_decorated(g, decoration);
    let spv: Vec<u8> = module.iter().flat_map(|w| w.to_le_bytes()).collect();
    let pipe = gpu.pipeline(&spv, g.bindings());
    let mut bufs: Vec<&nous::gpu::runtime::Buffer> = inputs.iter().collect();
    bufs.push(&ob);
    bufs.push(&sb);
    bufs.push(&wb);
    bufs.push(&pb);
    let dset = gpu.bind(&pipe, &bufs);
    let list = [nous::gpu::runtime::Dispatch {
        pipe,
        dset,
        groups: attn_read_groups(g),
    }];
    gpu.run(&list);
    let out = std::slice::from_raw_parts(op.cast::<u32>(), nh * hd).to_vec();
    let ex = std::slice::from_raw_parts(sp.cast::<u64>(), n * nh).to_vec();
    let wa = std::slice::from_raw_parts(wp.cast::<u32>(), n * nh).to_vec();
    (
        out,
        ex,
        wa,
        Run {
            gpu,
            pipe,
            inputs,
            params: pb,
        },
    )
}

/// The timed runs over device-local output and scratch (the chain's layout): the mean of three
/// 7-run sets (the wall of one submit each), the spread, and the device-active time of one dispatch.
unsafe fn time_read(
    run: &Run<'_>,
    g: &AttnRead,
    n: usize,
    nh: usize,
    hd: usize,
) -> (f64, f64, f64) {
    let s = run.gpu;
    let ob2 = s.device_buffer(nh * hd * 4);
    let sb2 = s.device_buffer(attn_read_scratch(n, nh).0);
    let wb2 = s.device_buffer(attn_read_scratch(n, nh).1);
    let mut bufs: Vec<&nous::gpu::runtime::Buffer> = run.inputs.iter().collect();
    bufs.push(&ob2);
    bufs.push(&sb2);
    bufs.push(&wb2);
    bufs.push(&run.params);
    let dset2 = s.bind(&run.pipe, &bufs);
    let list = [nous::gpu::runtime::Dispatch {
        pipe: run.pipe,
        dset: dset2,
        groups: attn_read_groups(g),
    }];
    {
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs_f64() < 3.0 {
            s.run(&list);
        }
    }
    let mut runs = Vec::new();
    for _ in 0..3 {
        let mut r = Vec::new();
        for _ in 0..2 {
            let t0 = std::time::Instant::now();
            for _ in 0..7 {
                s.run(&list);
            }
            r.push(t0.elapsed().as_secs_f64() / 7.0);
        }
        runs.push(r.into_iter().sum::<f64>() / 2.0);
    }
    let m = runs.iter().sum::<f64>() / runs.len() as f64;
    let spread =
        runs.iter().fold(0f64, |a, &x| a.max(x)) - runs.iter().fold(f64::MAX, |a, &x| a.min(x));
    let active = s.time(&list);
    (m * 1e6, 100.0 * spread / m, active)
}

/// t(p) for the projection: the read's time is `a + b·p` over the measured points (least squares
/// over the three), and the 2K prefill step's reads are `16 · Σ_{p=1}^{2048} t(p)` (ms).
fn project_2k(points: &[(usize, f64)]) -> (f64, f64, f64) {
    let nn = points.len() as f64;
    let sx: f64 = points.iter().map(|p| p.0 as f64).sum();
    let sy: f64 = points.iter().map(|p| p.1).sum();
    let sxx: f64 = points.iter().map(|p| (p.0 * p.0) as f64).sum();
    let sxy: f64 = points.iter().map(|p| p.0 as f64 * p.1).sum();
    let b = (nn * sxy - sx * sy) / (nn * sxx - sx * sx);
    let a = (sy - b * sx) / nn;
    let mut total = 0.0;
    for p in 1..=2048u32 {
        total += a + b * f64::from(p);
    }
    (a, b, 16.0 * total / 1000.0)
}

/// The capture's attention rows cycled to `n` positions.
fn cycle(s: &cap::StageRows, n: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * s.width);
    for p in 0..n {
        out.extend_from_slice(s.row(p % cols));
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The count of differing words and the largest |dev − host| in ulp of max |host|.
fn compare(got: &[u32], want: &[f32]) -> (usize, f64) {
    let max_ref = want.iter().fold(0f32, |a, &x| a.max(x.abs()));
    let ulp_ref = ulp_f32(max_ref);
    let diff = got
        .iter()
        .zip(want)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    let max_out = got
        .iter()
        .zip(want)
        .map(|(a, b)| (f32::from_bits(*a) - *b).abs())
        .fold(0f32, f32::max);
    (diff, f64::from(max_out / ulp_ref))
}

/// ONE READ: the device against the host twin at `n` positions over a carrier, every word
/// compared; the libm form's distance stated; the row timed.
#[allow(
    clippy::too_many_arguments,
    reason = "the carrier's buffers are the call"
)]
unsafe fn one<'a>(
    gpu: &Gpu,
    label: &str,
    g: &AttnRead,
    tmax: u32,
    q: &[f32],
    k: Rows<'a>,
    k_scales: &[f32],
    v: Rows<'a>,
    v_scales: &[f32],
    kv_k: &[f32],
    kv_v: &[f32],
    n: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    time_it: bool,
    f32_out: Option<&[f32]>,
) -> (usize, f64, Option<(usize, f64, f64, f64)>) {
    let want = attn_read_host(kv_k, kv_v, q, nh, nkv, hd, n - 1);
    let (hex, hwa) = host_parts(kv_k, q, nh, nkv, hd, n);
    let (got, ex, wa, run) = run_read(
        gpu,
        g,
        tmax,
        q,
        k,
        k_scales,
        v,
        v_scales,
        n,
        nh,
        hd,
        DEC_NO_CONTRACTION,
    );
    let ex_diff = ex.iter().zip(&hex).filter(|(a, b)| *a != *b).count();
    let wa_diff = wa.iter().zip(&hwa).filter(|(a, b)| *a != *b).count();
    let (out_diff, out_ulp) = compare(&got, &want);
    println!(
        "{label}: n={n} positions, {nh} heads: f64 exp values differing {ex_diff} of {}, f32 weights differing {wa_diff} of {}, output words differing {out_diff} of {}",
        n * nh,
        n * nh,
        nh * hd
    );
    if ex_diff + wa_diff + out_diff > 0 {
        for pp in 0..n.min(3) {
            println!(
                "  DIAG position {pp}: device exp {:e} ({:#x}), host exp {:e} ({:#x}); device weight {:e}, host weight {:e}; device out {:?} host out {:?}",
                f64::from_bits(ex[pp * nh]),
                ex[pp * nh],
                f64::from_bits(hex[pp * nh]),
                hex[pp * nh],
                f32::from_bits(wa[pp * nh]),
                f32::from_bits(hwa[pp * nh]),
                &got[pp * hd..pp * hd + 3]
                    .iter()
                    .map(|&b| f32::from_bits(b))
                    .collect::<Vec<_>>(),
                &want[pp * hd..pp * hd + 3]
            );
        }
    }
    assert_eq!(
        ex_diff, 0,
        "{label} n={n}: the device's exponentials are not the host's"
    );
    assert_eq!(
        wa_diff, 0,
        "{label} n={n}: the device's weights are not the host's"
    );
    assert_eq!(
        out_diff, 0,
        "{label} n={n}: the device's output is not the host's (max {out_ulp:.1} ulp of max |out|)"
    );
    // the chain's libm form (separate roundings, libm exp) on the same rows: the magnitude of the
    // pin's change to the host reference — the same class on both sides now
    let libm = host_attention_libm(kv_k, kv_v, q, nh, nkv, hd, n - 1);
    let (libm_diff, dev_libm_ulp) = compare(&got, &libm);
    let (twin_diff, twin_libm_ulp) = compare(&bits(&want), &libm);
    assert_eq!(
        libm_diff, twin_diff,
        "the device and the host twin differ from libm on the same words"
    );
    println!(
        "  against the chain's libm form on the same rows: the device read {libm_diff} of {} words differ, max {dev_libm_ulp:.0} ulp of max |out|; the host twin with the pin {twin_diff} words, max {twin_libm_ulp:.0} ulp — the two are IDENTICAL (the owner's two-backend acceptance); the libm distance is the pinned exp's binary32 class",
        nh * hd
    );
    if let Some(f32k) = f32_out {
        let (cd, cu) = compare(&got, f32k);
        let max_ref = f32k.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let abs = got
            .iter()
            .zip(f32k)
            .map(|(a, b)| (f32::from_bits(*a) - *b).abs())
            .fold(0f32, f32::max);
        println!(
            "  the carrier's own difference against the f32 K read of the same rows: {cd} of {} words differ, max {abs:e} = {:.3} relative to max |out| {max_ref:e} ({cu:.0} ulp) — the quantisation is the carrier's, not the read's",
            nh * hd,
            f64::from(abs / max_ref)
        );
    }
    let mut row: Option<(usize, f64, f64, f64)> = None;
    if time_it {
        let (us, spread, active) = time_read(&run, g, n, nh, hd);
        let t0 = std::time::Instant::now();
        let _ = attn_read_host(kv_k, kv_v, q, nh, nkv, hd, n - 1);
        let host_seq = t0.elapsed().as_secs_f64() * 1e6;
        let t0 = std::time::Instant::now();
        let _ = host_read_threads(kv_k, kv_v, q, nh, nkv, hd, n);
        let host_par = t0.elapsed().as_secs_f64() * 1e6;
        println!(
            "ROW attn read {label} n={n}: device {us:.1} us wall a dispatch ({} workgroups of {WG}; spread {spread:.1}%; device-active {active:.1} us); host twin {host_seq:.1} us sequential, {host_par:.1} us heads across threads",
            attn_read_groups(g).0
        );
        row = Some((n, us, host_par, host_seq));
    }
    (out_diff, dev_libm_ulp, row)
}

#[test]
#[ignore = "needs a Vulkan device with Float64 and the item 720 capture; run through tools/gpu-correctness-gate.sh"]
fn the_device_attention_read_is_the_host_read() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    assert_eq!(attn_read_exact_module(128, 48, 16, 256)[0], SPV_MAGIC);
    assert_eq!(attn_read_scratch(8, 48), (8 * 48 * 8, 8 * 48 * 4));
    let Some(c) = Capture::load() else {
        println!("SKIP: ITEM720_CAPTURE not staged");
        return;
    };
    let l = c
        .layers
        .iter()
        .find(|l| !l.gdn)
        .expect("a recorded attention layer");
    let q = l.stages[STAGE_Q].as_ref().expect("the tapped query rows");
    let k = l.stages[STAGE_K].as_ref().expect("the tapped key rows");
    let v = l.stages[STAGE_V].as_ref().expect("the tapped value rows");
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    assert_eq!(q.width, nh * hd, "the query row is nh·hd");
    assert_eq!(k.width, nkv * hd, "the key row is nkv·hd");
    assert_eq!(v.width, nkv * hd);
    let cols = q.rows.len() / q.width;
    assert_eq!(k.rows.len() / k.width, cols);
    let qrow = q.row(cols - 1).to_vec();
    let empty_f: Vec<f32> = Vec::new();
    let mut dev_points: Vec<(usize, f64)> = Vec::new();
    let mut host_points: Vec<(usize, f64)> = Vec::new();
    let mut host_seq_points: Vec<(usize, f64)> = Vec::new();
    let mut planes_dev_points: Vec<(usize, f64)> = Vec::new();
    for n in [cols, 128usize, 2062] {
        let (kv_k, kv_v) = (cycle(k, n, cols), cycle(v, n, cols));
        let time_it = n >= 128;
        println!("── n = {n} ──");
        // (a) the chain's f32 K/V carrier
        let g = AttnRead::f32(hd as u32, nh as u32, nkv as u32, WG);
        let (_, libm_ulp, row) = unsafe {
            one(
                &gpu,
                "f32 K/V",
                &g,
                0,
                &qrow,
                Rows::F32(&kv_k),
                &[],
                Rows::F32(&kv_v),
                &[],
                &kv_k,
                &kv_v,
                n,
                nh,
                nkv,
                hd,
                time_it,
                None,
            )
        };
        println!(
            "  VERDICT f32 K/V n={n}: BIT-IDENTICAL, the device is the host twin with the pin on every f64 exp, f32 weight and output word; the chain's libm host read is {libm_ulp:.0} ulp of max |out| away (the item 720 class)"
        );
        if let Some(r) = row {
            dev_points.push((r.0, r.1));
            host_points.push((r.0, r.2));
            host_seq_points.push((r.0, r.3));
        }
        let f32_read = attn_read_host(&kv_k, &kv_v, &qrow, nh, nkv, hd, n - 1);
        // (b) apeiron's device planes, packed from the same rows at position stride tmax = n + 3
        // (the stride is honored: the gaps are never read)
        let tmax = (n + 3) as u32;
        let k8 = pack_k8_plane(&kv_k, n, nkv, hd, tmax as usize);
        let k4 = pack_k4_plane(&kv_k, n, nkv, hd, tmax as usize);
        let v16 = pack_v16_plane(&kv_v, n, nkv, hd, tmax as usize);
        let v8 = pack_v8_plane(&kv_v, n, nkv, hd, tmax as usize);
        let dk8 = decode_k8(&k8, n, nkv, hd);
        let dk4 = decode_k4(&k4, n, nkv, hd);
        let dv16 = decode_v16(&v16, n, nkv, hd);
        let dv8 = decode_v8(&v8, n, nkv, hd);
        #[cfg(feature = "expand-count")]
        assert_eq!(
            nous::format::expand_count::take(),
            0,
            "nothing expanded before the planes' reads"
        );
        for (label, key, val, kr, ksr, vr, vsr, dk, dv) in [
            (
                "int8 K plane, f32 V",
                KeyCarrier::K8,
                ValCarrier::F32,
                Rows::U32(&k8.kcq),
                &k8.sk,
                Rows::F32(&kv_v),
                &empty_f,
                &dk8,
                &kv_v,
            ),
            (
                "int8 K plane, f16 V plane",
                KeyCarrier::K8,
                ValCarrier::F16,
                Rows::U32(&k8.kcq),
                &k8.sk,
                Rows::F16(&v16.vc),
                &empty_f,
                &dk8,
                &dv16,
            ),
            (
                "int8 K plane, int8 V plane",
                KeyCarrier::K8,
                ValCarrier::V8,
                Rows::U32(&k8.kcq),
                &k8.sk,
                Rows::U32(&v8.vq),
                &v8.vsc,
                &dk8,
                &dv8,
            ),
            (
                "int4 K plane, f16 V plane",
                KeyCarrier::K4,
                ValCarrier::F16,
                Rows::U32(&k4.kcq),
                &k4.sk,
                Rows::F16(&v16.vc),
                &empty_f,
                &dk4,
                &dv16,
            ),
            (
                "int4 K plane, int8 V plane",
                KeyCarrier::K4,
                ValCarrier::V8,
                Rows::U32(&k4.kcq),
                &k4.sk,
                Rows::U32(&v8.vq),
                &v8.vsc,
                &dk4,
                &dv8,
            ),
            (
                "int4 K plane, f32 V",
                KeyCarrier::K4,
                ValCarrier::F32,
                Rows::U32(&k4.kcq),
                &k4.sk,
                Rows::F32(&kv_v),
                &empty_f,
                &dk4,
                &kv_v,
            ),
        ] {
            let g = AttnRead::with_carriers(hd as u32, nh as u32, nkv as u32, WG, key, val);
            let (out_diff, _, row) = unsafe {
                one(
                    &gpu,
                    label,
                    &g,
                    tmax,
                    &qrow,
                    kr,
                    ksr,
                    vr,
                    vsr,
                    dk,
                    dv,
                    n,
                    nh,
                    nkv,
                    hd,
                    time_it && val == ValCarrier::V8,
                    Some(&f32_read),
                )
            };
            println!(
                "  VERDICT {label} n={n}: BIT-IDENTICAL to the host read of the SAME decoded rows ({out_diff} of {} words differ)",
                nh * hd
            );
            if let Some(r) = row {
                planes_dev_points.push((r.0, r.1));
            }
        }
        #[cfg(feature = "expand-count")]
        {
            assert_eq!(
                nous::format::expand_count::take(),
                0,
                "THE COUNTING PIN: a plane's read formed an f32 expansion"
            );
            println!("  counting pin: 0 f32 expansions through the planes' reads");
        }
    }
    // the projection of the 2K prefill step's reads from the read's own rows
    let (da, db, dms) = project_2k(&dev_points);
    let (pa, pb, pms) = project_2k(&planes_dev_points);
    let (ha, hb, hms) = project_2k(&host_points);
    let (sa, sb, sms) = project_2k(&host_seq_points);
    println!(
        "PROJECTION [the read's own rows, t = a + b·p over the measured points; the 2K prefill's 16 attention layers × positions 1..=2048]: device f32 K/V a = {da:.1} us, b = {:.3} us/position → {dms:.0} ms of reads in a 2K prefill; device int8 K + int8 V planes a = {pa:.1} us, b = {:.3} → {pms:.0} ms; host twin heads-across-threads a = {ha:.1} us, b = {:.3} → {hms:.0} ms; host sequential a = {sa:.1} us, b = {:.3} → {sms:.0} ms",
        db, pb, hb, sb
    );
}

// ── the decoration: the pin read off the words, and the control at 18 ──────────────────────────

/// `OpDecorate` (71): the word the decoration scan reads.
const OP_DECORATE: u32 = 71;
/// `NoContraction` (42), the law's pin, and `Invariant` (18): the value the item 720 kernel's first
/// commit wrote under the name `NoContraction`, and which the NVIDIA driver reads as no
/// constraint at all.
const DEC_NO_CONTRACTION: u32 = 42;
const DEC_INVARIANT: u32 = 18;

/// The attention kernel's own decorated float results in [`attn_read_module_decorated`]'s body:
/// the score dot's f64 product and sum, the scale product, the exp input's f64 difference, the z
/// sum's f64 add, and the f32 output's product and sum. Seven `deco_f` calls, one per result.
const ATTN_READ_DECORATIONS: usize = 7;
/// The pinned exp's decorated float operations: 12 products, 8 sums and 2 differences
/// (`exp_pinned`'s specification, pinned by its own `the_device_exp_is_the_spec_s_operations`).
/// `exp_pinned_f` decorates them with `exp_pinned::Kb::no_contract`, which writes 42 whatever
/// the attention builder's dial is.
const EXP_PINNED_DECORATIONS: usize = 22;

/// For each word of a module, the instruction it belongs to: (start, opcode, offset in it).
fn instruction_owners(words: &[u32]) -> Vec<(usize, u32, usize)> {
    let mut owner = vec![(0usize, 0u32, 0usize); words.len()];
    let mut i = 5; // the header: magic, version, generator, bound, schema
    while i < words.len() {
        let wc = ((words[i] >> 16) as usize).max(1);
        for j in i..i + wc {
            owner[j] = (i, words[i] & 0xffff, j - i);
        }
        i += wc;
    }
    owner
}

/// The counts of `NoContraction` (42) and `Invariant` (18) `OpDecorate`s in a module's words.
fn decoration_counts(words: &[u32]) -> (usize, usize) {
    let (mut pinned, mut invariant) = (0usize, 0usize);
    let mut i = 5; // the header: magic, version, generator, bound, schema
    while i < words.len() {
        let op = words[i] & 0xffff;
        let wc = (words[i] >> 16) as usize;
        if op == OP_DECORATE && wc == 3 {
            match words[i + 2] {
                DEC_NO_CONTRACTION => pinned += 1,
                DEC_INVARIANT => invariant += 1,
                _ => {}
            }
        }
        i += wc.max(1);
    }
    (pinned, invariant)
}

/// The read pins its roundings with `Decoration` 42 at every site and carries 18 nowhere: the law's
/// products and sums (the f64 dot's product and sum, the scale product, the exp input's
/// difference, the z sum's add, the f32 output's product and add) on the Bonsai geometry and on
/// the capture's. No device: the module is assembled on the host.
#[test]
fn the_read_pins_contraction_with_decoration_42() {
    for (hd, nh, nkv, wg) in [
        (128u32, 48u32, 16u32, 256u32),
        (256, 24, 4, 256),
        (64, 8, 2, 128),
    ] {
        let words = attn_read_exact_module(hd, nh, nkv, wg);
        let (pinned, invariant) = decoration_counts(&words);
        println!(
            "THE PIN: attn_read_exact hd={hd} nh={nh} nkv={nkv} wg={wg}: {pinned} NoContraction (42) sites, {invariant} Invariant (18)"
        );
        assert!(
            pinned >= ATTN_READ_DECORATIONS,
            "hd={hd} nh={nh}: {pinned} NoContraction sites under the law's seven decorated results"
        );
        assert_eq!(
            invariant, 0,
            "hd={hd} nh={nh}: {invariant} Invariant (18) decorations: 18 is not NoContraction"
        );
    }
}

/// The host's arithmetic fed the DEVICE's exp values (read back as bits): the key-order f64 sum,
/// `z = Σ_pp e_pp` from +0.0; the weights `f32(e_pp / z)`; the output `Σ_pp a_pp · V_pp,i` in f32
/// in key order, each multiply and each add rounded on its own (rustc contracts nothing: it sets
/// none of LLVM's fast-math flags). The kernel's phases B3, B4 and C are this arithmetic with
/// `NoContraction` on every product and sum, so with the exps held fixed the two are one function:
/// the identity the `fed` count asserts.
fn fed_parts(
    ex_dev: &[u64],
    kv_v: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = ex_dev.len() / nh;
    let group = nh / nkv;
    let mut wa = vec![0f32; n * nh];
    let mut out = vec![0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let mut z = 0f64;
        for pp in 0..n {
            z += f64::from_bits(ex_dev[pp * nh + h]);
        }
        for pp in 0..n {
            wa[pp * nh + h] = (f64::from_bits(ex_dev[pp * nh + h]) / z) as f32;
        }
        let oh = &mut out[h * hd..(h + 1) * hd];
        for pp in 0..n {
            let a = wa[pp * nh + h];
            let vp = &kv_v[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            for i in 0..hd {
                oh[i] += a * vp[i];
            }
        }
    }
    (wa, out)
}

/// THE CONTROL for the `fed` count, kept runnable: the same rows and the same law through the same
/// builder with the law's sites decorated 18 (`Invariant`, the first form's value) - a module word
/// for word the head's except those operands. The pin asserts the RELATIVE truth: the attention
/// kernel's own seven decoration operands differ, 42 -> 18, and the pinned exp's twenty-two stay
/// 42 (its `no_contract` writes the constant, not the dial). Under 18 the driver contracts the
/// output chain's products into its sums, so fed the device's own exp values the host's
/// arithmetic does not reproduce the device's output: the `fed` output count is asserted
/// NON-ZERO, while the weights (a sum of exps and a cast: no product) still are the host's,
/// asserted 0. Without this test the zero at the head is an unfalsifiable reading; with it, the
/// mutation the oracle exists to catch is a run.
#[test]
#[ignore = "needs a Vulkan device with Float64 and the item 720 capture; the control at Decoration 18"]
fn the_control_at_decoration_18_is_not_the_host_arithmetic() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let Some(c) = Capture::load() else {
        println!("SKIP: ITEM720_CAPTURE not staged");
        return;
    };
    let l = c
        .layers
        .iter()
        .find(|l| !l.gdn)
        .expect("a recorded attention layer");
    let q = l.stages[STAGE_Q].as_ref().expect("the tapped query rows");
    let k = l.stages[STAGE_K].as_ref().expect("the tapped key rows");
    let v = l.stages[STAGE_V].as_ref().expect("the tapped value rows");
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let cols = q.rows.len() / q.width;
    let n = cols;
    let (kv_k, kv_v) = (cycle(k, n, cols), cycle(v, n, cols));
    let qrow = q.row(cols - 1).to_vec();
    let g = AttnRead::f32(hd as u32, nh as u32, nkv as u32, WG);
    let module42 = attn_read_module_decorated(&g, DEC_NO_CONTRACTION);
    let (pinned, invariant) = decoration_counts(&module42);
    assert_eq!(
        (pinned, invariant),
        (ATTN_READ_DECORATIONS + EXP_PINNED_DECORATIONS, 0),
        "the law's seven decorated results and the pinned exp's twenty-two, 18 nowhere"
    );
    let module = attn_read_module_decorated(&g, DEC_INVARIANT);
    let (pinned18, invariant18) = decoration_counts(&module);
    println!(
        "THE CONTROL: the dispatched module at Decoration 18: {pinned18} NoContraction (42) sites, {invariant18} Invariant (18) (at 42: {pinned} and {invariant})"
    );
    // THE RELATIVE TRUTH: the same module word for word except the attention kernel's own seven
    // decoration operands, 42 -> 18; the pinned exp's twenty-two stay 42 (its `no_contract`
    // writes the constant, not the dial).
    assert_eq!(
        (pinned18, invariant18),
        (EXP_PINNED_DECORATIONS, ATTN_READ_DECORATIONS),
        "the control flips the attention kernel's seven and leaves the pinned exp's twenty-two at 42"
    );
    assert_eq!(module.len(), module42.len(), "the module's length");
    let owner42 = instruction_owners(&module42);
    let owner18 = instruction_owners(&module);
    assert_eq!(owner42, owner18, "the instruction stream is the head's");
    let diff: Vec<usize> = (0..module42.len())
        .filter(|&i| module42[i] != module[i])
        .collect();
    assert_eq!(diff.len(), ATTN_READ_DECORATIONS, "the differing words");
    for &i in &diff {
        assert_eq!(owner42[i].2, 2, "word {i} is a decoration operand");
        assert_eq!(
            module42[owner42[i].0] & 0xffff,
            OP_DECORATE,
            "word {i} is under an OpDecorate"
        );
        assert_eq!(
            (module42[i], module[i]),
            (DEC_NO_CONTRACTION, DEC_INVARIANT),
            "word {i}: 42 at the head, 18 under the control"
        );
    }
    let (got, ex_dev, wa_dev, _run) = unsafe {
        run_read(
            &gpu,
            &g,
            n as u32,
            &qrow,
            Rows::F32(&kv_k),
            &[],
            Rows::F32(&kv_v),
            &[],
            n,
            nh,
            hd,
            DEC_INVARIANT,
        )
    };
    let (wa_fed, out_fed) = fed_parts(&ex_dev, &kv_v, nh, nkv, hd);
    let wa_fed_diff = wa_dev
        .iter()
        .zip(&wa_fed)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    let out_fed_diff = got
        .iter()
        .zip(&out_fed)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    println!(
        "CONTROL at Decoration 18 (Invariant) n={n}: fed the device's exp values, the host's arithmetic against the device's: f32 weights differing {wa_fed_diff} of {}, output words differing {out_fed_diff} of {} - the output chain is not the host's under 18 (its products contracted into its sums); the weights, with no product, are",
        n * nh,
        nh * hd
    );
    assert_eq!(
        wa_fed_diff, 0,
        "the weights (a sum of exps and a cast: no product) are the host's under 18 too"
    );
    assert!(
        out_fed_diff > 0,
        "under 18 the output chain read as the host's arithmetic: the contraction is not in these rows, and the fed count would not detect it"
    );
}
