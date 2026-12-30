//! **The int4 K plane's writers are the CPU `KvCarrier::Q4` pack** (Orca item 673), on the device.
//!
//! In-crate because the reference is the real `engine::attn::i8::quantise_row_i4` (`pub(crate)`,
//! not a restatement): every writer that stores the plane — `fused_rope_kv_fold_k4_module` (the
//! dense-decode writer), `flash_partial_fold_k4_module`'s prologue (the default decode path's),
//! `qkv_rope_batch_k4_module` (the prefill→decode seed), `kv_seed_k4_module` (the standalone
//! relayout) — is run on a fixture whose rows are dyadic rationals with exact half-way cases and an
//! all-zero group, and the words and scales it wrote are read back and compared with the CPU pack
//! BYTE FOR BYTE: one layout, host and device (`engine::attn::i8::i4_nibble_slot`, the DP4A
//! phase order) - the device's words are the pack's bytes, little-endian, four per word, and the
//! scales the same bits. `pool_fill_v8_k4_module` is a copy and is checked as one: the pool's
//! planes against the source bytes. The quantiser is the CPU's to the bit: binary32 `max/7`, the
//! unit scale where that is not positive and finite, `RoundEven`, clamp `-8..=7`.
//!
//! RoPE is the identity at position 0 (`cos 0 = 1`, `sin 0 = 0`, the range reduction exact), so the
//! writers that rope their K before packing it are run at `pos = 0`, where the packed row is the
//! pack of the uploaded values.
//!
//! Every device test's body runs on the one device thread of
//! [`super::kv4_test_support::on_device_thread`] (the kv4 parallel stall, Orca item 720): the
//! libtest thread owns no driver workers, and the device tests serialize on the device.
//!
//! ```text
//! VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
//!   cargo test --release --features gpu --lib kv4_pack -- --nocapture
//! ```
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows tests/gpu_kv_int8v_compact.rs"
)]

use super::kv4_test_support::*;
use super::*;
use crate::engine::attn::i8::I4_GROUP;
use crate::gpu::decode::{make_step_named, GpuCtx};
use crate::gpu::vulkan::*;

fn report(label: &str, n: usize, bad: usize, skbad: usize) {
    eprintln!(
        "{label}: {n} values checked against the CPU KvCarrier::Q4 pack — {bad} code words differ, {skbad} scale words differ"
    );
}

/// `fused_rope_kv_fold_k4_module` at `pos = 0` (RoPE the identity): the K plane it appends is the
/// CPU pack of the uploaded K rows, codes and scales. Two head widths, the f16 and the int8 V
/// forms, with and without the qkv bias.
#[test]
fn fused_rope_kv_fold_k4_writes_the_cpu_pack() {
    on_device_thread(fused_rope_kv_fold_k4_writes_the_cpu_pack_body);
}

fn fused_rope_kv_fold_k4_writes_the_cpu_pack_body() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    for (hd, v8, bias) in [
        (64usize, false, false),
        (128, false, false),
        (256, false, false),
        (64, true, false),
        (64, false, true),
        (64, true, true),
        (256, true, true),
    ] {
        let (nh, nkv, tmax) = (14usize, 2usize, 64usize);
        let mut rng = Lcg(0x6740_0000 ^ (hd as u64));
        let rows: Vec<Vec<f32>> = (0..nkv).map(|_| fixture_row(hd, &mut rng, 0)).collect();
        let qn = nh * hd;
        let kn = nkv * hd;
        let mut qkv = vec![0f32; qn + 2 * kn];
        for (kvh, row) in rows.iter().enumerate() {
            qkv[qn + kvh * hd..qn + (kvh + 1) * hd].clone_from_slice(row);
        }
        let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
        let groups = hd / I4_GROUP;
        // with the bias the kernel takes the fold/bias prologue: binding 5 is the qkv source and
        // binding 6 the bias; binding 0 is then only written
        let qkv_data = unsafe { g.up_f32(&qkv) };
        let qkv_b = unsafe { g.up_f32(&vec![0f32; qn + 2 * kn]) };
        let qkv_out = unsafe { g.dev((qn + 2 * kn) * 4) };
        let kcq = unsafe { g.dev_zeroed(nkv * (hd / 8) * tmax * 4) };
        let sk = unsafe { g.dev_zeroed(nkv * tmax * groups * 4) };
        let vc = unsafe { g.dev(nkv * tmax * hd * if v8 { 1 } else { 2 }) };
        let params = unsafe { g.up_u32(&[0, 0]) };
        let mut bufs = vec![qkv_out, kcq, vc, params, sk];
        if bias {
            bufs.push(qkv_data);
            bufs.push(qkv_b);
        } else {
            bufs[0] = qkv_data;
        }
        // the int8 V's per-position scale plane: the next free binding after the ones declared
        if v8 {
            let vsc = unsafe { g.dev_zeroed(nkv * tmax * 4) };
            bufs.push(vsc);
        }
        let spv = fused_rope_kv_fold_k4_bytes(
            nh as u32,
            nkv as u32,
            hd as u32,
            tmax as u32,
            1e6,
            0,
            1,
            bias,
            hd as u32,
            v8,
        );
        let step = unsafe {
            make_step_named(
                &g,
                &spv,
                &bufs,
                (nh + nkv) as u32,
                1,
                "fused_rope_kv_fold_k4",
            )
        };
        let (rb_k, p_k) = host_words(&vk, nkv * (hd / 8) * tmax);
        let (rb_s, p_s) = host_words(&vk, nkv * tmax * groups);
        unsafe {
            run_and_readback(
                &vk,
                &step,
                &[
                    (kcq, rb_k, nkv * (hd / 8) * tmax),
                    (sk, rb_s, nkv * tmax * groups),
                ],
            );
        }
        let (n, bad, skbad) = check_plane(
            &words_at(p_k, nkv * (hd / 8) * tmax),
            &words_at(p_s, nkv * tmax * groups),
            nkv,
            hd,
            tmax,
            &[0],
            &rows,
        );
        report(
            &format!("fused_rope_kv_fold_k4 hd {hd} v8 {v8} bias {bias}"),
            n,
            bad,
            skbad,
        );
        assert_eq!(
            bad, 0,
            "fused_rope_kv_fold_k4 hd {hd}: {bad} code words differ from the CPU pack"
        );
        assert_eq!(
            skbad, 0,
            "fused_rope_kv_fold_k4 hd {hd}: {skbad} scales differ from the CPU pack"
        );
    }
}

/// `kv_seed_k4_module`: the prefill cache's int8 chart (`kc` codes, `ks` a power-of-two scale)
/// dequantised and packed at int4 is the CPU pack of the dequantised values, for every position
/// of the batch.
#[test]
fn kv_seed_k4_writes_the_cpu_pack() {
    on_device_thread(kv_seed_k4_writes_the_cpu_pack_body);
}

fn kv_seed_k4_writes_the_cpu_pack_body() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    let (nkv, hd, tmax, batch) = (2usize, 64usize, 32usize, 8usize);
    let mut rng = Lcg(0x6740_0100);
    // kc: integer codes as f32; ks: 2^-k, so `kc·ks` is exact in f32 and in Q32.32
    let kc: Vec<f32> = (0..nkv * tmax * hd)
        .map(|_| ((rng.unit() * 127.0) as i32) as f32)
        .collect();
    let ks: Vec<f32> = (0..tmax * nkv)
        .map(|_| 2f32.powi(-(3 + rng.below(7) as i32)))
        .collect();
    let vc: Vec<f32> = (0..nkv * tmax * hd).map(|_| 0.5).collect();
    let vs: Vec<f32> = vec![1.0; tmax * nkv];
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let groups = hd / I4_GROUP;
    let kc_buf = unsafe { g.up_f32(&kc) };
    let ks_buf = unsafe { g.up_f32(&ks) };
    let vc_buf = unsafe { g.up_f32(&vc) };
    let vs_buf = unsafe { g.up_f32(&vs) };
    let params = unsafe { g.up_u32(&[0, batch as u32]) };
    let kcq = unsafe { g.dev_zeroed(nkv * (hd / 8) * tmax * 4) };
    let sk = unsafe { g.dev_zeroed(nkv * tmax * groups * 4) };
    let vdec = unsafe { g.dev(nkv * tmax * hd * 2) };
    let spv = kv_seed_k4_bytes(nkv as u32, hd as u32, tmax as u32);
    let step = unsafe {
        make_step_named(
            &g,
            &spv,
            &[kc_buf, ks_buf, vc_buf, vs_buf, params, kcq, sk, vdec],
            nkv as u32,
            batch as u32,
            "kv_seed_k4",
        )
    };
    let (rb_k, p_k) = host_words(&vk, nkv * (hd / 8) * tmax);
    let (rb_s, p_s) = host_words(&vk, nkv * tmax * groups);
    unsafe {
        run_and_readback(
            &vk,
            &step,
            &[
                (kcq, rb_k, nkv * (hd / 8) * tmax),
                (sk, rb_s, nkv * tmax * groups),
            ],
        );
    }
    // the CPU reference: per position, the dequantised row of each KV head
    let mut n = 0usize;
    let mut bad = 0usize;
    let mut skbad = 0usize;
    let got_k = words_at(p_k, nkv * (hd / 8) * tmax);
    let got_s = words_at(p_s, nkv * tmax * groups);
    for s in 0..batch {
        let rows: Vec<Vec<f32>> = (0..nkv)
            .map(|kvh| {
                (0..hd)
                    .map(|d| kc[(kvh * hd + d) * tmax + s] * ks[s * nkv + kvh])
                    .collect()
            })
            .collect();
        let (nn, b, sb) = check_plane(&got_k, &got_s, nkv, hd, tmax, &[s], &rows);
        n += nn;
        bad += b;
        skbad += sb;
    }
    report("kv_seed_k4", n, bad, skbad);
    assert_eq!(
        bad, 0,
        "kv_seed_k4: {bad} code words differ from the CPU pack"
    );
    assert_eq!(
        skbad, 0,
        "kv_seed_k4: {skbad} scales differ from the CPU pack"
    );
}

/// `qkv_rope_batch_k4_module` (the prefill→decode seed) at `pos0 = 0`: binding 13/14 carry the
/// CPU pack of the K rows of the first token. `tokens = 1` at `rows = 2`, so the second row is
/// the inactive one.
#[test]
fn qkv_rope_batch_k4_seeds_the_cpu_pack() {
    on_device_thread(qkv_rope_batch_k4_seeds_the_cpu_pack_body);
}

fn qkv_rope_batch_k4_seeds_the_cpu_pack_body() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    let (nh, nkv, hd, tmax) = (14usize, 2usize, 64usize, 32usize);
    let rows_wg = 2u32;
    let mut rng = Lcg(0x6740_0200);
    let rows: Vec<Vec<f32>> = (0..nkv).map(|_| fixture_row(hd, &mut rng, 0)).collect();
    let qn = nh * hd;
    let kn = nkv * hd;
    let qkvm = qn + 2 * kn;
    let mut qkv = vec![0f32; qkvm * 2];
    for (kvh, row) in rows.iter().enumerate() {
        qkv[qn + kvh * hd..qn + (kvh + 1) * hd].clone_from_slice(row);
    }
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let groups = hd / I4_GROUP;
    let qkv_buf = unsafe { g.up_f32(&qkv) };
    let bias = unsafe { g.dev(4) };
    let gains = unsafe { g.up_f32(&vec![1f32; hd]) };
    let kc_buf = unsafe { g.up_f32(&vec![0f32; nkv * hd * tmax]) };
    let ks_buf = unsafe { g.up_f32(&vec![1f32; tmax * nkv]) };
    let vc_buf = unsafe { g.up_f32(&vec![0f32; nkv * tmax * hd]) };
    let vs_buf = unsafe { g.up_f32(&vec![1f32; tmax * nkv]) };
    let params = unsafe { g.up_u32(&[0, 1]) };
    let kout = unsafe { g.dev(4 * nkv * hd) };
    let ksout = unsafe { g.dev(4 * nkv) };
    let vout = unsafe { g.dev(4 * nkv * hd) };
    let vsout = unsafe { g.dev(4 * nkv) };
    let kcq = unsafe { g.dev_zeroed(nkv * (hd / 8) * tmax * 4) };
    let sk = unsafe { g.dev_zeroed(nkv * tmax * groups * 4) };
    let vdec = unsafe { g.dev(nkv * tmax * hd * 2) };
    let spv = qkv_rope_batch_k4_bytes(
        nh as u32,
        nkv as u32,
        hd as u32,
        qkvm as u32,
        tmax as u32,
        1e6,
        1e-6,
        false,
        false,
        1,
        rows_wg,
        vk.subgroup_size,
    );
    let step = unsafe {
        make_step_named(
            &g,
            &spv,
            &[
                qkv_buf, bias, gains, gains, kc_buf, ks_buf, vc_buf, vs_buf, params, kout, ksout,
                vout, vsout, kcq, sk, vdec,
            ],
            (nh + 2 * nkv) as u32,
            1,
            "qkv_rope_batch_k4",
        )
    };
    let (rb_k, p_k) = host_words(&vk, nkv * (hd / 8) * tmax);
    let (rb_s, p_s) = host_words(&vk, nkv * tmax * groups);
    unsafe {
        run_and_readback(
            &vk,
            &step,
            &[
                (kcq, rb_k, nkv * (hd / 8) * tmax),
                (sk, rb_s, nkv * tmax * groups),
            ],
        );
    }
    let (n, bad, skbad) = check_plane(
        &words_at(p_k, nkv * (hd / 8) * tmax),
        &words_at(p_s, nkv * tmax * groups),
        nkv,
        hd,
        tmax,
        &[0],
        &rows,
    );
    report("qkv_rope_batch_k4", n, bad, skbad);
    assert_eq!(
        bad, 0,
        "qkv_rope_batch_k4: {bad} code words differ from the CPU pack"
    );
    assert_eq!(
        skbad, 0,
        "qkv_rope_batch_k4: {skbad} scales differ from the CPU pack"
    );
}

/// The code map of `CpuState::kv_write` as `Kb::int8_code_f` emits it: `trunc(clamp(q + sign(q)·0.5,
/// −127, 127))` with `q = v/scale`.
fn cpu_code(v: f32, scale: f32) -> f32 {
    let q = v / scale;
    let adj = if q > 0.0 { 0.5 } else { -0.5 };
    (q + adj).clamp(-127.0, 127.0) as i32 as f32
}

/// **`qkv_rope_batch_k4_module`'s V plane is the row's absmax at the DEVICE's subgroup width.**
///
/// `subgroupMax` reduces over the lanes of one subgroup, and the device's width is a query
/// (`Vk::subgroup_size`): 32 on the RTX 3060, 8 on llvmpipe. A row of `hd/2` lanes is one subgroup
/// only at 32 lanes with `hd = 64`; at 8 lanes it is four, and a kernel that stores only the first
/// lane's subgroup max scales every V code by a max over 8 of the row's 32 values. The scale is
/// `absmax/127` (1 where that is not positive) and the codes are `cpu_code`, so this checks the
/// value the attention reads, not the shape.
#[test]
fn qkv_rope_batch_v_absmax_is_the_row_at_the_device_width() {
    on_device_thread(qkv_rope_batch_v_absmax_is_the_row_at_the_device_width_body);
}

fn qkv_rope_batch_v_absmax_is_the_row_at_the_device_width_body() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {} subgroup {}", vk.device_name, vk.subgroup_size);
    let (nh, nkv, hd, tmax, tokens, rows_wg) = (14usize, 2usize, 64usize, 32usize, 2u32, 2u32);
    let mut rng = Lcg(0x6740_0400);
    let vrows: Vec<Vec<f32>> = (0..nkv).map(|_| fixture_row(hd, &mut rng, 0)).collect();
    let qn = nh * hd;
    let kn = nkv * hd;
    let qkvm = qn + 2 * kn;
    let mut qkv = vec![0f32; qkvm * tokens as usize];
    for (kvh, row) in vrows.iter().enumerate() {
        let at = (nh + nkv + kvh) * hd;
        for t in 0..tokens as usize {
            qkv[t * qkvm + at..t * qkvm + at + hd].clone_from_slice(row);
        }
    }
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let groups = hd / I4_GROUP;
    let qkv_buf = unsafe { g.up_f32(&qkv) };
    let bias = unsafe { g.dev(4) };
    let gains = unsafe { g.up_f32(&vec![1f32; hd]) };
    let kc_buf = unsafe { g.up_f32(&vec![0f32; nkv * hd * tmax]) };
    let ks_buf = unsafe { g.up_f32(&vec![1f32; tmax * nkv]) };
    let vc_buf = unsafe { g.dev_zeroed(nkv * tmax * hd * 4) };
    let vs_buf = unsafe { g.dev_zeroed(nkv * tmax * 4) };
    let params = unsafe { g.up_u32(&[0, tokens]) };
    let kout = unsafe { g.dev(4 * nkv * hd) };
    let ksout = unsafe { g.dev(4 * nkv) };
    let vout = unsafe { g.dev(4 * nkv * hd) };
    let vsout = unsafe { g.dev(4 * nkv) };
    let kcq = unsafe { g.dev_zeroed(nkv * (hd / 8) * tmax * 4) };
    let sk = unsafe { g.dev_zeroed(nkv * tmax * groups * 4) };
    let vdec = unsafe { g.dev(nkv * tmax * hd * 2) };
    let spv = qkv_rope_batch_k4_bytes(
        nh as u32,
        nkv as u32,
        hd as u32,
        qkvm as u32,
        tmax as u32,
        1e6,
        1e-6,
        false,
        false,
        1,
        rows_wg,
        vk.subgroup_size,
    );
    let step = unsafe {
        make_step_named(
            &g,
            &spv,
            &[
                qkv_buf, bias, gains, gains, kc_buf, ks_buf, vc_buf, vs_buf, params, kout, ksout,
                vout, vsout, kcq, sk, vdec,
            ],
            (nh + 2 * nkv) as u32,
            1,
            "qkv_rope_batch_k4_v",
        )
    };
    let (rb_v, p_v) = host_words(&vk, nkv * tmax * hd);
    let (rb_s, p_s) = host_words(&vk, nkv * tmax);
    unsafe {
        run_and_readback(
            &vk,
            &step,
            &[(vc_buf, rb_v, nkv * tmax * hd), (vs_buf, rb_s, nkv * tmax)],
        );
    }
    let codes = words_at(p_v, nkv * tmax * hd);
    let scales = words_at(p_s, nkv * tmax);
    let mut bad = 0usize;
    let mut sbad = 0usize;
    for kvh in 0..nkv {
        let row = &vrows[kvh];
        let amax = row.iter().fold(0f32, |m, x| m.max(x.abs()));
        let s0 = amax / 127.0;
        let scale = if s0 > 0.0 { s0 } else { 1.0 };
        for t in 0..tokens as usize {
            let got = f32::from_bits(scales[t * nkv + kvh]);
            if got.to_bits() != scale.to_bits() {
                sbad += 1;
            }
            for d in 0..hd {
                let want = cpu_code(row[d], scale);
                let got = f32::from_bits(codes[(kvh * tmax + t) * hd + d]);
                // the sign of a zero is the driver's (llvmpipe returns -0 where the host map
                // gives +0); -0 and +0 are the same number and both scale a V value to zero
                if got.to_bits() != want.to_bits() && got != want {
                    bad += 1;
                }
            }
        }
    }
    eprintln!(
        "qkv_rope_batch_k4 V at subgroup {}: {} code words and {sbad} scale words differ from the CPU map",
        vk.subgroup_size,
        bad
    );
    assert_eq!(bad, 0, "qkv_rope_batch_k4: {bad} V codes differ");
    assert_eq!(sbad, 0, "qkv_rope_batch_k4: {sbad} V scales differ");
}

/// **The absmax layout is chosen by the device query.** At a 32-lane subgroup the row's max is the
/// subgroup op plus a fold (the shipped NVIDIA form); at any other width it is the shared tree, and
/// the module carries no subgroup arithmetic at all. Both modules are well formed; this pins
/// WHICH one a width selects, so a future edit cannot quietly go back to a fixed 32.
#[test]
fn qkv_rope_absmax_layout_follows_the_subgroup_width() {
    // walk the instruction stream (word 0: count << 16 | opcode) - a raw word scan would match a
    // literal operand
    let has_group_op = |w: &[u32]| {
        let mut i = 5;
        while i < w.len() {
            let (n, op) = ((w[i] >> 16) as usize, w[i] & 0xffff);
            if op == 358 {
                return true;
            }
            i += n;
        }
        false
    };
    let at =
        |sg: u32| qkv_rope_batch_module(14, 2, 64, 1152, 2048, 1e6, 1e-6, false, false, 1, 2, sg);
    assert!(
        has_group_op(&at(32)),
        "a 32-lane subgroup takes the subgroup max"
    );
    assert!(
        !has_group_op(&at(8)),
        "an 8-lane device takes the shared tree"
    );
    assert!(
        !has_group_op(&at(16)),
        "a 16-lane device takes the shared tree"
    );
    assert!(
        !has_group_op(&at(64)),
        "a 64-lane subgroup straddles the row: the tree"
    );
    assert_ne!(at(32), at(8), "the layouts differ, not just their names");
    // hd = 128: half = 64, so the K scale plane's high half starts at 8 blocks - `half/8`, a lane
    // count, not a subgroup count. The module builds at a width that is not 32 (the tree) and at
    // 32 (the two-subgroup fold), which is the hd = 128 shape the serving model does not have.
    let m128 =
        |sg: u32| qkv_rope_batch_module(14, 2, 128, 2304, 2048, 1e6, 1e-6, false, false, 1, 2, sg);
    assert!(
        !has_group_op(&m128(8)),
        "hd=128 on an 8-lane device takes the tree"
    );
    assert!(
        has_group_op(&m128(32)),
        "hd=128 at 32 lanes folds two subgroups"
    );
}

/// `pool_fill_v8_k4_module`: the pool's three planes are the source bytes at the fill's slots —
/// the K words at `hd/8` per row, the `G` scales per position, the int8 V and its scale.
#[test]
fn pool_fill_v8_k4_is_a_copy() {
    on_device_thread(pool_fill_v8_k4_is_a_copy_body);
}

fn pool_fill_v8_k4_is_a_copy_body() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    for (nkv, hd, tmax, blk, pblocks) in [
        (2usize, 64usize, 64usize, 4usize, 16usize),
        (2usize, 256usize, 1024usize, 4usize, 256usize),
    ] {
        run_pool_copy(&vk, nkv, hd, tmax, blk, pblocks);
    }
}

fn run_pool_copy(vk: &Vk, nkv: usize, hd: usize, tmax: usize, blk: usize, pblocks: usize) {
    let groups = hd / I4_GROUP;
    let mut rng = Lcg(0x6740_0300);
    let kcq: Vec<u32> = (0..nkv * (hd / 8) * tmax)
        .map(|_| (rng.unit() * 2e9) as i32 as u32)
        .collect();
    let sk: Vec<f32> = (0..nkv * tmax * groups)
        .map(|_| (0.5 + 0.25 * (rng.unit() + 1.0)) as f32)
        .collect();
    let vq: Vec<u32> = (0..nkv * tmax * (hd / 4))
        .map(|_| (rng.unit() * 2e9) as i32 as u32)
        .collect();
    let vsc: Vec<f32> = (0..nkv * tmax).map(|_| 0.75).collect();
    let ppos = pblocks * blk;
    let mut fills = vec![0u32; nkv * pblocks * 2];
    let mut nfill = vec![0u32; nkv];
    for kvh in 0..nkv {
        // five source blocks scattered into non-identity slots
        let srcs = [3usize, 11, 0, 7, 14];
        let dsts = [9usize, 2, 15, 0, 6];
        for (f, (&b, &s)) in srcs.iter().zip(&dsts).enumerate() {
            fills[(kvh * pblocks + f) * 2] = b as u32;
            fills[(kvh * pblocks + f) * 2 + 1] = s as u32;
        }
        nfill[kvh] = srcs.len() as u32;
    }
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let kcq_buf = unsafe { g.up_u32(&kcq) };
    let vq_buf = unsafe { g.up_u32(&vq) };
    let sk_buf = unsafe { g.up_f32(&sk) };
    let fills_buf = unsafe { g.up_u32(&fills) };
    let nfill_buf = unsafe { g.up_u32(&nfill) };
    let vsc_buf = unsafe { g.up_f32(&vsc) };
    let pk = unsafe { g.dev_zeroed(nkv * (hd / 8) * ppos * 4) };
    let pv8 = unsafe { g.dev_zeroed(nkv * ppos * (hd / 4) * 4) };
    let psk = unsafe { g.dev_zeroed(nkv * ppos * groups * 4) };
    let psv = unsafe { g.dev_zeroed(nkv * ppos * 4) };
    let spv = pool_fill_v8_k4_bytes(
        nkv as u32,
        hd as u32,
        tmax as u32,
        blk as u32,
        pblocks as u32,
        pblocks as u32,
    );
    let step = unsafe {
        make_step_named(
            &g,
            &spv,
            &[
                kcq_buf, vq_buf, sk_buf, fills_buf, pk, pv8, psk, nfill_buf, vsc_buf, psv,
            ],
            pool_fill_groups(nkv as u32),
            1,
            "pool_fill_v8_k4",
        )
    };
    let (rb_k, p_k) = host_words(&vk, nkv * (hd / 8) * ppos);
    let (rb_v, p_v) = host_words(&vk, nkv * ppos * (hd / 4));
    let (rb_s, p_s) = host_words(&vk, nkv * ppos * groups);
    let (rb_sv, p_sv) = host_words(&vk, nkv * ppos);
    unsafe {
        run_and_readback(
            &vk,
            &step,
            &[
                (pk, rb_k, nkv * (hd / 8) * ppos),
                (pv8, rb_v, nkv * ppos * (hd / 4)),
                (psk, rb_s, nkv * ppos * groups),
                (psv, rb_sv, nkv * ppos),
            ],
        );
    }
    let (got_k, got_v, got_s, got_sv) = (
        words_at(p_k, nkv * (hd / 8) * ppos),
        words_at(p_v, nkv * ppos * (hd / 4)),
        words_at(p_s, nkv * ppos * groups),
        words_at(p_sv, nkv * ppos),
    );
    let sk_bits = f32_bits(&sk);
    let vsc_bits = f32_bits(&vsc);
    let mut words = 0usize;
    let mut bad = 0usize;
    for kvh in 0..nkv {
        for f in 0..nfill[kvh] as usize {
            let b = fills[(kvh * pblocks + f) * 2] as usize;
            let s = fills[(kvh * pblocks + f) * 2 + 1] as usize;
            for w in 0..hd / 8 {
                for off in 0..blk {
                    let src = (kvh * (hd / 8) + w) * tmax + b * blk + off;
                    let dst = (kvh * (hd / 8) + w) * ppos + s * blk + off;
                    words += 1;
                    bad += usize::from(kcq[src] != got_k[dst]);
                }
            }
            for i in 0..blk * hd / 4 {
                let src = (kvh * tmax + b * blk) * (hd / 4) + i;
                let dst = (kvh * ppos + s * blk) * (hd / 4) + i;
                words += 1;
                bad += usize::from(vq[src] != got_v[dst]);
            }
            for i in 0..blk * groups {
                let src = (kvh * tmax + b * blk) * groups + i;
                let dst = (kvh * ppos + s * blk) * groups + i;
                words += 1;
                bad += usize::from(sk_bits[src] != got_s[dst]);
            }
            for off in 0..blk {
                let src = kvh * tmax + b * blk + off;
                let dst = kvh * ppos + s * blk + off;
                words += 1;
                bad += usize::from(vsc_bits[src] != got_sv[dst]);
            }
        }
    }
    eprintln!("pool_fill_v8_k4: {words} pool words checked, {bad} differ from the source");
    assert_eq!(
        bad, 0,
        "pool_fill_v8_k4: {bad} of {words} pool words differ from the source"
    );
}
