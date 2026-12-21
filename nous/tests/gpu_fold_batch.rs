//! THE ORACLE for the fold's batch forms (Orca item 720): one dispatch of each of `f32_to_q32`,
//! `fwht_fixed` and `q32_to_f32` over `n` activation rows computes, per row, exactly what the
//! chain's per-row form computes (three dispatches a row through the dynamic-offset entry, item
//! 709's chunk graph) — the Q32.32 words exact and the f32 out exact, bit for bit — on the real
//! Bonsai rows of the capture (`bonsai_capture`, the item 720 capture from the artifact), at the
//! chain's three fold widths (hidden, the value width, the FFN width), at the chain's chunk width
//! (32), the full window (64) and a tail (7).
//!
//! And the ROWS: the per-row form's time (3·n dispatches in one `run_offsets`) against the batch
//! form's (3 dispatches), both arms interleaved, the mean of three 7-run sets with the spread.
//!
//! The device tests are `#[ignore]`d and routed through `tools/gpu-correctness-gate.sh`.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the chain's dispatch geometry is mirrored with short names, as the other gpu_* tests do"
)]

#[path = "support/bonsai_capture.rs"]
mod cap;

use cap::{Capture, Rng, STAGE_ATTN_OUT, STAGE_LN1_OUT, STAGE_M};
use nous::gpu::nn::{
    f32_to_q32_batch_bytes, f32_to_q32_bytes, pack_signs_rows, q32_to_f32_batch_bytes,
    q32_to_f32_bytes, FoldBatch,
};
use nous::gpu::runtime::{Buffer, DescriptorSet, DispatchOffset, Gpu, Pipeline};
use nous::gpu::simt::hadamard::{fwht_fixed_bytes, pack_signs};

const WINDOW: u32 = 64;
const LOCAL: u32 = 256;

/// One fold window: the f32 rows (host-visible, as the chain's `x` is, for its host reads) and
/// the Q32.32 words — device-local as the chain's `q32` is, or host-visible when the oracle reads
/// them back — plus the status word.
struct Win {
    x: Buffer,
    xp: *mut u8,
    q32: Buffer,
    q32p: *mut u8,
    status: Buffer,
    sp: *mut u32,
}

fn window(gpu: &Gpu, rows: u32, k: u32, q32_host: bool) -> Win {
    let (x, xp) = gpu.host_read_buffer(rows as usize * k as usize * 4);
    let (q32, q32p) = if q32_host {
        gpu.host_read_buffer(rows as usize * k as usize * 8)
    } else {
        let b = gpu.device_buffer(rows as usize * k as usize * 8);
        (b, std::ptr::null_mut())
    };
    let (status, sp) = gpu.host_buffer(4);
    unsafe { std::ptr::write_bytes(xp, 0, rows as usize * k as usize * 4) };
    if q32_host {
        unsafe { std::ptr::write_bytes(q32p, 0xCD, rows as usize * k as usize * 8) };
    }
    unsafe { std::ptr::write(sp.cast::<u32>(), 0) };
    Win {
        x,
        xp,
        q32,
        q32p,
        status,
        sp: sp.cast::<u32>(),
    }
}

/// The three pipelines and the three dynamic sets of one form over one window.
struct Site {
    to_q32: Pipeline,
    s_to: DescriptorSet,
    fwht: Pipeline,
    s_fwht: DescriptorSet,
    to_f32: Pipeline,
    s_f32: DescriptorSet,
}

fn site(gpu: &Gpu, w: &Win, signs: &Buffer, k: u32, block: u32, batch: bool) -> Site {
    let to_q32 = gpu.pipeline_offset(
        &if batch {
            f32_to_q32_batch_bytes(WINDOW, k, LOCAL)
        } else {
            f32_to_q32_bytes(k, LOCAL)
        },
        3,
    );
    let s_to = gpu.bind_ranges(
        &to_q32,
        &[(&w.x, u64::MAX), (&w.q32, u64::MAX), (&w.status, 4)],
    );
    let fwht = gpu.pipeline_offset(&fwht_fixed_bytes(block, 256), 3);
    let s_fwht = gpu.bind_ranges(
        &fwht,
        &[(&w.q32, u64::MAX), (signs, u64::MAX), (&w.status, 4)],
    );
    let to_f32 = gpu.pipeline_offset(
        &if batch {
            q32_to_f32_batch_bytes(WINDOW, k, LOCAL)
        } else {
            q32_to_f32_bytes(k, LOCAL)
        },
        2,
    );
    let s_f32 = gpu.bind_ranges(&to_f32, &[(&w.q32, u64::MAX), (&w.x, u64::MAX)]);
    Site {
        to_q32,
        s_to,
        fwht,
        s_fwht,
        to_f32,
        s_f32,
    }
}

/// The chain's per-row dispatch list for `n` rows: per row, convert, rotate, read out at the
/// row's byte offsets (the chain's `fold_quant_site` without its quantizer). The offset slices
/// are leaked: the runtime's contract for a buffer is the same.
fn per_row_list(s: &Site, n: u32, k: u32, block: u32) -> Vec<DispatchOffset<'static>> {
    let mut out = Vec::with_capacity(3 * n as usize);
    for i in 0..n {
        let xo = i * k * 4;
        let qo = i * k * 8;
        out.push(DispatchOffset {
            pipe: s.to_q32,
            dset: s.s_to,
            groups: (k.div_ceil(LOCAL), 1),
            offsets: Box::leak(vec![xo, qo, 0].into_boxed_slice()),
        });
        out.push(DispatchOffset {
            pipe: s.fwht,
            dset: s.s_fwht,
            groups: (k / block, 1),
            offsets: Box::leak(vec![qo, 0, 0].into_boxed_slice()),
        });
        out.push(DispatchOffset {
            pipe: s.to_f32,
            dset: s.s_f32,
            groups: (k.div_ceil(LOCAL), 1),
            offsets: Box::leak(vec![qo, xo].into_boxed_slice()),
        });
    }
    out
}

/// The batch form: three dispatches at offset 0 over `n` rows.
fn batch_list(s: &Site, n: u32, k: u32, block: u32) -> Vec<DispatchOffset<'static>> {
    let g = FoldBatch::new(WINDOW, k, block, LOCAL);
    vec![
        DispatchOffset {
            pipe: s.to_q32,
            dset: s.s_to,
            groups: g.conv_groups(n),
            offsets: Box::leak(vec![0, 0, 0].into_boxed_slice()),
        },
        DispatchOffset {
            pipe: s.fwht,
            dset: s.s_fwht,
            groups: g.fwht_groups(n),
            offsets: Box::leak(vec![0, 0, 0].into_boxed_slice()),
        },
        DispatchOffset {
            pipe: s.to_f32,
            dset: s.s_f32,
            groups: g.conv_groups(n),
            offsets: Box::leak(vec![0, 0].into_boxed_slice()),
        },
    ]
}

/// Fill `rows` rows of width `k` from the capture's rows of `stage` (cycled), or synthetic rows.
fn rows_for(
    cap: Option<&Capture>,
    stage: usize,
    k: usize,
    rows: usize,
    seed: u64,
) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(rows);
    if let Some(c) = cap {
        let have: Vec<&[f32]> = c
            .layers
            .iter()
            .filter_map(|l| l.stages[stage].as_ref())
            .filter(|s| s.width == k)
            .flat_map(|s| (0..s.rows.len() / s.width).map(move |i| s.row(i)))
            .collect();
        assert!(
            !have.is_empty(),
            "the capture holds rows of width {k} at stage {stage}"
        );
        for i in 0..rows {
            out.push(have[i % have.len()].to_vec());
        }
    } else {
        let mut rng = Rng(seed);
        for _ in 0..rows {
            out.push((0..k).map(|_| rng.unit() * 3.0).collect());
        }
    }
    out
}

/// One width: the per-row form against the batch form on the same `WINDOW` rows, at `n` ∈ {32, 64, 7}.
unsafe fn one_width(
    gpu: &Gpu,
    label: &str,
    cap: Option<&Capture>,
    stage: usize,
    k: u32,
    block: u32,
    signs: &[i8],
    seed: u64,
) {
    let rows = rows_for(cap, stage, k as usize, WINDOW as usize, seed);
    let a = window(gpu, WINDOW, k, true);
    let b = window(gpu, WINDOW, k, true);
    for (i, r) in rows.iter().enumerate() {
        std::ptr::copy_nonoverlapping(
            r.as_ptr(),
            a.xp.add(i * k as usize * 4).cast::<f32>(),
            k as usize,
        );
        std::ptr::copy_nonoverlapping(
            r.as_ptr(),
            b.xp.add(i * k as usize * 4).cast::<f32>(),
            k as usize,
        );
    }
    let signs_row = gpu.upload(&pack_signs(signs));
    let signs_tiled = gpu.upload(&pack_signs_rows(signs, WINDOW as usize));
    let sa = site(gpu, &a, &signs_row, k, block, false);
    let sb = site(gpu, &b, &signs_tiled, k, block, true);
    let host: Vec<Vec<f32>> = rows
        .iter()
        .map(|r| cap::host_fold(r, signs, block as usize))
        .collect();
    for n in [32u32, WINDOW, 7] {
        // the fold is in place: every run starts from the original rows again
        for (i, r) in rows.iter().enumerate() {
            std::ptr::copy_nonoverlapping(
                r.as_ptr(),
                a.xp.add(i * k as usize * 4).cast::<f32>(),
                k as usize,
            );
            std::ptr::copy_nonoverlapping(
                r.as_ptr(),
                b.xp.add(i * k as usize * 4).cast::<f32>(),
                k as usize,
            );
        }
        std::ptr::write_bytes(a.q32p, 0xCD, WINDOW as usize * k as usize * 8);
        std::ptr::write_bytes(b.q32p, 0xCD, WINDOW as usize * k as usize * 8);
        gpu.run_offsets(&per_row_list(&sa, n, k, block));
        assert_eq!(*a.sp, 0, "{label} n={n}: the per-row form's status word");
        let qa =
            std::slice::from_raw_parts(a.q32p.cast::<u32>(), n as usize * k as usize * 2).to_vec();
        let xa = std::slice::from_raw_parts(a.xp.cast::<u32>(), n as usize * k as usize).to_vec();
        gpu.run_offsets(&batch_list(&sb, n, k, block));
        assert_eq!(*b.sp, 0, "{label} n={n}: the batch form's status word");
        let qb =
            std::slice::from_raw_parts(b.q32p.cast::<u32>(), n as usize * k as usize * 2).to_vec();
        let xb = std::slice::from_raw_parts(b.xp.cast::<u32>(), n as usize * k as usize).to_vec();
        let q_diff = qa.iter().zip(&qb).filter(|(x, y)| x != y).count();
        let x_diff = xa.iter().zip(&xb).filter(|(x, y)| x != y).count();
        // the chain's own control: the device fold is the host fold, row for row
        let mut host_diff = 0usize;
        for i in 0..n as usize {
            for j in 0..k as usize {
                if xb[i * k as usize + j] != host[i][j].to_bits() {
                    host_diff += 1;
                }
            }
        }
        println!(
            "{label} k={k} n={n}: Q32.32 words {q_diff} of {} differ, f32 out {x_diff} of {} differ (per-row form vs batch form); batch vs host fold {host_diff} differ",
            n as usize * k as usize * 2,
            n as usize * k as usize
        );
        assert_eq!(q_diff, 0, "{label} n={n}: the Q32.32 words differ");
        assert_eq!(x_diff, 0, "{label} n={n}: the f32 out differs");
        assert_eq!(
            host_diff, 0,
            "{label} n={n}: the device fold is not the host fold"
        );
    }
    // ── the rows: per-row form (3n dispatches) against the batch form (3 dispatches), over the
    // chain's layout (the Q32.32 words device-local, the f32 rows host-visible) ─────────────────
    let a2 = window(gpu, WINDOW, k, false);
    let b2 = window(gpu, WINDOW, k, false);
    for (i, r) in rows.iter().enumerate() {
        std::ptr::copy_nonoverlapping(
            r.as_ptr(),
            a2.xp.add(i * k as usize * 4).cast::<f32>(),
            k as usize,
        );
        std::ptr::copy_nonoverlapping(
            r.as_ptr(),
            b2.xp.add(i * k as usize * 4).cast::<f32>(),
            k as usize,
        );
    }
    let sa = site(gpu, &a2, &signs_row, k, block, false);
    let sb = site(gpu, &b2, &signs_tiled, k, block, true);
    // the clocks (the GDN test's note): three seconds of the batched list first
    {
        let pb = batch_list(&sb, 32, k, block);
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs_f64() < 3.0 {
            gpu.run_offsets(&pb);
        }
    }
    for n in [32u32, WINDOW, 7] {
        for (i, r) in rows.iter().enumerate() {
            std::ptr::copy_nonoverlapping(
                r.as_ptr(),
                a2.xp.add(i * k as usize * 4).cast::<f32>(),
                k as usize,
            );
            std::ptr::copy_nonoverlapping(
                r.as_ptr(),
                b2.xp.add(i * k as usize * 4).cast::<f32>(),
                k as usize,
            );
        }
        let pa = per_row_list(&sa, n, k, block);
        let pb = batch_list(&sb, n, k, block);
        gpu.run_offsets(&pa);
        gpu.run_offsets(&pb);
        let mut ta = Vec::new();
        let mut tb = Vec::new();
        for _ in 0..3 {
            let (mut ra, mut rb) = (Vec::new(), Vec::new());
            for _ in 0..2 {
                let t0 = std::time::Instant::now();
                for _ in 0..7 {
                    gpu.run_offsets(&pa);
                }
                ra.push(t0.elapsed().as_secs_f64() / 7.0);
                let t1 = std::time::Instant::now();
                for _ in 0..7 {
                    gpu.run_offsets(&pb);
                }
                rb.push(t1.elapsed().as_secs_f64() / 7.0);
            }
            ta.push(ra.into_iter().sum::<f64>() / 2.0);
            tb.push(rb.into_iter().sum::<f64>() / 2.0);
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let spread = |v: &[f64]| {
            v.iter().fold(0f64, |a, &x| a.max(x)) - v.iter().fold(f64::MAX, |a, &x| a.min(x))
        };
        println!(
            "ROW fold {label:9} k={k:5} n={n:2}: per-row {} dispatches {:.1} us (spread {:.1}%), batch 3 dispatches {:.1} us (spread {:.1}%), ratio {:.2}x",
            3 * n,
            mean(&ta) * 1e6,
            100.0 * spread(&ta) / mean(&ta),
            mean(&tb) * 1e6,
            100.0 * spread(&tb) / mean(&tb),
            mean(&ta) / mean(&tb)
        );
    }
}

#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn the_batched_fold_is_the_per_row_fold_bit_for_bit() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let cap = Capture::load();
    if cap.is_none() {
        println!("NO CAPTURE (ITEM720_CAPTURE unset): the synthetic rows ran");
    }
    let block = cap.as_ref().map_or(1024, |c| c.fold_block);
    let widths: [(usize, &str); 3] = [
        (cap.as_ref().map_or(5120, |c| c.hidden), "hidden"),
        (cap.as_ref().map_or(6144, |c| c.value_dim()), "value"),
        (cap.as_ref().map_or(17408, |c| c.dff), "ffn"),
    ];
    let stages = [STAGE_LN1_OUT, STAGE_ATTN_OUT, STAGE_M];
    for (i, &(k, label)) in widths.iter().enumerate() {
        let signs = cap
            .as_ref()
            .map_or_else(|| vec![1i8; k], |c| c.signs_for(k));
        unsafe {
            one_width(
                &gpu,
                label,
                cap.as_ref(),
                stages[i],
                k as u32,
                block as u32,
                &signs,
                0x0720_0000 + i as u64,
            )
        };
    }
}
