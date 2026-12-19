//! Ignored microbenchmarks for `NanoQuant` sign-rank kernels.

use super::super::code::{nq_act, CodeTerms};
use super::super::lut::{RepackedPlane, NQ_LUT_ROWS};
use super::super::NqLinear;
use super::{next_u32, packed_dense_seeded};
use crate::engine::chart::QuantAct;

/// Shape sweep (ignored): the fixed cost of one projection as the geometry grows, so the serial
/// prologue and the per-term fold are separate readings.
#[test]
#[ignore = "microbenchmark: run with --ignored --nocapture nq_projection_shape_rate"]
fn nq_projection_shape_rate() {
    use std::hint::black_box;
    use std::time::Instant;
    let width = crate::engine::chart::pool::Pool::global().width();
    for (out, inn, rank) in [
        (32usize, 32usize, 32usize),
        (64, 96, 64),
        (256, 1024, 256),
        (1024, 4096, 256),
        (1024, 4096, 2528),
        (4096, 4096, 2528),
        (12288, 4096, 3040),
        (4096, 12288, 3328),
    ] {
        let p = packed_dense_seeded(out, inn, rank, 1);
        let lin = NqLinear::from_packed(p).expect("linear");
        let x: Vec<i64> = (0..inn)
            .map(|i| (((i * 37) % 2001) as i64 - 1000) << 20)
            .collect();
        let _ = lin.project_q8(&x).expect("warm");
        let reps = 20;
        let t = Instant::now();
        for _ in 0..reps {
            black_box(lin.project_q8(&x).expect("project"));
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
        println!(
            "threads={width} {out}x{inn} rank={rank}: {us:.1} us ({:.3} Mterm)",
            (rank * (out + inn)) as f64 / 1e6
        );
    }
}

/// Dispatch-rate probe (ignored): an empty pool dispatch's wall, which is the fixed cost every
/// projection pays before its kernel work starts.
#[test]
#[ignore = "microbenchmark: run with --ignored --nocapture nq_pool_dispatch_rate"]
fn nq_pool_dispatch_rate() {
    use std::time::Instant;
    let pool = crate::engine::chart::pool::Pool::global();
    let width = pool.width();
    let mut buf = vec![0i64; 12288];
    for parts in [1usize, 4, 16] {
        let chunk = (buf.len() / (width * parts)).max(1);
        for _ in 0..8 {
            pool.chunks_mut(&mut buf, chunk, &|_, _, ys| ys[0] += 1);
        }
        let reps = 2000;
        let t = Instant::now();
        for _ in 0..reps {
            pool.chunks_mut(&mut buf, chunk, &|_, _, ys| ys[0] += 1);
        }
        let secs = t.elapsed().as_secs_f64();
        println!(
            "width={width} tasks={} {:.2} us/dispatch",
            buf.len().div_ceil(chunk),
            secs * 1e6 / f64::from(reps)
        );
    }
    let chunk = (buf.len() / (width * 4)).max(1);
    let reps = 300;
    let mut total = 0.0f64;
    for _ in 0..reps {
        let until = Instant::now() + std::time::Duration::from_micros(200);
        while Instant::now() < until {
            std::hint::spin_loop();
        }
        let t = Instant::now();
        pool.chunks_mut(&mut buf, chunk, &|_, _, ys| ys[0] += 1);
        total += t.elapsed().as_secs_f64();
    }
    println!(
        "width={width} after 200 us gap {:.2} us/dispatch",
        total * 1e6 / f64::from(reps)
    );
}

/// Whole-pack probe (ignored): every linear of `APEIRON_NQ_PACK` in file order, one column each,
/// which is one decode token's `NqLinear` work without the engine around it.
#[test]
#[ignore = "microbenchmark: set APEIRON_NQ_PACK and run --ignored --nocapture nq_token_rate"]
fn nq_token_rate() {
    use std::collections::HashMap;
    use std::hint::black_box;
    use std::time::Instant;
    let Ok(path) = std::env::var("APEIRON_NQ_PACK") else {
        return;
    };
    let pack = crate::format::nq::open(&path).expect("pack");
    let mut terms = 0u128;
    let mut lins = Vec::with_capacity(pack.linears.len());
    for p in pack.linears {
        terms += (p.rank * (p.out + p.inn)) as u128;
        lins.push(NqLinear::from_packed(p).expect("linear"));
    }
    let mut xs: HashMap<usize, Vec<i64>> = HashMap::new();
    for lin in &lins {
        xs.entry(lin.inn()).or_insert_with(|| {
            (0..lin.inn())
                .map(|i| (((i * 37) % 2001) as i64 - 1000) << 20)
                .collect()
        });
    }
    let width = crate::engine::chart::pool::Pool::global().width();
    for _ in 0..4 {
        let t = Instant::now();
        for lin in &lins {
            let y = lin.project_q8(&xs[&lin.inn()]).expect("project");
            black_box(y[0]);
        }
        let secs = t.elapsed().as_secs_f64();
        println!(
            "threads={width} token pass {:.3} ms ({:.1} Gterm/s, {:.3} Gterm)",
            secs * 1e3,
            terms as f64 / secs / 1e9,
            terms as f64 / 1e9
        );
    }
}

/// Real-pack probe (ignored): the layer-0 `q`, `k`, `gate`, `down` linears from `APEIRON_NQ_PACK`.
#[test]
#[ignore = "microbenchmark: set APEIRON_NQ_PACK and run --ignored --nocapture nq_real_pack_rate"]
fn nq_real_pack_rate() {
    use std::hint::black_box;
    use std::time::Instant;
    let Ok(path) = std::env::var("APEIRON_NQ_PACK") else {
        return;
    };
    let pack = crate::format::nq::open(&path).expect("pack");
    let width = crate::engine::chart::pool::Pool::global().width();
    for kind in [0usize, 1, 4, 6] {
        let Some(p) = pack
            .linears
            .iter()
            .find(|l| l.layer == 0 && l.kind == kind)
            .cloned()
        else {
            continue;
        };
        let (out, inn, rank) = (p.out, p.inn, p.rank);
        let lin = NqLinear::from_packed(p).expect("linear");
        let x: Vec<i64> = (0..inn)
            .map(|i| (((i * 37) % 2001) as i64 - 1000) << 20)
            .collect();
        let _ = lin.project_q8(&x).expect("warm");
        for _ in 0..3 {
            let t = Instant::now();
            let y = lin.project_q8(&x).expect("project");
            let secs = t.elapsed().as_secs_f64();
            println!(
                "kind={kind} {out}x{inn} rank={rank} threads={width}: {:.3} ms ({:.1} Gterm/s)",
                secs * 1e3,
                (rank * (out + inn)) as f64 / secs / 1e9
            );
            black_box(y);
        }
    }
}

/// Projection-rate probe (ignored): one gate-sized linear end to end against its two serial
/// prologues, so the fold and the reader build are separate readings.
#[test]
#[ignore = "microbenchmark: run with --ignored --nocapture nq_projection_rate"]
fn nq_projection_rate() {
    use std::hint::black_box;
    use std::time::Instant;
    let (out, inn, rank) = (12288usize, 4096usize, 3040usize);
    let p = packed_dense_seeded(out, inn, rank, 7);
    let lin = NqLinear::from_packed(p).expect("linear");
    let x: Vec<i64> = (0..inn)
        .map(|i| (((i * 37) % 2001) as i64 - 1000) << 20)
        .collect();
    let width = crate::engine::chart::pool::Pool::global().width();
    let _ = lin.project_q8(&x).expect("warm");
    for _ in 0..3 {
        let t = Instant::now();
        let y = lin.project_q8(&x).expect("project");
        println!(
            "threads={width} project_q8 {:.3} ms ({:.1} Gterm/s)",
            t.elapsed().as_secs_f64() * 1e3,
            (rank * (out + inn)) as f64 / t.elapsed().as_secs_f64() / 1e9
        );
        black_box(y);
    }
    let t = Instant::now();
    let q = nq_act(&x).expect("act");
    println!("nq_act inn {:.4} ms", t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    let terms = CodeTerms::with_lut(&q).expect("terms");
    println!("with_lut inn {:.4} ms", t.elapsed().as_secs_f64() * 1e3);
    black_box(terms);
    let z: Vec<i64> = (0..rank)
        .map(|i| (((i * 53) % 1001) as i64 - 500) << 20)
        .collect();
    let t = Instant::now();
    let qz = nq_act(&z).expect("act z");
    println!("nq_act rank {:.4} ms", t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    let terms = CodeTerms::with_lut(&qz).expect("terms z");
    println!("with_lut rank {:.4} ms", t.elapsed().as_secs_f64() * 1e3);
    black_box(terms);
}

/// Kernel-rate probe (ignored): the 32-row and 64-row LUT folds on a gate-sized plane and on a
/// hot plane that fits L1, so the instruction rate and the memory rate are separate readings.
#[test]
#[ignore = "microbenchmark: run with --ignored --nocapture lut_kernel_rate"]
fn lut_kernel_rate() {
    use std::hint::black_box;
    use std::time::Instant;
    let rank = 3040usize;
    let blocks = rank.div_ceil(32);
    let codes: Vec<i8> = (0..rank)
        .map(|i| ((i * 37 % 255) as i32 - 127) as i8)
        .collect();
    let scales = vec![1i64 << 20; blocks];
    let q = QuantAct::from_parts(scales, codes);
    let terms = CodeTerms::with_lut(&q).expect("admitted");
    assert!(terms.vector && terms.lut.is_some());
    for (label, out, reps) in [("hot", 256usize, 400usize), ("gate", 12288, 4)] {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let words: Vec<u32> = (0..out * blocks).map(|_| next_u32(&mut seed)).collect();
        let plane = RepackedPlane::from_words(&words, out, blocks, blocks);
        let mut acc = 0i64;
        for pair in [false, true] {
            let mut out32 = [0i64; NQ_LUT_ROWS];
            let mut out64 = [0i64; 2 * NQ_LUT_ROWS];
            let t = Instant::now();
            for _ in 0..reps {
                if pair {
                    let mut p = 0;
                    while p < out / (2 * NQ_LUT_ROWS) {
                        let panels = plane.panel_pair(p).expect("pair");
                        assert!(terms.selected_repacked_64(panels, rank, &mut out64));
                        acc += out64[0];
                        p += 1;
                    }
                } else {
                    let mut p = 0;
                    while p < out / NQ_LUT_ROWS {
                        let panel = plane.panel(p).expect("panel");
                        assert!(terms.selected_repacked_32(panel, rank, &mut out32));
                        acc += out32[0];
                        p += 1;
                    }
                }
            }
            let secs = t.elapsed().as_secs_f64();
            let done = (out * rank) as f64 * reps as f64;
            println!(
                "{label} {}: {:.3} ms/pass {:.1} Gterm/s {:.2} term/cycle",
                if pair { "64" } else { "32" },
                secs * 1e3 / reps as f64,
                done / secs / 1e9,
                done / secs / 2.4e9
            );
        }
        black_box(acc);
    }
}
