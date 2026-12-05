//! The Gram stream in isolation: `stream_gram --file <path> [--reps 3]`.
//!
//! Accumulates the six lanes over adjacent byte pairs `(k, v) = (bytes[i], bytes[i + 1])`, solves
//! the scalar readout `v ≈ a·k + b` once from the normal equations, and prints the accumulation
//! wall, the read wall, the exact weights, and the in-sample `R²`. This is a wall and exactness
//! harness for the accumulator; it is not a language model and it makes no bits/token claim.
//!
//! The file is read once and reused for every rep, so the timed loop is the accumulation, not the
//! page cache. Each rep starts from `Gram::ZERO`.

#![allow(
    clippy::cast_precision_loss,
    reason = "the printed wall, weights and R² are diagnostics; the exact read is `a_num` over \
              `det`, and every count here is far below 2^53"
)]

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

use apeiron::stream::Gram;

struct Args {
    file: String,
    reps: usize,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut a = Args {
        file: String::new(),
        reps: 3,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--file" => a.file = val()?,
            "--reps" => a.reps = val()?.parse()?,
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if a.file.is_empty() {
        return Err("--file is required".into());
    }
    if a.reps == 0 {
        return Err("--reps must be positive".into());
    }
    Ok(a)
}

fn main() -> Result<(), Box<dyn Error>> {
    let a = parse_args()?;
    let bytes = std::fs::read(&a.file)?;
    if bytes.len() < 2 {
        return Err("the file needs at least two bytes".into());
    }

    println!("file {}: {} bytes, {} reps", a.file, bytes.len(), a.reps);
    let mut push_ms = Vec::with_capacity(a.reps);
    let mut read_ns = Vec::with_capacity(a.reps);
    for rep in 0..a.reps {
        let t0 = Instant::now();
        let mut g = Gram::ZERO;
        for pair in bytes.windows(2) {
            g.push(i64::from(pair[0]), i64::from(pair[1]))
                .expect("byte values and file lengths are inside the i128 domain");
        }
        let push = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let w = g.read().ok_or("the byte design is singular")?;
        let read = t1.elapsed().as_secs_f64() * 1e9;
        black_box(w);

        let n = g.n as f64;
        let sk = g.sk as f64;
        let sv = g.sv as f64;
        let skk = g.skk as f64;
        let skv = g.skv as f64;
        let svv = g.svv as f64;
        let slope = w.a();
        let intercept = w.b();
        let ss_tot = svv - sv * sv / n;
        let ss_res = svv - 2.0 * slope * skv - 2.0 * intercept * sv
            + slope * slope * skk
            + 2.0 * slope * intercept * sk
            + intercept * intercept * n;
        let r2 = if ss_tot > 0.0 {
            1.0 - ss_res.max(0.0) / ss_tot
        } else {
            0.0
        };
        println!(
            "rep {rep}: n {} push {push:.3} ms read {read:.1} ns a_num {} b_num {} det {} \
             a {slope:.6} b {intercept:.6} r2 {r2:.6}",
            g.n, w.a_num, w.b_num, w.det
        );
        push_ms.push(push);
        read_ns.push(read);
    }
    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    let spread = |xs: &[f64]| {
        let lo = xs.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo, hi)
    };
    let (plo, phi) = spread(&push_ms);
    let (rlo, rhi) = spread(&read_ns);
    println!(
        "mean push {:.3} ms [{plo:.3}, {phi:.3}], read {:.1} ns [{rlo:.1}, {rhi:.1}]",
        mean(&push_ms),
        mean(&read_ns)
    );
    Ok(())
}
