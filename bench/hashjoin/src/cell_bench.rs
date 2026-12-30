//! `cell-bench` -- the raw algebra of `R[x]/(x^2 - sigma)`, measured away from the table.
//!
//! # Why this is a separate measurement
//!
//! The brief separates the raw algebra from the end-to-end table performance: a table's cost per
//! key can be paid in coordinate arithmetic, in group probing, in allocation, or in the
//! algebra, and only a measurement of each part alone says which.
//!
//! This binary measures the algebra alone: one `Cell` operation per iteration over an array
//! large enough to stay in the first-level cache, so the number is the operation's own cost and
//! not a memory-bandwidth reading. The baselines are the same shape over `i64` and over `f64`,
//! so the algebra's price is stated against the arithmetic it replaces.
//!
//! # What the table does with it
//!
//! The flat/spill table's word path does not multiply cells on the probe: `Home::address`
//! (`src/map/table.rs`) derives the placement with `crate::map::coord::spread`, a `u64` mix, and
//! the certified coordinate is a `u32` word. The algebra is therefore not the table's bound, and
//! this measurement says what the algebra costs when it is used at all.
//!
//! # Usage
//!
//! ```text
//! cell-bench [--reps R]
//! ```

use apeiron::cell::{Cell, Sigma};
use std::hint::black_box;
use std::time::Instant;

/// The working-set length: enough to keep the arrays in cache and small enough to stay cheap.
const N: usize = 1024;

/// SplitMix64: the generator the harness draws its operands from.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A working set of cells.
fn cells(seed: u64) -> Vec<Cell<i64>> {
    let mut state = seed;
    let mut out = Vec::with_capacity(N);
    for _ in 0..N {
        let a = (splitmix64(&mut state) as i64) >> 12;
        let b = (splitmix64(&mut state) as i64) >> 12;
        out.push(Cell::of(a, b));
    }
    out
}

/// The cost of one `Cell` multiplication, in nanoseconds per operation.
fn bench_cell_mul(sigma: Sigma, a: &[Cell<i64>], b: &[Cell<i64>], reps: usize) -> f64 {
    let mut acc = Cell::zero();
    let start = Instant::now();
    for _ in 0..reps {
        for index in 0..a.len() {
            acc = acc.add(a[index].mul(sigma, b[index]));
        }
    }
    let ns = start.elapsed().as_secs_f64() * 1e9;
    black_box(acc);
    ns / (reps * a.len()) as f64
}

/// The cost of one `Cell` addition, in nanoseconds per operation.
fn bench_cell_add(a: &[Cell<i64>], b: &[Cell<i64>], reps: usize) -> f64 {
    let mut acc = Cell::zero();
    let start = Instant::now();
    for _ in 0..reps {
        for index in 0..a.len() {
            acc = acc.add(a[index].add(b[index]));
        }
    }
    let ns = start.elapsed().as_secs_f64() * 1e9;
    black_box(acc);
    ns / (reps * a.len()) as f64
}

/// The cost of one `Cell` norm form, in nanoseconds per operation.
fn bench_cell_norm_form(a: &[Cell<i64>], reps: usize) -> f64 {
    let mut acc = 0i64;
    let start = Instant::now();
    for _ in 0..reps {
        for index in 0..a.len() {
            acc = acc.wrapping_add(a[index].norm_form(Sigma::Hyperbolic));
        }
    }
    let ns = start.elapsed().as_secs_f64() * 1e9;
    black_box(acc);
    ns / (reps * a.len()) as f64
}

/// The cost of one `i64` multiplication, in nanoseconds per operation.
fn bench_i64_mul(a: &[i64], b: &[i64], reps: usize) -> f64 {
    let mut acc = 0i64;
    let start = Instant::now();
    for _ in 0..reps {
        for index in 0..a.len() {
            acc = acc.wrapping_add(a[index].wrapping_mul(b[index]));
        }
    }
    let ns = start.elapsed().as_secs_f64() * 1e9;
    black_box(acc);
    ns / (reps * a.len()) as f64
}

/// The cost of one `f64` multiplication, in nanoseconds per operation.
fn bench_f64_mul(a: &[f64], b: &[f64], reps: usize) -> f64 {
    let mut acc = 0.0f64;
    let start = Instant::now();
    for _ in 0..reps {
        for index in 0..a.len() {
            acc += a[index] * b[index];
        }
    }
    let ns = start.elapsed().as_secs_f64() * 1e9;
    black_box(acc);
    ns / (reps * a.len()) as f64
}

/// One measurement on stdout.
fn report(op: &str, ns_per_op: f64, ops: usize) {
    println!(
        "{{\"op\":\"{}\",\"ns_per_op\":{:.4},\"ops\":{}}}",
        op, ns_per_op, ops
    );
}

fn main() {
    let mut reps = 200_000usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--reps" => {
                let value = args.next().unwrap_or_default();
                match value.parse() {
                    Ok(parsed) => reps = parsed,
                    Err(_) => {
                        eprintln!("cell-bench: --reps wants a count");
                        std::process::exit(2);
                    }
                }
            }
            other => {
                eprintln!("cell-bench: unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    let a = cells(1);
    let b = cells(2);
    let a_i64: Vec<i64> = a.iter().map(|cell| cell.a).collect();
    let b_i64: Vec<i64> = b.iter().map(|cell| cell.b).collect();
    let a_f64: Vec<f64> = a_i64.iter().map(|&value| value as f64).collect();
    let b_f64: Vec<f64> = b_i64.iter().map(|&value| value as f64).collect();
    let ops = reps * N;

    // A warm-up pass, so the first reported number is not the page-in of the working set.
    let _ = bench_cell_mul(Sigma::Hyperbolic, &a, &b, 1);
    let _ = bench_i64_mul(&a_i64, &b_i64, 1);
    let _ = bench_f64_mul(&a_f64, &b_f64, 1);

    report(
        "cell_mul_elliptic",
        bench_cell_mul(Sigma::Elliptic, &a, &b, reps),
        ops,
    );
    report(
        "cell_mul_parabolic",
        bench_cell_mul(Sigma::Parabolic, &a, &b, reps),
        ops,
    );
    report(
        "cell_mul_hyperbolic",
        bench_cell_mul(Sigma::Hyperbolic, &a, &b, reps),
        ops,
    );
    report("cell_add", bench_cell_add(&a, &b, reps), ops);
    report(
        "cell_norm_form_hyperbolic",
        bench_cell_norm_form(&a, reps),
        ops,
    );
    report("i64_mul", bench_i64_mul(&a_i64, &b_i64, reps), ops);
    report("f64_mul", bench_f64_mul(&a_f64, &b_f64, reps), ops);
}
