//! The parabolic stream as a container: `stream_bench [--keys 64,512,4096] [--pairs 2e6] [--reps 3]
//! [--stride 1] [--random]`.
//!
//! Four arms over the same keys `0, stride, 2·stride, …`, each doing one [`Parabolic::push`] and
//! one [`Parabolic::read`] per operation:
//!
//! | arm | address | what it is |
//! |---|---|---|
//! | `cell` | `states[key·stride]` | the cell stream alone: a dense `Vec<Parabolic>`, no key lookup |
//! | `table` | [`Streams::push_read`] | the hashtrinity index: one `key -> slot` probe per op |
//! | `2probe` | [`Streams::push`] + [`Streams::read`] | the same index with one probe per call |
//! | `scan` | `Vec<(u64, Parabolic)>` | the naive alternative: a linear key search |
//!
//! The `cell` arm is the lower bound for a key you can address directly, so `table/cell` is the
//! price of the index and `scan/cell` is what a scan costs instead. `--stride 1` is the finite
//! automaton's dense state ids; a larger stride is a sparse key space, where the direct array grows
//! with the highest key (`keys·stride` states) while the table grows with the key count. At stride
//! 1 the keys `0..keys` sit below the table's capacity and address directly (`home == coord`); a
//! larger stride and an opaque key pay the home fold.
//!
//! `--random` addresses the keys in a pseudo-random order, which is how a finite automaton visits
//! states; the default walks them in order, which lets the hardware prefetcher hide the direct
//! array's footprint. Read the two side by side: the ordered walk is the best case for `cell`, the
//! random walk is the honest one.
//!
//! The scan runs `pairs / (keys / 64)` pairs so its quadratic total stays inside a second; every
//! row is normalized to ns per push+read pair, and every arm runs `--reps` times so the spread is
//! visible. A difference inside the spread is not a difference.
use std::time::Instant;

use apeiron::stream::Parabolic;
use apeiron::streams::Streams;

/// One operation: the token `(k, v, q)` and the key index it addresses.
type Token = (i64, i64, i64, u32);

/// The xorshift state, one full 64-bit draw.
fn draw(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// A deterministic `i64` in `-128..128`; distinct per call so the loop body cannot fold.
fn next(seed: &mut u64) -> i64 {
    let byte = u32::try_from((draw(seed) >> 33) & 0xff).expect("masked to eight bits");
    i64::from(byte) - 128
}

/// The shared token stream: `(k, v, q, key index)` per operation, generated outside the timed
/// region. Ordered walks the keys in order; random draws each key from the same xorshift stream.
fn tokens(pairs: usize, keys: usize, random: bool) -> Vec<Token> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let modulus = keys as u64;
    let mut out = Vec::with_capacity(pairs);
    for at in 0..pairs {
        let k = next(&mut seed);
        let v = next(&mut seed);
        let q = next(&mut seed);
        let key = if random {
            draw(&mut seed) % modulus
        } else {
            (at as u64) % modulus
        };
        out.push((k, v, q, u32::try_from(key).expect("key index below 2^32")));
    }
    out
}

/// One push and one read per token at `key·stride`.
fn run_cell(states: &mut [Parabolic], tokens: &[Token], stride: usize) -> i128 {
    let mut sink = 0i128;
    for &(k, v, q, key) in tokens {
        let slot = key as usize * stride;
        if states[slot].push(k, v).is_some() {
            if let Some((num, den)) = states[slot].read(q) {
                sink += i128::from(num) ^ i128::from(den);
            }
        }
    }
    sink
}

fn run_table(streams: &mut Streams, tokens: &[Token], stride: u64) -> i128 {
    let mut sink = 0i128;
    for &(k, v, q, key) in tokens {
        let word = u64::from(key) * stride;
        if let Some((num, den)) = streams.push_read(word, k, v, q) {
            sink += i128::from(num) ^ i128::from(den);
        }
    }
    sink
}

fn run_table_two(streams: &mut Streams, tokens: &[Token], stride: u64) -> i128 {
    let mut sink = 0i128;
    for &(k, v, q, key) in tokens {
        let word = u64::from(key) * stride;
        if streams.push(word, k, v).is_some() {
            if let Some((num, den)) = streams.read(word, q) {
                sink += i128::from(num) ^ i128::from(den);
            }
        }
    }
    sink
}

fn run_scan(scan: &mut [(u64, Parabolic)], tokens: &[Token], stride: u64) -> i128 {
    let mut sink = 0i128;
    for &(k, v, q, key) in tokens {
        let want = u64::from(key) * stride;
        let at = scan
            .iter()
            .position(|(seen, _)| *seen == want)
            .expect("every key is present");
        if scan[at].1.push(k, v).is_some() {
            if let Some((num, den)) = scan[at].1.read(q) {
                sink += i128::from(num) ^ i128::from(den);
            }
        }
    }
    sink
}

/// The mean, minimum and maximum ns/op over `reps` timed runs of `f`.
#[allow(
    clippy::cast_precision_loss,
    reason = "measurement harness: pair counts are far below 2^53 and the quotient is display only"
)]
fn measure(pairs: usize, reps: usize, mut f: impl FnMut() -> i128) -> (f64, f64, f64) {
    let mut best = f64::INFINITY;
    let mut worst = 0.0f64;
    let mut sum = 0.0f64;
    for _ in 0..reps {
        let start = Instant::now();
        let sink = f();
        let elapsed = start.elapsed().as_secs_f64();
        std::hint::black_box(sink);
        let ns = elapsed * 1e9 / pairs as f64;
        best = best.min(ns);
        worst = worst.max(ns);
        sum += ns;
    }
    (sum / reps as f64, best, worst)
}

fn parse_keys(arg: &str) -> Result<Vec<usize>, String> {
    arg.split(',')
        .map(|part| part.parse::<usize>().map_err(|e| format!("{part}: {e}")))
        .collect()
}

/// One row: the four arms over `keys` addresses spaced `stride` apart.
#[allow(
    clippy::cast_precision_loss,
    reason = "measurement harness: the ratio of two timed means is display only"
)]
fn row(
    keys: usize,
    stride: usize,
    random: bool,
    pairs: usize,
    reps: usize,
) -> Result<String, String> {
    let total_states = keys
        .checked_mul(stride)
        .ok_or("keys * stride overflows usize")?;
    if total_states > 1 << 22 {
        return Err(format!(
            "keys * stride = {total_states} states exceeds the 2^22-state harness bound"
        ));
    }
    let stride64 = stride as u64;
    let mut states = vec![Parabolic::ZERO; total_states];
    let mut table = Streams::with_capacity(keys);
    let mut two = Streams::with_capacity(keys);
    let mut linear: Vec<(u64, Parabolic)> = (0..keys)
        .map(|at| ((at as u64) * stride64, Parabolic::ZERO))
        .collect();

    // Warm every arm over the same tokens, so the first dispatch and the first growth of each
    // allocation are outside the timed region. The first pass is ordered and covers every key
    // (a random pass of `keys` draws leaves about a third of them for the timed region); the
    // second runs the row's own addressing order.
    let warm = tokens(keys.min(pairs), keys, false);
    run_cell(&mut states, &warm, stride);
    run_table(&mut table, &warm, stride64);
    run_table_two(&mut two, &warm, stride64);
    run_scan(&mut linear, &warm, stride64);
    let warm = tokens(keys.min(pairs), keys, random);
    run_cell(&mut states, &warm, stride);
    run_table(&mut table, &warm, stride64);
    run_table_two(&mut two, &warm, stride64);
    run_scan(&mut linear, &warm, stride64);

    let full = tokens(pairs, keys, random);
    let scan_pairs = (pairs / (keys / 64).max(1)).max(1);
    let short = tokens(scan_pairs, keys, random);

    let cell = measure(pairs, reps, || run_cell(&mut states, &full, stride));
    let tab = measure(pairs, reps, || run_table(&mut table, &full, stride64));
    let tw = measure(pairs, reps, || run_table_two(&mut two, &full, stride64));
    let sc = measure(scan_pairs, reps, || run_scan(&mut linear, &short, stride64));

    Ok(format!(
        "{keys:>6} {stride:>6} {:>5} {:>10} {:>10} {:>7.3} [{:.3},{:.3}] {:>7.3} [{:.3},{:.3}] {:>7.3} [{:.3},{:.3}] {:>7.3} [{:.3},{:.3}] {:>11.2} {:>11.2} {:>11.1}",
        if random { "rand" } else { "seq" },
        full.len(),
        scan_pairs,
        cell.0,
        cell.1,
        cell.2,
        tab.0,
        tab.1,
        tab.2,
        tw.0,
        tw.1,
        tw.2,
        sc.0,
        sc.1,
        sc.2,
        tab.0 / cell.0,
        tw.0 / cell.0,
        sc.0 / cell.0,
    ))
}

fn main() -> Result<(), String> {
    let mut sizes = vec![64usize, 512, 4096];
    let mut pairs = 2_000_000usize;
    let mut reps = 3usize;
    let mut stride = 1usize;
    let mut random = false;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--keys" => sizes = parse_keys(&args.next().ok_or("--keys value")?)?,
            "--pairs" => {
                pairs = args
                    .next()
                    .ok_or("--pairs value")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
            }
            "--reps" => {
                reps = args
                    .next()
                    .ok_or("--reps value")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
            }
            "--stride" => {
                stride = args
                    .next()
                    .ok_or("--stride value")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
            }
            "--random" => random = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if sizes.contains(&0) || pairs == 0 || reps == 0 || stride == 0 {
        return Err("--keys, --pairs, --reps and --stride must be positive".into());
    }
    println!(
        "{:>6} {:>6} {:>5} {:>10} {:>10} {:>16} {:>16} {:>16} {:>16} {:>11} {:>11} {:>11}",
        "keys",
        "stride",
        "order",
        "pairs",
        "scan pairs",
        "cell ns/op",
        "table ns/op",
        "2probe ns/op",
        "scan ns/op",
        "table/cell",
        "2probe/cell",
        "scan/cell"
    );
    println!(
        "each ns/op cell is the mean [min,max] over --reps runs; one op is one push + one read"
    );
    for &keys in &sizes {
        println!("{}", row(keys, stride, random, pairs, reps)?);
    }
    Ok(())
}
