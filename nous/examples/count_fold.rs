//! The order-`k` count fold on a byte corpus: fit, score frozen and streaming, and sample.
//!
//! ```sh
//! cargo run --release --example count_fold -- \
//!   --file ~/data/climbmix/train.bin --val ~/data/climbmix/val.bin --order 5
//! ```
//!
//! The score skips the first `order - 1` bytes after every NUL document boundary, so every scored
//! position has a full context. The streaming arm reads, then folds the scored byte; the frozen arm
//! reads, then only advances its context.
//!
//! `--cell-bits` adds a second, shorter fold whose longest level is partitioned by a rolling
//! `SimHash` of the last `--window` bytes, delayed by `--lag` so the sketch ends where the shorter
//! fold's context begins. The read is the mixture
//! `p = (1 - lambda) * p_main + lambda * p_cell`; the harness reports the bits at every `lambda` in
//! one val pass, so the curve is measured, not assumed. A disjoint train slice (`--tune-bytes`,
//! starting at `--train-bytes`) selects `lambda` when it is present.

#![allow(
    clippy::cast_precision_loss,
    reason = "the walls and bits are diagnostics over counts far below 2^53; the read is f64"
)]

use nous::count_fold::CountFold;
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::time::Instant;

const CHUNK: usize = 4 << 20;
const LAMBDAS: [f64; 8] = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0];

struct Args {
    file: String,
    val: String,
    order: usize,
    train_bytes: u64,
    score_bytes: u64,
    sample: usize,
    temperature: f64,
    prompt: String,
    cell_bits: u32,
    soft_order: usize,
    window: usize,
    lag: usize,
    tune_bytes: u64,
    shuffle: bool,
    cmi: bool,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        file: String::new(),
        val: String::new(),
        order: 5,
        train_bytes: 0,
        score_bytes: 0,
        sample: 512,
        temperature: 0.8,
        prompt: "The ".into(),
        cell_bits: 0,
        soft_order: 4,
        window: 256,
        lag: 4,
        tune_bytes: 0,
        shuffle: false,
        cmi: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--file" => args.file = value()?,
            "--val" => args.val = value()?,
            "--order" => args.order = value()?.parse()?,
            "--train-bytes" => args.train_bytes = value()?.parse()?,
            "--score-bytes" => args.score_bytes = value()?.parse()?,
            "--sample" => args.sample = value()?.parse()?,
            "--temperature" => args.temperature = value()?.parse()?,
            "--prompt" => args.prompt = value()?,
            "--cell-bits" => args.cell_bits = value()?.parse()?,
            "--soft-order" => args.soft_order = value()?.parse()?,
            "--window" => args.window = value()?.parse()?,
            "--lag" => args.lag = value()?.parse()?,
            "--tune-bytes" => args.tune_bytes = value()?.parse()?,
            "--shuffle" => args.shuffle = true,
            "--cmi" => args.cmi = true,
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if args.file.is_empty() || args.val.is_empty() {
        return Err("--file and --val are required".into());
    }
    if args.cell_bits > 0 {
        if args.cell_bits > 8 {
            return Err("--cell-bits must be at most 8".into());
        }
        if args.soft_order >= args.order {
            return Err("--soft-order must be shorter than --order".into());
        }
        if args.window < 3 || args.lag < 1 || args.lag > args.window {
            return Err("--window must be at least 3 and --lag in 1..=window".into());
        }
    }
    Ok(args)
}

/// A rolling `SimHash` over the byte 3-grams of the last `window` bytes, delayed by `lag`.
///
/// At the read for position `t` the window is `[t - lag - window, t - lag)`: the sketch ends
/// exactly where a `lag - 1`-byte context begins, so the two features are disjoint. The bit `b` of
/// the cell is set when the majority of the window's 3-gram hashes have bit `b` set (Charikar's
/// `SimHash`). `bits` is at most 8, so the counters fit `i32` for any window below 2^31.
struct RollingSketch {
    bits: u32,
    window: usize,
    lag: usize,
    acc: [i32; 64],
    ring: Vec<u8>,
    head: usize,
    len: usize,
    delay: Vec<u8>,
    cell: u64,
}

impl RollingSketch {
    fn new(bits: u32, window: usize, lag: usize) -> Option<Self> {
        if bits == 0 || bits > 8 || window < 3 || lag < 1 || lag > window {
            return None;
        }
        Some(Self {
            bits,
            window,
            lag,
            acc: [0; 64],
            ring: vec![0; window],
            head: 0,
            len: 0,
            delay: Vec::with_capacity(lag),
            cell: 0,
        })
    }

    fn reset(&mut self) {
        self.acc = [0; 64];
        self.head = 0;
        self.len = 0;
        self.delay.clear();
        self.cell = 0;
    }

    fn oldest(&self, index: usize) -> u8 {
        self.ring[(self.head + index) % self.window]
    }

    /// Fold one byte into the delay and return the cell for it.
    fn push(&mut self, byte: u8) -> u64 {
        if self.delay.len() == self.lag {
            let entering = self.delay.remove(0);
            self.enter(entering);
        }
        self.delay.push(byte);
        self.cell = self.cell_of_acc();
        self.cell
    }

    fn enter(&mut self, byte: u8) {
        if self.len == self.window {
            let removed = hash3(self.oldest(0), self.oldest(1), self.oldest(2));
            self.sub(removed);
            self.head = (self.head + 1) % self.window;
            self.len -= 1;
        }
        if self.len >= 2 {
            let added = hash3(self.oldest(self.len - 2), self.oldest(self.len - 1), byte);
            self.add(added);
        }
        let tail = (self.head + self.len) % self.window;
        self.ring[tail] = byte;
        self.len += 1;
    }

    fn add(&mut self, hash: u64) {
        for bit in 0..self.bits as usize {
            self.acc[bit] += if (hash >> bit) & 1 == 1 { 1 } else { -1 };
        }
    }

    fn sub(&mut self, hash: u64) {
        for bit in 0..self.bits as usize {
            self.acc[bit] -= if (hash >> bit) & 1 == 1 { 1 } else { -1 };
        }
    }

    fn cell_of_acc(&self) -> u64 {
        let mut cell = 0u64;
        for (bit, &acc) in self.acc.iter().take(self.bits as usize).enumerate() {
            if acc > 0 {
                cell |= 1 << bit;
            }
        }
        cell
    }
}

/// FNV-1a over three bytes, then a 64-bit finalizer; the sketch needs spread, not cryptography.
fn hash3(a: u8, b: u8, c: u8) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in [a, b, c] {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^ (hash >> 33)
}

/// Fold `bytes` into both models. The main fold and the cell fold see the same symbols; the cell
/// fold's longest level sees the rolling cell.
fn fit(
    fold: &mut CountFold,
    soft: &mut Option<CountFold>,
    sketch: &mut Option<RollingSketch>,
    path: &str,
    limit: u64,
    cells: &mut [u64],
) -> Result<u64, Box<dyn Error>> {
    let mut reader = BufReader::with_capacity(CHUNK, File::open(path)?);
    let mut buffer = vec![0u8; CHUNK];
    let mut bytes = 0u64;
    'outer: loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        for &byte in &buffer[..read] {
            if byte == 0 {
                fold.reset();
                if let Some(soft) = soft {
                    soft.reset();
                }
                if let Some(sketch) = sketch {
                    sketch.reset();
                }
            } else {
                if let Some(sketch) = sketch {
                    let cell = sketch.push(byte);
                    cells[usize::try_from(cell).expect("a cell index fits usize")] += 1;
                    if let Some(soft) = soft {
                        soft.set_cell(cell).expect("cell fits the configured bits");
                    }
                }
                fold.push(byte).expect("symbol is in the byte alphabet");
                if let Some(soft) = soft {
                    soft.push(byte).expect("symbol is in the byte alphabet");
                }
            }
            bytes += 1;
            if limit > 0 && bytes >= limit {
                break 'outer;
            }
        }
    }
    Ok(bytes)
}

struct Score {
    bits: Vec<f64>,
    scored: u64,
    wall: f64,
    /// Per-depth total bits: `ladder[d]` sums `-log2` of the read that stops at depth `d`.
    ladder: Vec<f64>,
    /// Per-depth `sum(b_d - b_{d+1})`: the information the next context byte carries.
    delta: Vec<f64>,
    /// Per-depth `sum((b_d - b_{d+1})^2)`, for the paired standard error.
    delta_sq: Vec<f64>,
}

/// Print the per-depth conditional ladder and each added context byte's information.
///
/// `I(next byte; byte_{t-d-1} | suffix_d) = H_d - H_{d+1}` holds in expectation; the `delta` column
/// is its paired estimate and `se` is the standard error of that estimate over positions.
fn print_ladder(name: &str, score: &Score) {
    let n = score.scored as f64;
    println!("{name} conditional ladder over {n} positions:");
    for d in 0..score.delta.len() {
        let h0 = score.ladder[d] / n;
        let h1 = score.ladder[d + 1] / n;
        let mean = score.delta[d] / n;
        let var = if score.scored > 1 {
            ((score.delta_sq[d] - n * mean * mean) / (n - 1.0)).max(0.0)
        } else {
            0.0
        };
        let se = (var / n).sqrt();
        println!(
            "  depth {d} -> {}: H {h0:.4} -> {h1:.4} bits/B, CMI {mean:.4} +/- {se:.4}",
            d + 1
        );
    }
}

/// Score `path` before folding each byte (`update`) or without folding it (`frozen`).
///
/// `bits[i]` is the total for `LAMBDAS[i]`. The cell fold is read only when it is present; with no
/// cell fold the vector has one entry, the main fold. `shuffle` draws the cell from the training
/// cell histogram instead of the sketch, the control that keeps the cell marginal and breaks its
/// association with the text. `cmi` also accumulates the per-depth ladder and its paired deltas.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn score(
    fold: &mut CountFold,
    soft: &mut Option<CountFold>,
    sketch: &mut Option<RollingSketch>,
    path: &str,
    offset: u64,
    limit: u64,
    update: bool,
    shuffle: bool,
    cells: &[u64],
    cmi: bool,
) -> Result<Score, Box<dyn Error>> {
    fold.reset();
    if let Some(soft) = soft {
        soft.reset();
    }
    if let Some(sketch) = sketch {
        sketch.reset();
    }
    let lambdas: Vec<f64> = if soft.is_some() {
        LAMBDAS.to_vec()
    } else {
        vec![0.0]
    };
    let mut bits = vec![0.0f64; lambdas.len()];
    let mut ladder = vec![0.0f64; fold.order()];
    let mut delta = vec![0.0f64; fold.order().saturating_sub(1)];
    let mut delta_sq = vec![0.0f64; fold.order().saturating_sub(1)];
    let mut reader = BufReader::with_capacity(CHUNK, File::open(path)?);
    if offset > 0 {
        reader.seek(SeekFrom::Start(offset))?;
        // Start at a document boundary: the offset may land inside a document.
        let mut one = [0u8; 1];
        loop {
            if reader.read(&mut one)? == 0 {
                break;
            }
            if one[0] == 0 {
                break;
            }
        }
    }
    let mut buffer = vec![0u8; CHUNK];
    let mut scored = 0u64;
    let mut read_bytes = 0u64;
    let full = fold.order() - 1;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let start = Instant::now();
    'outer: loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        for &byte in &buffer[..read] {
            if byte == 0 {
                fold.reset();
                if let Some(soft) = soft {
                    soft.reset();
                }
                if let Some(sketch) = sketch {
                    sketch.reset();
                }
            } else {
                if let Some(sketch) = sketch {
                    let observed = sketch.push(byte);
                    let cell = if shuffle {
                        sample_cell(cells, &mut rng)
                    } else {
                        observed
                    };
                    if let Some(soft) = soft {
                        soft.set_cell(cell).expect("cell fits the configured bits");
                    }
                }
                if fold.context_len() == full {
                    let p_fold = fold.read(byte).expect("symbol is in the alphabet");
                    if cmi {
                        let read = fold.ladder(byte).expect("symbol is in the alphabet");
                        for d in 0..=full {
                            ladder[d] -= read[d].max(f64::MIN_POSITIVE).log2();
                        }
                        for d in 0..full {
                            let lo = read[d].max(f64::MIN_POSITIVE).ln();
                            let hi = read[d + 1].max(f64::MIN_POSITIVE).ln();
                            let step = (hi - lo) / std::f64::consts::LN_2;
                            delta[d] += step;
                            delta_sq[d] += step * step;
                        }
                    }
                    if let Some(soft) = soft {
                        let p_soft = soft.read(byte).expect("symbol is in the alphabet");
                        for (lambda, total) in lambdas.iter().zip(bits.iter_mut()) {
                            let p = (1.0 - lambda) * p_fold + lambda * p_soft;
                            *total -= p.log2();
                        }
                    } else {
                        bits[0] -= p_fold.log2();
                    }
                    scored += 1;
                }
                if update {
                    fold.push(byte).expect("symbol is in the alphabet");
                    if let Some(soft) = soft {
                        soft.push(byte).expect("symbol is in the alphabet");
                    }
                } else {
                    fold.advance(byte).expect("symbol is in the alphabet");
                    if let Some(soft) = soft {
                        soft.advance(byte).expect("symbol is in the alphabet");
                    }
                }
            }
            read_bytes += 1;
            if limit > 0 && read_bytes >= limit {
                break 'outer;
            }
        }
    }
    Ok(Score {
        bits,
        scored,
        wall: start.elapsed().as_secs_f64(),
        ladder,
        delta,
        delta_sq,
    })
}

/// Draw a cell with probability proportional to the training byte counts.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "`next` is in [0, 1) and `total` is a count below 2^53, so the product is in range"
)]
fn sample_cell(cells: &[u64], rng: &mut Rng) -> u64 {
    let total: u64 = cells.iter().sum();
    if total == 0 {
        return 0;
    }
    let mut target = (rng.next() * total as f64) as u64;
    for (cell, &count) in cells.iter().enumerate() {
        if target < count {
            return cell as u64;
        }
        target -= count;
    }
    (cells.len() - 1) as u64
}

/// xorshift64*; the example only needs a reproducible stream, not a cryptographic one.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (bits as f64) / f64::from(1u32 << 24)
    }
}

fn peak_rss() -> String {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|line| line.starts_with("VmHWM:"))
        .unwrap_or("VmHWM: ?")
        .trim()
        .to_owned()
}

fn print_curve(name: &str, score: &Score, lambdas: &[f64]) {
    let per_byte = score.scored as f64;
    for (lambda, bits) in lambdas.iter().zip(score.bits.iter()) {
        println!("{name} lambda {lambda:.2}: {:.4} bits/B", bits / per_byte);
    }
    println!(
        "{name} wall {:.2} s over {} positions, {:.2} MB/s",
        score.wall,
        score.scored,
        per_byte / score.wall / 1.0e6
    );
}

#[allow(
    clippy::too_many_lines,
    reason = "one command dispatch and its four measurement arms, kept in one place so the \
              counts and the printed curves cannot drift"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let mut model = CountFold::new(args.order, 256).ok_or("order must be 1..=8")?;
    let mut soft = if args.cell_bits > 0 {
        Some(
            CountFold::with_cells(args.soft_order, 256, args.cell_bits)
                .ok_or("soft order and cell bits are out of range")?,
        )
    } else {
        None
    };
    let mut sketch = if args.cell_bits > 0 {
        Some(
            RollingSketch::new(args.cell_bits, args.window, args.lag)
                .ok_or("window, lag or cell bits are out of range")?,
        )
    } else {
        None
    };
    let mut cells = vec![0u64; 1usize << args.cell_bits];

    let fit_start = Instant::now();
    let fitted = fit(
        &mut model,
        &mut soft,
        &mut sketch,
        &args.file,
        args.train_bytes,
        &mut cells,
    )?;
    let fit_wall = fit_start.elapsed().as_secs_f64();
    model.derive_discounts();
    if let Some(soft) = &mut soft {
        soft.derive_discounts();
    }
    let discounts: Vec<f64> = (1..args.order)
        .map(|depth| model.discount(depth).expect("depth is in range"))
        .collect();
    let soft_discounts: Vec<f64> = soft
        .as_ref()
        .map(|soft| {
            (1..args.soft_order)
                .map(|depth| soft.discount(depth).expect("depth is in range"))
                .collect()
        })
        .unwrap_or_default();

    println!(
        "fit {fitted} B in {fit_wall:.2} s ({:.2} MB/s), order {}",
        fitted as f64 / fit_wall / 1.0e6,
        args.order
    );
    println!("entries per level {:?}", model.table_len());
    println!(
        "discounts {:?}",
        discounts
            .iter()
            .map(|d| format!("{d:.4}"))
            .collect::<Vec<_>>()
    );
    if let Some(soft) = &soft {
        let nonzero = cells.iter().filter(|&&count| count > 0).count();
        let mut ranked: Vec<(u64, usize)> = cells
            .iter()
            .copied()
            .enumerate()
            .map(|(cell, count)| (count, cell))
            .collect();
        ranked.sort_unstable_by(|a, b| b.cmp(a));
        println!(
            "soft order {} cell bits {} entries {:?} discounts {:?}",
            args.soft_order,
            args.cell_bits,
            soft.table_len(),
            soft_discounts
                .iter()
                .map(|d| format!("{d:.4}"))
                .collect::<Vec<_>>()
        );
        println!(
            "cells {nonzero} non-empty; top {:?}",
            ranked
                .iter()
                .take(5)
                .map(|&(count, cell)| (cell, count))
                .collect::<Vec<_>>()
        );
    }

    // The sample is drawn after the fit and before the val pass, so it is the fitted model's
    // distribution, not one that has already folded the held-out bytes.
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    model.reset();
    for byte in args.prompt.bytes() {
        model.push(byte).expect("prompt is in the alphabet");
    }
    let mut out = Vec::with_capacity(args.sample);
    for _ in 0..args.sample {
        let unit = rng.next();
        let Some(byte) = model.sample_with(unit, args.temperature) else {
            break;
        };
        if byte == 0 {
            break;
        }
        out.push(byte);
        model.push(byte).expect("sample is in the alphabet");
    }
    println!(
        "sample (T {:.2}, prompt {:?}):",
        args.temperature, args.prompt
    );
    println!("{}", String::from_utf8_lossy(&out));

    let lambdas: Vec<f64> = if soft.is_some() {
        LAMBDAS.to_vec()
    } else {
        vec![0.0]
    };
    let mut chosen = 0.0;
    if soft.is_some() && args.tune_bytes > 0 {
        let tune = score(
            &mut model,
            &mut soft,
            &mut sketch,
            &args.file,
            args.train_bytes,
            args.tune_bytes,
            false,
            args.shuffle,
            &cells,
            args.cmi,
        )?;
        print_curve("tune", &tune, &lambdas);
        let best = tune
            .bits
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).expect("finite bits"))
            .map_or(0, |(index, _)| index);
        chosen = lambdas[best];
        println!("chosen lambda {chosen:.2} (tune slice)");
    }

    let frozen = score(
        &mut model,
        &mut soft,
        &mut sketch,
        &args.val,
        0,
        args.score_bytes,
        false,
        args.shuffle,
        &cells,
        args.cmi,
    )?;
    print_curve("frozen", &frozen, &lambdas);
    if args.cmi {
        print_ladder("frozen", &frozen);
    }
    if soft.is_some() && args.tune_bytes == 0 {
        let best = frozen
            .bits
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).expect("finite bits"))
            .map_or(0, |(index, _)| index);
        chosen = lambdas[best];
        println!("chosen lambda {chosen:.2} (val; no tune slice)");
    }

    let streaming = score(
        &mut model,
        &mut soft,
        &mut sketch,
        &args.val,
        0,
        args.score_bytes,
        true,
        args.shuffle,
        &cells,
        args.cmi,
    )?;
    print_curve("streaming", &streaming, &lambdas);
    if soft.is_some() {
        let index = lambdas
            .iter()
            .position(|lambda| (*lambda - chosen).abs() < 1e-12)
            .unwrap_or(0);
        println!(
            "chosen frozen {:.4}, streaming {:.4} bits/B",
            frozen.bits[index] / frozen.scored as f64,
            streaming.bits[index] / streaming.scored as f64
        );
    }
    println!("peak {}", peak_rss());
    Ok(())
}
