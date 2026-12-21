//! The Recirculation sweep: `alpha x source x dest` over a tuning split, one held-out score.
//!
//! Run:
//! `APEIRON_MODELS=<dir> cargo run --release --locked --example recirc_sweep -- \
//!  --fixture qwen2.5-0.5b-instruct-q8_0.gguf --tokenizer <json> --data <text> \
//!  [--ctx 512] [--tune-tokens N --held-tokens M] [--kernel q8act] \
//!  [--alphas 0.05,0.07,0.09,0.11] [--sources 6,10,14,18] [--dests 2,4,6,8]`
//!
//! The GGUF is named, not pathed: `--fixture` resolves it under `APEIRON_MODELS` (or `$HOME`), the
//! fixtures convention the loader tests use. The text is tokenized once and, by default, cut at its
//! midpoint: `[0, n/2)` is the tuning split and `[n/2, n)` the held-out split, scored in whole
//! `--ctx` windows so no window crosses the boundary (the pre-registration, webfold-research
//! `docs/RESEARCH-RECIRCULATION-2026-12-21.md` section 5). `--tune-tokens` and `--held-tokens`
//! override the midpoint only as an explicit deviation, and the run prints it as one.
//!
//! The default grid is the record's: four alphas, four sources in the upper middle of the stack
//! (`[n/2, 3n/4]`) and four dests in its lower middle (`[n/8, 3n/8]`), the region the paper's
//! selected pairs sit in. At most [`GRID_CAP`] admissible cells (`d < s`); the full list is printed
//! before any cell runs. Every cell is scored on the tuning split; the best (lowest perplexity;
//! ties to the lower alpha, then source, then dest) is then scored **once** on the held-out split
//! against the dial-off run. The decision is the pre-registered threshold: a held-out reduction of
//! at least 0.09% (the paper's smallest reported PT gain, Table 1 p. 8).
//!
//! The harness also times the tuning split with the dial off and each cell with the dial on, which
//! is the serial cost the dial adds: with the dial on, prefill is token-at-a-time by construction.

#![allow(
    clippy::cast_precision_loss,
    reason = "the perplexity and the rates are f64 reports over counts far below 2^53"
)]

use std::error::Error;
use std::time::Instant;

use nous::engine::loader::Engine;
use nous::engine::{alpha_from_decimal, KernelMode, MixerKind, Recirculation};
use nous::format::bpe::Bpe;

/// The pre-registered threshold in percent, from the record.
const THRESHOLD_PCT: f64 = 0.09;

/// The record's cap on the number of admissible `(alpha, source, dest)` cells.
const GRID_CAP: usize = 64;

/// The measured Stage C decode cost of the dial, in the receipt's rows: a dial-on step is
/// 1.25x to 1.70x a dial-off step, median 1.35x, against the 1.333x layer model. Printed beside
/// the probe's sample so a short sample is never read as a gain.
const MEASURED_DECODE_BAND: &str = "1.25x to 1.70x slower (median 1.35x, layer model 1.333x)";

/// Q32.32 one, for printing alpha.
const ONE: f64 = 4_294_967_296.0;

struct Args {
    fixture: String,
    tokenizer: String,
    data: String,
    ctx: usize,
    tune: Option<usize>,
    held: Option<usize>,
    /// Whole `ctx` windows scored on each side of the midpoint under the record rule; the
    /// `--tune-tokens`/`--held-tokens` override ignores it.
    windows: usize,
    mode: KernelMode,
    alphas: Vec<i64>,
    sources: Option<Vec<usize>>,
    dests: Option<Vec<usize>>,
    decode: usize,
    /// Load the fixture, print its schedule, attempt one dialed step and time a dial-off run;
    /// no tokenizer or text is needed.
    probe: bool,
}

/// Resolve a named fixture under `APEIRON_MODELS`, else `$HOME`; `None` when absent.
fn fixture_path(name: &str) -> Option<String> {
    let root = std::env::var_os("APEIRON_MODELS").or_else(|| std::env::var_os("HOME"))?;
    let candidate = std::path::PathBuf::from(root).join(name);
    candidate
        .exists()
        .then(|| candidate.to_string_lossy().into_owned())
}

/// `n` values evenly spaced and inclusive from `lo` to `hi`, deduplicated; empty when `hi < lo`.
fn spaced(lo: usize, hi: usize, n: usize) -> Vec<usize> {
    if hi < lo || n == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..n {
        let v = if n == 1 {
            lo
        } else {
            lo + (hi - lo) * i / (n - 1)
        };
        if out.last() != Some(&v) {
            out.push(v);
        }
    }
    out
}

fn parse_list<T: std::str::FromStr>(text: &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    for part in text.split(',') {
        out.push(
            part.trim()
                .parse()
                .map_err(|_| format!("bad list entry {part:?}"))?,
        );
    }
    Ok(out)
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut a = Args {
        fixture: String::new(),
        tokenizer: String::new(),
        data: String::new(),
        ctx: 512,
        tune: None,
        held: None,
        windows: 2,
        mode: KernelMode::Q8Act,
        alphas: vec![
            alpha_from_decimal("0.05")?,
            alpha_from_decimal("0.07")?,
            alpha_from_decimal("0.09")?,
            alpha_from_decimal("0.11")?,
        ],
        sources: None,
        dests: None,
        decode: 0,
        probe: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fixture" => a.fixture = val()?,
            "--tokenizer" => a.tokenizer = val()?,
            "--data" => a.data = val()?,
            "--ctx" => a.ctx = val()?.parse()?,
            "--tune-tokens" => a.tune = Some(val()?.parse()?),
            "--held-tokens" => a.held = Some(val()?.parse()?),
            "--windows" => a.windows = val()?.parse()?,
            "--alphas" => {
                let raw: Vec<String> = parse_list(&val()?)?;
                a.alphas = raw
                    .iter()
                    .map(|s| alpha_from_decimal(s))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--sources" => a.sources = Some(parse_list(&val()?)?),
            "--dests" => a.dests = Some(parse_list(&val()?)?),
            "--decode-tokens" => a.decode = val()?.parse()?,
            "--probe" => a.probe = true,
            "--kernel" => {
                a.mode = match val()?.as_str() {
                    "exact" => KernelMode::Exact,
                    "q8act" => KernelMode::Q8Act,
                    other => return Err(format!("--kernel is q8act|exact, got {other:?}").into()),
                }
            }
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if a.fixture.is_empty() || (!a.probe && (a.tokenizer.is_empty() || a.data.is_empty())) {
        return Err(
            "--fixture, --tokenizer and --data are required (--probe needs --fixture)".into(),
        );
    }
    if a.ctx < 2 {
        return Err("--ctx must be at least 2".into());
    }
    if a.tune.is_some() != a.held.is_some() {
        return Err(
            "--tune-tokens and --held-tokens go together; the default is the record's midpoint split"
                .into(),
        );
    }
    Ok(a)
}

/// `exp(mean nll)` over whole `ctx` windows of `ids`, with each window's perplexity returned so two
/// runs can be compared window by window.
fn perplexity(
    engine: &Engine,
    ids: &[u32],
    ctx: usize,
    mode: KernelMode,
) -> Result<(f64, Vec<f64>), String> {
    let scored = ids.len() / ctx * ctx;
    if scored < ctx {
        return Err(format!("{} tokens: fewer than one window", ids.len()));
    }
    let (mut nll, mut count) = (0.0f64, 0usize);
    let mut per_window = Vec::new();
    let mut start = 0usize;
    while start + 1 < scored {
        let end = (start + ctx).min(scored);
        let window = &ids[start..end];
        let mut st = engine
            .state(window.len())
            .map_err(|e| format!("state: {e:?}"))?;
        let states = engine
            .prefill_states(&mut st, window, mode)
            .map_err(|e| format!("prefill: {e:?}"))?;
        let predict = states.len().saturating_sub(1);
        let mut w_nll = 0.0f64;
        let logits = engine
            .lm_head_cols(&states[..predict], mode)
            .map_err(|e| format!("lm_head: {e:?}"))?;
        for (c, row) in logits.iter().enumerate() {
            let target = window[c + 1] as usize;
            let lp = log_softmax(row, target)?;
            w_nll -= lp;
            nll -= lp;
            count += 1;
        }
        per_window.push(if predict == 0 {
            0.0
        } else {
            (w_nll / predict as f64).exp()
        });
        start = end;
    }
    if count == 0 {
        return Err("no position had a next token to score".into());
    }
    Ok(((nll / count as f64).exp(), per_window))
}

/// Single-token steps per second over `n` steps, after one warm-up step.
fn decode_rate(engine: &Engine, n: usize) -> Result<f64, String> {
    let mut st = engine.state(n + 2).map_err(|e| format!("state: {e:?}"))?;
    engine
        .step_state(&mut st, 3, KernelMode::Q8Act)
        .map_err(|e| format!("warm step: {e:?}"))?;
    let t = Instant::now();
    for _ in 0..n {
        engine
            .step_state(&mut st, 3, KernelMode::Q8Act)
            .map_err(|e| format!("step: {e:?}"))?;
    }
    Ok(n as f64 / t.elapsed().as_secs_f64())
}

/// `ln p(target)` from a Q32.32 logit row, in f64.
fn log_softmax(row: &[i64], target: usize) -> Result<f64, String> {
    let scale = 1.0 / ONE;
    let mut max = f64::NEG_INFINITY;
    for &v in row {
        let x = v as f64 * scale;
        if x > max {
            max = x;
        }
    }
    let mut sum = 0.0f64;
    for &v in row {
        sum += (v as f64 * scale - max).exp();
    }
    let t = *row
        .get(target)
        .ok_or_else(|| format!("target {target} outside the vocabulary"))?;
    Ok(t as f64 * scale - max - sum.ln())
}

/// The probe mode: load one fixture, print its mixer schedule, attempt one dialed step and time a
/// dial-off decode run. No tokenizer or text is read, so a model whose tokenizer is not on the box
/// still yields its schedule and the dial's verdict.
#[allow(
    clippy::too_many_lines,
    reason = "one linear probe: schedule, decode, prefill widths, then the blockwise divergence"
)]
fn probe(a: &Args) -> Result<(), Box<dyn Error>> {
    let fixture = fixture_path(&a.fixture)
        .ok_or_else(|| format!("{} not found under APEIRON_MODELS/$HOME", a.fixture))?;
    let mut engine = Engine::open(&fixture)?;
    let (n_layer, n_soft, n_nextn) = (
        engine.config.n_layer,
        engine
            .config
            .mixers
            .iter()
            .filter(|m| **m == MixerKind::Softmax)
            .count(),
        engine.config.n_nextn,
    );
    let pattern: String = engine
        .config
        .mixers
        .iter()
        .map(|m| if *m == MixerKind::Softmax { 'S' } else { 'A' })
        .collect();
    println!(
        "# layers {n_layer}, softmax {n_soft}, affine {}, nextn {n_nextn}, affine geometry {}",
        n_layer - n_soft,
        engine.config.affine.is_some()
    );
    println!("# mixers {pattern}");
    let tail = engine
        .config
        .mixers
        .iter()
        .rev()
        .take_while(|m| **m == MixerKind::Softmax)
        .count();
    println!(
        "# softmax-only suffix {tail} layers: an admissible dest needs {} or more, and a source above it",
        n_layer.saturating_sub(tail)
    );
    let mode = a.mode;
    let alpha = a.alphas[0];
    let source = a
        .sources
        .as_ref()
        .and_then(|v| v.first())
        .copied()
        .unwrap_or(n_layer / 2);
    let dest = a
        .dests
        .as_ref()
        .and_then(|v| v.iter().copied().find(|&d| d < source))
        .unwrap_or(source / 2);
    // Long enough that the sample is not the load noise an 8-step sample read as a gain.
    let steps = 128u32;
    // The dial first: its precheck runs before any layer, so the refusal is readable even on a
    // file whose weights the kernel cannot read.
    for (source, dest) in [
        (source, dest),
        (n_layer.saturating_sub(1), n_layer.saturating_sub(2)),
    ] {
        let mut st = engine.state(steps as usize + 8)?;
        engine.config.recirculation = Some(Recirculation::new(alpha, source, dest)?);
        match engine.step_state(&mut st, 5, mode) {
            Ok(_) => {
                let t = Instant::now();
                for i in 0..steps {
                    engine.step_state(&mut st, i % 5 + 6, mode)?;
                }
                let on = f64::from(steps) / t.elapsed().as_secs_f64();
                println!(
                    "# dial alpha {:.4} source {source} dest {dest}: decode {on:.3} tok/s",
                    alpha as f64 / ONE
                );
            }
            Err(e) => println!(
                "# dial alpha {:.4} source {source} dest {dest}: REFUSED {e:?}",
                alpha as f64 / ONE
            ),
        }
        engine.config.recirculation = None;
    }
    // The two-stack decode: the same cell, the pending top pass batched with the next token's
    // bottom pass in one layer loop. The warm-up call returns nothing; the timed calls each return
    // the previous token's result, and the drain finishes the last.
    {
        let dial = Recirculation::new(alpha, source, dest)?;
        engine.config.recirculation = Some(dial);
        // The pin first, on a short run: the wavefront's lagged logits, drained, equal the
        // reference step's logits token for token. It is asserted, not eyeballed.
        let pin = 8u32;
        let mut rk = engine.state(pin as usize + 4)?;
        let mut reference = Vec::new();
        for i in 0..pin {
            reference.push(engine.step_logits_state(&mut rk, i % 5 + 6, mode)?);
        }
        let mut pk = engine.state(pin as usize + 4)?;
        let mut pipelined = Vec::new();
        for i in 0..pin {
            if let Some(l) = engine.step_logits_pipelined(&mut pk, i % 5 + 6, mode)? {
                pipelined.push(l);
            }
        }
        if let Some(l) = engine.drain_logits_pipelined(&mut pk, mode)? {
            pipelined.push(l);
        }
        if pipelined != reference {
            return Err(format!(
                "two-stack pin failed: {} lagged logit rows against {} reference rows",
                pipelined.len(),
                reference.len()
            )
            .into());
        }
        println!(
            "# two-stack pin source {source} dest {dest}: {} rows bit-identical to the reference",
            reference.len()
        );
        // Then the timed run.
        let mut st = engine.state(steps as usize + 8)?;
        engine.step_state_pipelined(&mut st, 5, mode)?;
        let t = Instant::now();
        for i in 0..steps {
            engine.step_state_pipelined(&mut st, i % 5 + 6, mode)?;
        }
        engine.drain_logits_pipelined(&mut st, mode)?;
        let on = f64::from(steps) / t.elapsed().as_secs_f64();
        println!(
            "# two-stack alpha {:.4} source {source} dest {dest}: decode {on:.3} tok/s",
            alpha as f64 / ONE
        );
        engine.config.recirculation = None;
    }
    // The dial-off rate: a fresh state, two warm-up steps, then the timed ones.
    let mut st = engine.state(steps as usize + 8)?;
    engine.step_state(&mut st, 1, mode)?;
    engine.step_state(&mut st, 2, mode)?;
    let t = Instant::now();
    for i in 0..steps {
        engine.step_state(&mut st, i % 7 + 3, mode)?;
    }
    let off = f64::from(steps) / t.elapsed().as_secs_f64();
    println!("# decode dial off: {off:.3} tok/s over {steps} steps");
    println!("# measured Stage C decode cost with the dial on: {MEASURED_DECODE_BAND}");

    // The prefill rows: the same token block with the dial off, then on at K = 1, 32, 64, 128.
    // The dial's blockwise form is the point of these rows: K = 1 is the exact reference and
    // re-reads the weights for the second pass once per token; K > 1 runs each pass batched.
    let n = 256usize;
    let ids: Vec<u32> = (0..n).map(|i| [3u32, 4, 5, 6, 7][i % 5]).collect();
    let time_prefill = |engine: &mut Engine, dial: Option<Recirculation>| -> Result<f64, String> {
        // Three fresh runs, the minimum kept: under a shared load the minimum is the least
        // contended sample and the spread is reported by the caller's repeated whole runs.
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            engine.config.recirculation = dial;
            let mut st = engine.state(n + 8).map_err(|e| format!("{e:?}"))?;
            let t = Instant::now();
            engine
                .prefill_state(&mut st, &ids, mode)
                .map_err(|e| format!("{e:?}"))?;
            best = best.min(t.elapsed().as_secs_f64());
        }
        Ok(best)
    };
    let base = time_prefill(&mut engine, None)?;
    println!(
        "# prefill dial off: {n} tokens in {base:.3} s ({:.1} tok/s)",
        n as f64 / base
    );
    for k in [1usize, 32, 64, 128] {
        let dial = Recirculation::new(alpha, source, dest)?.with_block(k)?;
        let on = time_prefill(&mut engine, Some(dial))?;
        println!(
            "# prefill dial on K {k:3}: {n} tokens in {on:.3} s ({:.1} tok/s), {:.2}x the dial-off pass",
            n as f64 / on,
            on / base
        );
    }

    // The blockwise divergence from the exact reference: the same block's output columns at
    // K = 1 and K = 32, per column as ||K32 - K1|| / ||K1|| in the Q32.32 L2 norm, plus the
    // largest single-element difference in Q32.32 units.
    let mut rel_l2 = 0.0f64;
    let mut max_abs = 0i64;
    let mut reference: Option<Vec<Vec<i64>>> = None;
    for k in [1usize, 32] {
        engine.config.recirculation = Some(Recirculation::new(alpha, source, dest)?.with_block(k)?);
        let mut st = engine.state(n + 8)?;
        let (cols, _) = engine.prefill_tap_cols(&mut st, &ids, mode, false)?;
        match reference.take() {
            None => reference = Some(cols),
            Some(base_cols) => {
                for (a, b) in base_cols.iter().zip(&cols) {
                    let mut diff_sq: i128 = 0;
                    let mut ref_sq: i128 = 0;
                    for (x, y) in a.iter().zip(b) {
                        let d = i128::from(*x) - i128::from(*y);
                        diff_sq += d * d;
                        ref_sq += i128::from(*x) * i128::from(*x);
                        max_abs = max_abs.max((*x - *y).abs());
                    }
                    let r = (diff_sq as f64).sqrt() / (ref_sq as f64).sqrt().max(1.0);
                    rel_l2 = rel_l2.max(r);
                }
            }
        }
    }
    engine.config.recirculation = None;
    println!(
        "# blockwise K 32 against the exact K 1 reference over {n} tokens: max column relative L2 {rel_l2:.3e}, max element |diff| {max_abs} (Q32.32)"
    );
    Ok(())
}

#[allow(
    clippy::too_many_lines,
    reason = "one linear harness: load, sweep, select, score once, print"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let a = parse_args()?;
    if a.probe {
        return probe(&a);
    }
    let fixture = fixture_path(&a.fixture)
        .ok_or_else(|| format!("{} not found under APEIRON_MODELS/$HOME", a.fixture))?;
    let text = std::fs::read_to_string(&a.data)?;
    let bpe = Bpe::from_tokenizer_json(&a.tokenizer)?;
    let ids = bpe.encode(&text)?;
    let (tune, held, rule) = if let (Some(t), Some(h)) = (a.tune, a.held) {
        if ids.len() < t + h {
            return Err(format!(
                "{} tokens is fewer than the tuning {t} + held-out {h}",
                ids.len()
            )
            .into());
        }
        (
            &ids[..t],
            &ids[t..t + h],
            "OVERRIDE --tune-tokens/--held-tokens: a DEVIATION from the record's midpoint rule",
        )
    } else {
        // The record rule: the corpus cut at its midpoint, whole `ctx` windows scored on
        // each side, adjacent to the cut. The requested window count is capped by each
        // half's length, and a half shorter than one window is an error, not a silent
        // smaller split.
        let mid = ids.len() / 2;
        let want = a.windows.saturating_mul(a.ctx);
        let left = mid.min(want);
        let right = (ids.len() - mid).min(want);
        if left < a.ctx || right < a.ctx {
            return Err(format!(
                "{} tokens: the midpoint halves ({} and {}) cannot hold one ctx {}-token window",
                ids.len(),
                mid,
                ids.len() - mid,
                a.ctx
            )
            .into());
        }
        (
                &ids[mid - left..mid],
                &ids[mid..mid + right],
                "the record rule: the corpus cut at its midpoint, whole ctx windows on each side adjacent to the cut",
            )
    };
    let (tune_len, held_len) = (tune.len(), held.len());
    let mut engine = Engine::open(&fixture)?;
    let n_layer = engine.config.n_layer;
    println!(
        "# {n_layer} layers, ctx {}, kernel {:?}, data {}",
        a.ctx, a.mode, a.data
    );
    println!(
        "# split: {rule}; tuning {tune_len} tokens ({} windows), held-out {held_len} tokens ({} windows) of {}",
        tune_len / a.ctx,
        held_len / a.ctx,
        ids.len()
    );

    // The record's grid: four alphas, four sources in the upper middle of the stack and four
    // dests in its lower middle (the region the paper's selected pairs sit in), at most
    // `GRID_CAP` cells. The full list is printed before any cell runs.
    let sources = a
        .sources
        .clone()
        .unwrap_or_else(|| spaced(n_layer / 2, 3 * n_layer / 4, 4));
    let dests = a
        .dests
        .clone()
        .unwrap_or_else(|| spaced(n_layer / 8, 3 * n_layer / 8, 4));
    let mut cells: Vec<(i64, usize, usize)> = Vec::new();
    for &alpha in &a.alphas {
        for &source in &sources {
            for &dest in &dests {
                if dest < source && source < n_layer {
                    cells.push((alpha, source, dest));
                }
            }
        }
    }
    if cells.len() > GRID_CAP {
        return Err(format!(
            "{} admissible cells exceeds the record's cap of {GRID_CAP}",
            cells.len()
        )
        .into());
    }
    println!(
        "# grid {} cells, sources {sources:?}, dests {dests:?}",
        cells.len()
    );
    for &(alpha, source, dest) in &cells {
        println!("# cell {:.4} {source} {dest}", alpha as f64 / ONE);
    }

    // Decode-only: time `decode` single-token steps with the dial off and on.
    if a.decode > 0 {
        let alpha = a.alphas[0];
        let source = sources
            .first()
            .copied()
            .unwrap_or(n_layer.saturating_sub(1));
        let dest = dests.iter().copied().find(|&d| d < source).unwrap_or(0);
        engine.config.recirculation = None;
        let off = decode_rate(&engine, a.decode)?;
        engine.config.recirculation = Some(Recirculation::new(alpha, source, dest)?);
        let on = decode_rate(&engine, a.decode)?;
        println!(
            "# decode {off:.2} tok/s off, {on:.2} tok/s on at alpha {:.4} source {source} dest {dest}: {:.3}x",
            alpha as f64 / ONE,
            off / on
        );
        return Ok(());
    }

    let t0 = Instant::now();
    let (off_tune, _) = perplexity(&engine, tune, a.ctx, a.mode)?;
    let off_secs = t0.elapsed().as_secs_f64();
    println!("# tuning dial off: ppl {off_tune:.6} in {off_secs:.1} s");

    let mut rows: Vec<(i64, usize, usize, f64, f64)> = Vec::new();
    for &(alpha, source, dest) in &cells {
        engine.config.recirculation = Some(Recirculation::new(alpha, source, dest)?);
        let t = Instant::now();
        let (ppl, _) = perplexity(&engine, tune, a.ctx, a.mode)?;
        let secs = t.elapsed().as_secs_f64();
        let delta = (ppl / off_tune - 1.0) * 100.0;
        println!(
            "{:.4} {} {} {ppl:.6} {delta:+.4}% {secs:.1}s",
            alpha as f64 / ONE,
            source,
            dest
        );
        rows.push((alpha, source, dest, ppl, secs));
    }
    engine.config.recirculation = None;
    if rows.is_empty() {
        return Err("no admissible (alpha, source, dest) cell".into());
    }
    // Lowest perplexity; ties to the lower alpha, then source, then dest.
    rows.sort_by(|x, y| {
        x.3.total_cmp(&y.3)
            .then(x.0.cmp(&y.0))
            .then(x.1.cmp(&y.1))
            .then(x.2.cmp(&y.2))
    });
    let (alpha, source, dest, tune_ppl, tune_secs) = rows[0];
    println!(
        "# selected alpha {:.4} source {source} dest {dest}: tuning ppl {tune_ppl:.6} in {tune_secs:.1} s",
        alpha as f64 / ONE
    );

    // The held-out split, scored once: dial off, then the selected cell.
    let (off_held, off_w) = perplexity(&engine, held, a.ctx, a.mode)?;
    engine.config.recirculation = Some(Recirculation::new(alpha, source, dest)?);
    let (on_held, on_w) = perplexity(&engine, held, a.ctx, a.mode)?;
    let reduction = (1.0 - on_held / off_held) * 100.0;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (o, n) in off_w.iter().zip(&on_w) {
        let r = (1.0 - n / o) * 100.0;
        lo = lo.min(r);
        hi = hi.max(r);
    }
    println!(
        "# held-out dial off ppl {off_held:.6}; dial on ppl {on_held:.6}; reduction {reduction:.4}% \
         (per-window {lo:+.4}%..{hi:+.4}%)"
    );
    println!(
        "# threshold {THRESHOLD_PCT:.2}%: {}",
        if reduction >= THRESHOLD_PCT {
            "PASS"
        } else {
            "NOT ESTABLISHED"
        }
    );
    Ok(())
}
