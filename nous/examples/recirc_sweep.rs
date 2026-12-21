//! The Recirculation sweep: `alpha x source x dest` over a tuning split, one held-out score.
//!
//! Run:
//! `APEIRON_MODELS=<dir> cargo run --release --locked --example recirc_sweep -- \
//!  --fixture qwen2.5-0.5b-instruct-q8_0.gguf --tokenizer <json> --data <text> \
//!  [--ctx 512] [--tune-tokens 8192] [--held-tokens 8192] [--kernel q8act] \
//!  [--alphas 0.05,0.07,0.09,0.11] [--sources 6,10,14,18,22] [--dests 2,4,6,8]`
//!
//! The GGUF is named, not pathed: `--fixture` resolves it under `APEIRON_MODELS` (or `$HOME`), the
//! fixtures convention the loader tests use. The text is tokenized once. The tuning split is
//! `[0, tune_tokens)` and the held-out split is `[tune_tokens, tune_tokens + held_tokens)`, scored
//! in whole `--ctx` windows, so no window crosses the boundary (the pre-registration, webfold-research
//! `docs/RESEARCH-RECIRCULATION-2026-12-21.md` §5). Every `(alpha, s, d)` cell with `d < s` is
//! scored on the tuning split; the best cell (lowest perplexity; ties to the lower alpha, then
//! source, then dest) is then scored **once** on the held-out split against the dial-off run. The
//! decision is the pre-registered threshold: a held-out reduction of at least 0.09% (the paper's
//! smallest reported PT gain, Table 1 p. 8).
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

/// Q32.32 one, for printing alpha.
const ONE: f64 = 4_294_967_296.0;

struct Args {
    fixture: String,
    tokenizer: String,
    data: String,
    ctx: usize,
    tune: usize,
    held: usize,
    mode: KernelMode,
    alphas: Vec<i64>,
    sources: Vec<usize>,
    dests: Vec<usize>,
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
        tune: 8192,
        held: 8192,
        mode: KernelMode::Q8Act,
        alphas: vec![
            alpha_from_decimal("0.05")?,
            alpha_from_decimal("0.07")?,
            alpha_from_decimal("0.09")?,
            alpha_from_decimal("0.11")?,
        ],
        sources: vec![6, 10, 14, 18, 22],
        dests: vec![2, 4, 6, 8],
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
            "--tune-tokens" => a.tune = val()?.parse()?,
            "--held-tokens" => a.held = val()?.parse()?,
            "--alphas" => {
                let raw: Vec<String> = parse_list(&val()?)?;
                a.alphas = raw
                    .iter()
                    .map(|s| alpha_from_decimal(s))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--sources" => a.sources = parse_list(&val()?)?,
            "--dests" => a.dests = parse_list(&val()?)?,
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
    Ok(a)
}

/// `exp(mean nll)` over whole `ctx` windows of `ids`, with each window's mean nll returned so two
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
            w_nll / predict as f64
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
    let source = a.sources[0];
    let dest = a.dests.iter().copied().find(|&d| d < source).unwrap_or(0);
    let steps = 8u32;
    // The dial first: its precheck runs before any layer, so the refusal is readable even on a
    // file whose weights the kernel cannot read.
    for (source, dest) in [
        (source, dest),
        (n_layer.saturating_sub(1), n_layer.saturating_sub(2)),
    ] {
        let mut st = engine.state(16)?;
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
    // The dial-off rate: a fresh state, two warm-up steps, then the timed ones.
    let mut st = engine.state(16)?;
    engine.step_state(&mut st, 1, mode)?;
    engine.step_state(&mut st, 2, mode)?;
    let t = Instant::now();
    for i in 0..steps {
        engine.step_state(&mut st, i % 7 + 3, mode)?;
    }
    let off = f64::from(steps) / t.elapsed().as_secs_f64();
    println!("# decode dial off: {off:.3} tok/s over {steps} steps");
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
    if ids.len() < a.tune + a.held {
        return Err(format!(
            "{} tokens is fewer than --tune-tokens {} + --held-tokens {}",
            ids.len(),
            a.tune,
            a.held
        )
        .into());
    }
    let tune = &ids[..a.tune];
    let held = &ids[a.tune..a.tune + a.held];
    let mut engine = Engine::open(&fixture)?;
    println!(
        "# {} layers, tuning {} tokens, held-out {} tokens, ctx {}, kernel {:?}",
        engine.config.n_layer,
        tune.len(),
        held.len(),
        a.ctx,
        a.mode
    );

    // Decode-only: time `decode` single-token steps with the dial off and on.
    if a.decode > 0 {
        let alpha = a.alphas[0];
        let source = a.sources[0];
        let dest = a.dests.iter().copied().find(|&d| d < source).unwrap_or(0);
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
    for &alpha in &a.alphas {
        for &source in &a.sources {
            for &dest in &a.dests {
                if dest >= source || source >= engine.config.n_layer {
                    continue;
                }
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
        }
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
