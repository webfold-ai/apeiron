//! Item 615 PR-615-1: how much of one GPU decode step on the Vulkan path is host submission
//! overhead (`vkQueueSubmit` + the queue wait + descriptor binds), at batch 1 and 8.
//!
//! The protocol is `.item-615/04-pre-registration.md` in the research lane (thresholds written
//! before any run). This harness measures it; it does not decide the verdict.
//!
//! Run under the item GPU lease on the RTX 3060:
//!
//! ```text
//! cargo run --release --features gpu --example submit_overhead -- \
//!     --model <Qwen2.5-0.5B-Instruct-Q8_0.gguf> --ids <prompt.ids> \
//!     --arm b1|b8-serial|b8-single --rounds 5 --steps 200 --out <dir>
//! ```
//!
//! Arms (the source has no batched decode: batch 8 is measured as 8 tapes per step):
//! - `b1`: one tape, one submit per step (the current path).
//! - `b8-serial`: 8 tapes, 8 submits per step (8 sequences, today's per-sequence path).
//! - `b8-single`: 8 tapes recorded into one command buffer (`DEC_REPEAT=8`), one submit per step
//!   (the pre-registration's treatment A: a COST measurement, not a correctness one).
//!
//! Per measured step it records wall and process CPU microseconds of the submission, the host
//! readback separately, and the GPU timestamp sum from the existing per-dispatch profiler
//! (`DEC_PROF=1`, `GpuDecode::step_profile`). It writes the raw samples as JSON beside a
//! Markdown summary of p50/p95.

use apeiron::engine::loader::Engine;
use apeiron::format::gguf::Gguf;
use apeiron::gpu::decode::GpuDecode;
use apeiron::gpu::simt::Carrier;
use std::error::Error;
use std::fmt::Write as _;
use std::time::Instant;

/// Prompt positions fed before the measured rounds (the fixture: prompt 64 tokens).
const PROMPT: usize = 64;

struct Args {
    weights_path: String,
    ids: String,
    arm: String,
    rounds: usize,
    steps: usize,
    out: String,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut a = Args {
        weights_path: String::new(),
        ids: concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/qwen05b-prompts.ids"
        )
        .into(),
        arm: "b1".into(),
        rounds: 5,
        steps: 200,
        out: "bench".into(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => a.weights_path = val()?,
            "--ids" => a.ids = val()?,
            "--arm" => a.arm = val()?,
            "--rounds" => a.rounds = val()?.parse()?,
            "--steps" => a.steps = val()?.parse()?,
            "--out" => a.out = val()?,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    if a.weights_path.is_empty() {
        return Err("--model is required".into());
    }
    Ok(a)
}

/// The arm's (tapes per submit, submits per measured step).
fn arm_shape(arm: &str) -> Result<(u32, usize), Box<dyn Error>> {
    Ok(match arm {
        "b1" => (1, 1),
        "b8-serial" => (1, 8),
        "b8-single" => (8, 1),
        other => return Err(format!("unknown arm {other} (b1|b8-serial|b8-single)").into()),
    })
}

/// This process's user plus system CPU seconds (`getrusage`, as `engine_profile`).
fn cpu_seconds() -> f64 {
    // SAFETY: `getrusage` writes a zeroed `rusage` owned by this frame.
    let ru = unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &raw mut ru);
        ru
    };
    #[allow(clippy::cast_precision_loss, reason = "second counts for a ratio")]
    let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 * 1e-6;
    t(ru.ru_utime) + t(ru.ru_stime)
}

/// One measured step's host and device microseconds.
#[derive(Default, Clone, Copy)]
struct Sample {
    /// Wall time of the submission(s): `vkQueueSubmit` plus the queue wait.
    submit_wall: f64,
    /// Process CPU time of the submission(s).
    submit_cpu: f64,
    /// Wall time of the host readback (the hidden-row copy).
    readback: f64,
    /// GPU-active time: the profiler's timestamp sum, times the tapes per submit.
    gpu: f64,
}

fn profile_sum(d: &GpuDecode) -> f64 {
    d.step_profile()
        .map_or(f64::NAN, |v| v.iter().map(|&(_, us)| us).sum())
}

/// The nearest-rank percentile of an unsorted sample.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a rank in [0, n) computed from a percentile of a bounded sample count"
)]
fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = ((p / 100.0 * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1;
    s[rank]
}

/// A JSON array of the finite values; a non-finite one is `null` (valid JSON, and honest about a
/// device that reported no timestamp).
fn json_vec(v: &[f64]) -> String {
    let mut o = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        if x.is_finite() {
            let _ = write!(o, "{x}");
        } else {
            o.push_str("null");
        }
    }
    o.push(']');
    o
}

/// The measured rounds, a step at a time: `calls` submissions per step, each timed and profiled.
fn measure(
    d: &mut GpuDecode,
    tapes: u32,
    calls: usize,
    rounds: usize,
    steps: usize,
    mut pos: usize,
    mut tok: usize,
) -> (Vec<Sample>, Vec<f64>) {
    let mut samples: Vec<Sample> = Vec::with_capacity(rounds * steps);
    let mut round_medians: Vec<f64> = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = samples.len();
        for _ in 0..steps {
            let mut s = Sample::default();
            for _ in 0..calls {
                let c0 = cpu_seconds();
                let w0 = Instant::now();
                d.submit(pos, tok);
                s.submit_wall += w0.elapsed().as_secs_f64() * 1e6;
                s.submit_cpu += (cpu_seconds() - c0) * 1e6;
                let r0 = Instant::now();
                let _ = d.readback();
                s.readback += r0.elapsed().as_secs_f64() * 1e6;
                #[allow(clippy::cast_precision_loss, reason = "a tape count far below 2^53")]
                let scale = f64::from(tapes);
                s.gpu += profile_sum(d) * scale;
                tok = d.last_argmax();
                pos += 1;
            }
            samples.push(s);
        }
        let walls: Vec<f64> = samples[start..]
            .iter()
            .map(|s| s.submit_wall + s.readback)
            .collect();
        round_medians.push(pct(&walls, 50.0));
    }
    (samples, round_medians)
}

fn main() -> Result<(), Box<dyn Error>> {
    let a = parse_args()?;
    let (tapes, calls) = arm_shape(&a.arm)?;
    // The dials are read when the context is built.
    std::env::set_var("DEC_PROF", "1");
    std::env::set_var("DEC_REPEAT", tapes.to_string());

    let ids: Vec<u32> = std::fs::read_to_string(&a.ids)?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if ids.len() < PROMPT {
        return Err(format!("{} prompt ids, need {PROMPT}", ids.len()).into());
    }
    let prompt = &ids[..PROMPT];

    let gguf = Gguf::open(&a.weights_path)?;
    let engine = Engine::open(&a.weights_path)?;
    // Prompt positions, the measured rounds (each call advances one position) and a warm-up.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the fixture's position count is far below u32::MAX"
    )]
    let tmax = (PROMPT + a.rounds * a.steps * calls + 32) as u32;
    let t0 = Instant::now();
    let mut d = GpuDecode::new(&gguf, &engine.config, tmax, Carrier::Q8)?;
    eprintln!(
        "arm {} (tapes/submit {tapes}, submits/step {calls}): GpuDecode::new {:.2} s, {} dispatches per tape, tmax {tmax}",
        a.arm,
        t0.elapsed().as_secs_f64(),
        d.n_disp / tapes
    );

    let mut pos = 0usize;
    let mut tok = prompt[0] as usize;
    for &t in prompt {
        d.step(pos, t as usize);
        pos += 1;
        tok = d.last_argmax();
    }
    // Warm-up: one unmeasured measured-shape step.
    for _ in 0..calls {
        d.submit(pos, tok);
        let _ = d.readback();
        tok = d.last_argmax();
        pos += 1;
    }

    let (samples, round_medians) = measure(&mut d, tapes, calls, a.rounds, a.steps, pos, tok);

    let col = |f: fn(&Sample) -> f64| samples.iter().map(f).collect::<Vec<_>>();
    let submit_wall = col(|s| s.submit_wall);
    let submit_cpu = col(|s| s.submit_cpu);
    let readback = col(|s| s.readback);
    let gpu = col(|s| s.gpu);
    let step_wall: Vec<f64> = samples.iter().map(|s| s.submit_wall + s.readback).collect();
    let frac = |wall: &[f64], dev: &[f64]| (pct(wall, 50.0) - pct(dev, 50.0)) / pct(wall, 50.0);

    let summary = format!(
        "| arm | submits/step | wall p50/p95 µs | submit p50/p95 µs | submit CPU p50/p95 µs | readback p50 µs | GPU sum p50/p95 µs | (wall−GPU)/wall |\n\
         |---|---|---|---|---|---|---|\n\
         | {} | {} | {:.1}/{:.1} | {:.1}/{:.1} | {:.1}/{:.1} | {:.1} | {:.1}/{:.1} | {:.1}% |\n",
        a.arm,
        calls,
        pct(&step_wall, 50.0),
        pct(&step_wall, 95.0),
        pct(&submit_wall, 50.0),
        pct(&submit_wall, 95.0),
        pct(&submit_cpu, 50.0),
        pct(&submit_cpu, 95.0),
        pct(&readback, 50.0),
        pct(&gpu, 50.0),
        pct(&gpu, 95.0),
        100.0 * frac(&step_wall, &gpu),
    );
    print!("{summary}");
    eprintln!(
        "submit-only fraction {:.1}% (wall p50 {:.1} µs, GPU p50 {:.1} µs), round medians {round_medians:?}",
        100.0 * frac(&submit_wall, &gpu),
        pct(&submit_wall, 50.0),
        pct(&gpu, 50.0),
    );

    std::fs::create_dir_all(&a.out)?;
    let mut json = String::new();
    let _ = writeln!(
        json,
        "{{\"arm\":\"{}\",\"tapes_per_submit\":{tapes},\"submits_per_step\":{calls},\
         \"rounds\":{},\"steps\":{},\"n_layer\":{},\"n_dispatch_per_tape\":{},\
         \"round_median_step_wall_us\":{},\
         \"submit_wall_us\":{},\"submit_cpu_us\":{},\
         \"readback_us\":{},\"gpu_us\":{}}}",
        a.arm,
        a.rounds,
        a.steps,
        engine.config.n_layer,
        d.n_disp / tapes,
        json_vec(&round_medians),
        json_vec(&submit_wall),
        json_vec(&submit_cpu),
        json_vec(&readback),
        json_vec(&gpu),
    );
    let path = format!("{}/pr-615-1-{}.json", a.out, a.arm);
    std::fs::write(&path, json)?;
    let md = format!("{}/pr-615-1-{}.md", a.out, a.arm);
    std::fs::write(&md, summary)?;
    eprintln!("wrote {path} and {md}");
    Ok(())
}
