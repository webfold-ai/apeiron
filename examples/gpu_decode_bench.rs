//! Device timing of the served decode on the Vulkan device: `tg` (greedy steps after a prompt),
//! `pp` (one whole-prompt prefill) and `ppprof` (the same prefill under `DEC_PROF`, per-dispatch
//! GPU-active microseconds from the runtime's own timestamps), one device per process so an arm is
//! repeated by running the process again. This is the `gpu_decode_bench` the book's Results chapter
//! names.
//!
//! Run under the item GPU lease on the RTX 3060:
//!
//! ```text
//! cargo run --release --locked --features gpu --example gpu_decode_bench -- \
//!     --weights <Q4_K_M.gguf> --mode tg --gen 128 --carrier q4
//! cargo run --release --locked --features gpu --example gpu_decode_bench -- \
//!     --weights <Q4_K_M.gguf> --mode pp --prefill 512 --carrier q4
//! ```
//!
//! One measurement per process: `Vk` has no `Drop`, so a second whole-model device in one
//! process leaks and can crash the driver's teardown (measured in `tests/gpu_prefill_match.rs`).
//! The campaign repeats the process and takes the median.
//!
//! `tg` feeds the first prompt of the ids fixture through `step`, discards `--warm` steps, then
//! times `--gen` greedy steps. `pp` prefills the first `--prefill` ids in one submit and times it.

use apeiron::engine::loader::Engine;
use apeiron::format::gguf::Gguf;
use apeiron::gpu::decode::GpuDecode;
use apeiron::gpu::simt::Carrier;
use std::error::Error;
use std::time::Instant;

struct Args {
    weights_path: String,
    mode: String,
    gen: usize,
    prefill: usize,
    warm: usize,
    carrier: Carrier,
    ids: String,
}

fn parse_carrier(name: &str) -> Result<Carrier, Box<dyn Error>> {
    Ok(match name {
        "q4" => Carrier::Q4,
        "q8" => Carrier::Q8,
        other => return Err(format!("unknown carrier {other} (q4|q8)").into()),
    })
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut a = Args {
        weights_path: String::new(),
        mode: "tg".into(),
        gen: 128,
        prefill: 512,
        warm: 16,
        carrier: Carrier::Q4,
        ids: concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/qwen05b-prompts.ids"
        )
        .into(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--weights" => a.weights_path = val()?,
            "--mode" => a.mode = val()?,
            "--gen" => a.gen = val()?.parse()?,
            "--prefill" => a.prefill = val()?.parse()?,
            "--warm" => a.warm = val()?.parse()?,
            "--carrier" => a.carrier = parse_carrier(&val()?)?,
            "--ids" => a.ids = val()?,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    if a.weights_path.is_empty() {
        return Err("--weights is required".into());
    }
    Ok(a)
}

/// One process, one arm: the modes are five timed runs in sequence, each its own device session,
/// and the ppprof arm (`DEC_PROF`) is the pp arm under the profiler — the length is the arms.
#[allow(
    clippy::too_many_lines,
    reason = "one process per arm: five modes in sequence, each a timed device session"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let a = parse_args()?;
    let first = std::fs::read_to_string(&a.ids)?
        .lines()
        .next()
        .ok_or("the ids fixture is empty")?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    let gguf = Gguf::open(&a.weights_path)?;
    let engine = Engine::open(&a.weights_path)?;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the fixture's position count is far below u32::MAX"
    )]
    let tmax = (first.len() + a.gen + a.warm + a.prefill + 64) as u32;

    match a.mode.as_str() {
        "tg" => {
            let t0 = Instant::now();
            let mut d = GpuDecode::new(&gguf, &engine.config, tmax, a.carrier)?;
            eprintln!(
                "carrier {}: GpuDecode::new {:.2} s, {} dispatches per token",
                a.carrier.name(),
                t0.elapsed().as_secs_f64(),
                d.n_disp
            );
            let mut pos = 0usize;
            for &t in &first {
                d.step(pos, t as usize);
                pos += 1;
            }
            let mut next = d.last_argmax();
            for _ in 0..a.warm {
                d.step(pos, next);
                pos += 1;
                next = d.last_argmax();
            }
            let t = Instant::now();
            for _ in 0..a.gen {
                d.step(pos, next);
                pos += 1;
                next = d.last_argmax();
            }
            let dt = t.elapsed().as_secs_f64();
            #[allow(clippy::cast_precision_loss, reason = "step counts are small")]
            let rate = a.gen as f64 / dt;
            println!(
                "tg {rate:.2} tok/s over {} steps ({dt:.4} s, carrier {})",
                a.gen,
                a.carrier.name()
            );
        }
        "pp" => {
            if a.prefill > first.len() {
                return Err(format!(
                    "--prefill {} exceeds the {} prompt ids in {}",
                    a.prefill,
                    first.len(),
                    a.ids
                )
                .into());
            }
            let t0 = Instant::now();
            let mut d =
                GpuDecode::new_with_prefill(&gguf, &engine.config, tmax, a.carrier, a.prefill)?;
            eprintln!(
                "carrier {}: GpuDecode::new_with_prefill {:.2} s, {} dispatches per token",
                a.carrier.name(),
                t0.elapsed().as_secs_f64(),
                d.n_disp
            );
            let t = Instant::now();
            let toks: Vec<usize> = first[..a.prefill].iter().map(|&t| t as usize).collect();
            d.prefill(&toks)?;
            let dt = t.elapsed().as_secs_f64();
            #[allow(clippy::cast_precision_loss, reason = "token counts are small")]
            let rate = a.prefill as f64 / dt;
            println!(
                "pp {rate:.2} tok/s over {} tokens ({dt:.4} s, carrier {})",
                a.prefill,
                a.carrier.name()
            );
        }
        "ppprof" => {
            if a.prefill > first.len() {
                return Err(format!(
                    "--prefill {} exceeds the {} prompt ids in {}",
                    a.prefill,
                    first.len(),
                    a.ids
                )
                .into());
            }
            // The per-dispatch GPU timestamps the runtime records under DEC_PROF.
            std::env::set_var("DEC_PROF", "1");
            let mut d =
                GpuDecode::new_with_prefill(&gguf, &engine.config, tmax, a.carrier, a.prefill)?;
            let toks: Vec<usize> = first[..a.prefill].iter().map(|&t| t as usize).collect();
            let t = Instant::now();
            let rows = d.prefill_profile(&toks)?;
            let wall = t.elapsed().as_secs_f64();
            let mut total = 0.0f64;
            for (label, us) in &rows {
                println!("{us:10.3} us  {label}");
                total += us;
            }
            #[allow(clippy::cast_precision_loss, reason = "token counts are small")]
            let rate = a.prefill as f64 / wall;
            println!(
                "ppprof {} nodes, GPU-active {total:.3} us, wall {wall:.4} s = {rate:.2} tok/s (carrier {})",
                rows.len(),
                a.carrier.name()
            );
        }
        other => return Err(format!("unknown mode {other} (tg|pp|ppprof)").into()),
    }
    Ok(())
}
