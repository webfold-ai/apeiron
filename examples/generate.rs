//! Generate text from a GGUF model: prompt token ids in, streamed completion out, greedy.
//!
//! Run:
//! `cargo run --release --locked --example generate -- --model <gguf>
//!  [--prompt-ids <ids.txt> | ids on stdin] [--n 64] [--chat] [--kernel q8act|exact]`
//!
//! The prompt is whitespace-separated token ids, one prompt, the format `--dump-ids` writes;
//! reading a foreign `tokenizer.json` is no longer part of the crate (483a2ed), so the prompt is
//! tokenized by the caller's tokenizer. Completion text comes from the model's own GGUF token
//! pieces (`tokenizer.ggml.tokens`).
//!
//! - Without `--chat` the ids are a raw completion prefix and generation runs to `n` tokens.
//! - With `--chat` the ids are the already-templated `ChatML` prompt (the `qwen2` and `qwen35`
//!   template, applied by the caller's tokenizer) and the model's end-of-turn token
//!   (`tokenizer.ggml.eos_token_id`) stops generation.
//! - `--kernel q8act` (default) is the int8-activation path every throughput receipt measures;
//!   `exact` is the i128 reference path, about an order of magnitude slower.
//! - Sampling is greedy (`argmax_fixed` inside `next_token_state`); there is no temperature.
//! - The completion goes to stdout as it is produced. Prompt ids, throughput and the stop reason go
//!   to stderr, so `generate … > out.txt` captures the text alone.
//!
//! Domain: the prompt and `n` must fit the model's KV capacity (`Engine::state` refuses
//! otherwise); every prompt id must be below the model's vocabulary; an empty prompt is refused;
//! the model must carry its token pieces.
//!
//! Cost, in engine steps: prefill is one pass over P prompt tokens, decode is at most `n` steps,
//! so P + n steps in time and P + n KV positions in space. Detokenising is O(1) per generated
//! token because only the bytes pending since the last complete UTF-8 character are decoded.

use std::error::Error;
use std::io::{Read, Write};
use std::process::ExitCode;
use std::time::Instant;

use apeiron::engine::loader::Engine;
use apeiron::engine::KernelMode;
use apeiron::format::gguf::{GVal, Gguf, GgufHeader};

struct Args {
    model: String,
    prompt_ids: Option<String>,
    n: usize,
    chat: bool,
    mode: KernelMode,
    dump_ids: Option<String>,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut a = Args {
        model: String::new(),
        prompt_ids: None,
        n: 64,
        chat: false,
        mode: KernelMode::Q8Act,
        dump_ids: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => a.model = val()?,
            "--prompt-ids" => a.prompt_ids = Some(val()?),
            "--n" => a.n = val()?.parse()?,
            "--dump-ids" => a.dump_ids = Some(val()?),
            "--kernel" => {
                a.mode = match val()?.as_str() {
                    "exact" => KernelMode::Exact,
                    "q8act" => KernelMode::Q8Act,
                    other => return Err(format!("--kernel is q8act|exact, got {other:?}").into()),
                }
            }
            "--chat" => a.chat = true,
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if a.model.is_empty() {
        return Err("--model is required".into());
    }
    Ok(a)
}

/// The `tokenizer.ggml.tokens` string array of a GGUF header, the pieces in id order, or `None`
/// when the file carries no token array.
fn pieces(h: &GgufHeader) -> Option<Vec<String>> {
    let GVal::Arr(_, vals) = h.meta("tokenizer.ggml.tokens")? else {
        return None;
    };
    Some(
        vals.iter()
            .map(|v| String::from_utf8_lossy(v.as_bytes().unwrap_or(&[])).into_owned())
            .collect(),
    )
}

/// The text of `ids` over the GGUF's own pieces: concatenated, the byte-level BPE space marker
/// `Ġ` read back as a space and `Ċ` as a newline. Panics when an id leaves the vocabulary —
/// the prompt ids were checked against `vocab_size` and generated ids come from the model's head.
fn decode(pieces: &[String], ids: &[u32]) -> String {
    let mut s = String::new();
    for &id in ids {
        s.push_str(
            pieces
                .get(usize::try_from(id).expect("id fits usize"))
                .unwrap_or_else(|| panic!("id {id} left the vocabulary")),
        );
    }
    s.replace('Ġ', " ").replace('Ċ', "\n")
}

fn run(a: &Args) -> Result<(), Box<dyn Error>> {
    let ids_text = if let Some(path) = &a.prompt_ids {
        std::fs::read_to_string(path)?
    } else {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        s
    };
    let ids: Vec<u32> = ids_text
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if ids.is_empty() {
        return Err("the prompt is empty".into());
    }

    let gguf = Gguf::open(&a.model)?;
    let pieces = pieces(&gguf.header)
        .ok_or_else(|| "the model carries no tokenizer.ggml.tokens".to_string())?;
    let engine = Engine::open(&a.model)?;
    let vocab = engine.config.vocab_size;
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(format!("prompt id {bad} >= model vocabulary {vocab}").into());
    }
    // A chat reply ends at the end-of-turn token; a raw completion runs to `n`.
    let stop = if a.chat {
        let Some(eos) = gguf.header.meta_i64("tokenizer.ggml.eos_token_id") else {
            return Err("--chat needs the model's tokenizer.ggml.eos_token_id"
                .to_string()
                .into());
        };
        Some(u32::try_from(eos).map_err(|_| format!("eos token id {eos} left u32"))?)
    } else {
        None
    };
    eprintln!("prompt_ids    {} tokens", ids.len());

    let mut st = engine.state(ids.len() + a.n)?;
    let t0 = Instant::now();
    let mut next = engine.prefill_state(&mut st, &ids, a.mode)?;
    let prefill = t0.elapsed().as_secs_f64();

    let out = std::io::stdout();
    let mut out = out.lock();
    // Token bytes can split a UTF-8 character; hold ids until they decode without a replacement.
    let mut pending: Vec<u32> = Vec::new();
    let mut produced_ids: Vec<u32> = Vec::new();
    let mut produced = 0usize;
    let mut reason = "length";
    let t1 = Instant::now();
    while produced < a.n {
        if Some(next) == stop {
            reason = "end-of-turn";
            break;
        }
        pending.push(next);
        produced_ids.push(next);
        produced += 1;
        let piece = decode(&pieces, &pending);
        if !piece.ends_with('\u{FFFD}') {
            out.write_all(piece.as_bytes())?;
            out.flush()?;
            pending.clear();
        }
        if produced < a.n {
            next = engine.next_token_state(&mut st, next, a.mode)?;
        }
    }
    if !pending.is_empty() {
        out.write_all(decode(&pieces, &pending).as_bytes())?;
    }
    writeln!(out)?;
    if let Some(path) = &a.dump_ids {
        let mut f = std::fs::File::create(path)?;
        for id in &produced_ids {
            writeln!(f, "{id}")?;
        }
        eprintln!("dumped_ids    {} -> {path}", produced_ids.len());
    }
    let decode_t = t1.elapsed().as_secs_f64();

    #[allow(clippy::cast_precision_loss, reason = "display ratios")]
    {
        eprintln!(
            "prefill       {prefill:.3} s, {:.2} tok/s",
            ids.len() as f64 / prefill
        );
        eprintln!(
            "decode        {decode_t:.3} s, {:.2} tok/s ({produced} tokens, stop: {reason})",
            produced as f64 / decode_t
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let result = parse_args().and_then(|a| run(&a));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("generate: {e}");
            ExitCode::FAILURE
        }
    }
}
