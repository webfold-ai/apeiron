//! Held-out bits per UTF-8 byte for a frozen KN table.
//!
//! Run:
//! `cargo run --release --locked --example bench_bpb -- --fit <train.tok>
//!  --val <held-out.tok> --tokenizer <tokenizer.json> [--kn 5] [--threads N]
//!  [--out <per-doc.jsonl>]`
//!
//! Both streams are little-endian `u32` ids with `u32::MAX` after each document, as written by
//! `token_bank pretok`. The context resets at every document, so probability never crosses a
//! conversation boundary. The score is
//!
//! ```text
//! b/B = Σ_docs Σ_tokens −log2 P(token | doc prefix)  /  Σ_docs UTF-8 bytes
//! ```
//!
//! The denominator is the byte length of each token from the tokenizer, which sums to the UTF-8
//! bytes of the document text. A unigram fit on the same `--fit` (`--kn 1`) is the floor; it
//! removes the corpus's own word frequencies from the comparison, so the difference is what the
//! context adds.
//!
//! The fit is the same `TokenKn` the product reads: `DEFAULT_ALPHA`, `DEFAULT_DISCOUNT`, and
//! `min_total = 1`. The val text is never fitted and no weight is tuned on it. This is not
//! `token_bank convex`, which reserves the first half of val for mixture tuning; every val document
//! here is scored.
//!
//! # Complexity
//!
//! Fit is `O(tokens · order / threads)` inserts. Scoring is `O(val tokens · order)` reads and
//! `O(vocab)` space for the byte table, plus one line per document.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "token and byte counts are far below 2^53; the report is f64 and indices are usize"
)]

use std::error::Error;
use std::io::{BufWriter, Write};
use std::time::Instant;

use apeiron::format::bpe::Bpe;
use apeiron::token_kn::{KnContext, TokenKn, DEFAULT_ALPHA, DEFAULT_DISCOUNT};

struct Args {
    fit: String,
    val: String,
    tokenizer: String,
    out: Option<String>,
    order: usize,
    threads: usize,
    limit_docs: Option<usize>,
}

#[allow(
    clippy::too_many_lines,
    reason = "the fit, the document loop and the pooled/per-document report share one receipt"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let fit = read_u32s(&args.fit)?;
    let fit_ranges = doc_ranges(&fit);
    let fit_docs: Vec<&[u32]> = fit_ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let max_id = fit
        .iter()
        .filter(|&&token| token != u32::MAX)
        .copied()
        .max()
        .unwrap_or(0);
    let vocab = max_id
        .checked_add(1)
        .ok_or("the token stream has no room for a vocabulary")?;
    let bpe = Bpe::from_tokenizer_json(&args.tokenizer)?;
    if bpe.vocab_size() < vocab as usize {
        return Err(format!(
            "tokenizer has {} ids, stream needs {vocab}",
            bpe.vocab_size()
        )
        .into());
    }
    let mut token_bytes = vec![0u32; vocab as usize];
    for (id, width) in token_bytes.iter_mut().enumerate() {
        *width = bpe.decode_bytes(&[id as u32])?.len() as u32;
    }
    let fit_tokens: usize = fit_docs.iter().map(|doc| doc.len()).sum();
    println!(
        "fit: {} docs, {} tokens, vocab {vocab}, order {}, threads {}",
        fit_docs.len(),
        fit_tokens,
        args.order,
        args.threads
    );
    let started = Instant::now();
    let mut kn = TokenKn::with_shards(
        args.order,
        vocab,
        DEFAULT_ALPHA,
        DEFAULT_DISCOUNT,
        args.threads,
    )
    .ok_or("KN order outside the packing domain")?;
    kn.fit_parallel(&fit_docs, args.threads)
        .ok_or("KN fit token outside the alphabet")?;
    kn.derive_discounts();
    kn.set_min_total(1);
    let table_bytes: usize = kn.table_bytes().iter().sum();
    println!(
        "fit: {:.1}s, {} entries, {} bytes ({:.3} GB), discounts {:?}",
        started.elapsed().as_secs_f64(),
        kn.table_len().iter().sum::<usize>(),
        table_bytes,
        table_bytes as f64 / 1e9,
        (1..args.order)
            .filter_map(|depth| kn.discounts(depth))
            .collect::<Vec<_>>()
    );

    let val = read_u32s(&args.val)?;
    let mut ranges = doc_ranges(&val);
    if let Some(limit) = args.limit_docs {
        ranges.truncate(limit);
    }
    let mut writer = match &args.out {
        Some(path) => Some(BufWriter::new(std::fs::File::create(path)?)),
        None => None,
    };
    let scoring = Instant::now();
    let mut total_bits = 0.0f64;
    let mut total_bytes = 0u64;
    let mut total_tokens = 0u64;
    let mut per_doc = Vec::with_capacity(ranges.len());
    for (index, &(start, end)) in ranges.iter().enumerate() {
        let doc = &val[start..end];
        let mut ctx = KnContext::default();
        let mut bits = 0.0f64;
        let mut bytes = 0u64;
        for &token in doc {
            if token >= vocab {
                return Err(format!(
                    "doc {index}: token {token} outside the fit vocabulary {vocab}"
                )
                .into());
            }
            let probability = kn.read_at(&ctx, token).ok_or("read outside the alphabet")?;
            bits -= probability.log2();
            bytes += u64::from(token_bytes[token as usize]);
            ctx.advance(token, args.order, vocab);
        }
        total_bits += bits;
        total_bytes += bytes;
        total_tokens += doc.len() as u64;
        per_doc.push((bits, bytes));
        if let Some(writer) = writer.as_mut() {
            writeln!(
                writer,
                "{{\"doc\":{index},\"tokens\":{},\"bytes\":{},\"bits\":{:.6},\"bpb\":{:.6}}}",
                doc.len(),
                bytes,
                bits,
                bits / bytes.max(1) as f64
            )?;
        }
    }
    if let Some(writer) = writer.as_mut() {
        writer.flush()?;
    }
    let bpb = total_bits / total_bytes.max(1) as f64;
    println!(
        "score: {:.1}s, {} docs, {total_tokens} tokens, {total_bytes} bytes, {:.6} b/B",
        scoring.elapsed().as_secs_f64(),
        ranges.len(),
        bpb
    );
    let mut ratios: Vec<f64> = per_doc
        .iter()
        .map(|&(bits, bytes)| bits / bytes.max(1) as f64)
        .collect();
    ratios.sort_by(f64::total_cmp);
    let pick = |q: f64| -> f64 {
        let index = ((ratios.len().saturating_sub(1)) as f64 * q).round() as usize;
        ratios.get(index).copied().unwrap_or(f64::NAN)
    };
    println!(
        "doc b/B p10 {:.4}, p50 {:.4}, p90 {:.4}, min {:.4}, max {:.4}",
        pick(0.10),
        pick(0.50),
        pick(0.90),
        ratios.first().copied().unwrap_or(f64::NAN),
        ratios.last().copied().unwrap_or(f64::NAN)
    );
    println!(
        "bits/token {:.4}, bytes/token {:.4}",
        total_bits / total_tokens.max(1) as f64,
        total_bytes as f64 / total_tokens.max(1) as f64
    );
    Ok(())
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        fit: String::new(),
        val: String::new(),
        tokenizer: String::new(),
        out: None,
        order: 5,
        threads: std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
        limit_docs: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => args.fit = value()?,
            "--val" => args.val = value()?,
            "--tokenizer" => args.tokenizer = value()?,
            "--out" => args.out = Some(value()?),
            "--kn" => args.order = value()?.parse()?,
            "--threads" => args.threads = value()?.parse()?,
            "--limit-docs" => args.limit_docs = Some(value()?.parse()?),
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if args.fit.is_empty() || args.val.is_empty() || args.tokenizer.is_empty() {
        return Err("--fit, --val and --tokenizer are required".into());
    }
    if args.order == 0 || args.order > apeiron::token_kn::MAX_ORDER {
        return Err(format!("--kn must be in 1..={}", apeiron::token_kn::MAX_ORDER).into());
    }
    if args.threads == 0 {
        return Err("--threads must be positive".into());
    }
    Ok(args)
}

fn read_u32s(path: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let raw = std::fs::read(path)?;
    if raw.len() % 4 != 0 {
        return Err(format!("{path} is not a u32 stream").into());
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn doc_ranges(tokens: &[u32]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 0..=tokens.len() {
        if i == tokens.len() || tokens[i] == u32::MAX {
            if i > start {
                out.push((start, i));
            }
            start = i + 1;
        }
    }
    out
}
