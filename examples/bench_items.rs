//! Score lm-eval-format multiple-choice items with the count model's KN base.
//!
//! Run:
//! `cargo run --release --locked --example bench_items -- --fit <train.tok>
//!  --tokenizer <tokenizer.json> --items <items.tsv> --out <results.jsonl> [--kn 5]
//!  [--threads N] [--limit N]`
//!
//! The input is the tab-separated form written by `bench/tools/items_to_tsv.py`; the canonical
//! item files stay in the lm-evaluation-harness `prompt`/`continuation` JSONL schema. One row is
//! one candidate. The scorer fits the KN table once, then evaluates
//!
//! `Σ ln P(continuation_t | prompt, continuation_<t>)`
//!
//! with a separate BPE encoding of the prompt and the continuation. `acc` is the argmax of that
//! sum, `acc_norm` divides by the item's `norm_len` (the lm-eval rule), and `acc_tok` divides by
//! the continuation's token count. Ties go to the first candidate.
//!
//! This is the KN base, not the expert mixture: the first benchmark baseline is the floor the
//! chat expert has to beat. The table is fitted on `--fit`; the item text is never added to it.
//!
//! # Complexity
//!
//! Fit is `O(tokens · order / threads)` inserts. Scoring is `O((prompt + continuation) · order)`
//! per candidate and `O(vocab)` space for the token table, plus `O(total items)` for the rows.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "token and item counts are far below 2^53; the report is f64 and indices are usize"
)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as _;
use std::io::{BufWriter, Write};
use std::time::Instant;

use apeiron::format::bpe::Bpe;
use apeiron::token_kn::{KnContext, TokenKn, DEFAULT_ALPHA, DEFAULT_DISCOUNT};

struct Args {
    fit: String,
    tokenizer: String,
    items: String,
    out: String,
    order: usize,
    threads: usize,
    limit: Option<usize>,
    merge_cap: u32,
}

struct Row {
    task: String,
    item: usize,
    gold: usize,
    norm_len: usize,
    prompt: String,
    continuation: String,
}

struct Score {
    ll: f64,
    tokens: usize,
}

#[derive(Default, Clone, Copy)]
struct Stat {
    items: usize,
    acc: usize,
    acc_norm: usize,
    acc_tok: usize,
}

#[allow(
    clippy::too_many_lines,
    reason = "the fit, the item loop and the three metric accumulators share one report and one table"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let fit = read_u32s(&args.fit)?;
    let ranges = doc_ranges(&fit);
    let fit_docs: Vec<&[u32]> = ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let max_id = fit
        .iter()
        .filter(|&&token| token != u32::MAX)
        .copied()
        .max()
        .unwrap_or(0);
    let vocab = max_id
        .checked_add(1)
        .ok_or("the token stream has no room for a vocabulary")?;
    let bpe = Bpe::from_tokenizer_json(&args.tokenizer)?.with_merge_cap(args.merge_cap);
    if bpe.vocab_size() < vocab as usize {
        return Err(format!(
            "tokenizer has {} ids, stream needs {vocab}",
            bpe.vocab_size()
        )
        .into());
    }
    let tokens: usize = fit_docs.iter().map(|doc| doc.len()).sum();
    println!(
        "fit: {} docs, {} tokens, vocab {vocab}, order {}, threads {}",
        fit_docs.len(),
        tokens,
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

    let rows = read_rows(&args.items)?;
    let groups = group_rows(rows, args.limit);
    println!("items: {} groups", groups.len());
    let out = std::fs::File::create(&args.out)?;
    let mut out = BufWriter::new(out);
    let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
    let mut total = Stat::default();
    let scoring = Instant::now();
    for group in &groups {
        let (task, item, gold) = (&group[0].task, group[0].item, group[0].gold);
        let mut scores = Vec::with_capacity(group.len());
        for row in group {
            scores.push(score_candidate(
                &kn,
                &bpe,
                args.order,
                vocab,
                &row.prompt,
                &row.continuation,
            )?);
        }
        let best = |pick: &dyn Fn(&Score, usize) -> f64| -> usize {
            let mut index = 0usize;
            let mut value = pick(&scores[0], group[0].norm_len);
            for (candidate, score) in scores.iter().enumerate().skip(1) {
                let next = pick(score, group[candidate].norm_len);
                if next > value {
                    index = candidate;
                    value = next;
                }
            }
            index
        };
        let acc = best(&|score, _| score.ll) == gold;
        let acc_norm = best(&|score, norm| score.ll / norm as f64) == gold;
        let acc_tok = best(&|score, _| score.ll / score.tokens.max(1) as f64) == gold;
        let entry = stats.entry(task.clone()).or_default();
        entry.items += 1;
        entry.acc += usize::from(acc);
        entry.acc_norm += usize::from(acc_norm);
        entry.acc_tok += usize::from(acc_tok);
        total.items += 1;
        total.acc += usize::from(acc);
        total.acc_norm += usize::from(acc_norm);
        total.acc_tok += usize::from(acc_tok);
        let log_probs: Vec<String> = scores.iter().map(|s| format!("{:.6}", s.ll)).collect();
        writeln!(
            out,
            "{{\"task\":\"{}\",\"item\":{item},\"gold\":{gold},\"n\":{},\"ll\":[{}],\"acc\":{},\"acc_norm\":{},\"acc_tok\":{}}}",
            json_escape(task),
            group.len(),
            log_probs.join(","),
            acc,
            acc_norm,
            acc_tok
        )?;
    }
    out.flush()?;
    println!(
        "score: {:.1}s, {} candidates, {:.1} candidates/s",
        scoring.elapsed().as_secs_f64(),
        groups.iter().map(Vec::len).sum::<usize>(),
        groups.iter().map(Vec::len).sum::<usize>() as f64
            / scoring.elapsed().as_secs_f64().max(1e-9)
    );
    println!("task\titems\tacc\tacc_norm\tacc_tok");
    for (task, stat) in &stats {
        println!(
            "{task}\t{}\t{:.4}\t{:.4}\t{:.4}",
            stat.items,
            stat.acc as f64 / stat.items as f64,
            stat.acc_norm as f64 / stat.items as f64,
            stat.acc_tok as f64 / stat.items as f64
        );
    }
    println!(
        "all\t{}\t{:.4}\t{:.4}\t{:.4}",
        total.items,
        total.acc as f64 / total.items as f64,
        total.acc_norm as f64 / total.items as f64,
        total.acc_tok as f64 / total.items as f64
    );
    let mean = |field: fn(&Stat) -> usize| -> f64 {
        stats
            .values()
            .map(|stat| field(stat) as f64 / stat.items as f64)
            .sum::<f64>()
            / stats.len().max(1) as f64
    };
    println!(
        "task-mean acc {:.4}, acc_norm {:.4}, acc_tok {:.4} over {} tasks",
        mean(|stat| stat.acc),
        mean(|stat| stat.acc_norm),
        mean(|stat| stat.acc_tok),
        stats.len()
    );
    Ok(())
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        fit: String::new(),
        tokenizer: String::new(),
        items: String::new(),
        out: String::new(),
        order: 5,
        threads: std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
        limit: None,
        merge_cap: 32_768,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => args.fit = value()?,
            "--tokenizer" => args.tokenizer = value()?,
            "--items" => args.items = value()?,
            "--out" => args.out = value()?,
            "--kn" => args.order = value()?.parse()?,
            "--threads" => args.threads = value()?.parse()?,
            "--limit" => args.limit = Some(value()?.parse()?),
            "--merge-cap" => args.merge_cap = value()?.parse()?,
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if args.fit.is_empty()
        || args.tokenizer.is_empty()
        || args.items.is_empty()
        || args.out.is_empty()
    {
        return Err("--fit, --tokenizer, --items and --out are required".into());
    }
    if args.order == 0 || args.order > apeiron::token_kn::MAX_ORDER {
        return Err(format!("--kn must be in 1..={}", apeiron::token_kn::MAX_ORDER).into());
    }
    if args.threads == 0 {
        return Err("--threads must be positive".into());
    }
    Ok(args)
}

fn score_candidate(
    kn: &TokenKn,
    bpe: &Bpe,
    order: usize,
    vocab: u32,
    prompt: &str,
    continuation: &str,
) -> Result<Score, Box<dyn Error>> {
    let prompt_ids = bpe.encode(prompt)?;
    let continuation_ids = bpe.encode(continuation)?;
    if prompt_ids.is_empty() || continuation_ids.is_empty() {
        return Err("prompt or continuation encodes to no tokens".into());
    }
    if prompt_ids
        .iter()
        .chain(&continuation_ids)
        .any(|&id| id >= vocab)
    {
        return Err("item token outside the fit vocabulary".into());
    }
    let mut ctx = KnContext::default();
    for &token in &prompt_ids {
        ctx.advance(token, order, vocab);
    }
    let mut ll = 0.0f64;
    for &token in &continuation_ids {
        let probability = kn.read_at(&ctx, token).ok_or("read outside the alphabet")?;
        ll += probability.ln();
        ctx.advance(token, order, vocab);
    }
    Ok(Score {
        ll,
        tokens: continuation_ids.len(),
    })
}

fn group_rows(rows: Vec<Row>, limit: Option<usize>) -> Vec<Vec<Row>> {
    let mut groups: Vec<Vec<Row>> = Vec::new();
    for row in rows {
        match groups.last_mut() {
            Some(group)
                if group[0].task == row.task
                    && group[0].item == row.item
                    && group[0].gold == row.gold =>
            {
                group.push(row);
            }
            _ => groups.push(vec![row]),
        }
        if limit.is_some_and(|limit| groups.len() >= limit) {
            break;
        }
    }
    groups
}

fn read_rows(path: &str) -> Result<Vec<Row>, Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 6 {
            return Err(format!(
                "{path}:{}: expected 6 fields, got {}",
                line_number + 1,
                fields.len()
            )
            .into());
        }
        rows.push(Row {
            task: fields[0].to_string(),
            item: fields[1].parse()?,
            gold: fields[2].parse()?,
            norm_len: fields[3].parse()?,
            prompt: String::from_utf8(hex_decode(fields[4])?)?,
            continuation: String::from_utf8(hex_decode(fields[5])?)?,
        });
    }
    Ok(rows)
}

fn hex_decode(text: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    if !text.len().is_multiple_of(2) {
        return Err("hex field has an odd length".into());
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    let bytes = text.as_bytes();
    for pair in bytes.as_chunks::<2>().0 {
        let high = hex_digit(pair[0])?;
        let low = hex_digit(pair[1])?;
        out.push((high << 4) | low);
    }
    Ok(out)
}

fn hex_digit(byte: u8) -> Result<u8, Box<dyn Error>> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(format!("bad hex digit {:?}", byte as char).into()),
    }
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if control.is_control() => {
                let _ = write!(out, "\\u{:04x}", control as u32);
            }
            other => out.push(other),
        }
    }
    out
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
