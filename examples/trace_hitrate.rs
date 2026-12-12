//! Carried-selection hit rate and access statistics over a full-selection trace.
//!
//! Input: the `[moe-trace] <unix_ms> layer <l> expert <e> hit|miss` lines the serving
//! tier writes under `SERVEFOLD_TIER_TRACE=1` (see
//! `bench/moe-tier/real-traces/tier-trace-export.diff`). Every decode token walks the
//! layers 0..N in order and its experts are consecutive, so tokens reconstruct offline
//! by the layer-reset grouping — the same parse the miss-stream receipt uses.
//!
//! ```sh
//! cargo run --release --example trace_hitrate -- <trace-file> [--experts 256] [--k 8]
//! ```
//!
//! Reports: tokens, per-layer and aggregate carried-selection hit rate
//! (|E(L,t) ∩ E(L,t+1)| / |E(L,t+1)|), the access histogram (the mixed-quant
//! temperature evidence), and byte totals by kind.

use std::collections::{HashMap, HashSet};
use std::process::ExitCode;

#[derive(Debug, Clone, Copy)]
pub struct Access {
    pub ms: u128,
    pub layer: u32,
    pub expert: u32,
    pub hit: bool,
}

pub fn parse(path: &str) -> Result<Vec<Access>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("[moe-trace] ") else {
            continue;
        };
        let mut it = rest.split_whitespace();
        let ms: u128 = it
            .next()
            .ok_or_else(|| format!("{path}: short line {line:?}"))?
            .parse()
            .map_err(|e| format!("{path}: bad ms: {e}"))?;
        let layer = expect_u32(&mut it, "layer", line)?;
        let expert = expect_u32(&mut it, "expert", line)?;
        let hit = match it.next() {
            Some("hit") => true,
            Some("miss") => false,
            other => return Err(format!("{path}: bad kind {other:?} in {line:?}")),
        };
        out.push(Access {
            ms,
            layer,
            expert,
            hit,
        });
    }
    Ok(out)
}

fn expect_u32<'a, I: Iterator<Item = &'a str>>(
    it: &mut I,
    name: &str,
    line: &str,
) -> Result<u32, String> {
    let _label = it.next().ok_or_else(|| format!("short line {line:?}"))?;
    if _label != name {
        return Err(format!("expected {name}, found {_label:?} in {line:?}"));
    }
    it.next()
        .ok_or_else(|| format!("short line {line:?}"))?
        .parse()
        .map_err(|e| format!("bad {name}: {e}"))
}

/// Group the access stream into tokens: a new token starts when the layer number
/// does not increase (a reset to 0..), or on a clock gap over two seconds.
pub fn group_tokens(acc: &[Access]) -> Vec<Vec<&Access>> {
    let mut tokens: Vec<Vec<&Access>> = Vec::new();
    let mut cur: Vec<&Access> = Vec::new();
    let mut prev_layer = None;
    let mut prev_ms = None;
    for a in acc {
        let reset = match (prev_layer, prev_ms) {
            (Some(l), Some(m)) => a.layer < l || a.ms.saturating_sub(m) > 2000,
            _ => false,
        };
        if reset && !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
        cur.push(a);
        prev_layer = Some(a.layer);
        prev_ms = Some(a.ms);
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// One parsed ROUTE_TRACE record: the fixed-width binary record the serving engine
/// appends under `SERVEFOLD_ROUTE_TRACE_FILE` (1086 bytes, little-endian — see the
/// format table atop `serving/peregrine/src/serve/model/moe.rs` on `peewee/route-trace`).
#[derive(Debug, Clone)]
pub struct RouteRecord {
    pub token: u32,
    pub layer: u32,
    /// `(expert id, router weight)` in router-score order; zero-weight padding dropped.
    pub topk: Vec<(u32, f32)>,
    /// The layer's 256 router logits for the token, before the top-k.
    pub logits: Vec<f32>,
}

/// The record size: 4+4+4+2 header, 8 × 6 bytes of top-k, 1024 bytes of logits.
pub const ROUTE_RECORD_BYTES: usize = 1086;

/// Parse a `SERVEFOLD_ROUTE_TRACE_FILE` binary stream. `usize::from(le)` everywhere via
/// explicit widening; a trailing partial record (a `_exit`-lost tail) is ignored, per the
/// logger's own contract that only complete `write_all`s land.
pub fn parse_route_trace(path: &str) -> Result<Vec<RouteRecord>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if raw.len() % ROUTE_RECORD_BYTES != 0 {
        eprintln!(
            "{path}: {} bytes is not a multiple of {ROUTE_RECORD_BYTES}; the trailing \
             partial record is dropped",
            raw.len()
        );
    }
    let n = raw.len() / ROUTE_RECORD_BYTES;
    let mut out = Vec::with_capacity(n);
    for r in 0..n {
        let b = &raw[r * ROUTE_RECORD_BYTES..(r + 1) * ROUTE_RECORD_BYTES];
        let token = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let layer = u16::from_le_bytes([b[12], b[13]]);
        let mut topk = Vec::with_capacity(8);
        for i in 0..8 {
            let at = 14 + i * 6;
            let eid = u16::from_le_bytes([b[at], b[at + 1]]);
            let w = f32::from_le_bytes([b[at + 2], b[at + 3], b[at + 4], b[at + 5]]);
            if w != 0.0 {
                topk.push((u32::from(eid), w));
            }
        }
        let mut logits = Vec::with_capacity(256);
        for i in 0..256 {
            let at = 62 + i * 4;
            logits.push(f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]));
        }
        out.push(RouteRecord {
            token,
            layer: u32::from(layer),
            topk,
            logits,
        });
    }
    Ok(out)
}

/// Group parsed records into per-token per-layer expert sets, keyed by the logger's own
/// `token_index` — no ordering heuristic needed.
pub fn route_sets(records: &[RouteRecord]) -> Vec<(u32, HashMap<u32, HashSet<u32>>)> {
    let mut order: Vec<u32> = Vec::new();
    let mut by_token: HashMap<u32, HashMap<u32, HashSet<u32>>> = HashMap::new();
    for r in records {
        let tok = by_token.entry(r.token).or_insert_with(|| {
            order.push(r.token);
            HashMap::new()
        });
        tok.entry(r.layer)
            .or_default()
            .extend(r.topk.iter().map(|(e, _)| *e));
    }
    order
        .into_iter()
        .map(|t| (t, by_token.remove(&t).unwrap_or_default()))
        .collect()
}

/// The report lines over already-grouped sets — the single implementation both the
/// text-trace path and the ROUTE_TRACE path report through. The access histogram and
/// the hit/miss split arrive as arguments because a ROUTE_TRACE stream records every
/// selection (no hit/miss distinction) while a text trace carries it per line.
pub fn rate_lines_sets(
    sets: &[HashMap<u32, HashSet<u32>>],
    k: usize,
    experts: usize,
    counts: Option<&HashMap<(u32, u32), usize>>,
    miss_hit: Option<(usize, usize)>,
) -> Vec<String> {
    let mut out = Vec::new();

    // Carried-selection (the apeiron tier's default): layer L's executed set at token t
    // predicts layer L + 1's set at the same token — |E(L,t) ∩ E(L+1,t)| / |E(L+1,t)|.
    // The temporal variant (MoE-Infinity's shape) carries the same layer across tokens:
    // |E(L,t) ∩ E(L,t+1)| / |E(L,t+1)|. Both aggregate and per layer.
    let mut per_adj: HashMap<u32, (usize, usize)> = HashMap::new();
    let mut per_tmp: HashMap<u32, (usize, usize)> = HashMap::new();
    let ((mut adj_h, mut adj_t), (mut tmp_h, mut tmp_t)) = ((0usize, 0usize), (0usize, 0usize));
    for (ti, tok) in sets.iter().enumerate() {
        // adjacency: within this token
        let mut layers: Vec<u32> = tok.keys().copied().collect();
        layers.sort_unstable();
        for w in layers.windows(2) {
            let (l0, l1) = (w[0], w[1]);
            if l1 != l0 + 1 {
                continue;
            }
            let (a, b) = (&tok[&l0], &tok[&l1]);
            let h = a.intersection(b).count();
            adj_h += h;
            adj_t += b.len();
            let e = per_adj.entry(l1).or_default();
            *e = (e.0 + h, e.1 + b.len());
        }
        // temporal: same layer, next token
        if ti + 1 < sets.len() {
            for (layer, cur_set) in tok {
                if let Some(next_set) = sets[ti + 1].get(layer) {
                    let h = cur_set.intersection(next_set).count();
                    tmp_h += h;
                    tmp_t += next_set.len();
                    let e = per_tmp.entry(*layer).or_default();
                    *e = (e.0 + h, e.1 + next_set.len());
                }
            }
        }
    }
    // Report-only ratios; the tier never reads them.
    #[allow(clippy::cast_precision_loss, reason = "report-only ratios")]
    let pct = |h: usize, t: usize| -> f64 { h as f64 / t.max(1) as f64 * 100.0 };
    out.push(format!(
        "carried-selection (adjacent layer, same token): {adj_h}/{adj_t} = {:.1} %",
        pct(adj_h, adj_t)
    ));
    out.push(format!(
        "temporal carry (same layer, next token): {tmp_h}/{tmp_t} = {:.1} %",
        pct(tmp_h, tmp_t)
    ));
    let mut rows: Vec<(u32, usize, usize)> = per_adj
        .into_iter()
        .map(|(layer, (h, t))| (layer, h, t))
        .collect();
    rows.sort_unstable();
    for (layer, h, t) in rows.iter().take(8) {
        out.push(format!(
            "  adj layer {layer}: {h}/{t} = {:.1} %",
            pct(*h, *t)
        ));
    }
    if rows.len() > 8 {
        out.push(format!("  … {} more layers", rows.len() - 8));
    }

    // Access histogram: the mixed-quant HOT/WARM/COLD evidence.
    let hist: Vec<usize> = match counts {
        Some(c) => {
            let mut h: Vec<usize> = c.values().copied().collect();
            h.sort_unstable();
            h
        }
        None => Vec::new(),
    };
    if let Some(hist) = (counts.is_some()).then_some(hist).filter(|h| !h.is_empty()) {
        let n = hist.len();
        let sum: usize = hist.iter().sum();
        let hot: usize = hist[n - n / 4..].iter().sum();
        // The ratios are a host-side report; f64 rounding cannot change a tier decision.
        #[allow(clippy::cast_precision_loss, reason = "report-only ratios")]
        let (hot_share, k_share) = (
            hot as f64 / sum.max(1) as f64 * 100.0,
            k as f64 / experts as f64 * 100.0,
        );
        out.push(format!(
            "distinct (layer, expert): {n}; top-25 % access share {hot_share:.1} %; k budget share {k_share:.1} %"
        ));
    }

    // Bytes: misses fetched 1966080 B each on the 35B; hits nothing from disk.
    if let Some((misses, hit_n)) = miss_hit {
        out.push(format!(
            "accesses: {hit_n} hits, {misses} misses; cold bytes ~ {} MiB",
            misses * 1966080 / 1048576
        ));
    }
    out
}

/// The text-trace convenience wrapper: group, count, and report in one call.
pub fn rate_lines(acc: &[Access], k: usize, experts: usize) -> Vec<String> {
    let tokens = group_tokens(acc);
    let sets: Vec<HashMap<u32, HashSet<u32>>> = tokens
        .iter()
        .map(|tok| {
            let mut m: HashMap<u32, HashSet<u32>> = HashMap::new();
            for a in tok {
                m.entry(a.layer).or_default().insert(a.expert);
            }
            m
        })
        .collect();
    let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
    for a in acc {
        *counts.entry((a.layer, a.expert)).or_default() += 1;
    }
    let misses = acc.iter().filter(|a| !a.hit).count();
    let hit_n = acc.iter().filter(|a| a.hit).count();
    rate_lines_sets(&sets, k, experts, Some(&counts), Some((misses, hit_n)))
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut route_trace = false;
    let mut path = String::new();
    let mut experts = 256usize;
    let mut k = 8usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--route-trace" => route_trace = true,
            "--experts" => {
                experts = args.next().and_then(|v| v.parse().ok()).unwrap_or(experts);
            }
            "--k" => {
                k = args.next().and_then(|v| v.parse().ok()).unwrap_or(k);
            }
            other if path.is_empty() => path = other.to_string(),
            other => {
                eprintln!("unknown arg {other}");
                return ExitCode::from(2);
            }
        }
    }
    if path.is_empty() {
        eprintln!("usage: trace_hitrate <trace-file> [--route-trace] [--experts N] [--k K]");
        return ExitCode::from(2);
    }
    if route_trace {
        let records = match parse_route_trace(&path) {
            Ok(r) if !r.is_empty() => r,
            Ok(_) => {
                println!("{path}: no complete ROUTE_TRACE records");
                return ExitCode::from(1);
            }
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(2);
            }
        };
        let grouped = route_sets(&records);
        println!(
            "route-trace {path}: {} records, {} tokens, layers 0..{}",
            records.len(),
            grouped.len(),
            grouped
                .iter()
                .flat_map(|(_, s)| s.keys())
                .max()
                .copied()
                .unwrap_or(0)
                + 1
        );
        let sets: Vec<HashMap<u32, HashSet<u32>>> = grouped.into_iter().map(|(_, s)| s).collect();
        for line in rate_lines_sets(&sets, k, experts, None, None) {
            println!("{line}");
        }
        return ExitCode::SUCCESS;
    }
    let acc = match parse(&path) {
        Ok(a) if !a.is_empty() => a,
        Ok(_) => {
            println!("no [moe-trace] lines in {path}");
            return ExitCode::from(1);
        }
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let tokens = group_tokens(&acc);
    println!(
        "trace {path}: {} accesses, {} tokens, layers 0..{}",
        acc.len(),
        tokens.len(),
        acc.iter().map(|a| a.layer).max().unwrap_or(0) + 1
    );
    for line in rate_lines(&acc, k, experts) {
        println!("{line}");
    }
    ExitCode::SUCCESS
}
