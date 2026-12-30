//! Count-primary hybrid: a 256-cluster head read from a Titans-style associative memory.
//!
//! Reads the per-token dump written by `token_bank --dump` (`u32 id, u16 bytes, f64 p_mix,
//! f64 p_base` in score order) and evaluates a convex mixture
//!
//! ```text
//! p(y) = (1 - lambda_t) p_count(y) + lambda_t q(c(y) | cell_{t-1}) p_uni(y | c(y))
//! ```
//!
//! which is a proper distribution: `q` sums to one over clusters and `p_uni(. | c)` sums to one
//! inside a cluster, so the mixture needs no normalizer over the vocabulary.
//!
//! Two memories, both linear, both updated after the token is scored:
//!
//! - `A` self-associative, `k = v = e(y_t)`. Its residual `s_t = ||A k - k||^2` uses only tokens
//!   up to `t`, so `s_{t-1}` gates the score at `t`. This is Titans' loss (`MainText/Methods.tex:29`)
//!   with `c = 1`; the gate reads the previous token's residual.
//! - `B` next-token associative, `k = e(y_t)`, `v = e(y_{t+1})`. Its read `r_t = B k` predicts the
//!   next token's embedding without seeing it, so `r_t` is the head's feature at `t + 1`.
//!
//! Grade: `measured` when a run prints a b/B.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "measurement harness: the tensor notation is single-letter, and the bit and token counters are far below 2^53"
)]

use std::error::Error;
use std::time::Instant;

type R<T> = Result<T, Box<dyn Error>>;

const GATE_BITS: usize = 8;

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn read_u32s(path: &str) -> R<Vec<u32>> {
    let bytes = std::fs::read(path)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("{path}: {} bytes is not a u32 stream", bytes.len()).into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

/// Documents are separated by `u32::MAX`, as in `token_bank`.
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

struct Dump {
    ids: Vec<u32>,
    lens: Vec<u16>,
    mix: Vec<f64>,
    base: Vec<f64>,
}

fn read_dump(path: &str) -> R<Dump> {
    const STRIDE: usize = 4 + 2 + 8 + 8;
    let bytes = std::fs::read(path)?;
    if !bytes.len().is_multiple_of(STRIDE) {
        return Err(format!("{path}: {} bytes is not a dump", bytes.len()).into());
    }
    let n = bytes.len() / STRIDE;
    let mut out = Dump {
        ids: Vec::with_capacity(n),
        lens: Vec::with_capacity(n),
        mix: Vec::with_capacity(n),
        base: Vec::with_capacity(n),
    };
    for r in bytes.as_chunks::<STRIDE>().0 {
        out.ids.push(u32::from_le_bytes([r[0], r[1], r[2], r[3]]));
        out.lens.push(u16::from_le_bytes([r[4], r[5]]));
        out.mix.push(f64::from_le_bytes(r[6..14].try_into()?));
        out.base.push(f64::from_le_bytes(r[14..22].try_into()?));
    }
    Ok(out)
}

/// Frozen token embedding: one symmetric co-occurrence pass projected to `dim` dimensions by a
/// fixed Rademacher code. Tokens with similar neighbours land close.
fn build_embedding(fit: &[u32], vocab: usize, dim: usize) -> Vec<f32> {
    let scale = 1.0 / (dim as f32).sqrt();
    let mut code = vec![0.0f32; vocab * dim];
    for id in 0..vocab {
        for d in 0..dim {
            let h = splitmix64((id as u64) << 20 | d as u64);
            code[id * dim + d] = if h & 1 == 0 { scale } else { -scale };
        }
    }
    let mut e = vec![0.0f32; vocab * dim];
    for w in fit.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a == u32::MAX || b == u32::MAX || a as usize >= vocab || b as usize >= vocab {
            continue;
        }
        let (a, b) = (a as usize * dim, b as usize * dim);
        for d in 0..dim {
            e[a + d] += code[b + d];
            e[b + d] += code[a + d];
        }
    }
    for id in 0..vocab {
        let row = &mut e[id * dim..id * dim + dim];
        let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in row.iter_mut() {
                *v /= norm;
            }
        } else {
            // A token absent from the fit stream keeps its code, so it still has a direction.
            for (d, v) in row.iter_mut().enumerate() {
                *v = code[id * dim + d];
            }
        }
    }
    e
}

/// k-means with cosine assignment on the unit sphere; returns centres and the hard assignment.
fn kmeans(
    e: &[f32],
    vocab: usize,
    dim: usize,
    k: usize,
    iters: usize,
    threads: usize,
) -> (Vec<f32>, Vec<u16>) {
    let mut centres = vec![0.0f32; k * dim];
    for c in 0..k {
        let pick = (splitmix64(0xC0FF_EE00 + c as u64) % vocab as u64) as usize;
        centres[c * dim..c * dim + dim].copy_from_slice(&e[pick * dim..pick * dim + dim]);
    }
    let mut assign = vec![0u16; vocab];
    for _ in 0..iters {
        let chunk = vocab.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t, a) in assign.chunks_mut(chunk).enumerate() {
                let centres = &centres;
                let base = t * chunk;
                handles.push(scope.spawn(move || {
                    for (i, slot) in a.iter_mut().enumerate() {
                        let row = &e[(base + i) * dim..(base + i) * dim + dim];
                        let mut best = 0usize;
                        let mut best_dot = f32::NEG_INFINITY;
                        for c in 0..k {
                            let cen = &centres[c * dim..c * dim + dim];
                            let dot: f32 = row.iter().zip(cen).map(|(x, y)| x * y).sum();
                            if dot > best_dot {
                                best_dot = dot;
                                best = c;
                            }
                        }
                        *slot = u16::try_from(best).expect("clusters fit u16");
                    }
                }));
            }
            for h in handles {
                h.join().expect("kmeans worker");
            }
        });
        let mut next = vec![0.0f32; k * dim];
        let mut count = vec![0u32; k];
        for id in 0..vocab {
            let c = assign[id] as usize;
            count[c] += 1;
            for d in 0..dim {
                next[c * dim + d] += e[id * dim + d];
            }
        }
        for c in 0..k {
            if count[c] > 0 {
                for d in 0..dim {
                    next[c * dim + d] /= count[c] as f32;
                }
            } else {
                next[c * dim..c * dim + dim].copy_from_slice(&centres[c * dim..c * dim + dim]);
            }
        }
        centres = next;
    }
    (centres, assign)
}

fn read_vec(m: &[f32], k: &[f32], dim: usize, out: &mut [f32]) {
    for d in 0..dim {
        let row = &m[d * dim..d * dim + dim];
        out[d] = row.iter().zip(k).map(|(a, b)| a * b).sum();
    }
}

fn delta_update(m: &mut [f32], k: &[f32], r: &[f32], v: &[f32], alpha: f32, dim: usize) {
    for d in 0..dim {
        let residual = r[d] - v[d];
        let row = &mut m[d * dim..d * dim + dim];
        for j in 0..dim {
            row[j] = alpha * row[j] - residual * k[j];
        }
    }
}

/// The `GATE_BITS`-bit cell of a read, one bit per fixed projection.
fn cell_of(r: &[f32], proj: &[f32], dim: usize) -> usize {
    let mut cell = 0usize;
    for b in 0..GATE_BITS {
        let p = &proj[b * dim..b * dim + dim];
        let dot: f32 = p.iter().zip(r).map(|(a, b)| a * b).sum();
        if dot > 0.0 {
            cell |= 1 << b;
        }
    }
    cell
}

#[allow(clippy::too_many_arguments)]
fn fit_head(
    fit: &[u32],
    ranges: &[(usize, usize)],
    e: &[f32],
    assign: &[u16],
    dim: usize,
    clusters: usize,
    alpha: f32,
    proj: &[f32],
    control_prev: bool,
    threads: usize,
) -> Vec<u64> {
    let cells = 1usize << GATE_BITS;
    let chunk = ranges.len().div_ceil(threads).max(1);
    let parts: Vec<Vec<u64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .chunks(chunk)
            .map(|slot| {
                scope.spawn(move || {
                    let mut counts = vec![0u64; cells * clusters];
                    let mut m = vec![0.0f32; dim * dim];
                    let mut r = vec![0.0f32; dim];
                    for &(a, b) in slot {
                        let doc = &fit[a..b];
                        m.fill(0.0);
                        for t in 0..doc.len().saturating_sub(1) {
                            let x = doc[t] as usize;
                            let y = doc[t + 1] as usize;
                            let k = &e[x * dim..x * dim + dim];
                            let v = &e[y * dim..y * dim + dim];
                            if control_prev {
                                r.copy_from_slice(k);
                            } else {
                                read_vec(&m, k, dim, &mut r);
                            }
                            let cell = cell_of(&r, proj, dim);
                            counts[cell * clusters + assign[y] as usize] += 1;
                            if !control_prev {
                                delta_update(&mut m, k, &r, v, alpha, dim);
                            }
                        }
                    }
                    counts
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("head worker"))
            .collect()
    });
    let mut counts = vec![0u64; cells * clusters];
    for part in parts {
        for (a, b) in counts.iter_mut().zip(part) {
            *a += b;
        }
    }
    counts
}

struct Opts {
    fit: String,
    val: String,
    dump: String,
    dim: usize,
    clusters: usize,
    window: usize,
    threads: usize,
    control_prev: bool,
    gate: Option<(f64, f64, f64)>,
}

fn parse() -> R<Opts> {
    let mut o = Opts {
        fit: String::new(),
        val: String::new(),
        dump: String::new(),
        dim: 64,
        clusters: 256,
        window: 1024,
        threads: 8,
        control_prev: false,
        gate: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--fit" => o.fit = value()?,
            "--val" => o.val = value()?,
            "--dump" => o.dump = value()?,
            "--dim" => o.dim = value()?.parse()?,
            "--clusters" => o.clusters = value()?.parse()?,
            "--window" => o.window = value()?.parse()?,
            "--threads" => o.threads = value()?.parse()?,
            "--control-prev" => o.control_prev = true,
            "--gate" => {
                let raw = value()?;
                let p: Vec<f64> = raw.split(',').map(str::parse).collect::<Result<_, _>>()?;
                if p.len() != 3 {
                    return Err("--gate takes S0,TAU,MAX".into());
                }
                o.gate = Some((p[0], p[1], p[2]));
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if o.fit.is_empty() || o.val.is_empty() || o.dump.is_empty() {
        return Err("--fit, --val and --dump are required".into());
    }
    if o.clusters >= 1 << 16 || o.dim == 0 {
        return Err("--clusters must fit u16 and --dim must be positive".into());
    }
    Ok(o)
}

fn main() -> R<()> {
    let o = parse()?;
    let started = Instant::now();
    let fit = read_u32s(&o.fit)?;
    let val = read_u32s(&o.val)?;
    let dump = read_dump(&o.dump)?;
    let vocab = fit
        .iter()
        .chain(val.iter())
        .copied()
        .filter(|&t| t != u32::MAX)
        .max()
        .ok_or("empty token stream")? as usize
        + 1;
    println!(
        "fit {:.1}M, val {:.1}M, dump {:.2}M tokens, vocab {vocab}, dim {}, clusters {}, window {}",
        fit.len() as f64 / 1e6,
        val.len() as f64 / 1e6,
        dump.ids.len() as f64 / 1e6,
        o.dim,
        o.clusters,
        o.window
    );

    let val_ranges = doc_ranges(&val);
    let val_tokens: u64 = val_ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let mut score_ranges = Vec::new();
    let mut seen = 0u64;
    for &(a, b) in &val_ranges {
        if seen >= val_tokens / 2 {
            score_ranges.push((a, b));
        }
        seen += (b - a) as u64;
    }
    let score_tokens: usize = score_ranges.iter().map(|&(a, b)| b - a).sum();
    if score_tokens != dump.ids.len() {
        return Err(format!(
            "dump has {} tokens, the score half has {score_tokens}",
            dump.ids.len()
        )
        .into());
    }
    let mut offset = 0usize;
    for &(a, b) in &score_ranges {
        for (j, &t) in val[a..b].iter().enumerate() {
            if t != dump.ids[offset + j] {
                return Err(format!("dump id mismatch at score token {}", offset + j).into());
            }
        }
        offset += b - a;
    }
    println!("dump ids align with the score half");

    let e = build_embedding(&fit, vocab, o.dim);
    println!("embedding {:.1}s", started.elapsed().as_secs_f64());
    let (centres, assign) = kmeans(&e, vocab, o.dim, o.clusters, 8, o.threads);
    println!(
        "kmeans {:.1}s, {} centres",
        started.elapsed().as_secs_f64(),
        centres.len() / o.dim
    );

    let mut uni = vec![0u64; vocab];
    for &t in &fit {
        if t != u32::MAX {
            uni[t as usize] += 1;
        }
    }
    let uni_total: f64 = uni.iter().map(|&c| c as f64).sum();
    let mut uni_c = vec![0.0f64; o.clusters];
    for id in 0..vocab {
        uni_c[assign[id] as usize] += uni[id] as f64;
    }

    let scale = 1.0 / (o.dim as f32).sqrt();
    let mut proj = vec![0.0f32; GATE_BITS * o.dim];
    for b in 0..GATE_BITS {
        for d in 0..o.dim {
            let h = splitmix64(0x5EED_0000 + (b * o.dim + d) as u64);
            proj[b * o.dim + d] = if h & 1 == 0 { scale } else { -scale };
        }
    }

    let alpha = 1.0 - 1.0 / o.window as f32;
    let fit_ranges = doc_ranges(&fit);
    let counts = fit_head(
        &fit,
        &fit_ranges,
        &e,
        &assign,
        o.dim,
        o.clusters,
        alpha,
        &proj,
        o.control_prev,
        o.threads,
    );
    println!("head fit {:.1}s", started.elapsed().as_secs_f64());

    let cells = 1usize << GATE_BITS;
    let mut cell_total = vec![0u64; cells];
    for cell in 0..cells {
        cell_total[cell] = counts[cell * o.clusters..(cell + 1) * o.clusters]
            .iter()
            .sum();
    }
    let empty = cell_total.iter().filter(|&&c| c == 0).count();
    println!("cells: {} of {cells} empty, median {} samples", empty, {
        let mut t = cell_total.clone();
        t.sort_unstable();
        t[cells / 2]
    });

    // Score: replay both memories, apply the mixture per candidate lambda.
    let lambdas = [0.0f64, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0];
    let mut bits = vec![0.0f64; lambdas.len()];
    let mut head_bits = 0.0f64;
    // `-log2 q(y) = -log2 q(c|cell) - log2 p_uni(y|c)`, so the head splits exactly into the
    // information the cell carries about the cluster and the entropy left inside the cluster.
    let mut bits_cluster = 0.0f64;
    let mut bits_within = 0.0f64;
    let mut s_sum = 0.0f64;
    let mut s_sq = 0.0f64;
    let mut s_n = 0u64;
    let mut bytes = 0u64;
    let mut tokens = 0u64;
    let mut zero = 0u64;
    let mut samples: Vec<(f32, f32)> = Vec::with_capacity(dump.ids.len());

    let mut m_a = vec![0.0f32; o.dim * o.dim];
    let mut m_b = vec![0.0f32; o.dim * o.dim];
    let mut ra = vec![0.0f32; o.dim];
    let mut rb = vec![0.0f32; o.dim];
    let mut s_prev = f32::NAN;
    let mut cell_prev = 0usize;
    let mut have;
    let mut cursor = 0usize;
    let mut gated_bits = 0.0f64;

    for &(a, b) in &score_ranges {
        let doc = &val[a..b];
        m_a.fill(0.0);
        m_b.fill(0.0);
        have = false;
        for t in 0..doc.len() {
            let id = doc[t] as usize;
            let k = &e[id * o.dim..id * o.dim + o.dim];
            if o.control_prev {
                rb.copy_from_slice(k);
            } else {
                read_vec(&m_b, k, o.dim, &mut rb);
            }
            let cell = cell_of(&rb, &proj, o.dim);
            read_vec(&m_a, k, o.dim, &mut ra);
            let s: f32 = ra
                .iter()
                .zip(k)
                .map(|(x, y)| {
                    let d = x - y;
                    d * d
                })
                .sum();

            let idx = cursor + t;
            let p = dump.mix[idx];
            let byt = u64::from(dump.lens[idx]);
            if p <= 0.0 {
                zero += 1;
                continue;
            }
            let bits_mix = -p.log2();
            let c = assign[id] as usize;
            let qc = if cell_total[cell_prev] > 0 {
                (counts[cell_prev * o.clusters + c] as f64 + 1.0)
                    / (cell_total[cell_prev] as f64 + o.clusters as f64)
            } else {
                uni_c[c] / uni_total
            };
            let qy = qc * (uni[id] as f64 / uni_c[c]).max(f64::MIN_POSITIVE);
            head_bits -= qy.log2();
            bits_cluster -= qc.log2();
            bits_within -= (uni[id] as f64 / uni_c[c]).max(f64::MIN_POSITIVE).log2();
            s_sum += f64::from(s);
            s_sq += f64::from(s) * f64::from(s);
            s_n += 1;
            if have {
                samples.push((s_prev, bits_mix as f32));
                let lam_gate = match o.gate {
                    Some((s0, tau, max)) => max / (1.0 + (-((f64::from(s_prev) - s0) / tau)).exp()),
                    None => 0.0,
                };
                let pg = (1.0 - lam_gate) * p + lam_gate * qy;
                if pg > 0.0 {
                    gated_bits -= pg.log2();
                }
            }
            for (i, &lam) in lambdas.iter().enumerate() {
                let ph = (1.0 - lam) * p + lam * qy;
                bits[i] -= ph.log2();
            }
            bytes += byt;
            tokens += 1;

            delta_update(&mut m_a, k, &ra, k, alpha, o.dim);
            if t + 1 < doc.len() {
                let nid = doc[t + 1] as usize;
                let v = &e[nid * o.dim..nid * o.dim + o.dim];
                delta_update(&mut m_b, k, &rb, v, alpha, o.dim);
            }
            s_prev = s;
            cell_prev = cell;
            have = true;
        }
        cursor += b - a;
    }

    println!(
        "score {tokens} tokens ({:.0}%) {:.1} MB, zero p {zero}",
        100.0 * tokens as f64 / dump.ids.len() as f64,
        bytes as f64 / 1e6
    );
    println!(
        "  head alone     {:.4} b/B = cluster {:.3} + within {:.3} b/token",
        head_bits / bytes as f64,
        bits_cluster / tokens as f64,
        bits_within / tokens as f64
    );
    let mean = s_sum / s_n as f64;
    let var = (s_sq / s_n as f64 - mean * mean).max(0.0);
    println!("  surprise s: mean {mean:.4}, sd {:.4}", var.sqrt());
    for (i, &lam) in lambdas.iter().enumerate() {
        println!("  lambda {lam:<5}   {:.4} b/B", bits[i] / bytes as f64);
    }
    if let Some((s0, tau, max)) = o.gate {
        println!(
            "  gate {s0}/{tau}/{max} {:.4} b/B",
            gated_bits / bytes as f64
        );
    }

    // Concentration: the share of bits carried by the most surprised tokens.
    samples.sort_by(|a, b| b.0.total_cmp(&a.0));
    let total: f64 = samples.iter().map(|&(_, b)| f64::from(b)).sum();
    for frac in [0.01, 0.05, 0.1, 0.2, 0.333, 0.5] {
        let n = (samples.len() as f64 * frac) as usize;
        let got: f64 = samples[..n].iter().map(|&(_, b)| f64::from(b)).sum();
        println!(
            "  top {:>5.1}% by s_(t-1): {:.2}% of bits",
            100.0 * frac,
            100.0 * got / total
        );
    }
    println!("hybrid wall {:.1}s", started.elapsed().as_secs_f64());
    Ok(())
}
