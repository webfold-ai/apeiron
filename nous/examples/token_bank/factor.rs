//! The count-only factorized experts: one pass over the live cells, then the ALS, count-softmax
//! and residual fits that read them.
//!
//! The cell snapshot is the order-`k` count tensor with its row total and, for the ALS target,
//! the KN log-probability. Every fit downstream is closed form or EM; none samples the token
//! stream, takes a gradient or needs a step size.
#![allow(clippy::too_many_arguments)]

use std::time::Instant;

use super::{
    CountCell, CountSoftmax, KnContext, KnResidual, LowRank, NsMode, SplitMix64, TokenKn, ALS_ALPHA,
};

/// Every knob the factorized fits read. Grouped so the call site names each one and the fit
/// function destructures the same names the block used before the split.
#[derive(Clone, Copy)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each bool is a distinct command-line flag; the struct is the parsed probe set"
)]
pub(crate) struct FactorArgs<'a> {
    pub(crate) kn: &'a TokenKn,
    pub(crate) kn_order: usize,
    pub(crate) vocab: u32,
    pub(crate) token_freq: &'a [u64],
    pub(crate) alpha: f64,
    pub(crate) threads: usize,
    pub(crate) fit_docs: &'a [&'a [u32]],
    pub(crate) val: &'a [u32],
    pub(crate) val_ranges: &'a [(usize, usize)],
    pub(crate) low_rank_flag: bool,
    pub(crate) low_probe: bool,
    pub(crate) low_ns: NsMode,
    pub(crate) low_d: usize,
    pub(crate) low_iters: usize,
    pub(crate) low_cells: usize,
    pub(crate) low_budget: f64,
    pub(crate) low_seed: u64,
    pub(crate) soft_flag: bool,
    pub(crate) soft_probe: bool,
    pub(crate) soft_d: usize,
    pub(crate) soft_iters: usize,
    pub(crate) soft_cells: usize,
    pub(crate) soft_budget: f64,
    pub(crate) soft_seed: u64,
    pub(crate) soft_seeds: usize,
    pub(crate) soft_eps: f32,
    pub(crate) soft_smooth: f32,
    pub(crate) soft_ds: &'a [usize],
    pub(crate) res_flag: bool,
    pub(crate) res_probe: bool,
    pub(crate) res_alpha: f64,
    pub(crate) res_ridge: f64,
    pub(crate) res_n: usize,
    pub(crate) res_gammas: &'a [f32],
}

/// The fitted experts the mixture pass reads.
pub(crate) struct Factors {
    pub(crate) low_rank: Option<LowRank>,
    /// The count softmax is fitted from the order-`k` count tensor and is the only member whose
    /// mixing proportions are a function of the *context*. It reaches the mixture when the caller
    /// opens a slot for it; `--soft` alone is the fit and its probe.
    pub(crate) count_softmax: Option<CountSoftmax>,
}

/// Run every requested factorized fit and its probe. Returns `None` when a probe fired and the
/// caller should stop before the mixture pass.
#[allow(
    clippy::large_types_passed_by_value,
    reason = "the knob block is 264 bytes of references and scalars, copied once by the destructuring"
)]
pub(crate) fn fit_factors(args: FactorArgs<'_>) -> Result<Option<Factors>, String> {
    let FactorArgs {
        kn,
        kn_order,
        vocab,
        token_freq,
        alpha,
        threads,
        fit_docs,
        val,
        val_ranges,
        low_rank_flag,
        low_probe,
        low_ns,
        low_d,
        low_iters,
        low_cells,
        low_budget,
        low_seed,
        soft_flag,
        soft_probe,
        soft_d,
        soft_iters,
        soft_cells,
        soft_budget,
        soft_seed,
        soft_seeds,
        soft_eps,
        soft_smooth,
        soft_ds,
        res_flag,
        res_probe,
        res_alpha,
        res_ridge,
        res_n,
        res_gammas,
    } = args;
    // The factorized experts' fits read the order-`k` count tensor, not the token stream: every
    // cell is a counted `(context, successor)` with its multiplicity. The bilinear ALS solves one
    // `d × d` block per context token; the count softmax only accumulates responsibilities.
    let cell_budget = if low_rank_flag { low_cells } else { soft_cells };
    let cells = if low_rank_flag || soft_flag || res_flag {
        let cells_started = Instant::now();
        let depth = kn_order - 1;
        let bits = kn.symbol_bits();
        let nnz = kn.table_len()[depth];
        let stride = if cell_budget == 0 || cell_budget >= nnz {
            1
        } else {
            nnz.div_ceil(cell_budget)
        };
        let capacity = if stride == 1 { nnz } else { cell_budget };
        let mut cells = Vec::with_capacity(capacity);
        let mut seen = 0usize;
        let mut read_ctx = KnContext::default();
        let decoded = kn
            .for_each_count(depth, |context, successor, count, total| {
                let index = seen;
                seen += 1;
                if !index.is_multiple_of(stride) || (cell_budget != 0 && cells.len() >= cell_budget)
                {
                    return;
                }
                let mut packed = 0u64;
                for &token in context {
                    packed = packed << bits | u64::from(token);
                }
                // The softmax fit reads the counts; only the ALS target needs the KN read.
                let target = if low_rank_flag {
                    read_ctx.reset();
                    for &token in context {
                        read_ctx.advance(token, kn_order, vocab);
                    }
                    match kn.read_at(&read_ctx, successor) {
                        Some(probability) => probability.ln() as f32,
                        None => return,
                    }
                } else {
                    0.0
                };
                cells.push(CountCell {
                    context: packed,
                    successor,
                    count,
                    total,
                    target,
                });
            })
            .is_some();
        if decoded {
            println!("factor cells: {} of {nnz} (stride {stride})", cells.len());
        } else {
            // An order whose packed width exceeds `u64` keys its levels by a rolling hash, and a hash
            // cannot be inverted into the context the factorized models read. Re-enumerate the same
            // quantity from the stream: the tensor is a count of `(context, successor)` over the fit
            // shard, so a walk keeps the first `cell_budget` distinct pairs in a different sampling
            // order than the table's.
            //
            // `O(fit tokens)` time, `O(cell_budget)` space. The kept rows are sorted, because a
            // `HashMap` iteration order is not reproducible and the fit must be.
            let cap = if cell_budget == 0 {
                usize::MAX
            } else {
                cell_budget
            };
            let mut rows: std::collections::HashMap<(u64, u32), u32> =
                std::collections::HashMap::new();
            let token_mask = (1u64 << bits) - 1;
            for doc in fit_docs {
                for position in depth..doc.len() {
                    let mut packed = 0u64;
                    for &token in &doc[position - depth..position] {
                        packed = packed << bits | u64::from(token);
                    }
                    let successor = doc[position];
                    let key = (packed, successor);
                    // A stream prefix would fit whatever the corpus opens with, so keep a
                    // deterministic hash sample of the distinct pairs. The stride is the table
                    // branch's, so both paths read the same fraction of the tensor.
                    if stride > 1 {
                        let hash = SplitMix64::new(
                            SplitMix64::new(packed ^ low_seed).next_u64() ^ u64::from(successor),
                        )
                        .next_u64();
                        if !hash.is_multiple_of(stride as u64) {
                            continue;
                        }
                    }
                    if rows.len() >= cap && !rows.contains_key(&key) {
                        continue;
                    }
                    let slot = rows.entry(key).or_insert(0);
                    *slot = slot.saturating_add(1);
                }
            }
            // A context's total is its kept mass, so `count / total` is the conditional of the kept
            // set exactly: a truncated context is truncated on both sides of the ratio.
            let mut totals: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
            for (&(context, _), &count) in &rows {
                let slot = totals.entry(context).or_insert(0);
                *slot = slot.saturating_add(count);
            }
            let mut ordered: Vec<((u64, u32), u32)> = rows.into_iter().collect();
            ordered.sort_unstable();
            cells.clear();
            cells.reserve(ordered.len());
            let mut read_ctx = KnContext::default();
            for ((context, successor), count) in ordered {
                // The fallback packed the context itself, so it can read the same ALS target the
                // table branch reads from `for_each_count`: the KN log-probability. Without this
                // the ALS fits zero and the read only learns to cancel the unigram.
                let target = if low_rank_flag {
                    read_ctx.reset();
                    for j in (0..depth).rev() {
                        let token = ((context >> (bits * j as u32)) & token_mask) as u32;
                        read_ctx.advance(token, kn_order, vocab);
                    }
                    let Some(probability) = kn.read_at(&read_ctx, successor) else {
                        continue;
                    };
                    probability.ln() as f32
                } else {
                    0.0
                };
                cells.push(CountCell {
                    context,
                    successor,
                    count,
                    total: totals.get(&context).copied().unwrap_or(count),
                    target,
                });
            }
            println!(
                "factor cells: {} over {} contexts from the stream (hashed fold, depth {depth})",
                cells.len(),
                totals.len()
            );
        }
        println!(
            "factor cells: {:.1}s",
            cells_started.elapsed().as_secs_f64()
        );
        cells
    } else {
        Vec::new()
    };
    let low_rank = if low_rank_flag {
        let depth = kn_order - 1;
        let bits = kn.symbol_bits();
        let mut model = LowRank::new(vocab, depth, low_d, low_seed)
            .ok_or("low rank dimensions outside their domain")?;
        // The bias is the smoothed unigram the same tensor counted, not a fitted parameter. The
        // ALS block then fits only the context correction to it, so the read starts at the
        // unigram and can only move mass between outputs.
        let total = token_freq.iter().sum::<u64>() as f64;
        let denominator = total + ALS_ALPHA * f64::from(vocab);
        let bias: Vec<f32> = token_freq
            .iter()
            .map(|&count| ((count as f64 + ALS_ALPHA) / denominator).ln() as f32)
            .collect();
        if !model.set_bias(&bias) {
            return Err("low rank bias outside its domain".into());
        }
        let report = model
            .fit_als(
                &cells,
                bits,
                low_iters,
                std::time::Duration::from_secs_f64(low_budget),
                threads,
                low_ns,
            )
            .ok_or("low rank ALS outside its domain")?;
        println!(
            "low rank als: k={depth} d={low_d}, {} params, {:.1} MB, {} iters {:?} nats, \
             {:.1}s fit",
            model.params(),
            model.bytes() as f64 / 1e6,
            report.iters,
            report
                .losses
                .iter()
                .map(|value| (value * 1000.0).round() / 1000.0)
                .collect::<Vec<_>>(),
            report.seconds,
        );
        if !report.cond.is_empty() {
            println!(
                "low rank gauge: condition numbers {:?}",
                report
                    .cond
                    .iter()
                    .map(|value| (value * 1e3).round() / 1e3)
                    .collect::<Vec<_>>(),
            );
        }
        Some(model)
    } else {
        None
    };
    let unigram: Vec<f32> = {
        let total = token_freq.iter().sum::<u64>() as f64;
        let denominator = total + alpha * f64::from(vocab);
        token_freq
            .iter()
            .map(|&count| ((count as f64 + alpha) / denominator) as f32)
            .collect()
    };
    let count_softmax = if soft_flag {
        let depth = kn_order - 1;
        let bits = kn.symbol_bits();
        let val_docs: Vec<&[u32]> = val_ranges.iter().map(|&(a, b)| &val[a..b]).collect();
        let ds: Vec<usize> = if soft_ds.is_empty() {
            vec![soft_d]
        } else {
            soft_ds.to_vec()
        };
        let mut last: Option<CountSoftmax> = None;
        for d in ds {
            let mut best: Option<(CountSoftmax, f64)> = None;
            for seed_index in 0..soft_seeds {
                let mut model =
                    CountSoftmax::new(vocab, depth, d, soft_seed.wrapping_add(seed_index as u64))
                        .ok_or("count softmax dimensions outside their domain")?;
                if !model.set_base(&unigram)
                    || !model.set_eps(soft_eps)
                    || !model.set_smooth(soft_smooth)
                {
                    return Err("count softmax base, eps or smooth outside its domain".into());
                }
                let report = model
                    .fit_em(
                        &cells,
                        bits,
                        soft_iters,
                        std::time::Duration::from_secs_f64(soft_budget),
                        threads,
                    )
                    .ok_or("count softmax EM outside its domain")?;
                println!(
                    "count softmax: k={depth} d={} seed {}/{}, {} cells, {} params, {:.1} MB, \
                     {} iters {:?} nats/token, {:.1}s",
                    model.d,
                    seed_index + 1,
                    soft_seeds,
                    cells.len(),
                    model.params(),
                    model.bytes() as f64 / 1e6,
                    report.iters,
                    report
                        .losses
                        .iter()
                        .map(|value| (value * 1000.0).round() / 1000.0)
                        .collect::<Vec<_>>(),
                    report.seconds,
                );
                let loss = report.losses.last().copied().unwrap_or(f64::INFINITY);
                if best.as_ref().is_none_or(|(_, best_loss)| loss < *best_loss) {
                    best = Some((model, loss));
                }
            }
            let model = best.map(|(model, _)| model);
            if soft_probe {
                if let Some(model) = model.as_ref() {
                    println!(
                        "soft probe d={}: train {:.4}, val {:.4} bits/token, norms {:?}",
                        model.d,
                        model.bits(fit_docs, 10_000).unwrap_or(f64::NAN),
                        model.bits(&val_docs, 10_000).unwrap_or(f64::NAN),
                        model.probe_norms()
                    );
                }
            }
            last = model;
        }
        last
    } else {
        None
    };
    if soft_probe {
        return Ok(None);
    }
    let residual = if res_flag {
        let softmax = count_softmax
            .as_ref()
            .ok_or("--kn-res needs the --soft factors")?;
        let mut model = KnResidual::new(vocab, softmax.d)
            .ok_or("kn residual dimensions outside their domain")?;
        let report = model
            .fit(
                &cells,
                kn.symbol_bits(),
                softmax,
                kn,
                kn_order,
                &unigram,
                res_alpha,
                res_ridge,
                threads,
            )
            .ok_or("kn residual fit outside its domain")?;
        println!(
            "kn residual: d={}, {} params, {:.1} MB, {} cells, {}/{} solved, rms {:.3} nats, \
             {:.1}s",
            softmax.d,
            model.params(),
            model.bytes() as f64 / 1e6,
            report.cells,
            report.solved,
            vocab,
            report.rms,
            report.seconds,
        );
        Some(model)
    } else {
        None
    };
    if res_probe {
        if let Some(model) = residual.as_ref() {
            let val_docs: Vec<&[u32]> = val_ranges.iter().map(|&(a, b)| &val[a..b]).collect();
            if let Some(probe) = model.sweep(
                &val_docs,
                kn,
                kn_order,
                count_softmax.as_ref().ok_or("--res-probe needs --soft")?,
                res_n,
                res_gammas,
            ) {
                println!(
                    "res probe: kn {:.4} bits/token over {} positions, max|V| {:.3}, mean s \
                     {:.3}, mean lnZ {:.3}",
                    probe.kn, probe.positions, probe.max_v, probe.mean_s, probe.mean_ln_z
                );
                for (gamma, bits) in &probe.corrected {
                    println!(
                        "res probe gamma {gamma:.2}: {bits:.4} bits/token, delta {:+.4}",
                        bits - probe.kn
                    );
                }
            }
        }
        return Ok(None);
    }
    if low_probe {
        if let Some(model) = low_rank.as_ref() {
            let val_docs: Vec<&[u32]> = val_ranges.iter().map(|&(a, b)| &val[a..b]).collect();
            println!(
                "low probe: train {:.4}, val {:.4} bits/token",
                model.bits(fit_docs, 10_000).unwrap_or(f64::NAN),
                model.bits(&val_docs, 10_000).unwrap_or(f64::NAN)
            );
            println!("low probe norms (E, V, b) = {:?}", model.probe_norms());
            if let Some(doc) = val_docs.first() {
                if doc.len() > 3 {
                    println!(
                        "low probe row (lse, target, max, min) = {:?}",
                        model.probe_logits(&doc[..3], doc[3])
                    );
                }
            }
        }
        return Ok(None);
    }

    Ok(Some(Factors {
        low_rank,
        count_softmax,
    }))
}
