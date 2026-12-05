//! Count-gate tune sampling and the gate fit.

use crate::*;

/// The sampled tune tokens, cached so the line search does not re-query the bank.
///
/// The gate objective depends on the evidence of every candidate, and the bank's evidence is fixed
/// once the fit finishes. Caching the sample turns each line-search pass from `tokens · heads`
/// random bucket reads into arithmetic over `candidates · heads`, which is the difference between
/// eleven minutes and a few seconds on the 200 MB probe.
pub(crate) struct Tune {
    /// Concatenated `p0` of each candidate.
    pub(crate) p0: Vec<f32>,
    /// Concatenated evidence, `heads` values per candidate.
    pub(crate) g: Vec<f32>,
    /// One record per sampled token.
    pub(crate) spans: Vec<Span>,
    pub(crate) bytes: u64,
}

/// Where one sampled token's candidates start, and what the target was.
pub(crate) struct Span {
    pub(crate) start: u32,
    pub(crate) m: u16,
    /// The target's candidate index, or `-1` when the bank did not return it.
    pub(crate) y: i32,
    /// The target's unigram probability, used when it is not a candidate.
    pub(crate) unit: f64,
}

/// Walk the tune range once and cache every `stride`-th token's candidates and evidence.
#[allow(
    clippy::too_many_arguments,
    reason = "the tune walk's geometry: the frozen tables, the ranges, the gate width, the base \
              fold, the cache slot, the match heads and their stream"
)]
pub(crate) fn sample_tune(
    bank: &TokenBank,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    heads: usize,
    kn: Option<&TokenKn>,
    cache: Option<usize>,
    matches: &[MatchHead],
    fit: &[u32],
    stride: u64,
    workers: usize,
) -> Tune {
    let workers = workers.clamp(1, ranges.len().max(1));
    if workers == 1 {
        return sample_tune_chunk(
            bank, tokens, ranges, heads, kn, cache, matches, fit, stride, 0,
        );
    }
    // The stride is global over the tune stream, so a worker starts at the global index of its
    // first range. The sampled set is then identical to the sequential walk, and the parts are
    // concatenated in stream order, which leaves the gate fit bit-identical.
    let total: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let target = total.div_ceil(workers as u64);
    let mut bounds = Vec::with_capacity(workers + 1);
    bounds.push(0usize);
    let mut chunk_tokens = 0u64;
    for (index, &(a, b)) in ranges.iter().enumerate() {
        chunk_tokens += (b - a) as u64;
        if chunk_tokens >= target && bounds.len() < workers && index + 1 < ranges.len() {
            bounds.push(index + 1);
            chunk_tokens = 0;
        }
    }
    bounds.push(ranges.len());
    let mut bases = Vec::with_capacity(bounds.len());
    let mut base = 0u64;
    for pair in bounds.windows(2) {
        bases.push(base);
        base += ranges[pair[0]..pair[1]]
            .iter()
            .map(|&(a, b)| (b - a) as u64)
            .sum::<u64>();
    }
    let parts: Vec<Tune> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &ranges[pair[0]..pair[1]];
                scope.spawn(move || {
                    sample_tune_chunk(
                        bank, tokens, slice, heads, kn, cache, matches, fit, stride, base,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("tune worker"))
            .collect()
    });
    let mut tune = Tune {
        p0: Vec::new(),
        g: Vec::new(),
        spans: Vec::new(),
        bytes: 0,
    };
    for part in parts {
        let offset = tune.p0.len() as u32;
        tune.p0.extend_from_slice(&part.p0);
        tune.g.extend_from_slice(&part.g);
        for mut span in part.spans {
            span.start += offset;
            tune.spans.push(span);
        }
        tune.bytes += part.bytes;
    }
    tune
}

/// One worker's slice of the tune walk; `index_base` is the global index of its first token.
#[allow(
    clippy::too_many_arguments,
    reason = "one worker's slice of the tune walk: the frozen tables, the ranges, the gate width, \
              the base fold, the cache slot, the match heads and the stride offset"
)]
pub(crate) fn sample_tune_chunk(
    bank: &TokenBank,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    heads: usize,
    kn: Option<&TokenKn>,
    cache: Option<usize>,
    matches: &[MatchHead],
    fit: &[u32],
    stride: u64,
    index_base: u64,
) -> Tune {
    let mut tune = Tune {
        p0: Vec::new(),
        g: Vec::new(),
        spans: Vec::new(),
        bytes: 0,
    };
    let mut ctx = Context::default();
    let mut kn_ctx = KnContext::default();
    let mut doc_cache = DocCache::new(CACHE_WIDTH.load(std::sync::atomic::Ordering::Relaxed));
    let mut hits = Vec::with_capacity(256);
    let mut frame = Frame::new();
    let mut index = index_base;
    for &(a, b) in ranges {
        let doc = &tokens[a..b];
        ctx.reset_doc(doc_hash(doc));
        kn_ctx.reset();
        doc_cache.reset();
        for (t, &y) in doc.iter().enumerate() {
            if index.is_multiple_of(stride) {
                let read_base = match kn {
                    Some(kn) => Base::Kn(kn, kn.view(&kn_ctx)),
                    None => Base::Uni,
                };
                let locus = (!matches.is_empty() && heads > 0).then_some(MatchLocus {
                    heads: matches,
                    fit,
                    doc,
                    t,
                    slot0: heads - matches.len(),
                });
                fill(
                    bank,
                    &ctx,
                    &mut hits,
                    &mut frame,
                    heads,
                    cache.map(|slot| (&doc_cache, slot)),
                    locus,
                    read_base,
                );
                let m = frame.cand.len();
                let start = tune.p0.len() as u32;
                tune.p0
                    .extend(frame.p0[..m].iter().map(|&value| value as f32));
                for row in frame.g.iter().take(m) {
                    tune.g
                        .extend(row[..heads].iter().map(|&value| value as f32));
                }
                tune.spans.push(Span {
                    start,
                    m: m as u16,
                    y: frame
                        .cand
                        .binary_search(&y)
                        .map_or(-1, |ci| i32::try_from(ci).unwrap_or(-1)),
                    unit: read_base.prob(bank, y),
                });
                tune.bytes += u64::from(bank.meta().len[y as usize]);
            }
            index += 1;
            ctx.advance(y, bank.meta());
            if let Some(kn) = kn {
                kn_ctx.advance(y, kn.order(), kn.vocab());
            }
            if cache.is_some() {
                doc_cache.push(y);
            }
        }
    }
    tune
}

/// Fit the gate on the cached tune sample by gradient descent with a backtracking line search.
///
/// The objective is the mean negative log-likelihood of the read in nats per sampled token. The
/// gradient of a convex objective and a line search that accepts only a decrease make the fit
/// stable where a diagonal Newton step is not: a head that rarely fires has near-zero curvature
/// and would otherwise take an unbounded step.
pub(crate) fn fit_gate(tune: &Tune, lambda: &mut [f64], workers: usize) -> u64 {
    let heads = lambda.len();
    let mut trial = vec![0.0; heads];
    let (mut nll, mut grad) = nll_grad_cached(tune, lambda, workers);
    let count = tune.spans.len() as u64;
    let bytes = tune.bytes;
    let mut used = count;
    for iteration in 0..FIT_ITERS {
        let mut eta = 1.0;
        let mut accepted = false;
        for _ in 0..16 {
            for head in 0..heads {
                trial[head] =
                    (lambda[head] - eta * grad[head] / count.max(1) as f64).clamp(-10.0, 10.0);
            }
            let (trial_nll, _) = nll_grad_cached(tune, &trial, workers);
            if trial_nll < nll {
                lambda.copy_from_slice(&trial);
                nll = trial_nll;
                accepted = true;
                break;
            }
            eta *= 0.5;
        }
        if !accepted {
            break;
        }
        let bb = nll / std::f64::consts::LN_2 / bytes as f64;
        println!(
            "  iter {}: eta {:.4}, sample {:.4} b/B, lambda {}",
            iteration + 1,
            eta,
            bb,
            lambda
                .iter()
                .map(|weight| format!("{weight:.3}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let (next, next_grad) = nll_grad_cached(tune, lambda, workers);
        nll = next;
        grad = next_grad;
        used = count;
        if bytes == 0 {
            break;
        }
    }
    used
}

/// The summed negative log-likelihood and gradient over the cached sample, split across workers.
///
/// Each worker owns a contiguous span of samples and returns its own gradient; the parts are
/// summed. The sample is fixed, so this is the sequential objective up to addition order.
pub(crate) fn nll_grad_cached(tune: &Tune, lambda: &[f64], workers: usize) -> (f64, Vec<f64>) {
    let heads = lambda.len();
    if tune.spans.is_empty() {
        return (0.0, vec![0.0; heads]);
    }
    let workers = workers.clamp(1, tune.spans.len());
    if workers == 1 {
        return nll_grad_chunk(tune, lambda, &tune.spans);
    }
    let target = tune.spans.len().div_ceil(workers);
    let parts: Vec<(f64, Vec<f64>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = tune
            .spans
            .chunks(target)
            .map(|spans| scope.spawn(move || nll_grad_chunk(tune, lambda, spans)))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("gate worker"))
            .collect()
    });
    let mut nll = 0.0;
    let mut grad = vec![0.0; heads];
    for (part_nll, part_grad) in parts {
        nll += part_nll;
        for (total, part) in grad.iter_mut().zip(part_grad) {
            *total += part;
        }
    }
    (nll, grad)
}

/// The negative log-likelihood and gradient over one contiguous run of cached samples.
pub(crate) fn nll_grad_chunk(tune: &Tune, lambda: &[f64], spans: &[Span]) -> (f64, Vec<f64>) {
    let heads = lambda.len();
    let mut grad = vec![0.0; heads];
    let mut lifts = Vec::with_capacity(256);
    let mut nll = 0.0;
    for span in spans {
        let start = span.start as usize;
        let m = span.m as usize;
        lifts.clear();
        let mut z = 1.0;
        for ci in 0..m {
            let base = (start + ci) * heads;
            let mut lift = 0.0;
            for head in 0..heads {
                lift += lambda[head] * f64::from(tune.g[base + head]);
            }
            let lift = lift.min(EXP_CLAMP);
            lifts.push(lift);
            z += f64::from(tune.p0[start + ci]) * (lift.exp() - 1.0);
        }
        let p_y = match span.y {
            y if y >= 0 => {
                let ci = y as usize;
                f64::from(tune.p0[start + ci]) * lifts[ci].exp() / z
            }
            _ => span.unit / z,
        };
        nll += -p_y.max(f64::MIN_POSITIVE).ln();
        for ci in 0..m {
            let p = f64::from(tune.p0[start + ci]) * lifts[ci].exp() / z;
            let base = (start + ci) * heads;
            for head in 0..heads {
                grad[head] += p * f64::from(tune.g[base + head]);
            }
        }
        let y = span.y;
        if y >= 0 {
            let base = (start + y as usize) * heads;
            for head in 0..heads {
                grad[head] -= f64::from(tune.g[base + head]);
            }
        }
    }
    (nll, grad)
}
