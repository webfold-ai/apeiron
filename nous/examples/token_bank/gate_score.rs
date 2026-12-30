//! Count-gate frames, pooling and scoring.

use crate::*;

/// Accumulated counts and bit sums for one pass.
pub(crate) struct Stats {
    pub(crate) tokens: u64,
    pub(crate) bytes: u64,
    pub(crate) bits_uni: f64,
    pub(crate) bits_bi: f64,
    pub(crate) bits_eq: f64,
    pub(crate) bits_gate: f64,
    pub(crate) covered: u64,
    pub(crate) covered_by: [u64; MAX_HEADS],
    pub(crate) recall: [u64; 4],
    pub(crate) bits_single: [f64; MAX_HEADS],
    pub(crate) single_bytes: u64,
    pub(crate) opinion: [[f64; MAX_HEADS]; MAX_HEADS],
    pub(crate) signal: [[f64; MAX_HEADS]; MAX_HEADS],
    pub(crate) rank_tokens: u64,
    /// Candidate rows scored, summed over tokens: the read's support size.
    pub(crate) cands: u64,
}

impl Stats {
    pub(crate) fn new() -> Self {
        Self {
            tokens: 0,
            bytes: 0,
            bits_uni: 0.0,
            bits_bi: 0.0,
            bits_eq: 0.0,
            bits_gate: 0.0,
            covered: 0,
            covered_by: [0; MAX_HEADS],
            recall: [0; 4],
            bits_single: [0.0; MAX_HEADS],
            single_bytes: 0,
            opinion: [[0.0; MAX_HEADS]; MAX_HEADS],
            signal: [[0.0; MAX_HEADS]; MAX_HEADS],
            rank_tokens: 0,
            cands: 0,
        }
    }

    /// Add another pass's counts, including the rank covariance.
    pub(crate) fn merge(&mut self, other: &Self) {
        self.tokens += other.tokens;
        self.bytes += other.bytes;
        self.bits_uni += other.bits_uni;
        self.bits_bi += other.bits_bi;
        self.bits_eq += other.bits_eq;
        self.bits_gate += other.bits_gate;
        self.covered += other.covered;
        self.single_bytes += other.single_bytes;
        self.rank_tokens += other.rank_tokens;
        self.cands += other.cands;
        for (mine, theirs) in self.covered_by.iter_mut().zip(other.covered_by) {
            *mine += theirs;
        }
        for (mine, theirs) in self.recall.iter_mut().zip(other.recall) {
            *mine += theirs;
        }
        for (mine, theirs) in self.bits_single.iter_mut().zip(other.bits_single) {
            *mine += theirs;
        }
        for head in 0..MAX_HEADS {
            for other_head in 0..MAX_HEADS {
                self.opinion[head][other_head] += other.opinion[head][other_head];
                self.signal[head][other_head] += other.signal[head][other_head];
            }
        }
    }
}

/// The candidate set and the per-head evidence of the current context.
pub(crate) struct Frame {
    pub(crate) cand: Vec<u32>,
    pub(crate) p0: Vec<f64>,
    pub(crate) counts: Vec<[u16; MAX_HEADS]>,
    pub(crate) sums: [u64; MAX_HEADS],
    pub(crate) g: Vec<[f64; MAX_HEADS]>,
    pub(crate) lift: Vec<f64>,
}

impl Frame {
    pub(crate) fn new() -> Self {
        Self {
            cand: Vec::with_capacity(512),
            p0: Vec::with_capacity(512),
            counts: vec![[0; MAX_HEADS]; 512],
            sums: [0; MAX_HEADS],
            g: vec![[0.0; MAX_HEADS]; 512],
            lift: vec![0.0; 512],
        }
    }
}

/// The base distribution a read backs off to.
#[derive(Clone, Copy)]
#[allow(
    clippy::large_enum_variant,
    reason = "the view is built once per token and `Base` is `Copy`; boxing the variant would \
              put a heap allocation on the read path"
)]
pub(crate) enum Base<'a> {
    /// The add-one unigram.
    Uni,
    /// The token Kneser–Ney read under a frozen context view.
    Kn(&'a TokenKn, KnView),
}

impl Base<'_> {
    /// The base probability of `token`.
    pub(crate) fn prob(self, bank: &TokenBank, token: u32) -> f64 {
        match self {
            Base::Uni => bank.unigram(token).unwrap_or(0.0),
            Base::Kn(kn, view) => kn.read_view(&view, token).unwrap_or(0.0),
        }
    }
}

/// The match heads and the position they read.
#[derive(Clone, Copy)]
pub(crate) struct MatchLocus<'a> {
    pub(crate) heads: &'a [MatchHead],
    /// The stream the tables were fitted on, read to verify a stored context.
    pub(crate) fit: &'a [u32],
    /// The document being scored.
    pub(crate) doc: &'a [u32],
    /// The position in `doc`; the context ends here.
    pub(crate) t: usize,
    /// The gate slot of the first match head.
    pub(crate) slot0: usize,
}

/// Fill `frame` from `ctx`, reading only the first `heads` heads.
///
/// Returns each match head's prediction, in head order, for the coverage report.
#[allow(
    clippy::large_types_passed_by_value,
    clippy::too_many_arguments,
    reason = "`Base` is `Copy` and 400 bytes; the read path passes it by value and copies no \
              allocation, and the shard, the head set and the locus are separate state pieces"
)]
pub(crate) fn fill(
    bank: &TokenBank,
    ctx: &Context,
    hits: &mut Vec<Hit>,
    frame: &mut Frame,
    heads: usize,
    cache: Option<(&DocCache, usize)>,
    locus: Option<MatchLocus<'_>>,
    base: Base<'_>,
) -> [Option<Match>; MAX_MATCH] {
    bank.query_at(ctx, hits);
    frame.cand.clear();
    for hit in hits.iter() {
        if (hit.head as usize) < heads {
            frame.cand.push(hit.tok);
        }
    }
    // A match head offers the continuation of the last occurrence of the context. The cache
    // offers the document's own recent window, because a conditional model cannot enumerate the
    // successors of the current context.
    let mut found = [None; MAX_MATCH];
    if let Some(locus) = locus {
        for (offset, head) in locus.heads.iter().take(MAX_MATCH).enumerate() {
            found[offset] = head.query(locus.fit, locus.doc, locus.t);
            if let Some(hit) = found[offset] {
                frame.cand.push(hit.token);
            }
        }
    }
    if let Some((doc, _)) = cache {
        frame.cand.extend(doc.recent());
    }
    frame.cand.sort_unstable();
    frame.cand.dedup();
    let mut m = frame.cand.len();
    // The row arrays start at the default window's size; a wider `--cache-window` grows them to
    // the candidate count so the fixed-capacity fast path stays for the default.
    if frame.counts.len() < m {
        frame.counts.resize(m, [0; MAX_HEADS]);
        frame.g.resize(m, [0.0; MAX_HEADS]);
        frame.lift.resize(m, 0.0);
    }
    for ci in 0..m {
        frame.counts[ci] = [0; MAX_HEADS];
        frame.g[ci] = [0.0; MAX_HEADS];
    }
    for hit in hits.iter() {
        if (hit.head as usize) < heads {
            if let Ok(ci) = frame.cand.binary_search(&hit.tok) {
                frame.counts[ci][hit.head as usize] = hit.cnt;
            }
        }
    }
    if let Some((doc, slot)) = cache {
        for ci in 0..m {
            frame.counts[ci][slot] = doc.count(frame.cand[ci]);
        }
        // A window of a thousand tokens offers a long tail of singletons. `--cache-min-count`
        // drops a candidate that only the cache supports and whose window count is below the
        // threshold; a bank or match hit is always kept. The head's sum is then the mass of the
        // retained candidates, which is the support it actually scores.
        let min_count = CACHE_MIN_COUNT
            .load(std::sync::atomic::Ordering::Relaxed)
            .min(usize::from(u16::MAX)) as u16;
        if min_count > 1 {
            let mut keep = 0;
            for ci in 0..m {
                let mut other = 0u32;
                for head in 0..heads {
                    if head != slot {
                        other += u32::from(frame.counts[ci][head]);
                    }
                }
                if other > 0 || frame.counts[ci][slot] >= min_count {
                    if keep != ci {
                        frame.cand[keep] = frame.cand[ci];
                        frame.counts[keep] = frame.counts[ci];
                    }
                    keep += 1;
                }
            }
            m = keep;
            frame.cand.truncate(m);
        }
    }
    if let Some(locus) = locus {
        for (offset, hit) in found.iter().enumerate() {
            let Some(hit) = hit else { continue };
            if let Ok(ci) = frame.cand.binary_search(&hit.token) {
                frame.counts[ci][locus.slot0 + offset] = u16::try_from(hit.run).unwrap_or(u16::MAX);
            }
        }
    }
    frame.p0.clear();
    for ci in 0..m {
        frame.p0.push(base.prob(bank, frame.cand[ci]));
    }
    frame.sums = [0; MAX_HEADS];
    for ci in 0..m {
        for head in 0..heads {
            frame.sums[head] += u64::from(frame.counts[ci][head]);
        }
    }
    // Every head's denominator is the mass of its own candidate set. For the cache that set is the
    // recent window, so the sum over candidates is a local frequency, not a document frequency;
    // the document total was measured worse at 200 MB with the same 24 bank heads (1.6924, lambda
    // +0.036, against 1.6803, lambda +0.114), because it dilutes a local signal by the whole
    // document.
    for ci in 0..m {
        let unit = frame.p0[ci];
        for head in 0..heads {
            let total = frame.sums[head] as f64;
            if total > 0.0 {
                let smoothed = (f64::from(frame.counts[ci][head]) + ALPHA * unit) / (total + ALPHA);
                frame.g[ci][head] = (smoothed / unit).ln();
            }
        }
    }
    found
}

/// How the read weights the heads.
#[derive(Clone, Copy)]
pub(crate) enum Weights<'a> {
    /// The fitted gate.
    Gate(&'a [f64]),
    /// Head 0 alone.
    Bi,
    /// Head 0 at one, the rest at `share`.
    Eq(f64),
    /// One head alone.
    Single(usize),
}

/// The lift of every candidate under `weights`, and the normalizer over the full alphabet.
pub(crate) fn pool(frame: &mut Frame, weights: Weights<'_>, heads: usize) -> f64 {
    let m = frame.cand.len();
    let mut z = 1.0;
    for ci in 0..m {
        let g = &frame.g[ci];
        let lift = match weights {
            Weights::Gate(lambda) => {
                let mut sum = 0.0;
                for head in 0..heads {
                    sum += lambda[head] * g[head];
                }
                sum
            }
            Weights::Bi => g[0],
            Weights::Eq(share) => {
                let mut sum = 0.0;
                for head in 1..heads {
                    sum += g[head];
                }
                g[0] + share * sum
            }
            Weights::Single(head) => g[head],
        };
        frame.lift[ci] = lift;
        z += frame.p0[ci] * (lift.min(EXP_CLAMP).exp() - 1.0);
    }
    z
}

/// The bits of one observed token under the read that `pool` just filled.
pub(crate) fn bits_of(frame: &Frame, unit: f64, z: f64, y_pos: Option<usize>) -> f64 {
    let p = match y_pos {
        Some(ci) => frame.p0[ci] * frame.lift[ci].min(EXP_CLAMP).exp() / z,
        None => unit / z,
    };
    -p.max(f64::MIN_POSITIVE).log2()
}

/// Score the documents in `ranges` against the frozen bank, splitting the ranges across workers.
///
/// Every worker reads the shared tables and keeps its own [`Context`]; the accumulated `Stats` are
/// summed, so the result equals the sequential pass up to floating-point addition order.
#[allow(
    clippy::too_many_arguments,
    reason = "the harness's scoring geometry: the frozen tables, the ranges, the gate, the base \
              fold, the cache slot and the work split are separate state pieces"
)]
/// Split `ranges` into at most `workers` contiguous groups of near-equal token count.
///
/// Returns the group bounds and the number of tokens before each group's first range.
pub(crate) fn split_ranges(ranges: &[(usize, usize)], workers: usize) -> (Vec<usize>, Vec<u64>) {
    let workers = workers.clamp(1, ranges.len().max(1));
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
    (bounds, bases)
}

#[allow(
    clippy::too_many_arguments,
    reason = "the bank, the split, the gate, the cache and the worker split have no shared owner; \
              the pass form keeps one signature for both halves"
)]
pub(crate) fn score_pass(
    bank: &TokenBank,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    lambda: &[f64],
    kn: Option<&TokenKn>,
    cache: Option<usize>,
    matches: &[MatchHead],
    fit: &[u32],
    sample: usize,
    full: bool,
    workers: usize,
) -> Stats {
    let (bounds, bases) = split_ranges(ranges, workers);
    let parts: Vec<Stats> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &ranges[pair[0]..pair[1]];
                scope.spawn(move || {
                    score_chunk(
                        bank, tokens, slice, lambda, kn, cache, matches, fit, sample, full, base,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("scoring worker"))
            .collect()
    });
    let mut stats = Stats::new();
    for part in parts {
        stats.merge(&part);
    }
    stats
}

/// Score one contiguous slice of ranges; `base` is the number of tokens before it.
#[allow(
    clippy::too_many_arguments,
    reason = "one scoring worker's slice: the same geometry as `score_pass` plus the byte base"
)]
pub(crate) fn score_chunk(
    bank: &TokenBank,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    lambda: &[f64],
    kn: Option<&TokenKn>,
    cache: Option<usize>,
    matches: &[MatchHead],
    fit: &[u32],
    sample: usize,
    full: bool,
    base: u64,
) -> Stats {
    let heads = lambda.len();
    let mut stats = Stats::new();
    let mut ctx = Context::default();
    let mut kn_ctx = KnContext::default();
    let mut doc_cache = DocCache::new(CACHE_WIDTH.load(std::sync::atomic::Ordering::Relaxed));
    let mut hits = Vec::with_capacity(256);
    let mut frame = Frame::new();
    let mut order: Vec<usize> = Vec::with_capacity(256);
    let mut index = base;
    for &(a, b) in ranges {
        let doc = &tokens[a..b];
        ctx.reset_doc(doc_hash(doc));
        kn_ctx.reset();
        doc_cache.reset();
        for (t, &y) in doc.iter().enumerate() {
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
            let found = fill(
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
            let y_pos = frame.cand.binary_search(&y).ok();
            for hit in &hits {
                if hit.tok == y && (hit.head as usize) < heads {
                    stats.covered_by[hit.head as usize] += 1;
                }
            }
            if let Some(slot) = cache {
                if doc_cache.count(y) > 0 {
                    stats.covered_by[slot] += 1;
                }
            }
            if let Some(locus) = locus {
                for (offset, hit) in found.iter().enumerate() {
                    if hit.is_some_and(|m| m.token == y) {
                        stats.covered_by[locus.slot0 + offset] += 1;
                    }
                }
            }
            let unit = read_base.prob(bank, y);
            stats.tokens += 1;
            stats.cands += m as u64;
            stats.bytes += u64::from(bank.meta().len[y as usize]);
            stats.bits_uni += -unit.log2();

            let z = pool(&mut frame, Weights::Gate(lambda), heads);
            stats.bits_gate += bits_of(&frame, unit, z, y_pos);
            if full {
                let z = pool(&mut frame, Weights::Bi, heads);
                stats.bits_bi += bits_of(&frame, unit, z, y_pos);
                let z = pool(&mut frame, Weights::Eq(1.0 / (heads - 1) as f64), heads);
                stats.bits_eq += bits_of(&frame, unit, z, y_pos);
                if y_pos.is_some() {
                    stats.covered += 1;
                }
                // The recall order is the fitted gate's read, so refill the lifts.
                pool(&mut frame, Weights::Gate(lambda), heads);
                order.clear();
                order.extend(0..m);
                order.sort_by(|&i, &j| {
                    frame.lift[j]
                        .partial_cmp(&frame.lift[i])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                if let Some(ci) = y_pos {
                    let rank = order
                        .iter()
                        .position(|&index| index == ci)
                        .unwrap_or(usize::MAX);
                    for (k, needed) in RECALL_AT.iter().enumerate() {
                        if rank < *needed {
                            stats.recall[k] += 1;
                        }
                    }
                }
                if (index + 1).is_multiple_of(sample as u64) {
                    for head in 0..heads {
                        let z = pool(&mut frame, Weights::Single(head), heads);
                        stats.bits_single[head] += bits_of(&frame, unit, z, y_pos);
                    }
                    stats.single_bytes += u64::from(bank.meta().len[y as usize]);
                    if let Some(y_ci) = y_pos {
                        let mut mean = [0.0f64; MAX_HEADS];
                        for row in frame.g.iter().take(m) {
                            for head in 0..heads {
                                mean[head] += row[head];
                            }
                        }
                        for head in 0..heads {
                            mean[head] /= m as f64;
                        }
                        for row in frame.g.iter().take(m) {
                            for head in 0..heads {
                                let dh = row[head] - mean[head];
                                for other in 0..heads {
                                    let dk = row[other] - mean[other];
                                    stats.opinion[head][other] += dh * dk;
                                }
                            }
                        }
                        for head in 0..heads {
                            let dh = frame.g[y_ci][head] - mean[head];
                            for other in 0..heads {
                                let dk = frame.g[y_ci][other] - mean[other];
                                stats.signal[head][other] += dh * dk;
                            }
                        }
                        stats.rank_tokens += 1;
                    }
                }
            }
            ctx.advance(y, bank.meta());
            if let Some(kn) = kn {
                kn_ctx.advance(y, kn.order(), kn.vocab());
            }
            if cache.is_some() {
                doc_cache.push(y);
            }
            index += 1;
        }
    }
    stats
}
