//! The closed-form count ladder, T0–T2: a log-linear pool over the twelve count experts, with an
//! optional thirteenth smooth readout.
//!
//! # The read
//!
//! The production mixture is convex, `mix(y) = Σ_k w_k p_k(y)`, so it is a weighted power mean
//! of the row and cannot beat the per-token best expert. The pool is a geometric mixture with
//! one weight per expert and context bucket:
//!
//! ```text
//! log p(y | x) = Σ_k a_{β(x),k} log p_k(y | x) − log Z(x)
//! Z(x)         = Σ_{y ∈ V} Π_k p_k(y | x)^{a_{β(x),k}}
//! ```
//!
//! Every `p_k` is already a proper distribution over the 151,646-token alphabet, so `p` is one
//! too: the normalizer is over the full alphabet, not over a candidate cut. `β(x)` is the KN
//! depth and whether the previous token was a repeat in the document, both prefix observables.
//! `a = e_base` reproduces the base read exactly; the fit starts from the convex EM weights on
//! the same tune rows, so T1's start is T0's mixture. With `--pool-interact`, the document
//! indicator times the document log enters as one candidate feature, so a repeat and a first
//! occurrence can carry different document exponents inside one normalized sum. With `--smooth`,
//! `q` from `smooth.rs` enters as the last expert and the pool's start is the arithmetic mixture
//! over all thirteen.
//!
//! # Why the full row is read
//!
//! The pool weights multiply whole rows, so a score pass that reads only the observed token
//! cannot compute `Z`. This probe materialises `log p_k(y)` for every expert and every token at
//! each sampled position. It is a measurement, not a production read: the production path needs
//! the capped-row store of the design's §6 to make the row `O(K)`, and that is T5.
//!
//! # The sample
//!
//! Tune and score use disjoint halves of `val40`, each on the same global stride the rerank
//! probe used (`20,000` score positions, stride `231`). The weights are fitted on a smaller
//! tune stride (default `512` positions) because the fit touches every row more than once.
//!
//! # Complexity
//!
//! One position is `O(vocab · order + bag · patterns)` time for the rows and `O(vocab · experts)`
//! for the pool, with `O(vocab · experts)` space per worker. The tune fit stores
//! `O(tune positions · vocab · experts)` `f32`, which is the only term that grows with the fit
//! sample; at the default 512 positions it is 3.7 GB.

use crate::*;

/// `log2(e)`: the probe keeps natural logs and prints bits.
const LOG2E: f64 = std::f64::consts::LOG2_E;

/// The fewest tune rows a context bucket may have before it fits its own weights; below this it
/// keeps the global pool, because twelve weights on a handful of positions is a fit to noise.
const MIN_BUCKET_ROWS: usize = 32;

/// The closed-form ladder's controls and treatment, on one stride.
#[allow(
    clippy::too_many_arguments,
    reason = "the fold, the two val halves, the expert config, the sample sizes and the worker \
              count are separate state pieces with no shared owner"
)]
pub(crate) fn pool_probe(
    kn: &TokenKn,
    tokens: &[u32],
    len: &[u16],
    tune_ranges: &[(usize, usize)],
    score_ranges: &[(usize, usize)],
    tune_positions: usize,
    score_positions: usize,
    threads: usize,
    alpha: f64,
    decay: &[f64],
    patterns: &[Vec<u8>],
    doc_discount: f64,
    depth_experts: usize,
    ridge: f64,
    interact: bool,
    smooth: Option<&SmoothRead>,
) -> Result<(), String> {
    if tune_positions == 0 || score_positions == 0 {
        return Err("--pool-tune and --pool-probe must be positive".into());
    }
    if !(ridge.is_finite() && ridge >= 0.0) {
        return Err("--pool-ridge must be finite and non-negative".into());
    }
    if interact && smooth.is_some() {
        return Err("--pool-interact pools the count experts only; drop --smooth".into());
    }
    let experts = 2
        + decay.len()
        + patterns.len()
        + depth_experts
        + usize::from(interact)
        + usize::from(smooth.is_some());
    if experts > MAX_EXPERTS {
        return Err(format!(
            "the pool has {experts} experts, above MAX_EXPERTS = {MAX_EXPERTS}"
        ));
    }
    let names = expert_names(decay, patterns, depth_experts, interact, smooth.is_some());
    let vocab = kn.vocab() as usize;
    let depth_buckets = kn.order();
    let buckets = depth_buckets * 2;
    let stride = usize::try_from(
        tune_ranges
            .iter()
            .map(|&(a, b)| (b - a) as u64)
            .sum::<u64>()
            .div_ceil(tune_positions as u64)
            .max(1),
    )
    .map_err(|_| "the tune half is longer than the probe stride domain")?;
    let score_stride = usize::try_from(
        score_ranges
            .iter()
            .map(|&(a, b)| (b - a) as u64)
            .sum::<u64>()
            .div_ceil(score_positions as u64)
            .max(1),
    )
    .map_err(|_| "the score half is longer than the probe stride domain")?;
    println!(
        "pool probe: vocab {vocab}, experts {experts} {names:?}, buckets {buckets}, \
         tune stride {stride} (<= {tune_positions}), score stride {score_stride} \
         (<= {score_positions}), ridge {ridge}"
    );
    let rate = sgemm_rate(threads);
    println!(
        "pool probe: sgemm f32 {rate:.2} GFLOP/s on {threads} threads (the budget equation's R)"
    );

    let started = Instant::now();
    let tune = collect_tune(
        kn,
        tokens,
        len,
        tune_ranges,
        stride,
        threads,
        alpha,
        decay,
        patterns,
        doc_discount,
        depth_experts,
        buckets,
        interact,
        smooth,
    )?;
    if tune.is_empty() {
        return Err("the pool probe sampled no tune positions".into());
    }
    let tune_wall = started.elapsed().as_secs_f64();
    println!(
        "pool probe: tune {} positions, full row scan {:.1}s ({:.1} positions/s, {:.1}M \
         reads/s)",
        tune.len(),
        tune_wall,
        tune.len() as f64 / tune_wall,
        tune.len() as f64 * vocab as f64 / tune_wall / 1e6
    );

    // The convex control: the same twelve experts and the same tune rows, weighted by EM. This
    // is the T0 row; the pool is the T1 treatment.
    let mut observed: Vec<[f32; MAX_EXPERTS]> = Vec::with_capacity(tune.len());
    let mut bytes_tune = 0u64;
    for position in &tune {
        let mut row = [0.0f32; MAX_EXPERTS];
        for k in 0..experts {
            row[k] = f64::from(position.logs[k * vocab + position.target as usize]).exp() as f32;
        }
        observed.push(row);
        bytes_tune += u64::from(position.bytes);
    }
    // The convex control keeps the twelve count experts even when `q` or the interaction is
    // present: it is the production mixture's shape, so the T1 row is comparable across runs.
    // The pool starts from the arithmetic EM mixture of the experts it pools; the interaction
    // row is not a probability over the alphabet, so it starts at zero.
    let base_experts = experts - usize::from(smooth.is_some()) - usize::from(interact);
    let mut convex = [0.0f64; MAX_EXPERTS];
    for weight in convex.iter_mut().take(base_experts) {
        *weight = 1.0 / base_experts as f64;
    }
    for _ in 0..64 {
        convex = em_step(&observed, &convex, base_experts);
    }
    let convex_b = rows_bits(&observed, &convex, base_experts) / bytes_tune as f64;

    // The pool: one global fit, then a per-bucket fit shrunk to it. The convex EM weights are
    // the start and the prior: the geometric mixture with `a = w` is the natural neighbour of
    // the arithmetic mixture, and a bucket with no evidence stays there rather than at the base.
    let mut base = [0.0f64; MAX_EXPERTS];
    base[0] = 1.0;
    let mut start = [0.0f64; MAX_EXPERTS];
    if smooth.is_some() {
        for weight in start.iter_mut().take(experts) {
            *weight = 1.0 / experts as f64;
        }
        for _ in 0..64 {
            start = em_step(&observed, &start, experts);
        }
    } else {
        start[..experts].copy_from_slice(&convex[..experts]);
    }
    let all: Vec<usize> = (0..tune.len()).collect();
    let global = fit_pool(&tune, &all, &start, &start, ridge, vocab, experts);
    let mut pool = vec![global; buckets];
    for bucket in 0..buckets {
        let indices: Vec<usize> = (0..tune.len())
            .filter(|&index| tune[index].bucket == bucket)
            .collect();
        if indices.len() >= MIN_BUCKET_ROWS {
            pool[bucket] = fit_pool(&tune, &indices, &global, &global, ridge, vocab, experts);
        }
    }
    let base_tune = mean_bits(&tune, &[base; MAX_EXPERTS], vocab, experts);
    let global_tune = mean_bits(&tune, &[global; MAX_EXPERTS], vocab, experts);
    let pool_tune = mean_bits(&tune, &pool, vocab, experts);
    let tune_tokens = tune.len() as f64;
    let bytes_per_token = bytes_tune as f64 / tune_tokens;
    let base_b = base_tune / bytes_per_token;
    let global_b = global_tune / bytes_per_token;
    let pool_b = pool_tune / bytes_per_token;
    println!(
        "pool probe: tune {tune_tokens:.0} positions, base {base_tune:.4} bits/token \
         ({base_b:.4} b/B), convex EM {convex_b:.4} b/B, pool global {global_tune:.4} \
         bits/token ({global_b:.4} b/B), pool buckets {pool_tune:.4} bits/token \
         ({pool_b:.4} b/B)"
    );
    println!(
        "pool probe: tune gain over convex, global {:+.4} b/B, buckets {:+.4} b/B",
        convex_b - global_b,
        convex_b - pool_b
    );
    println!(
        "  global a [{}]",
        global[..experts]
            .iter()
            .map(|weight| format!("{weight:.4}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    if smooth.is_some() {
        let mut q = [0.0f64; MAX_EXPERTS];
        q[experts - 1] = 1.0;
        let q_tune = mean_bits(&tune, &[q; MAX_EXPERTS], vocab, experts);
        println!(
            "  q alone on tune {q_tune:.4} bits/token ({:.4} b/B), EM start weight {:.4}",
            q_tune / bytes_per_token,
            start[experts - 1]
        );
    }
    for (bucket, weights) in pool.iter().enumerate() {
        let rows = tune.iter().filter(|row| row.bucket == bucket).count();
        println!(
            "  bucket {bucket} (depth {}, prev repeat {:.0}): {rows} rows, a [{}]",
            bucket / 2,
            f64::from(u8::from(bucket % 2 == 1)),
            weights[..experts]
                .iter()
                .map(|weight| format!("{weight:.4}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    let started = Instant::now();
    let score = score_sample(
        kn,
        tokens,
        len,
        score_ranges,
        score_stride,
        threads,
        alpha,
        decay,
        patterns,
        doc_discount,
        depth_experts,
        buckets,
        &convex,
        &global,
        &pool,
        vocab,
        experts,
        interact,
        smooth,
    )?;
    let score_wall = started.elapsed().as_secs_f64();
    let positions = score.positions as f64;
    let bytes = score.bytes as f64;
    println!(
        "pool probe: score {} positions, {:.1} B/token, full row scan {:.1}s ({:.1} \
         positions/s)",
        score.positions,
        bytes / positions,
        score_wall,
        positions / score_wall
    );
    println!(
        "  base        {:.4} bits/token  {:.4} b/B",
        score.bits_base / positions,
        score.bits_base / bytes
    );
    println!(
        "  convex EM   {:.4} bits/token  {:.4} b/B",
        score.bits_convex / positions,
        score.bits_convex / bytes
    );
    println!(
        "  pool global {:.4} bits/token  {:.4} b/B",
        score.bits_pool_global / positions,
        score.bits_pool_global / bytes
    );
    println!(
        "  pool bucket {:.4} bits/token  {:.4} b/B",
        score.bits_pool / positions,
        score.bits_pool / bytes
    );
    if smooth.is_some() {
        println!(
            "  q alone     {:.4} bits/token  {:.4} b/B",
            score.bits_q / positions,
            score.bits_q / bytes
        );
    }
    println!(
        "  pool gain over convex: global {:+.4} b/B, buckets {:+.4} b/B",
        (score.bits_convex - score.bits_pool_global) / bytes,
        (score.bits_convex - score.bits_pool) / bytes
    );
    let doc = score.tokens_doc as f64;
    let novel = score.tokens_novel as f64;
    println!(
        "  doc-covered {doc:.0} positions: base {:.4}, convex {:.4}, pool global {:.4}, \
         pool buckets {:.4} bits/token",
        score.bits_base_doc / doc.max(1.0),
        score.bits_convex_doc / doc.max(1.0),
        score.bits_pool_global_doc / doc.max(1.0),
        score.bits_pool_doc / doc.max(1.0)
    );
    println!(
        "  novel      {novel:.0} positions: base {:.4}, convex {:.4}, pool global {:.4}, \
         pool buckets {:.4} bits/token",
        score.bits_base_novel / novel.max(1.0),
        score.bits_convex_novel / novel.max(1.0),
        score.bits_pool_global_novel / novel.max(1.0),
        score.bits_pool_novel / novel.max(1.0)
    );
    Ok(())
}

/// The expert labels in the order the pool indexes them.
fn expert_names(
    decay: &[f64],
    patterns: &[Vec<u8>],
    depth_experts: usize,
    interact: bool,
    smooth: bool,
) -> Vec<String> {
    let mut names = vec!["base".to_string(), "doc".to_string()];
    names.extend(decay.iter().map(|tau| format!("decay {tau:.0}")));
    names.extend(patterns.iter().map(|pattern| {
        format!(
            "doc {}",
            pattern
                .iter()
                .map(u8::to_string)
                .collect::<Vec<_>>()
                .join("+")
        )
    }));
    names.extend((0..depth_experts).map(|depth| format!("kn depth {depth}")));
    if interact {
        names.push("doc x count".to_string());
    }
    if smooth {
        names.push("smooth q".to_string());
    }
    names
}

/// One sampled tune position: the natural log of every expert's full row, the observed target,
/// and the context bucket.
struct TunePosition {
    logs: Vec<f32>,
    target: u32,
    bucket: usize,
    bytes: u32,
}

/// The dense row buffers one worker reuses at every position.
struct PoolRows {
    vocab: usize,
    decays: usize,
    patterns: usize,
    logs: Vec<f32>,
    doc_counts: Vec<u32>,
    decay_weights: Vec<Vec<f32>>,
    pattern_counts: Vec<Vec<u32>>,
    touched: Vec<u32>,
}

impl PoolRows {
    fn new(vocab: usize, decays: usize, patterns: usize, experts: usize) -> Self {
        Self {
            vocab,
            decays,
            patterns,
            logs: vec![0.0; experts * vocab],
            doc_counts: vec![0; vocab],
            decay_weights: vec![vec![0.0; vocab]; decays],
            pattern_counts: vec![vec![0; vocab]; patterns],
            touched: Vec::new(),
        }
    }

    /// Fill `logs` with `ln p_k(y)` for every expert and every token at the position the caches
    /// describe. The expert formulas are the production score path's, read from `convex_chunk`:
    /// the base is the deepest KN read, every document head smooths against it with `alpha`, and
    /// the pattern heads use absolute discounting when `doc_discount > 0`.
    ///
    /// # Complexity
    ///
    /// `O(vocab · order + bag · (decays + patterns))` time and `O(vocab · experts)` space. The
    /// dense buffers are cleared through `touched`, so the work after the row is `O(bag)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the fold, the view, the three document caches and the two smoothing dials are \
                  the production score path's expert inputs; bundling them would restate that \
                  path and let the row drift from it"
    )]
    fn fill(
        &mut self,
        kn: &TokenKn,
        view: &KnView,
        doc: &DocCache,
        decays: &[DecayCache],
        orders: &DocOrders,
        alpha: f64,
        doc_discount: f64,
        depth_experts: usize,
        interact: bool,
    ) -> Result<(), String> {
        self.touched.clear();
        for (token, count) in doc.iter() {
            let token = token as usize;
            self.doc_counts[token] = u32::from(count);
            self.touched.push(token as u32);
        }
        for (slot, cache) in decays.iter().enumerate() {
            for &token in &self.touched {
                self.decay_weights[slot][token as usize] = cache.weight(token) as f32;
            }
        }
        for slot in 0..self.patterns {
            for &token in &self.touched {
                self.pattern_counts[slot][token as usize] = orders.count(slot, token);
            }
        }
        let depth_max = view.depth_max();
        let depth_base = 2 + self.decays + self.patterns;
        let doc_total = f64::from(doc.total());
        let mut pattern_total = vec![0.0f64; self.patterns];
        let mut pattern_types = vec![0.0f64; self.patterns];
        for slot in 0..self.patterns {
            pattern_total[slot] = f64::from(orders.total(slot));
            pattern_types[slot] = f64::from(orders.types(slot));
        }
        for y in 0..self.vocab {
            let reads = kn
                .reads_view(view, y as u32)
                .ok_or("token outside the alphabet")?;
            let base = reads[depth_max];
            if !(base.is_finite() && base > 0.0) {
                return Err(format!("base read at token {y} is {base}"));
            }
            self.logs[y] = base.ln() as f32;
            self.logs[self.vocab + y] =
                ((f64::from(self.doc_counts[y]) + alpha * base) / (doc_total + alpha)).ln() as f32;
            for slot in 0..self.decays {
                let held = f64::from(self.decay_weights[slot][y]);
                let mass = decays[slot].mass();
                self.logs[(2 + slot) * self.vocab + y] =
                    ((held + alpha * base) / (mass + alpha)).ln() as f32;
            }
            for slot in 0..self.patterns {
                let held = f64::from(self.pattern_counts[slot][y]);
                let total = pattern_total[slot];
                let probability = if doc_discount > 0.0 && total > 0.0 {
                    let kept = if held == 0.0 {
                        0.0
                    } else {
                        (held - doc_discount) / total
                    };
                    let backoff = doc_discount * pattern_types[slot] / total;
                    kept + backoff * base
                } else {
                    (held + alpha * base) / (total + alpha)
                };
                self.logs[(2 + self.decays + slot) * self.vocab + y] = probability.ln() as f32;
            }
            for depth in 0..depth_experts {
                let value = reads[depth.min(depth_max)];
                self.logs[(depth_base + depth) * self.vocab + y] = value.ln() as f32;
            }
            if interact {
                // One candidate at a time: the document indicator times the document log. The
                // pool can then give repeats and first occurrences of the document bag different
                // exponents inside one normaliser. The leaked bucket key used the target's
                // indicator to choose the whole weight vector; this term is per candidate.
                self.logs[(depth_base + depth_experts) * self.vocab + y] = if self.doc_counts[y] > 0
                {
                    self.logs[self.vocab + y]
                } else {
                    0.0
                };
            }
        }
        for &token in &self.touched {
            let token = token as usize;
            self.doc_counts[token] = 0;
            for weights in &mut self.decay_weights {
                weights[token] = 0.0;
            }
            for counts in &mut self.pattern_counts {
                counts[token] = 0;
            }
        }
        Ok(())
    }

    /// Write the smooth readout's log row into the last expert slot. `phi` is the causal feature
    /// of the prefix, so the row is `ln q(y | x_{<t})`, a proper distribution.
    ///
    /// # Complexity
    ///
    /// `O(vocab · PHI)` time and no allocation: the readout writes the row in place.
    fn fill_smooth(&mut self, read: &SmoothRead, phi: &[f32]) {
        let experts = self.logs.len() / self.vocab;
        let at = (experts - 1) * self.vocab;
        read.row(phi, &mut self.logs[at..at + self.vocab]);
    }
}

/// One worker's score accumulation.
#[derive(Default)]
struct ScorePart {
    positions: u64,
    bytes: u64,
    bits_base: f64,
    bits_convex: f64,
    bits_q: f64,
    bits_pool_global: f64,
    bits_pool: f64,
    tokens_doc: u64,
    bits_base_doc: f64,
    bits_convex_doc: f64,
    bits_pool_global_doc: f64,
    bits_pool_doc: f64,
    tokens_novel: u64,
    bits_base_novel: f64,
    bits_convex_novel: f64,
    bits_pool_global_novel: f64,
    bits_pool_novel: f64,
}

impl ScorePart {
    fn merge(&mut self, other: &Self) {
        self.positions += other.positions;
        self.bytes += other.bytes;
        self.bits_base += other.bits_base;
        self.bits_convex += other.bits_convex;
        self.bits_q += other.bits_q;
        self.bits_pool_global += other.bits_pool_global;
        self.bits_pool += other.bits_pool;
        self.tokens_doc += other.tokens_doc;
        self.bits_base_doc += other.bits_base_doc;
        self.bits_convex_doc += other.bits_convex_doc;
        self.bits_pool_global_doc += other.bits_pool_global_doc;
        self.bits_pool_doc += other.bits_pool_doc;
        self.tokens_novel += other.tokens_novel;
        self.bits_base_novel += other.bits_base_novel;
        self.bits_convex_novel += other.bits_convex_novel;
        self.bits_pool_global_novel += other.bits_pool_global_novel;
        self.bits_pool_novel += other.bits_pool_novel;
    }
}

/// Walk the tune half and keep every `stride`-th position's full log row.
///
/// # Complexity
///
/// `O(tokens · order + sampled · vocab · experts)` time and `O(sampled · vocab · experts)` space,
/// with the sampled term distributed across the workers and merged once.
#[allow(clippy::too_many_arguments)]
fn collect_tune(
    kn: &TokenKn,
    tokens: &[u32],
    len: &[u16],
    ranges: &[(usize, usize)],
    stride: usize,
    threads: usize,
    alpha: f64,
    decay: &[f64],
    patterns: &[Vec<u8>],
    doc_discount: f64,
    depth_experts: usize,
    buckets: usize,
    interact: bool,
    smooth: Option<&SmoothRead>,
) -> Result<Vec<TunePosition>, String> {
    let (bounds, bases) = split_ranges(ranges, threads);
    let parts: Vec<Result<Vec<TunePosition>, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &ranges[pair[0]..pair[1]];
                scope.spawn(move || {
                    tune_worker(
                        kn,
                        tokens,
                        len,
                        slice,
                        stride,
                        base,
                        alpha,
                        decay,
                        patterns,
                        doc_discount,
                        depth_experts,
                        buckets,
                        interact,
                        smooth,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("pool tune worker"))
            .collect()
    });
    let mut out = Vec::new();
    for part in parts {
        out.extend(part?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn tune_worker(
    kn: &TokenKn,
    tokens: &[u32],
    len: &[u16],
    ranges: &[(usize, usize)],
    stride: usize,
    base: u64,
    alpha: f64,
    decay: &[f64],
    patterns: &[Vec<u8>],
    doc_discount: f64,
    depth_experts: usize,
    buckets: usize,
    interact: bool,
    smooth: Option<&SmoothRead>,
) -> Result<Vec<TunePosition>, String> {
    let vocab = kn.vocab() as usize;
    let depth_buckets = buckets / 2;
    let experts = 2
        + decay.len()
        + patterns.len()
        + depth_experts
        + usize::from(interact)
        + usize::from(smooth.is_some());
    let mut rows = PoolRows::new(vocab, decay.len(), patterns.len(), experts);
    let mut smooth_state = smooth.map(|_| SmoothState::default());
    let mut phi = vec![0.0f32; PHI];
    let mut ctx = KnContext::default();
    let mut doc = DocCache::new(0);
    let mut decays: Vec<DecayCache> = decay.iter().map(|&tau| DecayCache::new(tau)).collect();
    let mut orders = DocOrders::new(patterns);
    let mut positions = Vec::new();
    let mut index = base;
    for &(a, b) in ranges {
        ctx.reset();
        doc.reset();
        orders.reset();
        if let Some(state) = smooth_state.as_mut() {
            state.reset();
        }
        for cache in &mut decays {
            cache.reset();
        }
        let mut prev: Option<u32> = None;
        for &y in &tokens[a..b] {
            if index.is_multiple_of(stride as u64) {
                let view = kn.view(&ctx);
                // The bucket must be a function of the prefix, not the target. `prev` is the
                // token at t-1 and `doc` already holds it, so `count > 1` asks whether that
                // token had an earlier occurrence in this document; `count > 0` would be
                // `prev.is_some()` and would not split the sample. The target's own status is
                // still reported as the covered/novel slice, never used to choose the weights.
                let prev_repeat = prev.is_some_and(|token| doc.count(token) > 1);
                rows.fill(
                    kn,
                    &view,
                    &doc,
                    &decays,
                    &orders,
                    alpha,
                    doc_discount,
                    depth_experts,
                    interact,
                )?;
                if let (Some(read), Some(state)) = (smooth, smooth_state.as_ref()) {
                    state.feature(&mut phi);
                    rows.fill_smooth(read, &phi);
                }
                let bucket = view.depth_max().min(depth_buckets - 1) * 2 + usize::from(prev_repeat);
                positions.push(TunePosition {
                    logs: rows.logs.clone(),
                    target: y,
                    bucket,
                    bytes: u32::from(len[y as usize]),
                });
            }
            ctx.advance(y, kn.order(), kn.vocab());
            doc.push(y);
            prev = Some(y);
            orders.push(y);
            for cache in &mut decays {
                cache.push(y);
            }
            if let (Some(read), Some(state)) = (smooth, smooth_state.as_mut()) {
                state.push(read.token(y));
            }
            index += 1;
        }
    }
    Ok(positions)
}

/// Score the treatment and the controls on every `stride`-th position of the score half.
#[allow(clippy::too_many_arguments)]
fn score_sample(
    kn: &TokenKn,
    tokens: &[u32],
    len: &[u16],
    ranges: &[(usize, usize)],
    stride: usize,
    threads: usize,
    alpha: f64,
    decay: &[f64],
    patterns: &[Vec<u8>],
    doc_discount: f64,
    depth_experts: usize,
    buckets: usize,
    convex: &[f64; MAX_EXPERTS],
    global: &[f64; MAX_EXPERTS],
    pool: &[[f64; MAX_EXPERTS]],
    vocab: usize,
    experts: usize,
    interact: bool,
    smooth: Option<&SmoothRead>,
) -> Result<ScorePart, String> {
    let (bounds, bases) = split_ranges(ranges, threads);
    let parts: Vec<Result<ScorePart, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &ranges[pair[0]..pair[1]];
                scope.spawn(move || {
                    score_worker(
                        kn,
                        tokens,
                        len,
                        slice,
                        stride,
                        base,
                        alpha,
                        decay,
                        patterns,
                        doc_discount,
                        depth_experts,
                        buckets,
                        convex,
                        global,
                        pool,
                        vocab,
                        experts,
                        interact,
                        smooth,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("pool score worker"))
            .collect()
    });
    let mut out = ScorePart::default();
    for part in parts {
        let part = part?;
        out.merge(&part);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn score_worker(
    kn: &TokenKn,
    tokens: &[u32],
    len: &[u16],
    ranges: &[(usize, usize)],
    stride: usize,
    base: u64,
    alpha: f64,
    decay: &[f64],
    patterns: &[Vec<u8>],
    doc_discount: f64,
    depth_experts: usize,
    buckets: usize,
    convex: &[f64; MAX_EXPERTS],
    global: &[f64; MAX_EXPERTS],
    pool: &[[f64; MAX_EXPERTS]],
    vocab: usize,
    experts: usize,
    interact: bool,
    smooth: Option<&SmoothRead>,
) -> Result<ScorePart, String> {
    let depth_buckets = buckets / 2;
    let mut rows = PoolRows::new(vocab, decay.len(), patterns.len(), experts);
    let mut smooth_state = smooth.map(|_| SmoothState::default());
    let mut phi = vec![0.0f32; PHI];
    let mut logits = vec![0.0f64; vocab];
    let mut ctx = KnContext::default();
    let mut doc = DocCache::new(0);
    let mut decays: Vec<DecayCache> = decay.iter().map(|&tau| DecayCache::new(tau)).collect();
    let mut orders = DocOrders::new(patterns);
    let mut out = ScorePart::default();
    let mut index = base;
    for &(a, b) in ranges {
        ctx.reset();
        doc.reset();
        orders.reset();
        if let Some(state) = smooth_state.as_mut() {
            state.reset();
        }
        for cache in &mut decays {
            cache.reset();
        }
        let mut prev: Option<u32> = None;
        for &y in &tokens[a..b] {
            if index.is_multiple_of(stride as u64) {
                let view = kn.view(&ctx);
                let target_in_doc = doc.count(y) > 0;
                // The bucket is the prefix's previous-token repeat status, not the target's
                // status. `prev` is already in `doc`, so `count > 1` is "it occurred earlier".
                // The target's own status is reported as the slice, never used to choose the
                // weights.
                let prev_repeat = prev.is_some_and(|token| doc.count(token) > 1);
                rows.fill(
                    kn,
                    &view,
                    &doc,
                    &decays,
                    &orders,
                    alpha,
                    doc_discount,
                    depth_experts,
                    interact,
                )?;
                if let (Some(read), Some(state)) = (smooth, smooth_state.as_ref()) {
                    state.feature(&mut phi);
                    rows.fill_smooth(read, &phi);
                }
                let bucket = view.depth_max().min(depth_buckets - 1) * 2 + usize::from(prev_repeat);
                let target = y as usize;
                let bits_base = -f64::from(rows.logs[target]) * LOG2E;
                let mut mix = 0.0f64;
                for k in 0..experts {
                    mix += convex[k] * f64::from(rows.logs[k * vocab + target]).exp();
                }
                let bits_convex = -mix.log2();
                let bits_q = if smooth.is_some() {
                    -f64::from(rows.logs[(experts - 1) * vocab + target]) * LOG2E
                } else {
                    0.0
                };
                let bits_pool_global =
                    pool_bits(&rows.logs, global, &mut logits, target, vocab, experts);
                let bits_pool = pool_bits(
                    &rows.logs,
                    &pool[bucket],
                    &mut logits,
                    target,
                    vocab,
                    experts,
                );
                out.positions += 1;
                out.bytes += u64::from(len[target]);
                out.bits_base += bits_base;
                out.bits_convex += bits_convex;
                out.bits_q += bits_q;
                out.bits_pool_global += bits_pool_global;
                out.bits_pool += bits_pool;
                if target_in_doc {
                    out.tokens_doc += 1;
                    out.bits_base_doc += bits_base;
                    out.bits_convex_doc += bits_convex;
                    out.bits_pool_global_doc += bits_pool_global;
                    out.bits_pool_doc += bits_pool;
                } else {
                    out.tokens_novel += 1;
                    out.bits_base_novel += bits_base;
                    out.bits_convex_novel += bits_convex;
                    out.bits_pool_global_novel += bits_pool_global;
                    out.bits_pool_novel += bits_pool;
                }
            }
            ctx.advance(y, kn.order(), kn.vocab());
            doc.push(y);
            prev = Some(y);
            orders.push(y);
            for cache in &mut decays {
                cache.push(y);
            }
            if let (Some(read), Some(state)) = (smooth, smooth_state.as_mut()) {
                state.push(read.token(y));
            }
            index += 1;
        }
    }
    Ok(out)
}

/// `-log2 p(y)` under the pool whose row is `logs`: `log Z − Σ a_k log p_k(y)`.
///
/// # Complexity
///
/// `O(vocab · experts)` time and `O(vocab)` scratch space.
fn pool_bits(
    logs: &[f32],
    weights: &[f64; MAX_EXPERTS],
    logits: &mut [f64],
    target: usize,
    vocab: usize,
    experts: usize,
) -> f64 {
    logits.fill(0.0);
    for k in 0..experts {
        let weight = weights[k];
        let row = &logs[k * vocab..(k + 1) * vocab];
        for (value, &log) in logits.iter_mut().zip(row) {
            *value += weight * f64::from(log);
        }
    }
    let mut z = 0.0f64;
    for &value in logits.iter() {
        z += value.exp();
    }
    (z.ln() - logits[target]) * LOG2E
}

/// The mean tune bits of a weight set, in bits per token.
///
/// # Complexity
///
/// `O(positions · vocab · experts)` time and `O(vocab)` space.
fn mean_bits(
    positions: &[TunePosition],
    weights: &[[f64; MAX_EXPERTS]],
    vocab: usize,
    experts: usize,
) -> f64 {
    let mut logits = vec![0.0f64; vocab];
    let mut bits = 0.0f64;
    for position in positions {
        bits += pool_bits(
            &position.logs,
            &weights[position.bucket],
            &mut logits,
            position.target as usize,
            vocab,
            experts,
        );
    }
    bits / positions.len() as f64
}

/// Fit one weight vector by Newton on the pooled likelihood.
///
/// The likelihood is concave in `a`; the Hessian is the covariance of the expert log-rows under
/// the current pool, an `experts × experts` matrix per bucket. A Gaussian prior with precision
/// `ridge` pulls the vector toward `prior`, which is the convex EM mixture for the global fit and
/// the global pool for a bucket. A backtracking step accepts the Newton direction only when the
/// tune objective does not fall.
///
/// # Complexity
///
/// `O(iterations · positions · vocab · experts²)` time and `O(vocab + experts²)` space.
fn fit_pool(
    positions: &[TunePosition],
    indices: &[usize],
    init: &[f64; MAX_EXPERTS],
    prior: &[f64; MAX_EXPERTS],
    ridge: f64,
    vocab: usize,
    experts: usize,
) -> [f64; MAX_EXPERTS] {
    let mut a = *init;
    let mut logits = vec![0.0f64; vocab];
    let mut best = objective(positions, indices, &a, prior, ridge, vocab, experts);
    for _ in 0..24 {
        let mut grad = [0.0f64; MAX_EXPERTS];
        let mut hessian = [[0.0f64; MAX_EXPERTS]; MAX_EXPERTS];
        for &index in indices {
            let position = &positions[index];
            let logs = &position.logs;
            logits.fill(0.0);
            for k in 0..experts {
                let weight = a[k];
                let row = &logs[k * vocab..(k + 1) * vocab];
                for (value, &log) in logits.iter_mut().zip(row) {
                    *value += weight * f64::from(log);
                }
            }
            let mut z = 0.0f64;
            let mut first = [0.0f64; MAX_EXPERTS];
            let mut second = [[0.0f64; MAX_EXPERTS]; MAX_EXPERTS];
            let mut values = [0.0f64; MAX_EXPERTS];
            for y in 0..vocab {
                let q = logits[y].exp();
                z += q;
                for k in 0..experts {
                    values[k] = f64::from(logs[k * vocab + y]);
                    first[k] += q * values[k];
                }
                for k in 0..experts {
                    for j in 0..=k {
                        second[k][j] += q * values[k] * values[j];
                    }
                }
            }
            let inv = 1.0 / z;
            let target = position.target as usize;
            for k in 0..experts {
                let mean = first[k] * inv;
                let observed = f64::from(logs[k * vocab + target]);
                grad[k] += observed - mean;
                for j in 0..=k {
                    hessian[k][j] += second[k][j] * inv - first[k] * inv * first[j] * inv;
                }
            }
        }
        let count = indices.len() as f64;
        for k in 0..experts {
            grad[k] = grad[k] / count - ridge * (a[k] - prior[k]);
            for j in 0..=k {
                hessian[k][j] /= count;
                hessian[j][k] = hessian[k][j];
            }
            hessian[k][k] += ridge;
        }
        let mut step = grad;
        let solved = solve(&mut hessian, &mut step, experts);
        if !solved {
            break;
        }
        let mut scale = 1.0f64;
        let mut accepted = false;
        for _ in 0..16 {
            let mut trial = a;
            for k in 0..experts {
                trial[k] += scale * step[k];
            }
            let value = objective(positions, indices, &trial, prior, ridge, vocab, experts);
            if value >= best - 1e-12 {
                a = trial;
                best = value;
                accepted = true;
                break;
            }
            scale *= 0.5;
        }
        if !accepted || step.iter().all(|value| value.abs() < 1e-7) {
            break;
        }
    }
    a
}

/// Solve `matrix · x = rhs` in place by Gauss–Jordan elimination with partial pivoting.
///
/// The Hessian is positive semidefinite; the caller's ridge keeps the pivot above the guard.
/// Returns `false` on a singular system, which leaves the caller's vector unchanged.
///
/// # Complexity
///
/// `O(n³)` time and `O(1)` space.
fn solve(
    matrix: &mut [[f64; MAX_EXPERTS]; MAX_EXPERTS],
    rhs: &mut [f64; MAX_EXPERTS],
    n: usize,
) -> bool {
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if matrix[row][col].abs() > matrix[pivot][col].abs() {
                pivot = row;
            }
        }
        if matrix[pivot][col].abs() < 1e-12 {
            return false;
        }
        if pivot != col {
            matrix.swap(pivot, col);
            rhs.swap(pivot, col);
        }
        let diagonal = matrix[col][col];
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = matrix[row][col] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for slot in col..n {
                matrix[row][slot] -= factor * matrix[col][slot];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for row in 0..n {
        rhs[row] /= matrix[row][row];
    }
    true
}

/// The mean pooled log-likelihood plus the Gaussian prior, in nats per position.
fn objective(
    positions: &[TunePosition],
    indices: &[usize],
    a: &[f64; MAX_EXPERTS],
    prior: &[f64; MAX_EXPERTS],
    ridge: f64,
    vocab: usize,
    experts: usize,
) -> f64 {
    let mut logits = vec![0.0f64; vocab];
    let mut total = 0.0f64;
    for &index in indices {
        let position = &positions[index];
        total += -pool_bits(
            &position.logs,
            a,
            &mut logits,
            position.target as usize,
            vocab,
            experts,
        ) * std::f64::consts::LN_2;
    }
    let mut penalty = 0.0f64;
    for k in 0..experts {
        let delta = a[k] - prior[k];
        penalty += 0.5 * ridge * delta * delta;
    }
    total / indices.len().max(1) as f64 - penalty
}

/// The f32 matrix-multiply rate of the host, the `R` in the fit budget equation.
///
/// Each worker multiplies `n × n` matrices `reps` times in an `ikj` loop and the aggregate flops
/// are divided by the wall. The result is `black_box`ed so the loop is not elided.
///
/// # Complexity
///
/// `O(threads · reps · n³)` time and `O(threads · n²)` space.
fn sgemm_rate(threads: usize) -> f64 {
    let n = 256usize;
    let reps = 8usize;
    let started = Instant::now();
    let flops: u64 = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|seed| {
                scope.spawn(move || {
                    let mut a = vec![0.0f32; n * n];
                    let mut b = vec![0.0f32; n * n];
                    let mut c = vec![0.0f32; n * n];
                    for (index, value) in a.iter_mut().enumerate() {
                        *value = ((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32
                            / 16_777_216.0;
                    }
                    for (index, value) in b.iter_mut().enumerate() {
                        *value = ((index as u64 + seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                            >> 40) as f32
                            / 16_777_216.0;
                    }
                    for _ in 0..reps {
                        for i in 0..n {
                            for k in 0..n {
                                let aik = a[i * n + k];
                                let row = &b[k * n..(k + 1) * n];
                                for j in 0..n {
                                    c[i * n + j] += aik * row[j];
                                }
                            }
                        }
                    }
                    std::hint::black_box(&c);
                    (2 * n * n * n * reps) as u64
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("sgemm worker"))
            .sum()
    });
    flops as f64 / started.elapsed().as_secs_f64() / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_fold() -> TokenKn {
        let docs: [&[u32]; 2] = [&[1, 2, 3, 1, 2, 4, 1, 2, 3, 1], &[2, 3, 4, 2, 1, 2, 3]];
        let mut kn = TokenKn::with_shards(3, 8, 1.0, 0.5, 1).expect("tiny fold");
        kn.fit_parallel(&docs, 1).expect("tiny fit");
        kn.derive_discounts();
        kn
    }

    /// The full row's probability is the production score path's expert value, for every expert
    /// and every token, on a real fold and a real document.
    #[test]
    fn the_full_row_matches_the_scalar_experts() {
        let kn = tiny_fold();
        let vocab = kn.vocab() as usize;
        let decay = [2.0f64, 5.0];
        let patterns = vec![vec![0u8], vec![0, 1], vec![0, 2]];
        let alpha = 1.0f64;
        let discount = 0.5f64;
        let mut rows = PoolRows::new(
            vocab,
            decay.len(),
            patterns.len(),
            2 + decay.len() + patterns.len() + 2 + 1,
        );
        let mut ctx = KnContext::default();
        let mut doc = DocCache::new(0);
        let mut decays: Vec<DecayCache> = decay.iter().map(|&tau| DecayCache::new(tau)).collect();
        let mut orders = DocOrders::new(&patterns);
        let tokens = [1u32, 2, 3, 1, 2, 4, 1];
        for (position, &y) in tokens.iter().enumerate() {
            if position == 5 {
                let view = kn.view(&ctx);
                rows.fill(
                    &kn, &view, &doc, &decays, &orders, alpha, discount, 2, false,
                )
                .expect("row");
                let reads = kn.reads_view(&view, y).expect("read");
                let base = reads[view.depth_max()];
                let pattern = |slot: usize| {
                    let held = f64::from(orders.count(slot, y));
                    let total = f64::from(orders.total(slot));
                    if total > 0.0 {
                        let kept = (held - discount).max(0.0) / total;
                        kept + discount * f64::from(orders.types(slot)) / total * base
                    } else {
                        (held + alpha * base) / (total + alpha)
                    }
                };
                let expected = [
                    base,
                    (f64::from(doc.count(y)) + alpha * base) / (f64::from(doc.total()) + alpha),
                    (decays[0].weight(y) + alpha * base) / (decays[0].mass() + alpha),
                    (decays[1].weight(y) + alpha * base) / (decays[1].mass() + alpha),
                    pattern(0),
                    pattern(1),
                    pattern(2),
                    reads[0],
                    reads[1],
                ];
                for (k, &value) in expected.iter().enumerate() {
                    let got = f64::from(rows.logs[k * vocab + y as usize]).exp();
                    assert!(
                        (got - value).abs() < 1e-6,
                        "expert {k} at token {y}: {got} vs {value}"
                    );
                }
                // The interaction row: zero for a first occurrence, the document log for a
                // repeat. `y = 4` has not appeared; token `1` has.
                rows.fill(&kn, &view, &doc, &decays, &orders, alpha, discount, 2, true)
                    .expect("row with interaction");
                let at = 9 * vocab;
                assert_eq!(rows.logs[at + y as usize], 0.0);
                assert_eq!(rows.logs[at + 1], rows.logs[vocab + 1]);
            }
            ctx.advance(y, kn.order(), kn.vocab());
            doc.push(y);
            orders.push(y);
            for cache in &mut decays {
                cache.push(y);
            }
        }
    }

    /// The pool normalizer is a distribution: with `a = e_0` it reproduces the base row's bits.
    #[test]
    fn the_pool_with_one_expert_is_that_expert() {
        let vocab = 4usize;
        let experts = 2usize;
        let logs = vec![-1.0f32, -2.0, -3.0, -4.0, -0.5, -0.7, -0.9, -1.1];
        let mut weights = [0.0f64; MAX_EXPERTS];
        weights[0] = 1.0;
        let mut logits = vec![0.0f64; vocab];
        for target in 0..vocab {
            let bits = pool_bits(&logs, &weights, &mut logits, target, vocab, experts);
            let z: f64 = (0..vocab).map(|y| f64::from(logs[y]).exp()).sum();
            let expected = -(f64::from(logs[target]).exp() / z).log2();
            assert!((bits - expected).abs() < 1e-12, "{bits} vs {expected}");
        }
    }

    /// The fit lowers the tune objective below the base-only start on rows where one expert is
    /// better on the observed token stream.
    #[test]
    fn the_pool_fit_improves_on_the_base() {
        let vocab = 4usize;
        let experts = 2usize;
        let mut positions = Vec::new();
        // Expert 0 is flat; expert 1 puts more mass on token 0 and less on the rest. Four tokens
        // keep the two rows from being affinely dependent on the support, which would make the
        // Hessian singular. The stream is nine-to-one token 0, so expert 1 is the better read.
        for target in [0u32, 0, 0, 0, 0, 0, 0, 0, 0, 1] {
            let mut logs = vec![0.0f32; experts * vocab];
            logs[0] = -0.2;
            logs[1] = -2.0;
            logs[2] = -2.0;
            logs[3] = -2.0;
            logs[vocab] = -0.1;
            logs[vocab + 1] = -3.0;
            logs[vocab + 2] = -3.0;
            logs[vocab + 3] = -4.0;
            positions.push(TunePosition {
                logs,
                target,
                bucket: 0,
                bytes: 1,
            });
        }
        let mut base = [0.0f64; MAX_EXPERTS];
        base[0] = 1.0;
        let indices: Vec<usize> = (0..positions.len()).collect();
        let start = objective(&positions, &indices, &base, &base, 0.0, vocab, experts);
        let fitted = fit_pool(&positions, &indices, &base, &base, 0.0, vocab, experts);
        let end = objective(&positions, &indices, &fitted, &base, 0.0, vocab, experts);
        assert!(end > start + 1e-6, "{start} -> {end}");
        assert!(
            fitted[1] > 0.1,
            "the informative expert gains weight: {fitted:?}"
        );
    }
}
