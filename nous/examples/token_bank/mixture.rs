//! Convex chunk, generation, the val pass and the EM step.

use crate::*;

/// The minimum held-out fires and precision a cascade head needs before admission.
pub(crate) const HEAD_MIN_FIRES: u64 = 100;
pub(crate) const HEAD_MIN_PRECISION: f64 = 0.90;

/// Whether a head's held-out audit admits it into the cascade.
pub(crate) fn head_admitted(fires: u64, precision: f64) -> bool {
    fires >= HEAD_MIN_FIRES && precision >= HEAD_MIN_PRECISION
}

/// One worker's pass over the tune sample or the score half.
pub(crate) struct ConvexChunk {
    pub(crate) rows: Vec<[f32; MAX_EXPERTS]>,
    /// The causal gate features of each sampled row, aligned with `rows`.
    pub(crate) features: Vec<[f32; GATE_FEATURES]>,
    pub(crate) buckets: Vec<u8>,
    /// The kinesin load of the token before each sampled row: `log2(p_doc / p_base)` at `t - 1`.
    pub(crate) deltas: Vec<f32>,
    pub(crate) bits_base: f64,
    pub(crate) bits_mix: f64,
    pub(crate) bits_single: [f64; MAX_EXPERTS],
    pub(crate) bytes: u64,
    pub(crate) sample_bytes: u64,
    pub(crate) sample_tokens: u64,
    pub(crate) tokens: u64,
    pub(crate) covered: [u64; MAX_EXPERTS],
    pub(crate) bits_base_doc: f64,
    pub(crate) bits_mix_doc: f64,
    pub(crate) tokens_doc: u64,
    /// The per-token best expert: the exact ceiling of any convex per-token weighting.
    pub(crate) bits_oracle: f64,
    pub(crate) wins: [u64; MAX_EXPERTS],
    /// Scored tokens where the base read or the mixture assigned probability zero. Either makes
    /// the reported bits/byte meaningless, so the count is printed instead of inferred from `inf`.
    pub(crate) bad_base: u64,
    pub(crate) bad_mix: u64,
    pub(crate) bad_p: u64,
    pub(crate) over_mix: u64,
    /// Scored tokens and their bits in half-bit bins of `-log2 mix`, for sizing a surprise gate.
    pub(crate) surprise_tokens: [u64; SURPRISE_BINS],
    pub(crate) surprise_bits: [f64; SURPRISE_BINS],
    /// Count attention by the exact row's top-1 agreement: bucket 0 is no fire, 1..=4 split
    /// `[0,.25)`, `[.25,.5)`, `[.5,.75)`, `[.75,1]`. Head bits and mixture bits are per token.
    pub(crate) attn_tokens: [u64; 5],
    pub(crate) attn_head_bits: [f64; 5],
    pub(crate) attn_mix_bits: [f64; 5],
    pub(crate) attn_right: [u64; 5],
    /// Scored tokens as `u32 id, u16 bytes, f64 mix, f64 base`, for a reread by a hybrid head.
    pub(crate) dump: Vec<u8>,
}

impl ConvexChunk {
    pub(crate) fn new() -> Self {
        Self {
            rows: Vec::new(),
            features: Vec::new(),
            buckets: Vec::new(),
            deltas: Vec::new(),
            bits_base: 0.0,
            bits_mix: 0.0,
            bits_single: [0.0; MAX_EXPERTS],
            bytes: 0,
            sample_bytes: 0,
            sample_tokens: 0,
            tokens: 0,
            covered: [0; MAX_EXPERTS],
            bits_base_doc: 0.0,
            bits_mix_doc: 0.0,
            tokens_doc: 0,
            bits_oracle: 0.0,
            wins: [0; MAX_EXPERTS],
            bad_base: 0,
            bad_mix: 0,
            bad_p: 0,
            over_mix: 0,
            surprise_tokens: [0; SURPRISE_BINS],
            surprise_bits: [0.0; SURPRISE_BINS],
            attn_tokens: [0; 5],
            attn_head_bits: [0.0; 5],
            attn_mix_bits: [0.0; 5],
            attn_right: [0; 5],
            dump: Vec::new(),
        }
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.rows.extend(other.rows);
        self.features.extend(other.features);
        self.buckets.extend(other.buckets);
        self.deltas.extend(other.deltas);
        self.bits_base += other.bits_base;
        self.bits_mix += other.bits_mix;
        for k in 0..MAX_EXPERTS {
            self.bits_single[k] += other.bits_single[k];
            self.wins[k] += other.wins[k];
            self.covered[k] += other.covered[k];
        }
        // These four are scalars; summing them inside the per-expert loop multiplied every count
        // by MAX_EXPERTS and made an `INVALID` line report 24x the true number.
        self.bad_base += other.bad_base;
        self.bad_mix += other.bad_mix;
        self.bad_p += other.bad_p;
        self.over_mix += other.over_mix;
        self.bytes += other.bytes;
        self.sample_bytes += other.sample_bytes;
        self.sample_tokens += other.sample_tokens;
        self.tokens += other.tokens;
        self.bits_base_doc += other.bits_base_doc;
        self.bits_oracle += other.bits_oracle;
        self.bits_mix_doc += other.bits_mix_doc;
        self.tokens_doc += other.tokens_doc;
        for bin in 0..SURPRISE_BINS {
            self.surprise_tokens[bin] += other.surprise_tokens[bin];
            self.surprise_bits[bin] += other.surprise_bits[bin];
        }
        for bucket in 0..5 {
            self.attn_tokens[bucket] += other.attn_tokens[bucket];
            self.attn_head_bits[bucket] += other.attn_head_bits[bucket];
            self.attn_mix_bits[bucket] += other.attn_mix_bits[bucket];
            self.attn_right[bucket] += other.attn_right[bucket];
        }
        self.dump.extend_from_slice(&other.dump);
    }
}

/// One worker's convex pass; `collect` stores the tune rows instead of scoring.
#[allow(
    clippy::too_many_arguments,
    reason = "one worker's slice: the token stream, the byte table, the expert timescales and the \
              read parameters are separate pieces with no shared owner"
)]
pub(crate) fn convex_chunk(
    kn: &TokenKn,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    len: &[u16],
    decay: &[f64],
    patterns: &[Vec<u8>],
    alpha: f64,
    doc_discount: f64,
    depth_experts: usize,
    phase: Option<(&PhaseCells, &PhaseTable, f64)>,
    class: Option<&ClassRead>,
    plan: Option<&PlanRead>,
    tape: Option<&TapeRead>,
    reverse: Option<(&[f64], &[f64])>,
    // The count-attention experts, in name order. They share one lattice and one window profile,
    // so each costs its own kernel evaluation and nothing else.
    attn: &[CountAttn],
    low: Option<&LowRank>,
    // The count softmax: mixing proportions a function of the context, fitted on the count
    // tensor. `O(k·d)` per read, because its components are already distributions.
    soft: Option<&CountSoftmax>,
    long_candidates: Option<usize>,
    story: Option<&StoryView<'_>>,
    weights: &[[f64; MAX_EXPERTS]],
    gate: Option<&TokenGate>,
    experts: usize,
    sample: usize,
    buckets: usize,
    bucket_mode: u8,
    stall: Option<(f64, f64, bool)>,
    collect: bool,
    dump: bool,
    read_cap: usize,
    base: u64,
    doc_base: usize,
) -> Result<ConvexChunk, String> {
    let mut out = ConvexChunk::new();
    let mut ctx = KnContext::default();
    let mut doc_cache = DocCache::new(0);
    let mut decays: Vec<DecayCache> = decay.iter().map(|&tau| DecayCache::new(tau)).collect();
    let mut doc_orders = DocOrders::new(patterns);
    let mut phase_fold = PhaseFold::new();
    let mut p = [0.0f64; MAX_EXPERTS];
    let class_index =
        2 + decay.len() + patterns.len() + usize::from(phase.is_some()) + depth_experts;
    let reverse_index = class_index + usize::from(class.is_some());
    let attn_index = reverse_index + usize::from(reverse.is_some());
    let low_index = attn_index + attn.len();
    let soft_index = low_index + usize::from(low.is_some());
    let long_index = soft_index + usize::from(soft.is_some());
    let plan_index = long_index + usize::from(long_candidates.is_some());
    let tape_index = plan_index + usize::from(plan.is_some());
    let story_index = tape_index + usize::from(tape.is_some());
    let mut long_head = long_candidates.map(LongHead::new);
    let mut attn_doc = AttnDoc::default();
    let mut attn_scratch = AttnScratch::new();
    let mut attn_profile: Vec<(u32, f64)> = Vec::new();
    let mut attn_slots: Vec<Option<AttnRead>> = attn.iter().map(|_| None).collect();
    let mut low_logits = vec![0.0f32; kn.vocab() as usize];
    let mut low_s = vec![0.0f32; low.map_or(0, |model| model.d)];
    let mut soft_h = vec![0.0f32; soft.map_or(0, |model| model.d)];
    let mut soft_a = vec![0.0f32; soft.map_or(0, |model| model.d)];
    let mut story_tilt = vec![0.0f64; kn.vocab() as usize];
    // The doc phase: which of the last eight tokens the document had already seen. `seen_rate`
    // carries the rate, so the gate reads a causal per-document state, not the token being read.
    let mut seen_ring;
    let mut seen_at;
    let mut seen_count;
    let mut seen_rate;
    let mut index = base;
    for (range_offset, &(a, b)) in ranges.iter().enumerate() {
        let doc = &tokens[a..b];
        let doc_index = doc_base + range_offset;
        let story_offset = story
            .and_then(|view| view.val_story.get(doc_index).copied())
            .unwrap_or(0) as usize;
        let mut story_read = story.and_then(|view| view.read(doc, story_offset));
        ctx.reset();
        doc_cache.reset();
        doc_orders.reset();
        phase_fold.reset();
        attn_doc.reset();
        if let Some(head) = long_head.as_mut() {
            head.reset();
        }
        let mut plan_state = plan.map(PlanRead::state);
        let mut tape_state = tape.map(TapeRead::state);
        let mut previous = u32::MAX;
        seen_ring = [false; 8];
        seen_at = 0;
        seen_count = 0;
        seen_rate = 0.0;
        for cache in &mut decays {
            cache.reset();
        }
        for (position, &y) in doc.iter().enumerate() {
            let _ = position;
            let view = kn.view_to(&ctx, read_cap);
            let bucket = if bucket_mode == 0 {
                0
            } else if bucket_mode == 1 {
                let load = usize::from(doc_cache.total() > 0)
                    + decays.iter().filter(|cache| cache.mass() > 0.0).count()
                    + (0..doc_orders.len())
                        .filter(|&k| doc_orders.total(k) > 0)
                        .count();
                load.min(buckets - 1)
            } else if bucket_mode == 2 {
                (position / 256).min(buckets - 1)
            } else {
                // The KN load, as the depth the context matched: 0 (no match) through 4. The
                // successor *count* is degenerate here because `--kn-deep-min-total` prunes every
                // context below its threshold, so a matched context is always in the top bucket.
                // Depth is the load the step gate actually has: how much of the suffix the exact
                // table can vouch for.
                view.depth_max().min(buckets - 1)
            };
            // One distance profile per position; every count-attention expert reweights it with
            // its own bandwidth, power and alpha, so K experts cost one window sweep and K kernel
            // passes, not K sweeps.
            let nearest = match attn.first() {
                None => None,
                Some(model) => {
                    while attn_doc.cells.len() <= position {
                        let pushed = attn_doc.cells.len();
                        attn_doc.push(doc, pushed, &model.lattice);
                    }
                    model.window(&attn_doc, doc, position, &mut attn_profile)
                }
            };
            for (slot, model) in attn_slots.iter_mut().zip(attn) {
                *slot = nearest.and_then(|nearest| {
                    model.read_profile(doc, position, &attn_profile, nearest, &mut attn_scratch)
                });
            }
            let attn_read = attn_slots.as_slice();
            let attn0 = attn_read.first().and_then(Option::as_ref);
            let long_read = if let Some(head) = long_head.as_ref() {
                if !collect || index.is_multiple_of(sample as u64) {
                    head.read(doc, position)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(head) = long_head.as_mut() {
                head.push(doc, position);
            }
            // The gate reads the prefix only: depth, document load, decay mass, the count-attention
            // read's agreement and weight, and the position. The target is not a feature, so
            // generation and the val pass compute the same vector.
            let mut decay_mass = [0.0f64; 2];
            for (slot, cache) in decays.iter().take(2).enumerate() {
                decay_mass[slot] = cache.mass();
            }
            let feature = gate_features(
                view.depth_max(),
                u64::from(doc_cache.total()),
                &decay_mass,
                (0..doc_orders.len())
                    .filter(|&k| doc_orders.total(k) > 0)
                    .count(),
                doc_orders.len().max(1),
                position,
                seen_rate,
                attn0.map(|read| {
                    (
                        read.candidates[0].0,
                        read.agreement,
                        read.key_count,
                        read.distance,
                        read.total,
                    )
                }),
                previous,
            );
            let mut token_w = [0.0f64; MAX_EXPERTS];
            if !collect {
                match gate {
                    Some(gate) => gate.weights(&feature, &mut token_w),
                    None => token_w = weights[bucket],
                }
            }
            let reads = kn
                .reads_view(&view, y)
                .ok_or("token outside the alphabet")?;
            let p0 = reads[view.depth_max()];
            p[0] = p0;
            p[1] = (f64::from(doc_cache.count(y)) + alpha * p0)
                / (f64::from(doc_cache.total()) + alpha);
            let mut present = [false; MAX_EXPERTS];
            present[0] = true;
            present[1] = doc_cache.count(y) > 0;
            for (k, cache) in decays.iter().enumerate() {
                let held = cache.weight(y);
                p[2 + k] = (held + alpha * p0) / (cache.mass() + alpha);
                present[2 + k] = held > 0.0;
            }
            for k in 0..doc_orders.len() {
                let held = doc_orders.count(k, y);
                let total = doc_orders.total(k);
                // Absolute discounting is exact on a doc-local table: every stored count is at
                // least one, so `count - D` is non-negative for `D <= 1`, and the read leaves
                // `D·types/total` for the base, exactly the mass the discounts remove.
                p[2 + decay.len() + k] = if doc_discount > 0.0 && total > 0 {
                    let kept = if held == 0 {
                        0.0
                    } else {
                        (f64::from(held) - doc_discount) / f64::from(total)
                    };
                    let backoff = doc_discount * f64::from(doc_orders.types(k)) / f64::from(total);
                    kept + backoff * p0
                } else {
                    (f64::from(held) + alpha * p0) / (f64::from(total) + alpha)
                };
                present[2 + decay.len() + k] = held > 0;
            }
            if let Some((lattice, grid, smoothing)) = phase {
                let cell = phase_fold.cell(lattice);
                let held = grid.count(cell, y);
                let total = grid.total(cell);
                p[2 + decay.len() + patterns.len()] =
                    (f64::from(held) + smoothing * p0) / (total as f64 + smoothing);
                present[2 + decay.len() + patterns.len()] = held > 0;
            }
            let depth_base = 2 + decay.len() + patterns.len() + usize::from(phase.is_some());
            for depth in 0..depth_experts {
                p[depth_base + depth] = reads[depth.min(view.depth_max())];
                present[depth_base + depth] = true;
            }
            if let Some(class) = class {
                p[class_index] = class.prob(previous, y);
                present[class_index] = true;
            }
            if let Some((p1, z)) = reverse {
                p[reverse_index] = kn.reverse_prob(p1, z, previous, y);
                present[reverse_index] = previous != u32::MAX;
            }
            for (slot, model) in attn.iter().enumerate() {
                let read = attn_read[slot].as_ref();
                p[attn_index + slot] = match read {
                    None => p0,
                    Some(read) => CountAttn::pool(read, y, model.power, p0, |token| {
                        kn.reads_view(&view, token)
                            .map_or(0.0, |reads| reads[view.depth_max()])
                    }),
                };
                present[attn_index + slot] = read.is_some();
            }
            if let Some(model) = low {
                // The tune pass only keeps one position in `sample`; the other reads are unused,
                // and a full softmax per unused token is the val pass's dominant cost.
                if !collect || index.is_multiple_of(sample as u64) {
                    p[low_index] = model
                        .prob_with(&doc[..position], y, &mut low_logits, &mut low_s)
                        .unwrap_or(p0);
                    present[low_index] = true;
                }
            }
            if let Some(model) = soft {
                match model.prob_with(&doc[..position], y, &mut soft_h, &mut soft_a) {
                    Some(held) => {
                        p[soft_index] = held;
                        present[soft_index] = true;
                    }
                    None => p[soft_index] = p0,
                }
            }
            if long_candidates.is_some() {
                p[long_index] = match &long_read {
                    Some(read) => LongHead::prob(read, y, kn.vocab(), p0),
                    None => p0,
                };
                present[long_index] = long_read.is_some();
            }
            if let (Some(plan), Some(state)) = (plan, plan_state.as_ref()) {
                p[plan_index] = state.prob(plan, y);
                present[plan_index] = true;
            }
            if let (Some(tape), Some(state)) = (tape, tape_state.as_ref()) {
                p[tape_index] = state.prob(tape, y, p0);
                present[tape_index] = state.covered();
            }
            if let Some(model) = story {
                let in_story = story_offset > 0 && position >= story_offset;
                let content = in_story
                    && story_read.as_ref().is_some_and(|read| {
                        read.content_tilt(
                            |token| {
                                kn.reads_view(&view, token)
                                    .map_or(0.0, |reads| reads[view.depth_max()])
                            },
                            &mut story_tilt,
                        )
                    });
                p[story_index] = match story_read.as_ref() {
                    Some(read) if in_story => {
                        if content {
                            p0 * story_tilt[y as usize]
                        } else {
                            read.prob(y, p0, model.alpha)
                        }
                    }
                    _ => p0,
                };
                present[story_index] = in_story && story_read.is_some();
            }
            if collect {
                if index.is_multiple_of(sample as u64) {
                    let mut row = [0.0f32; MAX_EXPERTS];
                    for k in 0..experts {
                        row[k] = p[k] as f32;
                    }
                    out.rows.push(row);
                    out.features.push(feature);
                    out.buckets.push(bucket as u8);
                    out.deltas.push(seen_rate as f32);
                    out.sample_bytes += u64::from(len[y as usize]);
                    out.sample_tokens += 1;
                }
            } else {
                let w = &token_w;
                let mix: f64 = (0..experts).map(|k| w[k] * p[k]).sum();
                let mix = stall_gate(mix, p0, seen_rate, stall);
                // The read-agreement report is the first count-attention expert's: the per-expert
                // sole b/B above is the quality line for every one of them.
                if let Some(read0) = attn_read.first() {
                    let read_bucket = match read0.as_ref() {
                        None => 0,
                        Some(read) => 1 + ((read.agreement * 4.0) as usize).min(3),
                    };
                    out.attn_tokens[read_bucket] += 1;
                    out.attn_head_bits[read_bucket] -= p[attn_index].log2();
                    out.attn_mix_bits[read_bucket] -= mix.log2();
                    if let Some(read) = read0.as_ref() {
                        out.attn_right[read_bucket] += u64::from(read.candidates[0].0 == y);
                    }
                }
                if p0 <= 0.0 {
                    out.bad_base += 1;
                }
                if mix <= 0.0 {
                    out.bad_mix += 1;
                }
                if mix > 1.0 + 1e-9 {
                    out.over_mix += 1;
                }
                out.bits_mix -= mix.log2();
                if mix > 0.0 {
                    let surprise = -mix.log2();
                    let bin = ((surprise * 2.0) as usize).min(SURPRISE_BINS - 1);
                    out.surprise_tokens[bin] += 1;
                    out.surprise_bits[bin] += surprise;
                }
                if dump {
                    out.dump.extend_from_slice(&y.to_le_bytes());
                    out.dump.extend_from_slice(&len[y as usize].to_le_bytes());
                    out.dump.extend_from_slice(&mix.to_le_bytes());
                    out.dump.extend_from_slice(&p0.to_le_bytes());
                }
                let mut best = 0usize;
                let mut best_bits = f64::INFINITY;
                for k in 0..experts {
                    let bits = -p[k].log2();
                    out.bits_single[k] += bits;
                    // A per-token ceiling is only meaningful over valid probabilities: `p > 1`
                    // gives negative bits and would make the ceiling beat the entropy bound.
                    if !(0.0..=1.0).contains(&p[k]) {
                        out.bad_p += 1;
                        continue;
                    }
                    if bits < best_bits {
                        best_bits = bits;
                        best = k;
                    }
                }
                // `best_bits` is already `-log2 p`, a positive code length; subtracting it made
                // the 200M ceiling print as -1.1574 b/B instead of +1.1574.
                if best_bits.is_finite() {
                    out.bits_oracle += best_bits;
                    out.wins[best] += 1;
                }
            }
            out.bits_base -= p0.log2();
            if present[1] {
                out.bits_base_doc -= p0.log2();
                if !collect {
                    let mix: f64 = (0..experts).map(|k| token_w[k] * p[k]).sum::<f64>();
                    let mix = stall_gate(mix, p0, seen_rate, stall);
                    out.bits_mix_doc -= mix.log2();
                }
                out.tokens_doc += 1;
            }
            out.bytes += u64::from(len[y as usize]);
            out.tokens += 1;
            for k in 0..experts {
                if present[k] {
                    out.covered[k] += 1;
                }
            }
            // The kinesin load: the doc phase over the last eight reads. A rate near one means the
            // document has been repeating itself and its own tables are the better head; a rate
            // near zero means the document is novel and the step stalls to the base.
            if seen_ring[seen_at] {
                seen_count -= 1;
            }
            seen_count += usize::from(present[1]);
            seen_ring[seen_at] = present[1];
            seen_at = (seen_at + 1) % seen_ring.len();
            let width = f64::from(u32::try_from(seen_ring.len()).expect("eight slots"));
            seen_rate = f64::from(u32::try_from(seen_count).expect("eight slots")) / width;
            ctx.advance(y, kn.order(), kn.vocab());
            doc_cache.push(y);
            doc_orders.push(y);
            for cache in &mut decays {
                cache.push(y);
            }
            if phase.is_some() {
                phase_fold.advance(y);
            }
            if let (Some(plan), Some(state)) = (plan, plan_state.as_mut()) {
                state.observe(plan, y);
            }
            if let (Some(tape), Some(state)) = (tape, tape_state.as_mut()) {
                state.observe(tape, y);
            }
            if story_offset > 0 && position >= story_offset {
                if let Some(read) = story_read.as_mut() {
                    // The scoring pass has no run cap; the tracker is a generation control.
                    read.observe(y, &doc[..=position], &[]);
                }
            }
            previous = y;
            index += 1;
        }
    }
    Ok(out)
}

/// The fitted retrieval index, the document ranges it indexes, the stream and the content mask.
pub(crate) type RetrievalView<'a> = (
    &'a RetrievalIndex,
    &'a [(usize, usize)],
    &'a [u32],
    &'a [bool],
);

/// Draw from the fitted mixture one token at a time.
///
/// The mixture is a convex combination of proper distributions, so the per-candidate sum must be
/// one. The caller prints the largest deviation it observed; a transcription error in any expert's
/// normaliser shows up there instead of silently biasing every sample.
#[allow(
    clippy::too_many_arguments,
    reason = "the same expert set as the score path, plus the sampling temperature; splitting it \
              would let the generator and the scorer drift apart"
)]
#[allow(
    clippy::fn_params_excessive_bools,
    reason = "the decoder dials are a flat argument list; folding them into a struct would \
              restate every call site for no behavioural gain"
)]
pub(crate) fn generate_chunk(
    kn: &TokenKn,
    prompt: &[u32],
    steps: usize,
    temp: f64,
    top_k: usize,
    seed: u64,
    vocab: u32,
    decay: &[f64],
    patterns: &[Vec<u8>],
    alpha: f64,
    doc_discount: f64,
    depth_experts: usize,
    phase: Option<(&PhaseCells, &PhaseTable, f64)>,
    class: Option<&ClassRead>,
    plan: Option<&PlanRead>,
    tape: Option<&TapeRead>,
    reverse: Option<(&[f64], &[f64])>,
    // The count-attention experts; the first owns the copy path and the step probe.
    attn: &[CountAttn],
    low: Option<&LowRank>,
    // The count softmax: mixing proportions a function of the context, fitted on the count
    // tensor. `O(k·d)` per read, because its components are already distributions.
    soft: Option<&CountSoftmax>,
    long_candidates: Option<usize>,
    session: Option<&[u32]>,
    turns: Option<&TurnTable>,
    corpus: Option<&[u32]>,
    contradiction: bool,
    attn_copy: bool,
    stop: &[bool],
    cue: &[bool],
    token_bytes: &[Vec<u8>],
    refuse: &[u32],
    weights: &[f64; MAX_EXPERTS],
    experts: usize,
    show_top: usize,
    no_repeat: usize,
    no_abstain: bool,
    exact_base: bool,
    exact_depth: usize,
    suffix: Option<&SuffixIndex<'_>>,
    suffix_order: usize,
    suffix_floor: usize,
    suffix_min: u32,
    story: Option<(usize, f64, f64, usize)>,
    story_slot: bool,
    story_slot_depth: usize,
    story_stitch: bool,
    story_gate_depth: usize,
    story_anchor: bool,
    story_anchor_gap: usize,
    story_anchor_depth: usize,
    story_opener: usize,
    story_opener_chunks: bool,
    story_clause: usize,
    story_lead: f64,
    story_content_depth: usize,
    story_run_cap: usize,
    story_content_gate: bool,
    story_force_open: bool,
    story_bag_force: bool,
    story_kn: bool,
    story_smooth: f64,
    story_content: &[bool],
    prompt_weight: f64,
    local_match_weight: f64,
    retrieval: Option<RetrievalView<'_>>,
    retrieval_weight: f64,
    retrieval_k: usize,
    retrieval_position_weight: f64,
    retrieval_window: usize,
    role_block: &[bool],
    ledger: &mut Ledger,
    threads: usize,
) -> Result<GenRun, String> {
    let mut ctx = KnContext::default();
    let mut doc_cache = DocCache::new(0);
    let mut decays: Vec<DecayCache> = decay.iter().map(|&tau| DecayCache::new(tau)).collect();
    let mut doc_orders = DocOrders::new(patterns);
    let mut phase_fold = PhaseFold::new();
    let suffix_trace = std::env::var_os("APEIRON_SUFFIX_TRACE").is_some();
    let mut suffix_orders: Vec<u16> = Vec::new();
    let class_index =
        2 + decay.len() + patterns.len() + usize::from(phase.is_some()) + depth_experts;
    let reverse_index = class_index + usize::from(class.is_some());
    let attn_index = reverse_index + usize::from(reverse.is_some());
    let low_index = attn_index + attn.len();
    let soft_index = low_index + usize::from(low.is_some());
    let long_index = soft_index + usize::from(soft.is_some());
    let plan_index = long_index + usize::from(long_candidates.is_some());
    let tape_index = plan_index + usize::from(plan.is_some());
    let story_index = tape_index + usize::from(tape.is_some());
    let mut attn_doc = AttnDoc::default();
    let mut attn_scratch = AttnScratch::new();
    let mut attn_profile: Vec<(u32, f64)> = Vec::new();
    let mut attn_slots: Vec<Option<AttnRead>> = attn.iter().map(|_| None).collect();
    let mut low_probs = vec![0.0f32; kn.vocab() as usize];
    let mut soft_probs = vec![0.0f32; kn.vocab() as usize];
    let mut low_s = vec![0.0f32; low.map_or(0, |model| model.d)];
    let mut soft_h = vec![0.0f32; soft.map_or(0, |model| model.d)];
    let mut soft_a = vec![0.0f32; soft.map_or(0, |model| model.d)];
    let mut content_tilt = vec![0.0f64; vocab as usize];
    let mut long_head = long_candidates.map(LongHead::new);
    let mut doc = prompt.to_vec();
    if let Some(head) = long_head.as_mut() {
        for position in 0..doc.len() {
            head.push(&doc, position);
        }
    }
    // The prompt is the only long-range state the decoder is given. `--prompt-weight` mixes its
    // unigram distribution into every step, so a scene's nouns survive after the n-gram window has
    // moved past them; zero leaves the fitted mixture unchanged.
    let mut prompt_counts = vec![0u32; kn.vocab() as usize];
    let empty_view = kn.view_to(&KnContext::default(), usize::MAX);
    for &y in prompt {
        // Keep content words: a token the fitted unigram already expects everywhere ("the", a
        // number, a URL fragment) carries no topic and only feeds the decoder's repetition.
        let common = kn
            .reads_view(&empty_view, y)
            .is_some_and(|reads| reads[0] >= 0.001);
        if !common {
            prompt_counts[y as usize] = prompt_counts[y as usize].saturating_add(1);
        }
    }
    let prompt_total: f64 = prompt_counts.iter().map(|&count| f64::from(count)).sum();
    // The retrieval read is fixed before sampling: the prompt selects the paragraphs, and a
    // generated token cannot change what was asked.
    let retrieval_counts = retrieval.map(|(index, ranges, stream, content)| {
        index.counts(stream, ranges, prompt, content, retrieval_k, vocab)
    });
    // The positional read is also fixed before sampling: the prompt selects the stories and the
    // story offset selects the token position. It reads a window around the aligned position,
    // not the whole story, so the expert adds narrative progression rather than another bag.
    let retrieval_docs =
        retrieval.map(|(index, _, _, content)| index.top_k(prompt, content, retrieval_k));
    let mut story_read = match (story, retrieval_docs.as_ref(), retrieval) {
        (Some((span, _, beta, window)), Some(docs), Some((index, ranges, stream, _))) => {
            let read = StoryRead::fit(index, ranges, stream, docs, span)
                .map(|read| read.with_content(beta, window));
            if story_anchor {
                read.map(|read| read.with_anchor(token_bytes))
            } else if story_opener >= 2 {
                read.map(|read| {
                    let read = read
                        .with_lead(story_lead)
                        .with_run_cap(story_run_cap, token_bytes);
                    if story_clause >= 2 {
                        read.with_opener_clauses(
                            token_bytes,
                            story_content,
                            story_opener,
                            story_clause,
                        )
                    } else if story_opener_chunks {
                        read.with_opener_chunks(token_bytes, story_content, story_opener)
                    } else {
                        read.with_opener(token_bytes, story_content, story_opener)
                    }
                })
            } else if story_stitch {
                read.map(|read| read.with_stitch(token_bytes))
            } else if story_slot {
                read.map(StoryRead::with_slot)
            } else {
                read
            }
        }
        _ => None,
    };
    // A determiner is a grammatical slot the exact row fills with a noun. The plan may name that
    // noun; the row still decides whether it is a successor.
    let determiner: Vec<bool> = if story_slot || story_anchor {
        token_bytes
            .iter()
            .map(|bytes| crate::story::determiner_bytes(bytes))
            .collect()
    } else {
        Vec::new()
    };
    let mut position_counts = if retrieval_position_weight > 0.0 {
        vec![0u32; vocab as usize]
    } else {
        Vec::new()
    };
    let mut position_touched: Vec<u32> = Vec::new();
    let mut pushed = 0usize;
    let mut previous = u32::MAX;
    // The generated position of the last injected plan anchor. The gap is the row's room to
    // write the clause around the anchor before the plan names the next noun.
    let mut last_anchor_at = 0usize;
    let mut plan_state = plan.map(PlanRead::state);
    let mut tape_state = tape.map(TapeRead::state);
    for &y in prompt {
        ctx.advance(y, kn.order(), kn.vocab());
        doc_cache.push(y);
        doc_orders.push(y);
        for cache in &mut decays {
            cache.push(y);
        }
        if phase.is_some() {
            phase_fold.advance(y);
        }
        if let (Some(plan), Some(state)) = (plan, plan_state.as_mut()) {
            state.observe(plan, y);
        }
        if let (Some(tape), Some(state)) = (tape, tape_state.as_mut()) {
            state.observe(tape, y);
        }
        previous = y;
    }
    let mut out = Vec::with_capacity(steps);
    let mut attn_steps = Vec::with_capacity(steps);
    let mut model_bits = 0.0f64;
    let mut model_steps = 0usize;
    let mut worst_sum = 0.0f64;
    // A raw small seed (`--seed 7`) leaves the xorshift's first draw near zero, so the inverse CDF
    // lands on the first token id with any mass: usually a comma or a period. Mix the seed first.
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut probs = vec![0.0f64; vocab as usize];
    let mut blocked = vec![false; vocab as usize];
    // The tokenizer's artifacts are a property of the vocabulary, not of the step: index them
    // once so the final mask is a lookup.
    let artifact_mask: Vec<bool> = token_bytes
        .iter()
        .map(|bytes| html_artifact(bytes) || letter_fragment(bytes))
        .collect();
    let opener_mask: Vec<bool> = token_bytes
        .iter()
        .map(|bytes| sentence_opener(bytes))
        .collect();
    let mut p = [0.0f64; MAX_EXPERTS];
    let mut top: Vec<(u32, f64)> = Vec::new();
    let mut copy: Option<(Vec<u32>, usize)> = None;
    // A ledger mention is a span the decoder resumes after, not an answer. The older copy
    // stages end the generation when their span is finished; a mention must not.
    let mut mention_copy = false;
    // The stage that produced the answer, for the provenance tag: a copied span is `span`, the
    // relation index is `tool`, a sampled continuation is `count`, and a refused answer is
    // `unknown`.
    let mut provenance = "count";
    // The turn read is fixed before sampling: the question is the prompt's last user turn, and a
    // generated token cannot change what was asked.
    let turn_probe = turns.and_then(|table| table.read(last_question(&doc, token_bytes)));
    let turn_span = turn_probe.as_ref().map(|probe| probe.span.clone());
    let mut abstain: Option<(f64, f64)> = None;
    for _ in 0..steps {
        let nearest = match attn.first() {
            None => None,
            Some(model) => {
                while pushed < doc.len() {
                    attn_doc.push(&doc, pushed, &model.lattice);
                    pushed += 1;
                }
                model.window(&attn_doc, &doc, doc.len(), &mut attn_profile)
            }
        };
        for (slot, model) in attn_slots.iter_mut().zip(attn) {
            *slot = nearest.and_then(|nearest| {
                model.read_profile(&doc, doc.len(), &attn_profile, nearest, &mut attn_scratch)
            });
        }
        let attn_read = attn_slots.as_slice();
        let attn0 = attn_read.first().and_then(Option::as_ref);
        // A declaration the corpus contradicts is refused before any stage reads: the session's
        // binding and the fitted relation disagree, and the cascade has no source to adjudicate.
        if contradiction && out.is_empty() && copy.is_none() {
            copy = Some((refuse.to_vec(), 0));
            provenance = "unknown";
        }
        if (attn_copy || session.is_some() || turns.is_some()) && out.is_empty() && copy.is_none() {
            if attn_copy {
                if let Some(model) = attn.first() {
                    if let Some((mut source, _)) =
                        model.span_source(&attn_doc, &doc, doc.len(), ATTN_COPY_MAX_COUNT)
                    {
                        if cue.get(doc[source] as usize).copied().unwrap_or(false) {
                            source += 1;
                        }
                        let mut span = Vec::new();
                        while source < doc.len() && span.len() < 16 {
                            let token = doc[source];
                            span.push(token);
                            source += 1;
                            if stop.get(token as usize).copied().unwrap_or(false) {
                                break;
                            }
                        }
                        if !span.is_empty() {
                            copy = Some((span, 0));
                            provenance = "span";
                        }
                    }
                }
            }
            // The session fact is declared in an earlier turn; it wins over the corpus table
            // because it is this session's binding, not a fitted answer.
            if copy.is_none() {
                if let Some(span) = session {
                    if !span.is_empty() {
                        copy = Some((span.to_vec(), 0));
                        provenance = "span";
                    }
                }
            }
            // The document span is the stated fact; the turn table is the corpus answer. The
            // document read wins when it fires, because it reads the text in front of it.
            if copy.is_none() {
                if let Some(span) = turn_span.as_ref() {
                    if !span.is_empty() {
                        copy = Some((span.clone(), 0));
                        provenance = "span";
                    }
                }
            }
        }
        // The corpus read is stage 4, after the turn table and before sampling. It answers only
        // at an answer cue, and only with a sentence that exists in the fit corpus.
        if out.is_empty() && copy.is_none() && answer_cue_at_end(&doc, token_bytes) {
            if let Some(span) = corpus {
                if !span.is_empty() {
                    copy = Some((span.to_vec(), 0));
                    provenance = "tool";
                }
            }
        }
        // A span read is the answer. Emit its tokens without building the mixture: the
        // 151,646-way vocabulary loop is the decoder's cost, and a copied token does not use it.
        let mut release_mention = false;
        if let Some((span, cursor)) = copy.as_mut() {
            let token = span[*cursor];
            *cursor += 1;
            let finished = *cursor >= span.len();
            out.push(token);
            if let Some(read) = story_read.as_mut() {
                read.observe(token, &out, token_bytes);
            }
            attn_steps.push(None);
            doc.push(token);
            // A copied ledger span is a generated token like any other: the long head indexes
            // every position once, in order. Skipping the span leaves `pushed` behind and the
            // next sampled token trips the order check.
            if let Some(head) = long_head.as_mut() {
                head.push(&doc, doc.len() - 1);
            }
            if let (Some(plan), Some(state)) = (plan, plan_state.as_mut()) {
                state.observe(plan, token);
            }
            if let (Some(tape), Some(state)) = (tape, tape_state.as_mut()) {
                state.observe(tape, token);
            }
            ctx.advance(token, kn.order(), kn.vocab());
            doc_cache.push(token);
            doc_orders.push(token);
            for cache in &mut decays {
                cache.push(token);
            }
            if phase.is_some() {
                phase_fold.advance(token);
            }
            previous = token;
            ledger.note(token, out.len());
            if finished {
                if mention_copy {
                    release_mention = true;
                } else {
                    break;
                }
            }
            if !release_mention {
                continue;
            }
        }
        if release_mention {
            copy = None;
            mention_copy = false;
        }
        // The ledger's one read: at a sentence boundary, if the focus has not been mentioned for
        // `interval` tokens, copy its surface. The span is the prompt's entity, not a canned
        // sentence; the base model still chooses every predicate around it.
        let due = ledger
            .entities
            .get(ledger.focus)
            .is_some_and(|entity| out.len() >= entity.last_at.saturating_add(ledger.interval));
        if due {
            let at_boundary = previous != u32::MAX && {
                let bytes = &token_bytes[previous as usize];
                bytes
                    .iter()
                    .rev()
                    .find(|byte| !byte.is_ascii_whitespace() && **byte != b'"' && **byte != b'\'')
                    .is_some_and(|byte| matches!(byte, b'.' | b'!' | b'?' | b'\n'))
            };
            if at_boundary {
                let span = ledger
                    .entities
                    .get(ledger.focus)
                    .filter(|entity| !entity.tokens.is_empty())
                    .map(|entity| entity.tokens.clone());
                if let Some(span) = span {
                    copy = Some((span, 0));
                    mention_copy = true;
                    provenance = "ledger";
                    continue;
                }
            }
        }
        // Hard no-repeat window: block any token that would complete an n-gram already in the
        // generated output. This is a decoder control, not a change to the fitted counts.
        if no_repeat >= 2 {
            blocked.fill(false);
            let n = no_repeat;
            if out.len() >= n {
                let suffix = &out[out.len() - (n - 1)..];
                for i in 0..=out.len() - n {
                    if &out[i..i + n - 1] == suffix {
                        blocked[out[i + n - 1] as usize] = true;
                    }
                }
            }
        }
        // Document-local match: the most recent earlier occurrence of the last four tokens. This
        // is the cheap half of the match expert; it can only persist an entity already in the
        // prompt or output, not introduce one the prompt names but the text has not used.
        let local_match = if local_match_weight > 0.0 && doc.len() > 4 {
            let end = doc.len();
            let mut found = None;
            for at in (4..end).rev() {
                if doc[at - 4..at] == doc[end - 4..end] {
                    found = Some(doc[at]);
                    break;
                }
            }
            found
        } else {
            None
        };
        let position_total = if retrieval_position_weight > 0.0 {
            match (retrieval_docs.as_ref(), retrieval) {
                (Some(docs), Some((index, ranges, stream, _))) => index.position_counts_into(
                    docs,
                    ranges,
                    stream,
                    out.len(),
                    retrieval_window,
                    &mut position_counts,
                    &mut position_touched,
                ),
                _ => 0.0,
            }
        } else {
            0.0
        };
        let view = kn.view_to(&ctx, usize::MAX);
        if let Some(model) = low {
            model.distribution(&doc, &mut low_probs, &mut low_s);
        }
        if let Some(model) = soft {
            model.distribution(&doc, &mut soft_probs, &mut soft_h, &mut soft_a);
        }
        let long_read = long_head
            .as_ref()
            .and_then(|head| head.read(&doc, doc.len()));
        // The longest exact suffix with corpus evidence, computed once per token. `None` leaves
        // the base read unchanged; `Some` smooths it over the longest match's successors.
        let suffix_read =
            suffix.and_then(|index| index.read(&doc, suffix_order, suffix_floor, suffix_min));
        if suffix_trace {
            suffix_orders.push(suffix_read.as_ref().map_or(0, |read| read.order as u16));
        }
        // The plan's content window is fixed for the step: the exact partition over the bag is
        // computed once, then every candidate reads its factor. The row's support is not widened.
        let content = match (story, story_read.as_ref()) {
            (Some((_, _, beta, _)), Some(read)) if beta > 0.0 && !story_slot => {
                // The plan's word can be absent at the deepest exact cut while a shallower
                // exact cut supports it; the content dial selects the support the plan is
                // allowed to steer. `--story-smooth` blends the smoothed view into that same
                // base, and the tilt's normaliser is taken over the blended row: a base used
                // for the factors but not for the normaliser would not be a distribution.
                let base_of = |token: u32| {
                    let exact = kn
                        .read_exact_view_at(&view, token, story_content_depth)
                        .unwrap_or(0.0);
                    if story_kn {
                        kn.read_view(&view, token).unwrap_or(0.0)
                    } else if story_smooth > 0.0 {
                        (1.0 - story_smooth) * exact
                            + story_smooth * kn.read_view(&view, token).unwrap_or(0.0)
                    } else {
                        exact
                    }
                };
                read.content_tilt(base_of, &mut content_tilt)
            }
            _ => false,
        };
        if content && std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
            if let Some(read) = story_read.as_ref() {
                if let Some(head) = read.bag_head() {
                    let bytes = token_bytes
                        .get(head as usize)
                        .map_or([].as_slice(), Vec::as_slice);
                    let support = kn
                        .read_exact_view_at(&view, head, story_content_depth)
                        .unwrap_or(0.0);
                    println!(
                        "tilt bag head {:?} exact {support:.6} lead {:.1}",
                        String::from_utf8_lossy(bytes),
                        read.lead
                    );
                }
            }
        }
        let slot = if story_slot && previous != u32::MAX && determiner[previous as usize] {
            story_read.as_mut().and_then(|read| {
                read.slot_word(
                    |token| {
                        !role_blocked(role_block, token_bytes, previous, token as usize)
                            && kn
                                .read_exact_view_at(&view, token, story_slot_depth)
                                .unwrap_or(0.0)
                                > 0.0
                    },
                    story_content,
                )
            })
        } else {
            None
        };
        // A determiner opens a noun slot. The plan supplies the noun, the row supplies every
        // other token; the gap is the row's room to write the clause around it.
        let span_active = story_read.as_ref().is_some_and(StoryRead::anchoring);
        let at_slot = story_anchor
            && previous != u32::MAX
            && determiner[previous as usize]
            && (span_active || out.len() >= last_anchor_at.saturating_add(story_anchor_gap));
        let anchor = if story_anchor {
            story_read.as_mut().and_then(|read| {
                read.anchor_word(at_slot, |token| {
                    !role_blocked(role_block, token_bytes, previous, token as usize)
                        && kn
                            .read_exact_view_at(&view, token, story_anchor_depth)
                            .unwrap_or(0.0)
                            > 0.0
                })
            })
        } else {
            None
        };
        if anchor.is_some() {
            last_anchor_at = out.len();
        }
        // A sentence boundary is where the n-gram window carries no topic: the row's last three
        // tokens are a full stop and an opener. The plan supplies the opening span of the next
        // sentence and the row writes the predicate, so the sentence starts on the plan's topic
        // without the plan's words being copied as a run.
        let sentence_end = previous != u32::MAX
            && crate::story::ends_sentence(
                token_bytes
                    .get(previous as usize)
                    .map_or(&[], Vec::as_slice),
            );
        let clause_end = story_clause >= 2
            && previous != u32::MAX
            && crate::story::ends_clause(
                token_bytes
                    .get(previous as usize)
                    .map_or(&[], Vec::as_slice),
            );
        let opener = if story_opener >= 2 {
            story_read.as_mut().and_then(|read| {
                read.opener_word(
                    out.is_empty() || sentence_end || clause_end,
                    |token| {
                        !role_blocked(role_block, token_bytes, previous, token as usize)
                            && (story_force_open
                                || kn.read_exact_view_at(&view, token, 1).unwrap_or(0.0) > 0.0)
                    },
                    token_bytes,
                )
            })
        } else {
            None
        };
        let stitch = if story_stitch {
            story_read.as_mut().and_then(|read| {
                let last = &doc[doc.len().saturating_sub(8)..];
                read.stitch_token(story_content, last, |token| {
                    !role_blocked(role_block, token_bytes, previous, token as usize)
                        && kn
                            .read_exact_view_at(&view, token, story_gate_depth)
                            .unwrap_or(0.0)
                            > 0.0
                })
            })
        } else {
            None
        };
        let eval = |y: u32, p: &mut [f64; MAX_EXPERTS]| -> Result<f64, String> {
            let reads = kn
                .reads_view(&view, y)
                .ok_or("generation read outside the alphabet")?;
            // The base read: the exact row at the deepest observed context under `--exact-base`,
            // else the depth read, then the suffix head's smoothing. One function of the token,
            // because the pool's ratio is `row / base` and a second base would leave the
            // numerator and the normaliser on different distributions.
            let base_at = |token: u32| -> Option<f64> {
                let exact = if exact_base {
                    kn.read_exact_view_at(&view, token, exact_depth)?
                } else {
                    kn.reads_view(&view, token)?[view.depth_max()]
                };
                Some(match suffix_read.as_ref() {
                    Some(read) => read.prob(token, exact, alpha),
                    None => exact,
                })
            };
            let p0 = base_at(y).ok_or("generation read outside the alphabet")?;
            // The plan expert steers the exact cut its support was tested at, so its tilted
            // distribution is `row_at(content_depth) · tilt / Z`, a proper distribution. Using
            // the deeper base leaves the plan word at zero whenever the deeper row lacks it,
            // and the tilt's normaliser no longer matches the row it multiplies.
            let content_base = if content && story.is_some() {
                kn.read_exact_view_at(&view, y, story_content_depth)
                    .ok_or("generation read outside the alphabet")?
            } else {
                0.0
            };
            p[0] = p0;
            p[1] = (f64::from(doc_cache.count(y)) + alpha * p0)
                / (f64::from(doc_cache.total()) + alpha);
            for (k, cache) in decays.iter().enumerate() {
                let held = cache.weight(y);
                p[2 + k] = (held + alpha * p0) / (cache.mass() + alpha);
            }
            for k in 0..doc_orders.len() {
                let held = doc_orders.count(k, y);
                let total = doc_orders.total(k);
                p[2 + decay.len() + k] = if doc_discount > 0.0 && total > 0 {
                    let kept = if held == 0 {
                        0.0
                    } else {
                        (f64::from(held) - doc_discount) / f64::from(total)
                    };
                    let backoff = doc_discount * f64::from(doc_orders.types(k)) / f64::from(total);
                    kept + backoff * p0
                } else {
                    (f64::from(held) + alpha * p0) / (f64::from(total) + alpha)
                };
            }
            if let Some((lattice, grid, smoothing)) = phase {
                let cell = phase_fold.cell(lattice);
                let held = grid.count(cell, y);
                let total = grid.total(cell);
                p[2 + decay.len() + patterns.len()] =
                    (f64::from(held) + smoothing * p0) / (total as f64 + smoothing);
            }
            let depth_base = 2 + decay.len() + patterns.len() + usize::from(phase.is_some());
            for depth in 0..depth_experts {
                p[depth_base + depth] = reads[depth.min(view.depth_max())];
            }
            if let Some(class) = class {
                p[class_index] = class.prob(previous, y);
            }
            if let Some((p1, z)) = reverse {
                p[reverse_index] = if previous == u32::MAX {
                    0.0
                } else {
                    kn.reverse_prob(p1, z, previous, y)
                };
            }
            for (slot, model) in attn.iter().enumerate() {
                p[attn_index + slot] = match attn_read[slot].as_ref() {
                    None => p0,
                    Some(read) => CountAttn::pool(read, y, model.power, p0, |token| {
                        base_at(token).unwrap_or(0.0)
                    }),
                };
            }
            if low.is_some() {
                p[low_index] = f64::from(low_probs[y as usize]);
            }
            if soft.is_some() {
                p[soft_index] = f64::from(soft_probs[y as usize]);
            }
            if long_candidates.is_some() {
                p[long_index] = match &long_read {
                    Some(read) => LongHead::prob(read, y, vocab, p0),
                    None => p0,
                };
            }
            if let (Some(plan), Some(state)) = (plan, plan_state.as_ref()) {
                p[plan_index] = state.prob(plan, y);
            }
            if let (Some(tape), Some(state)) = (tape, tape_state.as_ref()) {
                p[tape_index] = state.prob(tape, y, p0);
            }
            if let Some((_, story_alpha, _, _)) = story {
                p[story_index] = if let Some(word) = anchor.or(opener).or(stitch).or(slot) {
                    if y == word {
                        1.0
                    } else {
                        0.0
                    }
                } else if content {
                    let base = if story_kn {
                        reads[view.depth_max()]
                    } else if story_smooth > 0.0 {
                        (1.0 - story_smooth) * content_base + story_smooth * reads[view.depth_max()]
                    } else {
                        content_base
                    };
                    let tilted = base * content_tilt[y as usize];
                    if story_bag_force {
                        // The plan expert holds one unit of mass on the bag's head, so a word the
                        // row's cut does not support is still reachable. The held mass is inside
                        // the expert, mixed with its own tilted row, not blended after the
                        // mixture; `lead_word` releases it at the stall and the run cap.
                        // A small held mass keeps the head reachable when the cut has no
                        // mass for it; the gate then lifts it over the row's other content
                        // (`×0.02`). The hold is small because the story expert is the whole
                        // generation distribution: a large one starves the row's glue (`'t`
                        // after `doesn`, `to` after `talk`). `Σ 0.95·tilted + 0.05·held = 1`.
                        let target = story_read.as_ref().and_then(StoryRead::lead_word);
                        let held = if Some(y) == target { 1.0 } else { 0.0 };
                        let held_mass = if target.is_some() { 0.05 } else { 0.0 };
                        (0.95 * tilted + held_mass * held) / (0.95 + held_mass)
                    } else {
                        tilted
                    }
                } else {
                    story_read
                        .as_ref()
                        .map_or(p0, |read| read.prob(y, p0, story_alpha))
                };
            }
            let mix: f64 = (0..experts).map(|k| weights[k] * p[k]).sum();
            let mix = if prompt_weight <= 0.0 {
                mix
            } else {
                let prompt_p =
                    (f64::from(prompt_counts[y as usize]) + alpha * p0) / (prompt_total + alpha);
                (1.0 - prompt_weight) * mix + prompt_weight * prompt_p
            };
            let mix = if let Some((counts, total)) = retrieval_counts.as_ref() {
                let retrieved = (f64::from(counts[y as usize]) + alpha * p0) / (total + alpha);
                (1.0 - retrieval_weight) * mix + retrieval_weight * retrieved
            } else {
                mix
            };
            let mix = if retrieval_position_weight > 0.0 && position_total > 0.0 {
                let held = f64::from(position_counts[y as usize]);
                let aligned = (held + alpha * p0) / (position_total + alpha);
                (1.0 - retrieval_position_weight) * mix + retrieval_position_weight * aligned
            } else {
                mix
            };
            if let Some(token) = local_match {
                let matched = if y == token { 0.9 + 0.1 * p0 } else { 0.1 * p0 };
                Ok((1.0 - local_match_weight) * mix + local_match_weight * matched)
            } else {
                Ok(mix)
            }
        };
        let mut norm = 0.0f64;
        if threads <= 1 || vocab < 4_096 {
            for y in 0..vocab {
                let mix = eval(y, &mut p)?;
                probs[y as usize] = mix;
                norm += mix;
            }
        } else {
            let workers = threads.min(vocab as usize).max(1);
            let chunk = (vocab as usize).div_ceil(workers);
            let partials: Vec<Result<f64, String>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for (worker, part) in probs.chunks_mut(chunk).enumerate() {
                    let eval = &eval;
                    handles.push(scope.spawn(move || {
                        let mut p = [0.0f64; MAX_EXPERTS];
                        let base = worker * chunk;
                        let mut sum = 0.0f64;
                        for (offset, slot) in part.iter_mut().enumerate() {
                            let mix = eval((base + offset) as u32, &mut p)?;
                            *slot = mix;
                            sum += mix;
                        }
                        Ok::<f64, String>(sum)
                    }));
                }
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("generation worker"))
                    .collect()
            });
            for partial in partials {
                norm += partial?;
            }
        }
        // The raw sum is the mixture's completeness check: the role and repeat blocks
        // renormalise by design, so measuring after them hides a missing expert's mass.
        worst_sum = worst_sum.max((norm - 1.0).abs());
        // The base read every mask falls back to when it empties the distribution: the exact row
        // at `exact_depth` under `--exact-base`, else the depth read.
        let base_of = |y: usize| {
            if exact_base {
                kn.read_exact_view_at(&view, y as u32, exact_depth)
                    .unwrap_or(0.0)
            } else {
                kn.reads_view(&view, y as u32)
                    .map_or(0.0, |reads| reads[view.depth_max()])
            }
        };
        // The run cap is a copy bound, not only a steering release: at the cap the exact base can
        // still follow the plan verbatim. Zero the plan tokens that would extend the longest run
        // until a different token breaks it; every other token stays available, so the row keeps
        // its grammar. The block is empty below the cap and lifts on the break.
        if let Some(read) = story_read.as_ref() {
            let blocks = read.run_blocks();
            if !blocks.is_empty() {
                let hit = |y: usize| {
                    token_bytes
                        .get(y)
                        .is_some_and(|bytes| crate::story::token_has_word(bytes, &blocks))
                };
                let rest = masked_row(&mut probs, hit, base_of);
                if std::env::var_os("APEIRON_RUN_TRACE").is_some() {
                    println!(
                        "run {} blocks {:?} rest {rest:.6}",
                        read.run,
                        blocks
                            .iter()
                            .map(|w| String::from_utf8_lossy(w).into_owned())
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
        // The document's `User:`/`Assistant:` markers are format, not prose. Blocking their token
        // ids keeps the decoder inside the story; the alternative is a continuation that ends in
        // a role handoff the metrics would have to cut away.
        if !role_block.is_empty() {
            // The tokenizer splits `Assistant` into `Ass` + `istant`, so a static id mask misses
            // the marker. At a newline boundary, block the first piece and the one-token
            // continuation; the same boundary admits a paragraph that begins `Assassin`, which is
            // the cost of not carrying a parser into the decoder.
            let blocked_at = |y: usize| role_blocked(role_block, token_bytes, previous, y);
            let allowed: f64 = probs
                .iter()
                .enumerate()
                .filter(|(y, _)| !blocked_at(*y))
                .map(|(_, &p)| p)
                .sum();
            if allowed > 0.0 {
                for (y, p) in probs.iter_mut().enumerate() {
                    *p = if blocked_at(y) { 0.0 } else { *p / allowed };
                }
            } else {
                // Every token with mass is a role marker. A flat distribution over the
                // unblocked tokens keeps the step from writing the marker; the row recovers
                // on the next token, whose context is the prompt or the last good output.
                for (y, p) in probs.iter_mut().enumerate() {
                    *p = if blocked_at(y) { 0.0 } else { 1.0 };
                }
            }
        }
        // The plan clause's content is gated: while a bag word is live, the other content words
        // are penalised. Function words and punctuation stay free, so the row writes the
        // clause's glue and the plan writes its content in order. The gate depends on the bag,
        // not on the head's current exact support: the contraction gap (`doesn` then `'t` then
        // `matter`) would release a support test and the row would write its own predicate. The
        // head's held mass keeps it reachable when the cut has no mass for it, and `lead_word`
        // drops the gate at the stall or the run cap. The mask applies to the final mixture, so
        // no expert can leak content the plan did not put next.
        if story_content_gate {
            if let Some(target) = story_read.as_ref().and_then(StoryRead::lead_word) {
                if std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
                    let support = kn
                        .read_exact_view_at(&view, target, story_content_depth)
                        .unwrap_or(0.0);
                    println!(
                        "content gate: target {target} support {support:.6} mass {:.6}",
                        probs[target as usize]
                    );
                }
                // The bag's content words are the clause's content. Function words stay free so
                // the row can write the glue that reaches each word, and a non-bag content word
                // is penalised rather than removed: when the bag word has no mass the row keeps
                // its own grammar instead of collapsing to punctuation. `lead_word` releases
                // the gate after `BAG_STALL` tokens.
                for (y, p) in probs.iter_mut().enumerate() {
                    let gated = token_bytes.get(y).is_some_and(|bytes| {
                        crate::story::bag_content(bytes) || bytes.iter().any(u8::is_ascii_digit)
                    });
                    if gated && y as u32 != target {
                        *p *= 0.02;
                    }
                }
            }
        }
        if no_repeat >= 2 {
            let allowed: f64 = probs
                .iter()
                .enumerate()
                .filter(|(y, _)| !blocked[*y])
                .map(|(_, &p)| p)
                .sum();
            if allowed > 0.0 {
                for (y, p) in probs.iter_mut().enumerate() {
                    *p = if blocked[y] { 0.0 } else { *p / allowed };
                }
            }
        }
        // The tokenizer's artifacts are not prose: an HTML piece (`<pre`, `<|endoftext|>`), a
        // one-letter continuation glued to a finished word (`down` + `p`), or a capitalized
        // determiner that restarts a sentence inside a comma clause. The mask is the last one
        // applied, so no expert or upstream mask can leak one past it, and an emptied row takes
        // the run cap's fallback to the base read. It is also the only mask that sets `norm`:
        // the others renormalise `probs` in place, and `worst_sum` above keeps the raw mass.
        let at_comma = previous != u32::MAX
            && token_bytes
                .get(previous as usize)
                .is_some_and(|bytes| after_comma(bytes));
        let artifact = |y: usize| {
            artifact_mask.get(y).copied().unwrap_or(false)
                || (at_comma && opener_mask.get(y).copied().unwrap_or(false))
        };
        norm = masked_row(&mut probs, artifact, base_of);
        if !(norm.is_finite() && norm > 0.0) {
            return Err(format!("generation distribution sums to {norm}"));
        }
        if show_top > 0 && out.is_empty() {
            top = probs
                .iter()
                .enumerate()
                .map(|(y, &p)| (y as u32, p / norm))
                .collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            top.truncate(show_top);
        }
        // The answer cue is the decision point: a span read already answered; otherwise the
        // mixture's own surprise decides whether it has an answer at all. The gate belongs to the
        // mixture, not to the turn table: a cascade without that table still has to refuse.
        // `--no-abstain` is the writing mode: a prose continuation has no single span to copy and
        // a low-probability token is not a factual miss, so the gate and its sentence are off.
        if !no_abstain && out.is_empty() && copy.is_none() && answer_cue_at_end(&doc, token_bytes) {
            let top1 = probs.iter().copied().fold(0.0f64, f64::max) / norm;
            let surprise = -top1.max(1e-12).log2();
            if surprise > ABSTAIN_BITS {
                abstain = Some((top1, surprise));
                copy = Some((refuse.to_vec(), 0));
                provenance = "unknown";
                // The refusal replaces the answer's first token; sampling it would prepend one
                // token of the answer the gate just rejected.
                continue;
            }
        }
        let chosen = if temp <= 0.0 {
            let mut best = 0usize;
            let mut best_value = f64::NEG_INFINITY;
            for (y, &value) in probs.iter().enumerate() {
                if value > best_value {
                    best_value = value;
                    best = y;
                }
            }
            best
        } else {
            let inv = 1.0 / temp;
            let mut cutoff = 0.0f64;
            if top_k > 0 && top_k < probs.len() {
                let mut vals = probs.clone();
                vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                cutoff = vals[top_k - 1];
            }
            let mut total = 0.0f64;
            for &value in &probs {
                if value >= cutoff {
                    total += value.powf(inv);
                }
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u = (rng >> 11) as f64 / (1u64 << 53) as f64 * total;
            let mut acc = 0.0f64;
            let mut pick = 0usize;
            for (y, &value) in probs.iter().enumerate() {
                if value >= cutoff {
                    acc += value.powf(inv);
                    if acc >= u {
                        pick = y;
                        break;
                    }
                }
            }
            pick
        };
        let y = chosen as u32;
        ledger.note(y, out.len());
        // A masked or top-k-truncated distribution can leave the chosen token at zero mass; the
        // record's bits must stay finite, so the floor stands in for the undefined log.
        model_bits -= (probs[chosen] / norm).max(1e-12).log2();
        model_steps += 1;
        attn_steps.push(attn0.map(|read| {
            let candidate = read.candidates[0].0;
            (
                candidate,
                read.agreement,
                read.key_count,
                read.distance,
                read.total,
                probs[candidate as usize] / norm,
            )
        }));
        out.push(y);
        if let Some(read) = story_read.as_mut() {
            // A sampled content word that is not the bag head releases the plan's clause; the
            // forced opening tokens are the plan's own and do not count.
            if story_content_gate && opener.is_none() {
                let is_content = token_bytes
                    .get(y as usize)
                    .is_some_and(|bytes| crate::story::bag_content(bytes));
                read.note_content(y, is_content);
            }
            read.observe(y, &out, token_bytes);
        }
        doc.push(y);
        if let Some(head) = long_head.as_mut() {
            head.push(&doc, doc.len() - 1);
        }
        if let (Some(plan), Some(state)) = (plan, plan_state.as_mut()) {
            state.observe(plan, y);
        }
        if let (Some(tape), Some(state)) = (tape, tape_state.as_mut()) {
            state.observe(tape, y);
        }
        ctx.advance(y, kn.order(), kn.vocab());
        doc_cache.push(y);
        doc_orders.push(y);
        for cache in &mut decays {
            cache.push(y);
        }
        if phase.is_some() {
            phase_fold.advance(y);
        }
        previous = y;
    }
    if suffix_trace {
        eprintln!("suffix orders: {suffix_orders:?}");
    }
    let bits = if model_steps == 0 {
        0.0
    } else {
        model_bits / model_steps as f64
    };
    Ok((
        out, bits, worst_sum, top, attn_steps, turn_probe, abstain, provenance,
    ))
}

#[allow(
    clippy::too_many_arguments,
    reason = "the read's parameters, the expert tables and the worker split have no shared owner; \
              the pass form keeps one signature for both halves"
)]
pub(crate) fn convex_pass(
    kn: &TokenKn,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    len: &[u16],
    decay: &[f64],
    patterns: &[Vec<u8>],
    alpha: f64,
    doc_discount: f64,
    depth_experts: usize,
    phase: Option<(&PhaseCells, &PhaseTable, f64)>,
    class: Option<&ClassRead>,
    plan: Option<&PlanRead>,
    tape: Option<&TapeRead>,
    reverse: Option<(&[f64], &[f64])>,
    attn: &[CountAttn],
    low: Option<&LowRank>,
    // The count softmax: mixing proportions a function of the context, fitted on the count
    // tensor. `O(k·d)` per read, because its components are already distributions.
    soft: Option<&CountSoftmax>,
    long_candidates: Option<usize>,
    story: Option<&StoryView<'_>>,
    weights: &[[f64; MAX_EXPERTS]],
    gate: Option<&TokenGate>,
    experts: usize,
    sample: usize,
    buckets: usize,
    bucket_mode: u8,
    stall: Option<(f64, f64, bool)>,
    collect: bool,
    dump: bool,
    read_cap: usize,
    workers: usize,
) -> Result<ConvexChunk, Box<dyn Error>> {
    let (bounds, bases) = split_ranges(ranges, workers);
    let parts: Vec<Result<ConvexChunk, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &ranges[pair[0]..pair[1]];
                scope.spawn(move || {
                    convex_chunk(
                        kn,
                        tokens,
                        slice,
                        len,
                        decay,
                        patterns,
                        alpha,
                        doc_discount,
                        depth_experts,
                        phase,
                        class,
                        plan,
                        tape,
                        reverse,
                        attn,
                        low,
                        soft,
                        long_candidates,
                        story,
                        weights,
                        gate,
                        experts,
                        sample,
                        buckets,
                        bucket_mode,
                        stall,
                        collect,
                        dump,
                        read_cap,
                        base,
                        pair[0],
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("convex worker"))
            .collect()
    });
    let mut out = ConvexChunk::new();
    for part in parts {
        out.merge(part?);
    }
    Ok(out)
}

/// One EM step of the mixture weights on the sampled tune rows.
pub(crate) fn em_step(
    rows: &[[f32; MAX_EXPERTS]],
    weights: &[f64; MAX_EXPERTS],
    experts: usize,
) -> [f64; MAX_EXPERTS] {
    let mut sums = [0.0; MAX_EXPERTS];
    for row in rows {
        let mut z = 0.0;
        for k in 0..experts {
            z += weights[k] * f64::from(row[k]);
        }
        for k in 0..experts {
            sums[k] += weights[k] * f64::from(row[k]) / z;
        }
    }
    let n = rows.len() as f64;
    let mut next = [0.0; MAX_EXPERTS];
    for k in 0..experts {
        next[k] = sums[k] / n;
    }
    next
}

/// The mixture bits of `rows` under `weights`.
pub(crate) fn rows_bits(
    rows: &[[f32; MAX_EXPERTS]],
    weights: &[f64; MAX_EXPERTS],
    experts: usize,
) -> f64 {
    let mut bits = 0.0;
    for row in rows {
        let mix: f64 = (0..experts).map(|k| weights[k] * f64::from(row[k])).sum();
        bits -= mix.log2();
    }
    bits
}

/// The kinesin commit gate: a step commits the mixture unless the load crosses `threshold` in the
/// stalling direction, where the head that is out of step is dropped for the base by `blend`.
///
/// `load` is `log₂(p_doc / p_base)` for the token just read: positive where the document's prefix
/// puts more mass on the token than the corpus does, negative where the token is novel to the
/// document. A stalled step is a convex combination of two proper distributions, so the read stays
/// total.
pub(crate) fn stall_gate(mix: f64, base: f64, load: f64, stall: Option<(f64, f64, bool)>) -> f64 {
    let Some((threshold, blend, above)) = stall else {
        return mix;
    };
    let fires = if above {
        load > threshold
    } else {
        load < threshold
    };
    if fires {
        (1.0 - blend) * mix + blend * base
    } else {
        mix
    }
}

/// Gated bits over the tune rows for the same grid `fit_stall` searches.
pub(crate) fn rows_bits_gated(
    rows: &[[f32; MAX_EXPERTS]],
    deltas: &[f32],
    weights: &[f64; MAX_EXPERTS],
    experts: usize,
    stall: Option<(f64, f64, bool)>,
) -> f64 {
    let mut bits = 0.0;
    for (row, &load) in rows.iter().zip(deltas) {
        let mix: f64 = (0..experts).map(|k| weights[k] * f64::from(row[k])).sum();
        bits -= stall_gate(mix, f64::from(row[0]), f64::from(load), stall).log2();
    }
    bits
}

/// Fit the stall threshold and blend on the tune rows over an absolute grid, one bit apart.
///
/// The load is not continuous where it matters: every token the document has not yet seen piles at
/// one value (`log₂(alpha / (total + alpha))`), and every seen token sits above zero. A quantile
/// grid spends all its thresholds inside the pile or above the gap; the absolute grid samples the
/// gap, which is the gate's actual decision boundary.
pub(crate) fn fit_stall(
    tune: &ConvexChunk,
    weights: &[f64; MAX_EXPERTS],
    experts: usize,
) -> Option<(f64, f64, bool)> {
    if tune.rows.is_empty() || tune.deltas.len() != tune.rows.len() {
        return None;
    }
    let ungated = rows_bits(&tune.rows, weights, experts);
    let mut best_bits = ungated;
    let mut best = None;
    for above in [true, false] {
        for step in 0..=8 {
            let threshold = f64::from(step) / 8.0;
            for blend in [0.25, 0.5, 0.75, 1.0] {
                let stall = (threshold, blend, above);
                let bits = rows_bits_gated(&tune.rows, &tune.deltas, weights, experts, Some(stall));
                if bits < best_bits - 1e-6 {
                    best_bits = bits;
                    best = Some(stall);
                }
            }
        }
    }
    let scale = tune.sample_bytes.max(1) as f64;
    match best {
        Some((threshold, blend, above)) => println!(
            "  stall fit: load {} {threshold:.3}, blend {blend:.2}, tune {:.4} -> {:.4} b/B",
            if above { "above" } else { "below" },
            ungated / scale,
            best_bits / scale
        ),
        None => println!("  stall fit: no gate beats tune {:.4} b/B", ungated / scale),
    }
    best
}

/// True when the candidate token would write a chat-role marker.
///
/// The tokenizer splits `Assistant` into `Ass` + `istant`, so a static id mask misses the marker.
/// At a newline boundary, block the first piece and the one-token continuation; the same boundary
/// admits a paragraph that begins `Assassin`, which is the cost of not carrying a parser into the
/// decoder.
///
/// # Complexity
///
/// `O(word)` time and `O(1)` space.
fn role_blocked(role_block: &[bool], token_bytes: &[Vec<u8>], previous: u32, y: usize) -> bool {
    if role_block.get(y).copied().unwrap_or(false) {
        return true;
    }
    let previous_bytes = previous
        .checked_sub(0)
        .filter(|&id| id != u32::MAX)
        .and_then(|id| token_bytes.get(id as usize))
        .map_or([].as_slice(), Vec::as_slice);
    let at_line_start = previous_bytes.ends_with(b"\n");
    // The `Ass` marker may carry the newline or a space on the same token (`\nAss`, ` Ass`),
    // so compare the previous token's word rather than its raw bytes.
    let previous_word = previous_bytes
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .map_or([].as_slice(), |first| &previous_bytes[first..]);
    let after_ass = previous_word == b"Ass";
    let raw = token_bytes.get(y).map_or([].as_slice(), Vec::as_slice);
    let word = raw
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .map_or([].as_slice(), |first| &raw[first..]);
    if at_line_start
        && matches!(
            word,
            b"Ass" | b"Assist" | b"Assistant" | b"Assistant:" | b"User" | b"User:"
        )
    {
        return true;
    }
    after_ass && word == b"istant"
}

/// True when the token opens an HTML-like artifact: a tag fragment (`<pre`), a control token
/// (`<|endoftext|>`), an SGML entity (`& nbsp;`, `&amp;`) or any other piece whose first non-space
/// byte is `<` or `&`. Prose carries neither; the row writes `and` where `&` would stand.
///
/// # Complexity
///
/// `O(bytes)` time and `O(1)` space.
fn html_artifact(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .find(|byte| !byte.is_ascii_whitespace())
        .is_some_and(|byte| matches!(byte, b'<' | b'&'))
}

/// True when the token is a one-letter continuation: a lone ASCII letter with no leading
/// whitespace that is not a word of its own. The tokenizer emits `down` + `p` for a word it cannot
/// spell, and the `p` glues onto the finished word. `a` and `I` are words, and `s` is the plural
/// and third-person suffix, so it survives.
///
/// The shape is not always an artifact: `un` + `b` + `ek` + `nown` + `st` completes a word the
/// vocabulary does not spell whole, and this filter removes that path with the defect. The byte
/// test cannot tell the two apart; a word-level check would need a lexicon.
///
/// # Complexity
///
/// `O(1)` time and `O(1)` space.
fn letter_fragment(bytes: &[u8]) -> bool {
    bytes.len() == 1 && bytes[0].is_ascii_alphabetic() && !matches!(bytes[0], b'a' | b'I' | b's')
}

/// True when the token's word is a capitalized determiner: the word class that opens a sentence
/// and never names a thing. The rest of the sentence-start pronouns stay free after a comma,
/// where `, I ...` and `, She ...` can open an independent clause. A determiner is closed-class,
/// so it cannot block a proper noun; the cost is a title that opens with one (`..., The Hague`).
///
/// # Complexity
///
/// `O(bytes)` time and `O(1)` space.
fn sentence_opener(bytes: &[u8]) -> bool {
    let word = bytes.strip_prefix(b" ").unwrap_or(bytes);
    matches!(
        word,
        b"The" | b"A" | b"An" | b"This" | b"That" | b"These" | b"Those"
    )
}

/// True when the previous token ends a comma clause on the same line. A comma is a clause
/// boundary where the next word is lower case, so a capitalized determiner there restarts a
/// sentence inside the comma. A line break is a real sentence boundary and a capital is correct
/// after it, so it is not a comma clause.
///
/// # Complexity
///
/// `O(bytes)` time and `O(1)` space.
fn after_comma(previous: &[u8]) -> bool {
    !previous.contains(&b'\n')
        && previous
            .iter()
            .rev()
            .find(|byte| !byte.is_ascii_whitespace() && **byte != b'"' && **byte != b'\'')
            .is_some_and(|byte| *byte == b',')
}

/// Zero the blocked tokens in `probs` and return the surviving mass.
///
/// A mask that removes every token with mass would leave the step undefined. The row falls back
/// to the base read without the blocked ids, and to a flat row over the open ids when the base
/// read is blocked too: the same route the run cap takes. The returned mass is what the caller
/// divides by, so the step stays finite and normalised whatever the mask removed. A non-finite
/// sum is returned unchanged, so the caller's finiteness check refuses a broken row instead of
/// reading it as an empty mask.
///
/// # Complexity
///
/// `O(vocab)` time and `O(1)` space beyond `probs`; at most three passes over the row.
fn masked_row(
    probs: &mut [f64],
    blocked: impl Fn(usize) -> bool,
    base: impl Fn(usize) -> f64,
) -> f64 {
    let mut rest = 0.0;
    for (y, p) in probs.iter_mut().enumerate() {
        if blocked(y) {
            *p = 0.0;
        } else {
            rest += *p;
        }
    }
    if rest > 0.0 || !rest.is_finite() {
        return rest;
    }
    let mut total = 0.0;
    for (y, p) in probs.iter_mut().enumerate() {
        *p = if blocked(y) { 0.0 } else { base(y) };
        total += *p;
    }
    if total > 0.0 || !total.is_finite() {
        return total;
    }
    let mut open = 0usize;
    for (y, p) in probs.iter_mut().enumerate() {
        let hit = blocked(y);
        *p = if hit { 0.0 } else { 1.0 };
        open += usize::from(!hit);
    }
    open as f64
}

#[cfg(test)]
mod tests {
    use super::{
        after_comma, html_artifact, letter_fragment, masked_row, role_blocked, sentence_opener,
    };

    #[test]
    fn the_role_block_stops_assistant_after_a_newline() {
        let mut bytes = vec![Vec::new(); 4];
        bytes[0] = b".\n\n".to_vec();
        bytes[1] = b"Ass".to_vec();
        bytes[2] = b"istant".to_vec();
        bytes[3] = b":".to_vec();
        let role = vec![false; 4];
        assert!(role_blocked(&role, &bytes, 0, 1));
        assert!(role_blocked(&role, &bytes, 1, 2));
        assert!(!role_blocked(&role, &bytes, 3, 1));
    }

    #[test]
    fn the_html_predicate_rejects_any_token_that_opens_with_an_angle_bracket() {
        assert!(html_artifact(b"<pre"));
        assert!(html_artifact(b" <pre"));
        assert!(html_artifact(b"\n<br/>"));
        assert!(html_artifact(b"<|endoftext|>"));
        assert!(html_artifact(b"&"));
        assert!(html_artifact(b" &nbsp;"));
        assert!(!html_artifact(b" less"));
        assert!(!html_artifact(b"x <"));
        assert!(!html_artifact(b""));
        assert!(!html_artifact(b"   "));
    }

    #[test]
    fn the_fragment_predicate_drops_a_lone_letter_but_keeps_a_i_and_s() {
        assert!(letter_fragment(b"p"));
        assert!(letter_fragment(b"b"));
        assert!(letter_fragment(b"n"));
        assert!(letter_fragment(b"A"));
        assert!(!letter_fragment(b"a"));
        assert!(!letter_fragment(b"I"));
        assert!(!letter_fragment(b"s"));
        assert!(!letter_fragment(b" p"));
        assert!(!letter_fragment(b"do"));
        assert!(!letter_fragment(b"."));
        assert!(!letter_fragment(b""));
    }

    #[test]
    fn the_sentence_opener_predicate_names_capitalized_determiners_only() {
        assert!(sentence_opener(b" The"));
        assert!(sentence_opener(b"The"));
        assert!(sentence_opener(b" An"));
        assert!(sentence_opener(b" This"));
        assert!(sentence_opener(b" Those"));
        assert!(!sentence_opener(b" the"));
        assert!(!sentence_opener(b" They"));
        assert!(!sentence_opener(b" I"));
        assert!(!sentence_opener(b" \"The"));
        assert!(!sentence_opener(b"\nThe"));
        assert!(!sentence_opener(b" Consequently"));
    }

    #[test]
    fn the_comma_boundary_excludes_line_breaks() {
        assert!(after_comma(b","));
        assert!(after_comma(b" ,"));
        assert!(after_comma(b"word,"));
        assert!(!after_comma(b"."));
        assert!(!after_comma(b"?"));
        assert!(!after_comma(b",\n"));
        assert!(!after_comma(b"word.\n"));
    }

    #[test]
    fn an_empty_artifact_mask_falls_back_to_a_finite_normalised_row() {
        // Every token with mass is an artifact; the base read keeps one token open.
        let mut probs = vec![0.5, 0.5, 0.0, 0.0];
        let norm = masked_row(&mut probs, |y| y < 2, |y| if y == 3 { 0.25 } else { 0.0 });
        assert!(norm.is_finite() && norm > 0.0);
        assert!((probs.iter().sum::<f64>() - norm).abs() < 1e-12);
        assert!((probs[3] / norm - 1.0).abs() < 1e-12);
        assert_eq!(probs[..3], [0.0, 0.0, 0.0]);

        // The base read is blocked too: a flat row over the open ids keeps the step finite.
        let mut probs = vec![1.0, 0.0, 0.0];
        let norm = masked_row(&mut probs, |y| y < 2, |_| 0.0);
        assert!((norm - 1.0).abs() < 1e-12);
        assert_eq!(probs, [0.0, 0.0, 1.0]);

        // A broken row is returned, not hidden: the caller's finiteness check refuses it.
        let mut probs = vec![f64::NAN, 1.0];
        assert!(masked_row(&mut probs, |_| false, |_| 0.0).is_nan());
    }
}
