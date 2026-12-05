//! The count-gate subcommand.

use crate::*;

pub(crate) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut fit_path = String::new();
    let mut val_path = String::new();
    let mut tokenizer = String::new();
    let mut heads = 24usize;
    let mut bits = 21u32;
    let mut sample = 8usize;
    let mut threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let mut ladder = false;
    let mut sweep: Vec<usize> = Vec::new();
    let mut kn_order = 0usize;
    let mut kn_min_total = 1u32;
    let mut kn_deep_min_total = 1u32;
    let mut cache_flag = false;
    let mut cache_window = CACHE_WINDOW;
    let mut cache_min_count = 1usize;
    let mut match_orders: Vec<usize> = Vec::new();
    let mut match_bits = 22u32;
    let mut audit = false;
    let mut mmap_tokens = false;
    let mut it = args.iter().skip(2);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => fit_path.clone_from(value()?),
            "--val" => val_path.clone_from(value()?),
            "--tokenizer" => tokenizer.clone_from(value()?),
            "--heads" => heads = value()?.parse()?,
            "--bits" => bits = value()?.parse()?,
            "--sample" => sample = value()?.parse()?,
            "--threads" => threads = value()?.parse()?,
            "--kn" => kn_order = value()?.parse()?,
            "--kn-min-total" => kn_min_total = value()?.parse()?,
            "--kn-deep-min-total" => kn_deep_min_total = value()?.parse()?,
            "--cache" => cache_flag = true,
            "--cache-window" => cache_window = value()?.parse()?,
            "--cache-min-count" => cache_min_count = value()?.parse()?,
            "--match" => {
                match_orders = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
            }
            "--match-bits" => match_bits = value()?.parse()?,
            "--audit" => audit = true,
            "--mmap" => mmap_tokens = true,
            "--ladder" => ladder = true,
            "--sweep" => {
                sweep = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
            }
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if fit_path.is_empty() || val_path.is_empty() || tokenizer.is_empty() {
        return Err("run needs --fit, --val and --tokenizer".into());
    }
    if !(2..=MAX_HEADS).contains(&heads) || sample == 0 || threads == 0 {
        return Err("heads outside 2..=26, sample 0, or threads 0".into());
    }
    if kn_order > 8 {
        return Err("--kn outside 0..=8".into());
    }
    if kn_min_total == 0 || kn_deep_min_total == 0 {
        return Err("--kn-min-total and --kn-deep-min-total must be at least 1".into());
    }
    if cache_flag && (ladder || !sweep.is_empty()) {
        return Err("--cache replaces the per-head sweep; run it without --sweep/--ladder".into());
    }
    if !match_orders.is_empty() && (ladder || !sweep.is_empty()) {
        return Err("--match adds a gate head; run it without --sweep/--ladder".into());
    }
    if match_orders.len() > MAX_MATCH {
        return Err(format!("--match takes at most {MAX_MATCH} orders").into());
    }
    if match_orders.iter().any(|&order| !(2..=16).contains(&order)) {
        return Err("--match orders outside 2..=16".into());
    }
    if cache_window == 0 {
        return Err("--cache-window must be positive".into());
    }
    if cache_min_count == 0 {
        return Err("--cache-min-count must be positive".into());
    }
    CACHE_WIDTH.store(cache_window, std::sync::atomic::Ordering::Relaxed);
    CACHE_MIN_COUNT.store(cache_min_count, std::sync::atomic::Ordering::Relaxed);
    let cache = if cache_flag { Some(heads) } else { None };
    let gate_heads = heads + usize::from(cache.is_some()) + match_orders.len();
    if gate_heads > MAX_HEADS {
        return Err(format!(
            "--heads {heads} with --cache and {} match heads needs at most {MAX_HEADS} gate heads",
            match_orders.len()
        )
        .into());
    }
    sweep.sort_unstable();
    if let Some(&largest) = sweep.last() {
        if largest > heads || largest < 2 {
            return Err(format!("sweep {largest} outside 2..={heads}; raise --heads").into());
        }
    }
    let bpe = Bpe::from_tokenizer_json(&tokenizer)?;
    let mapped;
    let fit_vec;
    let fit: &[u32] = if mmap_tokens {
        mapped = MappedU32::open(&fit_path)?;
        mapped.as_slice()
    } else {
        fit_vec = read_u32s(&fit_path)?;
        &fit_vec
    };
    let val = read_u32s(&val_path)?;
    let max_id = fit
        .iter()
        .chain(val.iter())
        .filter(|&&token| token != u32::MAX)
        .copied()
        .max()
        .unwrap_or(0);
    let vocab = max_id
        .checked_add(1)
        .ok_or("the token stream has no room for a vocabulary")?;
    if bpe.vocab_size() < vocab as usize {
        return Err(format!(
            "tokenizer has {} ids, stream needs {vocab}",
            bpe.vocab_size()
        )
        .into());
    }
    let mut meta = TokenMeta::new();
    for id in 0..vocab {
        let bytes = bpe.decode_bytes(&[id])?;
        meta.push(&bytes);
    }
    let fit_ranges = doc_ranges(fit);
    let val_ranges = doc_ranges(&val);
    let fit_tokens = fit_ranges.iter().map(|(a, b)| (b - a) as u64).sum::<u64>();
    let val_tokens = val_ranges.iter().map(|(a, b)| (b - a) as u64).sum::<u64>();
    if ladder && heads < 25 {
        return Err("--ladder needs --heads 25 or 26".into());
    }
    let mut specs: Vec<HeadSpec> = SPECS.iter().copied().take(heads).collect();
    if ladder {
        // Replace the two document heads with non-document directions, so a zero weight is not
        // confounded by the corpus's already-closed document class.
        specs[24] = spec(
            "t1..t6",
            &[1, 2, 3, 4, 5, 6],
            KeyMode::Token,
            false,
            false,
            false,
            0x101B,
        );
        if heads > 25 {
            specs[25] = spec(
                "t2..t6",
                &[2, 3, 4, 5, 6],
                KeyMode::Token,
                false,
                false,
                false,
                0x101C,
            );
        }
    }
    let mut bank = TokenBank::new(vocab, meta, specs, bits)
        .ok_or("bank parameters outside the documented domain")?;
    println!(
        "vocab {vocab}, fit {:.1} MB / {:.1}M tokens, val {:.1} MB / {:.1}M tokens, heads {heads}, \
         bits {bits}, tables {:.2} GB",
        fit_tokens as f64 * 4.0 / 1e6,
        fit_tokens as f64 / 1e6,
        val_tokens as f64 * 4.0 / 1e6,
        val_tokens as f64 / 1e6,
        bank.table_bytes() as f64 / 1e9
    );

    let fit_docs: Vec<&[u32]> = fit_ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let started = Instant::now();
    bank.fit_parallel(&fit_docs, threads)
        .ok_or("fit token outside the alphabet")?;
    let fit_seconds = started.elapsed().as_secs_f64();
    println!(
        "fit {:.1}s, {:.2}M tok/s, {} threads",
        fit_seconds,
        fit_tokens as f64 / 1e6 / fit_seconds,
        threads.min(heads)
    );

    // The match heads: one sequential pass over the fit documents each, keeping the last
    // occurrence of every context.
    let mut matches: Vec<MatchHead> = Vec::with_capacity(match_orders.len());
    for &order in &match_orders {
        let mut head = MatchHead::new(order, match_bits)
            .ok_or("match order outside 2..=16 or bits outside 12..=26")?;
        let phase = Instant::now();
        head.fit(fit, &fit_ranges);
        println!(
            "match {order}: {} slots, {:.1} MB, {:.1}s",
            1usize << match_bits,
            head.table_bytes() as f64 / 1e6,
            phase.elapsed().as_secs_f64()
        );
        matches.push(head);
    }

    // The Kneser–Ney base, when asked for: the same fit documents, one sequential fold.
    let kn = if kn_order == 0 {
        None
    } else {
        let mut kn = TokenKn::with_shards(
            kn_order,
            vocab,
            apeiron::token_kn::DEFAULT_ALPHA,
            apeiron::token_kn::DEFAULT_DISCOUNT,
            threads,
        )
        .ok_or("KN order outside the packing domain")?;
        let phase = Instant::now();
        kn.fit_pruned_parallel(&fit_docs, threads, kn_deep_min_total)
            .ok_or("KN fit token outside the alphabet")?;
        kn.derive_discounts();
        kn.set_min_total(kn_min_total);
        println!(
            "kn order {kn_order}: {} tokens, {:?} entries, discounts {:?}, {:.1}s",
            kn.total(),
            kn.table_len(),
            (1..kn_order)
                .map(|depth| {
                    kn.discounts(depth)
                        .map(|d| d.map(|d| (d * 1000.0).round() / 1000.0))
                })
                .collect::<Vec<_>>(),
            phase.elapsed().as_secs_f64()
        );
        println!("kn min total: {kn_min_total}, deepest fit cut: {kn_deep_min_total}");
        for depth in 1..kn_order {
            if let Some(stats) = kn.level_stats(depth) {
                println!(
                    "kn level {depth}: {} contexts ({} once, {} twice, {} more), {} pairs; \
                     >=2: {} ctx / {} pairs, >=3: {} ctx / {} pairs, >=4: {} ctx / {} pairs",
                    stats.contexts,
                    stats.once,
                    stats.twice,
                    stats.more,
                    stats.pairs,
                    stats.contexts_ge2,
                    stats.pairs_ge2,
                    stats.contexts_ge3,
                    stats.pairs_ge3,
                    stats.contexts_ge4,
                    stats.pairs_ge4
                );
            }
        }
        Some(kn)
    };
    let kn_ref = kn.as_ref();
    println!(
        "base: {}",
        match kn_order {
            0 => "add-one unigram".to_string(),
            order => format!("token {order}-gram Kneser-Ney"),
        }
    );

    // The first half of the val documents tunes the gate; the second half is the report.
    let tune_target = val_tokens / 2;
    let mut tune_ranges = Vec::new();
    let mut score_ranges = Vec::new();
    let mut seen = 0u64;
    for &(a, b) in &val_ranges {
        if seen < tune_target {
            tune_ranges.push((a, b));
        } else {
            score_ranges.push((a, b));
        }
        seen += (b - a) as u64;
    }

    if !sweep.is_empty() {
        let unigram_lambda = vec![0.0; 1];
        let unigram = score_pass(
            &bank,
            &val,
            &tune_ranges,
            &unigram_lambda,
            kn_ref,
            cache,
            &matches,
            fit,
            sample,
            false,
            threads,
        );
        let uni_bb = unigram.bits_gate / unigram.bytes as f64;
        let mut last = None;
        for &prefix in &sweep {
            let mut lambda = vec![0.0; prefix];
            let tune_cache = sample_tune(
                &bank,
                &val,
                &tune_ranges,
                prefix,
                kn_ref,
                cache,
                &matches,
                fit,
                FIT_STRIDE,
                threads,
            );
            println!(
                "  tune cache {:.1} MB over {} sampled tokens",
                (tune_cache.p0.len() + tune_cache.g.len()) as f64 * 4.0 / 1e6,
                tune_cache.spans.len()
            );
            let used = fit_gate(&tune_cache, &mut lambda, threads);
            let tune = score_pass(
                &bank,
                &val,
                &tune_ranges,
                &lambda,
                kn_ref,
                cache,
                &matches,
                fit,
                sample,
                false,
                threads,
            );
            let score = score_pass(
                &bank,
                &val,
                &score_ranges,
                &lambda,
                kn_ref,
                cache,
                &matches,
                fit,
                sample,
                true,
                threads,
            );
            let opinion = jacobi(score.opinion, prefix);
            let signal = jacobi(score.signal, prefix);
            println!(
                "sweep {prefix}: unigram {uni_bb:.4}, equal {:.4}, fitted tune {:.4}, \
                 fitted score {:.4}, coverage {:.3}, recall@8 {:.3}, erank {:.2}/{:.2}, \
                 sum lambda {:.3}, {used} samples",
                score.bits_eq / score.bytes as f64,
                tune.bits_gate / tune.bytes as f64,
                score.bits_gate / score.bytes as f64,
                score.covered as f64 / score.tokens as f64,
                score.recall[0] as f64 / score.tokens as f64,
                erank(&opinion, prefix, false),
                erank(&signal, prefix, false),
                lambda.iter().sum::<f64>(),
            );
            last = Some((prefix, lambda, score));
        }
        if let Some((prefix, lambda, score)) = last {
            print_detail(&bank, prefix, &lambda, &score, sample, 0);
        }
        return Ok(());
    }

    // The base fold's own score is the reference the cache is measured against. It costs one
    // full scored pass; `--audit` reports it alongside the gate diagnostics.
    if audit {
        if let Some(kn) = kn_ref {
            let phase = Instant::now();
            let base = score_pass(
                &bank,
                &val,
                &score_ranges,
                &[],
                Some(kn),
                cache,
                &matches,
                fit,
                sample,
                false,
                threads,
            );
            println!(
                "kn base: {:.4} b/B over {:.2}M tokens ({:.1}s)",
                base.bits_gate / base.bytes as f64,
                base.tokens as f64 / 1e6,
                phase.elapsed().as_secs_f64()
            );
        }
    }

    // The two diagnostic passes below evaluate the untuned and equal-weight gates on the tune
    // half. Each is a full pass over that half at the same cost as the scored read, and neither
    // changes the fit or the reported number; `--audit` runs them for a paper trail.
    let mut lambda = vec![0.0; gate_heads];
    if audit {
        let eq_share = 1.0 / (gate_heads - 1) as f64;
        let phase = Instant::now();
        let tune = score_pass(
            &bank,
            &val,
            &tune_ranges,
            &lambda,
            kn_ref,
            cache,
            &matches,
            fit,
            sample,
            false,
            threads,
        );
        println!(
            "tune base (lambda 0): {:.4} b/B over {:.2}M tokens ({:.1}s)",
            tune.bits_gate / tune.bytes as f64,
            tune.tokens as f64 / 1e6,
            phase.elapsed().as_secs_f64()
        );
        let mut equal = vec![0.0; gate_heads];
        equal[0] = 1.0;
        for weight in equal.iter_mut().take(gate_heads).skip(1) {
            *weight = eq_share;
        }
        let tune = score_pass(
            &bank,
            &val,
            &tune_ranges,
            &equal,
            kn_ref,
            cache,
            &matches,
            fit,
            sample,
            false,
            threads,
        );
        println!(
            "tune equal: {:.4} b/B over {:.2}M tokens ({:.1}s)",
            tune.bits_gate / tune.bytes as f64,
            tune.tokens as f64 / 1e6,
            phase.elapsed().as_secs_f64()
        );
    }

    let phase = Instant::now();
    let tune_cache = sample_tune(
        &bank,
        &val,
        &tune_ranges,
        gate_heads,
        kn_ref,
        cache,
        &matches,
        fit,
        FIT_STRIDE,
        threads,
    );
    println!(
        "tune cache: {:.1} MB over {} sampled tokens ({:.1}s)",
        (tune_cache.p0.len() + tune_cache.g.len()) as f64 * 4.0 / 1e6,
        tune_cache.spans.len(),
        phase.elapsed().as_secs_f64()
    );
    let phase = Instant::now();
    let used = fit_gate(&tune_cache, &mut lambda, threads);
    println!(
        "fit: {} sampled tokens, lambda {} ({:.1}s)",
        used,
        lambda
            .iter()
            .map(|weight| format!("{weight:.3}"))
            .collect::<Vec<_>>()
            .join(" "),
        phase.elapsed().as_secs_f64()
    );
    // The tune-half holdout check: the same fitted weights on the documents the gate was fitted
    // on, which is a different pass from the report half. `--audit` only.
    if audit {
        let phase = Instant::now();
        let tune = score_pass(
            &bank,
            &val,
            &tune_ranges,
            &lambda,
            kn_ref,
            cache,
            &matches,
            fit,
            sample,
            false,
            threads,
        );
        println!(
            "tune fitted: {:.4} b/B over {:.2}M tokens ({:.1}s)",
            tune.bits_gate / tune.bytes as f64,
            tune.tokens as f64 / 1e6,
            phase.elapsed().as_secs_f64()
        );
    }

    let phase = Instant::now();
    let score = score_pass(
        &bank,
        &val,
        &score_ranges,
        &lambda,
        kn_ref,
        cache,
        &matches,
        fit,
        sample,
        true,
        threads,
    );
    println!(
        "score pass: {:.1}s, {:.4} b/B",
        phase.elapsed().as_secs_f64(),
        score.bits_gate / score.bytes as f64
    );

    print_detail(&bank, gate_heads, &lambda, &score, sample, matches.len());
    Ok(())
}

/// The full report for one prefix: bits per byte, recall, rank, and per-head weights.
pub(crate) fn print_detail(
    bank: &TokenBank,
    heads: usize,
    lambda: &[f64],
    score: &Stats,
    sample: usize,
    matches: usize,
) {
    let bytes = score.bytes as f64;
    println!(
        "\nscore: {:.1}M tokens, {:.1} MB, coverage {:.3}, candidates/token {:.1}",
        score.tokens as f64 / 1e6,
        bytes / 1e6,
        score.covered as f64 / score.tokens as f64,
        score.cands as f64 / score.tokens as f64
    );
    print!("recall@");
    for (i, m) in RECALL_AT.iter().enumerate() {
        print!(
            "{m} {:.3}{}",
            score.recall[i] as f64 / score.tokens as f64,
            if i + 1 == RECALL_AT.len() { "\n" } else { ", " }
        );
    }
    println!("\nb/B:");
    println!("  base          {:.4}", score.bits_uni / bytes);
    println!("  bigram        {:.4}", score.bits_bi / bytes);
    println!("  equal gate    {:.4}", score.bits_eq / bytes);
    println!("  fitted gate   {:.4}", score.bits_gate / bytes);
    let best = (0..heads)
        .min_by(|&a, &b| {
            score.bits_single[a]
                .partial_cmp(&score.bits_single[b])
                .expect("finite")
        })
        .expect("a head");
    println!(
        "  best single   {:.4}  ({}, 1/{} sample)",
        score.bits_single[best] / score.single_bytes.max(1) as f64,
        name_of(bank, best, heads, matches),
        sample
    );

    let opinion = jacobi(score.opinion, heads);
    let signal = jacobi(score.signal, heads);
    println!(
        "\nrank over {} sampled tokens ({} gate directions):",
        score.rank_tokens, heads
    );
    print!(
        "  opinion erank {:.2} (energy {:.2});",
        erank(&opinion, heads, false),
        erank(&opinion, heads, true)
    );
    for k in [1usize, 2, 4, 8, 12, 16, 24] {
        if k <= heads {
            print!(" e@{k} {:.2}", cumulative(&opinion, heads, k));
        }
    }
    println!();
    print!(
        "  signal  erank {:.2} (energy {:.2});",
        erank(&signal, heads, false),
        erank(&signal, heads, true)
    );
    for k in [1usize, 2, 4, 8, 12, 16, 24] {
        if k <= heads {
            print!(" e@{k} {:.2}", cumulative(&signal, heads, k));
        }
    }
    println!("\n  opinion eigenvalues:");
    for (i, value) in opinion.iter().take(heads).enumerate() {
        print!(" {i}:{value:.3}");
    }
    println!();
    println!("per-head (val coverage, fitted weight):");
    for head in 0..heads {
        println!(
            "  {:<11} covered {:6.2}%  lambda {:+.4}",
            name_of(bank, head, heads, matches),
            100.0 * score.covered_by[head] as f64 / score.tokens as f64,
            lambda[head]
        );
    }
}

/// The head's name; indices past the bank are the cache slot and the match heads.
pub(crate) fn name_of(bank: &TokenBank, head: usize, gate: usize, matches: usize) -> &str {
    if let Some(spec) = bank.heads().get(head) {
        return spec.name;
    }
    if matches > 0 && head >= gate - matches {
        return "match";
    }
    "doc cache"
}
