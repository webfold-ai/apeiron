//! Small subcommands: `repeat`, `pretok`, `deepcuts`, `depth_bucket`, `mix`.

use crate::*;

/// How much of the val set repeats inside its own document: the bound on any per-document cache.
///
/// Three numbers decide whether a recency cache can pay for itself. The **in-document repeat rate**
/// at order `o` is the fraction of tokens whose `o`-gram already occurred earlier in the same
/// document — those are the tokens a cache can move. The **new-successor rate** is the fraction
/// whose context occurred but whose token did not — the tokens a cache cannot help without
/// generalising. The **posterior-mean bits** replace the global unigram with the document's own
/// counts under a global prior `mu`: `(count + mu·p_global)/(n + mu)`, the exact form a cache expert
/// takes, so its best `mu` is the ceiling of the pure-recency lever.
pub(crate) fn repeat(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut fit_path = String::new();
    let mut val_path = String::new();
    let mut tokenizer = String::new();
    let mut it = args.iter().skip(2);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => fit_path.clone_from(value()?),
            "--val" => val_path.clone_from(value()?),
            "--tokenizer" => tokenizer.clone_from(value()?),
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if fit_path.is_empty() || val_path.is_empty() {
        return Err("repeat needs --fit and --val".into());
    }
    let fit = read_u32s(&fit_path)?;
    let val = read_u32s(&val_path)?;
    let mut vocab = 1u32;
    for &t in fit.iter().chain(val.iter()) {
        if t != u32::MAX {
            vocab = vocab.max(t + 1);
        }
    }
    let bits_per_symbol = 32 - vocab.saturating_sub(1).leading_zeros();
    if bits_per_symbol as usize * 3 > 64 {
        return Err("alphabet too wide to pack three symbols".into());
    }
    // The global unigram from the fit split: the prior every cache posterior backs off to.
    let mut uni = vec![0u64; vocab as usize];
    for &t in &fit {
        if t != u32::MAX {
            uni[t as usize] += 1;
        }
    }
    let fit_total: u64 = uni.iter().sum();
    let p_global = |t: u32| {
        (uni.get(t as usize).copied().unwrap_or(0) as f64 + 1.0)
            / (fit_total as f64 + f64::from(vocab))
    };
    let mus = [10.0f64, 100.0, 1000.0];
    let mut bits_global = 0.0;
    let mut bits_doc = [0.0f64; 3];
    let mut seen = [0u64; 3];
    let mut new_successor = [0u64; 2];
    let mut doc_lens = Vec::new();
    let mut tokens = 0u64;
    let mut sets: [std::collections::HashSet<u64>; 3] = Default::default();
    let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for doc in val.split(|&t| t == u32::MAX) {
        if doc.is_empty() {
            continue;
        }
        doc_lens.push(doc.len());
        let mut n = 0u32;
        let mut total_mass = 0u64;
        for (i, &y) in doc.iter().enumerate() {
            let prev = if i >= 1 { doc[i - 1] } else { u32::MAX };
            let prev2 = if i >= 2 { doc[i - 2] } else { u32::MAX };
            let pack = |a: u64, b: u64| a << bits_per_symbol | b;
            // The order-1 key exists for every token; higher keys need a full context.
            let keys = [
                u64::from(y),
                if prev == u32::MAX {
                    u64::MAX
                } else {
                    pack(u64::from(prev), u64::from(y))
                },
                if prev2 == u32::MAX {
                    u64::MAX
                } else {
                    pack(pack(u64::from(prev2), u64::from(prev)), u64::from(y))
                },
            ];
            for (order, key) in keys.iter().enumerate() {
                if *key != u64::MAX && sets[order].contains(key) {
                    seen[order] += 1;
                }
            }
            // Context seen at order `o + 1`, successor new: the mass a cache cannot reach without
            // generalising. Read before the insertions, which would make every successor look seen.
            for order in 0..2 {
                if keys[order + 1] == u64::MAX {
                    continue;
                }
                if sets[order].contains(&keys[order]) && !sets[order + 1].contains(&keys[order + 1])
                {
                    new_successor[order] += 1;
                }
            }
            let p0 = p_global(y);
            bits_global -= p0.log2();
            // Predict first, then fold the token: `prev_count` and `total_mass` are the doc's
            // statistics *before* `y`, which is the only causal ordering the measurement can use.
            let prev_count = counts.get(&y).copied().unwrap_or(0);
            for (slot, mu) in bits_doc.iter_mut().zip(mus) {
                let p = (f64::from(prev_count) + mu * p0) / (total_mass as f64 + mu);
                *slot -= p.log2();
            }
            for (order, key) in keys.iter().enumerate() {
                if *key != u64::MAX {
                    sets[order].insert(*key);
                }
            }
            *counts.entry(y).or_insert(0) += 1;
            total_mass += 1;
            n += 1;
        }
        tokens += u64::from(n);
        sets.iter_mut().for_each(std::collections::HashSet::clear);
        counts.clear();
    }
    doc_lens.sort_unstable();
    let pick = |q: f64| doc_lens[(doc_lens.len() as f64 * q) as usize];
    let per_token = |bits: f64| bits / tokens as f64;
    println!(
        "docs {}, tokens {}, vocab {} ({} bits/symbol)",
        doc_lens.len(),
        tokens,
        vocab,
        bits_per_symbol
    );
    println!(
        "doc tokens: mean {:.0}, p10 {}, p50 {}, p90 {}, max {}",
        tokens as f64 / doc_lens.len() as f64,
        pick(0.10),
        pick(0.50),
        pick(0.90),
        doc_lens.last().copied().unwrap_or(0)
    );
    for order in 0..3 {
        println!(
            "in-doc repeat order {}: {:.2}%",
            order + 1,
            100.0 * seen[order] as f64 / tokens as f64
        );
    }
    for order in 0..2 {
        println!(
            "context seen, successor new order {}: {:.2}%",
            order + 2,
            100.0 * new_successor[order] as f64 / tokens as f64
        );
    }
    println!("bits/token: global unigram {:.4}", per_token(bits_global));
    for (slot, mu) in bits_doc.iter().zip(mus) {
        println!(
            "bits/token: doc unigram mu {mu:>6.0} {:.4}  ({:+.4})",
            per_token(*slot),
            per_token(*slot) - per_token(bits_global)
        );
    }
    if !tokenizer.is_empty() {
        let bpe = Bpe::from_tokenizer_json(&tokenizer)?;
        let mut bytes = 0u64;
        for &t in &val {
            if t != u32::MAX {
                bytes += bpe.decode_bytes(&[t])?.len() as u64;
            }
        }
        println!(
            "bytes {} ({:.3} B/tok); best doc-cache bits/byte {:.4} vs global {:.4}",
            bytes,
            bytes as f64 / tokens as f64,
            bits_doc.iter().copied().fold(f64::MAX, f64::min) / bytes as f64,
            bits_global / bytes as f64
        );
    }
    Ok(())
}

/// Encode a byte range of the corpus to `u32` ids, one `u32::MAX` after each document.
pub(crate) fn pretok(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut file = String::new();
    let mut tokenizer = String::new();
    let mut bytes = 200_000_000u64;
    let mut cap = 32_768u32;
    let mut out = String::new();
    let mut start = 0u64;
    let mut end: Option<u64> = None;
    let mut end_given = false;
    let mut it = args.iter().skip(2);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--file" => file.clone_from(value()?),
            "--tokenizer" => tokenizer.clone_from(value()?),
            "--bytes" => bytes = value()?.parse()?,
            "--cap" => cap = value()?.parse()?,
            "--out" => out.clone_from(value()?),
            "--start" => start = value()?.parse()?,
            "--end" => {
                end = Some(value()?.parse()?);
                end_given = true;
            }
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if file.is_empty() || tokenizer.is_empty() || out.is_empty() {
        return Err("pretok needs --file, --tokenizer and --out".into());
    }
    let bpe = Bpe::from_tokenizer_json(&tokenizer)?.with_merge_cap(cap);
    let source = File::open(&file)?;
    let size = source.metadata()?.len();
    let end = end.map_or(size, |end| end.min(size));
    if start > end {
        return Err(format!("pretok: start {start} is past end {end}").into());
    }
    if start > 0 {
        let mut previous = [0u8; 1];
        let mut boundary = source.try_clone()?;
        boundary.seek(SeekFrom::Start(start - 1))?;
        boundary.read_exact(&mut previous)?;
        if previous[0] != 0 {
            return Err(format!("pretok: start {start} is not a document boundary").into());
        }
    }
    if end < size {
        let mut previous = [0u8; 1];
        let mut boundary = source.try_clone()?;
        boundary.seek(SeekFrom::Start(end - 1))?;
        boundary.read_exact(&mut previous)?;
        if previous[0] != 0 {
            return Err(format!("pretok: end {end} is not a document boundary").into());
        }
    }
    // The boundary checks read through `try_clone`, and a duplicated descriptor shares its file
    // offset, so the reader is positioned at `end` even when `start` is zero. Seek unconditionally.
    let mut reader = BufReader::with_capacity(1 << 20, source);
    reader.seek(SeekFrom::Start(start))?;
    // `--bytes` still bounds the default whole-file read; an explicit `--end` names an exact
    // range that a chunker has already aligned to document boundaries.
    let length = if end_given {
        end - start
    } else {
        bytes.min(end - start)
    };
    let mut reader = reader.take(length);
    let mut writer = BufWriter::new(File::create(&out)?);
    let mut doc = Vec::new();
    let mut docs = 0u64;
    let mut tokens = 0u64;
    let mut text_bytes = 0u64;
    let mut skipped = 0u64;
    let mut max_id = 0u32;
    let started = Instant::now();
    loop {
        doc.clear();
        if reader.read_until(0, &mut doc)? == 0 {
            break;
        }
        let terminated = doc.last() == Some(&0);
        if terminated {
            doc.pop();
        }
        if doc.is_empty() {
            if !terminated {
                break;
            }
            continue;
        }
        let Ok(text) = std::str::from_utf8(&doc) else {
            skipped += doc.len() as u64;
            continue;
        };
        let ids = bpe.encode(text)?;
        let count = ids.len() as u64;
        for id in ids {
            max_id = max_id.max(id);
            writer.write_all(&id.to_le_bytes())?;
        }
        writer.write_all(&u32::MAX.to_le_bytes())?;
        docs += 1;
        tokens += count;
        text_bytes += doc.len() as u64;
        if !terminated {
            break;
        }
    }
    writer.flush()?;
    println!(
        "pretok: {docs} docs, {tokens} tokens, {text_bytes} bytes, {skipped} skipped, \
         max id {max_id}, {:.1} MB/s, {:.1}s",
        text_bytes as f64 / 1e6 / started.elapsed().as_secs_f64(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The deepest level's context-total distribution: the sizing read for a pruned fit.
///
/// One walk and one table per shard, no pair table. `observations` at a cut is an upper bound on
/// the pair count a [`TokenKn::fit_pruned_parallel`] at that cut would merge, so the cut is chosen
/// from measured numbers before the fit allocates its pairs.
pub(crate) fn deepcuts(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut fit_path = String::new();
    let mut order = 4usize;
    let mut threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let mut cuts: Vec<u32> = vec![2, 3, 4, 6, 8, 16, 32];
    let mut mmap_tokens = false;
    let mut it = args.iter().skip(2);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => fit_path.clone_from(value()?),
            "--kn" => order = value()?.parse()?,
            "--threads" => threads = value()?.parse()?,
            "--cuts" => {
                cuts = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<u32>, _>>()?;
            }
            "--mmap" => mmap_tokens = true,
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if fit_path.is_empty() || !(2..=MAX_ORDER).contains(&order) || threads == 0 || cuts.is_empty() {
        return Err("deepcuts needs --fit and an order in 2..=8".into());
    }
    let mapped;
    let fit_vec;
    let fit: &[u32] = if mmap_tokens {
        mapped = MappedU32::open(&fit_path)?;
        mapped.as_slice()
    } else {
        fit_vec = read_u32s(&fit_path)?;
        &fit_vec
    };
    let mut vocab = 1u32;
    for &token in fit {
        if token != u32::MAX {
            vocab = vocab.max(token + 1);
        }
    }
    let ranges = doc_ranges(fit);
    let docs: Vec<&[u32]> = ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let kn = TokenKn::with_shards(
        order,
        vocab,
        apeiron::token_kn::DEFAULT_ALPHA,
        apeiron::token_kn::DEFAULT_DISCOUNT,
        threads,
    )
    .ok_or("KN order outside the domain")?;
    println!(
        "deepcuts: order {order}, {} docs, {vocab} symbols, {} tokens",
        docs.len(),
        fit.len() - docs.len()
    );
    let started = Instant::now();
    let report = kn
        .deepest_context_cuts(&docs, threads, &cuts)
        .ok_or("deepcuts token outside the alphabet")?;
    for (cut, contexts, observations) in report {
        println!("cut {cut:>3}: {contexts} contexts, {observations} observations");
    }
    println!("deepcuts: {:.1}s", started.elapsed().as_secs_f64());
    Ok(())
}

/// The bucket a context's deepest observed successor count belongs to.
///
/// Six buckets: unseen, one, two to three, four to seven, eight to fifteen, sixteen and up. The
/// mixture weight per bucket is what lets a sparse context trust the low orders and a dense one
/// trust the high orders.
pub(crate) fn depth_bucket(total: u32) -> usize {
    match total {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        _ => 5,
    }
}

/// Score the fold as a fitted convex mixture of its own per-depth reads.
///
/// The recursive KN weights are fixed by the counts; this arm chooses the weights on the val
/// tuning half by EM over a token sample and scores the other half, so the number is held out. A
/// convex combination of normalized components is normalized, so no candidate set is needed: every
/// token in the alphabet is covered, unlike the gate over bank hits.
pub(crate) fn mix(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut fit_path = String::new();
    let mut val_path = String::new();
    let mut tokenizer = String::new();
    let mut order = 3usize;
    let mut sample = 8usize;
    let mut threads = 1usize;
    let mut it = args.iter().skip(2);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => fit_path.clone_from(value()?),
            "--val" => val_path.clone_from(value()?),
            "--tokenizer" => tokenizer.clone_from(value()?),
            "--kn" => order = value()?.parse()?,
            "--sample" => sample = value()?.parse()?,
            "--threads" => threads = value()?.parse()?,
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if fit_path.is_empty() || val_path.is_empty() || tokenizer.is_empty() {
        return Err("mix needs --fit, --val and --tokenizer".into());
    }
    if order == 0 || order > apeiron::token_kn::MAX_ORDER {
        return Err("--kn outside 1..=8".into());
    }
    let fit = read_u32s(&fit_path)?;
    let val = read_u32s(&val_path)?;
    let mut vocab = 1u32;
    for &token in fit.iter().chain(val.iter()) {
        if token != u32::MAX {
            vocab = vocab.max(token + 1);
        }
    }
    let bpe = Bpe::from_tokenizer_json(&tokenizer)?;
    let mut len = vec![0u8; vocab as usize];
    for id in 0..vocab {
        len[id as usize] = u8::try_from(bpe.decode_bytes(&[id])?.len())?;
    }

    let fit_ranges = doc_ranges(&fit);
    let fit_docs: Vec<&[u32]> = fit_ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let mut kn = TokenKn::with_shards(
        order,
        vocab,
        apeiron::token_kn::DEFAULT_ALPHA,
        apeiron::token_kn::DEFAULT_DISCOUNT,
        threads,
    )
    .ok_or("KN order outside its domain")?;
    let phase = Instant::now();
    kn.fit_parallel(&fit_docs, threads)
        .ok_or("KN fit token outside the alphabet")?;
    kn.derive_discounts();
    println!(
        "kn order {order}: {} tokens, {:?} entries, discounts {:?}, {:.1}s",
        kn.total(),
        kn.table_len(),
        (1..order)
            .map(|depth| kn
                .discounts(depth)
                .map(|d| d.map(|d| (d * 1000.0).round() / 1000.0)))
            .collect::<Vec<_>>(),
        phase.elapsed().as_secs_f64()
    );

    let val_ranges = doc_ranges(&val);
    let val_tokens: u64 = val_ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let mut tune_ranges = Vec::new();
    let mut score_ranges = Vec::new();
    let mut seen = 0u64;
    for &(a, b) in &val_ranges {
        if seen < val_tokens / 2 {
            tune_ranges.push((a, b));
        } else {
            score_ranges.push((a, b));
        }
        seen += (b - a) as u64;
    }

    // The tune sample: the per-depth reads of every `sample`-th token and its bucket.
    let depth_count = order;
    let buckets = 6usize;
    let mut samples: Vec<([f64; MAX_ORDER], usize)> = Vec::new();
    let mut ctx = KnContext::default();
    let phase = Instant::now();
    for &(a, b) in &tune_ranges {
        ctx.reset();
        for (i, &token) in val[a..b].iter().enumerate() {
            if i % sample == 0 {
                let view = kn.view(&ctx);
                let reads = kn
                    .reads_view(&view, token)
                    .ok_or("token outside the alphabet")?;
                samples.push((reads, depth_bucket(view.deepest_total())));
            }
            ctx.advance(token, kn.order(), kn.vocab());
        }
    }
    println!(
        "tune sample: {} tokens of {} ({:.1}s)",
        samples.len(),
        val_tokens / 2,
        phase.elapsed().as_secs_f64()
    );

    // EM for the mixture weights. The responsibilities sum to one over the depths, so the update
    // keeps every weight non-negative and the vector on the simplex.
    let em = |samples: &[([f64; MAX_ORDER], usize)], bucket: Option<usize>| {
        // A point mass on the deepest read is an absorbing fixed point: the deepest read has
        // responsibility one, so every other weight stays zero. Start uniform.
        let mut weight = vec![vec![1.0 / depth_count as f64; depth_count]; buckets];
        for _ in 0..64 {
            let mut sum = vec![vec![0.0; depth_count]; buckets];
            let mut count = vec![0usize; buckets];
            for (reads, slot) in samples {
                let index = bucket.unwrap_or(*slot);
                if bucket.is_some() && index != bucket.unwrap() {
                    continue;
                }
                let w = &weight[index];
                let p: f64 = (0..depth_count).map(|d| w[d] * reads[d]).sum();
                for d in 0..depth_count {
                    sum[index][d] += w[d] * reads[d] / p;
                }
                count[index] += 1;
            }
            for index in 0..buckets {
                if count[index] == 0 {
                    continue;
                }
                for d in 0..depth_count {
                    weight[index][d] = sum[index][d] / count[index] as f64;
                }
            }
        }
        weight
    };
    let global = em(&samples, Some(0));
    let per_bucket = em(&samples, None);
    let show = |w: &[f64]| {
        w.iter()
            .map(|v| format!("{v:.4}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!("mixture weight (global): {}", show(&global[0]));
    for (bucket, w) in per_bucket.iter().enumerate() {
        println!("mixture weight (bucket {bucket}): {}", show(w));
    }

    let mut bits = [0.0f64; 3];
    let mut bytes = 0u64;
    let mut tokens = 0u64;
    for &(a, b) in &score_ranges {
        ctx.reset();
        for &token in &val[a..b] {
            let view = kn.view(&ctx);
            let reads = kn
                .reads_view(&view, token)
                .ok_or("token outside the alphabet")?;
            let bucket = depth_bucket(view.deepest_total());
            let mixture = |w: &[f64]| -> f64 { (0..depth_count).map(|d| w[d] * reads[d]).sum() };
            bits[0] -= reads[depth_count - 1].log2();
            bits[1] -= mixture(&global[0]).log2();
            bits[2] -= mixture(&per_bucket[bucket]).log2();
            bytes += u64::from(len[token as usize]);
            tokens += 1;
            ctx.advance(token, kn.order(), kn.vocab());
        }
    }
    println!(
        "score: {tokens} tokens, {bytes} bytes\n  kn base     {:.4}\n  global mix  {:.4}\n  bucket mix  {:.4}",
        bits[0] / bytes as f64,
        bits[1] / bytes as f64,
        bits[2] / bytes as f64
    );
    Ok(())
}
