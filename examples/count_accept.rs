//! Count-drafter acceptance on a real greedy stream.
//!
//! `count_accept --model <gguf> [--pack <nqp>] --tokenizer <json> --train <text>
//!              [--first 42] [--n 512] [--order 4] [--kn-order 3] [--kn-drafter]
//!              [--draft 8] [--window 512]`
//!
//! Fits an n-gram **mode** table on the training text tokenized with the model's own BPE, then
//! replays a drafter over `n` greedy ids of the model: at each round it proposes up to `draft` ids
//! from the causal prefix, counts the longest prefix that matches the stream, and emits the rest as
//! one ordinary step. The counts are what a verified speculative decoder would accept, exactly as
//! `lookup_accept` measures the prompt-lookup drafter; no model work is repeated.
//!
//! With `--kn-order`, the same training ids also fit the full [`TokenKn`] fold, and the run prints
//! its bits-per-byte on the scored stream: the count model's log-loss is `sum -log2 p(id | prefix)`
//! over the emitted ids, and the byte denominator is their detokenized length. The mode table is the
//! argmax view the drafter needs; the fold is the distribution the b/B is read from. `--kn-drafter`
//! proposes from the fold's own argmax (a vocabulary scan) instead of the mode table.
//!
//! The table is the mode of the same counts `TokenKn` folds: one entry per context, holding the
//! successor with the highest count. It is fitted on the training text only and is never keyed by
//! the stream it is scored on. A context unseen in training falls back to the most frequent token
//! of the last `--window` stream ids, which is the document-local count a `DocCache` holds.
//!
//! # Complexity
//!
//! Fit: `O(tokens · order)` hash updates. Replay: `O(n · draft · order)` hash lookups plus the
//! `O(n)` greedy decode that produces the stream.
use std::collections::HashMap;
use std::process::ExitCode;
use std::time::Instant;

use apeiron::engine::loader::Engine;
use apeiron::engine::KernelMode;
use apeiron::format::bpe::Bpe;
use apeiron::format::nq;
use apeiron::token_kn::{KnContext, KnView, TokenKn};

struct Args {
    model: String,
    pack: Option<String>,
    tokenizer: String,
    train: String,
    prompt_file: Option<String>,
    replay_file: Option<String>,
    first: u32,
    n: usize,
    order: usize,
    kn_order: usize,
    draft: usize,
    window: usize,
    kn_drafter: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        model: String::new(),
        pack: None,
        tokenizer: String::new(),
        train: String::new(),
        prompt_file: None,
        replay_file: None,
        first: 42,
        n: 512,
        order: 4,
        kn_order: 0,
        draft: 8,
        window: 512,
        kn_drafter: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => a.model = val()?,
            "--pack" => a.pack = Some(val()?),
            "--tokenizer" => a.tokenizer = val()?,
            "--train" => a.train = val()?,
            "--prompt-file" => a.prompt_file = Some(val()?),
            "--replay-file" => a.replay_file = Some(val()?),
            "--first" => a.first = val()?.parse().map_err(|e| format!("--first: {e}"))?,
            "--n" => a.n = val()?.parse().map_err(|e| format!("--n: {e}"))?,
            "--order" => a.order = val()?.parse().map_err(|e| format!("--order: {e}"))?,
            "--kn-order" => a.kn_order = val()?.parse().map_err(|e| format!("--kn-order: {e}"))?,
            "--draft" => a.draft = val()?.parse().map_err(|e| format!("--draft: {e}"))?,
            "--window" => a.window = val()?.parse().map_err(|e| format!("--window: {e}"))?,
            "--kn-drafter" => a.kn_drafter = true,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if a.tokenizer.is_empty() || a.train.is_empty() {
        return Err("--tokenizer and --train are required".into());
    }
    if a.model.is_empty() && a.replay_file.is_none() {
        return Err("--model is required unless --replay-file is given".into());
    }
    if a.n == 0 || a.draft == 0 || a.order == 0 || a.window == 0 {
        return Err("--n, --draft, --order and --window must be positive".into());
    }
    if a.kn_order > apeiron::token_kn::MAX_ORDER {
        return Err(format!(
            "--kn-order is at most {}",
            apeiron::token_kn::MAX_ORDER
        ));
    }
    if a.kn_drafter && a.kn_order == 0 {
        return Err("--kn-drafter needs --kn-order".into());
    }
    Ok(a)
}

/// One candidate successor per context and its Boyer–Moore counter.
///
/// The counter is the streaming majority sketch: `+1` on the candidate, `-1` on any other id, and
/// a candidate replaced when its counter is zero. A context with a strict majority resolves
/// exactly; a context split between three or more successors can name a non-mode, which is the
/// sketch's declared approximation. It costs 12 bytes per entry, so a full table is affordable.
type Mode = (u32, u32);

/// The n-gram mode table: `levels[d - 1]` maps the hash of the last `d` ids to its mode.
struct KnMode {
    levels: Vec<HashMap<u64, Mode>>,
    order: usize,
}

/// The hash of a context window, oldest first. FNV-1a over the ids, so the key is a function of
/// the window alone; a collision merges two contexts and is reported as a declared approximation.
fn key_of(window: &[u32]) -> u64 {
    let mut key = 0xcbf2_9ce4_8422_2325u64;
    for &id in window {
        for byte in id.to_le_bytes() {
            key ^= u64::from(byte);
            key = key.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    key
}

impl KnMode {
    fn fit(ids: &[u32], order: usize) -> Self {
        let mut levels: Vec<HashMap<u64, Mode>> = (0..order).map(|_| HashMap::new()).collect();
        // `window` is the context of the deepest level: the last `order - 1` ids before `i`.
        let mut window: Vec<u32> = Vec::with_capacity(order.saturating_sub(1));
        for (i, &next) in ids.iter().enumerate() {
            for depth in 1..=order {
                if i < depth - 1 {
                    continue;
                }
                let level = &mut levels[depth - 1];
                let key = key_of(&window[window.len() - (depth - 1)..]);
                match level.get_mut(&key) {
                    Some(slot) if slot.0 == next => slot.1 += 1,
                    Some(slot) if slot.1 == 0 => *slot = (next, 1),
                    Some(slot) => slot.1 -= 1,
                    None => {
                        level.insert(key, (next, 1));
                    }
                }
            }
            if order > 1 {
                if window.len() == order - 1 {
                    window.remove(0);
                }
                window.push(next);
            }
        }
        Self { levels, order }
    }

    /// The deepest context that has a live candidate. A zero counter is the sketch's "no
    /// candidate here", so a shallower level answers instead.
    fn propose(&self, context: &[u32]) -> Option<u32> {
        let start = context.len().saturating_sub(self.order - 1);
        let window = &context[start..];
        // `levels[d]` holds contexts of `d` ids, so a window of `d` trailing ids is the level
        // `d` lookup; `levels[0]` is the unigram and is the last backoff.
        for depth in (1..=window.len().min(self.order - 1)).rev() {
            let key = key_of(&window[window.len() - depth..]);
            if let Some(&(token, count)) = self.levels[depth].get(&key) {
                if count > 0 {
                    return Some(token);
                }
            }
        }
        self.levels[0]
            .get(&key_of(&[]))
            .filter(|slot| slot.1 > 0)
            .map(|slot| slot.0)
    }

    fn entries(&self) -> usize {
        self.levels.iter().map(HashMap::len).sum()
    }

    /// Resident bytes: 8 key + 8 value per entry, at the 8/7 load a `HashMap` keeps, plus the
    /// table headers. The estimate is an upper bound on the live entries, not an allocator count.
    fn bytes(&self) -> usize {
        self.levels
            .iter()
            .map(|level| level.capacity() * 16 * 8 / 7)
            .sum()
    }
}

/// The document-local fallback: the most frequent id of the trailing window, offered only when it
/// was seen at least twice, so a single stray id is not proposed as a continuation.
fn doc_mode(context: &[u32], window: usize) -> Option<u32> {
    let start = context.len().saturating_sub(window);
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &id in &context[start..] {
        *counts.entry(id).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .filter(|&(_, count)| count >= 2)
        .max_by_key(|&(id, count)| (count, std::cmp::Reverse(id)))
        .map(|(id, _)| id)
}

/// The count model's log-loss over `stream[seed_len..]`, in bits, with its context seeded by the
/// ids immediately before the scored region.
///
/// Returns `None` for a zero-probability id or a state outside the fold's domain. The fold is
/// frozen: this advances a context, never a count.
///
/// # Complexity
///
/// `O((stream - seed) · order)` expected time and `O(order)` space.
fn score(kn: &TokenKn, stream: &[u32], seed_len: usize) -> Option<(f64, usize)> {
    let order = kn.order();
    let vocab = kn.vocab();
    let mut ctx = KnContext::default();
    let start = seed_len.saturating_sub(order.saturating_sub(1));
    for &id in &stream[start..seed_len] {
        ctx.advance(id, order, vocab);
    }
    let mut bits = 0.0;
    let mut n = 0;
    for &id in &stream[seed_len..] {
        let p = kn.read_at(&ctx, id)?;
        if p <= 0.0 {
            return None;
        }
        bits -= p.log2();
        ctx.advance(id, order, vocab);
        n += 1;
    }
    Some((bits, n))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "display only: a bit sum and byte/id counts to printed per-byte and per-token rates"
)]
fn print_score(bits: f64, n: usize, bytes: usize) {
    if n == 0 || bytes == 0 {
        println!("count b/B undefined: {n} ids, {bytes} bytes");
        return;
    }
    let n = n as f64;
    let bytes = bytes as f64;
    println!(
        "count b/B {:.4}; bits/token {:.4}; bytes/token {:.4} ({n:.0} scored ids, {bytes:.0} bytes)",
        bits / bytes,
        bits / n,
        bytes / n,
    );
}

/// The token with the highest probability under a precomputed context view.
///
/// The fold's API reads a candidate token, not a context row, so the argmax is a vocabulary scan:
/// this is the drafter's cost, not the count model's.
///
/// # Complexity
///
/// `O(vocab · order)` expected time and `O(1)` space.
fn kn_argmax(kn: &TokenKn, view: &KnView) -> Option<u32> {
    let mut best: Option<(u32, f64)> = None;
    for token in 0..kn.vocab() {
        let Some(p) = kn.read_view(view, token) else {
            continue;
        };
        if p > best.map_or(f64::NEG_INFINITY, |(_, b)| b) {
            best = Some((token, p));
        }
    }
    best.filter(|&(_, p)| p > 0.0).map(|(token, _)| token)
}

/// Replay the `TokenKn` fold over a stream whose first `seed_len` ids are the causal seed.
///
/// The proposal is the fold's argmax: at each step the context view backs off through the shorter
/// levels and the unigram, so an unseen deep context still proposes the best token the fold knows.
/// There is no document-window fallback here; that is the mode table's arm.
///
/// # Complexity
///
/// `O((stream - seed) · draft · vocab · order)` expected time.
fn replay_kn(kn: &TokenKn, stream: &[u32], seed_len: usize, draft: usize) -> Sim {
    let mut sim = Sim {
        rounds: 0,
        drafts: 0,
        accepted: 0,
        first_hit: 0,
        hist: vec![0usize; draft + 1],
    };
    let order = kn.order();
    let vocab = kn.vocab();
    let mut ctx = KnContext::default();
    let mut context: Vec<u32> = stream[..seed_len].to_vec();
    let mut p = seed_len - 1;
    while p + 1 < stream.len() {
        ctx.reset();
        let start = context.len().saturating_sub(order.saturating_sub(1));
        for &id in &context[start..] {
            ctx.advance(id, order, vocab);
        }
        let mut proposals: Vec<u32> = Vec::with_capacity(draft);
        for _ in 0..draft {
            let view = kn.view(&ctx);
            let Some(next) = kn_argmax(kn, &view) else {
                break;
            };
            proposals.push(next);
            ctx.advance(next, order, vocab);
        }
        if let Some(&first) = proposals.first() {
            if stream[p + 1] == first {
                sim.first_hit += 1;
            }
        }
        let take = proposals
            .len()
            .min((stream.len() - 2).saturating_sub(p))
            .min(
                proposals
                    .iter()
                    .zip(&stream[p + 1..])
                    .take_while(|(a, b)| a == b)
                    .count(),
            );
        sim.drafts += proposals.len();
        sim.accepted += take;
        sim.hist[take] += 1;
        sim.rounds += 1;
        let next_p = p + 1 + take;
        context.extend_from_slice(&stream[p + 1..=next_p]);
        p = next_p;
    }
    sim
}

/// Fit the full fold on the training ids and print its table size and fit time.
///
/// # Complexity
///
/// `O(tokens · order)` expected time, the fold's own table space.
#[allow(
    clippy::cast_precision_loss,
    reason = "display only: table bytes and fit seconds to printed rates"
)]
fn fit_fold(train: &[u32], order: usize, vocab: u32) -> Result<TokenKn, String> {
    let t0 = Instant::now();
    let mut fold = TokenKn::new(order, vocab).ok_or_else(|| format!("TokenKn order {order}"))?;
    for &id in train {
        fold.push(id)
            .ok_or("TokenKn push: an id outside the vocabulary")?;
    }
    let bytes: usize = fold.table_bytes().iter().sum();
    println!(
        "TokenKn order {order} vocab {vocab}; {:.1} MB tables; fit {:.2} s",
        bytes as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
    Ok(fold)
}

/// Score the fold over `stream[seed_len..]` and print its b/B on the detokenized bytes.
fn print_bpb(fold: &TokenKn, bpe: &Bpe, stream: &[u32], seed_len: usize) -> Result<(), String> {
    let (bits, n) = score(fold, stream, seed_len)
        .ok_or("the count fold assigns zero probability to a scored id")?;
    let bytes = bpe
        .decode_bytes(&stream[seed_len..])
        .map_err(|e| format!("scored stream: {e:?}"))?
        .len();
    print_score(bits, n, bytes);
    Ok(())
}

/// Open the engine over the model and, when given, the pack.
fn open_engine(a: &Args) -> Result<Engine, String> {
    match &a.pack {
        Some(p) => {
            let pack = nq::open(p).map_err(|e| format!("{p}: {e:?}"))?;
            Engine::open_with_nq(&a.model, pack).map_err(|e| format!("{}: {e:?}", a.model))
        }
        None => Engine::open(&a.model).map_err(|e| format!("{}: {e:?}", a.model)),
    }
}

/// Generate `n` greedy ids after `seed`, returning the seed followed by them and the decode wall.
fn generate(e: &Engine, seed: &[u32], n: usize) -> Result<(Vec<u32>, f64), String> {
    let mut st = e.state(seed.len() + n + 8).map_err(|e| format!("{e:?}"))?;
    // `N - 1` calls consume `seed[..N-1]` and leave the last id for the first generated step.
    let mut t = seed[0];
    for &next in &seed[1..] {
        let _ = e
            .next_token_state(&mut st, t, KernelMode::Q8Act)
            .map_err(|e| format!("{e:?}"))?;
        t = next;
    }
    let mut stream: Vec<u32> = Vec::with_capacity(n + 1);
    stream.extend_from_slice(seed);
    let g0 = Instant::now();
    for _ in 0..n {
        t = e
            .next_token_state(&mut st, t, KernelMode::Q8Act)
            .map_err(|e| format!("{e:?}"))?;
        stream.push(t);
    }
    Ok((stream, g0.elapsed().as_secs_f64()))
}

/// One replay's counts.
struct Sim {
    rounds: usize,
    drafts: usize,
    accepted: usize,
    first_hit: usize,
    hist: Vec<usize>,
}

#[allow(
    clippy::cast_precision_loss,
    reason = "display only: accepted counts and round counts to printed ratios"
)]
impl Sim {
    fn print(&self, emitted: usize, draft: usize) {
        println!(
            "stream {} ids; rounds {}; mean {:.3} ids/round; drafts {}; accepted {} ({:.1}% per draft); accepted/round {:.3}; first-proposal hit {:.1}%",
            emitted,
            self.rounds,
            emitted as f64 / self.rounds.max(1) as f64,
            self.drafts,
            self.accepted,
            100.0 * self.accepted as f64 / self.drafts.max(1) as f64,
            self.accepted as f64 / self.rounds.max(1) as f64,
            100.0 * self.first_hit as f64 / self.rounds.max(1) as f64,
        );
        println!("accepted-run histogram (0..={draft}): {:?}", self.hist);
    }
}

/// Replay the drafter over a stream whose first `seed_len` ids are the causal seed.
///
/// # Complexity
///
/// `O((stream - seed) · draft · order)` hash lookups plus the `O(window)` doc fallback per
/// proposal.
fn replay(kn: &KnMode, stream: &[u32], seed_len: usize, draft: usize, window: usize) -> Sim {
    let mut sim = Sim {
        rounds: 0,
        drafts: 0,
        accepted: 0,
        first_hit: 0,
        hist: vec![0usize; draft + 1],
    };
    // The accepted causal prefix: only emitted ids, never a rejected proposal. It starts at the
    // seed, which the drafter may read; the scored region is the stream after it.
    let mut context: Vec<u32> = stream[..seed_len].to_vec();
    let mut draft_ctx: Vec<u32> = Vec::with_capacity(kn.order + draft);
    let mut p = seed_len - 1;
    while p + 1 < stream.len() {
        draft_ctx.clear();
        let keep = context.len().min(kn.order.saturating_sub(1));
        draft_ctx.extend_from_slice(&context[context.len() - keep..]);
        let mut proposals: Vec<u32> = Vec::with_capacity(draft);
        for _ in 0..draft {
            let Some(next) = kn
                .propose(&draft_ctx)
                .or_else(|| doc_mode(&context, window))
            else {
                break;
            };
            proposals.push(next);
            draft_ctx.push(next);
        }
        if let Some(&first) = proposals.first() {
            if stream[p + 1] == first {
                sim.first_hit += 1;
            }
        }
        // The round emits the accepted proposals and the verifier's free token after them, so at
        // least one id must remain for that token: `take <= len - 2 - p`.
        let take = proposals
            .len()
            .min((stream.len() - 2).saturating_sub(p))
            .min(
                proposals
                    .iter()
                    .zip(&stream[p + 1..])
                    .take_while(|(a, b)| a == b)
                    .count(),
            );
        sim.drafts += proposals.len();
        sim.accepted += take;
        sim.hist[take] += 1;
        sim.rounds += 1;
        // The round emits the accepted prefix and the verifier's free token after it, so the
        // context grows by `take + 1` ids and the next round reads the true causal prefix.
        let next_p = p + 1 + take;
        context.extend_from_slice(&stream[p + 1..=next_p]);
        p = next_p;
    }
    sim
}

#[allow(
    clippy::cast_precision_loss,
    reason = "display only: accepted counts and round counts to printed ratios"
)]
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("count_accept: {e}");
            ExitCode::FAILURE
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "display only: table bytes and a measured second count to printed rates"
)]
fn run() -> Result<(), String> {
    let a = parse_args()?;
    let text = std::fs::read_to_string(&a.train).map_err(|e| format!("{}: {e}", a.train))?;
    let bpe =
        Bpe::from_tokenizer_json(&a.tokenizer).map_err(|e| format!("{}: {e:?}", a.tokenizer))?;
    let train = bpe
        .encode(&text)
        .map_err(|e| format!("{}: {e:?}", a.train))?;
    if train.is_empty() {
        return Err("the training text tokenized to nothing".into());
    }
    let t0 = Instant::now();
    let kn = KnMode::fit(&train, a.order);
    let fit = t0.elapsed().as_secs_f64();
    println!(
        "train {} ids; order {}; {} mode entries; {:.1} MB; fit {:.2} s",
        train.len(),
        a.order,
        kn.entries(),
        kn.bytes() as f64 / 1e6,
        fit
    );

    let fold = if a.kn_order == 0 {
        None
    } else {
        let vocab = u32::try_from(bpe.vocab_size())
            .map_err(|_| "the tokenizer vocabulary exceeds u32".to_string())?;
        Some(fit_fold(&train, a.kn_order, vocab)?)
    };

    // The held-out-text replay: the same drafter over natural text with no model in the loop.
    // It separates "the drafter cannot predict natural text" from "the model's greedy stream is
    // not the count distribution"; the seed is the first 64 ids of the file.
    if let Some(path) = &a.replay_file {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let ids = bpe.encode(&text).map_err(|e| format!("{path}: {e:?}"))?;
        let seed = 64usize;
        if ids.len() < seed + 2 {
            return Err(format!("{path}: {} ids is too short", ids.len()));
        }
        let stream = &ids[..(seed + a.n).min(ids.len())];
        let sim = match (&fold, a.kn_drafter) {
            (Some(fold), true) => replay_kn(fold, stream, seed, a.draft),
            _ => replay(&kn, stream, seed, a.draft, a.window),
        };
        sim.print(stream.len() - seed, a.draft);
        if let Some(fold) = &fold {
            print_bpb(fold, &bpe, stream, seed)?;
        }
        return Ok(());
    }

    let e = open_engine(&a)?;

    // The seed is a real held-out text when `--prompt-file` is given, so the stream is the
    // model's completion of a document it was not fitted on; otherwise it is one bare id.
    let seed: Vec<u32> = match &a.prompt_file {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            bpe.encode(&text).map_err(|e| format!("{path}: {e:?}"))?
        }
        None => vec![a.first],
    };
    if seed.is_empty() {
        return Err("the seed is empty".into());
    }
    let (stream, greedy) = generate(&e, &seed, a.n)?;

    let sim = match (&fold, a.kn_drafter) {
        (Some(fold), true) => replay_kn(fold, &stream, seed.len(), a.draft),
        _ => replay(&kn, &stream, seed.len(), a.draft, a.window),
    };

    let emitted = stream.len() - seed.len();
    sim.print(emitted, a.draft);
    if let Some(fold) = &fold {
        print_bpb(fold, &bpe, &stream, seed.len())?;
    }
    println!(
        "greedy wall {greedy:.3} s = {:.3} ms/token",
        greedy * 1e3 / a.n as f64
    );
    Ok(())
}
