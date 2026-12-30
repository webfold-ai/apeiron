//! The candidate reranker: the cut, the candidate-conditioned weights, and the mass probe.
//!
//! # The construction
//!
//! A row read returns one number per candidate and is a weighted power mean of the row, so it
//! cannot beat the per-token best expert. The reranker escapes that bound by making the weight a
//! function of the candidate and renormalising over a candidate set:
//!
//! ```text
//! C(x)    = the cut at position x
//! s(x, y) = theta . f(x, y)
//! r(y)    = p0(y) exp(s(x, y)) / Z_C,   Z_C = sum_{y' in C} p0(y') exp(s(x, y'))
//! p(y|x)  = (1 - alpha) r(y) + alpha p0(y)
//! ```
//!
//! `r` is a distribution on `C` and `p0` is a distribution on the alphabet, so `p` is proper.
//! With `alpha = 0` the conditional likelihood over a cut is a multinomial logistic regression in
//! `theta`: convex, no step size and no schedule.
//!
//! # Why the cut's base mass is the kill test
//!
//! Write `m = sum_{y in C} p0(y)`. At `s = 0` and `alpha = 0` the read is `p0(y)/m` on the cut,
//! so an in-cut token's code is `log2(1/m)` shorter than its base; a token outside the cut has no
//! code at all. The mixture keeps `alpha p0` as its outside floor, so the `1 - m` of the base mass
//! the cut does not hold is the part `s` cannot re-rank. The probe measures `m` and the recall
//! before any fit code is written.
//!
//! # The cut
//!
//! `p0` is the KN read, and there is no API that materialises its row: the count table is keyed
//! by a context hash and cannot be enumerated. Source 1 (the exact top-K of `p0`) and source 2
//! (source 1 union the document bag) therefore run on a strided sample through a full row read.
//! That read is `vocab` probes per position and is a measurement, not a production path. Sources
//! 3 and 4 are cuts a score pass can build from state it already holds: the document bag, and the
//! document bag union the global unigram top-K. Sources 5 and 6 add the top-K of the bigram row,
//! which is one row per previous token and can be cached once for the 151,646-token alphabet.
//!
//! Grade: `model` until a measured run; the probe's rows are `measured`.

use crate::*;

/// The four cut sizes `RECALL_AT` names.
pub(crate) const RERANK_RECALL_AT: [usize; 4] = RECALL_AT;

/// The cut sizes the probe reports: the required four plus two wider cuts that test whether a
/// larger cut alone reaches the mass target.
const KS: [usize; 6] = [
    RERANK_RECALL_AT[0],
    RERANK_RECALL_AT[1],
    RERANK_RECALL_AT[2],
    RERANK_RECALL_AT[3],
    128,
    256,
];

/// The number of cut sizes, as a const usable in array lengths.
const K_COUNT: usize = KS.len();

/// The largest cut the probe keeps; the rows at every K are prefixes of it.
const PROBE_TOP: usize = 256;

/// The candidate-source designs the probe compares.
const SOURCES: usize = 6;

/// The source labels, in the order the accumulation indexes them.
const LABELS: [&str; SOURCES] = ["p0", "p0+doc", "doc", "doc+uni", "b1+doc", "b1+doc+uni"];

/// One probe worker's accumulation.
#[derive(Default)]
struct ProbeChunk {
    positions: u64,
    /// Positions where the observed token is in the document's bag.
    doc_covered: u64,
    /// `-log2 p0(y)` summed over sampled positions.
    bits_base: f64,
    /// For each source and K: the observed token is in the cut.
    recall: [[u64; K_COUNT]; SOURCES],
    /// For each source and K: the base mass the cut holds.
    mass: [[f64; K_COUNT]; SOURCES],
    /// For each source and K: `-log2(p0(y) / m)` summed over the positions the cut holds.
    norm: [[f64; K_COUNT]; SOURCES],
    /// For each source and K: the number of positions the cut holds.
    norm_tokens: [[u64; K_COUNT]; SOURCES],
    /// For each K: the depth-1 read's own mass on its top-K, and the positions it holds.
    b1_mass: [f64; K_COUNT],
    b1_recall: [u64; K_COUNT],
}

impl ProbeChunk {
    fn merge(&mut self, other: &Self) {
        self.positions += other.positions;
        self.doc_covered += other.doc_covered;
        self.bits_base += other.bits_base;
        for source in 0..SOURCES {
            for slot in 0..K_COUNT {
                self.recall[source][slot] += other.recall[source][slot];
                self.mass[source][slot] += other.mass[source][slot];
                self.norm[source][slot] += other.norm[source][slot];
                self.norm_tokens[source][slot] += other.norm_tokens[source][slot];
            }
        }
        for slot in 0..K_COUNT {
            self.b1_mass[slot] += other.b1_mass[slot];
            self.b1_recall[slot] += other.b1_recall[slot];
        }
    }
}

/// The Step-0 measurement: the base mass and recall of each candidate-source cut.
///
/// `max_positions` sets a global stride over the score ranges, so the sample is
/// `ceil(tokens / stride)` positions regardless of the worker split.
///
/// # Complexity
///
/// `O(sampled positions · vocab · order)` expected time and `O(vocab)` space per worker. This is
/// the probe, not a production read: a full row is `vocab` probes and the sample is what makes the
/// measurement affordable.
#[allow(
    clippy::too_many_arguments,
    reason = "the probe reads the fold, the val stream, its score split, the sample budget and \
              the worker count; they are separate state pieces with no shared owner"
)]
pub(crate) fn rerank_probe(
    kn: &TokenKn,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    max_positions: usize,
    threads: usize,
) -> Result<(), String> {
    if max_positions == 0 {
        return Err("--rerank-probe must be positive".into());
    }
    let started = Instant::now();
    let total: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let stride = usize::try_from(total.div_ceil(max_positions as u64).max(1))
        .map_err(|_| "the score half is longer than the probe stride domain")?;
    let sampled = total.div_ceil(stride as u64);
    let uni_top = unigram_top(kn, PROBE_TOP);
    let uni_top = uni_top.as_slice();
    println!(
        "rerank probe: {sampled} of {total} score tokens, stride {stride}, vocab {}, \
         sources {LABELS:?}",
        kn.vocab()
    );
    let (bounds, bases) = split_ranges(ranges, threads);
    let parts: Vec<ProbeChunk> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &ranges[pair[0]..pair[1]];
                scope.spawn(move || probe_chunk(kn, tokens, slice, stride, base, uni_top))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rerank probe worker"))
            .collect()
    });
    let mut out = ProbeChunk::default();
    for part in parts {
        out.merge(&part);
    }
    if out.positions == 0 {
        return Err("rerank probe sampled no positions".into());
    }
    let positions = out.positions as f64;
    let base = out.bits_base / positions;
    println!(
        "rerank probe: base {base:.4} bits/token, doc-covered {:.3}",
        out.doc_covered as f64 / positions
    );
    for (source, label) in LABELS.iter().enumerate() {
        println!("  source {label}:");
        for (slot, &k) in KS.iter().enumerate() {
            let mass = out.mass[source][slot] / positions;
            let recall = out.recall[source][slot] as f64 / positions;
            let norm = if out.norm_tokens[source][slot] > 0 {
                out.norm[source][slot] / out.norm_tokens[source][slot] as f64
            } else {
                f64::NAN
            };
            println!(
                "    K {k:>3}: recall {recall:.4}, m {mass:.4}, log2(1/m) {:.4}, \
                 in-cut r bits {norm:.4}",
                -(mass.max(f64::MIN_POSITIVE)).log2()
            );
        }
    }
    println!("  bigram base (the same top-K read against the depth-1 distribution):");
    for (slot, &k) in KS.iter().enumerate() {
        let mass = out.b1_mass[slot] / positions;
        let recall = out.b1_recall[slot] as f64 / positions;
        println!(
            "    K {k:>3}: recall {recall:.4}, m {mass:.4}, log2(1/m) {:.4}",
            -(mass.max(f64::MIN_POSITIVE)).log2()
        );
    }
    println!("rerank probe wall {:.1}s", started.elapsed().as_secs_f64());
    Ok(())
}

/// One worker's slice of the score ranges. The document bag is the source-3 candidate set: it is
/// the document's own tokens, which is the union the `doc` and `DocOrders` experts can offer
/// because every stored successor is a token the document has already produced. Source 4 adds the
/// global unigram top-K, source 5 the depth-1 (bigram) row's top-K, and source 6 both of those.
///
/// # Complexity
///
/// `O(sampled positions · (vocab · order + bag · PROBE_TOP + PROBE_TOP · K_COUNT))` time and
/// `O(vocab + document)` space. `base` is the number of score tokens before this worker's first
/// range, so a worker samples the same global positions the sequential pass would.
fn probe_chunk(
    kn: &TokenKn,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    stride: usize,
    base: u64,
    uni_top: &[(f64, u32)],
) -> ProbeChunk {
    let vocab = kn.vocab() as usize;
    let mut out = ProbeChunk::default();
    let mut ctx = KnContext::default();
    let mut bag: HashMap<u32, u32> = HashMap::new();
    let mut row = vec![0.0f64; vocab];
    let mut top: Vec<(f64, u32)> = Vec::with_capacity(vocab);
    let mut top1: Vec<(f64, u32)> = Vec::with_capacity(vocab);
    let mut index = base;
    for &(a, b) in ranges {
        let doc = &tokens[a..b];
        ctx.reset();
        bag.clear();
        for &y in doc {
            if index.is_multiple_of(stride as u64) {
                let view = kn.view(&ctx);
                probe_row(kn, &view, &mut row, &mut top, &mut top1);
                out.positions += 1;
                let base_bits = -row[y as usize].max(f64::MIN_POSITIVE).log2();
                out.bits_base += base_bits;
                let doc_covered = bag.contains_key(&y);
                out.doc_covered += u64::from(doc_covered);
                let (prefix, cut_inside) = probe_cuts(&top, y);
                let doc_mass: f64 = bag.keys().map(|&token| row[token as usize]).sum();
                for slot in 0..K_COUNT {
                    out.mass[0][slot] += prefix[slot];
                    out.recall[0][slot] += u64::from(cut_inside[slot]);
                    if cut_inside[slot] {
                        out.norm[0][slot] += base_bits - prefix[slot].log2();
                        out.norm_tokens[0][slot] += 1;
                    }
                }
                // Source 2 adds every document token outside the top-K. A token is outside the
                // cut exactly when its rank is at or past K, so one rank per bag token serves
                // every K.
                let mut outside = [0.0f64; K_COUNT];
                for &token in bag.keys() {
                    let rank = top
                        .iter()
                        .position(|&(_, candidate)| candidate == token)
                        .unwrap_or(usize::MAX);
                    let p = row[token as usize];
                    for (slot, &k) in KS.iter().enumerate() {
                        if rank >= k {
                            outside[slot] += p;
                        }
                    }
                }
                for slot in 0..K_COUNT {
                    let mass = prefix[slot] + outside[slot];
                    let inside = cut_inside[slot] || doc_covered;
                    out.mass[1][slot] += mass;
                    out.recall[1][slot] += u64::from(inside);
                    if inside && mass > 0.0 {
                        out.norm[1][slot] += base_bits - mass.log2();
                        out.norm_tokens[1][slot] += 1;
                    }
                }
                // Source 3: the document bag alone. Its mass does not depend on K.
                for slot in 0..K_COUNT {
                    out.mass[2][slot] += doc_mass;
                    out.recall[2][slot] += u64::from(doc_covered);
                    if doc_covered && doc_mass > 0.0 {
                        out.norm[2][slot] += base_bits - doc_mass.log2();
                        out.norm_tokens[2][slot] += 1;
                    }
                }
                // Source 4: the document bag union the global unigram top-K. The union keeps the
                // bag's mass and adds only the unigram candidates the bag does not already hold.
                for (slot, &k) in KS.iter().enumerate() {
                    let mut mass = doc_mass;
                    let mut inside = doc_covered;
                    for &(_, token) in &uni_top[..k.min(uni_top.len())] {
                        if token == y {
                            inside = true;
                        }
                        if !bag.contains_key(&token) {
                            mass += row[token as usize];
                        }
                    }
                    out.mass[3][slot] += mass;
                    out.recall[3][slot] += u64::from(inside);
                    if inside && mass > 0.0 {
                        out.norm[3][slot] += base_bits - mass.log2();
                        out.norm_tokens[3][slot] += 1;
                    }
                }
                // Source 5: the bigram row's top-K union the document bag. `top1` is the depth-1
                // read, one row per previous token, so a score pass can cache all 151,646 of them.
                let (b1_prefix, b1_inside) = probe_cuts(&top1, y);
                for slot in 0..K_COUNT {
                    out.b1_mass[slot] += b1_prefix[slot];
                    out.b1_recall[slot] += u64::from(b1_inside[slot]);
                }
                let mut b1_p0_prefix = [0.0f64; K_COUNT];
                let mut b1_acc = 0.0f64;
                let mut b1_next = 0usize;
                for (rank, &(_, token)) in top1.iter().enumerate() {
                    b1_acc += row[token as usize];
                    while b1_next < K_COUNT && rank + 1 == KS[b1_next] {
                        b1_p0_prefix[b1_next] = b1_acc;
                        b1_next += 1;
                    }
                }
                for slot in b1_next..K_COUNT {
                    b1_p0_prefix[slot] = b1_acc;
                }
                let mut b1_outside = [0.0f64; K_COUNT];
                for &token in bag.keys() {
                    let rank = top1
                        .iter()
                        .position(|&(_, candidate)| candidate == token)
                        .unwrap_or(usize::MAX);
                    let p = row[token as usize];
                    for (slot, &k) in KS.iter().enumerate() {
                        if rank >= k {
                            b1_outside[slot] += p;
                        }
                    }
                }
                for slot in 0..K_COUNT {
                    let mass = b1_p0_prefix[slot] + b1_outside[slot];
                    let inside = b1_inside[slot] || doc_covered;
                    out.mass[4][slot] += mass;
                    out.recall[4][slot] += u64::from(inside);
                    if inside && mass > 0.0 {
                        out.norm[4][slot] += base_bits - mass.log2();
                        out.norm_tokens[4][slot] += 1;
                    }
                }
                // Source 6: source 5 union the global unigram top-K.
                for (slot, &k) in KS.iter().enumerate() {
                    let mut mass = b1_p0_prefix[slot] + b1_outside[slot];
                    let mut inside = b1_inside[slot] || doc_covered;
                    let b1_kept = k.min(top1.len());
                    for &(_, token) in &uni_top[..k.min(uni_top.len())] {
                        if token == y {
                            inside = true;
                        }
                        if bag.contains_key(&token) {
                            continue;
                        }
                        if top1[..b1_kept]
                            .iter()
                            .any(|&(_, candidate)| candidate == token)
                        {
                            continue;
                        }
                        mass += row[token as usize];
                    }
                    out.mass[5][slot] += mass;
                    out.recall[5][slot] += u64::from(inside);
                    if inside && mass > 0.0 {
                        out.norm[5][slot] += base_bits - mass.log2();
                        out.norm_tokens[5][slot] += 1;
                    }
                }
            }
            ctx.advance(y, kn.order(), kn.vocab());
            let count = bag.entry(y).or_insert(0);
            *count = count.saturating_add(1);
            index += 1;
        }
    }
    out
}

/// The top-K prefix masses of `top` and whether `y` is in each prefix.
///
/// `top` is sorted by base probability, descending, with ties broken by token id. The prefix mass
/// at K is the base mass of the p0 cut; `y` is inside it when its rank is below K.
///
/// # Complexity
///
/// `O(PROBE_TOP)` time and `O(K_COUNT)` space.
fn probe_cuts(top: &[(f64, u32)], y: u32) -> ([f64; K_COUNT], [bool; K_COUNT]) {
    let mut prefix = [0.0f64; K_COUNT];
    let mut inside = [false; K_COUNT];
    let mut acc = 0.0f64;
    let mut next = 0usize;
    for (rank, &(p, token)) in top.iter().enumerate() {
        acc += p;
        // `next` is the first cut with K > rank, so the token is inside every cut from there.
        if token == y {
            for slot in next..K_COUNT {
                inside[slot] = true;
            }
        }
        while next < K_COUNT && rank + 1 == KS[next] {
            prefix[next] = acc;
            next += 1;
        }
    }
    for slot in next..K_COUNT {
        prefix[slot] = acc;
    }
    (prefix, inside)
}

/// The global unigram top-`n` by the fold's base read, sorted descending.
///
/// The empty context reads the continuation unigram, the one row every context backs off to. Its
/// top-K is the only `p0` row the score pass can order without the count tables.
///
/// # Complexity
///
/// `O(vocab · order + vocab)` time and `O(vocab)` space.
fn unigram_top(kn: &TokenKn, n: usize) -> Vec<(f64, u32)> {
    let ctx = KnContext::default();
    let view = kn.view(&ctx);
    let mut top: Vec<(f64, u32)> = (0..kn.vocab())
        .map(|token| (kn.read_view(&view, token).unwrap_or(0.0), token))
        .collect();
    keep_top(&mut top, n);
    top
}

/// Keep the `n` largest entries and sort the survivors descending, ties by token id.
///
/// # Complexity
///
/// `O(len)` expected time and `O(1)` extra space.
fn keep_top(top: &mut Vec<(f64, u32)>, n: usize) {
    if top.len() > n {
        top.select_nth_unstable_by(n, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        top.truncate(n);
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
}

/// Fill `row` with the exact deepest base row and `top` with its `PROBE_TOP` largest entries; fill
/// `top1` with the depth-1 row's largest entries. Both lists are sorted descending.
///
/// # Complexity
///
/// `O(vocab · order)` time and `O(vocab)` space; `row`, `top` and `top1` are reused between
/// positions.
fn probe_row(
    kn: &TokenKn,
    view: &KnView,
    row: &mut [f64],
    top: &mut Vec<(f64, u32)>,
    top1: &mut Vec<(f64, u32)>,
) {
    let depth = view.depth_max();
    top.clear();
    top1.clear();
    for token in 0..row.len() as u32 {
        let (p, p1) = kn
            .reads_view(view, token)
            .map_or((0.0, 0.0), |reads| (reads[depth], reads[1]));
        row[token as usize] = p;
        top.push((p, token));
        top1.push((p1, token));
    }
    keep_top(top, PROBE_TOP);
    keep_top(top1, PROBE_TOP);
}

/// One worker's mixture-mass accumulation.
#[derive(Default, Clone)]
struct MassChunk {
    positions: u64,
    /// The union's size at each K.
    union: [u64; K_COUNT],
    /// The base read's mass on the union at each K.
    mass_p0: [f64; K_COUNT],
    /// The twelve-expert mixture's mass on the union at each K.
    mass_mix: [f64; K_COUNT],
    /// Positions whose observed token is in the union at each K.
    recall: [u64; K_COUNT],
    /// The cut-conditional membership gain `1[y in C] · log2(1/m_C)`, in bits per position.
    gain: [f64; K_COUNT],
}

impl MassChunk {
    fn merge(&mut self, other: &Self) {
        self.positions += other.positions;
        for slot in 0..K_COUNT {
            self.union[slot] += other.union[slot];
            self.mass_p0[slot] += other.mass_p0[slot];
            self.mass_mix[slot] += other.mass_mix[slot];
            self.recall[slot] += other.recall[slot];
            self.gain[slot] += other.gain[slot];
        }
    }
}

/// The mixture-mass probe: the twelve-expert convex base's mass on the buildable cut (source 6:
/// bigram top-K union the document bag union the unigram top-K), its recall, and the membership
/// gain of the cut-conditional read.
///
/// The Step-0 probe measured the mass of `p0`, the KN base expert alone. The reranker sits on the
/// mixture, and the mixture's document experts place mass on the document bag the cut already
/// holds, so the mixture's mass is the number the construction is gated on. The cut-conditional
/// read is the base on the complement and `m_C · r` on the cut; it never pays an outside penalty,
/// so the membership gain `log2(1/m_C)` on in-cut positions is a floor on what the cut can buy
/// before any candidate features move the in-cut ranking.
///
/// # Complexity
///
/// `O(sampled positions · (vocab · order + union · experts))` time and `O(vocab)` space per worker.
#[allow(
    clippy::too_many_arguments,
    reason = "the fold, the val stream, its score split, the expert configuration and the worker \
              count are separate state pieces with no shared owner"
)]
pub(crate) fn rerank_mass(
    kn: &TokenKn,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    decay: &[f64],
    patterns: &[Vec<u8>],
    alpha: f64,
    doc_discount: f64,
    depth_experts: usize,
    weights: &[[f64; MAX_EXPERTS]],
    experts: usize,
    max_positions: usize,
    threads: usize,
) -> Result<(), String> {
    if max_positions == 0 {
        return Err("--rerank-mass must be positive".into());
    }
    if experts != 2 + decay.len() + patterns.len() + depth_experts {
        return Err("--rerank-mass models the twelve-experiment convex control only".into());
    }
    if depth_experts != 2 {
        return Err("--rerank-mass expects exactly two depth experts".into());
    }
    let started = Instant::now();
    let total: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let stride = usize::try_from(total.div_ceil(max_positions as u64).max(1))
        .map_err(|_| "the score half is longer than the probe stride domain")?;
    let sampled = total.div_ceil(stride as u64);
    let uni_top = unigram_top(kn, PROBE_TOP);
    let empty = KnContext::default();
    let empty_view = kn.view(&empty);
    let uni_row: Vec<f64> = (0..kn.vocab())
        .map(|token| kn.read_view(&empty_view, token).unwrap_or(0.0))
        .collect();
    println!(
        "rerank mass: {sampled} of {total} score tokens, stride {stride}, vocab {}, \
         experts {experts}, weights {:?}",
        kn.vocab(),
        &weights[0][..experts]
    );
    let (bounds, bases) = split_ranges(ranges, threads);
    let uni_top = uni_top.as_slice();
    let uni_row = uni_row.as_slice();
    let parts: Vec<MassChunk> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &ranges[pair[0]..pair[1]];
                scope.spawn(move || {
                    mass_chunk(
                        kn,
                        tokens,
                        slice,
                        stride,
                        base,
                        uni_top,
                        uni_row,
                        decay,
                        patterns,
                        alpha,
                        doc_discount,
                        weights,
                        experts,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rerank mass worker"))
            .collect()
    });
    let mut out = MassChunk::default();
    for part in parts {
        out.merge(&part);
    }
    if out.positions == 0 {
        return Err("rerank mass sampled no positions".into());
    }
    let positions = out.positions as f64;
    println!(
        "rerank mass: {}",
        KS.iter()
            .enumerate()
            .map(|(slot, &k)| format!(
                "K {k}: m_mix {:.4}, m_p0 {:.4}, recall {:.4}, gain {:.4} b/B, union {:.1}",
                out.mass_mix[slot] / positions,
                out.mass_p0[slot] / positions,
                out.recall[slot] as f64 / positions,
                out.gain[slot] / positions,
                out.union[slot] as f64 / positions
            ))
            .collect::<Vec<_>>()
            .join("; ")
    );
    println!("rerank mass wall {:.1}s", started.elapsed().as_secs_f64());
    Ok(())
}

/// One worker's stride over the score ranges. Every expert read is the same read the score pass
/// makes at the observed token, evaluated at each candidate in the cut.
#[allow(
    clippy::too_many_arguments,
    reason = "the fold, the stream slice, the sample stride, the unigram tables and the expert \
              configuration are separate state pieces"
)]
fn mass_chunk(
    kn: &TokenKn,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    stride: usize,
    base: u64,
    uni_top: &[(f64, u32)],
    uni_row: &[f64],
    decay: &[f64],
    patterns: &[Vec<u8>],
    alpha: f64,
    doc_discount: f64,
    weights: &[[f64; MAX_EXPERTS]],
    experts: usize,
) -> MassChunk {
    let vocab = kn.vocab() as usize;
    let mut out = MassChunk::default();
    let mut ctx = KnContext::default();
    let mut doc = DocCache::new(0);
    let mut decays: Vec<DecayCache> = decay.iter().map(|&tau| DecayCache::new(tau)).collect();
    let mut orders = DocOrders::new(patterns);
    let mut row = vec![0.0f64; vocab];
    // Depth 0 and the depth-1 row, the two depth experts.
    let mut rows: [Vec<f64>; 2] = [vec![0.0f64; vocab], vec![0.0f64; vocab]];
    let mut top1: Vec<(f64, u32)> = Vec::with_capacity(vocab);
    let mut present: Vec<(u32, usize, bool)> = Vec::with_capacity(PROBE_TOP * 2 + 1024);
    let mut seen: HashMap<u32, usize> = HashMap::new();
    let mut index = base;
    for &(a, b) in ranges {
        let slice = &tokens[a..b];
        ctx.reset();
        doc.reset();
        for cache in &mut decays {
            cache.reset();
        }
        orders.reset();
        for &y in slice {
            if index.is_multiple_of(stride as u64) {
                let view = kn.view(&ctx);
                top1.clear();
                for token in 0..vocab as u32 {
                    let reads = kn
                        .reads_view(&view, token)
                        .expect("token inside the alphabet");
                    let depth = view.depth_max();
                    row[token as usize] = reads[depth];
                    rows[1][token as usize] = reads[1.min(depth)];
                    top1.push((reads[1.min(depth)], token));
                }
                keep_top(&mut top1, PROBE_TOP);
                present.clear();
                seen.clear();
                {
                    let mut add = |token: u32, rank: usize, in_bag: bool| {
                        if let Some(&slot) = seen.get(&token) {
                            present[slot].1 = present[slot].1.min(rank);
                            present[slot].2 |= in_bag;
                        } else {
                            seen.insert(token, present.len());
                            present.push((token, rank, in_bag));
                        }
                    };
                    for (rank, &(_, token)) in top1[..PROBE_TOP.min(top1.len())].iter().enumerate()
                    {
                        add(token, rank, false);
                    }
                    for (token, _) in doc.iter() {
                        add(token, usize::MAX, true);
                    }
                    for (rank, &(_, token)) in
                        uni_top[..PROBE_TOP.min(uni_top.len())].iter().enumerate()
                    {
                        add(token, rank, false);
                    }
                }
                // The mixture's probability at every candidate in the widest union.
                let mut mixv = Vec::with_capacity(present.len());
                for entry in &present {
                    let token = entry.0;
                    let c = token as usize;
                    let p0 = row[c];
                    let mut p = [0.0f64; MAX_EXPERTS];
                    p[0] = p0;
                    p[1] = (f64::from(doc.count(token)) + alpha * p0)
                        / (f64::from(doc.total()) + alpha);
                    for (k, cache) in decays.iter().enumerate() {
                        p[2 + k] = (cache.weight(token) + alpha * p0) / (cache.mass() + alpha);
                    }
                    for k in 0..patterns.len() {
                        let held = f64::from(orders.count(k, token));
                        let total = f64::from(orders.total(k));
                        p[2 + decay.len() + k] = if doc_discount > 0.0 && total > 0.0 {
                            let kept = if held == 0.0 {
                                0.0
                            } else {
                                (held - doc_discount) / total
                            };
                            let backoff = doc_discount * f64::from(orders.types(k)) / total;
                            kept + backoff * p0
                        } else {
                            (held + alpha * p0) / (total + alpha)
                        };
                    }
                    let depth_base = 2 + decay.len() + patterns.len();
                    p[depth_base] = uni_row[c];
                    p[depth_base + 1] = rows[1][c];
                    let mut mix = 0.0f64;
                    for k in 0..experts {
                        mix += weights[0][k] * p[k];
                    }
                    mixv.push(mix);
                }
                let r1 = top1
                    .iter()
                    .position(|&(_, token)| token == y)
                    .unwrap_or(usize::MAX);
                let ru = uni_top
                    .iter()
                    .position(|&(_, token)| token == y)
                    .unwrap_or(usize::MAX);
                let in_bag_y = doc.count(y) > 0;
                out.positions += 1;
                for (slot, &k) in KS.iter().enumerate() {
                    let mut mass_p0 = 0.0f64;
                    let mut mass_mix = 0.0f64;
                    let mut size = 0u64;
                    for (entry, &mix) in present.iter().zip(&mixv) {
                        let in_bag = entry.2;
                        if in_bag || entry.1 < k {
                            mass_p0 += row[entry.0 as usize];
                            mass_mix += mix;
                            size += 1;
                        }
                    }
                    let inside = in_bag_y || r1 < k || ru < k;
                    out.union[slot] += size;
                    out.mass_p0[slot] += mass_p0;
                    out.mass_mix[slot] += mass_mix;
                    out.recall[slot] += u64::from(inside);
                    if inside && mass_mix > 0.0 {
                        out.gain[slot] += -(mass_mix.log2());
                    }
                }
            }
            ctx.advance(y, kn.order(), kn.vocab());
            doc.push(y);
            for cache in &mut decays {
                cache.push(y);
            }
            orders.push(y);
            index += 1;
        }
    }
    out
}

/// The product-form reranker's feature count: the twelve expert logs, one interaction, and the
/// low-rank context score.
const FIT_D: usize = 14;

/// The twelve-expert row at one token under the current document state.
#[allow(clippy::too_many_arguments)]
fn baseline_experts(
    token: u32,
    row: &[f64],
    row1: &[f64],
    uni_row: &[f64],
    doc: &DocCache,
    decays: &[DecayCache],
    orders: &DocOrders,
    patterns: usize,
    alpha: f64,
    doc_discount: f64,
) -> [f64; MAX_EXPERTS] {
    let c = token as usize;
    let p0 = row[c];
    let mut p = [0.0f64; MAX_EXPERTS];
    p[0] = p0;
    p[1] = (f64::from(doc.count(token)) + alpha * p0) / (f64::from(doc.total()) + alpha);
    for (k, cache) in decays.iter().enumerate() {
        p[2 + k] = (cache.weight(token) + alpha * p0) / (cache.mass() + alpha);
    }
    for k in 0..patterns {
        let held = f64::from(orders.count(k, token));
        let total = f64::from(orders.total(k));
        p[2 + decays.len() + k] = if doc_discount > 0.0 && total > 0.0 {
            let kept = if held == 0.0 {
                0.0
            } else {
                (held - doc_discount) / total
            };
            let backoff = doc_discount * f64::from(orders.types(k)) / total;
            kept + backoff * p0
        } else {
            (held + alpha * p0) / (total + alpha)
        };
    }
    let depth_base = 2 + decays.len() + patterns;
    p[depth_base] = uni_row[c];
    p[depth_base + 1] = row1[c];
    p
}

/// The mixture probability of a twelve-expert row.
fn mix_of(p: &[f64; MAX_EXPERTS], weights: &[f64; MAX_EXPERTS], experts: usize) -> f64 {
    (0..experts).map(|k| weights[k] * p[k]).sum()
}

/// The candidate features: the twelve expert logs, `log p0` times the matched depth, and the
/// low-rank context score `u_x · V[y]`.
///
/// Every feature is a function of the context and the candidate token. None reads the observed
/// target beyond naming the candidate, and the depth is the count's own matched-order statistic.
fn candidate_features(p: &[f64; MAX_EXPERTS], depth: f64, low: f64) -> [f64; FIT_D] {
    let mut f = [0.0f64; FIT_D];
    for k in 0..12 {
        f[k] = p[k].max(f64::MIN_POSITIVE).ln();
    }
    f[12] = f[0] * depth;
    f[13] = low;
    f
}

fn dot(a: &[f64; FIT_D], b: &[f64; FIT_D]) -> f64 {
    (0..FIT_D).map(|i| a[i] * b[i]).sum()
}

/// Solve `a x = b` by Gauss-Jordan with partial pivoting.
fn solve(mut a: [[f64; FIT_D]; FIT_D], mut b: [f64; FIT_D]) -> [f64; FIT_D] {
    for i in 0..FIT_D {
        let mut pivot = i;
        for r in (i + 1)..FIT_D {
            if a[r][i].abs() > a[pivot][i].abs() {
                pivot = r;
            }
        }
        a.swap(i, pivot);
        b.swap(i, pivot);
        let d = a[i][i];
        if d.abs() < 1e-12 {
            continue;
        }
        for r in 0..FIT_D {
            if r == i {
                continue;
            }
            let factor = a[r][i] / d;
            for c in i..FIT_D {
                a[r][c] -= factor * a[i][c];
            }
            b[r] -= factor * b[i];
        }
    }
    for i in 0..FIT_D {
        let d = a[i][i];
        b[i] = if d.abs() < 1e-12 { 0.0 } else { b[i] / d };
    }
    b
}

#[derive(Clone)]
struct FitChunk {
    positions: u64,
    in_cut: u64,
    g: [f64; FIT_D],
    h: [[f64; FIT_D]; FIT_D],
    base_bits: f64,
    model_bits: f64,
    /// The sum of the squared per-position gain, for the paired standard error.
    gain_sq: f64,
}

impl FitChunk {
    fn new() -> Self {
        Self {
            positions: 0,
            in_cut: 0,
            g: [0.0; FIT_D],
            h: [[0.0; FIT_D]; FIT_D],
            base_bits: 0.0,
            model_bits: 0.0,
            gain_sq: 0.0,
        }
    }

    fn merge(&mut self, other: &Self) {
        self.positions += other.positions;
        self.in_cut += other.in_cut;
        for i in 0..FIT_D {
            self.g[i] += other.g[i];
            for j in 0..FIT_D {
                self.h[i][j] += other.h[i][j];
            }
        }
        self.base_bits += other.base_bits;
        self.model_bits += other.model_bits;
        self.gain_sq += other.gain_sq;
    }

    fn reset(&mut self) {
        *self = Self::new();
    }
}

/// The product-form reranker: one Newton step on the cut, fitted on the tune half and scored on the
/// score half.
///
/// The read is the product form the corpus proves (`jointCond_eq_viewCond_mul_ratio`,
/// `ratio_mean_one`): the base outside the cut, and `m · q(c) exp(θ·f(c)) / S` on the cut, with
/// `m = sum_C q` and `S = sum_C q exp(θ·f)`. At `θ = 0` it is the base exactly, so the null cost is
/// zero and the measured delta is the within-cut conditional gain. The cut is source 6 of the
/// Step-0 probe at K = 32: the depth-1 top-32, union the document cache, union the unigram top-32.
///
/// # Complexity
///
/// `O(sampled positions · (vocab · order + union · experts²))` time and `O(vocab)` space per worker.
#[allow(
    clippy::too_many_arguments,
    reason = "the fold, the val halves, the expert tables and the sample budget have no shared \
              owner; the two passes share one state shape"
)]
pub(crate) fn rerank_fit(
    kn: &TokenKn,
    low: Option<&LowRank>,
    tokens: &[u32],
    tune_ranges: &[(usize, usize)],
    score_ranges: &[(usize, usize)],
    decay: &[f64],
    patterns: &[Vec<u8>],
    alpha: f64,
    doc_discount: f64,
    depth_experts: usize,
    weights: &[[f64; MAX_EXPERTS]],
    experts: usize,
    sample: usize,
    bytes_per_token: f64,
    threads: usize,
) -> Result<(), String> {
    if sample == 0 {
        return Err("--rerank-fit must be positive".into());
    }
    if !(bytes_per_token.is_finite() && bytes_per_token > 0.0) {
        return Err("--rerank-fit needs a positive bytes-per-token ratio".into());
    }
    if experts != 2 + decay.len() + patterns.len() + depth_experts + usize::from(low.is_some()) {
        return Err("--rerank-fit models the twelve-expert control plus the low-rank slot".into());
    }
    if depth_experts != 2 {
        return Err("--rerank-fit expects exactly two depth experts".into());
    }
    let started = Instant::now();
    let total: u64 = tune_ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let stride = usize::try_from((total / sample as u64).max(1)).unwrap_or(1);
    println!("rerank fit: stride {stride}, target {sample} positions per pass");
    let uni_top = unigram_top(kn, PROBE_TOP);
    let empty = KnContext::default();
    let empty_view = kn.view(&empty);
    let uni_row: Vec<f64> = (0..kn.vocab())
        .map(|token| kn.read_view(&empty_view, token).unwrap_or(0.0))
        .collect();
    let uni_top = uni_top.as_slice();
    let uni_row = uni_row.as_slice();
    let mut theta = [0.0f64; FIT_D];
    let mut fit = FitChunk::new();
    for pass in 0..3 {
        let (bounds, bases) = split_ranges(tune_ranges, threads);
        let parts: Vec<FitChunk> = std::thread::scope(|scope| {
            let handles: Vec<_> = bounds
                .windows(2)
                .zip(&bases)
                .map(|(pair, &base)| {
                    let slice = &tune_ranges[pair[0]..pair[1]];
                    scope.spawn(move || {
                        fit_chunk(
                            kn,
                            low,
                            tokens,
                            slice,
                            stride,
                            base,
                            uni_top,
                            uni_row,
                            decay,
                            patterns,
                            alpha,
                            doc_discount,
                            weights,
                            experts,
                            &theta,
                            false,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("rerank fit worker"))
                .collect()
        });
        fit.reset();
        for part in parts {
            fit.merge(&part);
        }
        if fit.in_cut == 0 {
            return Err("rerank fit sampled no in-cut positions".into());
        }
        let mut h = fit.h;
        let trace: f64 = (0..FIT_D).map(|i| h[i][i]).sum();
        let ridge = 1e-6 * trace.max(1.0);
        for i in 0..FIT_D {
            h[i][i] += ridge;
        }
        let step = solve(h, fit.g);
        let norm: f64 = step.iter().map(|x| x * x).sum::<f64>().sqrt();
        let scale = if norm > 8.0 { 8.0 / norm } else { 1.0 };
        for i in 0..FIT_D {
            theta[i] += scale * step[i];
        }
        println!(
            "rerank fit pass {pass}: {} positions, {} in cut, |step| {:.4}, |theta| {:.4}",
            fit.positions,
            fit.in_cut,
            norm,
            theta.iter().map(|x| x * x).sum::<f64>().sqrt()
        );
        if norm < 1e-6 {
            break;
        }
    }
    let (bounds, bases) = split_ranges(score_ranges, threads);
    let parts: Vec<FitChunk> = std::thread::scope(|scope| {
        let handles: Vec<_> = bounds
            .windows(2)
            .zip(&bases)
            .map(|(pair, &base)| {
                let slice = &score_ranges[pair[0]..pair[1]];
                scope.spawn(move || {
                    fit_chunk(
                        kn,
                        low,
                        tokens,
                        slice,
                        stride,
                        base,
                        uni_top,
                        uni_row,
                        decay,
                        patterns,
                        alpha,
                        doc_discount,
                        weights,
                        experts,
                        &theta,
                        true,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rerank score worker"))
            .collect()
    });
    let mut score = FitChunk::new();
    for part in parts {
        score.merge(&part);
    }
    if score.positions == 0 {
        return Err("rerank fit scored no positions".into());
    }
    let positions = score.positions as f64;
    let base = score.base_bits / positions;
    let gain = (score.base_bits - score.model_bits) / positions;
    let mean_sq = score.gain_sq / positions;
    let var = if score.positions > 1 {
        (mean_sq - gain * gain).max(0.0) * positions / (positions - 1.0)
    } else {
        0.0
    };
    let se = (var / positions).sqrt();
    println!(
        "rerank fit: theta {theta:?}; {} score positions, {} in cut; base {:.4} bits/token \
         ({:.4} b/B), gain {gain:.4} +/- {se:.4} bits/token ({:.4} +/- {:.4} b/B); wall {:.1}s",
        score.positions,
        score.in_cut,
        base,
        base / bytes_per_token,
        gain / bytes_per_token,
        se / bytes_per_token,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// One worker's stride over a half. `scoring` reads the fitted `theta`; otherwise the pass
/// accumulates the logistic gradient and covariance at `theta`.
#[allow(
    clippy::too_many_arguments,
    reason = "the fold, the stream slice, the sample stride, the unigram tables, the expert state \
              and the model parameters are separate state pieces"
)]
fn fit_chunk(
    kn: &TokenKn,
    low: Option<&LowRank>,
    tokens: &[u32],
    ranges: &[(usize, usize)],
    stride: usize,
    base: u64,
    uni_top: &[(f64, u32)],
    uni_row: &[f64],
    decay: &[f64],
    patterns: &[Vec<u8>],
    alpha: f64,
    doc_discount: f64,
    weights: &[[f64; MAX_EXPERTS]],
    experts: usize,
    theta: &[f64; FIT_D],
    scoring: bool,
) -> FitChunk {
    const CUT_K: usize = 32;
    let vocab = kn.vocab() as usize;
    let mut out = FitChunk::new();
    let mut ctx = KnContext::default();
    let mut doc = DocCache::new(0);
    let mut decays: Vec<DecayCache> = decay.iter().map(|&tau| DecayCache::new(tau)).collect();
    let mut orders = DocOrders::new(patterns);
    let mut row = vec![0.0f64; vocab];
    let mut row1 = vec![0.0f64; vocab];
    let mut top1: Vec<(f64, u32)> = Vec::with_capacity(vocab);
    let mut cand: Vec<u32> = Vec::with_capacity(CUT_K * 2 + 1024);
    let mut seen: HashSet<u32> = HashSet::new();
    let mut low_s = vec![0.0f32; low.map_or(0, LowRank::width)];
    let mut index = base;
    for &(a, b) in ranges {
        let slice = &tokens[a..b];
        ctx.reset();
        doc.reset();
        for cache in &mut decays {
            cache.reset();
        }
        orders.reset();
        for (offset, &y) in slice.iter().enumerate() {
            if index.is_multiple_of(stride as u64) {
                // The low-rank feature reads the same causal window every other expert reads.
                let low_ok = match low {
                    Some(model) => {
                        let take = offset.min(model.window());
                        model.context_sum(&slice[offset - take..offset], &mut low_s)
                    }
                    None => false,
                };
                let view = kn.view(&ctx);
                top1.clear();
                for token in 0..vocab as u32 {
                    let reads = kn
                        .reads_view(&view, token)
                        .expect("token inside the alphabet");
                    let depth = view.depth_max();
                    row[token as usize] = reads[depth];
                    row1[token as usize] = reads[1.min(depth)];
                    top1.push((reads[1.min(depth)], token));
                }
                keep_top(&mut top1, PROBE_TOP);
                cand.clear();
                seen.clear();
                for &(_, token) in &top1[..CUT_K.min(top1.len())] {
                    if seen.insert(token) {
                        cand.push(token);
                    }
                }
                for (token, _) in doc.iter() {
                    if seen.insert(token) {
                        cand.push(token);
                    }
                }
                for &(_, token) in &uni_top[..CUT_K.min(uni_top.len())] {
                    if seen.insert(token) {
                        cand.push(token);
                    }
                }
                let depth = view.depth_max() as f64 / kn.order() as f64;
                let mut m = 0.0f64;
                let mut s0 = [0.0f64; FIT_D];
                let mut s2 = [[0.0f64; FIT_D]; FIT_D];
                let mut sexp = 0.0f64;
                for &token in &cand {
                    let p = baseline_experts(
                        token,
                        &row,
                        &row1,
                        uni_row,
                        &doc,
                        &decays,
                        &orders,
                        patterns.len(),
                        alpha,
                        doc_discount,
                    );
                    let mix = mix_of(&p, &weights[0], experts);
                    let low_c = low
                        .filter(|_| low_ok)
                        .and_then(|model| model.context_score(&low_s, token))
                        .unwrap_or(0.0);
                    let f = candidate_features(&p, depth, low_c);
                    m += mix;
                    let w = mix * dot(theta, &f).clamp(-30.0, 30.0).exp();
                    sexp += w;
                    for i in 0..FIT_D {
                        s0[i] += w * f[i];
                        for j in 0..FIT_D {
                            s2[i][j] += w * f[i] * f[j];
                        }
                    }
                }
                let p_y = baseline_experts(
                    y,
                    &row,
                    &row1,
                    uni_row,
                    &doc,
                    &decays,
                    &orders,
                    patterns.len(),
                    alpha,
                    doc_discount,
                );
                let mix_y = mix_of(&p_y, &weights[0], experts);
                let base_bits = -mix_y.max(f64::MIN_POSITIVE).log2();
                out.positions += 1;
                out.base_bits += base_bits;
                let inside = seen.contains(&y) && m > 0.0;
                if inside {
                    out.in_cut += 1;
                    let low_y = low
                        .filter(|_| low_ok)
                        .and_then(|model| model.context_score(&low_s, y))
                        .unwrap_or(0.0);
                    let f_y = candidate_features(&p_y, depth, low_y);
                    if scoring {
                        let gain = (dot(theta, &f_y) + m.ln() - sexp.ln()) / std::f64::consts::LN_2;
                        out.model_bits += base_bits - gain;
                        out.gain_sq += gain * gain;
                    } else {
                        let inv = 1.0 / sexp;
                        let mut ef = [0.0f64; FIT_D];
                        for i in 0..FIT_D {
                            ef[i] = s0[i] * inv;
                            out.g[i] += f_y[i] - ef[i];
                        }
                        for i in 0..FIT_D {
                            for j in 0..FIT_D {
                                out.h[i][j] += s2[i][j] * inv - ef[i] * ef[j];
                            }
                        }
                    }
                } else {
                    out.model_bits += base_bits;
                }
            }
            ctx.advance(y, kn.order(), kn.vocab());
            doc.push(y);
            for cache in &mut decays {
                cache.push(y);
            }
            orders.push(y);
            index += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `PROBE_TOP` descending probabilities with token id equal to rank.
    fn row() -> Vec<(f64, u32)> {
        (0..PROBE_TOP)
            .map(|rank| (1.0 - rank as f64 * 1e-4, rank as u32))
            .collect()
    }

    /// A token is inside every cut whose K exceeds its rank, and no other.
    ///
    /// This is the boundary the first probe got wrong: rank 31 is the 32nd token, so it is inside
    /// `K = 32`; rank 32 is the first token outside it.
    #[test]
    fn the_cut_membership_is_the_k_prefix() {
        let top = row();
        let prefix_at = |k: usize| top[..k].iter().map(|&(p, _)| p).sum::<f64>();

        let (prefix, inside) = probe_cuts(&top, 0);
        assert!(inside.iter().all(|&held| held));
        for (slot, &k) in KS.iter().enumerate() {
            assert!((prefix[slot] - prefix_at(k)).abs() < 1e-9, "K {k}");
        }

        let (_, inside) = probe_cuts(&top, 31);
        assert_eq!(inside, [false, false, true, true, true, true]);
        let (_, inside) = probe_cuts(&top, 32);
        assert_eq!(inside, [false, false, false, true, true, true]);
        let (_, inside) = probe_cuts(&top, 7);
        assert_eq!(inside, [true, true, true, true, true, true]);

        let (prefix, inside) = probe_cuts(&top, PROBE_TOP as u32 + 1);
        assert!(!inside.iter().any(|&held| held));
        assert!((prefix[K_COUNT - 1] - prefix_at(PROBE_TOP)).abs() < 1e-9);

        let (prefix, _) = probe_cuts(&[], 0);
        assert!(prefix.iter().all(|&p| p == 0.0));
    }
}
