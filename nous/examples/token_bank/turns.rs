//! Turn table, generation types, retrieval index and text helpers.

use crate::*;

/// The longest turn key: a question n-gram. Longer keys are more specific, so the read prefers
/// the longest key whose value lane outweighs its complement.
pub(crate) const TURN_KEY_MAX: usize = 8;
/// Longest answer span copied from one indexed turn.
pub(crate) const TURN_SPAN_MAX: usize = 32;

/// One indexed turn's cell: the value count and one exemplar answer span.
#[derive(Clone, Copy)]
pub(crate) struct TurnCell {
    /// Turns whose answer starts with this cell's first token.
    pub(crate) value: u32,
    /// Turns whose answer is the stored span exactly. A cell whose stored span is not a strict
    /// majority of `value` cannot supply a span: two questions that share a prefix ("Who painted
    /// the ...") but ask about different objects both start their answer with " The".
    pub(crate) span_value: u32,
    pub(crate) offset: u32,
    pub(crate) len: u16,
}

/// A turn-scoped key/value table, read on the hyperbolic face `R[e]/(e² − 1)`.
///
/// Each cell is an element in channel coordinates, `x = u·e₊ + l·e₋`, where `u` is the number of
/// fitted turns whose question contains the key and whose answer starts with the cell's first
/// token, and `l` is the number that start elsewhere. A cell stores one span; it fires only when
/// that span is a strict majority of `u`, so a shared prefix with different answer spans declines
/// instead of copying the first span inserted. The channels are the idempotents
/// `e± = (1 ± e)/2`; the norm form is `x·x̄ = u·l`.
///
/// The read is the channel ratio
///
/// ```text
/// r(k, v) = log2((u + 1/2) / (l + 1/2))
/// ```
///
/// `u = l` is the scalar axis `b = 0`: the two lanes carry equal mass and the read is zero. A key
/// followed by everything falls below it (`u < l`, negative). The zero divisors `u = 0` and `l = 0`
/// are the extremes: no value evidence, or unanimous evidence.
///
/// Selection is the idempotent `e₊`: the winning cell keeps its span and every other candidate is
/// zeroed, rather than down-weighted in a convex mixture.
pub(crate) struct TurnTable {
    /// Key hash to the number of indexed turns whose question contains it.
    pub(crate) keys: HashMap<u64, u32>,
    /// Key hash to its cells, one per answer first token. The row is what the read visits, so a
    /// query costs O(keys in the query + their successors), not O(all cells).
    pub(crate) cells: HashMap<u64, Vec<(u32, TurnCell)>>,
    /// Exemplar answer spans, addressed by [`TurnCell::offset`].
    pub(crate) answers: Vec<u32>,
}

/// The winning cell of one turn read, with the common-key control.
pub(crate) struct TurnProbe {
    pub(crate) key: Vec<u32>,
    pub(crate) first: u32,
    pub(crate) value: u32,
    pub(crate) lower: u32,
    pub(crate) log_odds: f64,
    pub(crate) span: Vec<u32>,
    /// The most common single-token key in the query and its best read: the light-cone control.
    pub(crate) common_key: Vec<u32>,
    pub(crate) common_log_odds: f64,
}

/// One generation attempt: tokens, bits per mixture token, the worst distribution-sum error, the
/// first-step top list, the attention trace, the turn read, the abstain decision and the
/// provenance of the answer (`span`, `tool`, `count` or `unknown`).
pub(crate) type GenRun = (
    Vec<u32>,
    f64,
    f64,
    Vec<(u32, f64)>,
    Vec<Option<(u32, f64, u32, f64, f64, f64)>>,
    Option<TurnProbe>,
    Option<(f64, f64)>,
    &'static str,
);

/// Fraction of 3-grams in an attempt that repeat an earlier 3-gram. A count model's raw likelihood
/// rewards a loop: the best-of-8 run at temperature 0.7 selected a 3-gram loop at 1.220 bits and
/// lost a diverse 4.272-bit run. The penalty is 4 bits per unit, above that measured 3.05-bit gap.
pub(crate) fn repeated_three(tokens: &[u32]) -> f64 {
    if tokens.len() < 4 {
        return 0.0;
    }
    let mut seen = HashSet::with_capacity(tokens.len());
    let mut repeats = 0usize;
    for window in tokens.windows(3) {
        if !seen.insert(ngram_hash(window)) {
            repeats += 1;
        }
    }
    repeats as f64 / (tokens.len() - 2) as f64
}

/// A hashed bag-of-tokens sketch per fit document.
///
/// The retrieval read is the count analogue of a nearest-paragraph lookup: sketch the prompt,
/// score every document by cosine over the sketch, and count the story part of the top `k`
/// documents. No embedding and no gradient step; the sketch is 128 u16 buckets per document.
pub(crate) struct RetrievalIndex {
    pub(crate) buckets: usize,
    pub(crate) sketches: Vec<u16>,
    pub(crate) norms: Vec<f32>,
    /// Token offset of the story start within each document: the token after `Assistant:`.
    /// Positional reads align the retrieved stories on this offset.
    pub(crate) story: Vec<u32>,
    /// Rare-cue postings. The hashed sketch treats every content token alike and collides in 128
    /// buckets; an inverted index over rare tokens keeps `Pikachu` a stronger cue than `night`.
    pub(crate) sparse: Option<SparseIndex>,
}

/// An inverted index over the rare content tokens of each document's prompt prefix.
///
/// A token that appears in more than a quarter of the documents is not a cue: it neither
/// identifies a situation nor survives the collision budget. The score is the IDF-weighted
/// cosine of binary document vectors, so a shared rare token dominates a shared common one.
pub(crate) struct SparseIndex {
    pub(crate) postings: std::collections::HashMap<u32, Vec<u32>>,
    pub(crate) norms: Vec<f32>,
}

impl SparseIndex {
    fn fit(stream: &[u32], ranges: &[(usize, usize)], content: &[bool], max_df: usize) -> Self {
        let mut postings: std::collections::HashMap<u32, Vec<u32>> =
            std::collections::HashMap::new();
        for (doc, &(start, end)) in ranges.iter().enumerate() {
            let stop = (start + RetrievalIndex::PROMPT_SKETCH).min(end);
            let mut seen: Vec<u32> = stream[start..stop]
                .iter()
                .copied()
                .filter(|&token| content[token as usize])
                .collect();
            seen.sort_unstable();
            seen.dedup();
            for token in seen {
                postings
                    .entry(token)
                    .or_default()
                    .push(u32::try_from(doc).unwrap_or(u32::MAX));
            }
        }
        postings.retain(|_, docs| docs.len() <= max_df);
        let n = ranges.len() as f64;
        let mut energy = vec![0.0f64; ranges.len()];
        for docs in postings.values() {
            let df = docs.len() as f64;
            let idf = ((n + 1.0) / (df + 1.0)).ln() + 1.0;
            for &doc in docs {
                if let Some(slot) = energy.get_mut(doc as usize) {
                    *slot += idf * idf;
                }
            }
        }
        Self {
            postings,
            norms: energy
                .into_iter()
                .map(|value| value.sqrt() as f32)
                .collect(),
        }
    }

    fn top_k(&self, prompt: &[u32], content: &[bool], k: usize) -> Vec<usize> {
        let mut query: Vec<u32> = prompt
            .iter()
            .take(RetrievalIndex::PROMPT_SKETCH)
            .copied()
            .filter(|&token| content[token as usize])
            .collect();
        query.sort_unstable();
        query.dedup();
        let n = self.norms.len() as f64;
        let mut scores = vec![0.0f64; self.norms.len()];
        let mut query_energy = 0.0f64;
        for token in query {
            let Some(docs) = self.postings.get(&token) else {
                continue;
            };
            let df = docs.len() as f64;
            let idf = ((n + 1.0) / (df + 1.0)).ln() + 1.0;
            query_energy += idf * idf;
            for &doc in docs {
                if let Some(slot) = scores.get_mut(doc as usize) {
                    *slot += idf * idf;
                }
            }
        }
        let query_norm = query_energy.sqrt().max(1e-9);
        let mut ranked: Vec<(f64, usize)> = scores
            .into_iter()
            .enumerate()
            .map(|(doc, score)| {
                let norm = f64::from(self.norms[doc]).max(1e-9);
                (score / (query_norm * norm), doc)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        ranked.into_iter().take(k).map(|(_, doc)| doc).collect()
    }
}

/// Offset of the first story token after the `Assistant:` marker in each document.
///
/// The corpus is `User: {prompt}\n\nAssistant: {story}`. The marker is found from token bytes,
/// so a tokenizer that splits `Assistant` or carries the colon in its own token still lands on
/// the token after the colon. A document with no marker keeps offset zero and is skipped by the
/// positional read, because its story start is unknown.
pub(crate) fn story_starts(
    stream: &[u32],
    ranges: &[(usize, usize)],
    token_bytes: &[Vec<u8>],
) -> Vec<u32> {
    ranges
        .iter()
        .map(|&(start, end)| {
            let doc = &stream[start..end];
            for colon in 0..doc.len() {
                let bytes = &token_bytes[doc[colon] as usize];
                if !bytes.contains(&b':') {
                    continue;
                }
                if marker_start(doc, colon, token_bytes, b"Assistant").is_some() {
                    return u32::try_from(colon + 1).unwrap_or(u32::MAX);
                }
            }
            0
        })
        .collect()
}

pub(crate) fn sketch_bucket(token: u32, mask: usize) -> usize {
    (token.wrapping_mul(0x9E37_79B9) >> 7) as usize & mask
}

/// A token is rare when the fit unigram gives it less than `1/per` mass. The retrieval sketch
/// uses 1/1000 and the ledger's entity heads use 1/200, which admits common nouns (`man`,
/// `world`, `year`) that the sketch drops.
pub(crate) fn rare_mask(freq: &[u64], fit_tokens: u64, per: u64) -> Vec<bool> {
    freq.iter()
        .map(|&count| count.saturating_mul(per) < fit_tokens)
        .collect()
}

/// Build the retrieval index and report the memory it holds. The caller checks the weights; this
/// is only called when retrieval is enabled, and it owns the story offsets it reads.
pub(crate) fn build_retrieval(
    stream: &[u32],
    ranges: &[(usize, usize)],
    buckets: usize,
    content: &[bool],
    story_offsets: Vec<u32>,
    sparse: bool,
) -> RetrievalIndex {
    let story_found = story_offsets.iter().filter(|&&offset| offset > 0).count();
    let index = RetrievalIndex::fit(stream, ranges, buckets, content, story_offsets, sparse);
    let bytes = if sparse {
        0
    } else {
        ranges.len() * buckets * std::mem::size_of::<u16>()
    };
    println!(
        "retrieval: {} docs, {}, {:.1} MB, {} content tokens, {} story starts",
        ranges.len(),
        if sparse {
            "rare-cue postings".to_string()
        } else {
            format!("{buckets} buckets")
        },
        bytes as f64 / (1024.0 * 1024.0),
        content.iter().filter(|&&is| is).count(),
        story_found
    );
    index
}

impl RetrievalIndex {
    /// The prompt prefix of a document: the first `PROMPT_SKETCH` tokens.
    pub(crate) const PROMPT_SKETCH: usize = 64;

    pub(crate) fn fit(
        stream: &[u32],
        ranges: &[(usize, usize)],
        buckets: usize,
        content: &[bool],
        story: Vec<u32>,
        sparse: bool,
    ) -> Self {
        let sparse = if sparse {
            Some(SparseIndex::fit(stream, ranges, content, ranges.len() / 4))
        } else {
            None
        };
        let mut sketches = if sparse.is_some() {
            Vec::new()
        } else {
            vec![0u16; ranges.len() * buckets]
        };
        let mut norms = vec![0f32; ranges.len()];
        if sparse.is_none() {
            let mask = buckets - 1;
            for (index, &(start, end)) in ranges.iter().enumerate() {
                let stop = (start + Self::PROMPT_SKETCH).min(end);
                let base = index * buckets;
                for &token in &stream[start..stop] {
                    if !content[token as usize] {
                        continue;
                    }
                    let slot = &mut sketches[base + sketch_bucket(token, mask)];
                    *slot = slot.saturating_add(1);
                }
                let sum: f64 = sketches[base..base + buckets]
                    .iter()
                    .map(|&count| f64::from(count) * f64::from(count))
                    .sum();
                norms[index] = sum.sqrt() as f32;
            }
        }
        Self {
            buckets,
            sketches,
            norms,
            story,
            sparse,
        }
    }

    pub(crate) fn top_k(&self, prompt: &[u32], content: &[bool], k: usize) -> Vec<usize> {
        if let Some(sparse) = self.sparse.as_ref() {
            return sparse.top_k(prompt, content, k);
        }
        let mask = self.buckets - 1;
        let mut query = vec![0u16; self.buckets];
        for &token in prompt.iter().take(Self::PROMPT_SKETCH) {
            if !content[token as usize] {
                continue;
            }
            let bucket = sketch_bucket(token, mask);
            query[bucket] = query[bucket].saturating_add(1);
        }
        let qnorm: f64 = query
            .iter()
            .map(|&count| f64::from(count) * f64::from(count))
            .sum::<f64>()
            .sqrt()
            .max(1e-9);
        let mut scores: Vec<(f64, usize)> = (0..self.norms.len())
            .map(|index| {
                let base = index * self.buckets;
                let dot: f64 = (0..self.buckets)
                    .map(|bucket| {
                        f64::from(query[bucket]) * f64::from(self.sketches[base + bucket])
                    })
                    .sum();
                let denom = qnorm * f64::from(self.norms[index]).max(1e-9);
                (dot / denom, index)
            })
            .collect();
        scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scores.into_iter().take(k).map(|(_, index)| index).collect()
    }

    /// Token counts over the story part of the top `k` documents.
    pub(crate) fn counts(
        &self,
        stream: &[u32],
        ranges: &[(usize, usize)],
        prompt: &[u32],
        content: &[bool],
        k: usize,
        vocab: u32,
    ) -> (Vec<u32>, f64) {
        let mut counts = vec![0u32; vocab as usize];
        let mut total = 0u64;
        for index in self.top_k(prompt, content, k) {
            let (start, end) = ranges[index];
            let from = (start + Self::PROMPT_SKETCH).min(end);
            for &token in &stream[from..end] {
                // Only content tokens enter the expert. Function words stay with the fitted
                // mixture, so retrieval adds topic without rewriting the syntax distribution.
                if !content[token as usize] {
                    continue;
                }
                counts[token as usize] = counts[token as usize].saturating_add(1);
                total += 1;
            }
        }
        (counts, total as f64)
    }

    /// Counts tokens in a window around one story offset in the retrieved documents.
    ///
    /// `counts` is reused across decoding steps and `touched` lists the slots the previous call
    /// wrote, so a step clears only the tokens it read instead of the whole vocabulary. A document
    /// whose story is shorter than `position` is skipped, as is one with no `Assistant:` marker.
    #[allow(
        clippy::too_many_arguments,
        reason = "the index, the document table, the stream and the reusable buffers are the read's \
                  inputs; folding them into a struct would not change the read"
    )]
    pub(crate) fn position_counts_into(
        &self,
        docs: &[usize],
        ranges: &[(usize, usize)],
        stream: &[u32],
        position: usize,
        window: usize,
        counts: &mut [u32],
        touched: &mut Vec<u32>,
    ) -> f64 {
        for &token in touched.iter() {
            counts[token as usize] = 0;
        }
        touched.clear();
        let mut total = 0u64;
        for &index in docs {
            let Some(&offset) = self.story.get(index) else {
                continue;
            };
            if offset == 0 {
                continue;
            }
            let (start, end) = ranges[index];
            let base = start + offset as usize;
            let at = base + position;
            if at >= end {
                continue;
            }
            let lo = at.saturating_sub(window).max(base);
            let hi = (at + window + 1).min(end);
            for &token in &stream[lo..hi] {
                if token == u32::MAX {
                    continue;
                }
                let slot = &mut counts[token as usize];
                if *slot == 0 {
                    touched.push(token);
                }
                *slot = slot.saturating_add(1);
                total += 1;
            }
        }
        total as f64
    }
}

/// One JSON string literal. The prompt-file output is read by the metrics harness, so a quote or
/// newline in the generated prose must not truncate the record.
pub(crate) fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if (ch as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", ch as u32);
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Rank a generation attempt. An exact span wins; a sampled continuation beats a refusal; among
/// sampled continuations the lower penalised bits win. The rank is lexicographic.
pub(crate) fn gen_rank(run: &GenRun) -> (u8, f64) {
    if run.5.as_ref().is_some_and(|probe| !probe.span.is_empty()) {
        (0, 0.0)
    } else if run.6.is_some() {
        (2, 0.0)
    } else {
        (1, run.1 + 4.0 * repeated_three(&run.0))
    }
}

/// FNV-1a over a token n-gram, with the length mixed in so `["a", "b"]` and `["a b"]` differ.
pub(crate) fn ngram_hash(tokens: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ tokens.len() as u64;
    for &token in tokens {
        for byte in token.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// The first token of the marker that ends at `colon`: the shortest suffix of tokens whose bytes
/// up to the last `:` spell `needle`. Handles a marker split over several tokens (`Ass` `istant`
/// `:`) and one that carries its own colon.
pub(crate) fn marker_start(
    doc: &[u32],
    colon: usize,
    token_bytes: &[Vec<u8>],
    needle: &[u8],
) -> Option<usize> {
    for start in (colon.saturating_sub(5)..=colon).rev() {
        let mut buf = Vec::new();
        for &token in &doc[start..=colon] {
            buf.extend_from_slice(&token_bytes[token as usize]);
        }
        let Some(cut) = buf.iter().rposition(|&byte| byte == b':') else {
            continue;
        };
        if buf[..cut].ends_with(needle) {
            return Some(start);
        }
    }
    None
}

/// Strip whitespace-only tokens from both ends.
pub(crate) fn trim_tokens<'a>(tokens: &'a [u32], token_bytes: &[Vec<u8>]) -> &'a [u32] {
    let blank = |token: u32| {
        token_bytes[token as usize]
            .iter()
            .all(u8::is_ascii_whitespace)
    };
    let mut start = 0usize;
    let mut end = tokens.len();
    while start < end && blank(tokens[start]) {
        start += 1;
    }
    while end > start && blank(tokens[end - 1]) {
        end -= 1;
    }
    &tokens[start..end]
}

/// The question the prompt asks: the text from the last `User:` marker to the `Assistant:` cue, or
/// the prompt tail when the prompt has no turn markers. The cue is excluded: it is the read
/// position, not part of the key.
pub(crate) fn last_question<'a>(doc: &'a [u32], token_bytes: &[Vec<u8>]) -> &'a [u32] {
    let mut answer_start = doc.len();
    for t in (0..doc.len()).rev() {
        if token_bytes[doc[t] as usize].contains(&b':') {
            if let Some(start) = marker_start(doc, t, token_bytes, b"Assistant") {
                answer_start = start;
                break;
            }
        }
    }
    for t in (0..answer_start).rev() {
        if token_bytes[doc[t] as usize].contains(&b':')
            && marker_start(doc, t, token_bytes, b"User").is_some()
        {
            return trim_tokens(&doc[t + 1..answer_start], token_bytes);
        }
    }
    let tail = &doc[doc.len().saturating_sub(24)..];
    trim_tokens(tail, token_bytes)
}

/// Visit corpus sentences that contain the question's trailing key.
///
/// The scan starts from the question's tail and shortens it to [`REL_KEY_MIN`] tokens, then walks
/// the fit ranges for an exact token match. A hit is widened to its sentence, must carry a cue after
/// the key and must not be a question. `visit` returns `true` to stop; the return value says whether
/// the scan stopped early.
///
/// # Complexity
///
/// `O(widths · corpus tokens)` time, one pass per key width, and `O(sentence)` space.
pub(crate) fn scan_corpus_sentences(
    fit: &[u32],
    ranges: &[(usize, usize)],
    question: &[u32],
    token_bytes: &[Vec<u8>],
    stop: &[bool],
    cue: &[bool],
    mut visit: impl FnMut(&[u32]) -> bool,
) -> bool {
    let mut end = question.len();
    while end > 0
        && !token_bytes[question[end - 1] as usize]
            .iter()
            .any(u8::is_ascii_alphanumeric)
    {
        end -= 1;
    }
    let question = &question[..end];
    if question.len() < 3 {
        return false;
    }
    for width in (3..=question.len().min(8)).rev() {
        let key = &question[question.len() - width..];
        for &(start, stop_at) in ranges {
            let doc = &fit[start..stop_at];
            let Some(last) = doc.len().checked_sub(width) else {
                continue;
            };
            for hit in 0..=last {
                if &doc[hit..hit + width] != key {
                    continue;
                }
                let mut sentence_start = hit;
                while sentence_start > 0 && !stop[doc[sentence_start - 1] as usize] {
                    sentence_start -= 1;
                }
                let mut sentence_end = hit + width;
                while sentence_end < doc.len() && !stop[doc[sentence_end] as usize] {
                    sentence_end += 1;
                }
                if sentence_end < doc.len() {
                    sentence_end += 1;
                }
                if !doc[hit + width..sentence_end]
                    .iter()
                    .any(|&token| cue[token as usize])
                {
                    continue;
                }
                if doc[sentence_start..sentence_end]
                    .iter()
                    .any(|&token| token_bytes[token as usize].contains(&b'?'))
                {
                    continue;
                }
                while sentence_start < hit
                    && token_bytes[doc[sentence_start] as usize].contains(&b':')
                {
                    sentence_start += 1;
                }
                if sentence_end - sentence_start <= 64 && visit(&doc[sentence_start..sentence_end])
                {
                    return true;
                }
            }
        }
    }
    false
}

/// The sentence around the first corpus occurrence of the question's longest content key.
///
/// Stage 4 of the cascade: a question the turn table declines may still have a declarative
/// sentence in the fit corpus. The key is the longest suffix of `question` (3..=8 tokens, trailing
/// punctuation trimmed) that occurs in `ranges`; the returned span is the sentence containing the
/// first qualifying occurrence, clipped to 64 tokens. The caller copies it and stops, so the
/// answer is a cited span rather than a sampled continuation.
///
/// A hit counts only when a copula cue follows the key inside the sentence. Otherwise a question
/// such as "When was Kyoto the capital of Japan?" matches the key "capital of Japan" and the read
/// returns a question as its answer; the cue is what makes the sentence declarative. A leading
/// chat marker (`User:`, `Assistant:`) is skipped so the copy starts at the answer.
///
/// # Complexity
///
/// `O(widths · corpus tokens)` time and `O(sentence)` space; this is the first-hit wrapper around
/// [`scan_corpus_sentences`].
pub(crate) fn corpus_sentence(
    fit: &[u32],
    ranges: &[(usize, usize)],
    question: &[u32],
    token_bytes: &[Vec<u8>],
    stop: &[bool],
    cue: &[bool],
) -> Option<Vec<u32>> {
    let mut found = None;
    scan_corpus_sentences(fit, ranges, question, token_bytes, stop, cue, |sentence| {
        found = Some(sentence.to_vec());
        true
    });
    found
}

/// Whether the prompt ends at an `Assistant:` cue, so the next token is an answer.
pub(crate) fn answer_cue_at_end(doc: &[u32], token_bytes: &[Vec<u8>]) -> bool {
    for t in (0..doc.len()).rev() {
        let bytes = &token_bytes[doc[t] as usize];
        if bytes.contains(&b':') {
            return marker_start(doc, t, token_bytes, b"Assistant").is_some();
        }
        if !bytes.iter().all(u8::is_ascii_whitespace) {
            return false;
        }
    }
    false
}

/// One parsed `User:`/`Assistant:` turn, as token ranges into its document.
#[derive(Clone)]
pub(crate) struct DocTurn {
    /// The question, trimmed of whitespace-only tokens on both ends.
    pub(crate) question: Range<usize>,
    /// The answer capped at [`TURN_SPAN_MAX`], including the newline that ends the line when one
    /// falls inside the cap: the span a fit cell can store.
    pub(crate) answer: Range<usize>,
    /// The answer's first line, uncapped. A probe span that equals this copied the whole line.
    pub(crate) full: Range<usize>,
}

/// The bounds of `tokens` with whitespace-only tokens trimmed from both ends.
pub(crate) fn trim_bounds(tokens: &[u32], token_bytes: &[Vec<u8>]) -> Range<usize> {
    let blank = |token: u32| {
        token_bytes[token as usize]
            .iter()
            .all(u8::is_ascii_whitespace)
    };
    let mut start = 0usize;
    let mut end = tokens.len();
    while start < end && blank(tokens[start]) {
        start += 1;
    }
    while end > start && blank(tokens[end - 1]) {
        end -= 1;
    }
    start..end
}

/// The UTF-8 text of a token span, with undecodable bytes replaced.
pub(crate) fn tokens_text(tokens: &[u32], token_bytes: &[Vec<u8>]) -> String {
    let bytes: Vec<u8> = tokens
        .iter()
        .flat_map(|&token| token_bytes[token as usize].iter().copied())
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The first non-whitespace token at or after `start`, below `end`.
pub(crate) fn trim_start_bound(
    tokens: &[u32],
    start: usize,
    end: usize,
    token_bytes: &[Vec<u8>],
) -> usize {
    let mut start = start;
    while start < end
        && token_bytes[tokens[start] as usize]
            .iter()
            .all(u8::is_ascii_whitespace)
    {
        start += 1;
    }
    start
}

/// Parse every `User:`/`Assistant:` turn in `doc`.
///
/// The scan and the answer cap are the fit's: `TurnTable::fit` indexes the turns this returns, so
/// an audit over other documents measures the table's read at the same boundary it was fitted at.
pub(crate) fn doc_turns(doc: &[u32], token_bytes: &[Vec<u8>]) -> Vec<DocTurn> {
    let mut out = Vec::new();
    let mut t = 0usize;
    while t + 1 < doc.len() {
        let colon = t + 1;
        if !token_bytes[doc[colon] as usize].contains(&b':') {
            t += 1;
            continue;
        }
        let Some(marker) = marker_start(doc, colon, token_bytes, b"Assistant") else {
            t += 1;
            continue;
        };
        let question_start = (0..marker).rev().find(|&back| {
            token_bytes[doc[back] as usize].contains(&b':')
                && marker_start(doc, back, token_bytes, b"User").is_some()
        });
        let Some(question_start) = question_start else {
            t = colon + 1;
            continue;
        };
        let question = trim_bounds(&doc[question_start + 1..marker], token_bytes);
        let question = (question_start + 1 + question.start)..(question_start + 1 + question.end);
        let answer_start = colon + 1;
        let mut answer_end = answer_start;
        while answer_end < doc.len()
            && answer_end - answer_start < TURN_SPAN_MAX
            && !token_bytes[doc[answer_end] as usize].contains(&b'\n')
        {
            answer_end += 1;
        }
        // Keep the newline that ends the answer, so a copied span ends its line.
        if answer_end < doc.len() && token_bytes[doc[answer_end] as usize].contains(&b'\n') {
            answer_end += 1;
        }
        let full_end = {
            let mut end = answer_start;
            while end < doc.len() && !token_bytes[doc[end] as usize].contains(&b'\n') {
                end += 1;
            }
            if end < doc.len() {
                end += 1;
            }
            end
        };
        let trimmed = trim_start_bound(doc, answer_start, answer_end, token_bytes);
        let answer = trimmed..answer_end;
        let next = answer_end.max(colon + 1);
        if question.is_empty() || answer.is_empty() {
            t = colon + 1;
            continue;
        }
        out.push(DocTurn {
            question,
            answer: answer.clone(),
            // The full line shares the trimmed answer start and runs to its newline, uncapped.
            full: answer.start..full_end.max(answer.end),
        });
        t = next;
    }
    out
}

impl TurnTable {
    /// Index every `User:`/`Assistant:` turn: the question n-grams and the answer span that
    /// followed.
    pub(crate) fn fit(docs: &[&[u32]], token_bytes: &[Vec<u8>]) -> Self {
        let mut keys: HashMap<u64, u32> = HashMap::new();
        let mut cells: HashMap<u64, Vec<(u32, TurnCell)>> = HashMap::new();
        let mut answers: Vec<u32> = Vec::new();
        let mut grams: Vec<u64> = Vec::new();
        let mut turns = 0u64;
        for &doc in docs {
            for turn in doc_turns(doc, token_bytes) {
                let question = &doc[turn.question];
                let answer = &doc[turn.answer];
                turns += 1;
                grams.clear();
                for width in 1..=TURN_KEY_MAX {
                    for window in question.windows(width) {
                        grams.push(ngram_hash(window));
                    }
                }
                grams.sort_unstable();
                grams.dedup();
                for &key in &grams {
                    *keys.entry(key).or_insert(0) += 1;
                }
                let first = answer[0];
                // One arena copy per turn: every cell of this turn points at the same span.
                let offset = answers.len() as u32;
                answers.extend_from_slice(answer);
                for &key in &grams {
                    let row = cells.entry(key).or_default();
                    if let Some((_, cell)) = row.iter_mut().find(|(seen, _)| *seen == first) {
                        cell.value += 1;
                        let stored = &answers
                            [cell.offset as usize..cell.offset as usize + cell.len as usize];
                        if stored == answer {
                            cell.span_value += 1;
                        }
                    } else {
                        row.push((
                            first,
                            TurnCell {
                                value: 1,
                                span_value: 1,
                                offset,
                                len: answer.len() as u16,
                            },
                        ));
                    }
                }
            }
        }
        let cell_count: usize = cells.values().map(Vec::len).sum();
        println!(
            "turn table: {turns} turns, {} keys, {cell_count} cells, {} answer tokens",
            keys.len(),
            answers.len()
        );
        Self {
            keys,
            cells,
            answers,
        }
    }

    /// Read the table at a question. Returns the projected cell when its log-odds crosses the
    /// scalar axis, plus the most common single-token key as the control.
    pub(crate) fn read(&self, question: &[u32]) -> Option<TurnProbe> {
        if question.is_empty() {
            return None;
        }
        // key -> (width, start), so the winning key can be spelled back from the question.
        let mut query: HashMap<u64, (usize, usize)> = HashMap::new();
        for width in 1..=TURN_KEY_MAX {
            for (start, window) in question.windows(width).enumerate() {
                query.entry(ngram_hash(window)).or_insert((width, start));
            }
        }
        let mut best: Option<(f64, usize, u32, u64, u32, TurnCell, u32)> = None;
        let mut per_key: HashMap<u64, (u32, f64)> = HashMap::new();
        // Visit only the rows the question hashes to. Scanning `self.cells` makes every query
        // O(all cells); the row is the successor set of one key.
        for (&key, &(width, _)) in &query {
            let Some(row) = self.cells.get(&key) else {
                continue;
            };
            let total = self.keys.get(&key).copied().unwrap_or(0);
            if total == 0 {
                continue;
            }
            for &(first, cell) in row {
                if cell.value > total {
                    continue;
                }
                // The stored span answers this key only when it is a strict majority of the
                // answers that start with the same token. A tie means the key does not identify
                // the object the question asks about, so the cell declines.
                if cell.span_value * 2 <= cell.value {
                    continue;
                }
                let lower = total - cell.value;
                let log_odds = ((f64::from(cell.value) + 0.5) / (f64::from(lower) + 0.5)).log2();
                let entry = per_key.entry(key).or_insert((total, f64::NEG_INFINITY));
                if log_odds > entry.1 {
                    entry.1 = log_odds;
                }
                // A single occurrence is a pointer only when the key is the whole question: a
                // partial match that fired once says nothing about the answer to this question,
                // and admitting it is how a history sentence answers a capital question.
                let whole = width == question.len();
                if log_odds <= 0.0 || (cell.value < 2 && !(whole && lower == 0)) {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((best_odds, best_width, best_first, _, _, _, _)) => {
                        let order = log_odds.total_cmp(&best_odds);
                        width > best_width
                            || (width == best_width
                                && (order == std::cmp::Ordering::Greater
                                    || (order == std::cmp::Ordering::Equal && first < best_first)))
                    }
                };
                if better {
                    best = Some((log_odds, width, first, key, total, cell, lower));
                }
            }
        }
        let common = query
            .iter()
            .filter(|(_, &(width, _))| width == 1)
            .filter_map(|(&key, _)| {
                per_key
                    .get(&key)
                    .map(|&(total, log_odds)| (key, total, log_odds))
            })
            .max_by_key(|&(_, total, _)| total);
        let (log_odds, width, first, key, _total, cell, lower) = best?;
        let (_, start) = query[&key];
        let key_tokens = question[start..start + width].to_vec();
        let span_start = cell.offset as usize;
        let span = self.answers[span_start..span_start + cell.len as usize].to_vec();
        let (common_key, common_log_odds) = match common {
            Some((key, _, log_odds)) => {
                let (width, start) = query[&key];
                (question[start..start + width].to_vec(), log_odds)
            }
            None => (Vec::new(), f64::NEG_INFINITY),
        };
        Some(TurnProbe {
            key: key_tokens,
            first,
            value: cell.value,
            lower,
            log_odds,
            span,
            common_key,
            common_log_odds,
        })
    }
}

/// One cell of the held-out audit: the counts behind the fired, first-token and exact-span rates.
#[derive(Clone, Copy, Default)]
pub(crate) struct TurnStat {
    pub(crate) fired: u64,
    pub(crate) first: u64,
    pub(crate) exact: u64,
    pub(crate) full: u64,
    pub(crate) prefix: u64,
    pub(crate) wrong: u64,
}

impl TurnStat {
    /// Score one fired read against the held-out turn.
    pub(crate) fn add(&mut self, probe: &TurnProbe, answer: &[u32], full: &[u32]) {
        self.fired += 1;
        if probe.first == answer[0] {
            self.first += 1;
        } else {
            self.wrong += 1;
        }
        if probe.span == answer {
            self.exact += 1;
        }
        if probe.span == full {
            self.full += 1;
        }
        if full.starts_with(&probe.span) {
            self.prefix += 1;
        }
    }
}

/// The Wilson score interval for `successes` out of `n` at 95%.
pub(crate) fn wilson(successes: u64, n: u64) -> (f64, f64) {
    const Z: f64 = 1.959_963_984_540_054;
    if n == 0 {
        return (0.0, 1.0);
    }
    let n = n as f64;
    let p = successes as f64 / n;
    let z2 = Z * Z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = Z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt() / denom;
    ((center - half).max(0.0), (center + half).min(1.0))
}

/// Whether a rate clears the 0.90 gate: fail, undecided when the interval straddles it, pass.
pub(crate) fn rate_gate(successes: u64, n: u64) -> &'static str {
    if n == 0 {
        return "fail (no fires)";
    }
    let (low, _) = wilson(successes, n);
    if successes as f64 * 10.0 < n as f64 * 9.0 {
        "fail"
    } else if low <= 0.90 {
        "undecided"
    } else {
        "pass"
    }
}

/// Print one audit row with its Wilson interval.
pub(crate) fn turn_row(label: &str, stat: TurnStat) {
    if stat.fired == 0 {
        println!("  {label:>5}: fired 0");
        return;
    }
    let (fl, fh) = wilson(stat.first, stat.fired);
    let (el, eh) = wilson(stat.exact, stat.fired);
    println!(
        "  {label:>5}: fired {:>5}  first {:.3} [{:.3},{:.3}]  exact {:.3} [{:.3},{:.3}] \
         full {:>4}  prefix {:>4}  wrong {:>4}",
        stat.fired,
        stat.first as f64 / stat.fired as f64,
        fl,
        fh,
        stat.exact as f64 / stat.fired as f64,
        el,
        eh,
        stat.full,
        stat.prefix,
        stat.wrong
    );
}

/// The value-lane bucket of a fired cell: 1, 2, 3-4, 5+.
pub(crate) fn lane_bucket(value: u32) -> usize {
    match value {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        _ => 3,
    }
}

/// The fit/val token streams and byte table shared by the held-out audits.
pub(crate) struct EvalStreams {
    pub(crate) token_bytes: Vec<Vec<u8>>,
    pub(crate) fit: Vec<u32>,
    pub(crate) val: Vec<u32>,
    pub(crate) fit_ranges: Vec<(usize, usize)>,
    pub(crate) val_ranges: Vec<(usize, usize)>,
}

/// Load two token streams, decode every id to bytes, and split both into documents.
pub(crate) fn load_eval_streams(
    fit_path: &str,
    val_path: &str,
    tokenizer: &str,
) -> Result<EvalStreams, Box<dyn Error>> {
    let bpe = Bpe::from_tokenizer_json(tokenizer)?;
    let fit = read_u32s(fit_path)?;
    let val = read_u32s(val_path)?;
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
    let mut token_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab as usize);
    for id in 0..vocab {
        token_bytes.push(bpe.decode_bytes(&[id])?);
    }
    let fit_ranges = doc_ranges(&fit);
    let val_ranges = doc_ranges(&val);
    Ok(EvalStreams {
        token_bytes,
        fit,
        val,
        fit_ranges,
        val_ranges,
    })
}

/// The held-out turn-table audit: fit on `--fit`, read every turn in `--val`.
///
/// The table answers only when a key's span is a strict majority of its answer lane, so the audit
/// measures both whether the read fires and whether the copied span is the held-out answer. The
/// two gates are precision (`first/fired`) and exact span (`exact/fired`), each at least 0.90 with
/// a Wilson interval; a point estimate at or above 0.90 whose interval contains it is undecided.
///
/// # Complexity
///
/// The fit is `O(fit turns · question width²)` hashing; the audit is one `TurnTable::read` per val
/// turn, `O(keys in the question + successors)` expected, and `O(val turns)` space for the timings.
pub(crate) fn eval_turns(args: &[String]) -> Result<(), Box<dyn Error>> {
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
    if fit_path.is_empty() || val_path.is_empty() || tokenizer.is_empty() {
        return Err("eval-turns needs --fit, --val and --tokenizer".into());
    }
    let streams = load_eval_streams(&fit_path, &val_path, &tokenizer)?;
    let EvalStreams {
        token_bytes,
        fit,
        val,
        fit_ranges,
        val_ranges,
    } = streams;
    let fit_docs: Vec<&[u32]> = fit_ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let val_docs: Vec<&[u32]> = val_ranges.iter().map(|&(a, b)| &val[a..b]).collect();
    let started = Instant::now();
    let table = TurnTable::fit(&fit_docs, &token_bytes);
    println!(
        "turn table fit {:.1}s on {} fit docs",
        started.elapsed().as_secs_f64(),
        fit_docs.len()
    );

    let mut total = TurnStat::default();
    let mut by_width = [TurnStat::default(); TURN_KEY_MAX + 1];
    let mut by_lane = [TurnStat::default(); 4];
    let mut turns = 0u64;
    let mut malformed = 0u64;
    let mut reads_ns: Vec<u64> = Vec::with_capacity(val_docs.len());
    for &doc in &val_docs {
        let parsed = doc_turns(doc, &token_bytes);
        if parsed.is_empty() {
            malformed += 1;
            continue;
        }
        for turn in parsed {
            let question = &doc[turn.question];
            let answer = &doc[turn.answer];
            let full = &doc[turn.full];
            let read_started = Instant::now();
            let probe = table.read(question);
            reads_ns.push(read_started.elapsed().as_nanos() as u64);
            turns += 1;
            if let Some(probe) = probe {
                total.add(&probe, answer, full);
                by_width[probe.key.len()].add(&probe, answer, full);
                by_lane[lane_bucket(probe.value)].add(&probe, answer, full);
            }
        }
    }
    if turns == 0 {
        return Err("the val stream has no User:/Assistant: turn".into());
    }
    let fire_rate = total.fired as f64 / turns as f64;
    let (fire_low, fire_high) = wilson(total.fired, turns);
    println!(
        "turn eval: fit {} docs, val {turns} turns in {} docs ({malformed} malformed)",
        fit_docs.len(),
        val_docs.len()
    );
    println!(
        "fired {} / {turns} = {:.4} [{:.4},{:.4}], abstain {}",
        total.fired,
        fire_rate,
        fire_low,
        fire_high,
        turns - total.fired
    );
    turn_row("all", total);
    println!(
        "precision gate >= 0.90: {}; exact gate >= 0.90: {}",
        rate_gate(total.first, total.fired),
        rate_gate(total.exact, total.fired)
    );
    println!("by key width:");
    for width in 1..=TURN_KEY_MAX {
        turn_row(&width.to_string(), by_width[width]);
    }
    println!("by u:");
    for (bucket, label) in ["1", "2", "3-4", "5+"].iter().enumerate() {
        turn_row(label, by_lane[bucket]);
    }
    reads_ns.sort_unstable();
    let mean_ns = reads_ns.iter().sum::<u64>() as f64 / reads_ns.len() as f64;
    let p50 = reads_ns[reads_ns.len() / 2] as f64 / 1e3;
    let p95 = reads_ns[reads_ns.len() * 95 / 100] as f64 / 1e3;
    println!(
        "read: mean {:.1} us, p50 {p50:.1} us, p95 {p95:.1} us, {:.0} attempts/s",
        mean_ns / 1e3,
        1e9 / mean_ns
    );
    Ok(())
}
