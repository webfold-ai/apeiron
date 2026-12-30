//! Prompt-selected story plans: a retrieved story opening followed by a cursor.
//!
//! The exact table and the suffix read condition on the last few tokens, so at the `Assistant:`
//! boundary every prompt shares one row and the continuation is generic. This module supplies the
//! missing prompt-level state: the openings of the training stories whose prompts are nearest to
//! this one, with a cursor per story. At each token the expert puts its mass on the stories' next
//! tokens, weighted by retrieval rank; a story whose next token is not sampled re-syncs on the last
//! four output tokens, and a story that cannot re-sync is dropped from the mixture.
//!
//! The expert is a proper distribution: `(held + alpha * base) / (mass + alpha)`, where `held` is
//! the rank weight of the plans whose cursor points at the token and `mass` is the live weight.
//! When every plan is dropped the expert is the base distribution, so it cannot contribute a
//! token the base rules out.
//!
//! # Complexity
//!
//! `fit` is `O(k * span)` time and space for `k` retrieved stories and a plan span of `span`
//! tokens. `prob` is `O(k)` time; `observe` is `O(k * span * 4)` time and `O(1)` space, one call
//! per generated token.

use crate::*;

/// True when the token's bytes spell a determiner.
///
/// # Complexity
///
/// `O(word)` time and `O(1)` space.
pub(crate) fn determiner_bytes(bytes: &[u8]) -> bool {
    let word = bytes.strip_prefix(b" ").unwrap_or(bytes);
    let lower = word.to_ascii_lowercase();
    matches!(
        lower.as_slice(),
        b"a" | b"an"
            | b"the"
            | b"this"
            | b"that"
            | b"these"
            | b"those"
            | b"my"
            | b"your"
            | b"his"
            | b"her"
            | b"its"
            | b"our"
            | b"their"
            | b"some"
            | b"any"
            | b"every"
            | b"no"
            | b"another"
            | b"each"
    )
}

/// Words whose written period is part of the word, not a sentence end. Titles, name suffixes and
/// the geographic abbreviations the corpus writes with a period; `U.S.` and `J.` are read
/// structurally in [`abbreviation_stem`], so they are not listed. Reference and company
/// abbreviations (`etc`, `inc`, `co`) are omitted: they end sentences too often to refuse the
/// boundary.
const ABBREVIATIONS: &[&[u8]] = &[
    b"mr", b"mrs", b"ms", b"dr", b"prof", b"st", b"jr", b"sr", b"rev", b"hon", b"gen", b"col",
    b"capt", b"lt", b"sgt", b"fr", b"mt", b"ave", b"blvd", b"rd", b"pres", b"supt", b"cmdr",
    b"adm", b"maj", b"pvt", b"messrs", b"mme", b"mlle",
];

/// True when the stem before a written period is an abbreviation: a title from the fixed list, a
/// dotted initialism (`U.S`, `Ph.D`, `e.g`) or a single capital initial (`J`).
///
/// # Complexity
///
/// `O(word · abbreviations)` time and `O(word)` space.
fn abbreviation_stem(stem: &[u8]) -> bool {
    let start = stem
        .iter()
        .rposition(|byte| byte.is_ascii_whitespace() || matches!(byte, b'"' | b'\'' | b'('))
        .map_or(0, |at| at + 1);
    let word = &stem[start..];
    if word.is_empty() {
        return false;
    }
    if word.iter().any(u8::is_ascii_alphabetic) && word.contains(&b'.') {
        // A dotted initialism: the period before the last one is inside the word.
        return true;
    }
    if word.len() == 1 {
        // A single capital initial (`J. Smith`); a lowercase one-letter word before a period is
        // written to end a sentence, not to abbreviate.
        return word[0].is_ascii_uppercase();
    }
    ABBREVIATIONS
        .iter()
        .any(|abbreviation| abbreviation.eq_ignore_ascii_case(word))
}

/// True when the token's bytes end with the period of an abbreviation, reading the word before
/// the period. The tokenizer writes many abbreviations as `Mrs` + `.`, so the period alone is not
/// enough to decide.
///
/// # Complexity
///
/// `O(word · abbreviations)` time and `O(word)` space.
fn abbreviation_bytes(bytes: &[u8]) -> bool {
    let mut end = bytes.len();
    while end > 0
        && (bytes[end - 1].is_ascii_whitespace() || matches!(bytes[end - 1], b'"' | b'\'' | b')'))
    {
        end -= 1;
    }
    if end == 0 || bytes[end - 1] != b'.' {
        return false;
    }
    abbreviation_stem(&bytes[..end - 1])
}

/// True when the token at `at` is a period piece that belongs to the word before it: `Mrs` then
/// `.`. The tokenizer splits this form, so a sentence test over one token cannot see it.
///
/// # Complexity
///
/// `O(word · abbreviations)` time and `O(word)` space.
fn abbreviation_period(tokens: &[u32], at: usize, token_bytes: &[Vec<u8>]) -> bool {
    let bytes = |token: u32| {
        token_bytes
            .get(token as usize)
            .map_or([].as_slice(), Vec::as_slice)
    };
    let Some(&token) = tokens.get(at) else {
        return false;
    };
    let raw = bytes(token);
    // Only a bare period can belong to the previous word; `!` and `?` always end a sentence.
    if !raw
        .iter()
        .all(|byte| byte.is_ascii_whitespace() || matches!(byte, b'.' | b'"' | b'\'' | b')'))
    {
        return false;
    }
    let Some(&previous) = at.checked_sub(1).and_then(|at| tokens.get(at)) else {
        return false;
    };
    let mut joined = bytes(previous).to_vec();
    joined.push(b'.');
    abbreviation_bytes(&joined)
}

/// True when the token at `at` ends a sentence. An abbreviation's period is not a sentence end
/// even when the tokenizer writes it as its own piece.
///
/// # Complexity
///
/// `O(word · abbreviations)` time and `O(word)` space.
fn sentence_end_at(tokens: &[u32], at: usize, token_bytes: &[Vec<u8>]) -> bool {
    let bytes = |token: u32| {
        token_bytes
            .get(token as usize)
            .map_or([].as_slice(), Vec::as_slice)
    };
    let Some(&token) = tokens.get(at) else {
        return false;
    };
    ends_sentence(bytes(token)) && !abbreviation_period(tokens, at, token_bytes)
}

/// True when the token's bytes end a sentence. An abbreviation's period is part of the word
/// (`Mr.`, `Mrs.`, `Dr.`, `St.`), so it is not a sentence end.
///
/// # Complexity
///
/// `O(word · abbreviations)` time and `O(1)` space.
pub(crate) fn ends_sentence(bytes: &[u8]) -> bool {
    if abbreviation_bytes(bytes) {
        return false;
    }
    bytes
        .iter()
        .rev()
        .find(|byte| !byte.is_ascii_whitespace() && **byte != b'"' && **byte != b'\'')
        .is_some_and(|byte| matches!(byte, b'.' | b'!' | b'?' | b'\n'))
}

/// True when the token's bytes end a clause: a comma, semicolon or colon that is not a sentence
/// end. A clause boundary is where the plan starts its next predicate, so it is the other place
/// the opener may inject the plan's words.
///
/// # Complexity
///
/// `O(word)` time and `O(1)` space.
pub(crate) fn ends_clause(bytes: &[u8]) -> bool {
    if ends_sentence(bytes) {
        return false;
    }
    bytes
        .iter()
        .rev()
        .find(|byte| !byte.is_ascii_whitespace() && **byte != b'"' && **byte != b'\'')
        .is_some_and(|byte| matches!(byte, b',' | b';' | b':'))
}

/// The index of the token that closes the clause starting at `from`.
///
/// # Complexity
///
/// `O(sentence)` time and `O(1)` space.
fn clause_end(sentence: &[u32], from: usize, token_bytes: &[Vec<u8>]) -> usize {
    let bytes = |token: u32| {
        token_bytes
            .get(token as usize)
            .map_or([].as_slice(), Vec::as_slice)
    };
    (from..sentence.len())
        .find(|&at| ends_clause(bytes(sentence[at])) || sentence_end_at(sentence, at, token_bytes))
        .unwrap_or(sentence.len().saturating_sub(1))
}

/// The word starting at `at`, as its tokenizer pieces. A word starts at a token that begins with
/// a space (or the plan start) and ends before the next token that begins with a space.
///
/// # Complexity
///
/// `O(word)` time and space.
fn word_at(tokens: &[u32], at: usize, token_bytes: &[Vec<u8>]) -> Vec<u32> {
    let bytes = |token: u32| {
        token_bytes
            .get(token as usize)
            .map_or([].as_slice(), Vec::as_slice)
    };
    if at >= tokens.len() || !bytes(tokens[at]).starts_with(b" ") && at > 0 {
        return Vec::new();
    }
    let mut word = vec![tokens[at]];
    let mut j = at + 1;
    while j < tokens.len() {
        let next = bytes(tokens[j]);
        if next.starts_with(b" ") || next.is_empty() || !next[0].is_ascii_alphabetic() {
            break;
        }
        word.push(tokens[j]);
        j += 1;
    }
    word
}

/// True when the token's bytes spell a word that starts with a letter and is long enough to carry
/// content.
///
/// # Complexity
///
/// `O(word)` time and `O(1)` space.
fn content_like(bytes: &[u8]) -> bool {
    let word = bytes.strip_prefix(b" ").unwrap_or(bytes);
    word.len() >= 3 && word.first().is_some_and(u8::is_ascii_alphabetic)
}

/// True when the token is open-class enough to be a bag target: a word of at least three bytes
/// that is not a function word. The rarity mask is a retrieval filter and misses common verbs.
///
/// # Complexity
///
/// `O(word)` time and `O(1)` space.
pub(crate) fn bag_content(bytes: &[u8]) -> bool {
    content_like(bytes) && !crate::relation::function_word(bytes)
}

/// The word a token writes, without its leading whitespace.
///
/// # Complexity
///
/// `O(word)` time and `O(1)` space.
fn token_word(token: u32, token_bytes: &[Vec<u8>]) -> &[u8] {
    let raw = token_bytes
        .get(token as usize)
        .map_or([].as_slice(), Vec::as_slice);
    let first = raw
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .unwrap_or(raw.len());
    &raw[first..]
}

/// Split a token's bytes into the words `plan_copy.py` counts. A word starts at an ASCII letter
/// and continues over letters, `'`, `-` and the UTF-8 right single quote; the result is
/// lowercased. Punctuation writes no word and so does not break a run.
///
/// # Complexity
///
/// `O(bytes)` time and `O(words · bytes)` space for the returned words.
pub(crate) fn token_words(bytes: &[u8]) -> Vec<Vec<u8>> {
    // The tokenizer splits a contraction into stem + suffix (`won` + `'t`). `plan_copy.py`'s
    // word regex counts the contraction once, so the suffix piece writes no word; the stem
    // carries it on both the plan and the output side.
    let first = bytes.iter().position(|byte| !byte.is_ascii_whitespace());
    if let Some(first) = first {
        let rest = &bytes[first..];
        let apostrophe = rest.first() == Some(&b'\'')
            || (rest.first() == Some(&0xE2)
                && rest.get(1) == Some(&0x80)
                && rest.get(2) == Some(&0x99));
        if apostrophe && rest.iter().skip(1).any(u8::is_ascii_alphabetic) {
            return Vec::new();
        }
    }
    let mut words = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        if !bytes[at].is_ascii_alphabetic() {
            at += 1;
            continue;
        }
        let start = at;
        at += 1;
        while at < bytes.len() {
            let byte = bytes[at];
            if byte.is_ascii_alphabetic() || byte == b'\'' || byte == b'-' {
                at += 1;
            } else if byte == 0xE2
                && bytes.get(at + 1) == Some(&0x80)
                && bytes.get(at + 2) == Some(&0x99)
            {
                at += 3;
            } else {
                break;
            }
        }
        let mut word = bytes[start..at].to_vec();
        word.make_ascii_lowercase();
        words.push(word);
    }
    words
}

/// The number of words a piece writes that are not function words.
///
/// # Complexity
///
/// `O(piece · word · abbreviations)` time and `O(word)` space.
fn open_words(piece: &[u32], token_bytes: &[Vec<u8>]) -> usize {
    piece
        .iter()
        .filter_map(|&token| token_bytes.get(token as usize))
        .flat_map(|bytes| token_words(bytes))
        .filter(|word| !crate::relation::function_word(word))
        .count()
}

/// True when a forced piece is a clause the plan can hand over at a boundary.
///
/// The invariant is over the text the piece writes, not its token count: a piece that reaches its
/// clause end must write at least two words that are not function words. One open-class word is a
/// bare noun phrase (`Powers.`, `The world`) or a bare predicate; forcing it leaves the row to
/// invent the rest of the clause around a fragment that is already closed. A piece cut before its
/// clause end is a prefix the row completes, so the size test applies to complete pieces only.
///
/// # Complexity
///
/// `O(piece · word · abbreviations)` time and `O(word)` space.
fn piece_is_clause(piece: &[u32], complete: bool, token_bytes: &[Vec<u8>]) -> bool {
    !complete || open_words(piece, token_bytes) >= 2
}

/// True when a piece can follow a comma, semicolon or colon: its first word is lowercase or a
/// coordinating conjunction, not a capitalized sentence opening. `I` and its contractions are
/// capitalized in every position, so they are admitted with the coordinators.
///
/// # Complexity
///
/// `O(piece · word)` time and `O(word)` space.
fn clause_case_ok(piece: &[u32], token_bytes: &[Vec<u8>]) -> bool {
    let bytes = |token: u32| {
        token_bytes
            .get(token as usize)
            .map_or([].as_slice(), Vec::as_slice)
    };
    let Some(first) = piece
        .iter()
        .find_map(|&token| bytes(token).iter().copied().find(u8::is_ascii_alphabetic))
    else {
        return false;
    };
    if first.is_ascii_lowercase() {
        return true;
    }
    // The word is capitalized. A coordinator may open a clause, and `I` is not a sentence
    // opening: the case carries no boundary information for either.
    let word = piece
        .iter()
        .find_map(|&token| token_words(bytes(token)).into_iter().next());
    word.is_some_and(|word| {
        matches!(
            word.as_slice(),
            b"and" | b"but" | b"or" | b"nor" | b"for" | b"so" | b"yet"
        ) || matches!(word.as_slice(), b"i" | b"i'm" | b"i've" | b"i'll" | b"i'd")
    })
}

/// True when any word of the token equals one of `words`. The block scan does not allocate per
/// token.
///
/// # Complexity
///
/// `O(bytes + words · word)` time and `O(1)` space.
pub(crate) fn token_has_word(bytes: &[u8], words: &[Vec<u8>]) -> bool {
    // A contraction suffix is part of the previous token's word; it is never a block target.
    let first = bytes.iter().position(|byte| !byte.is_ascii_whitespace());
    if let Some(first) = first {
        let rest = &bytes[first..];
        let apostrophe = rest.first() == Some(&b'\'')
            || (rest.first() == Some(&0xE2)
                && rest.get(1) == Some(&0x80)
                && rest.get(2) == Some(&0x99));
        if apostrophe && rest.iter().skip(1).any(u8::is_ascii_alphabetic) {
            return false;
        }
    }
    let mut at = 0usize;
    while at < bytes.len() {
        if !bytes[at].is_ascii_alphabetic() {
            at += 1;
            continue;
        }
        let start = at;
        at += 1;
        while at < bytes.len() {
            let byte = bytes[at];
            if byte.is_ascii_alphabetic() || byte == b'\'' || byte == b'-' {
                at += 1;
            } else if byte == 0xE2
                && bytes.get(at + 1) == Some(&0x80)
                && bytes.get(at + 2) == Some(&0x99)
            {
                at += 3;
            } else {
                break;
            }
        }
        let word = &bytes[start..at];
        if words
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(word))
        {
            return true;
        }
    }
    false
}

/// True when the token sequence writes a chat-role marker. The tokenizer splits `Assistant`
/// into `Ass` + `istant`, so a plan opening can carry the marker as two forced pieces.
///
/// # Complexity
///
/// `O(tokens · word)` time and `O(1)` space.
fn role_marker(tokens: &[u32], token_bytes: &[Vec<u8>]) -> bool {
    let mut previous: Option<&[u8]> = None;
    for &token in tokens {
        let raw = token_bytes
            .get(token as usize)
            .map_or([].as_slice(), Vec::as_slice);
        let word = token_word(token, token_bytes);
        if previous.is_some_and(|last| last.ends_with(b"\n"))
            && matches!(
                word,
                b"Ass" | b"Assistant" | b"Assistant:" | b"User" | b"User:"
            )
        {
            return true;
        }
        let previous_word = previous.map_or([].as_slice(), |last| {
            last.iter()
                .position(|byte| !byte.is_ascii_whitespace())
                .map_or([].as_slice(), |first| &last[first..])
        });
        if previous_word == b"Ass" && word == b"istant" {
            return true;
        }
        // The line-start test reads the raw token: a newline-only piece strips to an empty word.
        previous = Some(raw);
    }
    false
}

/// Consecutive misses a plan survives before it is dropped. Eight is longer than a local clause
/// the base may insert and shorter than a topic change.
pub(crate) const STORY_STALL: usize = 8;

/// Tokens a live clause bag may wait for its head before the content gate releases. The forced
/// opening pieces and the row's function words both count; a clause that cannot reach its word
/// falls back to the row rather than trapping the decoder.
pub(crate) const BAG_STALL: usize = 12;

/// One retrieved story opening and the cursor that follows it.
pub(crate) struct StoryPlan {
    pub(crate) tokens: Vec<u32>,
    pub(crate) pos: usize,
    pub(crate) weight: f64,
    pub(crate) alive: bool,
    /// Consecutive tokens the plan did not predict and could not re-sync on. A bounded stall
    /// lets the base insert a local word without discarding the story backbone.
    pub(crate) miss: usize,
    /// The next token the noun-slot read may inject, `0..=tokens.len()`.
    pub(crate) content_pos: usize,
}

/// One clause of a retrieved plan: a token span ending at a punctuation token.
///
/// Clauses are the stitch's unit. A clause is a local syntactic span the corpus wrote as one
/// piece, so emitting it verbatim is grammatical; stitches between clauses are where the exact
/// row chooses.
pub(crate) struct StitchClause {
    pub(crate) plan: usize,
    pub(crate) tokens: Vec<u32>,
}

/// The prompt-selected plans, in retrieval-rank order.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct StoryRead {
    pub(crate) plans: Vec<StoryPlan>,
    pub(crate) mass: f64,
    /// The content tilt's strength. Zero is the cursor expert; positive switches the expert to
    /// the exact row reweighted toward the plans' upcoming content.
    pub(crate) beta: f64,
    /// Tokens of plan content the tilt reads ahead of the schedule position.
    pub(crate) window: usize,
    /// Inject one plan content word at a determiner slot, where the exact row expects a noun.
    pub(crate) slot: bool,
    /// Emit retrieved clauses stitched at punctuation boundaries, gated by the exact row.
    pub(crate) stitch: bool,
    /// The clause pool, in retrieval-rank then stream order.
    pub(crate) clauses: Vec<StitchClause>,
    pub(crate) used: Vec<bool>,
    pub(crate) current: Option<usize>,
    pub(crate) pos: usize,
    pub(crate) last_plan: usize,
    pub(crate) run_words: usize,
    /// Noun-phrase heads of each plan, in plan order: `(plan, word tokens)`.
    pub(crate) anchors: Vec<(usize, Vec<u32>)>,
    /// The next anchor the noun-slot read may inject.
    pub(crate) anchor_pos: usize,
    /// The word tokens of the anchor being injected and the next one to force.
    pub(crate) active: Vec<u32>,
    pub(crate) active_at: usize,
    /// Switch the expert to the noun-slot anchor read.
    pub(crate) anchor: bool,
    /// Sentence openers of each plan, in plan order.
    pub(crate) openers: Vec<SentenceOpen>,
    /// The next sentence opener the read may force.
    pub(crate) opener_pos: usize,
    /// True when the last observed token ends a clause (a comma, semicolon or colon), so the
    /// next opener is a clause piece and not a sentence opening.
    pub(crate) boundary_clause: bool,
    /// True when the last observed token is the period of an abbreviation (`Mrs.`). The caller's
    /// single-token sentence test cannot see the word before the period, so the plan refuses the
    /// boundary itself.
    pub(crate) boundary_abbreviation: bool,
    /// Content tokens of the plan clause whose opening is being written; the row tilts toward
    /// them after the forced opening.
    pub(crate) sentence_bag: Vec<u32>,
    /// Tokens written while the bag's head was live and not consumed.
    pub(crate) bag_stall: usize,
    /// The plan's punctuation at the end of the clause the bag belongs to. Once the bag is
    /// consumed, the row is pulled to this token so the clause ends where the plan's ends.
    pub(crate) close: Option<u32>,
    /// Longest verbatim run allowed against the first plan; zero disables the cap. At the cap the
    /// opener skips its next piece and the lead/close stop, so the arm cannot become copy.
    pub(crate) run_cap: usize,
    /// The longest verbatim word run ending at the last written token, against the first plan.
    /// This is the statistic `plan_copy.py` reports; `run_row[j]` is the run length ending at
    /// plan word `j`, so the cap cannot undercount a clause that repeats an earlier word.
    pub(crate) run: usize,
    pub(crate) run_row: Vec<usize>,
    /// The first plan's word sequence, punctuation removed: `(token, lowercased word)`.
    pub(crate) run_plan: Vec<(u32, Vec<u8>)>,
    /// Switch the expert to the plan sentence-opener read.
    pub(crate) opener: bool,
    /// Walk every `len`-token piece of a plan sentence, not only its opening.
    pub(crate) opener_chunks: bool,
    /// Force the plan's next clause opening at every output clause boundary, not only at a
    /// sentence boundary.
    pub(crate) clause_openers: bool,
    /// Tokens the clause opener forces at a clause boundary.
    pub(crate) clause_len: usize,
    /// Multiplier on the first remaining content word of the opener's bag. The bag is a set
    /// consumed in order: the lead is the word the row is asked for next, and the rest are the
    /// clause's remaining content. One is the flat bag; a large lead is a soft cursor.
    pub(crate) lead: f64,
}

/// One sentence opening the opener read may force, with the content words the rest of that
/// sentence supplies.
#[derive(Clone)]
pub(crate) struct SentenceOpen {
    pub(crate) owner: usize,
    pub(crate) tokens: Vec<u32>,
    pub(crate) bag: Vec<u32>,
    /// The punctuation token that ends the clause, when the piece reaches its end.
    pub(crate) close: Option<u32>,
    /// True when the piece reaches the plan's clause end, so it is the whole clause and not a
    /// prefix the row completes.
    pub(crate) complete: bool,
}

impl StoryRead {
    /// Build the plans from the top-`k` retrieved stories. `span` bounds the opening length;
    /// a shorter story ends at its document boundary.
    ///
    /// # Complexity
    ///
    /// `O(k * span)` time and space.
    pub(crate) fn fit(
        index: &RetrievalIndex,
        ranges: &[(usize, usize)],
        stream: &[u32],
        docs: &[usize],
        span: usize,
    ) -> Option<Self> {
        let mut plans = Vec::with_capacity(docs.len());
        let mut mass = 0.0f64;
        for (rank, &doc) in docs.iter().enumerate() {
            let (start, end) = *ranges.get(doc)?;
            let offset = *index.story.get(doc)? as usize;
            if offset == 0 {
                continue;
            }
            let base = start.checked_add(offset)?;
            let stop = base.saturating_add(span).min(end);
            if stop <= base {
                continue;
            }
            let tokens: Vec<u32> = stream[base..stop]
                .iter()
                .copied()
                .filter(|&token| token != u32::MAX)
                .collect();
            if tokens.is_empty() {
                continue;
            }
            // Rank decay: the nearest prompt's opening is the most likely and the far ones are
            // alternatives the cursor can still recover.
            let weight = 1.0 / (rank as f64 + 1.0);
            mass += weight;
            plans.push(StoryPlan {
                tokens,
                pos: 0,
                weight,
                alive: true,
                miss: 0,
                content_pos: 0,
            });
        }
        (!plans.is_empty()).then_some(Self {
            plans,
            mass,
            beta: 0.0,
            window: 0,
            slot: false,
            stitch: false,
            clauses: Vec::new(),
            used: Vec::new(),
            current: None,
            pos: 0,
            last_plan: 0,
            run_words: 0,
            anchors: Vec::new(),
            anchor_pos: 0,
            active: Vec::new(),
            active_at: 0,
            anchor: false,
            openers: Vec::new(),
            opener_pos: 0,
            boundary_clause: false,
            boundary_abbreviation: false,
            sentence_bag: Vec::new(),
            bag_stall: 0,
            close: None,
            run_cap: 0,
            run: 0,
            run_row: Vec::new(),
            run_plan: Vec::new(),
            opener: false,
            opener_chunks: false,
            clause_openers: false,
            clause_len: 0,
            lead: 1.0,
        })
    }

    /// Switch the expert to the content tilt: the exact row is reweighted by the plans' upcoming
    /// window, so the plan proposes content and the row's support disposes.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    pub(crate) fn with_content(mut self, beta: f64, window: usize) -> Self {
        self.beta = beta;
        self.window = window;
        self
    }

    /// Switch the expert to the sentence-opener read: at each output sentence start the plan
    /// supplies the opening `len` tokens and the exact row writes the rest of the sentence.
    ///
    /// The opener is the plan's sentence opening as the tokenizer wrote it, cut before the first
    /// sentence-ending token and dropped when it is shorter than two tokens. The read therefore
    /// forces at most `len` tokens per sentence, and every other token is the row's. The content
    /// words after the opening are kept with it as the sentence bag; the row tilts toward them
    /// while it writes the rest of that sentence.
    ///
    /// # Complexity
    ///
    /// `O(k · span)` time and space.
    pub(crate) fn with_opener(
        mut self,
        token_bytes: &[Vec<u8>],
        content: &[bool],
        len: usize,
    ) -> Self {
        self.opener_chunks = false;
        self.clause_openers = false;
        self.clause_len = 0;
        self.build_openers(token_bytes, content, len)
    }

    /// Switch to the chunked opener: each output sentence start forces the next `len`-token piece
    /// of the current plan sentence, so a long sentence is covered in order instead of only its
    /// opening being used and the rest skipped.
    ///
    /// # Complexity
    ///
    /// `O(k · span)` time and space.
    pub(crate) fn with_opener_chunks(
        mut self,
        token_bytes: &[Vec<u8>],
        content: &[bool],
        len: usize,
    ) -> Self {
        self.opener_chunks = true;
        self.clause_openers = false;
        self.clause_len = 0;
        self.build_openers(token_bytes, content, len)
    }

    /// Switch to the clause opener: the plan supplies its sentence opening at a sentence boundary
    /// and the next `clause_len` tokens of its next clause at every clause boundary, so a long
    /// sentence's later clauses are opened by the plan instead of being skipped.
    ///
    /// # Complexity
    ///
    /// `O(k · span)` time and space.
    pub(crate) fn with_opener_clauses(
        mut self,
        token_bytes: &[Vec<u8>],
        content: &[bool],
        len: usize,
        clause_len: usize,
    ) -> Self {
        self.opener_chunks = false;
        self.clause_openers = true;
        self.clause_len = clause_len;
        self.build_openers(token_bytes, content, len)
    }

    /// Set the lead multiplier on the opener bag's first remaining content word.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    pub(crate) fn with_lead(mut self, lead: f64) -> Self {
        self.lead = lead.max(1.0);
        self
    }

    /// Cap the verbatim run against the first plan. At the cap the opener skips the next piece
    /// and the lead/close stop until the row writes a token that breaks the run.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    pub(crate) fn with_run_cap(mut self, cap: usize, token_bytes: &[Vec<u8>]) -> Self {
        self.run_cap = cap;
        let mut run_plan = Vec::new();
        if let Some(plan) = self.plans.first() {
            for &token in &plan.tokens {
                if let Some(bytes) = token_bytes.get(token as usize) {
                    for word in token_words(bytes) {
                        run_plan.push((token, word));
                    }
                }
            }
        }
        self.run_plan = run_plan;
        self.run_row = vec![0; self.run_plan.len() + 1];
        self
    }

    /// The plan tokens that would extend the longest verbatim run at the cap.
    ///
    /// At the cap the opener and the tilt are off, but the row's exact base can still follow the
    /// plan. These tokens are the ones whose next occurrence would grow the longest run past the
    /// cap, so the caller zeros them in the final distribution until a different token breaks the
    /// run. The set is empty below the cap or when the run ends at the plan's last word.
    ///
    /// # Complexity
    ///
    /// `O(P)` time and space, `P` the plan's word count.
    #[must_use]
    pub(crate) fn run_blocks(&self) -> Vec<Vec<u8>> {
        if self.run_cap == 0 || self.run < self.run_cap {
            return Vec::new();
        }
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        for j in 0..self.run_plan.len().saturating_sub(1) {
            if self.run_row[j + 1] == self.run {
                let next = self.run_plan[j + 1].1.clone();
                if !blocks.contains(&next) {
                    blocks.push(next);
                }
            }
        }
        blocks
    }

    fn build_openers(mut self, token_bytes: &[Vec<u8>], content: &[bool], len: usize) -> Self {
        self.opener = true;
        let mut openers = Vec::new();
        let bag_between = |sentence: &[u32], from: usize, to: usize| {
            sentence[from.min(to)..to]
                .iter()
                .copied()
                .filter(|&token| {
                    // The retrieval mask is a rarity test and drops exactly the common verbs and
                    // adjectives a clause's predicate is made of (`matter`, `find`). The bag is
                    // syntactic content, so the mask is a union rather than the filter: a rare
                    // token is content, and so is an open-class word.
                    content.get(token as usize).copied().unwrap_or(false)
                        || token_bytes
                            .get(token as usize)
                            .is_some_and(|bytes| bag_content(bytes))
                })
                .collect::<Vec<u32>>()
        };
        let close_at = |sentence: &[u32], end: usize| -> Option<u32> {
            let at = end.checked_sub(1)?;
            let token = *sentence.get(at)?;
            let bytes = token_bytes
                .get(token as usize)
                .map_or([].as_slice(), Vec::as_slice);
            (sentence_end_at(sentence, at, token_bytes) || ends_clause(bytes)).then_some(token)
        };
        let chunks = self.opener_chunks;
        let clause_len = self.clause_len;
        for (plan_index, plan) in self.plans.iter().enumerate() {
            let bytes = |token: u32| {
                token_bytes
                    .get(token as usize)
                    .map_or([].as_slice(), Vec::as_slice)
            };
            let mut start = 0usize;
            for at in 0..plan.tokens.len() {
                if !sentence_end_at(&plan.tokens, at, token_bytes) {
                    continue;
                }
                let sentence = &plan.tokens[start..=at];
                let end = if clause_len > 0 {
                    (clause_end(sentence, 0, token_bytes) + 1).min(sentence.len())
                } else {
                    sentence.len()
                };
                // In clause mode the sentence opening stops at the first clause: the clause
                // opener owns the boundary that follows it, and a sentence opening that crossed
                // the comma would duplicate the next clause's first tokens.
                let stop = len.min(end).min(sentence.len());
                if stop >= 2 {
                    openers.push(SentenceOpen {
                        owner: plan_index,
                        tokens: sentence[..stop].to_vec(),
                        bag: bag_between(sentence, stop, end),
                        close: close_at(sentence, end),
                        complete: stop >= end,
                    });
                }
                if chunks {
                    let mut piece = stop;
                    loop {
                        let stop = (piece + len).min(sentence.len());
                        if stop.saturating_sub(piece) >= 2 {
                            openers.push(SentenceOpen {
                                owner: plan_index,
                                tokens: sentence[piece..stop].to_vec(),
                                bag: bag_between(sentence, stop, sentence.len()),
                                close: None,
                                // A chunk is a piece of a sentence by construction, not a clause:
                                // the row completes it, so the clause-size rule does not apply.
                                complete: false,
                            });
                        }
                        piece = stop;
                        if piece >= sentence.len() {
                            break;
                        }
                    }
                } else if clause_len > 0 {
                    for clause in 0..sentence.len() {
                        if !ends_clause(bytes(sentence[clause])) || clause + 1 >= sentence.len() {
                            continue;
                        }
                        let from = clause + 1;
                        let end = (clause_end(sentence, from, token_bytes) + 1).min(sentence.len());
                        let stop = (from + clause_len).min(end);
                        if stop.saturating_sub(from) >= 2 {
                            openers.push(SentenceOpen {
                                owner: plan_index,
                                tokens: sentence[from..stop].to_vec(),
                                bag: bag_between(sentence, stop, end),
                                close: close_at(sentence, end),
                                complete: stop >= end,
                            });
                        }
                    }
                }
                start = at + 1;
            }
            // A final sentence without punctuation is still an opening the plan wrote.
            if start < plan.tokens.len() {
                let sentence = &plan.tokens[start..];
                let end = if clause_len > 0 {
                    (clause_end(sentence, 0, token_bytes) + 1).min(sentence.len())
                } else {
                    sentence.len()
                };
                let stop = len.min(end).min(sentence.len());
                if stop >= 2 {
                    openers.push(SentenceOpen {
                        owner: plan_index,
                        tokens: sentence[..stop].to_vec(),
                        bag: bag_between(sentence, stop, end),
                        close: close_at(sentence, end),
                        complete: stop >= end,
                    });
                }
                if chunks {
                    let mut piece = stop;
                    loop {
                        let stop = (piece + len).min(sentence.len());
                        if stop.saturating_sub(piece) >= 2 {
                            openers.push(SentenceOpen {
                                owner: plan_index,
                                tokens: sentence[piece..stop].to_vec(),
                                bag: bag_between(sentence, stop, sentence.len()),
                                close: None,
                                // A chunk is a piece of a sentence by construction, not a clause:
                                // the row completes it, so the clause-size rule does not apply.
                                complete: false,
                            });
                        }
                        piece = stop;
                        if piece >= sentence.len() {
                            break;
                        }
                    }
                } else if clause_len > 0 {
                    for clause in 0..sentence.len() {
                        if !ends_clause(bytes(sentence[clause])) || clause + 1 >= sentence.len() {
                            continue;
                        }
                        let from = clause + 1;
                        let end = (clause_end(sentence, from, token_bytes) + 1).min(sentence.len());
                        let stop = (from + clause_len).min(end);
                        if stop.saturating_sub(from) >= 2 {
                            openers.push(SentenceOpen {
                                owner: plan_index,
                                tokens: sentence[from..stop].to_vec(),
                                bag: bag_between(sentence, stop, end),
                                close: close_at(sentence, end),
                                complete: stop >= end,
                            });
                        }
                    }
                }
            }
        }
        openers.retain(|open| !role_marker(&open.tokens, token_bytes));
        if std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
            println!(
                "story openers: {} over {} plans, chunks {chunks}, clause {clause_len}",
                openers.len(),
                self.plans.len()
            );
        }
        self.openers = openers;
        self
    }

    /// The first content word the active opener bag still asks for.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    pub(crate) fn bag_head(&self) -> Option<u32> {
        self.sentence_bag.first().copied()
    }

    /// The next token of the opener being forced, or the next opener's first token.
    ///
    /// `at_boundary` says the output has just ended a sentence or a clause, so a new piece may
    /// open. The active piece is dropped when its words would take the plan run past `run_cap`.
    ///
    /// first token of an opener must be in the row's support; the rest of the opening is forced
    /// with it. A plan with no supported opener hands over to the next plan.
    ///
    /// Three rules bound which piece may be forced. The plan's own boundary reading wins over the
    /// caller's single-token test: the period of `Mrs.` is its own token, so the token before it
    /// decides, and that boundary is refused. A complete piece must write at least two
    /// open-class words (see [`piece_is_clause`]); a one-word sentence or a determiner and a noun
    /// is a fragment the row should have written. At a clause boundary the piece must open
    /// lowercase or on a coordinator (see [`clause_case_ok`]); a capitalized piece is the plan's
    /// next sentence opening and forcing it would splice a sentence onto a comma.
    ///
    /// # Complexity
    ///
    /// `O(openers · piece)` time and `O(1)` space.
    pub(crate) fn opener_word(
        &mut self,
        at_boundary: bool,
        supported: impl Fn(u32) -> bool,
        token_bytes: &[Vec<u8>],
    ) -> Option<u32> {
        if !self.opener {
            return None;
        }
        if self.active_at < self.active.len() {
            let token = self.active[self.active_at];
            let words = token_bytes
                .get(token as usize)
                .map_or(0, |bytes| token_words(bytes).len());
            if self.run_cap > 0 && self.run + words > self.run_cap {
                // A piece that started below the cap can run past it, and one token can carry
                // several words. Drop the rest of the piece and let the row write the break.
                self.active.clear();
                self.active_at = 0;
                return None;
            }
            self.active_at += 1;
            return Some(token);
        }
        if !at_boundary {
            return None;
        }
        if self.boundary_abbreviation {
            // The caller read a period piece as a sentence end, but the word before it is an
            // abbreviation: the sentence continues and the plan keeps its bag.
            return None;
        }
        if self.run_cap > 0 && self.run >= self.run_cap {
            // The arm is at the copy cap: the row writes the next clause, which breaks the run.
            return None;
        }
        self.sentence_bag.clear();
        self.close = None;
        self.bag_stall = 0;
        while let Some(open) = self.openers.get(self.opener_pos) {
            let owner = open.owner;
            let opening = open.tokens.clone();
            let bag = open.bag.clone();
            let close = open.close;
            let complete = open.complete;
            self.opener_pos += 1;
            if !self.plans.get(owner).is_some_and(|plan| plan.alive) {
                continue;
            }
            if !supported(opening[0]) {
                if std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
                    println!("opener skip: plan {owner} first {:?}", opening[0]);
                }
                continue;
            }
            let words = token_bytes
                .get(opening[0] as usize)
                .map_or(0, |bytes| token_words(bytes).len());
            if self.run_cap > 0 && self.run + words > self.run_cap {
                // The opening starts on the far side of the cap. Skipping it hands the boundary
                // to the next clause's opening or to the row.
                continue;
            }
            if !piece_is_clause(&opening, complete, token_bytes) {
                if std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
                    println!("opener skip: plan {owner} fragment {opening:?}");
                }
                return None;
            }
            if self.boundary_clause && !clause_case_ok(&opening, token_bytes) {
                if std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
                    println!("opener skip: plan {owner} sentence-opening {opening:?}");
                }
                return None;
            }
            if std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
                println!("opener force: plan {owner} tokens {opening:?}");
            }
            self.active = opening;
            self.active_at = 1;
            self.sentence_bag = bag;
            self.bag_stall = 0;
            self.close = close;
            return Some(self.active[0]);
        }
        None
    }

    /// Switch the expert to the noun-slot read: at a determiner the plan supplies a content word
    /// the exact row already holds as a successor.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    pub(crate) fn with_slot(mut self) -> Self {
        self.slot = true;
        self
    }

    /// Switch the expert to the noun-slot anchor read and collect each plan's noun phrases.
    ///
    /// An anchor is the word after a determiner in the plan, with its tokenizer pieces kept
    /// together. The plan names the noun and the exact row has already chosen the slot. The
    /// anchor sequence is the plan's content order; the row writes every other token.
    ///
    /// # Complexity
    ///
    /// `O(k · span)` time and space.
    pub(crate) fn with_anchor(mut self, token_bytes: &[Vec<u8>]) -> Self {
        self.anchor = true;
        let mut anchors = Vec::new();
        for (plan_index, plan) in self.plans.iter().enumerate() {
            let bytes = |token: u32| {
                token_bytes
                    .get(token as usize)
                    .map_or([].as_slice(), Vec::as_slice)
            };
            let mut at = 0usize;
            while at < plan.tokens.len() {
                if at > 0 && !bytes(plan.tokens[at]).starts_with(b" ") {
                    at += 1;
                    continue;
                }
                let word = word_at(&plan.tokens, at, token_bytes);
                let step = word.len().max(1);
                let prev = at.checked_sub(1).and_then(|index| plan.tokens.get(index));
                let ok = !word.is_empty()
                    && prev.is_some_and(|&token| determiner_bytes(bytes(token)))
                    && content_like(bytes(word[0]));
                if ok {
                    anchors.push((plan_index, word));
                }
                at += step;
            }
        }
        if std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
            println!(
                "story anchors: {} over {} plans",
                anchors.len(),
                self.plans.len()
            );
        }
        self.anchors = anchors;
        self
    }

    /// True while an anchor word is being injected.
    #[must_use]
    pub(crate) fn anchoring(&self) -> bool {
        self.active_at < self.active.len()
    }

    /// The next token of the anchor word, or the next supported anchor's first token.
    ///
    /// `at_slot` says the exact row has just written a determiner, so a new anchor may open. The
    /// first token of a new anchor must be in the row's support; the remaining pieces of the word
    /// are forced with it. A plan with no supported anchor hands over to the next plan.
    ///
    /// # Complexity
    ///
    /// `O(anchors)` time and `O(1)` space.
    pub(crate) fn anchor_word(
        &mut self,
        at_slot: bool,
        supported: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        if !self.anchor {
            return None;
        }
        if self.active_at < self.active.len() {
            let token = self.active[self.active_at];
            self.active_at += 1;
            return Some(token);
        }
        if !at_slot {
            return None;
        }
        while let Some((owner, word)) = self.anchors.get(self.anchor_pos) {
            let owner = *owner;
            let word = word.clone();
            self.anchor_pos += 1;
            if !self.plans.get(owner).is_some_and(|plan| plan.alive) {
                continue;
            }
            if !supported(word[0]) {
                continue;
            }
            if std::env::var_os("APEIRON_ANCHOR_TRACE").is_some() {
                println!(
                    "anchor inject: plan {} word {} tokens {:?}",
                    owner, word[0], word
                );
            }
            self.active = word;
            self.active_at = 1;
            return Some(self.active[0]);
        }
        None
    }

    /// The next plan content word the current exact row holds as a successor.
    ///
    /// This is a hard proposal at a determiner slot: the plan names the noun, the row decides
    /// whether it is a possible successor and the following tokens. A plan with no supported
    /// content word contributes nothing, so the row's support is never widened.
    ///
    /// # Complexity
    ///
    /// `O(k · span)` time and `O(1)` space for `k` live plans of span tokens.
    pub(crate) fn slot_word(
        &mut self,
        supported: impl Fn(u32) -> bool,
        content: &[bool],
    ) -> Option<u32> {
        if !self.slot {
            return None;
        }
        for plan in &mut self.plans {
            if !plan.alive {
                continue;
            }
            for (offset, &token) in plan.tokens.iter().enumerate().skip(plan.content_pos) {
                if content.get(token as usize).copied().unwrap_or(false) && supported(token) {
                    plan.content_pos = offset + 1;
                    return Some(token);
                }
            }
        }
        None
    }

    /// Build the clause pool from the plans and switch the expert to the stitch.
    ///
    /// A clause ends at a token whose bytes end in sentence or clause punctuation, so the span is
    /// a piece the corpus wrote whole. Clauses shorter than three tokens carry no content and
    /// longer than fourteen would be a verbatim run on their own; both are dropped. The stitch
    /// therefore cannot emit a run as long as the copy falsifier's sixteen words.
    ///
    /// # Complexity
    ///
    /// `O(k · span)` time and space.
    pub(crate) fn with_stitch(mut self, token_bytes: &[Vec<u8>]) -> Self {
        self.stitch = true;
        let mut clauses = Vec::new();
        for (plan_index, plan) in self.plans.iter().enumerate() {
            let mut start = 0usize;
            for (at, &token) in plan.tokens.iter().enumerate() {
                let bytes = token_bytes
                    .get(token as usize)
                    .map_or([].as_slice(), Vec::as_slice);
                let end = bytes
                    .iter()
                    .any(|byte| matches!(byte, b'.' | b'!' | b'?' | b',' | b';' | b':' | b'\n'));
                if !end {
                    continue;
                }
                let stop = at + 1;
                let len = stop - start;
                if (3..=14).contains(&len) {
                    clauses.push(StitchClause {
                        plan: plan_index,
                        tokens: plan.tokens[start..stop].to_vec(),
                    });
                }
                start = stop;
            }
        }
        self.used = vec![false; clauses.len()];
        self.clauses = clauses;
        self
    }

    /// The stitch's next token: the current clause's cursor, or the clause the exact row admits
    /// and the last output overlaps most.
    ///
    /// A candidate clause enters only when the exact row holds its first token as a successor at
    /// the gate depth, so a stitch cannot widen the row's support. `last` is the recent output;
    /// content words shared with a candidate raise its score, and a same-plan clause is preferred
    /// only while the plan's run stays below the copy limit.
    ///
    /// # Complexity
    ///
    /// `O(pool · clause)` time per boundary and `O(pool)` space.
    pub(crate) fn stitch_token(
        &mut self,
        content: &[bool],
        last: &[u32],
        supported: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        if !self.stitch {
            return None;
        }
        if let Some(index) = self.current {
            let clause = &self.clauses[index];
            if self.pos < clause.tokens.len() {
                let token = clause.tokens[self.pos];
                self.pos += 1;
                self.run_words += 1;
                return Some(token);
            }
            self.current = None;
        }
        let recent: Vec<u32> = last
            .iter()
            .copied()
            .filter(|&token| content.get(token as usize).copied().unwrap_or(false))
            .collect();
        let mut best: Option<(usize, f64)> = None;
        for (index, clause) in self.clauses.iter().enumerate() {
            if self.used[index] {
                continue;
            }
            let first = *clause.tokens.first()?;
            if !supported(first) {
                continue;
            }
            let shared = clause
                .tokens
                .iter()
                .filter(|&&token| recent.contains(&token))
                .count() as f64;
            let same = clause.plan == self.last_plan;
            let fits = !same || self.run_words + clause.tokens.len() <= 15;
            let score = shared + if same && fits { 0.5 } else { 0.0 };
            if best.is_none_or(|(_, best)| score > best) {
                best = Some((index, score));
            }
        }
        let (index, _) = best?;
        self.used[index] = true;
        self.current = Some(index);
        let clause = &self.clauses[index];
        if clause.plan != self.last_plan {
            self.last_plan = clause.plan;
            self.run_words = 0;
        }
        self.pos = 1;
        self.run_words += 1;
        Some(clause.tokens[0])
    }

    /// Fill `tilt` with the per-token factor of the content expert and return whether it is
    /// active.
    ///
    /// The expert is `p0(y) · (1 + beta · lead(y) · bag(y)/total) / Z`, where `p0` is the exact
    /// row, `lead(y)` is [`StoryRead::lead`] for the bag's first remaining word and one otherwise,
    /// and `Z = 1 + beta · Σ_y p0(y) · lead(y) · bag(y)/total`. When an opener is active the bag
    /// is the content words of the clause after the forced opening; otherwise it is the
    /// rank-weighted count of `y` in the live plans' next `window` tokens. The lead multiplies the
    /// factor, not the bag share: a share cancels in `bag/total` and leaves the flat bag. The
    /// factor multiplies `p0`, so the support is the exact read's: a token it rules out stays at
    /// zero. The factors are `1/Z` off the bag, so the expert is a proper distribution whenever
    /// `p0` is.
    ///
    /// # Complexity
    ///
    /// `O((k · window + vocab))` time and `O(vocab)` space; `k` is at most the retrieval count.
    pub(crate) fn content_tilt(&self, exact_of: impl Fn(u32) -> f64, tilt: &mut [f64]) -> bool {
        if self.beta <= 0.0 {
            return false;
        }
        if self.run_cap > 0 && self.run >= self.run_cap {
            return false;
        }
        let mut bag: Vec<(u32, f64)> = Vec::new();
        let mut total = 0.0f64;
        if self.opener && self.sentence_bag.is_empty() {
            // The clause's content is written; the plan's own punctuation ends it. The close is
            // the same lead factor on one token, so the row's generic clause tail is cut at the
            // boundary the plan wrote.
            let Some(close) = self.close else {
                return false;
            };
            let cross = self.lead * exact_of(close);
            let z = 1.0 + self.beta * cross;
            if !z.is_finite() || z <= 0.0 {
                return false;
            }
            tilt.fill(1.0 / z);
            tilt[close as usize] = (1.0 + self.beta * self.lead) / z;
            return true;
        }
        if self.opener && !self.sentence_bag.is_empty() {
            // The bag is a set with unit counts; the lead multiplies the first remaining word's
            // factor, not its share. Scaling the share would cancel in `count / total` and leave
            // the target at the flat `1 + beta` factor, which is the bug this dial replaces.
            let total = self.sentence_bag.len() as f64;
            let first_token = self.sentence_bag.first().copied();
            for &token in &self.sentence_bag {
                match bag.iter_mut().find(|(seen, _)| *seen == token) {
                    Some((_, count)) => *count += 1.0,
                    None => bag.push((token, 1.0)),
                }
            }
            let lead_of = |token: u32| {
                if Some(token) == first_token {
                    self.lead
                } else {
                    1.0
                }
            };
            let cross: f64 = bag
                .iter()
                .map(|&(token, count)| lead_of(token) * (count / total) * exact_of(token))
                .sum();
            let z = 1.0 + self.beta * cross;
            if !z.is_finite() || z <= 0.0 {
                return false;
            }
            tilt.fill(1.0 / z);
            for (token, count) in bag {
                tilt[token as usize] = (1.0 + self.beta * lead_of(token) * count / total) / z;
            }
            return true;
        }
        if self.mass <= 0.0 || self.window == 0 {
            return false;
        }
        for plan in &self.plans {
            if !plan.alive {
                continue;
            }
            let stop = plan.pos.saturating_add(self.window).min(plan.tokens.len());
            for &token in &plan.tokens[plan.pos..stop] {
                match bag.iter_mut().find(|(seen, _)| *seen == token) {
                    Some((_, count)) => *count += plan.weight,
                    None => bag.push((token, plan.weight)),
                }
                total += plan.weight;
            }
        }
        if total <= 0.0 {
            return false;
        }
        let cross: f64 = bag
            .iter()
            .map(|&(token, count)| (count / total) * exact_of(token))
            .sum();
        let z = 1.0 + self.beta * cross;
        // A non-finite or non-positive normaliser has no distribution to return; NaN must fall
        // through rather than compare false and divide.
        if !z.is_finite() || z <= 0.0 {
            return false;
        }
        tilt.fill(1.0 / z);
        for (token, count) in bag {
            tilt[token as usize] = (1.0 + self.beta * count / total) / z;
        }
        true
    }

    /// The plan expert's probability at `token`: the live plans' next-token mass smoothed by the
    /// base. When no plan is alive this is exactly `base`.
    ///
    /// # Complexity
    ///
    /// `O(k)` time, `O(1)` space.
    /// The plan clause's next content word, when a bag is live and the run cap is not reached.
    /// The caller may gate the final mixture on it; the word is the first bag token, so the bag
    /// stays ordered.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    /// Release the clause when the row writes its own content word.
    ///
    /// The bag is a proposal, not an obligation: a content token that is not the head means the
    /// row cannot place the plan's word at this cut, so the rest of the clause is the row's and
    /// the plan's close is dropped with it. Forced opening tokens do not count; the caller
    /// reports only sampled tokens.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    pub(crate) fn note_content(&mut self, token: u32, is_content: bool) {
        if !self.opener || self.sentence_bag.is_empty() {
            return;
        }
        if is_content && self.sentence_bag.first() != Some(&token) {
            self.sentence_bag.clear();
            self.close = None;
            self.bag_stall = 0;
        }
    }

    pub(crate) fn lead_word(&self) -> Option<u32> {
        if !self.opener || self.bag_stall >= BAG_STALL {
            return None;
        }
        if self.run_cap > 0 && self.run >= self.run_cap {
            return None;
        }
        if self.sentence_bag.is_empty() {
            // The clause's content is written; the plan's punctuation is the only target left,
            // so the gate penalises content until the clause ends where the plan's ends.
            return self.close;
        }
        self.sentence_bag.first().copied()
    }

    pub(crate) fn prob(&self, token: u32, base: f64, alpha: f64) -> f64 {
        if self.slot || self.stitch || self.anchor || self.opener || self.mass <= 0.0 {
            return base;
        }
        let held: f64 = self
            .plans
            .iter()
            .filter(|plan| plan.alive && plan.tokens.get(plan.pos) == Some(&token))
            .map(|plan| plan.weight)
            .sum();
        (held + alpha * base) / (self.mass + alpha)
    }

    /// Advance each cursor past `token`. A plan that predicted it steps forward; a plan that did
    /// not is re-synced on the last four output tokens, and dropped when that suffix is absent.
    ///
    /// # Complexity
    ///
    /// `O(k * span * 4)` time, `O(1)` space.
    pub(crate) fn observe(&mut self, token: u32, output: &[u32], token_bytes: &[Vec<u8>]) {
        // The boundary the token wrote, for the opener's next decision. `ends_sentence` over one
        // token cannot see the word before a period piece, and the opener needs to know whether
        // the output is at a clause or a sentence.
        let bytes = |token: u32| {
            token_bytes
                .get(token as usize)
                .map_or([].as_slice(), Vec::as_slice)
        };
        let last = output
            .len()
            .checked_sub(1)
            .filter(|&at| output[at] == token);
        self.boundary_clause = last.is_some_and(|at| ends_clause(bytes(output[at])));
        self.boundary_abbreviation = last.is_some_and(|at| {
            abbreviation_bytes(bytes(output[at])) || abbreviation_period(output, at, token_bytes)
        });
        if last.is_some_and(|at| sentence_end_at(output, at, token_bytes)) {
            // A sentence end releases the bag: its words belong to the sentence that just closed,
            // and the next sentence opens with its own piece.
            self.sentence_bag.clear();
            self.close = None;
            self.bag_stall = 0;
        }
        if self.stitch {
            // The clause cursor advances in `stitch_token`; a clause that ends is replaced at the
            // next boundary.
            return;
        }
        if self.anchor {
            // The anchor cursor advances only when a slot consumes a plan noun.
            return;
        }
        if self.opener {
            if self.run_cap > 0 {
                // Exact longest-common-substring row over words, the statistic `plan_copy.py`
                // reports. A token may carry several words and punctuation carries none; the
                // DP steps once per word, so a contraction or a hyphen cannot stretch the run.
                // Descending order keeps `run_row[j]` on the previous row until it is read.
                // `O(P · W)` time per token, `P` the plan's word count and `W` the token's words.
                let words = token_bytes
                    .get(token as usize)
                    .map_or_else(Vec::new, |bytes| token_words(bytes));
                let mut best = self.run;
                for word in &words {
                    best = 0;
                    for j in (0..self.run_plan.len()).rev() {
                        if self.run_plan[j].1 == *word {
                            let run = self.run_row[j] + 1;
                            self.run_row[j + 1] = run;
                            best = best.max(run);
                        } else {
                            self.run_row[j + 1] = 0;
                        }
                    }
                }
                if !words.is_empty() {
                    self.run = best;
                }
            }
            // The opener forces its piece; the bag is consumed in order by the row. The next
            // opener replaces the bag at the next boundary, so a word the clause skipped is
            // dropped with the clause.
            if self.sentence_bag.first() == Some(&token) {
                self.sentence_bag.remove(0);
                self.bag_stall = 0;
            } else if !self.sentence_bag.is_empty() {
                self.bag_stall = self.bag_stall.saturating_add(1);
            }
            if self.close == Some(token) {
                self.close = None;
                self.bag_stall = 0;
            } else if self.sentence_bag.is_empty() && self.close.is_some() {
                self.bag_stall = self.bag_stall.saturating_add(1);
            }
            return;
        }
        if self.slot {
            // The content cursor advances only when a slot consumes a plan word.
            return;
        }
        if self.beta > 0.0 {
            // The content schedule advances one plan token per output token. It does not require
            // the exact next-token match the cursor uses: the row, not the plan, chooses the
            // token, so a divergent surface must not drop the content.
            for plan in &mut self.plans {
                if plan.alive {
                    plan.pos += 1;
                    if plan.pos >= plan.tokens.len() {
                        plan.alive = false;
                    }
                }
            }
            self.mass = self
                .plans
                .iter()
                .filter(|plan| plan.alive)
                .map(|plan| plan.weight)
                .sum();
            return;
        }
        let n = output.len().min(4);
        let suffix = &output[output.len() - n..];
        for plan in &mut self.plans {
            if !plan.alive {
                continue;
            }
            if plan.tokens.get(plan.pos) == Some(&token) {
                plan.pos += 1;
                plan.miss = 0;
            } else {
                let from = plan.pos.saturating_sub(2);
                let found = if n == 0 || plan.tokens.len() < from + n {
                    None
                } else {
                    plan.tokens[from..]
                        .windows(n)
                        .position(|window| window == suffix)
                        .map(|at| from + at + n)
                };
                if let Some(next) = found {
                    plan.pos = next;
                    plan.miss = 0;
                } else {
                    plan.miss += 1;
                    if plan.miss >= STORY_STALL {
                        plan.alive = false;
                    }
                    continue;
                }
            }
            if plan.pos >= plan.tokens.len() {
                plan.alive = false;
            }
        }
        self.mass = self
            .plans
            .iter()
            .filter(|plan| plan.alive)
            .map(|plan| plan.weight)
            .sum();
    }
}

/// The scoring pass's view of the plan expert: the fit corpus the stories come from, the story
/// offset of each val document, and the plan parameters.
pub(crate) struct StoryView<'a> {
    pub(crate) index: &'a RetrievalIndex,
    pub(crate) fit_stream: &'a [u32],
    pub(crate) fit_ranges: &'a [(usize, usize)],
    pub(crate) val_story: &'a [u32],
    pub(crate) content: &'a [bool],
    pub(crate) k: usize,
    pub(crate) span: usize,
    pub(crate) alpha: f64,
    /// Positive switches the expert to the content tilt; see [`StoryRead::content_tilt`].
    pub(crate) content_beta: f64,
    /// The content window ahead of the schedule position.
    pub(crate) content_window: usize,
}

impl StoryView<'_> {
    /// The plans for one val document: its prompt prefix selects the training stories.
    ///
    /// # Complexity
    ///
    /// `O(k * span + index.top_k)`, the index lookup's cost plus the plan copy.
    pub(crate) fn read(&self, doc: &[u32], story_offset: usize) -> Option<StoryRead> {
        if story_offset == 0 || story_offset >= doc.len() {
            return None;
        }
        let docs = self.index.top_k(&doc[..story_offset], self.content, self.k);
        StoryRead::fit(
            self.index,
            self.fit_ranges,
            self.fit_stream,
            &docs,
            self.span,
        )
        .map(|read| read.with_content(self.content_beta, self.content_window))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_role_marker_filter_rejects_a_split_assistant_opening() {
        let mut bytes = vec![Vec::new(); 5];
        bytes[0] = b".\n\n".to_vec();
        bytes[1] = b"Ass".to_vec();
        bytes[2] = b"istant".to_vec();
        bytes[3] = b":".to_vec();
        bytes[4] = b" The".to_vec();
        assert!(role_marker(&[0, 1, 2, 3], &bytes));
        assert!(!role_marker(&[4, 0], &bytes));
    }

    fn read(plans: Vec<(Vec<u32>, f64)>) -> StoryRead {
        let mass = plans.iter().map(|(_, weight)| weight).sum();
        StoryRead {
            plans: plans
                .into_iter()
                .map(|(tokens, weight)| StoryPlan {
                    tokens,
                    pos: 0,
                    weight,
                    alive: true,
                    miss: 0,
                    content_pos: 0,
                })
                .collect(),
            mass,
            beta: 0.0,
            window: 0,
            slot: false,
            stitch: false,
            clauses: Vec::new(),
            used: Vec::new(),
            current: None,
            pos: 0,
            last_plan: 0,
            run_words: 0,
            anchors: Vec::new(),
            anchor_pos: 0,
            active: Vec::new(),
            active_at: 0,
            anchor: false,
            openers: Vec::new(),
            opener_pos: 0,
            boundary_clause: false,
            boundary_abbreviation: false,
            sentence_bag: Vec::new(),
            bag_stall: 0,
            close: None,
            run_cap: 0,
            run: 0,
            run_row: Vec::new(),
            run_plan: Vec::new(),
            opener: false,
            opener_chunks: false,
            clause_openers: false,
            clause_len: 0,
            lead: 1.0,
        }
    }

    #[test]
    fn the_plan_predicts_its_next_token() {
        let mut plan = read(vec![(vec![7, 8, 9], 1.0)]);
        let first = plan.prob(7, 0.0, 0.5);
        assert!((first - 1.0 / 1.5).abs() < 1e-12);
        assert_eq!(plan.prob(8, 0.0, 0.5), 0.0);
        plan.observe(7, &[7], &[]);
        assert!((plan.prob(8, 0.0, 0.5) - 1.0 / 1.5).abs() < 1e-12);
    }

    #[test]
    fn a_divergent_plan_resyncs_on_the_output_suffix() {
        let mut plan = read(vec![(vec![1, 2, 3, 4, 5], 1.0)]);
        // The base emitted `2, 3`, which the plan has later than its cursor; the cursor jumps
        // past the matched span.
        plan.observe(3, &[2, 3], &[]);
        assert!(plan.plans[0].alive);
        assert_eq!(plan.plans[0].pos, 3);
        assert!((plan.prob(4, 0.0, 0.5) - 1.0 / 1.5).abs() < 1e-12);
    }

    #[test]
    fn a_plan_with_no_suffix_match_stalls_then_drops() {
        let mut plan = read(vec![(vec![1, 2, 3], 1.0)]);
        plan.observe(9, &[9], &[]);
        assert!(plan.plans[0].alive);
        for _ in 0..STORY_STALL {
            plan.observe(9, &[9], &[]);
        }
        assert!(!plan.plans[0].alive);
        assert_eq!(plan.prob(1, 0.25, 0.5), 0.25);
    }

    #[test]
    fn the_rank_weights_split_the_mass() {
        let plan = read(vec![(vec![1], 1.0), (vec![1], 0.5)]);
        let p = plan.prob(1, 0.0, 0.0);
        assert!((p - 1.0).abs() < 1e-12);
        let other = plan.prob(2, 0.0, 0.0);
        assert_eq!(other, 0.0);
    }

    #[test]
    fn the_content_tilt_keeps_the_row_support() {
        let plan = read(vec![(vec![7, 8], 1.0)]).with_content(1.0, 2);
        let mut tilt = vec![0.0f64; 10];
        // The row places half its mass on 7 and a quarter each on 1 and 2.
        let exact = |token: u32| match token {
            7 => 0.5,
            1 => 0.25,
            2 => 0.25,
            _ => 0.0,
        };
        assert!(plan.content_tilt(exact, &mut tilt));
        // The bag is {7: 1/2, 8: 1/2}; Z = 1 + beta * p0(7)/2 = 1.25.
        assert!((tilt[7] - 1.2).abs() < 1e-12);
        assert!((tilt[1] - 0.8).abs() < 1e-12);
        assert_eq!(tilt[3], 0.8);
        let mass: f64 = [7u32, 1, 2]
            .iter()
            .map(|&token| exact(token) * tilt[token as usize])
            .sum();
        assert!((mass - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_lead_boosts_the_first_bag_word_and_the_bag_advances() {
        let mut plan = read(vec![(vec![7, 8], 1.0)]);
        plan.opener = true;
        plan.beta = 1.0;
        plan.lead = 99.0;
        plan.sentence_bag = vec![4, 5, 5];
        let mut tilt = vec![0.0f64; 10];
        let exact = |token: u32| match token {
            4 => 0.1,
            5 => 0.1,
            7 => 0.4,
            8 => 0.4,
            _ => 0.0,
        };
        assert!(plan.content_tilt(exact, &mut tilt));
        // The first bag word carries the lead; the rest of the bag is the flat weight. The
        // lead multiplies the factor, so it is far larger than the flat `1 + beta` ceiling.
        assert!(tilt[4] > 10.0 * tilt[5]);
        assert!(tilt[5] > tilt[7]);
        plan.observe(4, &[4], &[]);
        assert_eq!(plan.sentence_bag, vec![5, 5]);
        let mut tilt = vec![0.0f64; 10];
        assert!(plan.content_tilt(exact, &mut tilt));
        assert!(tilt[5] > tilt[4]);
        // Once the bag is empty the plan's punctuation is the lead target.
        plan.observe(5, &[4, 5], &[]);
        plan.observe(5, &[4, 5, 5], &[]);
        plan.close = Some(6);
        let mut tilt = vec![0.0f64; 10];
        assert!(plan.content_tilt(exact, &mut tilt));
        assert!(tilt[6] > tilt[7]);
        plan.observe(6, &[4, 5, 5, 6], &[]);
        assert_eq!(plan.close, None);
    }

    #[test]
    fn the_lead_word_is_the_first_unconsumed_bag_word_under_the_cap() {
        let bytes: Vec<Vec<u8>> = (0..10)
            .map(|index| format!(" w{}", (b'a' + index as u8) as char).into_bytes())
            .collect();
        let mut plan = read(vec![(vec![1, 2, 3, 4], 1.0)])
            .with_run_cap(3, &bytes)
            .with_lead(9.0);
        plan.opener = true;
        plan.beta = 1.0;
        plan.sentence_bag = vec![4, 5];
        assert_eq!(plan.lead_word(), Some(4));
        plan.observe(1, &[1], &bytes);
        plan.observe(2, &[1, 2], &bytes);
        plan.observe(3, &[1, 2, 3], &bytes);
        assert_eq!(plan.run, 3);
        assert_eq!(plan.run_blocks(), vec![b"we".to_vec()]);
        assert_eq!(plan.lead_word(), None);
        plan.observe(4, &[1, 2, 3, 4], &bytes);
        assert!(plan.run_blocks().is_empty());
        assert_eq!(plan.sentence_bag, vec![5]);
        plan.observe(9, &[1, 2, 3, 4, 9], &bytes);
        assert_eq!(plan.lead_word(), Some(5));
        plan.close = Some(6);
        plan.sentence_bag.clear();
        assert_eq!(plan.lead_word(), Some(6));
        plan.observe(6, &[1, 2, 3, 4, 9, 6], &bytes);
        assert_eq!(plan.lead_word(), None);
        // The stall releases the gate even when the bag still holds a word, so an unreachable
        // head cannot hold the clause open forever.
        plan.run = 0;
        plan.sentence_bag = vec![7];
        plan.bag_stall = BAG_STALL;
        assert_eq!(plan.lead_word(), None);
    }

    #[test]
    fn a_sampled_non_head_content_word_releases_the_clause() {
        let mut plan = read(vec![(vec![1, 2, 3, 4], 1.0)]).with_lead(9.0);
        plan.opener = true;
        plan.sentence_bag = vec![5, 6];
        plan.close = Some(9);
        plan.note_content(4, false);
        assert_eq!(plan.sentence_bag, vec![5, 6]);
        plan.note_content(5, true);
        assert_eq!(plan.sentence_bag, vec![5, 6]);
        plan.note_content(7, true);
        assert!(plan.sentence_bag.is_empty());
        assert_eq!(plan.lead_word(), None);
    }

    #[test]
    fn a_contraction_suffix_writes_no_word() {
        assert_eq!(token_words(b" won"), vec![b"won".to_vec()]);
        assert!(token_words(b"'t").is_empty());
        assert!(token_words("\u{2019}s".as_bytes()).is_empty());
        assert_eq!(token_words(b" Ketchum-es"), vec![b"ketchum-es".to_vec()]);
        assert_eq!(token_words(b" 2018"), Vec::<Vec<u8>>::new());
    }

    #[test]
    fn a_clause_opening_stops_at_the_first_comma_without_a_final_period() {
        let mut bytes = vec![Vec::new(); 12];
        bytes[1] = b" The".to_vec();
        bytes[2] = b" rain".to_vec();
        bytes[3] = b" doesn".to_vec();
        bytes[4] = b"'t".to_vec();
        bytes[5] = b" matter".to_vec();
        bytes[6] = b",".to_vec();
        bytes[7] = b" the".to_vec();
        bytes[8] = b" hospital".to_vec();
        bytes[9] = b" certainly".to_vec();
        let mask = [true; 12];
        let plan = read(vec![(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 1.0)])
            .with_opener_clauses(&bytes, &mask, 8, 16);
        // The sentence has no closing period: the opener still stops before the comma, so the
        // clause opener owns `the hospital`.
        assert_eq!(plan.openers[0].tokens, vec![1, 2, 3, 4, 5, 6]);
        assert!(plan.openers.iter().any(|open| open.tokens == vec![7, 8, 9]));
    }

    #[test]
    fn an_abbreviation_period_does_not_end_the_sentence() {
        // "Slipping cautiously to Mrs. with small fits of giggles coming out."
        let mut bytes = vec![Vec::new(); 14];
        bytes[1] = b" Slipping".to_vec();
        bytes[2] = b" cautiously".to_vec();
        bytes[3] = b" to".to_vec();
        bytes[4] = b" Mrs".to_vec();
        bytes[5] = b".".to_vec();
        bytes[6] = b" with".to_vec();
        bytes[7] = b" small".to_vec();
        bytes[8] = b" fits".to_vec();
        bytes[9] = b" of".to_vec();
        bytes[10] = b" giggles".to_vec();
        bytes[11] = b" coming".to_vec();
        bytes[12] = b" out".to_vec();
        bytes[13] = b".".to_vec();
        assert!(!ends_sentence(b" Mrs."));
        assert!(!ends_sentence(b" Dr."));
        assert!(!ends_sentence(b" St."));
        assert!(ends_sentence(b" stop."));
        let mask = [true; 14];
        let mut plan = read(vec![((1..=13).collect::<Vec<u32>>(), 1.0)])
            .with_opener_clauses(&bytes, &mask, 4, 8);
        // The abbreviation does not split the plan's sentence: one opener, not two.
        assert_eq!(plan.openers.len(), 1);
        assert_eq!(plan.openers[0].tokens, vec![1, 2, 3, 4]);
        // A second piece stands in for the plan's next sentence, so the boundary decision below
        // is not vacuous.
        plan.openers.push(SentenceOpen {
            owner: 0,
            tokens: vec![6, 7, 8],
            bag: Vec::new(),
            close: None,
            complete: false,
        });
        let mut out = Vec::new();
        let mut next = plan.opener_word(true, |_| true, &bytes);
        while let Some(token) = next {
            out.push(token);
            plan.observe(token, &out, &bytes);
            next = plan.opener_word(false, |_| true, &bytes);
        }
        assert_eq!(out, vec![1, 2, 3, 4]);
        // The row writes the period after `Mrs`; the fake sentence end must not force the next
        // piece, and it must not release the bag either.
        out.push(5);
        plan.observe(5, &out, &bytes);
        assert!(plan.boundary_abbreviation);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), None);
        assert!(!plan.sentence_bag.is_empty());
        // A true sentence end still opens the next piece.
        out.extend([6u32, 7, 8, 9, 10, 11, 12, 13]);
        plan.observe(13, &out, &bytes);
        assert!(!plan.boundary_abbreviation);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), Some(6));
    }

    #[test]
    fn a_capitalized_piece_is_not_forced_after_a_comma() {
        // "The man on the other side of the door, The laughter starts again."
        let mut bytes = vec![Vec::new(); 16];
        bytes[1] = b" The".to_vec();
        bytes[2] = b" man".to_vec();
        bytes[3] = b" on".to_vec();
        bytes[4] = b" the".to_vec();
        bytes[5] = b" other".to_vec();
        bytes[6] = b" side".to_vec();
        bytes[7] = b" of".to_vec();
        bytes[8] = b" the".to_vec();
        bytes[9] = b" door".to_vec();
        bytes[10] = b",".to_vec();
        bytes[11] = b" The".to_vec();
        bytes[12] = b" laughter".to_vec();
        bytes[13] = b" starts".to_vec();
        bytes[14] = b" again".to_vec();
        bytes[15] = b".".to_vec();
        let mask = [true; 16];
        let mut plan = read(vec![((1..=15).collect::<Vec<u32>>(), 1.0)])
            .with_opener_clauses(&bytes, &mask, 8, 16);
        assert_eq!(plan.openers.len(), 2);
        assert_eq!(plan.openers[1].tokens[0], 11);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), Some(1));
        for token in 2..=8 {
            assert_eq!(plan.opener_word(false, |_| true, &bytes), Some(token));
        }
        // The row writes the comma; the plan's next piece is its next sentence opening, so it is
        // not spliced onto the comma. The row writes the rest of the clause.
        plan.observe(10, &[10], &bytes);
        assert!(plan.boundary_clause);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), None);
        // The same piece after a comma opens when it is a clause continuation, not a sentence.
        bytes[11] = b" the".to_vec();
        let mut plan = read(vec![((1..=15).collect::<Vec<u32>>(), 1.0)])
            .with_opener_clauses(&bytes, &mask, 8, 16);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), Some(1));
        for token in 2..=8 {
            assert_eq!(plan.opener_word(false, |_| true, &bytes), Some(token));
        }
        plan.observe(10, &[10], &bytes);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), Some(11));
    }

    #[test]
    fn a_one_word_clause_is_not_forced() {
        // "The rain falls. Powers. The world. Mary left."
        let mut bytes = vec![Vec::new(); 13];
        bytes[1] = b" The".to_vec();
        bytes[2] = b" rain".to_vec();
        bytes[3] = b" falls".to_vec();
        bytes[4] = b".".to_vec();
        bytes[5] = b" Powers".to_vec();
        bytes[6] = b".".to_vec();
        bytes[7] = b" The".to_vec();
        bytes[8] = b" world".to_vec();
        bytes[9] = b".".to_vec();
        bytes[10] = b" Mary".to_vec();
        bytes[11] = b" left".to_vec();
        bytes[12] = b".".to_vec();
        let mask = [true; 13];
        let mut plan = read(vec![((1..=12).collect::<Vec<u32>>(), 1.0)])
            .with_opener_clauses(&bytes, &mask, 8, 16);
        assert_eq!(plan.openers.len(), 4);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), Some(1));
        for token in 2..=4 {
            assert_eq!(plan.opener_word(false, |_| true, &bytes), Some(token));
        }
        // One open-class word is a bare noun phrase, not a clause: `Powers.` and `The world.` are
        // skipped and the row writes the sentence.
        assert_eq!(plan.opener_word(true, |_| true, &bytes), None);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), None);
        // Two open-class words are a clause the plan wrote.
        assert_eq!(plan.opener_word(true, |_| true, &bytes), Some(10));
    }

    #[test]
    fn a_sentence_end_releases_the_bag() {
        let mut bytes = vec![Vec::new(); 8];
        bytes[1] = b" The".to_vec();
        bytes[2] = b" rain".to_vec();
        bytes[3] = b" falls".to_vec();
        bytes[4] = b".".to_vec();
        bytes[5] = b" The".to_vec();
        bytes[6] = b" world".to_vec();
        bytes[7] = b".".to_vec();
        let mut plan = read(vec![(vec![1, 2, 3, 4], 1.0)]);
        plan.opener = true;
        plan.sentence_bag = vec![2, 3];
        plan.close = Some(4);
        plan.bag_stall = 3;
        plan.observe(4, &[1, 2, 3, 4], &bytes);
        // The bag belonged to the sentence that just closed; the next sentence opens its own.
        assert!(plan.sentence_bag.is_empty());
        assert_eq!(plan.close, None);
        assert_eq!(plan.bag_stall, 0);
        assert_eq!(plan.lead_word(), None);
    }

    #[test]
    fn a_two_word_opening_is_not_forced_past_the_cap() {
        let mut bytes = vec![Vec::new(); 10];
        bytes[1] = b" one".to_vec();
        bytes[2] = b" two".to_vec();
        bytes[3] = b" three".to_vec();
        bytes[4] = b" four".to_vec();
        bytes[5] = b" five six".to_vec();
        let mut plan = read(vec![(vec![1, 2, 3, 4, 5], 1.0)]).with_run_cap(3, &bytes);
        plan.opener = true;
        plan.observe(1, &[1], &bytes);
        plan.observe(2, &[1, 2], &bytes);
        assert_eq!(plan.run, 2);
        plan.openers.push(SentenceOpen {
            owner: 0,
            tokens: vec![5],
            bag: Vec::new(),
            close: None,
            complete: true,
        });
        // Two words at run 2 would make 4, past the cap of 3; the opening is skipped.
        assert_eq!(plan.opener_word(true, |_| true, &bytes), None);
    }

    #[test]
    fn the_run_cap_skips_the_next_opener_until_the_row_breaks_the_run() {
        let bytes: Vec<Vec<u8>> = (0..10)
            .map(|index| format!(" w{}", (b'a' + index as u8) as char).into_bytes())
            .collect();
        let mut plan = read(vec![(vec![1, 2, 3, 4], 1.0)])
            .with_run_cap(3, &bytes)
            .with_lead(9.0);
        plan.opener = true;
        plan.beta = 1.0;
        plan.sentence_bag = vec![4];
        plan.openers.push(SentenceOpen {
            owner: 0,
            tokens: vec![4],
            bag: Vec::new(),
            close: None,
            // A one-token prefix the row completes; the clause-size rule does not apply to it.
            complete: false,
        });
        plan.observe(1, &[1], &bytes);
        plan.observe(2, &[1, 2], &bytes);
        plan.observe(3, &[1, 2, 3], &bytes);
        assert_eq!(plan.run, 3);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), None);
        let mut tilt = vec![0.0f64; 5];
        assert!(!plan.content_tilt(|_| 1.0, &mut tilt));
        // A token that breaks the plan run releases the cap.
        plan.observe(9, &[1, 2, 3, 9], &bytes);
        assert_eq!(plan.run, 0);
        assert_eq!(plan.opener_word(true, |_| true, &bytes), Some(4));
    }

    #[test]
    fn the_anchor_read_takes_only_noun_phrase_heads() {
        // "The laughter won't stop. The rain does not matter."
        let mut token_bytes = vec![Vec::new(); 9];
        token_bytes[1] = b" The".to_vec();
        token_bytes[2] = b" laughter".to_vec();
        token_bytes[3] = b" won".to_vec();
        token_bytes[4] = b"'t".to_vec();
        token_bytes[5] = b" stop".to_vec();
        token_bytes[6] = b".".to_vec();
        token_bytes[7] = b" rain".to_vec();
        token_bytes[8] = b" does".to_vec();
        let mut plan = read(vec![(vec![1, 2, 3, 4, 5, 6, 7, 8], 1.0)]).with_anchor(&token_bytes);
        // Only `laughter` follows a determiner; `stop` and `rain` do not.
        assert_eq!(plan.anchors, vec![(0, vec![2])]);
        assert_eq!(plan.anchor_word(true, |_| true), Some(2));
        assert_eq!(plan.anchor_word(true, |_| true), None);
        // An unsupported anchor is skipped, not emitted.
        let mut plan = read(vec![(vec![1, 2, 3], 1.0)]).with_anchor(&token_bytes);
        assert_eq!(plan.anchor_word(true, |_| false), None);
    }

    #[test]
    fn the_opener_forces_only_a_sentence_opening_the_row_admits() {
        // "The laughter won't stop. The rain does not matter."
        let mut token_bytes = vec![Vec::new(); 10];
        token_bytes[1] = b" The".to_vec();
        token_bytes[2] = b" laughter".to_vec();
        token_bytes[3] = b" won".to_vec();
        token_bytes[4] = b"'t".to_vec();
        token_bytes[5] = b" stop".to_vec();
        token_bytes[6] = b".".to_vec();
        token_bytes[7] = b" The".to_vec();
        token_bytes[8] = b" rain".to_vec();
        token_bytes[9] = b" does".to_vec();
        let mask = [true; 10];
        let mut plan =
            read(vec![(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 1.0)]).with_opener(&token_bytes, &mask, 3);
        // The first sentence opens with three tokens and stops at the full stop. The rest of
        // the sentence is the bag the row tilts toward.
        assert_eq!(plan.openers.len(), 2);
        assert_eq!(plan.openers[0].tokens, vec![1, 2, 3]);
        assert_eq!(plan.openers[0].bag, vec![4, 5, 6]);
        assert_eq!(plan.openers[1].tokens, vec![7, 8, 9]);
        assert!(plan.openers[1].bag.is_empty());
        assert_eq!(plan.opener_word(false, |_| true, &token_bytes), None);
        assert_eq!(plan.opener_word(true, |_| true, &token_bytes), Some(1));
        assert_eq!(plan.sentence_bag, vec![4, 5, 6]);
        assert_eq!(plan.opener_word(false, |_| true, &token_bytes), Some(2));
        assert_eq!(plan.opener_word(false, |_| true, &token_bytes), Some(3));
        assert_eq!(plan.opener_word(false, |_| true, &token_bytes), None);
        // The next boundary takes the next sentence and clears the old bag.
        assert_eq!(
            plan.opener_word(true, |token| token == 7, &token_bytes),
            Some(7)
        );
        assert!(plan.sentence_bag.is_empty());
        assert_eq!(plan.opener_word(false, |_| true, &token_bytes), Some(8));
        // An unsupported first token is skipped, not forced.
        let mut plan =
            read(vec![(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 1.0)]).with_opener(&token_bytes, &mask, 3);
        assert_eq!(plan.opener_word(true, |_| false, &token_bytes), None);
    }

    #[test]
    fn the_chunked_opener_covers_a_long_sentence_in_order() {
        // "The laughter won't stop. The rain does not matter." with two-token chunks.
        let mut token_bytes = vec![Vec::new(); 10];
        token_bytes[1] = b" The".to_vec();
        token_bytes[2] = b" laughter".to_vec();
        token_bytes[3] = b" won".to_vec();
        token_bytes[4] = b"'t".to_vec();
        token_bytes[5] = b" stop".to_vec();
        token_bytes[6] = b".".to_vec();
        token_bytes[7] = b" The".to_vec();
        token_bytes[8] = b" rain".to_vec();
        token_bytes[9] = b" does".to_vec();
        let mask = [true; 10];
        let plan = read(vec![(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 1.0)]).with_opener_chunks(
            &token_bytes,
            &mask,
            2,
        );
        let pieces: Vec<Vec<u32>> = plan
            .openers
            .iter()
            .map(|open| open.tokens.clone())
            .collect();
        assert_eq!(pieces, vec![vec![1, 2], vec![3, 4], vec![5, 6], vec![7, 8]]);
        assert_eq!(plan.openers[0].bag, vec![3, 4, 5, 6]);
        assert!(plan.openers[2].bag.is_empty());
        assert_eq!(plan.openers[3].bag, vec![9]);
    }

    #[test]
    fn the_sentence_bag_tilts_the_row_toward_the_plans_remainder() {
        // "The laughter won't stop. The rain does not matter." with the first three tokens
        // forced; the content mask keeps `stop` as the bag.
        let mut token_bytes = vec![Vec::new(); 10];
        token_bytes[1] = b" The".to_vec();
        token_bytes[2] = b" a".to_vec();
        token_bytes[3] = b" of".to_vec();
        token_bytes[4] = b"'t".to_vec();
        token_bytes[5] = b" stop".to_vec();
        token_bytes[6] = b".".to_vec();
        token_bytes[7] = b" The".to_vec();
        token_bytes[8] = b" in".to_vec();
        token_bytes[9] = b" to".to_vec();
        let mut mask = [false; 10];
        mask[5] = true;
        let mut plan = read(vec![(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 1.0)])
            .with_content(1.0, 2)
            .with_opener(&token_bytes, &mask, 3);
        assert_eq!(plan.opener_word(true, |_| true, &token_bytes), Some(1));
        // The bag holds `stop` only; the row puts half its mass on 5 and a quarter each on 1
        // and 2. Z = 1 + beta * p0(5) = 1.5.
        let exact = |token: u32| match token {
            5 => 0.5,
            1 => 0.25,
            2 => 0.25,
            _ => 0.0,
        };
        let mut tilt = vec![0.0f64; 10];
        assert!(plan.content_tilt(exact, &mut tilt));
        assert!((tilt[5] - 4.0 / 3.0).abs() < 1e-12);
        assert!((tilt[1] - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(tilt[3], 2.0 / 3.0);
        let mass: f64 = [5u32, 1, 2]
            .iter()
            .map(|&token| exact(token) * tilt[token as usize])
            .sum();
        assert!((mass - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_stitch_emits_a_clause_only_when_the_row_admits_its_first_token() {
        let mut token_bytes = vec![Vec::new(); 8];
        token_bytes[3] = b".".to_vec();
        token_bytes[6] = b".".to_vec();
        let mut plan = read(vec![(vec![1, 2, 3, 4, 5, 6], 1.0)]).with_stitch(&token_bytes);
        let content = [true; 8];
        // Only the first clause's first token is in the row.
        assert_eq!(
            plan.stitch_token(&content, &[], |token| token == 1),
            Some(1)
        );
        assert_eq!(plan.stitch_token(&content, &[], |_| true), Some(2));
        assert_eq!(plan.stitch_token(&content, &[], |_| true), Some(3));
        // The second clause is not admitted, so the stitch stops rather than widening the row.
        assert_eq!(plan.stitch_token(&content, &[], |_| false), None);
    }

    #[test]
    fn the_slot_read_takes_the_next_supported_content_word() {
        let mut plan = read(vec![(vec![7, 8, 9], 1.0)]).with_slot();
        let content = [
            false, false, false, false, false, false, false, true, true, true,
        ];
        let supported = |token: u32| token >= 8;
        assert_eq!(plan.slot_word(supported, &content), Some(8));
        assert_eq!(plan.slot_word(supported, &content), Some(9));
        assert_eq!(plan.slot_word(supported, &content), None);
        // A content word the row does not hold is skipped, not emitted.
        let mut plan = read(vec![(vec![8, 9], 1.0)]).with_slot();
        assert_eq!(plan.slot_word(|_| false, &content), None);
    }

    #[test]
    fn the_content_schedule_advances_without_a_match() {
        let mut plan = read(vec![(vec![1, 2, 3], 1.0)]).with_content(1.0, 2);
        plan.observe(9, &[9], &[]);
        assert_eq!(plan.plans[0].pos, 1);
        assert!(plan.plans[0].alive);
        plan.observe(9, &[9, 9], &[]);
        plan.observe(9, &[9, 9, 9], &[]);
        assert!(!plan.plans[0].alive);
        assert_eq!(plan.mass, 0.0);
    }
}
