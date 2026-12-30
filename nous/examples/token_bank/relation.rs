//! Relation index and the relation evaluation subcommands.

use crate::*;

/// The shortest relation key indexed from a copula sentence side.
pub(crate) const REL_KEY_MIN: usize = 3;
/// The longest relation key. A question's suffix up to six tokens carries the relation
/// (`largest planet in the solar system`), and shorter keys cut the index.
pub(crate) const REL_KEY_MAX: usize = 6;
/// The longest sentence side indexed. A side is a subject or complement, not a paragraph.
pub(crate) const REL_SIDE_MAX: usize = 16;

/// One answer lane of a relation key: a stored span and how many copula sentences assert it.
#[derive(Clone, Copy)]
pub(crate) struct RelationCell {
    pub(crate) count: u32,
    pub(crate) offset: u32,
    pub(crate) len: u16,
}

/// A relation index: the complement side of a copula sentence maps to its subject.
///
/// A sentence `S is C` indexes every n-gram of `C` as a key whose answer is `S`. A question's
/// post-cue side is the relation it asks (`the capital of France`), and the read returns the entity
/// that has that relation (`Paris`). The reverse direction is not indexed: a bare entity such as
/// `a credit score` is a subject in `A credit score is based off ...`, and returning the predicate
/// would enumerate whatever property the corpus happens to assert, not the asked relation. The
/// cell guard is one key, one answer: if the corpus asserts two subjects for the same complement,
/// the read declines.
///
/// Only sentences with a copula cue (`is`, `was`, `are`, `were`, `=`) are indexed, and only a
/// question with a copula cue is read. That is the type check this stage can state: the read covers
/// the copula relation, and a `Who painted ...` question abstains instead of reading a portrait
/// sentence.
#[derive(Default)]
pub(crate) struct RelationIndex {
    /// Relation-key hash to the number of indexed sentence sides that contained it.
    pub(crate) totals: HashMap<u64, u32>,
    /// Relation-key hash to its answer lanes.
    pub(crate) cells: HashMap<u64, Vec<RelationCell>>,
    /// Stored answer spans, addressed by [`RelationCell::offset`].
    pub(crate) answers: Vec<u32>,
}

/// Whether a token is a copula cue the relation index reads.
pub(crate) fn relation_cue(bytes: &[u8]) -> bool {
    bytes == b" is" || bytes == b" was" || bytes == b" are" || bytes == b" were" || bytes == b" ="
}

/// Strip trailing punctuation-only tokens from a side.
pub(crate) fn trim_punct<'a>(tokens: &'a [u32], token_bytes: &[Vec<u8>]) -> &'a [u32] {
    let mut end = tokens.len();
    while end > 0
        && !token_bytes[tokens[end - 1] as usize]
            .iter()
            .any(u8::is_ascii_alphanumeric)
    {
        end -= 1;
    }
    &tokens[..end]
}

/// Cut a side at its first colon: a colon introduces a list or an apposition, not the relation
/// side. A side with no colon passes through.
pub(crate) fn cut_at_colon<'a>(tokens: &'a [u32], token_bytes: &[Vec<u8>]) -> &'a [u32] {
    match tokens
        .iter()
        .position(|&token| token_bytes[token as usize].contains(&b':'))
    {
        Some(end) => &tokens[..end],
        None => tokens,
    }
}

/// The end of the first clause of a complement: before the first conjunction or second cue.
pub(crate) fn clause_end(tokens: &[u32], token_bytes: &[Vec<u8>]) -> usize {
    for (index, &token) in tokens.iter().enumerate().skip(1) {
        let bytes = token_bytes[token as usize].as_slice();
        if bytes == b" and"
            || bytes == b" but"
            || bytes == b" or"
            || bytes == b";"
            || relation_cue(bytes)
        {
            return index;
        }
    }
    tokens.len()
}

/// Skip a leading `User:` or `Assistant:` marker, returning the first answer token.
///
/// The marker is matched by [`marker_start`], so a marker split over tokens (`Ass` `istant` `:`)
/// and a token that carries its own leading space both work.
pub(crate) fn skip_chat_marker(tokens: &[u32], token_bytes: &[Vec<u8>]) -> usize {
    let mut at = 0usize;
    while at < tokens.len()
        && token_bytes[tokens[at] as usize]
            .iter()
            .all(u8::is_ascii_whitespace)
    {
        at += 1;
    }
    if at >= tokens.len() {
        return at;
    }
    let Some(colon) = (at..tokens.len().min(at + 5))
        .find(|&index| token_bytes[tokens[index] as usize].contains(&b':'))
    else {
        return at;
    };
    if marker_start(tokens, colon, token_bytes, b"User").is_none()
        && marker_start(tokens, colon, token_bytes, b"Assistant").is_none()
    {
        return at;
    }
    at = colon + 1;
    while at < tokens.len()
        && token_bytes[tokens[at] as usize]
            .iter()
            .all(u8::is_ascii_whitespace)
    {
        at += 1;
    }
    at
}

/// Whether a side can be an answer entity: it has a content token and does not start with a
/// pronoun, wh-word or connective. A corpus sentence fragment such as `He` or `What` is not an
/// entity, and a relation read that returns one has not answered the question.
pub(crate) fn contentful_subject(side: &[u32], token_bytes: &[Vec<u8>]) -> bool {
    if side.is_empty()
        || !side.iter().any(|&token| {
            token_bytes[token as usize]
                .iter()
                .any(u8::is_ascii_alphanumeric)
        })
    {
        return false;
    }
    let first: Vec<u8> = token_bytes[side[0] as usize]
        .iter()
        .copied()
        .filter(|byte| !byte.is_ascii_whitespace())
        .map(|byte| byte.to_ascii_lowercase())
        .collect();
    !matches!(
        first.as_slice(),
        b"he"
            | b"she"
            | b"it"
            | b"they"
            | b"we"
            | b"you"
            | b"i"
            | b"this"
            | b"that"
            | b"these"
            | b"those"
            | b"there"
            | b"what"
            | b"who"
            | b"which"
            | b"when"
            | b"where"
            | b"why"
            | b"how"
            | b"and"
            | b"or"
            | b"but"
            | b"so"
            | b"then"
            | b"if"
            | b"as"
            | b"in"
            | b"on"
            | b"at"
            | b"by"
            | b"for"
            | b"from"
            | b"with"
    )
}

/// Whether a token is a function word that cannot end a relation side.
pub(crate) fn function_word(bytes: &[u8]) -> bool {
    let word: Vec<u8> = bytes
        .iter()
        .copied()
        .filter(|byte| !byte.is_ascii_whitespace())
        .map(|byte| byte.to_ascii_lowercase())
        .collect();
    matches!(
        word.as_slice(),
        b"the"
            | b"a"
            | b"an"
            | b"of"
            | b"in"
            | b"on"
            | b"at"
            | b"to"
            | b"for"
            | b"by"
            | b"with"
            | b"from"
            | b"and"
            | b"or"
            | b"is"
            | b"was"
            | b"are"
            | b"were"
            | b"that"
            | b"which"
            | b"who"
            | b"what"
            | b"when"
            | b"where"
            | b"why"
            | b"how"
            | b"this"
            | b"these"
            | b"those"
            | b"it"
            | b"its"
    )
}

/// Whether a token ends a sentence.
pub(crate) fn sentence_boundary(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .any(|&byte| byte == b'.' || byte == b'?' || byte == b'!' || byte == b'\n')
}

/// The last sentence of a prompt, excluding the punctuation that ends it.
///
/// A Dolly turn's user message can carry a paragraph of context before the question. The copula
/// cue that matters is the one in the final sentence; a cue in the context describes a different
/// subject and maps to a different relation.
pub(crate) fn last_sentence<'a>(question: &'a [u32], token_bytes: &[Vec<u8>]) -> &'a [u32] {
    let mut end = question.len();
    while end > 0
        && token_bytes[question[end - 1] as usize]
            .iter()
            .all(u8::is_ascii_whitespace)
    {
        end -= 1;
    }
    let mut seen_alnum = false;
    for index in (0..end).rev() {
        let bytes = token_bytes[question[index] as usize].as_slice();
        if bytes.iter().any(u8::is_ascii_alphanumeric) {
            seen_alnum = true;
        }
        if seen_alnum && index + 1 < end && sentence_boundary(bytes) {
            return &question[index + 1..end];
        }
    }
    &question[..end]
}

/// The question sentence of a prompt: the last sentence that ends in `?`, else the last sentence.
///
/// A Dolly turn carries the instruction first and its context after it, so the last sentence of
/// the turn is often context, not the question. The last question mark is the instruction the user
/// asked; a turn with no question mark is a statement and the last sentence is its content.
pub(crate) fn question_sentence<'a>(question: &'a [u32], token_bytes: &[Vec<u8>]) -> &'a [u32] {
    if let Some(mark) = question
        .iter()
        .rposition(|&token| token_bytes[token as usize].contains(&b'?'))
    {
        let mut start = 0usize;
        for index in (0..mark).rev() {
            if sentence_boundary(&token_bytes[question[index] as usize]) {
                start = index + 1;
                break;
            }
        }
        return &question[start..=mark];
    }
    last_sentence(question, token_bytes)
}

impl RelationIndex {
    /// Index every copula sentence in `docs`.
    pub(crate) fn fit(docs: &[&[u32]], token_bytes: &[Vec<u8>], stop: &[bool]) -> Self {
        let mut index = Self::default();
        let mut grams: Vec<u64> = Vec::new();
        for &doc in docs {
            let mut start = 0usize;
            for i in 0..doc.len() {
                if stop[doc[i] as usize] {
                    if i > start {
                        index.sentence(&doc[start..=i], token_bytes, &mut grams);
                    }
                    start = i + 1;
                }
            }
            if start < doc.len() {
                index.sentence(&doc[start..], token_bytes, &mut grams);
            }
        }
        index
    }

    /// The number of relation cells.
    pub(crate) fn cell_count(&self) -> usize {
        self.cells.values().map(Vec::len).sum()
    }

    /// Parse one copula sentence into `(subject, complement)`, the pair the index stores as
    /// complement -> subject. One cue per sentence: the first is the main copula. Later cues sit
    /// inside relative clauses, where the text before them is a fragment, not a subject.
    pub(crate) fn parse_relation<'a>(
        raw: &'a [u32],
        token_bytes: &[Vec<u8>],
    ) -> Option<(&'a [u32], &'a [u32])> {
        let at = skip_chat_marker(raw, token_bytes);
        let sentence = trim_tokens(&raw[at..], token_bytes);
        if sentence.len() <= REL_KEY_MIN
            || sentence
                .iter()
                .any(|&token| token_bytes[token as usize].contains(&b'?'))
        {
            return None;
        }
        let cue = sentence
            .iter()
            .position(|&token| relation_cue(&token_bytes[token as usize]))?;
        let subject = trim_punct(
            cut_at_colon(trim_tokens(&sentence[..cue], token_bytes), token_bytes),
            token_bytes,
        );
        let complement = trim_punct(
            cut_at_colon(trim_tokens(&sentence[cue + 1..], token_bytes), token_bytes),
            token_bytes,
        );
        let complement = &complement[..clause_end(complement, token_bytes)];
        if !contentful_subject(subject, token_bytes)
            || complement.is_empty()
            || subject.len() > REL_SIDE_MAX
            || complement.len() > REL_SIDE_MAX
        {
            return None;
        }
        Some((subject, complement))
    }

    pub(crate) fn sentence(&mut self, raw: &[u32], token_bytes: &[Vec<u8>], grams: &mut Vec<u64>) {
        if let Some((subject, complement)) = Self::parse_relation(raw, token_bytes) {
            self.side(complement, subject, grams);
        }
    }

    /// Index every n-gram of `key_side` as mapping to `answer`.
    pub(crate) fn side(&mut self, key_side: &[u32], answer: &[u32], grams: &mut Vec<u64>) {
        grams.clear();
        for width in REL_KEY_MIN..=REL_KEY_MAX.min(key_side.len()) {
            for window in key_side.windows(width) {
                grams.push(ngram_hash(window));
            }
        }
        grams.sort_unstable();
        grams.dedup();
        for &key in grams.iter() {
            *self.totals.entry(key).or_insert(0) += 1;
            let position = {
                let answers = &self.answers;
                self.cells.get(&key).and_then(|row| {
                    row.iter().position(|cell| {
                        let start = cell.offset as usize;
                        &answers[start..start + cell.len as usize] == answer
                    })
                })
            };
            if let Some(position) = position {
                let row = self.cells.get_mut(&key).expect("the row was just read");
                row[position].count += 1;
            } else {
                let offset = self.answers.len() as u32;
                self.answers.extend_from_slice(answer);
                self.cells.entry(key).or_default().push(RelationCell {
                    count: 1,
                    offset,
                    len: answer.len() as u16,
                });
            }
        }
    }

    /// Read the opposite side for the question's suffix after its last copula cue.
    ///
    /// The read key is the whole side, with no backoff to shorter suffixes. A 3-token suffix such
    /// as ` the` or ` of the` occurs in thousands of relation sides; the strict majority then picks
    /// an arbitrary phrase. The full side is the relation the question states, and an unseen full
    /// side abstains rather than answering a different relation.
    pub(crate) fn read(&self, question: &[u32], token_bytes: &[Vec<u8>]) -> Option<Vec<u32>> {
        let sentence = question_sentence(question, token_bytes);
        let cue = sentence
            .iter()
            .rposition(|&token| relation_cue(&token_bytes[token as usize]))?;
        let side = trim_punct(trim_tokens(&sentence[cue + 1..], token_bytes), token_bytes);
        if side.len() < REL_KEY_MIN {
            return None;
        }
        if function_word(&token_bytes[side[side.len() - 1] as usize]) {
            return None;
        }
        let hash = ngram_hash(side);
        let total = *self.totals.get(&hash)?;
        if total == 0 {
            return None;
        }
        let row = self.cells.get(&hash)?;
        // One key, one answer. If the corpus asserts two different complements for the same side,
        // the relation is ambiguous and the read declines; a majority vote would return the more
        // frequent predicate, which is not the asked one (`a credit score is based off ...` over
        // `a credit score is a numerical representation ...`). The policy is refusal over a guess.
        if row.len() != 1 {
            return None;
        }
        let cell = &row[0];
        let start = cell.offset as usize;
        Some(self.answers[start..start + cell.len as usize].to_vec())
    }
}

/// Lowercased alphanumeric words of a text, for text comparison across token boundaries.
pub(crate) fn text_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Lowercased alphanumeric words of a token span, for text comparison across token boundaries.
pub(crate) fn words(tokens: &[u32], token_bytes: &[Vec<u8>]) -> Vec<String> {
    let mut text = String::new();
    for &token in tokens {
        text.push_str(&String::from_utf8_lossy(&token_bytes[token as usize]));
    }
    text_words(&text)
}

/// Whether a declared answer and a corpus answer state different facts: neither's words contain
/// the other's. An answer contained in a longer one is the same fact at a finer granularity
/// (`New York` vs `New York City`), not a contradiction.
pub(crate) fn answers_contradict(declared: &str, corpus: &str) -> bool {
    let declared = text_words(declared);
    let corpus = text_words(corpus);
    !declared.is_empty()
        && !corpus.is_empty()
        && !contains_words(&declared, &corpus)
        && !contains_words(&corpus, &declared)
}

/// The value a corpus sentence asserts for the question's relation side, when the sentence scan
/// can read one. The scan covers the definition order `The capital of X is Y`, which the relation
/// index misses when `Y` is shorter than [`REL_KEY_MIN`]. It is used only to refuse a session
/// declaration, never to answer a question.
pub(crate) fn corpus_contradiction(
    fit: &[u32],
    ranges: &[(usize, usize)],
    question: &[u32],
    declared: &str,
    token_bytes: &[Vec<u8>],
    stop: &[bool],
    cue: &[bool],
) -> Option<String> {
    let sentence = question_sentence(question, token_bytes);
    let at = sentence
        .iter()
        .rposition(|&token| relation_cue(&token_bytes[token as usize]))?;
    let side = trim_punct(trim_tokens(&sentence[at + 1..], token_bytes), token_bytes);
    if side.len() < REL_KEY_MIN {
        return None;
    }
    let side_words = words(side, token_bytes);
    let mut value = None;
    let mut visited = 0usize;
    scan_corpus_sentences(fit, ranges, question, token_bytes, stop, cue, |span| {
        visited += 1;
        if let Some((subject, complement)) = RelationIndex::parse_relation(span, token_bytes) {
            let subject_words = words(subject, token_bytes);
            let complement_words = words(complement, token_bytes);
            let side_value = if contains_words(&subject_words, &side_words) {
                Some(complement)
            } else if contains_words(&complement_words, &side_words) {
                Some(subject)
            } else {
                None
            };
            if let Some(side_value) = side_value {
                value = Some(tokens_text(side_value, token_bytes));
                return true;
            }
        }
        visited >= 16
    });
    let value = value?;
    answers_contradict(declared, &value).then_some(value)
}

/// Whether `needle` occurs as a contiguous word sequence in `haystack`.
pub(crate) fn contains_words(haystack: &[String], needle: &[String]) -> bool {
    !needle.is_empty()
        && needle.len() <= haystack.len()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

/// One held-out relation outcome.
#[derive(Default, Clone, Copy)]
pub(crate) struct RelationStat {
    pub(crate) domain: u64,
    pub(crate) fired: u64,
    pub(crate) exact: u64,
    pub(crate) contained: u64,
    pub(crate) wrong: u64,
    pub(crate) abstain: u64,
}

/// Trim leading and trailing tokens that carry no alphanumeric byte.
pub(crate) fn content_span<'a>(tokens: &'a [u32], token_bytes: &[Vec<u8>]) -> &'a [u32] {
    let start = tokens
        .iter()
        .position(|&token| {
            token_bytes[token as usize]
                .iter()
                .any(u8::is_ascii_alphanumeric)
        })
        .unwrap_or(tokens.len());
    let mut end = tokens.len();
    while end > start
        && !token_bytes[tokens[end - 1] as usize]
            .iter()
            .any(u8::is_ascii_alphanumeric)
    {
        end -= 1;
    }
    &tokens[start..end]
}

/// The M5 held-out audit: fit the relation index on `--fit`, read every copula question in `--val`.
///
/// Correct means the read span occurs in the held-out answer's first line (`contained`); `exact`
/// additionally requires equality after trimming punctuation. The gates are coverage
/// `contained/domain >= 0.60`, precision `wrong/fired <= 0.05`, and `>= 0.95` abstain on two
/// unknown arms: the question's last content token replaced by an id absent from the fit stream,
/// and the question truncated to three tokens after its last copula cue (a known relation with no
/// operand, which the majority guard must decline).
pub(crate) fn eval_relation(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut fit_path = String::new();
    let mut val_path = String::new();
    let mut tokenizer = String::new();
    let mut show = 0usize;
    let mut it = args.iter().skip(2);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => fit_path.clone_from(value()?),
            "--val" => val_path.clone_from(value()?),
            "--tokenizer" => tokenizer.clone_from(value()?),
            "--show" => show = value()?.parse()?,
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if fit_path.is_empty() || val_path.is_empty() || tokenizer.is_empty() {
        return Err("eval-relation needs --fit, --val and --tokenizer".into());
    }
    let streams = load_eval_streams(&fit_path, &val_path, &tokenizer)?;
    let EvalStreams {
        token_bytes,
        fit,
        val,
        fit_ranges,
        val_ranges,
    } = streams;
    let stop: Vec<bool> = token_bytes
        .iter()
        .map(|bytes| bytes.iter().any(|&byte| byte == b'.' || byte == b'\n'))
        .collect();
    let fit_docs: Vec<&[u32]> = fit_ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let val_docs: Vec<&[u32]> = val_ranges.iter().map(|&(a, b)| &val[a..b]).collect();
    let started = Instant::now();
    let index = RelationIndex::fit(&fit_docs, &token_bytes, &stop);
    println!(
        "relation fit: {} keys, {} cells, {} answer tokens, {:.1}s on {} fit docs",
        index.totals.len(),
        index.cell_count(),
        index.answers.len(),
        started.elapsed().as_secs_f64(),
        fit_docs.len()
    );

    let mut stat = RelationStat::default();
    let mut turns = 0u64;
    let mut shown = 0usize;
    let mut unknown_questions: Vec<Vec<u32>> = Vec::new();
    for &doc in &val_docs {
        for turn in doc_turns(doc, &token_bytes) {
            turns += 1;
            let question = &doc[turn.question];
            let sentence = question_sentence(question, &token_bytes);
            let Some(cue) = sentence
                .iter()
                .rposition(|&token| relation_cue(&token_bytes[token as usize]))
            else {
                continue;
            };
            let reference = content_span(&doc[turn.full], &token_bytes);
            let reference_words = words(reference, &token_bytes);
            if reference_words.is_empty() {
                continue;
            }
            stat.domain += 1;
            if unknown_questions.len() < 100
                && sentence[cue + 1..]
                    .iter()
                    .filter(|&&token| {
                        token_bytes[token as usize]
                            .iter()
                            .any(u8::is_ascii_alphanumeric)
                    })
                    .count()
                    >= 4
            {
                unknown_questions.push(sentence.to_vec());
            }
            match index.read(sentence, &token_bytes) {
                Some(span) => {
                    let span = content_span(&span, &token_bytes);
                    stat.fired += 1;
                    let span_words = words(span, &token_bytes);
                    let exact = span_words == reference_words;
                    let contained = contains_words(&reference_words, &span_words);
                    if exact {
                        stat.exact += 1;
                    }
                    if contained {
                        stat.contained += 1;
                    } else {
                        stat.wrong += 1;
                        if shown < show {
                            shown += 1;
                            println!(
                                "  miss {} -> read {:?}, want {:?}",
                                tokens_text(question, &token_bytes),
                                tokens_text(span, &token_bytes),
                                tokens_text(reference, &token_bytes)
                            );
                        }
                    }
                }
                None => stat.abstain += 1,
            }
        }
    }
    if stat.domain == 0 {
        return Err("the val stream has no copula question with an answer".into());
    }
    let rate = |n: u64, d: u64| if d == 0 { 0.0 } else { n as f64 / d as f64 };
    let (precision_low, precision_high) = wilson(stat.contained, stat.fired);
    let (coverage_low, coverage_high) = wilson(stat.contained, stat.domain);
    println!(
        "relation eval: {turns} val turns, {} copula questions with an answer",
        stat.domain
    );
    println!(
        "fired {} = {:.4}, exact {} = {:.4}, contained {} = {:.4} [{:.4},{:.4}], wrong {} = {:.4}, \
         abstain {} = {:.4}",
        stat.fired,
        rate(stat.fired, stat.domain),
        stat.exact,
        rate(stat.exact, stat.domain),
        stat.contained,
        rate(stat.contained, stat.domain),
        coverage_low,
        coverage_high,
        stat.wrong,
        rate(stat.wrong, stat.domain),
        stat.abstain,
        rate(stat.abstain, stat.domain)
    );
    println!(
        "precision contained/fired {:.4} [{precision_low:.4},{precision_high:.4}], \
         coverage gate >= 0.60: {}, wrong/fired <= 0.05: {}",
        rate(stat.contained, stat.fired),
        stat.contained as f64 >= 0.60 * stat.domain as f64,
        rate(stat.wrong, stat.fired) <= 0.05
    );

    let mut seen = vec![false; token_bytes.len()];
    for &token in &fit {
        if token != u32::MAX {
            seen[token as usize] = true;
        }
    }
    let unknown = (0..token_bytes.len())
        .find(|&id| !seen[id] && token_bytes[id].iter().any(u8::is_ascii_alphanumeric));
    let mut unseen_fired = 0u64;
    let mut truncated_fired = 0u64;
    let mut unknown_n = 0u64;
    if let Some(unknown) = unknown {
        for question in &unknown_questions {
            unknown_n += 1;
            let Some(last) = question.iter().rposition(|&token| {
                token_bytes[token as usize]
                    .iter()
                    .any(u8::is_ascii_alphanumeric)
            }) else {
                continue;
            };
            let mut replaced = question.clone();
            replaced[last] = unknown as u32;
            if index.read(&replaced, &token_bytes).is_some() {
                unseen_fired += 1;
            }
            let Some(cue) = question
                .iter()
                .rposition(|&token| relation_cue(&token_bytes[token as usize]))
            else {
                continue;
            };
            let end = (cue + 1 + REL_KEY_MIN).min(question.len());
            if index.read(&question[..end], &token_bytes).is_some() {
                truncated_fired += 1;
            }
        }
    }
    if unknown_n == 0 {
        println!("unknowns: no unseen alphabetic token id in the stream; arm not run");
    } else {
        println!(
            "unknowns: unseen object fired {unseen_fired}/{unknown_n}, truncated relation fired \
             {truncated_fired}/{unknown_n}; gate >= 0.95 abstain: {}",
            unseen_fired * 20 <= unknown_n && truncated_fired * 20 <= unknown_n
        );
    }
    Ok(())
}

/// Dump tool-answerable relation cases from the fit corpus.
///
/// Each line is `question<TAB>answer`, where the relation index reads the answer from the exact
/// key the question states. The read is re-run on the question's own tokenization, so a case that
/// would not fire is not written.
pub(crate) fn dump_relations(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut fit_path = String::new();
    let mut val_path = String::new();
    let mut tokenizer = String::new();
    let mut out_path = String::new();
    let mut limit = 100usize;
    let mut it = args.iter().skip(2);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => fit_path.clone_from(value()?),
            "--val" => val_path.clone_from(value()?),
            "--tokenizer" => tokenizer.clone_from(value()?),
            "--out" => out_path.clone_from(value()?),
            "--limit" => limit = value()?.parse()?,
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if fit_path.is_empty() || val_path.is_empty() || tokenizer.is_empty() || out_path.is_empty() {
        return Err("dump-relations needs --fit, --val, --tokenizer and --out".into());
    }
    let bpe = Bpe::from_tokenizer_json(&tokenizer)?;
    let streams = load_eval_streams(&fit_path, &val_path, &tokenizer)?;
    let EvalStreams {
        token_bytes,
        fit,
        fit_ranges,
        ..
    } = streams;
    // `bpe.encode` can return an id above the stream's max id; decode the rest of the tokenizer's
    // vocabulary so a question token never indexes past the byte table.
    let mut token_bytes = token_bytes;
    for id in token_bytes.len()..bpe.vocab_size() {
        token_bytes.push(bpe.decode_bytes(&[id as u32])?);
    }
    let stop: Vec<bool> = token_bytes
        .iter()
        .map(|bytes| bytes.iter().any(|&byte| byte == b'.' || byte == b'\n'))
        .collect();
    let fit_docs: Vec<&[u32]> = fit_ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let index = RelationIndex::fit(&fit_docs, &token_bytes, &stop);
    let consider = |raw: &[u32]| -> Option<(String, String)> {
        let (subject, complement) = RelationIndex::parse_relation(raw, &token_bytes)?;
        if subject.len() > 6 || complement.len() < 2 || complement.len() > REL_SIDE_MAX {
            return None;
        }
        let side = tokens_text(complement, &token_bytes);
        let question = if side.starts_with(' ') {
            format!("What is{side}?")
        } else {
            format!("What is {side}?")
        };
        let ids = bpe.encode(&question).ok()?;
        if index.read(&ids, &token_bytes).as_deref() != Some(subject) {
            return None;
        }
        let answer = tokens_text(subject, &token_bytes).trim().to_string();
        if answer.is_empty()
            || answer.contains('\t')
            || answer.contains('\n')
            || question.contains('\t')
            || question.contains('\n')
        {
            return None;
        }
        if answer.split_whitespace().count() > 4
            || matches!(side.trim_end().chars().last(), Some(',' | ';' | ':'))
            || answer.contains([',', ';', ':'])
            || question.contains([',', ';', ':'])
            || answer
                .split_whitespace()
                .any(|word| word.eq_ignore_ascii_case("and"))
        {
            return None;
        }
        // Keep definition and relation shapes: a complement that starts with an article or a past
        // participle, not an adverb or a gerund fragment.
        let side_first = side
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if !(matches!(side_first.as_str(), "a" | "an" | "the" | "one")
            || side_first.ends_with("ed"))
        {
            return None;
        }
        // A list fragment such as `Actor 2` is not an answer entity; a bare year or number is.
        if subject.len() > 1
            && subject.iter().any(|&token| {
                tokens_text(&[token], &token_bytes)
                    .trim()
                    .chars()
                    .all(|c| c.is_ascii_digit() || c.is_ascii_whitespace())
            })
        {
            return None;
        }
        let first = answer
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if matches!(
            first.as_str(),
            "the"
                | "a"
                | "an"
                | "yes"
                | "no"
                | "later"
                | "input"
                | "verb"
                | "it"
                | "this"
                | "that"
                | "these"
                | "those"
                | "he"
                | "she"
                | "they"
                | "we"
                | "you"
                | "his"
                | "her"
                | "their"
                | "its"
                | "one"
                | "some"
                | "many"
                | "most"
                | "all"
                | "both"
                | "each"
                | "such"
                | "other"
                | "another"
                | "find"
                | "use"
                | "make"
                | "take"
                | "add"
                | "put"
                | "get"
                | "choose"
                | "consider"
                | "look"
                | "see"
                | "try"
                | "keep"
                | "do"
                | "set"
                | "turn"
                | "start"
                | "stop"
                | "avoid"
                | "ensure"
                | "remember"
                | "note"
                | "check"
                | "read"
                | "write"
        ) {
            return None;
        }
        if !answer
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            return None;
        }
        Some((question, answer))
    };
    let mut seen = HashSet::new();
    let mut lines = String::new();
    let mut count = 0usize;
    'docs: for doc in &fit_docs {
        let mut start = 0usize;
        for i in 0..=doc.len() {
            let boundary = i == doc.len() || stop[doc[i] as usize];
            if !boundary {
                continue;
            }
            if i > start {
                if let Some((question, answer)) = consider(&doc[start..i]) {
                    if seen.insert(question.clone()) {
                        lines.push_str(&question);
                        lines.push('\t');
                        lines.push_str(&answer);
                        lines.push('\n');
                        count += 1;
                        if count >= limit {
                            break 'docs;
                        }
                    }
                }
            }
            start = i + 1;
        }
    }
    std::fs::write(&out_path, lines)?;
    println!(
        "relations: {} keys, {} cells, wrote {count} cases to {out_path}",
        index.totals.len(),
        index.cell_count()
    );
    Ok(())
}
