//! Unit tests for the token bank probes.

use crate::*;

const USER: u32 = 0;
const COLON: u32 = 1;
const WHAT: u32 = 2;
const IS: u32 = 3;
const ASSISTANT: u32 = 4;
const THE: u32 = 5;
const PARIS: u32 = 6;
const BERLIN: u32 = 7;
const NEWLINE: u32 = 8;
const CAPITAL: u32 = 9;
const OF: u32 = 10;
const FRANCE: u32 = 11;
const A: u32 = 12;
const CREDIT: u32 = 13;
const SCORE: u32 = 14;
const BASED: u32 = 15;
const OFF: u32 = 16;
const INFO: u32 = 17;
const PERIOD: u32 = 18;
const QUESTION: u32 = 19;

fn token_bytes() -> Vec<Vec<u8>> {
    [
        "User",
        ":",
        " What",
        " is",
        "Assistant",
        " The",
        " Paris",
        " Berlin",
        "\n",
        " capital",
        " of",
        " France",
        " a",
        " credit",
        " score",
        " based",
        " off",
        " information",
        ".",
        "?",
    ]
    .iter()
    .map(|word| word.as_bytes().to_vec())
    .collect()
}

/// `User: What is` / `Assistant: The <answer>` with one answer token.
fn doc(answer: u32) -> Vec<u32> {
    vec![
        USER, COLON, WHAT, IS, ASSISTANT, COLON, THE, answer, NEWLINE,
    ]
}

fn table(answers: &[u32]) -> TurnTable {
    let docs: Vec<Vec<u32>> = answers.iter().map(|&answer| doc(answer)).collect();
    let refs: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
    TurnTable::fit(&refs, &token_bytes())
}

#[test]
fn doc_turns_caps_the_answer_and_keeps_the_full_line() {
    let mut doc = vec![USER, COLON, WHAT, IS, ASSISTANT, COLON, THE];
    doc.extend_from_slice(&[PARIS; 40]);
    doc.push(NEWLINE);
    let turns = doc_turns(&doc, &token_bytes());
    assert_eq!(turns.len(), 1);
    let turn = &turns[0];
    assert_eq!(&doc[turn.question.clone()], &[WHAT, IS]);
    assert_eq!(turn.answer.end - turn.answer.start, TURN_SPAN_MAX);
    assert_eq!(turn.full.end - turn.full.start, 1 + 40 + 1);
    assert!(doc[turn.full.clone()].starts_with(&doc[turn.answer.clone()]));
}

#[test]
fn a_shared_answer_prefix_with_two_spans_declines() {
    let table = table(&[PARIS, BERLIN]);
    assert!(table.read(&[WHAT, IS]).is_none());
}

#[test]
fn a_repeated_span_fires() {
    let table = table(&[PARIS, PARIS]);
    let probe = table
        .read(&[WHAT, IS])
        .expect("the repeated span is a strict majority of the answer lane");
    assert_eq!(probe.span, vec![THE, PARIS, NEWLINE]);
}

fn stop_words(token_bytes: &[Vec<u8>]) -> Vec<bool> {
    token_bytes
        .iter()
        .map(|bytes| bytes.iter().any(|&byte| byte == b'.' || byte == b'\n'))
        .collect()
}

#[test]
fn relation_index_reads_the_complement_relation() {
    let tb = token_bytes();
    let stop = stop_words(&tb);
    let sentence = vec![PARIS, IS, THE, CAPITAL, OF, FRANCE, PERIOD];
    let index = RelationIndex::fit(&[sentence.as_slice()], &tb, &stop);
    let question = vec![WHAT, IS, THE, CAPITAL, OF, FRANCE, QUESTION];
    assert_eq!(index.read(&question, &tb), Some(vec![PARIS]));
}

#[test]
fn relation_index_declines_two_answers_for_one_key() {
    let tb = token_bytes();
    let stop = stop_words(&tb);
    let docs = [
        vec![PARIS, IS, THE, CAPITAL, OF, FRANCE, PERIOD],
        vec![BERLIN, IS, THE, CAPITAL, OF, FRANCE, PERIOD],
    ];
    let refs: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
    let index = RelationIndex::fit(&refs, &tb, &stop);
    let question = vec![WHAT, IS, THE, CAPITAL, OF, FRANCE, QUESTION];
    assert!(index.read(&question, &tb).is_none());
}

#[test]
fn relation_index_does_not_answer_a_bare_subject() {
    let tb = token_bytes();
    let stop = stop_words(&tb);
    let sentence = vec![A, CREDIT, SCORE, IS, BASED, OFF, INFO, PERIOD];
    let index = RelationIndex::fit(&[sentence.as_slice()], &tb, &stop);
    let question = vec![WHAT, IS, A, CREDIT, SCORE, QUESTION];
    assert!(index.read(&question, &tb).is_none());
}

#[test]
fn relation_index_declines_a_key_ending_in_a_function_word() {
    let tb = token_bytes();
    let stop = stop_words(&tb);
    let sentence = vec![PARIS, IS, THE, CAPITAL, OF, PERIOD];
    let index = RelationIndex::fit(&[sentence.as_slice()], &tb, &stop);
    let question = vec![WHAT, IS, THE, CAPITAL, OF, QUESTION];
    assert!(index.read(&question, &tb).is_none());
}

#[test]
fn question_sentence_takes_the_last_question() {
    let tb = token_bytes();
    let text = vec![
        WHAT, IS, THE, CAPITAL, OF, FRANCE, QUESTION, PARIS, IS, THE, CAPITAL, OF, FRANCE, PERIOD,
    ];
    assert_eq!(
        question_sentence(&text, &tb),
        &[WHAT, IS, THE, CAPITAL, OF, FRANCE, QUESTION]
    );
}

#[test]
fn a_corpus_contradiction_is_a_different_fact() {
    assert!(answers_contradict("Berlin", "Paris"));
    assert!(answers_contradict("Berlin.", " Paris "));
    assert!(!answers_contradict("Paris", "Paris."));
    assert!(!answers_contradict("New York", "New York City"));
    assert!(!answers_contradict("", "Paris"));
}

#[test]
fn a_corpus_sentence_refuses_a_false_declaration() {
    let tb = token_bytes();
    let stop = stop_words(&tb);
    let cue: Vec<bool> = tb.iter().map(|bytes| bytes.as_slice() == b" is").collect();
    let fit = vec![THE, CAPITAL, OF, FRANCE, IS, PARIS, PERIOD];
    let ranges = vec![(0, fit.len())];
    let question = vec![WHAT, IS, THE, CAPITAL, OF, FRANCE, QUESTION];
    assert_eq!(
        corpus_contradiction(&fit, &ranges, &question, "Berlin", &tb, &stop, &cue),
        Some(" Paris".to_string())
    );
    assert_eq!(
        corpus_contradiction(&fit, &ranges, &question, "Paris", &tb, &stop, &cue),
        None
    );
    let other = vec![WHAT, IS, THE, CAPITAL, OF, BERLIN, QUESTION];
    assert_eq!(
        corpus_contradiction(&fit, &ranges, &other, "Bonn", &tb, &stop, &cue),
        None,
        "a question the corpus cannot read has no contradiction"
    );
}

#[test]
fn head_admission_needs_a_hundred_fires_and_precision() {
    assert!(head_admitted(100, 1.0));
    assert!(head_admitted(150, 0.95));
    assert!(!head_admitted(85, 1.0));
    assert!(!head_admitted(100, 0.50));
    assert!(!head_admitted(6, 0.50));
}

#[test]
fn count_attention_reads_the_exact_row_not_a_one_hot() {
    let mut unigram = vec![1u32; 8];
    unigram[0] = 3;
    let attn = CountAttn {
        precision: vec![0.0; ATTN_CELLS * ATTN_BUCKETS.len()],
        unigram,
        bigram: std::collections::HashMap::new(),
        total: 10,
        alpha: 1.0,
    };
    // The key `0` occurs at 1, 4 and 6; the earlier two continuations are 3 and 4.
    let doc = [9u32, 0, 3, 8, 0, 4, 0, 7];
    let mut index = AttnDoc::default();
    for position in 0..7 {
        index.push(&doc, position);
    }
    let read = attn.read(&index, &doc, 7).expect("the repeated key fires");
    assert_eq!(read.candidates.len(), 2, "both continuations are named");
    assert_eq!(read.total, 2, "the row is the exact count row");
    let counts: u32 = read.candidates.iter().map(|&(_, count)| count).sum();
    assert_eq!(counts, read.total);
    assert!((read.agreement - 0.5).abs() < 1e-12);
    for pair in read.candidates.windows(2) {
        assert!(pair[0].1 >= pair[1].1, "counts are descending");
    }
    let base = 0.125;
    let total: f64 = (0u32..8)
        .map(|y| CountAttn::prob(Some(&read), y, base))
        .sum();
    assert!(
        (total - 1.0).abs() < 1e-12,
        "the exact row plus one pseudo-count of base is a distribution"
    );
}

#[test]
fn the_read_offset_is_one_token() {
    // The key `0` at 1 is followed by `3`; at read offset two the row would name `8` and `5`.
    let attn = CountAttn {
        precision: vec![0.0; ATTN_CELLS * ATTN_BUCKETS.len()],
        unigram: vec![1; 8],
        bigram: std::collections::HashMap::new(),
        total: 8,
        alpha: 1.0,
    };
    let doc = [9u32, 0, 3, 8, 0, 5, 0, 7];
    let mut index = AttnDoc::default();
    for position in 0..7 {
        index.push(&doc, position);
    }
    let read = attn.read(&index, &doc, 7).expect("the repeated key fires");
    let mut named: Vec<u32> = read.candidates.iter().map(|&(token, _)| token).collect();
    named.sort_unstable();
    assert_eq!(
        named,
        vec![3, 5],
        "the row is the next token, not the token after it"
    );
}

#[test]
fn the_pseudo_count_sets_the_base_share() {
    let read = AttnRead {
        candidates: vec![(3, 2)],
        total: 2,
        agreement: 1.0,
        key_count: 3,
        cell: 0,
        alpha: 8.0,
    };
    // The row supplies 2/10 of the mass and the base supplies 8/10.
    assert!((CountAttn::prob(Some(&read), 3, 0.25) - (0.2 + 0.8 * 0.25)).abs() < 1e-12);
    assert!((CountAttn::prob(Some(&read), 4, 0.25) - 0.8 * 0.25).abs() < 1e-12);
}

#[test]
fn an_empty_fire_set_backs_off_to_the_base() {
    let attn = CountAttn {
        precision: vec![0.0; ATTN_CELLS * ATTN_BUCKETS.len()],
        unigram: vec![0; 8],
        bigram: std::collections::HashMap::new(),
        total: 1,
        alpha: 1.0,
    };
    let doc = [0u32, 1, 2, 3];
    let mut index = AttnDoc::default();
    for position in 0..3 {
        index.push(&doc, position);
    }
    assert!(attn.read(&index, &doc, 3).is_none());
    assert_eq!(CountAttn::prob(None, 2, 0.125), 0.125);
}
