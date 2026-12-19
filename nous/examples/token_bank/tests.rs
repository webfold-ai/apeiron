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
fn count_attention_reads_the_cut_as_a_distribution() {
    let attn = CountAttn::fit(&[&[6u32, 0, 3, 5, 0, 4, 0, 7]], 8, 12, 0.25).expect("lattice");
    let doc = [6u32, 0, 3, 5, 0, 4, 0, 7];
    let mut index = AttnDoc::default();
    for position in 0..=7 {
        index.push(&doc, position, &attn.lattice);
    }
    let mut scratch = AttnScratch::new();
    let read = attn
        .read(&index, &doc, 7, &mut scratch)
        .expect("the window reads");
    assert!(read.total > 0.0);
    let named: f64 = read.candidates.iter().map(|&(_, weight)| weight).sum();
    assert!(named <= read.total + 1e-12, "the row keeps its total");
    assert!(read.agreement > 0.0 && read.agreement <= 1.0);
    for pair in read.candidates.windows(2) {
        assert!(pair[0].1 >= pair[1].1, "weights are descending");
    }
    let base = 0.125;
    let mass: f64 = (0u32..8)
        .map(|y| CountAttn::prob(Some(&read), y, base))
        .sum();
    assert!(mass <= 1.0 + 1e-12, "the row is a distribution");
    assert!(mass > 0.0);
}

#[test]
fn the_generation_position_reads_the_fold_it_has_not_indexed() {
    // Generation indexes `0..doc.len()` and then reads at `doc.len()`, where no token of its own
    // exists. The query cell is the fold's current state, so the window must reach that position
    // rather than refuse it.
    let attn = CountAttn::fit(&[&[6u32, 0, 3, 5, 0, 4, 0, 7]], 8, 12, 0.25).expect("lattice");
    let doc = [6u32, 0, 3, 5, 0, 4, 0, 7];
    let mut index = AttnDoc::default();
    for position in 0..doc.len() {
        index.push(&doc, position, &attn.lattice);
    }
    let mut scratch = AttnScratch::new();
    let mut profile = Vec::new();
    let nearest = attn
        .window(&index, &doc, doc.len(), &mut profile)
        .expect("the next position reads");
    assert_eq!(profile.len(), doc.len(), "the whole window is weighted");
    assert!(nearest.is_finite());
    let read = attn
        .read_profile(&doc, doc.len(), &profile, nearest, &mut scratch)
        .expect("the read exists");
    assert!(read.total > 0.0);
}

#[test]
fn the_pool_at_one_fold_is_the_row() {
    let read = AttnRead {
        candidates: vec![(3, 0.5), (4, 0.25)],
        total: 1.0,
        agreement: 0.5,
        key_count: 2,
        distance: 0.1,
        alpha: 1.0,
    };
    let base = |token: u32| match token {
        3 => 0.2,
        4 => 0.1,
        5 => 0.05,
        _ => 0.02,
    };
    for y in 0u32..8 {
        let row = CountAttn::prob(Some(&read), y, base(y));
        let pooled = CountAttn::pool(&read, y, 1, base(y), base);
        assert!(
            (row - pooled).abs() < 1e-12,
            "candidate y {y}: row {row} vs pool {pooled}"
        );
    }
}

#[test]
fn the_pool_sharpens_the_correction() {
    let read = AttnRead {
        candidates: vec![(3, 0.5), (4, 0.25)],
        total: 1.0,
        agreement: 0.5,
        key_count: 2,
        distance: 0.1,
        alpha: 1.0,
    };
    let base = |token: u32| match token {
        3 => 0.2,
        4 => 0.2,
        _ => 0.02,
    };
    let ratio = |power: u32| {
        CountAttn::pool(&read, 3, power, base(3), base)
            / CountAttn::pool(&read, 4, power, base(4), base)
    };
    assert!(
        ratio(2) > ratio(1) * 1.5,
        "the fold sharpens the named ratio: {} then {}",
        ratio(1),
        ratio(2)
    );
}

#[test]
fn an_empty_window_backs_off_to_the_base() {
    let attn = CountAttn::fit(&[&[0u32, 1, 2, 3]], 8, 12, 0.25).expect("lattice");
    let doc = [0u32, 1, 2, 3];
    let mut index = AttnDoc::default();
    for position in 0..=3 {
        index.push(&doc, position, &attn.lattice);
    }
    let mut scratch = AttnScratch::new();
    assert!(attn.read(&index, &doc, 3, &mut scratch).is_some());
    assert!(attn.read(&index, &doc, 0, &mut scratch).is_none());
    assert_eq!(CountAttn::prob(None, 2, 0.125), 0.125);
}
