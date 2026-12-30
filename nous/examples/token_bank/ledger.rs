//! The prompt entity ledger: the small working set a continuation must keep available.
//!
//! The extractor is a rule over the prompt text, not a dense encoder. It returns proper-name runs
//! (`Elon Musk`, `Pikachu`) and determiner phrases (`the man`, `the devil`), in that order. The
//! caller keeps only surfaces whose head token is a content token under the fitted unigram, so a
//! stop word cannot become an entity and the corpus frequency table replaces a hand-written stop
//! list.
//!
//! The ledger is the working-memory layer. The episode store is the rare-cue retrieval index in
//! `turns.rs`: it holds every training story, addressed by rare cues. The ledger holds at most
//! `MAX_ENTITIES` pointers into that store and one policy reads it: at a sentence boundary, if the
//! focus has not been mentioned for `interval` generated tokens, copy its surface. This is the
//! mention half of entity persistence; attributes, aliases and event boundaries are recorded by
//! the decoder's own output and are not yet read.

use crate::*;

/// The focus of attention: about four chunks (Cowan 2001), not the whole prompt.
pub(crate) const MAX_ENTITIES: usize = 4;

/// One entity slot. `surface` is what the mention policy emits; `tokens` is its encoding with a
/// leading space; `head_token` is the last word alone, which the decoder also emits without the
/// policy and which updates `last_at` when it does.
pub(crate) struct Entity {
    pub(crate) surface: String,
    pub(crate) tokens: Vec<u32>,
    pub(crate) head_token: u32,
    pub(crate) last_at: usize,
}

pub(crate) struct Ledger {
    pub(crate) entities: Vec<Entity>,
    pub(crate) focus: usize,
    pub(crate) interval: usize,
}

impl Ledger {
    pub(crate) fn empty(interval: usize) -> Self {
        Self {
            entities: Vec::new(),
            focus: 0,
            interval,
        }
    }

    /// Update the focus's last mention when the decoder emits its head word on its own.
    pub(crate) fn note(&mut self, token: u32, at: usize) {
        if let Some(entity) = self.entities.get_mut(self.focus) {
            if token == entity.head_token {
                entity.last_at = at;
            }
        }
    }
}

/// Sentence-initial words that are prompt instructions or function words, never the entity.
///
/// This is genre vocabulary, not a content lexicon: a `WritingPrompts` prompt opens with `Write`,
/// `Describe`, `Tell`, `Make`, `Based`, `Rumor`, `Every`, `After`, `By`, and a capitalized common
/// word after a `[WP]` tag is usually that instruction, not a name. A content-noun stop list
/// would be a different object and is not used; the fitted content mask does that work.
const NOT_A_NAME: &[&str] = &[
    "a", "after", "all", "an", "and", "as", "at", "based", "before", "but", "by", "can", "create",
    "describe", "do", "does", "every", "explain", "for", "from", "give", "he", "her", "here",
    "his", "how", "i", "if", "imagine", "in", "is", "it", "its", "list", "make", "my", "now", "of",
    "on", "or", "our", "respond", "rumor", "she", "so", "tell", "that", "the", "their", "then",
    "there", "these", "they", "this", "those", "to", "we", "what", "when", "where", "who", "why",
    "with", "write", "you", "your",
];

/// Candidate surfaces in salience order: proper-name runs first, then determiner phrases.
///
/// `Elon Musk`, `Ash Ketchum`, `Pikachu`, `the man`, `the devil`. A run must be immediately
/// adjacent capitalized words; a determiner phrase takes one following word and normalizes the
/// determiner to `the`, because the later mention is definite. The caller's content mask rejects
/// function words by frequency; [`NOT_A_NAME`] rejects the prompt's own instruction verbs, which
/// are rare enough to pass the mask.
pub(crate) fn surfaces(text: &str) -> Vec<String> {
    let body = text
        .strip_prefix("User:")
        .unwrap_or(text)
        .split("\n\nAssistant:")
        .next()
        .unwrap_or(text);
    let chars: Vec<char> = body.chars().collect();
    let mut names = Vec::new();
    let mut descriptions = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if !chars[i].is_alphabetic() {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && (chars[i].is_alphabetic() || chars[i] == '\'' || chars[i] == '’')
        {
            i += 1;
        }
        let word: String = chars[start..i].iter().collect();
        let lower = word.to_lowercase();
        let all_caps_short = word.len() <= 4 && word.chars().all(|ch| !ch.is_lowercase());
        if word.contains('\'') || word.contains('’') {
            continue;
        }
        let before = chars[..start]
            .iter()
            .rev()
            .find(|ch| !ch.is_whitespace())
            .copied();
        // A tag closes with `]`, but `[WP] America ...` still names America; a bracket is not a
        // sentence boundary. Quotes are, because dialogue commonly opens with a name.
        let sentence_start =
            before.is_none() || matches!(before, Some('.' | '!' | '?' | '\n' | '"' | '“' | '”'));
        if word.chars().next().is_some_and(char::is_uppercase)
            && !all_caps_short
            && !matches!(lower.as_str(), "the" | "a" | "an")
        {
            let mut end = i;
            let mut parts = vec![word.clone()];
            loop {
                let mut j = end;
                let mut spaces = 0usize;
                while j < chars.len() && chars[j] == ' ' {
                    j += 1;
                    spaces += 1;
                }
                if spaces != 1
                    || j >= chars.len()
                    || !chars[j].is_uppercase()
                    || !chars[j].is_alphabetic()
                {
                    break;
                }
                let word_start = j;
                while j < chars.len()
                    && (chars[j].is_alphabetic() || chars[j] == '\'' || chars[j] == '’')
                {
                    j += 1;
                }
                let next: String = chars[word_start..j].iter().collect();
                if next.contains('\'')
                    || next.contains('’')
                    || matches!(
                        next.to_lowercase().as_str(),
                        "i" | "the" | "a" | "an" | "his" | "her" | "their" | "my" | "your" | "our"
                    )
                {
                    break;
                }
                parts.push(next);
                end = j;
            }
            // A single capital at a sentence start is usually the sentence's first common word
            // (`Based`, `Every`, `Now`), not a name. A multiword run is still a name.
            if (parts.len() > 1 || !sentence_start) && !NOT_A_NAME.contains(&lower.as_str()) {
                names.push(parts.join(" "));
            }
            i = end;
            continue;
        }
        if matches!(lower.as_str(), "the" | "a" | "an") {
            let mut j = i;
            let mut words = Vec::new();
            while words.len() < 4 {
                let mut k = j;
                while k < chars.len() && chars[k] == ' ' {
                    k += 1;
                }
                if k == j {
                    break;
                }
                let word_start = k;
                while k < chars.len()
                    && (chars[k].is_alphabetic() || chars[k] == '\'' || chars[k] == '’')
                {
                    k += 1;
                }
                if k == word_start {
                    break;
                }
                let next: String = chars[word_start..k].iter().collect();
                if next.contains('\'') || next.contains('’') {
                    break;
                }
                words.push(next);
                j = k;
                if chars
                    .get(j)
                    .is_some_and(|ch| matches!(ch, '.' | '!' | '?' | ',' | ';' | ':'))
                {
                    break;
                }
            }
            if let Some(first) = words.first() {
                if first.chars().next().is_some_and(char::is_uppercase) {
                    names.push(first.clone());
                } else {
                    descriptions.push(format!("the {}", words.join(" ")));
                }
            }
        }
    }
    names.extend(descriptions);
    names
}

/// Capitalize the first character and keep the rest; the policy only fires at a sentence start.
pub(crate) fn sentence_case(surface: &str) -> String {
    let mut chars = surface.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

/// Build the ledger from the prompt text, the tokenizer and the fitted content mask.
///
/// The content mask is the corpus unigram's rare-token set: a surface whose head is a function
/// word does not enter the ledger. This is the only filter, so `the man` and `the problem` are
/// both admitted; the caller takes at most [`MAX_ENTITIES`] in salience order.
/// The noun a description contributes: the last content word before a closed-class stop.
///
/// `the small island` -> `island`, `the man is struggling` -> `man`, `the gift of space` -> `gift`.
/// The stop list is prepositions, copulas and relative pronouns, not a content lexicon; `and`
/// does not stop the scan, so `the first and only ability` -> `ability`.
fn head_word(surface: &str, bpe: &Bpe, content: &[bool], vocab: u32) -> Option<(String, u32)> {
    /// A preposition, copula or relative pronoun ends the noun phrase.
    const BREAK: &[&str] = &[
        "about", "above", "across", "after", "against", "along", "among", "around", "at", "before",
        "behind", "below", "beneath", "beside", "between", "beyond", "by", "can", "could", "did",
        "do", "does", "during", "except", "for", "from", "had", "has", "have", "in", "inside",
        "into", "is", "may", "might", "must", "near", "of", "off", "on", "onto", "outside", "over",
        "past", "should", "since", "that", "through", "to", "toward", "under", "until", "upon",
        "was", "were", "when", "where", "which", "who", "whom", "whose", "will", "with", "within",
        "without", "would",
    ];
    /// A conjunction or determiner inside a description is skipped, not a boundary.
    const SKIP: &[&str] = &["and", "or", "but", "the", "a", "an", "his", "her", "their"];
    /// The common adjectives that precede the head. No suffix rule: `her` and `over` are not
    /// adjectives, and a suffix rule would turn them into one.
    const ADJECTIVE: &[&str] = &[
        "above",
        "average",
        "big",
        "biggest",
        "black",
        "blue",
        "bright",
        "cold",
        "coldest",
        "dark",
        "dead",
        "entire",
        "federal",
        "few",
        "first",
        "good",
        "green",
        "high",
        "hot",
        "huge",
        "human",
        "intelligent",
        "last",
        "least",
        "little",
        "long",
        "low",
        "many",
        "more",
        "most",
        "new",
        "next",
        "old",
        "only",
        "other",
        "own",
        "real",
        "red",
        "same",
        "second",
        "serial",
        "short",
        "small",
        "third",
        "tiny",
        "true",
        "warm",
        "weird",
        "white",
        "whole",
        "young",
    ];
    let words: Vec<&str> = surface.split_whitespace().collect();
    let description = words
        .first()
        .is_some_and(|word| matches!(*word, "the" | "a" | "an"));
    let mut best = None;
    let scan = if description { &words[1..] } else { &words[..] };
    for word in scan {
        let lower = word.to_lowercase();
        if BREAK.contains(&lower.as_str()) {
            break;
        }
        if SKIP.contains(&lower.as_str()) || ADJECTIVE.contains(&lower.as_str()) {
            continue;
        }
        let ids = bpe.encode(&format!(" {word}")).ok()?;
        let &id = ids.last()?;
        // The mask is per token id, and `You` and `you` are different ids. A sentence-initial
        // capitalized function word (`You`, `Every`, `Now`) is common in its lowercase form, so
        // the lowercase id decides whether the word is an entity. The capitalized id is kept for
        // the mention timer, because that is what the decoder emits.
        let lower_ids = bpe.encode(&format!(" {lower}")).ok()?;
        let &lower_id = lower_ids.last()?;
        if lower_id >= vocab || !content.get(lower_id as usize).copied().unwrap_or(false) {
            continue;
        }
        if id < vocab && content.get(id as usize).copied().unwrap_or(false) {
            best = Some(((*word).to_string(), id));
            if description {
                return best;
            }
        }
    }
    best
}

pub(crate) fn from_prompt(
    prompt: &str,
    bpe: &Bpe,
    content: &[bool],
    interval: usize,
    vocab: u32,
) -> Result<Ledger, String> {
    let mut ledger = Ledger::empty(interval);
    for surface in surfaces(prompt) {
        let Some((head, head_id)) = head_word(&surface, bpe, content, vocab) else {
            continue;
        };
        let display = if surface
            .split_whitespace()
            .next()
            .is_some_and(|word| matches!(word, "the" | "a" | "an"))
        {
            format!("The {head}")
        } else {
            sentence_case(&surface)
        };
        let tokens = bpe
            .encode(&format!(" {display}"))
            .map_err(|error| error.to_string())?;
        if tokens.is_empty() || tokens.iter().any(|&id| id >= vocab) {
            continue;
        }
        if ledger
            .entities
            .iter()
            .any(|entity| entity.head_token == head_id)
        {
            continue;
        }
        ledger.entities.push(Entity {
            surface: display,
            tokens,
            head_token: head_id,
            last_at: 0,
        });
        if ledger.entities.len() >= MAX_ENTITIES {
            break;
        }
    }
    Ok(ledger)
}

#[cfg(test)]
mod tests {
    use super::surfaces;

    #[test]
    fn adjacent_capitals_are_one_name() {
        let found = surfaces("User: [WP] Elon Musk is Prometheus.\n\nAssistant:");
        assert_eq!(found.first().map(String::as_str), Some("Elon Musk"));
    }

    #[test]
    fn a_single_name_after_a_tag_survives() {
        assert_eq!(
            surfaces("User: [WP] America returns.\n\nAssistant:"),
            vec!["America"]
        );
    }

    #[test]
    fn an_instruction_verb_is_not_a_name() {
        let found = surfaces("User: [WP] Write a story about a man.\n\nAssistant:");
        assert!(!found.iter().any(|surface| surface == "Write"));
        assert!(found.iter().any(|surface| surface == "the man"));
    }

    #[test]
    fn a_determiner_phrase_does_not_hide_the_name() {
        let found = surfaces("User: [WP] The Shyamalan prompt.\n\nAssistant:");
        assert_eq!(found.first().map(String::as_str), Some("Shyamalan"));
    }
}
