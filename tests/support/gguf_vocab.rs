//! The model's own token pieces: the `tokenizer.ggml.tokens` array an apeiron GGUF carries, read
//! through `apeiron::format::gguf`, with the byte-level BPE detokenisation over it. The foreign
//! `tokenizer.json` reader is no longer part of the crate (483a2ed); the model file is the
//! tokenizer of record for the tests that feed fixed prompt ids.

use apeiron::format::gguf::{GVal, Gguf};

/// The token pieces of a GGUF, in id order.
pub struct Vocab {
    pieces: Vec<String>,
}

impl Vocab {
    /// The `tokenizer.ggml.tokens` string array of an opened GGUF, or `None` when the file
    /// carries no token array.
    #[must_use]
    pub fn of(gguf: &Gguf) -> Option<Vocab> {
        let Some(GVal::Arr(_, vals)) = gguf.header.meta("tokenizer.ggml.tokens") else {
            return None;
        };
        let pieces: Vec<String> = vals
            .iter()
            .map(|v| String::from_utf8_lossy(v.as_bytes().unwrap_or(&[])).into_owned())
            .collect();
        Some(Vocab { pieces })
    }

    /// The byte-level BPE text of `ids`: the pieces concatenated, the encoding's space marker
    /// `Ġ` read back as a space and `Ċ` as a newline.
    ///
    /// # Panics
    ///
    /// When an id leaves the vocabulary. The prompt ids are checked against the vocabulary and
    /// generated ids come from the model's head, so a panic names a broken fixture.
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            let piece = self
                .pieces
                .get(usize::try_from(id).expect("id fits usize"))
                .unwrap_or_else(|| panic!("id {id} left the vocabulary"));
            s.push_str(piece);
        }
        s.replace('Ġ', " ").replace('Ċ', "\n")
    }
}

/// The prompt ids fixture of the whole-model GPU tests: `tests/fixtures/qwen05b-prompts.ids`, one
/// line of whitespace-separated ids per prompt. Lines 0-4 are `gpu_decode_step`'s five prompts;
/// line 5 is `gpu_prefill_match`'s long prompt. The ids are the Qwen2.5 BPE of the prompts; the
/// tests check the round trip through the model's own pieces before any step runs.
///
/// # Panics
///
/// When a fixture line holds a token id that is not a `u32`.
#[must_use]
pub fn prompt_ids() -> Vec<Vec<u32>> {
    include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/qwen05b-prompts.ids"
    ))
    .lines()
    .map(|line| {
        line.split_whitespace()
            .map(|t| t.parse().expect("token id"))
            .collect()
    })
    .collect()
}
