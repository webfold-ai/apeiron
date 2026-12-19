//! The served checkpoint's tokenizer.
//!
//! A GGUF carries its own `tokenizer.ggml.*` tables, so the listener can serve the artifact
//! without a sidecar `tokenizer.json`. The sidecar stays as an explicit override for a skeleton
//! that has no tokenizer metadata. The builder here emits the same document shape the crate's
//! byte-level BPE reader already accepts, so there is one tokenizer implementation, not two.
//!
//! Only the pre-tokenizers that are the cl100k shape are built: `qwen2` (one digit per piece) and
//! `llama-bpe`/`deepseek-llm` (runs up to three). A GGUF with another `tokenizer.ggml.pre` is
//! refused with the `--tokenizer` fallback named, never approximated.

use nous::format::bpe::Bpe;
use nous::format::gguf::{GVal, Gguf, GgufHeader};
use serde_json::{json, Map, Value};

/// Load the tokenizer: the explicit JSON when given, else the GGUF's own tables.
pub fn load(model: &str, explicit: Option<&str>) -> Result<Bpe, String> {
    if let Some(path) = explicit {
        return Bpe::from_tokenizer_json(path).map_err(|e| format!("{path}: {e}"));
    }
    let gguf = Gguf::open(model).map_err(|e| format!("{model}: {e:?}"))?;
    let document = from_gguf(&gguf.header)
        .ok_or_else(|| format!("{model} has no tokenizer.ggml.tokens; pass --tokenizer FILE"))??;
    Bpe::from_tokenizer_bytes(&document).map_err(|e| format!("{model}: {e}"))
}

/// The tokenizer document in the GGUF, or `None` when the model carries no token table.
fn from_gguf(header: &GgufHeader) -> Option<Result<Vec<u8>, String>> {
    let GVal::Arr(_, tokens) = header.meta("tokenizer.ggml.tokens")? else {
        return Some(Err("tokenizer.ggml.tokens is not an array".into()));
    };
    let merges = match header.meta("tokenizer.ggml.merges") {
        Some(GVal::Arr(_, merges)) => merges.as_slice(),
        Some(_) => return Some(Err("tokenizer.ggml.merges is not an array".into())),
        None => {
            return Some(Err(
                "tokenizer.ggml.tokens is present but tokenizer.ggml.merges is not; \
                 pass --tokenizer FILE"
                    .into(),
            ))
        }
    };
    let pre = header.meta_str("tokenizer.ggml.pre").unwrap_or(b"");
    // The type table decides which tokens are literals and which are padding; without it the
    // control tokens are BPE-split and the turn has no stop id, so refuse rather than guess.
    let types = match header.meta("tokenizer.ggml.token_type") {
        Some(GVal::Arr(_, types)) => types.as_slice(),
        Some(_) => return Some(Err("tokenizer.ggml.token_type is not an array".into())),
        None => {
            return Some(Err(
                "no tokenizer.ggml.token_type; pass --tokenizer FILE".into()
            ))
        }
    };

    let tokens = match string_array(tokens, "token") {
        Ok(tokens) => tokens,
        Err(e) => return Some(Err(e)),
    };
    if types.len() != tokens.len() {
        return Some(Err(format!(
            "tokenizer.ggml.token_type has {} entries for {} tokens",
            types.len(),
            tokens.len()
        )));
    }
    let merges = match string_array(merges, "merge") {
        Ok(merges) => merges,
        Err(e) => return Some(Err(e)),
    };
    Some(document(&tokens, &merges, types, pre))
}

/// Every entry of a GGUF string array, or the index of the first that is not a string.
fn string_array<'a>(values: &'a [GVal], name: &str) -> Result<Vec<&'a [u8]>, String> {
    let mut out = Vec::with_capacity(values.len());
    for (i, value) in values.iter().enumerate() {
        out.push(
            value
                .as_bytes()
                .ok_or_else(|| format!("{name} array entry {i} is not a string"))?,
        );
    }
    Ok(out)
}

/// Build the `tokenizer.json` document from the GGUF tables.
///
/// `types` is the GGUF token-type array: `CONTROL` (3) and `USER_DEFINED` (4) become added
/// tokens, matched literally before BPE. `UNUSED` (5) and `BYTE` (6) stay in the vocabulary but
/// are not literals.
fn document(
    tokens: &[&[u8]],
    merges: &[&[u8]],
    types: &[GVal],
    pre: &[u8],
) -> Result<Vec<u8>, String> {
    let digit_cap = match pre {
        b"qwen2" => 1,
        b"llama-bpe" | b"deepseek-llm" => 3,
        other => {
            return Err(format!(
                "tokenizer.ggml.pre {:?} is not a cl100k pre-tokenizer; pass --tokenizer FILE",
                String::from_utf8_lossy(other)
            ))
        }
    };
    // The port's pre-tokenizer is the cl100k shape; only the digit-run cap is read from the
    // declared pattern, so the pattern states the cap and nothing else.
    let pattern = if digit_cap == 1 {
        r"\p{N}".to_owned()
    } else {
        format!(r"\p{{N}}{{1,{digit_cap}}}")
    };

    let mut vocab = Map::new();
    for (id, token) in tokens.iter().enumerate() {
        let token =
            std::str::from_utf8(token).map_err(|e| format!("token {id} is not UTF-8: {e}"))?;
        // The reader's vocabulary is keyed by the token string, so a repeated string cannot keep
        // both ids; refuse instead of silently serving the later id.
        if vocab
            .insert(token.to_owned(), Value::from(id as u64))
            .is_some()
        {
            return Err(format!(
                "token {id} repeats {token:?} from an earlier id; pass --tokenizer FILE"
            ));
        }
    }

    let mut merge_list = Vec::with_capacity(merges.len());
    for (rank, merge) in merges.iter().enumerate() {
        let merge =
            std::str::from_utf8(merge).map_err(|e| format!("merge {rank} is not UTF-8: {e}"))?;
        merge_list.push(Value::from(merge));
    }

    let mut added_tokens = Vec::new();
    for (id, (token, kind)) in tokens.iter().zip(types).enumerate() {
        if matches!(kind.as_i64(), Some(3) | Some(4)) {
            let token = std::str::from_utf8(token)
                .map_err(|e| format!("added token {id} is not UTF-8: {e}"))?;
            added_tokens.push(json!({"content": token, "id": id}));
        }
    }

    serde_json::to_vec(&json!({
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": pattern}},
        "model": {"type": "BPE", "vocab": vocab, "merges": merge_list},
        "added_tokens": added_tokens,
    }))
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn types(kinds: &[i64]) -> Vec<GVal> {
        kinds.iter().map(|&k| GVal::Int(i128::from(k), 0)).collect()
    }

    #[test]
    fn the_gguf_tables_build_a_bpe_with_literals_and_merges() {
        let tokens: Vec<&[u8]> = vec![b"h", b"i", b"hi", b"<|im_end|>"];
        let merges: Vec<&[u8]> = vec![b"h i"];
        let kinds = types(&[1, 1, 1, 3]);
        let doc = document(&tokens, &merges, &kinds, b"qwen2").unwrap();
        let bpe = Bpe::from_tokenizer_bytes(&doc).unwrap();

        assert_eq!(bpe.encode("hi").unwrap(), vec![2]);
        assert_eq!(bpe.encode("<|im_end|>").unwrap(), vec![3]);
        assert_eq!(bpe.decode(&[2, 3]).unwrap(), "hi<|im_end|>");
        assert_eq!(bpe.eos_id(), Some(3));
    }

    #[test]
    fn an_unknown_pre_tokenizer_is_refused_with_the_fallback() {
        let tokens: Vec<&[u8]> = vec![b"h"];
        let kinds = types(&[1]);
        let error = document(&tokens, &[], &kinds, b"bert").unwrap_err();
        assert!(error.contains("--tokenizer"), "{error}");
    }

    #[test]
    fn unused_tokens_are_not_added_tokens() {
        let tokens: Vec<&[u8]> = vec![b"a", b"<unused>", b"<|im_end|>"];
        let kinds = types(&[1, 5, 3]);
        let doc = document(&tokens, &[], &kinds, b"qwen2").unwrap();
        let bpe = Bpe::from_tokenizer_bytes(&doc).unwrap();
        assert_eq!(bpe.special_id("<unused>"), None);
        assert_eq!(bpe.special_id("<|im_end|>"), Some(2));
    }

    #[test]
    fn a_user_defined_token_is_a_literal() {
        let tokens: Vec<&[u8]> = vec![b"a", b"<think>"];
        let kinds = types(&[1, 4]);
        let doc = document(&tokens, &[], &kinds, b"qwen2").unwrap();
        let bpe = Bpe::from_tokenizer_bytes(&doc).unwrap();
        assert_eq!(bpe.encode("<think>").unwrap(), vec![1]);
    }

    #[test]
    fn a_repeated_token_string_is_refused() {
        let tokens: Vec<&[u8]> = vec![b"a", b"a"];
        let kinds = types(&[1, 1]);
        let error = document(&tokens, &[], &kinds, b"qwen2").unwrap_err();
        assert!(error.contains("pass --tokenizer"), "{error}");
    }

    #[test]
    fn a_llama_bpe_pre_tokenizer_is_accepted() {
        let tokens: Vec<&[u8]> = vec![b"a"];
        let kinds = types(&[1]);
        assert!(document(&tokens, &[], &kinds, b"llama-bpe").is_ok());
    }
}
