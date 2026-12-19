//! The served checkpoint's own chat template.
//!
//! The template is read from the model, not chosen by a flag: `tokenizer.chat_template` in the
//! GGUF, else `chat_template` in the tokenizer JSON, else `tokenizer_config.json` beside it, else
//! an explicit `--chat-template` file. Rendering is minijinja, so a checkpoint's own loops,
//! conditions and special tokens run as written; there is no per-family branch in the listener.
//!
//! The BOS and EOS strings the template interpolates are the model's own tokens, read from
//! `tokenizer.ggml.bos_token_id`/`eos_token_id`; a template that writes `{{ bos_token }}` gets the
//! checkpoint's token, not an empty string.

use minijinja::Environment;
use nous::format::gguf::{GVal, Gguf, GgufHeader};
use serde_json::{json, Value};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// One checkpoint's chat contract: the template source and the two strings it may interpolate.
pub struct Chat {
    pub source: String,
    pub bos: String,
    pub eos: String,
    /// The GGUF's `tokenizer.ggml.eos_token_id`; the turn ends on it even when the token is not
    /// declared `CONTROL`.
    pub eos_id: Option<u32>,
}

/// Read the template and the special tokens from the model, its tokenizer, or an explicit file.
///
/// The GGUF is the first source because it is the artifact being served and a converted
/// checkpoint carries its template in `tokenizer.chat_template`. The tokenizer files are the
/// fallback for a model whose GGUF predates that key. An explicit template changes only the
/// source; the special tokens still come from the checkpoint.
pub fn resolve(
    model: &str,
    tokenizer: Option<&str>,
    override_path: Option<&str>,
) -> Result<Chat, String> {
    let gguf = Gguf::open(model).map_err(|e| format!("{model}: {e:?}"))?;
    let (bos, eos, eos_id) = special_tokens(&gguf.header, tokenizer);

    let source = if let Some(path) = override_path {
        std::fs::read_to_string(path).map_err(|e| format!("--chat-template {path}: {e}"))?
    } else if let Some(bytes) = gguf.header.meta_str("tokenizer.chat_template") {
        std::str::from_utf8(bytes)
            .map_err(|e| format!("{model}: tokenizer.chat_template is not UTF-8: {e}"))?
            .to_owned()
    } else if let Some(source) = tokenizer.and_then(template_from_tokenizer) {
        source
    } else {
        return Err(match tokenizer {
            Some(tokenizer) => {
                format!("no chat template in {model} or {tokenizer}; pass --chat-template FILE")
            }
            None => format!("no chat template in {model}; pass --chat-template FILE"),
        });
    };

    Ok(Chat {
        source,
        bos,
        eos,
        eos_id,
    })
}

/// The checkpoint's BOS and EOS strings: the GGUF ids mapped through its token table, with the
/// tokenizer config as the fallback for a checkpoint whose GGUF carries no ids.
fn special_tokens(header: &GgufHeader, tokenizer: Option<&str>) -> (String, String, Option<u32>) {
    let tokens = match header.meta("tokenizer.ggml.tokens") {
        Some(GVal::Arr(_, tokens)) => tokens.as_slice(),
        _ => &[],
    };
    let at = |key: &str| {
        header
            .meta_i64(key)
            .and_then(|id| usize::try_from(id).ok())
            .and_then(|id| tokens.get(id))
            .and_then(GVal::as_bytes)
            .and_then(|b| std::str::from_utf8(b).ok())
            .map(str::to_owned)
            .unwrap_or_default()
    };
    let mut bos = at("tokenizer.ggml.bos_token_id");
    let mut eos = at("tokenizer.ggml.eos_token_id");
    let eos_id = header
        .meta_i64("tokenizer.ggml.eos_token_id")
        .and_then(|id| u32::try_from(id).ok());
    if (bos.is_empty() || eos.is_empty()) && tokenizer.is_some() {
        if let Some(config) = tokenizer.and_then(read_config) {
            if bos.is_empty() {
                bos = token_field(&config, "bos_token").unwrap_or_default();
            }
            if eos.is_empty() {
                eos = token_field(&config, "eos_token").unwrap_or_default();
            }
        }
    }
    (bos, eos, eos_id)
}

/// `chat_template` from a tokenizer JSON, else the `tokenizer_config.json` beside it.
fn template_from_tokenizer(tokenizer: &str) -> Option<String> {
    from_json(tokenizer)
        .ok()
        .flatten()
        .or_else(|| read_config(tokenizer).and_then(|v| template_value(&v)))
}

/// `tokenizer_config.json` beside the tokenizer JSON.
fn read_config(tokenizer: &str) -> Option<Value> {
    let path = Path::new(tokenizer).with_file_name("tokenizer_config.json");
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// `bos_token`/`eos_token` from a tokenizer config: a bare string or `{"content": ...}`.
fn token_field(config: &Value, key: &str) -> Option<String> {
    match config.get(key)? {
        Value::String(s) => Some(s.clone()),
        value => value.get("content")?.as_str().map(str::to_owned),
    }
}

/// `chat_template` from a `tokenizer.json`/`tokenizer_config.json`; a named list prefers `default`.
fn from_json(path: &str) -> Result<Option<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let value: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    Ok(template_value(&value))
}

fn template_value(value: &Value) -> Option<String> {
    match value.get("chat_template")? {
        Value::String(s) => Some(s.clone()),
        Value::Array(items) => {
            let mut first = None;
            for item in items {
                if let Some(template) = item.get("template").and_then(Value::as_str) {
                    if item.get("name").and_then(Value::as_str) == Some("default") {
                        return Some(template.to_owned());
                    }
                    first.get_or_insert_with(|| template.to_owned());
                }
            }
            first
        }
        _ => None,
    }
}

/// Render the checkpoint's template for one OpenAI `messages` array.
///
/// The context carries the keys the common templates read: `messages`,
/// `add_generation_prompt`, `enable_thinking` (the `--think` dial), the checkpoint's own
/// `bos_token`/`eos_token`, and `tools` set to `null`. The model's own template decides whether
/// any of them is used.
pub fn render(chat: &Chat, messages: &[Value], think: bool) -> Result<String, String> {
    let mut env = Environment::new();
    // Checkpoint templates are written for Python's Jinja: `startswith`, `lstrip`, `split` and
    // the other string methods. `pycompat` supplies them without changing the template.
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("strftime_now", strftime_now);
    env.add_function("raise_exception", raise_exception);
    env.add_template("chat", &chat.source)
        .map_err(|e| format!("chat template: {e}"))?;
    let template = env
        .get_template("chat")
        .map_err(|e| format!("chat template: {e}"))?;
    template
        .render(json!({
            "messages": messages,
            "add_generation_prompt": true,
            "enable_thinking": think,
            "bos_token": chat.bos,
            "eos_token": chat.eos,
            // `null`, not `[]`: a template that tests `tools is not none` (the Llama 3.2
            // function-call variant) must not emit its tool preamble for a request with no
            // tools. The listener renders request tools into a system message instead.
            "tools": Value::Null,
        }))
        .map_err(|e| format!("chat template: {e}"))
}

/// Python Jinja templates call `raise_exception` for inputs their author refuses, such as a tool
/// call in a checkpoint that has no tool branch. The listener turns it into a 400, not a panic.
fn raise_exception(message: String) -> Result<String, minijinja::Error> {
    Err(minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        message,
    ))
}

/// `strftime_now` for the templates that stamp a date into the system turn. The directives the
/// common templates use are formatted; an unknown directive is passed through verbatim rather
/// than silently replaced with a date.
fn strftime_now(format: String) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_at(secs, &format)
}

/// Format a Unix time with the `strftime` directives a chat template writes.
fn format_at(secs: u64, format: &str) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const WEEKDAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let days = i64::try_from(secs / 86_400).unwrap_or(0);
    let sod = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    let (hour, minute, second) = (sod / 3_600, (sod % 3_600) / 60, sod % 60);
    let month_ix = usize::try_from(month).unwrap_or(1).saturating_sub(1);
    let weekday = usize::try_from((days + 4).rem_euclid(7)).unwrap_or(0);

    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{year:04}")),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('H') => out.push_str(&format!("{hour:02}")),
            Some('M') => out.push_str(&format!("{minute:02}")),
            Some('S') => out.push_str(&format!("{second:02}")),
            Some('b') => out.push_str(&MONTHS[month_ix][..3]),
            Some('B') => out.push_str(MONTHS[month_ix]),
            Some('a') => out.push_str(&WEEKDAYS[weekday][..3]),
            Some('A') => out.push_str(WEEKDAYS[weekday]),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's `civil_from_days`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = u64::try_from(z - era * 146_097).unwrap_or(0);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = i64::try_from(yoe).unwrap_or(0) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = u32::try_from(doy - (153 * mp + 2) / 5 + 1).unwrap_or(1);
    let month = u32::try_from(if mp < 10 { mp + 3 } else { mp - 9 }).unwrap_or(1);
    (if month <= 2 { year + 1 } else { year }, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(source: &str) -> Chat {
        Chat {
            source: source.to_owned(),
            bos: String::new(),
            eos: String::new(),
            eos_id: None,
        }
    }

    #[test]
    fn renders_a_chatml_template_with_the_generation_prompt() {
        let source = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
                      {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let messages = vec![json!({"role": "user", "content": "Hi"})];
        let out = render(&chat(source), &messages, false).unwrap();
        assert_eq!(
            out,
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn a_checkpoint_template_decides_the_thinking_block() {
        let source = "{% if add_generation_prompt %}<|im_start|>assistant\n\
                      {% if enable_thinking is defined and enable_thinking is false %}\
                      <think>\n\n</think>\n\n{% endif %}{% endif %}";
        let chat = chat(source);
        assert!(render(&chat, &[], false).unwrap().contains("<think>"));
        assert!(!render(&chat, &[], true).unwrap().contains("<think>"));
    }

    #[test]
    fn a_named_template_list_prefers_default() {
        let value = json!({"chat_template": [
            {"name": "tool_use", "template": "TOOL"},
            {"name": "default", "template": "DEFAULT"}
        ]});
        assert_eq!(template_value(&value).as_deref(), Some("DEFAULT"));
    }

    #[test]
    fn a_missing_template_is_none_not_a_panic() {
        assert_eq!(template_value(&json!({"chat_template": 7})), None);
        assert_eq!(template_value(&json!({})), None);
    }

    #[test]
    fn a_llama_template_renders_without_a_family_branch() {
        let source = "{% for message in messages %}{% set content = '<|start_header_id|>' + \
                      message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + \
                      '<|eot_id|>' %}{{ content }}{% endfor %}{% if add_generation_prompt %}\
                      {{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}";
        let messages = vec![json!({"role": "user", "content": "Hi"})];
        assert_eq!(
            render(&chat(source), &messages, false).unwrap(),
            "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn a_request_without_tools_renders_tools_as_none() {
        // Llama 3.2's template tests `tools is not none` in both the system and user-message
        // branches; an empty array is not none and would render its function-call preamble into
        // every request. Qwen2.5/Qwen3 test truthiness instead; `null` is false there too.
        let source = "{% set tools_in_user_message = tools_in_user_message | default(true) %}\
                      {% if tools is not none and not tools_in_user_message %}A{% endif %}\
                      {% if tools_in_user_message and not tools is none %}B{% endif %}\
                      {%- if tools %}C{% endif %}body";
        assert_eq!(render(&chat(source), &[], false).unwrap(), "body");
    }

    #[test]
    fn a_mistral_template_uses_its_own_markers() {
        let source = "{{ bos_token }}{% for message in messages %}\
                      {% if message['role'] == 'user' %}\
                      {{ '[INST] ' + message['content'] + ' [/INST]' }}\
                      {% elif message['role'] == 'assistant' %}\
                      {{ message['content'] + eos_token }}{% endif %}{% endfor %}";
        let messages = vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "Hello"}),
        ];
        let chat = Chat {
            source: source.to_owned(),
            bos: "<s>".into(),
            eos: "</s>".into(),
            eos_id: Some(1),
        };
        assert_eq!(
            render(&chat, &messages, false).unwrap(),
            "<s>[INST] Hi [/INST]Hello</s>"
        );
    }

    #[test]
    fn raise_exception_is_a_render_error_not_a_panic() {
        let error =
            render(&chat("{{ raise_exception('no tools here') }}"), &[], false).unwrap_err();
        assert!(error.contains("no tools here"), "{error}");
    }

    #[test]
    fn strftime_now_formats_the_common_directives() {
        assert_eq!(format_at(0, "%Y-%m-%d"), "1970-01-01");
        assert_eq!(format_at(0, "%d %b %Y"), "01 Jan 1970");
        assert_eq!(
            format_at(86_400 + 3_661, "%Y-%m-%d %H:%M:%S"),
            "1970-01-02 01:01:01"
        );
        assert_eq!(format_at(0, "%a %A %B"), "Thu Thursday January");
        assert_eq!(format_at(0, "100%%"), "100%");
        assert_eq!(format_at(0, "%q"), "%q");
    }

    #[test]
    fn a_tokenizer_config_token_is_a_bare_string_or_an_object() {
        assert_eq!(
            token_field(&json!({"bos_token": "<s>"}), "bos_token").as_deref(),
            Some("<s>")
        );
        assert_eq!(
            token_field(&json!({"eos_token": {"content": "</s>"}}), "eos_token").as_deref(),
            Some("</s>")
        );
        assert_eq!(token_field(&json!({}), "eos_token"), None);
    }
}
