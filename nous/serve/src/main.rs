//! An OpenAI-compatible `/v1/chat/completions` endpoint over the apeiron engine.
//!
//! This is the embedding application's listener: the apeiron crate itself opens
//! no socket (`SECURITY.md`, "No network listener"). It exists so Intent's
//! `local` provider (`crates/intent-agent/src/providers/local.rs` in the intent
//! repository) can point at a full Qwen3 pack served from this machine.
//!
//! Run:
//! `cargo run --release -- --model skeleton.gguf --pack model.nqp \
//!    --bind 127.0.0.1:8080`
//! The chat template and the tokenizer are read from the model; `--tokenizer`
//! and `--chat-template` override them for a skeleton that carries neither.
//!
//! Supported routes:
//! - `POST /v1/chat/completions` — `messages` in, greedy completion out; `stream`
//!   selects SSE (`data: {...}` … `data: [DONE]`) or one JSON body.
//! - `GET /v1/models` — the served model id, for clients that probe it.
//! - `GET /health` — `ok`.
//!
//! Domain: greedy sampling only (`temperature` and `top_p` are accepted and
//! ignored; `tools` are folded into a leading system text block). `n`, `seed`,
//! `response_format`, `tool_choice`, the penalties, `logprobs` and
//! `stream_options` are ignored; `max_tokens: 0` is a 400. A request's decoded
//! output is capped by `--max-tokens` regardless of the ceiling the client
//! sends, because the KV state is allocated up front. One request is decoded at
//! a time.

use std::error::Error;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nous::engine::loader::Engine;
use nous::engine::prefix::{prefill_with_cache_mode, PrefixCache};
use nous::engine::{KernelMode, Recirculation};
use nous::format::bpe::Bpe;
use nous::format::nq;
use serde_json::{json, Value};

mod template;
mod tokenizer;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

struct Args {
    model: String,
    pack: Option<String>,
    tokenizer: Option<String>,
    bind: String,
    model_name: String,
    kernel: KernelMode,
    max_tokens: usize,
    think: bool,
    /// A Jinja template file; `None` reads the model's own `tokenizer.chat_template`.
    chat_template: Option<String>,
    warmup: bool,
    /// Participants for the CPU pool; `None` leaves `APEIRON_THREADS`/the crate default. A game
    /// co-tenant wants one core left for the renderer, so this is the flag a client sets.
    threads: Option<usize>,
    /// Serve only the conversation, not Intent's assembled system prompt. The
    /// loop and its transport stay real; the prompt the model reads is the
    /// user's text alone. A demo for a small KV/memory budget, not the default.
    drop_system: bool,
    /// End the turn at the first `.`, `!`, `?` or newline. The base checkpoint
    /// does not emit `<|im_end|>` on its own, and a length cut is a turn error
    /// in Intent; this is an explicit stop rule for the hello demo.
    stop_at_sentence: bool,
    /// Replaces every system/developer message with this one line. The compact
    /// counterpart of `--drop-system`: the model still gets an instruction, not
    /// Intent's 2.6k-token assembled prompt.
    system: Option<String>,
    /// Keep the KV planes in one writable cache file instead of anonymous memory.
    /// The file is recreated at each request's capacity; the kernel page cache is
    /// the hot pool, so resident anonymous memory no longer scales with context.
    kv_file: Option<String>,
    /// Enable the exact-on-certificate block index over blocks of this many
    /// positions. 0 (the default) keeps the full-scan read.
    kv_block: usize,
    /// Byte budget of the solved-prefix table, in MiB; 0 disables storage. The table holds one
    /// KV snapshot per prompt and resumes the longest matching prefix, so a repeated prompt
    /// skips its prefill.
    prefix_mb: usize,
    /// Pin cached states to this many positions. 0 leaves the choice to startup: it pins 2,048
    /// when `--prefix-mb` holds that snapshot, otherwise it keeps each request's own capacity and
    /// warns. A growing session only reuses a snapshot whose capacity covers the new prompt, so a
    /// pinned capacity is what makes successive turns hit. The live state is allocated at this
    /// capacity too, so this is the memory dial.
    prefix_ctx: usize,
    /// Reserve at least this many KV positions for every request, independent of the prompt. The
    /// state is allocated at this capacity for the turn (owned, or the `--kv-file` extent) and
    /// released when the turn ends; positions past the prompt are untouched. This is the M1 dial:
    /// a turn can be measured with the full context resident. 0 keeps the request's own capacity.
    /// A value above the model's declared context is refused at startup.
    context: usize,
    /// Numerical carrier of the owned KV cache: `i8` (the serving default), `f16`, `f32` or
    /// `q32`. `i8` stores one signed code per component and one binary32 scale per row, about
    /// 3.8× smaller than `f32`; `f16` is the half-width carrier. The engine dial is
    /// `APEIRON_KV_CARRIER`; this flag sets it before the first allocation so the prefix pin and
    /// the live state agree. `--kv-file` supports only `q32`/`f32` and refuses the other values.
    kv_carrier: String,
    /// The opt-in Recirculation dial: `alpha,source,dest` (e.g. `0.09,15,8`). OFF by default.
    /// Prefill becomes token-at-a-time when it is on, so it is a research dial, not a serving
    /// default; the KV block index and the prefix cache are refused with it.
    recirc: Option<String>,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from<I: IntoIterator<Item = String>>(args: I) -> Result<Args, Box<dyn Error>> {
    let mut a = Args {
        model: String::new(),
        pack: None,
        tokenizer: None,
        bind: "127.0.0.1:8080".to_string(),
        model_name: "nq-qwen3".to_string(),
        kernel: KernelMode::Q8Act,
        max_tokens: 256,
        think: false,
        chat_template: None,
        warmup: true,
        threads: None,
        drop_system: false,
        stop_at_sentence: false,
        system: None,
        kv_file: None,
        kv_block: 0,
        prefix_mb: 512,
        prefix_ctx: 0,
        context: 0,
        kv_carrier: "i8".to_string(),
        recirc: None,
    };
    let mut it = args.into_iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => a.model = val()?,
            "--pack" => a.pack = Some(val()?),
            "--tokenizer" => a.tokenizer = Some(val()?),
            "--bind" => a.bind = val()?,
            "--model-name" => a.model_name = val()?,
            "--max-tokens" => a.max_tokens = val()?.parse()?,
            "--kernel" => {
                a.kernel = match val()?.as_str() {
                    "exact" => KernelMode::Exact,
                    "q8act" => KernelMode::Q8Act,
                    other => return Err(format!("--kernel is q8act|exact, got {other:?}").into()),
                }
            }
            "--think" => a.think = true,
            "--chat-template" => a.chat_template = Some(val()?),
            "--threads" => a.threads = Some(val()?.parse()?),
            "--no-warmup" => a.warmup = false,
            "--drop-system" => a.drop_system = true,
            "--stop-at-sentence" => a.stop_at_sentence = true,
            "--system" => a.system = Some(val()?),
            "--kv-file" => a.kv_file = Some(val()?),
            "--kv-block" => a.kv_block = val()?.parse()?,
            "--prefix-mb" => a.prefix_mb = val()?.parse()?,
            "--prefix-ctx" => a.prefix_ctx = val()?.parse()?,
            "--context" => a.context = val()?.parse()?,
            "--kv-carrier" => a.kv_carrier = val()?,
            "--recirc" => a.recirc = Some(val()?),
            "-h" | "--help" => {
                println!(
                    "nq-serve --model <gguf> [--pack <nqp>] [--tokenizer <json>] \
                     [--bind 127.0.0.1:8080] [--model-name nq-qwen3] \
                     [--max-tokens 256] [--kernel q8act|exact] [--think] [--no-warmup] \
                     [--chat-template PATH] [--threads N] \
                     [--drop-system] [--stop-at-sentence] [--system TEXT] \
                     [--kv-file PATH] [--kv-block N] [--prefix-mb N] [--prefix-ctx N] \
                     [--context N] [--kv-carrier i8|f16|f32|q32] [--recirc alpha,source,dest]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if a.model.is_empty() {
        return Err("--model is required".into());
    }
    if a.max_tokens == 0 {
        return Err("--max-tokens must be positive".into());
    }
    if a.threads == Some(0) {
        return Err("--threads must be positive".into());
    }
    check_kv_carrier(&a.kv_carrier, a.kv_file.as_deref())?;
    if a.recirc.is_some() && (a.kv_block > 0 || a.prefix_mb > 0) {
        return Err("--recirc is not served with --kv-block or a prefix cache".into());
    }
    Ok(a)
}

/// Refuse an unknown KV carrier, and an `i8`/`f16` carrier on the file-backed path, which only
/// implements the Q32.32 and binary32 planes.
fn check_kv_carrier(carrier: &str, kv_file: Option<&str>) -> Result<(), String> {
    if !matches!(carrier, "i8" | "f16" | "f32" | "q32") {
        return Err(format!("--kv-carrier is i8|f16|f32|q32, got {carrier:?}"));
    }
    if kv_file.is_some() && !matches!(carrier, "f32" | "q32") {
        return Err(format!(
            "--kv-file supports q32|f32, not {carrier}; use an owned cache for {carrier}"
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nq-serve: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = parse_args()?;
    // The pool reads this at first use, before the warmup. A literal env assignment is the one
    // dial the engine already exposes, so the flag does not add a second threading path.
    if let Some(n) = args.threads {
        std::env::set_var("APEIRON_THREADS", n.to_string());
    }
    // The engine reads the carrier once, at the first `KvState` allocation. Set both dials here:
    // the KV dial for owned states and the older F32 dial for the file-backed path.
    std::env::set_var("APEIRON_KV_CARRIER", &args.kv_carrier);
    if matches!(args.kv_carrier.as_str(), "q32" | "f32") {
        std::env::set_var(
            "APEIRON_F32_CARRIER",
            if args.kv_carrier == "q32" { "0" } else { "1" },
        );
    }
    let chat = template::resolve(
        &args.model,
        args.tokenizer.as_deref(),
        args.chat_template.as_deref(),
    )?;
    eprintln!("template      {} bytes", chat.source.len());
    let t0 = Instant::now();
    let bpe = tokenizer::load(&args.model, args.tokenizer.as_deref())?;
    let mut engine = match &args.pack {
        Some(path) => {
            let pack = nq::open(path).map_err(|e| e.to_string())?;
            eprintln!(
                "pack          {} linears, {:.6} b/w",
                pack.linears.len(),
                pack.bits_per_weight().unwrap_or(0.0)
            );
            Engine::open_with_nq(&args.model, pack)?
        }
        None => Engine::open(&args.model)?,
    };
    if let Some(spec) = &args.recirc {
        let r = Recirculation::from_spec(spec)?;
        eprintln!(
            "recirculation alpha {:.6} source {} dest {} block {} (blockwise prefill)",
            r.alpha as f64 / 4_294_967_296.0,
            r.source,
            r.dest,
            r.block
        );
        engine.config.recirculation = Some(r);
    }
    eprintln!(
        "loaded        {} layers, vocab {}, {:.3} s",
        engine.config.n_layer,
        engine.config.vocab_size,
        t0.elapsed().as_secs_f64()
    );
    match engine.decode_state(1) {
        Ok(kv) => {
            let per = kv.bytes_per_position();
            eprintln!(
                "kv            {} {} B/position, {} MiB at 2048",
                args.kv_carrier,
                per,
                per.saturating_mul(2048) / (1024 * 1024)
            );
        }
        Err(e) => eprintln!("kv            {} (no state): {e}", args.kv_carrier),
    }
    if args.context > 0 {
        let declared = engine.config.context_length;
        if declared != 0 && args.context > declared {
            return Err(format!(
                "--context {} is above the model's declared {} positions",
                args.context, declared
            )
            .into());
        }
        eprintln!("context       reserve {} positions", args.context);
    }
    if args.warmup {
        warm(&engine, &bpe, args.kernel, args.kv_file.as_deref())?;
    }
    // A `KvState` snapshot carries no affine layer state; refuse the cache once, not per request.
    if engine.config.affine.is_some() && args.prefix_mb > 0 {
        eprintln!("prefix        off: the model carries affine layer state");
        args.prefix_mb = 0;
    }
    // Pin 2k positions when the budget holds that snapshot. Without a pinned capacity every
    // growing turn allocates at its own length and the next, longer turn cannot reuse the
    // snapshot; pinning costs the live state the same capacity, so it is only taken when it fits.
    if args.prefix_mb > 0 && args.prefix_ctx == 0 {
        if let Ok(kv) = engine.decode_state(1) {
            let pin = 2_048usize;
            let budget = args.prefix_mb.saturating_mul(1024 * 1024);
            let need = kv.bytes_per_position().saturating_mul(pin);
            if need <= budget {
                args.prefix_ctx = pin;
                eprintln!("prefix        pinned {pin} positions ({need} B)");
            } else {
                eprintln!(
                    "prefix        not pinned: {pin} positions need {need} B of {} B; growing \
                     turns miss (raise --prefix-mb or pass --prefix-ctx)",
                    args.prefix_mb
                );
            }
        }
    }
    // The auto pin above is the one `--prefix-ctx` value that can exceed a small checkpoint's
    // declaration without being written on the command line.
    if args.prefix_mb > 0 && args.prefix_ctx > 0 {
        let declared = engine.config.context_length;
        if declared != 0 && args.prefix_ctx > declared {
            return Err(format!(
                "prefix context {} is above the model's declared {} positions",
                args.prefix_ctx, declared
            )
            .into());
        }
    }
    let listener = TcpListener::bind(&args.bind)?;
    eprintln!(
        "listening     http://{}/v1  model={} kernel={:?} max_tokens={} think={}",
        args.bind, args.model_name, args.kernel, args.max_tokens, args.think
    );
    let stop = stop_ids(&bpe, chat.eos_id);
    let server = Serve {
        engine: &engine,
        bpe: &bpe,
        args: &args,
        chat: &chat,
        stop: &stop,
    };
    let mut prefix = PrefixCache::new(args.prefix_mb.saturating_mul(1024 * 1024));
    eprintln!(
        "prefix        {} MiB, block {} positions",
        args.prefix_mb,
        prefix.block_size()
    );
    for conn in listener.incoming() {
        match conn {
            Ok(mut stream) => {
                if let Err(e) = serve_one(&server, &mut prefix, &mut stream) {
                    eprintln!("request       failed: {e}");
                }
            }
            Err(e) => eprintln!("accept        failed: {e}"),
        }
    }
    Ok(())
}

/// Read every projection once so the first real request finds the pack in page
/// cache; `--no-warmup` leaves that cost on the first request.
fn warm(
    engine: &Engine,
    bpe: &Bpe,
    mode: KernelMode,
    kv_file: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // More than one token so the multi-column projections and their F16 tile
    // builds are paid before the first client request, not inside it.
    let ids = bpe.encode("Hello, how are you today?")?;
    let t0 = Instant::now();
    let mut st = match kv_file {
        Some(path) => engine.state_with_file(ids.len() + 1, path)?,
        None => engine.state(ids.len() + 1)?,
    };
    let _ = engine.prefill_state(&mut st, &ids, mode)?;
    eprintln!("warmup        {:.3} s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Every end-of-turn id this tokenizer declares. A model that emits any of them
/// has finished the assistant turn, and the id is never streamed as text.
fn stop_ids(bpe: &Bpe, eos: Option<u32>) -> Vec<u32> {
    let mut ids: Vec<u32> = eos.into_iter().collect();
    for name in [
        "<|im_end|>",
        "<|eot_id|>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<|end|>",
        "</s>",
    ] {
        if let Some(id) = bpe.special_id(name) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// The immutable serving context: one model, one tokenizer, one template, one stop set. Grouped
/// so the request path passes one reference rather than five.
struct Serve<'a> {
    engine: &'a Engine,
    bpe: &'a Bpe,
    args: &'a Args,
    chat: &'a template::Chat,
    stop: &'a [u32],
}

fn serve_one(
    server: &Serve,
    prefix: &mut PrefixCache,
    stream: &mut TcpStream,
) -> Result<(), Box<dyn Error>> {
    let Some(req) = read_request(stream)? else {
        return Ok(());
    };
    match (req.method.as_str(), req.path.as_str()) {
        // A browser client's preflight. The listener is unauthenticated and localhost-only, so a
        // permissive origin is the documented contract, not a credential.
        ("OPTIONS", _) => write_plain(stream, 204, ""),
        ("GET", "/health") => write_plain(stream, 200, "ok\n"),
        ("GET", "/v1/models") => {
            let body = json!({"object": "list", "data": [model_json(server.args)]});
            write_json(stream, 200, &body)
        }
        ("GET", path) if path.starts_with("/v1/models/") => {
            let id = &path["/v1/models/".len()..];
            if id == server.args.model_name {
                write_json(stream, 200, &model_json(server.args))
            } else {
                write_plain(stream, 404, "model not found\n")
            }
        }
        ("POST", "/v1/chat/completions") => chat(server, prefix, stream, &req.body),
        _ => write_plain(stream, 404, "not found\n"),
    }
}

fn model_json(args: &Args) -> Value {
    json!({
        "id": args.model_name,
        "object": "model",
        "created": epoch_secs(),
        "owned_by": "local",
    })
}

fn chat(
    server: &Serve,
    prefix: &mut PrefixCache,
    stream: &mut TcpStream,
    body: &[u8],
) -> Result<(), Box<dyn Error>> {
    let engine = server.engine;
    let bpe = server.bpe;
    let args = server.args;
    let chat = server.chat;
    let stop = server.stop;
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return write_error(stream, 400, &format!("request body is not JSON: {e}")),
    };
    let model = v
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&args.model_name)
        .to_string();
    let Some(messages) = v.get("messages").and_then(Value::as_array) else {
        return write_error(stream, 400, "messages must be an array");
    };
    let messages = match normalize_messages(messages) {
        Ok(messages) => messages,
        Err(e) => return write_error(stream, 400, &e),
    };
    let mut messages: Vec<Value> = if args.drop_system {
        messages
            .into_iter()
            .filter(|m| {
                !matches!(
                    m.get("role").and_then(Value::as_str),
                    Some("system" | "developer")
                )
            })
            .collect()
    } else {
        messages
    };
    if let Some(system) = &args.system {
        messages.retain(|m| {
            !matches!(
                m.get("role").and_then(Value::as_str),
                Some("system" | "developer")
            )
        });
        messages.insert(0, json!({"role": "system", "content": system}));
    }
    // Intent sends the tool registry beside the messages. A text-only model
    // sees a schema only if the listener renders it into the prompt; the
    // compact demo (`--drop-system`) keeps its one-line request.
    if !args.drop_system {
        if let Some(tools) = v.get("tools").and_then(Value::as_array) {
            messages = with_tool_definitions(&messages, tools)?;
        }
    }
    let want_stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let requested = v
        .get("max_tokens")
        .and_then(Value::as_u64)
        .or_else(|| v.get("max_completion_tokens").and_then(Value::as_u64))
        .unwrap_or(args.max_tokens as u64);
    let max_new = match usize::try_from(requested) {
        Ok(0) => return write_error(stream, 400, "max_tokens must be positive"),
        Ok(n) => n.min(args.max_tokens),
        Err(_) => args.max_tokens,
    };

    let stops = match stop_strings(&v) {
        Ok(stops) => stops,
        Err(e) => return write_error(stream, 400, &e),
    };
    let max_stop = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let prompt = match template::render(chat, &messages, args.think) {
        Ok(prompt) => prompt,
        Err(e) => return write_error(stream, 400, &e),
    };
    let ids = match bpe.encode(&prompt) {
        Ok(ids) => ids,
        Err(e) => return write_error(stream, 400, &format!("tokenize: {e}")),
    };
    if ids.is_empty() {
        return write_error(stream, 400, "the rendered prompt is empty");
    }
    let vocab = engine.config.vocab_size;
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
        return write_error(
            stream,
            400,
            &format!("prompt id {bad} >= model vocabulary {vocab}"),
        );
    }
    eprintln!(
        "request       prompt {} tok ({} messages)",
        ids.len(),
        messages.len()
    );

    // The KV state is allocated for prompt + output up front, so the served
    // ceiling is the smaller of the client's and `--max-tokens`.
    let cap = ids.len() + max_new + 8;
    let ctx = context_capacity(cap, args.context, args.prefix_mb, args.prefix_ctx);
    let declared = engine.config.context_length;
    if declared != 0 && ctx > declared {
        return write_error(
            stream,
            400,
            &format!("the request needs {ctx} positions, above the model's declared {declared}"),
        );
    }
    if ctx > cap {
        eprintln!("request       reserve {ctx} positions");
    }

    let id = format!("chatcmpl-{}-{}", epoch_secs(), std::process::id());
    let created = epoch_secs();
    if want_stream {
        write_stream_headers(stream)?;
    }

    let t0 = Instant::now();
    // The solved prefix: the table probe resumes the longest matching prompt; the missed tail is
    // one block pass. Any refusal falls back to the full prefill, so the cache never fails a turn.
    let mut solved = None;
    if args.kv_file.is_none() && args.prefix_mb > 0 {
        match prefill_with_cache_mode(
            engine,
            prefix,
            &ids,
            ctx.saturating_sub(ids.len()),
            true,
            args.kernel,
        ) {
            Ok((kv, first)) => {
                if ids.len() >= prefix.block_size() && prefix.entry_count() == 0 {
                    eprintln!(
                        "prefix        not stored ({} MiB budget); a snapshot needs more",
                        args.prefix_mb
                    );
                }
                solved = Some((engine.state_with_kv(kv), first.token));
            }
            Err(e) => eprintln!("prefix        cold: {e:?}"),
        }
    }
    let (mut st, mut next) = match solved {
        Some(pair) => pair,
        None => {
            let st = match &args.kv_file {
                Some(path) => engine.state_with_file(ctx, path),
                None => engine.state(ctx),
            };
            let mut st = match st {
                Ok(st) => st,
                Err(e) => {
                    return write_engine_error(stream, want_stream, &format!("state: {e}"));
                }
            };
            if args.kv_block > 0 {
                if let Err(e) = st.kv.enable_block_index(args.kv_block) {
                    return write_engine_error(
                        stream,
                        want_stream,
                        &format!("kv block index: {e:?}"),
                    );
                }
            }
            match engine.prefill_state(&mut st, &ids, args.kernel) {
                Ok(t) => (st, t),
                Err(e) => {
                    return write_engine_error(stream, want_stream, &format!("prefill: {e}"));
                }
            }
        }
    };
    // The solved tail ran the full scan; decoding still takes the certificate index.
    if args.kv_block > 0 && !st.kv.has_block_index() {
        if let Err(e) = st.kv.enable_block_index(args.kv_block) {
            return write_engine_error(stream, want_stream, &format!("kv block index: {e:?}"));
        }
    }
    let prefill = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    if want_stream {
        // After prefill, so a client's time-to-first-event is the time to the
        // first generated token, not to an empty role chunk.
        write_sse(
            stream,
            &json!({
                "id": id, "object": "chat.completion.chunk", "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
            }),
        )?;
    }

    let mut text = String::new();
    // Bytes already streamed. The tail is held back by the longest stop string so a stop is never
    // emitted, and the final flush releases it on `length`/EOS turns.
    let mut emitted = 0usize;
    let mut pending: Vec<u32> = Vec::new();
    let mut produced = 0usize;
    let mut finish = "length";
    // The first token came out of prefill; later ones each take a full step.
    let mut current = Some(next);
    'decode: while let Some(token) = current.take() {
        if stop.contains(&token) {
            finish = "stop";
            break;
        }
        pending.push(token);
        produced += 1;
        let piece = match bpe.decode(&pending) {
            Ok(piece) => piece,
            Err(e) => {
                // The model emitted an id this tokenizer cannot map (a padding or special id, or
                // a mismatched tokenizer). End the turn rather than fail a streamed response.
                eprintln!("request       decode: {e}");
                finish = "stop";
                break;
            }
        };
        // A token can end mid-character; hold ids until the bytes decode.
        if !piece.ends_with('\u{FFFD}') {
            text.push_str(&piece);
            pending.clear();
            if let Some(at) = first_stop(&text, emitted, &stops) {
                text.truncate(at);
                if want_stream && emitted < at {
                    write_sse(
                        stream,
                        &delta_chunk(&id, created, &model, &text[emitted..at], None),
                    )?;
                }
                emitted = at;
                finish = "stop";
                break;
            }
            if args.stop_at_sentence {
                if let Some(i) = text[emitted..].find(['.', '!', '?', '\n']) {
                    let at = emitted + i + 1;
                    text.truncate(at);
                    if want_stream && emitted < at {
                        write_sse(
                            stream,
                            &delta_chunk(&id, created, &model, &text[emitted..at], None),
                        )?;
                    }
                    emitted = at;
                    finish = "stop";
                    break 'decode;
                }
            }
            let safe = if max_stop > 0 {
                floor_char_boundary(&text, text.len().saturating_sub(max_stop - 1))
            } else {
                text.len()
            };
            if want_stream && safe > emitted {
                write_sse(
                    stream,
                    &delta_chunk(&id, created, &model, &text[emitted..safe], None),
                )?;
                emitted = safe;
            }
        }
        if produced >= max_new {
            break;
        }
        next = match engine.next_token_state(&mut st, token, args.kernel) {
            Ok(t) => t,
            Err(e) => return write_engine_error(stream, want_stream, &format!("step: {e}")),
        };
        current = Some(next);
    }
    if !pending.is_empty() {
        // A final held byte sequence, if it completes a character. An incomplete one is dropped
        // with the turn rather than emitted as U+FFFD, and a stop that spans the flush is cut here.
        if let Ok(piece) = bpe.decode(&pending) {
            if !piece.ends_with('\u{FFFD}') {
                text.push_str(&piece);
            }
        }
        if let Some(at) = first_stop(&text, emitted, &stops) {
            text.truncate(at);
            finish = "stop";
        }
    }
    if want_stream && emitted < text.len() {
        write_sse(
            stream,
            &delta_chunk(&id, created, &model, &text[emitted..], None),
        )?;
    }
    let decode = t1.elapsed().as_secs_f64();

    if want_stream {
        let done = json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": ids.len(),
                "completion_tokens": produced,
                "total_tokens": ids.len() + produced,
            }
        });
        write_sse(stream, &done)?;
        stream.write_all(b"data: [DONE]\n\n")?;
        stream.flush()?;
    } else {
        let body = json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }],
            "usage": {
                "prompt_tokens": ids.len(),
                "completion_tokens": produced,
                "total_tokens": ids.len() + produced,
            }
        });
        write_json(stream, 200, &body)?;
    }

    let ttft = prefill;
    eprintln!(
        "request       prompt {} tok prefill {:.3} s, decode {:.3} s, {} tok, {} \
         ({:.2} tok/s end-to-end)",
        ids.len(),
        prefill,
        decode,
        produced,
        finish,
        produced as f64 / (ttft + decode).max(1e-9),
    );
    if let Some(c) = st.kv.cert_stats() {
        eprintln!(
            "certified     blocks {} (scanned {}, skipped {}), skipped positions {}",
            c.blocks, c.scanned, c.skipped, c.skipped_positions
        );
    }
    Ok(())
}

/// Insert the request's `tools` array as a system block after the leading
/// system message (or at the front when there is none). The block is the
/// canonical JSON the client sent, so the argument names and types the model
/// reads are the ones the loop will validate. Empty `tools` leaves the
/// messages untouched.
fn with_tool_definitions(messages: &[Value], tools: &[Value]) -> Result<Vec<Value>, String> {
    if tools.is_empty() {
        return Ok(messages.to_vec());
    }
    let defs = serde_json::to_string(tools).map_err(|e| format!("tools: {e}"))?;
    let content = format!(
        "Tool definitions (JSON Schema), verbatim from the request. Each call is one \
         <tool_call name=\"...\">...</tool_call> block:\n{defs}"
    );
    let at = if messages
        .first()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("system")
    {
        1
    } else {
        0
    };
    let mut out = messages.to_vec();
    out.insert(at, json!({"role": "system", "content": content}));
    Ok(out)
}

/// The KV capacity one request allocates: its own prompt plus output, raised by a pinned prefix
/// context and by `--context`. A reservation below the request's own capacity cannot shrink it, so
/// a long prompt still fits. `--prefix-mb 0` disables the prefix pin, as it disables the cache.
fn context_capacity(cap: usize, context: usize, prefix_mb: usize, prefix_ctx: usize) -> usize {
    let pinned = if prefix_mb > 0 { prefix_ctx } else { 0 };
    cap.max(pinned).max(context)
}

/// Flatten content parts to text and map OpenAI's `developer` role to `system`, which is what the
/// checkpoint templates know. Other fields (`name`, `tool_calls`) pass through untouched.
fn normalize_messages(messages: &[Value]) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        if !message.is_object() {
            return Err("each message must be an object".into());
        }
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .ok_or("each message needs a string role")?;
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
            // A template branches on these names; an unknown role would be dropped from the
            // prompt without the client seeing why.
            return Err(format!("unsupported message role {role:?}"));
        }
        let mut message = message.clone();
        if let Some(content) = message.get("content") {
            message["content"] = Value::String(message_text(Some(content))?);
        }
        if role == "developer" {
            message["role"] = Value::String("system".into());
        }
        out.push(message);
    }
    Ok(out)
}

/// The request's `stop` field: absent/null, one string, or an array of strings.
/// Empty strings are dropped because every string contains them.
fn stop_strings(v: &Value) -> Result<Vec<String>, String> {
    let value = match v.get("stop") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(value) => value,
    };
    let one = |x: &Value| {
        x.as_str()
            .map(str::to_owned)
            .ok_or_else(|| "stop must be a string or an array of strings".to_string())
    };
    let mut out = match value {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().map(one).collect::<Result<Vec<_>, _>>()?,
        _ => return Err("stop must be a string or an array of strings".into()),
    };
    out.retain(|s| !s.is_empty());
    Ok(out)
}

/// Earliest byte offset at or after `from` where any stop string begins.
fn first_stop(text: &str, from: usize, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|s| text[from..].find(s).map(|i| from + i))
        .min()
}

/// Largest char boundary at or below `i`; `String::truncate` and slicing need one.
fn floor_char_boundary(text: &str, mut i: usize) -> usize {
    if i >= text.len() {
        return text.len();
    }
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// A message `content` is a string, or an array of content parts whose text
/// parts are concatenated (the OpenAI multimodal spelling).
fn message_text(content: Option<&Value>) -> Result<String, String> {
    match content {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                // A non-text part (image, audio) has no rendering in this listener; dropping it
                // would hand the model a prompt the client did not write.
                let text = p
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or("only text content parts are supported")?;
                out.push_str(text);
            }
            Ok(out)
        }
        Some(Value::Null) | None => Ok(String::new()),
        Some(_) => Err("message content must be a string or an array of parts".into()),
    }
}

fn delta_chunk(id: &str, created: u64, model: &str, delta: &str, finish: Option<&str>) -> Value {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": finish}]
    })
}

fn epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ── HTTP/1.1, one request per connection ─────────────────────────────────────

fn read_request(stream: &mut TcpStream) -> Result<Option<Request>, Box<dyn Error>> {
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEADER_BYTES {
            write_plain(stream, 431, "request header too large\n")?;
            return Ok(None);
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = std::str::from_utf8(&buf[..head_end]).map_err(|_| "header is not UTF-8")?;
    let mut lines = head.split("\r\n");
    let request_line = lines.next().ok_or("missing request line")?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().ok_or("missing method")?.to_string();
    let path = parts.next().ok_or("missing path")?.to_string();

    let mut content_length = 0usize;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            content_length = value.trim().parse()?;
        }
        if name.trim().eq_ignore_ascii_case("transfer-encoding") {
            write_plain(stream, 411, "chunked request bodies are not supported\n")?;
            return Ok(None);
        }
    }
    if content_length > MAX_BODY_BYTES {
        write_plain(stream, 413, "request body too large\n")?;
        return Ok(None);
    }

    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Err("request body ended early".into());
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_length);
    Ok(Some(Request { method, path, body }))
}

fn write_plain(stream: &mut TcpStream, status: u16, body: &str) -> Result<(), Box<dyn Error>> {
    let response = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: text/plain; charset=utf-8\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        status_text(status),
        body.len()
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_json(stream: &mut TcpStream, status: u16, body: &Value) -> Result<(), Box<dyn Error>> {
    let body = serde_json::to_vec(body)?;
    let response = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        status_text(status),
        body.len()
    );
    stream.write_all(response.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()?;
    Ok(())
}

fn write_error(stream: &mut TcpStream, status: u16, message: &str) -> Result<(), Box<dyn Error>> {
    write_json(
        stream,
        status,
        &json!({"error": {"message": message, "type": "invalid_request_error"}}),
    )
}

fn write_stream_headers(stream: &mut TcpStream) -> Result<(), Box<dyn Error>> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
          Cache-Control: no-cache\r\n\
          Access-Control-Allow-Origin: *\r\n\
          Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
          Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
          Connection: close\r\n\r\n",
    )?;
    stream.flush()?;
    Ok(())
}

fn write_sse(stream: &mut TcpStream, value: &Value) -> Result<(), Box<dyn Error>> {
    stream.write_all(b"data: ")?;
    stream.write_all(&serde_json::to_vec(value)?)?;
    stream.write_all(b"\n\n")?;
    stream.flush()?;
    Ok(())
}

/// Report a failure after the SSE headers are on the wire. A raw HTTP status written into an open
/// event stream corrupts it; the protocol's error frame plus `[DONE]` is the shape the client
/// parses.
fn write_engine_error(
    stream: &mut TcpStream,
    want_stream: bool,
    message: &str,
) -> Result<(), Box<dyn Error>> {
    if !want_stream {
        return write_error(stream, 500, message);
    }
    write_sse(
        stream,
        &json!({"error": {"message": message, "type": "engine_error"}}),
    )?;
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()?;
    Ok(())
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        411 => "Length Required",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_content_part_array_is_its_text_parts() {
        let content = json!([
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "World"}
        ]);
        assert_eq!(message_text(Some(&content)).unwrap(), "Hello World");
    }

    #[test]
    fn a_non_text_content_part_is_refused() {
        let content = json!([
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "file:///x.png"}}
        ]);
        let error = message_text(Some(&content)).unwrap_err();
        assert!(error.contains("text content parts"), "{error}");
    }

    #[test]
    fn a_message_without_a_string_role_is_refused() {
        assert!(normalize_messages(&[json!({"content": "hi"})]).is_err());
        assert!(normalize_messages(&[json!("hi")]).is_err());
    }

    #[test]
    fn an_unknown_role_is_refused() {
        let error =
            normalize_messages(&[json!({"role": "function", "content": "hi"})]).unwrap_err();
        assert!(error.contains("unsupported message role"), "{error}");
    }

    #[test]
    fn tool_definitions_follow_a_normalized_developer_message() {
        let messages =
            normalize_messages(&[json!({"role": "developer", "content": "be brief"})]).unwrap();
        let out = with_tool_definitions(&messages, &[json!({"type": "function"})]).unwrap();
        assert_eq!(out[0]["role"], "system");
        assert_eq!(out[0]["content"], "be brief");
        assert!(out[1]["content"]
            .as_str()
            .unwrap()
            .contains("Tool definitions"));
    }

    #[test]
    fn the_stop_set_includes_the_llama_eot() {
        let doc = json!({
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": r"\p{N}"}},
            "model": {"type": "BPE", "vocab": {"a": 0, "<|eot_id|>": 1}, "merges": []},
            "added_tokens": [{"content": "<|eot_id|>", "id": 1}]
        });
        let bpe = Bpe::from_tokenizer_bytes(&serde_json::to_vec(&doc).unwrap()).unwrap();
        assert_eq!(stop_ids(&bpe, None), vec![1]);
        assert_eq!(stop_ids(&bpe, Some(1)), vec![1]);
        assert_eq!(stop_ids(&bpe, Some(0)), vec![0, 1]);
    }

    #[test]
    fn developer_becomes_system_before_the_template() {
        let messages = vec![json!({"role": "developer", "content": "be brief"})];
        let out = normalize_messages(&messages).unwrap();
        assert_eq!(out[0]["role"], "system");
        assert_eq!(out[0]["content"], "be brief");
    }

    #[test]
    fn tool_definitions_follow_the_leading_system_message() {
        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "add median"}),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "read", "parameters": {"type": "object"}}
        })];
        let out = with_tool_definitions(&messages, &tools).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["content"], "sys");
        assert_eq!(out[1]["role"], "system");
        assert!(out[1]["content"]
            .as_str()
            .unwrap()
            .contains("\"name\":\"read\""));
        assert_eq!(out[2]["content"], "add median");
    }

    #[test]
    fn a_context_reservation_raises_the_state_capacity() {
        assert_eq!(context_capacity(64, 0, 0, 0), 64);
        assert_eq!(context_capacity(64, 32768, 0, 0), 32768);
        assert_eq!(context_capacity(64, 0, 512, 2048), 2048);
        assert_eq!(context_capacity(40000, 32768, 512, 2048), 40000);
        // `--prefix-mb 0` disables the prefix pin, so its context does not allocate.
        assert_eq!(context_capacity(64, 0, 0, 2048), 64);
    }

    #[test]
    fn the_kv_carrier_is_validated_by_the_real_parser() {
        let model = ["--model".to_string(), "m.gguf".to_string()];
        let default = parse_args_from(model.clone().into_iter()).unwrap();
        assert_eq!(default.kv_carrier, "i8");

        let unknown = ["--model", "m.gguf", "--kv-carrier", "bf16"];
        let e = parse_args_from(unknown.map(String::from).into_iter())
            .err()
            .unwrap();
        assert!(e.to_string().contains("i8|f16|f32|q32"));

        let file_default = ["--model", "m.gguf", "--kv-file", "/tmp/kv"];
        let e = parse_args_from(file_default.map(String::from).into_iter())
            .err()
            .unwrap();
        assert!(e.to_string().contains("--kv-file supports q32|f32"));

        let file_q32 = [
            "--model",
            "m.gguf",
            "--kv-file",
            "/tmp/kv",
            "--kv-carrier",
            "q32",
        ];
        let a = parse_args_from(file_q32.map(String::from).into_iter()).unwrap();
        assert_eq!(a.kv_carrier, "q32");
    }

    #[test]
    fn no_tools_leaves_the_messages_alone() {
        let messages = vec![json!({"role": "user", "content": "Hi"})];
        assert_eq!(with_tool_definitions(&messages, &[]).unwrap(), messages);
    }

    #[test]
    fn stop_accepts_a_string_or_an_array() {
        assert_eq!(
            stop_strings(&json!({"stop": "\n"})).unwrap(),
            vec!["\n".to_string()]
        );
        assert_eq!(
            stop_strings(&json!({"stop": ["END", ""]})).unwrap(),
            vec!["END".to_string()]
        );
        assert!(stop_strings(&json!({})).unwrap().is_empty());
        assert!(stop_strings(&json!({"stop": null})).unwrap().is_empty());
    }

    #[test]
    fn stop_rejects_a_non_string() {
        assert!(stop_strings(&json!({"stop": 7})).is_err());
        assert!(stop_strings(&json!({"stop": ["ok", 7]})).is_err());
    }

    #[test]
    fn first_stop_is_the_earliest_match_after_from() {
        let stops = vec!["END".to_string(), "\n".to_string()];
        assert_eq!(first_stop("abc\nEND", 0, &stops), Some(3));
        assert_eq!(first_stop("abc\nEND", 4, &stops), Some(4));
        assert_eq!(first_stop("abc\nEND", 5, &stops), None);
        assert_eq!(first_stop("abc", 0, &stops), None);
    }

    #[test]
    fn a_held_back_prefix_never_splits_a_character() {
        let text = "aé"; // 'é' is two bytes at 1..3
        assert_eq!(floor_char_boundary(text, 2), 1);
        assert_eq!(floor_char_boundary(text, 3), 3);
        assert_eq!(floor_char_boundary(text, 99), 3);
    }
}
