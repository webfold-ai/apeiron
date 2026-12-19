# nq-serve

An OpenAI-compatible `/v1/chat/completions` endpoint over the nous engine. It is the embedding
application's listener, so the nous crate keeps its rule that `src/` and `examples/` open no
socket (`../../SECURITY.md`, "No network listener").

## Goal

This server is the serving path for the goal in [`../../GOAL.md`](../../GOAL.md): a 7B-class model on the
6.6 GiB laptop at about 20 tok/s CPU decode with a 200,000-token context, leaving at least 2 GiB for
four or five coding-agent sessions, driven by `../../intent`. The relevant acceptance criteria are M1
(memory), T1 and T2 (decode and turn latency), C1 and C2 (context state and quality), and I1 and I2
(Intent integration and the DeepSeek replacement share).

The current 8B v3 pair is a comparison artifact, not the goal: it stores 4.05 GB at 3.13 b/w, keeps
the classic f16 KV cache, and decodes at 0.09 tok/s on the laptop (`../../bench/cpu/1794690665-nq8b-laptop-serve.md`).
It does not meet Q1, M1, T1 or C1. The serving default is now an I8 cache
(`--kv-carrier i8`); the published ~1.12 b/w packs' 1B and 8B turns are in
`../../bench/cpu/1796338118-kv-i8-gameplay.md`. A pack, a row or a speedup is an artifact of the goal,
not the goal.

This crate is a sibling workspace, not a member of the root workspace: `cargo test --workspace`
at the repository root does not build it, and it has its own `Cargo.lock` and `target/`.

## Build

```sh
cd nous/serve
cargo build --release
```

## Run

An instruct model for a game NPC. The prompt is the checkpoint's own chat
template, read from the GGUF; three threads leave one core for the renderer, and
`--prefix-mb 0` keeps the resident table off a 6.6 GiB laptop:

```sh
./target/release/nq-serve \
  --model     /home/lucas/models/qwen15b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
  --threads 3 \
  --bind 127.0.0.1:8080 --model-name npc-qwen2.5-1.5b \
  --max-tokens 128 --prefix-mb 0
```

The GGUF carries its own tokenizer (`tokenizer.ggml.*`) and chat template
(`tokenizer.chat_template`); `--tokenizer` and `--chat-template` are overrides for
a skeleton that carries neither.

`--context N` reserves at least N KV positions for each request; a value above the
checkpoint's declared `*.context_length` is refused at startup, and a request whose
prompt plus output exceeds the declaration gets HTTP 400. The state is allocated per
request and released when the turn ends, so this is the dial for measuring a turn
with the full context resident, not a persistent server-side cache.

`--kv-carrier i8` is the serving default: one signed code per component and one
binary32 scale per row, about 3.8× smaller than `f32` and 1.9× smaller than `f16`
(the scale is 4 B per row, so the ratio is not exactly 4×). The startup line prints
the carrier's bytes per position and its size at 2,048 positions. The prefix cache's
2,048-position snapshot must fit `--prefix-mb`; for the 8B geometry that is
155,713,536 B (148.5 MiB) with `i8` and 603,979,776 B (576 MiB) with `f32`, so the
default keeps the 2,048-position pin that `f32` cannot fit in 512 MiB. `f16` is the
half-width, unquantised alternative. `--kv-file` implements only `q32`/`f32` today
and refuses `i8`/`f16`; use the owned cache for gameplay. The flag sets
`APEIRON_KV_CARRIER` before the first allocation and overrides the environment,
default `i8`.

A published NanoQuant GGUF (`arelath/*-nanoquant-GGUF`) stores its factors inline and
has no dense projection tensors. Import it once, then serve the GGUF/pack pair:

```sh
cargo run -p nous --release --locked --example nq_import -- model.gguf model.nqp
```

The 0.6B NanoQuant fixture (a base checkpoint, for engine plumbing). It is the
same reader without a `--tokenizer`, because the skeleton has the tables:

```sh
./target/release/nq-serve \
  --model     /home/lucas/models/qwen3-0.6b-base-nq/nq-pack/skeleton-q8head.gguf \
  --pack      /home/lucas/models/nq-scratch/nq06-v3.nqp \
  --bind 127.0.0.1:8080 --model-name qwen3-0.6b-nq \
  --max-tokens 64 --prefix-mb 0 --threads 3
```

The 8B v3 comparison pack (0.09 tok/s on this CPU, so not a serving path):

```sh
./target/release/nq-serve \
  --model     /home/lucas/models/arelath/nq8b-v4-s0/skeleton.gguf \
  --pack      /home/lucas/models/arelath/nq8b-v4-s0/model.nqp \
  --bind 127.0.0.1:8080 --model-name nq-qwen3-8b \
  --max-tokens 32 --kernel q8act \
  --drop-system --system "You are a helpful assistant." --stop-at-sentence
```

The model pair is mapped read-only; the file-backed pages are reclaimable. `q8act` builds its
per-tensor F16 tiles on the first multi-column prefill, so a run that follows only the one-token
warmup pays that build on its first request; raise the warmup prompt if the first request must not.

## Intent

The `local` provider (`../../intent/crates/intent-agent/src/providers/local.rs`) needs a base URL and
an optional key; it sends `POST {base}/chat/completions` and expects SSE deltas and `[DONE]`.

```sh
export INTENT_LOCAL_BASE_URL=http://127.0.0.1:8080/v1
export INTENT_TIMEOUT_SECS=1800   # the default 180 s does not cover a laptop prefill

# one shot through the real loop (stdout is the final assistant message)
intent agent -p "Hello World" --model local/nq-qwen3-8b --work .

# the console, with a model selected at launch
intent --model local/nq-qwen3-8b
```

`--drop-system` and `--stop-at-sentence` are demo rules, not defaults:

- `--drop-system` serves the conversation without Intent's assembled system prompt. Intent sends
  2,672 prompt tokens for a one-word task in an empty directory; the compact request is 25. On this
  CPU the difference between one minute and most of a day.
- `--system TEXT` replaces every system/developer message with that one line, so the compact
  request still carries an instruction. `--drop-system` alone leaves the model without one.
- `--stop-at-sentence` ends the turn at the first `.`, `!`, `?` or newline with
  `finish_reason: "stop"`. The base checkpoint does not emit `<|im_end|>` on its own, and Intent
  treats a `length` cut with no tool calls as `response_truncated`, an error.

Drop both flags for a real coding turn and budget the prefill and KV.

## A game NPC

Penglai has no networking yet; this is the endpoint it calls when it does. The
persona is a system message, the player's line is a user message, and the turn
is one short line:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "npc-qwen2.5-1.5b",
    "messages": [
      {"role": "system", "content": "You are Old Marek, a fisherman in the coastal village of Reedbank. Reply in one short sentence, in character, with no reasoning."},
      {"role": "user", "content": "What is biting today?"}],
    "max_tokens": 48, "stop": ["\n"]}'
```

`stop` is per request and is held out of both the JSON body and the SSE stream.
The answer is the standard `chat.completion` object, so any OpenAI client points
at `http://127.0.0.1:8080/v1` with a non-empty model id.

Resident cost on the laptop (6.6 GiB, `--prefix-mb 0`; the game and each server were measured in
separate runs, so the rows add for a budget but the fps and the rate are not a concurrent pair):

| process | peak RSS | threads | decode |
|---|---:|---:|---:|
| Penglai, 900 frames | 70 MiB | — | 46–50 fps |
| nq-serve + 0.6B instruct Q8_0 | 723 MiB | 4 | 21.5 tok/s |
| nq-serve + 1.5B Q4_K_M | 1.02 GiB | 3 | 8.2 tok/s |

The saved desktop snapshot (browser, editor, this session) leaves 1.58 GiB
available; the 1.5B's 1.02 GiB fits with about 0.5 GiB spare and the 0.6B with
0.9 GiB. A game-only session has about 5 GiB for the model, and both instruct
rows fit with room for the OS. The practical choice is the **0.6B instruct
Q8_0**: 723 MiB, 21.5 tok/s, and
one-line NPC answers that stay in character. The 1.5B Q4_K_M is the quality
step: 1.02 GiB, 8.2 tok/s, about 2.8–3.0 s for the first 13-token line and 4.3–4.4 s
for the next.

The 0.6B's `Q8_0` carrier runs the AVX2 row dot; the 1.5B's `Q4_K` carrier
unpacks 4-bit superblocks and applies the per-block `Σxq` correction
(`q8act_q4_k_row_fast`, with `block_xsums` once per call), and its tied head is
`Q6_K` (`q8act_q6_k_row_fast`). The larger model
moves 1.18 GB per token more slowly than the 0.6B moves 0.80 GB; the two carriers
take different row kernels, and which share of the gap is the kernel is a
hypothesis, not a phase split.

A 3B Q4_K_M (≈1.9 GB, not measured here) fits memory; at the 1.5B's measured
9.7 GB/s it is an estimated 4–5 tok/s, or 3–4 s for a one-line turn. A 7B
Q4_K_M (4.37 GB plus KV) fits a game-only session at about 4.3 GiB resident but
leaves about 1.2 GiB, below the 2 GiB headroom, and the same arithmetic puts it
near 2 tok/s on this CPU — the `GOAL.md` 14–18 tok/s int4 figure is the
AVX-VNNI box, not the laptop. The 8B NanoQuant pack fits memory but not the
rate: 0.09 tok/s is 11 s per token.

## Earlier 8B plumbing run

Two turns through `intent agent`, same 25-token prompt, `finish_reason: "stop"`, Intent outcome
`complete`; the full machine and commands are in `../../bench/cpu/1794696786-nq8b-intent-loop.md`.

| pack | kernel | prefill | decode | output |
|---|---|---:|---:|---|
| 0.6B | `q8act` | 60.095 s | 27.614 s, 9 tok | `Hello World, you're a helpful assistant.` |
| 8B v3 | `q8act` | 457.390 s | 215.983 s, 4 tok | `Hello, world!` |

The 8B turn ran under a `MemoryMax=4600M`, `MemorySwapMax=0` scope at load average 35–49 with
co-tenant builds; it read 23.15 GB from NVMe on a 4.05 GB mapped pair because the page cache was
evicted. The rates are what that shared box produced, not a quiet-machine bound. The 0.6B repeat
measured 84.918 s prefill, so cache state dominates the spread.

## Routes and domain

| route | answer |
|---|---|
| `POST /v1/chat/completions` | greedy completion; `stream` selects SSE or one JSON body |
| `GET /v1/models` | the served id |
| `GET /v1/models/{id}` | the model object, or 404 |
| `GET /health` | `ok` |
| `OPTIONS *` | CORS preflight, 204 |

- The prompt is the checkpoint's own `tokenizer.chat_template`, read from the GGUF (or the
  tokenizer JSON, or `--chat-template FILE`) and rendered with minijinja; the BOS and EOS strings
  are the checkpoint's own tokens. There is no per-family template flag. The unit tests render
  ChatML, Qwen3, Llama 3 and Mistral shapes; only Qwen2.5 and Qwen3 are served here.
- Greedy only. `temperature` and `top_p` are accepted and ignored; `stop` is honoured and is held
  out of both the JSON body and the SSE stream; `tools` are folded into a leading system message as
  a text block (`--drop-system` skips it) and the server never emits a tool call. Message roles are
  `system`, `developer`, `user`, `assistant` and `tool`; another role is a 400.
- `n`, `seed`, `response_format`, `tool_choice`, the penalties, `logprobs` and `stream_options` are
  ignored: the response is one choice, greedy, without log probabilities. `max_tokens: 0` is a 400,
  and a request ceiling above `--max-tokens` is capped by the flag.
- One request is decoded at a time, on the thread that accepted it.
- The output ceiling is `min(request max_tokens, --max-tokens)` because the KV state is allocated
  for prompt + output up front. The default is 256.
- Prompt + output must fit the checkpoint's declared `*.context_length`; a request above it is a
  400 before headers. A post-header engine failure is a 500 when not streaming and an SSE
  `engine_error` frame plus `[DONE]` when streaming.
- No authentication and no TLS. The default bind is `127.0.0.1`. Binding a wider address exposes
  an unauthenticated text generator to that network; do not do it without a proxy that adds both.
- `--threads N` sets the engine's CPU pool; leave a core for a game. `--think` sets
  `enable_thinking` in the template context for the checkpoints that read it.
