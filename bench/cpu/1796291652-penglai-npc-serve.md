# Penglai beside the endpoint: the game is 70 MiB, the 0.6B instruct is 723 MiB at 21.5 tok/s, and Intent drives a 3,712-token coding turn

Criterion: **I1** (Intent drives a real coding turn through `serve/` with its full assembled prompt,
no `--drop-system`) is measured below for a single text-only turn on the 1.5B Q4_K_M
(`tool_calls: 0`). The 7B-class NanoQuant pack and a multi-step tool-calling turn under I1 stay open.
**M1** stays open: its gate allocates a 200,000-token context
and requires `MemAvailable` ≥ 2 GiB and ≤ 2 GiB anonymous RSS over a five-session soak; every RSS
here is a 55- or 51-token turn-1 prompt with `--prefix-mb 0` and is only a co-tenant budget. T2 stays open: its
bar is a 1,000-token incremental turn at 200k context, not these turns. Grade: `measured` for every
RSS, time, rate, output, route and Intent turn below; `model` for the 3B/7B projections and the
carrier attribution (the file bytes and the rates are measured, the effective GB/s is arithmetic).

Result: Penglai's debug build peaks at **72,036 KB** (70 MiB) over 900 frames at 50.4 fps. Beside
it, `nq-serve` holds **740,060 KB** (723 MiB) for the 0.6B instruct Q8_0 and decodes **21.5 tok/s**
(17.7–26.2 over three runs), and **1,072,808 KB** (1,048 MiB) for the 1.5B Q4_K_M at **8.2 tok/s**
(7.8–8.5). Both answer an in-character NPC turn with `stop`. Intent then drove the 1.5B through
`serve/` with its **full 3,712-token assembled prompt**, no `--drop-system`, and produced a correct
Rust function with `finish_reason: "stop"` in 137 s. Neither model run passes `--tokenizer` or a
template flag: the GGUF's own `tokenizer.ggml.*` and `tokenizer.chat_template` supply both. A
game-only 6.6 GiB session has about 5 GiB for the model, so the 1.5B is comfortable and the 0.6B is
the rate choice; a 3B Q4_K_M (≈1.9 GB, not run) is the practical ceiling at an estimated 4–5 tok/s;
the 7B Q4_K_M (4.37 GB) fits a game-only session at ≈4.3 GiB resident but leaves ≈1.2 GiB,
below the 2 GiB headroom, at an estimated 2 tok/s.

## What the endpoint reads from the model

| field | first source | fallback |
|---|---|---|
| chat template | GGUF `tokenizer.chat_template` | `--tokenizer` JSON's `chat_template`, its `tokenizer_config.json`, `--chat-template FILE` |
| BOS/EOS strings | GGUF `tokenizer.ggml.bos_token_id` / `eos_token_id` mapped through `tokenizer.ggml.tokens` | `tokenizer_config.json` `bos_token` / `eos_token` |
| tokenizer | GGUF `tokenizer.ggml.tokens` / `merges` / `pre` / `token_type` | `--tokenizer FILE` |

- The template is the checkpoint's Jinja, rendered by minijinja with `pycompat` (`startswith`,
  `lstrip`, `split`, …) and `raise_exception`, `strftime_now`. The hand-written ChatML renderer and
  its `--template qwen3|qwen2.5` flag are deleted: a Qwen2.5 checkpoint gets its own prompt and a
  Qwen3 checkpoint gets its own empty `<think>` block, with no family branch in the listener.
- The GGUF token tables are rebuilt as the `tokenizer.json` document the crate's byte-level BPE
  reader already accepts, so there is one tokenizer implementation. `CONTROL` and `USER_DEFINED`
  ids become added tokens matched literally; `UNUSED` ids stay in the vocabulary but are not
  literals. A missing or short `token_type`, a repeated token string, or a missing merge table is
  refused with `--tokenizer` named. The pre-tokenizer map covers the cl100k-shaped `qwen2` (one
  digit per piece), `llama-bpe` and `deepseek-llm` (runs up to three); another `tokenizer.ggml.pre`
  is refused, never approximated.
- This removes the failure the sidecar produced on the 0.6B instruct: the base-e8 tokenizer
  declared 22 added tokens (max id 151,664), so the Qwen3 checkpoint's `<think>` and `</think>`
  (151,667 and 151,668, `USER_DEFINED`) were encoded as ordinary BPE pieces, not special ids. The
  old run emitted reasoning — the empty think block never reached the model as the special pair —
  and ended on `no token for id 151668`. The GGUF's own table has both tokens, so the same turn is
  the NPC line.
- `--threads N` sets the engine pool; `stop` is per request and held out of both the JSON body and
  the SSE stream; `OPTIONS` answers 204 with CORS; `GET /v1/models/{id}` answers the object or 404.
  The stop set is the GGUF's `tokenizer.ggml.eos_token_id` plus `<|im_end|>`, `<|eot_id|>`,
  `<|endoftext|>`, `<|end_of_text|>`, `<|end|>` and `</s>` when the token table declares them.
- 28 unit tests on the box: `cargo test --release --locked` in `serve/`, all pass; `cargo clippy
  --release --all-targets --locked -- -D warnings` clean. Log `final-serve-test.log`.

## Machine and artifacts

Intel Core i5-10210U (4 cores / 8 threads), 6.7 GiB RAM, 4 GiB swap, NVMe, no GPU, governor
`powersave`. The saved snapshot (`final-meminfo.txt`) read 5,132 MiB used and 1,615 MiB available
with the desktop (browser, editor, this session) up; a 1.5B server adds 1.02 GiB, so that desktop
cannot hold the 1.5B and the game together, while the 0.6B fits. The servers ran `nice -n 10` under
`taskset` on 3 or 4 cores with `--prefix-mb 0`. The laptop is the target device. Rates below are the mean of three greedy runs of
the same request; the spread is the min–max of those runs, not a confidence interval. Prefill and
decode spreads are independent minima and maxima; the wall column is each run's own
prefill + decode, so it need not equal the sum of the two spreads. A
final-binary smoke of the 0.6B turn read 27.0 tok/s (`final-smoke.http`), so the three-run mean is
the conservative end of this laptop's session-to-session spread.

| artifact | bytes |
|---|---:|
| `qwen3-0.6b-q8/Qwen3-0.6B-Q8_0.gguf` | 639,446,688 (`9465e63a…`) |
| `qwen15b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | 986,048,768 (`1adf0b11…`) |
| `penglai/target/debug/penglai` | — |

Both GGUFs are tied (`output.weight` absent; `token_embd.weight` is the head): Q8_0 at
165,306,368 B for the 0.6B (151,936 × 1,024 weights, 34 B per 32) and Q6_K at 191,439,360 B for the
1.5B (151,936 × 1,536 weights, 210 B per 256). `stat`, `sha256sum` and the GGUF token tables are in
`final-models.txt`; `final-gguf-tensors.txt` reads the tensor table: `token_embd.weight` is type 8
(Q8_0) on the 0.6B and type 14 (Q6_K) on the 1.5B, and neither file has `output.weight`.

## The game

```sh
cd /home/lucas/Workspace/penglai
/usr/bin/time -v env PENGLAI_FRAMES=900 ./target/debug/penglai
```

Two runs: 900 frames in 17.874 s = 50.4 fps, 19.86 ms/frame, **72,036 KB** peak RSS; and 19.400 s =
46.4 fps, **71,808 KB**. The game is 1% of the laptop's memory; the model is the budget. The game
and each server ran in separate sessions: the budget adds their resident peaks, and no run measured
them concurrently, where the shared CPU would lower both the fps and the rate. Logs
`1796291652-logs/penglai-run3.log`, `penglai-run4.log`.

## The NPC turn

Server (the table runs; `final-smoke.http` repeats turn 1 on the final binary):

```sh
# 0.6B instruct, 4 threads
APEIRON_THREADS=4 taskset -c 0-3 nice -n 10 ./serve/target/release/nq-serve \
  --model /home/lucas/models/qwen3-0.6b-q8/Qwen3-0.6B-Q8_0.gguf \
  --bind 127.0.0.1:8107 --model-name q06b --max-tokens 64 --prefix-mb 0

# 1.5B Q4_K_M, 3 threads
APEIRON_THREADS=3 taskset -c 0-2 nice -n 10 ./serve/target/release/nq-serve \
  --model /home/lucas/models/qwen15b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
  --bind 127.0.0.1:8108 --model-name q15b --max-tokens 64 --prefix-mb 0
```

Request 1: a system persona for Old Marek and `"What is biting today, Marek?"`, `max_tokens: 48`,
`stop: ["\n"]`. Request 2 replaces the assistant turn with the canned line `Mackerel, if the tide
turns.` and asks `"Where should I cast?"`; it is not the live turn-1 output. The exact bodies are
`1796291652-logs/final06b-turn1.request.json` and `final06b-turn2-run1.request.json`; the `curl -i`
responses are beside them.

| model | turn | prompt | prefill (3 runs) | decode (3 runs) | rate | wall |
|---|---|---:|---:|---:|---:|---:|
| 0.6B instruct Q8_0 | 1 | 55 | 1.071–1.573 s | 0.648–0.963 s, 17 tok | 21.5 tok/s | 1.72–2.40 s |
| 0.6B instruct Q8_0 | 2 | 79 | 1.715–1.873 s | 0.499–0.551 s, 14 tok | 26.4 tok/s | 2.24–2.42 s |
| 1.5B Q4_K_M | 1 | 51 | 1.312–1.393 s | 1.526–1.677 s, 13 tok | 8.2 tok/s | 2.84–3.01 s |
| 1.5B Q4_K_M | 2 | 75 | 2.126–2.149 s | 2.133–2.298 s, 16 tok | 7.3 tok/s | 4.26–4.42 s |

Peak RSS: **740,060 KB** for the 0.6B, **1,072,808 KB** for the 1.5B, sampled from `VmRSS` every
0.1 s from `listening` through the three turn-1 requests (turn 2 was not sampled). The outputs are
deterministic under greedy:

- 0.6B: `The sea is restless, and I hear the waves whispering secrets to the dark.` then `I should
  cast my nets near the shore where the sea is calm.`
- 1.5B: `Today, it's a bit chilly and the fish are biting.` then `To the open sea, where the
  mackerel are known to congregate.`

Both finish `stop`, with no reasoning and no newline in the content. Logs
`final06b-server.log/.rss`, `final06b-turn2-server.log`, `final15b-server.log/.rss`,
`final15b-turn2-server.log`.

## Routes and streaming, with the response bytes on disk

The 0.6B server on 8106 answered (`final06.sh`):

| request | response | artifact |
|---|---|---|
| `OPTIONS /v1/chat/completions` with `Origin` and `Access-Control-Request-Method` | 204, CORS headers | `final06-options.http` |
| `GET /v1/models/q06i` | 200, model object | `final06-model.http` |
| `GET /v1/models/nope` | 404 | `final06-404.http` |
| NPC turn 1, JSON | 200, `finish_reason: "stop"` | `final06-turn1.http` |
| NPC turn 2, JSON | 200, `finish_reason: "stop"` | `final06-turn2.http` |
| `stream: true`, `stop: ["\n"]` | SSE text once, `stop`, `[DONE]` | `final06-stream.request.json`, `final06-stream.sse` |
| unknown role, `max_tokens: 0`, non-text part | 400 for each | `final-errors.http` |

## Intent drives it

The I1 acceptance run: full assembled prompt, no `--drop-system`, no `--system`:

```sh
APEIRON_THREADS=3 taskset -c 0-2 nice -n 10 ./serve/target/release/nq-serve \
  --model /home/lucas/models/qwen15b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
  --bind 127.0.0.1:8113 --model-name npc15 --max-tokens 192 --prefix-mb 0

# Reproduce: starts the server, tees the request body, runs Intent, archives the events.
bench/cpu/1796291652-logs/final-intent-capture.sh
```

The captured request (`final-intent-request.txt`) is a 2,764-character system turn, a 61-character
user turn and 17 tool definitions; the listener folds the tools into a second system block, and the
server logged `prompt 3712 tok (3 messages)`, prefill **130.570 s**, decode **5.619 s** for 26 tokens,
`finish_reason: "stop"` (0.19 tok/s end-to-end). Intent exited 0 with a 137 s wall and printed:

```rust
fn sum_slice(slice: &[i64]) -> i64 {
    slice.iter().sum()
}
```

The Intent event log (`final-intent-events.jsonl`) records `in_tokens: 3712`, `out_tokens: 26`,
`finish_reason: "stop"`, `tool_calls: 0`, `outcome: "complete"`: a single text turn with the coding
toolset, not a multi-step tool loop. Logs `final-intent-server.log`, `final-intent-client.log`,
`final-intent-request.txt`. The earlier NPC-sentence Intent run used `--drop-system --system` and is
not an I1 run; it is superseded by this one and is not cited.

## The two carriers

Bytes per token count every tensor read on one token, the tied output projection included; the
embedding lookup row is in the file count and is read once again as the head.

| model | bytes per token | rate | effective |
|---|---:|---:|---:|
| 0.6B Q8_0 | 804,753,056 (0.639 GB file + 0.165 GB tied head) | 21.5 tok/s | 17.3 GB/s |
| 1.5B Q4_K_M | 1,177,488,128 (0.986 GB file + 0.191 GB tied head) | 8.2 tok/s | 9.7 GB/s |

The 1.5B moves **1.46×** the bytes at **0.38×** the rate. The two rows also differ in thread count
(4 vs 3), geometry, attention/KV cost and head carrier (Q8_0 vs Q6_K), so the rates do not isolate a
kernel. The row kernels are different: `q8act_q8_0_row_fast` for Q8_0, and `q8act_q4_k_row_fast` for
Q4_K, which unpacks 4-bit superblocks and subtracts the per-block `Σxq` correction that
`block_xsums` computes once per call (`q8act_plan`, `src/engine/chart/mod.rs:2107`). Whether that
difference owns the gap is a hypothesis; no `phase_split` was run on the 1.5B. Grade `model`.

## Budget for the game

RSS was sampled every 0.1 s on turn 1 only (55 and 51 tokens); turn 2 (79 and 75 tokens) was not
sampled. The 200k M1 gate is not run here.

| occupant | resident | leaves |
|---|---:|---:|
| OS, desktop and this session (`final-meminfo.txt`) | 5.0 GiB used | 1.58 GiB **today** |
| OS and game, no desktop (OS ~1.0 GiB assumed) | ~1.07 GiB | ~5.5 GiB |
| + 0.6B instruct Q8_0 | 0.71 GiB | ~4.8 GiB |
| + 1.5B Q4_K_M | 1.02 GiB | ~4.5 GiB |
| + 3B Q4_K_M (≈1.9 GB file, estimate) | ~1.9 GiB | ~3.6 GiB |
| + 7B Q4_K_M (4.37 GB file + 0.24 GB KV at 2k, estimate) | ~4.3 GiB | ~1.2 GiB, below the 2 GiB headroom |

The measured answer for an NPC is the **0.6B instruct Q8_0**: 723 MiB, 21.5 tok/s, in character. The
**1.5B Q4_K_M** is the quality step at 1,048 MiB and 8.2 tok/s (2.8–3.0 s for a one-line turn). The
largest model that fits beside the game and leaves the 2 GiB headroom is a 3B Q4_K_M at about
1.9 GB; at the 1.5B's measured 9.7 GB/s and ≈2.05 GB per token it is an estimated 4–5 tok/s, or
3–4 s for a one-line turn. The 7B Q4_K_M fits a game-only session but leaves 1.2 GiB, below the
2 GiB headroom, at an estimated 2 tok/s — the `GOAL.md` 14–18 tok/s int4 figure is the AVX-VNNI
box, not this laptop. The 8B NanoQuant v3 pack fits memory but not the rate: 4.3 GB at 0.09 tok/s
(`1794690665-nq8b-laptop-serve.md`).

Projection arithmetic, grade `model`: the 3B's `≈1.9 GB` is a typical Qwen2.5-3B Q4_K_M file, not on
disk; its F32 KV at 2k on that geometry (36 layers, 2 KV heads, 128) is
2·36·2·128·2048·4 = 151 MB, so 2.05 GB/token. The 7B's 4.3706 GB/token is `GOAL.md`'s figure; its
F32 KV (28/4/128) is 235 MB, so 4.61 GB/token. At 9.7 GB/s those are 4.7 and 2.1 tok/s.

## Not covered

- No 3B or 7B checkpoint is on disk; those rates are projections from the measured 1.5B carrier
  rate, not runs.
- Greedy only. `temperature` and `top_p` are accepted and ignored; there is no sampler.
- Penglai has no networking, so this is the endpoint and the recipe, not an in-game call.
- The template and tokenizer paths are exercised on Qwen2.5 and Qwen3 GGUFs; the Llama 3 and
  Mistral templates are unit tests, not a served checkpoint. A non-cl100k `tokenizer.ggml.pre` is
  refused by design.
- M1's 200k context and five-session soak are not run; RSS is a turn-1 short prompt with
  `--prefix-mb 0`.
- `--prefix-mb 0` in every run. The prefix cache changes the second-turn prefill, not the rates
  above; the earlier prefix measurement is not part of this receipt.
- The 1.5B's `Q4_K` row kernel is a candidate lever, not a measured cause; moving it onto the same
  per-32-lane dot as `Q8_0` needs its own phase split and receipt.
