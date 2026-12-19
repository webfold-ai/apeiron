# Three published NanoQuant models on the laptop: the 8B at 1.124186 b/w needs 2.3–2.8 GB and swaps under load, the 0.6B is 411 MB and 38 tok/s, and Llama-1B serves after a Q/K row unpermute

Criterion: **T1** (short-prompt decode is measured for the three served models; the 2k and 200k
points are not) and **M1** (co-tenant RSS at a 112–130-token prompt; the 200k allocation is refused
by every checkpoint and the five-session soak is not run). **Q2** is quoted from the publishers'
model cards as an anchor; it is not re-measured here. **I1** is not run on these models. The
200k context, the 2k T1 gate, the Q4_K_M denominators and the five-session soak stay open.
Grade: `measured` for every byte, hash, prompt count, time, rate, RSS and output below; `model` for
the WikiText-2 ratios, which are the publishers' numbers.

Result: the published Qwen3-8B NanoQuant GGUF imports to a **976,049,680-byte** pack at **1.124186
b/w**, byte-identical to the upstream pack already measured
(`bench/cpu/1794879503-nq8b-1124-ctx2048.md`, sha256 `1f4cc4b4…`). One quiet-window turn decodes at
**5.59 tok/s** (32 tokens, 112-token prompt) with **2,789,864 KB RSS**, **1,174,860 KB anonymous**,
**1,615,004 KB file-backed**, zero swap and **2,483,620 KB** `MemAvailable` at the lowest sample;
one loaded turn (the desktop and agent sessions resident) took the same prompt at **6.44 tok/s**,
peaked at **2,314,840 KB RSS** (**1,062,596 KB anonymous**) with **629,860 KB swap**, and left
**902,896 KB** available; the same server across the turn and its factual probe peaked at
**2,629,940 KB**. The
Qwen3-0.6B pack is **63,370,960 bytes** at **1.151033 b/w** and decodes at **38.1 tok/s** (three
runs, 32.5–42.8) in **410,560–411,020 KB RSS**. Llama-3.2-1B-Instruct compiles to **135,917,472
bytes** at **1.117393 b/w** and decodes at **24.4 tok/s** (three runs, 16.5–30.3) in
**664,236–671,780 KB RSS** after the importer undoes llama.cpp's Q/K row permutation. All three are
above the 1.5× BF16 quality line; none is at the product's 1.00 b/w point. The 8B answers “The
capital of France is **Paris**.” and holds Lin's voice; the 0.6B does not.

## Models and artifacts

| model | GGUF bytes | pack bytes | pack weights | pack b/w | WikiText-2 PPL, BF16 → NQ | ratio vs BF16 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Qwen3-8B | 2,214,297,824 | 976,049,680 | 6,945,767,424 | 1.124186 | 23.110475 → 40.599726 | 1.7568× |
| Qwen3-0.6B | 393,472,384 | 63,370,960 | 440,401,920 | 1.151033 | 55.166982 → 292.263889 | 5.2978× |
| Llama-3.2-1B-Instruct | 411,506,848 | 135,917,472 | 973,078,528 | 1.117393 | 36.856393 → 116.980145 | 3.1739× |
| Gemma-3-1B-it | — | — | — | — | 96.459609 → 274.912464 | 2.8500× |

The WikiText-2 rows are the publishers' model cards at 64 samples × 128 tokens, batch 8; the four
READMEs are archived with their hashes in the log directory, and the PPL ratios are `model`, not
re-measured. The Gemma row is an anchor only. Its GGUF is not served: the engine has no Gemma3
sliding-window mixer or GeGLU, and the exporter's `factorized` backend does not make it a Qwen2
trunk.

| repository | README sha256 |
| --- | --- |
| `https://huggingface.co/arelath/Qwen3-8B-nanoquant-GGUF` | `36f29732badb6b6a0aacb7f24081d97fd0c89de528f6a7113d0f3646eb72e4dc` |
| `https://huggingface.co/arelath/Qwen3-0.6B-nanoquant-GGUF` | `c313f3015294f6f786b32401bea073f707592ff2692279ace58fb0c4498e9002` |
| `https://huggingface.co/arelath/Llama-3.2-1B-Instruct-nanoquant-GGUF` | `fa12f965846bd76d2eae0129f4540e92446007df2b98d784d629bdfc6859a7f5` |
| `https://huggingface.co/arelath/Gemma-3-1B-it-nanoquant-GGUF` | `be0d746cfacf1c56f9ec7c56532fb9f7e5c5295712b902b76f2f238a74fc5bba` |

The 8B is the **1.124186 b/w** pack, not the ≤1.00 b/w product point: its Q2 comparison is
**1.6066× Q4_K_M** at ctx 2048 from the earlier receipt on the same pack hash, **1.07× over** the
1.5 bar. That ratio is **not same-head**: the NQ arm's `output.weight` is `Q8_0` (8.5 bits/weight)
and the stock file's is `Q6_K` (6.56), so the comparison is biased toward NQ. The Q2 denominators
for the 0.6B and Llama are not measured here, so their BF16 ratios are anchors, not Q2 verdicts.
The full served pair on disk is 2,214,297,824 + 976,049,680 = **3.19 GB**; the published GGUF
carries its own inline `nq_*` copy, which the pack duplicates. The earlier skeleton pair is
2,305,675,376 B; extracting a skeleton would remove about 0.88 GB from the mapped set.

| file | bytes | sha256 |
| --- | ---: | --- |
| `qwen3-8b-nanoquant.gguf` | 2,214,297,824 | `75d3f4f150195e0c6a7ccd2ce3372f919534fb7ec609f6b9ba52eb71af194253` |
| `qwen3-8b-nanoquant.nqp` | 976,049,680 | `1f4cc4b43cd60f70cf52e110884f96e6a2eb2539cd0add5b353cc699cd8d0bac` |
| `qwen3-0-6b-nanoquant.gguf` | 393,472,384 | `b0ffbcc384324f5500a040c78fc649197925fdccf30139b9335cdda8b3cf6011` |
| `qwen3-0-6b-nanoquant.nqp` | 63,370,960 | `e1a118f4d89ad0412bc2f1dbf9775043c28b73a1eb0b158f6a9e08df0f984508` |
| `llama-3-2-1b-instruct-nanoquant.gguf` | 411,506,848 | `12a09131daa8cc23839b7f51a28559dff97a9e2cd49afd8c1c36cbcf372c9647` |
| `llama-3-2-1b-instruct-nanoquant.nqp` | 135,917,472 | `df8dd38478c733ebf866b88800a2b07886be2450d34390fc7ed8a75e74ca9f60` |

The imports are in `imports.log`: the importer binary `affaf912…` reproduced all three packs, each
matching its stored hash.

## Endpoint and importer

`serve/src/main.rs` adds `--context N`, a per-request reservation: the KV state is allocated at
`max(prompt + output, --context)` for the turn and released when it ends. A value above the
checkpoint's declared `*.context_length` is refused at startup; a request whose prompt plus output
would exceed the declaration is refused with HTTP 400 before any state is allocated. A failure after
the SSE headers now writes an SSE error frame plus `[DONE]` rather than a raw HTTP status into the
open stream, and the auto-pinned `--prefix-ctx` is checked against the declaration too.

`serve/src/template.rs` passes `tools: null` rather than `[]`: the Llama 3.2 template tests
`tools is not none` in both the system and user-message branches, so an empty array rendered its
function-call preamble into every request (**186** prompt tokens instead of **130** on the Lin
turn). `llama1b-tools-array.http` records the 186-token response; `r1-llama.http` records 130. The
regression test `a_request_without_tools_renders_tools_as_none` renders both `is not none` branches
and the Qwen truthiness branch with `null`. The serve suite is **30 passed**.

`examples/nq_import.rs` streams the version-2 pack section by section, so a 2.2 GB GGUF is read
with `pread` and never fully mapped into the process. It splits a fused `attn_qkv` into q/k/v,
copies sign words and scale/salient planes verbatim, refuses an unmatched
`nq_salient_idx`/`nq_salient_weight` pair and a `nq_salient_scale` sidecar, and declares
`required-features = ["engine"]` in `Cargo.toml` so the example is not built without the engine.
The Qwen3-8B pack is byte-identical to the upstream pack (`1f4cc4b4…`); the 0.6B pack reproduces
`e1a118f4…`, and the Llama pack reproduces `df8dd384…`.

For Llama, llama.cpp's converter writes the Q and K rows in its `LlamaModel.permute` order
(`(n_head, 2, head_dim/2)` with the two inner axes swapped). Every HF class the converter registers
with `undo_permute` writes `general.architecture = "llama"`. The engine reads head-major rows, so
the importer pulls them back with `unpermute_rows` before writing the section; the test
`the_llama_qk_row_order_is_restored` uses a 16-row, two-head-of-eight geometry where the forward
permutation is not the identity, so a regression to the exporter's own order fails it. Without the
unpermute the model emitted `<|eom_id|>` loops; with it, “The capital of France is Paris.” after
the template fix. A NORM-rope experiment on the still-permuted rows was tried and rejected: it
produced “ 5, 1, 1, 1, 1” and the engine's half-split RoPE is the one that matches the unpermuted
rows.

Commands:

```sh
cargo build --release --locked --example nq_import
target/release/examples/nq_import model.gguf model.nqp

cargo build --release --locked --manifest-path serve/Cargo.toml
serve/target/release/nq-serve --model model.gguf --pack model.nqp --bind 127.0.0.1:8160 \
  --model-name lin --max-tokens 64 --prefix-mb 0 --no-warmup

# 200k refusal (exit 1, before allocation)
serve/target/release/nq-serve --model model.gguf --context 200000 --bind 127.0.0.1:8199 \
  --no-warmup --prefix-mb 0 --max-tokens 1
```

## Measured turns

Three rounds of the Lin turn for the 0.6B and Llama, interleaved by round; one round for the 8B,
which swapped under the current desktop load. Each round is a fresh server with `--prefix-mb 0
--no-warmup`; request JSON and responses are in the log directory. `end-to-end` is
`tokens / (prefill + decode)`; `decode` is `tokens / decode`. The 8B's three-run mean is not taken:
the loaded run already swaps 630 MB and the quiet run is from a different window, so two more
identical turns would measure the desktop, not the model.

| model | runs | prompt tok | prefill s | decode s | tok | end-to-end tok/s | decode tok/s | RSS KB | anon KB | file KB | swap KB | avail min KB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 3 | 112 | 0.958 (0.915–1.010) | 1.121–1.477 | 48 | 21.58 (19.78–23.58) | 38.05 (32.50–42.82) | 410,560–411,020 | 167,040–167,044 | 240,836–240,888 | 0 | 1,373,032–2,476,016 |
| Llama-1B | 3 | 130 | 1.879 (1.767–2.051) | 1.584–2.911 | 48 | 12.26 (10.26–14.10) | 24.44 (16.49–30.30) | 664,236–671,780 | 251,048–251,052 | 410,520–417,680 | 0 | 1,300,628–2,262,948 |
| Qwen3-8B, quiet | 1 | 112 | 13.526 | 5.724 | 32 | 1.66 | 5.59 | 2,789,864 | 1,174,860 | 1,615,004 | 0 | 2,483,620 |
| Qwen3-8B, loaded | 1 | 112 | 9.760 | 4.966 | 32 | 2.17 | 6.44 | 2,314,840 | 1,062,596 | 1,391,424 | 629,860 | 902,896 |
| Qwen3-8B turn 2, quiet | 1 | 160 | 23.520 | 11.306 | 56 | 1.61 | 4.95 | — | — | — | — | — |

The RSS and availability columns are each counter's extreme over the run, not necessarily one
sample; the ranges are the per-run extrema across the three rounds. `avail min` moves with the
desktop (the first 0.6B round ran before the 8B round, the other two after), so it is a co-tenant
observation, not a model constant.

The 8B's `MemAvailable` floor is **2.48 GB** in the quiet run and **0.90 GB** in the loaded one; the
anonymous set is **1.06–1.17 GB**, under M1's 2 GiB anonymous cap. The loaded turn's RSS is lower
than the quiet one because it **swapped 630 MB**, not because it used less; the quiet window is the
memory number for an idle desktop. M1's gate is a 200k allocation with five sessions, not this
112-token prompt, so neither row closes M1.

The 0.6B's 38.05 tok/s is a sub-1B short-prompt measurement and does not enter T1, which requires
20 tok/s on a 7B-class pack at 2k. The 8B's 5.59–6.44 tok/s and the prefill rates are far from the
T1/T2 bars; their 2k, 32k, 128k and 200k points are not measured. The 8B's prefill of 9.8–13.5 s for 112 tokens projects to about 175–240 s for 2k
tokens, above T2's 60 s for a 1,000-token incremental turn.

## Outputs

- Qwen3-8B, turn 1: “The shore is where the fire meets the land, and it's where the old ones
  gather. The wind carries the scent of fire, and the sea whispers secrets”. Turn 2: “The first
  stance is where the fire meets the earth, and it's where the old ones begin. You stand with your
  sword, the fire in your hand, and the land beneath you, the earth beneath you, the wind in your
  ears, and the sea in your heart.”
- Qwen3-0.6B: “Certainly! Here's a brief explanation of the location you're referring to:
  ****Lin, the fire pit, the reed beds, and the shore. You're a young man, and you're a keeper of
  the fire. You”. The first clause is the instruct template; the rest is not Lin.
- Llama-1B, after the unpermute: “I'm not sure, but I can tell you that Reedbank is a small island
  in the island of Reedbank, located in the heart of the island of Reedbank. It's a small community
  with a few inhabitants, and it's”. The 1B is coherent but repetitive; the 8B is the only one that
  keeps the persona.
- Llama-1B before the unpermute: `<|eom_id|>` repeated, `finish_reason: length` (48 tokens, the
  only reason it stopped). The Q/K row order, not the transformer, was the failure.

The factual probe is a second request to the same server, 19 prompt tokens for Qwen and 42 for
Llama:

- Qwen3-8B: “What is the capital of France?” → “The capital of France is **Paris**.” followed by a
  repetition of Paris; `finish_reason: length`.
- Qwen3-0.6B: → “The capital of France is a place where people are living in a small town, often in
  the countryside. It is a”; the 5.30× anchor shows up in dialogue.
- Llama-1B: → “The capital of France is Paris.”; `finish_reason: stop`. The Llama pipeline is sound
  after the unpermute, even though the model is verbose on the persona turn.

## 200k refusal

Every published checkpoint declares less than 200,000 positions, so `--context 200000` exits 1
before allocating (`refuse-200k-*.log`):

```text
8B:     nq-serve: --context 200000 is above the model's declared 40960 positions
0.6B:   nq-serve: --context 200000 is above the model's declared 40960 positions
Llama:  nq-serve: --context 200000 is above the model's declared 131072 positions
```

The engine's dense KV path also cannot meet M1 at 200k: the 8B F32 KV is about **59.0 GB**
(54.9 GiB), twice the f16 estimate in `GOAL.md` (about 28.8 GB). The hot-ring plus cold-store
design (`src/engine/step/cold_store.rs`, PLAN S5) is the open half; a `--context` override would
not make the dense plane fit.

## Scope

- **Q2 is not closed.** The publisher's BF16 ratios are `model`, and only the 8B has a Q4_K_M
  number on the same pack hash (1.6066×, 1.07× over the 1.5 bar, from the earlier receipt), with
  the Q8_0/Q6_K head mismatch noted above. The 0.6B and Llama Q4 denominators are not measured.
- **M1 and T1/T2 are not closed.** The 8B leaves 0.90–2.48 GB available at 112 tokens, the 200k
  allocation is refused and the five-session soak is not run. The short-prompt decode rates are
  not the 2k gate, and the 8B has one run per window, not three.
- **I1 is not run on these models.** The earlier 1.5B Intent turn (`bench/cpu/1796291652-…`) is a
  different artifact and is not carried here.
- **The 8B is not the product pack.** 1.124186 b/w is above the ≤1.00 b/w point; its 2.3–2.8 GB
  RSS is above the 2 GiB server cap in M1's wording, while its anonymous set is 1.06–1.17 GB.
- **Llama's unpermute is importer-side.** The engine still accepts only half-split RoPE, so a
  Llama-family GGUF must be imported to a pack before it can be served; the raw GGUF without a pack
  has no `blk.0.attn_q.weight` and refuses when the engine builds the attention tensors.
- **Gemma and Hunyuan are not served.** Gemma needs a mixer/GeGLU the engine does not have; the
  Hunyuan MT-7B link is safetensors, not a GGUF, and no converter path is in the tree.

## Gates and review

The Cargo gates ran on the OVH box (`~/Workspace/apeiron-nq`, 8 vCPU EPYC Milan, 32 GiB), not on
the laptop; `gates.md` carries each command and host. `serve`: **30 passed**
(`gate-serve-test3.log`), clippy clean (`gate-serve-clippy3.log`), fmt clean (`gate-fmt3.log`).
`examples/nq_import`: **2 passed** (`gate-import-test.log`), clippy clean with `-A dead_code` for
the pre-existing library warnings (`gate-import-clippy.log`). `gate-no-default3.log` shows the
explicit `--example nq_import` refused by its `required-features = ["engine"]` declaration and the
`--examples` run failing only on the pre-existing `examples/count_accept.rs`; `nq_import` no longer
contributes a source error. The workspace-wide contributor gate and the book build are not run in
this receipt; the changes touch `serve/`, `examples/` and `Cargo.toml`, not `proof/` or a Rust file
the extraction includes.

Sizes, hashes and pack weights are reproduced in `hashes.log`; the three import runs and their
sha256 pairs in `imports.log`; the binary hashes in `binaries.log`; the per-log server command,
port and request in `runs.md`; the turn-2 request in `lin-nq8b-turn2.json`. All are in
`bench/cpu/1796332810-nanoquant-logs/`.

Reviewer: `agy --model gemini-4-hydrogen-xhigh` reviewed the first version and **refused it as
unreproducible**, citing the missing in-repo gate/probe/import artifacts, the `finish_reason: stop`
contradiction, the non-falsifying unpermute test at per-head 4, the `--no-default-features` example
failure, and the SSE-500 path. The second review closed the unpermute and template findings and
found one remaining post-header `write_error` in the `next_token_state` arm, a stale HTTP-500 line
in `serve/README.md`, the F16 28.8 GB figure used for the F32 KV, the two-request RSS attribution,
and the missing no-default log. This version fixes each and adds `gate-no-default3.log`,
`hashes.log`, `runs.md`, `gates.md` and `binaries.log`. A third pass confirmed the error path and
the numbers and asked for two artifact fixes: `gates.md` still named the pre-fix gate logs, and
`hashes.log` named an uncommitted `pack-stats.py`; the index now names the `*3` logs and the
parser is in the log directory. The reviewer inspected artifacts and did not re-measure them; its
claims are critique, not evidence. A second-opinion model
(`gemini-4-argon-high`) is not configured in `agy`; the available Orchestrator (Argon) was not
used, so the review is single-model and its claims are not independent evidence.
