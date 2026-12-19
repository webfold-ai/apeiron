# Chat corpus, conversation split and W1 bits per byte

Status: measured, 2026-11-30. This note is the corpus artifact behind ARCHITECTURE §2 and the W1
row. It supersedes the earlier inventory numbers and the claim that SillyTavern held 80 alternate
replies.

## 1. Sources and live check

SillyTavern runs at `http://127.0.0.1:8420` (node pid 34003, working directory
`/home/lucas/Workspace/SillyTavern`). Its CSRF-protected `/api/characters/all` and
`/api/characters/chats` return exactly three chat files, and the set matches
`data/default-user/chats`:

| chat | messages | user | assistant | active bytes |
|---|---:|---:|---:|---:|
| `Ada Wong - 2026-11-13@20h03m02s863ms.jsonl` | 57 | 28 | 29 | 53,618 |
| `real.apk - 2026-11-21@09h54m52s599ms.jsonl` | 87 | 43 | 44 | 74,011 |
| `Raccoon City First Day - 2026-11-13@16h34m37s172ms.jsonl` | 1 | 0 | 1 | 807 |
| **total** | **145** | **71** | **74** | **128,438** |

The two full conversations were exported to `~/Downloads`; every export is byte-identical to the
data-root file the live server serves:

| export | bytes | sha256 |
|---|---:|---|
| `Ada Wong - 2026-11-13@20h03m02s863ms.jsonl` | 228,039 | `aba48bb5c7a5632a5b4702693630ac5285071d7d52242934e55e510faa86c10b` |
| `real.apk - 2026-11-21@09h54m52s599ms.jsonl` | 274,444 | `467e8c3a818c3f7ee3bbada9a69b7573c67d5d8dfbfe4b5d00c7bd91988d6bff` |

The third chat is a one-message assistant greeting with no user turn. It is not an exchange and is
not a held-out conversation.

`python3 bench/tools/chat_inventory.py --out bench/data/chat \
  --sillytavern-url http://127.0.0.1:8420 \
  --sillytavern-export .../Ada\ Wong....jsonl \
  --sillytavern-export .../real.apk....jsonl`

checks the live file list, verifies each export against the data root, and records the hashes in
`manifest.json`.

## 2. What the chat file contains

A SillyTavern JSONL is not only `mes`. The extractor now labels every prose-bearing field:

| kind | turns | bytes | field |
|---|---:|---:|---|
| `message` | 145 | 128,438 | active `mes` |
| `swipe` | 7 | 7,529 | alternate `swipes`, active reply excluded |
| `canon` | 1 | 6,270 | `chat_metadata.sanguine.canon.text` |
| `chronicle` | 180 | 23,387 | `sanguine.chronicle.events[*].s` where `src == "llm"` |
| **prose total** | **333** | **165,624** | |

The earlier "80 alternate replies / 107 KB" was wrong: the arrays hold 34 and 45 entries for 29 and
44 assistant messages, and they usually include the active reply. Excluding the active text leaves
**7** alternates, **7,529** bytes.

`sanguine.canon.ruleText` (6,562 B), inventory/state/audit rows, world info and prompt fields are
instructions or structured state, not prose. They are extracted by neither stream. The eight
character cards total about 92 KB of description, scenario, first message and example dialogue;
they are prompt material, not chat turns, and are not counted here.

`swipe` documents condition on the immediate user turn rather than the whole prefix, so one
alternate does not duplicate the conversation. Canon and chronicle documents carry `Canon:` and
`Chronicle:` tags. All aux text is train-only; the held-out val render is active messages only.

## 3. Inventory

| source | sessions | user | assistant | active bytes | aux bytes |
|---|---:|---:|---:|---:|---:|
| `~/.local/share/opencode/opencode.db` | 366 | 2,075 | 10,023 | 8,331,314 | 0 |
| `../intent/.intent/sessions/*/events.jsonl` | 27 | 100 | 674 | 268,972 | 0 |
| `../SillyTavern/data/default-user/chats` | 3 | 71 | 74 | 128,438 | 37,186 |
| **total** | **396** | **2,246** | **10,771** | **8,728,724** | **37,186** |

The visible prose is 8.73 MB, about 2.6M tokens. OpenCode reasoning and tool output remain
excluded. The database is 1.5 GB, but most of it is not assistant prose.

## 4. Split and decontamination

The split hashes `sha256("chat-split-1\0<source>\0<session>")`, takes 100 per mille for val, and
keeps one validation session for any source with at least two eligible sessions (a session with
both a user and an assistant message). A session appears on one side only.

| side | sessions | active bytes | rendered docs | rendered bytes | tokens |
|---|---:|---:|---:|---:|---:|
| train | 371 | 7,813,444 | 336 | 7,843,864 | 2,337,411 |
| val | 25 | 915,280 | 25 | 931,057 | 268,307 |
| aux train | 1 (Ada) | 22,283 | 89 | 24,686 | 6,360 |

The only SillyTavern val session is `real.apk` (87 messages, 74,011 active bytes). Ada Wong is
train. Raccoon City is train but is dropped by the renderer as an unpaired greeting.

Two filters run before scoring:

- **Unpaired sessions.** 35 sessions have no two-role exchange: 34 one-turn prompts and the
  Raccoon City greeting. They are 35 turns / 110,528 bytes and are not rendered.
- **Val decontamination.** 6 val turns (447 bytes) appear verbatim in a train turn and are removed
  from the val render. All 6 are OpenCode. The SillyTavern val conversation has 0 exact and 0
  normalised near-duplicate matches against train. The exact/near counts in `manifest.json` cover
  the whole extraction; the val filter uses the exact `sha256` of message turns.

The split stays by session: no turn-level reshuffle, and the val stream is not trained on.

## 5. W1 held-out bits per byte

Protocol: fit one table on the train stream, score the val stream with context reset per document,
and report **bits per UTF-8 byte**. The scorer is `examples/bench_bpb.rs` (native, not the
lm-evaluation-harness), tokenizer `qwen3-0.6b-base-e8/tokenizer.json` with merge cap 32,768, eight
threads on `ubuntu@139.99.223.161`. One deterministic fit per row. Comparisons use a paired
bootstrap over the 25 val documents, 20,000 resamples, seed 1.

Val: 25 documents, 268,307 tokens, 931,032 bytes. `ST` is the single `real.apk` document
(18,277 tokens, 74,921 rendered bytes).

| fit | order | pooled b/B | ST doc | OpenCode | Intent |
|---|---:|---:|---:|---:|---:|
| combined 48.9M | 2 | 2.7862 | 2.0389 | 2.8597 | 2.7648 |
| combined 48.9M | 4 | 2.8311 | 2.0307 | 2.9053 | 2.8574 |
| combined 48.9M | 5 | 2.8406 | 2.0366 | 2.9153 | 2.8644 |
| chat 2.34M | 1 | 2.9617 | 2.7567 | 2.9976 | 2.7880 |
| chat 2.34M | 2 | 2.2177 | 2.2999 | 2.2378 | 1.9205 |
| chat 2.34M | 3 | 2.1388 | 2.3050 | 2.1497 | 1.8522 |
| chat 2.34M | 4 | 2.1345 | 2.3088 | 2.1437 | 1.8591 |
| chat 2.34M | 5 | 2.1348 | 2.3093 | 2.1435 | 1.8640 |
| chat + aux 2.34M | 2 | 2.2158 | 2.2924 | 2.2362 | 1.9205 |
| chat + aux 2.34M | 4 | 2.1319 | 2.3007 | 2.1414 | 1.8589 |
| chat + aux 2.34M | 5 | 2.1322 | 2.3013 | 2.1412 | 1.8638 |

Paired differences:

| comparison | difference | 95% interval |
|---|---:|---:|
| chat kn4 − chat+aux kn4 | +0.0026 | [−0.0001, +0.0102] |
| combined kn2 − combined kn4 | −0.0450 | [−0.0636, −0.0221] |
| chat kn4 − combined kn4 | −0.6966 | [−1.0942, −0.3710] |

A positive difference means the first fit is worse, so the chat+aux row is a 0.0026 b/B gain over
chat alone; the interval includes zero.

The pooled comparison favours the chat table because 24 of 25 val documents are OpenCode/Intent
coding and agent sessions. It is not the writing number. On the one held-out roleplay
conversation the combined table is **0.278 b/B better** than the chat table (2.0307 vs 2.3088).
The aux text improves the chat table by 0.0081 b/B on that conversation, but the pooled gain has
an interval that includes zero.

Dolly val, same fit corpora:

| fit | kn1 | kn2 | kn4 | kn5 |
|---|---:|---:|---:|---:|
| combined | 2.7400 | 1.9465 | 1.6882 | 1.6711 |
| chat | — | 2.7863 | 2.8294 | 2.8336 |
| chat + aux | — | 2.7837 | 2.8265 | 2.8307 |

The chat logs are about 1.1 b/B worse than the combined table on narrative. They carry voice and
turn shape; they do not carry general prose.

### 5.1 Writing-specific fits

Scored on `st_val.tok` (the held-out `real.apk` conversation, 18,277 tokens, 74,921 bytes):

| fit | kn4 | kn5 |
|---|---:|---:|
| Dolly fit only | 2.2875 | 2.2902 |
| Dolly + Ada messages | 2.2375 | 2.2422 |
| Dolly + Ada messages + aux | 2.2328 | 2.2376 |
| Ada messages + aux only | 2.3881 | 2.3898 |
| combined 48.9M | 2.0307 | 2.0366 |
| chat messages only | 2.3088 | 2.3093 |
| chat messages + aux | 2.3007 | 2.3013 |

Adding Ada to Dolly improves 0.050 b/B; the aux text adds 0.005. The combined table still wins.
The direction is positive but the roleplay corpus is 54 KB, so one conversation cannot establish a
writing expert.

## 6. Samples

The 49M combined table, order 5 with four experts (`convex`), noir prompt, seed 1, two attempts,
writing mode (`--no-abstain`), 128 tokens. All three temperatures were run.

Temperature 0.0 loops to the token limit:

```text
User: Write the opening paragraph of a noir scene set in a city where it has rained for eleven days.

Assistant: The following are the most common type of the most common types of the disease. The first is the most common type of the most common types of the disease. The first is the most common type of the most common types of the disease. [...]
```

Temperature 0.7 selects attempt 1 and drifts into list fragments:

```text
Assistant: There are two main types of the day.
In the morning, the first of its kind in the world, but not in the right place. In this article, we will explore the use of technology. It is not an ideal temperature range for 20 minutes, then have a better understanding of the world's remaining 3-30T07:13:42:29.001,33,000!

Alison Laurie Ray Vaughan, the heart beats and Raymond mill are common milling equipment, from the virus to others. We need to be sure
```

Temperature 1.0 selects attempt 0 and produces word salad (6.262 bits per mixture token):

```text
Assistant:! S ce eleven prints or thick seen rivorous and enjoyment rivets, are incorporatedvenate of sceneistant: Rakings.

Second, and math and the Pacific Ocean. The nuclear envelope Life Skills a of celexa
a when people have registered in Hong Kong from the and. When the results areistant: Cocktails have narrow down the greatest challenge. They are usually 277) and is Kong in the Life of Vacuum Tumblers705-004, Stan and synthetic and communities Kan: APU direct reversing valuable, unique, and the
```

The chat table on the same held-out chat prompt (`User: Okay first things first, hello world!`)
produced code fragments (`Now the full lib suite is still running...`). The 49M combined table on
that prompt, 0.7, seed 1, 64 tokens, produced:

```text
Assistant: There are many different types of of the Volume 1
Garlic
Chad Hurley, and then they are also a number of different styles of types of saturated fats and the community. This is due to the fact the point of focus, we can also use them as a key player in
```

W1's falsifier — "samples are loops or off-topic at every temperature" — fired at all three
temperatures on the noir prompt; the held-out chat prompt at 0.7 was also off-topic. A low b/B
does not make the output prose.

## 7. Commands and artifacts

```sh
# inventory, live check and export verification
python3 bench/tools/chat_inventory.py --out bench/data/chat \
  --sillytavern-url http://127.0.0.1:8420 \
  --sillytavern-export "$HOME/Downloads/Ada Wong - 2026-11-13@20h03m02s863ms.jsonl" \
  --sillytavern-export "$HOME/Downloads/real.apk - 2026-11-21@09h54m52s599ms.jsonl"

# rendered streams
python3 bench/tools/chat_text.py --dir bench/data/chat --aux
python3 bench/tools/chat_text.py --dir bench/data/chat --source sillytavern --prefix st_ --aux

# tokenize (box)
token_bank pretok --file chat_train.txt --tokenizer tokenizer.json --cap 32768 --out chat_train.tok

# b/B (box)
bench_bpb --fit chat_train.tok --val chat_val.tok --tokenizer tokenizer.json --kn 4 --threads 8
```

Artifacts: `bench/data/chat/{turns,sessions}.jsonl`, `split.json`, `manifest.json`,
`chat_train.txt`, `chat_val.txt`, `chat_aux_train.txt`, `st_train.txt`, `st_val.txt`,
`st_aux_train.txt`; per-document scores in `bench/chat/results/chat-val-*.jsonl`.

## 8. What this does not establish

- It does not establish that the count model can write. The samples are off-topic.
- It does not establish a roleplay expert. One held-out conversation, 74 KB, is a single document;
  the 0.278 b/B gap is large but has no document-level interval.
- It does not establish that swipes, canon or chronicle help. The aux gain is 0.0026 b/B pooled
  with a lower bound at zero, and 0.0081 on the one roleplay document.
- It does not establish a general-corpus recipe. The combined table wins because it is broad; the
  Dolly-only fit is worse on roleplay.
- It does not cover tokens the Qwen tokenizer cannot represent, rustc/LLVM code generation, or the
  2 GB package.
