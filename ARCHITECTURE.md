# ARCHITECTURE — a writing model that fits a laptop

Status: measured baseline. The product is free-form generation: chat, roleplay and creative
writing. The count model is the model. W0 corpus, W1 held-out b/B and samples, W2 chat expert and
W3 benchmark floor have numbers; W1's sample falsifier fired. The product is not yet a writing
model. The previous retrieval-first plan is preserved at
`bench/notes/2026-11-30-architecture-cascade.md`; its measured cascade remains a subsystem, not the
product definition.

## 0. The claim

The stack is a **count table read as a language model**. Training is counting; inference is a
conditional distribution over the next token, sampled or scored. The same table can copy an exact
span when a grounded answer is asked for, but copying is not the main path and a template is not a
response.

The product target is the user's own distribution:

- OpenCode and Intent conversations, including the assistant's voice and turn structure;
- SillyTavern roleplay, including persona, scene description and long exchanges;
- free-form prompts with no retrieval key and no expected citation.

The target is not a benchmark leaderboard first. MMLU and the six-task lm-eval set are capability
checks; held-out writing likelihood, sample quality and blind preference decide whether the model
can write.

The constraint stays: the generation process is **≤ 2 GB anonymous resident** on the laptop. The
OVH box (8 vCPU, 30 GB RAM) is the training host. A table that does not fit the laptop is a research
artifact, not the product.

## 1. What changed

The earlier architecture optimized a grounded question-answering cascade. It treated a miss as a
tool trigger and a refusal as a composed sentence. That is a useful contract for facts, but it is
the wrong centre for a writing model:

| old centre | new centre |
|---|---|
| exact reads first; generation last | generation first; exact reads are an optional mode |
| a miss is a refusal plus a search offer | a miss is a low-probability continuation, sampled like any other |
| `synthesis` is a template over tagged spans | prose is generated; provenance is a label on the output |
| M9 experience suite is the product gate | held-out writing likelihood and blind preference are the product gate |
| 18 false-premise misses are a blocker | the grounded contract is a regression suite, not the writing path |

Hardcoding is limited to the protocol: tokenizer, table format, file paths, the provenance tags and
the benchmark schema. The model chooses the words and the action. A deterministic playbook that
writes the refusal or the search sentence is out of scope.

## 2. The data

Measured inventory, 2026-11-30 (artifact: `bench/notes/2026-11-30-chat-corpus.md`):

| source | sessions | messages | active bytes | aux bytes | other |
|---|---:|---|---:|---:|---|
| `~/.local/share/opencode/opencode.db` | 366 | 2,075 user, 10,023 assistant | 8,331,314 | 0 | 258.8 MB reasoning, 151,656 tool parts |
| `../intent/.intent/sessions/*/events.jsonl` | 27 | 100 user, 674 assistant | 268,972 | 0 | 3,090 assistant events, 674 non-empty |
| `../SillyTavern/data/default-user/chats` | 3 | 71 user, 74 assistant | 128,438 | 37,186 | 7 swipes, 1 canon, 180 chronicle |
| **total** | **396** | **2,246 user, 10,771 assistant** | **8,728,724** | **37,186** | |

The visible prose is **8.73 MB, about 2.6M tokens**. The SillyTavern set is live-checked at
`http://127.0.0.1:8420`: exactly three chats, two full conversations (Ada Wong 57 messages,
`real.apk` 87 messages) and one greeting. The 37,186 aux bytes are 7 alternate swipe replies
(7,529 B), one story canon (6,270 B) and 180 model-written chronicle summaries (23,387 B). The
earlier count of "80 alternate replies" was wrong; the swipe arrays usually include the active
reply, and 7 alternates remain.
`ruleText`, state rows, prompts and the eight character cards are not chat prose and are not in
the corpus.

Consequences:

1. **General language competence has to come from a general corpus.** ClimbMix, public-domain prose
   or another licensed text set supplies the long-tail contexts. The chat logs supply voice, turn
   shape and persona.
2. **A chat-only table is cheap to fit and easy to hold out.** At 2.3M tokens it is a voice and
   coding-turn expert, not a writing model: it wins the pooled held-out chat by 0.697 b/B but loses
   the one held-out roleplay conversation by 0.278 b/B to the general table (W2).
3. **The split is by conversation, not by turn.** A random turn split leaks the same scene, persona
   and repeated phrasing into both sides. Split by session; mark exact and near-duplicate turns,
   and remove a val turn whose hash appears in train before scoring. The current split has 6 such
   val turns (447 B), all OpenCode.
4. **Persona and scene state are session state.** A roleplay turn depends on earlier turns. The
   session store already holds declared facts and a bounded arena; the writing path reads it, but
   does not turn it into a script.

The extractor (`bench/tools/chat_inventory.py`) writes one record per turn with `source`,
`session`, `seq`, `kind`, `role`, `text`, `timestamp`, `model` and a content hash, plus
`sessions.jsonl`, `split.json` and `manifest.json`. A conversation appears on exactly one side; the
val renderer removes the 6 exact duplicates before scoring.

## 3. The model

At generation time there is one table family:

```text
prompt ── tokenize ── arena
                        │
                        ├─ KN base           P(x_t | last k tokens)
                        ├─ document cache    in-prompt repeats
                        ├─ decay caches      recency-weighted repeats
                        ├─ chat expert       P(x_t | chat distribution)
                        └─ optional grounded reads (span / tool)
                                 │
                                 ▼
                        mixture ── sample or score ── output
```

The base is the interpolated Kneser-Ney table in `nous/src/token_kn.rs`. The document and decay caches are
the existing `nous/src/doc_cache.rs` experts. The chat expert is a second count table fitted on the
conversation split, mixed with the base by weights tuned on held-out chat, not by a hand-set rule.
The grounded reads (`TurnTable`, `RelationIndex`, session slots) remain available behind flags; they
do not run in `write` mode unless the prompt asks for a fact.

**The mixture is the model.** The earlier cascade used exact reads to stop generation before the
mixture. That is correct for a cited answer and wrong for prose: a writing prompt has no single
span to copy. The mixture must carry the sentence, the scene and the voice.

**No refusal gate in `write` mode.** `ABSTAIN_BITS = 2.0` is a grounded-mode threshold, not a
writing rule. A creative continuation may be low-probability and still correct for the scene. The
gate is calibrated only where a factual claim is being made.

**Provenance is a label, not a script.** Every output carries one of:

| tag | meaning |
|---|---|
| `generated` | sampled or scored by the mixture; no source claim |
| `span` | copied from the prompt, session or corpus; the source span is recorded |
| `tool` | returned by a read; the call and source are recorded |
| `unknown` | the grounded path found no source; the output is a structured miss, not a canned sentence |

A `generated` sentence may still be checked against a cited span when the user asked for grounding.
The checker may reject it; the checker does not write the replacement. If the model cannot generate
a grounded answer, the fallback is the structured record, not a phrasebook.

## 4. Training and the 2 GB budget

The fit is one pass over token ids: hash, count, discount, freeze. There is no epoch, optimizer or
gradient. The box does the fit; the laptop loads the result.

| table | tokens | levels | bytes | host |
|---|---:|---:|---:|---|
| Dolly fit | 2.7M | 4 | 0.72 GB | laptop |
| chat train | 2.34M | 5 | 0.136 GB | laptop |
| chat train + aux | 2.34M | 5 | 0.136 GB | laptop |
| `combined.tok` | 49M | 5 | 1.29 GB | laptop candidate |
| `combined.tok` | 49M | 6 | 1.97 GB | over budget with runtime |
| ClimbMix | 1.109B | 4 | 5.87 GB | box |
| ClimbMix | 1.109B | 5 | 13.19 GB | box |

The laptop candidate is the 49M five-level table at 1.29 GB plus the 0.136 GB chat expert, leaving
about 0.57 GB for the session store, arena and caches. The 1.109B table is a research arm on the
box. A 2 GB product cannot resident the 1.109B table; the path to a better small table is a better
corpus and a pruned/mixed table, not a larger mmap.

The chat expert is fitted on the train split and measured before it is admitted. Its bytes, its
held-out b/B and its sample quality decide whether it stays. The measured W2 result is a pooled
win (2.1345 vs 2.7862) and a roleplay loss (2.3088 vs 2.0307); it is not admitted as the writing
expert. A table that improves pooled b/B but loses the held-out roleplay conversation is a coding
expert, not a prose expert.

**What more data fixes.** More general text lowers b/B and broadens contexts. More chat text
improves voice and persona. Neither teaches instruction-following or tool use; those need action
traces, a separate track. The 18 false-premise misses in the grounded suite are a coverage and parse
problem, not the writing target.

## 5. Evaluation

The product question is whether the model writes in the user's distribution. The evaluation order
follows that question.

### 5.1 Held-out likelihood

Fit on the train split, score the held-out split in **bits per UTF-8 byte**. Report:

- the base table and the chat expert separately and mixed;
- the unigram and order-2 floors on the same split;
- the byte count and token count;
- the mean over at least three fits with different shard counts, or a fixed seed and a stated
  variance.

Measured W1 (`bench/notes/2026-11-30-chat-corpus.md`): 25 val documents, 268,307 tokens, 931,032
bytes, one deterministic fit per row, paired bootstrap over documents for comparisons. Combined
`kn2` 2.7862, `kn4` 2.8311, `kn5` 2.8406. Chat `kn4` 2.1345; chat + aux `kn4` 2.1319. The pooled
chat win is coding: 24 of 25 val documents are OpenCode/Intent. On the one held-out roleplay
conversation (`real.apk`, 18,277 tokens) combined `kn4` is 2.0307, chat `kn4` 2.3088, chat + aux
`kn4` 2.3007. On Dolly val the chat table is 2.8294 against combined 1.6882 at `kn4`. The chat logs
are a voice corpus, not a writing corpus. The aux text adds 0.0026 b/B pooled, with a 95% interval
of [−0.0001, +0.0102]; the gain is not established.

Likelihood is necessary, not sufficient. A model can win b/B with a repetitive loop; the sample
checks catch that.

### 5.2 Samples

For a fixed prompt set, generate at temperatures `0.0`, `0.7`, `1.0` with a fixed seed and `N`
attempts. Report:

- repetition rate at 2-, 3- and 4-grams;
- mean and maximum run length;
- persona consistency over a multi-turn scene;
- whether the scene advances (new action, dialogue, consequence) rather than restating the prompt;
- the exact commands and the full samples, not a selected excerpt.

A sample is not evidence of quality by itself. The note records the failures beside the successes.

Measured W1 on the 49M combined table, order 5 with four experts, noir prompt, seed 1, 128 tokens:
`0.0` loops on a 4-gram ("The following are the most common type of the most common types of the
disease...") to the limit; `0.7` drifts into list fragments; `1.0` is word salad at 6.262 bits per
mixture token. On a held-out chat prompt ("Okay first things first, hello world!") the same table
returns off-topic fragments about garlic, saturated fats and a video site; the chat table returns
code fragments. The W1 falsifier fired at all three temperatures. The full outputs and the command
are in `bench/notes/2026-11-30-chat-corpus.md`.

### 5.3 Blind preference

One hundred held-out prompts, two outputs per prompt: the count model and a named baseline. The
baseline is the current dense model on the same machine or the same checkpoint's public output.
Judges do not see the label. Report the win/tie/loss counts and the interval. A preference win over
the base table is the first product signal; a win over a frontier model is not required for the
first milestone.

### 5.4 Capability benchmarks

MMLU and the six-task set are **floors**, not the writing score. The count model is scored as a
conditional language model:

```text
score(candidate) = Σ log P(continuation_t | prompt, continuation_<t)
```

`acc` is the argmax of the sum, `acc_norm` divides by the candidate's character length (the lm-eval
rule), and `acc_tok` divides by the token count. Ties go to the first candidate. The item schema is
the one in `bench/quality/items/` and the lm-evaluation-harness `prompt`/`continuation` form.

The first run is zero-shot on a fixed sample. Five-shot and chain-of-thought variants come later;
they change the prompt, so they are separate protocol versions.

Measured on the 200-item sample (`bench/mmlu/README.md`, protocol `mmlu-1`): the 49M/order-5 table
scores **0.225** on the letter target and **0.270** `acc_norm` on the choice-text target, the
1.109B/order-4 table **0.220** and **0.240**; chance is 0.25 and every interval covers it. The
letter target is not a knowledge test here: `" C"` has the best unigram prior and is predicted on
127/200 items. On the text target the 49M unigram (0.285) matches or beats order 2 (0.280) and
order 5 (0.270), so the context adds nothing to the ranking. The six-task 100-item mean is 0.407
against 0.375 chance, with no task above its chance interval.

A near-chance MMLU number at 2 GB is a measurement, not a reason to tune the test. It says the
table does not carry MMLU world knowledge at 49M or 1.109B tokens. The writing evaluation decides
whether the distribution it does carry can write.

## 6. Milestones

A milestone has one falsifier, stated before the run. A miss is recorded with its number and the
next milestone does not inherit a tuned threshold.

| id | milestone | gate | falsifier | status |
|---|---|---|---|---|
| W0 | corpus inventory and conversation split | every source extracted; manifest and hashes; no session crosses the split | a session appears on both sides | measured: 396 sessions, 8.73 MB active + 37 KB aux; live-checked 3 SillyTavern chats; 6 val exact duplicates removed; no session crosses |
| W1 | base writing baseline | held-out chat b/B and samples on the 49M table; unigram and order-2 floors | samples are loops or off-topic at every temperature | measured, falsifier fired: combined kn2 2.786 / chat kn4 2.135 pooled; roleplay 2.031 vs 2.309; 0.0 loop, 0.7 off-topic, 1.0 word salad |
| W2 | chat expert | mixed b/B below the base on held-out chat; sample preference ≥ base | expert raises b/B but loses blind preference | measured, not admitted: pooled win 0.697 b/B, roleplay loss 0.278; aux +0.0026 [−0.0001,+0.0102] |
| W3 | benchmark harness | count-model scorer reads lm-eval items; six-task and MMLU zero-shot baselines with per-task intervals | scorer disagrees with a hand-checked item | measured: MMLU 0.270 text / 0.225 letter, six-task 0.407, all at chance |
| W4 | 2 GB package | `RssAnon` ≤ 2 GB with the chosen tables, arena and session | over budget at load or at 2k context | not started |
| W5 | blind preference | 100 held-out prompts, named baseline, win/tie/loss with interval | no win over the base table | not started |
| W6 | grounded regression | M9 contract still passes when `ground` mode is requested | any fabricated factual claim | preserved, not product gate |

The old M0–M9 ladder stays in the archived note. M5's relation index and M9's session store are
reused by `ground` mode. They are not deleted; they are demoted.

## 7. What would kill the architecture

| risk | measurement that refutes it | response |
|---|---|---|
| the count model cannot write | held-out b/B worse than order-2; samples loop or drift at every temperature | record the negative; reopen the architecture or narrow the product |
| chat data is too small | chat expert overfits; held-out b/B rises when mixed | keep the general table; use chat only for style prompts |
| 2 GB is too small | the table that writes does not fit with runtime | prune contexts; drop levels; use a smaller corpus |
| the benchmark is near chance | MMLU and six-task at random, no knowledge signal | treat the table as a style model; add a knowledge corpus or a different base |
| the mixture is inert | a new expert moves b/B by less than its bytes | drop the expert; do not add mixture heads |
| the samples are generic | blind preference does not beat the base | change the corpus or the architecture, not the prompt template |

The load-bearing assumption is **the fitted distribution is good enough to sample prose from**. W1
measured it on the distribution that matters and the falsifier fired: the 49M table scores 2.0307
b/B on the held-out roleplay conversation but loops at 0.0 and drifts into fragments at 0.7 and
word salad at 1.0. The 1.109B table reaches 1.3363 b/B on its validation set but its samples are
also off-topic. The architecture is not yet a writing model. The next move is not a prompt
template: change the corpus, the effective context or the mixture, or narrow the product to the
part the table can carry. A dense fallback is out of scope.

## 8. Relationship to the other plans

`PLAN.md` is the dense NanoQuant track: Qwen3 packs, int8 KV, the cold store, `nous/serve/`. It is a
different model family and is not a dependency of this document. NanoQuant factorizes dense
weights; the count table has no dense weight to factor.

`bench/notes/2026-11-30-architecture-cascade.md` is the previous retrieval-first architecture. Its
measured results remain valid for `ground` mode:

- session store: 100/100 recall, 0/100 negative false reads, byte-identical rollback;
- relation index: 3/824 held-out contained, 6 fires, 3 wrong;
- M9: 18/50 false-premise echoes at 49M, 7/25 swaps detected;
- turn table: 85/1502 fires, precision 0.129.

Those numbers are evidence about exact reads, not about prose. They do not gate W1.

## 9. Code and commands

| path | role |
|---|---|
| `nous/examples/token_bank/` | fit, mixture, generation, grounded reads |
| `nous/src/token_kn.rs` | KN table, discounts, reads |
| `nous/src/doc_cache.rs` | document and decay experts |
| `nous/src/session.rs` | session slots and rollback |
| `nous/examples/bench_items.rs` | count-model scorer for lm-eval-format items |
| `nous/examples/bench_bpb.rs` | held-out bits-per-byte scorer |
| `bench/tools/chat_inventory.py` | chat extraction, split, live check |
| `bench/tools/chat_text.py` | NUL-delimited chat and aux renderer |
| `bench/tools/items_to_tsv.py` | JSONL item adapter |
| `bench/mmlu/` | MMLU sample, protocol and results |
| `bench/quality/items/` | six-task lm-eval-format items |

The first commands:

```sh
# W0: extract, live-check and split the conversation logs.
python3 bench/tools/chat_inventory.py --out bench/data/chat \
  --sillytavern-url http://127.0.0.1:8420 \
  --sillytavern-export "$HOME/Downloads/Ada Wong - 2026-11-13@20h03m02s863ms.jsonl" \
  --sillytavern-export "$HOME/Downloads/real.apk - 2026-11-21@09h54m52s599ms.jsonl"
python3 bench/tools/chat_text.py --dir bench/data/chat --aux

# W1: score held-out chat in bits per UTF-8 byte.
cargo run -p nous --release --locked --example bench_bpb -- \
  --fit <train.tok> --val <val.tok> --tokenizer <tokenizer.json> --kn 4 --threads 8

# W1 samples: fixed seed, one temperature, writing mode.
cargo run -p nous --release --locked --example token_bank -- convex \
  --fit <train.tok> --val <val.tok> --tokenizer <tokenizer.json> \
  --prompt "<held-out prompt>" --gen 128 --temp 0.7 --seed 1 --attempts 2 --no-abstain

# W3: score lm-eval-format items with the count table.
cargo run -p nous --release --locked --example bench_items -- \
  --fit <train.tok> --tokenizer <tokenizer.json> \
  --items bench/mmlu/mmlu-200.tsv --out bench/mmlu/results-200.jsonl
```

A benchmark result names the item file hash, the fit corpus hash, the table bytes, the command and
the machine. A sample result names the prompt, seed, temperature and the full output.
