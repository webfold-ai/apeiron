# Paragraph goal: baseline and protocol

Goal: a coherent 200-token paragraph from the count-only model, then an 800–1200-token scene with
a plot, at ≤2 GiB peak RSS. This note records the fixed protocol, the baseline, and every layer's
pre-registered falsifier. A layer that misses its falsifier is recorded here and dropped.

## Corpus

`euclaise/writingprompts`, train shard 0 (`train-00000-of-00002`), validation split. Each document
is `User: {prompt}\n\nAssistant: {story}\n`, NUL-separated for `pretok`.

The first build kept the dataset's pre-tokenized prompt spacing (`wo n't`, ``` `` ```, spaced curly
quotes) and the baseline samples copied it at the `Assistant:` boundary. The rebuild normalizes
both prompts and stories:

- ` n't` and ` 's/'t/'re/'ve/'ll/'d/'m` attach to the preceding word;
- ``` `` ``` and `''` become `"`; `[ WP ]` and its variants become `[WP]`;
- spaces inside curly quotes and around the curly apostrophe are removed;
- indentation around newlines and runs of spaces are collapsed;
- `? "` / `! "` close to `?"` / `!"`.

| stream | docs | tokens | bytes |
|---|---|---|---|
| `wp_train.tok` | 63,319 | 48,418,277 | 194,874,953 |
| `wp_val.tok` | 15,619 | 11,877,518 | 47,723,562 |

## Fixed protocol

50 held-out validation prompts, sampled once with `random.Random(2026)` over the filtered valid
prompts; the sentinel-separated set is `bench/wp-prompts-50.txt`. For each prompt: 200 generated
tokens, temp 0.7, top-k 50, three seeds (1, 2, 3), no repetition penalty, no abstain. The base
mixture is KN order 4 or 5 plus the fitted document cache and two decay caches (`--decay 64,512
--doc-discount 0.5 --alpha 0.5`).

Commands:

```sh
token_bank convex --fit ~/corpus/wp_train.tok --val ~/corpus/wp_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 5 --decay 64,512 --doc-discount 0.5 --alpha 0.5 --sample 4 --threads 8 \
  --prompt-file ~/corpus/wp50.txt --gen 200 --temp 0.7 --top-k 50 \
  --seed 1 --no-abstain --out ~/corpus/wp_base_o5_s1.jsonl

python3 bench/tools/prose_metrics.py bench/runs/wp-baseline/wp_base_o5_s*.jsonl
```

## Baseline

`bench_bpb` on the normalized val:

| order | entries | table | held-out b/B |
|---|---|---|---|
| 4 | 52,437,506 | 0.718 GB | 1.6420 |
| 5 | 93,707,801 | 1.280 GB | 1.6490 |

The b/B is above the pre-normalization 1.6016 / 1.6111 because normalization removes space bytes,
not because the model got worse; bits per byte rises when the same tokens cover fewer bytes. Use
only post-normalization numbers from here.

Prose metrics, 150 generations per order (50 prompts × 3 seeds):

| model | entity persistence | prompt retention | distinct-3 | copy-8 | LCS words |
|---|---|---|---|---|---|
| base order 4 | 0.060 | 0.0475 | 0.9902 | 0.0000 | 1.39 |
| base order 5 | 0.033 | 0.0377 | 0.9926 | 0.0000 | 1.37 |

Entity persistence is the fraction of generations with a capitalised, non-sentence-initial word
introduced in the first 50 tokens and repeated at or after token 150. Retention is the mean fraction
of distinct prompt content words (length ≥ 4, not a function word) present in the continuation.
Copy-8 is the fraction of continuation word 8-grams also present in the prompt; training-copy is
measured at the retrieval stage, against the retrieved paragraph. The entity test is a
capitalisation heuristic, not NER.

Sample (order 5, seed 1, prompt 0):

```text
User: [WP] "Those eyes of yours could swallow stars, galaxies and universes. What hope did I ever have?"

Assistant:  The last thing I saw was the lack of money, and I was able to get the cure for cancer.
I don’t have any money. I just wanted to see what the world has never seen a more beautiful or
inviting person. ... Assistant: " Hey, what are you doing?" She asked, her voice dangerous.
```

The prompt's content words never appear; the model produces generic dialogue. This is the failure
the layers must move.

## Human ceiling on the same statistics

The thresholds above were written before a human reference existed. Fourteen thousand five
hundred and nine val prompt→story pairs, scored on the story's first 200 tokens with the same
tools (`bench/tools/detok_wp.py --records`):

| statistic | human val, first 200 | human, same 20 dev prompts |
|---|---:|---:|
| prompt retention | 0.153 | 0.147 |
| late retention | 0.056 | 0.065 |
| entity persistence (prose heuristic) | 0.080 | 0.100 |
| name late (heuristic names) | 0.106 | 0.200 |
| distinct-3 | 0.991 | 0.989 |
| copy-8 | 0.0006 | 0.002 |

Only **3.9%** of human stories reach retention ≥0.60, and 8% reach entity persistence ≥0.60. The
pre-registered absolute thresholds are above the human rate on the same statistic, so they cannot
certify human-level prose. The owner approved the human-relative replacement: annotated entity
late ≥0.60, retention ≥ the measured human mean (0.147 on the dev prompts, 0.153 on val), late
retention ≥0.065, blind preference ≥60%, RSS and throughput unchanged. The absolute 0.60 numbers
stay in the record as pre-registered but invalid.

## Phase 1 thresholds (pre-registered)

Against order-5 baseline:

- entity persistence ≥0.60 of prompts and ≥25% relative over baseline;
- prompt content-word retention ≥0.60;
- distinct-3 within 10% of baseline; copy-8 <0.15;
- blind pairwise preference ≥60% over baseline on 50 pairs, owner-confirmed;
- peak RSS ≤2 GiB; ≥50 tok/s on 8 vCPU.

> **Correction.** The first two thresholds are above the human rate (previous section). Read them
> as written for the record, and read the human-calibrated table beside them for a decision.

## Layer falsifiers (pre-registered)

1. **Match expert** (4-token suffix → matched continuation). Falsifier: <10% relative gain in
   entity persistence at 200 tokens, or >10% relative loss in distinct-3. Scope: document-local
   match first; a corpus-wide `MatchHead` is a second step only if the local match pays.
2. **Retrieval expert** (hashed paragraph sketch, top-8 counts as a fixed expert). Falsifier: <10%
   relative gain in prompt retention, or copy-8 ≥0.15, or <55% blind win.
3. **Position/discourse expert**. Falsifier: no increase in endings that resolve the premise, or a
   repetition increase.
4. **Count-feature reranker**. Falsifier: <60% blind win over the best expert mixture.

## Correction: the Phase 1 pass was format tokens

`bench/tools/entity_metrics.py` reproduces the Phase 1 entity statistic and reports the corrected
statistics beside it. The old heuristic counted `Assistant`, `WP`, `PI` and contractions as
entities. It also scored tokens after a `User:`/`Assistant:` handoff, which is document format, not
prose. On 20 dev prompts x 3 seeds, order 5:

| config | old entity | fixed entity | name late | retention | late retention | role escape | scored tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| base order 5 | 0.033 | 0.000 | 0.014 | 0.032 | 0.014 | 0.387 | 128 |
| prompt weight 0.4 | **0.650** | 0.017 | 0.000 | 0.474 | 0.370 | 0.683 | 66 |
| prompt weight 0.5 | **0.733** | 0.033 | 0.000 | 0.490 | 0.425 | 0.717 | 53 |
| retrieval weight 0.3 | 0.067 | 0.000 | 0.000 | 0.057 | 0.021 | 0.383 | 120 |
| base order 4, block-role | 0.033 | 0.000 | 0.000 | 0.052 | 0.023 | 0.000 | 159 |

The prompt-weight pass is an artefact: `Assistant` and `WP` recur late, and the prompt bag cuts the
scored text from 128 to 53-66 tokens. The corrected entity rate is 0.00-0.03, not 0.65. The
prompt-weight configuration is dropped.

`--block-role` blocks the `Ass`/`istant` pair at a line start and the exact role tokens elsewhere.
It removes role escape entirely (0.387 -> 0.000) and raises the scored continuation from 128 to 159
tokens. This is a decoder control, not a fitted count.

## The base does not carry a prefix

Six val stories were cut at a sentence boundary near token 70 and continued for 200 tokens, order
4, block-role, `~/corpus/story_prefixes.txt`:

| decode | prefix content in last 50 | repeated 4-grams | first-50/last-50 Jaccard |
|---|---:|---:|---:|
| temp 0.7, top-k 50 | 0.021 | 0.001 | 0.174 |
| greedy, no-repeat 4 | 0.051 | 0.000 | 0.254 |

Even given a real story prefix, the continuation has abandoned 95-98% of the prefix's content words
by token 200. Greedy collapses into a loop within 20 tokens; no-repeat 4 removes exact loops but
cycles through a small set of generic phrases. The bottleneck is the generator's state, not the
prompt bag, the match expert or the entity metric.

Order 4 is the product configuration: held-out val `1.6420 b/B` against order 5 `1.6490`, at 0.718
GB instead of 1.280 GB. Order 5 has no measured quality advantage and exceeds the 2 GiB budget on
the box (2.36-2.38 GB peak before Phase 2).

## Retrieval: hashed sketch to rare-cue postings

The 128-bucket content sketch retrieves on common words. Top-1 prompt content-word Jaccard over the
20 dev prompts is **0.016** (0.4 shared content words); five examples retrieved for "Shyamalan" are
space stories, police torture and batman. A rare-cue inverted index (`--retrieval-sparse`) weights
each content token by IDF and drops any token above a quarter of the documents. It raises top-1
Jaccard to **0.098** (2.4 shared content words, 6x) and retrieves the right situation: every
Shyamalan top-5 is a Shyamalan story, every Ash Ketchum top-5 is a Pokemon story, the devil prompt
retrieves afterlife stories, and the Elon Musk prompt retrieves stranded-alien stories.

Token-level interpolation of the retrieved story still fails. At k=1 and position weight 0.5 the
output follows the template's topic but stutters (`in in`, `my my`, `the to`): interpolating two
peaked next-token distributions produces a third sequence that follows neither. Position weight 0.2
raises late retention only 0.023 -> 0.031; 0.4 lowers it to 0.010; 0.7 degenerates. The position
expert is dropped at the token level. The rare-cue index is kept: it is the first component that
finds an on-topic episode, and it is the store the next layer reads.

## Entity ledger: the focus, and its one read

`examples/token_bank/ledger.rs` is the working-memory layer. It extracts up to four candidates
from the prompt in salience order: adjacent capitalized runs (`Elon Musk`, `Ash Ketchum`), then
determiner phrases (`the man`, `the problem`, `the island`). A candidate's head word must pass the
fitted unigram's rare-token mask; the lowercase id decides, so `You`/`Every`/`Now` do not enter as
names. A short `NOT_A_NAME` list rejects the prompt's instruction verbs (`Write`, `Describe`,
`Based`, `Rumor`), which are rare enough to pass the mask. The focus is slot 0.

The one read is a sentence-boundary mention: if the focus's head token has not appeared for
`--ledger-interval` generated tokens, copy its surface into the output and resume sampling. The
span is the prompt's entity; the base model chooses every predicate around it. No new fitted
weights.

Twenty dev prompts, three seeds, order 4, block-role. `--names bench/wp20dev-names.tsv` annotates
the five prompts that actually name a proper entity; the heuristic detector mistakes `Based`,
`Describe`, `Write` and `Rumor` for names and is reported beside it.

| config | retention | late retention | annotated name late | heuristic name late | distinct-3 | copy-8 | scored tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| base, 3 seeds | 0.052 | 0.023 | 0.000 | 0.000 | 0.990 | 0.000 | 159 |
| human, same 20 | 0.147 | 0.065 | 0.200 | 0.200 | 0.989 | 0.002 | 150 |
| ledger interval 40, seed 1 | 0.153 | 0.103 | **1.000** | 0.556 | 0.988 | 0.000 | 155 |
| ledger interval 40, seed 2 | 0.174 | 0.102 | **0.800** | 0.444 | 0.991 | 0.000 | 157 |
| ledger interval 40, seed 3 | 0.152 | 0.120 | **1.000** | 0.556 | 0.980 | 0.000 | 156 |
| ledger interval 80, seed 1 | 0.145 | 0.105 | 0.600 | 0.333 | 0.989 | 0.000 | 157 |
| ledger interval 80, seed 2 | 0.141 | 0.081 | 0.400 | 0.333 | 0.992 | 0.000 | 155 |
| ledger interval 80, seed 3 | 0.152 | 0.087 | 0.600 | 0.556 | 0.981 | 0.000 | 153 |

Interval 40 reaches the human topic-retention mean and exceeds the human late-retention mean. The
annotated name rate is 0.80–1.00 against a human 0.20; the mechanism guarantees a mention every
interval, so this measures that the layer is connected, not that the model binds the entity. The
interval-80 arm mentions less often and loses 0.02–0.03 late retention; the blind test decides
whether the shorter refrain reads better.

Peak memory of the interval-40 run, sampled by `bench/tools/rss_run.py`: **1159.3 MiB `VmHWM`,
1155.7 MiB sampled `RssAnon`**, 20.0 s wall including the fit. Generation is ~400 tok/s on 8 vCPU
(mean 0.48 s per 200-token continuation), above the 50 tok/s gate.

`name_late` compared a lowercased `prompt_name` to case-preserved continuation words, so it read
0.000 on every run, including texts that repeat the name. The comparison now lowercases the
continuation word; the human and ledger numbers above are after that fix. `bench/tools/
entity_metrics.py` also gains `--names` so the denominator is an annotated entity, not a
capitalized prompt verb.

## Do not rehash: from-scratch transformer training is closed

- The step-500 run is the last from-scratch transformer training on this box. Any transformer
  comparison uses a published checkpoint.
- Published checkpoints: `roneneldan/TinyStories-1M/3M/9M/28M/33M` (GPT-Neo; 2.1M stories of 3-5
  paragraphs over a ~1.5k-word vocabulary); HF `gpt2` (124M) as the open-domain reference.
- nanochat is a training harness, not a shipped checkpoint; using it as a baseline means training
  it, which is the same mistake.
- The evidence is online: TinyStories (arXiv:2305.07759), nanochat README. Do not spend compute to
  rediscover it.

## Next: beat TinyStories-33M on its own corpus

The bar is the published 33M GPT-Neo checkpoint, not a self-trained model.

Protocol, fixed before the run: 20 held-out TinyStories beginnings (not in the count model's fit),
200 tokens, temperature 0.7, top-k 50, 3 seeds; count model order 3/4 on the same text; b/B on
TinyStories-valid; blind pairwise page. The count model must (a) win >=60% blind and (b) have a
lower b/B than TinyStories-33M. If either fails, it does not beat the reference; report the gap and
stop. Peak RSS <=2GiB and >=50 tok/s still apply.

### Result: the published reference wins its home corpus

| | count order 3, 16k | TinyStories-33M |
|---|---:|---:|
| model / table | 1.50 GB tables | 68.5M params total (28.3M non-embedding), 281 MB |
| training | 445.1M tokens, **52 s** | published checkpoint, 2.1M stories |
| val b/B | **1.0189** (4.48M tokens) | **0.4782** (2,000 docs, 1.59 MB) |
| sampled bits/token | 3.0 | 1.54 |
| 200-token retention | 0.114 | **0.362** |
| entity persist | 0.15 | 0.10 |
| distinct-3 | 0.965 | 0.960 |
| generation | ~400 tok/s | 45 tok/s |

Order 3 is the largest table that fits the 2 GiB inference cap (1.35 GB order-3 table plus
experts); order 4 would exceed it. The count model loses b/B by **0.54** and prompt retention by
**0.25** on the reference's home corpus. The transformer is the better compression of the
formulaic story distribution; this is the Bitter Lesson result at matched data, not a training
artifact.

**On the product corpus the reference is off-domain.** On the 20 WP prompts, TinyStories-33M
retains 0.107 prompt content, late retention 0.061, annotated name late 0.000, and invents
simple-story words; the count ledger retains 0.153 / 0.103 / 0.800. Blind pages:
`blind_tiny33_vs_count_s1.html` (TinyStories corpus) and `blind_wp_ledger_vs_tiny33.html` (WP).

## Round 2: close the b/B gap inside 2 GiB

Owner's question is the right one: can 1.0189 become 0.4782, and can retention approach 0.362,
without leaving 2 GiB. The blind-preference detour is dropped. The statistic is val b/B and the
200-token retention; the blind page is read after, not instead.

Order of measurement, each one falsifier:

| # | run | statistic | red if |
|---|---|---|---|
| 1 | KN order 4 on TinyStories (fit only) | val b/B, table bytes | b/B gain < 0.02 for >2.5 GB of table |
| 2 | order 3 + `--count-attn --oracle` | val b/B, oracle b/B, attn bucket bits | b/B >= 1.00 (head is noise) |
| 3 | order 3 + count-attn, longer keys (4/8) | val b/B, table bytes | <= 0.90 improvement over run 2 |

The oracle number in run 2 decides where the gap lives: if oracle <= 0.75, the experts already
contain the answer and only the gate loses it — a per-token gate is the fix, no new table. If
oracle >= 0.95, the experts themselves are too weak and the fix is a longer-key copy head or a
higher order, not gating.

Target for this round: val b/B <= 0.90 (20% of the gap), with the fit + generation inside 2 GiB.
A run that improves b/B but cannot generate under 2 GiB is a diagnostic, not a product config.

## Round 2 result: the table ceiling is 0.82, not 0.48

Measured on the box, 445.1M fit tokens, 2.24M scored val tokens:

| config | val b/B | tables | oracle ceiling |
|---|---:|---:|---:|
| order 3, no head | 1.0189 | 1.40 GB | — |
| order 3 + count-attn (uncalibrated) | 1.0184 | 1.40 GB | 0.9272 |
| order 3 + count-attn (base-smoothed) | 1.0160 | 1.40 GB | 0.9275 |
| order 4, no head | 0.9016 | 2.64 GB | — |
| order 4 + count-attn, compacted | **0.8982** | **648 MB** | **0.8182** |

The head was mis-calibrated, not mis-sized: spreading `1 - precision` over 16k tokens cost
13.5 bits per firing. Smoothing the residual into `p0` removes that cost (1.0184 -> 1.0160) and
makes the head harmless, but its candidate is right only 5.3% of the time below q=.25 and 32.4%
between .25 and .5. More heads of this kind multiply a weak signal, not a strong one.

The oracle line is the decision: with base, doc, two decays, count-attn and order 4 as experts,
the best possible per-token selection is **0.8182 b/B**. The mix is 0.080 above it. No gate,
blend or head count over these experts reaches 0.478. Order 5 would move the ceiling by ~0.01.

Command: `token_bank convex --fit ts16k_train.tok --val ts16k_valid.tok --tokenizer ts16k.json
--kn 4 --decay 64,512 --doc-discount 0.5 --alpha 0.5 --sample 4 --threads 8 --count-attn --oracle
--prompt-file dev20.txt --gen 200 --temp 0.7 --top-k 50 --seed 1 --no-abstain`.

`TokenKn::compact` returns the slack the pre-size law leaves: TinyStories order 3 holds 17.2M live
pairs in 149M slots. Rehash at 8/7 load frees 1.99 GB and does not change a single read
(`compacting_the_tables_preserves_every_read`, 36 token_kn tests pass). Every `fit_*` now calls
it automatically and logs `kn compact: freed X.X MB`; the explicit call is gone from `convex`.
Verified on the 445M-token run: same 0.8982 b/B, same 648 MB tables, line printed by the fit.
Fit peak still includes the pre-size allocation; the 648 MB is the inference table. `src/token_kn.rs`
is extracted, so `proof/regen.sh --check` needs the owner's regen.

Count generation with order 4 + head on the 20 held-out beginnings: retention 0.128 (order 3
0.114, TinyStories-33M 0.362), distinct-3 0.967, copy-8 0.000, entities 0.50, entity persist 0.00.
The b/B gain did not buy coherence.

## Round 3: the remaining count-only levers, bounded

Two probes on the box, 42M train tokens (200k stories), 400 held-out stories, sampled every 4th
position:

| suffix k | coverage | top-1 copy | copy bits/token | unigram bits/token |
|---:|---:|---:|---:|---:|
| 4 | 0.833 | 0.469 | 5.70 | 8.56 |
| 8 | 0.355 | 0.692 | 6.92 | 8.58 |
| 12 | 0.198 | 0.850 | 7.52 | 8.64 |

On covered positions the k=12 copy costs 3.01 bits/token, below the order-4 KN's 3.81 overall.
But it covers only the repeated contexts, where KN is already strongest; the 65-80% of positions
with no long match are the unseen contexts that cost 5.1 bits. At full 445M-token coverage the
expert is worth an estimated 0.05-0.08 b/B, not 0.4.

Story retrieval by the opening 64 tokens is dead as a coarse expert: top-1 same-position copy
0.0156 over 49,471 positions, and the top-10 stories' unigram cache costs 9.23 bits/token against
the global unigram's 8.71. The opening of a TinyStories story is generic; it retrieves genre, not
plot. `bench/tools/retrieval_probe.py`, `bench/tools/suffix_probe.py`.

The 2 GiB cap does not exclude the reference: TinyStories-33M is 281 MB, the order-4 count model
is 648 MB. At this scale the count model loses on both size and b/B. It wins on fit time (52 s vs
~30 GPU-hours) and generation speed (~400 vs 45 tok/s). A count-only model that beats 0.478 on
TinyStories would need compositional generalization the count experts do not contain; the oracle
over every expert measured is 0.818.

## Round 4: four builds (owner-approved)

Product scope amendment: the shipped model becomes count tables **plus a low-rank factorization of
the count tensor** (~2-4M weights, 10-16 MB), fit by alternating least squares on the count tensor.
O(1) per token, no attention, no depth, no gradient step. The <=10k linear reranker limit still
governs the gate.

An earlier sampled-softmax SGD fit of the same factorization reached 4.48 val bits/token after
250M token updates. That run was not approved, is deleted from the tree, and its number is not
evidence for the ALS fit; the two optimisers solve different objectives.

The reference is TinyStories-33M: **0.4782 b/B** on the same val set, and its generations on the
same 20 prompts. The internal per-token selection over the current experts is the **expert
ceiling** (0.8182), not an oracle: it bounds what reweighting the current experts can do and says
nothing about the transformer's text. Baseline: order 4 + base-smoothed count-attn, 648 MB tables,
val b/B **0.8982**, retention 0.128. Targets: 1.5x closer to the reference = **0.758**; 2x =
**0.688**.

| # | build | parameterization | per-token cost | falsifier |
|---|---|---|---|---|
| 1 | per-token gate | softmax over ~12 experts from ~16 count features, <=10k weights | O(F*K) | b/B >= 0.87 |
| 2 | long-key / span heads | key 4..16, exact verified match, multi-candidate, precision by key length x rarity | O(1) amortized, rolling hash | <0.01 b/B over gate |
| 3 | factorized count tensor | log p(y\|x) = b_y + sum_j E_j[x_{t-j}] . V_y, d=32-64 | O(V*d); fit O(nnz*d) | interpolated >= 0.80 |
| 4 | retrieval expert | rare-cue postings -> top-k stories -> continuation counts smoothed on p0 | O(postings) per segment | gain <0.01, or copy-8 >0.15 |

Sequence 1 -> 2 -> 3 -> 4. The gate is the harness for 2 and 4; 3 is the only lever that can move
the ceiling and is built in parallel. Headroom is not additive: each falsifier is read on its own
score-half run against the previous configuration.

### Round 4 item 1: the per-token gate

`--token-gate` fits `w(x) = softmax(Theta f(x))` on the tune rows, 22 causal features (KN depth
one-hot, document load, decay mass, count-attention precision/key length/offset, position,
repetition rate) and 12 experts: **110 weights**. Adam, 150 iterations, initialised at the global
EM mixture. The score half is unchanged otherwise.

| configuration | score b/B |
|---|---:|
| order 4 + count-attn + bucket EM | 0.8982 |
| + per-token gate (110 weights) | **0.8949** |
| per-token expert ceiling over the same experts | 0.8182 |

Tune 0.9063 -> 0.9028. The gate captures 4% of the 0.077 expert-ceiling gap. The reason is
structural: the ceiling selects on `p_k(y)`, the gate sees only the prefix, and the target-dependent wins are not
predictable from coverage. The gate stays as the harness for later experts (it is where their
per-token weight will be fit), but it is not the lever to 0.758.

## Status

- [x] normalized corpus and baseline
- [x] metric corrected; Phase 1 pass disproved
- [x] human ceiling measured; absolute 0.60 gates shown to be above human
- [x] block-role decoder control (role escape 0.387 -> 0.000)
- [x] rare-cue retrieval index (top-1 Jaccard 0.016 -> 0.098)
- [x] entity ledger: annotated name late 0.80-1.00, retention at human mean, RSS 1.16 GiB
- [ ] match expert: dropped (2-4 fires in 60; below falsifier)
- [x] retrieval expert: bag dropped; token-positional dropped (window re-read garbles)
- [x] span read: story plan implemented as an expert; 10M smoke legible, 48.4M graded run open
- [ ] position expert: token-level dropped; sentence-level open
- [ ] blind verdict: `blind_ledger_i40_s1.html` (Qwen), `blind_tiny33_vs_count_s1.html`
      (TinyStories), `blind_wp_ledger_vs_tiny33.html` (WP), `blind_open4_vs_o5.html` (opener
      arm); owner not yet judged, so the ≥60% gate is open
- [ ] scene (Phase 2): 1000 tokens generated on the exact table; no plot (see Exact table)
- [ ] restart with the fixed 50 test prompts only after config and gates are fixed

## Bake-off: count stack vs a small transformer

The owner signed off on one matched-compute comparison after the ledger moved presence to the
human mean without fixing coherence. The diagnosis is the Bitter Lesson: the handcrafted layers
are local complexity, and the test is whether one general sequence model wins at this budget.

**Arms**

| arm | model | tokenizer | corpus | seeds |
|---|---|---|---|---|
| count-best | order 4 KN + doc/decay convex + ledger i40 | Qwen 151k | 48M WP tokens | 1, 2, 3 (existing) |
| count-simple | order 4 KN base, no experts | WP 32k | 45.27M WP tokens | 1, 2, 3 (existing) |
| transformer | 11.68M params, 4 layers, dim 256, 8 heads, ff 1024, seq 512, from scratch | WP 32k | 45.27M WP tokens | 1, 2, 3 |

**Measured setup**

- WP 32k tokenizer: byte-level BPE, 32,768 ids, 96 MB training sample, 14-token round trip ok.
- `pretok`: 63,319 train docs / 45,270,235 tokens; 15,619 val docs / 11,124,091 tokens.
- Count on WP 32k, order 4: KN base **1.6391 b/B**, convex **1.6041 b/B**, fit 6.6 s.
- Transformer training: **3,350-3,400 tok/s** on 8 vCPU, batch 32 × 512, 11.68M parameters,
  **~4.4 h/epoch**; two epochs requested, checkpoint each 500 steps and each epoch.
- Initial loss after GPT-style init: 10.449 nats/token = ln(32,768); the first launch used
  std-1 embeddings with loss 171 and was stopped at step 100.

**Decision rule, fixed before the transformer samples**

1. Primary comparison: count-best vs transformer on the 20 dev prompts, 200 tokens, 3 seeds,
   temperature 0.7, top-k 50, blind pairwise page.
2. The transformer wins only if it reaches blind preference ≥60% over count-best **and** meets
   the human-relative gates: retention ≥0.147, late retention ≥0.065, annotated name late
   ≥0.60, distinct-3 within 10% of the count-best value, copy-8 <0.15, peak RSS ≤2 GiB, and
   ≥50 tok/s generation on 8 vCPU.
3. If it wins, the count-only constraint was the ceiling for this corpus and compute budget.
   If it does not, the count thesis stands on evidence and the next count step is data/context
   scale, not another handcrafted expert.
4. The fixed 50 test prompts stay unused either way.

The controlled 32k arm separates tokenizer and experts: transformer vs count-simple isolates the
architecture; transformer vs count-best is the product comparison.

### Result: stopped at step 500 (0.55 h)

The owner stopped the run at the first checkpoint: training compute was never matched, and the
published evidence already bounds what 45M tokens buy.

| quantity | count order 4 | transformer step 500 |
|---|---|---|
| tokens processed | 45.27M | 8.19M |
| wall time | 6.6 s | 33 min |
| tokens/s | 6.86M | 4,173 |
| likelihood | **1.6391 b/B val** | 5.6319 nats/token train = **~1.93 b/B train** |
| 200-token sample | retention 0.0915 base, 0.153 ledger | 0.0774; late 0.0216; annotated name late 0.00 |

Step 500 is 6ND = 5.7e14 FLOPs and 0.18 epoch. The continuation also emits the document marker
(`Assistant:`) inside the prose, and the scored continuation truncates at it. This is a measured
negative at 0.55 h, not a full-budget result; it is stopped because the prior below makes the
remaining 5.5 h uninformative for the product question.

**Why the full run is not informative**

- TinyStories (arXiv:2305.07759, abstract): a 125M-parameter GPT-2 small "can rarely generate
  coherent and consistent English text beyond a few words even after extensive training."
- TinyStories' coherent models are 1M-35M parameters, 1-8 layers, over 2.1M stories of 3-5
  paragraphs and a ~1.5k-word vocabulary, trained on a single V100 for at most 30 hours (§1, §4).
  The simplified domain is what buys coherence at that size.
- nanochat's GPT-2-capability speedrun is 4e19 FLOPs (~1.5 h on 8×H100); its CPU recipe
  "dramatically shrinks the LLM" and "will not get strong results in this way" (README).

Our 11.7M model has seen 8.2M tokens of a 45M-token open-vocabulary corpus at 5.7e14 FLOPs. The
tiny coherent models above used four to five orders of magnitude more compute on a far simpler
domain. The count model reaches 1.6391 b/B in 6.6 s. The gap measured here is compute and data,
not an architecture head-to-head.

**Outcome against the pre-registered rule:** the arm is closed before the gate. The count stack
remains the product; the count-only constraint is not the binding ceiling at this budget, and
200-token coherence is not reachable by a decoder patch. The fixed 50 test prompts stay unused.

## Do not rehash: from-scratch transformer training is closed

- The step-500 run is the last from-scratch transformer training on this box. Any transformer
  comparison uses a published checkpoint.
- Published checkpoints: `roneneldan/TinyStories-1M/3M/9M/28M/33M` (GPT-Neo; 2.1M stories of 3-5
  paragraphs over a ~1.5k-word vocabulary); HF `gpt2` (124M) as the open-domain reference.
- nanochat is a training harness, not a shipped checkpoint; using it as a baseline means training
  it, which is the same mistake.
- The evidence is online: TinyStories (arXiv:2305.07759), nanochat README. Do not spend compute to
  rediscover it.

## Next: beat TinyStories-33M on its own corpus

The bar is the published 33M GPT-Neo checkpoint, not a self-trained model.

Protocol, fixed before the run: 20 held-out TinyStories beginnings (not in the count model's fit),
200 tokens, temperature 0.7, top-k 50, 3 seeds; count model order 3/4 on the same text; b/B on
TinyStories-valid; blind pairwise page. The count model must (a) win >=60% blind and (b) have a
lower b/B than TinyStories-33M. If either fails, it does not beat the reference; report the gap and
stop. Peak RSS <=2GiB and >=50 tok/s still apply.

### Result: the published reference wins its home corpus

| | count order 3, 16k | TinyStories-33M |
|---|---:|---:|
| model / table | 1.50 GB tables | 68.5M params total (28.3M non-embedding), 281 MB |
| training | 445.1M tokens, **52 s** | published checkpoint, 2.1M stories |
| val b/B | **1.0189** (4.48M tokens) | **0.4782** (2,000 docs, 1.59 MB) |
| sampled bits/token | 3.0 | 1.54 |
| 200-token retention | 0.114 | **0.362** |
| entity persist | 0.15 | 0.10 |
| distinct-3 | 0.965 | 0.960 |
| generation | ~400 tok/s | 45 tok/s |

Order 3 is the largest table that fits the 2 GiB inference cap (1.35 GB order-3 table plus
experts); order 4 would exceed it. The count model loses b/B by **0.54** and prompt retention by
**0.25** on the reference's home corpus. The transformer is the better compression of the
formulaic story distribution; this is the Bitter Lesson result at matched data, not a training
artifact.

**On the product corpus the reference is off-domain.** On the 20 WP prompts, TinyStories-33M
retains 0.107 prompt content, late retention 0.061, annotated name late 0.000, and invents
simple-story words; the count ledger retains 0.153 / 0.103 / 0.800. Blind pages:
`blind_tiny33_vs_count_s1.html` (TinyStories corpus) and `blind_wp_ledger_vs_tiny33.html` (WP).

## Exact table: the owner decision, measured

After the cut probe (`2026-11-30-count-softmax-trichotomy-thread.md` §6.7), the product read is the
exact count table. The only compression is `TokenKn::compact`, which drops empty hash slots; the
deep-level prune (`--kn-deep-min-total 12`) is off, so every context the 48.4M-token fit saw is in
the table.

```sh
token_bank convex --fit ~/corpus/wp_train.tok --val ~/corpus/wp_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 1 --decay 64,512 --doc-discount 0.5 --alpha 0.5 \
  --sample 4 --threads 8 --prompt-file ~/corpus/wp20dev.txt --gen 200 \
  --temp 0.7 --top-k 50 --seed 1 --no-abstain --block-role \
  --ledger --ledger-interval 40 --out ~/corpus/wp_exact_o4_s1.jsonl
```

| quantity | value |
|---|---|
| fit tokens | 48,418,277 |
| live pairs | 52,437,506 (24,957 + 3,541,221 + 16,705,283 + 32,166,045) |
| compacted table | 551,338,468 B (551 MB) |
| fit | 9.0 s |
| val b/B, base | **1.6424** (5,937,490 scored tokens) |
| val b/B, doc/decay mix | **1.6103** |
| prior order-4 baseline | 1.6420 |
| retention / late, seed 1 | **0.1578 / 0.0996** |
| retention / late, 3 seeds | **0.1425 / 0.1005** |
| annotated name late | **0.800** |
| distinct-3 / copy-8 | 0.9883 / 0.000 |
| generation | 314.7 tok/s |
| inference peak `VmRSS` | **1,779.7 MiB** |

The full table reproduces the order-4 baseline. Seed 1 passes the human-relative proxy gates
(retention 0.1578, late 0.0996, name 0.800); the 3-seed retention is **0.1425**, **0.0045 below**
the 0.147 human mean, so the retention gate is red on the protocol mean (0.1578 / 0.1431 / 0.1266
for seeds 1/2/3). The blind preference is unread. The text is still word salad: `The ground shook
as I reached out to touch the ground... The world has been raining for a split second, the woman.`
The exact table settles the read; it does not supply the key.

The pruned-table ledger runs on the same 20 prompts were 0.153 / 0.174 / 0.152 (mean **0.160**);
the exact table is 0.0175 lower. The rare 4-gram contexts the prune removed were acting as
smoothing for prompt retention, not only as compression.

The whole harness peaks at 2,233 MiB during the tune pass, before generation. The generation phase
frees the tune rows and the score half, so the inference footprint is the 1,779.7 MiB row above;
the table itself is 551 MB.

Scene: the Elon Musk/Prometheus dev prompt, 1000 tokens, seed 1, same table. **1000 tokens in
3.14 s (319.0 tok/s); inference peak `VmRSS` 1,778.2 MiB, `RssAnon` 1,774.4 MiB.** Metrics:
retention 0.1765, late 0.1176, name late 1.000 (heuristic), distinct-3 0.9245, copy-8 0.000. The
ledger keeps `Elon Musk` in the text every 40 tokens; the 4-gram read supplies generic clauses
(`Elon Musk is actually a small child`, `Elon Musk is convinced that we live in a world`), not a
plot. The scene gate stays red.

## Exact row generation base

The fit is the exact table; the generation base was still the discounted KN interpolation
(`TokenKn::read_view`). `--exact-base` reads the exact row of the deepest observed context,
`c(x,y)/c(x)`, with no discount, zero on an unobserved successor, and a context-level backoff to
the next shorter row. `TokenKn::read_exact_view` is the read; it is a sampling read, not a
likelihood (an unseen successor of a seen context has zero mass).

```sh
token_bank convex ... --exact-base --prompt-file ~/corpus/wp20dev.txt --gen 200 \
  --temp 0.7 --top-k 50 --seed <1..3> --no-abstain --block-role \
  --ledger --ledger-interval 40 --out ~/corpus/wp_exact_base_o4_s<seed>.jsonl
```

| quantity | KN base | exact row |
|---|---:|---:|
| retention, seed 1 / 2 / 3 | 0.1578 / 0.1431 / 0.1266 | **0.1647 / 0.2005 / 0.1533** |
| retention, mean | 0.1425 | **0.1728** |
| late retention | 0.1005 | **0.1393** |
| annotated name late | 0.800 | **0.9333** |
| distinct-3 / copy-8 | 0.9889 / 0.000 | 0.9955 / 0.000 |
| generation, 3 seeds | 306.5 tok/s | 286.6 tok/s |
| val b/B, base / mix | 1.6424 / 1.6103 | unchanged |

All three seeds clear the 0.147 human mean, and the mean gains **+0.0303**. The text is still word
salad: the Elon Musk prompt produces `Elon Musk's emails`, `Elon Musk is actually a stranded
alien`, and `stream video back to Earth`, but no plot. The retention, late and name gates are green;
the coherence gate is not measured by them and the blind preference is unread. The exact row is a
harder key on observed contexts, not a soft key; the next lever is `--long-head`, the document's own
exact longest-suffix match.

## Key probes and the state

Two count-fitted keys, same 20 dev prompts x 3 seeds, exact row base:

| arm | val b/B | retention | late | name late | longest repeated span | text |
|---|---:|---:|---:|---:|---:|---|
| exact row | 1.6103 | 0.1728 | 0.1393 | 0.9333 | 2.47 | salad |
| + long head | 1.6037 | 0.1812 | 0.1432 | 1.0000 | 3.30 | salad, self-repeat |
| + class 128 | 1.6010 | 0.1564 | 0.1225 | 0.9333 | 2.67 | salad |
| + plan 32 | 1.6053 | 0.1683 | 0.1083 | 0.9333 | 2.52 | salad, topic drift |
| + tape 2 | 1.6076 | 0.1640 | 0.1324 | 1.0000 | — | salad |

The long head's gain is self-repetition: repeated 8-grams 0 -> 0.117 per text, the longest prompt
run stays 1.8 words. The class bigram is the best val b/B (weight 0.0469, full coverage) but loses
0.0164 retention; its generation was rerun after the prompt-file harness fix. The plan expert fits
in 1.0 s on 3.1M sentences, carries 0.0306 of the mixture and improves b/B by 0.0050, but late
retention drops 0.0310 and the text is the same salad.

The read is not the bottleneck. More data lowers the local b/B; the long key repeats; the class key
predicts and loses retention; the sentence-topic state predicts a little and loses late retention.
The ordered event tape is the state the word-salad theorem specifies: a key over the last content
events in time order, `p(y) = (c(y) + (r + a)·p0(y)) / (total + a)`. It fits in 9.4 s, 5.4M keys,
covers 70.4% of scored tokens, carries order at the table level, and the EM gives it **0.0108**;
the mix gains 0.0027 b/B and the prose does not move (retention 0.1640, seed 1 0.1424 below the
0.147 floor). Order over surface token ids is measurable and nearly valueless. The next arm keys
the same tape on typed events (subject, verb, object), where the proof's witness lives; a longer
surface order is not the lever.

## Suffix base: the exact row at the longest observed context

Pre-registered before the 20-prompt run. The order-4 row backs off at `Assistant:` to one row
shared by every prompt, and the word-salad witness is a short suffix plus a bag. This arm keeps the
whole suffix in a suffix array over the 48.4M-token fit stream and reads the successor counts of
the longest suffix in `--suffix-floor..=--suffix-order` tokens with at least `--suffix-min`
occurrences, smoothed over the exact row. The read is a base dial, not a new expert: at a long
match it replaces the base distribution, and at no match it leaves the exact row unchanged.

Statistic: blind pairwise preference against the exact-row control on the 20 dev prompts x 3 seeds,
200 tokens, temperature 0.7, top-k 50; retention, late retention, annotated name late, distinct-3,
copy-8, tok/s and peak RSS. Threshold: preference >= 60%, retention >= 0.147, late >= 0.065, name
late >= 0.60, distinct-3 within 10% of the control, copy-8 < 0.15, >= 50 tok/s, peak RSS <= 2 GiB.
Falsifier: preference < 60%, copy-8 >= 0.15, any gate red, or prose still illegible at 200 tokens.
In that case the suffix read is refused as the coherence mechanism and the next arm is the typed
event plan. A 3-prompt smoke at order 16, floor 6, min 4 precedes the 20-prompt run; its output is
read but not graded.

## Story plan: the prompt-selected span read

Pre-registered before the 48.4M-token run. The suffix read conditions on at most sixteen trailing
tokens, so it cannot see the prompt premise across the `Assistant:` boundary; the count proof says
the same thing (`no_state_decoder_is_coherent16`). This arm supplies the missing prompt-level state
as a mixture expert, not a post-mixture blend.

Mechanism: the rare-cue retrieval index ranks the training stories by the prompt's content tokens.
The top `k` story openings are plans, `--story-span 400` tokens each. Each plan carries a rank
weight `1/(rank+1)` and a cursor. At each step the expert's held mass is the weight of the live
plans whose cursor points at the candidate, smoothed over the exact row:
`(held + alpha * base) / (mass + alpha)`, `--story-alpha 0.05`. A plan advances when its next token
is sampled, re-syncs on the last four output tokens when it is not, and is dropped after eight
consecutive misses. When every plan is dropped the expert is exactly the exact row, so it cannot
contribute a token the base rules out. The expert's weight is fitted by the same tune EM as every
other expert; it is not a blend applied after the mixture.

Statistic: the 20 dev prompts, 200 tokens, three seeds, temperature 0.7, top-k 50, exact row base,
`--retrieval-k 1 --story-span 400 --story-alpha 0.05`; retention, late retention, annotated name
late, distinct-3, copy-8 against the prompt, training-copy against the top-ranked plan, tok/s and
peak `VmRSS`; blind preference against the exact-row control.

Threshold: retention >= 0.147, late >= 0.065, name late >= 0.60, distinct-3 within 10% of the
control, copy-8 < 0.15, >= 50 tok/s on 8 vCPU, peak RSS <= 2 GiB.

Falsifier: prose still illegible at 200 tokens, copy-8 >= 0.15, any gate red, or the EM weight is
one while the continuation matches the plan verbatim. That last case is **retrieval-copy**, not
generation: the arm is then recorded as a retrieval baseline and does not close the coherence gate
on its own. Training-copy is reported for every record so the distinction is measured, not
asserted.

Ungraded smoke at 10.0M tokens, 3 prompts: k=1 is legible prose
(`bench/runs/wp-story/wp_story_o10_w1_s1.jsonl`), k=8 mixes the plans at a token boundary (`st...`)
because eight cursors disagree at the first step, and the k=1 continuation follows the top plan.
The 48.4M run is the graded one.

**Fixed-weight arm, pre-registered before its output was read.** The 48.4M tune puts the plan at
0.3674 and the 0.63/0.37 blend is still token-level salad: the fitted weight optimises held-out
bits, and the plan's generation value is not its held-out bits. This arm fixes the plan's weight at
one *inside* the mixture, with the other experts at zero. The expert still smooths over the exact
row (`alpha 0.05`) and, when every cursor is dead, is exactly the exact row; the mixture is convex
and the fixed weight is the only change. Statistic and thresholds are the same as the fitted arm,
plus `plan_copy8` and the longest plan run (`bench/tools/plan_copy.py`). Falsifier: text still
illegible, or `plan_copy8 >= 0.5` / plan run `>= 16` words, in which case the arm is recorded as
**retrieval-copy** and does not close the generation gate. The arm is run to measure the legibility
and copy of the only configuration that was legible at 10M, not to pass the gate by relabelling
retrieval as generation.

### Result: the plan is legible, and it is retrieval

The fitted weight at 48.4M is **0.3674** (base 0.6326), tune 1.6429 b/B, score mix **1.6541** against
the base 1.6424. The generation is still token-level salad: `The laughterwon't stop. .oxo. The
raindoesn't matter. I, the hospital bed. certainlydoesn't matter.` The plan wins held-out bits on
the tune half and loses on the score half; the weight is not a generation control.

Fixed at weight one, 20 prompts x 3 seeds, 200 tokens, 48.4M fit:

| quantity | exact row | + story plan, w=1 |
|---|---:|---:|
| val b/B, base / mix | 1.6424 / 1.6103 | 1.6424 / **1.6541** |
| fitted plan weight | - | 0.3674 (fixed to 1.0) |
| retention | 0.1728 | **0.1761** |
| late retention | 0.1393 | **0.0436** |
| annotated name late | 0.9333 | **0.2222** |
| distinct-3 | 0.9955 | 0.9922 |
| copy-8 vs prompt | 0.0000 | 0.0000 |
| plan-copy-8 / longest run | - | **0.9550 / 131.9 words** |
| generation | 286.6 tok/s | 287.8 tok/s |
| inference `VmRSS` / `RssAnon` | 1,779.7 MiB | **1,764.0 / 1,760.2 MiB** |
| whole-run `VmHWM` (tune included) | 2,233 MiB | 2,242.5 MiB |

The text is legible and coherent at 200 tokens: `The glass bottle clanked to the sidewalk one last
time. It has been a mild winter, but the first snows fell on him...` It is also **the training
story**: 95.5% of continuation word 8-grams and 97.8% of the first sixteen words are the top-ranked
plan's, with a 132-word verbatim run. The pre-registered falsifier fires, so this arm is recorded as
**retrieval-copy**; it does not close the generation gate. Retention, distinct-3, copy-8 against the
prompt and throughput pass; late retention (0.0436 < 0.065) and annotated name late (0.2222 < 0.60)
are red, because the retrieved story carries its own names, not the prompt's.

The exact row does not continue the plan. Span 64 and 128 runs cut the plan at a token boundary and
hand the context to the exact row:

| plan span | plan-copy-8 | longest plan run | text after the plan |
|---:|---:|---:|---|
| 64 | 0.2788 | 46.0 words | `...Then they ate cereal. I step back and put my hands on the table` (new story) |
| 128 | 0.6146 | 91.0 words | dialogue continues, then `I had been in the game. A perfect time for the Fourth of July` |
| 400 | 0.9550 | 131.9 words | plan to the 200-token boundary, legible |

A 4-gram count model cannot carry a plot past its prime, so shortening the plan buys copy reduction
at the price of coherence. The coherence mechanism is the plan; the exact cut supplies the 5%
smoothing and the fallback distribution, not the paragraph.

Artifacts: `bench/runs/wp-story/` — `wp_story_o48_s{1,2,3}.jsonl` (fitted weight) and
`wp_story_o48_w1_s{1,2,3}.jsonl` (fixed weight) with their logs, `wp_prime{64,128}_o48_s1.jsonl`,
and `rss.log`. The fixed arm adds `--story-weight 1.0` to the command above.

### Diagnostic: is there a legible non-verbatim cursor weight?

The fitted 0.37 blend is salad and the fixed 1.0 is copy. This diagnostic sweeps the cursor weight
and the two bag experts that already exist, seed 1, 20 dev prompts, 200 tokens, same table and
command. It is a diagnostic, not a graded arm: the statistic is the text plus `plan_copy8`, and the
falsifier for a candidate is text that is not legible or `plan_copy8 >= 0.5`. Configurations:
cursor 0.70/0.85/0.95; prompt bag 0.10 and retrieval bag 0.10 without the cursor; prompt bag 0.10
with cursor 0.80. A cursor configuration that is legible with `plan_copy8 < 0.5` becomes the next
graded arm; otherwise the cursor is recorded as a copy dial with no legible non-copy point.

The next mechanism is the typed event plan (subject, verb, object), which is the state the
`no_state_factors_eventTape` theorem names. It is not built: the tokenizer has no parser and the
arm needs a typed-event extractor before it can be a mixture expert. The retrieval arm is the
legibility baseline it must beat on copy.

## Status

- [x] normalized corpus and baseline
- [x] metric corrected; Phase 1 pass disproved
- [x] human ceiling measured; absolute 0.60 gates replaced by human-relative gates (owner)
- [x] exact table: order-4 full table, 551 MB, 1.6424 b/B, 1.78 GiB inference; 3-seed retention
      0.1425 (below the 0.147 human mean)
- [x] exact row generation base: 3-seed retention **0.1728** (all seeds >= 0.147), late 0.1393,
      name late 0.9333; text still word salad, so the coherence gate is open
- [x] long head: retention 0.1812, late 0.1432, name late 1.0000; the gain is self-repetition
      (3.30-word repeated span), no plot
- [x] class bigram generation: corrected, retention 0.1564, late 0.1225, name late 0.9333
- [x] sentence-state filter: 1.0 s fit, b/B 1.6053, retention 0.1683, late 0.1083; no plot
- [x] ordered event tape: order 2, 9.4 s fit, 5.4M keys, weight 0.0108, mix 1.6076, retention
      0.1640 (seed 1 0.1424), no prose move; order over surface ids is measured and nearly valueless
- [ ] typed event tape: key on (subject, verb, object) transitions; the next arm
- [x] suffix base: longest exact suffix over the fit stream, 6..=16 tokens, min 4; 10M smoke
      legible locally but not prompt-coherent, order 24/floor 8 never fires; full-corpus run
      cancelled as superseded. Refused as the coherence mechanism: a <=16-token suffix cannot
      carry the older plot (`no_state_decoder_is_coherent16`)
- [x] story plan: prompt-selected retrieved opening, cursor with four-token re-sync and eight-token
      stall; fitted weight 0.3674 at 48.4M still salad, fixed weight 1.0 legible. Gate: retention
      0.1761, late 0.0436, name late 0.2222, distinct-3 0.9922, copy-8 0.0000, 287.8 tok/s.
      `plan_copy8 0.9550`, run 131.9 words: **retrieval-copy**, generation gate open
- [x] short plan prime: span 64/128 cuts copy to 0.2788/0.6146 and the exact row drifts after the
      prime; a 4-gram count model cannot continue a plot. The plan carries the paragraph
- [ ] typed event plan: subject/verb/object state, the arm `no_state_factors_eventTape` names
- [x] block-role decoder control (role escape 0.387 -> 0.000)
- [x] rare-cue retrieval index (top-1 Jaccard 0.016 -> 0.098)
- [x] entity ledger: annotated name late 0.80-1.00, retention at human mean, RSS 1.16 GiB
- [x] disk reclaimed: laptop 82 GB free, box 99 GB free; store size is no longer the blocker
- [ ] match expert: dropped (2-4 fires in 60; below falsifier)
- [x] retrieval expert: bag dropped; token-positional dropped (window re-read garbles)
- [x] span read: story plan implemented as an expert; 10M smoke legible, 48.4M graded run open
- [ ] position expert: token-level dropped; sentence-level open
- [x] transformer arm: closed. The comparison is external, TinyStories-33M and nanochat; a local
      rerun adds no evidence and is not scheduled. The step-500 checkpoint at
      `~/runs/tf32k_11m.pt` stays on the box as a log record; its launcher `bench/tools/train_tf.py`
      and sampler `bench/tools/gen_tf.py` are removed so nothing resumes it (0.55 h, 5.6319
      nats/token)
- [x] TinyStories-33M reference: 20 held-out beginnings; b/B 0.4782 vs count 1.0189; the
      reference wins its home corpus, the count model wins WP prompt adherence
- [ ] blind verdict: `blind_ledger_i40_s1.html` (Qwen), `blind_tiny33_vs_count_s1.html`
      (TinyStories), `blind_wp_ledger_vs_tiny33.html` (WP), `blind_open4_vs_o5.html` (opener
      arm); owner not yet judged, so the ≥60% gate is open
- [ ] scene (Phase 2): 1000 tokens at 319 tok/s, 1778 MiB; generated, no plot (the key gap)
- [ ] restart with the fixed 50 test prompts only after config and gates are fixed

## Plan-content read (pre-registered)

The cursor expert copies because its successor distribution is the plan's next token, not the
row's. The content read instead tilts the exact row itself:
`p(y) = p0(y) · (1 + beta · bag(y)/total) / Z`, where `bag(y)` is the rank-weighted count of `y`
in the live plans' next `window` tokens and `Z = 1 + beta · Σ p0 · bag/total`. The support is the
row's, so a token the exact table rules out stays at zero. A plan schedule advances one plan token
per output token, independent of whether the row matched it; the plan proposes content, the row
disposes.

Statistic: `plan_copy8` (`bench/tools/plan_copy.py`), retention and distinct-3
(`bench/tools/prose_metrics.py`), annotated name late (`bench/tools/entity_metrics.py`), plus a
read of the text. Arms: fixed story weight 1.0, `--story-span 400`, seed 1, 20 dev prompts, 200
tokens; beta 0.5/1/2/4 at window 16, beta 2 at window 8, on the repaired corpus
(`wp_train_fixed.tok`). A candidate is legible and `plan_copy8 < 0.50`; the phase-1 target is
`< 0.15`. Falsifier: if every arm is illegible or `plan_copy8 >= 0.50`, the row-tilt mechanism is
refused and the next mechanism is the typed event plan.

## Sentence openers: the arm that reads

The content read's window was the wrong unit. At `Assistant:` the row's support is generic
openers; the plan's content is not in it, so the tilt reweights only generic words (the
full-depth grid: `plan_copy8` 0.0000–0.0003, base-like text). The noun-slot read fires only after
a determiner, and the anchor read fired 15 times in 200 tokens and left the predicates generic.
The unit that works is the **sentence opening**: force at most four plan tokens at a sentence
boundary, gated by the exact row's depth-1 successor, and let the row write the rest. The forced
span is the context the row continues from, so the plan's topic survives into the sentence.

With the entity ledger at interval 40 and `--kn-deep-min-total 2`, the arm passes the phase-1
quality gates and the 2 GiB gate: retention 0.205, late retention 0.139, annotated name late
1.000, distinct-3 0.9964, copy-8 0.0000, `plan_copy8` 0.0005 (longest run 5.72 words), inference
peak 1366.2 MiB `VmRSS` / 1362.3 MiB `RssAnon`, 313 tok/s generation. `min_total` 2 drops
singleton contexts, the memory bulk, for 0.0027 b/B. The full table and commands are in
[`2026-12-01-open4-arm.md`](2026-12-01-open4-arm.md).

Two dial checks on the same 20 dev prompts × 3 seeds, same command except the named flag. They are
development rows, not new arms: interval 40 and opener 4 stay the adopted settings.

| setting | retention | late | name late | distinct-3 | copy-8 | `plan_copy8` / run | text |
|---|---:|---:|---:|---:|---:|---:|---|
| **opener 4, ledger 40** | **0.2047** | **0.1390** | **1.0000** | **0.9964** | **0.0000** | **0.0005 / 5.72** | adopted |
| opener 4, ledger 80 | 0.1985 | 0.1299 | 0.8667 | 0.9970 | 0.0000 | 0.0007 / 5.72 | fewer entity refrains |
| opener 6, ledger 40 | 0.2221 | 0.1387 | 0.8667 | 0.9948 | 0.0000 | 0.0211 / 9.12 | drifts more |

Interval 80 loses 0.0062 retention and 0.1333 name late for no copy gain; opener 6 raises retention
0.0174 but halves the name-late rate and quadruples `plan_copy8`, so neither replaces the adopted
row. The retentions here are the repaired-corpus means; the pre-repair ledger row (0.1728) is not
comparable without the corpus change.

The arm is sentence-coherent, not story-coherent. The clause stitch remains the only arm that
reads as a paragraph, and it is extractive: it emits the plan's clauses at punctuation boundaries
(`plan_copy8` 0.0513, longest run 10.85 words) and is refused as generation. The blind page
`bench/runs/wp-dev-store/blind_open4_vs_o5.html` (key
`bench/runs/wp-dev-store/blind_open4_vs_o5-key.json`) is prepared, arm against order-5, seed 2;
the owner has not judged it, so preference is not measured.
