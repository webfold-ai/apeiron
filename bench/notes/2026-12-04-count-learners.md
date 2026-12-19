# Learning in five minutes on a Pixel 8: the 1.35 count stack is the native-count quality frontier, and 0.9 is a different regime

A screen of the recent learning literature against the Pixel 8, 8 GB, five-minute, native-count
constraints.

Date: 2026-12-04. Status: **research note; no benchmark ran for the five levers; no commit.** The
measured rows cite existing runs and logs; the 1.3502 gain row uses the uncommitted gain-ranking
code in `examples/token_bank/convex.rs` and `src/token_kn.rs`. Grade: `anchor` for every
paper-reported number (the authors' measurement, not reproduced here); `measured` for the count-stack
rows, cited to their existing notes and logs; `model` for the Pixel 8 time and memory estimates. The
falsifiers at the end are pre-registered hypotheses, not results. The budget is **five minutes
(300 s)**, not the literal 60 s of the first draft; the from-scratch count fit is the only row whose
verdict changes, from "not a phone fit" to "fits a 48M-token corpus, not the 1.1B one".

## The question

A native Count model on a Pixel 8 (8 GB, Tensor G3) that learns in under five minutes, runs in O(1)
or O(n log n), and reaches 0.9-0.7 b/B. The current stack is 1.3518 b/B at 1.109B ClimbMix tokens,
5.126 GB, 12 count experts. The question is not which paper reports the best number; it is which
learner can be trained, or adapted, inside five minutes on the phone, and can beat 1.3518.

## Two clocks, and the one that binds

"Learn in five minutes" has two readings, and they select different algorithms.

**From-scratch fit.** Build the model from the corpus in 300 s. Counting is the only class that can
touch a meaningful corpus. The two fit walks take 176 s on the 8-vCPU EPYC (33.8 s + 1.5 s + 140.8 s
in `bench/runs/bank/2026-12-04-gain/cut12-count-threshold.log`), and the full `convex` command is
224 s. A phone fit inside the same 300 s needs its count walks within **1.7×** the EPYC's wall on
half the cores; for the 48.4M-token corpus (`2026-12-01-paragraph-goal.md`) the parallel order-4 fit
is 8.3 s there (`2026-12-01-bank-wp.log`), so the 300 s budget is 36× the EPYC wall and the phone
fits that corpus, not the 1.1B one.
A gradient model cannot come close for the 0.6B: `6ND` on 1.1B tokens is 4.0e18 FLOPs, so 300 s
needs 1.3e16 FLOP/s sustained, 13 PFLOP/s; the assumed 10-100 TOPS INT8 NPU is 130-1,300× short. A
1M-parameter model is 6.6e15 FLOPs and needs 2.2e13 FLOP/s; a 120K-parameter model is 7.9e14 FLOPs
and needs 2.6e12 FLOP/s, inside the assumed NPU class at 8-79 s with 100 % utilization, and
arbitrary training is not exposed. The 1.3518 table is therefore a **prefit artifact** for the
phone, not a phone fit.

**Online adaptation.** Update a prefit model on user text in 300 s. The count update and the
observed-token score are O(1) per token (O(depth) for the backoff), no gradients. A full next-token
distribution is O(V), or O(K) with a top-K row; the update fits, the full read does not at
V = 151,646. A 120K-parameter online SSM (StateSMix) processes ~2,000 tok/s on 4 x86 cores; on the
phone 300 s covers 150-300K tokens, a document, not the corpus. A pretrained transformer adaptation
(FAAST, Select-TTT) needs a multi-GB backbone and is outside a native Count model.

The five-minute budget therefore admits online counting/KN and context mixing on a document,
suffix/FM-index **queries** (not builds), tiny online memories, and a from-scratch count fit of a
corpus in the tens of millions of tokens. It excludes gradient training of any model large enough to
reach 1.35 from scratch. This note screens the literature against that filter first, and against
quality second.

## What the 1.3518 stack is

| property | value | source |
|---|---|---|
| corpus | 1.109B ClimbMix tokens, Qwen3 0.6B tokenizer (151,646), `val40` 9.3M | `2026-12-04-count-pack.md` |
| model | 4 levels, KN with a continuation unigram at the base (levels 1-3 not full MKN), 12 experts (base, doc, 6 patterns, 2 decay, 2 depth), convex EM | `cut12-count-threshold.log`; `2026-11-29-cont-unigram-1b.md` |
| score tokens | 4,619,935 (20.0 MB) | `2026-11-29-1b-9bpair.md` |
| pairs / table | 231,203,669 pairs; 5.126 GB (count-pack, 11.30-11.40 GiB peak RSS) / 5.87 GB (order5 control) | `2026-12-04-count-pack.md`; `2026-11-29-1b-9bpair.md` |
| command wall | 3:44 on 8 vCPU EPYC Milan (224 s), 8 threads; fit walks 176 s | `cut12-count-threshold.log` |
| score | **1.3518 b/B**; 1.3502 with gain ranking; 1.3659 at 100M pairs; 1.3752 at 50M | `2026-12-04-count-pack.md` |
| fifth level | 1.3363 b/B at 13.19 GB; 1.3455 with the 4-gram cut | `2026-11-29-order5-1b.md` |
| oracle | 1.1070 b/B, best expert per token with the observed token; mix is +0.2448 | `2026-11-29-1b-9bpair.md` |
| split | doc-covered 2,736,778 tok at 4.4037 b/t; novel 1,883,157 tok at 7.9510 b/t | `2026-11-29-cont-unigram-1b.md` |
| count quantization | 8-bit +0.0002 b/B, 4-bit +0.0366, 2-bit +0.3084 (byte fold, order 5, per-context rescaled counts); token table already u8 | `2026-12-04-count-pack.md` |
| suffix | implemented, O(n log n) build, generation-only, not in the 12-expert mixture | `examples/token_bank/suffix.rs` |

Units: the total is bits per **byte**; the split rows are bits per **token**. At 4.619935M tokens
over 20.0 MB (4.33 B/token), the split converts to 1.017 b/B on the doc-covered side and 1.837 b/B on
the novel side under a uniform bytes/token assumption; the measured rows are the b/t values. The
doc-covered side is 59.2 % of tokens and 44.6 % of the compressed bits; the weighted average is
1.351.

The 0.9 target is 18.0M bits against 27.0M, a **33.4 % cut**; 0.7 is 14.0M, a **48.2 % cut**. With
the doc bits fixed, the novel side must fall from 7.9510 to 3.16 b/t for 0.9, or 1.04 b/t for 0.7.
With the novel bits fixed, the doc side must fall from 4.4037 to 1.11 b/t for 0.9, and to a negative
budget for 0.7. Reweighting the two sides cannot reach either target.

The 1.1070 oracle is the ceiling of a **convex** per-token weighting of the current 12 experts. The
mix is 0.2448 b/B above it, and 0.9 is 0.207 below it. A convex mixture cannot cross the oracle; a
new expert, or a read with information beyond the expert probabilities, can. The doc/novel split is
not the lever: a causal gate that turns the doc reads off on novel documents has at most 0.008 b/B
of headroom (`2026-11-29-1b-9bpair.md`).

## The candidates

Table 1 is the count/compression and table-add-on side; it contains the only methods that can meet
the 300 s filter at a meaningful scale. Table 2 is the learned sequence-model side, which meets
O(n) but not 300 s.

### Table 1: count, compression, and table add-ons

| paper | arXiv | code | mechanism | train | infer / memory | reported | 300 s on Pixel 8 | verdict |
|---|---|---|---|---|---|---|---|---|
| infini-gram; infini-gram mini | 2401.17377; 2506.12229 | yes, Apache-2.0 | suffix array / FM-index, unbounded n, backoff | O(n log n) index; mini: 83 TB in 99 days on 128 vCPU | O(L + log N) query; mini: index 44 % of corpus | 5T tokens, 47 % next-token accuracy; complements neural LMs | query yes; 1.1B build no | **admit as expert** |
| StateSMix | 2605.02904 | yes, Apache-2.0 | online Mamba 120K + 9 sparse n-gram tables (2-32) + arithmetic coding | O(n) online; 2,000 tok/s on 4 x86 cores | 6 GB RAM; 2.130 bpb enwik8 100 MB | SSM 46.6 % over count-only; n-grams +4.1 % | x86: 2,000 tok/s, 600K/300 s; phone at 1/2-1/4 the rate: 150-300K; 6 GB | **fallback / adaptation** |
| PAQ8px; CMIX | non-arXiv | yes | context mixing of bit predictors; CMIX adds an LSTM | O(n) online | PAQ8px <1 KB/s; CMIX 0.5-5 KB/s, 16-64 GB | PAQ8px ~1.27, CMIX ~1.17 bpb enwik8 | 0.03-0.3 MB | **admit the mixer, not the system** |
| The COUNT | 2610.20456 | yes, Apache-2.0 | n-gram counts weight the LM's own unembeddings | offline table + transformer training | GPU transformer; host table | 57 % more compute equivalence; training-free table swap | no (transformer) | **reject model; keep table** |
| CP 2-bit | 2610.21810 | no | Gaussian trellis row code + shared reconstruction program | offline packing | 203→51 GB (4×); KL −41-63 % vs 2-bit RTN | storage, not quality | n/a | **storage lever; 2-bit counts +0.308 here** |
| GateRQ | 2610.35985 | no | per-lookup precision from the gate; 1-bit residual ladder | offline; no retraining | 7.8× GPU table memory; ~1 PopQA point at 1.50 bits/lookup | storage, not quality | n/a | **storage lever** |
| Homebrewed SLMs | 2610.40533 | tutorial | 6-gram KN floor for an 11-12M model | O(n) count | small | ties the 6-gram floor in likelihood; loses at continuation | yes (floor) | **baseline; 6-gram unmeasured on our stack, level 5 buys 0.0063-0.0155** |
| semantic smoothing | 2605.07994 | not found | KN interpolated with embedding-near contexts | needs static embeddings; O(n) | O(kd) read; KL risk O(min{Δ,d/n}), Δ = side-info KL distance | reduces WikiText-103 bigram PPL | read yes; embeddings offline | **quality candidate; not pure count** |
| Delta N-gram | 2610.31125 | yes, `github.com/af-74413592/delta-ngram` | forward-only writes into a pretrained n-gram table | 4.1M writer offline; forward writes | memory add-on | 16/16 facts vs 2-4/16 for gradient writes | write yes; pretraining no | **adaptation, not from scratch** |

### Table 2: learned sequence models

| family | arXiv | code | mechanism | train | infer | reported | 300 s on Pixel 8 | verdict |
|---|---|---|---|---|---|---|---|---|
| linear attention: GLA, RACE, Performer, RFA | 2312.06635; 2510.04008; 2009.14794; 2103.02143 | yes | kernel/random-feature attention, O(n) | gradient, GPU; RACE runs a 12M-token forward-backward pass on GH200 | linear; competitive at scale | RACE matches or beats softmax at 64K; GLA competitive at moderate scale | no | **reject on 300 s** |
| test-time memory: Titans, ATLAS, TNT | 2501.00663; 2505.23735; 2511.07343 | varies | learned memory updated at test time | large-scale gradient; TNT calls training "prohibitively slow" | linear; long context | Titans >2M context; ATLAS 10M BABILong | no | **reject** |
| gradient hierarchical n-gram: tree-grams | 2611.23093 | promised, no link | order-2/3 tensor merges + LayerNorm/MLP, log depth, horizon n | gradient; 529M TinyStories, 5 h on 4 A100; 11,000 A100-h total | per-prefix unfolding; parameter-matched to transformers | beats n-gram baselines to n≈8; falls short of deep transformers | no | **reject on 300 s; not a count model** |
| linear recurrent/SSM: Longhorn, MIRA, Integral DeltaNet | 2407.14207; 2611.09412; 2611.32063 | varies | closed-form/amortized recurrence, gated linear attention | 0.14B-1.3B params, 15B-100B tokens, GPUs | linear | Longhorn 1.8× sample efficiency vs Mamba; competitive at scale | no | **reject** |
| sparse KV / memory: MemOnce | 2611.27973 | yes, `clare-nie.github.io/MemOnce` | KV-cache encoder-decoder with sparse attention | from scratch 150M-1B on FineWeb-Edu; adaptation of Qwen3.5-4B | sparse attention; KV cache | 1313× memory state cache and 6.9× prefill at 1M | no | **reject on 300 s** |
| closed-form adaptation: FAAST | 2605.04651 | yes, MIT | fast weights compiled in one forward pass | one forward pass; pretrained backbone | constant-time; pretrained LLM | −90 % adaptation time; up to 95 % memory saving | adaptation only; backbone GBs | **mixer idea, not model** |
| local continual learning: CMP | 2607.26523 | not found | sparse relational codes + local updates, no backprop through features | from scratch, byte-level, 15 domains | local updates; byte-level | lower forgetting; real accuracy gap | no | **reject as count model; local-learning idea** |
| discrete/random: BitState, Frozen-QK/MixiT | 2612.01664; 2506.01115 | BitState yes; MixiT yes, `github.com/princeton-pli/MixiT` | 1-bit finite-state recurrence; random/frozen attention | STE/gradient, 2-32M tokens; GPU | linear integer; quadratic-ish | BitState 2.65-1.77 nats TinyStories, 4.48-3.35 WikiText-103; Frozen-QK competitive | no | **watch; quality far below** |
| test-time memory from scratch: DeltaNet-PC, FwPKM | 2610.15185; 2601.00671 | varies | predictive-coding / fast-weight product memory, local updates | from-scratch sequence models; FineWeb-Edu for FwPKM | linear/constant-time read | recall/long-context gains | no | **reject on 300 s** |
| frozen-backbone add-ons: Select-TTT, δ-mem | 2610.36794; 2605.12357 | varies | query-conditioned / delta-rule memory on a pretrained backbone | pretrained backbone | linear memory | long-context QA gains | no | **reject as model** |

The table is a screen, not a reproduction. Code availability is stated where it was checked; a
missing link is not evidence that no code exists.

### What maps to our code

| paper mechanism | our implementation | state |
|---|---|---|
| suffix array / FM-index (infini-gram) | `examples/token_bank/suffix.rs`: prefix-doubling suffix array, O(n log n), 12-20 B/token | generation-only; not in the 12-expert mixture; no FM-index |
| 8-bit / 2-bit row codes (The COUNT, CP, GateRQ) | `src/token_kn.rs` `PairTable`: u64 key + u8 code (255 -> u32 `HeadTable` overflow), 9 B/slot; count quantization on the byte fold | counts already 1 byte; 8-bit counts score-neutral on the byte fold; token-table top-K/keys untested |
| n-gram table read (The COUNT) | `TokenKn::read_view`; `distribution()` only on `CountFold` / `CountStream` | in-memory fit; no persistent file format |
| convex mixture (Jacobs et al.; our 12 experts) | `examples/token_bank/convex.rs` EM weights on the tune split | convex; oracle 1.1070; no log-linear mixer |
| semantic smoothing (2605.07994) | none | no embedding table or neighbor index |
| online SSM + n-gram bias (StateSMix) | none | no neural component |
| forward-only n-gram writes (Delta N-gram) | `TokenKn` predict-then-update | count update, not a patch to a pretrained table |
| hierarchical n-gram tensor merge (tree-grams) | none | our 12 experts are flat n-gram tables; no order-2/3 factorization |
| test-time memory (Titans, ATLAS, TNT) | none | out of scope |

## What the screen shows

1. **The learners that meet the constraints are count or compression, and their gains are
   incremental.** The only methods that meet O(1)/O(n log n) and can run online inside 300 s on a
   prefit table or index are count tables, suffix/FM-index queries, and context mixing. The gains
   are incremental in the cases that report one: StateSMix's n-grams add 4.1 % over its SSM, the
   PAQ/CMIX family sits at ~1.27-1.17 bpb, and the 6-gram floor ties rather than beats a small
   model. The strongest, infini-gram, is an engine with 47 % next-token accuracy; it is a complement
   to a neural LM, not a b/B result. None reports 0.9 from a backbone-free count model. No method in
   the set simultaneously fits the 300 s phone budget for the 1.1B-token model, the native-count/8 GB
   constraints, and <1.3518 b/B on ClimbMix `val40`.

2. **The neural learners are linear-time but not 300-second.** GLA/RACE/Performer, Titans/ATLAS/TNT,
   Longhorn/MIRA/Integral DeltaNet, MemOnce, FAAST, CMP, BitState, tree-grams: all are O(n) or O(1)
   per token at inference, but they are trained with gradients or local passes on 2M-100B tokens
   and GPUs. TNT's own abstract calls the training "prohibitively slow"; FAAST needs a pretrained
   GPT-2 XL or Qwen2.5; BitState is 1-16 MB and 3.35-4.48 nats/token on WikiText-103; CMP reports a
   real accuracy gap; the tree-gram's 529M-token run is 5 h on 4 A100s, and the paper reports 11,000
   A100-hours total. O(n) is a complexity, not a wall-clock budget.

3. **The 0.9 target is at the pretrained-neural-compression frontier; 0.7 is beyond it.** On
   enwik8 (anchor, from StateSMix's landscape table), PAQ8px is ~1.27 bpb, CMIX ~1.17, NNCP ~1.19,
   ts_zip ~1.11 (RWKV-169M), FineZip 1.024 (LLaMA-3-8B), Nacrith 0.939 (SmolLM2-135M + mixing).
   1.35 is classical-compression territory. The systems at 0.94-1.11 are pretrained models of
   135M-8B parameters, with GPU training; that is the regime the target names, not a 300 s
   from-scratch count fit.

4. **The 1.1070 oracle rules out convex reweighting.** The 12-expert convex mixture is 0.2448 b/B
   above the per-token oracle, and 0.9 is 0.207 below it. A convex mixture cannot reach 0.9. A new
   expert, or a read with information beyond the expert probabilities, can; a log-linear mixer is
   the cheapest such read to test, not a guaranteed win. The doc/novel split is not the lever: the
   causal gate has at most 0.008 b/B of headroom.

5. **The order ladder is shrinking.** The 4-gram level buys 0.042 b/B over the trigram (1.3938 ->
   1.3518); a pruned fifth level buys 0.0063 (1.3518 -> 1.3455); unpruning the 4-gram at that depth
   buys a further 0.0092 (1.3455 -> 1.3363), 0.0155 for the whole fifth-level change. The next order
   is likely smaller. The suffix is the limit of this ladder, not a new regime. More n-gram orders
   will not reach 0.9. Tree-grams are the one n-gram architecture in the set that beats flat n-gram
   baselines, but they are gradient-trained neural networks, not a count estimator; a count-
   estimated version of their order-2/3 merge is untested and is not sized here.

### What the search did not find

This note does not survey hyperdimensional computing, random indexing, count-min sketches, sparse
distributed memory, or reservoir computing; they are representation or storage mechanisms, not a
demonstrated quality path at this scale. The n-gram-memory papers (The COUNT, FactorEngram,
TF-Engram, HOLA, FlexEngram, CP, GateRQ) are covered in `2026-12-04-count-papers.md`; this note does
not repeat them. No paper in the set reports a backbone-free count model at 0.9 b/B.

## The gap to 0.9

The gap is not a faster kernel. The count stack is already at 1.35 b/B with a 5.126 GB table
and a 3:44 command wall; the candidate forms are:

| form | table | score | note |
|---|---:|---:|---|
| 4 levels, 231.2M pairs, 9 B/slot format | 5.126 GB | 1.3518 | 11.30-11.40 GiB RSS; over the 8 GB phone |
| 4 levels, 100M pairs, 9 B/slot format | 3.749 GB | 1.3659 | measured score; 3.749 GB table, RSS unmeasured; ~8.3 GiB at the 1.3518 stack's table-to-RSS ratio, over the 8 GB limit |
| 5 levels, 13.19 GB | 13.19 GB | 1.3363 | not phone-resident |

The token `PairTable` already stores each count in one byte (9 B/slot: u64 key + u8 code +
`HeadTable` overflow). The 8-bit/4-bit/2-bit rows in the packing note are per-context **count**
quantization on the byte fold; they do not shrink the token table, which already stores u8 counts.
The token-table byte lever is a shorter key or a top-K/CSR row, not narrower counts.

The 0.9 target is 33.4 % below the 1.3518 score. No row in this table is within 0.3 b/B of it. The
gap is an information gap: the count model has no semantic generalization, and the novel split
(7.9510 b/t, 40.8 % of tokens) is where the bits are. Static embeddings or a suffix can add
information; a log-linear read can sharpen the mixture; a faster count loop cannot.

## What to do next, in order

Items 1-4 are quality levers; item 5 is the deployment lever that also supplies the candidate rows
item 2's log-linear normalizer needs; item 6 is the fallback if the native levers fail.

1. **A learned partition of the corpus, with one fold per leaf.** The one count lever that adds a
   conditional the flat experts do not have. Measured on the 48.4M corpus and refuted: the fixed 25%
   blend wins 0.0060 and the evidence rule 0.0007, a random-split control shows the router is at
   chance (13.5% against 12.5%), and the +0.19 best-leaf oracle is winner's curse — eight
   *content-free* folds give +0.184. Residual partition signal: **0.0063 b/B**
   (`2026-12-05-count-partition.md`). The surviving number is table size: one leaf is 5.7× smaller
   than the global for +0.0903 b/B, an unmeasured trade at 138.6M tokens per leaf.

2. **Context mixer over the 12 experts: convex first, log-linear once rows exist.** Replace the fixed
   convex EM weights with a gate over causal context features (match length, backoff depth, context
   count, document boundary); one-pass fit on the tune split, no new data. The gate is O(1) per
   expert and stays a convex combination, so the 1.1070 oracle bounds it. A true log-linear mixer
   multiplies the expert distributions and needs the normalizer over V, or over K candidates; that
   requires item 4's top-K rows, and the mixer is O(K) then. Whether the log-linear form beats the
   convex mix enough to matter is open; the 0.005 bar is the falsifier for either form. PAQ/CMIX and
   StateSMix's entropy-adaptive logit bias support the mechanism. Falsifier: **<0.005 b/B** against
   1.3518 on the 1.109B val split.

3. **Semantic smoothing over static embeddings.** Interpolate the KN read with estimates from
   embedding-near contexts; the paper's KL risk is O(min{Δ,d/n}) and its evidence is WikiText-103
   bigram. A 151,646 × 64 static embedding table is ~38 MB at f32, ~19 MB at f16; the read is
   O(kd) per token. Falsifier: **<0.005 b/B total** on the 1.109B val split; the novel split is
   reported in b/t, and a 0.005 b/B total gain is 0.053 b/t on the novel side if it is all there.
   If static embeddings are outside the native-count boundary, skip this arm; it is the only
   count-space quality paper in the set.

4. **Suffix / ∞-gram expert.** Add the longest-suffix count as a 13th expert; O(n log n) build,
   O(L + log n) query; `examples/token_bank/suffix.rs` is the prototype. The uncompressed array is
   12-20 B/token, so 1.1B tokens is 13-22 GB; the phone form is the FM-index (44 % of corpus,
   ~2 GB), not the current array. Falsifier: **<0.005 b/B vs 1.3518 on the 1.109B val split**. This
   adds the next order, not a new regime; the prior generation test refused the suffix as a
   coherence mechanism (`2026-12-01-paragraph-goal.md`), not for b/B; the current array needs an
   FM-index before the box run.

5. **Top-K rows, then a shorter key.** The token `PairTable` already stores counts in one byte
   (9 B/slot: u64 key + u8 code + `HeadTable` overflow), so 8-bit counts are not a new lever; the
   byte-fold 8-bit count result (+0.0002 b/B) does not transfer. Shrinking the token table needs a
   shorter key or a top-K/CSR row. Top-K is the capacity lever; K = 8 must stay within **0.05 b/B**
   of the full read. The 100M-pair 9 B/slot table is 3.749 GB / 1.3659; its RSS is unmeasured, and
   at the 1.3518 stack's table-to-RSS ratio it is ~8.3 GiB, over the 8 GB limit. This buys bytes, not
   bits/byte; it does not reach 0.9.

6. **Only if 1-5 fail: a tiny online SSM expert.** StateSMix-style 120K parameters, no GPU, one-pass
   online training; 6 GB and 2,000 tok/s on x86. On the phone 300 s covers a document, not the
   corpus; it is a hybrid, not a native count model. Falsifier: **<0.02 b/B vs 1.3518 on the first
   3 MB of `val40`**, starting from the prefit table and updating online; the control is the same
   table without the 3 MB update. This is the strongest from-scratch neural learner in the set, and
   it is still not a 1.35 model on this corpus.

## What this does not establish

- The paper numbers are the authors' measurements; no paper was reproduced. The enwik8 landscape is
  a secondary source and a different corpus; it calibrates the regime, not our b/B. CMIX and PAQ8px
  score below 1.3518 on enwik8 but fail the 300 s, 8 GB or native-count constraints; that is an
  `anchor` comparison, not a controlled ClimbMix comparison.
- The Pixel 8 estimates are `model`; no phone run. The 10-100 TOPS INT8 NPU range is an assumed
  device class, not a measurement. The 300 s from-scratch count fit is not measured; the 1.3518 table
  is a prefit artifact.
- No configuration is measured phone-resident: the 1.3518 stack is 11.30-11.40 GiB RSS, and the
  100M-pair form's RSS is unmeasured (estimated ~8.3 GiB from the same table-to-RSS ratio).
- The five levers are hypotheses with falsifiers; no gain is claimed. The top-K/key-shrink byte cost
  is unmeasured; the token table already stores counts in one byte. The suffix b/B is untested; the
  generation test refused it for coherence, not for b/B.
- The 0.9 target is not proved unreachable. It is below the convex oracle, so it requires a new
  expert or a read with information beyond the expert probabilities. No surveyed method
  simultaneously fits the 300 s phone budget for the 1.1B-token model, the native-count/8 GB
  constraints, and <1.3518 b/B on ClimbMix `val40`, let alone 0.9.
- No code changed for the five levers; the measured gain row uses the uncommitted gain-ranking
  change; no commit.

## Review

Hydrogen (`gemini-4-hydrogen-high`) read the note twice on 2026-12-04. The first pass refused 20
items; the second pass marked 17 resolved and repeated three (unsourced device peaks, PAQ/CMIX
throughput and links, the log-linear `O(1)` claim) plus two new (MemOnce is 1313×, not 13×; the
packing rows are count quantization, not score precision). This revision replaces the single
device-peak figures with an explicit 10-100 TOPS INT8 range, sources PAQ8px at <1 KB/s and CMIX at
0.5-5 KB/s, states that the log-linear normalizer needs item 4's top-K rows, corrects MemOnce to
1313× with its code link, and restores the packing rows as per-context count quantization. The first
review's answer to question 1 is none: no candidate meets all constraints and beats 1.3518. The
second review's verdict is ship after these fixes; they are applied.

## Artifacts

- Papers and code: infini-gram `github.com/liujch1998/infini-gram` (Apache-2.0); StateSMix
  `github.com/robtacconelli/StateSMix` (Apache-2.0); FAAST `github.com/baoguangsheng/faast` (MIT);
  RACE `github.com/sahiljoshi515/RACE_Attention`; BitState `github.com/ovo67/BitState_Code`;
  MixiT `github.com/princeton-pli/MixiT`; Delta N-gram
  `github.com/af-74413592/delta-ngram`; MemOnce `clare-nie.github.io/MemOnce`; PAQ8px
  `github.com/hxim/paq8px`; CMIX `github.com/byronknoll/cmix`; The COUNT local
  `~/Workspace/papers/count-ngram/count-code/` (Apache-2.0).
- Local notes: `2026-12-04-count-papers.md` (n-gram memory papers), `2026-12-04-count-pack.md`
  (packing, ranking, 1.109B arms), `2026-11-29-1b-9bpair.md` (oracle, split, 9 B/slot),
  `2026-11-29-order5-1b.md` (fifth level), `2026-11-29-arxiv-count-sota.md` (count SOTA survey),
  `2026-12-01-paragraph-goal.md` (suffix coherence test).
- Logs: `bench/runs/bank/2026-12-04-gain/`, especially `cut12-count-threshold.log`.
