# The per-leaf count partition is refuted: the router is at chance and the best-leaf oracle is winner's curse

A probe of a learned document splitter on the 48.4M-token WikiText corpus: cluster the fit documents
into eight leaves, fit one Kneser-Ney fold per leaf, route a document by a sketch of its first
tokens, and mix the leaf conditional with the global fold. A random-split control, same folds, same
reads, separates a partition signal from selection on noise.

Date: 2026-12-05. Status: **measured probe; one command per arm; no commit.** The 1.109B arm did not
run. Grade: `measured` for every b/B row, cited to its log under
`bench/runs/bank/2026-12-05-leaves/`; `model` for the Pixel 8 memory estimates.

## The question

The count stack scores 1.3518 b/B at 1.109B tokens with 12 flat experts
(`2026-12-04-count-learners.md`). A convex reweighting of those experts cannot beat their per-token
oracle, 1.1070, so the next lever has to add a conditional the experts do not have. This probe tests
the document as that conditional: does a one-pass router find a regime whose n-gram distribution
differs enough to matter?

The pre-registered bar is **0.02 b/B** against the global fold on the 48.4M corpus.

## Mechanism

1. **Sketch.** Each fit document contributes a 128-dimension random-indexing sketch of its first 128
   tokens: an idf-weighted Rademacher feature per token, half that weight per adjacent pair, L2
   normalised. Function words carry no weight: `idf = ln((N+1)/(n+1)) − 3`, clamped to `[0, 8]`.
2. **Router.** k-means++ seeding, 12 Lloyd sweeps, `k = 8`; empty clusters are reseeded to the
   farthest point.
3. **Folds.** One `TokenKn` per leaf at order 4, `min_total 1`; the global control is one `TokenKn`
   at order 4 on the same corpus, `min_total 1`.
4. **Gate.** A leaf read is admissible only when its deepest observed context is at least as deep as
   the global's at the same position, so a leaf trigram never replaces a global 4-gram.
5. **Read.** `p = (n·p_leaf + κ·p_global)/(n + κ)`, `n` the leaf context's successor total, `κ` tuned
   on the first half of the validation documents and scored on the second. A position is routed from
   the 128-token prefix, so no read uses a token it is about to predict.
6. **Controls.** A fixed convex weight `λ` on the same read; a uniform mixture over the admissible
   leaves; an omniscient selector that takes the best admissible leaf per token; and a **random
   split** that assigns documents and validation positions by a hash of their offset, using no text.
   The random split has the same fold count, fold sizes and 4-gram frequencies, so the difference
   between the two rows is the partition signal.

## Result

48,418,277 fit tokens in 63,319 documents; 11,877,518 val tokens in 15,619 documents; vocabulary
33,024; 8 vCPU EPYC Milan, 8 threads; 30.3 s and 29.6 s. Every row is b/B on the second half of the
validation documents, 5.94M tokens. 83.0% of tokens are past the routing prefix.

| read | topic router | random split | topic − random |
|---|---:|---:|---:|
| global order 4 | 1.6424 | 1.6424 | — |
| routed leaf alone | 1.7327 | 1.7358 | +0.0031 |
| uniform leaf mixture | 1.6554 | 1.6550 | +0.0004 |
| routed leaf, fixed `λ = 0.25` | 1.6364 (+0.0060) | 1.6372 (+0.0052) | +0.0008 |
| routed leaf, evidence rule `κ` | 1.6417 (+0.0007) | 1.6422 (+0.0002) | +0.0005 |
| best admissible leaf (omniscient) | 1.4518 (+0.1906) | 1.4581 (+0.1842) | **+0.0063** |
| routed leaf is the best leaf | 13.5% | 12.5% | chance is 12.5% |

Denominators: the routed rows are on the 83.0% of tokens past the prefix, where the global reads
1.6510; the two leaf-alone rows and the oracle's routed figure (1.4215 topic, 1.4292 random) are on
those tokens. The fixed-λ, κ, and oracle rows are full-set scores, so they are comparable to the
1.6424 global.

Three readings settle the family:

1. **The router is at chance.** The leaf that a document's prefix selects is the best leaf on 13.5%
   of tokens against 12.5% for a content-free assignment. The document's first 128 tokens do not
   identify the leaf that predicts its next token.
2. **The uniform mixture is worse than the global.** Eight topic folds averaged with equal weight
   score 1.6554 against 1.6424. The leaves are not diverse in a useful way; they are eight noisier
   copies of the same conditional, and the global fold already carries their shared signal.
3. **The best-leaf oracle is winner's curse, not signal.** Taking the maximum of eight leaf
   probabilities per token gains 0.19 b/B over the global, and the same maximum over eight
   *content-free* leaves gains 0.184. Picking the best of eight noisy sharp estimates buys bits
   whether or not the leaves mean anything. The residual, if any, is **0.0063 b/B** on this draw — the
   same 0.005-0.01 every count-side conditioning lever in this project has produced.

**The partition is refuted at 48.4M tokens**: 0.0008 b/B under the deployable routed read, 0.0063
b/B under an omniscient selector, both against a bar of 0.02.

The earlier ungated arm told the same story from the other side: the evidence rule lost 0.008 b/B
because the leaf read at depth 2 while the global read at depth 3, and a fixed 25% blend won 0.0113
by smoothing, not by selecting (`wp-k8-o3.log`). The gate removed the depth error and the gain
together.

## Why: the context already carries the topic

A document-level regime can only help if it changes the next-token conditional after the local
context is known. For an n-gram model at order 4 the local context is a strong topic cue by itself —
the same words that make a document about finance also make the next word predictable — so the leaf
identity is nearly a function of the context and adds almost nothing beyond it. The random-split
control is the direct measurement of that: swap the leaves for arbitrary ones and the routed read
does not move.

This is also why the "learned splitter that mirrors the brain" framing does not transfer. A
hierarchical learner wins when the higher level carries state the lower level cannot see. Here the
higher level is a function of the lower one, so the hierarchy is a relabelling.

## The surviving number: table size

One leaf holds a `k`-th of the corpus, so reading one leaf instead of the global is a table
reduction, and the leaf-alone row is its quality cost. At 48.4M tokens the global order-4 table is
551,256,911 B and the eight order-4 leaves total 769,945,444 B; one leaf averages 96.2 MB, **5.7×
smaller for +0.0903 b/B** (1.7327 against 1.6424). The interpolation form is 1.40× the global, so it
is not the deployable form. At 1.109B tokens the pruned global is 5.126 GB and the unpruned fit holds
317,682,966 deepest pairs in 30,650,777 contexts
(`bench/runs/bank/2026-12-05-tournament/c1-mamba3.log`). A leaf of 138.6M tokens carries 39.7M of
those pairs — **0.42 GB** at the measured 10.5 B/pair, about **0.75 GB** with its lower levels
(`model`, split from the same run's level bytes) — so one leaf is **6.8× smaller** than the 5.126 GB
global. The penalty at 138.6M tokens per leaf is unmeasured; at 6M tokens it is 0.09-0.12 b/B. If it
falls under 0.05, the partition is the phone-resident form of the count stack at ~1.40 b/B. That is
a memory lever. It is not a route to 0.9, and it does not justify a 1.109B run on quality grounds.

## What this does not cover

- The 1.109B-token arm did not run. Every b/B row is the 48.4M corpus, whose global control is
  1.6424, not 1.3518. The partition signal could grow with the corpus, because each leaf gets more
  data; the 48M result bounds the signal at 0.0063, it does not prove the 1.1B signal is zero.
- No Pixel 8 run; the phone memory figure is `model`.
- The selector is an oracle over the observed token. A causal selector that used per-leaf confidence
  (context count, read entropy, the router posterior) was not built; the router row says the
  document posterior is at chance, not that every possible causal feature is.
- Only one corpus, one `k`, one prefix length, and order 4. `k = 2` with a bigger corpus per leaf is
  the configuration most likely to differ, and it is untested. There is one random-split draw, so
  the 0.0063 residual is not resolved from zero; it is an upper bound on the signal, not a
  measurement of one.
