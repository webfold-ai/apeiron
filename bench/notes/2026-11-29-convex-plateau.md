# The convex count stack plateaus at 1.3518: five nulls and the sharpness constraint

The goal is 0.7185 b/B (3.1 bits/token) at ≤30 min, 8 vCPU, ≤16 GiB, CPU only. The best measured
arm is **1.3518** at 1.109B (5.9 bits/token), 0.633 above the goal. This note records the variants
measured after the continuation unigram and the one structural fact they share.

## Measured at 200M (class and doc-discount rows against order 4 at 1.4182; the rest against order 5 at 1.4095)

| variant | score | weight | sole b/B | coverage | note |
|---|---:|---:|---:|---:|---|
| hard-class bigram, 512 classes | 1.4181 | 0.0081 | — | 0.999 | `2026-11-29-class-read.md` |
| doc discount 0.75 | 1.4204 | — | — | — | `2026-11-29-doc-discount.md` |
| doc discount 0.90 | 1.4278 | — | — | — | same |
| phase cell 12b × 4, shift 13 | 1.4095 | 0.0001 | 2.6082 | 0.944 | `2026-11-29-phase-expert.md` |
| phase cell 14b × 8 | 1.4095 | 0.0001 | 2.8565 | 0.834 | same |
| phase cell 12b, shift 0 | 1.4095 | 0.0001 | 2.5899 | 0.950 | same |
| phase cell 10b × 8 | 1.4095 | 0.0000 | 2.5676 | 0.979 | same |
| reverse head (exact z) | 1.4094 | 0.0002 | 3.4989 | 1.000 | `2026-11-29-reverse-head.md` |
| doc 5-gram | 1.4095 | 0.0579 | 1.5618 | 0.029 | `2026-11-29-doc-5gram.md` |

The order-5 arm itself is 1.4095 against 1.4182 for order 4 (`2026-11-29-order5.md`), +0.0087,
0.0013 short of its 0.010 bar. Order 6 was killed at the 16 GiB cap.

The 1.109B transfer of order 5 is blocked by `fit_pruned_parallel`'s first walk, which counts every
distinct 5-gram before the cut; the 200M order-5 fit is already 9.59 GB.

## The constraint

Each null is a valid distribution that loses to the base on its own:

- class bigram: 0.8% weight; the two-token class context is coarser than the 4-gram.
- phase cell: 11–15 bits/token; a 2^12 cell pools ~48k observations over a 33k vocabulary, so its
  within-cell distribution is flatter than a unigram and far flatter than the KN base.
- reverse head: 15.1 bits/token; the Bayes product of a unigram prior and a smoothed bigram spreads
  over every `y` that ever preceded `u`.
- doc 5-gram: sharp (1.56 b/B) but only 2.9% of tokens see the context repeat; the score is
  unchanged.

The convex mixture `p = Σ w_k p_k` rewards only members that are individually close to the base's
sharpness. Every read that generalises *across* exact contexts — the class, the phase cell, the
reverse factorisation — is flat by construction, and EM sends it to zero. The reads that earn mass
(KN depth experts, doc cache, decay) are exact matches, document-local copies or shorter exact
contexts. The only oracle bound recorded for a sharper gate is 1.4128 at 200M
(`2026-11-29-kinesin-commit.md`), i.e. 0.0054, and the novelty-gate oracle is 0.0076 b/B.

## What is not covered

- **A sharp learned read.** A parameterised `s_θ(w | context)` trained on the corpus would not be
  flat on unseen contexts; the count tables cannot express it. Under the stated budget (8 vCPU,
  30 min, CPU only, no attention/transformer/SSM) a dense LM at this vocabulary is not a 30-minute
  fit; the repo's `learn::grad` path is a GPU trainer and NanoQuant is a quantiser.
- **Per-level cuts for order 5 at 1.109B.** The 0.0087 is real; making it fit means a count-min or
  strided first pass and cuts on levels 4 and 5, and the expected transfer is below 0.01.
- **The 26-head family** is closed by an earlier measurement (24 and 26 heads both 2.1391 at the
  probe, erank 12.30), and **the commit gate** is a recorded negative.
