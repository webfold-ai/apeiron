# Component attribution at 1.3518: 89.7% backbone, 10.3% experts, 4-gram buys 3%

Leave-one-out on the 1.109B arm, weights renormalised, no EM refit (so each delta is an upper
bound on the component's marginal value). Command: the best-arm command plus `--ablate`; the arm
reproduced 1.3518 exactly.

| removed | weight | b/B | delta | % of the mix's bits |
|---|---:|---:|---:|---:|
| base (as an expert) | 0.0424 | 1.3516 | −0.0002 | −0.01% |
| doc (cache) | 0.0173 | 1.3526 | +0.0008 | +0.06% |
| decay 64 | 0.0233 | 1.3541 | +0.0023 | +0.17% |
| decay 512 | 0.0165 | 1.3525 | +0.0007 | +0.05% |
| doc 0 | 0.2209 | 1.3744 | **+0.0226** | **+1.67%** |
| doc 0+1 | 0.2035 | 1.3553 | +0.0035 | +0.26% |
| doc 0+1+2 | 0.1301 | 1.3527 | +0.0009 | +0.07% |
| doc 0+2 | 0.0971 | 1.3522 | +0.0004 | +0.03% |
| doc 0+3 | 0.0810 | 1.3520 | +0.0002 | +0.01% |
| doc 0+1+3 | 0.1062 | 1.3523 | +0.0005 | +0.04% |
| kn depth 0 (unigram read) | 0.0179 | 1.3546 | +0.0028 | +0.21% |
| kn depth 1 (bigram read) | 0.0437 | 1.3532 | +0.0014 | +0.10% |

No component costs more than 1.7% of the bits; the six doc-pattern experts hold 83.9% of the mass
and their single-removal costs sum to 2.1%. The layer's measured gain over the backbone is
0.1562 b/B (10.3% of 1.5080), so the rest of the gain is redundant mass, not any one table.

## Levels (same fit, read stopped at each depth)

| cap | base b/B | mix b/B | mix delta | share of the 0.9388 reduction from cap 0 |
|---:|---:|---:|---:|---:|
| 0 (unigram) | 2.8751 | 2.2906 | — | — |
| 1 (bigram) | 1.7604 | 1.5716 | −0.7190 | 76.6% |
| 2 (trigram) | 1.5422 | 1.3938 | −0.1778 | 18.9% |
| 3 (4-gram) | 1.5080 | 1.3518 | −0.0420 | 4.5% |

Live pairs are `[32k, 28.95M, 226.55M, 231.20M]`; the tables hold 8/7 that many 12 B slots, so
bigram ≈ 0.4 GB, trigram ≈ 3.1 GB, 4-gram ≈ 3.2 GB. The 4-gram costs ~3.2 GB and buys 0.042 b/B
(3.1% of the final bits); the bigram costs ~0.4 GB and buys 0.719 (53.2%). The trigram and 4-gram
together are ~94% of the table memory for 23.4% of the reduction.

## What this does not cover

- A full EM refit after removal: the deltas are renormalisation-only, so a removed expert's mass
  could be partly recovered by the others with a refit. The ranking (doc 0 first, everything else
  small) is not expected to change.
- The doc-pattern tables' own memory: doc-local, bounded by the document window, not in the
  `table_len` list above.
- Any read that is not a member of this mixture, i.e. the learned signed read, which is the
  operator the bigram term licenses.
