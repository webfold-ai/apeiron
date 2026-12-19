# The reverse head: exact normaliser, weight 0.0002

Kinesin head R is the reverse read: score a candidate by how likely it is to *precede* the observed
token rather than follow it. The read is Bayes over the forward bigram, with the unigram prior:

```text
p_rev(y | u) = p1(y) · p(u | [y]) / z(u),     z(u) = Σ_y p1(y) · p(u | [y])
```

`p(u | [y])` is the existing KN bigram read with one-token context `y`; no new count table is
built. `z(u)` is computed exactly once per predecessor by a `vocab²` walk, so the read is a proper
distribution over the alphabet for every `u` — no hidden mass, no candidate-set truncation. At a
document start the read is the unigram.

Falsifier, stated before the run: **score ≤ 1.4045** at 200M (≥ 0.005 over the order-5 1.4095).

```sh
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 5 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --reverse
```

| | order 5 | + reverse |
|---|---:|---:|
| score | 1.4095 | **1.4094** |
| tune (em) | 1.4070 | 1.4070 |
| reverse weight | — | **0.0002** |
| reverse sole | — | 3.4989 b/B |
| normalisers | — | 28.3 s |
| RSS | 9.59 GB | 9.60 GB |
| wall | 46.1 s | 74.9 s |

The gain is 0.0001, inside the run spread. The reverse read as a *sole* model is 3.50 b/B
(15.1 bits/token), far worse than the unigram: the prior is a unigram and `p(u | [y])` is a smoothed
bigram, so the product spreads mass over every `y` that ever preceded `u`. Bayes is exact but the
result is flat; the forward bigram is the sharper factorisation of the same pair counts.

The exact normaliser costs 28 s at 33k ids and scales as `vocab²`: about 10 minutes at 151,646 ids,
on top of the 2:49 fold. A null does not pay that at 1.109B, so the head does not transfer.

## What this does not rule out

- **A reverse *document* read.** The document's own pair counts are sharp (the doc tables reach
  4.52 b/B on the covered split), and their reverse factorisation is not the same as the corpus
  reverse read measured here. It needs a per-document successor-total table; the doc cache keeps
  only the context totals.
- **A reverse read with a sharper prior**, e.g. the KN base instead of the unigram. The normaliser
  then depends on the full context, so it is `O(vocab)` per token at query time unless the prior is
  context-free. Not attempted.
- **The two-head commit gate** is a separate measured negative
  (`2026-11-29-kinesin-commit.md`); this run tests the head R read alone, not the gate.

## Artifacts

- `src/token_kn.rs`: `reverse_norms`, `reverse_prob`; test `the_reverse_read_is_a_distribution`
  (every predecessor's alphabet sums to one).
- `examples/token_bank.rs`: `--reverse`, expert index after the class read.
- Per-expert sole line printed as `class 0` before this run because the class name was
  unconditional; the name chain is now conditional, so a reverse run prints `reverse`.
