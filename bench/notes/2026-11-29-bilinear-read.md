# The bilinear read: 1.97 b/B at 200M, a negative with a priced cause

`src/bilinear.rs` (the read) and `examples/lb_read.rs` (the fit/score driver). The read is a rank-`d`
bilinear form over a four-token context, normalised exactly by a Huffman code:

```text
p(w | h) = exp(u_w · h) / Z(h),  h = [e₀[x₀] … e₃[x₃], 1],  d = 4·dj + 1
```

The code is a complete prefix code, so `Σ_w p(w|h) = 1` exactly (`kraft_sum()` and the
distribution test in `src/bilinear.rs` check both). No candidate cut, no mass hiding.

**Falsifier, stated before the run:** the read alone must reach `≤ 1.45` b/B at 200M, against the KN
base's 1.6044 and the convex mixture's 1.4243.

```sh
target/release/examples/lb_read --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --dim 16
```

```
fit 200000000 tokens, 291908 docs, vocab 33024, huffman depth 19 types, dim 65
  19970809 tokens, 8.7687 bits/token  39941618, 8.6004   59912427, 8.5613
  79883236, 8.5086   99854045, 8.4700  119824854, 8.4456 139795663, 8.4342
  159766472, 8.3783  179737281, 8.4139 199708090, 8.4165
train 199708093 tokens, running loss 8.4997 bits/token, 218.2s
fit sample 2058847 tokens, 1.9708 b/B
tune  4630633 tokens, 20.0 MB, 1.9788 b/B
score 4619935 tokens, 20.0 MB, 1.9702 b/B
wall 231.6s, RSS 1,609,924 KiB
```

**Negative by 0.52 b/B** (1.9702 vs 1.45). The 5M-token smoke gives 2.0797, so 40× more data
removes 0.11 b/B: the read is not data-limited, it is capacity-limited.

## The cause is measured, not guessed

The last position receives `dj = 16` dimensions, so the read's bigram component is a rank-16
factorisation. The count-weighted interaction of the bigram block needs **rank 129–258** to carry
90% of its energy (`bench/notes/2026-11-29-bigram-rank.md`: 0.866 at 128, 0.904 at 256). A rank-16
map can carry roughly half of the interaction's mass at best, and the read has to spend part of even
that on the unigram marginal. The observed 8.42 bits/token against a corpus unigram entropy of
about 8.2 says the fitted map is close to a unigram: it has learned the marginal and almost nothing
positional.

Cost is linear in `d`, so the rank the measurement asks for (per-position 64, `d = 257`) is 4× the
work: about 15 min for the 200M fit and 4 h at 1.109B — outside the 30-minute budget before it is
outside anything else.

## What this does not rule out

- The **class** at a rank the budget cannot afford. 129–258 dimensions is the measured requirement;
  this run only refutes rank 16 as sufficient, which the rank measurement already predicted.
- A **nonlinear** hidden layer at the same width, which changes what the rank-16 coordinate can
  express (the current map is linear in `h`).
- The read as a **backoff inside** the count table rather than a standalone expert: replacing `p0`
  for contexts whose count row is below the pruning threshold, where the exact row is noisier than a
  rank-16 map.
- A **different normaliser**: the Huffman code is an exact reparameterisation of the categorical, so
  it is not a limitation in principle, but the tree choice shapes the optimisation and is untested.

## Consequence

The likelihood-fitted bilinear read is dominated by exact counts at this data scale — the opposite
of the regime where low-rank factorisations win. The count stack's remaining levers are data scale
and the higher-order tables, not a learned coordinate system fitted at rank 16.

## Status

The driver and its module are removed with the negative: `src/bilinear.rs` and
`examples/lb_read.rs` were the only users, the measured class needs rank 129–258 (`d = 4·64 + 1`
is about 15 min at 200M and 4 h at 1.109B, outside the 30-minute budget), and a dead read on the
crate's public path is worse than the note. The numbers above are the measurement; the command is
the one that ran.
