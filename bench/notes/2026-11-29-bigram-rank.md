# The bigram count block is not low-rank: energy@128 = 0.44

Instrument: `examples/count_rank.rs`. It builds the bigram block `n_{hw}` on the fit corpus,
double-centers `ln n` over the observed support, and runs randomized subspace iteration (rank+8
columns, 4 power steps) to get Rayleigh–Ritz singular values of the interaction. Threshold stated
before the run:

> the rank-`k` spectral read is licensed only if `energy@128 ≥ 0.90`.

```sh
target/release/examples/count_rank --fit ~/data/tok/train800.tok --rank 128 --power 4
```

```
fit 200000000 tokens, 199416185 pairs, vocab 33024, 11569684 cells, density 0.01061
ln N energy 2.6089e7, double-centered energy 1.2761e7, interaction share 0.489
sigma^2 top 8: 1.153e6 6.120e5 2.854e5 2.178e5 1.933e5 1.510e5 1.401e5 1.125e5
energy@k 1:0.090 2:0.138 4:0.178 8:0.224 16:0.272 32:0.323 64:0.379 128:0.440
erank amplitude 114.9, energy 47.2, captured 0.4456, tail 5.5438e-1
threshold energy@128 = 0.4402 -> DEAD
wall 41.13 s, RSS 1,564,800 KiB
```

**Negative.** Three numbers matter:

1. Half of the variance of `ln n` is two-way interaction (0.489), so the block is not
   row-effect-plus-column-effect. A read that only knows the two marginals loses half the table.
2. That interaction is heavy-tailed: the top 128 dimensions hold 0.44 and the top 8 hold 0.22. To
   carry 0.90 would need a rank in the low thousands, which is no compression at all on a 33k
   vocabulary.
3. The subspace erank of 47.2 is computed *inside* the 136-column trial space, which itself holds
   only 0.446; the global spectrum is heavier than its leading part, so 47 is a lower bound on the
   global erank, not an estimate of it.

## Second test: the count-weighted norm

Same threshold, same instrument, `--weight count`: each cell's centered residual is multiplied by
`√n`, so the singular values are those of the token-weighted interaction, whose total is `Σ n_{hw} x²`
rather than `Σ x²`.

```sh
target/release/examples/count_rank --fit ~/data/tok/train800.tok --rank 128 --power 4 --weight count
```

```
norm count-weighted, ln N energy 2.6089e7, interaction energy 4.7657e9
sigma^2 top 8: 9.875e8 5.425e8 3.519e8 2.606e8 1.797e8 1.541e8 1.202e8 1.098e8
energy@k 1:0.207 2:0.321 4:0.450 8:0.568 16:0.689 32:0.765 64:0.825 128:0.866
erank energy 25.7, captured 0.8686
threshold energy@128 = 0.8655 -> DEAD
```

**Negative again**, by 0.035. The weighting changes the picture quantitatively and not
qualitatively: the interaction is far more concentrated when a cell is weighted by how often it is
read (0.44 → 0.87 at rank 128) but still needs more than 128 of 33,024 dimensions to carry 90%.

A third point locates the crossing: `--rank 256` gives `energy@256 = 0.9042` (`sigma^2` top-8
unchanged, captured 0.9057). So the 90% level sits between 128 and 256, i.e. at a 129–258×
compression of the vocabulary axis. The 128 threshold stays failed; the 256 point is a location
measurement, not a re-run of the pre-registered test.

## What this does not rule out

- A **bits** test of a rank-128/256 expert. The rank criterion bounds how much of the interaction
  the approximation can carry, not whether the carried part lowers bits on sparse contexts. That is
  a separate falsifier (`≥0.005 b/B` at 200M) and it is the only one that settles the build.

- A factorization of a **higher-order** tensor with shared factors (CP over trigrams), where the
  sharing is across contexts rather than across dimensions of one matrix.
- A low-rank read that is **one expert among many**: 44% of the interaction at rank 128 could still
  lower bits on sparse rows even if it cannot replace the exact row. That is a bits test, not a
  rank test, and it is not licensed by this measurement.
- Feature-based sharing that does not factorize the count table at all (token classes, morphology).

## Consequence

The earlier claim in `2026-11-29-nanochat-d24.md` — that the count-native fix is a truncated
factorisation of the count tensor with `k` the only knob — is **refuted as stated for the bigram
block**: at this vocabulary the interaction needs a rank comparable to the vocabulary to be carried
in Frobenius norm. If the weighted run is also DEAD, the next build is cross-document sharing by
token usage class, which adds information the exact row does not contain rather than compressing it.
