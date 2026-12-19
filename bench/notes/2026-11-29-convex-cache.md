# The convex cache mixture replaces the log-linear veto

The log-linear gate reads `p(c) ∝ p0(c)·exp(Σ λ_h g_h(c))`, which for one cache head is the
geometric interpolation `p0^(1−λ)·p_cache^λ`. When the base is sharp (`p0 = 0.9`) and the cache is
empty (`p_cache = 0.01`), the cache's log-odds is `ln(0.01/0.9) = −4.5` and a positive `λ` *vetoes*
the base. That is why `λ_cache` stops at 0.2223 on the 1.109B run even after eight gradient steps.

The convex read is linear in the probabilities:

```text
p0(c)    = the frozen KN base
p_doc(c) = (n_doc(c) + α·p0(c)) / (n_doc + α)
p_tau(c) = (n_tau(c) + α·p0(c)) / (M_tau + α)     n_tau = Σ exp(−(t−i)/τ)
p(c)     = Σ_k w_k·p_k(c),   w on the simplex
```

Every component is a proper distribution over the alphabet, so the mixture is proper without a
normalizer. The score then reads `p(y)` at the observed token only: no candidate set, no
`bounded_support_gap`, no `tune_cache`. A rare repeat with `p0 = 1e−6` and `p_cache = 1e−2` gets the
weight `w_cache` in full instead of `(p_cache/p0)^λ`.

`w` is the EM fixed point of the mixture likelihood on the tune half, initialized uniform (not the
absorbing `[0,…,0,1]`). EM on a mixture of fixed experts is concave in `w`, so the fit is exact up to
iteration count, and the code errors if an iteration raises the tune bits.

## The experts

`src/doc_cache.rs::DecayCache` is a document's counts under exponential forgetting. A cell holds
`(n, last)` and a read is `n·exp(−(t−last)/τ)`; the decayed mass is `M ← e^(−1/τ)·(M+1)`, so no
window array and no eviction scan. The default experts are the whole-document counts (`p_doc`) and
two decay caches, τ = 64 and 512. The FIFO window in `DocCache` stays for the `run` path.

## Cost

| | log-linear `run --cache` | convex |
|---|---|---|
| score normalization | 248.6 candidates/token + alphabet gap | none |
| score pass at 1.109B | 99–103 s | expected ≤ 40 s |
| `tune_cache` | 2.225 GB | 0 |
| gate parameters | 3 (8 GD steps each) | 4 weights (32 EM steps, closed form) |

## Falsifier

At 1.109B tokens, `train.tok` / `val40.tok`, order 4 cut 12:

```sh
target/release/examples/token_bank convex --fit ~/data/tok/train.tok \
  --val ~/data/tok/val40.tok --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 12 --decay 64,512 --sample 4 --threads 8
```

- The mixture must beat the log-linear stack's **1.4589** to be adopted; **≤ 1.450** keeps Neon's
  P1 on the 0.9 path.
- The base line must reproduce **1.5125**; a different base means the run is not comparable.
- `em` must be below `uniform` on the tune half, or the EM is wrong.
- Wall ≤ 4:00 and RSS ≤ 12 GiB, or the score saving is not real.

A 200M arm (`train800.tok`) runs first to catch a coding error in a minute; the 200M `run` gate is
`1.6044` base with the Chen–Goodman discounts.

## Not covered

The convex mixture changes the *read* and the *support* at once: the log-linear arm used the
1024-token window and the convex arm uses whole-document counts plus decay. A mixture that loses is
evidence against the mechanism under this support, not against either alone; the sole-expert bits the
command prints separate the support from the mixture. The weights are global, not per-document or
per-bucket; the per-document online mixture is a separate mechanism.
