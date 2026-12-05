# The 256-cluster pass-through head is bounded at 1.335 b/B and measures 1.4182

Fit 200M, score the second half of ClimbMix shard 00019. The count model is unchanged at
**1.4182** b/B; the hybrid never improves it at any mixing weight.

```sh
# count pass, unchanged arm, plus the per-token dump
token_bank convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-cut 3:12 --kn-stride 1 \
  --kn-deep-min-total 12 --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" \
  --doc-discount 0.5 --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 \
  --oracle --dump /tmp/dump200.bin

# head: co-occurrence embedding, 256 clusters, two memories, 256-cell count read
hybrid_read --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --dump /tmp/dump200.bin --dim 64 --clusters 256 --window 1024 --threads 8
```

`token_bank`: 4,619,935 score tokens, 20.0 MB, base 1.5956, mix 1.4182, dump 101.6 MB, 55.46 s,
3,246,940 KiB. The dump reproduces the mix to four decimals, so the offline head reads the count
model's real `p(y)` rather than a re-derivation.

`hybrid_read`: fit 200.0M, dump 4.62M, vocab 33,024 (the 32k Qwen3 prefix,
`2026-11-28-token-bank.md:174`), embedding 6.3 s, k-means 6.6 s, head fit 76.4 s, wall 101.2 s,
1,564,928 KiB.

## The result

| arm | b/B | Δ vs mix |
|---|---:|---:|
| count mix (λ=0) | **1.4182** | — |
| λ=0.01 | 1.4190 | +0.0008 |
| λ=0.02 | 1.4200 | +0.0018 |
| λ=0.05 | 1.4239 | +0.0057 |
| λ=0.1 | 1.4323 | +0.0141 |
| λ=0.2 | 1.4536 | +0.0354 |
| λ=0.4 | 1.5122 | +0.0940 |
| λ=1 (head alone) | 2.4909 | +1.0727 |

Monotone: every positive weight makes it worse. The head alone is 2.4909 against the unigram
floor of 2.5168, so the whole head is worth 0.026 b/B of information beyond unigram.

## Why it cannot work at this resolution

The head is `q(c|cell) p_uni(y|c)`, so its cross-entropy splits exactly:

```text
-log2 q(y) = -log2 q(c|cell) - log2 p_uni(y|c)
10.79 b/t  =     5.006 b/t    +      5.78 b/t
```

`5.78 b/t` is the within-cluster unigram entropy at 256 clusters (4.33 B/token). A **perfect**
cluster predictor — `q` one-hot on the true cluster — still pays it, so the family's floor is

```text
5.78 b/t / 4.33 B/t = 1.335 b/B
```

against the count model's 1.4182. The entire 256-cluster architecture can buy at most **0.083
b/B**, and only with a perfect cell. The measured cell gives `H(c) - 5.006`; since `H(c) <= 8`, it
carries at most **3.0 of the 8 bits**. Closing the gap to the count model needs
`H(c|cell) < 0.36`, i.e. more than 7.6 bits: 4.6 bits more than the read supplies.

The information is not in the read. The prev-token control, which replaces the memory read with
the raw previous embedding in the same 256-cell code, scores **2.3841** — better than the memory's
2.4909. A 64-by-64 linear map with a 1024-token retention is a lossier feature than the last token.

## The surprise gate is flat, and the cause is structural

`s_t = ||A k_t - k_t||^2` with `k = v = e(y_t)` — Titans' objective with `c = 1`
(`2501.00663 MainText/Methods.tex:29`), so `s_{t-1}` is causal. Its distribution is
mean **0.0867**, sd **0.1490**: the delta rule drives `A` toward the identity on the doc's span, so
the residual is small for almost every token, novel or not.

| top tokens by `s_(t-1)` | share of bits |
|---:|---:|
| 1% | 1.10% |
| 5% | 5.11% |
| 10% | 10.09% |
| 20% | 20.12% |
| 33.3% | 33.34% |
| 50% | 49.72% |

The share equals the token share to two decimals. Gating on this surplus saves exactly nothing:
the expensive path runs on the same fraction of tokens either way. This is the degenerate
`k = v` case; Titans avoids it with learned `W_K != W_V`, which this build does not have.

## What this does not rule out

- **Finer clusters.** At `C` clusters the floor is `H_uni(y|c)`; 4096 clusters put it near
  1.0 b/B. The cell then has 12 bits and must supply ~12 of them, which is the same problem one
  octave up. The trade is `H(c) - I + H_uni(y|c)`, and `I` is the binding term.
- **A read with more capacity.** `d = 256` and a learned `W_K, W_V` would raise `I` above 3 bits,
  at 16x the read cost.
- **A candidate head over a row layout.** A full-vocab head costs `d*V ~ 2.1M` FLOPs/token on a
  33k alphabet, 15x the count score. Restricting it to the top-K successors (`K = 64`) costs 4k
  FLOPs/token and is the only pass-through full-vocab shape, but it needs `context -> [successor,
  count]` rows, which the flat table does not have.
- **The 1.109B scale.** Only 200M is measured; the floor `H_uni(y|c)` is scale-free and the cell's
  3 bits may grow, but not by 4.6.
