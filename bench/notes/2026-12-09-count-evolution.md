# The ceiling is the read set: 1.1070 is the wall, and the smoothed estimator is measured short

Question: the reranker head bought 0.0118 b/B against its own 0.02 bar. Is the count model's failure
a head problem, a composition problem, or a read problem, and what is the next count-native move?

Answer: **a read problem.** Any convex weighting of the twelve experts, even one that sees the
target token, is at most the best expert at that token (`mixture_le_best_expert`, proved). The
measured per-token best over the twelve is **1.1070 b/B**, so no head, pool, gate, or weight fit
over the current reads can reach 0.9; the perfect selection is still 0.207 b/B above the target.
The head is a second, independent bound: its gain is what its features carry about the target
beyond the experts (`total_gain_le_cond_info`), and the thirteen features it was given are reads of
the same counts, so the measured 0.0118 +/- 0.0006 is what this head could identify from the
experts' 0.2449 disagreement. The evolution candidate was an **estimator that generalizes across
keys**: a low-rank geometry over token identities, fit on the count tensor. It is measured and does
not carry: 11.22 bits/token as a full-vocabulary density, 0.0001 mixture weight, and +0.0005 b/B as
a cut feature against the 0.02 bar. The measured route to 0.9 is therefore not a smoother of the
same counts; it is an imported static semantic view, with the count as the exact-match core.

Date: 2026-12-09. Grade: `proved` for the ceiling, `measured` for every number below, `measured`
for the low-rank failure, `open` for the imported view, which is not built.

## The three bounds

- **Mixture.** `mixture_le_best_expert` and `mixture_nll_ge_best_expert`: a convex weighting is at
  most the best expert per token, even when the weight sees the target.
- **Head.** `total_gain_le_cond_info` and `condInfo_eq_sum_kl`: the gain over the base is bounded by
  what the features know about the target beyond the base.
- **Re-estimator.** `cross_gain_le_kl` and `cross_gain_eq_kl_diff`: any predictor's gain over the
  count is at most the count's own KL gap.

The first says the ceiling is the read set, not the mixer. The second says a head on the same reads
is a recalibration; the measured 0.0118 is the disagreement it could identify, and §7 of
`ResidualFloor` says a head on agreeing experts is a temperature. The third says a better estimator
of the same conditional is worth the count's estimation error and no more.

## The measured wall

| quantity | value | source |
| --- | ---: | --- |
| twelve-expert mixture, score | 1.3518 b/B | `2026-12-04-gain/cut4-count-231m.log` |
| twelve-expert mixture, tune | 1.3492 b/B | `bench/runs/bank/2026-12-09-rerank-mass/mass-5k.log` |
| per-token expert ceiling | **1.1070 b/B** | same log, `expert ceiling` row |
| mixture above ceiling | 0.2449 b/B | 1.3518 − 1.1070 |
| target | 0.9000 b/B | the objective |
| ceiling above target | **0.2070 b/B** | 1.1070 − 0.9000 |
| reranker head, held-out | +0.0118 +/- 0.0006 b/B (bar 0.02) | `rerank-mass/fit-20k.log` |
| novel tokens (target not in document) | 1,883,157 of 4,619,935 = 40.8% | `cut4-count-231m.log` |
| novel: base / mix | 7.8623 / **7.9510** bits/token | same log |
| covered: base / mix | 5.6053 / 4.4037 bits/token | same log |
| class 128 on novel (WP bank) | mix − base = 0.018 b/B | `2026-12-01-head-bank.md` |
| byte CMI past depth 4 | 0.315 b/B, halving per byte | `2026-12-09-cmi-ladder.md` |
| frozen Qwen3-0.6B, 2048 ctx | 0.769–0.785 b/B | `2026-12-06-backbone/README.md` |

Two readings matter. First, the mixture's entire gain over its base comes from covered tokens;
on the 40.8% novel tokens it is **worse than the base by 0.0887 bits/token**. The document experts
transfer mass to the document's own tokens, and the target's novelty is exactly the variable a
causal scorer cannot see. Second, the count-native smoother that was measured, the class bigram,
moves the novel slice by 0.018 b/B. The deep byte tail is real but local and already inside the
token identity; it is not the missing 0.45.

## The evolution

The count table is a lookup keyed by an exact context. Its failure is not the key length or the
discount; it is that a context it never observed gets no row at all, and 40.8% of scored targets do
not appear in the document, where the mixture is worse than its own base. The estimator that could
fill those rows was a **shared low-rank geometry**:

```text
log p(y | x) = b[y] + sum_j E[j][x_{t-1-j}] . V[y]
```

`E[j]` is a position-specific context embedding, `V` the output embedding, `b` the unigram bias.
It is fitted by alternating least squares on the **count tensor**, not the token stream, so the fit
is closed form per sweep, no gradient and no step size. It is built
(`examples/token_bank/low_rank.rs`, `examples/token_bank/factor.rs`). The product scope already
names it: count tables **plus** a low-rank factorization of the count tensor, `d = 32–64`,
2–4M weights. Its first score run was void: the order-4 fallback fit `target = 0` and a stream
prefix, not the KN read. The corrected run is `bench/runs/bank/2026-12-09-lowrank/`: the read
earns 0.0001 mixture weight at 1.3492 b/B, and the standalone probe decides whether it is a worse
smoother or an unused strong read.

Why it is the right next read, and not another one:

- **It is the only count-native read that shares parameters across contexts**, so it can be better
  than the unigram on a context it never observed. Every other expert in the twelve is exact on its
  key and silent off it.
- **It can lower the ceiling.** A new expert changes the per-token minimum only if it is the best
  read on some tokens. A read that agrees with the base everywhere cannot, by
  `mixture_le_best_expert`.
- **The rank is measured.** The bigram block is not low-rank: energy at rank 128 is 0.44
  unweighted and 0.866 count-weighted; rank 256 crosses 0.90 (`2026-11-29-bigram-rank.md`). Rank
  64–256 is the range to test, and the `count_rank` instrument is 41 s at rank 128.
- **The neighbouring forms failed for reasons this one does not share.** `count_softmax` is a
  latent-class mixture (6.5 against 3.65 bits/token on TinyStories); `kn_residual` is a log-linear
  correction on the KN row (−0.0019 bits). The ALS form fits the KN log-probability by weighted
  least squares on the live cells, which is a different objective from both.

### Integration point

The read is `O(V · d)` if the full row is normalized, and the score pass is 4.6M positions, so the
full-row expert is too slow for the val pass as it stands. The cheap integration is the one the
reranker already has: the cut. On the cut `C(x)` the product form is

```text
r(y) = p0(y) exp(theta . f(x, y) + gamma * (u_x . V[y])) / Z_C
```

with `u_x = sum_j E[j][x_{t-1-j}]` and `Z_C` over the cut only. The low-rank score is one dot
product per candidate, `O(K · d)` per token with `K = 32`. It is a **candidate-side feature**, not
a function of the twelve expert logs, so it changes the head's information set; that is the
condition the earlier kill left open.

### Pre-registered bar

The feature is worth building only if, on the held-out score half, the product-form head with the
low-rank score gains **at least 0.02 b/B over the same head without it**. The 0.02 is the bar the
thirteen-feature head failed (0.0118), so it is the same test on a changed information set, not a
moved goalpost. A second, mechanistic bar: the new per-token ceiling over thirteen experts must
drop below 1.1070, or the read is not the best anywhere and cannot move the mixture by the first
bar.

The measured result (`bench/runs/bank/2026-12-09-lowrank/`): the control reproduced **0.0118 +/-
0.0006 b/B**, the low-rank feature reached **0.0124 +/- 0.0006**, an increment of **0.0005 b/B**.
The first bar is not met and the ceiling did not move. The full-vocabulary density is **11.22
bits/token**: the ALS fits the observed cells and leaves the complement free, so the read is not a
usable expert. Both compositions are closed at this build.

## The decision tree

1. If the low-rank feature clears 0.02 b/B and lowers the ceiling: the count-native evolution has a
   working new read. **Not taken**: the increment is 0.0005 b/B and the mixture weight is 0.0001.
2. If it gains less than 0.02: the count-native estimators are measured-bounded at 1.1B tokens. The
   target itself is not: nanochat's d24 reaches 0.718 b/B on NVIDIA ClimbMix (`val_bpb` 0.71854,
   8xH100, about 1.65 h, about 4e19 FLOPs), so the corpus supports 0.7 and the gap is the learned
   representation, not a corpus floor. What the count model lacks is that representation. The
   cheapest import is a static matrix (the frozen backbone's unembedding or embedding) fitted by
   ALS; the next rung is a contextual hidden-state extraction on a subset. **This is the measured
   branch.**
3. Either way, do not revisit the thirteen-feature head. Its information set is the twelve logs;
   `total_gain_le_cond_info` and §7 say what it can buy, and it bought it.

## What this does not establish

- The low-rank read now has measured rows: 11.22 bits/token as a density, 0.0001 mixture weight,
  and +0.0005 b/B as a cut feature. What remains untested is a normalization-aware fit that
  constrains the complement, a rank-256 fit, and a pretrained output geometry. Each changes the
  object being measured; none is built.
- The 0.9 target is not shown reachable by any count-native route. The ceiling says the current
  read set is 0.207 above it. Nanochat's 0.718 shows the corpus is not the obstacle; the frozen
  backbone at 0.769–0.838 prices the representation class.
- The frozen backbone row is a different sample and context; it prices the class, not a paired
  comparison. Nanochat's `val_bpb` is on its own ClimbMix eval split and tokenizer, so it is a
  corpus-class result, not a paired comparison either.
- The polar gauge arms: the function-preserving arm is worse, not neutral. The first run's extreme
  factor scales were a `rebalance` ordering artifact; the rerun restores the scales and reproduces
  the same 21.05 bits/token, because the gauge whitens `V` and so changes the next ALS solve. The
  spectrum-dropping arm calibrates the density (`lse` 3.86 to 0.074) but leaves it uninformative
  (true-token logit -8.14, 10.60 bits/token). Neither is usable; the optimizer line is closed.

## Artifacts

- `proof/corpus/Substrate/Algebra/Neural/ResidualFloor.lean` §8: `mixture_le_best_expert`,
  `mixture_nll_ge_best_expert`.
- `examples/token_bank/low_rank.rs`, `examples/token_bank/factor.rs`: the ALS fit and its flags
  (`--low-rank`, `--low-d`, `--low-iters`, `--low-cells`, `--low-budget`, `--low-probe`).
- `examples/token_bank/rerank.rs`: `candidate_features`, the cut head, now fourteen features with
  the low-rank score at `f[13]`.
- `bench/runs/bank/2026-12-09-lowrank/`: the ALS density, mixture, and cut-feature receipts.
- `bench/runs/bank/2026-12-09-rerank-mass/`: the mass, fit, and CMI receipts for this arc.
