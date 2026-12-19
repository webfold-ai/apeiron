# The observed-token NLL is flat; the associative-memory gate is untested

The statistic measured here is `-log2 mix(y_t)` at the token being scored. It is the mixture's own
loss, not the surprise of Titans, ATLAS or MIRAS, and it is not causal for the token it bins. It
sizes the loss distribution; it does not test a gate.

The gate statistic in the papers is a residual of an associative memory:

| source | statistic | locator |
|---|---|---|
| Titans | `∇ℓ(M_{t−1}; x_t)`, `ℓ = ‖M k_t − v_t‖²`, `k_t = x_t W_K`, `v_t = x_t W_V` | `2501.00663 MainText/Methods.tex:13,29` |
| Titans, momentum | `S_t = η_t S_{t−1} − θ_t ∇ℓ`, `M_t = (1−α_t) M_{t−1} + S_t` | `2501.00663 MainText/Methods.tex:18,55` |
| ATLAS | `∇ Σ_{i=t−c+1}^{t} γ_i ‖M(φ(k_i)) − v_i‖²` — the surprise of a context window | `2505.23735 MainText/Methods.tex:95` |
| MIRAS | one gradient step of the attentional-bias objective under a retention gate | `2504.13173 main.tex:374,408` |

`k_t` and `v_t` are both projections of `x_t`, so `s_t` is available before `x_{t+1}` is predicted
and a gate on `s_{t−1}` is causal. A gate on the observed token's own loss is not.

The ATLAS display and its own objective disagree. `ℓ = ‖M φ(k) − v‖²` differentiates to
`2(Mφ − v)φᵀ`, so the step is `M ← M − Mφφᵀ + vφᵀ`. The displayed linear case is
`M_t = (diag(α) − Σφφᵀ) M_{t−1} − Σ v φᵀ` (`2505.23735 MainText/Methods.tex:99`): the outer
product acts on the left of `M`, and the value term carries the sign and side of `Mᵀφ + v`. An
implementation follows the objective at `:95`, right multiplication with `+vφᵀ`; the display
would unlearn the association it is supposed to store.

Measured at 200M, 4,619,935 score tokens:

```sh
token_bank convex ... --oracle   # 1.4182, base 1.5956, 54.74 s, 3,137,828 KiB
```

| threshold | tokens | bits |
|---:|---:|---:|
| ≥ 1 b/t | 88.58% | 99.05% |
| ≥ 2 | 77.58% | 96.37% |
| ≥ 4 | 58.03% | 86.98% |
| ≥ 8 | 31.62% | 61.86% |
| ≥ 16 | 4.12% | 11.98% |

The top decile is between 8 and 16 b/t; the 8–16 band carries 49.88% of the bits over 27.50% of
the tokens, so the top 10% by observed-token NLL carries about **23%** of the bits. The
distribution is what a 6.1 b/t average model looks like: most tokens are uncertain and the tail is
thin. This is a property of the loss, not a verdict on a gate.

## What a stratum can buy

A head that ran on the ≥8 b/t stratum would see **61.86%** of the bits on **31.62%** of the
tokens. At the cost table below that is 2–8 s, against the count stack's ~16 s score — 1.1–1.5×,
not pass-through. A perfect head on the top decile could remove at most 0.23 × 6.1 = 1.4 b/t
overall (0.33 b/B); a real head removes a fraction of that.

## The cost table (4.6M score tokens)

| read | FLOPs/token | score wall | note |
|---|---:|---:|---|
| count stack | ~10³ | ~16 s | 12 experts, hash reads |
| 151k-vocab d=64 | ~19M | 18–74 min | impossible as pass-through |
| 256 clusters, d=64, 2×conv k=5 | ~115k | 6–26 s | every token |
| 64 clusters, d=32, fixed encoder | ~8k | 0.5–1.8 s | every token |
| 64-cluster head, ≥8 b/t gate | ~2.5k avg | 0.2–0.6 s | sees 62% of bits |

The 64-cluster head is speed-neutral. Its limitation is not speed but the **normalizer**.

## The structural blocker: the exact cluster tilt needs rows

A cluster tilt is `p(y) = p_count(y)·e^{b_c(y)}/Z`, `Z = Σ_y p_count(y)e^{b_c(y)}`. The sum runs
over the vocabulary; with a flat `(context, successor)` hash the context's successors cannot be
enumerated, so the per-context cluster masses are unavailable. The cheap normalized substitute is a
**cluster expert**, and that shape was measured null: the 512-class read scored 1.4181 against
1.4182. An unnormalized per-observed-token tilt is not a distribution and cannot be scored.

Two ways out:

1. **Row layout** (`context → [successor, count]`): enumerate each context's row, sum counts by
   cluster, get the exact `Z` per context. Also shrinks the table from 10.3 to ~3–4 B/pair. The
   build is a post-fit sort/group over 487M pairs; the flat table can be dropped after conversion.
   Speed-preserving; the head stays at ~1–2 s.
2. **GLU trunk** (step 3): a full-vocab head with a learned contextual encoder, 12–25 min training
   on 200M tokens and 6–26 s scoring. This is the goal's modeled path to 0.95, and it spends the
   speed budget the user wants to keep.

## Decision

Both bars are now measured (`2026-11-29-hybrid-read.md`), and both fail:

1. **Gate.** At 200M the top decile of `s_{t−1}` carries **10.09%** of the bits, not 50%. The
   residual is nearly constant (mean 0.0867, sd 0.1490) because the delta rule with `k = v` drives
   the memory to the identity. No token is expensive enough to skip.
2. **Fused read.** The 256-cluster head is bounded at **1.335 b/B** by the within-cluster unigram
   entropy alone, and measures 1.4182 at λ=0 with every λ>0 worse.

The shape below stands as the design; the numbers say it does not pay.

## What this does not rule out

- **The associative-memory gate is unmeasured.** `s_t = ‖M k_t − v_t‖²` in value space, binned at
  `t−1` against the bits at `t`, is the test. The table above is a different statistic and does not
  stand in for it.
- **The projections decide what the residual means.** A learned `W_K, W_V` makes `s` semantic; a
  random code makes it a recency detector, which the doc cache already covers. A faithful
  measurement needs the frozen bigram-SVD embedding (step 2), not a hash.
- A head whose gain is concentrated on the ≥16 b/t stratum (4.12% of tokens, 12% of bits), where a
  zero-shot transformer has its largest measured advantage (5.03 b/t on unseen trigrams in
  `2026-11-28-count-stream.md`).
- The 1.109B value of either statistic: only the 200M one is measured.
