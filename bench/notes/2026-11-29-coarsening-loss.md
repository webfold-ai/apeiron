# The coarsening loss: why the pooled reads were forced to zero

The six post-unigram candidates are one operator class: a read whose key is a function `f` of the
exact suffix. The class read buckets the suffix into 512 classes, the phase read buckets it by
`position mod p`, the reverse read replaces the suffix with the predecessor, the doc 5-gram is the
exact suffix with one more symbol, and the doc discounts re-weight the exact row. Only the last two
touch the exact key; the first three are coarsenings, and the last two are re-weightings that the
KN fold already performs.

## The identity

Contexts `κ` with weights `μ(κ)`, conditionals `p(·|κ)`, coarsening `f : κ ↦ g`. Define
`p̄(·|g) = Σ_{κ: fκ=g} μ(κ) p(·|κ) / Σ_{κ: fκ=g} μ(κ)`. Then

```text
Σ_κ μ(κ) Σ_w p(w|κ) log(p(w|κ)/p̄(w|fκ)) = Σ_g M(g) · KL( ν_g ⊗ p_κ ‖ ν_g ⊗ p̄_g ) ≥ 0
```

with equality iff `p(·|κ) = p̄(·|fκ)` for every `κ` with `μ(κ) > 0`. The left side is the exact
excess log loss of the best `f`-measurable read over the fine conditional; it is a joint KL, so
Gibbs' inequality gives the sign. A coarsening can only lose bits in expectation; it wins only when
the *empirical* fine read is noisier than the coarsening, which is a finite-count effect.

## The measured size of the two terms

At the 1.109B cut-12 fit level 3 has 9,567,207 contexts over 727,003,866 observations, mean 76. A context read at that count has relative error `1/√76 ≈ 11%`, worth about
`0.11 nat = 0.16 bits/token` of log loss. The coarsening loss of the phase cell, read from its sole
score, is `2.57 b/B × 4.33 B/token = 11.1 bits/token` versus 4.4–5.6 bits/token for the covered
base at 1.109B (`2026-11-29-phase-expert.md`), i.e. at least 5 bits/token. The bias is 30–40× the
variance it removes, so the convex weight is zero to the precision EM resolves, and it was
measured at ≤0.0001. The class read is the same
comparison at 512 buckets (weight 0.0081, score change 0.0001); the reverse read at the token level
(sole 3.4989 b/B, weight 0.0002).

## The guard

Before a pooled or factorised read is built, the sole bits/token on covered tokens must be within
the fine read's estimation error of the base, `Δ ≤ 0.16 bits/token` at mean count 76. Every pooled
candidate this session exceeded it by 5–9 bits/token, so the run could not have moved the score.
This is the missing cost model: memory was priced with the pair law, loss was not priced with the
bias–variance split above.

## What it does not rule out

- A read that is **not** a function of the exact suffix: a learned signed read over token
  embeddings, which generalises across contexts rather than pooling them. Its key is not a
  coarsening, so this identity does not apply.
- A coarsening used where the fine read is genuinely noise-dominated (count < 3), i.e. as the base
  level of the KN recursion, not as a convex expert. The measured failure is the expert role.
