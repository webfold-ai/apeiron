# The cut holds 87.6% of the mixture, the alpha backoff loses, and the product form buys 0.012 b/B

Question: the reranker's Step-0 test measured the cut's mass under `p0`, the KN base expert alone.
The reranker would sit on the twelve-expert mixture (1.3518 b/B), whose document experts place mass
on the document bag the cut already holds. What is the mixture's mass on the buildable cut, and does
the cut clear the bar the task set?

Answer: the mixture's mass on the buildable cut (bigram top-K union the document bag union the
unigram top-K) is **0.8759** at K = 256, only **0.0134** above `p0`'s 0.8625, and still below 0.90.
More important, the alpha backoff the task specified is **dominated by the base at every cut**: at
alpha = 0.05 its expected gain at the base is `-0.377 b/B` at K = 256, `-1.070 b/B` at K = 8. The
cut renormalization buys `log2(1/m)` on the cut and pays `log2(1/alpha)` outside; the trade is
negative for every `m < 1`. The correct construction is the product form the corpus already proves
(`jointCond_eq_viewCond_mul_ratio`, `ratio_mean_one`): keep the base outside the cut and tilt the
base's cut conditional with a ratio of cut-mean one. That form is the base at ratio one, so it has
no null cost and its gain is `m · KL(true|C ‖ base|C)`.

The product form was then fitted: thirteen features, three Newton passes, 20k tune and 20k held-out
positions. It buys **0.0512 +/- 0.0026 bits/token = 0.0118 +/- 0.0006 b/B**, 2.6% of the 0.4518
b/B gap, and the within-cut KL is 0.067 bits/token against the one bit the mass note priced. The
paired SE puts the gain 20 standard errors above zero and 14 below the 0.02 bar: the ensemble's
identifiable disagreement is real and small. The cut's conditional information is spent by the
twelve-expert ensemble; a better head on this cut is not the missing mechanism.

Date: 2026-12-09. Host: the OVH box (Sydney, 8 vCPU EPYC Milan). Grade: `measured` for the mass,
recall, EM weights and the held-out fit delta; `derived` for the alpha-backoff net, which is the
closed form `-(m log2((1-alpha)/m + alpha) + (1-m) log2(alpha))` evaluated at the measured masses.

## Command

The control command of `bench/notes/2026-12-05-rerank-task.md` §7, with the new `--rerank-mass`
step, which exits after the EM weights and the mass pass:

```sh
cargo run --release --locked --example token_bank -- convex \
  --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle \
  --rerank-mass 5000
```

Sample: 5,000 of 4,619,935 score tokens, global stride 924. EM weights on the tune half:
`[0.0424, 0.0173, 0.0233, 0.0165, 0.2209, 0.2036, 0.1301, 0.0971, 0.0810, 0.1062, 0.0179, 0.0437]`,
tune `1.3492 b/B`. The twelve experts and their order are the control's. The mass pass wall is
55.4 s; the KN fit is 277.9 s. Log: `mass-5k.log`.

The cut is source 6 of the Step-0 probe: the depth-1 row's top-K, union the document cache's
distinct tokens, union the global unigram top-K. `m_mix` is `sum_{c in C} mix(c)`; `m_p0` is the
same sum under the base expert alone. `recall` is the fraction of positions whose observed token is
in the union. The cut is not truncated: its size is the union size in the last column.

| K | m_mix | m_p0 | recall | in-cut transfer | alpha net at 0.05 | union |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.6657 | 0.6060 | 0.6966 | 0.3442 | -1.0702 | 600.8 |
| 16 | 0.7088 | 0.6582 | 0.7268 | 0.3078 | -0.9216 | 608.4 |
| 32 | 0.7505 | 0.7089 | 0.7670 | 0.2760 | -0.7811 | 623.6 |
| 64 | 0.7949 | 0.7630 | 0.8046 | 0.2351 | -0.6350 | 664.5 |
| 128 | 0.8365 | 0.8141 | 0.8440 | 0.1933 | -0.5011 | 748.8 |
| 256 | 0.8759 | 0.8625 | 0.8756 | 0.1502 | -0.3768 | 925.2 |

`m_mix` and `m_p0` are means over positions. The alpha column is the closed form evaluated at that
mean, not the position-averaged KL; the sign is the theorem's and does not depend on the averaging.

The in-cut transfer is the mean of `1[y in C] log2(1/m_C)` with `m_C` the per-position cut mass, so
it is the limiting in-cut gain of a pure cut renormalization (`alpha -> 0`). It is not a net gain:
that limit sends the outside's code length to infinity, and at `alpha = 0.05` the same read gains
less inside and pays `log2(1/alpha)` outside, which is the last-but-one column: negative at every K.

## Why the alpha form cannot be rescued by a better cut

Write the base `q`, the cut `C`, `m = sum_C q`, and the alpha read

```text
p(y) = (1 - alpha) q(y)/m + alpha q(y)   (y in C)
p(y) = alpha q(y)                        (y not in C)
```

This is proper for every `alpha in [0, 1]`. At the base (`s = 0`), the excess cross-entropy over `q`
is exactly

```text
KL(q || p) = (1 - m) log(1/alpha) - m log((1 - alpha)/m + alpha)   nats,
```

positive for every `0 < m < 1` and `0 < alpha < 1`, and it vanishes at `m = 1`, where the cut is
the whole vocabulary and the read collapses to `q`. The reason is structural: the cut gains at most
`log2(1/m)` on its own mass, while the outside pays a fixed `log2(1/alpha)`, and the outside mass
`1 - m` is the weight on that payment. No cut size, candidate source or feature map changes the sign
while `m < 1`; the escapes are `m = 1`, which no document bag reaches, and `alpha = 0`, which gives
the outside an infinite code length.

The product form is different. For a ratio `R` with `R = 1` outside the cut and `sum_C q R = m`
(so the cut keeps its mass),

```text
p(y) = q(y) R(y)   (y in C),    p(y) = q(y)   (y not in C)
```

is the base at `R = 1`, so its null cost is zero, and its base-expectation is one for every such
`R` because `sum_all q R = m + (1 - m)`. That is the product form of
`jointCond_eq_viewCond_mul_ratio`, and the family is a subfamily of the mean-one ratios
`ratio_mean_one` describes, restricted to those that leave the outside mass alone.

Write `m_t = sum_C true` for the truth's mass on the cut. The best mass-preserving ratio is
`R(y) = (true(y)/q(y)) · (m/m_t)` on the cut, and its gain simplifies to exactly

```text
m_t · KL(true(·|C) || q(·|C)),
```

because the `log2(m/m_t)` the shift adds cancels the `log2(m_t/m)` that the cut-conditional KL
leaves behind. So the mass-preserving family's optimum is the within-cut conditional improvement,
weighted by the truth's cut mass, with no mass-mismatch term. The measured `recall` column is `m_t`,
so the weight is priced from this run; at K = 256 it is 0.8756, and a within-cut KL of one bit is
`0.876 bits/token = 0.20 b/B`; two bits is `0.40 b/B`. The measured mass is the weight on that term,
not a gate.

## The fit's pre-registered test

The fit was launched before any of its output was read. The design and the reading rule, fixed
here so the result cannot be interpreted after the fact:

- **Design.** K = 32, the thirteen features `log p_k` for the twelve experts plus
  `log p0 x depth`, three Newton passes on 20,000 tune positions, scored on 20,000 held-out
  positions. The read is the mass-preserving product form: base outside the cut, `m q exp(theta f)/S`
  inside. Log: `fit-20k.log`.
- **Control A, the cut.** The held-out in-cut fraction must be `0.767 +/- 0.02`, the mass probe's
  recall at K = 32. A different fraction means the fit's cut is not the measured cut.
- **Control B, the null.** At `theta = 0` the read is the base exactly, because `S = m`. The first
  pass's step must be non-zero for the features to carry anything.
- **Prediction.** The held-out delta is `+0.01` to `+0.10` b/B. The reason: the twelve experts are
  smoothed reads of the same conditional, the mixture uses one linear combination of them, and the
  only new information the tilt can read is their disagreement. The EM weights already price the
  linear part, so the residual should be small.
- **Refutation.** A delta above `0.20` b/B refutes the prediction and makes the head a real lever.
  A delta below `0.02` b/B means the ensemble has already spent the cut's conditional information
  and a better head on this cut is not the missing mechanism.
- **Ceiling.** `total_gain_le_cond_info` bounds the delta by `I(Y; L | C)` for the expert vector `L`,
  so a small delta is a statement about the information in the twelve reads, not about the optimiser.

## The fit result

The fit converged in three Newton passes (`|step|` 0.4469, 0.1636, 0.0478) with `|theta|` 0.6494, on
20,047 tune positions with 15,137 in the cut. The held-out pass read 20,000 positions, 15,306 in the
cut (0.7653), against the pre-registered 0.767 +/- 0.02: **control A holds**. The held-out base is
5.8392 bits/token = **1.3509 b/B** at **4.3228 B/token**, against the control's 1.3518 and the tune
pass's 1.3492: **control C holds**. The denominator here excludes the `u32::MAX` document sentinel,
which is never scored; the earlier `1.3489` divided by the sentinel-inclusive rate and is superseded.
Pass 0 moved, so the features carry something: **control B holds**.

The held-out gain is **0.0512 +/- 0.0026 bits/token = 0.0118 +/- 0.0006 b/B** (paired standard
error over the 20,000 positions), which is 2.6% of the 0.4518 b/B gap. The gain is 20 standard
errors above zero and 14 below the `0.02` b/B kill bar, so the head's information is real and
small: the decision is a measurement, not noise. Adjacent positions are correlated, so the paired
SE is a lower bound on the uncertainty; the 0.02 bar is 14 SE away, so a several-fold inflation
does not change the decision. The pre-registration was flawed on one point: the predicted range
`+0.01` to `+0.10` and the kill region overlapped in `[0.01, 0.02]`, so the result cannot cleanly
separate "predicted small" from "killed". Both readings agree on the decision: the head is not the
missing mechanism.

The within-cut improvement is `0.0512 / 0.7653 = 0.0669` bits/token. The mass note priced a
within-cut KL of one bit at 0.20 b/B; the measured within-cut KL is 0.067 bits, fifteen times
smaller. In the theorem's terms, the twelve-expert vector `L` carries
`I(Y; L | mixture) >= 0.0512` bits/token, and the fitted linear tilt captures it. A richer head is
bounded by the same `total_gain_le_cond_info`, so the small value is a statement about the
information in the twelve reads, not about the optimiser.

## What this does not cover

- **The cut's cost.** The union at K = 256 has 925 candidates on average, and the depth-1 top-K
  still needs one row per previous token. A production read needs the 151,646-row bigram top-K cache
  (155 MB at K = 256) and `O(union · features)` per token. The fit probe pays the full row per
  sampled position; the production cost is not measured.
- **The 0.9 target.** This note prices the cut, not the architecture. It does not claim the
  product-form fit reaches 0.9, and it does not compare a realized reranker b/B to 1.3518.
- **The laptop.** The run is the OVH box. No laptop time or memory claim is made.

## Artifacts

- `examples/token_bank/rerank.rs`: `rerank_mass`, the mixture-mass pass; the cut, expert and weight
  definitions match `convex_chunk`'s twelve-expert control.
- `examples/token_bank/convex.rs`: `--rerank-mass N`, which exits after the EM weights and the mass
  pass, and `--rerank-fit N`, which fits the product form and exits; both refuse to run beside the
  other probe flags.
- Logs: `mass-5k.log`, `fit-20k.log`.
