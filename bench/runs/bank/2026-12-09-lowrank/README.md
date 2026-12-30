# The low-rank screen: the first run was void, and why

Question: does the ALS low-rank read earn mass in the twelve-expert mixture, and can it lower the
per-token ceiling of 1.1070 b/B?

Answer, run 1: it earned 0.0056 weight and moved the tune by 0.0001 b/B, **but the run is void as a
test of the estimator**. The only path that ran was the stream fallback, and that path fit every
cell to `target = 0.0` instead of the KN log-probability and kept the first distinct pairs in
stream order instead of a sample of the tensor. Both defects are fixed in
`examples/token_bank/factor.rs`; run 2 is `tune-low64-fixed.log`.

Date: 2026-12-09. Host: the OVH box. Config: `--kn 4 --kn-deep-rank count`, the twelve-expert
baseline, `--low-rank --low-d 64 --low-iters 5 --low-cells 8000000 --low-budget 300`, tune half
only.

## Run 1: the numbers

| quantity | value |
| --- | ---: |
| 12-expert tune | 1.3492 b/B |
| 13-expert tune (run 1) | 1.3491 b/B |
| gain | 0.0001 b/B |
| low-rank EM weight | 0.0056 |
| ALS loss, 5 sweeps | 2.94, 0.674, 0.479, 0.441, 0.426 nats |
| cells | 8,000,000 over 5,608,708 contexts from the stream |

The loss falling from 2.94 to 0.426 nats looks like a fit. It is the fit doing exactly what it was
told: the target was zero.

## The two defects

**Wrong target.** The table branch computes `target = log p_KN(successor | context)` for each cell.
The stream fallback hardcoded `target: 0.0`. `fit_als` reads `cell.target`, so the objective was
`(0 - (b[y] + s.V[y]))^2`: the context correction that cancels the unigram, not the KN residual.
A model fit to that target can only learn to remove the unigram, which is why the read was nearly
useless in the mixture.

**Prefix sample.** The fallback kept the first `cell_budget` distinct pairs in stream order and
then admitted no new pair. At order 4 the count table's key is four symbols (context plus successor,
72 bits at 18 bits per symbol), so the table is hashed and `for_each_count` returns `None`; the
fallback is the path that always runs at this order. The fit therefore saw only the opening of the
1.1B-token shard.

The context itself is not the overflow: three context tokens pack in 54 bits, and `symbol_bits`
is 18. The fallback can represent its cells exactly; it just has to read the target and sample the
tensor.

## The fix

- The fallback decodes its packed 3-token context (oldest to newest) and calls the same
  `kn.read_at` the table branch calls, so `target = ln p_KN` in both paths.
- The fallback keeps a deterministic `SplitMix64` hash sample of distinct pairs at the table
  branch's stride, instead of the stream prefix. At `--low-cells 8000000` the stride is
  `ceil(231203665 / 8000000) = 29`, so both paths read the same fraction of the tensor.

A zero-target fit on a prefix is not evidence about the low-rank read, and the 0.0001 gain does not
fire the pre-registered bar for that reason. Run 2 tests the read that was meant to be tested.

## Run 2: the corrected screen

| quantity | value |
| --- | ---: |
| 12-expert tune | 1.3492 b/B |
| 13-expert tune (run 2) | 1.3492 b/B |
| gain | 0.0000 b/B |
| low-rank EM weight | 0.0001 |
| ALS loss, 5 sweeps | 2.389, 1.326, 1.235, 1.204, 1.188 nats |
| cells | 8,000,000 over 6,505,677 contexts from the stream |

The loss now starts at 2.389 nats, the variance of the KN log-probability target, and falls to
1.188: the fit is real. The read still earns 0.0001 weight and the tune does not move. The
mechanistic reading is that the twelve expert reads already contain the low-rank read's signal:
the base is an exact count read with a backoff ladder, and the ALS is a smooth version of the same
conditional. A convex mixture has no use for the smooth copy when the exact read and its backoffs
are in the set.

The registered bar was the held-out product-form head with the low-rank candidate score gaining
0.02 b/B over the same head without it. The tune screen is the gate for that run, and it fired
negative: at d = 64, k = 3, 8M cells and 5 sweeps, the read changes neither the mixture nor its
weight. The standalone probe (`probe-low64.log`) is running to distinguish a worse smoother from
a strong read the mixture discards; it does not change the mixture decision, but it decides
whether a larger rank or more cells is worth a second screen.

## The standalone probe

`probe-low64.log`, same fit as run 2:

| quantity | value |
| --- | ---: |
| low-rank read, train | 11.3409 bits/token |
| low-rank read, val | 11.2221 bits/token |
| `E`, `V`, `b` RMS | 3.327, 2.302, 23.129 |
| probe row `(lse, logit[y], max, min)` | 3.8628, -3.3917, 2.2031, -23.1293 |

The full-vocabulary density is broken, and not by overfitting: the in-sample read is as bad as the
held-out one. The ALS fits `log p_KN(y | context)` on the observed cells, but it leaves the mass on
every unobserved successor unconstrained. The fitted logits then carry an excess normalizer of
about `e^3.7`, so the softmax assigns roughly 40 times too much total mass. The probe row shows it
directly: the true token's logit is -3.39, but the log-sum-exp is 3.86. This is a property of the
objective, not a code defect: least squares on the observed cells does not constrain the
complement. The mixture's 0.0001 weight is the correct response to a full-vocabulary expert with a
40x mass excess.

## The cut-feature test

The registered bar does not use the full-vocabulary density. On the cut `C(x)` the product form is

```text
r(y) = p0(y) exp(theta . f(x, y) + gamma * (u_x . V[y])) / Z_C
```

with `Z_C` over the cut only, so a per-context normalizer excess cancels in `Z_C` and only the
candidate ranking matters. `candidate_features` now carries the low-rank score as its fourteenth
feature (`FIT_D = 14`), computed once per position from the same causal window and one dot product
per candidate.

Two arms run on the box with the same binary:

| arm | log | feature 13 | expected |
| --- | --- | --- | --- |
| control | `fit-control14.log` | identically zero | reproduces the 13-feature 0.0118 |
| test | `fit-low14.log` | `u_x . V[y]` | clears control + 0.02 b/B |

The bar is the pre-registered one: the test arm must gain at least 0.02 b/B over the control on the
held-out score half. A positive result makes the low-rank score a count-native candidate feature
even though its full-vocabulary density is unusable. A negative result closes the low-rank geometry
for both compositions.

### Result

| arm | `theta[13]` | held-out gain |
| --- | ---: | ---: |
| control | 0.0 | 0.0512 +/- 0.0026 bits/token = 0.0118 +/- 0.0006 b/B |
| low-rank score | 0.0463 | 0.0534 +/- 0.0027 bits/token = 0.0124 +/- 0.0006 b/B |

The increment is 0.0022 bits/token = **0.0005 b/B**, 2.5% of the 0.02 b/B bar and under one
standard error of the run-to-run difference. The control reproduces the 13-feature head exactly
(`theta[13] = 0`, same 0.0118), so the comparison is same-solver. The head spends the feature by
shifting `theta[10]` from -0.143 to -0.094 and `theta[12]` from -0.431 to -0.424, not by finding a
new signal.

## What the low-rank line establishes

Both compositions fail at this build:

| composition | measurement | reading |
| --- | ---: | --- |
| full-vocabulary expert | 11.22 bits/token; weight 0.0001 | density unusable: complement free |
| cut feature | +0.0005 b/B (bar 0.02) | no information beyond the twelve reads |

The 1.188-nat ALS residual was a good regression on observed cells, and it is not contradicted by
these results: it measures a different object. The density fails because the softmax scores the
unobserved complement; the feature fails because the twelve experts already carry the conditional
information the geometry smooths. Neither failure is a code defect. The first run's zero target and
prefix sample were code defects; run 2 removed them, and the geometry still does not carry.

Not bounded by this receipt: a normalization-aware fit that constrains the complement, a rank-256
fit, or a pretrained output geometry (`V` fixed to a semantic embedding). Each changes the object
being measured. None is built.

## The decision

The count-native rank lever is measured-bounded at `d = 64`, `k = 3`, 8M cells. The exact count core
remains 1.3509 b/B; the per-token ceiling over the twelve reads is 1.1070; the target is 0.9. A 0.9
route therefore needs a read outside the count tensor, and the only measured one is the frozen
backbone at 0.769-0.838 b/B. The evolution that keeps the count central is the exact table plus a
static semantic view, composed by the product form, with the count as the authority on contexts it
has counted and the view on contexts it has not. The view has to be precomputed or distilled so
inference stays count-only; that scope decision is the next one, not a theorem.

## Run 2's limits

The ALS effective rank is `k · d = 192`, inside the range the bigram energy says carries 0.866 of
the count-weighted energy at rank 128 and crosses 0.90 at 256. The read is under-trained if at all:
the fifth sweep still moved the loss by 0.016 nats. The probe bounds the full-vocabulary density at
this rank and cell budget, not a rank-256 fit. It does not bound the cut ranking, because the
normalizer excess cancels in `Z_C`; that is the object the cut-feature test measures.

## The polar gauge arms

Three probe arms, same binary, same config, `--low-ns off|gauge|project`.

| arm | ALS loss, 5 sweeps | val bits/token | b/B | max abs `E`, `V` | probe `lse` |
| --- | --- | ---: | ---: | --- | ---: |
| off | 2.389, 1.326, 1.235, 1.204, 1.188 | 11.2221 | 2.596 | 3.33, 2.30 | 3.863 |
| gauge | 2.389, 1.336, 1.302, 1.342, 1.403 | 21.0480 | 4.869 | 5.91, 5.71 | 3.845 |
| project | 2.389, 1.379, 1.341, 1.385, 1.431 | 10.6005 | 2.452 | 1.84, 1.34 | 0.074 |

The gauge arm is not void, and the first receipt said it was. The first run called `rebalance`
before the gauge, the rerun calls it after. The printed scales recovered (234.2, 0.144 to 5.91,
5.71), but the ALS losses are the same to three decimals and the probe moves by 0.0012 bits:
21.0492 to 21.0480. `rebalance` is a scalar rescale of the pair, so both orderings compute the same
function and the extreme scale was cosmetic, not an f32 failure. The 21.05 is the gauge's real
effect.

The mechanism is a trajectory effect, which is the only place a function-preserving map can act.
`polar_gauge(true)` is exactly logit-preserving at the step it is applied: `E` absorbs
`P = (VᵀV)^{1/2}` and `V` becomes its polar factor, so `E Vᵀ` is unchanged (tested at `1e-5`).
The next position solve is not invariant. It solves `E` against `V`, whose rows are the design, and
the gauge whitens those rows to an orthonormal frame. The trajectory leaves the off
arm at sweep 1 and the objective rises to 1.403 from 1.188 instead of falling. Measured: the gauge
is worse than off on the objective it was supposed to leave alone, and its density is 4.87 b/B.
Condition numbers are 3.2 to 5.6, so this is not a conditioning accident.

The project arm is the useful one. Dropping the spectrum constrains `V` to
orthonormal columns, which caps every logit and fixes the normalizer: the probe's log-sum-exp falls
from 3.86 to 0.074, so the density is calibrated. It is calibrated and uninformative: the true
token's logit is -8.14, so on that row the density puts about `3·10⁻⁴` on the truth; the mean
is 10.60 bits/token (2.45 b/B). That is better than the unconstrained 11.22 by 0.62 bits/token
(0.144 b/B), and still far above the exact base's 5.84. The training loss is worse (1.431 vs
1.188), so the constraint trades fit for calibration.

Neither arm goes to the cut-feature test, and the reason is arithmetic, not budget. The cut
renormalizes over its candidate set, so the per-cell log-sum-exp cancels:
`softmax_c a·(logit_c - lse) = softmax_c a·logit_c`. The quantity project repairs is exactly the
quantity the cut cannot see. The quantity the cut does see is the observed-cell logit, and there
project is worse by 0.243 nats of training loss, with less spread across candidates (range 19.8 vs
25.3 on the probe row). The off fit's cut feature was worth 0.0005 b/B against a 0.02 bar. The
prediction before spending the run: the projected fit cannot clear it. The run is not spent.

The mechanism is the one the objective predicts. The ALS fits `log p_KN` on observed cells and
leaves the complement free, so the unconstrained `V` inflates the normalizer. The orthonormal
constraint bounds the logits and removes the inflation, but it also bounds the fit. A proper
softmax objective couples all outputs per cell and costs `V·k·d` per cell, about 7,000× the ALS
output solve; that is the 26-hours-per-epoch object. Neither arm is a usable density, and the
optimizer line is closed as a measured null: no polar mode beats the exact base, and none changes
the read the cut can see.
