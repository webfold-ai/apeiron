# Two learners on the twelve-expert count mixture

Question: the realized mixture is 1.3518 b/B and the per-token best of the same twelve experts is
1.1070 b/B. Which of two mechanisms collects more of that 0.2449 gap?

- **per-context split** — `--kn-local κ` replaces the frozen per-level Chen–Goodman discounts with a
  blend of the context's own count-of-counts and the level estimate, `m/(m+κ)`.
- **contextual gate** — `--token-gate` fits a 22-feature multinomial-logistic gate over the experts
  on causal prefix features (depth, document load, decay mass, orders present, seen rate, position),
  initialised at the EM weights.
- **more folds** — the same gate over 16 experts instead of 12.

Grade: `measured`. Host: the OVH box (Sydney, 8 vCPU EPYC Milan), the only host with the fit shard
and val shard. Binary built from this tree; the box copy is content-identical to it.

## Table

| arm | change | experts | b/B | own oracle | covered bits/token | novel bits/token |
| --- | --- | --- | --- | --- | --- | --- |
| base | none (`cut4-count-231m.log`) | 12 | 1.3518 | 1.1070 | 4.4037 | 7.9510 |
| a1 | `--kn-local 1` | 12 | 1.3526 | — | 4.4120 | 7.9473 |
| a2 | `--kn-local 4` | 12 | 1.3520 | — | 4.4102 | 7.9437 |
| a3 | `--kn-local 16` | 12 | 1.3518 | — | 4.4091 | 7.9426 |
| a4 | `--token-gate` | 12 | **1.3494** | 1.1070 | 4.3866 | 7.9508 |
| a5 | `--token-gate --bucket kn --buckets 8` | 12 | 1.3494 | 1.1070 | 4.3866 | 7.9508 |
| a6 | 4 decays, 4 depth experts, `--token-gate` | 16 | **1.3493** | 1.0913 | 4.3878 | 7.9473 |

Determinism: `cut4-count-231m-repro.log` is bit-identical to `cut4-count-231m.log` on identical
flags, so the spread is zero there and 1.3518 → 1.3494 is a real move. The a4 → a6 difference of
0.0001 is at the print resolution of the score line.

## Findings

1. **The per-context split is refuted at this scale.** Every finite κ is worse than the frozen
   discount and the sequence is monotone in κ: 1.3526, 1.3520, 1.3518 for κ = 1, 4, 16. The base
   read moves the same way, 1.5112 / 1.5105 / 1.5100 against 1.5080. A context holds a few dozen
   successors, and `n1/(n1+2n2)` over a few dozen counts is not an estimate; the level-wide
   count-of-counts is. The interpolation is correct (`pLevel_normalizes` holds at any discount) and
   the estimator is the defect.
2. **The gate is the only win, and it is 1% of the available gap.** 1.3518 → 1.3494, −0.0024 of the
   0.2449. Its entire gain is on the covered slice, 4.4037 → 4.3866 bits/token (−0.0171), i.e.
   −0.0023 b/B; the novel slice moves 7.9510 → 7.9508, nothing at print resolution.
3. **More folds buy new headroom that the gate cannot collect.** Four extra experts (two decay
   scales, two depth experts) lower the arm's own per-token oracle 1.1070 → 1.0913, −0.0157 b/B of
   new best case, while the realized mixture gains 0.0001. The distance to the arm's own oracle
   widens 0.2425 → 0.2579. Capacity is not the constraint; credit assignment is.
4. **The bucket gate is dead code under the token gate.** `--bucket kn --buckets 8` reproduces a4 to
   every printed digit because `convex_pass` reads
   `match gate { Some(gate) => gate.weights(&feature, &mut token_w), None => weights[bucket] }`
   (`examples/token_bank/mixture.rs:310`). The two gates are exclusive by construction, so a bucketed
   route on top of the fitted gate was not measured here.
5. **Neither mechanism approaches the target.** Best arm 1.3493 against 0.9: a 0.4493 cut needed,
   0.0025 obtained, 180× short. Against 0.7 the factor is 260×.

The gate's own ceiling line states the wall in the tool's words: `the limit of any per-token
weighting over the current experts` — 1.1070 for twelve experts, and the mixture sits 0.2425 above
it, 18.0% of all bits. Both arms here are reweightings, so both are bounded by that number.

## Command

```sh
BASE=(convex --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle)
~/bin/adg run -- ./target/release/examples/token_bank "${BASE[@]}" <arm flags>
```

`driver.log` is empty and the driver script was not kept: each `a*.log` opens with its own arm
header and closes with `convex wall <t>s` and `=== exit <status>`. No log carries RSS. The mamba3 arm
is `c1-mamba3.log`.

## What this does not cover

- **Hundreds of folds.** a6 is 16 experts, the largest set with a cheap refit. The claim that a
  wide sparse quorum captures what a dense gate over 16 does not is untested; the trend from 12 to
  16 (oracle −0.0157, realized +0.0001) is the only evidence, and it points the wrong way.
- **A sparse route.** No arm routes to a percentile of folds with a hard floor; the fitted gate is
  dense and reads all 22 features for every expert.
- **A learned term.** Every expert here is a fixed-kernel count read. No arm adds a trained feature
  map, value projection or erase rule, so no arm escapes the per-token oracle bound.
- **The count-attention expert.** It is in the tree (`--count-attn`) and in no arm here.
- **Any GOAL.md row.** This is a receipt for the count-model research line at 0.9–0.7 b/B, not a
  Q1/Q2/T1 result; it changes no product number.
