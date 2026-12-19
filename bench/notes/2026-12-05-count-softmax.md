# The context-conditioned member is measured and the mixture does not read it

Question: `CountSoftmax` is the only member in the tree whose mixing proportions are a function of the
context rather than of a table row. `fit_factors` fitted it behind `--soft` and then returned only
`LowRank`, so it had never been scored. Does it clear the 0.005 b/B bar as the thirteenth expert?

Answer: **no.** It is now reachable, fitted and scored: sole 2.4473 b/B, and it *does* lower the
per-token oracle by 0.0106 b/B, but the convex EM assigns it weight **0.0000** and the realized
mixture is bit-identical to the twelve-expert read at 1.3518.

Date: 2026-12-05. Grade: `measured`. Host: the OVH box (Sydney, 8 vCPU EPYC Milan). Logs:
`bench/runs/bank/2026-12-05-softmax/s2-soft32.log` (4 EM iterations) and `s3-soft32-40iter.log`
(40). Base flags are the `BASE` block of `2026-12-05-tournament/README.md`; both arms add
`--count-softmax --soft-d 32 --soft-cells 4000000`.

## Result

| arm | cells | EM iters | train nats | sole b/B | wins | oracle b/B | EM weight | mixture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base, 12 experts | — | — | — | — | 2,193,921 | 1.1070 | — | 1.3518 |
| s2 `--soft-iters 4` | 4.0M | 4 | 22.308 | 2.5234 | 158,074 | 1.1000 | 0.0000 | 1.3518 |
| s3 `--soft-iters 40` | 4.0M | 40 | 20.271 | 2.4473 | 247,611 | **1.0964** | 0.0000 | 1.3518 |

Fit: 4,000,000 cells over 2,988,910 contexts, 19,562,336 parameters, 78.2 MB, 57.2 s to enumerate,
45.8 s for 40 EM iterations. Score wall 15.3 s. The cell enumeration walks the fit shard because the
order-4 fold is hashed at an 18-bit symbol and cannot decode its keys (`646ff268`).

## Findings

1. **It is real information in the best case.** 4 -> 40 EM iterations take it from 2.5234 to 2.4473
   b/B and its max-expert wins from 158,074 to 247,611 tokens, and the thirteen-expert oracle falls
   1.1070 -> 1.0964, **-0.0106 b/B of new best case**. That is 4.4x the a6 oracle move and the
   second-largest oracle movement measured on this stack.
2. **The mixture refuses it, and the reason is calibration, not reach.** EM weight 0.0000. A rank-32
   mixture of multinomials cannot carry a 151,646-way conditional: 2.4473 b/B against the base read's
   1.5080. A convex weight above zero pulls the read toward it on *every* token, and the 5.4% where it
   is the best expert do not pay for the other 94.6%. This is the mechanism a6 predicted (oracle moves,
   realized does not) now reproduced by a member whose weights are context functions, which was the
   hypothesis the arm was built to test.
3. **More iterations do not change the sign.** The loss runs 45.8 -> 20.27 nats over 40 iterations
   and the tail is 0.016 per iteration; the read improves 0.076 b/B, a decade of scale away from the
   1.4 it would need to earn weight. The defect is capacity per parameter (19.6M parameters over 4M
   cells drawn from 226.5M distinct order-3 pairs), not the iteration count.
4. **The 0.005 bar is not met on the realized read**: 0.0000 against 0.005. On the oracle read the
   move is 2.1x the bar, which is exactly why the bar is stated on the realized read.

## What this settles and what it does not

Settled: the wiring question (`--count-softmax` opens the slot; the operator's read is `O(k d)` and
its two paths agree, `the_row_and_the_point_read_agree`), and the hypothesis that a context-conditioned
*mixture proportion* is what the convex mixer is missing. It is not.

Not settled, and each is a different experiment:

- **Rank.** `d = 32` at 4M cells. `d = 128` at 16M cells is 4x the parameters and ~4x the EM wall; it
  is the only variant that could plausibly reach the base read's own quality, and on this evidence it
  would still have to beat 1.5080 to earn weight.
- **`eps` and the unigram mix.** `--soft-eps 0.05`, `--soft-smooth 1e-3`, both defaults; neither swept.
- **The cut.** The operator is a generative read over the whole vocabulary. The reranker in section
  12.2 of `2026-12-05-count-architecture.md` is the same idea with weights that depend on the
  candidate, and it is the only construction in the note that can pass the oracle bound at all. This
  arm is not evidence about it: a candidate-conditioned weight is not a context-conditioned one.
- **Any GOAL.md row.** No product number moves.

## Command

```sh
BASE=(convex --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle)
./target/release/examples/token_bank "${BASE[@]}" \
  --count-softmax --soft-d 32 --soft-cells 4000000 --soft-iters 40 --soft-budget 900
```
