# The kinesin commit gate: negative, bounded by the base on novel tokens

The step model has two heads and a commit gate: head F reads the suffix (the KN ladder, `p0`),
head R reads the prefix, and the step commits the convex mixture unless the two heads disagree by
more than a threshold, where it stalls toward the base by `blend`. The operator is a conditional
convex combination of two proper distributions (`(1-b)·mix + b·p0`), so the read stays total and no
mass is hidden.

The falsifier, stated before the runs: **score ≤ 1.4193** at 200M (a gain ≥ 0.005 over 1.4243).

```sh
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --stall fit
```

Control, same binary and flags without `--stall`: **1.4243** (tune 1.4224), wall 30.8 s, RSS
3,597,512 KiB. Command `--stall fit` fits the threshold and blend on the tune half only, over a
grid of loads × 4 blends.

## Three loads

| load | what it measures | result |
|---|---|---|
| `log₂(p_doc / p_base)` clamped to ±8 | document unigram against the base | no gate beats tune 1.4224; score 1.4243 |
| the same, unclamped, absolute threshold grid | removes the clamp and the quantile grid | no gate beats tune 1.4224; score 1.4243 |
| fraction of the last 8 tokens the document had seen | causal doc phase | tune 1.4224 → 1.4223, score 1.4242, 9.4% of tokens stall, blend 0.25 |

The best fitted gate is **1.4242**, a 0.0001 move inside the 0.001 run-to-run spread. Negative.

A forced gate at `load < −1, blend 1` (intended to select doc-novel tokens) fires on **76.8%** of
tokens and scores **1.5200**. The ratio `p_doc / p0` is dominated by the *conditional* `p0`: a
document unigram of `10⁻³` against a peaked 4-gram read of `10⁻¹` is negative even for tokens the
document has already seen. The load does not measure novelty, and the seen-rate that does is too
coarse to separate the mixture's good and bad regions.

## The bound is measured

On the score half the mixture loses to the base exactly on doc-novel tokens:

| tokens | base | mix |
|---|---:|---:|
| doc-covered 2,736,778 | 5.9412 | **4.5460** |
| novel 1,883,157 | **8.3984** | 8.5108 |

Routing every novel token to the base and leaving the covered tokens on the mixture would score
**1.4128** (217k bits removed of 28.47M). So even an oracle gate of this family gains 0.0109, and a
causal gate must identify the novel tokens without touching the covered ones. The 8-token rate
selects 9.4% of tokens at blend 0.25 and moves 0.0001.

**The mixture's novel-token loss is real but is not reachable by switching between the two existing
heads**: the base is not better on novel tokens because it is right, only because the mixture's doc
experts over-commit there, and the gate that would fix it needs the current token's novelty, which
is not available before the read.

## What this does not rule out

- A gate keyed on the **context** rather than the token (`view.depth_max`, the doc orders' total):
  the earlier per-bucket gate tested the load buckets and the KN depth, both flat
  (`2026-11-29-gate-negative.md`).
- A **longer or weighted** phase window, or a per-document position phase; 8 tokens and a uniform
  rate are one choice.
- A gate whose stall target is not the base but a **third head** that beats the base on novel
  tokens. The bound above is the reason the next mechanism must be a shared read, not a switch.

## Artifacts

- `examples/token_bank.rs`: `--stall`, `stall_gate`, `fit_stall`, the `seen_rate` ring.
- Runs are the four commands above; each prints tune, score, the documented split and RSS.
