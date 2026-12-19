# Gating the mixture weights: three signals, all flat

The convex mixture has one weight vector over 12 experts. The diagnostic says the mixture helps
doc-covered tokens by 1.2 bits and *hurts* doc-novel tokens by 0.10, so a per-context weight vector
is the obvious fix: the doc experts should carry the covered half and fall silent on the novel half.
`--buckets N --bucket <mode>` fits one weight vector per bucket by EM on the tune half and scores
the other half.

Falsifier stated before the runs: `≤ 1.4193` at 200M (a 0.005 gain from 1.4243).

```sh
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --buckets N --bucket <mode> --alpha 0.5 --sample 4 --threads 8
```

| signal | buckets | score b/B | Δ |
|---|---|---|---|
| none (control) | 1 | 1.4243 | — |
| tables with mass | 4, 6 | 1.4224 | −0.0019 |
| KN successor count | 4, 6 | 1.4224 | −0.0019 |
| KN match depth | 2 | 1.4240 | −0.0003 |
| KN match depth | 5 | 1.4240 | −0.0003 |

**Negative**: the best is −0.0019, below the 0.005 falsifier, and two of the four signals are
within 0.0003 of the control.

## The count bucket was degenerate, which is part of the result

`--kn-deep-min-total 12` prunes every context with fewer than 12 successors, so a matched context's
successor total is always ≥ 12 and `depth_bucket` returns only 0 or 5. Buckets 1–2 were unreachable
and the fitted weights for them stayed at the global initialisation (visible in the run output as
three identical weight vectors). The machine-checkable statement: with this pruning threshold, a
count bucket is a binary match indicator, not a count.

The depth bucket is not degenerate (`depth_max ∈ {0,1,2,3,4}`), and it is also flat. Bucket 1–2 and
4 again kept the global weights, i.e. EM on those buckets either had too few rows or raised its own
tune bits and fell back; only the bucket with the most tokens moved, by 0.0003.

## What this does not rule out

- A **continuous** per-token gate rather than a bucket: `w = σ(a + b·s)` with `s` a per-token
  statistic, fitted on the tune half. The bucket version is a step function of the same idea; it
  loses if the statistic is informative only within a bucket.
- A gate on the base read's **entropy** or candidate count, which is known before the token is read
  but is not available in the current pass (it needs the candidate distribution, not just `p(y)`).
- Gating **one expert** rather than the whole vector, e.g. a doc-expert weight that decays with the
  doc's own novelty rate.
- A gate on the two heads' disagreement — the kinesin step model — which is the continuous version
  of this and is still unbuilt.

## Consequence

The mixture's error is not where the weights are wrong for a class of contexts. It is that the
experts themselves are wrong on the novel half: all 12 read the same last-`L` tokens or the same
document, and a first-occurrence token has no evidence in either. That is why the next build is a
read over a different coordinate system, not another weight.
