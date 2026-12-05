# The phase cell: a negative at 200M, and what it rules out

`src/phase.rs` implements `PhaseCells`/`PhaseTable`/`PhaseFold`: tokens are folded onto an elliptic
lattice of `2^bits` phases per lag, `L` lags each with its own geometric period, and the read is a
bundle over those periodic coordinates. It was built as the elliptic face of the trichotomy — the
one the count tables do not occupy — and measured as one more member of the convex mixture.

Command (`ubuntu@139.99.223.161:~/Workspace/apeiron-nq-count`, 200M arm, vocab 33024):

```sh
B=target/release/examples/token_bank
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --phase-bits 12 --phase-lags 8 \
  --alpha 0.5 --sample 4 --threads 8
```

Falsifier stated before the run: `phase` must move the tune mix by ≥ 0.010 b/B, else dead.

| arm | tune b/B | note |
|---|---|---|
| 5 patterns, no phase | 1.4359 | |
| 6 patterns, no phase | 1.4353 | baseline |
| phase bits 12, lags 8 | **1.4316** | weight 0.023 |
| phase bits 14, lags 8 | 1.4317 | |
| phase bits 12, lags 4 / 16 | 1.4317 / 1.4317 | |
| phase shift 13 | 1.4316 | |
| `--phase-alpha` 0.5 … 400 | 1.4316 | weight pinned at 0.023 |

The gain exists but is −0.0037, below the stated 0.010, so the arm is **negative**. The invariance
across bit width, lag count, lattice shift and smoothing strength is the informative part: the
expert is not mis-sized or mis-aligned. Its sole bits are 2.61 at coverage 0.944 — sharp — yet the
mixture gives it 0.023. A sharp expert with no marginal mass is redundant, not weak: it quantizes
the same last-`L`-token context that the exact tables already condition on, so its errors are
already paid for by them.

## What this does not rule out

- A cell over a **different alphabet**: successor classes, suffixes of the token's bytes, part of
  speech, or a learned code — any alphabet not a function of the last `L` observed tokens. The
  negative is for a function of the same context, and only for that.
- Elliptic structure inside a **count table** rather than beside it (`position mod p` as part of the
  key, not as a separate expert).
- The kinesin step gate, whose commit decision is a function of two heads' disagreement rather than
  of a periodic coordinate.

## Consequence

The next mechanism must condition on something the last-`L` tokens do not determine. The 1.109B
diagnostic says where the bits are: doc-covered tokens read 4.38 bits, doc-novel tokens 8.13, and
the novel half is 55% of the total. Nothing keyed on the observed context can help a token whose
context is in the same doc — that half is already at 4.4. The open half is the one where the
document's own counts are bare.
