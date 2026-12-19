# The phase cell as a convex expert: null at four settings

The elliptic read is the one unbuilt face in the objective's build order. `src/phase.rs` implements
it as a sign bundle: token `w` is a 64-bit Rademacher vector `e(w)`, the last `L` tokens are summed
with a per-distance rotation `ρ`, and the cell is the sign pattern of `bits` dimensions. The read is
`p(w | cell) = (n(cell,w) + α·p0(w)) / (N(cell) + α)`, a convex average with the KN base.

Falsifier, stated before the run: **score ≤ 1.3995** at 200M (≥ 0.010 over the order-5 1.4095).

```sh
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 5 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 \
  --phase-bits B --phase-shift S --phase-lags L --phase-alpha 0.5
```

| bits | shift | lags | cells | table | sole b/B | coverage | weight | score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 13 | 4 | 4096 | 0.54 GB | 2.6082 | 0.944 | 0.0001 | 1.4095 |
| 14 | 13 | 8 | 16384 | 2.16 GB | 2.8565 | 0.834 | 0.0001 | 1.4095 |
| 12 | 0 | 4 | 4096 | 0.54 GB | 2.5899 | 0.950 | 0.0001 | 1.4095 |
| 10 | 13 | 8 | 1024 | 0.14 GB | 2.5676 | 0.979 | 0.0000 | 1.4095 |

Tune EM 1.4070 in every run, identical to the arm without the expert. Tokens 4,619,935; bytes
20.0 MB; RSS 9.72–11.71 GB; wall 53–59 s (the phase fold is 6.8–11.6 s).

## Why

The cell pools ~2^20 observations at 12 bits over a 33k vocabulary: the within-cell distribution has
~48k draws over tens of thousands of successors, so its entropy is ~11 bits/token, worse than the
unigram and far worse than the 6.9 bits/token the KN base reaches. A convex mixture only rewards a
member that is *sharp*; a high-entropy member can only dilute, and EM sends it to zero. The finer
cells are worse as a sole read (14 bits: 2.86 b/B) because within-cell counts are sparse and the
0.5·p0/N smoothing assigns near-zero mass to an unseen successor.

The rotation is not the failure: shift 0 (bag) and shift 13 are indistinguishable. The failure is
resolution: one sign-pattern cell cannot encode a successor distribution sharper than a unigram.

## What this does not rule out

- **The phase cell as a backoff level inside the KN recursion** rather than as a convex expert. The
  cell read at 10 bits is 2.57 b/B as a *sole* model; whether it beats the add-α unigram inside
  `p1` on the contexts where levels 1–4 miss is a different comparison, and the unigram is already
  the strongest single member. The cell would have to beat ~9–10 bits/token on those contexts.
- **Multiple cells per context** (one lattice per period), combined by a product of experts rather
  than a convex average. The convex geometry is the measured constraint here, not the phase key.
- **A cell-conditioned exact read**: `p(w | cell, u)` for the last token `u`, which restores the
  sharpness the pooled cell lacks. That is a bigram table keyed by cell × token, ~`cells · V` cells;
  at 10 bits and 151k ids it is 155M entries, 0.6 GB of `u32`, and the count would be one more fold.

## Artifacts

- `src/phase.rs`: `PhaseCells`, `PhaseTable`, `PhaseFold`, `fold_docs`; 4 unit tests.
- `examples/token_bank.rs`: `--phase-bits`, `--phase-shift`, `--phase-lags`, `--phase-alpha`; the
  expert is the 11th of 13 and prints `phase {bits}b sole {b/B}, coverage {c}`.
