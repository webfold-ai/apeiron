# Chen–Goodman discounts: 1.5214 → 1.5125 base, 1.4661 → 1.4589 gated

`estimates` computed `D2 = 2·n2/(n2 + 2·n3)` and `D3 = 3·n3/(n3 + 2·n4)`, then clipped both to
0.9. Those are not the Chen–Goodman discounts, and the clip pinned `D2 = D3 = 0.9` on every level
of every run: `2026-11-29-pruned-order4-full.out:7` prints `[0.601, 0.9, 0.9]`, `[0.719, 0.9, 0.9]`,
`[0.732, 0.9, 0.9]`. The three-bucket read was running a one-parameter discount with the other two
buckets fixed.

The correct form is `Y = n1/(n1 + 2·n2)`, `D1 = 1 − 2·Y·n2/n1`, `D2 = 2 − 3·Y·n3/n2`,
`D3 = 3 − 4·Y·n4/n3`. `src/token_kn.rs::estimates` now computes it; the unit test
`discounts_match_chen_goodman` pins the formulas.

## Measured

| run | old | new | delta |
|---|---:|---:|---:|
| 200M, order 4 cut 12, base | 1.6152 | **1.6044** | −0.0108 |
| 1.109B, order 4 cut 12, base | 1.5214 | **1.5125** | −0.0089 |
| 1.109B, order 4 cut 12 + cache, gated | 1.4661 | **1.4589** | −0.0072 |

The 1.109B discounts are `[0.601, 1.080, 1.502]`, `[0.719, 1.120, 1.419]`, `[0.732, 1.136, 1.426]`.
Wall and peak are unchanged: `5:38.53`, `16,276,164 KiB = 15.52 GiB` (`/usr/bin/time -v`,
`~/data/tok/discount-full.out`). Fit 153.9 s, score 102.7 s, 248.6 candidates/token, coverage 0.668.

## Falsifiers

- 200M order 4 cut 12 base must beat 1.610; measured 1.6044.
- 1.109B order 4 cut 12 base must beat 1.515; measured 1.5125.
- `cargo test --lib discounts_match_chen_goodman`: the old formulas give `D2 = 1.0`, `D3 = 1.667`
  and fail the hand-computed check.

## Not covered

The base level now uses the continuation unigram (distinct left contexts per token), measured in
`2026-11-29-cont-unigram.md`; levels 1–3 still use raw occurrence counts and their discounts come
from the raw count histogram. Full MKN needs the continuation counts and re-derived discounts at
every level. `collapse_discounts` has no valid
measurement: with `D2, D3 > 1` it is a different model, not a fold of the same one.
