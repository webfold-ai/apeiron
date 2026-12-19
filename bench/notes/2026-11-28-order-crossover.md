# The order ladder crosses: order 4 wins above ~100M tokens

Higher orders lose at small data because each stored context spends backoff mass on a context seen
too few times to estimate. The crossover is measurable, and it is low.

## Measured

151,646-token Qwen3 BPE, val = shard `00019` score half (4.62M tokens, 20.0 MB). Sharded fit, 8
threads, `--heads 2 --bits 12 --sample 4`.

| fit tokens | order 3 b/B | order 4 b/B | Δ (4 − 3) | order-4 RSS |
|---:|---:|---:|---:|---:|
| 49.9M | 1.6984 | 1.6997 | +0.0013 | 3.6 GB |
| 99.9M | 1.6580 | 1.6542 | **−0.0038** | 6.7 GB |
| 199.7M | 1.6215 | 1.6105 | **−0.0110** | 12.3 GB |
| 1,109.0M | 1.5505 | — | — | — |

The advantage of order 4 roughly triples per doubling of the fit. Extrapolating the three points
(Δ ≈ −0.0013, −0.0038, −0.0110) to 1.109B tokens gives −0.03 to −0.05, which would put order 4 at
**1.50–1.52** before the cache and **~1.46–1.48** with the measured wide-cache gain. This is an extrapolation, not a
measurement, and it is the one remaining count lever with a double-digit-millibyte payoff.

## Why it does not run at full scale

Order 4 at 199.7M tokens already holds `[31060, 11569684, 63892717, 125477301]` entries and 12.3 GB.
The next order costs about 61 B per entry in the current layout: a Swiss-table slot for the key and
count, plus a second table per level for the context's `n1, n2, n3, total`. At 1.109B tokens the
quadrigram level alone is ~600M entries, so the same layout needs ~35–50 GB against a 16 GiB cap.

The two doubles that would fit it:

1. **Drop the per-context stat tables.** The counts need a single discount `D` and the backoff mass
   `D·N_succ`, where `N_succ` is the number of distinct successors — the arena length, not a
   histogram. Measured: three discounts and one discount are identical at 1.109B tokens (1.5505
   both), so the three-discount machinery is buying nothing at this scale. This removes ~37% of the
   state.
2. **Store each context's successors contiguously** (`ctx → (offset, len)`, then `(succ, count)`
   pairs). Keys then appear once per context, not once per (context, successor), which takes the
   quadrigram level from 61 B to ~14 B per entry and the full order-4 stack to ~8 GB.

Neither is built. Order 4 did reach 1.109B by a third route instead: a two-pass fit that keeps only
the 4-gram contexts with total ≥ 12 (9.6M of 226.5M contexts, 727M of 890.7M observations) and
folds the retained pairs. It measures **1.5214** base and **1.4661** with the wide cache in
5:39.71 at 16.27 GB (`2026-11-29-pruned-order4.md`). The extrapolation above was right about the
size of the gain.

## Artifacts

- `bench/notes/2026-11-28-order-sweep.out`: the six points, each with its `/usr/bin/time -v` RSS.
- `bench/notes/2026-11-28-sharded-fit.md`: the fit speed and the exactness check.

## What this does not cover

- Order 5 and above; the same layout question at a larger multiplier.
- The extrapolated full-scale gain, which is a fit to three points.
- A compact layout's effect on fit time; the fit is one pass per level either way.
- ClimbMix is CC-BY-NC-4.0.
