# Pruned order 4 at 1.109B: 1.4661 b/B in 5:38, 15.5 GiB

Order 4's full-scale state did not fit because the 4-gram level needs about 20 GB with its exact
context histogram (arithmetic from the 200M exact run, not measured at 1.109B). A two-pass fit
that keeps only the 4-gram contexts observed at least 12 times fits the same corpus in
**15.5 GiB** and scores **1.4661 b/B**, 0.0383 better than order 3 with
the same cache. The base 4-gram read is **1.5214** against order 3's 1.5505; the cache adds 0.0553
on top.

Grades: the bits, times and resident sizes are `measured` on
`2026-11-29-pruned-order4-full.out` and `2026-11-29-pruned-order4-200m*.out`; the fit's equivalence
to an exact read that stops at a zero total is `tested` by
`a_pruned_fit_matches_the_exact_fit_when_every_context_survives` and
`a_pruned_fit_drops_the_singleton_deepest_context` (23 `token_kn` tests).

## Mechanism

`TokenKn::fit_pruned_parallel` walks the stream twice.

1. **Context totals.** For every complete deepest-level context (three tokens at order 4), count
   its observations into one 12-byte-slot table per shard. At 1.109B tokens that is 226.5M
   trigram contexts, 3.1 GB, 35.4 s on 8 threads.
2. **Filter and fold.** Keep the contexts with total ≥ `deep_min_total` in a pre-sized membership
   table, then fold every level as the exact fit does, skipping a deepest entry whose context did
   not survive. Levels below the deepest are untouched.

The read does not change. A dropped context has no `ContextStat`, and `read_view` stops at
`total < min_total` with `min_total = 1`; a zero total is the same stop. The only non-exact
quantity is the deepest level's discount, which is estimated from the retained pairs rather than
every pair.

The first implementation let each filter table grow by doubling from 16 slots. At 200M tokens that
spent minutes in one core rehashing at 7/8 load; counting the survivors first and allocating each
filter once took the same phase to 0.4–1.6 s.

## Measured at 200M tokens

`--heads 2 --bits 12 --sample 4 --threads 8`, fit `train800.tok` (199.7M tokens), score `val40`.

| arm | b/B | fit | RSS |
|---|---:|---:|---:|
| order 3 | 1.6215 | 12.7 s | 2.69 GB |
| order 4 exact | 1.6105 | 25.3 s | 9.31 GB |
| order 4, deep cut 2 | 1.6160 | 30.3 s | 4.97 GB |
| order 4, deep cut 3 | 1.6147 | 27.6 s | 4.33 GB |
| order 4, deep cut 4 | 1.6147 | 27.6 s | 4.01 GB |
| order 4, deep cut 6 | 1.6149 | 27.3 s | — |
| order 4, deep cut 8 | 1.6150 | 25.3 s | — |
| order 4, deep cut 12 | 1.6152 | 24.2 s | — |

The pruned fit keeps 62% of the exact order-4 gain at cut 3 (0.0068 of 0.0110) for 47% of its
memory, and the score is flat from cut 3 to cut 12: the dropped contexts carry few observations.

## Choosing the cut at 1.109B

`token_bank deepcuts` counts the deepest level's context totals without building any pair table
(`2026-11-29-deepcuts.out`):

| cut | contexts | observations |
|---:|---:|---:|
| 2 | 72.9M | 950.8M |
| 3 | 42.9M | 890.7M |
| 4 | 30.7M | 853.9M |
| 6 | 19.6M | 805.6M |
| 8 | 14.5M | 772.7M |
| 12 | 9.6M | 727.0M |

The pair table is sized from the retained contexts' mean total and the measured
pairs-per-observation ratio: 0.52, 0.48, 0.46, 0.435 and 0.417 at means 8.7, 14.2, 19.3, 28.8 and
37.7. The ratio falls more slowly than `1/sqrt(mean)`, so the law floors at 0.40 and applies 1.1,
which over-sizes above mean 20 (the safe direction). At cut 12 the table was allocated for 320M
pairs and the exact count came out at 231.2M, so the second walk never rehashed.

Cut 12 was chosen for headroom: 9.6M contexts and 231.2M pairs, 3.2 GB of pairs and 0.42 GB of
histogram, against 42.9M contexts and ~390M pairs at cut 3 (5.4 GB + 1.7 GB). The 200M ladder
puts cut 12 within 0.0005 b/B of cut 3.

## Measured at 1.109B tokens

`train.tok` 4.44 GB / 1,109,029,017 tokens, val `val40.tok`. Machine: OVH Cloud,
AMD EPYC-Milan, 8 vCPU, 30 GB, `agent-guard` cap 16 GiB; times are wall clock, RSS is
`/usr/bin/time -v` maximum resident.

| arm | b/B | KN fit | probe | RSS |
|---|---:|---:|---:|---:|
| order 3 + cache 1024 | 1.5044 | 69.4 s | 3:45.21 | 11.44 GB |
| order 4 cut 12 + cache 1024 | **1.4661** | 155.5–159.5 s | **5:38.13** (3 runs) | 16.27 GB |

The 4-gram base scores 1.5214 (order 3: 1.5505); the cache gate adds 0.0553 (order 3: 0.0461),
with λ `-0.067 -0.036 0.222` (order 3: `-0.068 -0.032 0.167`) and the same 0.668 coverage and 248.6
candidates/token. The score pass takes 99.1 s against 76.9 s, because the base read now looks up
four levels per candidate.

The three runs are 5:39.71, 5:37.83 and 5:36.84: mean **5:38.13**, sample standard deviation
1.46 s, range 2.87 s (0.85% of the mean). Peak RSS is 16.275 GB in all three. The KN fit is 159.5 s
on the first run and 155.5 s on the next two; the difference is the page cache, not a code change.

Peak RSS is 16.27 GB (15.5 GiB) against the 16 GiB `MemoryMax`; every run completed with about
0.5 GiB of headroom. The first full attempt at cut 6 was OOM-killed when its pair table grew past
the extrapolated estimate; the measured ratio and the deeper cut are what make the arm fit.

## What this does and does not change

- The full corpus probe is now 5:38, still under the 30-minute budget, and the fit alone is 3:22.
  A true 12 GB text corpus is about 2.7× the tokens: the same two walks scale to ~7 minutes and
  the whole probe to ~15, but the token stream cannot be held as 12 GB of `u32` under a 16 GiB
  cap, so that run needs a streamed reader. It is not measured.
- 0.7185 remains 0.75 b/B away. This is a count model on 8 vCPU; the measured count ceiling of
  ~1.15–1.40 still stands, and 0.7–0.9 is not in that class.
- The exact 4-gram level at 1.109B stays out of reach: its histogram alone is about 6.7 GB over
  226.5M contexts, and the exact pair table is an estimated 445M entries.

## Artifacts

- `2026-11-29-pruned-order4-full.out`, `-full-2.out`, `-full-3.out`: the three 1.4661 runs,
  base 1.5214, λ, RSS, time.
- `2026-11-29-pruned-order4-200m.out`: cuts 2, 3, 4.
- `2026-11-29-pruned-order4-200m-cut68.out`: cuts 6, 8 and the 200M deepcuts.
- `2026-11-29-deepcuts.out`: order 3 at 200M and 1.109B, order 4 at 1.109B.
- `src/token_kn.rs`: `fit_pruned_parallel`, `deepest_context_cuts`, `deep_pair_ratio`.
- ClimbMix shards `00000..00018` train and `00019` val, CC-BY-NC-4.0.
