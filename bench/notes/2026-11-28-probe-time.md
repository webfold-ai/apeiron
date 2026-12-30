# The 1.109B probe runs in 4:01 at 1.5044 b/B

The full ClimbMix probe fit and scored 1.109B tokens in **4:01.28** wall clock at **1.5044 b/B**,
unchanged from the 7:06.72 run that carried the two reference passes. Those passes are now behind
`--audit` and the tune sample runs on eight workers; no model constant, discount or weight moved.
The objective's "< 30 min" has 7.5× headroom at this corpus.

Grades: the times and bits are `measured` on `2026-11-28-probe-time.out`; the equality of the gate
is `measured` by the identical λ and score; the candidate-truncation negative is `measured` on
`2026-11-28-cache-min-count.out`.

## Where the time went

The 7:06.72 run is the control: it carried the KN base and the tune-half holdout but not the two
diagnostic tune passes. The lean column drops the reference passes as well.

| phase | 7:06.72 run | 4:01.28 run |
|---|---:|---:|
| bank fit (2 threads) | 44.8 s | 45.6 s |
| KN-3 fit (8 shards) | 89.2 s | 84.9 s |
| KN base score (report half) | 64.1 s | audit only |
| tune sample (578,830 tokens) | 64.6 s | **9.8 s** |
| gate fit, 8 iterations | 15.4 s | 15.5 s |
| tune-half holdout score | 61.6 s | audit only |
| report-half score (4.62M tokens) | 76.9 s | 77.5 s |
| **wall clock** | **7:06.72** | **4:01.28** |

The equal-weight tune diagnosis costs 125.1 s on top of the 7:06.72 run; run with `--audit`, the
whole protocol is about 10 minutes.

Peak RSS 12.96 → 13.24 GB: the tune walk now runs on eight workers, each with its own `DocCache`
and hit buffer, which adds about 280 MB.

## The three changes

1. `--audit` gates the passes that only report a diagnostic: the λ = 0 tune score, the equal-weight
   tune score, the KN-alone base score, and the tune-half holdout. None of them feeds the fit or
   the reported number. The equal-weight pass alone cost 125 s because it builds a lift row per
   candidate at every token.
2. The tune sample is partitioned across `--threads` workers. The stride is global over the tune
   stream, so each worker starts at the global index of its first range; the sampled set is then
   identical to the sequential walk, the parts are concatenated in stream order, and λ is
   bit-identical (`-0.068 -0.032 0.167`, 578,830 samples, 15.5 s).
3. A per-run diagnostic, `candidates/token`, is accumulated in `Stats` so the read's support size
   is visible next to the time.

## Candidate truncation is red

The 248.6 candidates per token are the scored read's whole cost: each needs a base probability, and
the base is a 3-level Kneser–Ney read. Dropping cache candidates below a window count shrinks the
set and the time, and costs more than it saves on the 199.7M-token corpus:

| cache min count | b/B | candidates/token | score pass |
|---:|---:|---:|---:|
| 1 (all) | **1.5731** | 246.2 | 55.0 s |
| 2 | 1.5882 | 107.4 | 35.4 s |
| 3 | 1.5955 | 72.4 | 29.5 s |
| 4 | 1.6004 | 57.0 | 26.6 s |
| 8 | 1.6097 | 34.8 | 22.6 s |

KN-3 alone is 1.6105. Truncating at 2 removes 56% of candidates for **+0.0151 b/B**, three times
the entire window gain from 256 to 1024. The tail is not noise: the cache head's denominator is the
mass of its own candidate set, and the singletons are most of that mass. A rule that keeps bank
hits is already in place; the loss is the cache's own evidence, not a bookkeeping artifact.

The flag stays as `--cache-min-count` with default 1 so the negative is reproducible.

## What it does not cover

- 12 GB of text (≈2.7B tokens) is not measured. At 1.109B the tables plus stream peak at 13.2 GB.
  The order-3 count map alone is 8.7 GB at 1.109B; 2.7B tokens does not fit the 16 GiB cap in this
  layout. A compact pair table (8 B/slot against 17) is the prerequisite, not a speed measurement.
- The score passes are memory-latency bound: 4.62M tokens × 248.6 candidates × 3 levels ≈ 3.4e9
  random probes in 77.5 s on 8 vCPU. Halving the probe count or the table footprint is the next
  time lever; neither is in this unit.
- The 0.72 tier remains outside the 8-vCPU compute budget, as recorded in
  `2026-11-28-count-ceiling.md`.

## Artifacts

- `bench/notes/2026-11-28-probe-time.out`: the 4:01.28 run, phases, λ and peak RSS.
- `bench/notes/2026-11-28-cache-min-count.out`: the KN control and the five truncation arms.
- `examples/token_bank.rs`: `--audit`, `--cache-min-count`, the parallel tune walk, `cands`.
- ClimbMix shards `00000..00018` train and `00019` val, CC-BY-NC-4.0.
