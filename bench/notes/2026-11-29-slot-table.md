# The 4.5-byte slot is dead; 9 bytes is exact and costs 25%

Step 0.5, first measurement. The goal's 4.5 B/slot design was a 4-byte key, a 4-bit count and an
overflow map for counts ≥ 15. Built and run at 200M, it is invalid, and the reason is structural.

## What the 4-byte key did

For `Keying::Packed` the key is `context·V + successor` with the context in the **high** bits. The
table addressed by `key as u32`, so a trigram key kept only the last context token and the
successor. Every context ending in the same token merged. The denominator did not merge: the read
uses `stat.total` for the true context (`src/token_kn.rs`, `read_view`). Numerator pooled,
denominator exact, so the read is not a distribution.

Evidence at 200M (`train800.tok`):

| quantity | 12 B/slot (recorded) | 4.5 B/slot (this run) |
|---|---:|---:|
| trigram entries | 63,892,717 | 23,874,359 |
| 4-gram entries | 39,067,548 | 18,647,719 |
| tune EM | 1.4160 | 0.1569 |
| score | 1.4182 | 0.1499, with `kn base inf` |

`0.1499` is an average of unnormalized scores, not a code length. The run also printed
`kn base = inf`: some observed token had `p = 0` over 4.62M score tokens.

## The exact table

Full 64-bit key, 1-byte count, `overflow` only for counts ≥ 255. At 200M:

```text
kn tables: [1082873, 171242712, 745301110, 449358328] bytes
live pairs: [31060, 11569684, 63892717, 39067548]
kn order 4 ... 46.0s
tune: em 1.4160 b/B
  kn base     1.5956
  convex mix  1.4182
rss 3136280 KiB wall 54.77 s
```

The score is identical to the 12 B/slot arm to four decimals, as it must be: the counts and the
read are unchanged. Table bytes total **1.366 GB** against ~1.82 GB for 12 B/slot, and RSS falls
from 3,602,504 to 3,136,280 KiB (−466 MB, −13%).

Per **live pair** the saving is 25%, not 2.7×: the table holds 8/7 of the live entries at the 7/8
load factor, so a slot costs `9/0.875 = 10.29` B/pair against `12/0.875 = 13.71`. The 4.5 B/slot
number was per slot at 100% occupancy, which the table never reaches.

## What this establishes and what it does not

- **Establishes**: the exact count table can shrink from 12 to 9 B/slot with byte-identical
  counts. This is the memory floor for a flat `(key, count)` table at order 4.
- **Does not establish** the goal's 4.5 B/slot. That needs either a row layout (the context key
  once per row, then 2-byte successors and 1-byte counts, ~3–4 B/pair) or a *pooled* context hash
  whose totals are pooled with the counts, priced by `2026-11-29-coarsening-loss.md`.
- **Does not rule out** a 48-bit key: dropping the oldest context token is a coarsening, not a
  corruption, but it must be scored against the ≤0.005 b/B bar. At 200M it would cost 3 B/slot
  (7 B/slot total); the KL bound is the pre-run gate.
- The 1.109B transfer is measured in `2026-11-29-1b-9bpair.md`: 1.3518 exactly, 222 s, 11.40 GiB
  RSS (1.78 GiB below the 12 B/slot arm), 5.87 GB of tables.

## Guards added

`a_count_table_keeps_keys_that_share_the_low_word` inserts two keys equal in the low 32 bits and
reads both back after growth; `a_count_past_the_byte_saturation_stays_exact` counts one key 1000
times; `the_histogram_buckets_counts_exactly_to_four` checks that count 4 lands in `n4` and count 5
in no bucket. The score path now prints `INVALID` when `p_base = 0`, `mix = 0`, any expert read is
outside `[0, 1]`, or `mix > 1`.
