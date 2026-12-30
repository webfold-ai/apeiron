# Compact counts: 12-byte slots, identical bits, 0.9–2 GB less

The count store was `FreqMap<u64, i64>`: 17 bytes per slot (8 key + 8 value + 1 control) at a
power-of-two slot count. Replacing it with two parallel arrays — `Vec<u64>` keys and `Vec<u32>`
counts, 12 bytes per slot, any slot count — leaves every measured bit identical and cuts the
state. At 1.109B tokens the full probe is **1.5044 b/B at 11.44 GB RSS in 3:45.21**, against
1.5044 at 13.24 GB in 4:01.28 before.

Grades: the bits and resident sizes are `measured` on `2026-11-28-compact-counts.out`; the table
and its load/growth invariants are `tested` by `a_count_table_keeps_every_key_across_growth` and
`a_count_table_keeps_the_load_below_seven_eighths` plus the 19 `token_kn` tests.

## Why the value type alone is not enough

`FreqMap` fuses `(u64, V)` into one slot array. A `u32` value therefore still occupies 16 bytes
(8 + 4 + 4 alignment padding) plus the 1-byte control: the same 17 bytes as `i64`. Changing only
the value type measured 14.29 GB on the full probe — **1 GB worse**, because the 2% sizing headroom
crossed power-of-two bands (a 28.95M-entry level estimated at 29.5M rounds from 2^25 to 2^26
slots). The representation, not the width, is what costs memory.

## The table

| property | value |
|---|---|
| slot | 8-byte key + 4-byte count in separate arrays |
| empty | count 0 (counts start at 1) |
| index | high half of `finalize(key) · slots`, exact for any slot count |
| probe | linear, full 64-bit key compared |
| load | grows (doubles, +1) when a write would pass 7/8 |
| count domain | `u32`; `push` refuses a pair that would reach `2^32` |

The non-power-of-two slot count is the point: the 4-gram level at 1.109B tokens needs about 509M
slots, which a power-of-two table would round to 1G — 12.2 GB instead of 6.1.

## Measured

| arm | bits | RSS before | RSS after | fit before | fit after |
|---|---:|---:|---:|---:|---:|
| 200M, order 3 | 1.6215 | 3.95 GB | **2.69 GB** | 16.6 s | 12.7 s |
| 200M, order 4 | 1.6105 | 11.68 GB | **9.31 GB** | 29.9 s | 25.3 s |
| 1.109B, order 3 + cache 1024 | **1.5044** | 13.24 GB | **11.44 GB** | 84.9 s | 69.4 s |

"before" is the `FreqMap<u64, u32>` intermediate for the 200M rows (same slot size as `i64`) and
the committed 4:01.28 run for the full row. The score pass at full scale is unchanged (77.5 s):
fewer bytes per slot did not cost probes, and the fit reads less memory.

The wall clock is 3:45.21 for the whole probe, including the bank fit, the gate fit and the
report-half score. A second run with the histogram sized with 2% headroom measured 12.27 GB and
3:48.02: 2% over a power-of-two boundary costs 0.83 GB, so the histogram estimate carries no
headroom and the law's 1% error is accepted (a miss only grows the table).

## What this unlocks and what it does not

Order 3 at 1.109B now runs in 11.44 GB; a 2.7B-token (12 GB of text) order-3 fit needs about
6 GB of counts and 1 GB of stats at the measured pair-growth law, which fits under the 16 GiB cap
if the token stream is read from disk instead of held as 10.8 GB of `u32`.

Order 4 at 1.109B still does not fit unpruned: the 4-gram counts are 6.1 GB and its exact context
histogram (`FreqMap<u64, ContextStat>`, 25 B/slot over 226.5M contexts) is 6.7 GB. The order-3
stack is 7.0 GB of state at 1.109B (11.44 GB less the 4.44 GB token stream), so unpruned order 4 is
19.8 GB. The pruned two-pass fit now measures the alternative: cut 12 keeps 9.6M of the 226.5M
4-gram contexts and 231.2M pairs, 3.2 GB of counts and 0.42 GB of stats. It scores **1.4661 b/B**
at **16.27 GB** peak and 5:39.71 for the whole probe (`2026-11-29-pruned-order4.md`). Cut 3 keeps
42.9M contexts and ~390M pairs: 5.4 GB of counts and 1.7 GB of stats, 14 GB of state on top of the
4.44 GB token stream, so it does not fit.

## Artifacts

- `bench/notes/2026-11-28-compact-counts.out`: the three arms, RSS and timings.
- `bench/notes/2026-11-29-pruned-order4.md`: the pruned order-4 fit this layout enables.
- `src/token_kn.rs`: `PairTable`, the growth tests, and the pre-sizing law `pair_entries`.
- ClimbMix shards `00000..00018` train and `00019` val, CC-BY-NC-4.0.
