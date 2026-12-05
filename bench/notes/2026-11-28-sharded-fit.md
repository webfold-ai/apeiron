# The parallel fold: exact, and 5.7× on eight threads

The fit shards by **context**, not by document. An n-gram entry belongs to the shard of its context,
and every successor of that context — plus the context's count-of-counts — lives in the same shard.
A worker that owns shard *i* inserts only the entries whose context hashes to *i*, so no two workers
touch a table and no count is split. The read performs one lookup per level, each in the shard of
that level's context, so sharding changes where an entry is stored, never what is counted.

Each worker still walks the whole id stream, because it must see every occurrence of the contexts it
owns. The read is bandwidth; the inserts divide exactly.

## Measured, 200 MB fit / 9.25M-token val

| threads | KN-3 fit | entries | b/B | score pass |
|---:|---:|---|---:|---:|
| 1 | 18.2 s | `[29015, 4876785, 20255065]` | 1.7034 | 10.1 s |
| 8 | **3.2 s** | identical | **1.7034** | **1.3 s** |

The entry vector and the score are bit-identical, so the sharded fit is the same model, not an
approximation. The fit is **5.7×** faster and the score pass **7.8×** faster.

## Full corpus

| fit | threads | entries | b/B | fit | RSS |
|---|---:|---|---:|---:|---:|
| sequential | 1 | `[32336, 28954812, 226547534]` | 1.5505 | 432.4 s | 12.59 GB |
| sharded | 8 | identical | **1.5505** | **90.7 s** | **11.05 GB** |

4.8× on the full 1.109B-token fit, with the entry vector, the discounts and the score unchanged.
Short of the 2–5 minute target only by the stream read: each of eight workers walks the 4.4 GB id
stream, 35 GB of reads at 8 threads.

The cache arm re-runs identically as well: 1.5202 in 86.3 s fit and 17.0 s score.

## Complexity

- Fit: `O(tokens · order)` key computations per worker, which is the same work replicated across
  shards, and `O(entries / shards)` hash inserts and writes per worker.
- Space: unchanged entry count, plus one table header and one `ContextStat` map per shard.
- Read: `O(order)` expected time and one shard per level, exactly as before.

## What this does not cover

- The stream is read once per shard. Past about eight shards the read, not the inserts, sets the
  pace; the next speed unit is a single-pass partitioned write, not more threads.
- The tables are still about 17 B per slot, so a 6.9B-token fit needs a compact level layout before
  it fits the 16 GiB cap. Sharding makes it fast; it does not make it small.
- `fit_parallel` is exact for the counts and for the discounts (the count-of-counts histogram is
  summed over shards before the estimates are formed).
