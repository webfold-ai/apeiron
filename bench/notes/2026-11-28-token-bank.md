# The token bank: 24 heads, 2.1391 bits/B, and a 10x fit

The count fold leaves 1.08 bits/B to Maccy 106M (`2026-11-28-climbmix.md`). The bank tests the
other half of the Fold Engram: many small hashed token n-gram tables, each returning a restricted
next-token conditional, read through one learned gate. This note reports the 200 MB probe, the
24-head saturation, and the head-parallel fit that takes the probe from 13m12s to **1m15s**.

Grades: the b/B, rank, coverage and timings are `measured` on the named artifacts; the gate is
`tested`; the ladder reading is `anchor` (`2026-11-28-head-ladder.md`). No theorem refines the
bank.

## Protocol

| item | value |
|---|---|
| corpus | `karpathy/climbmix-400b-shuffle`, shards `00000..00018` (CC-BY-NC-4.0) |
| fit / val | 184.8 MB / 37.0 MB of UTF-8 text |
| tokens | 46,197,150 fit / 9,250,568 val |
| tokenizer | Qwen3 151k BPE truncated to **32,768 merges + 256 byte tokens = 33,024 ids** |
| bank | 26 `HeadSpec`s, `2^21` buckets/head, 8 slots × 8 B = 64 B/bucket |
| tables | 3.22 GiB at 24 heads, 3.49 GiB at 26 |
| val split | first 4.63M tokens tune, second 4.63M score |

`pretok` writes little-endian `u32` ids with `u32::MAX` after each NUL-delimited document. The
first `order - 1` positions of a document are unscored in the byte fold; the token bank has no
such warm-up because its keys handle a short history.

## The bank and the gate

Each head is a key function over the last few tokens plus optional side features (rolling cell,
document position, document hash). A head owns a table of set-associative buckets: eight slots of
`(token, 16-bit context tag, saturating count)`. A bucket admits a singleton over a singleton, or
with probability 1/16 over a heavier slot; a colliding context is a miss (backoff), not a
corrupted count.

The base is the add-one unigram `p0`. Head `h` returns at most one hit per candidate and turns its
retained counts into

```text
p_h(c) = (cnt_h(c) + alpha * p0(c)) / (S_h + alpha),   S_h = sum_{c in C} cnt_h(c)
g_h(c) = ln(p_h(c) / p0(c))
```

and the read is the log-linear count gate

```text
p(c) ∝ p0(c) * exp(sum_h lambda_h * g_h(c))   (c in C)
p(c) ∝ p0(c)                                  (c not in C)
z = 1 + sum_{c in C} p0(c) * (exp(lift(c)) - 1)
```

so a successor the bank did not retain keeps the base probability instead of an overconfident
head tail. Every `lambda_h` is fit from zero by gradient descent with a backtracking line search
on a 1/8 sample of the tune half. The objective is convex; the line search is what keeps a rare
head from taking an unbounded step.

## Results

Clean prefix fits, one bank per head count (`2026-11-28-token-bank-8/16/24.out`):

| heads | fitted b/B | coverage | recall@8 | opinion erank | signal erank |
|---:|---:|---:|---:|---:|---:|
| 8 | 2.2342 | 0.503 | 0.397 | 5.68 | 4.83 |
| 16 | 2.2076 | 0.526 | 0.384 | 10.02 | 6.55 |
| 24 | **2.1391** | 0.555 | 0.370 | 12.30 | 9.03 |
| 26 | **2.1391** | 0.555 | 0.370 | 12.30 | 9.03 |

The 24-head score:

| arm | b/B |
|---|---:|
| unigram | 2.5173 |
| raw bigram (head 0 at weight 1) | 2.9610 |
| equal gate (head 0 at 1, the rest at 1/23) | 3.1566 |
| fitted gate | **2.1391** |
| best single (`t1t2`, 1/8 sample) | 2.3426 |

The fitted gate beats the unigram by **0.3782 b/B** and the best single head by 0.20. The equal
gate is worse than the unigram: 23 likelihood ratios compound overconfidence, and the fit learns
to damp (sum of `lambda` = 0.575). The raw bigram alone is worse for the same reason: 69% of its
successor mass is unretained, and weight 1 is too sharp.

The weights concentrate on the low-order heads: `t1t2` +0.178, `t1t2t3` +0.099, `t1t3` +0.098,
`t1` +0.065, `t1t4` +0.065, `pos+t1` +0.062, `t1t2t4` +0.056, `t1t5` +0.055. The five
`shape`/`first` heads are negative (−0.02 to −0.08): they suppress coarse-class false candidates
rather than add recall. The two `cell` heads are +0.0007 with 0.13% coverage; the cell mechanism
is effectively absent at this table size. The two document heads fit to −0.0000, and 26 is
bit-identical to 24. `2026-11-28-head-ladder.md` separates the capacity reading from the
corpus-specific reading of that zero.

The 8→24 gain is 0.095 b/B; 16→24 is 0.069; 24→26 is 0. The curve is monotone but strongly
diminishing, and the centered rank (12.30 opinion / 9.03 signal) saturates well below 24 because
12 of the 16 token heads share lag `t1`.

## The full extract: 24x the data buys 0.05

The 200 MB probe fits 46.2M tokens. The full extract is 1,109.0M tokens from 4.44 GB, and the same
24-head bank, gate and val split give (`2026-11-28-token-bank-full24.out`):

| arm | 200 MB (46.2M fit) | full (1,109M fit) |
|---|---:|---:|
| unigram | 2.5173 | 2.5168 |
| fitted gate | 2.1391 | **2.0885** |
| equal gate | 3.1566 | 3.5321 |
| best single | 2.3426 | 2.3741 |
| coverage | 0.555 | 0.578 |
| recall@8 | 0.370 | 0.407 |
| opinion erank | 12.30 | 13.12 |
| signal erank | 9.03 | 8.82 |
| count fit | 14.8 s | **350.3 s (3.17M tok/s)** |

The fit is **5m50s**, and the whole run is **6m58s** including the gate fit and four val passes at
3.17M tok/s on 8 threads. That meets the 10-minute count fit.

The quality result is the important one: **24x the data moves the gate 0.0506 b/B**. Coverage rises
2.3 points and recall@8 3.7 points, but the conditional sharpness barely changes. The cause is the
bucket: 8 slots per `2^21` buckets per head. At 46M tokens a bucket sees about 22 inserts and still
holds most contexts it saw; at 1.1B it sees about 530, and the eight survivors are the ones with
the highest counts in the bucket, not the eight successors of any one context. Adding data fills
the same eight slots more often; it does not widen the per-context distribution.

The full-corpus weights confirm the geometry: `t1t2` +0.167, `t1t2t3` +0.106, `t1t3` +0.090,
`t1t2t4` +0.063, `t1t4` +0.058, `t1..t5` +0.025, and the five `shape`/`first` heads negative
(−0.035 to −0.082). The two `cell` heads are +0.0006 at 0.16% coverage; the two document heads are
0.0000. The 24→26 zero reproduces at full scale.

So the binding constraint is **per-context retention**, not data, not the gate, not the fit time.
The next unit spends the same table budget on successor density: a token Kneser–Ney base with
continuation counts (dense bigram, pruned 3–5-gram) instead of 24 sparse 8-slot views of it.

## Speed

The sequential fit queried every head before inserting, to report per-head fit coverage. That
doubles the random bucket accesses and is not needed for the counts. The new fit inserts only,
and splits the heads across workers: each worker walks the whole token stream and writes a
disjoint run of tables, so the result is **exactly** the sequential fit. The unit test
`the_parallel_fit_equals_the_sequential_fit` compares every bucket of a 1-worker and a 4-worker
fit.

| phase | sequential | 8 threads |
|---|---:|---:|
| count fit, 46.2M tokens | 94.7 s (0.49M tok/s) | **14.0 s (3.30M tok/s)** |
| full 200 MB probe, end to end | 13m12s | **1m15s** |

The sequential artifact is `2026-11-28-token-bank-24-seq.out`; the parallel phases are from
`-24.out`:

| phase (8 threads) | time |
|---|---:|
| count fit | 14.8 s |
| tune unigram | 6.7 s |
| tune equal | 6.7 s |
| tune cache | 8.0 s |
| gate fit, 8 line-search iterations | 20.1 s |
| tune fitted | 6.7 s |
| score pass | 9.9 s |

The gate passes are parallel because the tune sample is cached once: 578,830 sampled tokens,
57 candidates each, 3.3 GB of `f32` evidence. Re-querying the 3.22 GiB table on every line-search
pass was the old cost; arithmetic over the cache is the new one. The cache is the largest new
memory item and fits the box's 16 GiB cap alongside the tables.

The full 4.79 GB extract then measured **350.3 s** of count fit at 3.17M tok/s, and **6m58s** end to
end. The 200 MB scaling and the full run are both `measured`; the projection was `model` and the
measurement matches it.

One caveat: the fit repeats the stream read once per worker (8 × 4.44 GB on the full run), which is
negligible against the table traffic. At `2^21` buckets a full-corpus fit sees about 530 inserts per
bucket per head, against 22 at 200 MB. Coverage rose from 0.555 to 0.578 and the gate improved only
0.0506 b/B: the bucket retention, not the data, is the ceiling.

## What this does not cover

- The tokenizer is the 32k prefix of Qwen3, not the 151k vocabulary. A larger alphabet changes
  both the unigram base and the candidate sets. The full stream does contain Qwen3 added tokens
  (max id 151,645), so the add-one base is diluted over 151,646 ids on that run.
- The bank is a count model. Its residual over a Kneser–Ney token fold is the decisive number for
  the 0.9–0.7 target, and `--kn` is the arm that measures it.
- No Lean theorem refines `TokenBank`; the maintainer gate is not bootstrapped.
- ClimbMix is CC-BY-NC-4.0.

## Artifacts

- `bench/notes/2026-11-28-token-bank-8.out`, `-16.out`, `-24.out`, `-26.out`: full probe output.
- `src/token_bank.rs`: `Context`, `fit_parallel`, `query_at`, the bucket and eviction.
- `examples/token_bank.rs`: `pretok`, `run`, `sample_tune`, `fit_gate`, the parallel `score_pass`.
- `src/format/bpe.rs`: `with_merge_cap`.
