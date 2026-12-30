# The local context tail is worth 0.28 b/B past depth 4, and it halves per byte

Question: the count model conditions on an exact suffix capped at order 4 (the token table) or
order 8 (the byte table). What conditional information does each additional context byte carry, and
does indexing a longer exact suffix reach the 0.45 b/B gap to the transformer?

Answer: **no.** At the byte level, the conditional information of one more byte, measured
held-out, is 0.901, 0.638, 0.576, 0.359, **0.169, 0.078, 0.037** b/B for depths 1 through 7. Past
depth 4 the bytes total **0.283 b/B**, and the ratio between successive deep deltas is about 0.46,
so the whole infinite tail past depth 7 is another ~0.03. A longer exact suffix is a real but
bounded lever, and it is not the 0.45 b/B gap; the gap is semantic generalisation, which the ladder
does not measure because it is byte-level and local.

Date: 2026-12-09. Host: the OVH box (8 vCPU EPYC Milan). Grade: `measured`. The paired standard
error is the sampling error over 83,661,163 positions and is not an estimator-bias correction; the
delta is a lower bound on the information because the deeper model carries more parameters and
therefore more estimation cost.

## Command

```sh
cargo run --release --locked --example count_fold -- \
  --file ~/data/climbmix/train.bin --val ~/data/climbmix/val.bin \
  --order 8 --train-bytes 1000000000 --sample 0 --cmi
```

One order-8 fit on the first 1 GB of `train.bin`, 850.7 s, 9.48 GB peak RSS. `ladder(d)` is the
read that stops backing off after `d` bytes, so `H_d` is the held-out cross-entropy of the `d`-gram
sub-model with the same discounts. `CMI(d) = H_d - H_{d+1}` is the paired estimate of
`I(next byte; byte_{t-d-1} | suffix_d)`. Log: `bench/runs/bank/2026-12-09-rerank-mass/cmi-order8.log`.

| fit | 1 GB, order 8 |
| --- | --- |
| frozen | 1.7985 b/B |
| positions | 83,661,163 |
| entries per level | 211, 23,394, 453,591, 2,642,325, 9,048,808, 21,975,933, 42,755,096, 72,689,960 |
| discounts | 0.4593, 0.5380, 0.5934, 0.6257, 0.6625, 0.6900, 0.7093 |

| d -> d+1 | H_d | H_{d+1} | CMI | se |
| ---: | ---: | ---: | ---: | ---: |
| 0 -> 1 | 4.5540 | 3.6535 | 0.9006 | 0.0002 |
| 1 -> 2 | 3.6535 | 3.0155 | 0.6379 | 0.0001 |
| 2 -> 3 | 3.0155 | 2.4400 | 0.5755 | 0.0001 |
| 3 -> 4 | 2.4400 | 2.0815 | 0.3585 | 0.0001 |
| 4 -> 5 | 2.0815 | 1.9128 | 0.1687 | 0.0001 |
| 5 -> 6 | 1.9128 | 1.8350 | 0.0778 | 0.0001 |
| 6 -> 7 | 1.8350 | 1.7985 | 0.0365 | 0.0001 |

## Reading

- **The tail is geometric.** Ratios `0.708, 0.902, 0.623, 0.471, 0.461, 0.469` from depth 1 on;
  from depth 4 on the ratio is about 0.47. The measured depths 5, 6 and 7 total **0.283**, and the
  geometric tail past depth 7 is another **0.032**, so everything past depth 4 is about **0.315**.
  An order-12 byte table would buy roughly 0.32 over order 4.
- **The first four bytes are 2.47 b/B.** Most of the byte-level information is local, consistent
  with the count note's "the missing variable is lexical, not topical: the next 5-25 bytes".
- **The u64 key is not the binding constraint.** The note of 2026-11-28 put the order-8 trend near
  1.75-1.8 b/B. Measured here, order 8 is 1.7985 b/B, and the trend is right. Extending the key to
  128 bits would add about 0.03, not 0.45.

## What this does not cover

- **Token-level long range.** The ladder conditions on bytes. It measures the fifth through eighth
  *byte* back, which are usually inside a word or across a two-word boundary. It says nothing about
  the information five *tokens* back, which is what the document bag, decay and order experts
  approximate; those bought 0.16 b/B (1.5080 to 1.3492).
- **Estimation cost.** Each `H_d` is a plug-in held-out score. The deeper model has more parameters,
  so part of each `CMI` is the deeper model's extra estimation cost, which makes the delta a lower
  bound on the true information. With 83.7M positions the sampling error is 1e-4, so the bound is
  tight in sampling terms, not in bias terms.
- **The 4.79 GB corpus.** This fit is 1 GB. The 2026-11-28 rows at 4.79 GB put order 5 at 2.0714;
  the 1 GB row here is not directly comparable in level, only in slope.
- **The transformer comparison.** The 0.45 b/B gap is token-level. This note does not decompose it
  into information and estimation; it bounds only the local lexical component.

## What it decides

The next count lever is not a longer exact table. The deep-tail information is real but small, and
it decays. The count note's item 3, semantic smoothing over static embeddings, and item 4, the
suffix expert, both target information the ladder does not see: item 4 adds the next order and is
worth at most the tail measured here at the byte level; item 3 pools across contexts and attacks the
estimation gap on the novel split, where the 2026-12-04 note puts 40.8% of the tokens at 7.9510
bits/token.

## Artifacts

- `src/count_fold.rs`: `CountFold::ladder(symbol)` returns the read at every backoff depth; `read`
  is its last entry, so the ladder and the score cannot drift.
- `examples/count_fold.rs`: `--cmi` accumulates the per-depth ladder and the paired deltas.
- Log: `bench/runs/bank/2026-12-09-rerank-mass/cmi-order8.log`.
