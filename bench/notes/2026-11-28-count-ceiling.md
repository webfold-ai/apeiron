# The count ceiling: what 30 minutes on 8 vCPU buys

The target is nanochat d24's **0.7185 b/B** on ClimbMix. This note states the measured count
frontier, the arithmetic that bounds any gradient-trained model in the same budget, and the gap
that remains. Grades: the b/B numbers are `measured` on the named artifacts; the compute bound is
`model` (arithmetic over an assumed sustained throughput, stated below); the count-ceiling estimate
is `anchor`.

## The measured ladder

All at 151,646-token Qwen3 BPE, val = ClimbMix shard `00019` (9.25M tokens, 4.32 B/token), score
half only.

| arm | fit tokens | b/B | fit | RSS |
|---|---:|---:|---:|---:|
| 24-head hashed bank | 1.109B | 2.0885 | 350 s | 3.3 GB |
| KN-3, discounts pinned at 0.9 | 1.109B | 1.5505 | 90.7 s | 11.1 GiB |
| KN-3 + cache, window 64 | 1.109B | 1.5202 | 86.3 s | 11.3 GiB |
| KN-3 + cache, window 1024 | 1.109B | 1.5044 | 89.2 s | 13.0 GiB |
| KN-4 pruned (cut 12) + cache, window 1024 | 1.109B | **1.4661** | 159.5 s | 16.3 GB |

The cache is the first mechanism to pay at scale: **−0.0461 b/B** at a 1024-token window, three
times the window-64 value (−0.0303). It fits to `λ = +0.1672` at 59.24% document coverage and costs
76.9 s of scoring on 4.62M tokens. The fit is 134 s (44.8 s bank + 89.2 s KN). The
whole probe run, including every tune and score pass over the val half, was 9.1 min; with the
reference passes behind `--audit` and the tune sample on eight workers it is 4:01.28
(`2026-11-28-probe-time.md`). The two hashed bank heads
it rides on fit to *negative* weights (−0.068, −0.032): at full scale the 8-slot buckets are noise,
and the gate uses them as evidence against.

Order 4 pays as the crossover predicted: the base read gains **0.0291** (1.5505 → 1.5214) and the
cache adds 0.0553, for **−0.0383** against order 3 with the same cache. The price is the pruning:
at 200M tokens cut 12 costs **0.0047** against exact 4-gram counts (1.6152 against 1.6105); the
full-scale cost is not measurable because the exact level does not fit. The whole probe is 5:38.13
(mean of three) at 16.27 GB peak, 15.5 GiB against the 16 GiB cap (`2026-11-29-pruned-order4.md`).

## What the budget allows

8 vCPU × 1,800 s. A training step costs about `6N` FLOPs per token for `N` parameters. A sustained
10–80 GFLOP/s (the range for f64 with hashing, softmax and optimizer state on this class of core)
over the whole budget gives `1.8e13`–`1.4e14` FLOPs. One epoch over the 1.109B-token fit corpus then
caps the model at:

```
N ≤ FLOPs / (6 · 1.109e9)  =  2.7e3 … 2.2e4 parameters
```

A 22k-parameter model is smaller than one attention head of a modern LM, and smaller than the
29.0M-entry bigram table this fit already holds. **The count model wins at this compute because its
state is four orders of magnitude larger than any weight matrix the budget can train.** That is also
its ceiling: the state is a fixed table of conditional frequencies with no mechanism to generalize
across similar contexts.

d24's 0.7185 comes from roughly 500M gradient-trained parameters over 6.93B tokens, about `2e19`
FLOPs — four orders of magnitude above the budget. The gap is not an implementation detail; it is
the model class the compute can pay for.

## The measured frontier

The stack is at **1.4661 b/B** on 1.109B fit tokens: order 4 with the pruned 4-gram level and the
wide cache. The fit is 202 s and the whole probe run is 5:38.13, the mean of three
(`2026-11-29-pruned-order4.md`).
Order 4 crossed order 3 at ~100M tokens, was worth 0.011 at 200M, and delivered 0.0383 at 1.109B.
The exact 4-gram level does not fit — its context histogram alone is about 6.7 GB over 226.5M
trigram contexts — so the two-pass fit keeps the 9.6M contexts with total ≥ 12, which carry 727M of the
890M observations. That is the current end of the measured count frontier; the next lever is more
data, not more order.

## What the count stack can still reach

Neon's estimate for a tuned count stack (MKN-5, cache, classes, logistic mixer) is 1.15–1.40, and
every mechanism measured so far lands at a fraction of its literature estimate:

| mechanism | estimate | measured |
|---|---:|---:|
| modified KN (Chen–Goodman discounts) | 0.015–0.025 | 0.0108 (200M) / 0.0072 (1.109B gated) |
| document cache, window 64 | 0.08–0.16 | 0.0303 |
| document cache, window 1024 | 0.08–0.16 | **0.0461** |
| order 4, base read | 0.03–0.05 | **0.0291** |
| order 4 + cache, whole stack | — | **0.0383** |
| alphabet (32k → 151k) | 0.02–0.05 | 0.0050 |
| positional match, order 8 | 0.02–0.05 | **−0.0002** |

The old `0.0048` modified-KN entry was the pinned-`D2 = D3 = 0.9` read, not a single-discount
control; `collapse_discounts` has never been called. With the Chen–Goodman discounts the measured
gain is `0.0108` at 200M cut 12 and `0.0072` at 1.109B gated (`2026-11-29-chen-goodman.md`).

The match head is the first mechanism measured *below* zero: 0.42% coverage, `λ = +0.012`, 1.6498
against 1.6496 on the 200 MB pair (`2026-11-28-match-head.md`). Exact 8-token contexts do not repeat
across ClimbMix documents often enough to matter.

At the measured corpus the stack lands at **1.4661**. Extrapolating the data curve (24× data bought
0.158; 6.3× more from here buys about 0.09) puts a larger corpus at **~1.37**. That is the count
frontier on this budget. It is a large improvement over the 2.09 bank and a real compression result
(5.5× against the 8-bit ceiling), but it is not nanochat quality.

## The cache window is the cache's main knob

A cache head offers the document's last `w` tokens as its candidate set and reads each candidate's
document count with the candidate sum as the denominator. Widening the window is a pure gain until
the candidate set approaches the whole document:

| `w` | b/B (200 MB fit) | λ (cache) | score pass |
|---:|---:|---:|---:|
| 64 | 1.6684 | +0.2833 | 10.2 s |
| 128 | 1.6599 | +0.2716 | 15.7 s |
| 256 | 1.6543 | +0.2575 | 24.0 s |
| 512 | 1.6510 | +0.2571 | 34.2 s |
| 1024 | **1.6496** | +0.2562 | 45.6 s |
| 2048 | 1.6492 | +0.2563 | 61.9 s |

The knee is 512–1024. At `w = 64` the cache is worth 0.035 b/B; at 1024 it is worth **0.054**, and
the fit does not change (the cache is a read-time mechanism). The cost is the score pass, which
grows with the candidate count.

The window does not change the *numerator*: a candidate's statistic is still its document count.
What a wider window changes is which repeated tokens are candidates at all — the 59.24% of tokens
that recur in their own document — and the size of the denominator that dilutes the count. The
measured optimum near one document length says the second effect stops mattering before the first
saturates.

## A measured negative: the depth mixture is degenerate

The fold exposes a normalized read at every depth. A convex mixture `p(y) = Σ λ_d p_d(y)` is exact
without a candidate set, so it looked like a free mixer. Fitted by EM on 578,830 sampled tokens at
200 MB and on 578,830 at 1.109B tokens (order 3, `--mix`):

| weights | value |
|---|---|
| global | `[0.0000, 0.0000, 1.0000]` |
| six context-density buckets | all `[0.0000, 0.0000, 1.0000]` |

Both scales collapse to the deepest read: `p_2` already contains `p_1`, so the components are
nested, not orthogonal, and no convex combination beats the endpoint. The score is 1.7034 at 200 MB
and 1.5505 at 1.109B tokens for the base, the global mixture and the bucketed mixture alike.

The consequence is narrow but useful: a logistic mixer must combine **orthogonal** experts — the
document cache, classes, skips — not deeper views of the same counts. It removes the 0.02–0.05 the
review assigned to "context-bucketed mixing" over nested KN orders.

## What would change the answer

- **More compute.** The only measured path to 0.72 is gradient training at `10^4`× this budget.
- **A different metric.** 0.7185 is bits per *byte* over a 4.32 B/token alphabet; our 1.4661 is
  the same unit and the same val shard, so the comparison is like for like.
- **A larger state budget.** Counts improve with data but the table is already 16.3 GB at 1.1B
  tokens; order 5, or order 4 with exact counts, needs a compact level layout and more than the
  16 GiB cap.

## Artifacts

- `bench/notes/2026-11-28-mkn3-shard8-full.out`: 1.5505 base, 90.7 s, 11.1 GiB.
- `bench/notes/2026-11-28-cache2-full.out`: 1.5202, cache window 64, λ +0.1946.
- `bench/notes/2026-11-28-cache-w512-full.out`, `-cache-w1024-full.out`: 1.5056 / 1.5044.
- `bench/notes/2026-11-29-pruned-order4.md`, `-full.out`, `-200m*.out`, `2026-11-29-deepcuts.out`:
  the 1.4661 order-4 run, the 200M cut ladder and the full-scale cut distribution.
- `bench/notes/2026-11-28-cache-window.out`: the 200 MB window ladder.
- `bench/notes/2026-11-28-cache-200.out`, `-mkn3-200.out`: the 200 MB pair.
- `bench/notes/2026-11-28-neon-direction.md`: the review and the alphabet refutation.
- `bench/notes/2026-11-28-match-head.md`, `-match-200.out`: the positional match negative.

## What this does not cover

- The depth mixture, measured red in this note; a mixer over orthogonal experts is not.
- The exact 4-gram level: the pruned fit keeps contexts with total ≥ 12 and measures only their
  discount, so the dropped 18% of observations are outside the result.
- Any learned residual; the compute bound above is why it cannot be trained here at a useful size.
- ClimbMix is CC-BY-NC-4.0.
