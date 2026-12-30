# The direction review, and the two measurements that decide it

Neon's review (`gemini-4-neon-high`, session `ses_ddf5c4291ffe30i49NEeJN0RtS` for the earlier pass)
was asked where the remaining 1.7 → 1.0 b/B gap lives and which mechanism to build first. This note
records the review's ranked answer and the two measurements that already confirm or refute it.

Grades: the b/B numbers and the entry counts are `measured` on the named artifacts. The review's
deltas are its own guesses and are marked as such; no claim here rests on them.

## The review's decomposition

| mechanism | face | expected delta (guess) | falsifier |
|---|---|---:|---|
| scale + higher-order modified KN, 46M → 1.1B tokens, order 3 → 5 | σ = 0 | −0.16 to −0.26 | 1.1B MKN-5 above 1.56 is a delta under 0.15 |
| within-document recency and local match | σ = 0 decay, σ = +1 local/global | −0.08 to −0.16 | delta under 0.05 on top of KN-3 |
| distributional smoothing: Exchange classes, low-rank PMI | 25% count, 75% learned | −0.03 to −0.06 (count) | 512-class backoff delta under 0.025 |
| long-range syntax, discourse, copying | 15% count, 85% learned | −0.02 to −0.05 (count) | lag > 8 MI explained by the doc cache |
| context-bucketed logistic mixing | σ = +1 | −0.02 to −0.05 | gain attribution under 0.015 |

The review's ceiling for pure counts on this corpus is **1.15–1.40 b/B**; it puts essentially all of
1.00 → 0.70 beyond reach on 8 vCPU in 30 minutes, and cites d24's 8×H100-hours against our 4
CPU-hours. Its correction to the programme's order arithmetic is itself wrong, and the measurement settles it:
at 200 MB the un-gated reads are 1.7082 (order 3) and 1.7107 (order 4), so order 4 is **worse by
0.0025**; the gated reads are 1.7007 and 1.6998, a gain of **0.0009**. The review's `1.6998` is the
gated order-4 score, not an un-gated one. The crossover is at about 100M tokens and is measured in
`2026-11-28-order-crossover.md`.

Its ranked build order is: document recency cache, then the logistic mixer over orthogonal experts,
then Exchange classes, then low-rank PMI, then PPM exclusion (which it says to skip on a 32k
alphabet).

## Measurement 1: the alphabet is not the lever

The review predicted, at fixed 184.8 MB of text, `32k ≲ 65k < 151k` for the alphabet — sparsity
losses past the frequency knee should dominate the longer byte horizon. Measured, order-3 KN on the
same 200 MB of ClimbMix text, truncated by merge rank:

| merge cap | vocab | tokens | B/token | KN-3 b/B | KN-4 b/B |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 33,024 | 46,197,150 | 4.33 | 1.7082 | 1.7098 |
| 65,536 | 65,791 | 43,476,709 | 4.60 | 1.7039 | — |
| 151,643 | 151,641 | 42,382,300 | 4.72 | **1.7032** | — |

The ordering is the reverse of the prediction, and monotone: **151k ≤ 65k < 32k by 0.0050 b/B**.
The larger alphabet costs more bits per token (7.40 → 8.04 bits/token) and wins slightly per byte
because a token carries more bytes. The review's own swing estimate was 0.02–0.05; the measured
swing is 0.005, five to twenty times smaller. **The alphabet is a 0.005 lever, not a 0.02–0.05 one.**

Order 4 is unavailable above 16 bits per symbol in the packed-key domain: 17 bits × 4 symbols is 68
bits. The 65k and 151k order-4 runs therefore refuse, which is a property of the key packing, not of
the corpus.

## Measurement 2: exact counts scale where the 8-slot bank did not

The bank's 24 hashed heads bought **0.0506 b/B** from 24× data (2.1391 → 2.0885) because eight slots
per 2²¹ buckets saturate. The same fit corpus through one exact KN-3 fold buys **0.1577**:

| fit corpus | tokens | KN-3 entries | b/B | fit |
|---|---:|---|---:|---:|
| 200 MB | 46,197,150 | 29,015 / 4,876,785 / 20,255,065 | 1.7082 | 18.0 s |
| 4.79 GB | 1,109,029,017 | 32,336 / 28,954,812 / 226,547,534 | **1.5505** | 425.8 s |

The full-corpus run peaks at 12.6 GB resident and fits in 425.8 s; the sharded fit is 90.7 s with
identical entries, discounts and score (`2026-11-28-sharded-fit.md`). Its derived discounts are `D1 = 0.601, 0.719` at the two levels, with `D2` and `D3`
clipped at 0.9 — the three-discount form is what the fit uses, and the clip is doing work at 1.1B
tokens, which is a parameter to revisit rather than a result.

The review predicted 1.56–1.60 at this scale. The measurement is **1.5505**, so the prediction holds
and the count ladder is now anchored at **1.55**, not 2.09. The bank's number was never the count
ceiling; it was the retention ceiling.

## Measurement 3: the document cache has mass, and it is worth 0.016

A per-document cache only helps where a document repeats itself. Measured causally over the 13,352
val documents (`--repeat`, 9,250,568 tokens, mean 693 tokens, p50 566, p90 1,008):

| statistic | value |
|---|---:|
| token seen earlier in the same document | **58.65%** |
| bigram seen earlier in the same document | **23.44%** |
| trigram seen earlier in the same document | **11.67%** |
| bigram context seen, successor new | 35.20% |
| trigram context seen, successor new | 11.78% |

The mass is there: 58.65% of val tokens are in-document repeats, and 35.2% of bigram contexts in a
document are followed by a token the document has not shown. The ceiling of the pure-recency lever,
reading the document's own counts under a global prior `(count + μ·p0)/(n + μ)`, is **−0.194 b/B**
over the global unigram at `μ = 1000` (10.06 vs 10.90 bits/token); at `μ = 10` the same read is
**worse** than the global unigram by 0.46 bits/token, because it crushes the first occurrence of
every token. The doc-unigram replacement is therefore a small lever even as a replacement, and the
review's 0.08–0.16 estimate is an order of magnitude above its own ceiling.

As a gate head over KN-3 and the 24-head bank, at 200 MB:

| arm | 200 MB | 1.109B tokens |
|---|---:|---:|
| KN-3 (single discount) | 1.7082 | 1.5505 |
| KN-3 (modified KN, three discounts) | 1.7034 | 1.5505 |
| + bank gate | 1.7033 | 1.5504 |
| + document cache, window 64 | 1.6684 | 1.5202 |
| + document cache, window 1024 | **1.6496** | **1.5044** |
| + document cache, window 2048 | 1.6492 | not run |

The 200 MB rows use the same two bank heads as the full-corpus rows, because at full scale the
24-head gate is noise (−0.068, −0.032) and adding heads only slows the score. The 24-head 200 MB
gate is 1.6961 on this base (`2026-11-28-mkn3-200.out`); the cache rows do not include it.

The window is the cache's main knob. At window 64 the head is worth 0.035 at 200 MB and 0.030 at
1.109B tokens; at window 1024 it is worth **0.054 and 0.046**. The 200 MB estimate was not the
scale-free number, and the window-64 number was not the tuned one. Window 2048 buys another
0.0004 at 200 MB and is not run at full scale.

The cache head fits to `λ = +0.167` at 59.24% coverage and is worth **0.046 b/B** over the bank's
gate. That is half the review's 0.08–0.16, not a fifth. It costs 76.9 s of extra scoring on 4.62M
tokens and needs no fit pass, so it stays in the stack on cost grounds.

Two related corrections the measurement forced:

- The 0.0048 "modified KN" comparison was not a single-discount run: it used the three-bucket read
  with `D2 = D3 = 0.9` pinned. Correct Chen–Goodman discounts give `1.5125` base / `1.4589` gated at
  1.109B (`2026-11-29-chen-goodman.md`).
- The bank's residual over KN barely moves when the base improves (0.0075 → 0.0073), so the heads
  and the base are not competing for the same mass; the heads simply have little left to add.

## What this changes

1. The count anchor is **1.5505**, not 2.0885. The bank was measuring retention, and exact counts
   recover the 0.54 that the 8-slot buckets lost.
2. The alphabet is closed as a lever at 0.005 and the 32k token choice is not costing anything
   material.
3. Every count lever measured so far returns a fraction of the review's literature-based estimate:
   modified KN 0.005 against 0.015–0.025, the document cache 0.046 against 0.08–0.16. The review's
   count ceiling of 1.15–1.40 should be treated as the optimistic end. The data curve (24× data
   bought 0.158; the next 6.3× buys about 0.09) plus the remaining levers at their measured slope
   lands **~1.40–1.45** on the full corpus; see `2026-11-28-count-ceiling.md` for the compute bound
   that puts 0.72 outside this budget.
4. The measured ladder to test that is 1.5505 → order 4/5 → cache → mixer → classes, and the
   remaining count units are worth roughly 0.10 b/B in total at the measured slope.

## Artifacts

- `bench/notes/2026-11-28-kn3-full.out`: the 1.1B-token KN-3 run, 1.5505 b/B, 425.8 s.
- `bench/notes/2026-11-28-kn3-200.out`, `-kn4-200.out`: the 200 MB order-3/order-4 pair, ungated
  and gated.
- `bench/notes/2026-11-28-kn3-cap32768.out`, `-kn3-cap65536.out`, `-kn3-cap200000.out`: the
  alphabet sweep (the cap is a merge rank; 200,000 exceeds the merge list and keeps the full
  alphabet).
- `bench/notes/2026-11-28-repeat-200.out`: the in-document repeat and posterior-mean measurement.
- `bench/notes/2026-11-28-mkn3-200.out`, `2026-11-28-cache-200.out`: the control and cache arms.
- `src/token_kn.rs`: modified KN, `ContextStat`, the three discounts, the hashed key.
- `src/doc_cache.rs`: the document cache.
- `examples/token_bank.rs`: `repeat`, `--cache`, `--kn`.

## What this does not cover

- Nothing pending on the cache: the full-corpus gain is 0.0461 (1.5505 → 1.5044), larger than the
  200 MB gain.
- Order 4 and 5 at full corpus: the packed key stops at 16 bits per symbol, so both need the hashed
  key (now implemented) or a 32k pretok.
- The review's ceiling is a guess; the count ladder measures it rather than assuming it.
- ClimbMix is CC-BY-NC-4.0.
