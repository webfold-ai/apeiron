# The T2 bucket comparison is retracted; the causal global pool moves 0.0002 b/B and this `q` stops

Question: does the T2 smooth readout `q` — bigram PPMI token vectors, an elliptic decay state, and
a shared-covariance softmax — add **Δ ≥ 0.05 b/B** over T1 and **≥ 0.3 b/t** on the
first-occurrence slice, on the same 20,000-position stride?

Answer: **for this `q` configuration, the causal global comparison refutes T2; the bucket comparison
is retracted.** The T1 and T2 bucket rows were scored with a bucket chosen from the target's document
status, the same leak the T1 receipt retracts, so 1.2052 → 1.2046 is not a normalized held-out
result. The bucket-free global rows in `t2.log` are causal: T1 **5.7738 bits/token (1.3327 b/B)**,
T2 **5.7727 (1.3325)**, a **+0.0002 b/B** move, and the first-occurrence slice 8.1070 → 8.1041 b/t
(+0.0029), not 0.3. The T1 baseline is the global row, which does not use the bucket; the corrected
refit and split rows are in the T1 receipt and do not change this comparison. The design's stop rule
is Δ < 0.02 b/B: **+0.0002 stops T2 for this `q`.** The `q`-alone row is **15.1732 bits/token on
tune** and **15.7489 on score**, 2.3–2.4× the base's 6.5861/6.5284, and the global pool gives `q`
+0.0042. It is a weak expert, not a redundant strong one. The bucket weights (+0.0177, −0.0033) come
from the retracted key and are not evidence.

Criterion: **Q2** (quality), mechanism screen. Scope: the Qwen3-0.6B tokenizer (151,646 ids),
ClimbMix `val40`, 20,000 score positions on stride 231, 512 tune positions on stride 9,045, and one
`q` configuration (`u = s`, rank 32, six states, shared covariance, 5M-token `C`, `κ = 10`,
`γ = 1e-3`). Not the 7B pack, not the product artifact, not the laptop.

Date: 2026-12-05. Host: the OVH box (Sydney, 8 vCPU EPYC Milan, 32 GiB, no GPU). Grade:
`measured` for the global rows, the `q`-alone row and the retraction; the bucket rows are
`retracted`, not evidence.

## Retraction

The T1 and T2 bucket key was `doc.count(y) > 0`, where `y` is the target, and `pool_bits` used that
bucket's weights for the normalizer over all candidates. The T1 receipt's retraction gives the full
mechanism (`bench/runs/bank/2026-12-05-pool/README.md`). Two consequences for this receipt:

- The 1.2052 T1 row, the 1.2046 T2 row, the +0.0006 Δ, and the novel-slice 7.3374 are retracted.
  They are target-key numbers, not a distribution.
- The bucket labels were inverted. `bucket 6` is depth 3 with the target **not** in the document
  (novel); `bucket 7` is depth 3 with the target **in** the document (covered). The original answer's
  "covered +0.0177 / novel −0.0033" was backwards: the +0.0177 is the target-novel bucket and the
  −0.0033 is the target-covered bucket. Both are retracted as evidence.

The `q`-alone row is independent of the bucket and remains the causal measurement. It says the
implemented readout is 2.3–2.4× worse than the count base, which is consistent with the pool
assigning it a near-zero weight once the leak is removed.


## Command and wall

```sh
bench/runs/bank/2026-12-05-pool/run-t2.sh
```

which is the T1 command plus `--smooth`. Total wall **833.7 s (13.9 min)**, inside the 30-minute cap:
KN fold 282.5 s, bigram fold 56.8 s, PPMI SVD 4.1 s, statistics pass 39.1 s on 1,109,029,017 tokens
(C on 5,018,231), readout 30.6 s, tune 11.3 s, score 409.2 s. (The phase rows are the log's; the
total is their sum, since the log prints no single wall line.) The smooth fit is 130.7 s; the
statistics pass is 39 s because the 512-feature row writes are spread over eight 310 MB tables and
the class-frequency skew keeps the hot rows in cache. Log:
`bench/runs/bank/2026-12-05-pool/t2.log` (the gate run) and `t2-diag.log` (the same run with the
`q`-alone rows). `run-t2.sh` on the corrected tree reproduces the causal global and `q`-alone rows;
the bucket rows in `t2.log` are the pre-fix target key and do not reproduce (they are retracted).

## T1 and T2 on one stride

| arm | tune bits/token | score bits/token | score b/B | grade |
| --- | ---: | ---: | ---: | --- |
| base | 6.5861 | 6.5284 | 1.5069 | measured |
| convex EM, 12 experts | — | 5.8418 | 1.3484 | measured |
| T1 pool, global, bucket-free | 5.8746 | 5.7738 | 1.3327 | measured (causal) |
| T2 pool + `q`, global, bucket-free | 5.8742 | 5.7727 | 1.3325 | measured (causal) |
| T1 pool, 12 experts, per bucket | 5.2722 | 5.2213 | 1.2052 | **retracted** |
| T2 pool, + `q`, per bucket | 5.2710 | **5.2188** | **1.2046** | **retracted** |
| `q` alone | 15.1732 | 15.7489 | 3.6352 | measured (causal) |

The bucket rows and their +0.0006 b/B Δ are retracted: their bucket was chosen from the target. The
global T1 → T2 move is **+0.0011 bits/token (+0.0002 b/B)** on score, Δ well below the 0.02 stop
rule. `q` alone is 2.3× the base on tune and 2.4× on score; the thirteen-expert convex EM gives it a
start weight of 0.0062, and the bucket-free pool gives it +0.0042. The causal comparison is the
global row above; no bucket-free T2 row is missing.

### Slices, causal global rows

| slice | positions | T1 global | T2 global | Δ b/t |
| --- | ---: | ---: | ---: | ---: |
| target already in document | 11,865 | 4.1742 | 4.1742 | 0.0000 |
| first occurrence in document | 8,135 | 8.1070 | 8.1041 | **+0.0029** |

The gate asks for +0.3 b/t on the 8,135-position slice; the causal gain is 1.0% of that.

### Slices, retracted target-key run

| slice | positions | T1 pool | T2 pool | Δ b/t |
| --- | ---: | ---: | ---: | ---: |
| target already in document | 11,865 | 3.7662 | 3.7662 | 0.0000 |
| first occurrence in document | 8,135 | 7.3437 | 7.3374 | **+0.0063** |

This second table is the retracted target-key comparison; it is kept to show what the leak bought,
not as a result.

## What the pool does with `q`

`q` enters as the last of thirteen experts, and the pool's prior is the thirteen-expert arithmetic
EM mixture, so the fit starts with `q` at the EM weight 0.0062. The fitted vectors are nearly the T1
vectors:

| vector | `q` weight | status |
| --- | ---: | --- |
| global (no bucket) | +0.0042 | measured (causal) |
| bucket 6 (target **not** in doc) | +0.0177 | retracted |
| bucket 7 (target **in** doc) | −0.0033 | retracted |

The global weight is small because the readout itself is weak: `q` alone is 15.17 bits/token on tune
and 15.75 on score, 2.3–2.4× the base. The bucket rows are the target-key fit; their signs were
reported backwards and they are not evidence. The causal statement is the global one: a weak expert
gets a near-zero weight, and the pool's `q` row adds nothing.

## Cost

| phase | T1 (causal) | T2 |
| --- | ---: | ---: |
| KN fold | 284.1 s | 282.5 s |
| smooth fit | — | 130.7 s |
| tune (512 rows) | 7.3 s | 11.3 s |
| score (20,000 rows) | 265.3 s | 409.2 s |
| total | 556.7 s | 833.7 s |

T1's times are `bench/runs/bank/2026-12-05-pool/t1-causal2.log`; T2's are `t2.log`. The score pass
pays 1.54× for the extra expert (409.2 / 265.3): `q`'s row is 151,646 × 512 f32 =
310 MB read per position, 6.2 TB over the stride. The causal global comparison buys 0.0002 b/B
there; the design's §7 priced the smooth readout at 0.04–0.12 b/B.

## What was implemented, and the deviations

The design's §4.1–4.3, with these stated substitutions:

- **`s(x) = u(x)`.** The design's separate ±8-window SVD over a 200M-token slice is not built; the
  bigram PPMI vector serves as both the token and the state input. This is the family's main
  untested half.
- **Rank.** `u` is the leading 32 directions of a rank-48 randomized range finder, not 64; the
  512-wide feature needs 32 per block. The extra 16 are oversampling.
- **States.** Six complex states with moduli `1 − 2^-3 … 1 − 2^-13`; the design lists five moduli
  and six states in `φ`. The slowest state's input is scaled by `sqrt(1 − ρ²)`, so it has unit
  stationary variance instead of a gain of 8192.
- **Covariance.** `C` is the 512² second moment on a 5M-token stride, not 100M.
- **Temperature.** The design's `τ` is not a separate scalar; `q` enters the pool as an expert, so
  its pool weight is the temperature. The pool weight is what shrank to 0.004.
- **Bigram fold.** The KN order-4 fold is hashed (`4 × 18 > 64`) and cannot be enumerated, so the
  PPMI reads a separate order-2 packed fold: 56.8 s.

## Why this is a refutation and what it does not refute

The feature `φ_t` is causal: four lag vectors and six decay states. The count experts already key on
the last four tokens exactly, so the only new information `q` carries is token similarity (the
bigram spectrum) and the state beyond the window. The implemented `q` converts little of that into a
row: `q` alone is 15.17 b/t on tune and 15.75 on score, against base 6.59/6.53. That row is causal
and bucket-free; it says the readout is 2.3–2.4× worse than the count base, so the global pool's
0.0042 weight is the expected response, not a failure to exploit a strong signal. The per-bucket
weights and the 0.0063 b/t novel-slice gain are retracted with the target-key leak. The causal global
row is +0.0002 b/B overall and +0.0029 b/t on the novel slice; the target-key tune rows were 99.4% in
buckets 6–7, but the bucket-free row is the one that tests the readout.

This refutes the variant the box can fit in 15 minutes: bigram `u = s`, rank 32, six states, shared
covariance, 5M `C`, `κ = 10`, `γ = 1e-3`. The `q`-alone row says the readout is the weak part, so
the family is not fairly tested by this artifact. A future T2 should make `q` alone competitive
first — a higher-rank or separate ±8-window SVD, a better-conditioned covariance, tuned `κ`/`γ` —
and then repeat the two rows. The measured pooled move for this `q` is +0.0002 b/B; a tuned readout
is a different artifact and is not bounded by this one.

## What this does not cover

- **The ±8-window `s(x)`.** The design's second spectral pass is absent; the substitution is
  `u = s`. The state's long-range content is therefore the bigram spectrum, not topic.
- **κ, γ, τ.** `κ = 10`, `γ = 1e-3`, and the pool weight replaces `τ`. They were not tuned. The
  `q`-alone row is the reason to tune them; the 83× gap and the 0.0063 b/t slice gain belong to the
  retracted target-key comparison, so no tuned variant of this readout has a causal pooled row.
- **The covariance's conditioning.** `C` and `Σ^{-1}` are f32; the 512² inverse is not checked
  against a condition number. The weak `q`-alone row is consistent with an ill-conditioned inverse,
  not proof of one; an f64 or larger-ridge readout is the first numerical test.
- **512 tune rows.** The pool's weights are fitted on the same 512-position stride as T1, so the
  comparison is paired; a larger tune sample would sharpen both arms, not only `q`. A 4,096-row
  attempt is `bench/runs/bank/2026-12-05-pool/run-t1-tune4096.sh`; its log ends before the first
  tune print, and the arithmetic is the evidence: each tune position holds `12 × 151,646` f32 logs =
  7.28 MB, so 4,096 is 29.8 GB (27.8 GiB) on top of 5.13 GB (4.8 GiB) of KN tables — 34.9 GB
  (32.5 GiB), above the 16 GiB cap. The 512-row default is memory-bound.
- **The full score half.** 20,000 positions on stride 231, the rerank probe's sample.
- **The product line.** 0.6B/Qwen tokenizer/ClimbMix `val40`, f32 full rows, not the 7B, not the
  laptop, not the GPU; generation and the turn are not measured.

## Artifacts

- `examples/token_bank/smooth.rs`: the PPMI SVD, the elliptic state, the statistics pass, the
  shared-covariance readout and the four tests.
- `examples/token_bank/pool.rs`: `--smooth` threads `q` through the tune and score workers as the
  last expert, and prints the `q`-alone rows.
- `examples/token_bank/convex.rs`, `examples/token_bank/main.rs`: the flag, the validation and the
  usage line.
- `bench/runs/bank/2026-12-05-pool/run-t2.sh`: the exact command.
- Logs: `bench/runs/bank/2026-12-05-pool/t2.log` (gate) and `t2-diag.log` (with `q` alone).
- `bench/runs/bank/2026-12-05-pool/gate.log`: the example/lib Rust checks and the two
  documentation checks — 97 example tests, 857 lib tests (64 ignored), clippy on the example, fmt,
  `check-claims.py`, `book-check.py`. Not the full workspace gate; the box has no `glslc`/device.
