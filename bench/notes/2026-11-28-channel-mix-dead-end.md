# Dead end: the free mixture of the two hyperbolic reads

Date: 2026-11-28. Status: **dead end**, prototype removed. Grade: `measured` for the table below;
the log is `bench/notes/2026-11-28-channel-mix-dead-end.out`. It is not on the build path and no
claim here is `proved`.

## What was tried

One four-lane parabolic state per context byte `b`, with feature `k = a + 1` (`a` is the byte
before `b`) and target `c` = the next byte. The same four lanes carry the hyperbolic face at the
roots `r = ±1`:

```text
C+ = Σ (a+2)·1[c] / Σ (a+2)        # upper read, weight k+1
C- = Σ  a   ·1[c] / Σ  a           # lower read, weight k-1
```

The rank-1 baseline is the parabolic read at query `q`:

```text
P(q) = Σ (a_i + q + 1)·1[c] / Σ (a_i + q + 1)
```

The free mixture is `M(q) = α(q)·C+ + (1 − α(q))·C-`, with `α(q)` fit by weighted least squares
to the training trigram target and clipped to `[0, 1]`. The gate was keyed by `q = a` and by `q = b`.

This is **one parabolic state with two hyperbolic reads**, not two parabolic channels and not one
hyperbolic channel. Both reads are normalisations of the same four lanes.

## Result

`proof/ApeironWord.lean`, 90/10 contiguous split; 593,025 scored bytes, 592,214 with a seen
`(a,b)` context and 811 unseen; 584,832 with a seen `(a,b,c)` trigram and 8,193 unseen. Bits/byte,
three reps, identical every rep:

| arm | all | seen_ctx | unseen_ctx | seen_tri | unseen_tri |
|---|---:|---:|---:|---:|---:|
| unigram | 5.0599 | 5.0604 | 4.6701 | 5.0464 | 6.0230 |
| bigram | **3.6832** | **3.6830** | **3.7786** | 3.6261 | 7.7562 |
| parabolic, q=a | 3.7233 | 3.7230 | 3.9473 | 3.6667 | 7.7613 |
| mixture, q=a | 3.7259 | 3.7255 | 4.0534 | 3.6692 | 7.7771 |
| parabolic, q=b | 3.6939 | 3.6937 | 3.8882 | 3.6372 | 7.7470 |
| mixture, q=b | 3.7279 | 3.7275 | 4.0527 | 3.6712 | 7.7774 |
| trigram | 2.5820 | 2.5806 | 3.6464 | 2.5163 | 7.2719 |

The mixture is worse than the parabolic read and worse than the plain bigram overall and on unseen
contexts. With `q = b` the least-squares gate saturates at `1.0` for every live `b`, so the mixture
collapses to `C+` and still loses to the parabolic. With `q = a` the mean gate is 0.2525; the lower
read dominates, and the second read adds noise rather than signal.

## Why

The two reads are not independent experts. Both are ratios of the same counts `Σa·1[c]` and `Σ1[c]`
over the same key `b`, so the pair spans a nearly collinear two-dimensional space. The mixture is
rank-2 in form but not in information: the second basis vector is a shifted view of the first.
The corpus has a strong `(a,b)` interaction (the trigram is 1.10 bits below the bigram), but it is
not aligned with this basis.

## What it rules out

The convex free mixture of the `r = ±1` reads of the same four-lane state, keyed by `a` or `b`, on
this corpus. It does not rule out independent channel accumulations, a learned basis, a different
feature `k`, or the matrix (`d > 1`) Gram; none of those ran. No attention comparison ran, so this
is not a language result against attention.

## Reproduce

The prototype was a throwaway and is deleted. The binary that produced the log had sha256
`59da3f148b2452b4f04f541228e43892c880513c04998a8493531b70628bb9b4` and ran:

```sh
taskset -c 0 ./target/release/examples/stream_mix proof/ApeironWord.lean --reps 3 --query a
taskset -c 0 ./target/release/examples/stream_mix proof/ApeironWord.lean --reps 3 --query b
```

Wall on the i5-10210U: counts 0.019–0.026 s, gate 0.001–0.002 s, score 0.027–0.031 s per rep.
These are prototype numbers, not a timed claim.
