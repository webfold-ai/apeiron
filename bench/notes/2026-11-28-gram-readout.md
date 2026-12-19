# Angle 1: the Gram stream is the training statistic

Criterion: none in `GOAL.md`. This note names the first training-algorithm angle, its falsifier
and its artifact. Grade: `anchor` for the Lean specification (written first, unbuilt), `tested` for
the Rust contract, `measured` for the wall table in `bench/cpu/1795823283-stream-gram.md`. It does
not claim a language result.

## 1. The angle

A one-pass model writes sufficient statistics during the forward pass and solves its readout once
afterwards, instead of carrying a gradient through the state. Angle 1 is the smallest case of that
shape, on the stream that already exists: the `(k, v)` pushes of `Parabolic` already carry four of
the six entries of the Gram of the design row `[k, 1]` — `Σ1`, `Σk`, `Σv`, `Σk·v`. The missing
entries are `Σk²` and `Σv²`. Add them to a sibling accumulator, and the scalar linear readout
`v ≈ a·k + b` is solved once from the 2×2 normal equations.

The angle is **not** a second projection path. `Parabolic` reads `(V + q·S)/(N + q·z)` per query;
`Gram` accumulates over the same pushes and reads after them. The 32 B stream state, the `Streams`
container and the decode step do not change. `Gram` is 96 B (six `i128` lanes) and `GramWeights`
48 B (three); both live beside the stream, not inside it, and a caller that does not train does not
allocate them.

Name: **Gram stream**. Artifacts: `src/stream.rs` (`Gram`, `GramWeights`), `tests/stream_gram.rs`,
`examples/stream_gram.rs`, `proof/corpus/Nous/Model/GramReadout.lean` and the receipt
`bench/cpu/1795823283-stream-gram.md`.

The read is also the `d = 1` face of build-order step 6 in
`bench/notes/2026-11-28-fsa-from-fold.md` (the `(B, U)` read: weights solved once from the
accumulated Gram). The `d`-feature matrix solve is a separate unit.

## 2. The falsifier

Angle 1 is refuted by any one of:

1. **An inexact read.** The returned weights do not satisfy both normal equations exactly, the
   determinant sign is not normalised, or a lane is not accumulated. Checked by cross-multiplication
   with the common denominator, not by re-solving in `f64`.
2. **A wrap or a mutated refusal.** A checked lane wraps, or a refused push changes the state.
   Checked by the lane-overflow cases and by comparing the whole accumulator before and after a
   refused push.
3. **No wall advantage at equal bits.** At equal or better bits/token on the same bytes, the
   one-pass read is not cheaper in wall than a fair backprop head on the same features. This arm has
   not run; the protocol is §5 and the comparison is the next unit. If it fails, the angle is dead
   even though the accumulator is correct.

(1) and (2) are tested here. They do not establish (3), and no bits/token number is claimed.

## 3. The exact read

With `n = Σ1`, `sk = Σk`, `sv = Σv`, `skk = Σk²`, `skv = Σk·v`, `svv = Σv²`:

```text
det = n·skk − sk²                     a_num = n·skv − sk·sv
b_num = skk·sv − sk·skv                a = a_num/det,  b = b_num/det
```

`read` returns `GramWeights { a_num, b_num, det }` with `det > 0`, so the pair is a rational number
with a common denominator and no rounding. It returns `None` when `det = 0` (empty or
rank-deficient design, including two values at one key) and when any product or sum leaves `i128`.
`predict_numerator(k)` returns `(a·k + b)·det` exactly when that product fits, so a caller can form
a prediction without dividing.

The lanes are a commutative monoid: the six fields add componentwise, and a split of the sequence
gives the same accumulator as the whole. The tests check the split equality and permutation
invariance.

**Domain.** `push` widens the stream's `i64` carrier into the `i128` lanes; every product and sum
is checked. The full `i64` square fits (`MAX² < 2¹²⁶`), and even `MAX² + MIN²` fits `skk`; a read
after that pair refuses because `n·skk` leaves `i128`. A refusal leaves the state unchanged. A
sufficient domain for `read` is `|k|, |v| < 2²⁵` and `n < 2²⁵`: then `skk`, `skv` and `svv` are
below `2⁷⁵`, `sk` and `sv` below `2⁵⁰`, `|det|` and `|a_num|` below `2¹⁰¹`, and `|b_num|` below
`2¹²⁶`. The binding term is `b_num = skk·sv − sk·skv`, whose products are `2^{2b+3a}` for
`n < 2^b` and `|k|, |v| < 2^a`; `2·25 + 3·25 = 125`. The bound is sufficient, not necessary: bytes
and millions of tokens read outside it. The checked operations are the authority, and overflow
refuses rather than rounds.

**Cost.** `push` is `O(1)`: three checked products and six checked adds. `read` is `O(1)`: six
checked products, three checked sums and a sign normalisation. Neither loops over the sequence.

## 4. The Lean specification (anchor)

`proof/corpus/Nous/Model/GramReadout.lean` was written before the Rust:

- `Gram`, `gramZero`, `gramStep`, `gramScan`, `gramScan_eq`: the six sums over a token list, in a
  commutative ring.
- `normalDet`, `normalA`, `normalB`, `GramSolvable`, `solveA`, `solveB`: the 2×2 read over a field.
- `solveA_normal`, `solveB_normal`: the solved weights satisfy both normal equations.
- `gramScan_solvable_witness`: two distinct keys make the determinant nonzero.

The file is `anchor`, not `proved`: there is no Lean toolchain on this host and no
`proof/corpus/.lake`, so `lake build Nous.Model.GramReadout` has not run. The Rust body is not
extracted, so no theorem here refines it. The checked `i128` domain is the Rust contract and is
`tested` only.

## 5. The head-comparison protocol (next unit, not run)

Same byte file, same adjacent-pair definition `(k, v) = (bytes[i], bytes[i+1])`, train on the first
90 % and score bits/byte on the held-out 10 %. Three arms:

1. **Gram arm.** The exact read above, plus the residual variance from the same six lanes
   (`SSE = svv − a·skv − b·sv`, exactly `svv − a_num·skv/det − b_num·sv/det`), giving a Gaussian
   predictive distribution. One pass; the read is O(1).
2. **Fair backprop arm.** The same features `[k, 1]` and the same Gaussian output model, trained by
   SGD/Adam on the train split. Equal parameter count and equal likelihood family; the only
   difference is optimization. Bits/byte is scored on the same held-out bytes.
3. **Capacity reference.** A 256×256 softmax bigram on the one-hot previous byte. It is the
   maximum-likelihood head for the same feature, but with 65,536 parameters; it is reported to show
   what the two-parameter model class leaves, not used for the falsifier.

Pass: arm 1's held-out bits/byte is at most arm 2's within arm 2's spread, and arm 1's wall per
token (one pass plus the O(1) read) is below arm 2's (training passes plus the read). Fail: either
condition reverses. The wall is the mean of at least three runs with the observed spread, on the
laptop (i5-10210U, 2 cores), with the binary's sha256 named. Timed only on the laptop.

## 6. What this does not cover

- No bits/token result. The `R²` rows in the receipt are in-sample diagnostics of a regression, not
  a language-model score; the held-out comparison is §5 and has not run.
- No matrix Gram (`d > 1`), no ridge, no regularisation. The scalar normal equations are the whole
  read.
- No language model, no 7B campaign, no GPU. The lean gate is not bootstrapped, so the Lean file is
  unbuilt and the stream still has no `proved` grade.
- The wall table is one host, two five-rep sets of one binary; the read timing includes two clock
  reads and is an upper bound on the arithmetic.
