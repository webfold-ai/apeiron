# Why the head count saturates at 24

The 26-slot bank scores **2.1391 bits/B** at 24 heads and **2.1391** at 26 on the 200 MB
ClimbMix probe (`2026-11-28-token-bank.out`). The two heads added last, `doc+t1` and `doc+t1t2`,
fit to `-0.0000`. This note states the capacity argument behind that saturation, its relation to
the dimensional ladder `d = 8e + 2u`, and what the measurement does **not** establish.

Grades: the numbers are `measured`; the capacity and realized-rank argument is `model`; the
ladder assignment is `anchor`. No theorem refines `TokenBank` or the gate, and the maintainer
gate is not bootstrapped, so nothing here is `proved`.

## A. Objects

At a context `x` the bank returns a candidate set `C ⊆ V`, `m = |C|`. The base is the add-one
unigram

```text
p0(c) = (n(c) + 1) / (N + |V|)
```

and head `h` turns its retained counts on `C` into a restricted conditional

```text
p_h(c) = (cnt_h(c) + alpha * p0(c)) / (S_h + alpha),   S_h = sum_{c in C} cnt_h(c)
g_h(c) = ln(p_h(c) / p0(c))
```

The evidence matrix `G` is `m x H`, with one column per head. The gate is `lambda in R^H`, the
candidate lift is `l = G lambda`, and the read is

```text
p(c) ∝ p0(c) * exp(l_c)   (c in C)
p(c) ∝ p0(c)              (c not in C)
z = 1 + sum_{c in C} p0(c) * (exp(l_c) - 1)
```

so `p` is normalized over the full alphabet. The read is a **linear functional of the H evidence
columns**; `H` is its capacity.

The probe centers each column across the candidates of a token before accumulating the opinion
covariance. The centered columns lie in the sum-zero subspace of `R^m`, so

```text
rank(G~) ≤ min(H, m - 1, rank of the key family)
```

with the last term the dimension spanned by the key functions on the data. There is no `H - 1`
bound: the read has one weight per head, and centering removes a candidate-space direction, not a
head. The `heads - 1` label in older probe output was a reporting convention; the covariance is
`H x H` and the current probe reports `H` directions.

## B. The ladder

`sanguine-ref`'s dimensional ladder is

```text
d = 8e + 2u
```

with `e` octonion/`E8` blocks and `u` null cells (`Substrate_Algebra_DivisionAlgebras.md`,
`DimensionLadder.lean`). At the counts in play:

| `(e, u)` | `d` | structure |
|---|---:|---|
| `(3, 0)` | 24 | `E8^3` / the Leech transverse lattice `Lambda_24` |
| `(0, 1)` | 2 | the hyperbolic plane `U`, signature `(1, 1)`, singular on its null cone |
| `(3, 1)` | 26 | `E8^3 ⊕ U`, the critical count |

The transverse 24 are the positive-definite complement of the null pair; the pair carries the
indefinite `(1,1)` cone. Mapping the bank's 24 informative slots onto the transverse directions
and slots 25–26 onto the null pair is an **`anchor`**: the source proves the lattice arithmetic,
not a statement about hashed n-gram tables. The specific heads in slots 25–26 are a design
choice.

## C. Saturation argument

Two claims, kept separate.

**Capacity (`model`).** A direction annihilated by the evidence cannot change `l = G lambda` and
cannot lower the NLL. If the 24 transverse heads span the useful predictive subspace and the two
null heads do not, extending `lambda` from `R^24` to `R^26` leaves the optimum unchanged, and a
fit started at `lambda = 0` puts zero on the null pair. The 24→26 measurement is consistent with
this: both weights are zero and the score is bit-identical.

**Realized rank (`model` + `measured`).** `H = 24` is a ceiling, not the dimension the data
realizes. The measured centered rank is

| heads | opinion erank | signal erank | b/B |
|---:|---:|---:|---:|
| 8 | 5.68 | 4.83 | 2.2342 |
| 16 | 10.02 | 6.55 | 2.2076 |
| 24 | 12.30 | 9.03 | 2.1391 |
| 26 | 12.30 | 9.03 | 2.1391 |

Why 12 and not 24: 16 of the 24 heads are token n-grams over subsets of lags `{1..5}`, and 12 of
those include `t1`. The columns are strongly collinear, so the family spans about 12 effective
directions on this data even though the gate has 24 weights. The 8→24 gain of **0.095 b/B**
comes from reweighting one shared candidate set, not from 24 orthogonal retrieval directions:
the five `shape`/`first` heads carry large unique coverage and **negative** weights (they suppress
coarse-class false candidates), and `pos+t1` conditions the `t1` lift on document position.

The 8/16 points are from clean prefix fits (`2026-11-28-token-bank-8.out`,
`2026-11-28-token-bank-16.out`); an earlier sweep reused the 24-head candidate union and is
superseded.

## D. The null pair is confounded

The two zero heads are `doc+t1` and `doc+t1t2`. The soft-key probe already found document class
closed on ClimbMix: a rolling 256-byte cell conditioning an order-4 level gained **0.0035 b/B**
(`2026-11-28-soft-key.md`). So the zero is predicted by the corpus, independently of the algebra.
The measurement establishes that **these two document directions** carry no signal at
`bits = 21`; it does not establish that an arbitrary 25th or 26th key function is null.

The decisive test is therefore a 25th/26th pair that is **not** document-based: a 6-gram
`t1..t6` (the bank's history reaches lag 6) and a byte-suffix head orthogonal to token identity.
If both still fit to zero and the score stays at 2.1391, the 24 ceiling is supported for this
family. If either takes a nonzero weight and lowers the score, the ceiling was the `SPECS` list,
not the ladder.

## E. Falsifiers

| claim | falsifier | what it does not rule out |
|---|---|---|
| 24-head capacity | a 25th/26th **non-document** head with `abs(lambda) > 0` and score `< 2.1391` beyond seed noise (`probe8/16/24.out`) | that the 24 ceiling holds for another bucket size, another gate, or a nonlinear read |
| realized rank | a 24-head family with pairwise-unshared keys whose centered erank approaches 24 and whose b/B falls monotonically to 24 | that the first 24 `SPECS` were merely suboptimal, not a capacity limit |
| null pair | a document-coherent corpus where `doc+t1` gets nonzero weight and improves the score | that capacity still saturates at 24 when a document direction is informative |
| ladder mapping | no direct falsifier: it is an `anchor` | a 25th informative head falsifies the *capacity reading*, not the lattice arithmetic |

## F. What would make 24 the realized useful count

Build 24 decorrelated key functions — disjoint lag sets, byte-suffix classes, multi-scale cell
windows, quantized position/frequency interactions — with no shared `t1`. The claim becomes
`measured`, not `anchor`, if on the same 46.2M/4.63M/4.63M protocol the centered erank rises
toward 23 and the fitted b/B falls monotonically through 24, while heads 25–26 stay at zero. That
is the constructive next probe; the current 12.30 says the 24-slot capacity has not been spent
yet.

## Artifacts

- `bench/notes/2026-11-28-token-bank.out`: 26-head sweep, 24/26 identical.
- `bench/notes/2026-11-28-token-bank-8.out`, `-16.out`: clean 8- and 16-head fits.
- `examples/token_bank.rs`: `fill`, `pool`, `sample_tune`, `fit_gate`.
- `src/token_bank.rs`: `MAX_HEADS = 26`, the 26 slots.
- ClimbMix is CC-BY-NC-4.0.
