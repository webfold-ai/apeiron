# Working thread: Count Softmax, the trichotomy, and hashtrinity

Status: **open conversation**, not a receipt and not a claim. This file exists so the thread
survives context compaction. It records what was decided, the measured numbers, the exact
arguments, and the retrieval reading the owner stated: **the row-stochastic matrix is a measure
drawn on the ring, and retrieval is the choice of where to cut it** (§5–6). The reading is measured
as a read: the exact cut is the table and beats the CP fit by 2.85 bits/token; the low-rank cut is
a measured negative (§6.7). The product run uses the exact table: 551 MB, **1.6424** b/B on
WritingPrompts, **1.78 GiB** inference; the paragraph and scene are key-limited (§6.8).

Repo: `/home/lucas/Workspace/apeiron`, branch `main` at `3e155e32`, single worktree. `fold-fast`
was deleted (real work `080e9973`, 2026-11-04, 26 days old; checkpoint `ca7490ee` is dangling and
recoverable with `git branch fold-fast ca7490ee` until gc). No push. One heavy job at a time.

---

## 1. Where the model sits

Two corpora, two references. The gaps are almost the same ratio, about **1.87× in bits per byte**.

| corpus | count stack now | reference | ratio |
|---|---|---|---|
| TinyStories val (4.48M tokens) | **0.8982 b/B** (order 4 + count-attn); gate 0.8949; expert ceiling 0.8182 | TinyStories-33M **0.4782** | 1.88× |
| ClimbMix val (score half, 9.25M tokens, 4.32 B/token) | **1.3363 b/B** five levels; 1.3518 four levels | nanochat d24 **0.7185** | 1.86× |

- TinyStories row is same-corpus/same-val; the 0.8 is the **ceiling**, not the shipped read. The
  shipped read is 0.8982.
- ClimbMix row shares the b/B definition (`nanochat/loss_eval.py`) but not the tokenizer (151,646
  Qwen3 BPE vs nanochat's ~32k) and their val is the last shard. nanochat d24 is 1.384B params,
  8.758B training tokens, ~2e19 FLOPs.
- Stated goals for this thread: TinyStories **0.6–0.4**, ClimbMix **≤1.0**. Both are below the
  current expert ceiling / five-level stack, so reweighting cannot reach them.
- Count-4 baseline on normalized WritingPrompts val is 1.6420 b/B (order 5: 1.6490). WP is the
  product corpus; TinyStories is the simple-domain comparison.

References: `bench/notes/2026-12-01-paragraph-goal.md`,
`bench/notes/2026-11-28-count-ceiling.md`, `bench/notes/2026-11-30-architecture-cascade.md`,
`bench/notes/2026-11-29-nanochat-d24.md`.

---

## 2. `count_softmax.rs` is killed as a standalone mechanism

File: `examples/token_bank/count_softmax.rs` (committed in `3e155e32`). It is a **mixture of `d`
multinomials** fitted by EM:

```text
h_z(x) = log λ_z + Σ_{j=0..k-1} log u[j][z][x_{t-1-j}]
a(x)   = softmax_z h(x)
p(y|x) = Σ_z a_z(x) v[z][y]
```

The softmax is over the **latent component `z`**, not over the count pair. It is a rank-`d`
approximation to the count tensor.

Held-out TinyStories probe, same cells and same evaluation as the KN comparison:

| d | bits/token | fit |
|---:|---:|---:|
| 8 | 7.6178 | 3.3 s |
| 16 | 7.0907 | 6.6 s |
| 32 | 6.7824 | 16.9 s |
| 64 | **6.5031** | 45.1 s |
| KN, same 2000-position probe | **3.6514** | — |

- 2.85 bits/token worse than KN at d=64, 1.78× the entropy; worse than the 0.8982 b/B baseline.
- Falsifier was 4.5 bits/token; missed by 2.0.
- Fit config: 7,385,523 sampled cells (8M, stride 5), 20 EM sweeps, eps 0.05, smooth 1e-3.
- d=64 is ~4.2M weights / ~17 MB, at or over the 2–4M weight / 10–16 MB budget.
- Not a bug: EM is monotone on the count likelihood, unit tests pass, read normalized by
  construction. The family is wrong: each component is a product of per-position multinomials, so
  the whole 4-token context enters as only `d` scalar responsibilities; KN is sharp exactly on the
  sparse contexts. The ladder flattens: doubling `d` buys ~0.3–0.4 bits. Closing 2.85 bits needs
  `d` in the thousands.

Residual-on-KN is also dead: best held-out gain **−0.0019 bits** at ridge 0.1, gamma 0.5
(3.6495 vs 3.6514); at ridge 1e-3 it is harmful (+1.48 bits). Both low-rank forms fail.

**Disposition:** the mechanism is dead. Remove `count_softmax.rs` and the `--soft*` / `--kn-res*`
wiring in the same change that lands the corrected definition, so the tree does not carry a dead
path. Do not delete before the replacement is named; the file is recoverable from `3e155e32`.

---

## 3. The softmax basis: default softmax is hyperbolic

In the repo's trichotomy (`Sigma` in `src/cell.rs`: σ=−1 elliptic complex, σ=0 parabolic dual,
σ=+1 hyperbolic split-complex), default softmax is hyperbolic in the **logit-side normalization**
sense.

Binary derivation:

```text
z1 = a + b
z2 = a − b          a = (z1+z2)/2,  b = (z1−z2)/2

p1 = e^{z1}/(e^{z1}+e^{z2}) = (1 + tanh b)/2
p2 = (1 − tanh b)/2
```

- `a` cancels; only `b` survives. The map `(a,b) ↦ (a+b, a−b)` is the σ=+1 channel isomorphism.
- Softmax keeps the **difference** of the two channels and discards their **sum**.
- Invariant odds `p1/p2 = e^{2b}`: positive, unbounded — the hyperbolic invariant.
- Parabolic face: one channel, second coordinate nilpotent; elliptic face: no real channels. Their
  binary reads are the linear and oscillatory analogs, not a positive odds ratio.

Qualifiers recorded so the claim is not overread:

1. For `V > 2`, `softmax(z + c·1) = softmax(z)` is the diagonal quotient in `V−1` dimensions, not a
   literal 2D `Cell` multiplication. The strict `discards_iff_disc_pos` is about multiplication by
   an idempotent; softmax is not that operation. Same read, different algebra operation.
2. In information geometry the categorical simplex with Fisher–Rao is spherical (positive
   curvature, elliptic), and the exponential family is e-flat (parabolic). So “hyperbolic” cannot
   mean the geometry of the output distribution; it means the exponential/positive-odds structure
   on the logit side.

**The distinction the thread established:** `count_softmax.rs` softmaxes over latent `z`; the
“Count Softmax” the owner means is the **count-pair normalization** — channels `c(x,y)` and
`c(x,·) − c(x,y)`, total discarded, ratio kept, no latent `z`, no EM, no factorization. That is
the exact table conditional. This distinction is not yet written into a bench note.

---

## 4. Hashtrinity: how the quadratic becomes linear

The short version: it does **not** speed up the quadratic work; it replaces it. Credit is split
three ways: the fold gives **separation**, the cap + overflow gives the **bound**, the SIMD glance
gives the **constant**. Only the first two change the complexity class.

### 4.1 The quadratic object

Uncapped open addressing walks until a free slot. The occupied set controls the walk, not the key
pair. `descent_can_be_wholly_blocked` constructs an occupied set that fills every address a victim
will try — one key per step, using only the public `PHI`. The uncapped aggregate is `n·n`, the same
`Θ(n²)` a flooded `hash & mask` pays (`build_bounded_by_n_squared`).

The fold alone does not remove it: `chain_separates_within_radix` says two distinct keys separate
within `⌈64/bits⌉` windows, but that is a statement about a **pair**; probe length is a function of
the **occupied set**, and the two do not join.

Proofs: `proof/corpus/Security/HashDos.lean`,
`proof/corpus/Security/HashDosCapped.lean`,
`proof/corpus/Closures/Engineering/RadixDescent.lean`.

### 4.2 The linearization

The shipped table caps the primary probe and routes the remainder to an AVL overflow tree. The
proved aggregate over the extracted map face:

```text
primary:   ≤ 16 slot examinations per key          → ≤ 16n
overflow:  AVL height ≤ 2·log₂(n + 1) + 1
total:     ≤ n·(16 + 2·log₂(n + 1) + 1)            = O(n log n)
```

- `capped_build_cost_le` — for **any** key stream; no distribution, no occupancy hypothesis, no
  termination premise.
- `capped_below_quadratic` — the uncapped `Θ(n²)` ceiling is gone.
- `PROBE_CAP = 16`; the extracted map face's `limN 14 = 11`; `FreqLine::probe_limit()` returns
  `PROBE_CAP` groups, each 16 slots.
- `count_par` two-level GROUP BY: route each key to one of 256 disjoint home buckets by bits
  `[40,48)` of `k·PHI`; aggregate each bucket with the group probe; **no merge** because buckets are
  disjoint. One route + one probe per row. Measured **5.84 ns/row, 2.5× ClickHouse**.
- Dense alternative: `151,646² ≈ 23.0e9` bigram cells; the 1.109B-token fit holds **29.0M**
  distinct bigrams. The table stores the observed cells, so space is linear in the data, not
  quadratic in the vocabulary.

### 4.3 The SIMD part

- 16 control bytes = one 128-bit load = one cache line per group.
- `_mm_cmpeq_epi8` + `_mm_movemask_epi8` compares the query tag against all 16 lanes in one
  instruction; the empty mask is a single sign-bit movemask and is the stop.
- Only tag matches touch the payload line; the 7-bit tag is disjoint from the address windows, so
  its false-positive mass is `2⁻⁷`; the 64-bit fold confirm rejects those (`winnow_exact`).
- `winnow_exact` is proved for **every** width `w`. Sixteen is the SSE register, not the mechanism.
  Credit SIMD with the 5.84 ns; credit the cap + overflow with the O(n)/O(n log n).

### 4.4 The trichotomy reading of the same question

If the “quadratic” is the norm form rather than the probe walk, the faces split:

| face | norm form | factorization | table role |
|---|---|---|---|
| parabolic, σ=0 | `a²` | one channel | **address**: key carried beside the value, one fold |
| elliptic, σ<0 | `a² + b²` | none; convex | **average**: count distribution, no candidate discarded |
| hyperbolic, σ>0 | `a² − b²` | `(a+b)(a−b) = u·l` | **bind**: two lanes, idempotent `e₊`, discard the complement |

Only the hyperbolic face factors the quadratic into two linear channels; the parabolic face
degenerates it to one; the elliptic face does not factor. The hash probe is the parabolic address
read; the key→span binding is the hyperbolic read. This is a separate claim from the cap/overflow
bound — the SIMD width earns neither.

---

## 5. The cut: ellipse → hyperbola

The owner said:

> `../lrw.com` has the trichotomy blogpost, but do you see how the hyperbolic is literally just an
> ellipsis cut in half?

Blogpost: `/home/lucas/Workspace/lrw.com/content/posts/one-multiplication-three-geometries.md`
(“One multiplication, three geometries”).

What the post says, exactly:

- σ = −1: norm-1 elements are `cos t + x·sin t`; level sets are circles; multiplication rotates.
- σ = +1: norm-1 elements are `cosh t + x·sinh t`; points slide along hyperbolas; the diagonals
  stretch by `eᵗ` and `e⁻ᵗ`; a squeeze / Lorentz boost.
- σ = 0: norm-1 elements are `1 + t·x`; a shear; level lines `a = const`.
- “the circle opens through the parallel lines into the hyperbola without a jump” as σ passes
  through zero.
- `σ ↦ −σ` is `t ↦ it` up to a factor `i` on `S`: Wick rotation.
- Table: σ=−1 circle; σ=0 lines `a=±1`; σ=+1 hyperbola.
- Glossary: “The names come from the shape you get when you draw all points with norm 1: an
  ellipse (here a circle), two straight lines (a flattened parabola), or a hyperbola. The same
  three words sort curves (conic sections) and equations of physics for the same reason: the sign
  of one number.”
- `src/figure/dial.ts` `unit(s)`: for `s < 0` it draws the closed branch and appends `"Z"`; for
  `s > 0` it draws `path(branch) + path(branch.map(neg))` — the two branches through `(1,0)` and
  `(−1,0)`.

### The exact statement

The precise statement is projective/topological, not affine-Euclidean:

1. **Conic classification.** The ellipse, parabola and hyperbola are one projective conic; they
   differ by how the line at infinity meets it: 0 real points (ellipse), 1 tangent point (parabola),
   2 real points (hyperbola). Cutting the closed ellipse at the two real points at infinity opens
   it into the two hyperbolic branches. The parabola is the tangent cut (one branch).
2. **Topology.** `S¹` minus two points is two open intervals, each homeomorphic to `ℝ`; the two
   hyperbola branches are those two intervals. The elliptic norm-1 group is connected (`S¹`); the
   hyperbolic norm-1 group has two components, each `≅ ℝ` (the right branch `t ↦ (cosh t, sinh t)`
   and its negative). The two components are the two “halves.”
3. **Algebra.** `a² − b² = (a+b)(a−b) = u·l`. The right branch is `u>0, l>0`; the left branch is
   `u<0, l<0`. The idempotents `e₊ = (1 + x/√σ)/2` and `e₋ = (1 − x/√σ)/2` are the two projectors
   onto the channels, i.e. the algebraic cut points. The elliptic face has no nontrivial
   idempotents, so it stays closed; the hyperbolic face splits.
4. **Wick rotation.** `cosh t = cos(it)` and `sinh t = −i sin(it)`: the hyperbola is the circle
   evaluated at imaginary time. The post already states this.

**Caveat:** “literally half an ellipse” is false in the affine Euclidean plane; the cut is at
infinity (projective) or in imaginary time (Wick rotation). The honest one-liner is: the hyperbola
is the ellipse cut at its two real points at infinity, giving two branches, each a copy of the
line; the two branches are the two channels/idempotents of the split-complex algebra.

**Confirmed.** The owner stated the retrieval form directly:

> The row stochastic matrix is basically something we draw on the ring. All we need to know is
> where to cut the ring to retrieve the correct information.

The cut is therefore not only the shape of the norm-1 set; it is the **retrieval operator**. §6
records the mechanism, the exact identity, and the part it does not fix.

---

## 6. The row-stochastic matrix is drawn on the ring; retrieval is the cut

### 6.1 Two rings, one pattern

| ring | element | operation | role |
|---|---|---|---|
| address ring `Z/2^64` | key fold `x·PHI` | multiplication; `PHI` is a unit | **draw**: keys are points; a row is a sparse measure on this ring |
| two-slot ring `R[x]/(x²−σ)` | pair `(a,b)` | the σ product | **cut**: σ=+1 splits into `R × R` at the idempotents |

The same pattern appears at both layers, and in the address layer both halves come off one
instruction. `Addr` is the low half `id = x·PHI` (a bijection, invertible, regenerable) and the
folded half `place = rotl(hi, 32) ^ lo` (a discard, no inverse):

```text
id    = x·PHI                    elliptic: closed ring, locate/regenerate, nothing lost
place = rotl(hi, 32) ^ lo        hyperbolic: cut, route, nothing recovered
```

Both come off the same widening `mulx` — 1.31 ns/link, ~7.5 cycles (`src/map/coord.rs`). The
closed half is the storage identity; the open half is the retrieval route. The pattern in
miniature: **keep the bijection to recover the key, cut the ring to read it.**

### 6.2 A row is a measure on the ring

A row `p(·|x)` is a set of point masses at the addresses of the observed continuations, not a dense
vector. The table stores the masses; the query is another point. The row-stochastic matrix is the
whole collection of these measures, one per context. That is what “drawn on the ring” means
concretely: the matrix is a sparse measure on `Z/2^64`, indexed by the context point.

### 6.3 The cut is the normalization

The closed object is the count tensor `C`: both channels, no division, lossless. The open object is
the row-stochastic matrix `A`. The cut at the query splits each cell into the two channels:

```text
u = c(x,y)                  the continuation
l = c(x,·) − c(x,y)         every other continuation
p(y|x) = u / (u + l)        the ratio; the total c(x,·) = u + l is discarded
```

The binary softmax is the same cut in logit coordinates:

```text
a = (z1+z2)/2     common mode, discarded
b = (z1−z2)/2     difference, kept
p1 = (1 + tanh b)/2 = e^{z1}/(e^{z1}+e^{z2})
```

For `V > 2` the same statement is the diagonal quotient: softmax is invariant under `z ↦ z + c·1`,
so the common mode is unobservable and the read is the ratio of the channels. This is exact for the
count table, and it is why the read needs no exponential: the count is already the mass.

The identity that makes the two attention forms the same read:

```text
s_ij = log c_ij
softmax_j(s_ij) = exp(log c_ij) / Σ_k exp(log c_ik) = c_ij / Σ_k c_ik
```

Softmax attention over log-count logits **is** count attention, at temperature 1. The count table
replaces the learned score with the empirical one; the normalization, the mix and the bind are the
same algebra. The cut is the normalization.

### 6.4 Where to cut is the query

The cut is not a property of the table; it is a property of the query. The context point selects the
row; the row's split into continuation and complement is the idempotent cut. The table is the
closed ring (the pairs); the query supplies the cut. Retrieval is:

1. fold the query: `id` locates/regenerates, `place` routes the probe;
2. the probe finds the row at the query point (16-lane glance, `PROBE_CAP`, overflow);
3. the cut splits each cell into `u` and `l`;
4. one division `u/(u+l)` gives the conditional.

Cost: one probe plus one division per candidate. No `exp` over the row; the row total is one sum
over the observed candidates (or a stored marginal), and each candidate is one division. No `QKᵀ`,
no dense `A V`. The dense alternative is `151,646² ≈ 23.0e9` cells; the 1.109B-token fit holds
29.0M observed cells, so the measure is sparse exactly where the data is.

### 6.5 Why this is faster than the CP fit — and what it does not fix

The prior approach (`count_softmax.rs`) fitted `d` multinomials to the closed tensor: 45.1 s at
`d=64`, 4.2M weights, and 6.5031 bits/token against KN's 3.6514. It approximated the ring with a
low-rank family and lost 2.85 bits. The cut does not fit: the count pass already built the
sufficient statistic, and the read is a probe plus a division. It is exact on every observed row,
because it **is** the row, not a factorization of it.

The part it does not fix is the key. The cut retrieves the empirical row exactly; it cannot invent
mass for a context the table has never seen. The transformer's `QKᵀ` is a soft key that
interpolates; the count probe is a hard key that backs off. That is the 0.8982 vs 0.4782 gap. So
“much faster” is true at the read — the score, the normalization and the mix all collapse — but the
1.87× quality gap is a key problem, not a read problem. The cut tells you **which** stored row; it
does not tell you **what the row should be** where none was stored.

Two caveats on the identity:

- **Temperature.** `softmax(log c / T) = c^{1/T} / Σ c^{1/T}`, so the exact equivalence is at
  `T = 1`. Generation at `T = 0.7` sharpens the read; that is a power per cell, not the plain
  ratio. Eval cross-entropy and the table read are `T = 1`.
- **Support.** `log c` is defined only on observed cells. The cut reads the observed support and
  the backoff fills the rest; it does not create a score for an unseen `(x,y)`.

### 6.6 First cut run: pre-registration

Artifact: the TinyStories 16k fixture on the box, order 4, `~/corpus/tinystories/ts16k_train.tok`
(1.7 GB, ~445M tokens) and `ts16k_valid.tok`, tokenizer `~/models/ts16k.json`. The CP ladder's
cell budget (8M cells over the order-4 live table, same stride), held-out val docs.

Model: the same bilinear form as the low-rank ALS, fitted to the **cut target**
`log((c + α) / (T − c + α))` with α = 0.5, read `p(y) = σ(z_y) / Σ_y' σ(z_y')`. Control: the same
form fitted to the KN log-probability target (`--low-rank --low-probe`), same cells, `d`, seed and
iteration budget. The only difference is the target and the read.

Statistic: mean held-out bits/token over the first 2000 and 10000 scorable val positions.

Threshold: at `d = 32`, the cut read ≤ **6.50** bits/token (beats the CP `d=64` 6.5031) and at
least **0.05** bits below the log-p ALS control at the same `d`. At `d = 64`, ≤ 6.50 and below the
control.

Falsifier: cut ≥ 6.50 at `d=32`, or cut not ≥ 0.05 below the log-p control at the same `d`. A fit
over 60 s is a budget failure, not a quality result.

Scope: TinyStories fixture, one seed, a `d=32/64` probe. It is not a product-corpus result and it
does not use the fixed 50 WP test prompts.

### 6.7 Cut run: the low-rank cut is a negative; the exact cut is the table

Command, box (`ubuntu@139.99.223.161`, 8 vCPU EPYC Milan, 32 GiB, `~/bin/adg`):

```sh
./target/release/examples/token_bank convex \
  --fit ~/corpus/tinystories/ts16k_train.tok \
  --val ~/corpus/tinystories/ts16k_valid.tok \
  --tokenizer ~/models/ts16k.json \
  --kn 4 --threads 8 --low-d 32 --low-iters 20 --low-cells 8000000 \
  --low-budget 60 --cut --cut-alpha 0.5
```

The table is the same as the CP ladder: order 4, 445,121,741 tokens, 65.4 s, 648 MB compacted,
36,927,614 live order-4 pairs; 7,385,523 sampled cells (stride 5). The ALS completed all 20 sweeps
in 43.8 s.

| read | d | params | MB | 2k bits/token | 10k bits/token | fit |
|---|---:|---:|---:|---:|---:|---:|
| cut ALS, raw counts, α=0.5 | 32 | 2,113,536 | 8.5 | **8.8853** | **8.8426** | 43.8 s |
| log-p ALS control, same cells | 32 | 2,113,536 | 8.5 | — | **8.5861** | 43.7 s |
| CP mixture, d=32 | 32 | ~2.1M | 8.5 | **6.7824** | — | 16.9 s |
| CP mixture, d=64 | 64 | ~4.2M | 17 | **6.5031** | — | 45.1 s |
| exact KN table | — | 36.9M pairs | 648 | **3.6514** | — | 65.4 s |

The pre-registered falsifier is met twice: the cut is **2.38 bits above** the 6.50 threshold at
`d=32`, and it is **0.2565 bits worse** than the log-p ALS control on the same 10k probe, not 0.05
below it. The cut target is not the lever.

The cause is the function class, not the target. The log-p ALS control at the same rank, cells and
sweeps is 8.5861; the CP mixture at the same rank is 6.7824. The bilinear logit `b_y + Σ_j
E_j[x]·V_y` is additive in the position embeddings, so rank 32 cannot carry the bigram interaction;
the measured requirement is rank 129–258 (`2026-11-29-bigram-rank.md`). The CP mixture is a convex
mixture of per-position multinomials, a different and more expressive family at the same parameter
count. The cut target does not change the family, and squared error on the log-odds is 0.26 bits
worse than squared error on the log-probability.

The exact cut is the table, and the table wins: **3.6514** bits/token against the CP's 6.5031 at
`d=64`, a **2.85-bit** gap, at 648 MB. The 2 GiB inference cap leaves 1.35 GiB for the rest; the
count stack already runs at 648 MB and ~400 tok/s. The low-rank compression to 8.5 MB is not
required by the cap, and every compressed family measured so far loses **2.85–5.19 bits/token**
against the table. The cut is a **read**, not a fit; the negative says the low-rank approximation
of the read is the wrong place to spend the budget.

Disposition: the `--cut` ALS probe is a recorded negative. Keep the exact table as the product
read. Do not add the cut ALS to the mixture. The probe and the dead `--soft*` / `--kn-res*` paths
come out together when the replacement read is named.

---

### 6.8 The owner's decision: exact table, no compression

The product read is the exact count table. The only compression is `TokenKn::compact`, which drops
empty hash slots; `--kn-deep-min-total 1` keeps every context the fit saw. No low-rank, no CP
mixture, no deep prune.

Measured on WritingPrompts (product corpus, 48,418,277 train tokens, order 4, vocab 33,024):

| quantity | value |
|---|---|
| live pairs | 52,437,506 across four levels |
| compacted table | 551,338,468 B |
| fit | 9.0 s |
| val b/B, base / doc-decay mix | **1.6424 / 1.6103** (5,937,490 tokens) |
| generation phase | **1,779.7 MiB `VmRSS`**; whole harness peak 2,233 MiB in the tune pass |
| paragraph, 3 seeds | retention 0.1425, late 0.1005, name late 0.800 (seed 1: 0.1578) |
| scene, 1000 tokens | 319.0 tok/s; 1,778.2 MiB `VmRSS`, 1,774.4 MiB `RssAnon`; no plot |

The table reproduces the prior order-4 baseline (1.6420) and stays under the 2 GiB inference cap.
The 3-seed paragraph retention is 0.1425, 0.0045 below the 0.147 human mean; the pruned-table ledger
runs were 0.160 on the same prompts. The text is still word salad, and the scene keeps the ledger
name and supplies generic clauses. On the TinyStories fixture the read is
settled at 3.6514 bits/token against the CP fit's 6.5031 (§6.7); the open gap is the key, not the
read. Record:
`bench/notes/2026-12-01-paragraph-goal.md`, "Exact table".

### 6.9 Pre-registration: the exact row as the generation base

The fit is settled; the paragraph gate is not. The generation base is `TokenKn::read_view`, the
discounted KN interpolation. This arm replaces it with `TokenKn::read_exact_view`, the exact row of
the deepest observed context: `c(x,y)/c(x)` with no discount, zero on an unobserved successor, and
a context-level backoff to the next shorter level when the context is not in the table.

- **Statistic.** WP 20 dev prompts x 3 seeds, 200 tokens, temp 0.7, top-k 50, the same order-4
  full table, mixture and ledger interval 40. Retention, late retention, annotated name late,
  distinct-3, copy-8; the text; and the generation distribution's sum error.
- **Threshold.** Mean retention over the 3 seeds **>= 0.147**, the human mean the smoothed base
  missed at 0.1425. The other paragraph gates are unchanged.
- **Falsifier.** Mean retention < 0.147, or no seed at or above 0.147, or the sum error above
  `1e-6` (the exact row zeroes the smoothed prior the other experts interpolate, so the mixed
  distribution may not sum to one; the sampler renormalises, but a large error means the read is
  not a probability and is refused as a read). Word salad is recorded as a qualitative failure.
- **Control.** The same command without `--exact-base` is the 3-seed KN result already recorded:
  retention 0.1425 (0.1578 / 0.1431 / 0.1266), late 0.1005, name 0.800.
- **b/B.** The exact row has no finite held-out density: an unseen successor of a seen context
  reads zero. The val b/B stays the smoothed KN read and is not this arm's statistic; quoting
  1.6424 as the exact arm's b/B would be wrong. This replaces the earlier "b/B worse by 0.10"
  clause before the run, for that reason.
- **Scope.** One change: the generation base read. The table, fit, tune and mixture weights are
  untouched. The fixed 50 test prompts stay unused.

### 6.10 Result: the exact row clears retention, not coherence

The pre-registered run (same table, same mixture, same prompts; only `--exact-base` added):

| quantity | KN base | exact row | delta |
|---|---:|---:|---:|
| retention, seeds 1/2/3 | 0.1578 / 0.1431 / 0.1266 | **0.1647 / 0.2005 / 0.1533** | +0.0069 / +0.0574 / +0.0267 |
| retention, mean | 0.1425 | **0.1728** | **+0.0303** |
| late retention | 0.1005 | **0.1393** | +0.0388 |
| annotated name late | 0.800 | **0.9333** | +0.1333 |
| distinct-3 | 0.9889 | 0.9955 | +0.0066 |
| copy-8 | 0.000 | 0.000 | 0 |
| entity persist / entities | 0.0833 / 0.5500 | 0.0667 / 0.6667 | -0.0166 / +0.1167 |
| generation, 3 seeds | 306.5 tok/s | 286.6 tok/s | -19.9 |
| sum error | 0 | 0 | 0 |

All three seeds clear the 0.147 human mean, so the threshold is met on the mean and on every seed.
The fit, tune and score are identical to the control (`1.6424` base, `1.6103` mix, `w [0.9359,
0.0187, 0.0241, 0.0212]`), which is the point: the row changes the sample, not the likelihood.
The sum error is zero because a context row sums to one, so the experts that interpolate `p0` stay
normalised.

The text is still word salad. The Elon Musk/Prometheus prompt on seed 1:

```text
" I just wished you could understand nary' a word he'd grown to accept the weirdness of it. It's a
little kill-switch lurking in the shadows, "Did you really think I am. Elon Musk's emails and found
out that I was being honest, I was on the phone with Ellie. ... Elon Musk is actually a stranded
alien who " looked like hell.
```

It follows the prompt's topic more than the KN base (`Elon Musk's emails`, `stranded alien`,
`stream video back to Earth`) and keeps the entity at 0.9333, but it has no plot. The numeric
paragraph gate is green; the coherence gate is not measured by it and the blind preference is
unread. The exact row is a better *key* on observed contexts, not a soft key; the remaining lever is
the long/span head (`--long-head`), which is the document's own exact longest-suffix match.

### 6.11 Pre-registration: the long/span head over the exact row

The exact row is still a hard key: it reads only the row the deepest context has. The next arm is
the document's own exact longest-suffix match, `--long-head`: keys of length 4, 8, 12 and 16 over
the prompt and generated text, verified token by token, with the exact row as its backoff prior.
The expert is already implemented (`examples/token_bank/long_head.rs`) and was never measured on
the product corpus.

- **Statistic.** The same 20 dev prompts x 3 seeds, 200 tokens, temp 0.7, top-k 50, exact table and
  `--exact-base`. Retention, late retention, annotated name late, distinct-3, copy-8, the text, the
  long expert's EM weight and coverage, and the val b/B of the enlarged mixture.
- **Threshold.** Mean retention **>= 0.147** (the human gate) with **copy-8 < 0.15**, and a
  qualitative coherence gain: a span longer than the 4-gram window that carries a prompt entity or
  event. The exact-base control is 0.1728; the delta is reported, not used as the only verdict.
- **Falsifier.** Mean retention < 0.147, copy-8 >= 0.15, the long expert's weight near zero with
  the text unchanged, or word salad with no span longer than the base's 4-gram.
- **Scope.** One expert added; the table, prompts, seeds and exact row base are unchanged. EM
  retunes the enlarged mixture, so the val b/B changes with the expert set. The fixed 50 test
  prompts stay unused.

### 6.11 Result: the long head repeats, it does not plot

The same 20 dev prompts x 3 seeds, exact table and `--exact-base`, with `--long-head`:

| quantity | exact row | + long head |
|---|---:|---:|
| retention, seed 1 / 2 / 3 | 0.1647 / 0.2005 / 0.1533 | 0.1472 / 0.2082 / 0.1882 |
| retention, mean | 0.1728 | **0.1812** |
| late retention | 0.1393 | **0.1432** |
| annotated name late | 0.9333 | **1.0000** |
| distinct-3 / copy-8 | 0.9955 / 0.000 | 0.9880 / 0.000 |
| longest repeated span, words | 2.47 | **3.30** (max 11) |
| repeated 8-grams per text | 0.000 | **0.117** |
| longest prompt run, words | 1.70 | 1.80 |
| val b/B, base / mix | 1.6424 / 1.6103 | 1.6424 / **1.6037** |
| long weight / coverage | - | 0.5146 / 0.019 |
| generation, 3 seeds | 286.6 tok/s | 286.7 tok/s |

The numeric threshold passes (mean 0.1812 >= 0.147, copy-8 0) and the head fires: the longest
repeated span rises from 2.47 to 3.30 words, with 0.117 repeated 8-grams per text. The repeated
span is the model's own text, not a prompt entity or event: the longest prompt run stays 1.8 words
and the sample is the same salad with more loops (`Elon Musk. It's your last one ... Elon Musk.`).
The qualitative falsifier fires: a span longer than the 4-gram window exists, but it repeats rather
than carries an event.

The 0.5146 weight is a copy-overlay weight, not evidence of broad usefulness: `LongHead::prob` is
`(n + alpha * base) / (n + alpha)`, so off-match it equals the base and the EM can trust it heavily
at 1.9% coverage. The score splits accordingly: doc-covered tokens 5.1992 -> 4.8225, novel tokens
8.1670 -> 8.2610. The expert is a repetition mechanism.

### 6.12 Pre-registration: the class-bigram expert as the soft-key probe

The exact row is a hard key: a novel context backs off to shorter rows, and the row is silent on
every token the context never saw. The class bigram (`src/class_read.rs`) coarsens the previous
token to a hard class fitted by a random-indexing sketch and k-means on the co-occurrence matrix,
then reads `p(c_w | c_u) · p(w | c_w)`. A token pair never seen can read through the class pair.
It is the cheapest implemented soft key, count-derived (no gradient), and it enters the mixture as
an expert, not a post-mixture blend.

- **Statistic.** Same 20 dev prompts x 3 seeds, 200 tokens, exact table and `--exact-base`, with
  `--class-k 128 --class-dims 64 --class-iters 8`. Retention, late, name, distinct-3, copy-8, the
  text; the class expert's EM weight and sole b/B; the val b/B of the enlarged mixture.
- **Threshold.** Mean retention **>= 0.147**, class weight **> 0.01**, and the score mix no more
  than 0.02 b/B above the exact-base control's 1.6103. The exact-base retention control is 0.1728.
- **Falsifier.** Class weight <= 0.01 (the EM drops it), mix worse by > 0.02, text unchanged, or
  retention < 0.147.
- **Scope.** One expert added; the table, prompts and exact row are unchanged. The class fit is a
  count sketch and k-means, not a gradient step. The fixed 50 test prompts stay unused.

### 6.12 Result: the soft key buys likelihood

`--class-k 128 --class-dims 64 --class-iters 8`, same prompts and exact row base:

| quantity | exact row | + class 128 |
|---|---:|---:|
| val b/B, base / mix | 1.6424 / 1.6103 | 1.6424 / **1.6010** |
| class weight / coverage | - | 0.0469 / 1.000 |
| retention, seed 1 / 2 / 3 | 0.1647 / 0.2005 / 0.1533 | 0.1529 / 0.1551 / 0.1613 |
| retention, mean | 0.1728 | 0.1564 |
| late retention | 0.1393 | 0.1225 |
| annotated name late | 0.9333 | 0.9333 |
| distinct-3 / copy-8 | 0.9955 / 0.000 | 0.9948 / 0.000 |
| longest repeated span, words | 2.47 | 2.67 |
| generation, 3 seeds | 286.6 tok/s | 285.8 tok/s |
| max raw sum error | 0.000 | 0.00027 |

The corrected generation uses the class expert (the harness correction below). The numeric threshold
passes: the weight is 0.0469 (> 0.01), the mix is 1.6010 (0.0093 **better** than the control, not
0.02 worse), and retention 0.1564 clears 0.147. The class key improves both score halves
(doc-covered 5.1992 -> 4.8979, novel 8.1670 -> 8.1530), the best val b/B of the three arms. But the
class arm is 0.0164 **below** the exact row on retention and 0.0168 below on late retention, with
the same salad text. The soft key buys likelihood and loses prompt-entity persistence: the class
bigram predicts the next token from a coarse previous class, not from the named entity. The score
improves; the story does not.

The two probes so far: a harder key (long) repeats and lifts retention; a softer key (class)
predicts better and loses retention. Neither carries an event across sentences. The read is not the
bottleneck; the conditioning state is. The next arm is a sentence-state filter, §6.13.

**Harness correction.** The class arm's score used the class expert, but the `--prompt-file`
generation call passed `None` for class, reverse and attention, so its generation was the
exact-base experts with the class weight's mass dropped and the role block renormalising the rest.
The `sum_error` check missed it because the role block sets the norm to one before the error is
recorded. The call now passes the experts and the raw sum is recorded before the role block; the
class generation was rerun and the table above is the corrected run (raw sum error 2.7e-4, small but
no longer masked). The class score (1.6010, weight 0.0469) is unaffected. The long arm passed its
expert, so §6.11 stands.

### 6.13 Pre-registration: the sentence-state filter

The state is the missing piece: the exact row keys on the last few tokens, the caches are bags, the
long head copies a self-match. None carries *which sentence comes next*. `examples/token_bank/plan.rs`
fits a hard HMM over sentence clusters: split at `.`, `!`, `?`; sketch each sentence with a
random-indexing vector; k-means (`k=32`, `dims=16`, 3 sweeps); count the start state, the
sentence-to-sentence transition and the token emission of every state. The read is a filtered
posterior `q` over states: every token multiplies `q[s]` by the state's emission and renormalises,
a sentence boundary applies the transition, and the expert is
`p(y) = Σ_s q[s] · (emit[s,y] + alpha·unigram(y)) / (total[s] + alpha)`, a proper distribution.

- **Statistic.** The same 20 dev prompts x 3 seeds, 200 tokens, exact table and `--exact-base`, with
  `--plan-k 32 --plan-dims 16 --plan-iters 3`. Retention, late, name, distinct-3, copy-8, the text,
  the plan expert's EM weight and sole b/B, the val b/B of the enlarged mixture, the fit stage time,
  generation tok/s, and the whole-harness and generation-phase RSS.
- **Threshold.** Mean retention **>= 0.147** with **copy-8 < 0.15**, plan weight **> 0.01**, the mix
  no more than 0.02 b/B above the exact-base control's 1.6103, and a qualitative gain: at least one
  generation where a sentence's event or entity follows from the previous sentence (blind read).
  The exact-base retention control is 0.1728.
- **Falsifier.** Plan weight <= 0.01 (the EM drops it), mix worse by > 0.02, retention < 0.147, or
  the text is unchanged with no sentence-to-sentence event link.
- **Scope.** One expert added; the table, prompts, seeds and exact row base are unchanged. The
  state fit is k-means and counts, not a gradient or a token-stream fit. The filter is causal: the
  val pass sees the same posterior the generator does, updated by the observed prefix. The fixed 50
  test prompts stay unused.

### 6.13 Result: the topic state is not the event state

Same protocol, `--plan-k 32 --plan-dims 16 --plan-iters 3`:

| quantity | exact row | + plan 32 |
|---|---:|---:|
| val b/B, base / mix | 1.6424 / 1.6103 | 1.6424 / **1.6053** |
| plan weight / coverage | - | 0.0306 / 1.000 |
| plan sole b/B | - | -2.5371 |
| plan fit | - | 1.0 s (3,105,031 sentences) |
| retention, seed 1 / 2 / 3 | 0.1647 / 0.2005 / 0.1533 | 0.1517 / 0.1727 / 0.1805 |
| retention, mean | 0.1728 | 0.1683 |
| late retention | 0.1393 | 0.1083 |
| annotated name late | 0.9333 | 0.9333 |
| distinct-3 / copy-8 | 0.9955 / 0.000 | 0.9948 / 0.000 |
| longest repeated span, words | 2.47 | 2.52 |
| generation, 3 seeds | 286.6 tok/s | 282.7 tok/s |
| max raw sum error | 0.000 | 7.6e-14 |

The numeric threshold passes: weight 0.0306 (> 0.01), mix 1.6053 (0.0050 better than the control,
not 0.02 worse), retention 0.1683 (>= 0.147), copy-8 0. The plan expert covers every token, fits in
1.0 s on 3.1M sentences, and improves the doc-covered score (5.1992 -> 4.8965) while slightly
worsening the novel score (8.1670 -> 8.1916). But the qualitative gain fails: the text is the same
salad (`Elon Musk is actually a superhuman strength ... The cops are begrudgingly ...`), the late
retention drops 0.0310, and the longest repeated span is unchanged. A sentence-cluster state with a
transition chain carries a topic, not an event: it does not know who wants what, what just happened,
or what changes.

The three probes now say the same thing from three directions. A harder key (long) repeats; a softer
key (class) predicts better and loses retention; a topic state (plan) predicts a little better and
loses late retention. The read, the key and the topic state are measured. The next arm is an
event/agent state: a relation tuple (subject, verb, object) and its transition, not another sentence
bag.

### 6.14 Pre-registration: the ordered event tape

The four probes leave one state unmeasured: the order of events. The exact row keys on the last few
surface tokens; the doc and decay caches are bags; the long head copies a self-match; the class key
is a soft bag; the plan is a sentence topic. `proof/corpus/Count/CountState.lean` states the gap:
`stateOf` is the suffix plus the bag, `score_eq_of_perm` shows every read of that state is invariant
under a permutation of the earlier text, and `no_state_decoder_is_coherent` exhibits two texts with
the same state and opposite plots. The repair the file specifies is an ordered tape.

`examples/token_bank/tape.rs` fits it. A token is an *event* when it is outside the top-`stop`
unigram head and its piece has an alphanumeric byte. The key is the last `order` event ids, oldest
first, padded at the document start with `0xFFFF`; `[draws, dies]` and `[dies, draws]` are different
keys. The fit counts successors with a Misra-Gries heavy-hitter list of `top` per row and keeps the
residual mass for the base row. The read is
`p(y) = (c(y) + (r + a)·p0(y)) / (total + a)` with `c` the stored count, `r` the residual and `p0`
the exact row; an unseen key returns `p0`. The expert is a proper distribution by construction.

- **Statistic.** The same 20 dev prompts x 3 seeds, 200 tokens, exact table and `--exact-base`, with
  `--tape-order 2 --tape-stop 256 --tape-top 8 --tape-min 2 --tape-alpha 0.5`. Retention, late,
  name, distinct-3, copy-8, the text, the tape expert's EM weight and sole b/B, the val b/B of the
  enlarged mixture, the tape fit time, generation tok/s, and the generation-phase RSS.
- **Threshold.** Tape weight **> 0.01**, mix at most 0.02 b/B above the exact-base control's 1.6103,
  retention **>= 0.147** with **copy-8 < 0.15**, tape fit **< 60 s**.
- **Falsifier.** Weight <= 0.01 (the EM drops it), mix worse by > 0.02, retention < 0.147, or
  unchanged salad with no event-order link.
- **Scope.** One expert added; the table, prompts, seeds and exact row base are unchanged. The fit
  is counts and a sort, not a gradient or a token-stream fit. The key is a surface token id, so a
  paraphrase of the same event is a different key; this arm measures order over surface events, not
  over typed events. The fixed 50 test prompts stay unused.

### 6.14 Result: the tape carries order, the mixture ignores it

Same protocol, `--tape-order 2 --tape-stop 256 --tape-top 8 --tape-min 2 --tape-alpha 0.5`:

```sh
token_bank convex --fit ~/corpus/wp_train.tok --val ~/corpus/wp_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 1 --decay 64,512 --doc-discount 0.5 --alpha 0.5 \
  --sample 4 --threads 8 --exact-base \
  --tape-order 2 --tape-stop 256 --tape-top 8 --tape-min 2 --tape-alpha 0.5 \
  --prompt-file ~/corpus/wp20dev.txt --gen 200 --temp 0.7 --top-k 50 --seed <1..3> \
  --no-abstain --block-role --ledger --ledger-interval 40 \
  --out ~/corpus/wp_tape_o2_s<seed>.jsonl
```

| quantity | exact row | + tape 2 |
|---|---:|---:|
| val b/B, base / mix | 1.6424 / 1.6103 | 1.6424 / **1.6076** |
| tape weight / coverage | - | 0.0108 / 0.704 |
| tape sole b/B | - | -1.8817 |
| tape fit | - | 9.4 s (5,413,207 keys, 40.7% events) |
| retention, seed 1 / 2 / 3 | 0.1647 / 0.2005 / 0.1533 | 0.1424 / 0.1743 / 0.1753 |
| retention, mean | 0.1728 | 0.1640 |
| late retention | 0.1393 | 0.1324 |
| annotated name late | 0.9333 | 1.0000 |
| distinct-3 / copy-8 | 0.9955 / 0.000 | 0.9954 / 0.000 |
| generation, 3 seeds | 286.6 tok/s | 283.2 tok/s |
| max raw sum error | 0.000 | 7.0e-14 |

The tape is a real ordered state at the table level: `tape::tests::the_tape_key_carries_order`
fits `[a,b] -> c` and `[b,a] -> d` and reads `c` after `a,b` and `d` after `b,a`, and the fitted
table's 5.4M keys cover 70.4% of scored tokens. The mixture still gives it **0.0108**, and the
0.0027 b/B gain is the smallest of the four experts; the tape's sole read is -1.8817, i.e. 1.8817
b/B, worse than the base's 1.6424 (the table keeps the log's sign, as §6.12/§6.13 do). The prose does not move: retention 0.1640 is 0.0088 below the control, seed 1 is **0.1424**,
below the 0.147 human mean, and the text is the same salad (`It was a good man. He looked down at
the table, the doctor snatched away ... Powers were passed down through the ground and the knee on
the bottom of the pool party`). Late retention is 0.0069 lower. Name late is 1.0000 on the 5
annotated prompts.

The numeric threshold is mixed: weight 0.0108 (> 0.01) and mix 1.6076 are green, the fit is 16x
inside its budget, but seed 1 misses the retention floor and the mean does not beat the control.
The qualitative gain fails outright. The verdict is a refusal at the surface: order over token ids
is measurable and nearly valueless, because the corpus rarely revisits a two-event surface key and
the successor distribution under that key is close to the base. The proof's witness uses event
symbols; the fitted tape uses token ids, so the plot is only separated when the same two surface
tokens recur. The next arm is the same tape keyed on typed events (subject, verb, object), not a
longer surface order.

Artifacts: `bench/runs/wp-tape/run.log`, `bench/runs/wp-tape/rss.log` and
`bench/runs/wp-tape/wp_tape_o2_s{1,2,3}.jsonl`.

Inference footprint on the tape run: **1,999.0 MiB `VmRSS`, 1,995.2 MiB `RssAnon`** sampled at the
generation-phase boundary, 49 MiB under the 2 GiB cap. The tape table is the 220 MiB difference over
the 1,779.7 MiB exact-base run; a longer key or a larger `top` does not fit.

### 6.15 Result: the prompt-selected plan is legible, and it is retrieval

The suffix base cannot see the prompt premise across `Assistant:` (§6.14 and
`no_state_decoder_is_coherent16`), so the arm after it is a prompt-level carrier: the rare-cue
index ranks the training stories by the prompt's content tokens, the top opening is a plan with a
cursor, and the plan is a mixture expert (not a post-mixture blend). At each step its read is
`(held + alpha * base) / (mass + alpha)`; a cursor advances on its predicted token, re-syncs on the
last four output tokens, and dies after eight misses, at which point the expert is exactly the
exact row.

At 48.4M tokens the EM weight is **0.3674** and the 0.63/0.37 blend is still token-level salad
(`The laughterwon't stop. .oxo. The raindoesn't matter. I, the hospital bed.`). Fixed at weight
one, the plan is legible for the whole 200-token protocol:

| quantity | exact row | + plan, w=1 |
|---|---:|---:|
| retention | 0.1728 | 0.1761 |
| late retention | 0.1393 | 0.0436 |
| annotated name late | 0.9333 | 0.2222 |
| distinct-3 | 0.9955 | 0.9922 |
| copy-8 vs prompt | 0.0000 | 0.0000 |
| plan-copy-8 / longest run | - | **0.9550 / 131.9 words** |
| generation | 286.6 tok/s | 287.8 tok/s |
| inference `VmRSS` / `RssAnon` | 1,779.7 MiB | **1,764.0 / 1,760.2 MiB** |
| val b/B, base / mix | 1.6424 / 1.6103 | 1.6424 / 1.6541 |

The paragraph is coherent and it is the training story: 95.5% of continuation 8-grams are the
plan's, the first sixteen words match in order, and the longest run is 132 words. Inference peaks
at **1,764.0 MiB `VmRSS` / 1,760.2 MiB `RssAnon`** after the score pass frees the tune rows
(`bench/tools/rss_after.py`, marker `cap 3:`; command and output in
`bench/runs/wp-story/rss_after.txt`); the whole run's `VmHWM` is 2,242.5 MiB, the tune and table
build included, the same figure as the exact-row control's 2,233 MiB. The pre-registered
falsifier fires; the arm is **retrieval-copy**, not generation. Shortening the plan does not buy
non-copied coherence: spans 64 and 128 cut plan-copy to 0.2788 and 0.6146, and the exact row drifts
into a different story at the hand-off. A 4-gram count model does not carry a plot past its prime.

The Count-state proof covers the new read: `PlanRead.held_sum`, `PlanRead.prob_sum`,
`PlanRead.prob_eq_zero` and `PlanRead.prob_of_all_dead` are audited at
`{propext, Classical.choice, Quot.sound}` in `proof/corpus/AxiomAudit/Core.lean`; the build is the
scoped `lake build AxiomAudit.Core` on the box. The plan read's Rust body is in
`examples/token_bank/story.rs`, outside the extraction root, so those theorems are specifications.
`TokenKn::read_exact_count_at` is now an extraction root:
`TokenKnRefine.read_exact_count_at_spec` proves the depth selection, threshold and fallback over
the generated loop, and `read_exact_count_at_oov` covers the out-of-vocabulary branch. The selected
level's `PairTable::get` and the fallback `table_get` remain hypotheses for the stated reason:
`PairTable::get` consults a `HashMap` at the 255 saturation and Aeneas does not model it.

### 6.16 Result: the exact cut is the right read, and the hard key is why it loses b/B

The count attention head was built as the one-hot read the thread's §6.3 identity rules out: it
kept the argmax firing cell and emitted one token with a precision cap. `attn.rs` now carries the
exact cut instead: the selected key's continuation row `c(y)/(total)` over its earlier occurrences,
smoothed by the base with one pseudo-count. Two key selections were scored on the same WP val bank
and command as §6.15's one-hot row:

| count-attn read | sole b/B | EM weight | mix |
|---|---:|---:|---:|
| one-hot, precision-selected cell | **1.6185** | **0.3967** | **1.5786** |
| exact row, precision-selected cell | 1.8799 | 0.0271 | 1.5798 |
| exact row, count-selected cell | 2.4015 | 0.0069 | 1.5895 |
| exact row, offset 1, alpha 1 | 1.8877 | 0.0261 | **1.5776** |

The exact row is the correct conditional and it is a worse per-token expert. The cause is §6.5's
key gap, measured directly: a 1–2 token document key cannot say which earlier occurrence the query
means, so the row averages all of them. A rare key is one-hot and the read is unchanged; a common
key's row is broad, and the convex gate cannot sharpen it. The one-hot's b/B advantage is the
fitted key's calibrated top-1, not a better read. The row is the right retrieval read; the
per-token mixture needs the per-occurrence key (the long head is the only one in the bank, 1.6343
at 1.9% coverage) or a log-linear composition that uses the row's relative masses without paying
its absolute broadness.

The fourth row fixes the geometry: the read offset is one (an offset above one is the conditional
at a different horizon, not the token the mixture scores), the grid is 24 cells, and the base
smoothing is a pseudo-count dial. It is the correct shape and it is still a wash on the mix
(1.5776 against 1.5786). The same run's oracle row moves the target: the nine experts' per-token
ceiling is 1.3724 b/B, so the gate leaves 0.2052 b/B (13.0% of bits) on the table. The expert set
carries 0.270 b/B of selection gain over the base (1.6426); the 198-parameter gate captures 0.065
of it. The same gate lost 0.077 to the ceiling on TinyStories, so this is the larger leak and it is
40x the 0.005 b/B a head moves. The whole bank's ceiling is 0.17 b/B above the transformer probe,
so the next expert, not the next weight, has to close that part.

Logs: `bench/runs/bank/2026-12-01-bank-wp-row-selected.log`,
`bench/runs/bank/2026-12-01-bank-wp-count-selected.log`,
`bench/runs/bank/2026-12-01-bank-wp-row-a1.log`. The one-hot row is
`bench/runs/bank/2026-12-01-bank-wp.log`. Falsifier: the exact row's sole b/B is not below the
one-hot floor of 1.6185; the best variant is 1.6333 at alpha 32, so the exact row is refused as a
per-token expert under the convex gate, not as a read.

## 7. Next actions

1. The cut is measured (§6.7): exact table **3.6514** bits/token against CP **6.5031**; low-rank
   cut **8.8426** against the log-p control **8.5861**. The low-rank cut is dead. The owner
   decision is the exact table, deep prune off, compaction only: 551 MB, **1.6424** b/B,
   **1.78 GiB** inference on WritingPrompts (§6.8). Do not add the cut ALS to the mixture.
2. Once the corrected “Count Softmax” definition is fixed, remove `count_softmax.rs` and the
   `--soft*` / `--kn-res*` wiring in one change; update
   `bench/notes/2026-12-01-paragraph-goal.md` with the CP and residual negative results. Remove the
   `--cut` ALS probe with them.
3. The key probes are measured: long head (§6.11), class bigram (§6.12), sentence-state filter
   (§6.13) and the ordered event tape (§6.14). The tape carries order at the table level and buys
   0.0027 b/B at weight 0.0108, but it does not move the prose: retention 0.1640, seed 1 below the
   0.147 floor. The next arm is the same tape keyed on typed events, not a longer surface order.
   The fixed 50 test prompts stay unused until the configuration is frozen.
4. Proof lane: `Count.CountState` and `Count.TokenKn` build, and the scoped `#audit` probe is green
   on `{propext, Classical.choice, Quot.sound}`. The full `cd proof/corpus && lake build
   AxiomAudit.Core` completed on the box: 9,100 jobs, exit 0, and the exact-read rows print
   `{propext, Classical.choice, Quot.sound}`. The `TokenKn`/`TokenKnRefine` package builds in
   1,708 jobs, exit 0. The box has warm Mathlib at `~/lean31/packages/mathlib`; scratch packages
   `~/lean31/mknproof` and `~/lean31/tokenproof`; `~/bin/adg` is the heavy-job guard.
5. The next quality lever is the state, not the read or the key: the exact row clears retention,
   the class key covers every token and improves b/B by only 0.0093, and the long key fires on 1.9%
   of tokens and buys repetition. The table's **0.8982** b/B against TinyStories-33M's **0.4782** is
   a 1.88× local gap, but closing it does not carry an event across a sentence boundary.

## 8. Exact file references

- `examples/token_bank/count_softmax.rs` — the rejected CP mixture.
- `examples/token_bank/kn_residual.rs` — the rejected residual.
- `examples/token_bank/factor.rs` — cell snapshot and factorized fits/probes.
- `examples/token_bank/convex.rs` — CLI flags and orchestration (1,857 lines, over the 1,500 limit;
  the argument block is the extraction candidate for the next change).
- `examples/token_bank/mixture.rs` — expert indices, `convex_pass`, generation.
- `examples/token_bank/tape.rs` — the ordered event tape, fit/read and its three tests.
- `proof/corpus/Count/CountState.lean` — the permutation invariant, the P/Q witness and
  `no_state_decoder_is_coherent`.
- `proof/corpus/Count/TokenKn.lean` — `increment_swap_of_ne`: the extracted `ContextStat::increment`
  reaches the same count state under either order of two distinct observations.
- `src/token_kn.rs` — real MKN read and extraction source.
- `src/map/coord.rs` — `Addr`, `id = x·PHI`, `place = rotl(hi,32)^lo`, `unspread`; the
  `Z/2^64` ring and the one-`mulx` split.
- `src/cell.rs` — `Cell`, `Sigma` (σ=−1 elliptic, 0 parabolic, +1 hyperbolic), the two-slot ring.
- `src/map/hashtrinity/freq.rs` — `FreqMap`, `FreqLine`, group probe.
- `src/map/hashtrinity/mod.rs` — `Table`, `PROBE_CAP`, fold, faces.
- `proof/corpus/Security/HashDos.lean` — `build_linear_of_bounded_probes`,
  `build_bounded_by_n_squared`, `descent_can_be_wholly_blocked`.
- `proof/corpus/Security/HashDosCapped.lean` — `capped_build_cost_le`,
  `capped_below_quadratic`, `capped_table_bounds`.
- `proof/corpus/Closures/Engineering/RadixDescent.lean` — separation vs probe length.
- `proof/corpus/Closures/Engineering/CoordinateReadout.lean` — `resolve₂`, spinor depth 2.
- `/home/lucas/Workspace/lrw.com/content/posts/one-multiplication-three-geometries.md` — the
  trichotomy post.
- `/home/lucas/Workspace/lrw.com/src/figure/dial.ts` — `unit()`, `cone()`, `flow()`.
- `bench/notes/2026-12-01-paragraph-goal.md` — protocol, baselines, run history.
- `bench/notes/2026-11-28-count-ceiling.md` — ClimbMix ladder and 29.0M bigram table.
- `bench/notes/2026-11-29-nanochat-d24.md` — 0.7185 b/B, d24 recipe.
- `bench/notes/2026-11-30-architecture-cascade.md` — the three faces table
  (address parabolic / average elliptic / bind hyperbolic).
