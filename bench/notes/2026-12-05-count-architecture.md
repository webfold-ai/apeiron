# The count stack as it stands: every read, every equation, every number

The architecture in one sentence: **a convex mixture of twelve fixed count reads, each of which
returns a proper distribution over the 151,646-token alphabet for one candidate token, weighted by
twelve numbers fitted by EM (or by a 22-feature logistic gate), with no learned representation, no
latent state, and no gradient anywhere.**

Everything below resolves to a file and a line, or to a log under `bench/runs/bank/`. The measured
rows are 1.109B ClimbMix tokens, Qwen3-0.6B tokenizer, `val40` scored on 4,619,935 tokens.
The grade is `measured` for every b/B row; `model` where the note says so.

## 1. The pipeline, once per candidate token

```mermaid
flowchart TD
    T["token stream<br/>151,646 ids"] --> R["context ring<br/>last order-1 tokens"]
    T --> D["document caches<br/>DocCache · DecayCache ×2 · DocOrders ×6"]
    R --> KN["TokenKn fold<br/>4 levels + continuation unigram"]
    KN -->|"reads_view: 4 backoff values"| E1["base"]
    KN -->|"read_at depth 0,1"| E2["kn depth 0,1"]
    D --> E3["doc · decay 64 · decay 512<br/>doc 0 · doc 0+1 · doc 0+1+2<br/>doc 0+2 · doc 0+3 · doc 0+1+3"]
    E1 --> MIX
    E2 --> MIX
    E3 --> MIX
    W["12 EM weights<br/>or TokenGate θ"] --> MIX["convex mixture<br/>mix(y) = Σ w_k p_k(y)"]
    MIX --> G["stall gate<br/>optional"]
    G --> B["bits = −log₂ mix(y)"]
```

The loop body is `convex_chunk` (`examples/token_bank/mixture.rs`). Per position it does exactly
this, in order: build the context view, compute the gate feature vector, compute the weights, ask
every expert for `p_k(y)` at the **observed** target `y`, mix, and accumulate `−log₂`. Nothing is
computed over the vocabulary; there is no softmax and no normaliser at read time. Only the tune pass
(not the score pass) evaluates full rows.

That is the single most important structural fact: **the model is a pointwise scorer, not a
distribution former.** Each expert is independently normalised, and the mixer is a convex
combination of scalars, so the mixture is proper for free. It also means the model's cost per token
is `O(experts)` scalar reads, and its reach is bounded by what the twelve distributions already
contain.

## 2. The twelve experts and what each one alone is worth

Alone = that expert's own bits with every other weight at zero, on the same 4.62M score tokens.
Coverage = the fraction of positions where it is not degenerate (document caches only fire once the
document has seen something).

| # | expert | what it conditions on | sole b/B | coverage | wins |
|---|---|---|---:|---:|---:|
| 0 | base | KN backoff over the last 3 tokens, 4 levels | 1.5080 | 1.000 | 2,193,921 |
| 1 | doc | the document's own bag of tokens | 2.5465 | 0.592 | 181,128 |
| 2 | decay 64 | that bag under `e^{−(t−last)/64}` | 2.3781 | 0.592 | 254,406 |
| 3 | decay 512 | the same at `τ = 512` | 2.4892 | 0.592 | 79,804 |
| 4 | doc 0 | document bigram | 1.4488 | 0.241 | 610,029 |
| 5 | doc 0+1 | document trigram | 1.4450 | 0.125 | 186,619 |
| 6 | doc 0+1+2 | document 4-gram | 1.4592 | 0.069 | 63,044 |
| 7 | doc 0+2 | skip-gram `(t−2, t)` | 1.4626 | 0.089 | 45,837 |
| 8 | doc 0+3 | skip-gram `(t−3, t)` | 1.4743 | 0.067 | 54,701 |
| 9 | doc 0+1+3 | skip-gram `(t−3, t−1, t)` | 1.4693 | 0.049 | 9,477 |
| 10 | kn depth 0 | the unigram level of the fold only | 2.8751 | 1.000 | 230,419 |
| 11 | kn depth 1 | the bigram level of the fold only | 1.7604 | 1.000 | 710,548 |

Source: `bench/runs/bank/2026-12-04-gain/cut4-count-231m.log` (rows 17–38). The corpus unigram is
2.5168 b/B, so every expert except `kn depth 0` is genuinely reading context, and the three
best-alone experts (doc 0, doc 0+1, doc 0+2) are all document-local and all cover under a quarter of
positions.

Two facts jump out of that table and they matter for what you design next:

- **The best single expert covers 24% of tokens.** Its 1.4488 is on those 24%; a model that only
  had the corpus table scores 1.5080 everywhere. The document is the strongest information source
  in the stack, and it is the narrowest.
- **Nine of the twelve are the same object.** `doc`, the two decays, and the six patterns are all
  "a table keyed by something, smeared back to the base". Only experts 0, 10, 11 (the corpus fold)
  and 4–9 (the document fold) are different *kinds* of conditional; the rest are smoothings of those
  two kinds.

## 3. The corpus fold: `TokenKn`

Four levels (unigram, bigram, trigram, 4-gram) plus a continuation unigram at the base. Each level
is a hash table of `(context, successor) → count` in one byte, with a `HeadTable` overflow, 9 B/slot
(`src/token_kn.rs`). Discounts are Chen–Goodman count-of-counts per level, derived once after the
fit.

The read, one level at a time:

$$
p_d(y \mid x) \;=\; \frac{\max\bigl(n_d(x,y) - D_d(n_d(x,y)),\, 0\bigr)}{N_d(x)}
\;+\; \frac{\delta_d(x)}{N_d(x)}\, p_{d-1}(y \mid x)
$$

say: p sub d of y given x equals the max of n sub d of x y minus D sub d of n sub d of x y and zero, all over N sub d of x, plus delta sub d of x over N sub d of x, times p sub d minus one of y given x

means: the seen counts at level `d` keep their excess over the absolute discount and are renormalised by the level's own context total; the mass that the discounts removed, `δ_d`, is handed to the next-shorter level.

With the backoff mass written out:

$$
\delta_d(x) \;=\; D_1 n_1(x) + D_2 n_2(x) + D_3 n_3(x),
\qquad
D_k \;=\; k - (k+1)\,Y\,\frac{n_{k+1}}{n_k},
\qquad
Y = \frac{n_1}{n_1 + 2 n_2}
$$

say: delta sub d of x equals D sub one n sub one plus D sub two n sub two plus D sub three n sub three; D sub k equals k minus k plus one times Y times n sub k plus one over n sub k; Y equals n sub one over n sub one plus two n sub two

means: `n_j(x)` counts the successors of context `x` seen exactly `j` times; `Y` is the Chen–Goodman smoothing constant and `D_k` the discount applied to a successor seen `k` times, estimated from the level's own count-of-counts so that the mass removed equals the mass the type counts say was unseen.

The base is the continuation unigram — the number of **distinct contexts** a token follows, not its
raw frequency:

$$
p_0(y) \;=\; \frac{c_{\text{cont}}(y) + \alpha}{C_{\text{cont}} + \alpha V},
\qquad \alpha = 0.5,\; V = 151{,}646
$$

say: p sub zero of y equals c sub cont of y plus alpha, over C sub cont plus alpha times V

means: the unigram level is the Kneser–Ney type-count estimate — a token that follows many different words is likely after an unseen context — smoothed with `α = 0.5` over the vocabulary.

`reads_view` returns all four partial probabilities at once, `[p_0, p_1, p_2, p_3]`, because each
is a proper distribution on its own. That is what lets `kn depth 0` and `kn depth 1` be separate
experts without a second table: they are entries of the same array.

The exact read — no discount, no interpolation, the row itself — is
`read_exact_view_at`, `n/total` at the deepest level reaching `min_total`. It is used for generation
and as the domain of the copula, never for the score.

## 4. The document tier: nine reads over one stream

All nine document experts read tables that are **per-document and rebuilt at every document
boundary** (`reset()` at the top of `convex_chunk`). There is no cross-document learning here at all;
a document is a hard reset.

### 4.1 The bag

`DocCache` holds `count_d(t)` and `n_d` for the current document.

$$
p_{\text{doc}}(y) \;=\; \frac{c_d(y) + \alpha\, p_0(y)}{n_d + \alpha}
$$

say: p sub doc of y equals c sub d of y plus alpha times p sub zero of y, over n sub d plus alpha

means: the document's own frequency of `y`, smoothed with `α` pseudo-observations of the corpus read — so a document that has said nothing yet returns the corpus read exactly, and the document takes over as it fills.

`α = 0.5` here and in every other head (`ALPHA` in `examples/token_bank/main.rs:81`), so all twelve
distributions are smoothed against the *same* base and the mixture cannot be pushed off-support by
one head's zero.

### 4.2 The two decays

`DecayCache` replaces the bag with a kernel over time. A cell stores `(n, last)`; the mass is
maintained incrementally as `M ← M e^{−1/τ} + 1`.

$$
p_\tau(y) \;=\; \frac{n_y\, e^{-(t - \ell_y)/\tau} + \alpha\, p_0(y)}{M_\tau + \alpha},
\qquad M_\tau = \sum_{y'} n_{y'}\, e^{-(t - \ell_{y'})/\tau}
$$

say: p sub tau of y equals n sub y times e to the minus t minus ell sub y over tau, plus alpha times p sub zero of y, over M sub tau plus alpha

means: each token contributes its count decayed by how long ago the document last said it; `τ = 64` is a phrase-scale memory and `τ = 512` a paragraph-scale one, and the pair are two different smoothing widths of the same evidence rather than two informations.

`τ = 64` alone beats `τ = 512` alone (2.3781 against 2.4892) and both lose to the document bigram:
recency of a *bag* is weaker than order.

### 4.3 The six pattern counts

`DocOrders` keys a table by an arbitrary set of offsets back from the next token. A pattern is the
list of offsets; `[0,1]` is the bigram, `[0,2]` the skip-gram over one gap, `[0,1,3]` skips distance
two. The read is absolute discounting against the same base:

$$
p_\pi(y) \;=\; \frac{\max(c_\pi(y) - D,\, 0)}{N_\pi} \;+\; \frac{D\, T_\pi}{N_\pi}\, p_0(y)
$$

say: p sub pi of y equals the max of c sub pi of y minus D and zero, over N sub pi, plus D times T sub pi over N sub pi times p sub zero of y

means: the pattern's own successor counts, discounted by `D = 0.5` per seen type, with the removed mass `D·(types)` returned to the corpus read — exact on a document-local table because every stored count is at least one.

Six patterns are live: `0`, `0+1`, `0+1+2`, `0+2`, `0+3`, `0+1+3`. The hash key is
`mix(context ^ mix(token))` over a 64-bit finaliser, so a collision is bounded by the document's few
thousand distinct contexts, not the corpus.

Why only these six: `0+1` and `0+1+2` are the contiguous orders the corpus fold already has, and
they win *on documents only because the corpus fold cannot carry a document-specific row*; `0+2`,
`0+3`, `0+1+3` are the non-contiguous ones, which no n-gram table of any kind can index — the
pattern table is the only place in the architecture where a skip-gram exists.

### 4.4 The reverse read

The one read in this section that is **not** document-local; it is here because it is the only other
normalisation of the corpus pair counts. A second pass over the same bigram table, taken over the
successor instead of the predecessor (`TokenKn::reverse_norms`, `reverse_prob`):

$$
p_{\text{rev}}(y \mid u) \;=\; \frac{p_1(y)\, p(u \mid [y])}{z_u},
\qquad z_u \;=\; \sum_{y'} p_1(y')\, p(u \mid [y'])
$$

say: p sub rev of y given u equals p sub one of y times p of u given the context y, over z sub u; and z sub u is the sum over y prime of p sub one of y prime times p of u given y prime

means: score a candidate `y` by how plausible `y` is as a word *and* how well `y` predicts the token that actually just occurred — a backward bigram, normalised exactly once per observed predecessor so the result is still a distribution over `y`.

This is the only read that keys on `(candidate, successor)` in the reverse direction, and it costs
`O(V²)` once at fit time and `O(1)` at read time. **No measured arm includes it**: it is a
`--reverse` expert with zero b/B rows, so nothing here says whether the backward conditional carries
what the forward one does not. It is the cheapest untested read in the tree.

### 4.5 What is *not* in the 12 but is in the tree

These exist, have arms, and are off by default. Each is a different *kind* of conditional, and this
is the list to read if you are looking for the placed-but-unused capacity:

| module | conditional | read | status |
|---|---|---|---|
| `phase.rs` + `attn.rs` | elliptic cell of the rotated sign bundle | `(n(cell,y)+αp₀)/(N+α)`, pooled over the window by a Poisson kernel | in tree, no arm |
| `suffix.rs` | longest suffix present in the fit stream, to order 64 | exact count of the matched range | generation-only, no arm |
| `long_head.rs` | document self-match over keys 4/8/12/16 | `(n(y)+αp₀)/(n+α)` | in tree, no arm |
| `class_read.rs` | hard word class then word-in-class | `p(c_w\|c_u)·p(w\|c_w)` | in tree, no arm |
| `tape.rs` | ordered subsequence of content words | Misra–Gries top-16 + residual | in tree, no arm |
| `plan.rs` | HMM over sentence clusters, forward filter | `Σ_s q_s (emit+αp₀)/(N_s+α)` | in tree, no arm |
| `low_rank.rs` | log-bilinear over last `k` embeddings | `softmax(b + Σ E_j[x_j]·V)` | `model`, no arm |
| `count_softmax.rs` | mixture of `d` multinomials over count cells | `Σ_z a_z(x) v_z[y]` | `model`, no arm |
| `kn_residual.rs` | log-linear correction on the KN row | `p_KN e^{s}/Z` | `model`, no arm |
| `turns.rs`, `relation.rs`, `story.rs` | retrieved spans, copula answers, story plans | slot/span reads | generation-only |

Nine of those ten are *count or retrieval* mechanisms; three (`low_rank`, `count_softmax`,
`kn_residual`) are learned, and all three are fitted by alternating least squares or EM on the
**count tensor**, never on the token stream, and none has a measured b/B row. The one learned member
that was ever scored is not here: `tilt.rs` (Mamba-3, 1,215,024 parameters) reached 1.5089 alone
against the base read's 1.5080 and moved the 13-expert mixture 0.0002 the wrong way, and it is
removed (`2026-12-05-count-transformer-mamba.md`). So the learned side of this architecture has
exactly one measurement, and it is a failure at 1/7000 of the corpus.

## 5. The mixture: the only learned object in the measured stack

### 5.1 The convex read

$$
p(y \mid x) \;=\; \sum_{k=0}^{11} w_k\, p_k(y \mid x),
\qquad \sum_k w_k = 1,\; w_k \ge 0
$$

say: p of y given x equals the sum over k from zero to eleven of w sub k times p sub k of y given x, with the weights non-negative and summing to one

means: a per-token convex combination of twelve proper distributions, so the result is proper by construction; the model spends its parameters on how much to believe each expert, never on reshaping one.

### 5.2 The EM step

$$
w_k \;\leftarrow\; \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \frac{w_k\, p_k(y_t \mid x_t)}{\sum_j w_j\, p_j(y_t \mid x_t)}
$$

say: w sub k is set to one over the size of the tune set, times the sum over tune positions of w sub k times p sub k of y sub t given x sub t, over the sum over j of w sub j times p sub j

means: the responsibility of expert k at each tune position — its share of the mixture's probability on the token that actually occurred — averaged over the tune half. It is a fixed point of the mixture likelihood, has no learning rate, and cannot leave the simplex.

`rows_bits` is the objective, `−Σ log₂ mix` over sampled rows, and `convex` refuses a tune run whose
EM raises it (`convex.rs:1374`, `EM raised the tune bits`). The bucket fit reuses the same step per
bucket; `fit_stall` searches the stall gate on the same rows.

### 5.3 The two conditioners on top of the weights

**Buckets.** The tune rows are partitioned by one of three keys — `load` (how many caches are live),
`pos` (`position/256`), or `kn` (the depth the context matched) — and one weight vector is fitted per
bucket, up to 16. That is a piecewise-constant gate with `buckets × 12` parameters, fitted by the same
EM. Under `--token-gate` the bucket weights are dead code: `convex_pass` reads
`match gate { Some(gate) => gate.weights(..), None => weights[bucket] }`, so the two conditioners are
exclusive by construction.

**The token gate.** A 22-feature multinomial logistic over the experts, initialised at the EM weights
so it can only improve on the tune half:

$$
w_k(x) \;=\; \frac{\exp\!\bigl(\theta_k^\top f(x)\bigr)}{\sum_j \exp\!\bigl(\theta_j^\top f(x)\bigr)}
$$

say: w sub k of x equals e to the theta sub k transpose f of x, over the sum over j of e to the theta sub j transpose f of x

means: the twelve weights are a softmax over experts of a linear function of 22 causal features — depth, document load, decay mass, orders present, position, repeat rate, and the count-attention read's agreement and weight — fitted by Adam with L2 on held-out tune rows.

The gate is the only place in the measured architecture where the mixture depends on the input, and
its entire measured worth is **0.0024 b/B** (1.3518 → 1.3494): 1% of the available oracle gap.

### 5.4 The stall gate

A post-hoc convex blend toward the base, conditioned on how much more likely the previous token was
under the document than under the corpus:

$$
\text{mix}' \;=\; (1-\beta)\,\text{mix} + \beta\, p_0
\quad\text{when}\quad
\log_2 \frac{p_{\text{doc}}(y_{t-1})}{p_0(y_{t-1})} \lessgtr \theta
$$

say: the mix prime equals one minus beta times the mix plus beta times p sub zero, when log base two of p sub doc of y sub t minus one over p sub zero of y sub t is less than or greater than theta

means: when the previous token was far more (or far less) likely under the document than under the corpus, pull the read back toward the corpus by a fixed fraction; `β` and `θ` are searched on the tune rows. It is a two-parameter hedge, not a model.

## 6. What costs what

| stage | per position | per vocabulary row |
|---|---|---|
| context fold | `O(order)` = 4 hash probes | — |
| `reads_view` | `O(order)` = 4 probes | — |
| nine document reads | 9 hash probes, 1 `exp` per live decay cell | — |
| twelve `p_k(y)` | `O(1)` each by token id | — |
| gate | `O(experts · features)` = 264 multiply-adds | — |
| mix | 12 multiply-adds | — |
| **total** | **~40 probes, ~300 flops** | **0** |

One vocabulary-wide softmax is 151,646 multiply-adds: 400× the entire measured stack's per-token
arithmetic. That asymmetry is the architecture's selling point and the reason a neural member was
such an odd fit — the removed `tilt.rs` carried 1.2M parameters whose readout alone was 8× the
stack's per-token cost.

Fit: two walks over 1.109B tokens (176 s on 8 vCPU EPYC), a discount derivation, EM on 1.16M tune
rows, and the optional 231.2M-pair ranking walk. Command wall 3:44. Table 5.126 GB at 9 B/slot over
231,203,669 pairs; fit RSS 11.3 GiB. No GPU, no gradient, no checkpoint, no float weights except 12.

## 7. The numbers, and the shape of the gap

### 7.1 The four boundaries of the whole system

```mermaid
flowchart LR
    A["corpus unigram<br/>2.5168 b/B"] --> B["base expert alone<br/>1.5080"]
    B --> C["12-expert mixture<br/>1.3518"]
    C --> D["+ token gate<br/>1.3494"]
    D --> E["per-token best of 12<br/>oracle 1.1070"]
    E --> F["unmeasured: a 13th<br/>kind of conditional"]
    F --> G["target 0.9<br/>33.4% below 1.3518"]
```

The distances, which are the only three numbers that matter for choosing a paradigm:

| interval | b/B | bits/token | share of the 1.3518 → 0.9 gap |
|---|---:|---:|---:|
| mixture → gate | 0.0024 | 0.010 | 0.5% |
| gate → oracle (the row-read ceiling) | 0.2424 | 1.050 | 53.6% |
| oracle → 0.9 | 0.2070 | 0.896 | 45.8% |
| **total** | **0.4518** | **1.956** | **100%** |

The split is **54 / 46**, not the 87 that an earlier draft of this note printed. Two things follow,
and the second is the one that matters:

1. **The oracle bounds every row read, not only convex mixes.** Take any predictor that turns the
   twelve values at one token into one number, write its output as a weighted power mean, and the
   bound is immediate:

$$
\text{bits}_{\text{row}} \;=\; -\log_2 P_r\bigl(p_1(y), \dots, p_{12}(y)\bigr)
\;\ge\; -\log_2 \max_k p_k(y),
\qquad P_r = \Bigl(\sum_k w_k\, p_k(y)^{r}\Bigr)^{1/r}
$$

say: bits of the row equals minus log base two of P sub r applied to p sub one of y through p sub twelve of y, which is at least minus log base two of the maximum over k of p sub k of y, where P sub r is the sum over k of w sub k times p sub k of y to the r, all to one over r

means: the code length of any predictor that reads the twelve expert values and returns one scalar is a weighted power mean of them at some exponent r, and a power mean never exceeds the largest input, so the predictor can never be shorter than the best single expert — the oracle is its floor.

That covers the convex mixture (`r = 1`), the log-linear pool (`r → 0`, the geometric mean at
`p ∝ Π p_k^{w_k}/Z`), the arithmetic-to-geometric interpolation on `β`, the gate, buckets, stacking,
and any net that eats the row. **No mixer design can pass 1.1070**; the only way below it is a
number in the row that is not a function of the other twelve.
2. **The 0.2424 is an upper bound dominated by selection noise, not available capacity.** The oracle
   takes a maximum over twelve estimates, so it gains from noise alone. Two measurements say how
   much:

| evidence | oracle movement | realized movement | collected |
|---|---:|---:|---:|
| 12 → 16 experts, same gate over both | −0.0157 | −0.0001 | 0.6% |
| eight **content-free** leaves vs the best-leaf oracle | +0.1906 | +0.1842 reproducible without content | 96.6% |
| 22-feature gate on 12 experts | — | 0.0024 | 20% |

The `a6` row is the direct measurement on this architecture: four extra experts bought 0.0157 of
oracle headroom and the fitted gate spent 0.0001 of it. At that collection rate the whole 0.2424 is
worth 0.0015 b/B. The partition control says the same from another construction: 96.6% of a
best-of-k oracle gain is reproduced by folds that contain no content at all. If ~95% of an oracle
headroom is noise, the information inside the hull is **≤ 0.012 b/B (2.7% of the gap), and the gate
already holds 0.0024 of it.**

So the honest reading of "inside the experts" is not "54% of the target sits in the mixture you have
not tuned yet". It is: **54% is the absolute ceiling of the entire row-read family, the measured rate
of collecting it is 0.6-20% of a budget that is itself mostly noise, and 46% needs information that
does not exist anywhere in the stack.**

### 7.2 The order ladder: the last lever that worked, now exhausted

| depth reached | base alone | mixture | gain over base |
|---|---:|---:|---:|
| cap 0 (unigram) | 2.8751 | 2.2906 | +0.9388 |
| cap 1 (bigram) | 1.7604 | 1.5716 | +0.2198 |
| cap 2 (trigram) | 1.5422 | 1.3938 | +0.0420 |
| cap 3 (4-gram) | 1.5080 | 1.3518 | 0.0000 |

A fifth level buys 0.0155 unpruned (1.3363) or 0.0063 pruned (1.3455) at 13.2 GB. The ladder's
fourth step bought 0.042; the fifth buys a third of that at 2.6× the table. The next order is
smaller again, and the suffix array — the limit of this ladder, order 64 — has never been scored.

### 7.3 Where the bits are

Two cuts of the same 4.62M tokens. The first splits by whether the document has seen the context
before; the second by how surprised the model is.

| slice | tokens | base b/t | mix b/t | share of bits |
|---|---:|---:|---:|---:|
| doc-covered | 2,736,778 (59.2%) | 5.6053 | 4.4037 | 44.6% |
| novel | 1,883,157 (40.8%) | 7.8623 | 7.9510 | 55.4% |

| surprise threshold | tokens above | bits above |
|---|---:|---:|
| ≥ 1 b/t | 86.96% | 98.94% |
| ≥ 2 | 75.81% | 96.09% |
| ≥ 4 | 55.92% | 86.05% |
| ≥ 8 | 29.26% | 59.48% |
| ≥ 16 | 3.62% | 11.09% |

Two structural readings:

1. **The split is token repetition, not text novelty.** The predicate is
   `present[1] = doc_cache.count(y) > 0` (`mixture.rs:323`): a token is "doc-covered" when **the
   target token has already appeared in this document**, and "novel" when it has not. So 59.2% of
   tokens are second-or-later occurrences and 40.8% are first occurrences in the document — not
   unseen text, since a first-occurrence token can be perfectly predictable from context.

   On that split the stack does exactly what a copy machine does: 4.4037 b/t on repeats, 7.9510 on
   first occurrences, and *worse than base* (7.8623) on the latter, because nine of twelve reads
   are silent there and only add mixture variance. The 0.9 target requires the novel slice to fall
   from 7.951 to 3.16 b/t — a **60% cut on first-occurrence tokens** — with the repeat side frozen
   at its 2.609 b/t of the 5.853 total, because it cannot contribute a negative share.
2. **The stack has no `≥4 b/t` mechanism.** 56% of tokens sit above 4 b/t and carry 86% of the bits;
   29% sit above 8 b/t and carry 59%. Any lever that only sharpens the already-confident half is
   capped at 14% of the bits.

## 8. The six things this architecture is, stated so you can attack them

1. **Pointwise, not global.** Every expert is asked only `p(y)` for the token that occurred. There is
   no joint distribution over tokens, so nothing can reason about a *sequence* under the model —
   no beam, no lookahead, no consistency constraint.
2. **Independent, not coupled.** Twelve distributions enter a single-layer convex mix. There is no
   hierarchy, no inter-expert message passing, and no expert whose input is another expert's read.
   The 1.1070 oracle is the ceiling of that fact — and, since a power mean is bounded by a maximum,
   of every other row read too.
3. **Stateless across documents.** Nine of twelve experts reset at every boundary. Cross-document
   information exists only in the corpus fold, which is why the novel slice is bad.
4. **Identity-keyed, not similarity-keyed.** Every read is a hash probe on a token tuple. A context
   one token different is a different row with no shared estimate. The only similarity mechanism in
   the tree (`class_read`, `phase`, `low_rank`) has no arm.
5. **Bounded by exact memory.** 231M pairs at 9 B/slot = 5.13 GB covers 42% of the uncut 4-gram
   pairs. The pair budget is the model's one first-order capacity dial and it is worth 0.0141 b/B
   between 100M pairs (1.3659, 3.75 GB) and 231.2M (1.3518, 5.13 GB) — 2.3× the table for 1% of the
   score. The table is a lever on bytes, not on bits toward 0.9.
6. **One learned scalar per expert.** Twelve numbers, or 264 for the gate. Nothing in the measured
   stack is fitted against the loss except the mixing proportions, and the gate's 22 features move
   0.0024 b/B — so the *information* the mixer sees is nearly exhausted, and what is left is not a
   better mixer but a different conditional.

## 9. What a paradigm for this problem has to satisfy

The arithmetic, before any taste:

$$
\text{bits}_{0.9} = 0.9 \times 20.0\,\text{MB}
\;\Rightarrow\;
\frac{27.0 - 18.0}{27.0} = 33.4\%\ \text{cut}
\qquad
\text{bits}_{0.7}:\ 48.2\%\ \text{cut}
$$

say: the bits at the 0.9 target equal 0.9 times 20 megabytes, so the cut is twenty-seven minus eighteen over twenty-seven, which is thirty-three point four percent; the 0.7 target is a forty-eight point two percent cut

means: at 4.33 bytes per token the score is 27.0M bits today and 18.0M is the target, so the model must lose a third of its remaining bits — not a few thousandths.

Three routes exist and they are exhaustive:

| route | what must be true | status |
|---|---|---|
| **collect the mixing gap** | an input-dependent mixer beats convex by >0.05 b/B | refuted: gate 0.0024, buckets dead under it, folds add headroom the gate cannot spend (oracle −0.0157, realized +0.0001) |
| **add information no current expert carries** | a 13th *kind* of conditional worth ≥0.896 b/t, so the 13-expert oracle falls to 0.9 | untested in every case that has a module in the tree |
| **replace the estimator, not add to it** | a model that beats 1.3518 outright, with its own fit budget | no learned expert in this repo has a b/B row at all |

The refuted list is import: it is what makes the second and third routes the only ones left.

- **Reweighting**: per-context discount monotone-worse (1.3526/1.3520/1.3518 for κ=1/4/16); the
  gate 0.0024; 16 experts gain the *oracle* 0.0157 and the mixture 0.0001.
- **Conditioning on retrieval/selection**: document partition signal 0.0063 b/B at 48.4M tokens,
  router at chance (13.5% vs 12.5%), best-leaf oracle is winner's curse (eight content-free leaves
  give +0.184 of the +0.190).
- **A learned recurrent member at this budget**: Mamba-3-shaped, 1.2M params, 150K fit tokens →
  1.5089 alone against the base's 1.5080, mixture +0.0002 the wrong way, ceiling −0.0001. Full-shard
  fit is 156 h on the box (1,969 tok/s), so the subsample was the only affordable arm.
- **More order**: 0.0155 for a fifth level, 0.0063 pruned, at 2.6× the table.

Two calibrations of that 0.896 b/t, because it is the only number that decides a candidate:

- **It is 1.33× the entire document tier.** The nine document experts move the doc-covered slice
  from 5.6053 to 4.4037 b/t on 59.24% of tokens, worth **0.712 b/t** gross, **0.676 b/t** net of the
  0.036 they lose on the novel slice. The new information must beat everything a per-document table
  can extract, and it has to do it where the document table is worth nothing.
- **It has to land on the novel side.** With the doc slice frozen at 2.61 b/t of the 5.85 total, the
  novel slice must fall from 7.951 to 3.16 b/t: a 60% cut on 41% of tokens, because the doc side
  cannot contribute a negative share.

### The untested surface, ranked by what it would tell you

| mechanism | why it is a different kind of conditional | in tree? | bar |
|---|---|---|---|
| longest-suffix / ∞-gram | unbounded context, exact counts; the ladder's true limit | `suffix.rs`, generation-only | 0.005 b/B |
| semantic smoothing over a neighbour index | the first read that pools *different* contexts by similarity | none | 0.005 b/B |
| elliptic cell + Poisson pool (count attention) | pools the window by a metric, not by identity | `attn.rs`, no arm | 0.005 b/B |
| ordered event tape | order over the content subsequence, not the surface | `tape.rs`, no arm | 0.005 b/B |
| sentence-state HMM filter | a latent state that outlives the surface window | `plan.rs`, no arm | 0.005 b/B |
| log-linear mixer (product, not sum) | sharpens instead of averaging; needs a candidate cut | `kn_residual.rs`, `model` | 0.005 b/B |
| a fitted estimator on the token stream | replaces 1.3518 rather than adding to it | none; the three learned modules all fit the count tensor | must beat 1.3518 outright |

## 10. The bar, stated once

The pre-registration for every arm above is **0.005 b/B against 1.3518 on the 1.109B `val40`
split**. That is 1.1% of the 0.4518 gap, or 0.022 b/t. An arm that returns less than that has not
been distinguished from the noise the stack already sits in: the gate's own 0.0024 is inside the
0.005 bar and is reported as such.

## 11. The floor of the current fold

The claim "one fold under this constraint is the floor" is three claims with three different grades,
and it is worth keeping them apart because only the first is a theorem.

### 11.1 Where the collected gain came from

In one coordinate: unigram → target is 2.5168 → 0.9, a possible reduction of 1.6168 b/B. The fold
currently sits at 1.3518, so it has collected 1.1650 of that, which is **72.05% of the way to the
target**. The collected part decomposes almost entirely into two objects:

$$
\underbrace{2.5168 - 1.3518}_{1.1650 \text{ collected}}
\;=\; \underbrace{(2.5168 - 1.5080)}_{1.0088\ \text{corpus fold, } 86.6\%}
\;+\; \underbrace{(1.5080 - 1.3518)}_{0.1562\ \text{document tier, } 13.4\%}
$$

say: two point five one six eight minus one point three five one eight, which is one point one six five zero collected, equals two point five one six eight minus one point five zero eight zero, which is one point zero zero eight eight and is the corpus fold at eighty six point six percent, plus one point five zero eight zero minus one point three five one eight, which is zero point one five six two and is the document tier at thirteen point four percent

means: of the total improvement already banked over the unigram, 86.6% has a single source — the four-level corpus n-gram fold — and 13.4% has the nine document reads; nothing else in the measured stack contributes, so any new mechanism is not competing with a crowded field.

### 11.2 The three claims

| claim | evidence | grade |
|---|---|---|
| no row read passes 1.1070 | power mean ≤ maximum, §7.1 | proved |
| the realized mixer is 0.0024 from optimal mixing of these twelve | `a4-gate.log` | measured |
| no read in the count/pattern/reverse/suffix family passes a new floor | residual arguments below | conjecture, test specified |

The third claim is the one that matters and the one that is *not* established. What backs it is not
a proof but the pattern: eight arms from that family returned 0.0001–0.0155 b/B, and each failed for
the same structural reason — a function of the same context identity cannot add information to a
read of that context identity.

### 11.3 The stated test

The floor is falsifiable and cheap. Partition the 4,619,935 score tokens into confidence bins by the
model's own predicted bits, and within each bin compare the realized residual
$H_{\text{real}} = \frac{1}{N}\sum_t -\log_2 p(y_t \mid x_t)$ against the residual of the same rows
with the target token permuted within bin, $H_{\text{shuffle}}$. If $H_{\text{real}} \approx
H_{\text{shuffle}}$ at every bin, the context carries no information the fold has not spent, and no
identity-keyed read can help. A single bin where the two separate on held-out data is an arm worth
running.

$$
\Delta_{\text{res}}(b) \;=\; H_{\text{shuffle}}(b) - H_{\text{real}}(b)
\;\ge\; 0.005 \cdot 4.33 \;\text{b/t} \;\Longrightarrow\; \text{run the arm}
$$

say: delta of the residual at bin b equals H shuffle at b minus H real at b, and if it is at least zero point zero zero five times four point three three bits per token, run the arm

means: the headroom inside bin b is the gap between the model's actual code length and the code length it would get with the targets shuffled inside that bin, since after shuffling the context can no longer help; if that gap is worth as much in bits as the project's bar, the context is under-read there and a new read of the same family has somewhere to go.

This test has never been run. It uses artifacts already on disk and needs no new fit, so it is the
cheapest thing on this list, and it is the one that would settle "is 1.3518 the floor of this
family" before another member is built against it.

## 12. Uncapping the mixer: two different acts, one of them bounded

"Uncap the mixer" is two proposals with different ceilings, and conflating them is what makes the
question look already answered by §7.1.

### 12.1 Per-context weights (does not escape the bound)

Make the mixture weights depend on the context instead of on 22 features:

$$
p(y \mid x) \;=\; \sum_{z=1}^{d} a_z(x)\, v_z[y],
\qquad a(x) \;=\; \operatorname{softmax}_z\Bigl(\log \lambda_z + \sum_{j=0}^{k-1} \log u_j\bigl[z, x_{t-1-j}\bigr]\Bigr)
$$

say: p of y given x equals the sum over z from one to d of a sub z of x times v sub z of y, where a of x is the softmax over z of log lambda sub z plus the sum over j from zero to k minus one of log u sub j of z and x sub t minus one minus j

means: each candidate token gets a mixture of `d` learned output distributions, and the mixing proportions are chosen by the context through one factor per history position; every factor is a probability vector, so the read is a distribution with no partition function to compute.

This is the operator in `count_softmax.rs`, and it is **built, fitted, and thrown away**:
`fit_factors` fits it behind `--soft`, prints the EM loss, and `factor.rs:369` returns
`Factors { low_rank }` — the fitted model never reaches the mixture. There is no `--count-softmax`
expert, so the operator has no b/B row. That is a missing wire, not a missing idea.

Its size at the defaults (`soft_d = 48`, `kn_order = 4`):

$$
\text{params} \;=\; k V d + V d + d \;=\; 3 \cdot 151{,}646 \cdot 48 + 151{,}646 \cdot 48 + 48 \;=\; 29{,}116{,}080
$$

say: params equals k times V times d plus V times d plus d, which is three times one five one six four six times forty eight plus one five one six four six times forty eight plus forty eight, which is twenty nine million one hundred sixteen thousand and eighty

means: the position factors, the output factor and the mixture weights together are 29.1M f32, 116.5 MB — six times smaller than the count table, fitted by EM in a 55 s budget over 8M cells, with no step size and no gradient.

Feasibility check against the obvious naive reading: a mixture of multinomials with **one component
per count cell** is `10.3M contexts × 151,646` = 1.56×10¹² entries and is ruled out by arithmetic, not
taste. The rank-`d` factorisation is what makes the same operator 29M. Any "fully unconstrained
mixer" proposal has to name its rank.

As a **thirteenth expert** in the convex mix it is bounded by the same §7.1 rule as the other twelve.
It is still worth fitting first, because it is the only member whose weights are a function of the
*context* rather than of a single table row, and because it costs 55 s to find out.

### 12.2 Per-candidate weights (the one that escapes the bound)

The bound in §7.1 compares, at the target token, one number per expert. It says nothing about a
predictor whose weights are a function of the candidate, because then the normaliser couples the
candidates:

$$
p(y \mid x) \;=\; \frac{P_{r(y)}\bigl(p_1(y), \dots, p_m(y)\bigr)}{Z(x)},
\qquad Z(x) \;=\; \sum_{y'} P_{r(y')}\bigl(p_1(y'), \dots, p_m(y')\bigr)
$$

say: p of y given x equals P sub r of y applied to p sub one of y through p sub m of y, over Z of x, where Z of x is the sum over y prime of P sub r of y prime applied to p sub one of y prime through p sub m of y prime

means: if each candidate gets its own exponent and weights and the result is renormalised over candidates, the code length of the observed token can fall below the best single expert, because a sharpening that raises the target also raises the rest and the ratio is what survives — the coupling through Z is the whole difference between a mixture and a model.

This is the only mixer change that §7.1 does not rule out, and **nothing in the tree does it**: every
read in the stack is fitted on the target token alone, with no candidate set and no normaliser to
train. The cheapest concrete form is a reranker over the top-`K` candidates of the KN row, with
features of `(candidate, context)` and a log-linear weight, fitted by the same alternating scheme the
tree already uses for `kn_residual`. Cost: `O(K · d)` per position against `O(V · d)` for a full
row, with `K` in the tens.

### 12.3 Order of work

1. Wire the fitted `CountSoftmax` into `Factors` and give it an expert slot (`--count-softmax`), so
   the operator finally has a b/B row. Five sites: `factor.rs`'s return, the `experts` count and the
   `names` chain in `convex.rs`, and the read in `mixture.rs`'s two passes. Bar 0.005 b/B.
2. If it clears, it is new information and it also lowers the oracle; if it does not, the operator is
   refuted on measurement rather than on absence.
3. Build the per-candidate reranker over the top-`K` cut, which is the only construction here that
   can pass 1.1070 at all. It needs a candidate set the stack has never materialised.

## What this note does not cover

- No new measurement. Every number is a citation to a log in `bench/runs/bank/`; the twelve-expert
  rows are `2026-12-04-gain/cut4-count-231m.log`, the gate row `2026-12-05-tournament/a4-gate.log`,
  the sixteen-expert row `a6-many-gate.log`, the removed member `c1-mamba3.log`.
- The rough complexity table in §6 is `model`, counted from the source by eye; only the command wall
  (3:44) and the table size (5.126 GB) are measured.
- Nine of the ten "in the tree" modules in §4.5 have no b/B row, so nothing here says they would
  help — only that they are compiled, tested in places, and never scored.
- The 0.9 and 0.7 targets are `GOAL.md` research targets for this line, not product rows. This note
  changes no GOAL number and claims no criterion.
- §12's parameter and memory counts are computed from `CountSoftmax::params` and the flag defaults;
  no `--soft` fit has been run at these settings for this note.

