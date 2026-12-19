# Item 683 - the bounded-state question

Bound Operately task: `item-683-the-bounded-by-CXWLYZZuGeF7NReQCZHXy1`.
Base: `origin/main` 6ffaba79, branch `yokoszn/item684-bounded-state`.

Owner (18 Dec): "what if I disagree with your assessment? Review the path and concretely prove
there is no way through apeiron to do it, or prove that you can and that you can convert these
models more easily with any number of the techniques apeiron/omnigenous allows and the research we
have already looked at."

The assessment under test: *the attention layers cannot be converted losslessly to a bounded
recurrent state.* The answer is two-sided and both sides are in the corpus's own terms: **A** the
lossless conversion is impossible (proved), and **B** the bounded-error conversion is already
proved and is the way through. **C** is the inventory of the techniques that make the conversion
cheap, each with the proof or the receipt behind it.

## A. The impossibility, by counting

`proof/corpus/Nous/Model/BoundedState.lean`.

| object | definition |
|---|---|
| `Store n` | `Fin n → Bool`, a store of `n` positions over the value alphabet `{0,1}` |
| `needle q k` | `if q = k then 1 else 0`, the query weight that isolates one position |
| `dot n w v` | `Σ_s w s · v s` over `List.finRange n` |
| `read n S q` | `dot n (needle q) (fun s => if S s then 1 else 0) / dot n (needle q) (fun _ => 1)`, the bulk ratio `(Σ w v)/(Σ w)` |

The needles are the queries the task names (`w = 1` at one position, `0` elsewhere); the ratio is
the same shape as `attnOut_is_bulk_ratio` (`Substrate/Algebra/Neural/NullTransformer/Core.lean:626`).

| theorem | statement | role |
|---|---|---|
| `read_needle` | `read n S q = if S q then 1 else 0` | the needle ratio is the stored value |
| `digitStore_injective` | `j ↦ (i ↦ j.testBit i)` : `Fin (2^n) → Store n` is injective | the `2^n` stores are distinct |
| `fin_injective_le` | `(f : Fin a → Fin b)` injective → `a ≤ b` | pigeonhole |
| `bounded_state_exact_implies_card` | `σ : Store n → State`, `encode : State → Fin m` injective, and `h : ∀ S S' q, σ S = σ S' → read n S q = read n S' q` give `2^n ≤ m` | the impossibility |
| `bounded_state_exact_implies_card_fin` | the same with `State = Fin m` | literal cardinality `m` |
| `not_exact_of_lt` | `m < 2^n` → no `σ : Store n → Fin m` satisfies `h` | no state of `o(n)` bits is exact |

The proof is the one the task describes. `read_needle` turns `h` into "equal state ⇒ equal value at
every position", so `σ` is injective (`funext`). `digitStore` puts the `2^n` stores inside
`Fin (2^n)`. Composing gives an injection `Fin (2^n) → Fin m`, and `fin_injective_le` counts the
nodup image list `(finRange (2^n)).map f` against `finRange m` (the list pigeonhole
`nodup_length_le_of_subset`, by `List.erase` and `List.length_erase_of_mem`).

`Nat.card`: `Nat.card (Fin m) = m`, so `bounded_state_exact_implies_card_fin` is the requested
statement `2^n ≤ Nat.card State` for `State = Fin m`. The general form carries an explicit
injection `encode : State → Fin m` instead of a `Fintype` instance because `Fintype` and `Nat.card`
are Mathlib definitions and this module is core Lean, like the item 672 KV carrier module (PR 104).

**Axiom audit.** `#print axioms` on the three headlines prints
`[propext, Classical.choice, Quot.sound]`; `read_needle` and `digitStore_injective` print
`[propext, Quot.sound]`. All within the three. The rows are registered in
`AxiomAudit/Core.lean` (`import Nous.Model.BoundedState`, three `#audit` lines).

**Build.** On the box (`nervous-system-twn`, Lean 4.31.0 via elan, Mathlib v4.31.0 restored from
`~/.cache/mathlib`), `lake build Nous.Model.BoundedState` is green, and a mirror module running
the same `#audit` macro over the three headlines prints the cone above. `lake build
AxiomAudit.Remaining` is **not** green on this base, for two modules outside this change:
`Numeric.Engine.Attn` (rewrite failures from `:369`) and `Numeric.Engine.Sampler` (`:459` fields
missing), the failures already recorded in `proof/README.md:383-386`. The whole-corpus build is
9456 jobs with only those two failing, so both `BoundedState` modules build inside it; the
`#audit` rows in `AxiomAudit/Core.lean` stand registered but are not evaluated until those two
modules compile.

**Mutation control.** Fixing the query in `h` to one `q0` (a weakened hypothesis) turns the file
red: `Application type mismatch: The argument q ... in the application h S S' q`. Restoring the
`∀ q` turns it green.

**What A covers.** Exact answering of every needle query for every store of `n` positions, with a
value alphabet of two. The conclusion is that the state must distinguish all `2^n` stores.

**What A does not cover.** Approximate answering (that is B), non-needle weights, multi-position
queries, value alphabets larger than two (the same pigeonhole applies, but it is not stated), and
anything about training: it bounds the information in an exact state, not the size of a trained
one.

## B. The bounded-error way (cited, not reproved)

| theorem | file:line | what it says | what it covers | what it does not cover |
|---|---|---|---|---|
| `attnOut_is_bulk_ratio` | `proof/corpus/Substrate/Algebra/Neural/NullTransformer/Core.lean:626` | the read is `(Σ e^{sc}·v)/(Σ e^{sc})`, one division per output | the shape A's `read` models | nothing about state size |
| `attnOut_streams_in_O1_state` | `.../NullTransformer/Layers.lean:678` | the online-softmax carry `(m, den, num)` reproduces `attnOut` exactly | the read streams exactly in O(1) *carry* for a fixed query | it is not a store-independent bounded state: the carry is per query and the stream contains every `(score, value)` pair, so it does not contradict A |
| `attnOut_budget_gap` | `.../NullTransformer/Layers.lean:735` | `\|full − renormalised on S\| ≤ 2M·(total mass − retained mass)/(total mass)` | the error from **dropping** the keys outside `S`; no `T` in the bound | it assumes the retained scores and values are exact; it does not bound their storage error |
| `budget_attention_gap_is_context_free` | `.../NullTransformer/Layers.lean:767` | the same bound for arbitrary nonnegative `sc`, values bounded by `M` | the support-restriction error as a function of dropped mass fraction | same: no quantisation term |
| the carrier term | `abs_weighted_average_sub_le`, `Nous/Model/BoundedStateError.lean` (this PR); the stored-code statement is `KvCarrier.dot_error`, pending in item 672 PR 104 (webfold-ai/apeiron, the `KvCarrierRead` module) | a weighted average of per-slot errors `≤ s/2` is `≤ s/2` (real weights); `\|Σ q·e\| ≤ (s/2)·Σ\|q\|` for stored `Int` codes | the **quantisation** error of the kept values, with no length term | it does not know which keys are kept, nor the softmax denominator |

Together: for a hot ring `S` and a cold store read at a quantised carrier, the triangle inequality
splits the attention-layer error into the dropped-mass term (bounded by `attnOut_budget_gap`) and
the carrier term (bounded by `abs_weighted_average_sub_le` over the retained weights, normalised
by the retained mass). Both terms are context-free. The combination is now a checked theorem (`B2`).

That is the way through: **bounded error with a proof, not losslessness.** A says no exact
finite state below `2^n` exists; B says the error of a bounded hot state plus a compressed cold
store is controlled by two quantities that do not grow with context.

## B2. The ratio-combination lemma

`proof/corpus/Nous/Model/BoundedStateError.lean`, built on the box. For a retained support `S`,
scores `sc u ≥ 0`, values with `|v u| ≤ M`, carrier values `cv u` within half a scale `s` of
`v u`, and kept mass `W = ∑ u ∈ S, sc u > 0`:

```
|att sc v − (∑ u ∈ S, sc u · cv u) / W|
  ≤ 2M · ((∑ u, sc u) − W) / (∑ u, sc u)  +  s/2
```

| term | artifact | what it is |
|---|---|---|
| `att sc v` | `Sanguine.AttentionSpinor.att` | the bulk ratio `(∑ sc·v)/(∑ sc)` |
| dropped mass | `Sanguine.NullTransformer.budget_attention_gap_is_context_free` (`Layers.lean:767`) | `2M · (total − kept)/total` |
| carrier | `abs_weighted_average_sub_le` | a weighted average of per-slot errors `≤ s/2` is `≤ s/2`, since `w ≥ 0` and `∑ w = W` |
| composition | `attention_layer_error_le` | the triangle inequality |

The carrier lemma is the real-weight form of the stored-code bound `KvCarrier.dot_error` (item
672 PR 104, pending): for nonnegative weights
`Σ|q| = Σ q = W`, so its `(s/2)·Σ|q|` is `(s/2)·W`, and dividing by `W` is `s/2`.

Axiom cone of both lemmas: `[propext, Classical.choice, Quot.sound]`. Mutation control: tightening
the conclusion from `s/2` to `s/4` turns the build red (`Application type mismatch` at the
triangle step); restoring it is green.

What is open:

- The carrier premise is on the **values**. Quantising the keys changes `sc` itself, and that
  term is not bounded here.
- The bridge from the stored `Int` codes of `KvCarrier.dot_error` (item 672 PR 104, pending) to
  the real weights is the
  per-slot inequality `2·|read − x| ≤ s`, supplied by the quantiser (`roundHalfAway_err`), not a
  theorem of this file.
- The token-level consequence is the emission margin (`SparseSelection.sparse_emits_same_token`),
  not reproduced.

## C. The techniques that make conversion easy

Each entry names the proof in the corpus or the receipt outside it. A receipt is not re-measured
here.

1. **The carrier dial.** Any quantisation is a value in the one loop: the KV state is
   `KvCarrier::{Q32,F32,I8}` (`src/engine/attn.rs`), and the dequantisation family is proved in
   `proof/corpus/Numeric/Dequant/` (`K.Q4K`, `K.Q6K`, `Q8_0`, `Q5_0`, `Q1Q2`, `TQ2_0`, ...).
   The read-error bound in this PR is `abs_weighted_average_sub_le`
   (`Nous/Model/BoundedStateError.lean`); the stored-code statement `KvCarrier.dot_error` is
   pending in item 672 PR 104 (webfold-ai/apeiron, the `KvCarrierRead` module). The model's weights move
   carrier-to-carrier through the dial with the test-only oracle as reference: Q4_K_M, IQ4_XS,
   Q8_0, q4, q2, sign. *Receipt:* item 676 (`item-676-iq4-xs-as-stored-Dl83KmQXctFj89BFd5xKR2`,
   max abs diff 0 on the real tensors) and item 665. *Grade:* measured (the oracle diffs), proved
   (the read bound).

2. **Operation 5, the weight-space transforms.** `proof/corpus/Nous/Combinator/CellTransform.lean`
   gives the three 2×2 families with explicit inverses: `lorentzBoost_inv` (:68), `givensRot_inv`
   (:117), `parabolicShear_inv` (:144), each with a determinant-one proof. `SpinorFold.lean` adds
   `spinorFold_schedule_free` (:144) and `rotor_folds_into_weight` (:180): the rotor can be
   pre-composed into the weight, so the runtime transform costs nothing. A model can therefore be
   moved into a rotated frame where a cheaper carrier is exact for it - the Hadamard fold that makes
   Bonsai's ternary as-stored possible. *Grade:* proved.

3. **ParaTTT.** The DeltaNet layers of Qwen4 are already ParaTTT one-layer, bit-identical.
   *Receipt:* item 664 (`item-664-parattt-in-nous-EbIeloyMTTtPSDoCHNhdEW`). The deep-memory form
   is the trained bounded state for attention, on branch `yokoszn/item682-parattt-convert`
   (b7ba9f13, "the ParaTTT layer in the engine model path"). The affine sequence mixer it targets
   is `proof/corpus/Nous/Seq/AffineMixer.lean` and `Nous/Seq/GatedDelta.lean`. *Grade:* measured
   (bit-identity), model (the deep-memory form).

4. **The streaming bulk-ratio read.** `attnOut_streams_in_O1_state`
   (`NullTransformer/Layers.lean:678`) streams the read exactly; the dropped-mass bound is
   `attnOut_budget_gap` (:735) / `budget_attention_gap_is_context_free` (:767); the QSA indexer is
   the mass selection. The hot ring plus the sealed cold store at the q4 carrier is 1.15 GB at
   200k with 1.77 percent dropped energy on the real weights. *Receipt:* item 665
   (`item-665-explore-three-FKlGjWDqMFTIiltDyBkz6J`). *Grade:* proved (streaming and gap),
   measured (the 1.15 GB / 1.77 percent row, not re-measured here).

5. **The channel factorisation.** `proof/corpus/Nous/Model/Decomposition.lean`: the cell splits
   into two independent scalar channels (`hyperbolic_decomposition` :148,
   `hyperbolic_decomposition_of_isUnit` :168, `channelPair_tokenFold` :204,
   `channel_diagonal_fold` :229). The read factors into two scalar reads. *Grade:* proved.

6. **The NanoQuant quantiser and training path.** `proof/corpus/Learn/Quant/NanoQuant.lean`
   formalises the port verdicts; the source is `src/learn/nanoquant.rs` under `src/learn/nanoquant`.
   The v3 pack at 3.13 bits/weight reproduces Q4_K_M quality, reproduced byte-for-byte.
   *Receipt:* item 665. *Grade:* measured (the pack), proved (the port verdicts).

7. **Training-time architecture conversions.** The research measured WhiteMatter `k = 1`
   cross-layer KV mixing (16× with a gain, pretraining) and PHOTON's multi-resolution scan. The
   untrained substitutions failed: `k = 1` diverged at step 0, and the summary field was refuted.
   The lesson is that converting attention to a trained state is a training-time operation through
   `src/learn`, not a post-hoc substitution. *Receipt:* the item 665 research record and the
   training path in `src/learn`. *Grade:* measured (the runs), model (the conversion rule).

## Evidence and what remains

* A: proved, kernel-checked, cone `{propext, Classical.choice, Quot.sound}`; registered in
  `AxiomAudit/Core.lean`.
* B: proved (the four theorems are in the tree; the stored-code carrier bound `dot_error` is
  pending in item 672 PR 104).
* B2: proved (`BoundedStateError.lean`), same cone, mutation control red/green.
* C: proved where a Lean artifact is named; measured where only a receipt exists. The measured
  rows are attributed, not re-run here.
* Box build: whole corpus 9456 jobs, 9454 green, 2 pre-existing failures
  (`Numeric.Engine.Attn`, `Numeric.Engine.Sampler`); `AxiomAudit.Remaining` 9111 jobs, 9109 green,
  the same two. Both `BoundedState` modules are green. The clone was deleted after the run.

Orca item 702 repaired those two modules against the item-562 extraction (PR 109); the item 663
sync then removed the pool with the nous engine layer and took upstream's lineage of both modules,
so the `#audit` rows run in the gate on main itself (whole corpus 9455 of 9455, `AxiomAudit` green,
the five rows above within the three; `proof/README.md`, "The Attn/Sampler repair (Orca item 702),
superseded by the item 663 sync").
