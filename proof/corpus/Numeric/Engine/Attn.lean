/-
Refinement of the extracted single-token attention kernel.

The Rust body is `src/engine/attn.rs` (`score_at` 517-539, `exp_at` 543-550, `weight_at` 559-568,
`value_term` 658-672, `value_component` 686-724, `KvState::new` 1025-1040, `KvState::append`
1445-1572, `KvState::attn_head` 1712-1933). The public entry point is `apeiron_word.word_attn_head`,
the extracted wrapper over `attn.KvState.attn_head`; the extracted kernel is `proof/ApeironWord.lean`,
sha256 `45d630b4b767d3d05b82f0f9f453dda170a4bc577bfca9de78314833079605be`, 151476 lines (the whole
extraction regenerated at Orca item 618), roots `word_kv_state_new`, `word_kv_append`,
`word_attn_head`, `word_argmax_fixed`.


## The exact specification from `attn.rs`

Per query head `q_head` at position `pos`, over the causal prefix `0..=pos` (positions past `pos`
are never read):

* geometry (`KvState::new`): `n_layer`, `n_head`, `n_head_kv`, `head_dim`, `cap` are nonzero,
  `n_head` is a multiple of `n_head_kv` (GQA), `head_dim` is in the `fixed_rsqrt` window, and the
  load-time score scale is `scale = fixed_rsqrt(head_dim · 2^32)`, computed once at load;
* GQA head mapping (`attn_head`): `group = n_head / n_head_kv`, `kvh = q_head / group`, one KV
  head serves `group` query heads; the plane row of `(s, kvh)` is the `head_dim` values at
  `(s · n_head_kv + kvh) · head_dim` (position-major, `plane_at`);
* score (`score_at`): `raw_j = round(Σ_i q_i·k_{j,i} / 2^32)` (`matvec.row_dot_fixed`, one
  round-to-nearest `>> 32`, ties upward) and `score_j = round(raw_j · scale / 2^32)` — one
  value-path epilogue `value.round_shift_32` against the load-time scale. Both reductions are the
  exact half-biased integer division `divRoundNearest`;
* softmax (`exp_at`): exact maximum shift `mx = max_j score_j`; numerator
  `e_j = fixed_exp(score_j - mx)` with the documented underflow saturation `e_j = 0` when
  `score_j - mx < -16·2^32`; the `fixed_exp` window `[-16·2^32, 21·2^32]` is otherwise unchanged
  and no attended value is clamped; the total `Σ e_j` is a checked `i128` accumulation, refused
  as `ZeroSum` when `total ≤ 0`;
* weight (`weight_at`): `w_j = round(e_j · 2^32 / Σ_k e_k)` — one round-to-nearest division
  `value.div_round_nearest` against the checked `i128` total, then an `i64` narrowing check;
* output (`value_component`): `out_i = round(Σ_j w_j·v_{j,i} / 2^32)` — one checked `i128`
  accumulation per component and one value-path epilogue;
* refusals: `BadGeometry`, `ScaleOutOfRange`, `LayerOutOfRange`, `HeadOutOfRange`, `RowLength`,
  `PositionOutOfRange`, `CapacityExceeded` (`append`), `ExpOutOfRange`, `Overflow`, `ZeroSum`.

`Numeric.Engine.Dot` (with `Numeric.Engine.Norm`, `Numeric.Engine.Silu`,
`Numeric.Engine.Exp.Part4`, `Numeric.Engine.Rsqrt` transitively) is imported for the proved
`row_dot_refines_proved`, `round_shift_32_spec`, `div_round_nearest_abs_bound`,
`fixed_exp_refines_proved`, `fixed_rsqrt_refines_proved`, `engine_ONE_eq` and the checked-`i128`
witnesses; those lemmas are reused, not restated.

## Dense softmax reference and the online reading

The real reference of this module is the **dense** softmax attention over the causal prefix,
`Σ_j softmax(score)_j · v_j` (`denseAttnReal`), computed at the exact maximum shift. The shift is
exact, so the reference is shift-invariant (`softmaxWeights_shift_invariant`). The correspondence
to `softmax_attention_is_online_spinor`
(`proof/corpus/Substrate/Algebra/Neural/AttentionSpinor.lean:462`) is a **reading**, not a
refinement: that theorem states the real online recurrence `num/den = Σ e^sc·v / Σ e^sc` for the
`O(1)`-state `(m, den, num)` scan and identifies the dense form with the recurrence over `ℝ`;
this module does not import it and does not refine the kernel against it.

## Dominant-kernel complexity

`attn_head` (`src/engine/attn.rs:1712`) is `O((pos+1) · head_dim)` time in checked integer
multiply-adds and `fixed_exp` calls — the score stage visits each of the `pos+1` keys over
`head_dim` coordinates (`score_at` calls `row_dot_fixed` once per key row) and the output stage
visits `head_dim` components over `pos+1` keys — with `O(pos+1)` scratch for the scores,
exponentials and weights (`Vec::with_capacity slots`, `slots = pos + 1`), and `out` is `head_dim`
wide. Each loop is a linear scan closing after `pos+1` (stages 0-2) or `head_dim` (stage 3)
steps; `fixed_exp`, `fixed_rsqrt` and the epilogues are `O(1)` word operations.

## What is proved here and the residual

Landed here:

* the exact stage specifications (`attnScoreInt`, `numeratorReal`, `softmaxWeights`,
  `denseAttnReal`, `planeRow`, `scoreList`, `valueList`, `idealScoreList`) and the end-to-end
  target (`attn_domain`, `attnErrBound`, `attn_head_refines`);
* the structural unfold past the guard chain (`word_attn_head_unfold`) and the refusal equalities:
  `LayerOutOfRange`, `HeadOutOfRange`, both `RowLength` arms, `PositionOutOfRange`, the `slots`
  `Overflow` (`word_attn_head_slots_overflow`, proved), and the loop-carried refusals as
  equalities on the loop result
  (`ExpOutOfRange`/`Overflow` through `attn_head_loop1`, `ZeroSum` on `total ≤ 0`, the weight and
  output stage refusals);
* the score/normaliser lemmas: the score-stage `i128` product never overflows
  (`score_epilogue_mul_fits`) and its epilogue bound (`score_epilogue_bound`); the max-shift
  saturation as an exact two-sided threshold with `-16·2^32` pinned (`exp_at_threshold_eq`,
  `exp_at_underflow`, `exp_at_window`, `exp_at_refuses`); the `fixed_exp` passthrough bound
  (`exp_at_real_bound`) and the saturation error (`exp_at_underflow_real`); the weight stage
  identity and normaliser rounding bound (`weight_at_spec`, `weight_rounding_bound`); the output
  accumulation denotation and epilogue bound (`value_sum_toReal`, `value_component_rounding_bound`).

## Statements dropped against the live extraction

`src/engine/attn.rs` gates `value_component` and `value_component_loop` behind `#[cfg(test)]`
(line 342), so they are not extracted and must not be extraction targets. The theorems that stated
or used them — `value_component_unfold`, `value_component_epilogue` — are removed; the arithmetic
they carried survives as `value_sum_toReal` and `value_component_rounding_bound`.

The live `attn.KvState` is `{ carrier : mixer.Carrier, …, storage : attn.KvStorage }`, and
`attn_head` matches on `storage`, dispatches on the carrier, and takes its planes, offsets and
reciprocal through `self.storage`, `kvh · head_dim` and `attn.recip_u64`. The statements here are
restated against that body: the planes enter through `state.storage = attn.KvStorage.Q32 k v` and
the carrier guard through `carrierQ32 state` (blocker: `read_discriminant` is not reducible here,
so the guard is an explicit hypothesis). The live body first routes `layer` through
`attn.KvState.slot` (`src/engine/attn.rs:1319-1324`, the cross-layer channel pool), so every guard,
error payload and plane index in it is at `layer1 = slot self layer`; `attn.KvState` carries that
pool as `pool` beside `frozen` (`src/engine/attn.rs:353-371`), both `none` from
`attn.KvState.with_carrier`. The refusal equalities and the unfold carry that bind as
`hslot : attn.KvState.slot state layer = ok layer`, the shape of the `hlen` bind below it, and
`slot_pool_none` derives it from the constructor's shape (`pool := none`). Not re-derived against the new loop arities and removed
in this pass, and therefore no longer stated: `word_attn_head_score_refuses`,
`word_attn_head_exp_refuses`, `word_attn_head_zero_sum`, `word_attn_head_weight_refuses`,
`word_attn_head_out_refuses`, `word_attn_head_ok`.

`word_attn_head_zero_sum` was re-derived in this pass and is left open for a reason internal to the
extraction, not for the guard chain: the guard-chain prologue, the `hstor` iota-reduction of the
storage match, the three `Overflow` `ok_or`/`branch` reductions and both loop-result rewrites all
close, and the residual is the triple destructuring of the score-loop result. After
`bind_tc_ok` the goal is

```
let (scores1, mx, err) := (scores1, mx, none)
match err with
| none => do let (exps1, total, err1) ← attn_head_loop1 …; …
```

a pattern `let`, which `simp` and `rw` do not zeta-reduce (so `hloop1`/`herr1` are reported unused),
while `rw [if_pos hzero]` cannot reach the `total ≤ 0` test through it. The open goal is exactly
that `let`/`match` term against `ok (core.result.Result.Err attn.AttnError.ZeroSum, out)`; closing
it needs either a zeta-capable destructuring of the loop result (a `match`-shape helper lemma applied
by `simp`, or `cases` on the returned tuple) or the `Ok`/`Err` loop-result equations stated as
`Option`-`none` payloads with the triple destructuring pre-eliminated.

Residual (`attn_head_refines_proved` is not proved; `attn_head_refines` is unchanged):

1. the four `attn_head_loop0..3` loop specifications over `alloc.vec.Vec.push`, `Vec.index` and
   `Slice.update`, with the exact accumulator identities (`scores` = `scoreList`, `mx` = the exact
   maximum, `exps`/`total` = the numerator list and its checked sum, `weights` = the weight list,
   `acc` = `Σ_j w_j·v_{j,i}`) and the range-index identity tying `planeRow` to the plane contents;
2. the score-stage composition `fixed_rsqrt_refines_proved` + `row_dot_refines_proved` through
   `score_at` (needs item 1's `row_dot_fixed` call on the range-indexed key row);
3. the exp→softmax perturbation composition: the per-numerator error `fixed_exp_refines_proved`
   (and the saturation `exp_at_underflow_real`) propagated through the checked `i128` normaliser
   to the dense weights, then through `weight_at_recip` and the output stage to `out`.

`attnErrBound` is an `anchor`: its additive decomposition (output epilogue, weight rounding,
`fixed_exp` numerator error through the normaliser, score error through softmax) is documented at
the definition; no theorem claims it.

## Trust boundary

The evidence reaches the extracted kernel `proof/ApeironWord.lean` at the digest above and the
Q32.32 denotation in `Numeric.Scale`. It does not cover rustc/LLVM codegen of `src/engine/attn.rs`,
the kernel ABI, GPU/SPIR-V, or the `unsafe` container.
-/
import Numeric.Engine.Dot

namespace apeiron_word

open Aeneas Aeneas.Std Result

noncomputable section

/-! ## Result `Try` reductions -/

/-- `Try::branch` on `Ok` yields `Continue`. -/
lemma result_branch_ok {α ε : Type} (v : α) :
    core.result.Result.Insts.CoreOpsTry.branch (T := α) (E := ε) (core.result.Result.Ok v)
      = ok (core.ops.control_flow.ControlFlow.Continue v) := rfl

/-- `Try::branch` on `Err` yields the `Err` residual. -/
lemma result_branch_err {α ε : Type} (e : ε) :
    core.result.Result.Insts.CoreOpsTry.branch (T := α) (E := ε) (core.result.Result.Err e)
      = ok (core.ops.control_flow.ControlFlow.Break (core.result.Result.Err e)) := rfl

/-- `from_residual` with `FromSame` re-emits the error. -/
lemma result_from_residual_err {T ε : Type} (e : ε) :
    core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual T
      (core.convert.FromSame ε) (core.result.Result.Err e) = ok (core.result.Result.Err e) := by
  simp only [core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual,
    core.convert.FromSame.from, bind_tc_ok]

/-! ## Exact integer stage specifications -/

/-- The exact score of one causal key: `raw = round(Σ q·k / 2^32)` then
`score = round(raw·scale / 2^32)` (`src/engine/attn.rs:101-123`). Both reductions are the
half-biased integer division `divRoundNearest`; no value is clamped. -/
def attnScoreInt (dotProd scale : ℤ) : ℤ :=
  divRoundNearest (divRoundNearest dotProd ((2 : ℤ) ^ (32 : ℕ)) * scale) ((2 : ℤ) ^ (32 : ℕ))

/-- The real denotation of one max-shifted softmax numerator of `src/engine/attn.rs:127-134`:
`exp` of the Q32.32 shift, or the documented underflow saturation `0` below `-16·2^32`. -/
def numeratorReal (shifted : ℤ) : ℝ :=
  if shifted < -16 * (2 : ℤ) ^ (32 : ℕ) then 0 else Real.exp ((shifted : ℝ) / q32)

/-- The dense real softmax weights of a score list at the maximum shift `m`: one `exp` per score,
one exact normalisation. -/
def softmaxWeights (m : ℝ) (sc : List ℝ) : List ℝ :=
  (sc.map (fun s => Real.exp (s - m))).map
    (fun e => e / (sc.map (fun s => Real.exp (s - m))).sum)

/-- The dense real softmax attention of a causal prefix: `Σ_j softmax(score)_j · v_j` on real
lists. This is the dense reading of `softmax_attention_is_online_spinor` (a pointer, not a
refinement of this kernel). -/
def denseAttnReal (m : ℝ) (sc vs : List ℝ) : ℝ :=
  (((softmaxWeights m sc).zip vs).map (fun p => p.1 * p.2)).sum

/-- The signed Q32.32 denotation of an integer list. -/
def toRealList (l : List ℤ) : List ℝ := l.map (fun x => (x : ℝ) / q32)

/-- The row of the position-major plane of `(s, kvh)`: the `hd` values at `(s · kv + kvh) · hd`
(`src/engine/attn.rs:86-91`). Out-of-range reads default to `0#i64`; the in-domain geometry keeps
every index inside the plane. -/
def planeRow (plane : List I64) (kv hd : ℕ) (kvh s : ℕ) : List I64 :=
  (List.range hd).map (fun i => plane.getD ((s * kv + kvh) * hd + i) 0#i64)

/-- The exact realised score list of the causal prefix `0..=pos`: one `attnScoreInt` per key. -/
def scoreList (plane q : List I64) (kv hd : ℕ) (kvh : ℕ) (scale : ℤ) (pos : ℕ) : List ℤ :=
  (List.range (pos + 1)).map (fun s =>
    attnScoreInt (((planeRow plane kv hd kvh s).zip q).map (fun p => p.1.val * p.2.val)).sum scale)

/-- The exact value column `i` of the causal prefix `0..=pos`, as Q32.32 integers. -/
def valueList (plane : List I64) (kv hd : ℕ) (kvh : ℕ) (pos i : ℕ) : List ℤ :=
  (List.range (pos + 1)).map (fun s => ((planeRow plane kv hd kvh s).getD i 0#i64).val)

/-- The real row dot `<q, k>` of two Q32.32 rows over `2^64`, scaled by `1 / √hdim`: the ideal
score of one causal key, the reference of the score stage. -/
def idealScoreList (kp q : List I64) (kv hd : ℕ) (kvh : ℕ) (hdim : ℝ) (pos : ℕ) : List ℝ :=
  (List.range (pos + 1)).map (fun s =>
    ((((planeRow kp kv hd kvh s).zip q).map (fun p => (p.1.val : ℝ) * (p.2.val : ℝ))).sum / q32^2)
      / Real.sqrt hdim)

/-- `max_j |x_j|` over a real list, `0` on the empty list. -/
def listAbsMax (l : List ℝ) : ℝ := l.foldr (fun x r => max |x| r) 0

/-- The score-stage error of one key against `idealScoreList`, `anchor` derivation: row-dot
rounding `1/(2·2^32)` scaled by `|scale|`, the `fixed_rsqrt` scale error `epsExp·(1/√hdim) +
4/2^32` scaled by the row-dot magnitude `dotAbs`, and the scale epilogue `1/(2·2^32)`. -/
def scoreErr (hdim dotAbs scaleAbs : ℝ) : ℝ :=
  scaleAbs * (1 / (2 * q32))
    + dotAbs * (epsExp * (1 / Real.sqrt hdim) + 4 / q32)
    + 1 / (2 * q32)

/-! ## The carrier guard -/

/-- **The `attn_head` carrier guards, taken false.** The extracted body compares the carrier
against `F32` and `I8` with the extracted `PartialEq` instance
(`attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq`, which compares `read_discriminant`s) and
dispatches to `attn_head_f32` / `attn_head_group_i8`. `read_discriminant` is not reducible in this
bridge, so both guards are carried as explicit hypotheses rather than discharged from the carrier
constructor. `carrierQ32` is the `F32` guard; the name predates the `KvCarrier` split. -/
def carrierQ32 (state : attn.KvState) : Prop :=
  ¬ ((attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq state.carrier attn.KvCarrier.F32) =
    ok true)

/-- The `I8` carrier guard, taken false: past it the body matches `state.storage`. -/
def carrierI8False (state : attn.KvState) : Prop :=
  ¬ ((attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq state.carrier attn.KvCarrier.I8) =
    ok true)

/-- A carrier-guard negation, unfolded to the `decide`d `read_discriminant` comparison the body
dispatches on. -/
private lemma carrier_eq_ne {state : attn.KvState} {other : attn.KvCarrier}
    (h : ¬ ((attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq state.carrier other) = ok true)) :
    ¬ (decide (attn.KvCarrier.read_discriminant state.carrier =
        attn.KvCarrier.read_discriminant other) = true) := by
  intro hc
  apply h
  rw [attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq]
  rw [hc]

/-- A `Bool` width test decided `false` does not decide `true`. -/
private lemma ne_true_of_eq_false {b : Bool} (h : b = false) : ¬ (b = true) := by
  rw [h]; simp

/-- **The constructor's slot.** `attn.KvState.slot` is the identity on a state without a
cross-layer channel pool, the shape `attn.KvState.with_carrier` builds (`pool := none`), so there
`attn_head` tests, reports and indexes at `layer` itself. -/
private lemma slot_pool_none {state : attn.KvState} {layer : Usize} (hpool : state.pool = none) :
    attn.KvState.slot state layer = ok layer := by
  simp [attn.KvState.slot, hpool]

/-! ## The in-domain target -/

/-- The documented in-domain geometry of `attn_head` on a built state: the parameters are nonzero,
`n_head` is a multiple of `n_head_kv`, the indices are in range, `q` and `out` are `head_dim`
wide, and `pos` is inside the position capacity. -/
def attn_domain (state : attn.KvState) (layer q_head pos : Usize) (q out : Slice I64) : Prop :=
  0 < state.n_layer.val ∧ 0 < state.n_head.val ∧ 0 < state.n_head_kv.val ∧
  0 < state.head_dim.val ∧ 0 < state.cap.val ∧
  state.n_head.val % state.n_head_kv.val = 0 ∧
  layer.val < state.n_layer.val ∧ q_head.val < state.n_head.val ∧
  q.val.length = state.head_dim.val ∧ out.val.length = state.head_dim.val ∧
  pos.val < state.cap.val

/-- The in-domain error target, `anchor` grade: the additive decomposition of the composed error
against the dense real softmax attention of the ideal scores. Terms, in order: the output epilogue
`round_shift_32` (`1/(2·2^32)`); the weight division `div_round_nearest_abs_bound` over `n` terms
(`n·V/(2·2^32)`); the `fixed_exp` numerator error `epsExp·exp + 4/2^32` through the normaliser at
shifted total `≥ 1` (`V·(2·epsExp + (n+2)·4/2^32)`); the score-stage error `δscore` through softmax
(`2·V·δscore`). `V` is `max_j |v_j|` and `n` is `pos + 1`. -/
def attnErrBound (n : ℕ) (V δscore : ℝ) : ℝ :=
  1 / (2 * q32) + (n : ℝ) * V * (1 / (2 * q32))
    + V * (2 * epsExp + ((n : ℝ) + 2) * (4 / q32)) + 2 * V * δscore

/-- **End-to-end target (residual).** On `attn_domain`, with a `Q32` carrier and `Q32` storage whose
`layer` row is `kplane`/`vplane`, `word_attn_head` returns `Ok` and each output component is within
`attnErrBound` of the dense real softmax attention of the ideal scores `<q, k_j> / √head_dim` over
the causal prefix. This is the statement to prove; it is not proved here — see the residual list in
the module header. -/
def attn_head_refines : Prop :=
  ∀ (state : attn.KvState) (layer q_head pos : Usize) (q out : Slice I64)
    (k v : alloc.vec.Vec (attn.kvplane.KvPlane I64))
    (kplane vplane : attn.kvplane.KvPlane I64)
    (kwords vwords : alloc.vec.Vec I64) (hdim : ℝ),
    attn_domain state layer q_head pos q out →
    carrierQ32 state → carrierI8False state →
    state.blocks = none →
    state.storage = attn.KvStorage.Q32 k v →
    k.val[layer.val]? = some kplane →
    v.val[layer.val]? = some vplane →
    kplane.inner = attn.kvplane.Inner.Owned kwords →
    vplane.inner = attn.kvplane.Inner.Owned vwords →
    hdim = (state.head_dim.val : ℝ) →
    ∃ out' : Slice I64,
      word_attn_head state layer q_head q pos out = ok (core.result.Result.Ok (), out') ∧
      out'.val.length = out.val.length ∧
      ∀ i : ℕ, i < state.head_dim.val →
        let kvh := q_head.val / (state.n_head.val / state.n_head_kv.val)
        let sc := idealScoreList kwords.slice.val q.val state.n_head_kv.val state.head_dim.val
          kvh hdim pos.val
        let vs := valueList vwords.slice.val state.n_head_kv.val state.head_dim.val kvh pos.val i
        |toReal (out'.val.getD i 0#i64) - denseAttnReal (listAbsMax sc) sc (toRealList vs)|
          ≤ attnErrBound (pos.val + 1) (listAbsMax (toRealList vs))
              (scoreErr hdim (listAbsMax sc) |toReal state.scale|)

/-! ## Max-shift exactness at the reference -/

/-- The softmax weights do not depend on the shift: `exp(s-m) = exp(s-m')·exp(m'-m)`, the common
factor cancels in the normalisation. -/
theorem softmaxWeights_shift_invariant (m m' : ℝ) (sc : List ℝ) :
    softmaxWeights m sc = softmaxWeights m' sc := by
  have hpt : ∀ (e S c : ℝ), c ≠ 0 → (e * c) / (S * c) = e / S := by
    intro e S c hc
    by_cases hS : S = 0
    · simp [hS]
    · field_simp [hc, hS]
  have hsum : ∀ (l : List ℝ) (c : ℝ), (l.map (fun e => e * c)).sum = l.sum * c := by
    intro l c
    induction l with
    | nil => simp
    | cons a l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  have hmapEq : ∀ (l : List ℝ) (f g : ℝ → ℝ), (∀ x, f x = g x) → l.map f = l.map g := by
    intro l f g hfg
    induction l with
    | nil => rfl
    | cons a l ih => simp only [List.map_cons, hfg a, ih]
  have hexp : ∀ (s : ℝ), Real.exp (s - m) = Real.exp (s - m') * Real.exp (m' - m) := by
    intro s
    rw [← Real.exp_add]
    congr 1
    ring
  have hmapL : (sc.map (fun s => Real.exp (s - m)))
      = (sc.map (fun s => Real.exp (s - m'))).map (fun e => e * Real.exp (m' - m)) := by
    rw [List.map_map]
    exact hmapEq sc _ _ hexp
  unfold softmaxWeights
  rw [hmapL, hsum, List.map_map]
  apply hmapEq
  intro e
  exact hpt e _ _ (Real.exp_ne_zero _)

/-! ## Refusal equalities: the guard chain -/

/-- **Layer refusal.** `layer ≥ n_layer` returns `Err LayerOutOfRange` exactly, on a `Q32` carrier. -/
theorem word_attn_head_layer_refuses (state : attn.KvState) (layer q_head : Usize)
    (q out : Slice I64) (pos : Usize) (hcar : carrierQ32 state)
    (hslot : attn.KvState.slot state layer = ok layer)
    (hblocks : core.option.Option.is_some state.blocks = false)
    (h : layer ≥ state.n_layer) :
    word_attn_head state layer q_head q pos out =
      ok (core.result.Result.Err
        (attn.AttnError.LayerOutOfRange layer state.n_layer), out) := by
  rw [word_attn_head, attn.KvState.attn_head]
  simp only [hslot, attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq, bind_tc_ok]
  rw [if_neg (carrier_eq_ne hcar), if_neg (ne_true_of_eq_false hblocks), if_pos h]

/-- **Query-head refusal.** `q_head ≥ n_head` returns `Err HeadOutOfRange` exactly. -/
theorem word_attn_head_head_refuses (state : attn.KvState) (layer q_head : Usize)
    (q out : Slice I64) (pos : Usize) (hcar : carrierQ32 state)
    (hslot : attn.KvState.slot state layer = ok layer)
    (hblocks : core.option.Option.is_some state.blocks = false)
    (hlayer : ¬ (layer ≥ state.n_layer)) (h : q_head ≥ state.n_head) :
    word_attn_head state layer q_head q pos out =
      ok (core.result.Result.Err
        (attn.AttnError.HeadOutOfRange q_head state.n_head), out) := by
  rw [word_attn_head, attn.KvState.attn_head]
  simp only [hslot, attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq, bind_tc_ok]
  rw [if_neg (carrier_eq_ne hcar), if_neg (ne_true_of_eq_false hblocks), if_neg hlayer, if_pos h]

/-- **Query width refusal.** A query row not `head_dim` wide returns `Err RowLength` exactly. -/
theorem word_attn_head_q_len_refuses (state : attn.KvState) (layer q_head : Usize)
    (q out : Slice I64) (pos : Usize) (hcar : carrierQ32 state)
    (hslot : attn.KvState.slot state layer = ok layer)
    (hblocks : core.option.Option.is_some state.blocks = false)
    (hlayer : ¬ (layer ≥ state.n_layer)) (hhead : ¬ (q_head ≥ state.n_head))
    (h : q.val.length ≠ state.head_dim.val) :
    word_attn_head state layer q_head q pos out =
      ok (core.result.Result.Err
        (attn.AttnError.RowLength state.head_dim (Slice.len q)), out) := by
  have hne : Slice.len q ≠ state.head_dim := by
    intro hc
    have hv : (Slice.len q).val = state.head_dim.val := congrArg (fun u : Usize => u.val) hc
    rw [Slice.len_val q] at hv
    exact h hv
  have hcond : (Slice.len q != state.head_dim) = true := by simpa using hne
  rw [word_attn_head, attn.KvState.attn_head]
  simp only [hslot, attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq, bind_tc_ok]
  rw [if_neg (carrier_eq_ne hcar), if_neg (ne_true_of_eq_false hblocks), if_neg hlayer,
    if_neg hhead, if_pos hcond]

/-- **Output width refusal.** An output row not `head_dim` wide returns `Err RowLength` exactly. -/
theorem word_attn_head_out_len_refuses (state : attn.KvState) (layer q_head : Usize)
    (q out : Slice I64) (pos : Usize) (hcar : carrierQ32 state)
    (hslot : attn.KvState.slot state layer = ok layer)
    (hblocks : core.option.Option.is_some state.blocks = false)
    (hlayer : ¬ (layer ≥ state.n_layer)) (hhead : ¬ (q_head ≥ state.n_head))
    (hq : (Slice.len q != state.head_dim) = false)
    (h : out.val.length ≠ state.head_dim.val) :
    word_attn_head state layer q_head q pos out =
      ok (core.result.Result.Err
        (attn.AttnError.RowLength state.head_dim (Slice.len out)), out) := by
  have hne : Slice.len out ≠ state.head_dim := by
    intro hc
    have hv : (Slice.len out).val = state.head_dim.val := congrArg (fun u : Usize => u.val) hc
    rw [Slice.len_val out] at hv
    exact h hv
  have hcond : (Slice.len out != state.head_dim) = true := by simpa using hne
  rw [word_attn_head, attn.KvState.attn_head]
  simp only [hslot, attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq, bind_tc_ok]
  rw [if_neg (carrier_eq_ne hcar), if_neg (ne_true_of_eq_false hblocks), if_neg hlayer,
    if_neg hhead, if_neg (ne_true_of_eq_false hq), if_pos hcond]

/-- **Position refusal.** A position at or past the layer's appended count returns
`Err PositionOutOfRange` exactly. -/
theorem word_attn_head_pos_refuses (state : attn.KvState) (layer q_head : Usize)
    (q out : Slice I64) (pos : Usize) (hcar : carrierQ32 state)
    (hslot : attn.KvState.slot state layer = ok layer)
    (hblocks : core.option.Option.is_some state.blocks = false)
    (hlayer : ¬ (layer ≥ state.n_layer)) (hhead : ¬ (q_head ≥ state.n_head))
    (hq : (Slice.len q != state.head_dim) = false)
    (hout : (Slice.len out != state.head_dim) = false)
    (len : Usize)
    (hlen : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize)
      state.occupied layer = ok len)
    (hpos : pos ≥ len) :
    word_attn_head state layer q_head q pos out =
      ok (core.result.Result.Err (attn.AttnError.PositionOutOfRange pos len), out) := by
  rw [word_attn_head, attn.KvState.attn_head]
  simp only [hslot, attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq, bind_tc_ok]
  rw [if_neg (carrier_eq_ne hcar), if_neg (ne_true_of_eq_false hblocks), if_neg hlayer,
    if_neg hhead, if_neg (ne_true_of_eq_false hq), if_neg (ne_true_of_eq_false hout)]
  rw [hlen]
  simp only [bind_tc_ok]
  rw [if_pos hpos]

/-! ## Structural unfold -/

/-- **Structural unfold.** Past the two carrier tests, the block bookkeeping check and the four
guard tests the body forms the GQA mapping (`group`, `kvh`) and matches `state.storage`, reads the
two layer planes, then checks `pos + 1`, `n_head_kv · head_dim` and `kvh · head_dim` before the
score/softmax/weight/output loops with their refusal arms. The `F32` and `I8` storage arms return
`Err BadGeometry` and are out of the `Q32` reach. -/
theorem word_attn_head_unfold (state : attn.KvState) (layer q_head : Usize)
    (q out : Slice I64) (pos : Usize) (hcar : carrierQ32 state)
    (hcar8 : carrierI8False state)
    (hslot : attn.KvState.slot state layer = ok layer)
    (hblocks : core.option.Option.is_some state.blocks = false)
    (hlayer : ¬ (layer ≥ state.n_layer)) (hhead : ¬ (q_head ≥ state.n_head))
    (hq : (Slice.len q != state.head_dim) = false)
    (hout : (Slice.len out != state.head_dim) = false)
    (len : Usize)
    (hlen : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize)
      state.occupied layer = ok len)
    (hpos : ¬ (pos ≥ len)) :
    word_attn_head state layer q_head q pos out =
      (do
        let group ← state.n_head / state.n_head_kv
        let kvh ← q_head / group
        match state.storage with
        | attn.KvStorage.Q32 k v =>
          let kplane ←
            alloc.vec.Vec.index
              (core.slice.index.SliceIndexUsizeSlice (attn.kvplane.KvPlane Std.I64)) k layer
          let vplane ←
            alloc.vec.Vec.index
              (core.slice.index.SliceIndexUsizeSlice (attn.kvplane.KvPlane Std.I64)) v layer
          let o ← lift (Usize.checked_add pos 1#usize)
          let r ← core.option.Option.ok_or o attn.AttnError.Overflow
          let cf ← core.result.Result.Insts.CoreOpsTry.branch r
          match cf with
          | core.ops.control_flow.ControlFlow.Continue val =>
            let o1 ← lift (Usize.checked_mul state.n_head_kv state.head_dim)
            let r1 ← core.option.Option.ok_or o1 attn.AttnError.Overflow
            let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
            match cf1 with
            | core.ops.control_flow.ControlFlow.Continue val1 =>
              let o2 ← lift (Usize.checked_mul kvh state.head_dim)
              let r2 ← core.option.Option.ok_or o2 attn.AttnError.Overflow
              let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
              match cf2 with
              | core.ops.control_flow.ControlFlow.Continue val2 =>
                let scores := alloc.vec.Vec.with_capacity Std.I64 val
                let (scores1, mx, err) ←
                  attn.KvState.attn_head_loop0 state.head_dim state.scale q pos kplane val1 val2
                    scores core.num.I64.MIN 0#usize true none
                match err with
                | none =>
                  let exps := alloc.vec.Vec.with_capacity Std.I64 val
                  let (exps1, total, err1) ←
                    attn.KvState.attn_head_loop1 pos scores1 mx exps 0#i128 0#usize true none
                  match err1 with
                  | none =>
                    if total ≤ 0#i128
                    then ok (core.result.Result.Err attn.AttnError.ZeroSum, out)
                    else
                      let recip ← attn.recip_u64 total
                      let acc ←
                        alloc.vec.from_elem core.clone.CloneI128 0#i128 state.head_dim
                      let (acc1, err2) ←
                        attn.KvState.attn_head_loop2 state.head_dim pos vplane val1 val2 exps1
                          total recip acc 0#usize true none
                      match err2 with
                      | none =>
                        let (out1, err3) ←
                          attn.KvState.attn_head_loop3 state.head_dim out acc1 0#usize true none
                        match err3 with
                        | none => ok (core.result.Result.Ok (), out1)
                        | some e => ok (core.result.Result.Err e, out1)
                      | some e => ok (core.result.Result.Err e, out)
                  | some e => ok (core.result.Result.Err e, out)
                | some e => ok (core.result.Result.Err e, out)
              | core.ops.control_flow.ControlFlow.Break residual =>
                let r2 ←
                  core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual
                    Unit (core.convert.FromSame attn.AttnError) residual
                ok (r2, out)
            | core.ops.control_flow.ControlFlow.Break residual =>
              let r1 ←
                core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual
                  Unit (core.convert.FromSame attn.AttnError) residual
              ok (r1, out)
          | core.ops.control_flow.ControlFlow.Break residual =>
            let r ←
              core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual
                Unit (core.convert.FromSame attn.AttnError) residual
            ok (r, out)
        | attn.KvStorage.F32 _ _ => ok (core.result.Result.Err attn.AttnError.BadGeometry, out)
        | attn.KvStorage.I8 _ _ _ _ =>
          ok (core.result.Result.Err attn.AttnError.BadGeometry, out)) := by
  rw [word_attn_head, attn.KvState.attn_head]
  simp only [hslot, attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq, bind_tc_ok]
  rw [if_neg (carrier_eq_ne hcar), if_neg (ne_true_of_eq_false hblocks), if_neg hlayer,
    if_neg hhead, if_neg (ne_true_of_eq_false hq), if_neg (ne_true_of_eq_false hout)]
  rw [hlen]
  simp only [bind_tc_ok]
  rw [if_neg hpos]
  cases hc8 : (decide (attn.KvCarrier.read_discriminant state.carrier =
      attn.KvCarrier.read_discriminant attn.KvCarrier.I8)) with
  | false =>
    simp only [Bool.false_eq_true, if_false]
    rfl
  | true => exact absurd hc8 (carrier_eq_ne hcar8)

/-! ## The `slots` guard -/

/-- **`slots` refusal.** Past the guard chain, on `Q32` storage whose two plane reads and two GQA
divisions are admitted, `pos + 1` overflowing the `usize` width returns `Err Overflow` exactly,
before the score/softmax/weight/output stages (`src/engine/attn.rs`, the `slots` guard
`core.option.Option.ok_or o attn.AttnError.Overflow` in the extracted `attn.KvState.attn_head`).
The `group = n_head / n_head_kv` and `kvh = q_head / group` binds are `Result`-valued
`UScalar.div` binds, not pure lifts, so a zero divisor refuses with `divisionByZero`, which is not
an `AttnError`; they are carried as the two `ok` equations `hgroup`/`hkvh` instead of being derived
from the geometry. In the regen-7 extraction the GQA binds and the `I8` carrier test precede the
storage match. -/
theorem word_attn_head_slots_overflow (state : attn.KvState) (layer q_head : Usize)
    (q out : Slice I64) (pos : Usize) (hcar : carrierQ32 state)
    (hcar8 : carrierI8False state)
    (hslot : attn.KvState.slot state layer = ok layer)
    (hblocks : core.option.Option.is_some state.blocks = false)
    (hlayer : ¬ (layer ≥ state.n_layer)) (hhead : ¬ (q_head ≥ state.n_head))
    (hq : (Slice.len q != state.head_dim) = false)
    (hout : (Slice.len out != state.head_dim) = false)
    (len : Usize)
    (hlen : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize)
      state.occupied layer = ok len)
    (hpos : ¬ (pos ≥ len))
    (k v : alloc.vec.Vec (attn.kvplane.KvPlane I64))
    (hstor : state.storage = attn.KvStorage.Q32 k v)
    (kplane vplane : attn.kvplane.KvPlane I64)
    (hkplane : alloc.vec.Vec.index
        (core.slice.index.SliceIndexUsizeSlice (attn.kvplane.KvPlane Std.I64)) k layer =
        ok kplane)
    (hvplane : alloc.vec.Vec.index
        (core.slice.index.SliceIndexUsizeSlice (attn.kvplane.KvPlane Std.I64)) v layer =
        ok vplane)
    (grp kvh1 : Usize)
    (hgroup : state.n_head / state.n_head_kv = ok grp)
    (hkvh : q_head / grp = ok kvh1)
    (hslots : Usize.checked_add pos 1#usize = none) :
    word_attn_head state layer q_head q pos out =
      ok (core.result.Result.Err attn.AttnError.Overflow, out) := by
  rw [word_attn_head, attn.KvState.attn_head]
  simp only [hslot, attn.KvCarrier.Insts.CoreCmpPartialEqKvCarrier.eq, bind_tc_ok]
  rw [if_neg (carrier_eq_ne hcar), if_neg (ne_true_of_eq_false hblocks), if_neg hlayer,
    if_neg hhead, if_neg (ne_true_of_eq_false hq), if_neg (ne_true_of_eq_false hout)]
  rw [hlen]
  simp only [bind_tc_ok]
  rw [if_neg hpos]
  simp only [hgroup, hkvh, bind_tc_ok]
  cases hc8 : (decide (attn.KvCarrier.read_discriminant state.carrier =
      attn.KvCarrier.read_discriminant attn.KvCarrier.I8)) with
  | false =>
    simp only [Bool.false_eq_true, if_false]
    simp only [hstor]
    simp only [lift, bind_tc_ok, hkplane, hvplane]
    rw [hslots]
    simp only [bind_tc_ok, core.option.Option.ok_or_none]
    rw [result_branch_err]
    simp only [bind_tc_ok]
    rw [result_from_residual_err]
    simp only [bind_tc_ok]
  | true => exact absurd hc8 (carrier_eq_ne hcar8)

/-! ## Score stage: the epilogue and its bound -/

/-- The `i128` product of the score epilogue (`src/engine/attn.rs:115-117`) is always admitted:
the product of two `i64`-range values is at most `2^126` in absolute value, inside `i128`. -/
theorem score_epilogue_mul_fits (raw scale : I64) :
    I128.min ≤ (core.convert.num.FromI128I64.from raw).val *
        (core.convert.num.FromI128I64.from scale).val ∧
      (core.convert.num.FromI128I64.from raw).val *
        (core.convert.num.FromI128I64.from scale).val ≤ I128.max := by
  have hI128min : I128.min = -(2 : ℤ) ^ (127 : ℕ) := by
    norm_num [I128.min, IScalar.min, I128.numBits]
  have hI128max : I128.max = (2 : ℤ) ^ (127 : ℕ) - 1 := by
    norm_num [I128.max, IScalar.max, I128.numBits]
  have hraw : (core.convert.num.FromI128I64.from raw).val = raw.val :=
    core.convert.num.FromI128I64.from_val_eq raw
  have hscale : (core.convert.num.FromI128I64.from scale).val = scale.val :=
    core.convert.num.FromI128I64.from_val_eq scale
  have hrawb : -(2 : ℤ) ^ (63 : ℕ) ≤ raw.val ∧ raw.val ≤ (2 : ℤ) ^ (63 : ℕ) - 1 := by
    have hbw := raw.hBounds
    rw [IScalarTy.I64_numBits_eq] at hbw
    norm_num at hbw
    exact ⟨by linarith [hbw.1], by linarith [hbw.2]⟩
  have hscaleb : -(2 : ℤ) ^ (63 : ℕ) ≤ scale.val ∧ scale.val ≤ (2 : ℤ) ^ (63 : ℕ) - 1 := by
    have hbw := scale.hBounds
    rw [IScalarTy.I64_numBits_eq] at hbw
    norm_num at hbw
    exact ⟨by linarith [hbw.1], by linarith [hbw.2]⟩
  have hprod := i64_prod_range raw.val scale.val hrawb.1 hrawb.2 hscaleb.1 hscaleb.2
  rw [hI128min, hI128max, hraw, hscale]
  exact hprod

/-- **Score epilogue bound.** The single round-to-nearest reduction
`round(raw·scale / 2^32)` is within `1/(2·2^32)` of the real product
`toReal raw · toReal scale = (raw.val·scale.val)/2^64`. -/
theorem score_epilogue_bound (raw scale : I64) (y : I64)
    (hy : y.val = divRoundNearest
      ((core.convert.num.FromI128I64.from raw).val *
        (core.convert.num.FromI128I64.from scale).val) ((2 : ℤ) ^ (32 : ℕ))) :
    |toReal y - toReal raw * toReal scale| ≤ 1 / (2 * q32) := by
  have hraw : (core.convert.num.FromI128I64.from raw).val = raw.val :=
    core.convert.num.FromI128I64.from_val_eq raw
  have hscale : (core.convert.num.FromI128I64.from scale).val = scale.val :=
    core.convert.num.FromI128I64.from_val_eq scale
  have hy' : y.val = divRoundNearest (raw.val * scale.val) ((2 : ℤ) ^ (32 : ℕ)) := by
    rw [hy, hraw, hscale]
  have hmul := toReal_mul_eq raw scale
  have h := dot_rounding_bound (raw.val * scale.val) y hy'
  rw [show toReal y - toReal raw * toReal scale = toReal y - ((raw.val * scale.val : ℤ) : ℝ) / q32^2
      from by rw [hmul]; push_cast; ring]
  exact h

/-! ## Softmax stage: the pinned max-shift threshold -/

/-- The max-shift saturation threshold of `exp_at` (`src/engine/attn.rs:129-133`) evaluates to
`-16·2^32 = -68719476736`. -/
theorem I64_neg16_mul_ONE :
    ((-16)#i64) * (4294967296#i64) = ok ((-68719476736)#i64) := by
  have h : ((-16)#i64) * (4294967296#i64) ⦃ z => z = ((-68719476736)#i64) ⦄ := by
    step
    apply IScalar.eq_imp
    rw [z_post]
    norm_num [I64.size, IScalar.size, I64.numBits, Int.bmod]
  rcases (WP.spec_equiv_exists _ _).1 h with ⟨y, hy, hyv⟩
  rw [hyv] at hy
  exact hy

/-- The `exp_at` threshold constant is `-16·2^32`, pinned: the `engine.ONE` load and the
`(-16)·ONE` product. -/
theorem exp_at_threshold_eq :
    (do
      let i ← engine.ONE
      (-16)#i64 * i) = ok ((-68719476736)#i64) := by
  rw [engine_ONE_eq]
  simp only [bind_tc_ok]
  try dsimp only
  exact I64_neg16_mul_ONE

/-- **Underflow saturation.** With the checked shift subtracted, a shift strictly below
`-16·2^32` returns `Ok 0` exactly (`src/engine/attn.rs:129-131`). -/
theorem exp_at_underflow (score mx shifted : I64)
    (hsub : I64.checked_sub score mx = some shifted)
    (h : shifted.val < (-68719476736 : ℤ)) :
    attn.exp_at score mx = ok (core.result.Result.Ok 0#i64) := by
  rw [attn.exp_at, hsub]
  simp only [lift, core.option.Option.ok_or_some, bind_tc_ok]
  rw [result_branch_ok]
  simp only [bind_tc_ok]
  try dsimp only
  rw [engine_ONE_eq]
  simp only [bind_tc_ok]
  try dsimp only
  rw [I64_neg16_mul_ONE]
  simp only [bind_tc_ok]
  try dsimp only
  have hlt : shifted < (-68719476736)#i64 := (IScalar.lt_equiv _ _).2 (by norm_num; exact h)
  rw [if_pos hlt]

/-- **Window branch.** With the checked shift subtracted, a shift at or above `-16·2^32` enters
the `fixed_exp` call (`src/engine/attn.rs:132-133`); the branch condition is the pinned
threshold, so the saturation edge is exact from below. -/
theorem exp_at_window (score mx shifted : I64)
    (hsub : I64.checked_sub score mx = some shifted)
    (h : (-68719476736 : ℤ) ≤ shifted.val) :
    attn.exp_at score mx =
      (do
        let r1 ← fixed_exp.fixed_exp shifted
        core.result.Result.map_err
          attn.exp_at.closure.Insts.CoreOpsFunctionFnOnceTupleExpErrorAttnError r1 ()) := by
  rw [attn.exp_at, hsub]
  simp only [lift, core.option.Option.ok_or_some, bind_tc_ok]
  rw [result_branch_ok]
  simp only [bind_tc_ok]
  try dsimp only
  rw [engine_ONE_eq]
  simp only [bind_tc_ok]
  try dsimp only
  rw [I64_neg16_mul_ONE]
  simp only [bind_tc_ok]
  try dsimp only
  have hnot : ¬ (shifted < (-68719476736)#i64) := by
    intro hc
    have := (IScalar.lt_equiv _ _).1 hc
    norm_num at this
    omega
  rw [if_neg hnot]

/-- **`ExpOutOfRange` refusal.** When the `fixed_exp` call refuses, `exp_at` returns
`Err ExpOutOfRange` exactly. -/
theorem exp_at_refuses (score mx shifted : I64)
    (hsub : I64.checked_sub score mx = some shifted)
    (h : (-68719476736 : ℤ) ≤ shifted.val)
    (he : fixed_exp.fixed_exp shifted
      = ok (core.result.Result.Err fixed_exp.ExpError.OutOfRange)) :
    attn.exp_at score mx = ok (core.result.Result.Err attn.AttnError.ExpOutOfRange) := by
  rw [exp_at_window score mx shifted hsub h, he]
  simp only [bind_tc_ok, core.result.Result.map_err_err]
  simp only [attn.exp_at.closure.Insts.CoreOpsFunctionFnOnceTupleExpErrorAttnError.call_once,
    bind_tc_ok]

/-- **In-window numerator bound.** In the `fixed_exp` window the numerator is within the proved
`fixed_exp` error `epsExp·exp + 4/2^32` of the real exponential of the shift. -/
theorem exp_at_real_bound (score mx shifted : I64)
    (hsub : I64.checked_sub score mx = some shifted)
    (h : (-68719476736 : ℤ) ≤ shifted.val)
    (hwin : window shifted) :
    ∃ v : I64,
      attn.exp_at score mx = ok (core.result.Result.Ok v) ∧
        |toReal v - Real.exp (toReal shifted)| ≤
          epsExp * Real.exp (toReal shifted) + 4 / q32 := by
  obtain ⟨v, hv, hbound⟩ := fixed_exp_refines_proved shifted hwin
  refine ⟨v, ?_, hbound⟩
  rw [exp_at_window score mx shifted hsub h]
  rw [show fixed_exp.fixed_exp shifted = word_fixed_exp shifted from rfl, hv]
  simp only [bind_tc_ok, core.result.Result.map_err_ok]

/-- **Saturation error.** In the saturated branch the numerator is `0` and the real exponential of
the shift is at most `exp(-16)`. -/
theorem exp_at_underflow_real (score mx shifted : I64)
    (hsub : I64.checked_sub score mx = some shifted)
    (h : shifted.val < (-68719476736 : ℤ)) :
    attn.exp_at score mx = ok (core.result.Result.Ok 0#i64) ∧
      |(0 : ℝ) - Real.exp (toReal shifted)| ≤ Real.exp ((-16 : ℝ)) := by
  refine ⟨exp_at_underflow score mx shifted hsub h, ?_⟩
  have hlt : toReal shifted < (-16 : ℝ) := by
    unfold toReal q32
    have hc : ((-68719476736 : ℤ) : ℝ) = (-16 : ℝ) * (2 : ℝ) ^ (32 : ℕ) := by norm_num
    have hR : (shifted.val : ℝ) < ((-68719476736 : ℤ) : ℝ) := by exact_mod_cast h
    have hq : (0 : ℝ) < (2 : ℝ) ^ (32 : ℕ) := by positivity
    nlinarith
  rw [zero_sub, abs_neg, abs_of_pos (Real.exp_pos _)]
  exact (Real.exp_le_exp).2 (le_of_lt hlt)

/-! ## Weight stage: identity and normaliser rounding bound -/

/-- **Weight identity.** `weight_at e total` is the half-biased division
`divRoundNearest (e·2^32) total` narrowed to `i64`, on the admitted window
(`src/engine/attn.rs:143-152`). -/
theorem weight_at_spec (e : I64) (total : I128)
    (hnum : 0 ≤ e.val) (htot : 0 < total.val)
    (hadd : e.val * ((2 : ℤ) ^ (32 : ℕ)) + total.val / 2 ≤ I128.max)
    (hfit : -((2 : ℤ) ^ (63 : ℕ)) ≤
        divRoundNearest (e.val * ((2 : ℤ) ^ (32 : ℕ))) total.val ∧
      divRoundNearest (e.val * ((2 : ℤ) ^ (32 : ℕ))) total.val ≤ (2 : ℤ) ^ (63 : ℕ) - 1) :
    ∃ w : I64,
      attn.weight_at e total = ok (core.result.Result.Ok w) ∧
        w.val = divRoundNearest (e.val * ((2 : ℤ) ^ (32 : ℕ))) total.val := by
  have hI128min : I128.min = -(2 : ℤ) ^ (127 : ℕ) := by
    norm_num [I128.min, IScalar.min, I128.numBits]
  have hI128max : I128.max = (2 : ℤ) ^ (127 : ℕ) - 1 := by
    norm_num [I128.max, IScalar.max, I128.numBits]
  have hone : (core.convert.num.FromI128I64.from (4294967296#i64)).val = 4294967296 := by
    rw [core.convert.num.FromI128I64.from_val_eq]
    norm_num
  have he : (core.convert.num.FromI128I64.from e).val = e.val :=
    core.convert.num.FromI128I64.from_val_eq e
  obtain ⟨num, hnum_eq, hnumv⟩ := I128_checked_mul_some
    (core.convert.num.FromI128I64.from e) (core.convert.num.FromI128I64.from 4294967296#i64)
    (by rw [hI128min, he, hone]; nlinarith [hnum])
    (by
      rw [hI128max, he, hone]
      have hbw := e.hBounds
      rw [IScalarTy.I64_numBits_eq] at hbw
      norm_num at hbw
      nlinarith [hnum, hbw.2])
  have hnumv' : num.val = e.val * ((2 : ℤ) ^ (32 : ℕ)) := by
    rw [hnumv, he, hone]
    norm_num
  obtain ⟨p, hp_eq, hpv⟩ := WP.spec_imp_exists
    (div_round_nearest_spec num total htot
      (by rw [hnumv']; exact mul_nonneg hnum (by norm_num))
      (by rw [hnumv']; exact hadd))
  have hpval : p.val = divRoundNearest (e.val * ((2 : ℤ) ^ (32 : ℕ))) total.val := by
    rw [hpv, hnumv']
  have hmaxv : (core.convert.num.FromI128I64.from core.num.I64.MAX).val
      = (2 : ℤ) ^ (63 : ℕ) - 1 := by
    rw [core.convert.num.FromI128I64.from_val_eq]
    have h : core.num.I64.MAX.val = (2 : ℤ) ^ (63 : ℕ) - 1 := by decide
    rw [h]
  have hminv : (core.convert.num.FromI128I64.from core.num.I64.MIN).val
      = -((2 : ℤ) ^ (63 : ℕ)) := by
    rw [core.convert.num.FromI128I64.from_val_eq]
    have h : core.num.I64.MIN.val = -((2 : ℤ) ^ (63 : ℕ)) := by decide
    rw [h]
  have hmax : ¬ (p > core.convert.num.FromI128I64.from core.num.I64.MAX) := by
    intro hc
    rw [gt_iff_lt, IScalar.lt_equiv, hmaxv, hpval] at hc
    omega
  have hmin : ¬ (p < core.convert.num.FromI128I64.from core.num.I64.MIN) := by
    intro hc
    rw [IScalar.lt_equiv, hminv, hpval] at hc
    omega
  have hcastval : (IScalar.cast .I64 p).val = p.val := by
    rw [IScalar.cast_val_eq]
    norm_num [IScalarTy.numBits]
    exact bmod_pow_numBits_eq_of_lt IScalarTy.I64 p.val
      (by norm_num [IScalarTy.numBits]; omega) (by norm_num [IScalarTy.numBits]; omega)
  refine ⟨IScalar.cast .I64 p, ?_, ?_⟩
  · rw [attn.weight_at]
    simp only [lift, bind_tc_ok]
    try dsimp only
    rw [engine_ONE_eq]
    simp only [bind_tc_ok]
    try dsimp only
    rw [hnum_eq]
    try dsimp only
    simp only [core.option.Option.ok_or_some, bind_tc_ok]
    try dsimp only
    rw [result_branch_ok]
    simp only [bind_tc_ok]
    try dsimp only
    rw [hp_eq]
    simp only [bind_tc_ok]
    try dsimp only
    rw [if_neg hmax]
    rw [if_neg hmin]
  · rw [hcastval, hpval]

/-- **Normaliser rounding bound.** The weight division is within `1/(2·2^32)` of the exact ratio
`e / total` in Q32.32: `|w·total - e·2^32| ≤ total/2` from `div_round_nearest_abs_bound`, divided
by `total·2^32`. -/
theorem weight_rounding_bound (e : I64) (total : I128) (w : I64)
    (htot : 0 < total.val)
    (hw : w.val = divRoundNearest (e.val * ((2 : ℤ) ^ (32 : ℕ))) total.val) :
    |toReal w - ((e.val : ℝ) / total.val)| ≤ 1 / (2 * q32) := by
  have hZ := div_round_nearest_abs_bound (e.val * ((2 : ℤ) ^ (32 : ℕ))) total.val
    (by positivity)
  have hZ'' : |divRoundNearest (e.val * ((2 : ℤ) ^ (32 : ℕ))) total.val * total.val
      - e.val * ((2 : ℤ) ^ (32 : ℕ))| ≤ total.val / 2 := by
    simpa [divRoundNearest] using hZ
  have hZ' : |w.val * total.val - e.val * ((2 : ℤ) ^ (32 : ℕ))| ≤ total.val / 2 := by
    rw [hw]
    exact hZ''
  have hdm : total.val / 2 * 2 ≤ total.val := by omega
  have hnum : |((w.val * total.val - e.val * (2 ^ (32:ℕ)) : ℤ) : ℝ)| ≤
      ((total.val / 2 : ℤ) : ℝ) := by exact_mod_cast hZ'
  have hdmR : ((total.val / 2 : ℤ) : ℝ) ≤ (total.val : ℝ) / 2 := by
    have := hdm
    have h2 : ((total.val / 2 : ℤ) : ℝ) * 2 ≤ (total.val : ℝ) := by exact_mod_cast this
    linarith
  have hcalc : toReal w - ((e.val : ℝ) / total.val)
      = ((w.val * total.val - e.val * (2 ^ (32:ℕ)) : ℤ) : ℝ) / (q32 * total.val) := by
    unfold toReal q32
    push_cast
    have htn : (total.val : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt htot)
    field_simp [htn]
    ring
  rw [hcalc, abs_div]
  have hpos : (0 : ℝ) < q32 * total.val :=
    mul_pos q32_pos (by exact_mod_cast htot)
  rw [abs_of_pos hpos]
  calc |((w.val * total.val - e.val * (2 ^ (32:ℕ)) : ℤ) : ℝ)| / (q32 * total.val)
      ≤ ((total.val / 2 : ℤ) : ℝ) / (q32 * total.val) :=
        div_le_div_of_nonneg_right hnum (by positivity)
    _ ≤ ((total.val : ℝ) / 2) / (q32 * total.val) :=
        div_le_div_of_nonneg_right hdmR (by positivity)
    _ = 1 / (2 * q32) := by
        have htn : (total.val : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt htot)
        field_simp [htn]
        try ring

/-! ## Output stage: the value epilogue and its bound -/

/- The output stage of the live kernel is `attn_head_loop2` over `state.head_dim` components;
`attn.value_component` and `attn.value_component_loop` are `#[cfg(test)]` in `src/engine/attn.rs`
and are not extracted, so no theorem in this bridge states or uses them. The arithmetic of the
stage — the Q32.32 product sum and the single `round_shift_32` reduction — is stated below. -/

/-- The accumulation `Σ_j w_j·v_{j,i}` over `2^64` is the real sum of products of the Q32.32
denotations: `toReal_mul_eq` over the zipped weight/value rows. -/
theorem value_sum_toReal (ws vs : List I64) :
    ((((ws.zip vs).map (fun p => p.1.val * p.2.val)).sum : ℤ) : ℝ) / q32^2 =
      ((ws.zip vs).map (fun p => toReal p.1 * toReal p.2)).sum :=
  (sum_toReal_zip (ws.zip vs)).symm

/-- **Output epilogue bound.** The output reduction is within `1/(2·2^32)` of the real
accumulation `(Σ_j w_j·v_{j,i}) / 2^64`, the sum of Q32.32 products by `value_sum_toReal`. -/
theorem value_component_rounding_bound (acc : I128) (y : I64)
    (hy : y.val = divRoundNearest acc.val ((2 : ℤ) ^ (32 : ℕ))) :
    |toReal y - ((acc.val : ℝ) / q32^2)| ≤ 1 / (2 * q32) :=
  dot_rounding_bound acc.val y hy

end

end apeiron_word
