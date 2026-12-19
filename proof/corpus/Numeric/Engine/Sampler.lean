/-
Refinement of the extracted engine sampler argmax and the attention KV-state
constructor / append.

The Rust bodies are `nous/src/engine/sampler.rs` (`argmax_fixed`) and `nous/src/engine/attn.rs`
(`KvState::with_carrier`, `KvState::append`); `i64` Q32.32 logits and Q32.32 KV planes. The public
entry points are `apeiron_word.word_argmax_fixed`, `apeiron_word.word_kv_state_new` and
`apeiron_word.word_kv_append`.

`Numeric.Engine.Dot` is imported for the Q32.32 denotation `toReal` and the
extraction package; the loop proof reuses the `loop.spec_decr_nat` decomposition shape of
the row-dot module.

## Statements

* `sampler.argmax_fixed` scans `logits` with `best := 0`, `i := 1` and updates `best` only on
  a strict `>`; the extracted body is `sampler.argmax_fixed_loop`. `argmaxAt logits best` is
  the exact law: `best` is in range, dominates every in-range logit (weakly) and every earlier
  logit (strictly). `argmax_fixed_loop_spec` proves the loop returns such a `best`; the
  `u32` narrowing either returns it as `Ok` or refuses with `LogitsTooLong`.
  The real reading follows from `toReal` being strictly order-preserving.
* `attn.KvState.with_carrier` is a pure constructor: each geometry guard is an exact refusal equality
  (`BadGeometry` for a zero parameter or a nonzero `n_head % n_head_kv` remainder). The `Ok`-arm
  geometry projection is not restated against the r23 tuple return (see the scope note below).
* `attn.KvState.append` tests the layer index first; the layer-out-of-range, both width
  (`RowLength`) and capacity (`CapacityExceeded`) refusals are exact equalities leaving the
  state unchanged. The write law is not established against the r23 flat/spill storage (see the
  residual list).

The `toReal` denotation is the Q32.32 reading from `Numeric.Scale`; the argmax law is stated
over the integers and lifted to the reals by strict order preservation.
-/
import Numeric.Engine.Dot

namespace apeiron_word

open Aeneas Aeneas.Std Result

noncomputable section

/-! ## The safe logit read and the argmax law

`logitAt` reads a position with the default `0` outside the slice, so the predicates below
elaborate without a proof obligation; `logitAt_eq_get` is the bridge to the checked
`Slice` index the extracted body uses. -/

/-- The `j`-th Q32.32 logit, `0` outside the length. -/
def logitAt (logits : Slice I64) (j : Nat) : I64 := logits.val.getD j (0#i64)

/-- Inside the length, `logitAt` is the checked `Slice` index. -/
theorem logitAt_eq_get (logits : Slice I64) {j : Nat} (h : j < logits.val.length) :
    logitAt logits j = logits.val[j] := by
  simp only [logitAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h,
    Option.getD_some]

/-- The exact argmax law: `best` is in range, no in-range logit exceeds it, and every earlier
logit is strictly smaller. The strict part is the "ties resolved to the lowest index" law. -/
def argmaxAt (logits : Slice I64) (best : Nat) : Prop :=
  best < logits.val.length ∧
  (∀ j, j < logits.val.length → (logitAt logits j).val ≤ (logitAt logits best).val) ∧
  (∀ j, j < best → (logitAt logits j).val < (logitAt logits best).val)

/-- The loop invariant of `sampler.argmax_fixed_loop`: `i` is a prefix bound, `best` is the
least-index prefix argmax and is strictly below `i`. -/
def argmaxLoopInv (logits : Slice I64) (best i : Usize) : Prop :=
  i.val ≤ logits.val.length ∧
  best.val < i.val ∧
  (∀ j, j < i.val → (logitAt logits j).val ≤ (logitAt logits best.val).val) ∧
  (∀ j, j < best.val → (logitAt logits j).val < (logitAt logits best.val).val)

/-! ## One loop-body step -/

/-- One step of the argmax scan: with `i` inside the logits, the extracted body reads
`logits[i]` and `logits[best]`, keeps `i` only on a strict `>`, and advances `i` by one. -/
theorem argmax_loop_body_step (logits : Slice I64) (best i : Usize)
    (hi : i.val < logits.val.length) (hinv : argmaxLoopInv logits best i) :
    ∃ best' i',
      sampler.argmax_fixed_loop.body logits best i = ok (ControlFlow.cont (best', i')) ∧
      i'.val = i.val + 1 ∧
      argmaxLoopInv logits best' i' := by
  obtain ⟨hile, hblt, hmax, hstrict⟩ := hinv
  have hblen : best.val < logits.val.length := by omega
  obtain ⟨i2, hi2, hi2v⟩ := WP.spec_imp_exists (Slice.index_usize_spec logits i hi)
  obtain ⟨i3, hi3, hi3v⟩ := WP.spec_imp_exists (Slice.index_usize_spec logits best hblen)
  have h1 : (1#usize).val = 1 := by norm_num
  have hmaxadd : i.val + (1#usize).val ≤ Usize.max := by
    have hb := logits.property
    rw [h1]; omega
  obtain ⟨i4, hi4, hi4v⟩ :=
    WP.spec_imp_exists (Usize.add_spec (x := i) (y := 1#usize) hmaxadd)
  have hi4v' : i4.val = i.val + 1 := by rw [hi4v, h1]
  have hlt : i < Slice.len logits :=
    (UScalar.lt_equiv i (Slice.len logits)).2 (by rw [Slice.len_val]; exact hi)
  have hi2l : i2 = logits.val[i.val] := hi2v
  have hi3l : i3 = logits.val[best.val] := hi3v
  by_cases hcmp : i2 > i3
  · have hcmpv : (logitAt logits best.val).val < (logitAt logits i.val).val := by
      have h := hcmp
      rw [gt_iff_lt] at h
      rw [IScalar.lt_equiv] at h
      rw [hi2l, hi3l] at h
      rwa [logitAt_eq_get logits hblen, logitAt_eq_get logits hi]
    refine ⟨i, i4, ?_, ?_, ?_⟩
    · rw [sampler.argmax_fixed_loop.body]
      rw [if_pos hlt, hi2, hi3]
      simp only [bind_tc_ok]
      rw [if_pos hcmp]
      simp only [bind_tc_ok]
      rw [hi4]
      simp only [bind_tc_ok]
    · exact hi4v'
    · refine ⟨by rw [hi4v']; omega, by rw [hi4v']; omega, ?_, ?_⟩
      · intro j hj
        rw [hi4v'] at hj
        by_cases hji : j < i.val
        · have h1' := hmax j hji
          have h2' := hcmpv
          omega
        · have hje : j = i.val := by omega
          subst hje
          exact le_refl _
      · intro j hj
        have h1' := hmax j hj
        have h2' := hcmpv
        omega
  · have hle : (logitAt logits i.val).val ≤ (logitAt logits best.val).val := by
      have h := hcmp
      rw [gt_iff_lt] at h
      rw [IScalar.lt_equiv] at h
      rw [hi2l, hi3l] at h
      rw [logitAt_eq_get logits hi, logitAt_eq_get logits hblen]
      omega
    refine ⟨best, i4, ?_, ?_, ?_⟩
    · rw [sampler.argmax_fixed_loop.body]
      rw [if_pos hlt, hi2, hi3]
      simp only [bind_tc_ok]
      rw [if_neg hcmp]
      simp only [bind_tc_ok]
      rw [hi4]
      simp only [bind_tc_ok]
    · exact hi4v'
    · refine ⟨by rw [hi4v']; omega, by rw [hi4v']; omega, ?_, ?_⟩
      · intro j hj
        rw [hi4v'] at hj
        by_cases hji : j < i.val
        · exact hmax j hji
        · have hje : j = i.val := by omega
          subst hje
          exact hle
      · intro j hj
        exact hstrict j hj

/-! ## The loop spec -/

/-- On nonempty logits the extracted loop returns an index satisfying `argmaxAt`. -/
theorem argmax_loop_spec (logits : Slice I64) (hne : 0 < logits.val.length) :
    sampler.argmax_fixed_loop logits 0#usize 1#usize ⦃ best => argmaxAt logits best.val ⦄ := by
  unfold sampler.argmax_fixed_loop
  apply loop.spec_decr_nat
    (measure := fun s : Usize × Usize => logits.val.length - s.2.val)
    (inv := fun s : Usize × Usize => argmaxLoopInv logits s.1 s.2)
    (post := fun best : Usize => argmaxAt logits best.val)
  · intro s hs
    rcases s with ⟨best, i⟩
    dsimp only at hs ⊢
    obtain ⟨hile, hblt, hmax, hstrict⟩ := hs
    by_cases hlt : i.val < logits.val.length
    · obtain ⟨best', i', hbody, hi'v, hinv'⟩ :=
        argmax_loop_body_step logits best i hlt ⟨hile, hblt, hmax, hstrict⟩
      rw [hbody]
      refine ⟨hinv', ?_⟩
      show logits.val.length - i'.val < logits.val.length - i.val
      rw [hi'v]; omega
    · have hieq : i.val = logits.val.length := by
        have hge := Nat.le_of_not_lt hlt
        omega
      have hnot : ¬ i < Slice.len logits := by
        intro hc
        have hl := (UScalar.lt_equiv i (Slice.len logits)).1 hc
        rw [Slice.len_val] at hl
        exact hlt hl
      have hbody : sampler.argmax_fixed_loop.body logits best i =
          ok (ControlFlow.done best) := by
        rw [sampler.argmax_fixed_loop.body]
        rw [if_neg hnot]
      rw [hbody]
      refine ⟨?_, ?_, ?_⟩
      · rw [← hieq]; exact hblt
      · intro j hj; exact hmax j (by rw [hieq]; exact hj)
      · intro j hj; exact hstrict j hj
  · refine ⟨?_, ?_, ?_, ?_⟩
    · show (1#usize).val ≤ logits.val.length
      have h1 : (1#usize).val = 1 := by norm_num
      rw [h1]; omega
    · show (0#usize).val < (1#usize).val
      have h0 : (0#usize).val = 0 := by norm_num
      have h1 : (1#usize).val = 1 := by norm_num
      rw [h0, h1]; norm_num
    · intro j hj
      have h1 : (1#usize).val = 1 := by norm_num
      rw [h1] at hj
      have h0 : (0#usize).val = 0 := by norm_num
      rw [h0]
      have hje : j = 0 := by omega
      subst hje
      exact le_refl _
    · intro j hj
      have h0 : (0#usize).val = 0 := by norm_num
      rw [h0] at hj
      omega

/-- Existential form: the loop returns an in-range least-index argmax. -/
theorem argmax_fixed_loop_eq (logits : Slice I64) (hne : 0 < logits.val.length) :
    ∃ best : Usize, argmaxAt logits best.val ∧
      sampler.argmax_fixed_loop logits 0#usize 1#usize = ok best := by
  obtain ⟨b, hb, hpost⟩ := WP.spec_imp_exists (argmax_loop_spec logits hne)
  exact ⟨b, hpost, hb⟩

/-! ## The public argmax laws -/

/-- **Empty-logit refusal.** An empty logit vector returns `Err EmptyLogits` exactly. -/
theorem word_argmax_fixed_empty (logits : Slice I64) (h : logits.val = []) :
    word_argmax_fixed logits =
      ok (core.result.Result.Err sampler.SamplerError.EmptyLogits) := by
  have hem : core.slice.Slice.is_empty logits = ok true := by
    simp [core.slice.Slice.is_empty, Slice.length, h]
  unfold word_argmax_fixed sampler.argmax_fixed
  rw [hem]
  simp

/-- **Argmax law.** On nonempty logits the scan determines the least-index argmax `best`; the
`u32` narrowing returns it when it fits and refuses `LogitsTooLong` otherwise. -/
theorem word_argmax_fixed_spec (logits : Slice I64) (hne : 0 < logits.val.length) :
    ∃ best : Nat, argmaxAt logits best ∧
      (best ≤ U32.max →
        ∃ u : U32, word_argmax_fixed logits = ok (core.result.Result.Ok u) ∧ u.val = best) ∧
      (U32.max < best →
        word_argmax_fixed logits =
          ok (core.result.Result.Err sampler.SamplerError.LogitsTooLong)) := by
  obtain ⟨b, hbloop, hbpost⟩ := WP.spec_imp_exists (argmax_loop_spec logits hne)
  have hne' : logits.val ≠ [] := by
    intro h; rw [h] at hne; simp at hne
  have hem : core.slice.Slice.is_empty logits = ok false := by
    simp [core.slice.Slice.is_empty, Slice.length, List.length_eq_zero_iff, hne']
  obtain ⟨r, hr, hpost⟩ := WP.spec_imp_exists
    (core.convert.num.ptr_try_from_impls.TryFromU32Usize.try_from.step_spec b)
  have hunf : word_argmax_fixed logits =
      (do
        let best ← sampler.argmax_fixed_loop logits 0#usize 1#usize
        let r ← core.convert.num.ptr_try_from_impls.TryFromU32Usize.try_from best
        core.result.Result.map_err
          sampler.argmax_fixed.closure.Insts.CoreOpsFunctionFnOnceTupleTryFromIntErrorSamplerError
          r ()) := by
    unfold word_argmax_fixed sampler.argmax_fixed
    rw [hem]
    simp only [bind_tc_ok]
    rw [if_neg (by simp)]
  refine ⟨b.val, hbpost, ?_, ?_⟩
  · intro hle
    obtain ⟨u, hur, huv⟩ := hpost.1 hle
    refine ⟨u, ?_, huv⟩
    rw [hunf, hbloop]
    simp only [bind_tc_ok]
    rw [hr]
    simp only [bind_tc_ok]
    rw [hur]
    simp only [core.result.Result.map_err_ok]
  · intro hgt
    rw [hunf, hbloop]
    simp only [bind_tc_ok]
    rw [hr]
    simp only [bind_tc_ok]
    rw [hpost.2 hgt]
    simp only [core.result.Result.map_err_err]
    rw [sampler.argmax_fixed.closure.Insts.CoreOpsFunctionFnOnceTupleTryFromIntErrorSamplerError.call_once]
    simp only [bind_tc_ok]

/-! ## The real reading -/

/-- `toReal` preserves the integer order (weakly). -/
theorem toReal_le_toReal {a b : I64} (h : a.val ≤ b.val) : toReal a ≤ toReal b := by
  unfold toReal
  exact div_le_div_of_nonneg_right (by exact_mod_cast h) (le_of_lt q32_pos)

/-- `toReal` is strictly order-preserving. -/
theorem toReal_lt_toReal {a b : I64} (h : a.val < b.val) : toReal a < toReal b := by
  unfold toReal
  exact div_lt_div_of_pos_right (by exact_mod_cast h) q32_pos

/-- The argmax law read over the real logits: no in-range real logit exceeds the winner, and
every earlier real logit is strictly smaller. This is the strict-argmax conclusion of
`Nous.Model.strictWinner_strict_argmax`; the integer gaps are not uniformly bounded, so the
`StrictWinner` margin form is stated only when a margin is supplied. -/
theorem argmaxAt_real (logits : Slice I64) (best : Nat) (h : argmaxAt logits best) :
    (∀ j, j < logits.val.length → toReal (logitAt logits j) ≤ toReal (logitAt logits best)) ∧
    (∀ j, j < best → toReal (logitAt logits j) < toReal (logitAt logits best)) := by
  obtain ⟨_, hmax, hstrict⟩ := h
  exact ⟨fun j hj => toReal_le_toReal (hmax j hj),
    fun j hj => toReal_lt_toReal (hstrict j hj)⟩

/-- The owned-plane `deref_mut` arm, reduced: the plane's row slice and the back-closure
rebuilding the plane from a written slice, with the continuation applied. -/
theorem stp_kplaneDerefMut_Owned {T β : Type} {words : alloc.vec.Vec T}
    (f : (Slice T) × (Slice T → attn.kvplane.KvPlane T) → Result β) :
    (do let (s, d) ← attn.kvplane.KvPlane.Insts.CoreOpsDerefDerefMutSlice.deref_mut
          { inner := attn.kvplane.Inner.Owned words }
        f (s, d)) =
      f (words.slice,
        fun s1 => { inner := attn.kvplane.Inner.Owned (alloc.vec.Vec.ofSlice s1) }) := by
  simp [attn.kvplane.KvPlane.Insts.CoreOpsDerefDerefMutSlice.deref_mut, alloc.vec.Vec.deref_mut,
    lift, bind_tc_ok, uncurry_apply_pair]

/-! ## The attention KV-state constructor

`attn.KvState.with_carrier` is the port-map row 5 allocator: five zero-parameter guards, the GQA
divisibility guard, the `fixed_rsqrt` window, and the two checked plane products. The refusals
below are the guard equalities. The `Ok`-arm geometry projection is a named residual (the r23
tuple return blocks the projection tactic); the scope note below states it. -/

/-- **Zero `n_layer`.** Returns `Err BadGeometry` exactly. -/
theorem word_kv_state_new_layer_zero (n_head n_head_kv head_dim cap : Usize) :
    word_kv_state_new 0#usize n_head n_head_kv head_dim cap =
      ok (core.result.Result.Err attn.AttnError.BadGeometry) := by
  simp [word_kv_state_new, attn.KvState.with_carrier, attn.checked_geometry,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual,
    core.convert.FromSame.from, bind_tc_ok]

/-- **Zero `n_head`.** Returns `Err BadGeometry` exactly when `n_layer` is nonzero. -/
theorem word_kv_state_new_head_zero (n_layer n_head_kv head_dim cap : Usize)
    (h : n_layer ≠ 0#usize) :
    word_kv_state_new n_layer 0#usize n_head_kv head_dim cap =
      ok (core.result.Result.Err attn.AttnError.BadGeometry) := by
  simp [word_kv_state_new, attn.KvState.with_carrier, attn.checked_geometry, h,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual,
    core.convert.FromSame.from, bind_tc_ok]

/-- **Zero `n_head_kv`.** Returns `Err BadGeometry` exactly when the earlier guards pass. -/
theorem word_kv_state_new_kv_zero (n_layer n_head head_dim cap : Usize)
    (h1 : n_layer ≠ 0#usize) (h2 : n_head ≠ 0#usize) :
    word_kv_state_new n_layer n_head 0#usize head_dim cap =
      ok (core.result.Result.Err attn.AttnError.BadGeometry) := by
  simp [word_kv_state_new, attn.KvState.with_carrier, attn.checked_geometry, h1, h2,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual,
    core.convert.FromSame.from, bind_tc_ok]

/-- **Zero `head_dim`.** Returns `Err BadGeometry` exactly when the earlier guards pass. -/
theorem word_kv_state_new_head_dim_zero (n_layer n_head n_head_kv cap : Usize)
    (h1 : n_layer ≠ 0#usize) (h2 : n_head ≠ 0#usize) (h3 : n_head_kv ≠ 0#usize) :
    word_kv_state_new n_layer n_head n_head_kv 0#usize cap =
      ok (core.result.Result.Err attn.AttnError.BadGeometry) := by
  simp [word_kv_state_new, attn.KvState.with_carrier, attn.checked_geometry, h1, h2, h3,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual,
    core.convert.FromSame.from, bind_tc_ok]

/-- **Zero `cap`.** Returns `Err BadGeometry` exactly when the earlier guards pass. -/
theorem word_kv_state_new_cap_zero (n_layer n_head n_head_kv head_dim : Usize)
    (h1 : n_layer ≠ 0#usize) (h2 : n_head ≠ 0#usize) (h3 : n_head_kv ≠ 0#usize)
    (h4 : head_dim ≠ 0#usize) :
    word_kv_state_new n_layer n_head n_head_kv head_dim 0#usize =
      ok (core.result.Result.Err attn.AttnError.BadGeometry) := by
  simp [word_kv_state_new, attn.KvState.with_carrier, attn.checked_geometry, h1, h2, h3, h4,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual,
    core.convert.FromSame.from, bind_tc_ok]

/-- **GQA divisibility.** A nonzero remainder `n_head % n_head_kv` returns `Err BadGeometry`
exactly when the zero guards pass. -/
theorem word_kv_state_new_not_multiple (nl nh nk hd cap : Usize)
    (h1 : nl ≠ 0#usize) (h2 : nh ≠ 0#usize) (h3 : nk ≠ 0#usize)
    (h4 : hd ≠ 0#usize) (h5 : cap ≠ 0#usize) (h6 : nh.val % nk.val ≠ 0) :
    word_kv_state_new nl nh nk hd cap =
      ok (core.result.Result.Err attn.AttnError.BadGeometry) := by
  simp [word_kv_state_new, attn.KvState.with_carrier, attn.checked_geometry, h1, h2, h3, h4,
    h5, core.num.Usize.is_multiple_of, UScalar.is_multiple_of, h6,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTryTraitFromResidualResultInfallible.from_residual,
    core.convert.FromSame.from, bind_tc_ok]

/-! ### Scope note (r23 extraction)

The r23 body routes the geometry guards through
`attn.checked_geometry`, whose `Ok` arm is a tuple whose second component (`scale`) is the
`fixed_rsqrt` output; the five record fields are the constructor arguments by construction. The
pre-r23 projection theorem is not restated here: its proof peeled the inline guards and the tuple
destructuring no longer reduces under the `let (plane, scale) := val` binding in the `Ok` arm. The
five exact refusal equalities above are the part of the constructor this module establishes. -/

/-! ## The attention KV-state append -/

/-- **Layer refusal.** A layer index at or past the layer count returns `Err LayerOutOfRange`
exactly and leaves the state unchanged. -/
theorem word_kv_append_layer_refusal (self : attn.KvState) (layer : Usize)
    (k_rows v_rows : Slice I64) (h : self.n_layer ≤ layer) :
    word_kv_append self layer k_rows v_rows =
      ok (core.result.Result.Err (attn.AttnError.LayerOutOfRange layer self.n_layer), self) := by
  unfold word_kv_append attn.KvState.append
  rw [if_pos h]

/-- **Width refusal (keys).** With an in-range layer and the checked width, a `k_rows` block that
is not `n_head_kv · head_dim` wide returns `Err RowLength width got` exactly and leaves the state
unchanged. -/
theorem word_kv_append_row_length_k (self : attn.KvState) (layer : Usize)
    (k_rows v_rows : Slice I64) (w : Usize)
    (hlayer : ¬ self.n_layer ≤ layer)
    (hw_eq : self.n_head_kv.checked_mul self.head_dim = some w)
    (hk : ¬ Slice.len k_rows = w) :
    word_kv_append self layer k_rows v_rows =
      ok (core.result.Result.Err (attn.AttnError.RowLength w (Slice.len k_rows)), self) := by
  have hne : (Slice.len k_rows != w) = true := by simpa using hk
  unfold word_kv_append attn.KvState.append
  rw [if_neg hlayer, hw_eq]
  simp only [lift, bind_tc_ok, core.option.Option.ok_or_some,
    core.result.Result.Insts.CoreOpsTry.branch]
  rw [hne]
  simp

/-- **Width refusal (values).** Same as the key arm with matching `k_rows` and short `v_rows`. -/
theorem word_kv_append_row_length_v (self : attn.KvState) (layer : Usize)
    (k_rows v_rows : Slice I64) (w : Usize)
    (hlayer : ¬ self.n_layer ≤ layer)
    (hw_eq : self.n_head_kv.checked_mul self.head_dim = some w)
    (hk : Slice.len k_rows = w)
    (hv : ¬ Slice.len v_rows = w) :
    word_kv_append self layer k_rows v_rows =
      ok (core.result.Result.Err (attn.AttnError.RowLength w (Slice.len v_rows)), self) := by
  have hnek : (Slice.len k_rows != w) = false := by simp [hk]
  have hnev : (Slice.len v_rows != w) = true := by simpa using hv
  unfold word_kv_append attn.KvState.append
  rw [if_neg hlayer, hw_eq]
  simp only [lift, bind_tc_ok, core.option.Option.ok_or_some,
    core.result.Result.Insts.CoreOpsTry.branch]
  rw [hnek, hnev]
  simp

/-- **Capacity refusal.** With an in-range layer, the checked width, both row blocks at that
width and a full layer (`cap ≤ occupied[layer]`), append returns `Err CapacityExceeded cap`
exactly and leaves the state unchanged. The guards precede every allocation. -/
theorem word_kv_append_capacity_refusal (self : attn.KvState) (layer : Usize)
    (k_rows v_rows : Slice I64) (w : Usize)
    (hlayer : ¬ self.n_layer ≤ layer)
    (hw_eq : self.n_head_kv.checked_mul self.head_dim = some w)
    (hk : Slice.len k_rows = w) (hv : Slice.len v_rows = w)
    (hbnd : layer.val < self.occupied.length)
    (hpos : self.cap.val ≤ (self.occupied.val[layer.val]).val) :
    word_kv_append self layer k_rows v_rows =
      ok (core.result.Result.Err (attn.AttnError.CapacityExceeded self.cap), self) := by
  have hnek : (Slice.len k_rows != w) = false := by simp [hk]
  have hnev : (Slice.len v_rows != w) = false := by simp [hv]
  obtain ⟨pos, hpos_eq, hpos_val⟩ :=
    WP.spec_imp_exists (alloc.vec.Vec.index_usize_spec self.occupied layer hbnd)
  have hge : self.cap ≤ pos := by
    rw [UScalar.le_equiv, hpos_val]
    exact hpos
  unfold word_kv_append attn.KvState.append
  rw [if_neg hlayer, hw_eq]
  simp only [lift, bind_tc_ok, core.option.Option.ok_or_some,
    core.result.Result.Insts.CoreOpsTry.branch]
  rw [hnek, hnev]
  simp only [Bool.false_eq_true, if_false]
  rw [alloc.vec.Vec.index_slice_index, hpos_eq]
  simp only [bind_tc_ok]
  rw [if_pos hge]

/-! ## Residual obligations (not established here)

The following rows are named, unproven obligations at grade `anchor`.

* `attn.KvState.with_carrier` `Ok` arm: the r23 body returns `(plane, scale)` from
  `attn.checked_geometry` and builds the record from the constructor arguments; the tuple
  destructuring `let (plane, scale) := val` blocks the projection tactic that worked on the r22
  inline guards. The five geometry fields are definitionally the arguments of the record the
  body writes; the statement is `s.n_layer = nl ∧ …`. The five refusal equalities above are
  established.
* `attn.KvState.append` write law: the r23 body runs `attn.KvState.append_loop0` over the
  per-carrier storage and then `attn.KvState.seal_completed_block`. The `Q32` write goes through
  `attn.kvplane.KvPlane.Insts.CoreOpsDerefDerefMutSlice.deref_mut`, an admitted boundary axiom
  (`proof/boundary-axioms.txt`) whose returned slice and back-function are unconstrained, so the
  written row content is not derivable from the extraction. The four refusal equalities above are
  established and precede the loop.
* `word_kv_state_new` `scale` field: `s.scale = fixed_rsqrt (hd·2^32)` needs the `hcast` value
  preservation and the `I64.checked_mul hd_signed engine.ONE` result; the guards do not pin it.
-/
end

end apeiron_word
