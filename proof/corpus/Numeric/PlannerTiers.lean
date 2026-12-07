/-
Refinement of the extracted MoE tier planner, laws P1 to P3, and the tally count-range arm T3
(epic `ten-roots`).

The Rust bodies are `src/engine/ops/planner.rs`. `planner.plan_tiers`
(`src/engine/ops/planner.rs:288-350`) places the experts over the tiers hottest first: the
storage order by `(density descending, bytes ascending, index ascending)` computed by
`rank_of` over the cross-product comparison `precedes`, its inverse `at_rank`, and a first-fit
fold over the storage positions by `first_fit`/`admitted`, a fit being
`used[t] + bytes[e] <= caps[t]` in one checked step.

## Landed here

* `plan_tiers_ok_spec`: on `bytes` of the traffic length and at most `2^32 - 1` tiers, a run
  that returns `Ok plan` gives a plan of one entry per expert tied to the pure first-fit fold
  `ffFold` of this module, with the pure facts `ffFold_used_sum`, `ffFold_used_le`,
  `ffFold_plan_lt`, `ffFold_used_mono` and `ffFold_plan_stable`.
* `word_plan_tiers_fits` (law P1): for every tier, the sum of the byte sizes of the experts
  planned into it is at most the tier capacity.
* `word_plan_tiers_one_home` (law P2): the plan has one entry per expert and every entry is a
  tier index below the tier count.
* `word_plan_tiers_maximal` (law P3): for every expert `e` and every hotter tier `t`, that is
  `t < plan[e]`, `bytes[e] + sum(bytes[e'] : plan[e'] = t) > caps[t]`; by law P1 the sum is the
  load of `t` at the end of the fold, so this is `bytes[e] > free[t]` for
  `free[t] = caps[t] - used[t]`.
* `word_tally_routes_no_overflow` (law T3): `tally_routes` never refuses with `Overflow`. A
  counter leaves `u64` only at its `2^64`-th increment, and one window holds fewer than `2^64`
  selections because the window length is a `usize`, so the checked addition of the extraction
  cannot fail on any input. This is the vacuous form the module doc allows: the kernel keeps
  the checked addition, and no equality here pins `Overflow`.

## Trust boundary

Reaches the extracted `planner.plan_tiers(.loop0/1/2(.body))`, `planner.rank_of(.loop.body)`,
`planner.precedes`, `planner.first_fit(.loop.body)`, `planner.admitted` and
`planner.tally_routes` of `proof/Wave1TenRoots.lean` through `Numeric.Planner`. Laws C1 to C3
and T1, T2 live in `Numeric.Planner`; law P4 (storage-order agreement under permutations of
equal `(traffic, bytes)` pairs) stays open here. Does not cover rustc/LLVM codegen, the kernel
ABI, GPU/SPIR-V.
-/
import Numeric.Planner

namespace apeiron_word

open Aeneas Aeneas.Std Result

set_option maxHeartbeats 1000000

/-- `(UScalar.cast U32 h).val` reads back the tier index, which fits `u32` under the up-front
tier-count guard of `plan_tiers`. -/
private theorem usize_cast_u32_val (h : Usize) (hh : h.val < 2^32) :
    (UScalar.cast UScalarTy.U32 h).val = h.val := by
  rw [UScalar.cast_val_eq, UScalarTy.U32_numBits_eq]
  exact Nat.mod_eq_of_lt hh

/-- `(x != y) ≠ true` reads back the equality of the `.val` reads. -/
private theorem bne_ne_true_iff_eq_val {ty : UScalarTy} {x y : UScalar ty}
    (h : ¬ ((x != y) = true)) : x.val = y.val := by
  by_contra hc
  exact h (bne_iff_ne.mpr fun hceq => hc (by rw [hceq]))

/-- The `.val` reads of a `u64` slice, as a function over the indices. -/
private def sliceVals (s : Slice U64) : ℕ → ℕ := fun i => (s.val.getD i 0#u64).val

/-- The `.val` reads of a `usize` vector, as a function over the indices. -/
private def vecUsizeVals (v : alloc.vec.Vec Usize) : ℕ → ℕ :=
  fun p => (v.val.getD p 0#usize).val

/-! ## 1. The storage order of law P -/

/-- The comparison `planner.precedes` performs over the `.val` reads: zero-byte experts first,
by index among themselves; then density descending by the cross product, with no division;
ties by bytes ascending, then by index ascending. -/
def precedesV (tv bv : ℕ → ℕ) (a b : ℕ) : Bool :=
  if bv a = 0 then decide (bv b ≠ 0 ∨ a < b)
  else if bv b = 0 then false
  else
    decide (tv a * bv b > tv b * bv a ∨
      (tv a * bv b = tv b * bv a ∧ (bv a < bv b ∨ (bv a = bv b ∧ a < b))))

theorem precedesV_zero_zero {tv bv : ℕ → ℕ} {a b : ℕ} (ha : bv a = 0) (hb : bv b = 0) :
    precedesV tv bv a b = decide (a < b) := by
  rw [precedesV, if_pos ha, hb]
  by_cases hlt : a < b
  · rw [decide_eq_true (by simp [hlt]), decide_eq_true hlt]
  · rw [decide_eq_false (by simp [hlt]), decide_eq_false hlt]

theorem precedesV_zero_pos {tv bv : ℕ → ℕ} {a b : ℕ} (ha : bv a = 0) (hb : bv b ≠ 0) :
    precedesV tv bv a b = true := by
  rw [precedesV, if_pos ha]
  exact decide_eq_true (by simp [hb])

theorem precedesV_pos_zero {tv bv : ℕ → ℕ} {a b : ℕ} (ha : bv a ≠ 0) (hb : bv b = 0) :
    precedesV tv bv a b = false := by
  rw [precedesV, if_neg ha, if_pos hb]

theorem precedesV_pos_pos {tv bv : ℕ → ℕ} {a b : ℕ} (ha : bv a ≠ 0) (hb : bv b ≠ 0) :
    precedesV tv bv a b =
      decide (tv a * bv b > tv b * bv a ∨
        (tv a * bv b = tv b * bv a ∧ (bv a < bv b ∨ (bv a = bv b ∧ a < b)))) := by
  rw [precedesV, if_neg ha, if_neg hb]

theorem precedesV_irrefl (tv bv : ℕ → ℕ) (a : ℕ) : precedesV tv bv a a = false := by
  by_cases ha : bv a = 0
  · rw [precedesV_zero_zero ha ha]
    exact decide_eq_false (by omega)
  · rw [precedesV_pos_pos ha ha]
    refine decide_eq_false ?_
    rintro (h | ⟨h, hc⟩)
    · omega
    · rcases hc with hc | ⟨hc, he⟩
      · omega
      · omega

theorem precedesV_asym (tv bv : ℕ → ℕ) (a b : ℕ) (h : precedesV tv bv a b = true) :
    precedesV tv bv b a = false := by
  by_cases ha : bv a = 0
  · by_cases hb : bv b = 0
    · rw [precedesV_zero_zero ha hb, decide_eq_true_iff] at h
      rw [precedesV_zero_zero hb ha]
      exact decide_eq_false (by omega)
    · exact precedesV_pos_zero hb ha
  · by_cases hb : bv b = 0
    · rw [precedesV_pos_zero ha hb] at h
      exact absurd h (by simp)
    · rw [precedesV_pos_pos ha hb, decide_eq_true_iff] at h
      rw [precedesV_pos_pos hb ha]
      refine decide_eq_false ?_
      rcases h with hprod | ⟨hprod, htie⟩
      · rintro (h' | ⟨_, _⟩)
        · omega
        · omega
      · rintro (h' | ⟨_, htie'⟩)
        · omega
        · rcases htie with h1 | ⟨h11, _⟩ <;> rcases htie' with h'1 | ⟨h'11, h'12⟩
          · omega
          · omega
          · omega
          · omega

theorem precedesV_trans (tv bv : ℕ → ℕ) (a b c : ℕ)
    (hab : precedesV tv bv a b = true) (hbc : precedesV tv bv b c = true) :
    precedesV tv bv a c = true := by
  by_cases ha : bv a = 0
  · by_cases hb : bv b = 0
    · by_cases hc : bv c = 0
      · rw [precedesV_zero_zero ha hb, decide_eq_true_iff] at hab
        rw [precedesV_zero_zero hb hc, decide_eq_true_iff] at hbc
        rw [precedesV_zero_zero ha hc]
        exact decide_eq_true (by omega)
      · exact precedesV_zero_pos ha (by simp [hc])
    · by_cases hc : bv c = 0
      · rw [precedesV_pos_zero hb hc] at hbc
        exact absurd hbc (by simp)
      · exact precedesV_zero_pos ha (by simp [hc])
  · by_cases hb : bv b = 0
    · rw [precedesV_pos_zero ha hb] at hab
      exact absurd hab (by simp)
    · by_cases hc : bv c = 0
      · rw [precedesV_pos_zero hb hc] at hbc
        exact absurd hbc (by simp)
      · -- all three have bytes: the cross-product chain over ℕ, no division
        rw [precedesV_pos_pos ha hb, decide_eq_true_iff] at hab
        rw [precedesV_pos_pos hb hc, decide_eq_true_iff] at hbc
        rw [precedesV_pos_pos ha hc]
        refine decide_eq_true ?_
        rcases hab with hab | ⟨heqab, hab'⟩
        · rcases hbc with hbc | ⟨heqbc, _⟩
          · -- strict, strict: multiply the two strict steps by the remaining byte size
            refine Or.inl ?_
            by_contra hcon
            have h2 : tv a * bv b * bv c > tv b * bv a * bv c :=
              Nat.mul_lt_mul_of_pos_right hab (by omega)
            have h3 : tv b * bv c * bv a > tv c * bv b * bv a :=
              Nat.mul_lt_mul_of_pos_right hbc (by omega)
            have e1 : tv a * bv b * bv c = tv a * bv c * bv b := by ring
            have e2 : tv b * bv a * bv c = tv b * bv c * bv a := by ring
            have e3 : tv c * bv b * bv a = tv c * bv a * bv b := by ring
            have h2' : tv a * bv c * bv b > tv b * bv c * bv a := by
              rw [e1, e2] at h2
              exact h2
            have h3' : tv b * bv c * bv a > tv c * bv a * bv b := by
              rw [e3] at h3
              exact h3
            have h6 : tv a * bv c * bv b ≤ tv c * bv a * bv b :=
              Nat.mul_le_mul_right _ (by omega)
            omega
          · -- strict, equal
            refine Or.inl ?_
            have h2 : tv a * bv b * bv c > tv b * bv a * bv c :=
              Nat.mul_lt_mul_of_pos_right hab (by omega)
            have h3 : tv b * bv a * bv c = tv b * bv c * bv a := by ring
            have h4 : tv b * bv c * bv a = tv c * bv b * bv a := by rw [heqbc]
            have h5 : tv a * bv b * bv c = tv a * bv c * bv b := by ring
            have h6 : tv c * bv b * bv a = tv c * bv a * bv b := by ring
            have h7 : tv a * bv c * bv b > tv c * bv a * bv b := by omega
            exact Nat.lt_of_mul_lt_mul_right h7
        · rcases hbc with hbc | ⟨heqbc, _⟩
          · -- equal, strict
            refine Or.inl ?_
            have h2 : tv b * bv c * bv a > tv c * bv b * bv a :=
              Nat.mul_lt_mul_of_pos_right hbc (by omega)
            have h3 : tv a * bv b * bv c = tv b * bv a * bv c := by rw [heqab]
            have h4 : tv b * bv a * bv c = tv b * bv c * bv a := by ring
            have h5 : tv c * bv b * bv a = tv c * bv a * bv b := by ring
            have h6 : tv a * bv b * bv c = tv a * bv c * bv b := by ring
            have h7 : tv a * bv c * bv b > tv c * bv a * bv b := by omega
            exact Nat.lt_of_mul_lt_mul_right h7
          · -- equal, equal: the bytes and index chain decides
            refine Or.inr ⟨?_, by omega⟩
            have h2 : tv a * bv c * bv b = tv c * bv a * bv b := by
              calc tv a * bv c * bv b = (tv a * bv b) * bv c := by ring
                _ = (tv b * bv a) * bv c := by rw [heqab]
                _ = (tv b * bv c) * bv a := by ring
                _ = (tv c * bv b) * bv a := by rw [heqbc]
                _ = (tv c * bv a) * bv b := by ring
            exact Nat.eq_of_mul_eq_mul_right (by omega) h2

theorem precedesV_trich (tv bv : ℕ → ℕ) (a b : ℕ) (hne : a ≠ b) :
    precedesV tv bv a b = true ∨ precedesV tv bv b a = true := by
  by_cases ha : bv a = 0
  · by_cases hb : bv b = 0
    · rw [precedesV_zero_zero ha hb, precedesV_zero_zero hb ha]
      rcases Nat.lt_trichotomy a b with h | h | h
      · exact Or.inl (decide_eq_true (by omega))
      · exact absurd h hne
      · exact Or.inr (decide_eq_true (by omega))
    · exact Or.inl (precedesV_zero_pos ha hb)
  · by_cases hb : bv b = 0
    · exact Or.inr (precedesV_zero_pos hb ha)
    · rcases Nat.lt_trichotomy (tv a * bv b) (tv b * bv a) with hp | hp | hp
      · exact Or.inr (by rw [precedesV_pos_pos hb ha]; exact decide_eq_true (by omega))
      · rcases Nat.lt_trichotomy (bv a) (bv b) with hbb | hbb | hbb
        · exact Or.inl (by rw [precedesV_pos_pos ha hb]; exact decide_eq_true (by omega))
        · rcases Nat.lt_trichotomy a b with hab | hab | hab
          · exact Or.inl (by rw [precedesV_pos_pos ha hb]; exact decide_eq_true (by omega))
          · exact absurd hab hne
          · exact Or.inr (by rw [precedesV_pos_pos hb ha]; exact decide_eq_true (by omega))
        · exact Or.inr (by rw [precedesV_pos_pos hb ha]; exact decide_eq_true (by omega))
      · exact Or.inl (by rw [precedesV_pos_pos ha hb]; exact decide_eq_true (by omega))

/-! ## 2. The pure rank of the storage order -/

/-- The number of experts below `k` that come before `e` in the storage order, matching the
`planner.rank_of` loop over `other`. -/
def rankScan (tv bv : ℕ → ℕ) (e : ℕ) : ℕ → ℕ
  | 0 => 0
  | (k+1) => (if k ≠ e ∧ precedesV tv bv k e then 1 else 0) + rankScan tv bv e k

theorem rankScan_succ_true (tv bv : ℕ → ℕ) (e k : ℕ)
    (h : k ≠ e ∧ precedesV tv bv k e) :
    rankScan tv bv e (k+1) = 1 + rankScan tv bv e k := by
  rw [rankScan, if_pos h]

theorem rankScan_succ_false (tv bv : ℕ → ℕ) (e k : ℕ)
    (h : ¬ (k ≠ e ∧ precedesV tv bv k e)) :
    rankScan tv bv e (k+1) = rankScan tv bv e k := by
  rw [rankScan, if_neg h]
  omega

theorem rankScan_le (tv bv : ℕ → ℕ) (e : ℕ) : ∀ k, rankScan tv bv e k ≤ k := by
  intro k
  induction k with
  | zero => simp [rankScan]
  | succ k ih =>
    rw [rankScan]
    by_cases hc : k ≠ e ∧ precedesV tv bv k e
    · rw [if_pos hc]; omega
    · rw [if_neg hc]; omega

/-- The expert `e` itself never joins its own rank count, so the rank stays below the expert
count. -/
theorem rankScan_lt (tv bv : ℕ → ℕ) (e : ℕ) :
    ∀ n, e < n → rankScan tv bv e n + 1 ≤ n := by
  intro n
  induction n with
  | zero => intro h; exact absurd h (Nat.not_lt_zero e)
  | succ n ih =>
    intro h
    by_cases he : e = n
    · rw [he]
      have h0 : ¬ (n ≠ n ∧ precedesV tv bv n n) := by
        rintro ⟨hne, _⟩
        omega
      have hle := rankScan_le tv bv n n
      rw [rankScan_succ_false _ _ _ _ h0]
      omega
    · have hn : e < n := by omega
      have hlt := ih hn
      by_cases hc : n ≠ e ∧ precedesV tv bv n e
      · rw [rankScan_succ_true _ _ _ _ hc]; omega
      · rw [rankScan_succ_false _ _ _ _ hc]; omega

/-- While scanning the same prefix, `a`'s rank count is bounded by `b`'s whenever `a` precedes
`b`: every expert that joins `a`'s count joins `b`'s too, by transitivity and asymmetry. -/
theorem rankScan_le_of_precedes (tv bv : ℕ → ℕ) (a b : ℕ)
    (hab : precedesV tv bv a b = true)
    (htrans : ∀ j, precedesV tv bv j a = true → precedesV tv bv j b = true) :
    ∀ k, rankScan tv bv a k ≤ rankScan tv bv b k := by
  intro k
  induction k with
  | zero => simp [rankScan]
  | succ k ih =>
    simp only [rankScan]
    by_cases hka : k ≠ a ∧ precedesV tv bv k a = true
    · have hkb : k ≠ b ∧ precedesV tv bv k b = true := by
        refine ⟨fun hc => ?_, htrans k hka.2⟩
        rw [hc] at hka
        rw [precedesV_asym tv bv a b hab] at hka
        exact absurd hka.2 (by simp)
      rw [if_pos hka, if_pos hkb]
      omega
    · by_cases hkb : k ≠ b ∧ precedesV tv bv k b = true
      · rw [if_neg hka, if_pos hkb]
        omega
      · rw [if_neg hka, if_neg hkb]
        omega

/-- Along the storage order the rank is strictly increasing: every expert ranked below `a` is
ranked below `b` by transitivity, and `a` itself joins `b`'s rank while leaving `a`'s. -/
theorem rankScan_strict (tv bv : ℕ → ℕ) (a b : ℕ)
    (hab : precedesV tv bv a b = true)
    (htrans : ∀ j, precedesV tv bv j a = true → precedesV tv bv j b = true) :
    ∀ k, a < k → rankScan tv bv a k + 1 ≤ rankScan tv bv b k := by
  intro k
  induction k with
  | zero => intro h; omega
  | succ k ih =>
    intro hak
    simp only [rankScan]
    by_cases hka : k ≠ a ∧ precedesV tv bv k a = true
    · have hkb : k ≠ b ∧ precedesV tv bv k b = true := by
        refine ⟨fun hc => ?_, htrans k hka.2⟩
        rw [hc] at hka
        rw [precedesV_asym tv bv a b hab] at hka
        exact absurd hka.2 (by simp)
      rw [if_pos hka, if_pos hkb]
      have hprev := ih (by omega)
      omega
    · by_cases hak' : a = k
      · -- a = k: the step does not count `a` itself, but it counts `a` into `b`'s rank
        have hneab : a ≠ b := by
          intro hc
          rw [hc] at hab
          rw [precedesV_irrefl tv bv b] at hab
          exact absurd hab (by simp)
        have hkb : k ≠ b ∧ precedesV tv bv k b = true := by
          rw [← hak']
          exact ⟨hneab, hab⟩
        rw [if_neg hka, if_pos hkb]
        have hmono := rankScan_le_of_precedes tv bv a b hab htrans k
        omega
      · have hlt : a < k := by omega
        have hprev := ih hlt
        by_cases hkb : k ≠ b ∧ precedesV tv bv k b = true
        · rw [if_neg hka, if_pos hkb]
          omega
        · rw [if_neg hka, if_neg hkb]
          omega

/-- The rank is injective on the experts below `n`: the storage order is total, so two distinct
experts rank each other and one rank must differ. -/
theorem rankScan_inj (tv bv : ℕ → ℕ) (n : ℕ) :
    ∀ a b, a < n → b < n → a ≠ b → rankScan tv bv a n ≠ rankScan tv bv b n := by
  intro a b ha hb hab
  rcases precedesV_trich tv bv a b hab with h | h
  · have h1 := rankScan_strict tv bv a b h (fun j hj => precedesV_trans tv bv j a b hj h) n
      (by omega)
    omega
  · have h1 := rankScan_strict tv bv b a h (fun j hj => precedesV_trans tv bv j b a hj h) n
      (by omega)
    omega

/-- The rank map `e ↦ rankScan e n` is a bijection of the experts below `n`. -/
theorem rankScan_surj (tv bv : ℕ → ℕ) (n : ℕ)
    (hlt : ∀ e < n, rankScan tv bv e n < n) :
    ∀ p < n, ∃ e < n, rankScan tv bv e n = p := by
  intro p hp
  have hinj : Function.Injective fun (i : Fin n) =>
      (⟨rankScan tv bv i.val n, hlt i.val i.isLt⟩ : Fin n) := by
    intro i j hij
    have hval := congrArg Fin.val hij
    refine Fin.ext ?_
    by_contra hne
    exact absurd hval (rankScan_inj tv bv n i.val j.val i.isLt j.isLt hne)
  obtain ⟨i, hi⟩ := (Finite.injective_iff_surjective.mp hinj) (⟨p, hp⟩ : Fin n)
  exact ⟨i.val, i.isLt, congrArg Fin.val hi⟩

/-! ## 3. The extracted `precedes` and `rank_of` -/

/-- The extracted `planner.precedes` computes `precedesV` on the `.val` reads and never fails:
two cross products of `u64` values cannot leave `u128`. -/
theorem precedes_spec (traffic bytes : Slice U64) (a b : Usize)
    (ha : a.val < traffic.val.length) (hb : b.val < traffic.val.length)
    (hblen : bytes.val.length = traffic.val.length) :
    planner.precedes traffic bytes a b =
      ok (core.result.Result.Ok
        (precedesV (sliceVals traffic) (sliceVals bytes) a.val b.val)) := by
  have hbl : a.val < bytes.val.length := by rw [hblen]; exact ha
  have hbb : b.val < bytes.val.length := by rw [hblen]; exact hb
  have hidxa : Slice.index_usize bytes a = ok (bytes.val.getD a.val 0#u64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hbl, List.getD_eq_getElem _ _ hbl]
  have hidxb : Slice.index_usize bytes b = ok (bytes.val.getD b.val 0#u64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hbb, List.getD_eq_getElem _ _ hbb]
  have hidxla : Slice.index_usize traffic a = ok (traffic.val.getD a.val 0#u64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem ha, List.getD_eq_getElem _ _ ha]
  have hidxlb : Slice.index_usize traffic b = ok (traffic.val.getD b.val 0#u64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hb, List.getD_eq_getElem _ _ hb]
  rw [planner.precedes, hidxa]
  simp only [bind_tc_ok]
  by_cases ha0 : (bytes.val.getD a.val 0#u64).val = 0
  · -- the zero-byte branch of `a`
    have haeq : bytes.val.getD a.val 0#u64 = 0#u64 := UScalar.eq_of_val_eq ha0
    rw [if_pos haeq, if_pos haeq, hidxb]
    simp only [bind_tc_ok]
    by_cases hbne : (bytes.val.getD b.val 0#u64 != 0#u64) = true
    · have hbval : sliceVals bytes b.val ≠ 0 := fun hc =>
        bne_iff_ne.mp hbne (UScalar.eq_of_val_eq hc)
      rw [if_pos hbne]
      rw [precedesV_zero_pos (show sliceVals bytes a.val = 0 from ha0) hbval]
    · have hbval0 : sliceVals bytes b.val = 0 := bne_ne_true_iff_eq_val hbne
      rw [if_neg hbne]
      rw [precedesV_zero_zero (show sliceVals bytes a.val = 0 from ha0) hbval0]
      simp only [UScalar.lt_equiv]
  · -- `a` has bytes
    have hane : ¬ (bytes.val.getD a.val 0#u64 = 0#u64) := fun hc => ha0 (by rw [hc]; simp)
    rw [if_neg hane, hidxb]
    simp only [bind_tc_ok]
    by_cases hb0 : (bytes.val.getD b.val 0#u64) = 0#u64
    · have hbval0 : sliceVals bytes b.val = 0 := by
        simp only [sliceVals]; rw [hb0]; decide
      rw [if_pos hb0, if_neg hane]
      rw [precedesV_pos_zero (show sliceVals bytes a.val ≠ 0 from ha0) hbval0]
    · have hbval : sliceVals bytes b.val ≠ 0 := fun hc =>
        hb0 (UScalar.eq_of_val_eq hc)
      rw [if_neg hb0, hidxla, hidxlb]
      simp only [bind_tc_ok, lift]
      -- the two cross products cannot overflow `u128`
      have hb64a : (traffic.val.getD a.val 0#u64).val < 2^64 := by
        simpa using (traffic.val.getD a.val 0#u64).hBounds
      have hb64b : (bytes.val.getD b.val 0#u64).val < 2^64 := by
        simpa using (bytes.val.getD b.val 0#u64).hBounds
      have hb64c : (traffic.val.getD b.val 0#u64).val < 2^64 := by
        simpa using (traffic.val.getD b.val 0#u64).hBounds
      have hb64d : (bytes.val.getD a.val 0#u64).val < 2^64 := by
        simpa using (bytes.val.getD a.val 0#u64).hBounds
      have hp1 : (traffic.val.getD a.val 0#u64).val * (bytes.val.getD b.val 0#u64).val
          ≤ 2^128 - 1 :=
        Nat.le_trans (Nat.mul_le_mul (Nat.le_of_lt_succ hb64a) (Nat.le_of_lt_succ hb64b))
          (by norm_num)
      have hp2 : (traffic.val.getD b.val 0#u64).val * (bytes.val.getD a.val 0#u64).val
          ≤ 2^128 - 1 :=
        Nat.le_trans (Nat.mul_le_mul (Nat.le_of_lt_succ hb64c) (Nat.le_of_lt_succ hb64d))
          (by norm_num)
      have hs1 := U128.checked_mul_bv_spec
        (core.convert.num.FromU128U64.from (traffic.val.getD a.val 0#u64))
        (core.convert.num.FromU128U64.from (bytes.val.getD b.val 0#u64))
      have hs2 := U128.checked_mul_bv_spec
        (core.convert.num.FromU128U64.from (traffic.val.getD b.val 0#u64))
        (core.convert.num.FromU128U64.from (bytes.val.getD a.val 0#u64))
      cases hc1 : U128.checked_mul
          (core.convert.num.FromU128U64.from (traffic.val.getD a.val 0#u64))
          (core.convert.num.FromU128U64.from (bytes.val.getD b.val 0#u64)) with
      | none =>
        rw [hc1] at hs1
        simp only [] at hs1
        rw [U128.max_eq, core.convert.num.FromU128U64.from_val_eq,
          core.convert.num.FromU128U64.from_val_eq] at hs1
        omega
      | some v1 =>
        rw [hc1] at hs1
        simp only [] at hs1
        rw [core.convert.num.FromU128U64.from_val_eq,
          core.convert.num.FromU128U64.from_val_eq] at hs1
        obtain ⟨_, hv1, -⟩ := hs1
        simp only [core.option.Option.ok_or_some, bind_tc_ok,
          core.result.Result.Insts.CoreOpsTry.branch, bind_tc_ok]
        cases hc2 : U128.checked_mul
            (core.convert.num.FromU128U64.from (traffic.val.getD b.val 0#u64))
            (core.convert.num.FromU128U64.from (bytes.val.getD a.val 0#u64)) with
        | none =>
          rw [hc2] at hs2
          simp only [] at hs2
          rw [U128.max_eq, core.convert.num.FromU128U64.from_val_eq,
            core.convert.num.FromU128U64.from_val_eq] at hs2
          omega
        | some v2 =>
          rw [hc2] at hs2
          simp only [] at hs2
          rw [core.convert.num.FromU128U64.from_val_eq,
            core.convert.num.FromU128U64.from_val_eq] at hs2
          obtain ⟨_, hv2, -⟩ := hs2
          simp only [core.option.Option.ok_or_some, bind_tc_ok]
          -- the three-way comparison, branch by branch over the scalar reads, against the
          -- pure `precedesV` value
          rw [precedesV_pos_pos (show sliceVals bytes a.val ≠ 0 from ha0)
            (show sliceVals bytes b.val ≠ 0 from hbval)]
          by_cases hsv : v1 > v2
          · rw [if_pos hsv]
            rw [decide_eq_true (by
              refine Or.inl ?_
              simp only [sliceVals]
              rw [← hv1, ← hv2]
              exact (UScalar.lt_equiv v2 v1).mpr hsv)]
          · rw [if_neg hsv]
            by_cases hseq : v1 = v2
            · rw [if_pos hseq]
              have hp : sliceVals traffic ↑a * sliceVals bytes ↑b
                  = sliceVals traffic ↑b * sliceVals bytes ↑a := by
                simp only [sliceVals]
                rw [← hv1, ← hv2]
                exact congrArg (fun x : U128 => (x : ℕ)) hseq
              by_cases hbi : bytes.val.getD a.val 0#u64 < bytes.val.getD b.val 0#u64
              · rw [if_pos hbi]
                rw [decide_eq_true (Or.inr ⟨hp, Or.inl ((UScalar.lt_equiv _ _).mp hbi)⟩)]
              · rw [if_neg hbi]
                by_cases hbe : bytes.val.getD a.val 0#u64 = bytes.val.getD b.val 0#u64
                · rw [if_pos hbe]
                  have hbeNat : sliceVals bytes ↑a = sliceVals bytes ↑b := by
                    simp only [sliceVals]
                    exact congrArg (fun x : U64 => (x : ℕ)) hbe
                  by_cases hlt : a < b
                  · rw [decide_eq_true hlt,
                      decide_eq_true (Or.inr ⟨hp, Or.inr ⟨hbeNat, (UScalar.lt_equiv a b).mp hlt⟩⟩)]
                  · rw [decide_eq_false hlt,
                      decide_eq_false (by
                        rintro (hd1 | ⟨hd2, hd3⟩)
                        · omega
                        · rcases hd3 with hd3 | ⟨_, hdi⟩
                          · exact hbi ((UScalar.lt_equiv _ _).mpr hd3)
                          · exact hlt ((UScalar.lt_equiv a b).mpr hdi))]
                · rw [if_neg hbe]
                  rw [decide_eq_false (by
                    rintro (hd1 | ⟨hd2, hd3⟩)
                    · omega
                    · rcases hd3 with hd3 | ⟨hdB, _⟩
                      · exact hbi ((UScalar.lt_equiv _ _).mpr hd3)
                      · exact hbe (UScalar.eq_of_val_eq hdB))]
            · rw [if_neg hseq]
              have hne : (v1 : ℕ) ≠ (v2 : ℕ) := fun hc => hseq (UScalar.eq_of_val_eq hc)
              rw [decide_eq_false (by
                rintro (hd1 | ⟨hd2, _⟩)
                · simp only [sliceVals] at hd1
                  rw [← hv1, ← hv2] at hd1
                  exact hsv ((UScalar.lt_equiv v2 v1).mpr (by omega))
                · simp only [sliceVals] at hd2
                  rw [← hv1, ← hv2] at hd2
                  exact hne hd2)]

/-- One live step of the `rank_of` loop: the scan advances by one expert, carrying the exact
pure rank and no failure, because `planner.precedes` never fails. -/
theorem rank_of_loop_body_step (traffic bytes : Slice U64) (e n : Usize)
    (hn : n.val = traffic.val.length) (hblen : bytes.val.length = traffic.val.length)
    (he : e.val < n.val)
    (rank other : Usize) (ok1 : Bool) (err : Option planner.PlannerError)
    (hok : ok1 = true) (herr : err = none) (ho : other.val < n.val)
    (hscan : rank.val = rankScan (sliceVals traffic) (sliceVals bytes) e.val other.val) :
    WP.spec (planner.rank_of_loop.body traffic bytes e n rank other ok1 err)
      (fun cf => ∃ r2 o2 ok2 err2,
        cf = ControlFlow.cont (r2, o2, ok2, err2) ∧
        r2.val = rankScan (sliceVals traffic) (sliceVals bytes) e.val (other.val + 1) ∧
        o2.val = other.val + 1 ∧ ok2 = true ∧ err2 = none) := by
  rw [WP.spec_equiv_exists]
  have hot : other.val < traffic.val.length := by rw [← hn]; exact ho
  have hnm : n.val ≤ Usize.max := by rw [hn]; exact Slice.property traffic
  have hone : (1#usize).val = 1 := by decide
  have homax : other.val + (1#usize).val ≤ Usize.max := by rw [hone]; omega
  have hpred := precedes_spec traffic bytes other e hot
    (by rw [← hn]; exact he) hblen
  obtain ⟨o1, haddo, ho1v⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := other) (y := 1#usize) homax)
  have ho1' : o1.val = other.val + 1 := by rw [ho1v, hone]
  by_cases hne : other = e
  · -- the expert itself does not join its own rank count
    have hbne : ¬ ((other != e) = true) := by
      intro hc
      rw [hne] at hc
      simp at hc
    refine ⟨ControlFlow.cont (rank, o1, true, err), ?_, rank, o1, true, err, rfl, ?_, ho1',
      rfl, herr⟩
    · rw [planner.rank_of_loop.body, if_pos ((UScalar.lt_equiv _ _).2 ho), if_pos hok,
        if_neg hbne, haddo]
      simp only [bind_tc_ok]
      rfl
    · rw [hscan, rankScan_succ_false _ _ _ _ (by rw [hne]; omega)]
  · -- a different expert: `precedes` succeeds with the pure comparison
    have hbne : (other != e) = true := bne_iff_ne.mpr hne
    have hrmax : rank.val + (1#usize).val ≤ Usize.max := by
      have hrle := rankScan_le (sliceVals traffic) (sliceVals bytes) e.val other.val
      rw [hscan, hone]
      omega
    obtain ⟨r1, hadd, hr1v⟩ := WP.spec_imp_exists
      (Usize.add_spec (x := rank) (y := 1#usize) hrmax)
    have hr1' : r1.val = rank.val + 1 := by rw [hr1v, hone]
    by_cases hprec : precedesV (sliceVals traffic) (sliceVals bytes) other.val e.val = true
    · have hpos : other.val ≠ e.val ∧ precedesV (sliceVals traffic) (sliceVals bytes)
          other.val e.val :=
        ⟨fun hc => hne (UScalar.eq_of_val_eq hc), hprec⟩
      refine ⟨ControlFlow.cont (r1, o1, true, err), ?_, r1, o1, true, err, rfl, ?_, ho1',
        rfl, herr⟩
      · rw [planner.rank_of_loop.body, if_pos ((UScalar.lt_equiv _ _).2 ho), if_pos hok,
          if_pos hbne, hpred]
        simp only [bind_tc_ok, if_pos hprec, hadd, haddo]
        rfl
      · rw [hr1', hscan, rankScan_succ_true _ _ _ _ hpos]
        omega
    · have h0 : ¬ (other.val ≠ e.val ∧ precedesV (sliceVals traffic) (sliceVals bytes)
          other.val e.val) := fun hc => hprec hc.2
      refine ⟨ControlFlow.cont (rank, o1, true, err), ?_, rank, o1, true, err, rfl, ?_,
        ho1', rfl, herr⟩
      · rw [planner.rank_of_loop.body, if_pos ((UScalar.lt_equiv _ _).2 ho), if_pos hok,
          if_pos hbne, hpred]
        simp only [bind_tc_ok, if_neg hprec, haddo]
        rfl
      · rw [hscan, rankScan_succ_false _ _ _ _ h0]

/-- The `rank_of` loop: it scans every expert below `n`, carrying the exact pure rank and no
failure. -/
theorem rank_of_loop_spec (traffic bytes : Slice U64) (e n : Usize)
    (hn : n.val = traffic.val.length) (hblen : bytes.val.length = traffic.val.length)
    (he : e.val < n.val)
    (rank other : Usize) (ok1 : Bool) (err : Option planner.PlannerError)
    (hj : other.val ≤ n.val) (hok : ok1 = true) (herr : err = none)
    (hscan : rank.val = rankScan (sliceVals traffic) (sliceVals bytes) e.val other.val) :
    WP.spec (planner.rank_of_loop traffic bytes e n rank other ok1 err)
      (fun b : Usize × Option planner.PlannerError =>
        b.2 = none ∧ b.1.val = rankScan (sliceVals traffic) (sliceVals bytes) e.val n.val) := by
  have hgoal : WP.spec
      (loop (fun (st : Usize × Usize × Bool × Option planner.PlannerError) =>
        planner.rank_of_loop.body traffic bytes e n st.1 st.2.1 st.2.2.1 st.2.2.2)
        (rank, other, ok1, err))
      (fun b : Usize × Option planner.PlannerError =>
        b.2 = none ∧ b.1.val = rankScan (sliceVals traffic) (sliceVals bytes) e.val n.val) := by
    apply loop.spec_decr_nat
      (measure := fun st : Usize × Usize × Bool × Option planner.PlannerError =>
        n.val - st.2.1.val)
      (inv := fun st : Usize × Usize × Bool × Option planner.PlannerError =>
        st.2.2.1 = true ∧ st.2.2.2 = none ∧ st.2.1.val ≤ n.val ∧
        st.1.val = rankScan (sliceVals traffic) (sliceVals bytes) e.val st.2.1.val)
      (post := fun b : Usize × Option planner.PlannerError =>
        b.2 = none ∧ b.1.val = rankScan (sliceVals traffic) (sliceVals bytes) e.val n.val)
    · intro st hst
      obtain ⟨hstok, hsterr, hstj, hstscan⟩ := hst
      by_cases hlt : st.2.1.val < n.val
      · obtain ⟨cf, hcf, hpost⟩ := WP.spec_imp_exists
          (rank_of_loop_body_step traffic bytes e n hn hblen he st.1 st.2.1 st.2.2.1 st.2.2.2
            hstok hsterr hlt hstscan)
        obtain ⟨r2, o2, ok2, err2, hcfg, hr2, ho2, hok2, herr2⟩ := hpost
        rw [hcfg] at hcf
        simp only [hcf]
        exact ⟨⟨hok2, herr2, by rw [ho2]; omega, by rw [hr2, ho2]⟩, by rw [ho2]; omega⟩
      · have hnot : ¬ (st.2.1 < n) := fun hc => hlt ((UScalar.lt_equiv _ _).1 hc)
        have hbody : planner.rank_of_loop.body traffic bytes e n st.1 st.2.1 st.2.2.1 st.2.2.2
            = ok (ControlFlow.done (st.1, st.2.2.2)) := by
          rw [planner.rank_of_loop.body, if_neg hnot]
        rw [hbody]
        simp only [WP.spec_ok]
        have heq : st.2.1.val = n.val := by omega
        rw [heq] at hstscan
        exact ⟨hsterr, hstscan⟩
    · exact ⟨hok, herr, hj, hscan⟩
  unfold planner.rank_of_loop
  exact hgoal

/-- The pure rank: `rank_of` returns the number of experts that come before `e` in the storage
order, and never fails (the cross products of `u64` values cannot leave `u128`). -/
theorem rank_of_spec (traffic bytes : Slice U64) (e : Usize)
    (he : e.val < traffic.val.length) (hblen : bytes.val.length = traffic.val.length) :
    ∃ r : Usize, planner.rank_of traffic bytes e = ok (core.result.Result.Ok r) ∧
      r.val = rankScan (sliceVals traffic) (sliceVals bytes) e.val (Slice.len traffic).val := by
  have hn : (Slice.len traffic).val = traffic.val.length := Slice.len_val traffic
  have hzero : (0#usize).val = 0 := by decide
  obtain ⟨⟨r, err0⟩, hloop, hpost⟩ := WP.spec_imp_exists
    (rank_of_loop_spec traffic bytes e (Slice.len traffic) hn hblen he 0#usize 0#usize true
      none (by rw [hzero]; exact Nat.zero_le _) rfl rfl
      (by rw [hzero]; simp [rankScan]))
  have herr0 : err0 = none := hpost.1
  refine ⟨r, ?_, hpost.2⟩
  rw [planner.rank_of, hloop]
  simp only [bind_tc_ok, herr0]
  rfl
/-! ## 4. The `plan_tiers` rank pass -/

/-- One live step of the rank pass: `rank_of` succeeds, and the rank vector grows by one exact
entry. -/
theorem plan_tiers_loop0_body_step (traffic bytes : Slice U64) (n : Usize)
    (hn : n.val = traffic.val.length) (hblen : bytes.val.length = traffic.val.length)
    (rank : alloc.vec.Vec Usize) (expert : Usize) (ok1 : Bool)
    (err : Option planner.PlannerError)
    (hok : ok1 = true) (herr : err = none) (he : expert.val < n.val)
    (hrl : rank.val.length = n.val)
    (hsc : ∀ e < expert.val, (rank.val.getD e 0#usize).val =
      rankScan (sliceVals traffic) (sliceVals bytes) e n.val) :
    WP.spec (planner.plan_tiers_loop0.body traffic bytes n rank expert ok1 err)
      (fun cf => ∃ rank2 ex2 ok2 err2,
        cf = ControlFlow.cont (rank2, ex2, ok2, err2) ∧ ok2 = true ∧ err2 = none ∧
        ex2.val = expert.val + 1 ∧ rank2.val.length = n.val ∧
        ∀ e < expert.val + 1, (rank2.val.getD e 0#usize).val =
          rankScan (sliceVals traffic) (sliceVals bytes) e n.val) := by
  rw [WP.spec_equiv_exists]
  have hvi : alloc.vec.Vec.index_usize rank expert = ok (rank.val.getD expert.val 0#usize) := by
    rw [alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq,
      List.getElem?_eq_getElem (by rw [hrl]; exact he),
      List.getD_eq_getElem _ _ (by rw [hrl]; exact he)]
  have him : alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice Std.Usize) rank
      expert = ok (rank.val.getD expert.val 0#usize, alloc.vec.Vec.set rank expert) := by
    rw [alloc.vec.Vec.index_mut_slice_index]
    unfold alloc.vec.Vec.index_mut_usize
    rw [hvi]
    simp only [bind_tc_ok]
  obtain ⟨r, hr, hrval⟩ := rank_of_spec traffic bytes expert
    (by rw [← hn]; exact he) hblen
  have hnm : n.val ≤ Usize.max := by rw [hn]; exact Slice.property traffic
  have hone : (1#usize).val = 1 := by decide
  obtain ⟨ex1, hadd, hex1v⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := expert) (y := 1#usize) (by rw [hone]; omega))
  have hex1' : ex1.val = expert.val + 1 := by rw [hex1v, hone]
  refine ⟨ControlFlow.cont (alloc.vec.Vec.set rank expert r, ex1, true, err), ?_,
    alloc.vec.Vec.set rank expert r, ex1, true, err, rfl, rfl, herr, hex1', ?_, ?_⟩
  · rw [planner.plan_tiers_loop0.body, if_pos ((UScalar.lt_equiv _ _).2 he), if_pos hok, hr]
    simp only [bind_tc_ok, him, hadd]
    first
    | rfl
    | simp
  · rw [alloc.vec.Vec.set_val_eq, List.length_set]
    exact hrl
  have hnl : (Slice.len traffic).val = traffic.val.length := Slice.len_val traffic
  · intro e he2
    by_cases heq : e = expert.val
    · rw [heq, alloc.vec.Vec.set_val_eq, list_getD_set_self _ _ _ _ (by rw [hrl]; exact he)]
      rw [hnl] at hrval
      rw [hn]
      exact hrval
    · rw [alloc.vec.Vec.set_val_eq,
        list_getD_set_ne (fun hc => heq hc.symm) _ _ (by rw [hrl]; omega)]
      exact hsc e (by omega)

/-- The rank pass of `plan_tiers`: after the loop, the rank vector holds the exact pure rank of
every expert, and no failure occurred. -/
theorem plan_tiers_loop0_spec (traffic bytes : Slice U64) (n : Usize)
    (hn : n.val = traffic.val.length) (hblen : bytes.val.length = traffic.val.length)
    (rank : alloc.vec.Vec Usize) (expert : Usize) (ok1 : Bool)
    (err : Option planner.PlannerError)
    (hj : expert.val ≤ n.val) (hrl : rank.val.length = n.val) (hok : ok1 = true)
    (herr : err = none)
    (hsc : ∀ e < expert.val, (rank.val.getD e 0#usize).val =
      rankScan (sliceVals traffic) (sliceVals bytes) e n.val) :
    WP.spec (planner.plan_tiers_loop0 traffic bytes n rank expert ok1 err)
      (fun b : (alloc.vec.Vec Usize) × (Option planner.PlannerError) =>
        b.2 = none ∧ b.1.val.length = n.val ∧
        ∀ e < n.val, (b.1.val.getD e 0#usize).val =
          rankScan (sliceVals traffic) (sliceVals bytes) e n.val) := by
  have hgoal : WP.spec
      (loop (fun (st : (alloc.vec.Vec Usize) × Usize × Bool ×
        (Option planner.PlannerError)) =>
        planner.plan_tiers_loop0.body traffic bytes n st.1 st.2.1 st.2.2.1 st.2.2.2)
        (rank, expert, ok1, err))
      (fun b : (alloc.vec.Vec Usize) × (Option planner.PlannerError) =>
        b.2 = none ∧ b.1.val.length = n.val ∧
        ∀ e < n.val, (b.1.val.getD e 0#usize).val =
          rankScan (sliceVals traffic) (sliceVals bytes) e n.val) := by
    apply loop.spec_decr_nat
      (measure := fun st : (alloc.vec.Vec Usize) × Usize × Bool ×
        (Option planner.PlannerError) => n.val - st.2.1.val)
      (inv := fun st : (alloc.vec.Vec Usize) × Usize × Bool ×
        (Option planner.PlannerError) =>
        st.2.2.1 = true ∧ st.2.2.2 = none ∧ st.2.1.val ≤ n.val ∧ st.1.val.length = n.val ∧
        ∀ e < st.2.1.val, (st.1.val.getD e 0#usize).val =
          rankScan (sliceVals traffic) (sliceVals bytes) e n.val)
      (post := fun b : (alloc.vec.Vec Usize) × (Option planner.PlannerError) =>
        b.2 = none ∧ b.1.val.length = n.val ∧
        ∀ e < n.val, (b.1.val.getD e 0#usize).val =
          rankScan (sliceVals traffic) (sliceVals bytes) e n.val)
    · intro st hst
      obtain ⟨hstok, hsterr, hstj, hstrl, hstsc⟩ := hst
      by_cases hlt : st.2.1.val < n.val
      · obtain ⟨cf, hcf, hpost⟩ := WP.spec_imp_exists
          (plan_tiers_loop0_body_step traffic bytes n hn hblen st.1 st.2.1 st.2.2.1 st.2.2.2
            hstok hsterr hlt hstrl hstsc)
        obtain ⟨rank2, ex2, ok2, err2, hcfg, hok2, herr2, hex2, hrl2, hsc2⟩ := hpost
        rw [hcfg] at hcf
        rw [hcf, WP.spec_ok]
        have h3 : ex2.val ≤ n.val := by rw [hex2]; omega
        have h5 : ∀ e_1 < ex2.val, (rank2.val.getD e_1 0#usize).val =
            rankScan (sliceVals traffic) (sliceVals bytes) e_1 n.val := fun e_1 he_1 => by
          rw [hex2] at he_1
          exact hsc2 e_1 he_1
        have h6 : n.val - ex2.val < n.val - st.2.1.val := by rw [hex2]; omega
        exact And.intro ⟨hok2, herr2, h3, hrl2, h5⟩ h6
      · have hnot : ¬ (st.2.1 < n) := fun hc => hlt ((UScalar.lt_equiv _ _).1 hc)
        have hbody : planner.plan_tiers_loop0.body traffic bytes n st.1 st.2.1 st.2.2.1
            st.2.2.2 = ok (ControlFlow.done (st.1, st.2.2.2)) := by
          rw [planner.plan_tiers_loop0.body, if_neg hnot]
        rw [hbody]
        simp only [WP.spec_ok]
        have heq : st.2.1.val = n.val := by omega
        rw [heq] at hstsc
        exact ⟨hsterr, hstrl, hstsc⟩
    · exact ⟨hok, herr, hj, hrl, hsc⟩
  unfold planner.plan_tiers_loop0
  exact hgoal

/-! ## 5. The inverse of the storage order -/

/-- One live step of the inverse pass: the expert at rank position `rankScan e n` becomes `e`,
and the distinctness of the ranks keeps every earlier entry. -/
theorem plan_tiers_loop1_body_step (tv bv : ℕ → ℕ) (n : Usize)
    (rank : alloc.vec.Vec Usize) (at_rank : alloc.vec.Vec Usize) (expert : Usize)
    (hrl : rank.val.length = n.val)
    (hr : ∀ e < n.val, (rank.val.getD e 0#usize).val = rankScan tv bv e n.val)
    (hlt : ∀ e < n.val, rankScan tv bv e n.val < n.val)
    (hinj : ∀ a b, a < n.val → b < n.val → rankScan tv bv a n.val = rankScan tv bv b n.val →
      a = b)
    (hnmax : n.val ≤ Usize.max)
    (he : expert.val < n.val) (hal : at_rank.val.length = n.val)
    (hsc : ∀ e < expert.val, (at_rank.val.getD (rankScan tv bv e n.val) 0#usize).val = e) :
    WP.spec (planner.plan_tiers_loop1.body n rank at_rank expert)
      (fun cf => ∃ at2 ex2, cf = ControlFlow.cont (at2, ex2) ∧ ex2.val = expert.val + 1 ∧
        at2.val.length = n.val ∧
        ∀ e < expert.val + 1, (at2.val.getD (rankScan tv bv e n.val) 0#usize).val = e) := by
  rw [WP.spec_equiv_exists]
  have hre : (rank.val.getD expert.val 0#usize).val = rankScan tv bv expert.val n.val :=
    hr expert.val he
  have hvb : (rank.val.getD expert.val 0#usize).val < n.val := by
    rw [hre]; exact hlt expert.val he
  have hvatb : (rank.val.getD expert.val 0#usize).val < at_rank.val.length := by
    rw [hal]; exact hvb
  have hvi : alloc.vec.Vec.index_usize rank expert = ok (rank.val.getD expert.val 0#usize) := by
    rw [alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq,
      List.getElem?_eq_getElem (by rw [hrl]; exact he),
      List.getD_eq_getElem _ _ (by rw [hrl]; exact he)]
  have hcur : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize) rank
      expert = ok (rank.val.getD expert.val 0#usize) := by
    rw [alloc.vec.Vec.index_slice_index]
    exact hvi
  have hvat : alloc.vec.Vec.index_usize at_rank (rank.val.getD expert.val 0#usize)
      = ok (at_rank.val.getD (rank.val.getD expert.val 0#usize) 0#usize) := by
    rw [alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq,
      List.getElem?_eq_getElem hvatb, List.getD_eq_getElem _ _ hvatb]
  have him : alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice Std.Usize) at_rank
      (rank.val.getD expert.val 0#usize)
      = ok (at_rank.val.getD (rank.val.getD expert.val 0#usize) 0#usize,
        alloc.vec.Vec.set at_rank (rank.val.getD expert.val 0#usize)) := by
    rw [alloc.vec.Vec.index_mut_slice_index]
    unfold alloc.vec.Vec.index_mut_usize
    rw [hvat]
    simp only [bind_tc_ok]
  have hone : (1#usize).val = 1 := by decide
  obtain ⟨ex1, hadd, hex1v⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := expert) (y := 1#usize) (by rw [hone]; omega))
  have hex1' : ex1.val = expert.val + 1 := by rw [hex1v, hone]
  refine ⟨ControlFlow.cont (alloc.vec.Vec.set at_rank (rank.val.getD expert.val 0#usize)
    expert, ex1), ?_, alloc.vec.Vec.set at_rank (rank.val.getD expert.val 0#usize) expert,
    ex1, rfl, hex1', ?_, ?_⟩
  · rw [planner.plan_tiers_loop1.body, if_pos ((UScalar.lt_equiv _ _).2 he), hcur]
    simp only [bind_tc_ok]
    rw [him, hadd]
    simp only [bind_tc_ok]
    rfl
  · rw [alloc.vec.Vec.set_val_eq, List.length_set]
    exact hal
  · intro e he2
    by_cases heq : e = expert.val
    · rw [heq, alloc.vec.Vec.set_val_eq, hre, list_getD_set_self _ _ _ _
        (by rw [hal]; exact hlt expert.val he)]
    · have hne : rankScan tv bv expert.val n.val ≠ rankScan tv bv e n.val := fun hc =>
        heq (hinj e expert.val (by omega) he hc.symm)
      have hbound : rankScan tv bv e n.val < at_rank.val.length := by
        rw [hal]; exact hlt e (by omega)
      rw [alloc.vec.Vec.set_val_eq, hre,
        list_getD_set_ne hne expert 0#usize hbound]
      exact hsc e (by omega)

/-- The inverse pass: after the loop, the expert at every rank position is exact, and no
failure can occur (every rank lands below the expert count). -/
theorem plan_tiers_loop1_spec (tv bv : ℕ → ℕ) (n : Usize)
    (rank : alloc.vec.Vec Usize) (at_rank : alloc.vec.Vec Usize) (expert : Usize)
    (hj : expert.val ≤ n.val) (hrl : rank.val.length = n.val)
    (hr : ∀ e < n.val, (rank.val.getD e 0#usize).val = rankScan tv bv e n.val)
    (hlt : ∀ e < n.val, rankScan tv bv e n.val < n.val)
    (hinj : ∀ a b, a < n.val → b < n.val → rankScan tv bv a n.val = rankScan tv bv b n.val →
      a = b)
    (hnmax : n.val ≤ Usize.max)
    (hal : at_rank.val.length = n.val)
    (hsc : ∀ e < expert.val, (at_rank.val.getD (rankScan tv bv e n.val) 0#usize).val = e) :
    WP.spec (planner.plan_tiers_loop1 n rank at_rank expert)
      (fun b : alloc.vec.Vec Usize => b.val.length = n.val ∧
        ∀ e < n.val, (b.val.getD (rankScan tv bv e n.val) 0#usize).val = e) := by
  have hgoal : WP.spec
      (loop (fun (st : alloc.vec.Vec Usize × Usize) =>
        planner.plan_tiers_loop1.body n rank st.1 st.2) (at_rank, expert))
      (fun b : alloc.vec.Vec Usize => b.val.length = n.val ∧
        ∀ e < n.val, (b.val.getD (rankScan tv bv e n.val) 0#usize).val = e) := by
    apply loop.spec_decr_nat
      (measure := fun st : alloc.vec.Vec Usize × Usize => n.val - st.2.val)
      (inv := fun st : alloc.vec.Vec Usize × Usize =>
        st.2.val ≤ n.val ∧ st.1.val.length = n.val ∧
        ∀ e < st.2.val, (st.1.val.getD (rankScan tv bv e n.val) 0#usize).val = e)
      (post := fun b : alloc.vec.Vec Usize => b.val.length = n.val ∧
        ∀ e < n.val, (b.val.getD (rankScan tv bv e n.val) 0#usize).val = e)
    · intro st hst
      obtain ⟨hstj, hstal, hstsc⟩ := hst
      by_cases hltP : st.2.val < n.val
      · obtain ⟨cf, hcf, hpost⟩ := WP.spec_imp_exists
          (plan_tiers_loop1_body_step tv bv n rank st.1 st.2 hrl hr hlt hinj hnmax hltP hstal
            hstsc)
        obtain ⟨at2, ex2, hcfg, hex2, hal2, hsc2⟩ := hpost
        rw [hcfg] at hcf
        rw [hcf, WP.spec_ok]
        have h3 : ex2.val ≤ n.val := by rw [hex2]; omega
        have h5 : ∀ e_1 < ex2.val, (at2.val.getD (rankScan tv bv e_1 n.val) 0#usize).val =
            e_1 := fun e_1 he_1 => by
          rw [hex2] at he_1
          exact hsc2 e_1 he_1
        have h6 : n.val - ex2.val < n.val - st.2.val := by rw [hex2]; omega
        exact And.intro (And.intro h3 (And.intro hal2 h5)) h6
      · have hnot : ¬ (st.2 < n) := fun hc => hltP ((UScalar.lt_equiv _ _).1 hc)
        have hbody : planner.plan_tiers_loop1.body n rank st.1 st.2
            = ok (ControlFlow.done st.1) := by
          rw [planner.plan_tiers_loop1.body, if_neg hnot]
        rw [hbody]
        simp only [WP.spec_ok]
        have heq : st.2.val = n.val := by omega
        rw [heq] at hstsc
        exact ⟨hstal, hstsc⟩
    · exact ⟨hj, hal, hsc⟩
  unfold planner.plan_tiers_loop1
  exact hgoal

/-! ## 6. The first-fit scan -/

/-- The pure first-fit scan: the least tier below `t` that fits `need`, with the load the tier
carries afterwards. -/
def ffScan (capsv usedv : ℕ → ℕ) (need : ℕ) : ℕ → Option (ℕ × ℕ)
  | 0 => none
  | (t+1) =>
    match ffScan capsv usedv need t with
    | some p => some p
    | none => if usedv t + need ≤ capsv t then some (t, usedv t + need) else none

theorem ffScan_congr (capsv capsv' usedv usedv' : ℕ → ℕ) (need T : ℕ)
    (hc : ∀ t < T, capsv t = capsv' t) (hu : ∀ t < T, usedv t = usedv' t) :
    ffScan capsv usedv need T = ffScan capsv' usedv' need T := by
  induction T with
  | zero => rfl
  | succ T ih =>
    rw [ffScan, ffScan,
      ih (fun t ht => hc t (Nat.lt_succ_of_lt ht)) (fun t ht => hu t (Nat.lt_succ_of_lt ht)),
      hc T (Nat.lt_succ_self T), hu T (Nat.lt_succ_self T)]

theorem ffScan_none_all (capsv usedv : ℕ → ℕ) (need : ℕ) :
    ∀ t, ffScan capsv usedv need t = none → ∀ t' < t, capsv t' < usedv t' + need := by
  intro t
  induction t with
  | zero => intro _ t' ht'; exact absurd ht' (by omega)
  | succ t ih =>
    intro h t' ht'
    rw [ffScan] at h
    rcases hscr : ffScan capsv usedv need t with _ | ⟨p⟩
    · rw [hscr] at h
      simp only [] at h
      by_cases hfit : usedv t + need ≤ capsv t
      · rw [if_pos hfit] at h
        exact absurd h (by simp)
      · rw [if_neg hfit] at h
        rcases Nat.lt_or_ge t' t with h2 | h2
        · exact ih hscr t' h2
        · have ht'2 : t' = t := by omega
          rw [ht'2]
          omega
    · rw [hscr] at h
      simp only [] at h
      exact absurd h (by simp)

theorem ffScan_some_fst_le (capsv usedv : ℕ → ℕ) (need : ℕ) :
    ∀ k t u, ffScan capsv usedv need k = some (t, u) → t ≤ k := by
  intro k
  induction k with
  | zero => rintro t u h; exact absurd h (by simp [ffScan])
  | succ k ih =>
    rintro t u h
    rw [ffScan] at h
    rcases hscr : ffScan capsv usedv need k with _ | ⟨p⟩
    · rw [hscr] at h
      by_cases hfit : usedv k + need ≤ capsv k
      · rw [if_pos hfit] at h
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨h1, _⟩ := h
        omega
      · rw [if_neg hfit] at h
        exact absurd h (by simp)
    · rw [hscr] at h
      have hple := ih p.1 p.2 hscr
      simp only [Option.some.injEq] at h
      have ht1 : t = p.1 := by rw [h]
      omega

theorem ffScan_some_prefix_none (capsv usedv : ℕ → ℕ) (need : ℕ) :
    ∀ k t u, ffScan capsv usedv need k = some (t, u) → t ≤ k →
      ffScan capsv usedv need t = none := by
  intro k
  induction k with
  | zero => rintro t u h ht; exact absurd h (by simp [ffScan])
  | succ k ih =>
    rintro t u h ht
    rw [ffScan] at h
    rcases hscr : ffScan capsv usedv need k with _ | ⟨p⟩
    · rw [hscr] at h
      simp only [] at h
      by_cases hfit : usedv k + need ≤ capsv k
      · rw [if_pos hfit] at h
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨htk, huk⟩ := h
        subst htk
        subst huk
        exact hscr
      · rw [if_neg hfit] at h
        exact absurd h (by simp)
    · rw [hscr] at h
      simp only [] at h
      rw [Option.some.injEq] at h
      have hp1 : p.1 = t := by rw [h]
      have hp2 : p.2 = u := by rw [h]
      have hle := ffScan_some_fst_le capsv usedv need k p.1 p.2 hscr
      rw [← hp1]
      exact ih p.1 p.2 hscr (by rw [hp1]; omega)

theorem ffScan_some_props (capsv usedv : ℕ → ℕ) (need t u T : ℕ)
    (h : ffScan capsv usedv need T = some (t, u)) :
    t < T ∧ u = usedv t + need ∧ u ≤ capsv t ∧ ∀ t' < t, capsv t' < usedv t' + need := by
  induction T with
  | zero => exact absurd h (by simp [ffScan])
  | succ T ih =>
    rw [ffScan] at h
    rcases hscr : ffScan capsv usedv need T with _ | ⟨p⟩
    · rw [hscr] at h
      simp only [] at h
      by_cases hfit : usedv T + need ≤ capsv T
      · rw [if_pos hfit] at h
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨htT, hu⟩ := h
        refine ⟨by omega, by rw [← htT]; exact hu.symm, by rw [← htT, ← hu]; exact hfit,
          fun t' ht' => ?_⟩
        refine ffScan_none_all capsv usedv need t
          (ffScan_some_prefix_none capsv usedv need (T+1) t u ?hstep ?hle) t' ht'
        · rw [ffScan, hscr, if_pos hfit]
          simp only [Option.some.injEq, Prod.mk.injEq]
          exact ⟨htT, hu⟩
        · rw [htT]; omega
      · rw [if_neg hfit] at h
        exact absurd h (by simp)
    · rw [hscr] at h
      simp only [] at h
      have hrest := ih (hscr.trans h)
      exact ⟨by omega, hrest.2.1, hrest.2.2.1, hrest.2.2.2⟩

/-- The fit test of the extraction: `admitted` returns the new load exactly when the sum stays
within the capacity, and refuses above it. -/
theorem admitted_spec (cap used need : U64) :
    (∀ sum : U64, planner.admitted cap used need = ok (some sum) →
      sum.val = used.val + need.val ∧ sum.val ≤ cap.val) ∧
    (cap.val < used.val + need.val → planner.admitted cap used need = ok none) ∧
    (cap.val ≥ used.val + need.val →
      ∃ sum : U64, planner.admitted cap used need = ok (some sum)) ∧
    (planner.admitted cap used need = ok none ↔ cap.val < used.val + need.val) := by
  unfold planner.admitted
  simp only [lift, bind_tc_ok]
  have hcapmax : cap.val ≤ U64.max := by
    have hbd := cap.hBounds
    simp only [U64.max, U64.numBits] at hbd ⊢
    omega
  have hb := U64.checked_add_bv_spec used need
  generalize ho : U64.checked_add used need = o
  rw [ho] at hb
  clear ho
  rcases hscr : o with _ | ⟨sum⟩
  · rw [hscr] at hb
    simp only [] at hb
    refine ⟨fun s hs => absurd hs (by simp), fun _ => rfl, fun hge => absurd hge (by omega),
      iff_of_true rfl (by omega)⟩
  · rw [hscr] at hb
    simp only [] at hb
    obtain ⟨_, hval, -⟩ := hb
    by_cases hcapfit : sum ≤ cap
    · have hcapval : cap.val ≥ sum.val := (UScalar.le_equiv _ _).mp hcapfit
      have hif : (match some sum with
          | none => ok none
          | some sum_1 => if sum_1 ≤ cap then ok (some sum) else ok none) =
          (if sum ≤ cap then ok (some sum) else ok none) := rfl
      refine ⟨fun s hs => by
          have hs2 : (if sum ≤ cap then ok (some sum) else ok none) =
              ok (some s) := hif.symm.trans hs
          rw [if_pos hcapfit] at hs2
          simp only [Result.ok.injEq, Option.some.injEq] at hs2
          rw [← hs2]
          exact ⟨hval, (UScalar.le_equiv _ _).mpr hcapfit⟩,
        fun hlt => absurd hlt (by omega),
        fun _ => ⟨sum, hif.trans (if_pos hcapfit)⟩,
        iff_of_false
          (fun hc2 => by
            have hc3 := hif.symm.trans hc2
            rw [if_pos hcapfit] at hc3
            simp only [Result.ok.injEq] at hc3
            exact absurd hc3 (by simp))
          (by omega)⟩
    · have hsge : ¬ (sum.val ≤ cap.val) := fun hc =>
        hcapfit ((UScalar.le_equiv _ _).mpr hc)
      have hif : (match some sum with
          | none => ok none
          | some sum_1 => if sum_1 ≤ cap then ok (some sum) else ok none) =
          (if sum ≤ cap then ok (some sum) else ok none) := rfl
      refine ⟨fun s hs => by
          have hs2 : (if sum ≤ cap then ok (some sum) else ok none) =
              ok (some s) := hif.symm.trans hs
          rw [if_neg hcapfit] at hs2
          simp only [Result.ok.injEq] at hs2
          exact absurd hs2 (by simp),
        fun _ => hif.trans (if_neg hcapfit),
        fun hge => absurd hge (by omega),
        iff_of_true (hif.trans (if_neg hcapfit)) (by omega)⟩

/-- One live step of the `first_fit` loop: either the first fitting tier breaks the scan with
its new load, or the scan moves past a tier that does not fit. -/
theorem first_fit_loop_body_step (caps used : Slice U64) (need : U64) (T : Usize)
    (hT : T.val = caps.val.length) (hul : used.val.length = caps.val.length)
    (tier : Usize)
    (_hj : tier.val ≤ T.val)
    (hnone : ffScan (sliceVals caps) (sliceVals used) need.val tier.val = none)
    (hlive : tier.val < T.val) :
    WP.spec (planner.first_fit_loop.body caps used need T tier)
      (fun cf =>
        (∃ sum : U64, cf = ControlFlow.done (tier, sum, tier) ∧
            ffScan (sliceVals caps) (sliceVals used) need.val (tier.val + 1) =
              some (tier.val, sum.val) ∧
            sum.val = (used.val.getD tier.val 0#u64).val + need.val ∧
            sum.val ≤ (caps.val.getD tier.val 0#u64).val ∧
            ∀ t' < tier.val, (caps.val.getD t' 0#u64).val <
              (used.val.getD t' 0#u64).val + need.val)
        ∨ (∃ tier1 : Usize, cf = ControlFlow.cont tier1 ∧
            tier1.val = tier.val + 1 ∧
            ffScan (sliceVals caps) (sliceVals used) need.val (tier.val + 1) = none)) := by
  rw [WP.spec_equiv_exists]
  have htc : tier.val < caps.val.length := by rw [← hT]; exact hlive
  have htu : tier.val < used.val.length := by rw [hul]; exact htc
  have hic : Slice.index_usize caps tier = ok (caps.val.getD tier.val 0#u64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem htc, List.getD_eq_getElem _ _ htc]
  have hiu : Slice.index_usize used tier = ok (used.val.getD tier.val 0#u64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem htu, List.getD_eq_getElem _ _ htu]
  obtain ⟨hadmSome, hadmNone, hadmEx, hadmIff⟩ := admitted_spec
    (caps.val.getD tier.val 0#u64) (used.val.getD tier.val 0#u64) need
  rw [planner.first_fit_loop.body, if_pos ((UScalar.lt_equiv _ _).2 hlive), hic, hiu]
  simp only [bind_tc_ok]
  by_cases hfit : (caps.val.getD tier.val 0#u64).val <
      (used.val.getD tier.val 0#u64).val + need.val
  · rw [hadmNone hfit]
    simp only [bind_tc_ok]
    have hone : (1#usize).val = 1 := by decide
    have hmax : tier.val + (1#usize).val ≤ Usize.max := by
      have hTmax : T.val ≤ Usize.max := by rw [hT]; exact Slice.property caps
      rw [hone]
      omega
    obtain ⟨t1, hadd, ht1v⟩ := WP.spec_imp_exists
      (Usize.add_spec (x := tier) (y := 1#usize) hmax)
    have ht1' : t1.val = tier.val + 1 := by rw [ht1v, hone]
    refine ⟨ControlFlow.cont t1, ?_, Or.inr ⟨t1, rfl, ht1', ?_⟩⟩
    · simp only [hadd, bind_tc_ok]
    · rw [ffScan, hnone, if_neg (by simp only [sliceVals]; omega)]
  · obtain ⟨sum, hsumeq⟩ := hadmEx (by omega)
    rw [hsumeq]
    simp only [bind_tc_ok]
    have hprops := hadmSome sum hsumeq
    refine ⟨ControlFlow.done (tier, sum, tier), rfl, Or.inl ⟨sum, rfl, ?_, hprops.1, hprops.2,
      ffScan_none_all _ _ _ _ hnone⟩⟩
    rw [ffScan, hnone, if_pos (by simp only [sliceVals]; omega), hprops.1]
    simp only [sliceVals]

/-- Once the scan has found a fit it stays found: `ffScan` at a larger bound returns the same
tier. -/
theorem ffScan_some_stable (capsv usedv : ℕ → ℕ) (need : ℕ) :
    ∀ t p, ffScan capsv usedv need t = some p → ∀ T, t ≤ T →
      ffScan capsv usedv need T = some p := by
  intro t p h T hT
  induction T with
  | zero =>
    have ht0 : t = 0 := by omega
    rw [← ht0]
    exact h
  | succ T ih =>
    rcases Nat.eq_or_lt_of_le hT with heq | hlt
    · rw [← heq]; exact h
    · rw [ffScan, ih (by omega)]

/-- The `first_fit` loop from the zero start: it stops at the least fitting tier with the new
load, or scans past every tier without a fit. -/
theorem first_fit_loop_spec (caps used : Slice U64) (need : U64) (T : Usize)
    (hT : T.val = caps.val.length) (hul : used.val.length = caps.val.length) :
    WP.spec (planner.first_fit_loop caps used need T 0#usize)
      (fun r : Usize × U64 × Usize =>
        (∃ t u, ffScan (sliceVals caps) (sliceVals used) need.val T.val = some (t, u) ∧
            r.1.val = t ∧ r.2.1.val = u ∧ r.2.2.val = t)
        ∨ (ffScan (sliceVals caps) (sliceVals used) need.val T.val = none ∧
            r.1.val = 0 ∧ r.2.1.val = 0 ∧ r.2.2.val = T.val)) := by
  have hgoal : WP.spec
      (loop (fun st : Usize => planner.first_fit_loop.body caps used need T st) 0#usize)
      (fun r : Usize × U64 × Usize =>
        (∃ t u, ffScan (sliceVals caps) (sliceVals used) need.val T.val = some (t, u) ∧
            r.1.val = t ∧ r.2.1.val = u ∧ r.2.2.val = t)
        ∨ (ffScan (sliceVals caps) (sliceVals used) need.val T.val = none ∧
            r.1.val = 0 ∧ r.2.1.val = 0 ∧ r.2.2.val = T.val)) := by
    apply loop.spec_decr_nat
      (measure := fun st : Usize => T.val - st.val)
      (inv := fun st : Usize =>
        st.val ≤ T.val ∧
        ffScan (sliceVals caps) (sliceVals used) need.val st.val = none)
      (post := fun r : Usize × U64 × Usize =>
        (∃ t u, ffScan (sliceVals caps) (sliceVals used) need.val T.val = some (t, u) ∧
            r.1.val = t ∧ r.2.1.val = u ∧ r.2.2.val = t)
        ∨ (ffScan (sliceVals caps) (sliceVals used) need.val T.val = none ∧
            r.1.val = 0 ∧ r.2.1.val = 0 ∧ r.2.2.val = T.val))
    · intro st hst
      obtain ⟨hstj, hstn⟩ := hst
      by_cases hlt : st.val < T.val
      · obtain ⟨cf, hcf, hpost⟩ := WP.spec_imp_exists
          (first_fit_loop_body_step caps used need T hT hul st hstj hstn hlt)
        rcases hpost with ⟨sum, hdone, hscansome, hsumval, hsumle, hmin⟩ |
          ⟨t1, hcont, ht1, hscannone⟩
        · rw [hdone] at hcf
          rw [hcf, WP.spec_ok]
          refine Or.inl ⟨st.val, sum.val, ?_, rfl, rfl, rfl⟩
          exact ffScan_some_stable _ _ _ _ _ hscansome T.val (by omega)
        · rw [hcont] at hcf
          rw [hcf, WP.spec_ok]
          have hle : t1.val ≤ T.val := by rw [ht1]; omega
          have hno : ffScan (sliceVals caps) (sliceVals used) need.val t1.val = none := by
            rw [ht1]; exact hscannone
          exact And.intro (And.intro hle hno) (by rw [ht1]; omega)
      · have hnot : ¬ (st < T) := fun hc => hlt ((UScalar.lt_equiv _ _).1 hc)
        have hbody : planner.first_fit_loop.body caps used need T st
            = ok (ControlFlow.done (0#usize, 0#u64, st)) := by
          rw [planner.first_fit_loop.body, if_neg hnot]
        rw [hbody]
        simp only [WP.spec_ok]
        have heq : st.val = T.val := by omega
        rw [heq] at hstn ⊢
        exact Or.inr ⟨hstn, rfl, rfl, rfl⟩
    · exact ⟨Nat.zero_le _, rfl⟩
  unfold planner.first_fit_loop
  exact hgoal

/-- The extracted `first_fit`: under the `.val` reads it finds the least fitting tier and the
load the tier would carry, or no tier fits at all. -/
theorem first_fit_spec (caps used : Slice U64) (need : U64)
    (hul : used.val.length = caps.val.length) :
    ∃ home after fits, planner.first_fit caps used need = ok (home, after, fits) ∧
      ((fits = true ∧ ∃ t u, ffScan (sliceVals caps) (sliceVals used) need.val caps.val.length
            = some (t, u) ∧ home.val = t ∧ after.val = u) ∨
        (fits = false ∧ ffScan (sliceVals caps) (sliceVals used) need.val caps.val.length =
            none ∧ home.val = 0 ∧ after.val = 0)) := by
  have hT : (Slice.len caps).val = caps.val.length := Slice.len_val caps
  obtain ⟨r, hloop, hpost⟩ := WP.spec_imp_exists
    (first_fit_loop_spec caps used need (Slice.len caps) hT hul)
  obtain ⟨home, after, tier⟩ := r
  rcases hpost with ⟨t, u, hscan, h1, h2, h3⟩ | ⟨hscan, h1, h2, h3⟩
  · refine ⟨home, after, decide (tier < Slice.len caps), ?_, ?_⟩
    · rw [planner.first_fit, hloop]
      simp only [bind_tc_ok]
      rfl
    · refine Or.inl ⟨?_, t, u, hscan, h1, h2⟩
      rw [decide_eq_true_iff, UScalar.lt_equiv]
      have hprops := ffScan_some_props (sliceVals caps) (sliceVals used) need.val t u
        (Slice.len caps).val hscan
      have h3' : tier.val = t := h3
      rw [h3', hT]
      exact hprops.1
  · refine ⟨home, after, decide (tier < Slice.len caps), ?_, ?_⟩
    · rw [planner.first_fit, hloop]
      simp only [bind_tc_ok]
      rfl
    · refine Or.inr ⟨?_, hscan, h1, h2⟩
      rw [decide_eq_false_iff_not, UScalar.lt_equiv]
      have h3' : tier.val = (Slice.len caps).val := h3
      omega

/-- The pure first-fit fold over the storage order: after the positions below `j`, the plan
(expert → tier) and the loads (tier → bytes), or `none` once some expert took no tier. -/
def ffFold (at_rankv bytv capsv : ℕ → ℕ) (T : ℕ) : ℕ → Option ((ℕ → ℕ) × (ℕ → ℕ))
  | 0 => some (fun _ => 0, fun _ => 0)
  | (j+1) =>
    match ffFold at_rankv bytv capsv T j with
    | none => none
    | some (plan, used) =>
      match ffScan capsv used (bytv (at_rankv j)) T with
      | none => none
      | some (t, u) =>
        some (fun e => if e = at_rankv j then t else plan e,
          fun t' => if t' = t then u else used t')

theorem ffFold_succ_some {at_rankv bytv capsv : ℕ → ℕ} {T j : ℕ} {plan used : ℕ → ℕ}
    {t u : ℕ}
    (hprev : ffFold at_rankv bytv capsv T j = some (plan, used))
    (hfit : ffScan capsv used (bytv (at_rankv j)) T = some (t, u)) :
    ffFold at_rankv bytv capsv T (j+1) =
      some (fun e => if e = at_rankv j then t else plan e,
        fun t' => if t' = t then u else used t') := by
  simp only [ffFold, hprev, hfit]

theorem ffFold_succ_inv {at_rankv bytv capsv : ℕ → ℕ} {T j : ℕ} {P U : ℕ → ℕ}
    (h : ffFold at_rankv bytv capsv T (j+1) = some (P, U)) :
    ∃ plan used t u, ffFold at_rankv bytv capsv T j = some (plan, used) ∧
      ffScan capsv used (bytv (at_rankv j)) T = some (t, u) ∧
      P = (fun e => if e = at_rankv j then t else plan e) ∧
      U = (fun t' => if t' = t then u else used t') := by
  rw [ffFold] at h
  split at h
  · exact absurd h (by simp)
  · rename_i plan used hprev
    split at h
    · exact absurd h (by simp)
    · rename_i t u hfit
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      exact ⟨plan, used, t, u, hprev, hfit, h.1.symm, h.2.symm⟩

/-- Once the fold fails it stays failed. -/
theorem ffFold_none_mono (at_rankv bytv capsv : ℕ → ℕ) (T : ℕ) :
    ∀ j k, j ≤ k → ffFold at_rankv bytv capsv T j = none →
      ffFold at_rankv bytv capsv T k = none := by
  intro j k hjk hj
  induction k with
  | zero =>
    have hj0 : j = 0 := by omega
    rw [hj0] at hj
    exact hj
  | succ k ih =>
    by_cases hjk2 : j = k + 1
    · rw [hjk2] at hj
      exact hj
    · simp only [ffFold, ih (by omega)]

/-- Every load stays within its capacity through the fold (the P1 spine). -/
theorem ffFold_used_le (at_rankv bytv capsv : ℕ → ℕ) (T : ℕ) :
    ∀ j plan used, ffFold at_rankv bytv capsv T j = some (plan, used) →
      ∀ t < T, used t ≤ capsv t := by
  intro j
  induction j with
  | zero =>
    rintro plan used h t ht
    simp only [ffFold, Option.some.injEq, Prod.mk.injEq] at h
    have h0 : used t = 0 := by rw [← h.2]
    rw [h0]
    omega
  | succ j ih =>
    rintro plan used h t ht
    obtain ⟨plan0, used0, t0, u0, hprev, hfit, hP, hU⟩ := ffFold_succ_inv h
    have hprops := ffScan_some_props capsv used0 (bytv (at_rankv j)) t0 u0 T hfit
    rw [hU]
    dsimp only
    by_cases ht0 : t = t0
    · rw [if_pos ht0, hprops.2.1]
      have h0 := ih plan0 used0 hprev t0 hprops.1
      have hc0 := hprops.2.2.1
      have hu0 := hprops.2.1
      have hcT : capsv t = capsv t0 := by rw [ht0]
      omega
    · rw [if_neg ht0]
      exact ih plan0 used0 hprev t ht

/-- The loads are the exact byte sums of the experts placed into each tier among the first `j`
positions of the storage order (the P1 equality). -/
theorem ffFold_used_sum (at_rankv bytv capsv : ℕ → ℕ) (T n : ℕ)
    (hi : ∀ p q, p < n → q < n → at_rankv p = at_rankv q → p = q) :
    ∀ j, j ≤ n → ∀ plan used, ffFold at_rankv bytv capsv T j = some (plan, used) →
      ∀ t < T, used t = ∑ p ∈ Finset.range j |>.filter (fun p => plan (at_rankv p) = t),
        bytv (at_rankv p) := by
  intro j
  induction j with
  | zero =>
    rintro hle plan used h' t ht
    simp only [ffFold, Option.some.injEq, Prod.mk.injEq] at h'
    have h0 : used t = 0 := by rw [← h'.2]
    rw [h0, Finset.range_zero, Finset.filter_empty, Finset.sum_empty]
  | succ j ih =>
    rintro hjn plan used h t ht
    obtain ⟨plan0, used0, t0, u0, hprev, hfit, hP, hU⟩ := ffFold_succ_inv h
    have hjlt : j < n := by omega
    have hne : ∀ p < j, at_rankv p ≠ at_rankv j := by
      intro p hp hcon
      exact absurd (hi p j (by omega) hjlt hcon) (by omega)
    have hprops := ffScan_some_props capsv used0 (bytv (at_rankv j)) t0 u0 T hfit
    have heqF : (Finset.range j).filter
        (fun p => (if at_rankv p = at_rankv j then t0 else plan0 (at_rankv p)) = t) =
        (Finset.range j).filter (fun p => plan0 (at_rankv p) = t) := by
      refine Finset.filter_congr fun p hp => ?_
      simp only [Finset.mem_range] at hp
      rw [if_neg (hne p hp)]
    by_cases ht0 : t0 = t
    · -- the j-entry lands in tier t: the filter keeps it
      have hjmem : ((if at_rankv j = at_rankv j then t0 else plan0 (at_rankv j)) = t) := by
        rw [if_pos rfl]
        exact ht0
      rw [hP, hU]
      dsimp only
      rw [Finset.range_add_one, Finset.filter_insert, if_pos hjmem,
        Finset.sum_insert (by simp [Finset.mem_filter, Finset.mem_range]), heqF]
      have ihv := ih (by omega) plan0 used0 hprev t ht
      have hp21 := hprops.2.1
      rw [ht0] at hp21
      rw [← ihv, if_pos ht0.symm]
      omega
    · -- the j-entry lands elsewhere: the filter drops it
      have hjnmem : ¬ ((if at_rankv j = at_rankv j then t0 else plan0 (at_rankv j)) = t) := by
        rw [if_pos rfl]
        exact ht0
      rw [hP, hU]
      dsimp only
      rw [Finset.range_add_one, Finset.filter_insert, if_neg hjnmem, heqF]
      have ihv := ih (by omega) plan0 used0 hprev t ht
      rw [← ihv, if_neg fun hc => ht0 hc.symm]

/-- Every placed expert of the first `j` positions holds a tier below the tier count (the P2
spine over the placed experts). -/
theorem ffFold_plan_lt (at_rankv bytv capsv : ℕ → ℕ) (T n : ℕ)
    (hi : ∀ p q, p < n → q < n → at_rankv p = at_rankv q → p = q) :
    ∀ j, j ≤ n → ∀ plan used, ffFold at_rankv bytv capsv T j = some (plan, used) →
      ∀ p < j, plan (at_rankv p) < T := by
  intro j
  induction j with
  | zero => rintro hj _ _ _ p hp; exact absurd hp (by omega)
  | succ j ih =>
    rintro hjn plan used h p hp
    obtain ⟨plan0, used0, t0, u0, hprev, hfit, hP, hU⟩ := ffFold_succ_inv h
    have hjlt : j < n := by omega
    have hprops := ffScan_some_props capsv used0 (bytv (at_rankv j)) t0 u0 T hfit
    by_cases heq : p = j
    · rw [heq, hP]
      dsimp only
      rw [if_pos rfl]
      exact hprops.1
    · rw [hP]
      dsimp only
      rw [if_neg fun hcon => heq (hi p j (by omega) hjlt hcon)]
      exact ih (by omega) plan0 used0 hprev p (by omega)

/-- The loads only grow along the fold (the P3 spine). -/
theorem ffFold_used_mono (at_rankv bytv capsv : ℕ → ℕ) (T : ℕ) :
    ∀ k plan used, ffFold at_rankv bytv capsv T k = some (plan, used) →
      ∀ j, j ≤ k → ∀ plan' used', ffFold at_rankv bytv capsv T j = some (plan', used') →
        ∀ t, used' t ≤ used t := by
  intro k
  induction k with
  | zero =>
    rintro plan used hk j hj plan' used' hj' t
    have hj0 : j = 0 := by omega
    rw [hj0] at hj'
    simp only [ffFold, Option.some.injEq, Prod.mk.injEq] at hj'
    have h0 : used' t = 0 := by rw [← hj'.2]
    rw [h0]
    omega
  | succ k ih =>
    rintro plan used hk j hj plan' used' hj' t
    by_cases hjk : j = k + 1
    · rw [hjk] at hj'
      have hsame : some (plan', used') = some (plan, used) := hj'.symm.trans hk
      simp only [Option.some.injEq, Prod.mk.injEq] at hsame
      rw [hsame.2]
    · obtain ⟨plan0, used0, t0, u0, hprev, hfit, hP, hU⟩ := ffFold_succ_inv hk
      have hmono := ih plan0 used0 hprev j (by omega) plan' used' hj' t
      have hprops := ffScan_some_props capsv used0 (bytv (at_rankv k)) t0 u0 T hfit
      rw [hU]
      dsimp only
      by_cases ht0 : t = t0
      · rw [if_pos ht0, hprops.2.1]
        have hcU : used0 t = used0 t0 := by rw [ht0]
        omega
      · rw [if_neg ht0]
        exact hmono

/-- A placed expert keeps the tier it took at its turn: later updates land at other experts
(the P3 stability spine). -/
theorem ffFold_plan_stable (at_rankv bytv capsv : ℕ → ℕ) (T n : ℕ)
    (hi : ∀ p q, p < n → q < n → at_rankv p = at_rankv q → p = q) (k : ℕ) (hkn : k ≤ n) :
    ∀ planK usedK, ffFold at_rankv bytv capsv T k = some (planK, usedK) →
      ∀ j, j ≤ k → ∀ planJ usedJ, ffFold at_rankv bytv capsv T j = some (planJ, usedJ) →
        ∀ p < j, planJ (at_rankv p) = planK (at_rankv p) := by
  induction k with
  | zero =>
    rintro planK usedK hk j hj planJ usedJ hj' p hp
    have hj0 : j = 0 := by omega
    rw [hj0] at hj'
    simp only [ffFold, Option.some.injEq, Prod.mk.injEq] at hj'
    simp only [ffFold, Option.some.injEq, Prod.mk.injEq] at hk
    rw [← hj'.1, ← hk.1]
  | succ k ih =>
    rintro planK usedK hk j hj planJ usedJ hj' p hp
    by_cases hjk : j = k + 1
    · rw [hjk] at hj'
      have hsame : some (planJ, usedJ) = some (planK, usedK) := hj'.symm.trans hk
      simp only [Option.some.injEq, Prod.mk.injEq] at hsame
      rw [hsame.1]
    · obtain ⟨plan0, used0, t0, u0, hprev, hfit, hP, hU⟩ := ffFold_succ_inv hk
      have hklt : k < n := by omega
      have hne : at_rankv p ≠ at_rankv k := fun hcon =>
        absurd (hi p k (by omega) hklt hcon) (by omega)
      have hK : planK (at_rankv p) = plan0 (at_rankv p) := by
        rw [hP]
        exact if_neg hne
      rw [hK]
      exact ih (by omega) plan0 used0 hprev j (by omega) planJ usedJ hj' p hp

/-- Every placement step of a successful fold: for the position `j`, the fold's state before it,
the tier `j` takes, and the fit test that tier passed against the loads before the step. -/
theorem ffFold_place_spec {at_rankv bytv capsv : ℕ → ℕ} {T : ℕ} :
    ∀ n, (∀ p q, p < n → q < n → at_rankv p = at_rankv q → p = q) →
      ∀ planF usedF, ffFold at_rankv bytv capsv T n = some (planF, usedF) →
        ∀ j, j < n → ∃ planj usedj t u,
          ffFold at_rankv bytv capsv T j = some (planj, usedj) ∧
          ffScan capsv usedj (bytv (at_rankv j)) T = some (t, u) ∧
          planF (at_rankv j) = t ∧
          ∀ t' < t, capsv t' < usedF t' + bytv (at_rankv j) := by
  intro n
  induction n with
  | zero => rintro _ _ _ _ j hj; exact absurd hj (Nat.not_lt_zero j)
  | succ k ih =>
    rintro hi planF usedF hfold j hj
    obtain ⟨planK, usedK, tk, uk, hprevK, hfitK, hPK, hUK⟩ := ffFold_succ_inv hfold
    by_cases hjk : j = k
    · rw [hjk]
      refine ⟨planK, usedK, tk, uk, hprevK, hfitK, ?_, ?_⟩
      · rw [hPK]
        exact if_pos rfl
      · intro t' ht'
        have hprops := ffScan_some_props capsv usedK (bytv (at_rankv k)) tk uk T hfitK
        have hmo := ffFold_used_mono at_rankv bytv capsv T (k+1) planF usedF hfold k
          (by omega) planK usedK hprevK t'
        have hmn := hprops.2.2.2 t' ht'
        omega
    · have hiK : ∀ p q, p < k → q < k → at_rankv p = at_rankv q → p = q := fun p q hp hq =>
        hi p q (by omega) (by omega)
      obtain ⟨planj, usedj, t, u, hprevJ, hfitJ, hplanJeq, hminj⟩ :=
        ih hiK planK usedK hprevK j (by omega)
      refine ⟨planj, usedj, t, u, hprevJ, hfitJ, ?_, ?_⟩
      · have hstab := ffFold_plan_stable at_rankv bytv capsv T (k+1)
          (fun p q hp hq => hi p q (by omega) (by omega)) (k+1) (by omega) planF usedF hfold
          k (by omega) planK usedK hprevK j (by omega)
        rw [← hstab]
        exact hplanJeq
      · intro t' ht'
        have hmoK := ffFold_used_mono at_rankv bytv capsv T (k+1) planF usedF hfold k
          (by omega) planK usedK hprevK t'
        have hmn := hminj t' ht'
        omega

/-! ## 8. The `plan_tiers` first-fit pass -/

/-- The loop invariant of the first-fit pass: either the pass is live over the positions below
`position`, tying the plan and load vectors to the pure fold, or the pass has stopped on the
first unplaceable expert. -/
private def pt2Inv (bytes caps : Slice U64) (n T : Usize) (at_rank : alloc.vec.Vec Usize)
    (plan : alloc.vec.Vec U32) (used : alloc.vec.Vec U64) (position : Usize)
    (ok1 : Bool) (err : Option planner.PlannerError) : Prop :=
  (ok1 = true ∧ err = none ∧ position.val ≤ n.val ∧ plan.val.length = n.val ∧
    used.val.length = T.val ∧
    ∃ planF usedF,
      ffFold (vecUsizeVals at_rank) (sliceVals bytes) (sliceVals caps) T.val position.val =
        some (planF, usedF) ∧
      (∀ e < n.val, (plan.val.getD e 0#u32).val = planF e) ∧
      (∀ t < T.val, (used.val.getD t 0#u64).val = usedF t)) ∨
  (ok1 = false ∧ ∃ e, err = some (planner.PlannerError.Unplaceable e))

/-- One live step of the first-fit pass: the expert at the current storage position either
takes the least fitting tier, which the plan and the loads record, or the pass stops with
`Unplaceable`. -/
theorem plan_tiers_loop2_body_step (bytes caps : Slice U64) (n T : Usize)
    (hn : n.val = bytes.val.length) (hT : T.val = caps.val.length)
    (hcap32 : T.val ≤ 4294967295)
    (at_rank : alloc.vec.Vec Usize) (halen : at_rank.val.length = n.val)
    (harange : ∀ p < n.val, (at_rank.val.getD p 0#usize).val < n.val)
    (plan : alloc.vec.Vec U32) (used : alloc.vec.Vec U64) (position : Usize)
    (ok1 : Bool) (err : Option planner.PlannerError) (hok1 : ok1 = true)
    (hinv : pt2Inv bytes caps n T at_rank plan used position ok1 err)
    (hpos : position.val < n.val) :
    WP.spec (planner.plan_tiers_loop2.body bytes caps n at_rank plan used position ok1 err)
      (fun cf => ∃ plan2 used2 pos2 ok2 err2,
        cf = ControlFlow.cont (plan2, used2, pos2, ok2, err2) ∧
        pos2.val = position.val + 1 ∧
        pt2Inv bytes caps n T at_rank plan2 used2 pos2 ok2 err2) := by
  rcases hinv with ⟨hok, herr, _, hplen, hulen, planF, usedF, hfold, hplanm, husedm⟩ |
    ⟨hf, e, herr⟩
  swap
  · exact absurd hok1 (by rw [hf]; simp)
  rw [WP.spec_equiv_exists]
  have hcurb : (at_rank.val.getD position.val 0#usize).val < n.val := harange position.val hpos
  have hvi : alloc.vec.Vec.index_usize at_rank position
      = ok (at_rank.val.getD position.val 0#usize) := by
    rw [alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq,
      List.getElem?_eq_getElem (by rw [halen]; exact hpos),
      List.getD_eq_getElem _ _ (by rw [halen]; exact hpos)]
  have hcur : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize) at_rank
      position = ok (at_rank.val.getD position.val 0#usize) := by
    rw [alloc.vec.Vec.index_slice_index]
    exact hvi
  have hcurb' : (at_rank.val.getD position.val 0#usize).val < bytes.val.length := by
    rw [← hn]; exact hcurb
  have hidx : Slice.index_usize bytes (at_rank.val.getD position.val 0#usize)
      = ok (bytes.val.getD (at_rank.val.getD position.val 0#usize).val 0#u64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hcurb',
      List.getD_eq_getElem _ _ hcurb']
  have hul' : (alloc.vec.Vec.deref used).val.length = caps.val.length := by
    have hd : (alloc.vec.Vec.deref used).val = used.val := by
      simp [alloc.vec.Vec.deref]
    rw [hd, hulen, hT]
  obtain ⟨home, after, fits, hff, hffcase⟩ := first_fit_spec caps (alloc.vec.Vec.deref used)
    (bytes.val.getD (at_rank.val.getD position.val 0#usize).val 0#u64) hul'
  have hone : (1#usize).val = 1 := by decide
  have hnb : n.val ≤ Usize.max := by rw [hn]; exact Slice.property bytes
  obtain ⟨pos1, hadd, hpos1v⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := position) (y := 1#usize) (by rw [hone]; omega))
  have hpos1' : pos1.val = position.val + 1 := by rw [hpos1v, hone]
  rw [planner.plan_tiers_loop2.body, if_pos ((UScalar.lt_equiv _ _).2 hpos), if_pos hok, hcur]
  simp only [bind_tc_ok]
  rw [hidx]
  simp only [bind_tc_ok]
  rw [hff]
  simp only [bind_tc_ok, uncurry_apply_pair]
  rcases hffcase with ⟨hfitT, t, u, hscan, hhome, hafter⟩ | ⟨hfitF, -, -, -⟩
  · -- a fit: the tier takes the bytes and the expert gets its home
    have hhomeT : home.val < T.val := by
      rw [hhome]
      rw [hT]
      exact (ffScan_some_props (sliceVals caps) (sliceVals (alloc.vec.Vec.deref used))
        (bytes.val.getD (at_rank.val.getD position.val 0#usize).val 0#u64).val t u
        caps.val.length hscan).1
    have hhome32 : home.val < 4294967296 :=
      Nat.lt_of_lt_of_le hhomeT (by omega)
    have hcast : (UScalar.cast UScalarTy.U32 home).val = home.val :=
      usize_cast_u32_val home hhome32
    have himU : alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice Std.U64) used
        home = ok (used.val.getD home.val 0#u64, alloc.vec.Vec.set used home) := by
      rw [alloc.vec.Vec.index_mut_slice_index]
      unfold alloc.vec.Vec.index_mut_usize
      rw [show alloc.vec.Vec.index_usize used home
          = ok (used.val.getD home.val 0#u64) from by
        rw [alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq,
          List.getElem?_eq_getElem (by rw [hulen]; exact hhomeT),
          List.getD_eq_getElem _ _ (by rw [hulen]; exact hhomeT)]]
      simp only [bind_tc_ok]
    have hcurb2 : (at_rank.val.getD position.val 0#usize).val < plan.val.length := by
      rw [hplen]; exact hcurb
    have himP : alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice Std.U32) plan
        (at_rank.val.getD position.val 0#usize)
        = ok (plan.val.getD (at_rank.val.getD position.val 0#usize).val 0#u32,
          alloc.vec.Vec.set plan (at_rank.val.getD position.val 0#usize)) := by
      rw [alloc.vec.Vec.index_mut_slice_index]
      unfold alloc.vec.Vec.index_mut_usize
      rw [show alloc.vec.Vec.index_usize plan (at_rank.val.getD position.val 0#usize)
          = ok (plan.val.getD (at_rank.val.getD position.val 0#usize).val 0#u32) from by
        rw [alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq,
          List.getElem?_eq_getElem hcurb2,
          List.getD_eq_getElem _ _ hcurb2]]
      simp only [bind_tc_ok]
    have hderef : ∀ i : ℕ, sliceVals (alloc.vec.Vec.deref used) i
        = (used.val.getD i 0#u64).val := by
      intro i
      simp [sliceVals, alloc.vec.Vec.deref]
    have husedFeq : ffScan (sliceVals caps) usedF
        (sliceVals bytes (at_rank.val.getD position.val 0#usize).val) T.val =
      ffScan (sliceVals caps) (sliceVals (alloc.vec.Vec.deref used))
        (sliceVals bytes (at_rank.val.getD position.val 0#usize).val) T.val := by
      refine ffScan_congr _ _ _ _ _ _ (fun x hx => rfl) (fun x hx => by
        rw [hderef x]
        exact (husedm x hx).symm)
    have hfit' : ffScan (sliceVals caps) usedF
        (sliceVals bytes (at_rank.val.getD position.val 0#usize).val) T.val = some (t, u) := by
      rw [husedFeq, hT]
      exact hscan
    have hposv : vecUsizeVals at_rank position.val
        = (at_rank.val.getD position.val 0#usize).val := rfl
    have hfold2 := ffFold_succ_some hfold hfit'
    refine ⟨ControlFlow.cont (alloc.vec.Vec.set plan
      (at_rank.val.getD position.val 0#usize) (UScalar.cast UScalarTy.U32 home),
      alloc.vec.Vec.set used home after, pos1, fits, err), ?_,
      alloc.vec.Vec.set plan (at_rank.val.getD position.val 0#usize)
        (UScalar.cast UScalarTy.U32 home),
      alloc.vec.Vec.set used home after, pos1, fits, err, rfl, hpos1',
      Or.inl ⟨hfitT, herr, by rw [hpos1']; omega, ?_, ?_,
        (fun e => if e = vecUsizeVals at_rank position.val then t else planF e),
        (fun t' => if t' = t then u else usedF t'), by rw [hpos1']; exact hfold2, ?_, ?_⟩⟩
    · rw [if_pos hfitT, himU, himP, hadd]
      simp only [bind_tc_ok, uncurry_apply_pair, lift]
    · rw [alloc.vec.Vec.set_val_eq, List.length_set]
      exact hplen
    · rw [alloc.vec.Vec.set_val_eq, List.length_set, hulen]
    · intro e he
      dsimp only
      rw [alloc.vec.Vec.set_val_eq, hposv]
      by_cases heq : e = (at_rank.val.getD position.val 0#usize).val
      · rw [heq, list_getD_set_self _ _ _ _ (by rw [hplen]; omega), hcast, hhome]
        rw [if_pos rfl]
      · rw [list_getD_set_ne (fun hc => heq hc.symm) _ _ (by rw [hplen]; omega),
          hplanm e he]
        rw [if_neg heq]
    · intro t' ht'
      dsimp only
      rw [alloc.vec.Vec.set_val_eq]
      by_cases heq : t' = t
      · rw [heq, ← hhome, list_getD_set_self _ _ _ _ (by rw [hulen]; omega), hafter]
        rw [if_pos rfl]
      · rw [list_getD_set_ne (fun hc => heq (hc.symm.trans hhome)) _ _
          (by rw [hulen]; omega), husedm t' ht', if_neg heq]
  · -- no tier fits: the pass stops on this expert
    have hfitF' : ¬ (fits = true) := by rw [hfitF]; simp
    refine ⟨ControlFlow.cont (plan, used, pos1, fits,
      some (planner.PlannerError.Unplaceable (at_rank.val.getD position.val 0#usize))), ?_,
      plan, used, pos1, fits,
      some (planner.PlannerError.Unplaceable (at_rank.val.getD position.val 0#usize)), rfl,
      hpos1', Or.inr ⟨hfitF, at_rank.val.getD position.val 0#usize, rfl⟩⟩
    rw [if_neg hfitF', hadd]
    simp only [bind_tc_ok, uncurry_apply_pair]

/-- The first-fit pass: when it returns with no error, the plan vector is tied to the pure
first-fit fold over all positions. -/
theorem plan_tiers_loop2_spec (bytes caps : Slice U64) (n T : Usize)
    (hn : n.val = bytes.val.length) (hT : T.val = caps.val.length)
    (hcap32 : T.val ≤ 4294967295)
    (at_rank : alloc.vec.Vec Usize) (halen : at_rank.val.length = n.val)
    (harange : ∀ p < n.val, (at_rank.val.getD p 0#usize).val < n.val)
    (plan : alloc.vec.Vec U32) (used : alloc.vec.Vec U64) (position : Usize)
    (ok1 : Bool) (err : Option planner.PlannerError)
    (_hj : position.val ≤ n.val)
    (hinv : pt2Inv bytes caps n T at_rank plan used position ok1 err) :
    WP.spec (planner.plan_tiers_loop2 bytes caps n at_rank plan used position ok1 err)
      (fun b : (alloc.vec.Vec U32) × (Option planner.PlannerError) =>
        b.2 = none → b.1.val.length = n.val ∧
        ∃ planF usedF,
          ffFold (vecUsizeVals at_rank) (sliceVals bytes) (sliceVals caps) T.val n.val =
            some (planF, usedF) ∧
          ∀ e < n.val, (b.1.val.getD e 0#u32).val = planF e) := by
  have hgoal : WP.spec
      (loop (fun (st : (alloc.vec.Vec U32) × (alloc.vec.Vec U64) × Usize × Bool ×
        (Option planner.PlannerError)) =>
        planner.plan_tiers_loop2.body bytes caps n at_rank st.1 st.2.1 st.2.2.1 st.2.2.2.1
          st.2.2.2.2)
        (plan, used, position, ok1, err))
      (fun b : (alloc.vec.Vec U32) × (Option planner.PlannerError) =>
        b.2 = none → b.1.val.length = n.val ∧
        ∃ planF usedF,
          ffFold (vecUsizeVals at_rank) (sliceVals bytes) (sliceVals caps) T.val n.val =
            some (planF, usedF) ∧
          ∀ e < n.val, (b.1.val.getD e 0#u32).val = planF e) := by
    apply loop.spec_decr_nat
      (measure := fun st : (alloc.vec.Vec U32) × (alloc.vec.Vec U64) × Usize × Bool ×
        (Option planner.PlannerError) => n.val - st.2.2.1.val)
      (inv := fun st : (alloc.vec.Vec U32) × (alloc.vec.Vec U64) × Usize × Bool ×
        (Option planner.PlannerError) =>
        pt2Inv bytes caps n T at_rank st.1 st.2.1 st.2.2.1 st.2.2.2.1 st.2.2.2.2)
      (post := fun b : (alloc.vec.Vec U32) × (Option planner.PlannerError) =>
        b.2 = none → b.1.val.length = n.val ∧
        ∃ planF usedF,
          ffFold (vecUsizeVals at_rank) (sliceVals bytes) (sliceVals caps) T.val n.val =
            some (planF, usedF) ∧
          ∀ e < n.val, (b.1.val.getD e 0#u32).val = planF e)
    · intro st hst
      by_cases hlt : st.2.2.1.val < n.val
      · rcases hst with hl | ⟨hf, e, herr⟩
        · obtain ⟨cf, hcf, hpost⟩ := WP.spec_imp_exists
            (plan_tiers_loop2_body_step bytes caps n T hn hT hcap32 at_rank halen harange
              st.1 st.2.1 st.2.2.1 st.2.2.2.1 st.2.2.2.2 hl.1 (Or.inl hl) hlt)
          obtain ⟨plan2, used2, pos2, ok2, err2, hcfg, hpos2, hinv2⟩ := hpost
          rw [hcfg] at hcf
          simp only [hcf]
          exact ⟨hinv2, (by rw [hpos2]; omega)⟩
        · have hnot : ¬ (st.2.2.2.1 = true) := by rw [hf]; simp
          have hbody : planner.plan_tiers_loop2.body bytes caps n at_rank st.1 st.2.1
              st.2.2.1 st.2.2.2.1 st.2.2.2.2 = ok (ControlFlow.done (st.1, st.2.2.2.2)) := by
            rw [planner.plan_tiers_loop2.body,
              if_pos ((UScalar.lt_equiv _ _).2 hlt), if_neg hnot]
          rw [hbody]
          simp only [WP.spec_ok]
          intro hc
          rw [herr] at hc
          exact absurd hc (by simp)
      · rcases hst with hl | ⟨hf, e, herr⟩
        · have hnot : ¬ (st.2.2.1 < n) := fun hc => hlt ((UScalar.lt_equiv _ _).1 hc)
          have hbody : planner.plan_tiers_loop2.body bytes caps n at_rank st.1 st.2.1
              st.2.2.1 st.2.2.2.1 st.2.2.2.2 = ok (ControlFlow.done (st.1, st.2.2.2.2)) := by
            rw [planner.plan_tiers_loop2.body, if_neg hnot]
          rw [hbody]
          simp only [WP.spec_ok]
          obtain ⟨_, _, _, hllen, _, planF, usedF, hfold, hplanm, _⟩ := hl
          have heq : st.2.2.1.val = n.val := by omega
          rw [heq] at hfold
          intro hc
          exact ⟨hllen, planF, usedF, hfold, hplanm⟩
        · have hnot : ¬ (st.2.2.1 < n) := fun hc => hlt ((UScalar.lt_equiv _ _).1 hc)
          have hbody : planner.plan_tiers_loop2.body bytes caps n at_rank st.1 st.2.1
              st.2.2.1 st.2.2.2.1 st.2.2.2.2 = ok (ControlFlow.done (st.1, st.2.2.2.2)) := by
            rw [planner.plan_tiers_loop2.body, if_neg hnot]
          rw [hbody]
          refine WP.spec.ret ?_
          intro hc
          rw [herr] at hc
          exact absurd hc (by simp)
    · exact hinv
  unfold planner.plan_tiers_loop2
  exact hgoal

/-! ## 9. The shape of a successful `plan_tiers` run -/

/-- A run of the extracted tier planner that returns a plan: on `bytes` of the traffic length
and at most `2^32 - 1` tiers, the plan has one entry per expert, tied to the pure first-fit
fold over the storage order, with the loads the fold computes. -/
theorem plan_tiers_ok_spec (traffic bytes caps : Slice U64) (plan : alloc.vec.Vec U32)
    (hlen : bytes.val.length = traffic.val.length)
    (hcap : caps.val.length ≤ 4294967295)
    (hok : planner.plan_tiers traffic bytes caps = ok (core.result.Result.Ok plan)) :
    plan.val.length = traffic.val.length ∧
    (∀ e < traffic.val.length, (plan.val.getD e 0#u32).val < caps.val.length) ∧
    (∀ t < caps.val.length,
      (∑ e ∈ Finset.range traffic.val.length |>.filter
          (fun e => (plan.val.getD e 0#u32).val = t), (bytes.val.getD e 0#u64).val)
        ≤ (caps.val.getD t 0#u64).val) ∧
    (∀ e < traffic.val.length, ∀ t' < (plan.val.getD e 0#u32).val,
      (bytes.val.getD e 0#u64).val +
        (∑ e' ∈ Finset.range traffic.val.length |>.filter
            (fun e' => (plan.val.getD e' 0#u32).val = t'), (bytes.val.getD e' 0#u64).val)
        > (caps.val.getD t' 0#u64).val) := by
  have hn : (Slice.len traffic).val = traffic.val.length := Slice.len_val traffic
  have hb : (Slice.len bytes).val = bytes.val.length := Slice.len_val bytes
  have hclen : (Slice.len caps).val = caps.val.length := Slice.len_val caps
  have hzeroU : (0#usize).val = 0 := by decide
  have hneq : ¬ ((Slice.len bytes != Slice.len traffic) = true) := by
    intro hcon
    exact (bne_iff_ne.mp hcon) (UScalar.eq_of_val_eq (by rw [hb, hn]; exact hlen))
  have hcapG : ¬ (Slice.len caps > 4294967295#usize) := by
    have hc32 : (4294967295#usize).val = 4294967295 := by decide
    intro hc
    have hval : (4294967295#usize).val < (Slice.len caps).val :=
      (UScalar.lt_equiv _ _).mp hc
    rw [hc32, hclen] at hval
    omega
  rw [planner.plan_tiers, if_neg hneq, if_neg hcapG] at hok
  -- the rank vector and the rank pass
  obtain ⟨rank0, hfrom0, hr0val, _⟩ := WP.spec_imp_exists
    (alloc.vec.from_elem_spec core.clone.CloneUsize 0#usize (Slice.len traffic) (by rfl))
  obtain ⟨⟨rank1, rank1err⟩, hloop0, hpost0⟩ := WP.spec_imp_exists
    (plan_tiers_loop0_spec traffic bytes (Slice.len traffic) hn hlen rank0 0#usize true none
      (by rw [hzeroU]; exact Nat.zero_le _) (by rw [hr0val]; simp) rfl rfl
      (by intro e he; rw [hzeroU] at he; exact absurd he (by omega)))
  obtain ⟨hnone0, hrl10, hsc10⟩ := hpost0
  rw [hfrom0] at hok
  simp only [bind_tc_ok] at hok
  rw [hloop0] at hok
  have hr1e : rank1err = none := hnone0
  rw [hr1e] at hok
  simp only [bind_tc_ok, uncurry_apply_pair] at hok
  -- the pure rank facts over the traffic length
  have hltRank : ∀ e < traffic.val.length,
      rankScan (sliceVals traffic) (sliceVals bytes) e traffic.val.length <
        traffic.val.length := fun e he =>
    rankScan_lt (sliceVals traffic) (sliceVals bytes) e traffic.val.length he
  have hinjRank := rankScan_inj (sliceVals traffic) (sliceVals bytes) traffic.val.length
  have hsurjRank := rankScan_surj (sliceVals traffic) (sliceVals bytes) traffic.val.length
    (fun e he => hltRank e he)
  have hltR : ∀ e < (Slice.len traffic).val,
      rankScan (sliceVals traffic) (sliceVals bytes) e (Slice.len traffic).val
        < (Slice.len traffic).val := fun e he =>
    hltRank e (by rw [hn] at he; exact he)
  have hinjR : ∀ a b, a < (Slice.len traffic).val → b < (Slice.len traffic).val →
      rankScan (sliceVals traffic) (sliceVals bytes) a (Slice.len traffic).val =
        rankScan (sliceVals traffic) (sliceVals bytes) b (Slice.len traffic).val →
        a = b := fun a b ha hb hab => by
    rw [hn] at ha hb hab
    by_contra hne
    exact absurd hab (hinjRank a b ha hb hne)
  -- the inverse pass
  obtain ⟨at1, hloop1, hpost1⟩ := WP.spec_imp_exists
    (plan_tiers_loop1_spec (sliceVals traffic) (sliceVals bytes) (Slice.len traffic) rank1 rank0
      0#usize (by rw [hzeroU]; exact Nat.zero_le _) hrl10 hsc10 hltR hinjR
      (by rw [hn]; exact Slice.property traffic)
      (by rw [hr0val]; simp)
      (by rw [hr0val]; intro e he; rw [hzeroU] at he; exact absurd he (by omega)))
  rw [hloop1] at hok
  simp only [bind_tc_ok] at hok
  -- every position reads an expert below the traffic length, injectively
  have harange2 : ∀ p < (Slice.len traffic).val,
      (at1.val.getD p 0#usize).val < (Slice.len traffic).val := by
    intro p hp
    obtain ⟨e, he, heq⟩ := hsurjRank p (by rw [hn] at hp; exact hp)
    rw [← hn] at he
    rw [← heq, ← hn, hpost1.2 e he]
    exact he
  have hainj2 : ∀ p q, p < (Slice.len traffic).val → q < (Slice.len traffic).val →
      (at1.val.getD p 0#usize).val = (at1.val.getD q 0#usize).val → p = q := by
    intro p q hp hq hab
    obtain ⟨e, he, heqP⟩ := hsurjRank p (by rw [hn] at hp; exact hp)
    obtain ⟨e', he', heqQ⟩ := hsurjRank q (by rw [hn] at hq; exact hq)
    have hPeq : (at1.val.getD (rankScan (sliceVals traffic) (sliceVals bytes) e
        (Slice.len traffic).val) 0#usize).val = e := hpost1.2 e (by rw [← hn] at he; exact he)
    have hQeq : (at1.val.getD (rankScan (sliceVals traffic) (sliceVals bytes) e'
        (Slice.len traffic).val) 0#usize).val = e' :=
      hpost1.2 e' (by rw [← hn] at he'; exact he')
    rw [← heqP, ← heqQ, ← hn] at hab
    rw [hPeq, hQeq] at hab
    rw [hab] at heqP
    exact heqP.symm.trans heqQ
  -- the plan and the loads, and the fold
  obtain ⟨planV, hfromP, hp0val, _⟩ := WP.spec_imp_exists
    (alloc.vec.from_elem_spec core.clone.CloneU32 0#u32 (Slice.len traffic) (by rfl))
  obtain ⟨usedV, hfromU, hu0val, _⟩ := WP.spec_imp_exists
    (alloc.vec.from_elem_spec core.clone.CloneU64 0#u64 (Slice.len caps) (by rfl))
  obtain ⟨plan2, hloop2, hpost2⟩ := WP.spec_imp_exists
    (plan_tiers_loop2_spec bytes caps (Slice.len traffic) (Slice.len caps)
      (by rw [hn, hlen]) hclen (by rw [hclen]; exact hcap) at1 hpost1.1 harange2
      planV usedV 0#usize true none (by rw [hzeroU]; exact Nat.zero_le _)
      (Or.inl ⟨rfl, rfl, by rw [hzeroU]; exact Nat.zero_le _, by rw [hp0val]; simp,
        by rw [hu0val]; simp, fun _ => 0, fun _ => 0,
        by simp only [hzeroU, ffFold],
        fun e he => by
          rw [hp0val, List.getD_eq_getElem _ _
            (by rw [List.length_replicate]; exact he), List.getElem_replicate]
          show (0#u32).val = 0
          decide,
        fun t ht => by
          rw [hu0val, List.getD_eq_getElem _ _
            (by rw [List.length_replicate]; exact ht), List.getElem_replicate]
          show (0#u64).val = 0
          decide⟩))
  rw [hfromP] at hok
  simp only [bind_tc_ok] at hok
  rw [hfromU] at hok
  simp only [bind_tc_ok] at hok
  rw [hloop2] at hok
  obtain ⟨plan2, err2⟩ := plan2
  cases err2 with
  | none =>
    simp only [bind_tc_ok, uncurry_apply_pair] at hok
    simp only [Result.ok.injEq, core.result.Result.Ok.injEq] at hok
    obtain ⟨hplen2, planF, usedF, hfoldF, hplanmF⟩ := hpost2 rfl
    rw [hok] at hplen2 hplanmF
    rw [hn] at hplen2
    -- the shared reindexing facts
    have hfil : ∀ t, Finset.filter (fun e => (plan.val.getD e 0#u32).val = t)
        (Finset.range (Slice.len traffic).val) =
      Finset.filter (fun e => planF e = t) (Finset.range (Slice.len traffic).val) := by
      intro t
      refine Finset.filter_congr fun e he => ?_
      simp only [Finset.mem_range] at he
      rw [hplanmF e he]
    have himg : ∀ t, Finset.image (vecUsizeVals at1)
        (Finset.filter (fun p => planF (vecUsizeVals at1 p) = t)
          (Finset.range (Slice.len traffic).val)) =
      Finset.filter (fun e => planF e = t) (Finset.range (Slice.len traffic).val) := by
      intro t
      refine Finset.ext fun x => ?_
      simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_range, vecUsizeVals]
      constructor
      · rintro ⟨p, ⟨hp1, hp2⟩, hp3⟩
        exact ⟨by rw [← hp3]; exact harange2 p hp1, by rw [← hp3]; exact hp2⟩
      · rintro ⟨hx1, hx2⟩
        refine ⟨rankScan (sliceVals traffic) (sliceVals bytes) x (Slice.len traffic).val,
          ⟨rankScan_lt (sliceVals traffic) (sliceVals bytes) x (Slice.len traffic).val hx1,
            by rw [hpost1.2 x hx1]; exact hx2⟩,
          hpost1.2 x hx1⟩
    have hsumE : ∀ t < (Slice.len caps).val, usedF t =
        ∑ e ∈ Finset.filter (fun e => planF e = t)
          (Finset.range (Slice.len traffic).val), (bytes.val.getD e 0#u64).val := by
      intro t ht
      have hsumP := ffFold_used_sum (vecUsizeVals at1) (sliceVals bytes) (sliceVals caps)
        (Slice.len caps).val (Slice.len traffic).val hainj2 (Slice.len traffic).val
        (Nat.le_refl _) planF usedF hfoldF t ht
      have hinjS : ∀ p ∈ Finset.range (Slice.len traffic).val |>.filter
          (fun q => planF (vecUsizeVals at1 q) = t),
          ∀ q ∈ Finset.range (Slice.len traffic).val |>.filter
          (fun r => planF (vecUsizeVals at1 r) = t),
          vecUsizeVals at1 p = vecUsizeVals at1 q → p = q := by
        intro p hp q hq hcon
        have hp1 : p < (Slice.len traffic).val := by
          have h1 := Finset.mem_filter.mp hp
          simp only [Finset.mem_range] at h1
          exact h1.1
        have hq1 : q < (Slice.len traffic).val := by
          have h1 := Finset.mem_filter.mp hq
          simp only [Finset.mem_range] at h1
          exact h1.1
        exact hainj2 p q hp1 hq1 hcon
      rw [hsumP, ← Finset.sum_image hinjS, himg t]
      simp only [sliceVals]
    refine ⟨hplen2, ?_, ?_, ?_⟩
    · -- P2: every expert holds a tier below the tier count
      intro e he
      have hrE : (at1.val.getD (rankScan (sliceVals traffic) (sliceVals bytes) e
          (Slice.len traffic).val) 0#usize).val = e := hpost1.2 e (by rw [← hn] at he; exact he)
      have hltT := ffFold_plan_lt (vecUsizeVals at1) (sliceVals bytes) (sliceVals caps)
        (Slice.len caps).val (Slice.len traffic).val hainj2 (Slice.len traffic).val
        (Nat.le_refl _) planF usedF hfoldF
        (rankScan (sliceVals traffic) (sliceVals bytes) e (Slice.len traffic).val)
        (by have hrl := rankScan_lt (sliceVals traffic) (sliceVals bytes) e
              (Slice.len traffic).val (by rw [← hn] at he; exact he)
            omega)
      rw [hplanmF e (by rw [← hn] at he; exact he), ← hrE, ← hclen]
      exact hltT
    · -- P1: the loads of the fold are the byte sums and stay within the capacities
      intro t ht
      have htT : t < (Slice.len caps).val := by rw [← hclen] at ht; exact ht
      rw [← hn, hfil t, ← hsumE t htT]
      exact ffFold_used_le (vecUsizeVals at1) (sliceVals bytes) (sliceVals caps)
        (Slice.len caps).val (Slice.len traffic).val planF usedF hfoldF t htT
    · -- P3: maximality of every placement
      intro e he t' ht'
      rw [← hn]
      have hpn : rankScan (sliceVals traffic) (sliceVals bytes) e (Slice.len traffic).val <
          (Slice.len traffic).val :=
        rankScan_lt (sliceVals traffic) (sliceVals bytes) e (Slice.len traffic).val
          (by rw [← hn] at he; exact he)
      obtain ⟨planj, usedj, t, u, hprevJ, hfitJ, hplanEq, hmin⟩ :=
        ffFold_place_spec (Slice.len traffic).val hainj2 planF usedF hfoldF
          (rankScan (sliceVals traffic) (sliceVals bytes) e (Slice.len traffic).val) hpn
      have hrE : (at1.val.getD (rankScan (sliceVals traffic) (sliceVals bytes) e
          (Slice.len traffic).val) 0#usize).val = e := hpost1.2 e (by rw [← hn] at he; exact he)
      have hpe : planF e = t := by
        rw [← hrE]
        exact hplanEq
      rw [hplanmF e (by rw [← hn] at he; exact he)] at ht'
      rw [hpe] at ht'
      have htT : t < (Slice.len caps).val := by
        have hprops := ffScan_some_props (sliceVals caps) usedj
          (sliceVals bytes (vecUsizeVals at1 (rankScan (sliceVals traffic) (sliceVals bytes) e
            (Slice.len traffic).val))) t u (Slice.len caps).val hfitJ
        exact hprops.1
      have ht'c : t' < (Slice.len caps).val := by omega
      have hmin' := hmin t' ht'
      have hmo := ffFold_used_mono (vecUsizeVals at1) (sliceVals bytes) (sliceVals caps)
        (Slice.len caps).val (Slice.len traffic).val planF usedF hfoldF
        (rankScan (sliceVals traffic) (sliceVals bytes) e (Slice.len traffic).val)
        (Nat.le_of_lt hpn) planj usedj hprevJ t'
      rw [hfil t', ← hsumE t' ht'c]
      have hcapD : sliceVals caps t' = (caps.val.getD t' 0#u64).val := rfl
      have hbE : sliceVals bytes (at1.val.getD (rankScan (sliceVals traffic)
          (sliceVals bytes) e (Slice.len traffic).val) 0#usize).val =
          (bytes.val.getD e 0#u64).val := by
        simp only [sliceVals]
        rw [hrE]
      rw [hcapD] at hmin'
      rw [hbE] at hmin'
      omega
  | some er =>
    simp only [bind_tc_ok, uncurry_apply_pair] at hok
    exact absurd hok (by simp)

/-! ## 10. The laws -/

/-- **Law P1.** When `word_plan_tiers` returns `Ok plan` on `bytes` of the traffic length and at
most `2^32 - 1` tiers, every tier's load — the sum of the byte sizes of the experts planned into
it — stays within the tier's capacity. -/
theorem word_plan_tiers_fits (traffic bytes caps : Slice U64) (plan : alloc.vec.Vec U32)
    (hlen : bytes.val.length = traffic.val.length)
    (hcap : caps.val.length ≤ 4294967295)
    (hok : word_plan_tiers traffic bytes caps = ok (core.result.Result.Ok plan)) :
    ∀ t < caps.val.length,
      (∑ e ∈ Finset.range traffic.val.length |>.filter
          (fun e => (plan.val.getD e 0#u32).val = t), (bytes.val.getD e 0#u64).val)
        ≤ (caps.val.getD t 0#u64).val := by
  rw [word_plan_tiers] at hok
  exact (plan_tiers_ok_spec traffic bytes caps plan hlen hcap hok).2.2.1

/-- **Law P2.** When `word_plan_tiers` returns `Ok plan` as above, the plan has one entry per
expert, and every entry names a tier below the tier count. -/
theorem word_plan_tiers_one_home (traffic bytes caps : Slice U64) (plan : alloc.vec.Vec U32)
    (hlen : bytes.val.length = traffic.val.length)
    (hcap : caps.val.length ≤ 4294967295)
    (hok : word_plan_tiers traffic bytes caps = ok (core.result.Result.Ok plan)) :
    plan.val.length = traffic.val.length ∧
    ∀ e < traffic.val.length, (plan.val.getD e 0#u32).val < caps.val.length := by
  rw [word_plan_tiers] at hok
  have h := plan_tiers_ok_spec traffic bytes caps plan hlen hcap hok
  exact ⟨h.1, h.2.1⟩

/-- **Law P3.** When `word_plan_tiers` returns `Ok plan` as above, every placement is maximal:
for every expert `e` and every tier `t'` hotter than `plan[e]`, `e` does not fit in `t'` beside
the experts already planned there. -/
theorem word_plan_tiers_maximal (traffic bytes caps : Slice U64) (plan : alloc.vec.Vec U32)
    (hlen : bytes.val.length = traffic.val.length)
    (hcap : caps.val.length ≤ 4294967295)
    (hok : word_plan_tiers traffic bytes caps = ok (core.result.Result.Ok plan)) :
    ∀ e < traffic.val.length, ∀ t' < (plan.val.getD e 0#u32).val,
      (bytes.val.getD e 0#u64).val +
        (∑ e' ∈ Finset.range traffic.val.length |>.filter
            (fun e' => (plan.val.getD e' 0#u32).val = t'), (bytes.val.getD e' 0#u64).val)
        > (caps.val.getD t' 0#u64).val := by
  rw [word_plan_tiers] at hok
  exact (plan_tiers_ok_spec traffic bytes caps plan hlen hcap hok).2.2.2

/-- **Law T3.** `word_tally_routes` never refuses with `Overflow`: the only way the extracted
`tally_routes` refuses is `IndexOutOfRange` at the least selection past `n_experts`, and a
completed run returns `Ok counts`. -/
theorem word_tally_routes_no_overflow (sel : Slice U32) (n_experts : Usize)
    (herr : word_tally_routes sel n_experts =
      ok (core.result.Result.Err planner.PlannerError.Overflow)) : False := by
  obtain ⟨counts0, hfrom, hc0val, _⟩ := WP.spec_imp_exists
    (alloc.vec.from_elem_spec core.clone.CloneU64 0#u64 n_experts (by rfl))
  have hn : (Slice.len sel).val = sel.val.length := Slice.len_val sel
  have hinv0 : tallyLoopInv sel n_experts (Slice.len sel) counts0 0#usize true none := by
    refine Or.inl ⟨rfl, rfl, by simp, ?_, ?_, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
    · rw [hc0val]; simp
    · intro e he
      rw [hc0val]
      have he' : e < (List.replicate n_experts.val 0#u64).length := by
        rw [List.length_replicate]; exact he
      rw [List.getD_eq_getElem _ _ he', List.getElem_replicate]
      simp [tallyCount]
  obtain ⟨cs, hloop, hpost⟩ := WP.spec_imp_exists
    (tally_routes_loop_spec sel n_experts (Slice.len sel) hn counts0 0#usize true none
      (by simp) hinv0)
  rw [word_tally_routes, planner.tally_routes, hfrom] at herr
  simp only [bind_tc_ok] at herr
  rw [hloop] at herr
  obtain ⟨c1, e1⟩ := cs
  rcases hpost with ⟨herr0, _, _, _⟩ | ⟨i, _hin, _hout, _hleast, herr2⟩
  · have hn0 : e1 = none := herr0
    simp only [bind_tc_ok, hn0] at herr
    exact absurd herr (by simp)
  · have hn0 : e1 = some (planner.PlannerError.IndexOutOfRange
        (sel.val.getD i 0#u32) n_experts) := herr2
    simp only [bind_tc_ok, hn0] at herr
    exact absurd herr (by simp)

end apeiron_word
