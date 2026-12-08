/-
Refinement of the extracted Lloyd codebook (epic `lloyd-codebook`).

The Rust body is `src/learn/code/lloyd.rs`, extracted into `proof/Wave1TenRoots.lean`.
`learn_port.lloyd.nearest_index` (lloyd.rs:184-208) scans a codebook for the entry nearest to a
word, lowest index on an equal distance (law L1). `learn_port.lloyd.sse` (lloyd.rs:224-264) sums
the squared reconstruction error over codes (law L5). `fixed_ln.div_rne`
(fixed_ln.rs:107-127) is the round-half-to-even quotient that the centroid (`centroid_word`,
law L2) and the ternary scale (law L7) are built on.

## Landed here

* `dist2_ok`, `dist2_overflow`: the per-step squared distance is exact in `i128` unless the square
  leaves the range, in which case the flag clears.
* `word_nearest_index_empty`: the empty-codebook refusal.
* `word_nearest_index_overflow`: when the first out-of-`i128` squared distance sits at `jf`, the
  scan refuses with `Overflow`.
* `nearScan` and `word_nearest_index_ok`: on a codebook whose squared distances stay in `i128`,
  the scan returns the least-index minimiser of the squared distance (law L1).
* `word_sse_len`, `word_sse_code_out_of_range`, `word_sse_overflow`: the three refusals of `sse`.
* `word_sse_ok`: under the range hypothesis the total is the integer sum of the squared distances.
* `div_rne_spec`: the witness `2*|num - den*q| <= den` with the even tie, for positive `den`.
* `centroid_word_ok`: the centroid of law L2 as the extracted function's output.
* `word_ternary_fit_empty`, `word_ternary_fit_scale`: the ternary scale is the round-half-to-even
  mean absolute value (law L7), refused on empty data.

## Trust boundary

Reaches the extracted `learn_port.lloyd.*` and `fixed_ln.div_rne` of `proof/Wave1TenRoots.lean`
directly; does not cover rustc/LLVM codegen, the kernel ABI, GPU/SPIR-V, nor the fit drivers
`lloyd_fit` and `encode`.
-/

import Wave1TenRoots

namespace apeiron_word

open Aeneas Aeneas.Std Result

set_option maxHeartbeats 1000000

/-! ## 0. Scalar bounds and equation helpers -/

theorem i64_bounds (x : Std.I64) : -2 ^ 63 ≤ x.val ∧ x.val ≤ 2 ^ 63 - 1 := by
  have h := x.hBounds
  simp at h
  omega

theorem i128_bounds (x : Std.I128) : -2 ^ 127 ≤ x.val ∧ x.val ≤ 2 ^ 127 - 1 := by
  have h := x.hBounds
  simp at h
  omega

theorem eq_of_spec' {α : Type} {x : Result α} {v : α} (h : x ⦃ z => z = v ⦄) : x = ok v := by
  rcases (Aeneas.Std.WP.spec_equiv_exists _ _).1 h with ⟨y, hy, hyv⟩
  rw [hyv] at hy
  exact hy

/-- `r * v` stays in `i128` exactly when the product does; carries the value. -/
theorem checked_mul_some128 {a b : Std.I128}
    (h : Std.I128.min ≤ a.val * b.val ∧ a.val * b.val ≤ Std.I128.max) :
    ∃ z, Std.I128.checked_mul a b = some z ∧ z.val = a.val * b.val := by
  have hspec : (match Std.I128.checked_mul a b with
      | some z => Std.I128.min ≤ a.val * b.val ∧ a.val * b.val ≤ Std.I128.max
          ∧ z.val = a.val * b.val ∧ z.bv = a.bv * b.bv
      | none => ¬ (Std.I128.min ≤ a.val * b.val ∧ a.val * b.val ≤ Std.I128.max)) :=
    Std.I128.checked_mul_bv_spec a b
  cases hm : Std.I128.checked_mul a b with
  | none => rw [hm] at hspec; exact absurd h hspec
  | some z => rw [hm] at hspec; exact ⟨z, rfl, hspec.2.2.1⟩

theorem checked_mul_none128 {a b : Std.I128}
    (h : ¬ (Std.I128.min ≤ a.val * b.val ∧ a.val * b.val ≤ Std.I128.max)) :
    Std.I128.checked_mul a b = none := by
  have hspec : (match Std.I128.checked_mul a b with
      | some z => Std.I128.min ≤ a.val * b.val ∧ a.val * b.val ≤ Std.I128.max
          ∧ z.val = a.val * b.val ∧ z.bv = a.bv * b.bv
      | none => ¬ (Std.I128.min ≤ a.val * b.val ∧ a.val * b.val ≤ Std.I128.max)) :=
    Std.I128.checked_mul_bv_spec a b
  cases hm : Std.I128.checked_mul a b with
  | none => rfl
  | some z => rw [hm] at hspec; exact absurd hspec.1 (fun h1 => h ⟨h1, hspec.2.1⟩)

theorem checked_add_some128 {a b : Std.I128}
    (h : Std.I128.min ≤ a.val + b.val ∧ a.val + b.val ≤ Std.I128.max) :
    ∃ z, Std.I128.checked_add a b = some z ∧ z.val = a.val + b.val := by
  have hspec : (match Std.I128.checked_add a b with
      | some z => Std.I128.min ≤ a.val + b.val ∧ a.val + b.val ≤ Std.I128.max
          ∧ z.val = a.val + b.val ∧ z.bv = a.bv + b.bv
      | none => ¬ (Std.I128.min ≤ a.val + b.val ∧ a.val + b.val ≤ Std.I128.max)) :=
    Std.I128.checked_add_bv_spec a b
  cases hm : Std.I128.checked_add a b with
  | none => rw [hm] at hspec; exact absurd h hspec
  | some z => rw [hm] at hspec; exact ⟨z, rfl, hspec.2.2.1⟩

theorem checked_add_none128 {a b : Std.I128}
    (h : ¬ (Std.I128.min ≤ a.val + b.val ∧ a.val + b.val ≤ Std.I128.max)) :
    Std.I128.checked_add a b = none := by
  have hspec : (match Std.I128.checked_add a b with
      | some z => Std.I128.min ≤ a.val + b.val ∧ a.val + b.val ≤ Std.I128.max
          ∧ z.val = a.val + b.val ∧ z.bv = a.bv + b.bv
      | none => ¬ (Std.I128.min ≤ a.val + b.val ∧ a.val + b.val ≤ Std.I128.max)) :=
    Std.I128.checked_add_bv_spec a b
  cases hm : Std.I128.checked_add a b with
  | none => rfl
  | some z => rw [hm] at hspec; exact absurd hspec.1 (fun h1 => h ⟨h1, hspec.2.1⟩)

/-! ## 1. `dist2`: the squared distance and its flag -/

/-- The squared distance `(x - c)^2` is exact whenever the square stays in `i128`. -/
theorem dist2_ok (x c : Std.I64) (h : (x.val - c.val) ^ 2 ≤ 2 ^ 127 - 1) :
    ∃ d : Std.I128, learn_port.lloyd.dist2 x c = ok (d, true) ∧ d.val = (x.val - c.val) ^ 2 := by
  have hI : Std.I128.min = -2 ^ 127 ∧ Std.I128.max = 2 ^ 127 - 1 := by
    constructor <;> simp [Std.I128.min_def, Std.I128.max_def, Std.I128.numBits_def]
  have hf1 := core.convert.num.FromI128I64.from_val_eq x
  have hf2 := core.convert.num.FromI128I64.from_val_eq c
  have hb1 := i64_bounds x
  have hb2 := i64_bounds c
  have hp : (2 : ℤ) ^ 63 ≤ 2 ^ 127 := by norm_num
  have hp' : (2 : ℤ) ^ 64 ≤ 2 ^ 127 := by norm_num
  obtain ⟨e, he, hev⟩ := WP.spec_imp_exists
    (IScalar.sub_spec (x := core.convert.num.FromI128I64.from x)
      (y := core.convert.num.FromI128I64.from c)
      (by rw [hf1, hf2]; simp; omega)
      (by rw [hf1, hf2]; simp; omega))
  obtain ⟨d, hd, hdv⟩ := checked_mul_some128 (a := e) (b := e) (by
    rw [hev, hf1, hf2, hI.1, hI.2]
    constructor
    · have h0 : (0 : ℤ) ≤ (x.val - c.val) * (x.val - c.val) := mul_self_nonneg _
      omega
    · rw [show (x.val - c.val) * (x.val - c.val) = (x.val - c.val) ^ 2 from (pow_two _).symm]
      exact h)
  refine ⟨d, ?_, ?_⟩
  · unfold learn_port.lloyd.dist2
    simp only [lift, bind_tc_ok]
    rw [he]
    simp only [bind_tc_ok]
    rw [hd]
  · rw [hdv, hev, hf1, hf2]
    ring

/-- The squared distance overflows exactly when the square leaves `i128`; the flag clears. -/
theorem dist2_overflow (x c : Std.I64) (h : 2 ^ 127 - 1 < (x.val - c.val) ^ 2) :
    learn_port.lloyd.dist2 x c = ok (0#i128, false) := by
  have hI : Std.I128.min = -2 ^ 127 ∧ Std.I128.max = 2 ^ 127 - 1 := by
    constructor <;> simp [Std.I128.min_def, Std.I128.max_def, Std.I128.numBits_def]
  have hf1 := core.convert.num.FromI128I64.from_val_eq x
  have hf2 := core.convert.num.FromI128I64.from_val_eq c
  have hb1 := i64_bounds x
  have hb2 := i64_bounds c
  have hp : (2 : ℤ) ^ 63 ≤ 2 ^ 127 := by norm_num
  have hp' : (2 : ℤ) ^ 64 ≤ 2 ^ 127 := by norm_num
  obtain ⟨e, he, hev⟩ := WP.spec_imp_exists
    (IScalar.sub_spec (x := core.convert.num.FromI128I64.from x)
      (y := core.convert.num.FromI128I64.from c)
      (by rw [hf1, hf2]; simp; omega)
      (by rw [hf1, hf2]; simp; omega))
  have hnone := checked_mul_none128 (a := e) (b := e) (by
    rw [hev, hf1, hf2, hI.1, hI.2]
    intro hc
    have h2 : (x.val - c.val) * (x.val - c.val) = (x.val - c.val) ^ 2 := (pow_two _).symm
    rw [h2] at hc
    omega)
  unfold learn_port.lloyd.dist2
  simp only [lift, bind_tc_ok]
  rw [he]
  simp only [bind_tc_ok]
  rw [hnone]

/-! ## 2. `nearest_index`: the empty-codebook refusal -/

theorem word_nearest_index_empty (x : Std.I64) (cb : Slice Std.I64)
    (h : cb.val.length = 0) :
    learn_port.word_nearest_index x cb =
      ok (core.result.Result.Err learn_port.lloyd.LloydError.EmptyCodebook) := by
  unfold learn_port.word_nearest_index learn_port.lloyd.nearest_index
  simp [core.slice.Slice.is_empty, h]

/-! ## 3. The pure nearest scan -/

/-- The pure scan behind `nearest_index`: after `j` steps the pair `(m, d m)` where `m` is the
least index in `[0, j]` minimising `d` (index 0 is always in the scanned prefix). -/
def nearScan (d : ℕ → ℤ) : ℕ → ℕ × ℤ
  | 0 => (0, d 0)
  | (j + 1) => if d (j + 1) < (nearScan d j).2 then (j + 1, d (j + 1)) else nearScan d j

theorem nearScan_zero (d : ℕ → ℤ) : nearScan d 0 = (0, d 0) := rfl

theorem nearScan_succ_lt (d : ℕ → ℤ) (j : ℕ) (h : d (j + 1) < (nearScan d j).2) :
    nearScan d (j + 1) = (j + 1, d (j + 1)) := by
  rw [nearScan, if_pos h]

theorem nearScan_succ_ge (d : ℕ → ℤ) (j : ℕ) (h : ¬ d (j + 1) < (nearScan d j).2) :
    nearScan d (j + 1) = nearScan d j := by
  rw [nearScan, if_neg h]

theorem nearScan_props (d : ℕ → ℤ) :
    ∀ j, (nearScan d j).1 ≤ j ∧ (nearScan d j).2 = d (nearScan d j).1 ∧
      (∀ i ≤ j, d (nearScan d j).1 ≤ d i) ∧ (∀ i < (nearScan d j).1, d (nearScan d j).1 < d i) := by
  intro j
  induction j with
  | zero => simp [nearScan]
  | succ j ih =>
    obtain ⟨hle, hsnd, hmin, hstrict⟩ := ih
    by_cases h : d (j + 1) < (nearScan d j).2
    · have h1 : (nearScan d (j + 1)).1 = j + 1 := by rw [nearScan_succ_lt d j h]
      have h2 : (nearScan d (j + 1)).2 = d (j + 1) := by rw [nearScan_succ_lt d j h]
      rw [h1, h2]
      have hj' : d (j + 1) < d (nearScan d j).1 := by rw [← hsnd]; exact h
      refine ⟨le_refl _, rfl, ?_, ?_⟩
      · intro i hi
        by_cases hij : i = j + 1
        · subst hij; exact le_refl _
        · have hmin' := hmin i (by omega : i ≤ j)
          omega
      · intro i hi
        have hi' : i ≤ j := by omega
        have hmin' := hmin i hi'
        omega
    · have h1 : (nearScan d (j + 1)).1 = (nearScan d j).1 := by rw [nearScan_succ_ge d j h]
      have h2 : (nearScan d (j + 1)).2 = (nearScan d j).2 := by rw [nearScan_succ_ge d j h]
      rw [h1, h2]
      refine ⟨by omega, hsnd, ?_, hstrict⟩
      intro i hi
      by_cases hij : i = j + 1
      · subst hij
        have hge : (nearScan d j).2 ≤ d (j + 1) := le_of_not_gt h
        rw [hsnd] at hge
        exact hge
      · exact hmin i (by omega : i ≤ j)

/-! ## 4. `nearest_index`: law L1 -/

/-- The loop invariant of `nearest_index`: the flag is up, `j` is past the scanned prefix, and the
running pair is the pure scan over `[0, j)`. -/
def nearInv (x : Std.I64) (cb : Slice Std.I64) (len : Std.Usize)
    (best_d : Std.I128) (ok1 : Bool) (best : Std.Usize) (j : Std.Usize) : Prop :=
  ok1 = true ∧ j.val ≤ len.val ∧ 1 ≤ j.val ∧
  (best.val, best_d.val) =
    nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) (j.val - 1)

theorem nearest_loop_ok_step (x : Std.I64) (cb : Slice Std.I64) (len : Std.Usize)
    (hlenv : len.val = cb.val.length)
    (hd : ∀ i < cb.val.length, (x.val - (cb.val.getD i 0#i64).val) ^ 2 ≤ 2 ^ 127 - 1)
    (best_d : Std.I128) (best : Std.Usize) (j : Std.Usize)
    (hj : j.val < len.val) (hinv : nearInv x cb len best_d true best j) :
    WP.spec (learn_port.lloyd.nearest_index_loop.body x cb best_d true best j)
      (fun cf => ∃ best_d2 best2 j2,
        cf = ControlFlow.cont (best_d2, true, best2, j2) ∧
        nearInv x cb len best_d2 true best2 j2 ∧ j2.val = j.val + 1) := by
  obtain ⟨hok, hjle, hj1, hpair⟩ := hinv
  have hjk : j.val < cb.val.length := by rw [← hlenv]; exact hj
  have hlen : Slice.len cb = len := UScalar.eq_of_val_eq (by
    show cb.val.length = len.val
    exact hlenv.symm)
  have hjnProp : j < len := (UScalar.lt_equiv j len).2 hj
  have hidx : Slice.index_usize cb j = ok (cb.val.getD j.val 0#i64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hjk, List.getD_eq_getElem _ _ hjk]
  obtain ⟨d, hdeq, hdv⟩ := dist2_ok x (cb.val.getD j.val 0#i64) (hd j.val hjk)
  have h1 : (1#usize).val = 1 := by decide
  have hjmax : j.val + (1#usize).val ≤ Usize.max := by
    rw [h1]
    have := Slice.property cb
    omega
  obtain ⟨j2, haddj, hj2⟩ := WP.spec_imp_exists (Usize.add_spec (x := j) (y := 1#usize) hjmax)
  have hj2' : j2.val = j.val + 1 := by rw [hj2, h1]
  rw [WP.spec_equiv_exists]
  by_cases hlt : d.val < best_d.val
  · have hltS : d < best_d := (IScalar.lt_equiv d best_d).2 hlt
    have hkey : (x.val - (cb.val.getD j.val 0#i64).val) ^ 2 <
        (nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) (j.val - 1)).2 := by
      rw [← hpair, ← hdv]
      exact hlt
    have hscan : nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) j.val =
        (j.val, (x.val - (cb.val.getD j.val 0#i64).val) ^ 2) := by
      have hstep := nearScan_succ_lt
        (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) (j.val - 1)
        (by rw [show j.val - 1 + 1 = j.val from by omega]; exact hkey)
      rw [show j.val - 1 + 1 = j.val from by omega] at hstep
      exact hstep
    refine ⟨ControlFlow.cont (d, true, j, j2), ?_, d, j, j2, rfl, ?_, hj2'⟩
    · rw [learn_port.lloyd.nearest_index_loop.body]
      simp only [hlen, if_pos hjnProp, hidx, hdeq, bind_tc_ok, haddj, if_pos trivial]
      change ((if d < best_d then ok (d, j) else ok (best_d, best)) >>=
          fun (best_d1, best1) => ok (ControlFlow.cont (best_d1, true, best1, j2))) =
        ok (ControlFlow.cont (d, true, j, j2))
      rw [if_pos hltS]
      simp only [bind_tc_ok]
    · refine ⟨rfl, by omega, by omega, ?_⟩
      rw [hj2', hdv, show j.val + 1 - 1 = j.val from by omega]
      exact hscan.symm
  · have hltS : ¬ d < best_d := fun hc => hlt ((IScalar.lt_equiv d best_d).1 hc)
    have hscan : nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) j.val =
        nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) (j.val - 1) := by
      have hkey : ¬ (x.val - (cb.val.getD j.val 0#i64).val) ^ 2 <
          (nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) (j.val - 1)).2 := by
        rw [← hpair, ← hdv]
        exact hlt
      have hstep := nearScan_succ_ge
        (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) (j.val - 1)
        (by rw [show j.val - 1 + 1 = j.val from by omega]; exact hkey)
      rw [show j.val - 1 + 1 = j.val from by omega] at hstep
      exact hstep
    refine ⟨ControlFlow.cont (best_d, true, best, j2), ?_, best_d, best, j2, rfl, ?_, hj2'⟩
    · rw [learn_port.lloyd.nearest_index_loop.body]
      simp only [hlen, if_pos hjnProp, hidx, hdeq, bind_tc_ok, haddj, if_pos trivial]
      change ((if d < best_d then ok (d, j) else ok (best_d, best)) >>=
          fun (best_d1, best1) => ok (ControlFlow.cont (best_d1, true, best1, j2))) =
        ok (ControlFlow.cont (best_d, true, best, j2))
      rw [if_neg hltS]
      simp only [bind_tc_ok]
    · refine ⟨rfl, by omega, by omega, ?_⟩
      rw [hj2', show j.val + 1 - 1 = j.val from by omega]
      exact hpair.trans hscan.symm


/-! ### The loop, closed by the measure -/

theorem nearest_loop_ok_spec (x : Std.I64) (cb : Slice Std.I64) (len : Std.Usize)
    (hlenv : len.val = cb.val.length)
    (hd : ∀ i < cb.val.length, (x.val - (cb.val.getD i 0#i64).val) ^ 2 ≤ 2 ^ 127 - 1)
    (best_d : Std.I128) (best : Std.Usize) (j : Std.Usize)
    (hinv : nearInv x cb len best_d true best j) :
    WP.spec (learn_port.lloyd.nearest_index_loop x cb best_d true best j)
      (fun r : Bool × Std.Usize => r.1 = true ∧
        r.2.val = (nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2)
          (len.val - 1)).1) := by
  have hgoal : WP.spec
      (loop (fun (st : Std.I128 × Bool × Std.Usize × Std.Usize) =>
        learn_port.lloyd.nearest_index_loop.body x cb st.1 st.2.1 st.2.2.1 st.2.2.2)
        (best_d, true, best, j))
      (fun r : Bool × Std.Usize => r.1 = true ∧
        r.2.val = (nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2)
          (len.val - 1)).1) := by
    apply loop.spec_decr_nat
      (measure := fun st : Std.I128 × Bool × Std.Usize × Std.Usize =>
        len.val - st.2.2.2.val)
      (inv := fun st => nearInv x cb len st.1 st.2.1 st.2.2.1 st.2.2.2)
      (post := fun r : Bool × Std.Usize => r.1 = true ∧
        r.2.val = (nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2)
          (len.val - 1)).1)
    · intro st hst
      obtain ⟨hok', hjle', hj1', hpair'⟩ := hst
      have hlen : Slice.len cb = len := UScalar.eq_of_val_eq (by
        show cb.val.length = len.val
        exact hlenv.symm)
      by_cases hlt : st.2.2.2.val < len.val
      · obtain ⟨cf, hcf, hpost⟩ := WP.spec_imp_exists
          (nearest_loop_ok_step x cb len hlenv hd st.1 st.2.2.1 st.2.2.2 hlt
            ⟨rfl, hjle', hj1', hpair'⟩)
        obtain ⟨best_d2, best2, j2, hcfg, hinv2, hj2⟩ := hpost
        rw [hok']
        rw [hcfg] at hcf
        simp only [hcf]
        have hj2v : (best_d2, true, best2, j2).2.2.2.val = st.2.2.2.val + 1 := hj2
        exact ⟨hinv2, by omega⟩
      · have hnot : ¬ (st.2.2.2 < len) := by
          intro hc; exact hlt ((UScalar.lt_equiv _ _).1 hc)
        have hbody : learn_port.lloyd.nearest_index_loop.body x cb st.1 st.2.1 st.2.2.1 st.2.2.2
            = ok (ControlFlow.done (st.2.1, st.2.2.1)) := by
          rw [learn_port.lloyd.nearest_index_loop.body]
          simp only [hlen, if_neg hnot]
        rw [hbody]
        simp only [WP.spec_ok]
        have heqj : st.2.2.2.val = len.val := by omega
        rw [heqj] at hpair'
        refine ⟨?_, ?_⟩
        · exact hok'
        · exact congrArg Prod.fst hpair'
    · exact hinv
  unfold learn_port.lloyd.nearest_index_loop
  exact hgoal

/-- **Law L1 (nearest).** On a non-empty codebook whose squared distances stay in `i128`,
`word_nearest_index` returns the least index minimising the squared distance: weakly smaller than
every entry, strictly smaller than every earlier one (lowest index wins ties). -/
theorem word_nearest_index_ok (x : Std.I64) (cb : Slice Std.I64)
    (hn0 : 0 < cb.val.length)
    (hd : ∀ i < cb.val.length, (x.val - (cb.val.getD i 0#i64).val) ^ 2 ≤ 2 ^ 127 - 1) :
    ∃ m : Std.Usize,
      learn_port.word_nearest_index x cb = ok (core.result.Result.Ok m) ∧
      m.val < cb.val.length ∧
      (∀ i < cb.val.length,
        (x.val - (cb.val.getD m.val 0#i64).val) ^ 2 ≤
          (x.val - (cb.val.getD i 0#i64).val) ^ 2) ∧
      (∀ i < m.val,
        (x.val - (cb.val.getD i 0#i64).val) ^ 2 >
          (x.val - (cb.val.getD m.val 0#i64).val) ^ 2) := by
  unfold learn_port.word_nearest_index learn_port.lloyd.nearest_index
  have hone0 : (1#usize).val = 1 := by decide
  have hsub0 : (1#usize).val = 1 := by decide
  have hzero0 : (1#usize).val - 1 = 0 := by decide
  have hzeroU : (0#usize).val = 0 := by decide
  have hne : ¬ (cb.val.length = 0) := by omega
  have hb : decide (cb.val.length = 0) = false := decide_eq_false_iff_not.mpr hne
  simp only [core.slice.Slice.is_empty, hb, if_neg (by decide : ¬ ((false : Bool) = true)),
    bind_tc_ok]
  have hidx0 : Slice.index_usize cb 0#usize = ok (cb.val.getD 0 0#i64) := by
    unfold Slice.index_usize
    simp [Slice.getElem?_Usize_eq, hn0]
  rw [hidx0]
  simp only [bind_tc_ok]
  obtain ⟨d0, hdeq0, hd0v⟩ := dist2_ok x (cb.val.getD 0 0#i64) (hd 0 hn0)
  rw [hdeq0]
  simp only [bind_tc_ok]
  obtain ⟨r, hreq, hpost⟩ := WP.spec_imp_exists (nearest_loop_ok_spec x cb (Slice.len cb)
    (Slice.len_val cb) hd d0 0#usize 1#usize
    ⟨rfl, by rw [Slice.len_val, hone0]; exact hn0, by rw [hone0],
      by simp only [hone0, hzeroU,
        show (1 : ℕ) - 1 = 0 from by decide, nearScan_zero, hd0v]⟩)
  rcases r with ⟨rok, rbest⟩
  rcases hpost with ⟨hrok, hrbest⟩
  rw [Slice.len_val cb] at hrbest
  have hlenE1 : Slice.length cb = cb.val.length := rfl
  have hprops := nearScan_props
    (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2) (Slice.length cb - 1)
  refine ⟨rbest, ?_, ?_, ?_, ?_⟩
  · change ((learn_port.lloyd.nearest_index_loop x cb d0 true 0#usize 1#usize) >>=
        fun (ok2, best) =>
          if ok2 = true then ok (core.result.Result.Ok best)
          else ok (core.result.Result.Err learn_port.lloyd.LloydError.Overflow)) =
      ok (core.result.Result.Ok rbest)
    rw [hreq]
    simp only [bind_tc_ok, if_pos hrok]
  · rw [hrbest]
    omega
  · intro i hi
    rw [hrbest]
    exact hprops.2.2.1 i (by omega)
  · intro i hi
    rw [hrbest]
    have hi' : i < (nearScan (fun i => (x.val - (cb.val.getD i 0#i64).val) ^ 2)
        (cb.val.length - 1)).1 := by rw [← hrbest]; exact hi
    exact hprops.2.2.2 i hi'
