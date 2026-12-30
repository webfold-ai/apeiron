/-
# Mass-weighted field merge: what one well keeps and what it loses

The summary field of Semantic Gravity Fields (arXiv 2612.17084v1, §3.1-3.2) replaces a set of
attended key/value members by one well `(κ, ν, M, p)`: a centroid key, a centroid value, a mass
and a member count. This module states the merge and the three facts the summary field rests on,
for members in a real inner-product space:

* **the merged term is a lower bound.** With member logits `sᵢ`, the well's term at query `q` is
  `M · exp ⟪q, κ⟫` with `M = N · exp (mean s)`, and it never exceeds the exact denominator
  `∑ exp (sᵢ + ⟪q, kᵢ⟫)`. The proof is AM-GM on the exponentials; equality holds exactly when
  every shifted logit `sᵢ + ⟪q, kᵢ⟫` is equal.
* **one member is lossless.** For `N = 1` the well's term is the member's exact softmax term.
* **same well, different attention.** The two histories `(k₁,v₁),(k₂,v₂)` and `(k₁,v₂),(k₂,v₁)`
  have identical `(κ, ν, M, p)` but generally different exact softmax outputs. The exact output
  difference is an explicit rank-one form, and the equality condition is proved as an iff.
* **needle dilution.** Merging one needle with `N - 1` ordinary members replaces the needle logit
  by the mean, so the needle's unnormalised weight is multiplied by `exp ((N-1)/N · gap)`.

## Citation

The construction modelled is the summary field of *Semantic Gravity Fields*, arXiv 2612.17084v1,
sections 3.1 and 3.2. The softmax terms are the attention weights of the gated DeltaNet head
(`src/engine/mixer.rs`, `delta_head_step_ref`).

## Grade and evidence

Every statement carries grade `proved`: a Lean kernel check with no `sorry`, `admit`, `axiom`,
`opaque` or `set_option`, and each headline's axiom cone is
`{propext, Classical.choice, Quot.sound}` under `#print axioms`.

## Trust boundary

The statements are real-valued and finite-dimensional agnostic (an arbitrary real inner-product
space). They do not reach `rustc`/LLVM, the kernel ABI, the fixed-point extraction (`Cell<i64>`)
or any GPU target: the merge is a mathematical bound on the real attention denominator, not a
measurement of the executing kernel.
-/
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic

open scoped BigOperators InnerProductSpace
open Finset Matrix

namespace Nous.Model.FieldMerge

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ## Wells, members and the merge -/

/-- A merged summary well `(κ, ν, M, p)`: centroid key, centroid value, mass and member count. -/
@[ext]
structure Well where
  key : E
  val : E
  mass : ℝ
  count : ℕ

/-- The exact softmax weight of one member with logit `s` at query `q`: `exp (s + ⟪q, k⟫)`. -/
noncomputable def memberWeight (s : ℝ) (q k : E) : ℝ :=
  Real.exp (s + ⟪q, k⟫_ℝ)

/-- The merged attention term of a well at query `q`: `M · exp ⟪q, κ⟫`. -/
noncomputable def wellTerm (w : Well (E := E)) (q : E) : ℝ :=
  w.mass * Real.exp ⟪q, w.key⟫_ℝ

/-- Mass-weighted merge of `N` members into one well: arithmetic key and value centroids, mass
`N · exp (mean logit)`, count `N`. -/
noncomputable def merge {N : ℕ} (s : Fin N → ℝ) (k v : Fin N → E) : Well (E := E) where
  key := ((N : ℝ))⁻¹ • ∑ i, k i
  val := ((N : ℝ))⁻¹ • ∑ i, v i
  mass := (N : ℝ) * Real.exp (((N : ℝ))⁻¹ * ∑ i, s i)
  count := N

/-! ## AM-GM on the exponentials -/

/-- **AM-GM on exponentials**: `N · exp (mean t) ≤ ∑ exp (tᵢ)`. Reading: the merged mass is at
most the exact denominator. -/
theorem amgm_exp {N : ℕ} (hN : 0 < N) (t : Fin N → ℝ) :
    (N : ℝ) * Real.exp (((N : ℝ))⁻¹ * ∑ i, t i) ≤ ∑ i, Real.exp (t i) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hcard : (∑ _i : Fin N, (1 : ℝ)) = N := by simp
  have h := Real.geom_mean_le_arith_mean (s := Finset.univ) (w := fun _ : Fin N => (1 : ℝ))
    (z := fun i => Real.exp (t i)) (by simp) (by simpa [hcard] using hNpos)
    (by intro i _; exact (Real.exp_pos _).le)
  have hmean : (Real.exp (∑ i, t i)) ^ (((N : ℝ))⁻¹)
      = Real.exp (((N : ℝ))⁻¹ * ∑ i, t i) := by
    rw [← Real.exp_mul, mul_comm]
  have h1 : (∏ i : Fin N, Real.exp (t i)) ^ ((N : ℝ))⁻¹
      ≤ (∑ i, Real.exp (t i)) / (N : ℝ) := by
    simpa [hcard] using h
  rw [← Real.exp_sum, hmean] at h1
  calc
    (N : ℝ) * Real.exp (((N : ℝ))⁻¹ * ∑ i, t i)
        ≤ (N : ℝ) * ((∑ i, Real.exp (t i)) / (N : ℝ)) :=
          mul_le_mul_of_nonneg_left h1 hNpos.le
    _ = ∑ i, Real.exp (t i) := by field_simp

/-- **AM-GM equality condition**: `N · exp (mean t) = ∑ exp (tᵢ)` exactly when all `tᵢ` are
equal. Reading: the merged denominator is exact only on a uniform field. -/
theorem amgm_exp_eq_iff {N : ℕ} (hN : 0 < N) (t : Fin N → ℝ) :
    (N : ℝ) * Real.exp (((N : ℝ))⁻¹ * ∑ i, t i) = ∑ i, Real.exp (t i)
      ↔ ∀ i j, t i = t j := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hNne : (N : ℝ) ≠ 0 := hNpos.ne'
  have hcard : (∑ _i : Fin N, (1 : ℝ)) = N := by simp
  have hsumw : (∑ _i : Fin N, ((N : ℝ))⁻¹) = 1 := by
    simp [Finset.sum_const, hNne]
  have h := Real.geom_mean_eq_arith_mean_weighted_iff_of_pos (s := Finset.univ)
    (w := fun _ : Fin N => ((N : ℝ))⁻¹) (z := fun i => Real.exp (t i))
    (by intro i _; exact inv_pos.mpr hNpos)
    (by simpa using hsumw)
    (by intro i _; exact (Real.exp_pos _).le)
  have hprod : (∏ i : Fin N, Real.exp (t i) ^ ((N : ℝ))⁻¹)
      = Real.exp (((N : ℝ))⁻¹ * ∑ i, t i) := by
    simp_rw [← Real.exp_mul]
    rw [← Real.exp_sum]
    congr 1
    rw [← Finset.sum_mul, mul_comm]
  have hsum : (∑ i : Fin N, ((N : ℝ))⁻¹ * Real.exp (t i))
      = ((N : ℝ))⁻¹ * ∑ i, Real.exp (t i) := by
    rw [Finset.mul_sum]
  have h' : Real.exp (((N : ℝ))⁻¹ * ∑ i, t i)
      = ((N : ℝ))⁻¹ * ∑ i, Real.exp (t i)
      ↔ ∀ i j, Real.exp (t i) = Real.exp (t j) := by
    simpa [hprod, hsum] using h
  constructor
  · intro he
    have h2 : Real.exp (((N : ℝ))⁻¹ * ∑ i, t i)
        = ((N : ℝ))⁻¹ * ∑ i, Real.exp (t i) := by
      rw [← he]
      field_simp
    intro i j
    exact Real.exp_injective (h'.mp h2 i j)
  · intro he
    have h2 : ∀ i j, Real.exp (t i) = Real.exp (t j) := fun i j => by rw [he i j]
    have h3 := h'.mpr h2
    rw [h3]
    field_simp

/-! ## The merged term against the exact denominator -/

/-- The well's key is the arithmetic key centroid, so `⟪q, κ⟫` is the mean of the member
similarities. -/
theorem inner_merge_key {N : ℕ} (s : Fin N → ℝ) (k v : Fin N → E) (q : E) :
    ⟪q, (merge s k v).key⟫_ℝ = ((N : ℝ))⁻¹ * ∑ i, ⟪q, k i⟫_ℝ := by
  simp [merge, inner_smul_right, inner_sum]

/-- The merged term rewrites to `N · exp (mean of the shifted logits)`. -/
theorem merge_term_eq {N : ℕ} (s : Fin N → ℝ) (k v : Fin N → E) (q : E) :
    wellTerm (merge s k v) q
      = (N : ℝ) * Real.exp (((N : ℝ))⁻¹ * ∑ i, (s i + ⟪q, k i⟫_ℝ)) := by
  simp only [wellTerm]
  rw [inner_merge_key]
  simp only [merge]
  rw [mul_assoc, ← Real.exp_add]
  congr 1
  rw [← mul_add, ← Finset.sum_add_distrib]

/-- **Mass lower bound**: the merged term never exceeds the exact denominator. Reading: a well
under-counts attention mass, never over-counts it. -/
theorem merge_term_le {N : ℕ} (hN : 0 < N) (s : Fin N → ℝ) (k v : Fin N → E) (q : E) :
    wellTerm (merge s k v) q ≤ ∑ i, memberWeight (s i) q (k i) := by
  rw [merge_term_eq]
  simpa [memberWeight] using amgm_exp hN (fun i => s i + ⟪q, k i⟫_ℝ)

/-- **Mass equality condition**: the merged term equals the exact denominator exactly when every
shifted logit is equal. -/
theorem merge_term_eq_iff {N : ℕ} (hN : 0 < N) (s : Fin N → ℝ) (k v : Fin N → E) (q : E) :
    wellTerm (merge s k v) q = ∑ i, memberWeight (s i) q (k i)
      ↔ ∀ i j, s i + ⟪q, k i⟫_ℝ = s j + ⟪q, k j⟫_ℝ := by
  rw [merge_term_eq]
  simpa [memberWeight] using amgm_exp_eq_iff hN (fun i => s i + ⟪q, k i⟫_ℝ)

/-- **Lossless up to budget**: a one-member well reproduces the exact softmax term for every
query. Reading: with no merging there is no approximation. -/
theorem merge_singleton (s : ℝ) (k v : E) (q : E) :
    wellTerm (merge (fun _ : Fin 1 => s) (fun _ => k) (fun _ => v)) q
      = memberWeight s q k := by
  simp [wellTerm, merge, memberWeight, ← Real.exp_add]

/-! ## Same well, different attention -/

/-- The exact two-member softmax output at query `q`, before any merging. -/
noncomputable def pairOut (s1 s2 : ℝ) (k1 k2 v1 v2 q : E) : E :=
  (memberWeight s1 q k1 + memberWeight s2 q k2)⁻¹ •
    (memberWeight s1 q k1 • v1 + memberWeight s2 q k2 • v2)

/-- Scalar multiplication by a real is zero only for a zero scalar or a zero vector. -/
theorem smul_eq_zero_iff {c : ℝ} {x : E} : c • x = 0 ↔ c = 0 ∨ x = 0 := by
  constructor
  · intro h
    have hnorm : ‖c • x‖ = 0 := by rw [h, norm_zero]
    rw [norm_smul, Real.norm_eq_abs] at hnorm
    rcases mul_eq_zero.mp hnorm with hc | hx
    · exact Or.inl (abs_eq_zero.mp hc)
    · exact Or.inr (norm_eq_zero.mp hx)
  · rintro (rfl | rfl) <;> simp

/-- The exact-output difference between the two histories is rank one. -/
theorem pairOut_sub (s1 s2 : ℝ) (k1 k2 v1 v2 q : E) :
    pairOut s1 s2 k1 k2 v1 v2 q - pairOut s1 s2 k1 k2 v2 v1 q
      = (((memberWeight s1 q k1 + memberWeight s2 q k2)⁻¹
          * (memberWeight s1 q k1 - memberWeight s2 q k2)) • (v1 - v2)) := by
  unfold pairOut
  module

/-- **Same field, different attention**: the two histories have identical `(κ, ν, M, p)` yet
different exact outputs exactly when the values differ or the two member weights differ. -/
theorem same_field_diff_attention_iff {s1 s2 : ℝ} {k1 k2 v1 v2 : E} {q : E}
    (hden : memberWeight s1 q k1 + memberWeight s2 q k2 ≠ 0) :
    pairOut s1 s2 k1 k2 v1 v2 q = pairOut s1 s2 k1 k2 v2 v1 q
      ↔ v1 = v2 ∨ memberWeight s1 q k1 = memberWeight s2 q k2 := by
  rw [← sub_eq_zero, pairOut_sub, smul_eq_zero_iff]
  have hc : ((memberWeight s1 q k1 + memberWeight s2 q k2)⁻¹
      * (memberWeight s1 q k1 - memberWeight s2 q k2)) = 0
      ↔ memberWeight s1 q k1 = memberWeight s2 q k2 := by
    rw [mul_eq_zero]
    simp [hden, sub_eq_zero]
  rw [hc, sub_eq_zero, or_comm]

/-- The two pairings merge to the identical well: same centroids, same mass, same count. -/
theorem merge_swap_eq (s1 s2 : ℝ) (k1 k2 v1 v2 : E) :
    merge ![s1, s2] ![k1, k2] ![v1, v2] = merge ![s1, s2] ![k1, k2] ![v2, v1] := by
  ext
  · simp [merge, Fin.sum_univ_two]
  · simp [merge, Fin.sum_univ_two, add_comm]
  · simp [merge, Fin.sum_univ_two]
  · simp [merge]

/-- With equal logits, the two histories differ in attention whenever `⟪q, k₁⟫ ≠ ⟪q, k₂⟫`
and `v₁ ≠ v₂`. Reading: the well cannot tell the histories apart, the exact softmax can. -/
theorem same_field_diff_attention_of_logits_eq {s : ℝ} {k1 k2 v1 v2 : E} {q : E}
    (hk : ⟪q, k1⟫_ℝ ≠ ⟪q, k2⟫_ℝ) (hv : v1 ≠ v2) :
    pairOut s s k1 k2 v1 v2 q ≠ pairOut s s k1 k2 v2 v1 q := by
  intro h
  have hden : memberWeight s q k1 + memberWeight s q k2 ≠ 0 := by
    unfold memberWeight
    positivity
  rcases (same_field_diff_attention_iff hden).mp h with h | h
  · exact hv h
  · exact hk (add_left_cancel (Real.exp_injective h))

/-- An explicit real witness: keys `0, 1`, query `1`, values `0, 1` and equal logits. -/
theorem witness_explicit :
    pairOut 0 0 (0 : ℝ) (1 : ℝ) (0 : ℝ) (1 : ℝ) (1 : ℝ)
      ≠ pairOut 0 0 (0 : ℝ) (1 : ℝ) (1 : ℝ) (0 : ℝ) (1 : ℝ) := by
  have hk : ⟪(1 : ℝ), (0 : ℝ)⟫_ℝ ≠ ⟪(1 : ℝ), (1 : ℝ)⟫_ℝ := by
    rw [Real.inner_apply, Real.inner_apply]
    norm_num
  have hv : (0 : ℝ) ≠ (1 : ℝ) := by norm_num
  exact same_field_diff_attention_of_logits_eq hk hv

/-! ## Needle dilution -/

/-- The logit a member carries after merging into `N` members: the mean of the needle logit and
`N - 1` ordinary logits. -/
noncomputable def meanLogit (N : ℕ) (sNeedle sOther : ℝ) : ℝ :=
  ((N : ℝ))⁻¹ * (sNeedle + ((N : ℝ) - 1) * sOther)

/-- **Needle dilution**: the needle's unnormalised weight after the merge is its weight before
times `exp (-(N-1)/N · gap)`. Reading: merging dilutes a lone needle exponentially in its gap. -/
theorem needle_mass_ratio {N : ℕ} (hN : 0 < N) (sNeedle sOther : ℝ) :
    Real.exp sNeedle / Real.exp (meanLogit N sNeedle sOther)
      = Real.exp ((((N : ℝ) - 1) / (N : ℝ)) * (sNeedle - sOther)) := by
  rw [← Real.exp_sub]
  congr 1
  unfold meanLogit
  have hNne : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  field_simp
  ring

/-- The explicit case: needle gap `10`, `N = 100`, exact weight ratio `exp (99/10)`. -/
theorem needle_mass_ratio_100 :
    Real.exp 10 / Real.exp (meanLogit 100 10 0) = Real.exp ((99 : ℝ) / 10) := by
  rw [needle_mass_ratio (by norm_num)]
  norm_num

/-- The reciprocal reading: the needle keeps `exp (-99/10)` of its weight. -/
theorem needle_mass_ratio_100_inv :
    Real.exp (meanLogit 100 10 0) / Real.exp 10 = Real.exp (-(99 : ℝ) / 10) := by
  rw [← Real.exp_sub]
  congr 1
  unfold meanLogit
  norm_num

end Nous.Model.FieldMerge

#print axioms Nous.Model.FieldMerge.amgm_exp
#print axioms Nous.Model.FieldMerge.amgm_exp_eq_iff
#print axioms Nous.Model.FieldMerge.merge_term_le
#print axioms Nous.Model.FieldMerge.merge_term_eq_iff
#print axioms Nous.Model.FieldMerge.merge_singleton
#print axioms Nous.Model.FieldMerge.same_field_diff_attention_iff
#print axioms Nous.Model.FieldMerge.merge_swap_eq
#print axioms Nous.Model.FieldMerge.same_field_diff_attention_of_logits_eq
#print axioms Nous.Model.FieldMerge.witness_explicit
#print axioms Nous.Model.FieldMerge.needle_mass_ratio
#print axioms Nous.Model.FieldMerge.needle_mass_ratio_100
#print axioms Nous.Model.FieldMerge.needle_mass_ratio_100_inv
