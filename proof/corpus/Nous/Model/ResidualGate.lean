/-
# The orthogonal-residual spill gate

The spill gate of the summary field keeps a key out of a well when the part of the key
orthogonal to what the well already spans is large. This module states the gate on the key
second-moment operator

    C x = ∑ᵢ wᵢ ⟪kᵢ, x⟫ kᵢ        (wᵢ > 0),

the operator of the matrix `∑ᵢ wᵢ kᵢ kᵢᵀ`, in a real inner-product space.

* **positive definiteness.** `⟪C x, x⟫ = ∑ᵢ wᵢ ⟪kᵢ, x⟫²` is a sum of weighted squares. It is
  positive for every `x ≠ 0` once the keys span the space; with `N` linearly independent keys in
  dimension `N` they span it (`LinearIndependent.span_eq_top_of_card_eq_finrank`). The proof is
  the quadratic-form argument: a vector orthogonal to every key is orthogonal to the whole span,
  hence zero.
* **degeneracy.** If `C` is invertible (surjective) then the orthogonal residual of every key
  against `range C` is zero: the range is everything, so the gate separates nothing once enough
  independent keys have been seen.
* **same residual, different value.** Two keys with zero residual carrying different values: the
  gate sees the same residual for both, so no selector that reads only the residual can return
  both values. This is the corollary that the gate alone cannot decide which value to spill.
* **rank-k truncation.** The projection onto the first `k` orthonormal directions and the
  residual energy after it; the residual energy is monotone non-increasing in `k` (Bessel), with
  no threshold claim.

## Citation

The construction modelled is the summary field of *Semantic Gravity Fields*, arXiv 2612.17084v1,
sections 3.1 and 3.2. The state and spill path is the gated DeltaNet update of the head
(`src/engine/mixer.rs`, `delta_head_step_ref`).

## Grade and evidence

Every statement carries grade `proved`: a Lean kernel check with no `sorry`, `admit`, `axiom`,
`opaque` or `set_option`, and each headline's axiom cone is
`{propext, Classical.choice, Quot.sound}` under `#print axioms`.

## Trust boundary

The statements are real-valued and about an arbitrary real inner-product space. They do not
reach `rustc`/LLVM, the kernel ABI, the fixed-point extraction (`Cell<i64>`) or any GPU target:
the gate is a mathematical statement about residuals, not a measurement of the executing kernel.
-/
import Mathlib.Analysis.InnerProductSpace.Orthonormal
import Mathlib.Analysis.InnerProductSpace.Orthogonal
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic

open scoped BigOperators InnerProductSpace
open Finset

namespace Nous.Model.ResidualGate

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ## The key second-moment operator -/

/-- The key second-moment operator `C x = ∑ᵢ wᵢ ⟪kᵢ, x⟫ kᵢ`, the operator of `∑ᵢ wᵢ kᵢ kᵢᵀ`. -/
noncomputable def secondMoment {N : ℕ} (w : Fin N → ℝ) (k : Fin N → E) : E →ₗ[ℝ] E where
  toFun x := ∑ i, w i • (⟪k i, x⟫_ℝ) • k i
  map_add' x y := by
    simp only [inner_add_right, add_smul, smul_add, Finset.sum_add_distrib]
  map_smul' c x := by
    simp only [inner_smul_right, Finset.smul_sum, smul_smul, RingHom.id_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1
    ring

/-- **Quadratic form**: `⟪C x, x⟫ = ∑ᵢ wᵢ ⟪kᵢ, x⟫²`. Reading: the second moment is a weighted
sum of squared projections. -/
theorem inner_secondMoment {N : ℕ} (w : Fin N → ℝ) (k : Fin N → E) (x : E) :
    ⟪secondMoment w k x, x⟫_ℝ = ∑ i, w i * (⟪k i, x⟫_ℝ) ^ 2 := by
  simp only [secondMoment, LinearMap.coe_mk, AddHom.coe_mk, sum_inner, real_inner_smul_left,
    pow_two]

/-- **Positive semidefinite**: with nonnegative weights the quadratic form is nonnegative. -/
theorem inner_secondMoment_nonneg {N : ℕ} (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i)
    (k : Fin N → E) (x : E) :
    0 ≤ ⟪secondMoment w k x, x⟫_ℝ := by
  rw [inner_secondMoment]
  exact Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)

/-- **Positive definite from key independence**: `N` linearly independent keys in dimension `N`
span the space, so every nonzero `x` has a nonzero projection on some key and the quadratic
form is positive. -/
theorem inner_secondMoment_pos {N : ℕ} (hN : 0 < N) (w : Fin N → ℝ) (hw : ∀ i, 0 < w i)
    (k : Fin N → E) (hk : LinearIndependent ℝ k)
    (hdim : Fintype.card (Fin N) = Module.finrank ℝ E) {x : E} (hx : x ≠ 0) :
    0 < ⟪secondMoment w k x, x⟫_ℝ := by
  haveI : Nonempty (Fin N) := ⟨⟨0, hN⟩⟩
  rw [inner_secondMoment]
  have hspan : Submodule.span ℝ (Set.range k) = ⊤ := hk.span_eq_top_of_card_eq_finrank hdim
  have hex : ∃ i, ⟪k i, x⟫_ℝ ≠ 0 := by
    by_contra h
    simp only [not_exists, not_ne_iff] at h
    have hxorth : x ∈ Submodule.orthogonal (Submodule.span ℝ (Set.range k)) := by
      rw [Submodule.mem_orthogonal]
      intro y hy
      induction hy using Submodule.span_induction with
      | mem y hy =>
          obtain ⟨i, rfl⟩ := hy
          exact h i
      | zero => simp
      | add a b _ _ ha hb => rw [inner_add_left, ha, hb, add_zero]
      | smul c a _ ha => rw [real_inner_smul_left]; simp [ha]
    rw [hspan] at hxorth
    have h0 : ⟪x, x⟫_ℝ = 0 := hxorth x Submodule.mem_top
    exact hx (inner_self_eq_zero.mp h0)
  obtain ⟨i, hi⟩ := hex
  refine Finset.sum_pos' (fun j _ => mul_nonneg (hw j).le (sq_nonneg _))
    ⟨i, Finset.mem_univ i, ?_⟩
  exact mul_pos (hw i) (sq_pos_of_ne_zero hi)

/-- **The gate is degenerate once `C` is invertible**: positive definiteness makes `C`
injective, hence surjective in finite dimension. -/
theorem surjective_secondMoment {N : ℕ} (hN : 0 < N) (w : Fin N → ℝ) (hw : ∀ i, 0 < w i)
    (k : Fin N → E) (hk : LinearIndependent ℝ k)
    (hdim : Fintype.card (Fin N) = Module.finrank ℝ E) [FiniteDimensional ℝ E] :
    Function.Surjective (secondMoment w k) := by
  have hinj : Function.Injective (secondMoment w k) := by
    intro x y hxy
    have hzero : secondMoment w k (x - y) = 0 := by rw [map_sub, hxy, sub_self]
    have hxy0 : x - y = 0 := by
      by_contra hne
      have hpos := inner_secondMoment_pos hN w hw k hk hdim (x := x - y) hne
      rw [hzero] at hpos
      simp at hpos
    exact sub_eq_zero.mp hxy0
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank rfl).mp hinj

/-! ## Orthogonal residuals -/

/-- `r` is an orthogonal residual of `k` against `range C`: `k = r + C y` and `r` is orthogonal
to every vector of the range. -/
def IsOrthResidual (C : E →ₗ[ℝ] E) (k r : E) : Prop :=
  (∃ y, C y = k - r) ∧ ∀ y, ⟪C y, r⟫_ℝ = 0

/-- **Zero residual from invertibility**: if `C` is surjective then the only orthogonal residual
of any key against `range C` is zero. -/
theorem residual_eq_zero_of_surjective {C : E →ₗ[ℝ] E} (hC : Function.Surjective C)
    {k r : E} (h : IsOrthResidual C k r) : r = 0 := by
  obtain ⟨y, hy⟩ := h.1
  obtain ⟨z, hz⟩ := hC k
  have hr : r = C (z - y) := by
    rw [map_sub, hz, hy]
    abel
  have h0 : ⟪C (z - y), r⟫_ℝ = 0 := h.2 (z - y)
  rw [hr] at h0
  have hzero : C (z - y) = 0 := inner_self_eq_zero.mp h0
  rw [hr, hzero]

/-- Every key has zero orthogonal residual against a full range. -/
theorem residual_key_eq_zero_of_surjective {C : E →ₗ[ℝ] E} (hC : Function.Surjective C)
    (k : E) : IsOrthResidual C k 0 := by
  constructor
  · obtain ⟨y, hy⟩ := hC k
    exact ⟨y, by simpa using hy⟩
  · intro y
    simp

/-- **Same residual, different value**: the gate cannot decide which value to spill. Two keys
with the same (here zero) residual carry different values, and no selector reading only the
residual returns both. -/
theorem same_residual_different_value {C : E →ₗ[ℝ] E} (hC : Function.Surjective C)
    (k1 k2 : E) {v1 v2 : E} (hne : v1 ≠ v2) :
    ∃ r : E, IsOrthResidual C k1 r ∧ IsOrthResidual C k2 r ∧
      ∀ select : E → E, select r = v1 → select r ≠ v2 := by
  refine ⟨0, residual_key_eq_zero_of_surjective hC k1,
    residual_key_eq_zero_of_surjective hC k2, ?_⟩
  intro select h
  rw [h]
  exact hne

/-! ## Rank-k truncation -/

/-- The truncated projection onto the first `k` orthonormal directions. -/
noncomputable def trunc (u : ℕ → E) (k : ℕ) (x : E) : E :=
  ∑ j ∈ Finset.range k, (⟪u j, x⟫_ℝ) • u j

/-- The residual energy after `k` directions: the squared norm of `x - P_k x`. -/
noncomputable def residSq (u : ℕ → E) (k : ℕ) (x : E) : ℝ :=
  ⟪x - trunc u k x, x - trunc u k x⟫_ℝ

/-- **Residual energy**: `∑_{j<k} ⟪u_j, x⟫²` is the energy removed, so the residual is the
initial energy minus it. -/
theorem residSq_eq {u : ℕ → E} (hu : Orthonormal ℝ u) (k : ℕ) (x : E) :
    residSq u k x = ⟪x, x⟫_ℝ - ∑ j ∈ Finset.range k, (⟪u j, x⟫_ℝ) ^ 2 := by
  have hP : ⟪x, trunc u k x⟫_ℝ = ∑ j ∈ Finset.range k, (⟪u j, x⟫_ℝ) ^ 2 := by
    simp only [trunc, inner_sum, inner_smul_right, pow_two]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [real_inner_comm]
  have hPP : ⟪trunc u k x, trunc u k x⟫_ℝ = ∑ j ∈ Finset.range k, (⟪u j, x⟫_ℝ) ^ 2 := by
    have := hu.inner_sum (fun j => ⟪u j, x⟫_ℝ) (fun j => ⟪u j, x⟫_ℝ) (Finset.range k)
    simpa [trunc, pow_two] using this
  have hPx : ⟪trunc u k x, x⟫_ℝ = ∑ j ∈ Finset.range k, (⟪u j, x⟫_ℝ) ^ 2 := by
    rw [real_inner_comm, hP]
  unfold residSq
  rw [inner_sub_left, inner_sub_right, inner_sub_right, hP, hPx, hPP]
  ring

/-- **Rank-k monotonicity**: the residual energy is non-increasing as `k` grows. No threshold
claim is made. -/
theorem residSq_antitone {u : ℕ → E} (hu : Orthonormal ℝ u) (k : ℕ) (x : E) :
    residSq u (k + 1) x ≤ residSq u k x := by
  rw [residSq_eq hu, residSq_eq hu, Finset.sum_range_succ]
  have : 0 ≤ (⟪u k, x⟫_ℝ) ^ 2 := sq_nonneg _
  linarith

/-- The squared norm is the real inner product of a vector with itself. -/
theorem norm_sq_eq_real_inner (y : E) : ‖y‖ ^ 2 = ⟪y, y⟫_ℝ := by
  rw [InnerProductSpace.norm_sq_eq_re_inner (𝕜 := ℝ)]
  simp

/-- The residual norm is non-increasing in `k`, as the square root of the residual energy. -/
theorem norm_resid_antitone {u : ℕ → E} (hu : Orthonormal ℝ u) (k : ℕ) (x : E) :
    ‖x - trunc u (k + 1) x‖ ≤ ‖x - trunc u k x‖ := by
  have h := residSq_antitone hu k x
  have h1 : ‖x - trunc u (k + 1) x‖ ^ 2 = residSq u (k + 1) x := by
    rw [residSq, norm_sq_eq_real_inner]
  have h2 : ‖x - trunc u k x‖ ^ 2 = residSq u k x := by
    rw [residSq, norm_sq_eq_real_inner]
  have hle : ‖x - trunc u (k + 1) x‖ ^ 2 ≤ ‖x - trunc u k x‖ ^ 2 := by
    rw [h1, h2]
    exact h
  have := Real.sqrt_le_sqrt hle
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at this

end Nous.Model.ResidualGate

#print axioms Nous.Model.ResidualGate.inner_secondMoment
#print axioms Nous.Model.ResidualGate.inner_secondMoment_nonneg
#print axioms Nous.Model.ResidualGate.inner_secondMoment_pos
#print axioms Nous.Model.ResidualGate.surjective_secondMoment
#print axioms Nous.Model.ResidualGate.residual_eq_zero_of_surjective
#print axioms Nous.Model.ResidualGate.residual_key_eq_zero_of_surjective
#print axioms Nous.Model.ResidualGate.same_residual_different_value
#print axioms Nous.Model.ResidualGate.residSq_eq
#print axioms Nous.Model.ResidualGate.residSq_antitone
#print axioms Nous.Model.ResidualGate.norm_resid_antitone
