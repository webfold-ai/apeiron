/-
# Which face the fixed-key gated update belongs to

The gated DeltaNet head updates its state by the affine step `S ↦ α(I − β k kᵀ) S + β k vᵀ`
(`src/engine/mixer.rs`, `delta_head_step_ref`). Its linear part is `A = α(I − β k kᵀ)`, and this
module classifies that operator on the two-plane `span{k, u}` for a unit key `k` and a unit
`u ⊥ k`:

* `A k = α(1 − β) k` and `A u = α u`, and the cross terms vanish, so in the orthonormal basis
  `(k, u)` the restriction of `A` is the diagonal matrix `diag(α(1−β), α)`.
* its characteristic polynomial is `(x − a)² − σ` with `a = α(1 − β/2)` and `σ = (αβ/2)²`,
  written through `Nous.Model.SpectralTrichotomy.charpoly` rather than restated;
* therefore, for `0 ≤ β < 1` and `α > 0`: the face is hyperbolic exactly when `β ≠ 0`,
  parabolic exactly at `β = 0`, and elliptic never.

## Citation

The construction modelled is the summary field of *Semantic Gravity Fields*, arXiv 2612.17084v1,
sections 3.1 and 3.2. The update `A` is the linear part of the gated DeltaNet step of
`src/engine/mixer.rs`.

## Grade and evidence

Every statement carries grade `proved`: a Lean kernel check with no `sorry`, `admit`, `axiom`,
`opaque` or `set_option`, and each headline's axiom cone is
`{propext, Classical.choice, Quot.sound}` under `#print axioms`.

## Trust boundary

The statements are real-valued and about an arbitrary real inner-product space. They do not
reach `rustc`/LLVM, the kernel ABI, the fixed-point extraction (`Cell<i64>`) or any GPU target:
the face of the real linear part is a mathematical classification, not a measurement of the
executing kernel.

## Remark

The three faces classify the *state-update law* (the spectral type of `A`), not storage tiers:
a hyperbolic, parabolic or elliptic face says nothing about which tier or medium holds a state.
-/
import Nous.Model.SpectralTrichotomy
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic

set_option linter.apeiron.notation false
set_option linter.apeiron.citation false

open scoped BigOperators InnerProductSpace
open Matrix

namespace Nous.Model.FaceOfClass

open Nous.Model.SpectralTrichotomy

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable section

/-! ## The fixed-key update on `span{k, u}` -/

/-- The linear part of the gated step at a fixed key: `A x = α (x - β ⟪k, x⟫ k)`, i.e.
`α(I - β k kᵀ)`. -/
def fixedKeyUpdate (α β : ℝ) (k x : E) : E :=
  α • (x - β • (⟪k, x⟫_ℝ) • k)

/-- On its own key, `A` acts by `α(1 - β)`. -/
theorem update_self (α β : ℝ) {k : E} (hk : ⟪k, k⟫_ℝ = 1) :
    ⟪k, fixedKeyUpdate α β k k⟫_ℝ = α * (1 - β) := by
  simp only [fixedKeyUpdate, real_inner_smul_right, inner_sub_right, hk]
  ring

/-- On a unit vector orthogonal to the key, `A` acts by `α`. -/
theorem update_orth (α β : ℝ) {k u : E} (hu : ⟪k, u⟫_ℝ = 0) (huu : ⟪u, u⟫_ℝ = 1) :
    ⟪u, fixedKeyUpdate α β k u⟫_ℝ = α := by
  have huk : ⟪u, k⟫_ℝ = 0 := by rw [real_inner_comm, hu]
  simp only [fixedKeyUpdate, real_inner_smul_right, inner_sub_right, huk, huu]
  ring

/-- The `(k, u)` cross term `⟪k, A u⟫` vanishes. -/
theorem update_self_orth (α β : ℝ) {k u : E} (hk : ⟪k, k⟫_ℝ = 1) (hu : ⟪k, u⟫_ℝ = 0) :
    ⟪k, fixedKeyUpdate α β k u⟫_ℝ = 0 := by
  simp only [fixedKeyUpdate, real_inner_smul_right, inner_sub_right, hu, hk]
  ring

/-- The `(u, k)` cross term `⟪u, A k⟫` vanishes. -/
theorem update_orth_self (α β : ℝ) {k u : E} (hk : ⟪k, k⟫_ℝ = 1) (hu : ⟪k, u⟫_ℝ = 0) :
    ⟪u, fixedKeyUpdate α β k k⟫_ℝ = 0 := by
  have huk : ⟪u, k⟫_ℝ = 0 := by rw [real_inner_comm, hu]
  simp only [fixedKeyUpdate, real_inner_smul_right, inner_sub_right, huk, hk]
  ring

/-- The matrix of `A` in the orthonormal basis `(k, u)` of `span{k, u}`: entries are the
inner products of the images with the basis vectors. -/
def fixedKeyMatrix (α β : ℝ) (k u : E) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![⟪k, fixedKeyUpdate α β k k⟫_ℝ, ⟪k, fixedKeyUpdate α β k u⟫_ℝ;
     ⟪u, fixedKeyUpdate α β k k⟫_ℝ, ⟪u, fixedKeyUpdate α β k u⟫_ℝ]

/-- **The restriction is diagonal**: in the `(k, u)` basis the matrix is
`diag(α(1−β), α)`. Reading: the key direction is contracted or expanded by `α(1−β)`, the
orthogonal direction by `α`, with no mixing. -/
theorem fixedKeyMatrix_eq_diagonal (α β : ℝ) {k u : E}
    (hk : ⟪k, k⟫_ℝ = 1) (hu : ⟪k, u⟫_ℝ = 0) (huu : ⟪u, u⟫_ℝ = 1) :
    fixedKeyMatrix α β k u = !![α * (1 - β), 0; 0, α] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [fixedKeyMatrix]
  · exact update_self α β hk
  · exact update_self_orth α β hk hu
  · exact update_orth_self α β hk hu
  · exact update_orth α β hu huu

/-! ## The characteristic polynomial and its discriminant -/

/-- The scalar part `a = α(1 - β/2)` of the characteristic polynomial. -/
def spectralA (α β : ℝ) : ℝ := α * (1 - β / 2)

/-- The quadratic parameter `σ = (αβ/2)²` of the characteristic polynomial. -/
def spectralSigma (α β : ℝ) : ℝ := (α * β / 2) ^ 2

/-- **Characteristic polynomial**: `det (x I - A) = (x - a)² - σ`, stated through the corpus
`charpoly` of `R[x]/(x² - σ)`. -/
theorem fixedKey_charpoly (α β : ℝ) {k u : E}
    (hk : ⟪k, k⟫_ℝ = 1) (hu : ⟪k, u⟫_ℝ = 0) (huu : ⟪u, u⟫_ℝ = 1) (x : ℝ) :
    (x • (1 : Matrix (Fin 2) (Fin 2) ℝ) - fixedKeyMatrix α β k u).det
      = charpoly 1 (spectralA α β, α * β / 2) x := by
  rw [charpoly_eq]
  rw [fixedKeyMatrix_eq_diagonal α β hk hu huu]
  simp [spectralA, Matrix.det_fin_two]
  ring

/-- **Discriminant**: the discriminant of the characteristic polynomial is `4σ`, reusing the
corpus discriminant identity. -/
theorem fixedKey_discriminant (α β : ℝ) :
    (2 * spectralA α β) ^ 2 - 4 * (spectralA α β ^ 2 - spectralSigma α β)
      = 4 * spectralSigma α β := by
  simpa [spectralA, spectralSigma] using
    charpoly_discriminant (σ := 1) (w := (spectralA α β, α * β / 2))

/-! ## The face -/

/-- The three spectral faces of a quadratic `(x - a)² - σ`. -/
inductive Face
  | hyperbolic
  | parabolic
  | elliptic
  deriving DecidableEq

/-- The face of a quadratic from the sign of its quadratic parameter `σ`: positive is
hyperbolic, zero is parabolic, negative is elliptic. -/
def faceOf (σ : ℝ) : Face :=
  if 0 < σ then .hyperbolic else if σ = 0 then .parabolic else .elliptic

/-- **The face of the fixed-key update**: for `α > 0` the update is hyperbolic for `β ≠ 0` and
parabolic at `β = 0`. -/
theorem faceOf_spectralSigma (α β : ℝ) (hα : 0 < α) :
    faceOf (spectralSigma α β) = if β = 0 then .parabolic else .hyperbolic := by
  unfold faceOf spectralSigma
  have hα0 : α ≠ 0 := hα.ne'
  by_cases hβ : β = 0
  · simp [hβ]
  · have hpos : 0 < (α * β / 2) ^ 2 := by
      exact sq_pos_of_ne_zero (div_ne_zero (mul_ne_zero hα0 hβ) (by norm_num))
    simp [hβ, hpos]

/-- **Hyperbolic exactly off `β = 0`.** -/
theorem faceOf_spectralSigma_hyperbolic_iff (α β : ℝ) (hα : 0 < α) :
    faceOf (spectralSigma α β) = .hyperbolic ↔ β ≠ 0 := by
  rw [faceOf_spectralSigma α β hα]
  by_cases hβ : β = 0 <;> simp [hβ]

/-- **Parabolic exactly at `β = 0`.** -/
theorem faceOf_spectralSigma_parabolic_iff (α β : ℝ) (hα : 0 < α) :
    faceOf (spectralSigma α β) = .parabolic ↔ β = 0 := by
  rw [faceOf_spectralSigma α β hα]
  by_cases hβ : β = 0 <;> simp [hβ]

/-- **Elliptic never**: `σ = (αβ/2)²` is a square, so the elliptic face is unreachable. -/
theorem faceOf_spectralSigma_elliptic_iff (α β : ℝ) :
    faceOf (spectralSigma α β) = .elliptic ↔ False := by
  unfold faceOf spectralSigma
  split_ifs with h1 h2
  · simp
  · simp
  · exfalso
    have hσ : (α * β / 2) ^ 2 = 0 := by nlinarith [sq_nonneg (α * β / 2)]
    exact absurd hσ h2

end

end Nous.Model.FaceOfClass

#print axioms Nous.Model.FaceOfClass.update_self
#print axioms Nous.Model.FaceOfClass.update_orth
#print axioms Nous.Model.FaceOfClass.fixedKeyMatrix_eq_diagonal
#print axioms Nous.Model.FaceOfClass.fixedKey_charpoly
#print axioms Nous.Model.FaceOfClass.fixedKey_discriminant
#print axioms Nous.Model.FaceOfClass.faceOf_spectralSigma
#print axioms Nous.Model.FaceOfClass.faceOf_spectralSigma_hyperbolic_iff
#print axioms Nous.Model.FaceOfClass.faceOf_spectralSigma_parabolic_iff
#print axioms Nous.Model.FaceOfClass.faceOf_spectralSigma_elliptic_iff
