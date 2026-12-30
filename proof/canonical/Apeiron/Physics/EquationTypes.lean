import Apeiron.Physics.Models.VanVleck.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Three types of second-order linear equation

@name Three types
@cite hadamard-1903
@cite courants-hilbert-1924
@grade proved

A second-order linear equation in two variables `u(x, t)` has principal part

```
   A·u_xx + 2B·u_xt + C·u_tt
```

and its type is set by the sign of the discriminant `σ = B² − A·C`:

```
      σ < 0                    σ = 0                    σ > 0
   ───────────              ───────────              ───────────
   elliptic                 parabolic                hyperbolic
   u_xx + k²u = 0           u_t = u_xx               u_tt = c²·u_xx
   no real characteristic   one characteristic       two characteristic
   direction                direction                directions
```

The dial is the one the σ-Trichotomy classifies: `σ < 0` is the complex face, `σ = 0` the dual
numbers, `σ > 0` the split-complex numbers, and the same sign decides the type of the equation.
This file states the classification at one point — the sign of `σ`, and the count of real roots of
the characteristic equation `A·r² + 2B·r + C = 0`. It proves the algebra of the classification, not
the solution theory of the three equations: the canonical `Physics.Models.VanVleck/` reports carry
the pointwise PDE residuals, and `Madelung`/`ClassicalWaves` the flows.

## Root

`Physics.Models.VanVleck.Basic` supplies the pointwise residual the three type reports score. This
file adds the classification itself.
-/

namespace Apeiron
namespace Physics

/-- The discriminant `σ = B² − A·C` of the principal part `A·u_xx + 2B·u_xt + C·u_tt`. -/
def discriminant (A B C : ℝ) : ℝ := B ^ 2 - A * C

/-- The characteristic equation `A·r² + 2B·r + C = 0` of the same principal part. -/
def characteristic (A B C r : ℝ) : Prop := A * r ^ 2 + 2 * B * r + C = 0

/-- **The classification.** `σ < 0` elliptic, `σ = 0` parabolic, `σ > 0` hyperbolic; exactly one
branch holds. -/
theorem type_of_sign (A B C : ℝ) :
    (discriminant A B C < 0 ∧ ¬ discriminant A B C = 0 ∧ ¬ 0 < discriminant A B C) ∨
    (discriminant A B C = 0 ∧ ¬ discriminant A B C < 0 ∧ ¬ 0 < discriminant A B C) ∨
    (0 < discriminant A B C ∧ ¬ discriminant A B C < 0 ∧ ¬ discriminant A B C = 0) := by
  rcases lt_trichotomy (discriminant A B C) 0 with h | h | h
  · exact Or.inl ⟨h, ne_of_lt h, not_lt.mpr h.le⟩
  · exact Or.inr (Or.inl ⟨h, by rw [h]; exact lt_irrefl 0, by rw [h]; exact lt_irrefl 0⟩)
  · exact Or.inr (Or.inr ⟨h, by rw [h]; exact lt_irrefl 0, ne_of_gt h⟩)

/-- Completing the square at `A ≠ 0`: `A r² + 2B r + C = A·(r + B/A)² + (A·C − B²)/A`. -/
theorem completed_square {A B C r : ℝ} (hA : A ≠ 0) :
    A * r ^ 2 + 2 * B * r + C = A * (r + B / A) ^ 2 + (A * C - B ^ 2) / A := by
  field_simp
  ring

/-- **Parabolic has one characteristic direction.** At `σ = 0` the characteristic equation is the
square `A·(r + B/A)² = 0`: the double root `−B/A`, one family of characteristics — the heat flow
`u_t = u_xx`, whose nilpotent direction is the degenerate face of the dial. -/
theorem parabolic_double_root {A B C : ℝ} (hA : A ≠ 0) (hσ : discriminant A B C = 0) :
    characteristic A B C (-B / A) ∧ ∀ r : ℝ, characteristic A B C r ↔ r = -B / A := by
  have hAC : A * C = B ^ 2 := by
    unfold discriminant at hσ
    linarith
  have key : ∀ r : ℝ, A * r ^ 2 + 2 * B * r + C = A * (r + B / A) ^ 2 := by
    intro r
    rw [completed_square hA]
    have hz : (A * C - B ^ 2) / A = 0 := by
      rw [hAC]; simp
    rw [hz, add_zero]
  refine ⟨by unfold characteristic; rw [key]; ring, fun r => ?_⟩
  unfold characteristic
  rw [key, mul_eq_zero, or_iff_right hA, sq_eq_zero_iff, add_eq_zero_iff_eq_neg]
  rfl

/-- **Hyperbolic's two roots.** At `σ > 0` the two real roots are `r = (−B ± √σ)/A`; on the wave
equation `u_tt = c²·u_xx` (`A = −c²`, `B = 0`, `C = 1`) they are the null wavelengths `r = ±1/c` of
`x ± c·t`. -/
theorem hyperbolic_two_roots {A B C : ℝ} (hA : A ≠ 0) (hσ : 0 < discriminant A B C) :
    characteristic A B C ((-B + Real.sqrt (discriminant A B C)) / A) ∧
    characteristic A B C ((-B - Real.sqrt (discriminant A B C)) / A) := by
  have hroot : ∀ s : ℝ, s ^ 2 = discriminant A B C →
      characteristic A B C ((-B + s) / A) := by
    intro s hs
    unfold characteristic
    rw [completed_square hA]
    rw [show A * ((-B + s) / A + B / A) ^ 2 + (A * C - B ^ 2) / A =
        A * (s / A) ^ 2 + (A * C - B ^ 2) / A by ring_nf]
    rw [show A * (s / A) ^ 2 = s ^ 2 / A by field_simp]
    rw [hs, show (B ^ 2 - A * C) / A + (A * C - B ^ 2) / A = 0 by field_simp; ring]
  constructor
  · exact hroot _ (Real.sq_sqrt hσ.le)
  · have hsq : (-Real.sqrt (discriminant A B C)) ^ 2 = discriminant A B C := by
      rw [neg_pow, Real.sq_sqrt hσ.le]; ring
    have := hroot (-Real.sqrt (discriminant A B C)) hsq
    rwa [show -B + -Real.sqrt (discriminant A B C) = -B - Real.sqrt (discriminant A B C) by ring] at this

/-- **Elliptic has no real characteristic direction.** At `σ < 0` the completed square is a sum
of two positive terms when `A > 0`, so no real `r` solves the characteristic equation: the elliptic
type (`u_xx + k²u = 0`) has no characteristic surface, the complex face of the dial. -/
theorem elliptic_no_real_root {A B C : ℝ} (hA : 0 < A) (hσ : discriminant A B C < 0) :
    ¬ ∃ r : ℝ, characteristic A B C r := by
  rintro ⟨r, hr⟩
  unfold characteristic at hr
  rw [completed_square (ne_of_gt hA)] at hr
  have hleft : 0 ≤ A * (r + B / A) ^ 2 := mul_nonneg hA.le (sq_nonneg _)
  have hright : 0 < (A * C - B ^ 2) / A := by
    apply div_pos _ hA
    unfold discriminant at hσ
    linarith
  nlinarith

end Physics
end Apeiron
