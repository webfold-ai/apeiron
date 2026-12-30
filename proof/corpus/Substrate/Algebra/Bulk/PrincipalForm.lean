import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Substrate.Algebra.Bulk.AbstractBulkDifferential

/-!
# The principal part of a linear second-order operator
@name One operator, three types
@child A second-order linear operator in space and time is described — near a point, as far as its type goes — by three coefficients. One number built from them says whether it behaves like a steady balance, a flow of heat, or travelling waves. This file states that number and the map the operator puts on a probe.
@scientist The principal part `A·u_xx + 2·B·u_xt + C·u_tt` is a quadratic form in the probe. Its symbol is `A·t² + 2·B·t·s + C·s²`, its discriminant is `σ = B² − A·C`, and the derivative of the symbol in the probe shatters the one quadratic into two terms — the same two-term split `AbstractBulkDifferential` proves for any derivation.
@engineer `PrincipalForm` packages `A, B, C : ℝ → ℝ`, the coefficients of the principal part. `state t q` is the symbol at the probe `(t, q.2)` with the coefficients frozen at `q.1`; `discriminant` is `B² − A·C`; `state_differential` is the probe derivative of the symbol; `stationary_phase` names the probe on which it stops changing.

A second-order linear equation in one space and one time variable `u(x, t)` has principal part

```
   A·u_xx + 2·B·u_xt + C·u_tt
```

Its symbol — the multiplier that carries the operator's whole type — is the quadratic in the probe

```
   symbol(q) = A·q₁² + 2·B·q₁·q₂ + C·q₂²
```

and its discriminant `σ = B² − A·C = −det` is the number Hadamard's classification reads:

```
   σ < 0    elliptic      u_xx + k²u = 0
   σ = 0    parabolic     u_t = u_xx
   σ > 0    hyperbolic    u_tt = c²·u_xx
```

The sign is the σ-Trichotomy's (`Apeiron.Trichotomy.Basic`); `Apeiron.Physics.EquationTypes`
classifies the principal part with that dial. This file states the operator and the two facts the
symbol carries in real analysis:

```
   state_differential     d/dt of the symbol = 2·(A·t + B·s)
   stationary_phase       the probe on which that derivative is zero: A·t + B·s = 0
```

The derivative splits the single quadratic into two terms — the operator's action on the two probe
components — which is the same two-term form `AbstractBulkDifferential` proves for any derivation.
This file is its concrete real-analysis realisation.

## Structure

* **Part I — The operator.** `PrincipalForm` packages the three coefficient functions
  `A`, `B` and `C`. `symbolAt` is the symbol; `discriminant` is `B² − A·C`.

* **Part II — The symbol differential.** `d/dt` of the symbol, with the coefficients frozen at the
  parameter point.

* **Part III — Stationary phase.** The probe on which the symbol stops changing.

* **Part IV — Transcription.** `composeB` and `composeU` carry one operator's symbol into another
  operator's coefficient. The composed symbol is no longer the principal part of a second-order
  equation; these are the transcribes the tower's levels use (`BulkTower.flatten`).

## What is proved here, and what is read onto the world

* **Proved (Mathlib):** `state_differential` — the probe derivative of the symbol is the two-term
  form `2·(A·t + B·s)`, closed by `HasDerivAt` on the frozen quadratic.
* **Proved (native):** `stationary_phase` and `stationary_phase_log_form` — the probe on which that
  derivative vanishes; `composeB_symbol` and `composeU_symbol` — the transcribed symbol.
* **Anchor:** that the two terms of the symbol differential are "the boundary's 1-form" and "the
  drag's 1-form", crystallising as the per-candidate amplitude `Ψ · φ`. No statement in this file
  mentions a candidate, an amplitude or a filter, and the coefficient names `B` and `U` the
  substrate used are gone: the operator's coefficients are `A`, `B`, `C`.
* **Anchor:** that this form *is* the generative operator of the substrate. What is proved here is
  the symbol calculus of one second-order principal part — no equation, no solution theory, no
  reduction of an operator to its symbol. The forcing results are elsewhere and are about the
  `BulkAlgebra` signature (`BulkInevitability.inevitability`, `FreeBulkAlgebra.bulkTower_is_free`).

-/

noncomputable section

namespace Sanguine

-- ═══════════════════════════════════════════════════════════════════════════
-- PART I: THE OPERATOR
-- ═══════════════════════════════════════════════════════════════════════════

/-- The principal part `A·u_xx + 2·B·u_xt + C·u_tt` of a linear second-order differential
    operator, as three coefficient functions.

    This is a **form, not an equation**: it holds no `u`, no right-hand side and no equality. It
    carries the coefficients the symbol reads. A differential equation is this form applied to a
    function and set equal to something; no statement in this file does that, and the reading of
    `state_differential` onto a solution is the interpretation in the header, not a theorem.

    * `A : ℝ → ℝ` — the `u_xx` coefficient.
    * `B : ℝ → ℝ` — half the mixed coefficient (the `u_xt` coefficient divided by two).
    * `C : ℝ → ℝ` — the `u_tt` coefficient.

    The symbol is `A·q₁² + 2·B·q₁·q₂ + C·q₂²` (`symbolAt`) and the discriminant is `B² − A·C`
    (`discriminant`); the sign of the discriminant is the type of the form
    (`Physics/EquationTypes.lean`, which classifies the same principal part). -/
structure PrincipalForm where
  A : ℝ → ℝ
  B : ℝ → ℝ
  C : ℝ → ℝ

namespace PrincipalForm

/-- The symbol of the principal part on the probe `q = (q₁, q₂)`:
    `A·q₁² + 2·B·q₁·q₂ + C·q₂²`, coefficients read at the parameter point `q.1`. -/
def symbolAt (e : PrincipalForm) (q : ℝ × ℝ) : ℝ :=
  e.A q.1 * q.1 ^ 2 + 2 * e.B q.1 * q.1 * q.2 + e.C q.1 * q.2 ^ 2

/-- The symbol as a quadratic in the probe `(t, q.2)`, with the coefficients frozen at the parameter
    point `q.1`. This is the form the probe derivative is stated on, and the form the tower carries. -/
abbrev state (e : PrincipalForm) (t : ℝ) (q : ℝ × ℝ) : ℝ :=
  e.A q.1 * t ^ 2 + 2 * e.B q.1 * t * q.2 + e.C q.1 * q.2 ^ 2

/-- The symbol as a function of the probe's first component, `t ↦ state e t q`. -/
def stateFun (e : PrincipalForm) (q : ℝ × ℝ) : ℝ → ℝ :=
  fun t => e.state t q

@[simp] theorem stateFun_apply (e : PrincipalForm) (q : ℝ × ℝ) (t : ℝ) :
    e.stateFun q t = e.state t q := rfl

/-- The symbol on the diagonal probe `(x, x)`: the principal part read against one parameter point.
    This is the reading the tower's `BulkAlgebra` state uses. -/
def diagonal (e : PrincipalForm) (x : ℝ) : ℝ :=
  e.A x * x ^ 2 + 2 * e.B x * x * x + e.C x * x ^ 2

/-- The diagonal reading is the symbol at the diagonal probe. -/
theorem diagonal_eq_state (e : PrincipalForm) (x : ℝ) : e.diagonal x = e.state x (x, x) := by
  simp only [diagonal, state]

/-- The discriminant `σ = B² − A·C` of the principal part at the parameter point `p`. Its sign is
    the equation's type: negative elliptic, zero parabolic, positive hyperbolic. -/
def discriminant (e : PrincipalForm) (p : ℝ) : ℝ :=
  (e.B p) ^ 2 - e.A p * e.C p

-- ═══════════════════════════════════════════════════════════════════════════
-- PART II: THE SYMBOL DIFFERENTIAL
-- ═══════════════════════════════════════════════════════════════════════════

/-- **The symbol differential, constant coefficients.** Differentiating `a·t² + 2·b·t·s + c·s²`
    in the probe's first component at `t` gives `2·(a·t + b·s)`. -/
theorem frozen_differential (a b c t s : ℝ) :
    deriv (fun y : ℝ => a * y ^ 2 + 2 * b * y * s + c * s ^ 2) t = 2 * (a * t + b * s) := by
  have h2 : HasDerivAt (fun y : ℝ => 2 * (b * s) * y) (2 * (b * s)) t := by
    simpa using (hasDerivAt_id (𝕜 := ℝ) t).const_mul (2 * (b * s))
  have h1 : HasDerivAt (fun y : ℝ => a * y ^ 2) (a * (2 * t)) t := by
    simpa using ((hasDerivAt_id (𝕜 := ℝ) t).pow 2).const_mul a
  have h3 : HasDerivAt (fun _ : ℝ => c * s ^ 2) 0 t := hasDerivAt_const t _
  have hsum : HasDerivAt (fun y : ℝ => a * y ^ 2 + 2 * (b * s) * y + c * s ^ 2)
      (a * (2 * t) + 2 * (b * s) + 0) t := (h1.add h2).add h3
  have hderiv := hsum.deriv
  have hfun : (fun y : ℝ => a * y ^ 2 + 2 * b * y * s + c * s ^ 2) =
      fun y : ℝ => a * y ^ 2 + 2 * (b * s) * y + c * s ^ 2 := by
    funext y; ring
  rw [hfun, hderiv]
  ring

/-- **The symbol differential.** The probe derivative of the symbol is the two-term form
    `2·(A·t + B·s)`: the single quadratic shatters into the operator's action on the two probe
    components — the real-analysis shadow of `AbstractBulkDifferential`'s quotient rule.

    The coefficients are read at the parameter point `q.1`, so the derivative is the derivative of a
    quadratic in the probe with frozen coefficients. The differential at `t = q.1` is
    `frozen_differential` with `(A q.1, B q.1, C q.1)`. -/
theorem state_differential (e : PrincipalForm) (t : ℝ) (q : ℝ × ℝ) :
    deriv (e.stateFun q) t = 2 * (e.A q.1 * t + e.B q.1 * q.2) := by
  have hfun : e.stateFun q =
      fun y : ℝ => e.A q.1 * y ^ 2 + 2 * e.B q.1 * y * q.2 + e.C q.1 * q.2 ^ 2 := by
    funext y
    simp only [stateFun_apply, state]
  rw [hfun]
  exact frozen_differential (e.A q.1) (e.B q.1) (e.C q.1) t q.2

-- ═══════════════════════════════════════════════════════════════════════════
-- PART III: STATIONARY PHASE
-- ═══════════════════════════════════════════════════════════════════════════

/-- **Stationary phase.** The probe on which the symbol stops changing is the one where the
    operator's own action vanishes — `A·t + B·s = 0`. With `A ≠ 0` that probe is `t = −B·s / A`:
    one family of directions, the characteristic of the principal part. -/
theorem stationary_phase (e : PrincipalForm) (t : ℝ) (q : ℝ × ℝ) :
    deriv (e.stateFun q) t = 0 ↔ e.A q.1 * t + e.B q.1 * q.2 = 0 := by
  rw [state_differential]
  constructor
  · intro h; linarith
  · intro h; rw [h]; ring

/-- **Stationary phase in log form.** With `A ≠ 0` and `s ≠ 0`, the stationary probe satisfies
    `t / s = −B / A`. -/
theorem stationary_phase_log_form (e : PrincipalForm) {t : ℝ} {q : ℝ × ℝ}
    (hA : e.A q.1 ≠ 0) (hsnz : q.2 ≠ 0) :
    deriv (e.stateFun q) t = 0 ↔ t / q.2 = -(e.B q.1) / (e.A q.1) := by
  rw [stationary_phase]
  constructor
  · intro h
    field_simp
    linarith
  · intro h
    rw [eq_comm] at h
    field_simp at h
    linarith

-- ═══════════════════════════════════════════════════════════════════════════
-- PART IV: TRANSCRIPTION INTO AN OUTER OPERATOR'S COEFFICIENT
-- ═══════════════════════════════════════════════════════════════════════════

/-- Compose two operators by carrying the inner operator's diagonal symbol into the outer one's `C`
    slot: the inner symbol becomes the `u_tt` coefficient, `A` and `B` are the outer operator's. -/
def composeB (inner : PrincipalForm) (A_outer B_outer : ℝ → ℝ) : PrincipalForm :=
  { A := A_outer, B := B_outer, C := inner.diagonal }

/-- The mirror composition: the inner symbol becomes the outer `A` coefficient. -/
def composeU (inner : PrincipalForm) (B_outer C_outer : ℝ → ℝ) : PrincipalForm :=
  { A := inner.diagonal, B := B_outer, C := C_outer }

/-- **The transcribed symbol.** The `C` slot is the inner diagonal symbol, so the composed symbol is
    the outer quadratic with a quadratic coefficient. -/
theorem composeB_symbol (inner : PrincipalForm) (A_outer B_outer : ℝ → ℝ) (q : ℝ × ℝ) :
    (inner.composeB A_outer B_outer).symbolAt q =
      A_outer q.1 * q.1 ^ 2 + 2 * B_outer q.1 * q.1 * q.2 + inner.diagonal q.1 * q.2 ^ 2 :=
  rfl

/-- The mirror transcription. -/
theorem composeU_symbol (inner : PrincipalForm) (B_outer C_outer : ℝ → ℝ) (q : ℝ × ℝ) :
    (composeU inner B_outer C_outer).symbolAt q =
      inner.diagonal q.1 * q.1 ^ 2 + 2 * B_outer q.1 * q.1 * q.2 + C_outer q.1 * q.2 ^ 2 :=
  rfl

end PrincipalForm
end Sanguine
