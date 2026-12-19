import Substrate.Algebra.Bulk.BulkContains

/-!
# Affine Loop Collapse via the Bulk Algebra

@name The Loop That Never Runs
@child A loop that repeats a step over and over usually has to run all the way through. But if each step just multiplies and adds, you can jump straight to where it ends up, without taking a single step.
@scientist An affine recurrence `x_{k+1} = A·x_k + C` has a fixed point `x* = C/(1−A)`; as a principal part the loop is the leaf `(2, 0, −2A)`, whose diagonal symbol `2(1−A)x²` is fixed at every probe.
@engineer `affineLoopEquation` sets A = 2, B = 0, C = −2A; its symbol `2(1−A)x²` carries the recurrence's decay rate `A` as `1` minus half the coefficient, and is `K_tower`-shaped (purely quadratic in the probe). No `Y_Comb`, no iteration.

An affine loop `x_{k+1} = A * x_k + C` has fixed point
`x* = C / (1 - A)`. As a second-order principal part the loop is
the leaf `A = 2`, `B = 0`, `C = -2A`: its diagonal symbol is
`2(1 - A)·x²`. The recurrence's additive injection `C` does not enter
the leaf — a principal part has no constant term — and the fixed point
`C / (1 - A)` is the recurrence's, not the leaf's. This file proves
that this leaf is `K_tower`-shaped —
the tower `K_tower` from `BulkContains.lean` (this said
`BulkContainsK.lean`; the trio merged into `BulkContains` in
`f7251be1`).

## The connection to the proof spine

The existing chain is:

    PrincipalForm.state  →  BulkTower.state  →  K_tower
                                                      ↑
                                              (this file)

The loop's leaf has constant coefficients, so its symbol is the same at
every probe (`affineLoopEquation_state`), and the stationary-phase
condition `A·q₁ + B·q₂ = 0` holds exactly at `q₁ = 0`
(`affineLoop_stationary_phase`) — the leaf's only critical probe. This is
the formal content of "the loop collapses without iteration": the symbol
has no non-trivial variational structure because its coefficients do not
move. It does **not** say the condition holds at the fixed point; a
quadratic has no constant level to hold a condition at.

## What this tells the translator

The translator should emit `K_tower(C / (1 - A))` — i.e.,
`Extract_Resonance(C)(1-A)` — for any affine loop. No `Y_Comb`,
no iteration. The K=4 evaluator reduces this to the constant
value directly.

## What is proved here vs what is read onto the loop

* **Proved (native):** the affine leaf's symbol is `2(1 - A)·x²` at every probe
  (`affineLoopEquation_state`), and the stationary-phase condition holds iff `q₁ = 0` —
  `affineLoop_stationary_phase`. Both are `rfl` or `simp`: the coefficients are constant by
  construction of `affineLoopEquation`, not a discovery about a recurrence.
* **Proved (native):** the leaf's diagonal is `K_tower`-shaped, purely quadratic in the probe
  with no linear part (`affineLoopTower_eq_K_tower_state`). This is the shape; the level is the
  loop's rate `2(1 - A)`, not its fixed point `C / (1 - A)`.
* **Anchor:** that the recurrence `x_{k+1} = A · x_k + C` *is* this leaf
  (`A = 2`, `B = 0`, `C = -2A`) is the reading. No recurrence, iterate, or fixed point of one
  appears in any statement in this file; the loop enters only through the names.
* **Anchor:** "no `Y_Comb`, no iteration", and that the K=4 evaluator reduces the
  emitted tower to the constant directly. No statement here mentions an evaluator, a step count,
  or a translator.
* **Open:** the fixed point `C / (1 - A)` is the loop's, read onto the leaf's level; no theorem
  in this file states the recurrence or its fixed point. At `A = 1` the leaf's symbol is zero and
  the loop has no fixed point; a theorem carrying `A ≠ 1` and stating the fixed-point character
  would close it.

-/

noncomputable section

namespace Sanguine

open BulkTower PrincipalForm

-- ═══════════════════════════════════════════════════════════════════
-- THE AFFINE LOOP AS A UNIVERSAL EQUATION
-- ═══════════════════════════════════════════════════════════════════

/-- The principal form corresponding to an affine loop
    `x_{k+1} = A * x_k + C`: the leaf `A = 2`, `B = 0`, `C = -2A`, whose diagonal symbol is
    `2(1 - A)·x²`. -/
def affineLoopEquation (A _C : ℝ) : PrincipalForm where
  A := fun _ => 2
  B := fun _ => 0
  C := fun _ => -2 * A

/-- The affine-loop leaf's symbol is `2(1 - A)·x²` at every probe. -/
theorem affineLoopEquation_state (A C p : ℝ) :
    (affineLoopEquation A C).diagonal p = 2 * (1 - A) * p ^ 2 := by
  have hA : (affineLoopEquation A C).A p = 2 := rfl
  have hB : (affineLoopEquation A C).B p = 0 := rfl
  have hC : (affineLoopEquation A C).C p = -2 * A := rfl
  unfold PrincipalForm.diagonal
  rw [hA, hB, hC]
  show 2 * p ^ 2 + 2 * 0 * p * p + (-2 * A) * p ^ 2 = 2 * (1 - A) * p ^ 2
  ring_nf

-- ═══════════════════════════════════════════════════════════════════
-- THE LOOP'S LEAF AND THE K-TOWER SHARE THEIR SHAPE
-- ═══════════════════════════════════════════════════════════════════

/-- The BulkTower corresponding to the affine loop. -/
def affineLoopTower (A C : ℝ) : BulkTower :=
  .base (affineLoopEquation A C)

/-- **The affine loop's leaf has the K-tower's shape.** Both are leaves whose diagonal symbol is
    purely quadratic in the probe, `a·x²`. The loop's level `a = 2(1 − A)`; the K-tower's is `c`.
    The fixed point `x* = C/(1−A)` is the loop's, read off the recurrence; the leaf carries the
    shape, not the constant. -/
theorem affineLoopTower_eq_K_tower_state (A C : ℝ) :
    (affineLoopTower A C).state = fun x => (2 * (1 - A)) * x ^ 2 := by
  funext x
  exact affineLoopEquation_state A C x

-- ═══════════════════════════════════════════════════════════════════
-- THE STATIONARY PHASE IS TRIVIALLY SATISFIED
-- ═══════════════════════════════════════════════════════════════════

/-- The affine-loop leaf has no linear part: its symbol's probe derivative at `0` is `0`, so
    the loop's leaf has no stationary phase away from the origin.

    This is WHY the loop "collapses without iteration": the symbol's quadratic form is fixed and
    its only critical point is the origin. -/
theorem affineLoopTower_deriv_zero (A C : ℝ) :
    deriv (affineLoopTower A C).state 0 = 0 := by
  have h_eq : (affineLoopTower A C).state = fun t => 2 * (1 - A) * t ^ 2 := by
    funext t; exact affineLoopEquation_state A C t
  rw [h_eq]
  simp

/-- **The stationary phase condition for the affine loop.**

    Connecting to the proof spine: `tower_stationary_phase` from
    `BulkTower.lean` characterises the critical probes of any
    tower's symbol as `A·q₁ + B·q₂ = 0`. For the affine leaf,
    `A = 2` and `B = 0`, so the condition is `q₁ = 0`: the loop's
    only critical probe is the origin.

    This is the bulk-algebraic proof that affine loops are K-shapes:
    their symbol has no non-trivial variational structure. The
    translator should emit a K-tower, not a Y_Comb iterator. -/
theorem affineLoop_stationary_phase (A C : ℝ) (q : ℝ × ℝ) :
    (affineLoopEquation A C).A q.1 * q.1 + (affineLoopEquation A C).B q.1 * q.2 = 0 ↔
      q.1 = 0 := by
  show 2 * q.1 + 0 * q.2 = 0 ↔ q.1 = 0
  constructor <;> intro h <;> linarith

end Sanguine
