import Substrate.Algebra.Bulk.PrincipalForm
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# BulkTower: multi-level transcription of the principal part
@name The symbol, carried up a level
@child One operator's symbol is a quadratic. Feed that quadratic into the next operator's coefficient and you have a level above — and again. At each level there is one choice: which diagonal slot the level below lands in.
@scientist A tower is a second-order principal part whose coefficient is the level below's symbol. The transcription `stepB` puts the level below in the `u_tt` slot and `stepU` puts it in the `u_xx` slot; the two counts are complementary, and their fraction is the tower's Organisation.
@engineer `BulkTower` inductive (`base`, `stepB`, `stepU`); `symbol` the cumulative top-level symbol; `depth` / `stepU_count` / `stepB_count` the structural counters; `organization` their ratio. `flatten` projects a tower to one `PrincipalForm`; `symbol_eq_flatten_symbol` is `rfl` at each constructor, which carries every `PrincipalForm` theorem to the tower.

A second-order principal part is one quadratic in the probe. Read at a point it is three numbers,
`(A, B, C)`; the symbol is `A·q₁² + 2·B·q₁·q₂ + C·q₂²`, and its discriminant `B² − A·C` is the
type. A tower is that operator with the level below's symbol in one of the two diagonal slots:

```
   stepB prev A_outer B_outer   C := prev.symbol       the level below is the u_tt coefficient
   stepU prev B_outer C_outer   A := prev.symbol       the level below is the u_xx coefficient
```

and `base e` is the leaf operator itself. The choice at each level — which diagonal slot the level
below lands in — is the tower's one structural degree of freedom. It gives *Organisation*: the
fraction of the tower's transitions that put the level below in the `u_xx` slot (`stepU`) against
those that put it in the `u_tt` slot (`stepB`).

Organisation is not a separate axiom. It is a counting measure on the inductive structure.

## Contents

* `BulkTower`: inductive structure (`base`, `stepB`, `stepU`).
* `symbol`: the cumulative symbol at the tower's top level.
* `state`: the cumulative symbol on the diagonal probe `(x, x)` — the `BulkAlgebra` reading.
* `depth`, `stepU_count`, `stepB_count`: structural counters.
* `total_steps_eq_depth`: the two counters sum to depth (consistency).
* `organization`: derived measure (`stepU_count / depth`).
* `organization_in_unit_interval`: organisation lies in `[0, 1]`.
* `flatten`: project a tower to an equivalent `PrincipalForm`.
* `symbol_eq_flatten_symbol`: tower symbol and flattened symbol agree.
* `tower_state_differential`: the symbol differential holds at the top level of any tower.
* `tower_stationary_phase`: the probes where the tower's symbol has zero probe-derivative,
  read on the flattened operator's coefficients.

## What is proved here, and what "at every level" means

* **Proved (native):** the structural facts — `total_steps_eq_depth` (induction + `omega`),
  `organization_nonneg`, `organization_le_one`, `organization_in_unit_interval`, and
  `symbol_eq_flatten_symbol` (`rfl` at each constructor). `organization` is `stepU_count / depth`
  with `0` at depth `0`, and the unit-interval bound is exactly `stepU_count ≤ depth`.
* **Proved (riding):** `tower_state_differential` is `PrincipalForm.state_differential` at
  the flattened operator's coefficients, and `tower_stationary_phase` reads that derivative's
  zero set. The calculus is `PrincipalForm`'s; this file supplies the identification.
* **Anchor:** that `organization` measures "delegating to substrate versus re-managing as goal".
  That reading is not proved here and no file in this tree proves it; as proved, `organization` is a
  syntactic count of `stepU` constructors over depth.
* **Anchor:** that the tower *is* the recursive structure of the substrate's state. As proved here
  it is the transcription of one second-order symbol into another's coefficient.

-/

noncomputable section

namespace Sanguine

open PrincipalForm

/-- The recursive tower of second-order principal parts.

    * `base e`: a leaf — a single operator at the bottom.
    * `stepB prev A_outer B_outer`: the level below's symbol becomes the new `u_tt` coefficient.
    * `stepU prev B_outer C_outer`: the level below's symbol becomes the new `u_xx` coefficient. -/
inductive BulkTower : Type where
  | base (e : PrincipalForm) : BulkTower
  | stepB (prev : BulkTower) (A_outer B_outer : ℝ → ℝ) : BulkTower
  | stepU (prev : BulkTower) (B_outer C_outer : ℝ → ℝ) : BulkTower

namespace BulkTower

/-- The depth of the tower: number of compositions above the base. -/
def depth : BulkTower → ℕ
  | base _ => 0
  | stepB prev _ _ => prev.depth + 1
  | stepU prev _ _ => prev.depth + 1

/-- Count of `stepU` transitions (the level below lands in the `u_xx` slot). -/
def stepU_count : BulkTower → ℕ
  | base _ => 0
  | stepB prev _ _ => prev.stepU_count
  | stepU prev _ _ => prev.stepU_count + 1

/-- Count of `stepB` transitions (the level below lands in the `u_tt` slot). -/
def stepB_count : BulkTower → ℕ
  | base _ => 0
  | stepB prev _ _ => prev.stepB_count + 1
  | stepU prev _ _ => prev.stepB_count

/-- **Consistency: the two transition counters sum to depth.** Every transition either puts the
    level below in one diagonal slot or the other, so their counts partition the depth. -/
theorem total_steps_eq_depth (t : BulkTower) :
    t.stepU_count + t.stepB_count = t.depth := by
  induction t with
  | base e => simp [stepU_count, stepB_count, depth]
  | stepB prev A_outer B_outer ih =>
      simp [stepU_count, stepB_count, depth]; omega
  | stepU prev B_outer C_outer ih =>
      simp [stepU_count, stepB_count, depth]; omega

/-- **Organisation as a derived measure.** The fraction of transitions in the tower that put the
    level below in the `u_xx` slot rather than the `u_tt` slot.

    Caveat: as defined here, `organization` is a syntactic counting measure on the tower's
    constructor pattern. No file in this tree relates it to defect stability, a Φ maximum or
    scale-invariance survival; those readings are not established anywhere in this repository.

    Convention: at depth 0 (no transitions), Organisation is 0. -/
def organization (t : BulkTower) : ℝ :=
  if t.depth = 0 then 0 else (t.stepU_count : ℝ) / (t.depth : ℝ)

/-- Organisation is non-negative. -/
theorem organization_nonneg (t : BulkTower) : 0 ≤ t.organization := by
  unfold organization
  split_ifs with h
  · rfl
  · positivity

/-- Organisation is at most 1. -/
theorem organization_le_one (t : BulkTower) : t.organization ≤ 1 := by
  unfold organization
  split_ifs with h
  · norm_num
  · have hd_pos : (t.depth : ℝ) > 0 := by
      have : t.depth > 0 := Nat.pos_of_ne_zero h
      exact_mod_cast this
    rw [div_le_one hd_pos]
    have h_le : t.stepU_count ≤ t.depth := by
      have := total_steps_eq_depth t; omega
    exact_mod_cast h_le

/-- Organisation lies in the unit interval. -/
theorem organization_in_unit_interval (t : BulkTower) :
    0 ≤ t.organization ∧ t.organization ≤ 1 :=
  ⟨organization_nonneg t, organization_le_one t⟩

/-- **One-level projection to an equivalent operator.** Each tower projects to a
    `PrincipalForm` whose symbol agrees with the tower's symbol pointwise. This is one level —
    the current transition's operator — not a fully recursive collapse to base primitives. -/
def flatten : BulkTower → PrincipalForm
  | base e => e
  | stepB prev A_outer B_outer => prev.flatten.composeB A_outer B_outer
  | stepU prev B_outer C_outer => prev.flatten.composeU B_outer C_outer

/-- The cumulative symbol of a tower on the probe `q`: the flattened operator's symbol, with the
    coefficients frozen at `q.1`. The first component is the free variable, so this is the function
    the probe derivative differentiates. -/
def symbol (t : BulkTower) (q : ℝ × ℝ) : ℝ → ℝ := t.flatten.stateFun q

/-- The cumulative symbol on the diagonal probe `(x, x)`. This is the single-argument reading the
    `BulkAlgebra` signature uses. -/
def state (t : BulkTower) (x : ℝ) : ℝ := t.symbol (x, x) x

/-- **Symbol consistency.** The tower's symbol agrees with its flattened operator's symbol by
    definition: each constructor is set up to make this hold. -/
theorem symbol_eq_flatten_symbol (t : BulkTower) (q : ℝ × ℝ) :
    t.symbol q = t.flatten.stateFun q := rfl

/-- **Top-level symbol differential for any tower.** The tower's symbol is the flattened operator's
    frozen-coefficient symbol, so `PrincipalForm.state_differential` holds of it with no
    hypothesis on the coefficients: the derivative is in the probe. -/
theorem tower_state_differential (t : BulkTower) (u : ℝ) (q : ℝ × ℝ) :
    deriv (t.symbol q) u = 2 * (t.flatten.A q.1 * u + t.flatten.B q.1 * q.2) :=
  PrincipalForm.state_differential t.flatten u q

/-- **Stationary phase at every level.** The probes on which any tower's symbol stops changing are
    the ones on which `A·q₁ + B·q₂ = 0`, read on the flattened operator's coefficients. This is
    the zero set of the probe derivative, not a statement about the discriminant's sign. -/
theorem tower_stationary_phase (t : BulkTower) (u : ℝ) (q : ℝ × ℝ) :
    deriv (t.symbol q) u = 0 ↔ t.flatten.A q.1 * u + t.flatten.B q.1 * q.2 = 0 := by
  rw [tower_state_differential]
  constructor <;> intro h <;> linarith

-- ═══════════════════════════════════════════════════════════════════════════
-- SIDE CONDITIONS
-- ═══════════════════════════════════════════════════════════════════════════

/-- Per-level side conditions, read on the leaf operator's coefficients, one clause per
    constructor, checked down to the base. The outer coefficients a `stepB`/`stepU` carries are
    not part of this predicate: the transcription does not differentiate them.

    * `base e`: `e.A`, `e.B`, `e.C` differentiable at `q.1` and `e.A q.1 ≠ 0`.
    * `stepB prev _ _`: the conditions for `prev`.
    * `stepU prev _ _`: the conditions for `prev`. -/
def AllDifferentiable : BulkTower → (ℝ × ℝ) → Prop
  | base e, q =>
      DifferentiableAt ℝ e.A q.1 ∧ DifferentiableAt ℝ e.B q.1 ∧
        DifferentiableAt ℝ e.C q.1 ∧ e.A q.1 ≠ 0
  | stepB prev _ _, q => AllDifferentiable prev q
  | stepU prev _ _, q => AllDifferentiable prev q

/-- Leaf-level nonvanishing: the leaf operator's three coefficients are nonzero at `q.1`. The
    outer coefficients a `stepB`/`stepU` carries are not read; this predicate is about the leaf
    alone. -/
def AllNonzero : BulkTower → (ℝ × ℝ) → Prop
  | base e, q => e.A q.1 ≠ 0 ∧ e.B q.1 ≠ 0 ∧ e.C q.1 ≠ 0
  | stepB prev _ _, q => AllNonzero prev q
  | stepU prev _ _, q => AllNonzero prev q

/-- Leaf-level differentiability alone: the leaf operator's three coefficients are differentiable
    at `q.1`. The outer coefficients a `stepB`/`stepU` carries are not read. No nonvanishing
    content. -/
def LeafDifferentiable : BulkTower → (ℝ × ℝ) → Prop
  | base e, q =>
      DifferentiableAt ℝ e.A q.1 ∧ DifferentiableAt ℝ e.B q.1 ∧ DifferentiableAt ℝ e.C q.1
  | stepB prev _ _, q => LeafDifferentiable prev q
  | stepU prev _ _, q => LeafDifferentiable prev q

/-- The leaf operator of a tower: `flatten` at each level composes, so a step node's flattened
    operator is not its leaf's. Every recursion that walks to the bottom reads this. -/
def leaf (t : BulkTower) : PrincipalForm :=
  match t with
  | base e => e
  | stepB prev _ _ => leaf prev
  | stepU prev _ _ => leaf prev

/-- **Differentiability of the leaf's diagonal symbol.** The base case differentiates the
    quadratic; each constructor delegates to the sub-tower's leaf, because the transcription leaves
    the leaf's coefficients untouched. -/
theorem allDifferentiable_diagonal : (t : BulkTower) → (x : ℝ) →
    LeafDifferentiable t (x, x) → DifferentiableAt ℝ t.leaf.diagonal x
  | base e, x, h => by
      obtain ⟨hA, hB, hC⟩ := h
      have h1 : DifferentiableAt ℝ (fun y : ℝ => e.A y * y ^ 2) x :=
        hA.mul (differentiableAt_id.pow 2)
      have h2 : DifferentiableAt ℝ (fun y : ℝ => 2 * e.B y * y * y) x := by
        have hb : DifferentiableAt ℝ (fun y : ℝ => 2 * e.B y * y) x := by
          have := (hB.const_mul 2).mul differentiableAt_id
          show DifferentiableAt ℝ (fun y : ℝ => (2 * e.B y) * y) x
          exact this
        exact hb.mul differentiableAt_id
      have h3 : DifferentiableAt ℝ (fun y : ℝ => e.C y * y ^ 2) x :=
        hC.mul (differentiableAt_id.pow 2)
      exact (h1.add h2).add h3
  | stepB prev _ _, x, h => allDifferentiable_diagonal prev x h
  | stepU prev _ _, x, h => allDifferentiable_diagonal prev x h

/-- **Leaf data suffices.** Leaf differentiability plus leaf nonvanishing imply
    `AllDifferentiable`. -/
theorem allDifferentiable_of_leaf_nonzero (t : BulkTower) (q : ℝ × ℝ)
    (hd : LeafDifferentiable t q) (hz : AllNonzero t q) :
    AllDifferentiable t q := by
  induction t with
  | base e => exact ⟨hd.1, hd.2.1, hd.2.2, hz.1⟩
  | stepB prev A_outer B_outer ih => exact ih hd hz
  | stepU prev B_outer C_outer ih => exact ih hd hz

/-- **The diagonal reading is the symbol's.** `BulkTower.state` at `x` is the tower's symbol at the
    diagonal probe `(x, x)`, by definition. -/
theorem state_eq_symbol_diagonal (t : BulkTower) (x : ℝ) :
    t.state x = t.symbol (x, x) x := by
  unfold state
  rfl

/-- **The diagonal reading agrees with the flattened operator's.** -/
theorem state_eq_flatten_diagonal (t : BulkTower) (x : ℝ) :
    t.state x = t.flatten.diagonal x := by
  rw [state_eq_symbol_diagonal, symbol_eq_flatten_symbol]
  exact PrincipalForm.diagonal_eq_state t.flatten x |>.symm

end BulkTower
end Sanguine
