import Substrate.Algebra.Bulk.BulkTower
import Substrate.Algebra.Bulk.BulkInevitability

/-!
# The bulk contains K, S, ι — the inevitability program in one file
@name Three Tools, Already Inside
@child Computers are built from a tiny set of basic moves. We show our single rule already *contains* those moves — we don't add them, we point to them already sitting inside the rule.
@scientist The constructive realisation of `BulkInevitability` at the ℝ-instance `BulkTower`: the three combinators K, S, ι are each *exhibited* inside the bulk tower. K is the leaf whose symbol is `c·x²`; S is the routing choice — which diagonal slot (`u_xx` or `u_tt`) the level below lands in; ι is that choice as a bit.
@engineer K = `base`, a leaf with `(c, 0, 0)` coefficients (`K_tower_state_at_one`, depth 0); S = `stepB`/`stepU`, read off `BulkAlgebra.fromBulkTower`'s axioms; ι is `BulkAlgebra.iota` at that instance. `depth_zero_no_steps` gives both counters from the depth. The basis isn't assumed, it's exhibited.

`BulkInevitability` states the headline ("any bulk algebra realises K, S, ι"); this is the
**constructive realisation** at the ℝ-instance `BulkTower`. The instance is
`BulkAlgebra.fromBulkTower`, and §2/§3 are taken through it rather than re-derived:
`stepB_realizes_S_bulk`/`stepU_realizes_S_bulk`/`iota_true_state`/`iota_false_state` already hold
in *any* bulk algebra, and `BulkTower` is one.

## §1 — K is `base` (a leaf with constant symbol weight)
`K_tower c` is the leaf `(fun _ => c, 0, 0)`, whose diagonal symbol is `c·x²`. The constant is
read at `x = 1` (`K_tower_state_at_one`). In the principal-part frame a leaf's state is quadratic
in the probe, so a leaf is not a constant function; the constant-function content the ratio form
had is not available here, and the file says so rather than claiming it.

## §2 — S is `stepB`/`stepU` (the routing bifurcation)
S's content here is the choice of diagonal slot: `stepB` carries the level below's symbol into the
new `u_tt` coefficient, `stepU` carries it into the new `u_xx` coefficient. The two recursive
constructors are the two assignments of that choice (`stepB_is_routing`, `stepU_is_routing`); there
is no third recursive constructor (`recursive_step_is_routing`).

## §3 — ι is the routing selector
`iota_bulk b prev outer₁ outer₂` IS `BulkAlgebra.iota` at `fromBulkTower`. It chooses the
orientation (`b=true → stepB`, `b=false → stepU`). With `base`, ι generates every tower
(`iota_bulk_generates_BulkTower`: `BulkTower = base ⊕ iota_bulk`).

## What is proved here, and what "contains" ranges over

* **Proved (native):** the K half. `K_tower_state_at_one`, `K_tower_depth` (`rfl`),
  `depth_zero_no_steps` (`omega` over `BulkTower.total_steps_eq_depth`) and `K_tower_organization`.
* **Proved (native):** `stepB_is_routing` / `stepU_is_routing` (each the `BulkAlgebra` axiom field
  read at `fromBulkTower`), `iota_bulk_true_is_stepB` / `iota_bulk_false_is_stepU` (`rfl`),
  `iota_bulk_with_K_tower_true` / `iota_bulk_with_K_tower_false`, and
  `iota_bulk_generates_BulkTower`.
* **Anchor:** that this makes K, S and ι the substrate's combinator basis. The statements here are
  about one transcription's constructors; no closure of a combinator algebra is claimed.

-/

noncomputable section

namespace Sanguine

open BulkTower

-- ═══════════════════════════════════════════════════════════════════
-- §1. K IS `base` — a constant-state tower (was `BulkContainsK`)
-- ═══════════════════════════════════════════════════════════════════

/-- **K realized as a BulkTower.** The K combinator's constant is carried by the leaf whose
    diagonal symbol is `c·x²`: coefficients `(c, 0, 0)`. A leaf is not a constant function in this
    frame — its symbol is quadratic — so K is read at the point `1`. -/
def K_tower (c : ℝ) : BulkTower :=
  .base { A := fun _ => c, B := fun _ => 0, C := fun _ => 0 }

/-- The K-tower's state at `1` is `c`. -/
theorem K_tower_state_at_one (c : ℝ) : (K_tower c).state 1 = c := by
  unfold BulkTower.state BulkTower.symbol PrincipalForm.stateFun K_tower BulkTower.flatten
  simp [PrincipalForm.state]

/-- The K-tower's state as a function of the probe point is `x ↦ c·x²`. -/
theorem K_tower_state (c : ℝ) : (K_tower c).state = fun x => c * x ^ 2 := by
  funext x
  unfold BulkTower.state BulkTower.symbol PrincipalForm.stateFun K_tower BulkTower.flatten
  simp [PrincipalForm.state]

/-- The K-tower has depth `0`: it is a base equation with no recursive composition. -/
theorem K_tower_depth (c : ℝ) : (K_tower c).depth = 0 := rfl

/-- **A depth-0 tower has no transitions of either kind.** -/
theorem depth_zero_no_steps {t : BulkTower} (h : t.depth = 0) :
    t.stepU_count = 0 ∧ t.stepB_count = 0 := by
  have := BulkTower.total_steps_eq_depth t
  omega

/-- **Organisation of the K-tower is zero.** With no transitions, the ratio is `0` by the
    `depth = 0` convention. -/
theorem K_tower_organization (c : ℝ) : (K_tower c).organization = 0 := by
  unfold BulkTower.organization
  rw [K_tower_depth]
  rfl

-- ═══════════════════════════════════════════════════════════════════
-- §2. S IS `stepB`/`stepU` — the routing bifurcation
-- ═══════════════════════════════════════════════════════════════════

/-- **`stepB` IS the `u_tt` routing.** The level below's state becomes the new `u_tt` coefficient;
    the outer `A` and `B` are the outer operator's. Proof term: `BulkAlgebra.stepB_realizes_S_bulk`
    at `fromBulkTower` — the abstract structure's `state_stepB` FIELD restated. -/
theorem stepB_is_routing (prev : BulkTower) (A_outer B_outer : ℝ → ℝ) (x : ℝ) :
    (stepB prev A_outer B_outer).state x =
      A_outer x * x ^ 2 + 2 * B_outer x * x * x + prev.state x * x ^ 2 :=
  BulkAlgebra.stepB_realizes_S_bulk BulkAlgebra.fromBulkTower prev A_outer B_outer x

/-- **`stepU` IS the `u_xx` routing.** The level below's state becomes the new `u_xx` coefficient.
    Proof term: `BulkAlgebra.stepU_realizes_S_bulk` at `fromBulkTower` — the `state_stepU` FIELD
    restated. -/
theorem stepU_is_routing (prev : BulkTower) (B_outer C_outer : ℝ → ℝ) (x : ℝ) :
    (stepU prev B_outer C_outer).state x =
      prev.state x * x ^ 2 + 2 * B_outer x * x * x + C_outer x * x ^ 2 :=
  BulkAlgebra.stepU_realizes_S_bulk BulkAlgebra.fromBulkTower prev B_outer C_outer x

/-- **K through `stepB`.** When `stepB` is applied to a K-tower, the state is the outer quadratic
    with `c` in the `u_tt` slot at `x = 1`. -/
theorem K_tower_through_stepB (c : ℝ) (A_outer B_outer : ℝ → ℝ) :
    (stepB (K_tower c) A_outer B_outer).state 1 = A_outer 1 + 2 * B_outer 1 + c := by
  rw [stepB_is_routing, K_tower_state_at_one]
  ring

/-- **K through `stepU`.** Symmetric, with `c` in the `u_xx` slot. -/
theorem K_tower_through_stepU (c : ℝ) (B_outer C_outer : ℝ → ℝ) :
    (stepU (K_tower c) B_outer C_outer).state 1 = c + 2 * B_outer 1 + C_outer 1 := by
  rw [stepU_is_routing, K_tower_state_at_one]
  ring

/-- **Every recursive step is a routing choice.** The only two recursive constructors are `stepB`
    and `stepU`, and each assigns the level below's state to one diagonal slot. There is no third. -/
theorem recursive_step_is_routing :
    (∀ (prev : BulkTower) (A_outer B_outer : ℝ → ℝ) (x : ℝ),
        (stepB prev A_outer B_outer).state x =
          A_outer x * x ^ 2 + 2 * B_outer x * x * x + prev.state x * x ^ 2) ∧
    (∀ (prev : BulkTower) (B_outer C_outer : ℝ → ℝ) (x : ℝ),
        (stepU prev B_outer C_outer).state x =
          prev.state x * x ^ 2 + 2 * B_outer x * x * x + C_outer x * x ^ 2) :=
  ⟨stepB_is_routing, stepU_is_routing⟩

-- ═══════════════════════════════════════════════════════════════════
-- §3. ι IS THE ROUTING SELECTOR
-- ═══════════════════════════════════════════════════════════════════

/-- **ι at the bulk's structural level.** The routing bifurcation selector: a routing bit `b`, an
    inner tower `prev`, and two outer coefficients, producing a new tower in one orientation.

    * `b = true`  → `stepB prev outer₁ outer₂` (the level below in the `u_tt` slot)
    * `b = false` → `stepU prev outer₁ outer₂` (the level below in the `u_xx` slot)

    This is `BulkAlgebra.iota` at `fromBulkTower`, not a second selector. -/
def iota_bulk (b : Bool) (prev : BulkTower) (outer₁ outer₂ : ℝ → ℝ) : BulkTower :=
  BulkAlgebra.fromBulkTower.iota b prev outer₁ outer₂

/-- ι at `b = true` is `stepB`. -/
theorem iota_bulk_true_is_stepB (prev : BulkTower) (outer₁ outer₂ : ℝ → ℝ) :
    iota_bulk true prev outer₁ outer₂ = stepB prev outer₁ outer₂ := rfl

/-- ι at `b = false` is `stepU`. -/
theorem iota_bulk_false_is_stepU (prev : BulkTower) (outer₁ outer₂ : ℝ → ℝ) :
    iota_bulk false prev outer₁ outer₂ = stepU prev outer₁ outer₂ := rfl

/-- ι at `b = true` has the `u_tt` routing state. Proof term:
    `BulkAlgebra.iota_true_state` at `fromBulkTower` — the `state_stepB` FIELD through `iota`'s
    definitional `match`, restated, not derived. -/
theorem iota_bulk_true_state (prev : BulkTower) (A_outer B_outer : ℝ → ℝ) (x : ℝ) :
    (iota_bulk true prev A_outer B_outer).state x =
      A_outer x * x ^ 2 + 2 * B_outer x * x * x + prev.state x * x ^ 2 :=
  BulkAlgebra.iota_true_state BulkAlgebra.fromBulkTower prev A_outer B_outer x

/-- ι at `b = false` has the `u_xx` routing state. Proof term:
    `BulkAlgebra.iota_false_state` at `fromBulkTower` — the `state_stepU` FIELD restated. -/
theorem iota_bulk_false_state (prev : BulkTower) (B_outer C_outer : ℝ → ℝ) (x : ℝ) :
    (iota_bulk false prev B_outer C_outer).state x =
      prev.state x * x ^ 2 + 2 * B_outer x * x * x + C_outer x * x ^ 2 :=
  BulkAlgebra.iota_false_state BulkAlgebra.fromBulkTower prev B_outer C_outer x

/-- **ι routes K through the `u_tt` slot at `b = true`.** -/
theorem iota_bulk_with_K_tower_true (c : ℝ) (A_outer B_outer : ℝ → ℝ) :
    (iota_bulk true (K_tower c) A_outer B_outer).state 1 = A_outer 1 + 2 * B_outer 1 + c := by
  rw [iota_bulk_true_is_stepB, K_tower_through_stepB]

/-- **ι routes K through the `u_xx` slot at `b = false`.** -/
theorem iota_bulk_with_K_tower_false (c : ℝ) (B_outer C_outer : ℝ → ℝ) :
    (iota_bulk false (K_tower c) B_outer C_outer).state 1 = c + 2 * B_outer 1 + C_outer 1 := by
  rw [iota_bulk_false_is_stepU, K_tower_through_stepU]

/-- **ι and `base` together generate every BulkTower.** Every tower is either a base equation or an
    `iota_bulk b prev outer₁ outer₂`. The inductive structure of `BulkTower` is precisely
    `base ⊕ iota_bulk`. -/
theorem iota_bulk_generates_BulkTower (t : BulkTower) :
    (∃ e, t = base e) ∨
    (∃ (b : Bool) (prev : BulkTower) (outer₁ outer₂ : ℝ → ℝ),
        t = iota_bulk b prev outer₁ outer₂) := by
  cases t with
  | base e => left; exact ⟨e, rfl⟩
  | stepB prev A_outer B_outer =>
      right; exact ⟨true, prev, A_outer, B_outer, rfl⟩
  | stepU prev B_outer C_outer =>
      right; exact ⟨false, prev, B_outer, C_outer, rfl⟩

end Sanguine
