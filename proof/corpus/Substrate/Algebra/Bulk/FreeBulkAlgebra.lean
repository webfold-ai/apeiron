import Substrate.Algebra.Bulk.BulkInevitability

/-!
# BulkTower is the Free Bulk Algebra

@name The Master Blueprint Every Copy Comes From
@child There is one original pattern that every version of the building blocks is just a copy of. Pick any version you like, and there is exactly one way to fold the original onto it — so the original is the master blueprint.
@scientist `BulkTower` is the free `BulkAlgebra`: for any target algebra there is a canonical structure-preserving homomorphism from it, and any homomorphism's underlying function equals that canonical one — universality upgraded from existence (K and S exist) to uniqueness.
@engineer `Hom` packages the constructor- and state-preserving maps; `canonical A` builds the unique homomorphism by structural recursion on `BulkTower`, and freeness says any other `Hom`'s `toFun` equals it.

`BulkInevitability` states that any `BulkAlgebra` contains K and S
(universal property as existence) — though only the K half is derived
there; its two S conjuncts are the `state_stepB`/`state_stepU` fields
of the signature restated. This file upgrades to **universality as
uniqueness**: `BulkTower` is the *free* `BulkAlgebra` — for any target
algebra `A`, there is a canonical homomorphism `BulkTower → A`, and any
homomorphism's underlying function equals the canonical one.

Nothing here leans on that S half. `canonical_preserves_state` and
`hom_toFun_unique` are structural inductions over `BulkTower` that use
the `BulkAlgebra` fields directly, so the freeness result stands whole
whatever the inevitability framing is worth.

## What a bulk-algebra homomorphism is

A homomorphism from `BulkTower` to `A : BulkAlgebra` is a function
that:
1. Sends each `base e` to `A.base e.A e.B e.C` (preserves the base
   constructor).
2. Sends each `stepB prev outer` to `A.stepB (image prev) outer`
   (preserves the stepB constructor).
3. Sends each `stepU outer prev` to `A.stepU outer (image prev)`
   (preserves the stepU constructor).
4. Preserves state pointwise: `A.state (image t) p = t.state p`
   for all `t` and `p`.

## The freeness theorem

`canonical A` constructs the unique such homomorphism by
structural recursion on `BulkTower`. It exists for any
`BulkAlgebra A`, and any other homomorphism `h` satisfies
`h.toFun = canonical A`. This is the chain's load-bearing content:
`BulkInevitability` gives one derived fact (`contains_K`) plus two
signature restatements, whereas the two inductions here are earned.
Read the reach exactly — `Hom` already demands `state_preserve`, so
the targets quantified over are those that agree with `BulkTower` on
state, and the uniqueness is of `toFun`, not of `h`.

## What is proved here, and what is read onto the world

* **Proved (native):** `canonical_preserves_state` — by induction on `BulkTower`, the recursive map
  satisfies `A.state (canonical A t) p = BulkTower.state t p` for every `A`, `t`, `p`; each case
  closes on the corresponding `BulkAlgebra` field.
* **Proved (native):** `hom_toFun_unique` — for every `A` and every `h : Hom A`,
  `h.toFun = canonical A`. Induction; the three constructor cases are `h`'s own `*_preserve`
  fields.
* **Proved (native):** `bulkTower_is_free` — `∃ h : Hom A, ∀ h' : Hom A, h'.toFun = h.toFun`, for
  every `A : BulkAlgebra`. Read exactly: existence plus uniqueness **of the underlying function**.
  It is not stated as `h' = h`, and it is initiality in the category of state-preserving `Hom`s,
  not freeness over a named set of generators — there is no generator set in the statement, the
  base constructor takes a whole `PrincipalForm`.
* **Anchor:** that this makes `BulkTower` "the master blueprint every copy comes
  from" / "everything reduces to this". Uniqueness of a structure-respecting map to a target is not
  a statement that the target's meaning is forced; `Hom` already demands `state_preserve`, so the
  targets quantified over are exactly those that agree with `BulkTower` on state.
* **Proved (riding):** the header's premise that `BulkInevitability` "proved that any
  `BulkAlgebra` contains K and S". Its `contains_K` conjunct is derived, but the two S conjuncts of
  `BulkInevitability.inevitability` are the `state_stepB`/`state_stepU` fields of the `BulkAlgebra`
  structure restated — they hold by the signature's definition, not by an argument.

-/

noncomputable section

namespace Sanguine

namespace BulkAlgebra

-- ═══════════════════════════════════════════════════════════════════
-- HOMOMORPHISM STRUCTURE
-- ═══════════════════════════════════════════════════════════════════

/-- A homomorphism from `BulkTower` to a `BulkAlgebra A`: a carrier
    map preserving the three constructors and the state function. -/
structure Hom (A : BulkAlgebra) where
  toFun : BulkTower → A.carrier
  base_preserve : ∀ A₀ B C,
    toFun (BulkTower.base ⟨A₀, B, C⟩) = A.base A₀ B C
  stepB_preserve : ∀ prev A_outer B_outer,
    toFun (BulkTower.stepB prev A_outer B_outer) = A.stepB (toFun prev) A_outer B_outer
  stepU_preserve : ∀ prev B_outer C_outer,
    toFun (BulkTower.stepU prev B_outer C_outer) = A.stepU (toFun prev) B_outer C_outer
  state_preserve : ∀ t p,
    A.state (toFun t) p = BulkTower.state t p

-- ═══════════════════════════════════════════════════════════════════
-- THE CANONICAL HOMOMORPHISM
-- ═══════════════════════════════════════════════════════════════════

/-- The canonical map `BulkTower → A.carrier`, defined by structural
    recursion: each constructor is sent to the corresponding
    constructor of `A`. -/
def canonical (A : BulkAlgebra) : BulkTower → A.carrier
  | .base e => A.base e.A e.B e.C
  | .stepB prev A_outer B_outer => A.stepB (canonical A prev) A_outer B_outer
  | .stepU prev B_outer C_outer => A.stepU (canonical A prev) B_outer C_outer

/-- **State preservation.** The canonical map sends each
    BulkTower's state to the same state in `A`, pointwise. Proved
    by structural induction; each case closes via the
    corresponding `A.state_*` axiom. -/
theorem canonical_preserves_state (A : BulkAlgebra) :
    ∀ (t : BulkTower) (p : ℝ),
      A.state (canonical A t) p = BulkTower.state t p := by
  intro t
  induction t with
  | base e =>
      intro p
      show A.state (A.base e.A e.B e.C) p = e.A p * p ^ 2 + 2 * e.B p * p * p + e.C p * p ^ 2
      exact A.state_base e.A e.B e.C p
  | stepB prev A_outer B_outer ih =>
      intro p
      show A.state (A.stepB (canonical A prev) A_outer B_outer) p =
           A_outer p * p ^ 2 + 2 * B_outer p * p * p + BulkTower.state prev p * p ^ 2
      rw [A.state_stepB, ih p]
  | stepU prev B_outer C_outer ih =>
      intro p
      show A.state (A.stepU (canonical A prev) B_outer C_outer) p =
           BulkTower.state prev p * p ^ 2 + 2 * B_outer p * p * p + C_outer p * p ^ 2
      rw [A.state_stepU, ih p]

/-- The canonical map IS a homomorphism. Existence half of
    universality. -/
def canonicalHom (A : BulkAlgebra) : Hom A where
  toFun := canonical A
  base_preserve _ _ _ := rfl
  stepB_preserve _ _ _ := rfl
  stepU_preserve _ _ _ := rfl
  state_preserve := canonical_preserves_state A

-- ═══════════════════════════════════════════════════════════════════
-- UNIQUENESS
-- ═══════════════════════════════════════════════════════════════════

/-- **Uniqueness of homomorphism's underlying function.** Any
    homomorphism `h : Hom A` has the same underlying function as
    `canonical A`. Proved by structural induction; the constructor
    cases use the corresponding `*_preserve` axioms of `h`. -/
theorem hom_toFun_unique (A : BulkAlgebra) (h : Hom A) :
    h.toFun = canonical A := by
  funext t
  induction t with
  | base e =>
      show h.toFun (BulkTower.base ⟨e.A, e.B, e.C⟩) = A.base e.A e.B e.C
      exact h.base_preserve e.A e.B e.C
  | stepB prev A_outer B_outer ih =>
      rw [h.stepB_preserve prev A_outer B_outer, ih]
      rfl
  | stepU prev B_outer C_outer ih =>
      rw [h.stepU_preserve prev B_outer C_outer, ih]
      rfl

-- ═══════════════════════════════════════════════════════════════════
-- THE FREENESS THEOREM
-- ═══════════════════════════════════════════════════════════════════

/-- **BulkTower is the free BulkAlgebra (headline).** For any
    target `BulkAlgebra A`:

    1. There exists a homomorphism `BulkTower → A` (the canonical
       one).
    2. Any homomorphism's underlying function equals the canonical
       map.

    This is the universal property of freeness, upgraded from
    `BulkInevitability`'s "K and S exist" to "BulkTower is the
    universal witness — every bulk algebra is determined by a
    unique map from BulkTower." -/
theorem bulkTower_is_free (A : BulkAlgebra) :
    ∃ (h : Hom A), ∀ (h' : Hom A), h'.toFun = h.toFun :=
  ⟨canonicalHom A, fun h' => by
    rw [hom_toFun_unique A h']
    rfl⟩

end BulkAlgebra
end Sanguine
