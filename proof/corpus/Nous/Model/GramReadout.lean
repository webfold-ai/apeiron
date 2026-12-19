import Mathlib.Algebra.Field.Basic
import Mathlib.Algebra.Ring.Basic
import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# The Gram stream and its one-shot linear readout

`ParabolicAttention` keeps the four lanes `S = Σ k·v`, `V = Σ v`, `z = Σ k`, `N = Σ 1`. Those are
the cross terms and one column of the Gram of the design row `[k, 1]`; the missing entry is
`Q = Σ k²`. This file specifies the six-lane accumulator that completes the Gram, and the single
normal-equation solve that reads the scalar linear model `v ≈ a·k + b` from it.

The accumulator is a sibling of the parabolic state, not a field of it: the 32 B stream state and
the container measurement in `bench/cpu/1795816041-stream-container.md` stand. The read is the
`d = 1` face of the `(B,U)` fold; the matrix face is the next unit.

## Scope

The arithmetic is ring-generic. It states the exact sums, the normal equations, and the solved
weights as a common denominator. It does not state the checked `i128` overflow domain; that is the
Rust body's contract and is `tested`, not `proved`. The Rust body is not extracted, so no theorem
here refines it.

The file is an `anchor` until `proof/regen.sh` and `lake build` run on a bootstrapped host. It is
written before the Rust on purpose: the Rust implements this read, not the other way round.
-/

namespace Nous.Model

section CommRingSetting

variable {R : Type*} [CommRing R]

/-- The six sufficient statistics of the scalar linear readout `v ≈ a·k + b`:
`n = Σ 1`, `sk = Σ k`, `sv = Σ v`, `skk = Σ k²`, `skv = Σ k·v`, `svv = Σ v²`. -/
@[ext]
structure Gram (R : Type*) where
  /-- The token count `Σ 1`. -/
  n : R
  /-- The first moment `Σ k`. -/
  sk : R
  /-- The target moment `Σ v`. -/
  sv : R
  /-- The Gram diagonal `Σ k²`. -/
  skk : R
  /-- The Gram cross term `Σ k·v`. -/
  skv : R
  /-- The target square `Σ v²`. -/
  svv : R
deriving Repr, DecidableEq

/-- The empty accumulator. -/
def gramZero : Gram R := ⟨0, 0, 0, 0, 0, 0⟩

/-- One token `(k, v)`: add `1, k, v, k², k·v, v²` to the six lanes. -/
def gramStep (g : Gram R) (p : R × R) : Gram R :=
  ⟨g.n + 1, g.sk + p.1, g.sv + p.2,
   g.skk + p.1 * p.1, g.skv + p.1 * p.2, g.svv + p.2 * p.2⟩

/-- The fold over the token list from the empty accumulator. -/
def gramScan (l : List (R × R)) : Gram R := l.foldl gramStep gramZero

/-- The accumulator lemma: a fold from `g` adds the six component sums to `g`. -/
theorem gramScan_acc (l : List (R × R)) (g : Gram R) :
    l.foldl gramStep g =
      ⟨g.n + (l.length : R),
       g.sk + (l.map (fun p => p.1)).sum,
       g.sv + (l.map (fun p => p.2)).sum,
       g.skk + (l.map (fun p => p.1 * p.1)).sum,
       g.skv + (l.map (fun p => p.1 * p.2)).sum,
       g.svv + (l.map (fun p => p.2 * p.2)).sum⟩ := by
  induction l generalizing g with
  | nil => ext <;> simp
  | cons p ps ih =>
    rw [List.foldl_cons, ih]
    simp only [gramStep, List.map_cons, List.sum_cons, List.length_cons]
    push_cast
    ext <;> ring

/-- The fold from zero is exactly the six sums. -/
theorem gramScan_eq (l : List (R × R)) :
    gramScan l =
      ⟨(l.length : R),
       (l.map (fun p => p.1)).sum,
       (l.map (fun p => p.2)).sum,
       (l.map (fun p => p.1 * p.1)).sum,
       (l.map (fun p => p.1 * p.2)).sum,
       (l.map (fun p => p.2 * p.2)).sum⟩ := by
  show l.foldl gramStep gramZero = _
  rw [gramScan_acc]
  ext <;> simp [gramZero]

end CommRingSetting

section FieldSetting

variable {R : Type*} [Field R]

/-- The determinant `n·Σk² − (Σk)²` of the normal matrix. -/
def normalDet (g : Gram R) : R := g.n * g.skk - g.sk * g.sk

/-- The numerator `n·Σkv − (Σk)(Σv)` of the slope. -/
def normalA (g : Gram R) : R := g.n * g.skv - g.sk * g.sv

/-- The numerator `(Σk²)(Σv) − (Σk)(Σkv)` of the intercept. -/
def normalB (g : Gram R) : R := g.skk * g.sv - g.sk * g.skv

/-- The read is defined exactly when the normal matrix is invertible. -/
def GramSolvable (g : Gram R) : Prop := normalDet g ≠ 0

/-- The solved slope `a = (n·Σkv − Σk·Σv) / det`. -/
def solveA (g : Gram R) : R := normalA g / normalDet g

/-- The solved intercept `b = (Σk²·Σv − Σk·Σkv) / det`. -/
def solveB (g : Gram R) : R := normalB g / normalDet g

/-- The solved slope satisfies the first normal equation `Σk²·a + Σk·b = Σkv`. -/
theorem solveA_normal {g : Gram R} (h : GramSolvable g) :
    g.skk * solveA g + g.sk * solveB g = g.skv := by
  simp only [GramSolvable, normalDet, normalA, normalB, solveA, solveB] at *
  have h' : g.skk * g.n - g.sk ^ 2 ≠ 0 := by rw [mul_comm g.skk g.n, sq]; exact h
  have h'' : g.n * g.skk - g.sk ^ 2 ≠ 0 := by rw [sq]; exact h
  field_simp [h, h', h'']
  ring

/-- The solved intercept satisfies the second normal equation `Σk·a + n·b = Σv`. -/
theorem solveB_normal {g : Gram R} (h : GramSolvable g) :
    g.sk * solveA g + g.n * solveB g = g.sv := by
  simp only [GramSolvable, normalDet, normalA, normalB, solveA, solveB] at *
  have h' : g.skk * g.n - g.sk ^ 2 ≠ 0 := by rw [mul_comm g.skk g.n, sq]; exact h
  have h'' : g.n * g.skk - g.sk ^ 2 ≠ 0 := by rw [sq]; exact h
  field_simp [h, h', h'']
  ring

/-- A solvable accumulator exists: two distinct keys make the normal determinant nonzero. -/
theorem gramScan_solvable_witness :
    GramSolvable (gramScan [((1 : ℚ), (2 : ℚ)), ((2 : ℚ), (4 : ℚ))]) := by
  unfold GramSolvable normalDet gramScan gramZero gramStep
  norm_num

end FieldSetting

end Nous.Model
