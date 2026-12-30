import Apeiron.Linter.Notation
import Apeiron.Linter.Citation
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic

/-!
# Joint shape of spot prices: Gram positivity, triangle consistency, half-life

@name PsephosShape
@cite horn-johnson-2013
@grade proved

The psephos multi-asset screen (Phase 0, Binance 15m proxy history)
measures three objects over a common bar grid: the log-return
correlation matrix across currency legs, triangle deviations
`ALTUSDT / (ALTBTC * BTCUSDT)`, and AR(1) half-lives of log-price
spreads. This module proves the invariants those measurements must
satisfy, so a violation indicts the computation rather than the market.

* `gram_quad_nonneg`: every Gram matrix `G i j = sum_k x i k * x j k`
  has a nonnegative quadratic form, since the form is a sum of squares
  of the combined vectors. A correlation matrix is a diagonally scaled
  Gram matrix of normalised return vectors, so it is positive
  semidefinite: eigenvalues are nonnegative and variance shares are
  well defined. `abs_gram_le_one_of_unit_diag` bounds normalised
  entries by 1 (Cauchy-Schwarz).
* `logDev_eq_zero_iff`: the log triangle deviation vanishes exactly
  when the three prices are consistent (`c = a * b`), and the log form
  is additive, which is why the screen works in logs.
* `exp_half_life_mul_log`: the half-life `n = log(1/2) / log phi` of an
  AR(1) spread satisfies `phi ^ n = 1/2` in the exponential form, and
  `pow_tendsto_zero` gives spread decay for `|phi| < 1`.
* `weighted_mean_between`: a long-only spot portfolio return (weights
  nonnegative, summing to 1) lies between the smallest and largest leg
  returns. Rotation among held assets creates no return outside the
  leg range; it only chooses where inside it to sit.
-/

namespace Apeiron.Psephos.Shape

/-- The Gram matrix of a family of vectors in `Fin n -> ℝ`.

`→` [takes the left and gives the right; between statements, if the left holds so does the right]
`ℕ` [the counting numbers 0, 1, 2, 3, and so on]
`j` [the special direction that squares to give 1, not −1 the way i does]
`ℝ` [the real numbers: every number on the number line] -/
def gram {ι : Type*} [Fintype ι] {n : ℕ} (x : ι → Fin n → ℝ) (i j : ι) : ℝ :=
  ∑ k, x i k * x j k

/-- A Gram quadratic form is a sum of squares, hence nonnegative.

`→` [takes the left and gives the right; between statements, if the left holds so does the right]
`ℕ` [the counting numbers 0, 1, 2, 3, and so on]
`j` [the special direction that squares to give 1, not −1 the way i does]
`≤` [is smaller than or equal to]
`ℝ` [the real numbers: every number on the number line] -/
theorem gram_quad_nonneg {ι : Type*} [Fintype ι] {n : ℕ} (x : ι → Fin n → ℝ) (w : ι → ℝ) :
    0 ≤ ∑ i, ∑ j, w i * w j * gram x i j := by
  have h : (∑ i, ∑ j, w i * w j * gram x i j)
      = ∑ k, (∑ i, w i * x i k) ^ 2 := by
    calc (∑ i, ∑ j, w i * w j * gram x i j)
        = ∑ i, ∑ j, ∑ k, (w i * x i k) * (w j * x j k) := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          rw [gram, Finset.mul_sum]
          exact Finset.sum_congr rfl fun k _ => by ring
      _ = ∑ j, ∑ i, ∑ k, (w i * x i k) * (w j * x j k) := Finset.sum_comm
      _ = ∑ j, ∑ k, ∑ i, (w i * x i k) * (w j * x j k) :=
          Finset.sum_congr rfl fun j _ => Finset.sum_comm
      _ = ∑ k, ∑ j, ∑ i, (w i * x i k) * (w j * x j k) := Finset.sum_comm
      _ = ∑ k, ∑ i, ∑ j, (w i * x i k) * (w j * x j k) :=
          Finset.sum_congr rfl fun k _ => Finset.sum_comm
      _ = ∑ k, (∑ i, w i * x i k) ^ 2 := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [pow_two, Finset.sum_mul_sum]
  rw [h]
  exact Finset.sum_nonneg fun k _ => sq_nonneg _

/-- Cauchy-Schwarz for Gram entries.

`Real.sqrt` [the number that squares to give this]
`→` [takes the left and gives the right; between statements, if the left holds so does the right]
`ℕ` [the counting numbers 0, 1, 2, 3, and so on]
`j` [the special direction that squares to give 1, not −1 the way i does]
`≤` [is smaller than or equal to]
`ℝ` [the real numbers: every number on the number line] -/
theorem abs_gram_le_sqrt {ι : Type*} [Fintype ι] {n : ℕ} (x : ι → Fin n → ℝ) (i j : ι) :
    |gram x i j| ≤ Real.sqrt (gram x i i * gram x j j) := by
  have hdiag : ∀ a : ι, gram x a a = ∑ k, (x a k) ^ 2 := fun a =>
    Finset.sum_congr rfl fun k _ => by ring
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (x i) (x j)
  rw [← Real.sqrt_sq_eq_abs]
  apply Real.sqrt_le_sqrt
  rw [hdiag i, hdiag j]
  exact hcs

/-- Normalised vectors (unit Gram diagonal, as standardised returns)
    have Gram entries in `[-1, 1]`: correlation-matrix entries.

`→` [takes the left and gives the right; between statements, if the left holds so does the right]
`ℕ` [the counting numbers 0, 1, 2, 3, and so on]
`j` [the special direction that squares to give 1, not −1 the way i does]
`≤` [is smaller than or equal to]
`∀` [for every single one]
`ℝ` [the real numbers: every number on the number line] -/
theorem abs_gram_le_one_of_unit_diag {ι : Type*} [Fintype ι] {n : ℕ}
    (x : ι → Fin n → ℝ) (hunit : ∀ i, gram x i i = 1) (i j : ι) :
    |gram x i j| ≤ 1 := by
  have h := abs_gram_le_sqrt x i j
  rwa [hunit i, hunit j, mul_one, Real.sqrt_one] at h

/-- The log triangle deviation of three positive prices.

`ℝ` [the real numbers: every number on the number line] -/
noncomputable def logDev (a b c : ℝ) : ℝ :=
  Real.log c - Real.log a - Real.log b

/-- The log deviation is zero exactly when the three prices are
    consistent: `c = a * b`.

`↔` [exactly when, true in both directions]
`<` [is smaller than]
`ℝ` [the real numbers: every number on the number line] -/
theorem logDev_eq_zero_iff {a b c : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    logDev a b c = 0 ↔ c = a * b := by
  constructor
  · intro h
    calc c = Real.exp (Real.log c) := (Real.exp_log hc).symm
      _ = Real.exp (Real.log a + Real.log b) := by
          congr 1
          unfold logDev at h
          linarith
      _ = Real.exp (Real.log (a * b)) := by rw [Real.log_mul ha.ne' hb.ne']
      _ = a * b := Real.exp_log (mul_pos ha hb)
  · intro h
    rw [h]
    unfold logDev
    rw [Real.log_mul ha.ne' hb.ne']
    ring

/-- The AR(1) half-life exponent delivers a factor `1/2`, in
    exponential form: with `n = log(1/2) / log phi`, `phi ^ n = 1/2`.

`Real.log` [the power e must be raised to for this]
`<` [is smaller than]
`ℝ` [the real numbers: every number on the number line] -/
theorem exp_half_life_mul_log {phi : ℝ} (h0 : 0 < phi) (h1 : phi < 1) :
    Real.exp ((Real.log (1 / 2) / Real.log phi) * Real.log phi) = 1 / 2 := by
  have hlog : Real.log phi ≠ 0 := ne_of_lt (Real.log_neg h0 h1)
  rw [div_mul_cancel₀ _ hlog]
  exact Real.exp_log (by norm_num)

/-- A sub-unit AR(1) coefficient decays: `phi ^ n -> 0`.

`<` [is smaller than]
`ℕ` [the counting numbers 0, 1, 2, 3, and so on]
`ℝ` [the real numbers: every number on the number line] -/
theorem pow_tendsto_zero {phi : ℝ} (h : |phi| < 1) :
    Filter.Tendsto (fun n : ℕ => phi ^ n) Filter.atTop (nhds 0) :=
  tendsto_pow_atTop_nhds_zero_of_abs_lt_one h

/-- A long-only portfolio return lies between its smallest and largest
    leg returns: nonnegative weights summing to 1 give a convex
    combination, bounded by the leg range.

`∧` [both are true]
`→` [takes the left and gives the right; between statements, if the left holds so does the right]
`≤` [is smaller than or equal to]
`∀` [for every single one]
`ℝ` [the real numbers: every number on the number line] -/
theorem weighted_mean_between {ι : Type*} [Fintype ι] (w r : ι → ℝ) (m M : ℝ)
    (hw : ∀ i, 0 ≤ w i) (hsum : ∑ i, w i = 1)
    (hlo : ∀ i, m ≤ r i) (hhi : ∀ i, r i ≤ M) :
    m ≤ ∑ i, w i * r i ∧ ∑ i, w i * r i ≤ M := by
  constructor
  · calc m = (∑ i, w i) * m := by rw [hsum, one_mul]
      _ = ∑ i, w i * m := Finset.sum_mul _ _ _
      _ ≤ ∑ i, w i * r i :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hlo i) (hw i)
  · calc ∑ i, w i * r i ≤ ∑ i, w i * M :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hhi i) (hw i)
      _ = (∑ i, w i) * M := (Finset.sum_mul _ _ _).symm
      _ = M := by rw [hsum, one_mul]

end Apeiron.Psephos.Shape
