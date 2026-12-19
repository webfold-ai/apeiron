import Apeiron.Linter.Notation
import Apeiron.Linter.Citation
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic

/-!
# Cost drag, break-even and the no-edge hurdle

@name PsephosCosts
@grade proved

The psephos Phase 0 screens charge verified proportional costs on every
switch: at the Kraken Pro Tier 1 taker tier, 0.80% per side (80bp), so a
full round trip costs 160bp; the maker tier is 0.40% per side (80bp round
trip). Nearly every timing rule tested lost money, and the arithmetic
reason is not a defect in the fold or the simulator. It is the cost
identity proved here:

* `ledgerFactor_eq_gross_mul_pow`: a strategy whose ledger has `n` unit
  switches and gross factor `G` ends at `G * (1 - c)^n`. The cost factor
  compounds, so more switching strictly lowers the terminal factor for the
  same gross path (`more_switches_lower`).
* `round_trip_break_even`: a round trip bought and sold at cost `c` per
  side breaks even only when the gross price factor exceeds `1/(1-c)^2`.
  At the verified taker tier `c = 0.008` that is a `1.6194%` gross move;
  a flat round trip loses `1.5936%` (`verified_round_trip_net`). Eighteen
  entries (36 switches) in a year have a cost factor below `3/4`
  (`verified_36_switch_drag`), so such a rule must earn over `33.5%` gross
  just to return to par.
* `fair_return_with_cost_eq`: if the next gross factor has probability
  mean 1 (zero expected return) and exposure `w` is chosen before the
  outcome, paying `c` per unit exposed gives expected factor `1 - w * c`,
  at most 1 and strictly below 1 whenever `w > 0` and `c > 0`. Good
  accounting does not create a positive expected edge; under fair odds any
  exposure loses the cost, so an edge must first exist in the conditional
  distribution and then exceed the hurdle above.
* `binary_trade_hurdle`: a long-only rule with win probability `p`, win
  gain `b`, loss `a`, and round-trip cost factor `q` has positive
  expectation exactly when `p > (a + (1/q - 1)) / (a + b)`. Cost raises
  the required hit rate above the costless `a / (a + b)`; a signal whose
  measured hit rate sits below this line loses even if its gross sign is
  right more often than wrong.
* `two_step_volatility_drag`: for two gross factors, their product is at
  most the square of their arithmetic mean, with equality only when the
  factors agree. Dispersion around a mean path reduces compounded wealth.

These are the formal counterparts of the measured losses: 47A survives
only because its gross edge cleared its few switches; the breadth, trend,
calendar and high-turnover families paid compounding cost drag or missed
positive days they could not predict.
-/

namespace Apeiron.Psephos.Costs

/-- One ledger step records whether a full unit of turnover happened
    (`true` for one switch, entry or exit) and the gross factor for that
    bar.

    `ℝ` [the real numbers: every number on the number line]
    `List` [a finite sequence of things, in order]
    `Bool` [true or false, nothing else]
    `×` [paired with, so ℝ × ℝ means two real numbers side by side]
    `→` [takes the left and gives the right; between statements, if the left holds so does the right] -/
def ledgerFactor (c : ℝ) : List (Bool × ℝ) → ℝ
  | [] => 1
  | (s, g) :: rest => (if s then 1 - c else 1) * g * ledgerFactor c rest

/-- The number of unit switches recorded in a ledger.

    `List` [a finite sequence of things, in order]
    `Bool` [true or false, nothing else]
    `×` [paired with, so ℝ × ℝ means two real numbers side by side]
    `ℝ` [the real numbers: every number on the number line]
    `ℕ` [the counting numbers 0, 1, 2, 3, and so on]
    `→` [takes the left and gives the right; between statements, if the left holds so does the right] -/
def switchCount : List (Bool × ℝ) → ℕ
  | [] => 0
  | (s, _) :: rest => (if s then 1 else 0) + switchCount rest

/-- The product of the per-bar gross factors, ignoring turnover costs.

    `List` [a finite sequence of things, in order]
    `Bool` [true or false, nothing else]
    `×` [paired with, so ℝ × ℝ means two real numbers side by side]
    `ℝ` [the real numbers: every number on the number line]
    `→` [takes the left and gives the right; between statements, if the left holds so does the right] -/
def grossFactor : List (Bool × ℝ) → ℝ
  | [] => 1
  | (_, g) :: rest => g * grossFactor rest

/-- The ledger factor is exactly the gross factor times `(1 - c)` raised
    to the number of unit switches: costs compound multiplicatively.

    `ℝ` [the real numbers: every number on the number line]
    `List` [a finite sequence of things, in order]
    `Bool` [true or false, nothing else]
    `×` [paired with, so ℝ × ℝ means two real numbers side by side] -/
theorem ledgerFactor_eq_gross_mul_pow (c : ℝ) (steps : List (Bool × ℝ)) :
    ledgerFactor c steps = grossFactor steps * (1 - c) ^ switchCount steps := by
  induction steps with
  | nil => simp [ledgerFactor, grossFactor, switchCount]
  | cons p rest ih =>
      obtain ⟨s, g⟩ := p
      cases s <;> simp [ledgerFactor, grossFactor, switchCount, ih] <;> ring

/-- For the same gross factor, more unit switches strictly lower the net
    ledger factor when `0 < c < 1`.

    `ℝ` [the real numbers: every number on the number line]
    `List` [a finite sequence of things, in order]
    `Bool` [true or false, nothing else]
    `×` [paired with, so ℝ × ℝ means two real numbers side by side]
    `<` [is smaller than] -/
theorem more_switches_lower (c : ℝ) (hc0 : 0 < c) (hc1 : c < 1)
    (steps₁ steps₂ : List (Bool × ℝ))
    (hG : grossFactor steps₁ = grossFactor steps₂)
    (hGpos : 0 < grossFactor steps₁)
    (hsw : switchCount steps₁ < switchCount steps₂) :
    ledgerFactor c steps₂ < ledgerFactor c steps₁ := by
  rw [ledgerFactor_eq_gross_mul_pow, ledgerFactor_eq_gross_mul_pow, ← hG]
  have hpow : (1 - c) ^ switchCount steps₂ < (1 - c) ^ switchCount steps₁ :=
    pow_lt_pow_right_of_lt_one₀ (by linarith) (by linarith) hsw
  exact mul_lt_mul_of_pos_left hpow hGpos

/-- A flat round trip at positive cost `c` per side strictly loses money.

    `ℝ` [the real numbers: every number on the number line]
    `<` [is smaller than] -/
theorem round_trip_loss {c : ℝ} (hc0 : 0 < c) (hc1 : c < 1) :
    (1 - c) * (1 - c) - 1 < 0 := by
  nlinarith

/-- A round trip buys and sells at cost `c` per side. It profits exactly
    when the gross price factor `g` exceeds `1 / ((1 - c) * (1 - c))`.

    `ℝ` [the real numbers: every number on the number line]
    `<` [is smaller than]
    `↔` [exactly when, true in both directions] -/
theorem round_trip_break_even {c g : ℝ} (hc1 : c < 1) :
    (1 - c) * g * (1 - c) > 1 ↔ g > 1 / ((1 - c) * (1 - c)) := by
  have hpos : 0 < (1 - c) * (1 - c) := by nlinarith
  have hdiv : g > 1 / ((1 - c) * (1 - c)) ↔ 1 < g * ((1 - c) * (1 - c)) := by
    rw [gt_iff_lt, div_lt_iff₀ hpos]
  rw [hdiv]
  constructor
  · intro h
    nlinarith [h]
  · intro h
    nlinarith [h]

/-- At the verified taker cost of 80bp per side (`c = 8/1000`), a flat
    round trip loses exactly `1.5936%` (`-0.015936`).

    `ℝ` [the real numbers: every number on the number line] -/
theorem verified_round_trip_net :
    (1 - (8 : ℝ) / 1000) * (1 - (8 : ℝ) / 1000) - 1 = -(15936 : ℝ) / 1000000 := by
  norm_num

/-- At 80bp per side, the round-trip break-even gross factor is exactly
    `15625 / 15376`, about `1.016194`, a `1.6194%` gross move.

    `ℝ` [the real numbers: every number on the number line]
    `<` [is smaller than]
    `↔` [exactly when, true in both directions] -/
theorem verified_round_trip_break_even (g : ℝ) :
    (1 - (8 : ℝ) / 1000) * g * (1 - (8 : ℝ) / 1000) > 1 ↔
      g > (15625 : ℝ) / 15376 := by
  have h := round_trip_break_even (c := (8 : ℝ) / 1000) (g := g) (by norm_num)
  convert h using 1
  all_goals norm_num

/-- Thirty-six unit switches (eighteen entries and exits) at 80bp per side
    leave a cost factor below `3/4`: over 25% of wealth is lost to costs
    before any gross return.

    `ℝ` [the real numbers: every number on the number line]
    `<` [is smaller than] -/
theorem verified_36_switch_drag :
    (1 - (8 : ℝ) / 1000) ^ 36 < (3 : ℝ) / 4 := by
  norm_num

/-- If the next gross return has weighted mean 0 and fraction `w` is
    exposed before the outcome, with per-unit exposure cost `c`, the net
    factor is `(1 - w) + w * (1 - c) * (1 + r i)` and its weighted mean is
    exactly `1 - w * c`.

    `ℝ` [the real numbers: every number on the number line]
    `→` [takes the left and gives the right; between statements, if the left holds so does the right]
    `∑` [added up over all outcomes]
    `∀` [for every single one]
    `≤` [is smaller than or equal to] -/
theorem fair_return_with_cost_eq
    {ι : Type*} [Fintype ι] (p r : ι → ℝ) (w c : ℝ)
    (hp1 : ∑ i, p i = 1)
    (hr : ∑ i, p i * r i = 0) :
    ∑ i, p i * ((1 - w) + w * (1 - c) * (1 + r i)) = 1 - w * c := by
  have hterm : ∀ i, p i * ((1 - w) + w * (1 - c) * (1 + r i))
      = p i * (1 - w * c) + w * (1 - c) * (p i * r i) := by
    intro i
    ring
  calc
    ∑ i, p i * ((1 - w) + w * (1 - c) * (1 + r i))
        = ∑ i, (p i * (1 - w * c) + w * (1 - c) * (p i * r i)) := by
            exact Finset.sum_congr rfl (fun i _ => hterm i)
    _ = (∑ i, p i) * (1 - w * c) + w * (1 - c) * (∑ i, p i * r i) := by
            rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
    _ = 1 - w * c := by
            rw [hp1, hr]
            ring

/-- Under fair odds, any non-negative cost and non-negative exposure
    give an expected factor at most 1; every unit of exposure loses the
    cost in expectation.

    `ℝ` [the real numbers: every number on the number line]
    `→` [takes the left and gives the right; between statements, if the left holds so does the right]
    `∑` [added up over all outcomes]
    `∀` [for every single one]
    `≤` [is smaller than or equal to] -/
theorem fair_return_with_cost_le
    {ι : Type*} [Fintype ι] (p r : ι → ℝ) (w c : ℝ)
    (hp1 : ∑ i, p i = 1)
    (hr : ∑ i, p i * r i = 0)
    (hw : 0 ≤ w) (hc : 0 ≤ c) :
    ∑ i, p i * ((1 - w) + w * (1 - c) * (1 + r i)) ≤ 1 := by
  rw [fair_return_with_cost_eq p r w c hp1 hr]
  nlinarith [mul_nonneg hw hc]

/-- Under fair odds with positive exposure and positive cost, the expected
    factor is strictly below 1: every dollar exposed loses part of the cost
    in expectation, so a positive edge must come from the conditional return
    distribution rather than from the accounting.

    `ℝ` [the real numbers: every number on the number line]
    `∑` [added up over all outcomes]
    `∀` [for every single one]
    `→` [takes the left and gives the right; between statements, if the left holds so does the right]
    `<` [is smaller than]
    `≤` [is smaller than or equal to] -/
theorem fair_return_with_cost_strict
    {ι : Type*} [Fintype ι] (p r : ι → ℝ) (w c : ℝ)
    (hp1 : ∑ i, p i = 1)
    (hr : ∑ i, p i * r i = 0)
    (hw : 0 < w) (hc : 0 < c) :
    ∑ i, p i * ((1 - w) + w * (1 - c) * (1 + r i)) < 1 := by
  rw [fair_return_with_cost_eq p r w c hp1 hr]
  nlinarith [mul_pos hw hc]

/-- A binary trade with win probability `p`, win gain `b`, loss `a`, and
    round-trip cost factor `q` (for example `q = (1 - c)^2` at per-side cost
    `c`) has positive expected net factor exactly when the win probability
    exceeds `(a + (1 / q - 1)) / (a + b)`. Without cost (`q = 1`) this is the
    familiar `a / (a + b)` hurdle; cost raises it.

    `ℝ` [the real numbers: every number on the number line]
    `<` [is smaller than]
    `↔` [exactly when, true in both directions] -/
theorem binary_trade_hurdle {p a b q : ℝ}
    (hab : 0 < a + b) (hq : 0 < q) :
    q * (p * (1 + b) + (1 - p) * (1 - a)) > 1 ↔
      p > (a + (1 / q - 1)) / (a + b) := by
  have hE : p * (1 + b) + (1 - p) * (1 - a) = 1 + p * (a + b) - a := by ring
  have h1 : q * (p * (1 + b) + (1 - p) * (1 - a)) > 1 ↔
      1 + p * (a + b) - a > 1 / q := by
    rw [hE]
    constructor
    · intro h
      have h' : (1 : ℝ) < (1 + p * (a + b) - a) * q := by
        rw [mul_comm]
        exact h
      exact (div_lt_iff₀ hq).mpr h'
    · intro h
      have h' : (1 : ℝ) < (1 + p * (a + b) - a) * q := (div_lt_iff₀ hq).mp h
      rwa [mul_comm] at h'
  rw [h1]
  have h2 : p > (a + (1 / q - 1)) / (a + b) ↔
      (a + (1 / q - 1)) < p * (a + b) := by
    rw [gt_iff_lt, div_lt_iff₀ hab]
  rw [h2]
  constructor <;> intro h <;> linarith

/-- For two gross factors, their product is at most the square of their
    arithmetic mean: dispersion lowers compounded wealth relative to a
    constant path with the same mean.

    `ℝ` [the real numbers: every number on the number line]
    `≤` [is smaller than or equal to] -/
theorem two_step_volatility_drag (a b : ℝ) :
    a * b ≤ ((a + b) / 2) ^ 2 := by
  nlinarith [sq_nonneg (a - b)]

end Apeiron.Psephos.Costs
