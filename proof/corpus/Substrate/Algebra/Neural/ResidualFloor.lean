import Substrate.Algebra.Neural.CountLMFloor
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Common
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The residual floor: a count base times a learned likelihood ratio

@name Why the Correct Hybrid Is a Product, Not a Gate
@child The count model conditions on a view `C`; the learned model conditions on a view `L`. The
  Bayes predictor given both views is the joint conditional `p(y | C, L)`. This file proves three
  facts about combining them. First, the joint conditional factors as the count conditional times a
  likelihood ratio, and the ratio has count-expectation one: the correct learned object is the
  correction, not a second conditional. Second, any hard gate that selects between the count
  conditional and the learned conditional is strictly worse than the joint conditional on every
  cell where the selected expert is not already the joint conditional, so a switch is dominated by
  the product. Third, if the learned view is a function of the count view, the joint conditional
  equals the count conditional and the ratio is one: a learned feature map built from the same
  suffix the count reads carries zero information beyond the count's floor. The gain of the
  correction over the count is exactly the difference of two KL gaps, so a re-estimator can only
  recover the count's estimation error, while a genuinely new view can lower the floor itself.
  Fourth, the total gain of any correction that reads the learned view is bounded by the conditional
  risk gap from `C` to `(C, L)`, the conditional information `I(Y; L | C)`. The view's own
  information is the ceiling, so a view that carries little beyond the count cannot pay for its
  estimation cost, however well the fit is regularised. Fifth, the finite-sample half: under the
  bootstrap null in which the target carries no information about position, a linear smoother `P`
  fitted on `n` tokens captures a `tr P / n` fraction of the target energy in sample, so a
  smoother with `tr P = k` shows `k/n` optimism even when the true gain is zero. Sixth, the
  recalibration ceiling: a mean-one tilt is base-unbiased, a feature monotone in the base's own
  read preserves the base's ranking, and a tie the feature does not break cannot be broken. A head
  whose experts all read the same base is a temperature, and a temperature does not rerank. The
  head gains only through expert disagreement, so the size of that disagreement is the quantity a
  reranker's outcome is predicted from, not the information the state carries.
@scientist `cross_gain_eq_kl_diff` is the exact accounting: the gain of any predictor `q'` over
  any predictor `q` is `KL(p‖q) - KL(p‖q')`. `cross_gain_le_kl` bounds it by the base predictor's
  own KL gap. `jointCond_eq_viewCond_of_comp` is the no-free-information theorem for a view that is
  a function of the base view. `jointCond_eq_viewCond_mul_ratio` and `ratio_mean_one` give the
  product form and its calibration. `cellCond_is_bayes` and `cellCond_is_bayes_strict` are the
  per-cell Gibbs comparison that a gate must lose. `total_gain_le_cond_info` is the population
  ceiling, and `condInfo_eq_sum_kl` identifies the ceiling with `I(Y; L | C)`. `sum_comp_sq` and
  `sum_comp_mul` are the coordinate sums behind `mean_fittedEnergy_null`, the bootstrap-null mean
  fitted energy `tr(P) · S² / n`. `tilt_base_log_nonpos` is Jensen for a mean-one tilt, and
  `tilt_base_log_eq_zero_iff` says the identity is its only zero. `rank_preserved_of_monotone_feature`
  and `consensus_head_rank_preserved` say a head reranks only through expert disagreement, and
  `tilt_same_of_same` is the tie case. The ceiling theorem `total_gain_le_cond_info` does not bound
  a continuous-feature head, because its `L` is discrete; §7 is the bound that applies to the tilt.
  `mixture_le_best_expert` and `mixture_nll_ge_best_expert` are the expert ceiling: a convex
  weighting of a fixed read set, even one that sees the token, is at most the best read at that
  token. The measured per-token minimum over the twelve count reads is `1.1070 b/B`, above the
  `0.9 b/B` target, so no head or pool over those twelve can reach it; the target needs a read
  outside the set.
@engineer finite cells `Fin m`, vocabulary `Fin n`, weights `w`, truth conditionals `p z`. A cell
  `s` has conditional `cellCond w p s`, the `w`-weighted mixture of its truth conditionals. The
  file is definitional: it does not fit a model or measure a corpus. The measured consequence, that
  a fixed hashed suffix sketch is `C`-measurable and therefore pays only the count's KL, is an
  anchor, not a theorem here.
@next `concentration_floor` and `softmax_bridge`: two pieces remain. First, the Gaussian
  concentration version of the optimism, of order `k/(2n)` nats with high probability rather than
  in bootstrap mean; Mathlib has no Hoeffding, Chernoff or Bernstein inequality to build it on, so
  it is a named obligation. Second, the bridge from squared-error fitted energy to the cross-entropy
  gain in bits per byte: `mean_fittedEnergy_null` is exact for the ridge objective, and the softmax
  curvature that carries it to b/B is not bounded here. The measured 5/20 MB residual runs are
  consistent with the proved scale: the in-sample gain fell `0.0400 → 0.0090` b/B when the fit
  positions rose `0.20M → 1.00M`, a factor `4.4` against the predicted `5.0`.
-/

noncomputable section

namespace Sanguine
namespace ResidualFloor

open CountLMFloor

variable {n : ℕ}

-- ═══════════════════════════════════════════════════════════════════
-- §1. THE EXACT ACCOUNTING — the gain over a base is a difference of KL gaps
-- ═══════════════════════════════════════════════════════════════════

/-- **The gain of `q'` over `q` is the difference of their KL gaps.** For any truth `p` and any two
    positive predictors `q`, `q'`, the drop in cross-entropy is exactly `KL(p‖q) - KL(p‖q')`.
    Read at `q` = the count's estimator: the learned model can gain at most the count's own KL
    gap, because the other KL is nonnegative. -/
theorem cross_gain_eq_kl_diff (p q q' : Fin n → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (hq' : ∀ i, 0 < q' i) :
    crossEntNat p q - crossEntNat p q' = klDiv p q - klDiv p q' := by
  have h1 : crossEntNat p q - crossEntNat p q'
      = ∑ i, p i * (Real.log (q' i) - Real.log (q i)) := by
    unfold crossEntNat
    rw [neg_sub_neg, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  have h2 : klDiv p q - klDiv p q'
      = ∑ i, p i * (Real.log (q' i) - Real.log (q i)) := by
    unfold klDiv
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Real.log_div (ne_of_gt (hp i)) (ne_of_gt (hq i)),
        Real.log_div (ne_of_gt (hp i)) (ne_of_gt (hq' i))]
    ring
  rw [h1, h2]

/-- **The re-estimator ceiling.** The gain of any predictor `q'` over a base `q` is at most the
    base's own KL gap `KL(p‖q)`. If the learned predictor reads only features that the base already
    reads, the base's best possible replacement is the true conditional, and the whole gain is the
    base's estimation error, not new information. -/
theorem cross_gain_le_kl (p q q' : Fin n → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (hq' : ∀ i, 0 < q' i)
    (hsp : ∑ i, p i = 1) (hsq' : ∑ i, q' i = 1) :
    crossEntNat p q - crossEntNat p q' ≤ klDiv p q := by
  rw [cross_gain_eq_kl_diff p q q' hp hq hq']
  have hnn : 0 ≤ klDiv p q' := kl_nonneg p q' hp hq' hsp hsq'
  linarith

/-- **Strict Gibbs.** If `q` is a distribution different from the truth `p`, the cross-entropy is
    strictly above the entropy. This is the equality case the routing theorems need: a predictor
    that is not the cell's true conditional is not merely undominated, it is strictly worse. -/
theorem klDiv_pos_of_ne (p q : Fin n → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hsp : ∑ i, p i = 1) (hsq : ∑ i, q i = 1) (hne : p ≠ q) : 0 < klDiv p q := by
  have hne' : ∃ i, p i ≠ q i := by
    by_contra h
    apply hne
    funext i
    by_contra hi
    exact h ⟨i, hi⟩
  obtain ⟨i0, hi0⟩ := hne'
  have hle : ∀ i, - (p i * Real.log (p i / q i)) ≤ q i - p i := by
    intro i
    have hlog : - Real.log (p i / q i) = Real.log (q i / p i) := by
      rw [Real.log_div (ne_of_gt (hp i)) (ne_of_gt (hq i)),
          Real.log_div (ne_of_gt (hq i)) (ne_of_gt (hp i))]
      ring
    have h2 : - (p i * Real.log (p i / q i)) = p i * Real.log (q i / p i) := by
      rw [← hlog]
      ring
    have h3 : p i * Real.log (q i / p i) ≤ p i * (q i / p i - 1) :=
      mul_le_mul_of_nonneg_left
        (Real.log_le_sub_one_of_pos (div_pos (hq i) (hp i))) (le_of_lt (hp i))
    have hpi : p i ≠ 0 := ne_of_gt (hp i)
    have h4 : p i * (q i / p i - 1) = q i - p i := by field_simp
    rw [h2]
    linarith
  have hlt0 : - (p i0 * Real.log (p i0 / q i0)) < q i0 - p i0 := by
    have hp0 : p i0 ≠ 0 := ne_of_gt (hp i0)
    have hratio : q i0 / p i0 ≠ 1 := by
      intro h
      have hqeq : q i0 = p i0 := by
        field_simp [hp0] at h
        linarith
      exact hi0 hqeq.symm
    have hlog : Real.log (q i0 / p i0) < q i0 / p i0 - 1 :=
      Real.log_lt_sub_one_of_pos (div_pos (hq i0) (hp i0)) hratio
    have h2 : - (p i0 * Real.log (p i0 / q i0)) = p i0 * Real.log (q i0 / p i0) := by
      have hlog' : - Real.log (p i0 / q i0) = Real.log (q i0 / p i0) := by
        rw [Real.log_div (ne_of_gt (hp i0)) (ne_of_gt (hq i0)),
            Real.log_div (ne_of_gt (hq i0)) (ne_of_gt (hp i0))]
        ring
      rw [← hlog']
      ring
    have h3 : p i0 * Real.log (q i0 / p i0) < p i0 * (q i0 / p i0 - 1) :=
      mul_lt_mul_of_pos_left hlog (hp i0)
    have h4 : p i0 * (q i0 / p i0 - 1) = q i0 - p i0 := by field_simp [hp0]
    calc
      - (p i0 * Real.log (p i0 / q i0)) = p i0 * Real.log (q i0 / p i0) := h2
      _ < p i0 * (q i0 / p i0 - 1) := h3
      _ = q i0 - p i0 := h4
  have hsum_lt : ∑ i, - (p i * Real.log (p i / q i)) < ∑ i, (q i - p i) :=
    Finset.sum_lt_sum (fun i _ => hle i) ⟨i0, Finset.mem_univ i0, hlt0⟩
  have hz : ∑ i, (q i - p i) = 0 := by
    rw [Finset.sum_sub_distrib, hsp, hsq]
    ring
  have hneg : ∑ i, - (p i * Real.log (p i / q i)) = - klDiv p q := by
    unfold klDiv
    rw [Finset.sum_neg_distrib]
  rw [hneg, hz] at hsum_lt
  linarith

/-- **Cross-entropy at the truth is entropy.** `crossEnt p p = entropy p`, the `KL(p‖p) = 0` case
    of the decomposition. -/
theorem crossEnt_self (p : Fin n → ℝ) (hp : ∀ i, 0 < p i) :
    crossEntNat p p = entropyNat p := by
  rw [cross_eq_ent_add_kl p p hp hp]
  have hz : klDiv p p = 0 := by
    unfold klDiv
    refine Finset.sum_eq_zero (fun i _ => ?_)
    rw [div_self (ne_of_gt (hp i)), Real.log_one, mul_zero]
  rw [hz, add_zero]

-- ═══════════════════════════════════════════════════════════════════
-- §2. CELLS AND CONDITIONALS — the count view, the learned view, and the joint view
-- ═══════════════════════════════════════════════════════════════════

/-- The conditional on a cell `s`: the `w`-weighted mixture of the cell's truth conditionals. This
    is the Bayes predictor given only the information that the cell contains the context. -/
def cellCond {m : ℕ} (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (s : Finset (Fin m)) : Fin n → ℝ :=
  fun y => (∑ z ∈ s, w z * p z y) / (∑ z ∈ s, w z)

/-- The conditional given a value `a` of a view `V`: the cell of contexts with `V z = a`. -/
def viewCond {m : ℕ} {α : Type} [DecidableEq α] (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ)
    (V : Fin m → α) (a : α) : Fin n → ℝ :=
  cellCond w p (Finset.univ.filter (fun z => V z = a))

/-- The joint conditional given the count value `c` and the learned value `l`. -/
def jointCond {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ)
    (C : Fin m → α) (L : Fin m → β) (c : α) (l : β) : Fin n → ℝ :=
  cellCond w p (Finset.univ.filter (fun z => C z = c ∧ L z = l))

/-- **The cell conditional normalizes.** A weighted mixture of normalized conditionals is a
    distribution whenever the cell's total weight is nonzero. -/
theorem cellCond_normalizes {m : ℕ} (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ)
    (s : Finset (Fin m)) (hw : (∑ z ∈ s, w z) ≠ 0)
    (hp : ∀ z, ∑ y, p z y = 1) :
    ∑ y, cellCond w p s y = 1 := by
  unfold cellCond
  rw [← Finset.sum_div]
  have hnum : ∑ y, ∑ z ∈ s, w z * p z y = ∑ z ∈ s, w z := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun z _ => ?_)
    rw [← Finset.mul_sum, hp z]
    ring
  rw [hnum, div_self hw]

/-- **The weighted cross-entropy of a cell is the cell conditional's cross-entropy.** For any
    predictor `q`, `∑_{z∈s} w z · crossEnt(p z, q) = (∑_{z∈s} w z) · crossEnt(Q_s, q)`, where
    `Q_s` is the cell conditional. This is the identity that lets a cell be treated as one
    distribution: the cell's truth is the mixture, and every predictor is scored against it. -/
theorem weighted_cross_eq {m : ℕ} (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ)
    (s : Finset (Fin m)) (q : Fin n → ℝ) (hW : (∑ z ∈ s, w z) ≠ 0) :
    ∑ z ∈ s, w z * crossEntNat (p z) q
      = (∑ z ∈ s, w z) * crossEntNat (cellCond w p s) q := by
  have hL : ∑ z ∈ s, w z * crossEntNat (p z) q
      = - ∑ y, (∑ z ∈ s, w z * p z y) * Real.log (q y) := by
    unfold crossEntNat
    have h1 : ∀ z, w z * (-∑ y, p z y * Real.log (q y))
        = -∑ y, w z * (p z y * Real.log (q y)) := by
      intro z
      rw [mul_neg, Finset.mul_sum]
    calc
      ∑ z ∈ s, w z * (-∑ y, p z y * Real.log (q y))
          = ∑ z ∈ s, -∑ y, w z * (p z y * Real.log (q y)) := by
            exact Finset.sum_congr rfl (fun z _ => h1 z)
      _ = -∑ z ∈ s, ∑ y, w z * (p z y * Real.log (q y)) := by
            rw [Finset.sum_neg_distrib]
      _ = -∑ y, ∑ z ∈ s, w z * (p z y * Real.log (q y)) := by
            rw [Finset.sum_comm]
      _ = -∑ y, (∑ z ∈ s, w z * p z y) * Real.log (q y) := by
            congr 1
            refine Finset.sum_congr rfl (fun y _ => ?_)
            rw [Finset.sum_mul]
            simp only [mul_assoc]
  have hR : (∑ z ∈ s, w z) * crossEntNat (cellCond w p s) q
      = - ∑ y, (∑ z ∈ s, w z * p z y) * Real.log (q y) := by
    unfold crossEntNat cellCond
    rw [mul_neg, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl (fun y _ => ?_)
    rw [← mul_assoc, mul_div_cancel₀ _ hW]
  rw [hL, hR]

-- ═══════════════════════════════════════════════════════════════════
-- §3. THE PRODUCT FORM — the joint conditional is the count conditional times a mean-one ratio
-- ═══════════════════════════════════════════════════════════════════

/-- **The joint conditional is the count conditional times the likelihood ratio.** On the joint
    cell, `p(y | C, L) = p(y | C) · R(y)` with `R(y) = p(y | C, L) / p(y | C)`. The learned object
    is the ratio `R`, not a second conditional. The hypothesis `h` makes the ratio defined; in the
    model the count is smoothed, so it holds. -/
theorem jointCond_eq_viewCond_mul_ratio {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (c : α) (l : β) (y : Fin n)
    (h : viewCond w p C c y ≠ 0) :
    jointCond w p C L c l y
      = viewCond w p C c y * (jointCond w p C L c l y / viewCond w p C c y) := by
  rw [mul_div_cancel₀ _ h]

/-- **The ratio has count-expectation one.** The correction is calibrated: under the count
    conditional, the mean of `R` is exactly one. So the correction is a redistribution of the
    count's mass, not an extra mass term. -/
theorem ratio_mean_one {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (c : α) (l : β)
    (hpos : ∀ y, viewCond w p C c y ≠ 0)
    (hjoint : ∑ y, jointCond w p C L c l y = 1) :
    ∑ y, viewCond w p C c y * (jointCond w p C L c l y / viewCond w p C c y) = 1 := by
  calc
    ∑ y, viewCond w p C c y * (jointCond w p C L c l y / viewCond w p C c y)
        = ∑ y, jointCond w p C L c l y := by
          refine Finset.sum_congr rfl (fun y _ => ?_)
          exact mul_div_cancel₀ _ (hpos y)
    _ = 1 := hjoint

/-- **A learned view that is a function of the count view adds nothing.** If `L z = f (C z)`, the
    joint cell `(c, f c)` is exactly the count cell `c`, so the joint conditional equals the count
    conditional and the ratio is one. This is the no-free-information theorem: a feature map built
    from the suffix the count already reads is `C`-measurable, so it cannot lower the count's
    floor. It can only re-estimate the same conditional, which is bounded by `cross_gain_le_kl`. -/
theorem jointCond_eq_viewCond_of_comp {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (f : α → β) (hL : ∀ z, L z = f (C z)) (c : α) :
    jointCond w p C L c (f c) = viewCond w p C c := by
  have hf : Finset.univ.filter (fun z => C z = c ∧ L z = f c)
      = Finset.univ.filter (fun z => C z = c) := by
    apply Finset.filter_congr
    intro z _
    constructor
    · exact fun h => h.1
    · intro h
      exact ⟨h, by rw [hL z, h]⟩
  unfold jointCond viewCond
  rw [hf]

-- ═══════════════════════════════════════════════════════════════════
-- §4. THE GATE IS STRICTLY WORSE — the cell Gibbs comparison
-- ═══════════════════════════════════════════════════════════════════

/-- **The cell conditional is the Bayes predictor for the cell.** Among all predictors `q`, the cell
    conditional `Q_s` has the lowest weighted cross-entropy. This is Gibbs on the mixture: the
    count's own conditional and the learned conditional are two particular `q`s, and the joint
    conditional is `Q_s` for the joint cell. -/
theorem cellCond_is_bayes {m : ℕ} (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ)
    (s : Finset (Fin m)) (q : Fin n → ℝ)
    (hW : 0 < ∑ z ∈ s, w z) (hw : ∀ z ∈ s, 0 < w z)
    (hp : ∀ z y, 0 < p z y) (hq : ∀ y, 0 < q y)
    (hpsum : ∀ z, ∑ y, p z y = 1) (hqsum : ∑ y, q y = 1) :
    ∑ z ∈ s, w z * crossEntNat (p z) (cellCond w p s)
      ≤ ∑ z ∈ s, w z * crossEntNat (p z) q := by
  have hWne : (∑ z ∈ s, w z) ≠ 0 := ne_of_gt hW
  have hsne : s.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    rw [h, Finset.sum_empty] at hW
    exact lt_irrefl 0 hW
  have hQpos : ∀ y, 0 < cellCond w p s y := by
    intro y
    unfold cellCond
    exact div_pos (Finset.sum_pos (fun z hz => mul_pos (hw z hz) (hp z y)) hsne) hW
  have hQsum : ∑ y, cellCond w p s y = 1 :=
    cellCond_normalizes w p s hWne hpsum
  have hself : crossEntNat (cellCond w p s) (cellCond w p s) = entropyNat (cellCond w p s) :=
    crossEnt_self (cellCond w p s) hQpos
  rw [weighted_cross_eq w p s (cellCond w p s) hWne,
      weighted_cross_eq w p s q hWne, hself]
  exact mul_le_mul_of_nonneg_left
    (cross_ge_entropy (cellCond w p s) q hQpos hq hQsum hqsum) (le_of_lt hW)

/-- **The cell conditional is strictly Bayes.** If `q` differs from the cell conditional, the cell's
    weighted cross-entropy is strictly larger. This is the strict equality case of Gibbs: a gate
    that selects the count marginal or the learned marginal, when that marginal is not the joint
    conditional, pays a strictly positive penalty on the cell. -/
theorem cellCond_is_bayes_strict {m : ℕ} (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ)
    (s : Finset (Fin m)) (q : Fin n → ℝ)
    (hW : 0 < ∑ z ∈ s, w z) (hw : ∀ z ∈ s, 0 < w z)
    (hp : ∀ z y, 0 < p z y) (hq : ∀ y, 0 < q y)
    (hpsum : ∀ z, ∑ y, p z y = 1) (hqsum : ∑ y, q y = 1)
    (hne : q ≠ cellCond w p s) :
    ∑ z ∈ s, w z * crossEntNat (p z) (cellCond w p s)
      < ∑ z ∈ s, w z * crossEntNat (p z) q := by
  have hWne : (∑ z ∈ s, w z) ≠ 0 := ne_of_gt hW
  have hsne : s.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    rw [h, Finset.sum_empty] at hW
    exact lt_irrefl 0 hW
  have hQpos : ∀ y, 0 < cellCond w p s y := by
    intro y
    unfold cellCond
    exact div_pos (Finset.sum_pos (fun z hz => mul_pos (hw z hz) (hp z y)) hsne) hW
  have hQsum : ∑ y, cellCond w p s y = 1 :=
    cellCond_normalizes w p s hWne hpsum
  have hself : crossEntNat (cellCond w p s) (cellCond w p s) = entropyNat (cellCond w p s) :=
    crossEnt_self (cellCond w p s) hQpos
  rw [weighted_cross_eq w p s (cellCond w p s) hWne,
      weighted_cross_eq w p s q hWne, hself]
  rw [cross_eq_ent_add_kl (cellCond w p s) q hQpos hq]
  have hkl : 0 < klDiv (cellCond w p s) q :=
    klDiv_pos_of_ne (cellCond w p s) q hQpos hq hQsum hqsum hne.symm
  nlinarith [mul_pos hW hkl]

/-- **The gain of the correction is the KL of the joint conditional from the count conditional.**
    On one joint cell, replacing the count conditional by the joint conditional lowers the
    cross-entropy by exactly `KL(p(·|C,L) ‖ p(·|C))`: the count's estimation gap is not in this
    term, because both predictors are scored against the joint truth. This is the information the
    learned view adds, and it is zero when the views are conditionally independent. -/
theorem joint_gain_eq_kl {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (c : α) (l : β)
    (hQpos : ∀ y, 0 < jointCond w p C L c l y)
    (hCpos : ∀ y, 0 < viewCond w p C c y) :
    crossEntNat (jointCond w p C L c l) (viewCond w p C c)
        - entropyNat (jointCond w p C L c l)
      = klDiv (jointCond w p C L c l) (viewCond w p C c) := by
  rw [cross_eq_ent_add_kl (jointCond w p C L c l) (viewCond w p C c) hQpos hCpos]
  ring

/-- **A learned view that is a function of the count view has zero gain.** The count predictor is
    already the joint predictor, so scoring it against the joint truth returns the joint entropy.
    A fixed suffix sketch is such a view; only a view that is not `C`-measurable can move this
    term. -/
theorem no_gain_of_comp {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (f : α → β) (hL : ∀ z, L z = f (C z)) (c : α)
    (hpos : ∀ y, 0 < viewCond w p C c y) :
    crossEntNat (jointCond w p C L c (f c)) (viewCond w p C c)
      = entropyNat (jointCond w p C L c (f c)) := by
  rw [jointCond_eq_viewCond_of_comp w p C L f hL c]
  exact crossEnt_self (viewCond w p C c) hpos

-- ═══════════════════════════════════════════════════════════════════
-- §5. THE INFORMATION CEILING — a correction is bounded by what its view knows
-- ═══════════════════════════════════════════════════════════════════

/-- The cell of contexts on which `(C, L)` takes the pair value `q`. -/
def clCell {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    (C : Fin m → α) (L : Fin m → β) (q : α × β) : Finset (Fin m) :=
  Finset.univ.filter (fun z => C z = q.1 ∧ L z = q.2)

/-- **A weighted risk splits over the fibers of `(C, L)`.** For any predictor that reads the pair
    `(C z, L z)`, the total weighted cross-entropy is the sum over pair values of the fiber's
    weighted cross-entropy. This is the partition identity that lets a cell be scored as one
    distribution. -/
theorem risk_fiber_split {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    [Fintype α] [Fintype β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (g : α → β → Fin n → ℝ) :
    (∑ z, w z * crossEntNat (p z) (g (C z) (L z)))
      = ∑ q : α × β, ∑ z ∈ clCell C L q,
          w z * crossEntNat (p z) (g q.1 q.2) := by
  classical
  unfold clCell
  calc
    (∑ z, w z * crossEntNat (p z) (g (C z) (L z)))
        = ∑ z, ∑ q : α × β,
            if C z = q.1 ∧ L z = q.2 then w z * crossEntNat (p z) (g q.1 q.2) else 0 := by
          refine Finset.sum_congr rfl (fun z _ => ?_)
          rw [Finset.sum_eq_single (C z, L z)]
          · simp
          · intro q _ hq
            have hq' : ¬ (C z = q.1 ∧ L z = q.2) :=
              fun h => hq (Prod.ext h.1.symm h.2.symm)
            simp [hq']
          · intro h
            exact absurd (Finset.mem_univ _) h
      _ = ∑ q : α × β, ∑ z,
            if C z = q.1 ∧ L z = q.2 then w z * crossEntNat (p z) (g q.1 q.2) else 0 :=
          Finset.sum_comm
      _ = ∑ q : α × β, ∑ z ∈ Finset.univ.filter (fun z => C z = q.1 ∧ L z = q.2),
            w z * crossEntNat (p z) (g q.1 q.2) := by
          refine Finset.sum_congr rfl (fun q _ => ?_)
          rw [Finset.sum_filter]

/-- **The conditional is positive on a nonempty cell.** A weighted mixture of positive conditionals
    with positive weights is positive. -/
theorem cellCond_pos {m : ℕ} (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (s : Finset (Fin m))
    (hw : ∀ z ∈ s, 0 < w z) (hp : ∀ z y, 0 < p z y) (hne : s.Nonempty) (y : Fin n) :
    0 < cellCond w p s y := by
  unfold cellCond
  exact div_pos (Finset.sum_pos (fun z hz => mul_pos (hw z hz) (hp z y)) hne)
    (Finset.sum_pos (fun z hz => hw z hz) hne)

/-- **The joint conditional is Bayes against any predictor that reads `(C, L)`.** The weighted risk
    of the joint conditional is at most the weighted risk of any `R`. This is `cellCond_is_bayes`
    summed over the fibers of `(C, L)`. -/
theorem joint_risk_le {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    [Fintype α] [Fintype β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (R : α → β → Fin n → ℝ)
    (hw : ∀ z, 0 < w z) (hp : ∀ z y, 0 < p z y)
    (hpsum : ∀ z, ∑ y, p z y = 1)
    (hRpos : ∀ c l y, 0 < R c l y) (hRsum : ∀ c l, ∑ y, R c l y = 1) :
    (∑ z, w z * crossEntNat (p z) (jointCond w p C L (C z) (L z)))
      ≤ ∑ z, w z * crossEntNat (p z) (R (C z) (L z)) := by
  classical
  rw [risk_fiber_split w p C L (fun c l => jointCond w p C L c l),
      risk_fiber_split w p C L R]
  refine Finset.sum_le_sum (fun q _ => ?_)
  by_cases hs : clCell C L q = ∅
  · simp [hs]
  · have hne : (clCell C L q).Nonempty := Finset.nonempty_of_ne_empty hs
    have hW : 0 < ∑ z ∈ clCell C L q, w z := Finset.sum_pos (fun z _ => hw z) hne
    have hb := cellCond_is_bayes w p (clCell C L q) (R q.1 q.2) hW
      (fun z _ => hw z) hp (hRpos q.1 q.2) hpsum (hRsum q.1 q.2)
    simpa [clCell, jointCond] using hb

/-- **The conditional risk gap.** The drop in weighted cross-entropy from the count view `C` to the
    joint view `(C, L)`. By `condInfo_eq_sum_kl` this is the conditional information `I(Y; L | C)`
    in nats. -/
def condInfo {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β) : ℝ :=
  (∑ z, w z * crossEntNat (p z) (viewCond w p C (C z)))
    - ∑ z, w z * crossEntNat (p z) (jointCond w p C L (C z) (L z))

/-- **The information ceiling.** Any correction `R` that reads the pair `(C z, L z)` gains at most
    the conditional risk gap: its weighted cross-entropy cannot fall below the joint conditional's.
    So the most a learned view can buy is its own conditional information, and a view that carries
    little beyond `C` is bounded by that little, independent of the fit. -/
theorem total_gain_le_cond_info {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    [Fintype α] [Fintype β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (R : α → β → Fin n → ℝ)
    (hw : ∀ z, 0 < w z) (hp : ∀ z y, 0 < p z y)
    (hpsum : ∀ z, ∑ y, p z y = 1)
    (hRpos : ∀ c l y, 0 < R c l y) (hRsum : ∀ c l, ∑ y, R c l y = 1) :
    (∑ z, w z * crossEntNat (p z) (viewCond w p C (C z)))
      - (∑ z, w z * crossEntNat (p z) (R (C z) (L z)))
    ≤ condInfo w p C L := by
  unfold condInfo
  have h := joint_risk_le w p C L R hw hp hpsum hRpos hRsum
  linarith

/-- **The ceiling is the conditional information.** The conditional risk gap equals the weighted
    sum of the per-cell KL gaps `KL(p(·|C,L) ‖ p(·|C))`, which is `I(Y; L | C)` in nats. -/
theorem condInfo_eq_sum_kl {m : ℕ} {α β : Type} [DecidableEq α] [DecidableEq β]
    [Fintype α] [Fintype β]
    (w : Fin m → ℝ) (p : Fin m → Fin n → ℝ) (C : Fin m → α) (L : Fin m → β)
    (hw : ∀ z, 0 < w z) (hp : ∀ z y, 0 < p z y) :
    condInfo w p C L
      = ∑ q : α × β, (∑ z ∈ clCell C L q, w z)
          * klDiv (jointCond w p C L q.1 q.2) (viewCond w p C q.1) := by
  classical
  unfold condInfo
  rw [risk_fiber_split w p C L (fun c _ => viewCond w p C c),
      risk_fiber_split w p C L (fun c l => jointCond w p C L c l),
      ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun q _ => ?_)
  by_cases hs : clCell C L q = ∅
  · simp [hs]
  · have hne : (clCell C L q).Nonempty := Finset.nonempty_of_ne_empty hs
    have hW : 0 < ∑ z ∈ clCell C L q, w z := Finset.sum_pos (fun z _ => hw z) hne
    have hWne : (∑ z ∈ clCell C L q, w z) ≠ 0 := ne_of_gt hW
    have hcell : cellCond w p (clCell C L q) = jointCond w p C L q.1 q.2 := by
      simp [clCell, jointCond]
    have hCne : (Finset.univ.filter (fun z => C z = q.1)).Nonempty := by
      obtain ⟨z, hz⟩ := hne
      have hz' : C z = q.1 ∧ L z = q.2 := by simpa [clCell] using hz
      exact ⟨z, Finset.mem_filter.mpr ⟨Finset.mem_univ z, hz'.1⟩⟩
    have hQpos : ∀ y, 0 < jointCond w p C L q.1 q.2 y := by
      intro y
      rw [← hcell]
      exact cellCond_pos w p (clCell C L q) (fun z _ => hw z) hp hne y
    have hPpos : ∀ y, 0 < viewCond w p C q.1 y := by
      intro y
      unfold viewCond
      exact cellCond_pos w p (Finset.univ.filter (fun z => C z = q.1))
        (fun z _ => hw z) hp hCne y
    rw [weighted_cross_eq w p (clCell C L q) (viewCond w p C q.1) hWne,
        weighted_cross_eq w p (clCell C L q) (jointCond w p C L q.1 q.2) hWne]
    rw [hcell, crossEnt_self (jointCond w p C L q.1 q.2) hQpos, ← mul_sub,
        joint_gain_eq_kl w p C L q.1 q.2 hQpos hPpos]

-- ═══════════════════════════════════════════════════════════════════
-- §6. THE FINITE-SAMPLE FLOOR — a k-parameter fit manufactures k/n from noise
-- ═══════════════════════════════════════════════════════════════════

/-- The energy a linear smoother `P` captures on a target `y`: `yᵀ P y`, the quadratic form the
    residual ridge minimizes. -/
def fittedEnergy {n : ℕ} (P : Fin n → Fin n → ℝ) (y : Fin n → ℝ) : ℝ :=
  ∑ i, ∑ j, P i j * y i * y j

/-- A product with one distinguished factor. -/
theorem prod_single_factor {n : ℕ} (i : Fin n) (a b : ℝ) :
    (∏ k : Fin n, if k = i then a else b) = a * b ^ (n - 1) := by
  classical
  rw [← Finset.mul_prod_erase Finset.univ (fun k : Fin n => if k = i then a else b)
    (Finset.mem_univ i)]
  rw [if_pos rfl]
  congr 1
  have h : ∀ k ∈ Finset.univ.erase i, (if k = i then a else b) = b := by
    intro k hk
    rw [if_neg (Finset.ne_of_mem_erase hk)]
  rw [Finset.prod_congr rfl h, Finset.prod_const]
  congr 1
  rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]

/-- A product with two distinguished constant factors. -/
theorem prod_double_factor {n : ℕ} (i j : Fin n) (hij : i ≠ j) (a c b : ℝ) :
    (∏ k : Fin n, if k = i then a else if k = j then c else b)
      = a * c * b ^ (n - 2) := by
  classical
  rw [← Finset.mul_prod_erase Finset.univ
    (fun k : Fin n => if k = i then a else if k = j then c else b) (Finset.mem_univ i)]
  rw [if_pos rfl]
  have h1 : (∏ k ∈ Finset.univ.erase i,
      (if k = i then a else if k = j then c else b)) = c * b ^ (n - 2) := by
    have h : ∀ k ∈ Finset.univ.erase i,
        (if k = i then a else if k = j then c else b) = if k = j then c else b := by
      intro k hk
      rw [if_neg (Finset.ne_of_mem_erase hk)]
    rw [Finset.prod_congr rfl h]
    rw [← Finset.mul_prod_erase (Finset.univ.erase i)
      (fun k : Fin n => if k = j then c else b) (a := j) (by simp [hij.symm])]
    rw [if_pos rfl]
    have h2 : (∏ k ∈ (Finset.univ.erase i).erase j,
        (if k = j then c else b)) = b ^ (n - 2) := by
      rw [Finset.prod_congr rfl (fun k hk => by
        rw [if_neg (Finset.ne_of_mem_erase hk)])]
      rw [Finset.prod_const]
      congr 1
      simp [Finset.card_erase_of_mem, hij.symm, Nat.sub_sub]
    rw [h2]
  rw [h1]
  ring

/-- A product with two distinguished dependent factors. -/
theorem prod_two_functions {n : ℕ} (i j : Fin n) (hij : i ≠ j) (f : Fin n → ℝ) :
    (∏ k : Fin n, if k = i then f k else if k = j then f k else 1) = f i * f j := by
  classical
  rw [← Finset.mul_prod_erase Finset.univ
    (fun k : Fin n => if k = i then f k else if k = j then f k else 1) (Finset.mem_univ i)]
  rw [if_pos rfl]
  have h1 : (∏ k ∈ Finset.univ.erase i,
      (if k = i then f k else if k = j then f k else 1)) = f j := by
    have h : ∀ k ∈ Finset.univ.erase i,
        (if k = i then f k else if k = j then f k else 1) = if k = j then f k else 1 := by
      intro k hk
      rw [if_neg (Finset.ne_of_mem_erase hk)]
    rw [Finset.prod_congr rfl h]
    rw [← Finset.mul_prod_erase (Finset.univ.erase i)
      (fun k : Fin n => if k = j then f k else 1) (a := j) (by simp [hij.symm])]
    rw [if_pos rfl]
    have h2 : (∏ k ∈ (Finset.univ.erase i).erase j,
        (if k = j then f k else 1)) = 1 := by
      rw [Finset.prod_congr rfl (fun k hk => by
        rw [if_neg (Finset.ne_of_mem_erase hk)])]
      simp
    rw [h2, mul_one]
  rw [h1]

/-- A one-coordinate square summed over all reindexings. -/
theorem sum_comp_sq {n : ℕ} (y : Fin n → ℝ) (i : Fin n) :
    (∑ f : Fin n → Fin n, y (f i) ^ 2) = (n : ℝ) ^ (n - 1) * ∑ t, y t ^ 2 := by
  classical
  calc
    (∑ f : Fin n → Fin n, y (f i) ^ 2)
        = ∑ f : Fin n → Fin n, ∏ k : Fin n, (if k = i then y (f k) ^ 2 else 1) := by
          refine Finset.sum_congr rfl (fun f _ => ?_)
          rw [Finset.prod_ite_eq_of_mem' Finset.univ i (fun k => y (f k) ^ 2)
            (Finset.mem_univ i)]
    _ = ∑ f ∈ Fintype.piFinset (fun _ : Fin n => (Finset.univ : Finset (Fin n))),
          ∏ k : Fin n, (if k = i then y (f k) ^ 2 else 1) := by
          rw [Fintype.piFinset_univ]
    _ = ∏ k : Fin n, ∑ t, (if k = i then y t ^ 2 else 1) :=
          Finset.sum_prod_piFinset (κ := Fin n) (ι := Fin n) Finset.univ
            (fun k t => if k = i then y t ^ 2 else 1)
    _ = ∏ k : Fin n, (if k = i then (∑ t, y t ^ 2) else (n : ℝ)) := by
          refine Finset.prod_congr rfl (fun k _ => ?_)
          by_cases hk : k = i
          · simp [hk]
          · simp [hk, Finset.card_univ]
    _ = (∑ t, y t ^ 2) * (n : ℝ) ^ (n - 1) := prod_single_factor i _ _
    _ = (n : ℝ) ^ (n - 1) * ∑ t, y t ^ 2 := by ring

/-- A two-coordinate product summed over all reindexings. -/
theorem sum_comp_mul {n : ℕ} (y : Fin n → ℝ) (i j : Fin n) (hij : i ≠ j) :
    (∑ f : Fin n → Fin n, y (f i) * y (f j))
      = (n : ℝ) ^ (n - 2) * (∑ t, y t) * (∑ t, y t) := by
  classical
  calc
    (∑ f : Fin n → Fin n, y (f i) * y (f j))
        = ∑ f : Fin n → Fin n,
            ∏ k : Fin n, (if k = i then y (f k) else if k = j then y (f k) else 1) := by
          refine Finset.sum_congr rfl (fun f _ => ?_)
          rw [prod_two_functions i j hij (fun k => y (f k))]
    _ = ∑ f ∈ Fintype.piFinset (fun _ : Fin n => (Finset.univ : Finset (Fin n))),
          ∏ k : Fin n, (if k = i then y (f k) else if k = j then y (f k) else 1) := by
          rw [Fintype.piFinset_univ]
    _ = ∏ k : Fin n, ∑ t, (if k = i then y t else if k = j then y t else 1) :=
          Finset.sum_prod_piFinset (κ := Fin n) (ι := Fin n) Finset.univ
            (fun k t => if k = i then y t else if k = j then y t else 1)
    _ = ∏ k : Fin n,
          (if k = i then (∑ t, y t) else if k = j then (∑ t, y t) else (n : ℝ)) := by
          refine Finset.prod_congr rfl (fun k _ => ?_)
          by_cases hki : k = i
          · simp [hki]
          · by_cases hkj : k = j
            · simp [hkj]
            · simp [hki, hkj, Finset.card_univ]
    _ = (∑ t, y t) * (∑ t, y t) * (n : ℝ) ^ (n - 2) :=
          prod_double_factor i j hij _ _ _
    _ = (n : ℝ) ^ (n - 2) * (∑ t, y t) * (∑ t, y t) := by ring

/-- **The finite-sample optimism of a linear fit.** Resample the target coordinates independently
    and uniformly from the empirical multiset: the bootstrap null in which the target carries no
    information about position. If the target is centered, the average fitted energy `yᵀ P y` over
    all `n^n` resamplings is `tr(P) · S² / n`, with `S² = Σ yᵢ²`. For a rank-`k` smoother
    `tr P = k`, so the fit captures a `k/n` fraction of the target energy from noise. This is the
    finite-sample companion to `total_gain_le_cond_info`: the ceiling says a view with no
    conditional information has zero true gain, and this says a `k`-parameter fit on `n` samples
    nevertheless displays `k/n` in-sample. -/
theorem mean_fittedEnergy_null {n : ℕ} (hn : 2 ≤ n) (P : Fin n → Fin n → ℝ) (y : Fin n → ℝ)
    (hy : ∑ i, y i = 0) :
    (∑ f : Fin n → Fin n, fittedEnergy P (fun i => y (f i))) / (n : ℝ) ^ n
      = (∑ i, P i i) * (∑ i, y i ^ 2) / n := by
  classical
  have hswap : (∑ f : Fin n → Fin n, fittedEnergy P (fun i => y (f i)))
      = ∑ i, ∑ j, P i j * (∑ f : Fin n → Fin n, y (f i) * y (f j)) := by
    unfold fittedEnergy
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    calc
      (∑ f : Fin n → Fin n, P i j * (fun i => y (f i)) i * (fun i => y (f i)) j)
          = ∑ f : Fin n → Fin n, P i j * (y (f i) * y (f j)) := by
            refine Finset.sum_congr rfl (fun f _ => by ring)
      _ = P i j * ∑ f : Fin n → Fin n, y (f i) * y (f j) := by
            rw [Finset.mul_sum]
  have hA : ∀ i j : Fin n, (∑ f : Fin n → Fin n, y (f i) * y (f j))
      = if i = j then (n : ℝ) ^ (n - 1) * (∑ t, y t ^ 2)
        else (n : ℝ) ^ (n - 2) * (∑ t, y t) * (∑ t, y t) := by
    intro i j
    by_cases hij : i = j
    · subst hij
      rw [if_pos rfl]
      simpa [sq] using sum_comp_sq y i
    · rw [if_neg hij, sum_comp_mul y i j hij]
  have hinner : ∀ i : Fin n,
      (∑ j, P i j * (∑ f : Fin n → Fin n, y (f i) * y (f j)))
        = P i i * ((n : ℝ) ^ (n - 1) * (∑ t, y t ^ 2)) := by
    intro i
    rw [Finset.sum_eq_single i]
    · rw [hA i i, if_pos rfl]
    · intro j _ hji
      rw [hA i j, if_neg (Ne.symm hji)]
      simp [hy]
    · intro hi
      exact absurd (Finset.mem_univ i) hi
  have hsum : (∑ i, ∑ j, P i j * (∑ f : Fin n → Fin n, y (f i) * y (f j)))
      = (∑ i, P i i) * ((n : ℝ) ^ (n - 1) * (∑ t, y t ^ 2)) := by
    simp_rw [hinner]
    rw [Finset.sum_mul]
  rw [hswap, hsum]
  have h1 : 1 ≤ n := le_trans (by norm_num) hn
  have hn0 : (n : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt (Nat.lt_of_lt_of_le (by norm_num) hn))
  have hpow : (n : ℝ) ^ n = (n : ℝ) ^ (n - 1) * n := by
    rw [← pow_succ, Nat.sub_add_cancel h1]
  rw [hpow]
  have hpn : (n : ℝ) ^ (n - 1) ≠ 0 := pow_ne_zero _ hn0
  field_simp [hn0, hpn]

-- ═══════════════════════════════════════════════════════════════════
-- §7. THE RECALIBRATION CEILING — a head on the base's own read cannot rerank
-- ═══════════════════════════════════════════════════════════════════

/-- **A mean-one tilt is base-unbiased.** For a base `q` and a positive ratio `R` that keeps the
    base's mass (`∑ q R = 1`), the base-expected log-ratio `∑ q log R` is at most zero. This is
    Jensen on `log x ≤ x - 1`: a tilt is a redistribution of the base's mass, so it cannot raise
    the base's own score. The product form is `R = 1` at the null, so its null cost is exactly
    zero, and every bit it shows is a fluctuation between the base and the truth. -/
theorem tilt_base_log_nonpos {n : ℕ} (q R : Fin n → ℝ)
    (hq : ∀ y, 0 < q y) (hR : ∀ y, 0 < R y)
    (hq1 : ∑ y, q y = 1) (hR1 : ∑ y, q y * R y = 1) :
    ∑ y, q y * Real.log (R y) ≤ 0 := by
  have h : ∀ y, Real.log (R y) ≤ R y - 1 := fun y => Real.log_le_sub_one_of_pos (hR y)
  calc
    (∑ y, q y * Real.log (R y)) ≤ ∑ y, q y * (R y - 1) := by
      refine Finset.sum_le_sum (fun y _ => ?_)
      exact mul_le_mul_of_nonneg_left (h y) (le_of_lt (hq y))
    _ = ∑ y, (q y * R y - q y) := by
      refine Finset.sum_congr rfl (fun y _ => by ring)
    _ = ∑ y, q y * R y - ∑ y, q y := by
      rw [Finset.sum_sub_distrib]
    _ = 0 := by
      rw [hR1, hq1]
      ring

/-- **The only mean-one tilt with zero base cost is the identity.** If `∑ q log R = 0` then `R = 1`
    on the support. So a tilt that moves mass anywhere strictly lowers the base's own score: the
    null of the product form is not merely a local optimum, it is the unique zero. -/
theorem tilt_base_log_eq_zero_iff {n : ℕ} (q R : Fin n → ℝ)
    (hq : ∀ y, 0 < q y) (hR : ∀ y, 0 < R y)
    (hq1 : ∑ y, q y = 1) (hR1 : ∑ y, q y * R y = 1) :
    (∑ y, q y * Real.log (R y) = 0) ↔ ∀ y, R y = 1 := by
  have hzero : ∑ y, q y * (R y - 1) = 0 := by
    calc
      (∑ y, q y * (R y - 1)) = ∑ y, (q y * R y - q y) := by
        refine Finset.sum_congr rfl (fun y _ => by ring)
      _ = ∑ y, q y * R y - ∑ y, q y := by
        rw [Finset.sum_sub_distrib]
      _ = 0 := by
        rw [hR1, hq1]
        ring
  constructor
  · intro hsum
    by_contra hne
    obtain ⟨y₀, hy₀⟩ := not_forall.mp hne
    have hle : ∀ y ∈ (Finset.univ : Finset (Fin n)),
        q y * Real.log (R y) ≤ q y * (R y - 1) := by
      intro y _
      exact mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (hR y)) (le_of_lt (hq y))
    have hlt : ∃ y ∈ (Finset.univ : Finset (Fin n)),
        q y * Real.log (R y) < q y * (R y - 1) := by
      refine ⟨y₀, Finset.mem_univ _, ?_⟩
      exact mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos (hR y₀) hy₀) (hq y₀)
    have hsum_lt : (∑ y, q y * Real.log (R y)) < ∑ y, q y * (R y - 1) :=
      Finset.sum_lt_sum hle hlt
    rw [hzero] at hsum_lt
    linarith
  · intro h1
    refine Finset.sum_eq_zero (fun y _ => ?_)
    rw [h1 y, Real.log_one]
    ring

/-- **The gain is the covariance between the tilt and the density ratio.** The gain of a mean-one
    tilt over the truth, `∑ p log R`, is at most `∑ (p - q) log R`: the base's own share is
    non-positive by `tilt_base_log_nonpos`. So a tilt gains only where the truth differs from the
    base, weighted by how far the tilt moves the log-odds there. If the truth is the base, every
    tilt loses. -/
theorem tilt_gain_le_covariance {n : ℕ} (p q R : Fin n → ℝ)
    (hq : ∀ y, 0 < q y) (hR : ∀ y, 0 < R y)
    (hq1 : ∑ y, q y = 1) (hR1 : ∑ y, q y * R y = 1) :
    ∑ y, p y * Real.log (R y) ≤ ∑ y, (p y - q y) * Real.log (R y) := by
  have h := tilt_base_log_nonpos q R hq hR hq1 hR1
  have hsplit : ∑ y, (p y - q y) * Real.log (R y)
      = ∑ y, p y * Real.log (R y) - ∑ y, q y * Real.log (R y) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun y _ => by ring)
  rw [hsplit]
  linarith

/-- **A feature monotone in the base preserves the ranking.** If `f` is nondecreasing in `q`, then
    the tilt `q · exp (θ f)` with `θ ≥ 0` is strictly increasing in `q`, so it cannot reverse or
    reorder any pair. A head whose feature moves with the base's own score is a recalibration, not
    a reranker. For `θ ≤ 0` the same argument gives the reverse order, which is no better. -/
theorem rank_preserved_of_monotone_feature {n : ℕ} (q f : Fin n → ℝ)
    (hq : ∀ y, 0 < q y) (hf : ∀ y₁ y₂, q y₁ ≤ q y₂ → f y₁ ≤ f y₂)
    {θ : ℝ} (hθ : 0 ≤ θ) :
    ∀ y₁ y₂, q y₁ < q y₂ →
      q y₁ * Real.exp (θ * f y₁) < q y₂ * Real.exp (θ * f y₂) := by
  intro y₁ y₂ hlt
  have hle : f y₁ ≤ f y₂ := hf y₁ y₂ (le_of_lt hlt)
  have hexp : Real.exp (θ * f y₁) ≤ Real.exp (θ * f y₂) :=
    Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hle hθ)
  have hpos1 : 0 < Real.exp (θ * f y₁) := Real.exp_pos _
  calc
    q y₁ * Real.exp (θ * f y₁) < q y₂ * Real.exp (θ * f y₁) :=
      mul_lt_mul_of_pos_right hlt hpos1
    _ ≤ q y₂ * Real.exp (θ * f y₂) :=
      mul_le_mul_of_nonneg_left hexp (le_of_lt (hq y₂))

/-- **A tie the feature does not break cannot be broken.** If two candidates have the same base
    score and the same feature value, every tilt gives them the same read. So the head's power to
    fix a ranking error on a pair is exactly its power to make the feature differ there: no
    feature, no reranking. -/
theorem tilt_same_of_same {n : ℕ} (q f : Fin n → ℝ) (θ : ℝ) {y₁ y₂ : Fin n}
    (hq : q y₁ = q y₂) (hf : f y₁ = f y₂) :
    q y₁ * Real.exp (θ * f y₁) = q y₂ * Real.exp (θ * f y₂) := by
  rw [hq, hf]

/-- **A sum of logs of one base is monotone in that base.** With nonnegative total weight, the
    consensus feature `∑ k, θ k * log (q y)` is nondecreasing in `q`. This is the feature the
    twelve experts collapse to when each of them reads the base itself. -/
theorem sum_log_monotone {m n : ℕ} (q : Fin n → ℝ) (hq : ∀ y, 0 < q y) (θ : Fin m → ℝ)
    (hθ : 0 ≤ ∑ k, θ k) :
    ∀ y₁ y₂, q y₁ ≤ q y₂ →
      (∑ k, θ k * Real.log (q y₁)) ≤ ∑ k, θ k * Real.log (q y₂) := by
  intro y₁ y₂ hle
  have hlog : Real.log (q y₁) ≤ Real.log (q y₂) := Real.log_le_log (hq y₁) hle
  calc
    (∑ k, θ k * Real.log (q y₁)) = (∑ k, θ k) * Real.log (q y₁) := by
      rw [Finset.sum_mul]
    _ ≤ (∑ k, θ k) * Real.log (q y₂) :=
      mul_le_mul_of_nonneg_left hlog hθ
    _ = ∑ k, θ k * Real.log (q y₂) := by
      rw [Finset.sum_mul]

/-- **A consensus head is a power of the base.** If every expert reads the base itself,
    `p k y = q y`, the tilted read is `q^(1 + ∑ θ)`, so with nonnegative total weight it preserves
    the base's ranking. A head on agreeing experts is a temperature, and a temperature does not
    rerank. -/
theorem consensus_head_rank_preserved {m n : ℕ} (q : Fin n → ℝ) (hq : ∀ y, 0 < q y)
    (p : Fin m → Fin n → ℝ) (hp : ∀ k y, p k y = q y)
    (θ : Fin m → ℝ) (hθ : 0 ≤ ∑ k, θ k) :
    ∀ y₁ y₂, q y₁ < q y₂ →
      q y₁ * Real.exp (∑ k, θ k * Real.log (p k y₁))
        < q y₂ * Real.exp (∑ k, θ k * Real.log (p k y₂)) := by
  have hf : ∀ y₁ y₂, q y₁ ≤ q y₂ →
      (∑ k, θ k * Real.log (p k y₁)) ≤ ∑ k, θ k * Real.log (p k y₂) := by
    intro y₁ y₂ hle
    simpa [hp] using sum_log_monotone q hq θ hθ y₁ y₂ hle
  simpa using rank_preserved_of_monotone_feature q
    (fun y => ∑ k, θ k * Real.log (p k y)) hq hf (θ := 1) (by norm_num)

-- ═══════════════════════════════════════════════════════════════════
-- §8. THE EXPERT CEILING — no weighting of a fixed read set beats its per-token best
-- ═══════════════════════════════════════════════════════════════════

/-- **The expert ceiling.** A convex weighting of experts is at most the best expert at every
    token: `∑ w y k · p k y ≤ max k, p k y`. The weighting may depend on the token `y` itself, so
    the statement covers even an oracle that knows the answer and puts all weight on the best
    expert; a causal gate is the special case where the weight reads only the context. Read as a
    bound on bits, no per-token weighting of a fixed read set can go below the sum of each token's
    best expert. The measured per-token minimum over the twelve count reads is `1.1070 b/B`, which
    is above the `0.9 b/B` target: a target below the ceiling needs a read outside the set, not a
    better weight. -/
theorem mixture_le_best_expert {m n : ℕ} (hm : 0 < m) (p : Fin m → Fin n → ℝ)
    (w : Fin n → Fin m → ℝ) (hw : ∀ y k, 0 ≤ w y k) (hw1 : ∀ y, ∑ k, w y k = 1)
    (y : Fin n) :
    ∃ k, ∑ j, w y j * p j y ≤ p k y := by
  obtain ⟨k, -, hk⟩ := Finset.exists_max_image (Finset.univ : Finset (Fin m))
    (fun k => p k y) ⟨⟨0, hm⟩, Finset.mem_univ _⟩
  refine ⟨k, ?_⟩
  calc
    (∑ j, w y j * p j y) ≤ ∑ j, w y j * p k y :=
      Finset.sum_le_sum (fun j _ =>
        mul_le_mul_of_nonneg_left (hk j (Finset.mem_univ _)) (hw y j))
    _ = p k y := by rw [← Finset.sum_mul, hw1 y, one_mul]

/-- **The ceiling in bits.** The negative log-likelihood of any convex weighting is at least the
    negative log-likelihood of the best expert at that token. This is `mixture_le_best_expert`
    through the monotonicity of `log`: the ceiling is a statement about the read set, not about
    the mixer, and fitting the weights cannot move it. -/
theorem mixture_nll_ge_best_expert {m n : ℕ} (hm : 0 < m) (p : Fin m → Fin n → ℝ)
    (w : Fin n → Fin m → ℝ) (hw : ∀ y k, 0 ≤ w y k) (hw1 : ∀ y, ∑ k, w y k = 1)
    (hp : ∀ k y, 0 < p k y) (y : Fin n) :
    ∃ k, -Real.log (p k y) ≤ -Real.log (∑ j, w y j * p j y) := by
  obtain ⟨k, hk⟩ := mixture_le_best_expert hm p w hw hw1 y
  refine ⟨k, ?_⟩
  have hj : ∃ j, 0 < w y j := by
    by_contra h
    have hnot : ∀ j, ¬ 0 < w y j := not_exists.mp h
    have hzero : ∑ j, w y j = 0 :=
      Finset.sum_eq_zero (fun j _ => le_antisymm (not_lt.mp (hnot j)) (hw y j))
    linarith [hw1 y]
  obtain ⟨j, hjpos⟩ := hj
  have hmixpos : 0 < ∑ j, w y j * p j y :=
    Finset.sum_pos' (fun j _ => mul_nonneg (hw y j) (le_of_lt (hp j y)))
      ⟨j, Finset.mem_univ _, mul_pos hjpos (hp j y)⟩
  have hlog := Real.log_le_log hmixpos hk
  linarith
