import Substrate.Algebra.Neural.NullTransformer.Layers
import Mathlib.Tactic

/-!
# The attention-layer error of a bounded hot state and a carrier cold store

`bounded_state_exact_implies_card` (`Nous/Model/BoundedState.lean`) rules out an
exact bounded state below `2^n` values for needle queries. This module states the
bounded-error alternative: the read from a retained support `S` at a quantised
carrier differs from the full causal attention by

`2M · (total mass − kept mass) / total mass  +  s/2`

where `M` bounds the values and `s` is the carrier scale.

The two terms are the two proved bounds.

* `budget_attention_gap_is_context_free`
  (`Substrate/Algebra/Neural/NullTransformer/Layers.lean:767`): restricting the
  softmax to `S` and renormalising costs at most `2M` times the **dropped mass
  fraction**. No context length appears.
* `abs_weighted_average_sub_le` (below): if every kept value is within half a
  scale of its carrier read, the weighted average of the carrier values is
  within `s/2` of the weighted average of the values. This is the real-weight
  form of the stored-code bound `KvCarrier.dot_error` (the `KvCarrierRead`
  module, pending in item 672 PR 104, webfold-ai/apeiron), which bounds
  `|Σ q·e|` by `(s/2)·Σ|q|` for stored `Int` codes; the weights here are
  nonnegative reals, so `Σ|q| = Σ q` is the kept mass and the bound is `s/2`.

The composition is `attention_layer_error_le`, by the triangle inequality.

## What this does not cover

The carrier premise is on the **values**; quantising the keys changes the
weights and adds a term that is not bounded here. The bridge from the stored
`Int` codes of `KvCarrier.dot_error` (item 672 PR 104, pending) to the real
weights of `abs_weighted_average_sub_le` is the per-slot inequality `2·|read − x| ≤ s`, not
a theorem of this file. The token-level consequence (the emission margin) is
`SparseSelection.sparse_emits_same_token`, not reproduced here.
-/

namespace Nous
namespace Model
namespace BoundedStateError

/-- **The carrier term.** If every kept value is within half a scale of its
carrier read, the `w`-weighted average of the carrier values is within `s/2` of
the `w`-weighted average of the values, for any nonnegative weights with
positive kept mass. Time `O(|S|)`, space `O(1)`. -/
theorem abs_weighted_average_sub_le {ι : Type} (S : Finset ι) (w v cv : ι → ℝ) {s : ℝ}
    (hw : ∀ u ∈ S, 0 ≤ w u) (hpos : 0 < ∑ u ∈ S, w u)
    (h : ∀ u ∈ S, |cv u - v u| ≤ s / 2) :
    |(∑ u ∈ S, w u * cv u) / (∑ u ∈ S, w u)
        - (∑ u ∈ S, w u * v u) / (∑ u ∈ S, w u)| ≤ s / 2 := by
  rw [div_sub_div_same, ← Finset.sum_sub_distrib]
  have hW : 0 < ∑ u ∈ S, w u := hpos
  rw [abs_div, abs_of_pos hW, div_le_iff₀ hW]
  calc |∑ u ∈ S, (w u * cv u - w u * v u)|
      = |∑ u ∈ S, w u * (cv u - v u)| := by
        congr 1
        exact Finset.sum_congr rfl fun u _ => by ring
    _ ≤ ∑ u ∈ S, |w u * (cv u - v u)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ u ∈ S, w u * |cv u - v u| := by
        exact Finset.sum_congr rfl fun u hu => by
          rw [abs_mul, abs_of_nonneg (hw u hu)]
    _ ≤ ∑ u ∈ S, w u * (s / 2) :=
        Finset.sum_le_sum fun u hu => mul_le_mul_of_nonneg_left (h u hu) (hw u hu)
    _ = (∑ u ∈ S, w u) * (s / 2) := by rw [Finset.sum_mul]
    _ = s / 2 * (∑ u ∈ S, w u) := by rw [mul_comm]

/-- **The attention-layer total error.** The full causal read and the carrier
read of a retained support `S` differ by at most the dropped-mass term plus the
carrier term. `M` bounds the values, `s` is the carrier scale. -/
theorem attention_layer_error_le {n : Nat} (sc v cv : Fin n → ℝ) (S : Finset (Fin n))
    {M s : ℝ} (hsc : ∀ u, 0 ≤ sc u) (hv : ∀ u, |v u| ≤ M)
    (hS : 0 < ∑ u ∈ S, sc u)
    (hcarrier : ∀ u ∈ S, |cv u - v u| ≤ s / 2) :
    |Sanguine.AttentionSpinor.att sc v
        - (∑ u ∈ S, sc u * cv u) / (∑ u ∈ S, sc u)|
      ≤ 2 * M * ((∑ u, sc u) - ∑ u ∈ S, sc u) / (∑ u, sc u) + s / 2 := by
  have hbudget := Sanguine.NullTransformer.budget_attention_gap_is_context_free sc v S hsc hv hS
  have hcarrier' := abs_weighted_average_sub_le S sc v cv (fun u _ => hsc u) hS hcarrier
  have htri : |Sanguine.AttentionSpinor.att sc v
      - (∑ u ∈ S, sc u * cv u) / (∑ u ∈ S, sc u)|
      ≤ |Sanguine.AttentionSpinor.att sc v - (∑ u ∈ S, sc u * v u) / (∑ u ∈ S, sc u)|
        + |(∑ u ∈ S, sc u * v u) / (∑ u ∈ S, sc u)
          - (∑ u ∈ S, sc u * cv u) / (∑ u ∈ S, sc u)| := by
    have := abs_add_le (Sanguine.AttentionSpinor.att sc v - (∑ u ∈ S, sc u * v u) / (∑ u ∈ S, sc u))
      ((∑ u ∈ S, sc u * v u) / (∑ u ∈ S, sc u)
        - (∑ u ∈ S, sc u * cv u) / (∑ u ∈ S, sc u))
    have heq : Sanguine.AttentionSpinor.att sc v - (∑ u ∈ S, sc u * v u) / (∑ u ∈ S, sc u)
        + ((∑ u ∈ S, sc u * v u) / (∑ u ∈ S, sc u)
          - (∑ u ∈ S, sc u * cv u) / (∑ u ∈ S, sc u))
        = Sanguine.AttentionSpinor.att sc v - (∑ u ∈ S, sc u * cv u) / (∑ u ∈ S, sc u) := by ring
    rwa [heq] at this
  rw [abs_sub_comm] at hcarrier'
  exact le_trans htri (add_le_add hbudget hcarrier')

end BoundedStateError
end Model
end Nous
