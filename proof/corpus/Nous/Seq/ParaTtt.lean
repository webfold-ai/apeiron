import Nous.Seq.GatedDelta
import Mathlib.Tactic.Abel

/-!
# ParaTTT: the Picard step and the one-layer fixed point

The accelerated test-time-training layer of *ParaTTT: Parallelizing Test-Time Training Layers
with Deep Memories* (Loo, Tumma, Rusch, Lechner, Amini, Rus; arXiv 2610.38255).

The recurrent state is the weight set of a small MLP trained online. Token `t` decays the fast
weights and takes one gradient step, in both MLP layers, on `1/2 |f_W(k_t) - v_t|^2`; the layer
output is `f_{W_t}(q_t)`. The token-by-token recurrence is sequential. ParaTTT instead refines an
estimate `D` of the hidden pre-activation gradients: one round evaluates the hidden trajectory
from `D`, runs the readout exactly on the resulting features, back-propagates the feature
gradient into a new estimate, and mixes it in with damping `λ`:

`D ↦ D + λ • (G D - D)`,

where `G` is the whole recomputation (forward pass, readout, backward pass). The exact
recurrence's gradient sequence is a fixed point of `G`, so it is a fixed point of every round
(Proposition 1 of the paper).

This module states and proves the part of that story that is independent of the MLP's
particulars, and identifies the one-layer case with the gated delta rule of
`Nous.Seq.GatedDelta`:

* `picardRound_fixed`: a fixed point of the recomputation is fixed by every damped round;
* `picardRound_one`: undamped, one round is the recomputation;
* `picardRound_iterate_fixed`: iterating from a fixed point stays there;
* `oneLayer_picard_is_delta`: at memory depth one there is no hidden layer, so the recomputation
  is the gated delta-rule update and the Picard step is that update;
* `oneLayer_fixed_point_eq_recur`: a state the per-token delta update leaves fixed is the exact
  recurrence's state over any token sequence.

The refinement of the Q32.32 Rust bodies to these definitions is the extraction root
`proof/parattt_extract/`; this file is the canonical (word-free) statement.
-/

namespace Nous.Seq.ParaTtt

open Matrix
open Nous.Seq.GatedDelta

variable {dv dk : ℕ} {R : Type*} [CommRing R]

/-- One damped Picard round on a state space `X`: `D ↦ D + λ • (G D - D)`. -/
def picardRound {X : Type*} [AddCommGroup X] [Module R X] (lam : R) (G : X → X) (D : X) : X :=
  D + lam • (G D - D)

/-- A fixed point of the recomputation is a fixed point of every damped round. -/
theorem picardRound_fixed {X : Type*} [AddCommGroup X] [Module R X]
    {G : X → X} {D : X} (h : G D = D) (lam : R) : picardRound lam G D = D := by
  simp [picardRound, h]

/-- Undamped (`λ = 1`), one round is the recomputation. -/
theorem picardRound_one {X : Type*} [AddCommGroup X] [Module R X]
    (G : X → X) (D : X) : picardRound (1 : R) G D = G D := by
  simp only [picardRound, one_smul]
  abel

/-- Iterating a round from a fixed point stays there. -/
theorem picardRound_iterate_fixed {X : Type*} [AddCommGroup X] [Module R X]
    {G : X → X} {D : X} (h : G D = D) (lam : R) (n : ℕ) :
    (picardRound lam G)^[n] D = D := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [Function.iterate_succ_apply, picardRound_fixed h lam, ih]

/-- The one-layer memory's recomputation: with no hidden layer there is nothing to estimate, so
the readout pass is the gated delta-rule update itself. -/
def oneLayerRecompute (α β : R) (k : Fin dk → R) (v : Fin dv → R) :
    Matrix (Fin dv) (Fin dk) R → Matrix (Fin dv) (Fin dk) R :=
  fun S => affApply (stepAffine α β k v) S

/-- **The Picard step of a one-layer memory is the delta-rule update.** -/
theorem oneLayer_picard_is_delta (α β : R) (k : Fin dk → R) (v : Fin dv → R)
    (S : Matrix (Fin dv) (Fin dk) R) :
    picardRound (1 : R) (oneLayerRecompute α β k v) S =
      affApply (stepAffine α β k v) S :=
  picardRound_one _ _

/-- A state every token's step leaves unchanged is unchanged by the whole recurrence. -/
theorem recur_fixed (steps : List (AffineStep dv dk R)) (S : Matrix (Fin dv) (Fin dk) R)
    (h : ∀ s ∈ steps, affApply s S = S) : recur steps S = S := by
  induction steps with
  | nil => rfl
  | cons s rest ih =>
      simp only [recur, List.foldl_cons]
      rw [h s (by simp)]
      exact ih (fun x hx => h x (by simp [hx]))

/-- The gated delta-rule steps of a list of `(key, value)` tokens. -/
def deltaSteps (α β : R) (tokens : List ((Fin dk → R) × (Fin dv → R))) :
    List (AffineStep dv dk R) :=
  tokens.map (fun p => stepAffine α β p.1 p.2)

/-- **The one-layer fixed point is the exact recurrence.** If the readout update leaves `S`
unchanged at every token, then the token-by-token recurrence over the whole sequence leaves `S`
unchanged: the fixed point of the iteration is the recurrence's state. -/
theorem oneLayer_fixed_point_eq_recur (α β : R)
    (tokens : List ((Fin dk → R) × (Fin dv → R))) (S : Matrix (Fin dv) (Fin dk) R)
    (h : ∀ p ∈ tokens, affApply (stepAffine α β p.1 p.2) S = S) :
    recur (deltaSteps α β tokens) S = S := by
  apply recur_fixed
  intro s hs
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hs
  exact h p hp

end Nous.Seq.ParaTtt

#print axioms Nous.Seq.ParaTtt.picardRound_fixed
#print axioms Nous.Seq.ParaTtt.picardRound_one
#print axioms Nous.Seq.ParaTtt.picardRound_iterate_fixed
#print axioms Nous.Seq.ParaTtt.oneLayer_picard_is_delta
#print axioms Nous.Seq.ParaTtt.oneLayer_fixed_point_eq_recur
