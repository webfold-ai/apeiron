/-
The per-128 scale-group fold law of the PQ2_0 integer-dot GEMV
(`gpu::simt::dp4a::gemv_dp4a_pq2_module`).

The kernel folds one PQ2_0 scale group (128 weights, the 34-byte block, one `f16 d`) as
`d·(Σ₁₂₈ q·x) − d·(Σ₁₂₈ x)`: four 32-wide DP4A sub-sums of `Σ q·xq`, each multiplied by its
sub-block's activation scale `sx`, one multiply by `d`, and the true activation sums subtracted
under the same `d`. `lo = −d` is formed in the kernel; no weight value `d·(q−1)` is formed and no
second scale word exists. This module states that group term in the kernel's shape and proves it
is the signed sum `Σ (q−1)·d·x` the CPU fold `chart_fold_pq2_row` computes
([`chartFoldRef`]), in three forms:

* `dp4a_group_fold_int`: the exact integer identity over one group, with the two sums split into
  the four 32-wide sub-sums — the integer form of the dot-product factorization that
  `Numeric.Matvec.ChartDot` states as `chart_factor`, at `W = M = d`;
* `dp4a_group_term_eq`: the kernel's real-arithmetic term equals the signed sum whenever the
  activation quantization is exact on the group (`sx_b·xq_i = x_i`);
* `chartFoldRef_group_eq`: the CPU fold's `ZMod (2^64)` reference over one block is
  `d·((Σ q·x) − (Σ x))`, the form the kernel's epilogue takes.

The axiom cone is `{propext, Classical.choice, Quot.sound}`; no `sorry`, no `axiom`, no `decide`
over an extracted body.
-/
import Numeric.Dequant.Pq2ChartFold

set_option linter.apeiron.notation false
set_option linter.apeiron.citation false

namespace apeiron_word

open Aeneas Aeneas.Std Result

noncomputable section

/-- Lane `j` of sub-block `b` of a scale group: lane `32·b + j`. -/
def grp (b : Fin 4) (j : Fin 32) : Fin 128 := ⟨32 * b.val + j.val, by omega⟩

/-- The sub-block of lane `i`: `i / 32`. -/
def sub4 (i : Fin 128) : Fin 4 := ⟨i.val / 32, by omega⟩

@[simp] theorem grp_val (b : Fin 4) (j : Fin 32) : (grp b j).val = 32 * b.val + j.val := rfl

@[simp] theorem grp_div (b : Fin 4) (j : Fin 32) : (grp b j).val / 32 = b.val := by
  simp only [grp_val]
  omega

theorem sub4_grp (b : Fin 4) (j : Fin 32) : sub4 (grp b j) = b := by
  apply Fin.ext
  simp only [sub4, grp_val]
  omega

/-- The lanes of a scale group, as the four sub-blocks: `(b, j) ↦ 32·b + j`. -/
def pairGrp : Fin 4 × Fin 32 ≃ Fin 128 where
  toFun p := grp p.1 p.2
  invFun i := (sub4 i, ⟨i.val % 32, by omega⟩)
  left_inv := by
    rintro ⟨b, j⟩
    apply Prod.ext
    · apply Fin.ext
      simp [grp, sub4]
      omega
    · apply Fin.ext
      simp [grp]
  right_inv i := by
    apply Fin.ext
    simp [grp, sub4]
    omega

/-- A sum over the group is the sum over its four sub-blocks, for any additive target. -/
theorem sum_group_eq {M : Type*} [AddCommMonoid M] (f : Fin 128 → M) :
    (∑ b : Fin 4, ∑ j : Fin 32, f (grp b j)) = ∑ i : Fin 128, f i := by
  calc (∑ b : Fin 4, ∑ j : Fin 32, f (grp b j))
      = ∑ p : Fin 4 × Fin 32, f (pairGrp p) :=
        (Fintype.sum_prod_type (f := fun p => f (pairGrp p))).symm
    _ = ∑ i : Fin 128, f i :=
        Fintype.sum_equiv pairGrp (fun p => f (pairGrp p)) f (fun _ => rfl)

/-- **The integer group fold.** Over the 128 lanes of one scale group, with the two sums taken as
the four 32-wide sub-sums the kernel accumulates: `Σ (d·q − d)·x = d·Σ q·x − d·Σ x`. -/
theorem dp4a_group_fold_int (d : ℤ) (q x : Fin 128 → ℤ) :
    (∑ i : Fin 128, (d * q i - d) * x i) =
      d * (∑ b : Fin 4, ∑ j : Fin 32, q (grp b j) * x (grp b j)) -
        d * (∑ b : Fin 4, ∑ j : Fin 32, x (grp b j)) := by
  rw [sum_group_eq (fun i => q i * x i), sum_group_eq (fun i => x i), Finset.mul_sum,
    Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The kernel's group term: `d·(Σ_b sx_b·Σ₃₂ q·xq) − d·(Σ₃₂ x)`, the four sub-blocks `b < 4`. -/
def dp4aGroupTerm (d : ℝ) (sx : Fin 4 → ℝ) (q xq : Fin 128 → ℤ) (x : Fin 128 → ℝ) : ℝ :=
  d * (∑ b : Fin 4, sx b * (∑ j : Fin 32, ((q (grp b j) * xq (grp b j) : ℤ) : ℝ))) -
    d * (∑ b : Fin 4, ∑ j : Fin 32, x (grp b j))

/-- **The signed sum** the CPU fold computes over one group: `Σ (q−1)·d·x`. -/
def signedFold (d : ℝ) (q : Fin 128 → ℤ) (x : Fin 128 → ℝ) : ℝ :=
  ∑ i : Fin 128, ((q i : ℝ) - 1) * d * x i

/-- **The fold law.** When the activation quantization is exact on the group (`sx_b·xq_i = x_i`
for lane `i` of sub-block `b`), the kernel's group term is the signed sum: the DP4A path forms
no weight value. -/
theorem dp4a_group_term_eq (d : ℝ) (sx : Fin 4 → ℝ) (q xq : Fin 128 → ℤ) (x : Fin 128 → ℝ)
    (hexact : ∀ i : Fin 128, sx (sub4 i) * (xq i : ℝ) = x i) :
    dp4aGroupTerm d sx q xq x = signedFold d q x := by
  unfold dp4aGroupTerm signedFold
  -- each sub-block's `sx_b · Σ q·xq` is `Σ q·x` on that sub-block
  have hqsum : (∑ b : Fin 4, sx b * (∑ j : Fin 32, ((q (grp b j) * xq (grp b j) : ℤ) : ℝ))) =
      ∑ i : Fin 128, (q i : ℝ) * x i := by
    rw [← sum_group_eq (fun i => (q i : ℝ) * x i)]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    push_cast
    rw [← hexact (grp b j), sub4_grp]
    ring
  rw [hqsum, sum_group_eq (fun i => x i), Finset.mul_sum, Finset.mul_sum,
    ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **The block of the CPU fold in the kernel's form.** Over one PQ2_0 block `b`, the CPU fold's
`ZMod (2^64)` reference for the 128 lanes `i = 128·b + l`, read in `pq2_0_block`'s order, is
`d·((Σ q·x) − (Σ x))` with the scale `d` of that block: the four DP4A sub-sums and the one
multiply the device epilogue performs. Lanes past `x` read as `0` on both sides. -/
theorem chartFoldRef_group_eq (raw : Slice U8) (x : Slice I64) (b : ℕ) :
    (∑ l ∈ Finset.range 128,
        (pq2_0Trit raw (128 * b + l) : ZMod (2 ^ 64)) *
          ((pq2_0ScaleRef raw b : ℤ) : ZMod (2 ^ 64)) * denote (x.val.getD (128 * b + l) 0#i64)) =
      ((pq2_0ScaleRef raw b : ℤ) : ZMod (2 ^ 64)) *
        ((∑ l ∈ Finset.range 128, (pq2_0Code raw b l : ZMod (2 ^ 64)) *
              denote (x.val.getD (128 * b + l) 0#i64)) -
          (∑ l ∈ Finset.range 128, denote (x.val.getD (128 * b + l) 0#i64))) := by
  have hcode : ∀ l ∈ Finset.range 128, pq2_0Trit raw (128 * b + l) = (pq2_0Code raw b l : ℤ) - 1 := by
    intro l hl
    have hl128 : l < 128 := Finset.mem_range.mp hl
    unfold pq2_0Trit
    rw [show (128 * b + l) / 128 = b by omega, show (128 * b + l) % 128 = l by omega]
  have hterm : ∀ l ∈ Finset.range 128,
      (pq2_0Trit raw (128 * b + l) : ZMod (2 ^ 64)) *
          ((pq2_0ScaleRef raw b : ℤ) : ZMod (2 ^ 64)) * denote (x.val.getD (128 * b + l) 0#i64) =
      ((pq2_0ScaleRef raw b : ℤ) : ZMod (2 ^ 64)) * (pq2_0Code raw b l : ZMod (2 ^ 64)) *
            denote (x.val.getD (128 * b + l) 0#i64) -
        ((pq2_0ScaleRef raw b : ℤ) : ZMod (2 ^ 64)) * denote (x.val.getD (128 * b + l) 0#i64) := by
    intro l hl
    rw [hcode l hl]
    push_cast
    ring
  rw [Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, mul_sub, Finset.mul_sum,
    Finset.mul_sum]
  refine congrArg (fun s => s - ∑ l ∈ Finset.range 128,
    ((pq2_0ScaleRef raw b : ℤ) : ZMod (2 ^ 64)) * denote (x.val.getD (128 * b + l) 0#i64)) ?_
  exact Finset.sum_congr rfl fun l _ => by ring

end

end apeiron_word
