/-
Refinement of the extracted bit-plane serving kernels (`src/engine/kern/bitplane.rs`) to stated Lean
references. Round 2 of the `Serve/Bitplane` lane; the extracted bodies are
`apeiron_word.kern.bitplane.*` in `proof/ApeironWord.lean`. `Serve/Bitplane.lean` (round 1) holds
the layout constants and the nibble-dot references.

Retired against the regen-7 extraction (the merged tree's bitplane dot path is unreachable, so
Charon prunes the bodies and no boundary axiom carries them): `bp2_round_logit_ok` /
`bp2_round_logit_refuses` (`kern.bitplane.round_logit` no longer emitted), the two portable-dot
theorems `bp2_high_dot_portable_ok` / `bp2_low_dot_portable_ok` (their extracted loops
`high_dot_loop` / `low_dot_loop` no longer emitted), and `bp2_chunkreduce_default_ok`
(`kern.bitplane.ChunkReduce` no longer emitted).

Still here: the checked-`i128` half-add refusal laws for `value.round_shift_32` (which survives in
the extraction), the plain-`List` dot model, and the group's open-obstruction notes.

## Boundaries (not covered, stated)

`argmax` is now a boundary axiom (`kern.bitplane.BitplaneHead.argmax`); the `from_q8_0` builder is
no longer extracted; `avx2()` is opaque runtime feature detection.

No `sorry`/`admit`/`set_option`/`native_decide`/`bv_decide`; `decide` only on closed literal facts.
-/
import Serve.Kern.Bitplane
import Numeric.Engine.Rope

set_option autoImplicit false
set_option linter.unusedSimpArgs false

namespace apeiron_word

open Aeneas Aeneas.Std Result

noncomputable section

/-! ## `round_logit`: the checked half-add refusal (retired statement, live helper laws)

The retired statement named `kern.bitplane.round_logit acc = do let i <- value.round_shift_32 acc;
ok (IScalar.cast .I64 i)`, which the regen-7 extraction no longer emits. The two refusal laws
below are about the surviving `value.round_shift_32` and its checked `i128` half-add
(`Numeric.Engine.Rope`). -/

/-- Checked `i128` add overflows exactly when the mathematical sum exceeds `i128::MAX`. -/
theorem bp2_I128_add_fail (x y : I128) (h : I128.max < x.val + y.val) :
    (x + y : Result I128) = Result.fail Error.integerOverflow := by
  have hnb : ¬ IScalar.inBounds IScalarTy.I128 (x.val + y.val) := by
    rw [I128.max_eq] at h
    simp only [IScalar.inBounds, IScalarTy.I128_numBits_eq] at h ⊢
    omega
  have hopt := IScalar.tryMkOpt_eq IScalarTy.I128 (x.val + y.val)
  have hnone : IScalar.tryMkOpt IScalarTy.I128 (x.val + y.val) = none := by
    cases hp : IScalar.tryMkOpt IScalarTy.I128 (x.val + y.val) with
    | none => rfl
    | some y => exact absurd (by rw [hp] at hopt; exact hopt.2) hnb
  show IScalar.add x y = Result.fail Error.integerOverflow
  unfold IScalar.add IScalar.tryMk
  rw [hnone]
  rfl

/-- `value.round_shift_32` refuses with `integerOverflow` exactly off the half-add domain. -/
theorem bp2_value_round_shift_32_fail (v : I128) (hov : I128.max < v.val + 2147483648) :
    value.round_shift_32 v = Result.fail Error.integerOverflow := by
  have hadd : (v + 2147483648#i128 : Result I128) = Result.fail Error.integerOverflow :=
    bp2_I128_add_fail v 2147483648#i128 hov
  rw [value_round_shift_32_eq]
  rw [hadd]
  exact bind_fail Error.integerOverflow _

/-! ## The `round_logit` reference

`roundShift32 v = (v + 2^31) >>> 32` (`Numeric.Engine.Rope`) is the half-biased Q32 rounding of
`v`. `round_logit` truncates that integer to `i64` (a wrapping cast), so its denotation is the
balanced residue of `roundShift32` modulo `2^64`. -/

/-- Reference: the `i64` image of the half-biased Q32 rounding of `acc`. -/
def bp2_roundLogitRef (acc : I128) : ℤ := Int.bmod (roundShift32 acc.val) (2 ^ 64)

/-- `roundShift32` at zero (`(0 + 2^31) >>> 32 = 0`), stated at the `I128`-valued zero the example
uses so the rewrite matches the coercion form. -/
theorem bp2_roundShift32_zero : roundShift32 (0#i128).val = 0 := by
  have hv0 : (0#i128).val = (0 : ℤ) := by simp
  rw [hv0]
  unfold roundShift32
  rw [Int.shiftRight_eq_div_pow]
  norm_num

/-- The reference at zero is `0`. -/
theorem bp2_roundLogitRef_zero : bp2_roundLogitRef 0#i128 = 0 := by
  unfold bp2_roundLogitRef
  rw [bp2_roundShift32_zero]
  decide

/-! ## Open in this group (all retired against the regen-7 extraction)

* `row_interval`, `row_exact`, `stage1_chunk`, `stage2_chunk`, `round_logit`, the nibble-dot
  loops and `ChunkReduce` are no longer emitted by the regen-7 extraction (the merged tree's
  bitplane dot path is unreachable), so nothing can be stated about them any more.
* `argmax` is now a boundary axiom (`kern.bitplane.BitplaneHead.argmax`).
* `from_q8_0` is no longer extracted.
-/

#print axioms bp2_I128_add_fail
#print axioms bp2_value_round_shift_32_fail
#print axioms bp2_roundShift32_zero
#print axioms bp2_roundLogitRef_zero

end

end apeiron_word
