/-
Refinement of the extracted bit-plane serving kernels (`nous/src/engine/kern/bitplane.rs`) to stated Lean
references. Round 2 of the `Serve/Bitplane` lane; the extracted bodies are
`apeiron_word.kern.bitplane.*` in `proof/ApeironWord.lean`. `Serve/Bitplane.lean` (round 1) holds
the layout constants and the nibble-dot references.

Retired against the regen-7 extraction (the merged tree's bitplane dot path is unreachable, so
Charon prunes the bodies and no boundary axiom carries them): `bp2_round_logit_ok` /
`bp2_round_logit_refuses` (`kern.bitplane.round_logit` no longer emitted), the two portable-dot
theorems `bp2_high_dot_portable_ok` / `bp2_low_dot_portable_ok` (their extracted loops
`high_dot_loop` / `low_dot_loop` no longer emitted), and `bp2_chunkreduce_default_ok`
(`kern.bitplane.ChunkReduce` no longer emitted).

* The exact `integerOverflow` refusal of the checked `i128` half-add inside
  `value.round_shift_32`, stated at that extracted body.
* The portable (`avx = false`) nibble dots RESTATED at the extracted loop bodies
  `high_dot_loop` / `low_dot_loop`, so their `#print axioms` does not reach the extraction axiom
  `kern.bitplane.x86.high_dot_avx2`.

`kern.bitplane.round_logit` (source lines 614-616) and `ChunkReduce` are not in the r23 extraction:
`argmax`, the only caller, is opaque (`crate::kern::bitplane::_::argmax` in `proof/regen.sh`), so
neither item is reachable from the root set. Their refinements are not restated here; the half-add
refusal they use is.

## Why the dots are stated at the loop, not at `high_dot ... false`

`def kern.bitplane.high_dot` has body
`do if avx then (let p <- as_ptr packed; let p1 <- as_ptr a; kern.bitplane.x86.high_dot_avx2 p p1)
      else kern.bitplane.high_dot_loop packed a 0#i32 0#usize`,
and `kern.bitplane.x86.high_dot_avx2` is an extraction `axiom` (an `unsafe` AVX2 body, source lines
714-721). `#print axioms` traverses the *body* of every definition named in a declaration's type or
value, so ANY theorem that names `kern.bitplane.high_dot` reports the axiom -- including the
reflexive `kern.bitplane.high_dot p a false = kern.bitplane.high_dot p a false` proved by `rfl`
(measured: `#print axioms` prints `[propext, Classical.choice, Quot.sound,
kern.bitplane.x86.high_dot_avx2]`). Consequently `word_high_dot_ok` / `word_low_dot_ok` in
`Serve/Bitplane.lean`, stated at `high_dot p a false`, cannot be made axiom-free without a change
to the extraction. The same holds for `row_interval`, `row_exact`, `stage1_chunk` and
`stage2_chunk`, whose extracted bodies call `kern.bitplane.high_dot s s1 false` directly, so no
closed-cone theorem about them is reachable either.

The executed `avx = false` arm IS `high_dot_loop packed a 0#i32 0#usize` (kernel iota on
`if false`), and that body is axiom-free. The theorems below prove exactly that body.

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

/-! ## The checked half-add refusal of `value.round_shift_32`

`value.round_shift_32` is the checked `i128` half-add `acc + 2^31` plus the shift
(`Numeric.Engine.Rope`). The refusal below is stated at that body; it does not name
`kern.bitplane.round_logit`, which the r23 root set leaves behind the opaque `argmax`
(`proof/regen.sh`). -/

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

/-! ## The portable (`avx = false`) nibble dots, at the extracted loop bodies

`word_high_dot_ok` / `word_low_dot_ok` in `Serve/Bitplane.lean` state the same denotation at
`high_dot p a false`, whose definition body names the extraction axiom
`kern.bitplane.x86.high_dot_avx2`; naming that definition in a statement drags the axiom into
`#print axioms` regardless of the proof. The theorems below restate the portable arm at the body
the `avx = false` branch actually executes, so the dependency set stays inside the closed cone. -/

/-- **`high_dot` at `avx = false`.** The extracted loop `high_dot_loop packed a 0 0` -- which is
the body of the portable branch of `high_dot` -- returns `ok` equal to the signed 4-bit dot of the
16 packed bytes with the 32 activations. -/
theorem bp2_high_dot_portable_ok (packed : Slice Std.U8) (a : Slice Std.I8)
    (hp : 16 ≤ packed.val.length) (ha : 32 ≤ a.val.length) :
    ∃ v : I32, kern.bitplane.high_dot_loop packed a 0#i32 0#usize = ok v ∧
      v.val = highDotAux packed.val a.val 16 := by
  have h : kern.bitplane.high_dot_loop packed a 0#i32 0#usize
      ⦃ r => r.val = highDotAux packed.val a.val 16 ⦄ := by
    apply high_dot_loop_spec packed a 0#i32 0#usize
    · simp [highDotAux]
    · simp
    · exact hp
    · exact ha
  rcases (WP.spec_equiv_exists _ _).1 h with ⟨y, hy, hyv⟩
  exact ⟨y, hy, hyv⟩

/-- **`low_dot` at `avx = false`.** The extracted loop `low_dot_loop packed a 0 0` -- the body of
the portable branch of `low_dot` -- returns `ok` equal to the unsigned 4-bit dot of the 16 packed
bytes with the 32 activations. -/
theorem bp2_low_dot_portable_ok (packed : Slice Std.U8) (a : Slice Std.I8)
    (hp : 16 ≤ packed.val.length) (ha : 32 ≤ a.val.length) :
    ∃ v : I32, kern.bitplane.low_dot_loop packed a 0#i32 0#usize = ok v ∧
      v.val = lowDotAux packed.val a.val 16 := by
  have h : kern.bitplane.low_dot_loop packed a 0#i32 0#usize
      ⦃ r => r.val = lowDotAux packed.val a.val 16 ⦄ := by
    apply low_dot_loop_spec packed a 0#i32 0#usize
    · simp [lowDotAux]
    · simp
    · exact hp
    · exact ha
  rcases (WP.spec_equiv_exists _ _).1 h with ⟨y, hy, hyv⟩
  exact ⟨y, hy, hyv⟩

/-! ## Open in this group (stated, with the obstruction)

* `row_interval`, `row_exact`, `stage1_chunk`, `stage2_chunk`: the extracted bodies call
  `kern.bitplane.high_dot s s1 false` (e.g. `row_interval_loop.body`), whose definition body names
  the extraction axiom `kern.bitplane.x86.high_dot_avx2` -- so any theorem naming them reports that
  axiom under `#print axioms` and cannot audit inside the closed cone. Additionally the `i128`
  accumulations (`hi + sc * i128::from(q.scales()[blk] * x_hi)`) are checked, and the Rust states
  their no-overflow condition only at the caller `argmax`, not in these bodies.
* `argmax`: not extracted as one plain function -- only `argmax.closure` plus a `Excl`-lock / `Vec`
  driver.
* `from_q8_0`: returns `Option (Arc BitplaneHead)`; its outer loop crosses `Arc::new` and
  `Excl::new`. Its inner packing loop `from_q8_0_loop0_loop0` is pure but has no theorem here.
-/

#print axioms bp2_I128_add_fail
#print axioms bp2_value_round_shift_32_fail
#print axioms bp2_high_dot_portable_ok
#print axioms bp2_low_dot_portable_ok

end

end apeiron_word
