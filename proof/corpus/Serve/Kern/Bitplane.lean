/-
Refinement of the extracted two-stage bit-plane argmax kernels (`nous/src/engine/kern/bitplane.rs`,
`BitplaneHead`) to stated Lean references. The extracted bodies are `apeiron_word.kern.bitplane.*`
in `proof/ApeironWord.lean`.

Covered here (integer / index / layout leaves): the `HALF` / `STAGE1_BLOCK_BYTES` /
`STAGE2_BLOCK_BYTES` layout constants, plus the plain-`List` nibble-dot model
(`highDotAux` / `lowDotAux`) and its bounds.

Retired against the regen-7 extraction (the merged tree's bitplane dot path is unreachable, so
Charon prunes the bodies and no boundary axiom carries them): `word_decode_f16_ok`,
`high_dot_loop_spec`, `low_dot_loop_spec`, `word_high_dot_ok`, `word_low_dot_ok`,
`word_block_ok` -- the corpus no longer states any of them; the scalar value lemmas and the
`highDotAux` / `lowDotAux` model below are the record of what those statements said.

Boundaries (not covered, stated): the whole `argmax` entry is a boundary axiom
(`kern.bitplane.BitplaneHead.argmax`) and is open in this group; `avx2()` is opaque feature
detection. The pooled `argmax` / `stage1_chunk` / `stage2_chunk` and the `from_q8_0` builder are
open (and no longer extracted).

No `sorry`/`admit`/`set_option`/`native_decide`/`bv_decide`. `decide` is used only on closed
literal facts, never on an extracted body.
-/
import Numeric.Dequant.Refinement

namespace apeiron_word

open Aeneas Aeneas.Std Result

noncomputable section

/-! ## Layout constants

`HALF = Q8_0_QK / 2 = 16`; `STAGE1_BLOCK_BYTES = 2 + HALF = 18` (2-byte f16 scale + 16-byte high
plane); `STAGE2_BLOCK_BYTES = HALF = 16` (low plane). -/

theorem word_HALF_eq : kern.bitplane.HALF = ok (16#usize) := by
  have h : kern.bitplane.HALF ⦃ z => z = (16#usize) ⦄ := by
    unfold kern.bitplane.HALF quant.Q8_0_QK
    step*
  rcases (Aeneas.Std.WP.spec_equiv_exists _ _).1 h with ⟨y, hy, hyv⟩
  rw [hyv] at hy
  exact hy

theorem word_STAGE1_BLOCK_BYTES_eq : kern.bitplane.STAGE1_BLOCK_BYTES = ok (18#usize) := by
  have h : kern.bitplane.STAGE1_BLOCK_BYTES ⦃ z => z = (18#usize) ⦄ := by
    unfold kern.bitplane.STAGE1_BLOCK_BYTES
    rw [word_HALF_eq]
    step*
  rcases (Aeneas.Std.WP.spec_equiv_exists _ _).1 h with ⟨y, hy, hyv⟩
  rw [hyv] at hy
  exact hy

theorem word_STAGE2_BLOCK_BYTES_eq : kern.bitplane.STAGE2_BLOCK_BYTES = ok (16#usize) := by
  unfold kern.bitplane.STAGE2_BLOCK_BYTES
  exact word_HALF_eq

/-! ## Nibble dots: the plain-`List` model (retired statements)

The extracted dots (`kern.bitplane.high_dot` / `low_dot`, `avx : Bool`, portable arm =
`high_dot_loop` / `low_dot_loop`) are no longer emitted by the regen-7 extraction, so the
theorems that stated them are retired; the model below is what they said. `high_dot` treats both
nibbles as signed 4-bit values, `low_dot` as unsigned; every product and partial sum stays inside
`i32`. -/

/-! ### Scalar value lemmas -/

/-- `U8 -> I8` heterogeneous cast of a nibble is the nibble. -/
lemma hcast_I8_val (n : U8) (hn : n.val < 16) :
    (UScalar.hcast .I8 n).val = (n.val : ℤ) := by
  rw [UScalar.hcast_val_eq, IScalarTy.I8_numBits_eq]
  apply Int.bmod_eq_of_le
  · norm_num
  · norm_num; omega

/-- `U8 -> I32` heterogeneous cast is the value. -/
lemma hcast_I32_val (n : U8) : (UScalar.hcast .I32 n).val = (n.val : ℤ) := by
  rw [UScalar.hcast_val_eq, IScalarTy.I32_numBits_eq]
  apply Int.bmod_eq_of_le
  · norm_num
  · have h := n.hBounds
    rw [UScalarTy.U8_numBits_eq] at h
    norm_num at h
    norm_num; omega

/-- `i8 -> i32` (`FromI32I8`) widening preserves the value. -/
lemma fromI32I8_val (x : I8) : (core.convert.num.FromI32I8.from x).val = x.val :=
  core.convert.num.FromI32I8.from_val_eq x

/-- `n &&& 15 < 16` as a `Nat` on the value. -/
lemma val_and15_lt (n : U8) : (n.val &&& 15) < 16 :=
  Nat.and_lt_two_pow n.val (y := 15) (n := 4) (by norm_num)

/-- `n >>> 4 < 16` (the high nibble of a byte). -/
lemma val_shr4_lt (n : U8) : (n.val >>> 4) < 16 := by
  rw [Nat.shiftRight_eq_div_pow]
  have h := n.hBounds
  rw [UScalarTy.U8_numBits_eq] at h
  norm_num at h
  omega

/-- `n ^^^ 8` of a nibble stays a nibble. -/
lemma val_xor8_lt (n : U8) (hn : n.val < 16) : (n.val ^^^ 8) < 16 :=
  Nat.xor_lt_two_pow (n := 4) hn (by norm_num)

/-- `(n &&& 15#u8).val` as a `Nat` bound. -/
lemma uand15_lt (n : U8) : (n &&& 15#u8).val < 16 := by
  rw [UScalar.val_and]
  have h15 : (15#u8 : U8).val = 15 := by simp
  rw [h15]
  exact val_and15_lt n

/-- `(n ^^^ 8#u8).val` of a nibble. -/
lemma uxor8_lt (n : U8) (hn : n.val < 16) : (n ^^^ 8#u8).val < 16 := by
  rw [UScalar.val_xor]
  have h8 : (8#u8 : U8).val = 8 := by simp
  rw [h8]
  exact val_xor8_lt n hn

/-- `(n &&& 15#u8).val` unfolded to the `Nat` expression. -/
lemma uand_val (n : U8) : (n &&& 15#u8).val = n.val &&& 15 := by
  rw [UScalar.val_and]
  have h15 : (15#u8 : U8).val = 15 := by simp
  rw [h15]

/-- `(n ^^^ 8#u8).val` unfolded to the `Nat` expression. -/
lemma uxor_val (n : U8) : (n ^^^ 8#u8).val = n.val ^^^ 8 := by
  rw [UScalar.val_xor]
  have h8 : (8#u8 : U8).val = 8 := by simp
  rw [h8]

/-- Every `i8` lies in `[-128, 127]`. -/
lemma I8_val_bounds (x : I8) : -128 ≤ (x.val : ℤ) ∧ (x.val : ℤ) ≤ 127 := by
  have h := x.hBounds
  rw [IScalarTy.I8_numBits_eq] at h
  norm_num at h
  omega

/-- Signed 4-bit nibble value: the Rust `(n ^^ 8) as i8 - 8` on a nibble `n < 16`. -/
def signedNib (n : Nat) : ℤ := (((n ^^^ 8) : Nat) : ℤ) - 8

lemma signedNib_bounds (n : Nat) (hn : n < 16) : -8 ≤ signedNib n ∧ signedNib n ≤ 7 := by
  have hx : n < 2 ^ 4 := by norm_num at hn ⊢; exact hn
  have h8 : (8 : Nat) < 2 ^ 4 := by norm_num
  have h := Nat.xor_lt_two_pow hx h8
  simp only [signedNib]
  omega

/-- Bounds on `(hcast .I8 (n ^^^ 8)) - 8`, the signed nibble of a nibble `n`. -/
lemma hcastI8_xor_bounds (n : U8) (hn : n.val < 16) :
    -8 ≤ (UScalar.hcast .I8 (n ^^^ 8#u8)).val - 8 ∧
    (UScalar.hcast .I8 (n ^^^ 8#u8)).val - 8 ≤ 7 := by
  rw [hcast_I8_val _ (uxor8_lt n hn), uxor_val]
  have h := signedNib_bounds n.val hn
  simp only [signedNib] at h
  exact h

/-- Product of a signed nibble (`[-8,7]`) and an `i8` (`[-128,127]`) stays in `[-1024,1024]`. -/
lemma mul_signed_bounds (u v : ℤ) (hu : -8 ≤ u ∧ u ≤ 7) (hv : -128 ≤ v ∧ v ≤ 127) :
    -1024 ≤ u * v ∧ u * v ≤ 1024 := by
  constructor <;> nlinarith [hu.1, hu.2, hv.1, hv.2]

/-- Product of an unsigned nibble (`[0,15]`) and an `i8` stays in `[-2048,2048]`. -/
lemma mul_unsigned_bounds (u v : ℤ) (hu : 0 ≤ u ∧ u ≤ 15) (hv : -128 ≤ v ∧ v ≤ 127) :
    -2048 ≤ u * v ∧ u * v ≤ 2048 := by
  constructor <;> nlinarith [hu.1, hu.2, hv.1, hv.2]

/-- `high_dot` reference: the signed 4-bit dot over `j < n`. -/
def highDotAux (packed : List Std.U8) (a : List Std.I8) : Nat → ℤ
  | 0 => 0
  | k + 1 =>
      highDotAux packed a k
        + signedNib ((packed.getD k 0#u8).val &&& 15) * (a.getD k 0#i8).val
        + signedNib ((packed.getD k 0#u8).val >>> 4) * (a.getD (k + 16) 0#i8).val

/-- `low_dot` reference: the unsigned 4-bit dot over `j < n`. -/
def lowDotAux (packed : List Std.U8) (a : List Std.I8) : Nat → ℤ
  | 0 => 0
  | k + 1 =>
      lowDotAux packed a k
        + (((packed.getD k 0#u8).val &&& 15 : Nat) : ℤ) * (a.getD k 0#i8).val
        + (((packed.getD k 0#u8).val >>> 4 : Nat) : ℤ) * (a.getD (k + 16) 0#i8).val

lemma highDotAux_bound (packed : List U8) (a : List I8) :
    ∀ (k : Nat), k ≤ 16 → -((2048 : ℤ) * k) ≤ highDotAux packed a k ∧
      highDotAux packed a k ≤ (2048 : ℤ) * k := by
  intro k
  induction k with
  | zero => intro _; simp [highDotAux]
  | succ k ih =>
    intro hk
    have ih' := ih (by omega)
    have hb1 := signedNib_bounds _ (val_and15_lt (packed.getD k 0#u8))
    have hb2 := signedNib_bounds _ (val_shr4_lt (packed.getD k 0#u8))
    have ha1 := I8_val_bounds (a.getD k 0#i8)
    have ha2 := I8_val_bounds (a.getD (k + 16) 0#i8)
    have ht1 := mul_signed_bounds _ _ hb1 ha1
    have ht2 := mul_signed_bounds _ _ hb2 ha2
    have hstep : highDotAux packed a (k + 1) =
        highDotAux packed a k
          + signedNib ((packed.getD k 0#u8).val &&& 15) * (a.getD k 0#i8).val
          + signedNib ((packed.getD k 0#u8).val >>> 4) * (a.getD (k + 16) 0#i8).val := rfl
    rw [hstep]
    constructor
    · push_cast; linarith [ih'.1, ht1.1, ht2.1]
    · push_cast; linarith [ih'.2, ht1.2, ht2.2]

lemma lowDotAux_bound (packed : List U8) (a : List I8) :
    ∀ (k : Nat), k ≤ 16 → -((4096 : ℤ) * k) ≤ lowDotAux packed a k ∧
      lowDotAux packed a k ≤ (4096 : ℤ) * k := by
  intro k
  induction k with
  | zero => intro _; simp [lowDotAux]
  | succ k ih =>
    intro hk
    have ih' := ih (by omega)
    have hu1 : (0 : ℤ) ≤ (((packed.getD k 0#u8).val &&& 15 : Nat) : ℤ) ∧
        (((packed.getD k 0#u8).val &&& 15 : Nat) : ℤ) ≤ 15 := by
      have := val_and15_lt (packed.getD k 0#u8); omega
    have hu2 : (0 : ℤ) ≤ (((packed.getD k 0#u8).val >>> 4 : Nat) : ℤ) ∧
        (((packed.getD k 0#u8).val >>> 4 : Nat) : ℤ) ≤ 15 := by
      have := val_shr4_lt (packed.getD k 0#u8); omega
    have ha1 := I8_val_bounds (a.getD k 0#i8)
    have ha2 := I8_val_bounds (a.getD (k + 16) 0#i8)
    have ht1 := mul_unsigned_bounds _ _ hu1 ha1
    have ht2 := mul_unsigned_bounds _ _ hu2 ha2
    have hstep : lowDotAux packed a (k + 1) =
        lowDotAux packed a k
          + (((packed.getD k 0#u8).val &&& 15 : Nat) : ℤ) * (a.getD k 0#i8).val
          + (((packed.getD k 0#u8).val >>> 4 : Nat) : ℤ) * (a.getD (k + 16) 0#i8).val := rfl
    rw [hstep]
    constructor
    · simp only [Nat.cast_add, Nat.cast_one]; linarith [ih'.1, ht1.1, ht2.1]
    · simp only [Nat.cast_add, Nat.cast_one]; linarith [ih'.2, ht1.2, ht2.2]

/-- Non-vacuity: one byte `0xF0` (low nibble `0`, high nibble `15`) against activations
`a[0] = 3`, `a[16] = 5` gives `highDotAux = 0*3 + (-1)*5 = -5`. -/
example : highDotAux [0xF0#u8] ([3#i8] ++ List.replicate 15 0#i8 ++ [5#i8]) 1 = -5 := by
  decide

/-- Non-vacuity: the same byte against the same activations gives
`lowDotAux = 0*3 + 15*5 = 75`. -/
example : lowDotAux [0xF0#u8] ([3#i8] ++ List.replicate 15 0#i8 ++ [5#i8]) 1 = 75 := by
  decide


end

end apeiron_word
