import ApeironWord
import Mathlib

/-!
# The Q32.32 glue: the rounding law's specification layer

`fp.F32.to_q32` is the pure-integer body behind `gpu.nn.glue_q32.word_f32_to_q32`
(`f32_convert.f32_to_fixed`); `fp.F32.from_q32` is behind `gpu.nn.glue_q32.word_q32_to_f32`.

This module states the ideal the first computes - `i64 = round(x · 2^32)` exactly when in
range - and proves the parts that are closed: the non-finite branch, and the two rounding
laws of the algorithm's shift forms.

`q32Scaled h = m · 2^(ee−118)` is `x · 2^32` for the binary32 pattern `h` (`m` the 24-bit
significand, `ee = max e 1`); `roundHalfAway` is round-to-nearest ties-away-from-zero.

What is NOT here: the finite-case theorem `to_q32_ideal` and the two-pass residual bound.
Nothing in this file carries `sorry`; the missing theorems are simply absent.
-/

namespace apeiron_word

open Aeneas Aeneas.Std Result

noncomputable section

/-- The binary32 exponent field of a bit pattern. -/
def f32Exp (h : U32) : ℕ := (h.val >>> 23) &&& 255

/-- The 23-bit fraction field. -/
def f32Frac (h : U32) : ℕ := h.val &&& 0x7fffff

/-- The significand with the hidden bit restored for normal patterns. -/
def f32Man (h : U32) : ℕ := if f32Exp h = 0 then f32Frac h else f32Frac h ||| 0x800000

/-- The exponent the significand is scaled by: `max e 1` (subnormals share `2^-149`). -/
def f32Ee (h : U32) : ℕ := max (f32Exp h) 1

/-- `x · 2^32` for the binary32 value of `h`, as `m · 2^(ee−118)`. -/
def q32Scaled (h : U32) : ℚ := (f32Man h : ℚ) * 2 ^ ((f32Ee h : ℤ) - 118)

/-- Round to nearest, ties away from zero. -/
def roundHalfAway (r : ℚ) : ℤ := if 0 ≤ r then ⌊r + 1 / 2⌋ else ⌈r - 1 / 2⌉

/-- The ideal Q32.32 image: `round(x · 2^32)` when it fits `i64`, `none` for a non-finite
pattern or an out-of-range rounded value (positive below `2^63`, negative at or above `-2^63`). -/
def q32Ideal (h : U32) : Option ℤ :=
  if f32Exp h = 255 then none
  else
    let q := roundHalfAway (q32Scaled h)
    if -(2 : ℤ) ^ 63 ≤ q ∧ q < (2 : ℤ) ^ 63 then some q else none

/-- Exact left shifts round to themselves: `round(m · 2^k) = m · 2^k`. -/
theorem roundHalfAway_mul_pow (m : ℕ) (k : ℕ) :
    roundHalfAway ((m : ℚ) * 2 ^ k) = (m : ℤ) * 2 ^ k := by
  have h : (0 : ℚ) ≤ (m : ℚ) * 2 ^ k := by positivity
  unfold roundHalfAway
  rw [if_pos h]
  have hcast : (m : ℚ) * 2 ^ k = ((m * 2 ^ k : ℕ) : ℚ) := by push_cast; ring
  rw [hcast]
  apply Int.floor_eq_iff.mpr
  constructor
  · push_cast; linarith
  · push_cast; linarith

/-- The floor of a rational quotient of naturals is the natural quotient. -/
theorem floor_div_cast (n d : ℕ) : ⌊(↑n / ↑d : ℚ)⌋ = ((n / d : ℕ) : ℤ) := by
  rw [Int.floor_eq_iff]
  constructor
  · rcases Nat.eq_zero_or_pos d with hd | hd
    · simp [hd]
    · rw [le_div_iff₀ (by exact_mod_cast hd : (0:ℚ) < d)]
      exact_mod_cast Nat.div_mul_le_self n d
  · rcases Nat.eq_zero_or_pos d with hd | hd
    · simp [hd]
    · rw [div_lt_iff₀ (by exact_mod_cast hd : (0:ℚ) < d)]
      have hmod := Nat.mod_lt n hd
      have hde := Nat.div_add_mod n d
      have hde' : n = n / d * d + n % d := by
        rw [mul_comm] at hde
        omega
      have hcast0 : (((n / d * d) : ℕ) : ℚ) + ((n % d : ℕ) : ℚ) = (n:ℚ) := by
        exact_mod_cast hde'.symm
      have hprod : (((n / d * d) : ℕ) : ℚ) = ((n / d : ℕ) : ℚ) * (d:ℚ) := by
        rw [Nat.cast_mul]
      have hz : (((↑(n / d : ℕ) : ℤ)) : ℚ) = ((n / d : ℕ) : ℚ) := by
        rw [Int.cast_natCast]
      have hcast : ((↑(n / d : ℕ) : ℤ) : ℚ) * (d:ℚ) + ((n % d : ℕ) : ℚ) = (n:ℚ) := by
        rw [hz, ← hprod]
        exact hcast0
      have hmodq : ((n % d : ℕ) : ℚ) < (d:ℚ) := by exact_mod_cast hmod
      have hrhs : (((↑(n / d : ℕ) : ℤ) : ℚ) + 1) * (d:ℚ) =
          ((↑(n / d : ℕ) : ℤ) : ℚ) * ↑d + ↑d := by ring
      nlinarith [hcast, hmodq, hrhs]

/-- The rounding of a dyadic fraction is the algorithm's `(m + 2^(sh−1)) >> sh`. -/
theorem roundHalfAway_div_pow (m sh : ℕ) (hsh : 1 ≤ sh) :
    roundHalfAway ((m : ℚ) / 2 ^ sh) = ((m + 2 ^ (sh - 1)) / 2 ^ sh : ℕ) := by
  have h : (0 : ℚ) ≤ (m : ℚ) / 2 ^ sh := by positivity
  unfold roundHalfAway
  rw [if_pos h]
  have hsum : (m : ℚ) / 2 ^ sh + 1 / 2 = ((m + 2 ^ (sh - 1) : ℕ) : ℚ) / 2 ^ sh := by
    have h2 : ((2 : ℚ)) ^ sh = 2 ^ (sh - 1) * 2 := by
      rw [← pow_succ]
      congr 1
      omega
    rw [h2]
    push_cast
    field_simp
  rw [hsum, show ((2 : ℚ)) ^ sh = ((2 ^ sh : ℕ) : ℚ) by rw [Nat.cast_pow]; norm_num]
  rw [floor_div_cast]

/-- The non-finite branch of the extracted conversion: exponent field 255 is `none`. -/
theorem to_q32_nonfinite (h : U32) (he : (h.val >>> 23) &&& 255 = 255) :
    fp.F32.to_q32 h = ok none := by
  unfold fp.F32.to_q32
  obtain ⟨i, hi, hiv, -⟩ :=
    WP.spec_imp_exists (U32.ShiftRight_IScalar_spec h 23#i32 (by simp) (by simp))
  obtain ⟨e, hee, hev, -⟩ := WP.spec_imp_exists (UScalar.and_spec i 255#u32)
  rw [hi]
  simp only [bind_tc_ok]
  rw [hee]
  simp only [lift, bind_tc_ok]
  have hcond : e = 255#u32 := by
    apply UScalar.eq_of_val_eq
    simp [hev, hiv, he]
  rw [if_pos hcond]

/-- The ideal agrees on that pattern. -/
theorem nonfinite_ideal (h : U32) (he : f32Exp h = 255) : q32Ideal h = none := by
  unfold q32Ideal
  rw [if_pos he]

end

end apeiron_word

#print axioms apeiron_word.roundHalfAway_mul_pow
#print axioms apeiron_word.floor_div_cast
#print axioms apeiron_word.roundHalfAway_div_pow
#print axioms apeiron_word.to_q32_nonfinite
#print axioms apeiron_word.nonfinite_ideal
