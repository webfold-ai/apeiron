import ApeironWord
import Mathlib

/-!
# The Q32.32 glue: the rounding law and the two-pass reconstruction bound

`fp.F32.to_q32` is the pure-integer body behind `gpu.nn.glue_q32.word_f32_to_q32`
(`f32_convert.f32_to_fixed`); `fp.F32.from_q32` is behind `gpu.nn.glue_q32.word_q32_to_f32`.

**The rounding law.** For every binary32 pattern `h`, the extracted conversion is the ideal
`q32Ideal`: `i64 = round(x · 2^32)` when it fits, `none` otherwise; the glue root refuses with
`NonFinite` exactly for exponent 255 and `OutOfRange` otherwise (`to_q32_ideal`,
`word_f32_to_q32_ideal`), and a successful word is within one half-ulp of `x · 2^32`
(`to_q32_within_half_ulp`). The proof is a simulation: the spec `to_q32_spec` runs phase by phase
through the extracted chain (`to_q32_mag_phase`, `to_q32_tail_eq`), and `to_q32_spec_ideal`
identifies the spec with `q32Ideal` through the two rounding laws. `fp.F32.to_q32` is pure
integer arithmetic, so the law carries no boundary axiom.

**The two-pass reconstruction bound.** Over the int8 grids of one 32-block with the `F32`
primitives abstract: if the extracted chart's scales and codes have their stated ideal values
(`ResidualChart`: `sx = max(tiny, max|x|) · inv127`, codes `chartCode sx x = clamp127 (roundHalfAway
(x / sx))`, residual `x − sx·q1`, `rx = max(tiny, max|r|) · inv127`), then
`|x − (sx·q1 + rx·q2)| ≤ rx/2` against the one-pass `|x − sx·q1| ≤ sx/2`, and `rx ≤ sx/254`
when `2·tiny ≤ A·inv127` (`two_pass_reconstruction_bound`, `one_pass_reconstruction_bound`,
`two_pass_residual_scale_le`, at the extracted constants in
`glue_two_pass_reconstruction_bound`). The hypotheses are the properties of the `fp.prim` set
the chart relies on; the theorems name none of them, so their axiom lists are the standard three.

Nothing in this file carries `sorry`.
-/

namespace apeiron_word

open Aeneas Aeneas.Std Result

noncomputable section

/-! ## The specification layer -/

/-- The binary32 exponent field of a bit pattern. -/
def f32Exp (h : U32) : ℕ := (h.val >>> 23) &&& 255

/-- The 23-bit fraction field. -/
def f32Frac (h : U32) : ℕ := h.val &&& 0x7fffff

/-- The significand with the hidden bit restored for normal patterns. -/
def f32Man (h : U32) : ℕ := if f32Exp h = 0 then f32Frac h else f32Frac h ||| 0x800000

/-- The exponent the significand is scaled by: `max e 1` (subnormals share `2^-149`). -/
def f32Ee (h : U32) : ℕ := max (f32Exp h) 1

/-- `|x| · 2^32` for the binary32 value of `h`, as `m · 2^(ee−118)`: the magnitude the extracted
conversion computes before the sign is applied. -/
def q32Mag (h : U32) : ℚ := (f32Man h : ℚ) * 2 ^ ((f32Ee h : ℤ) - 118)

/-- `x · 2^32` for the binary32 value of `h`: the magnitude with the sign bit applied. -/
def q32Scaled (h : U32) : ℚ :=
  (if h.val &&& 0x80000000 = 0 then 1 else -1) * q32Mag h

/-- Round to nearest, ties away from zero. -/
def roundHalfAway (r : ℚ) : ℤ := if 0 ≤ r then ⌊r + 1 / 2⌋ else ⌈r - 1 / 2⌉

/-- The ideal Q32.32 image: `round(x · 2^32)` when it fits `i64`, `none` for a non-finite
pattern or an out-of-range rounded value (positive below `2^63`, negative at or above `-2^63`). -/
def q32Ideal (h : U32) : Option ℤ :=
  if f32Exp h = 255 then none
  else
    let q := roundHalfAway (q32Scaled h)
    if -(2 : ℤ) ^ 63 ≤ q ∧ q < (2 : ℤ) ^ 63 then some q else none

/-! ## The rounding laws -/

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

/-- The rounded value is within one half-ulp of its argument. -/
theorem roundHalfAway_err (r : ℚ) : |((roundHalfAway r : ℚ)) - r| ≤ 1 / 2 := by
  by_cases h : 0 ≤ r
  · unfold roundHalfAway
    rw [if_pos h]
    have h1 := Int.floor_le (r + 1 / 2)
    have h2 := Int.lt_floor_add_one (r + 1 / 2)
    rw [abs_le]
    constructor <;> linarith
  · have hr : r < 0 := lt_of_not_ge h
    have h1 := Int.le_ceil (r - 1 / 2)
    have h2 : ((Int.ceil (r - 1 / 2) : ℤ) : ℚ) - 1 < r - 1 / 2 := by
      by_contra hc
      push Not at hc
      have := Int.ceil_lt_iff.mpr hc
      omega
    unfold roundHalfAway
    rw [if_neg h]
    rw [abs_le]
    constructor <;> linarith

/-- Rounding is odd: the tie-away rule of `-r` is the negation of the rule for `r`. -/
theorem roundHalfAway_neg (r : ℚ) : roundHalfAway (-r) = -roundHalfAway r := by
  unfold roundHalfAway
  rcases lt_trichotomy r 0 with hr | hr | hr
  · rw [if_neg (by linarith : ¬ 0 ≤ r), if_pos (by linarith : 0 ≤ -r)]
    have h := Int.ceil_neg (a := (-r + 1 / 2 : ℚ))
    rw [show -(-r + 1 / 2 : ℚ) = r - 1 / 2 from by ring] at h
    rw [h]
    ring
  · subst hr
    simp
    norm_num
  · rw [if_pos (by linarith : 0 ≤ r), if_neg (by linarith : ¬ 0 ≤ -r)]
    have h := Int.ceil_neg (a := (r + 1 / 2 : ℚ))
    rw [show -(r + 1 / 2 : ℚ) = -r - 1 / 2 from by ring] at h
    exact h

/-- A value within `127` rounds within `127`: the clamp never binds. -/
theorem roundHalfAway_le_of_abs_le {r : ℚ} (h : |r| ≤ 127) : |roundHalfAway r| ≤ 127 := by
  rw [abs_le] at h
  have herr := roundHalfAway_err r
  rw [abs_le] at herr
  have hlo : ⌈(-127 - 1 / 2 : ℚ)⌉ ≤ roundHalfAway r := Int.ceil_le.mpr (by linarith)
  have hhi : roundHalfAway r ≤ ⌊(127 + 1 / 2 : ℚ)⌋ := Int.le_floor.mpr (by linarith)
  norm_num at hlo hhi
  rw [abs_le]
  constructor
  · exact_mod_cast hlo
  · exact_mod_cast hhi

/-! ## The decoded fields -/

theorem u32_val_lt (h : U32) : h.val < 2 ^ 32 := by
  have := h.hBounds
  simpa [U32.numBits] using this

theorem f32Exp_lt (h : U32) : f32Exp h < 256 := by
  unfold f32Exp
  exact Nat.and_lt_two_pow _ (by norm_num : 255 < 2 ^ 8)

theorem f32Frac_lt (h : U32) : f32Frac h < 2 ^ 23 := by
  unfold f32Frac
  exact Nat.and_lt_two_pow _ (by norm_num : 8388607 < 2 ^ 23)

theorem f32Man_lt (h : U32) : f32Man h < 2 ^ 24 := by
  unfold f32Man
  split
  · exact lt_of_lt_of_le (Nat.and_lt_two_pow _ (by norm_num : 8388607 < 2 ^ 23)) (by norm_num)
  · exact Nat.or_lt_two_pow
      (lt_of_lt_of_le (Nat.and_lt_two_pow _ (by norm_num : 8388607 < 2 ^ 23)) (by norm_num))
      (by norm_num)

theorem f32Man_ge (h : U32) (he : 0 < f32Exp h) : 2 ^ 23 ≤ f32Man h := by
  unfold f32Man
  rw [if_neg (by omega)]
  exact Nat.right_le_or

theorem f32Ee_bounds (h : U32) : 1 ≤ f32Ee h ∧ f32Ee h < 256 := by
  unfold f32Ee
  have := f32Exp_lt h
  omega

theorem f32Man_sub {h : U32} (he : f32Exp h = 0) : f32Man h = f32Frac h := by simp [f32Man, he]

theorem f32Man_norm {h : U32} (he : f32Exp h ≠ 0) : f32Man h = f32Frac h ||| 0x800000 := by
  simp [f32Man, he]

theorem f32Ee_sub {h : U32} (he : f32Exp h = 0) : f32Ee h = 1 := by simp [f32Ee, he]

theorem f32Ee_norm {h : U32} (he : f32Exp h ≠ 0) : f32Ee h = f32Exp h := by
  unfold f32Ee
  have : f32Exp h ≠ 0 := he
  omega

/-- The extracted `is_finite` bit test is the exponent field: the mask `0x7f80_0000` is all ones
exactly when bits 23..30 are. -/
theorem and_mask_eq (x : ℕ) : x &&& 2139095040 = (x >>> 23 &&& 255) * 2 ^ 23 := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_and, show 2139095040 = 2 ^ 23 * 255 from rfl, Nat.testBit_two_pow_mul,
    show 255 = 2 ^ 8 - 1 from rfl, Nat.testBit_two_pow_sub_one, Nat.testBit_mul_two_pow,
    Nat.testBit_and, Nat.testBit_two_pow_sub_one, Nat.testBit_shiftRight]
  by_cases hj : 23 ≤ j
  · rw [decide_eq_true (show j ≥ 23 from hj), Nat.add_sub_cancel' hj]
    simp only [Bool.true_and]
  · rw [decide_eq_false (show ¬ j ≥ 23 from by omega)]
    simp

theorem u32_bne_iff (a b : U32) : (a != b) = true ↔ a ≠ b := by
  have hb : (a != b) = !(a == b) := rfl
  cases hab : a == b with
  | true =>
    have heq : a = b := LawfulBEq.eq_of_beq hab
    rw [hb, hab, Bool.not_true]
    exact ⟨fun h => Bool.noConfusion h, fun h => absurd heq h⟩
  | false =>
    have hne : a ≠ b := by
      intro hc
      rw [beq_of_eq hc] at hab
      exact Bool.noConfusion hab
    rw [hb, hab, Bool.not_false]
    exact ⟨fun _ => hne, fun _ => rfl⟩

theorem u32_bne_false_iff (a b : U32) : (a != b) = false ↔ a = b := by
  have hb : (a != b) = !(a == b) := rfl
  cases hab : a == b with
  | true =>
    rw [hb, hab, Bool.not_true]
    exact ⟨fun _ => LawfulBEq.eq_of_beq hab, fun _ => rfl⟩
  | false =>
    have hne : a ≠ b := by
      intro hc
      rw [beq_of_eq hc] at hab
      exact Bool.noConfusion hab
    rw [hb, hab, Bool.not_false]
    exact ⟨fun h => Bool.noConfusion h, fun h => absurd h hne⟩

/-- `fp.F32.is_finite` is the exponent-field test `f32Exp h ≠ 255`. -/
theorem is_finite_eq (h : U32) : fp.F32.is_finite h = ok (decide (f32Exp h ≠ 255)) := by
  unfold fp.F32.is_finite
  simp only [lift, bind_tc_ok]
  apply congrArg ok
  have he : (fp.EXP).val = 2139095040 := by simp [fp.EXP]
  have hexp : ∀ x : ℕ, x &&& 2139095040 = 2139095040 ↔ x >>> 23 &&& 255 = 255 := by
    intro x
    rw [and_mask_eq, show 2139095040 = 2 ^ 23 * 255 from rfl]
    constructor
    · intro hc
      exact Nat.mul_right_cancel (by norm_num : (0 : ℕ) < 2 ^ 23) hc
    · intro hc
      rw [hc]
      exact Nat.mul_comm _ _
  cases hd : decide (f32Exp h ≠ 255) with
  | true =>
    have hn : f32Exp h ≠ 255 := by simpa using hd
    rw [u32_bne_iff]
    intro hc
    apply hn
    have hv : (h &&& fp.EXP).val = (fp.EXP).val := by rw [hc]
    rw [UScalar.val_and, he] at hv
    exact (hexp _).mp hv
  | false =>
    have hn : f32Exp h = 255 := by simpa using hd
    rw [u32_bne_false_iff]
    apply UScalar.eq_of_val_eq
    rw [UScalar.val_and, he]
    simp only [f32Exp] at hn
    exact (hexp _).mpr hn

/-! ## The simulation spec -/

/-- The magnitude phase of the extracted chain, on the significand `m` and the biased exponent
`ee`: the exact left shift `m · 2^(ee−118)` (refused past `ee − 118 > 40`), else the rounding
shift `(m + 2^(sh−1)) / 2^sh` with `sh = 118 − ee` (zero past `sh > 24`). -/
def to_q32_mag (m ee : ℕ) : Option ℕ :=
  if 118 ≤ ee then
    if 40 < ee - 118 then none else some (m * 2 ^ (ee - 118))
  else
    if 24 < 118 - ee then some 0 else some ((m + 2 ^ (118 - ee - 1)) / 2 ^ (118 - ee))

/-- The sign and range phase: a positive magnitude strictly below `2^63` is itself, a negative
one below `2^63` its negation, exactly `2^63` negated is `i64::MIN`, everything else refuses. -/
def to_q32_sign (M : ℕ) (neg : Bool) : Option ℤ :=
  if neg then
    if M < 2 ^ 63 then some (-(M : ℤ)) else if M = 2 ^ 63 then some (-(2 ^ 63 : ℤ)) else none
  else
    if M < 2 ^ 63 then some (M : ℤ) else none

/-- The simulation: the extracted chain, phase by phase. -/
def to_q32_spec (h : U32) : Option ℤ :=
  if f32Exp h = 255 then none
  else
    (to_q32_mag (f32Man h) (f32Ee h)).bind
      (fun M => to_q32_sign M (decide (h.val &&& 0x80000000 ≠ 0)))

/-! ## The extracted chain, phase by phase -/

/-- The extracted `1#u128 <<< 63#i32` is `2^63`. -/
theorem U128_shiftLeft_63 : ∃ lim : U128, (1#u128 <<< 63#i32) = ok lim ∧ lim.val = 2 ^ 63 := by
  obtain ⟨lim, h1, h2, -⟩ := WP.spec_imp_exists
    (U128.ShiftLeft_IScalar_spec (x := 1#u128) (y := 63#i32) (by simp) (by simp))
  refine ⟨lim, h1, ?_⟩
  rw [h2]
  norm_num [U128.size, UScalar.size, U128.numBits, Nat.shiftLeft_eq]
  rw [show Int.toNat (63 : ℤ) = 63 from rfl]

/-- The range-and-sign tail of the extracted conversion, which both magnitude branches end in
(after `lift` and `bind` are reduced): a positive magnitude strictly below `2^63` is itself, `2^63`
and above refuse; a negative magnitude below `2^63` is its negation, exactly `2^63` is `i64::MIN`,
above refuses. -/
theorem to_q32_tail_eq (i1 : U32) (mag lim : U128) (hlim : lim.val = 2 ^ 63) :
    ∃ o : Option I64,
      (if i1 != 0#u32
       then
         match core.cmp.impls.OrdU128.cmp mag lim with
         | Ordering.lt =>
           do
           let i4 ← -. UScalar.hcast .I64 mag
           ok (some i4)
         | Ordering.eq => ok (some core.num.I64.MIN)
         | Ordering.gt => ok none
       else
         if mag >= lim
         then ok none
         else ok (some (UScalar.hcast .I64 mag))) = ok o ∧
      to_q32_sign mag.val (decide (i1.val ≠ 0)) = o.map (fun q => q.val) := by
  have hcastv : mag.val < 2 ^ 63 → (UScalar.hcast .I64 mag).val = (mag.val : ℤ) := by
    intro h
    rw [UScalar.hcast_val_eq]
    have h64 : (IScalarTy.numBits .I64) = 64 := by rfl
    rw [h64]
    exact bmod_pow_numBits_eq_of_lt .I64 _ (by norm_num) (by exact_mod_cast h)
  have hge_eq : (mag >= lim) = (lim.val ≤ mag.val) := rfl
  simp only [hge_eq]
  by_cases hsign : i1 = 0#u32
  · rw [if_neg (by simp [hsign])]
    have hdec : decide (i1.val ≠ 0) = false := by simp [hsign]
    rw [hdec]
    by_cases hge : lim.val ≤ mag.val
    · have hge' : 2 ^ 63 ≤ mag.val := by omega
      rw [if_pos hge]
      refine ⟨none, rfl, ?_⟩
      simp only [to_q32_sign, Bool.false_eq_true, if_false]
      rw [if_neg (not_lt.mpr hge')]
      rfl
    · rw [if_neg hge]
      have hlt : mag.val < 2 ^ 63 := by omega
      have hc := hcastv hlt
      refine ⟨some (UScalar.hcast .I64 mag), rfl, ?_⟩
      simp only [to_q32_sign, Bool.false_eq_true, if_false, Option.map_some]
      rw [if_pos hlt, hc]
  · rw [if_pos (by simp [hsign])]
    have hdec : decide (i1.val ≠ 0) = true :=
      decide_eq_true (UScalar.neq_to_neq_val.mp hsign)
    rw [hdec]
    have hcmp : core.cmp.impls.OrdU128.cmp mag lim = compare mag.val lim.val := rfl
    rw [hcmp]
    rcases lt_trichotomy mag.val lim.val with hlt | heq | hgt
    · rw [Nat.compare_eq_lt.mpr hlt]
      dsimp only
      have hlt63 : mag.val < 2 ^ 63 := by omega
      have hc := hcastv hlt63
      have hneg : ¬ ((UScalar.hcast .I64 mag).val = IScalar.min .I64) := by
        rw [hc, IScalar.min_IScalarTy_I64_eq, I64.min_eq]
        omega
      obtain ⟨i4, h4, h4v⟩ := WP.spec_imp_exists (HNeg.hNeg.step (UScalar.hcast .I64 mag) hneg)
      rw [h4]
      simp only [bind_tc_ok]
      refine ⟨some i4, rfl, ?_⟩
      simp only [to_q32_sign, if_true, Option.map_some]
      rw [if_pos hlt63, h4v, hc]
    · rw [Nat.compare_eq_eq.mpr heq]
      dsimp only
      refine ⟨some core.num.I64.MIN, rfl, ?_⟩
      have hmin : (core.num.I64.MIN : I64).val = -(2 ^ 63 : ℤ) := by decide
      have hEq : mag.val = 2 ^ 63 := by omega
      simp only [to_q32_sign, if_true]
      rw [if_neg (not_lt.mpr (by omega)), if_pos hEq]
      exact congrArg some hmin
    · rw [Nat.compare_eq_gt.mpr hgt]
      have hgt' : 2 ^ 63 ≤ mag.val := by omega
      dsimp only
      refine ⟨none, rfl, ?_⟩
      simp only [to_q32_sign, if_true]
      rw [if_neg (not_lt.mpr hgt'), if_neg (by omega : ¬ mag.val = 2 ^ 63)]
      rfl

/-- The magnitude phase of the extracted chain: both branches compute `to_q32_mag m ee` and end
in the sign tail. `m` is the significand (`< 2^24`), `ee` the biased exponent, `i1` the sign
bit. The left shift is exact (`m · 2^k < 2^128`), the rounding shift is the algorithm's
`(m + 2^(sh−1)) >> sh` with every intermediate in range. -/
theorem to_q32_mag_phase (m : U64) (ee i1 : U32) (hm : m.val < 2 ^ 24) :
    ∃ o : Option I64,
      (do
       if ee >= 118#u32
       then
         let k ← ee - 118#u32
         if k > 40#u32
         then ok none
         else
           let i2 ← lift (core.convert.num.FromU128U64.from m)
           let mag ← i2 <<< k
           let lim ← 1#u128 <<< 63#i32
           if i1 != 0#u32
           then
             let o ← lift (core.cmp.impls.OrdU128.cmp mag lim)
             match o with
             | Ordering.lt =>
               let i3 ← lift (UScalar.hcast .I64 mag)
               let i4 ← -. i3
               ok (some i4)
             | Ordering.eq => ok (some core.num.I64.MIN)
             | Ordering.gt => ok none
           else
             if mag >= lim
             then ok none
             else let i3 ← lift (UScalar.hcast .I64 mag)
                  ok (some i3)
       else
         let sh ← 118#u32 - ee
         let mag ←
           if sh > 24#u32
           then ok 0#u128
           else
             do
             let i2 ← sh - 1#u32
             let i3 ← 1#u64 <<< i2
             let i4 ← m + i3
             let i5 ← i4 >>> sh
             ok (core.convert.num.FromU128U64.from i5)
         let lim ← 1#u128 <<< 63#i32
         if i1 != 0#u32
         then
           let o ← lift (core.cmp.impls.OrdU128.cmp mag lim)
           match o with
           | Ordering.lt =>
             let i2 ← lift (UScalar.hcast .I64 mag)
             let i3 ← -. i2
             ok (some i3)
           | Ordering.eq => ok (some core.num.I64.MIN)
           | Ordering.gt => ok none
         else
           if mag >= lim
           then ok none
           else let i2 ← lift (UScalar.hcast .I64 mag)
                ok (some i2)) = ok o ∧
      (to_q32_mag m.val ee.val).bind (fun M => to_q32_sign M (decide (i1.val ≠ 0))) =
        o.map (fun q => q.val) := by
  obtain ⟨lim, hlim, hlimv⟩ := U128_shiftLeft_63
  have hge_eq : (ee >= 118#u32) ↔ (118 ≤ ee.val) := Iff.rfl
  have hk40_eq : ∀ k : U32, (k > 40#u32) ↔ (40 < k.val) := fun k => (UScalar.lt_equiv 40#u32 k)
  have hsh24_eq : ∀ sh : U32, (sh > 24#u32) ↔ (24 < sh.val) := fun sh => (UScalar.lt_equiv 24#u32 sh)
  have hmax : U64.max = 2 ^ 64 - 1 := by norm_num [U64.max, UScalar.max, U64.numBits]
  by_cases hge : 118 ≤ ee.val
  · rw [if_pos (hge_eq.mpr hge)]
    obtain ⟨k, hk, hkv, -⟩ := WP.spec_imp_exists (U32.sub_spec (x := ee) (y := 118#u32) hge)
    rw [hk]
    simp only [bind_tc_ok]
    have hk' : k.val = ee.val - 118 := by simpa using hkv
    by_cases hk40 : 40 < k.val
    · have hk40' : 40 < ee.val - 118 := by rw [← hk']; exact hk40
      rw [if_pos ((hk40_eq k).mpr hk40)]
      refine ⟨none, rfl, ?_⟩
      simp only [to_q32_mag, if_pos hge, if_pos hk40']
      rfl
    · have hk40' : ¬ 40 < ee.val - 118 := by rw [← hk']; exact hk40
      rw [if_neg ((hk40_eq k).mp.mt hk40)]
      simp only [lift, bind_tc_ok]
      obtain ⟨i2, hi2, hi2v, -⟩ := WP.spec_imp_exists
        (U128.ShiftLeft_spec (x := core.convert.num.FromU128U64.from m) (y := k)
          (by rw [hk']; omega))
      rw [hi2]
      simp only [bind_tc_ok]
      rw [hlim]
      simp only [bind_tc_ok]
      have hi2' : i2.val = m.val * 2 ^ k.val := by
        rw [hi2v, core.convert.num.FromU128U64.from_val_eq, Nat.shiftLeft_eq]
        rw [Nat.mod_eq_of_lt]
        calc m.val * 2 ^ k.val ≤ 2 ^ 24 * 2 ^ 40 :=
              Nat.mul_le_mul hm.le (Nat.pow_le_pow_right (by norm_num) (by omega))
          _ = 2 ^ 64 := by rw [← pow_add]
          _ < U128.size := by norm_num [U128.size, UScalar.size, U128.numBits]
      obtain ⟨o, htail, hspec⟩ := to_q32_tail_eq i1 i2 lim hlimv
      refine ⟨o, htail, ?_⟩
      simp only [to_q32_mag, if_pos hge, if_neg hk40']
      rw [← hk', ← hi2']
      exact hspec
  · rw [if_neg (hge_eq.mp.mt hge)]
    obtain ⟨sh, hsh, hshv, -⟩ := WP.spec_imp_exists
      (U32.sub_spec (x := 118#u32) (y := ee) (le_of_not_ge hge))
    rw [hsh]
    simp only [bind_tc_ok]
    have hsh' : sh.val = 118 - ee.val := by simpa using hshv
    have heelt : ee.val < 118 := by omega
    by_cases h24 : 24 < sh.val
    · have h24' : 24 < 118 - ee.val := by rw [← hsh']; exact h24
      rw [if_pos ((hsh24_eq sh).mpr h24)]
      simp only [lift, bind_tc_ok]
      rw [hlim]
      simp only [bind_tc_ok]
      obtain ⟨o, htail, hspec⟩ := to_q32_tail_eq i1 0#u128 lim hlimv
      refine ⟨o, htail, ?_⟩
      simp only [to_q32_mag, if_neg hge, if_pos h24']
      exact hspec
    · have h24' : ¬ 24 < 118 - ee.val := by rw [← hsh']; exact h24
      rw [if_neg ((hsh24_eq sh).mp.mt h24)]
      obtain ⟨i2, hi2, hi2v, -⟩ := WP.spec_imp_exists
        (U32.sub_spec (x := sh) (y := 1#u32) (by
          rw [hsh']
          norm_num
          omega))
      rw [hi2]
      simp only [bind_tc_ok]
      have hi2' : i2.val = 118 - ee.val - 1 := by norm_num [hi2v, hsh']
      obtain ⟨i3, hi3, hi3v, -⟩ := WP.spec_imp_exists
        (U64.ShiftLeft_spec (x := 1#u64) (y := i2) (by
          rw [hi2']
          omega))
      rw [hi3]
      simp only [bind_tc_ok]
      have hi3' : i3.val = 2 ^ (118 - ee.val - 1) := by
        rw [hi3v, Nat.shiftLeft_eq, show (1#u64).val = 1 from by norm_num, one_mul, hi2']
        rw [Nat.mod_eq_of_lt]
        calc 2 ^ (118 - ee.val - 1) ≤ 2 ^ 23 := Nat.pow_le_pow_right (by norm_num) (by omega)
          _ < U64.size := by norm_num [U64.size, UScalar.size, U64.numBits]
      obtain ⟨i4, hi4, hi4v⟩ := WP.spec_imp_exists
        (U64.add_spec (x := m) (y := i3) (by
          rw [hi3', hmax]
          calc m.val + 2 ^ (118 - ee.val - 1) ≤ 2 ^ 24 + 2 ^ 23 :=
                Nat.add_le_add hm.le (Nat.pow_le_pow_right (by norm_num) (by omega))
            _ ≤ 2 ^ 64 - 1 := by norm_num))
      rw [hi4]
      simp only [bind_tc_ok]
      obtain ⟨i5, hi5, hi5v, -⟩ := WP.spec_imp_exists
        (U64.ShiftRight_spec (x := i4) (y := sh) (by
          rw [hsh']
          omega))
      rw [hi5]
      simp only [lift, bind_tc_ok]
      rw [hlim]
      simp only [bind_tc_ok]
      have hi5' : i5.val = (m.val + 2 ^ (118 - ee.val - 1)) / 2 ^ (118 - ee.val) := by
        rw [hi5v, hi4v, hi3', hsh', Nat.shiftRight_eq_div_pow]
      obtain ⟨o, htail, hspec⟩ :=
        to_q32_tail_eq i1 (core.convert.num.FromU128U64.from i5) lim hlimv
      refine ⟨o, htail, ?_⟩
      have hv : (core.convert.num.FromU128U64.from i5).val =
          (m.val + 2 ^ (118 - ee.val - 1)) / 2 ^ (118 - ee.val) := by
        rw [core.convert.num.FromU128U64.from_val_eq, hi5']
      simp only [to_q32_mag, if_neg hge, if_neg h24']
      rw [← hv]
      exact hspec

/-- **The simulation.** The extracted conversion computes its spec: every `ok`, with the
spec's option as its value. -/
theorem to_q32_simulation (h : U32) :
    ∃ o : Option I64, fp.F32.to_q32 h = ok o ∧ to_q32_spec h = o.map (fun q => q.val) := by
  unfold fp.F32.to_q32 to_q32_spec
  obtain ⟨i, hi, hiv, -⟩ :=
    WP.spec_imp_exists (U32.ShiftRight_IScalar_spec h 23#i32 (by simp) (by simp))
  obtain ⟨e, hee, hev, -⟩ := WP.spec_imp_exists (UScalar.and_spec i 255#u32)
  rw [hi]
  simp only [bind_tc_ok]
  rw [hee]
  simp only [bind_tc_ok]
  have he : e.val = f32Exp h := by simp [hev, hiv, f32Exp]
  have h255 : e = 255#u32 ↔ f32Exp h = 255 := by simp [UScalar.eq_equiv, he]
  by_cases hn : f32Exp h = 255
  · rw [if_pos (h255.mpr hn), if_pos hn]
    exact ⟨none, rfl, rfl⟩
  · rw [if_neg (h255.mp.mt hn), if_neg hn]
    obtain ⟨frac, hfrac, hfracv, -⟩ := WP.spec_imp_exists (UScalar.and_spec h 8388607#u32)
    rw [hfrac]
    simp only [bind_tc_ok]
    have hfv : frac.val = f32Frac h := by simp [hfracv, f32Frac]
    have h0 : e = 0#u32 ↔ f32Exp h = 0 := by simp [UScalar.eq_equiv, he]
    by_cases hz : f32Exp h = 0
    · rw [if_pos (h0.mpr hz)]
      simp only [bind_tc_ok]
      obtain ⟨i1, hi1, hi1v, -⟩ := WP.spec_imp_exists (UScalar.and_spec h fp.SIGN)
      rw [hi1]
      simp only [bind_tc_ok]
      rw [if_pos (h0.mpr hz)]
      simp only [bind_tc_ok]
      have hsign : i1.val = h.val &&& 0x80000000 := by simp [hi1v, fp.SIGN]
      have hmv : (core.convert.num.FromU64U32.from frac).val = f32Man h := by
        simp [core.convert.num.FromU64U32.from_val_eq, hfv, f32Man_sub hz]
      have heev : (1#u32).val = f32Ee h := by rw [f32Ee_sub hz]; rfl
      obtain ⟨o, hbody, hspec⟩ :=
        to_q32_mag_phase (core.convert.num.FromU64U32.from frac) 1#u32 i1
          (by rw [hmv]; exact f32Man_lt h)
      refine ⟨o, hbody, ?_⟩
      rw [hmv, heev, hsign] at hspec
      exact hspec
    · rw [if_neg (h0.mp.mt hz)]
      obtain ⟨i1', hi1', hi1'v, -⟩ := WP.spec_imp_exists (UScalar.or_spec frac 8388608#u32)
      rw [hi1']
      simp only [bind_tc_ok]
      obtain ⟨i1, hi1, hi1v, -⟩ := WP.spec_imp_exists (UScalar.and_spec h fp.SIGN)
      rw [hi1]
      simp only [bind_tc_ok]
      rw [if_neg (h0.mp.mt hz)]
      simp only [bind_tc_ok]
      have hsign : i1.val = h.val &&& 0x80000000 := by simp [hi1v, fp.SIGN]
      have hmv : (core.convert.num.FromU64U32.from i1').val = f32Man h := by
        simp [core.convert.num.FromU64U32.from_val_eq, hi1'v, f32Man_norm hz, hfv]
      have heev : e.val = f32Ee h := by rw [f32Ee_norm hz, he]
      obtain ⟨o, hbody, hspec⟩ :=
        to_q32_mag_phase (core.convert.num.FromU64U32.from i1') e i1
          (by rw [hmv]; exact f32Man_lt h)
      refine ⟨o, hbody, ?_⟩
      rw [hmv, heev, hsign] at hspec
      exact hspec

/-! ## The spec is the ideal -/

/-- On a magnitude the spec produces, the rounding law: an exact left shift is itself, a
rounding shift is `roundHalfAway (m / 2^sh)`, and the shift-past-24 case rounds to zero. -/
theorem to_q32_mag_eq_round (h : U32) {M : ℕ}
    (hM : to_q32_mag (f32Man h) (f32Ee h) = some M) :
    (M : ℤ) = roundHalfAway (q32Mag h) := by
  unfold to_q32_mag at hM
  have hee := f32Ee_bounds h
  have hm := f32Man_lt h
  by_cases hge : 118 ≤ f32Ee h
  · rw [if_pos hge] at hM
    by_cases hk : 40 < f32Ee h - 118
    · rw [if_pos hk] at hM
      exact absurd hM (by simp)
    · rw [if_neg hk] at hM
      have hM' : M = f32Man h * 2 ^ (f32Ee h - 118) := by simpa using hM.symm
      have hcast : ((f32Ee h : ℤ) - 118) = ((f32Ee h - 118 : ℕ) : ℤ) := by omega
      have hMrw : roundHalfAway (q32Mag h) = ((f32Man h * 2 ^ (f32Ee h - 118) : ℕ) : ℤ) := by
        rw [q32Mag, hcast, zpow_natCast, roundHalfAway_mul_pow]
        rw [Nat.cast_mul, Nat.cast_pow]
        norm_num
      rw [hMrw, ← hM']
  · rw [if_neg hge] at hM
    by_cases hk : 24 < 118 - f32Ee h
    · rw [if_pos hk] at hM
      have hM' : M = 0 := by simpa using hM.symm
      subst hM'
      have hsh : 25 ≤ 118 - f32Ee h := by omega
      have hcast : ((f32Ee h : ℤ) - 118) = -((118 - f32Ee h : ℕ) : ℤ) := by omega
      simp only [q32Mag, hcast, zpow_neg, zpow_natCast, ← div_eq_mul_inv]
      unfold roundHalfAway
      rw [if_pos (by positivity)]
      norm_num
      rw [eq_comm, Int.floor_eq_iff]
      constructor
      · norm_num
        positivity
      · norm_num
        have hn : 1 ≤ 118 - f32Ee h := by omega
        have hhalf : ((1 / 2 : ℚ) * (2 : ℚ) ^ (118 - f32Ee h)) =
            ((2 : ℚ) ^ (118 - f32Ee h - 1)) := by
          apply mul_left_cancel₀ (by norm_num : (2 : ℚ) ≠ 0)
          rw [← pow_succ', Nat.sub_add_cancel hn]
          ring
        have hlt : (f32Man h : ℚ) / 2 ^ (118 - f32Ee h) < 1 / 2 := by
          rw [div_lt_iff₀ (by norm_num : (0 : ℚ) < 2 ^ (118 - f32Ee h)), hhalf]
          have hnat : f32Man h < 2 ^ (118 - f32Ee h - 1) :=
            lt_of_lt_of_le hm (Nat.pow_le_pow_right (by norm_num) (by omega))
          exact_mod_cast hnat
        linarith
    · rw [if_neg hk] at hM
      have hM' : M = (f32Man h + 2 ^ (118 - f32Ee h - 1)) / 2 ^ (118 - f32Ee h) := by
        simpa using hM.symm
      have hsh1 : 1 ≤ 118 - f32Ee h := by omega
      have hcast : ((f32Ee h : ℤ) - 118) = -((118 - f32Ee h : ℕ) : ℤ) := by omega
      have hMrw : roundHalfAway (q32Mag h) =
          (((f32Man h + 2 ^ (118 - f32Ee h - 1)) / 2 ^ (118 - f32Ee h) : ℕ) : ℤ) := by
        simp only [q32Mag, hcast, zpow_neg, zpow_natCast, ← div_eq_mul_inv]
        exact roundHalfAway_div_pow _ _ hsh1
      rw [hMrw, ← hM']

/-- When the magnitude phase refuses, the magnitude is at least `2^64`: `ee ≥ 159` is a normal
pattern with `m · 2^(ee−118) ≥ 2^23 · 2^41 = 2^64`. -/
theorem to_q32_mag_none (h : U32) (hM : to_q32_mag (f32Man h) (f32Ee h) = none) :
    (2 : ℤ) ^ 64 ≤ roundHalfAway (q32Mag h) := by
  unfold to_q32_mag at hM
  have hee := f32Ee_bounds h
  by_cases hge : 118 ≤ f32Ee h
  · rw [if_pos hge] at hM
    by_cases hk : 40 < f32Ee h - 118
    · rw [if_pos hk] at hM
      unfold f32Ee at hge
      have hexp : 0 < f32Exp h := by omega
      have hm := f32Man_ge h hexp
      have hk41 : 41 ≤ f32Ee h - 118 := by omega
      have hcast : ((f32Ee h : ℤ) - 118) = ((f32Ee h - 118 : ℕ) : ℤ) := by omega
      have hMrw : roundHalfAway (q32Mag h) = ((f32Man h * 2 ^ (f32Ee h - 118) : ℕ) : ℤ) := by
        rw [q32Mag, hcast, zpow_natCast, roundHalfAway_mul_pow]
        rw [Nat.cast_mul, Nat.cast_pow]
        norm_num
      rw [hMrw, Nat.cast_mul, Nat.cast_pow]
      norm_num
      calc (2 : ℤ) ^ 64 = ((2 ^ 23 : ℕ) : ℤ) * 2 ^ 41 := by norm_num
        _ ≤ _ := by
            exact_mod_cast Nat.mul_le_mul hm (Nat.pow_le_pow_right (by norm_num) hk41)
    · rw [if_neg hk] at hM
      exact absurd hM (by simp)
  · rw [if_neg hge] at hM
    by_cases hk : 24 < 118 - f32Ee h
    · rw [if_pos hk] at hM
      exact absurd hM (by simp)
    · rw [if_neg hk] at hM
      exact absurd hM (by simp)

/-- When the magnitude phase refuses, the signed ideal is out of range too. -/
theorem to_q32_mag_none_signed (h : U32) (hM : to_q32_mag (f32Man h) (f32Ee h) = none) :
    ¬ (-(2 : ℤ) ^ 63 ≤ roundHalfAway (q32Scaled h) ∧ roundHalfAway (q32Scaled h) < (2 : ℤ) ^ 63) := by
  have hu := to_q32_mag_none h hM
  by_cases hneg : h.val &&& 0x80000000 = 0
  · rw [show q32Scaled h = q32Mag h from by unfold q32Scaled; rw [if_pos hneg, one_mul]]
    intro ⟨h1, h2⟩
    omega
  · rw [show q32Scaled h = -q32Mag h from by unfold q32Scaled; rw [if_neg hneg, neg_one_mul],
      roundHalfAway_neg]
    intro ⟨h1, h2⟩
    omega

/-- The sign phase is the ideal's range check on the signed magnitude. -/
theorem to_q32_sign_ideal (M : ℕ) (neg : Bool) :
    to_q32_sign M neg =
      (if -(2 : ℤ) ^ 63 ≤ (if neg then -(M : ℤ) else (M : ℤ)) ∧
          (if neg then -(M : ℤ) else (M : ℤ)) < (2 : ℤ) ^ 63
       then some (if neg then -(M : ℤ) else (M : ℤ)) else none) := by
  unfold to_q32_sign
  cases neg
  · simp only [Bool.false_eq_true, if_false]
    by_cases hlt : M < 2 ^ 63
    · rw [if_pos hlt, if_pos (by omega)]
    · rw [if_neg hlt, if_neg (by omega)]
  · simp only [if_true]
    by_cases hlt : M < 2 ^ 63
    · rw [if_pos hlt, if_pos (by omega)]
    · by_cases heq : M = 2 ^ 63
      · rw [if_neg hlt, if_pos heq, if_pos (by rw [heq]; omega), heq]
        norm_num
      · rw [if_neg hlt, if_neg heq, if_neg (by omega)]

/-- The simulation spec is the ideal. -/
theorem to_q32_spec_ideal (h : U32) : to_q32_spec h = q32Ideal h := by
  unfold to_q32_spec q32Ideal
  dsimp only
  by_cases h255 : f32Exp h = 255
  · rw [if_pos h255, if_pos h255]
  · rw [if_neg h255, if_neg h255]
    cases hM : to_q32_mag (f32Man h) (f32Ee h) with
    | none =>
      rw [Option.bind_none, if_neg (to_q32_mag_none_signed h hM)]
    | some M =>
      rw [Option.bind_some]
      have hMr : (M : ℤ) = roundHalfAway (q32Mag h) := to_q32_mag_eq_round h hM
      rw [to_q32_sign_ideal]
      by_cases hneg : h.val &&& 0x80000000 = 0
      · have hsign : q32Scaled h = q32Mag h := by unfold q32Scaled; rw [if_pos hneg, one_mul]
        have hdec : decide (h.val &&& 0x80000000 ≠ 0) = false := by simp [hneg]
        rw [hdec, hsign]
        simp only [Bool.false_eq_true, if_false, hMr]
      · have hsign : q32Scaled h = -q32Mag h := by
          unfold q32Scaled
          rw [if_neg hneg, neg_one_mul]
        have hdec : decide (h.val &&& 0x80000000 ≠ 0) = true := by simp [hneg]
        rw [hdec, hsign]
        simp only [if_true, roundHalfAway_neg, hMr]

/-! ## The law -/

/-- The ideal agrees on that pattern. -/
theorem nonfinite_ideal (h : U32) (he : f32Exp h = 255) : q32Ideal h = none := by
  unfold q32Ideal
  rw [if_pos he]

/-- **The finite rounding law.** The extracted `fp.F32.to_q32` is the ideal: `ok o` for every
pattern, with `o` the `i64` image of `q32Ideal` - `round(x · 2^32)` when it fits, `none` for a
non-finite pattern or an out-of-range magnitude. -/
theorem to_q32_ideal (h : U32) :
    ∃ o : Option I64, fp.F32.to_q32 h = ok o ∧ q32Ideal h = o.map (fun q => q.val) := by
  obtain ⟨o, h1, h2⟩ := to_q32_simulation h
  exact ⟨o, h1, (to_q32_spec_ideal h).symm.trans h2⟩

/-- An option whose value image is `none` is `none`. -/
theorem map_val_eq_none {o : Option I64} (h : o.map (fun q => q.val) = none) : o = none := by
  cases o with
  | none => rfl
  | some q => simp at h

/-- A successful word is within one half-ulp of `x · 2^32`. -/
theorem to_q32_within_half_ulp (h : U32) {q : I64} (hq : fp.F32.to_q32 h = ok (some q)) :
    |(q.val : ℚ) - q32Scaled h| ≤ 1 / 2 := by
  obtain ⟨o, h1, h2⟩ := to_q32_ideal h
  rw [hq] at h1
  have ho : o = some q := (Result.ok_injective h1).symm
  subst ho
  have hq' : q32Ideal h = some q.val := by rw [h2]; rfl
  unfold q32Ideal at hq'
  dsimp only at hq'
  by_cases h255 : f32Exp h = 255
  · rw [if_pos h255] at hq'
    exact absurd hq' (by simp)
  · rw [if_neg h255] at hq'
    split at hq'
    · have hr : roundHalfAway (q32Scaled h) = q.val := Option.some.inj hq'
      rw [← hr]
      exact roundHalfAway_err _
    · exact absurd hq' (by simp)

/-- **The glue root.** `word_f32_to_q32 h` is `Ok q` with `q` the `i64` image of `q32Ideal h`,
`Err NonFinite` for exponent 255 and `Err OutOfRange` otherwise when the ideal is `none`. -/
theorem word_f32_to_q32_ideal (h : U32) :
    ∃ o : Option I64,
      gpu.nn.glue_q32.word_f32_to_q32 h =
        ok (match o with
            | some q => core.result.Result.Ok q
            | none => core.result.Result.Err
                (if f32Exp h = 255 then f32_convert.F32Error.NonFinite
                else f32_convert.F32Error.OutOfRange)) ∧
      q32Ideal h = o.map (fun q => q.val) := by
  obtain ⟨o, h1, h2⟩ := to_q32_ideal h
  refine ⟨o, ?_, h2⟩
  unfold gpu.nn.glue_q32.word_f32_to_q32 f32_convert.f32_to_fixed fp.F32.from_bits
  simp only [bind_tc_ok]
  rw [is_finite_eq h]
  simp only [bind_tc_ok]
  by_cases hn : f32Exp h = 255
  · have hb : decide (f32Exp h ≠ 255) = false := by simp [hn]
    rw [hb]
    simp only [Bool.false_eq_true, if_false]
    have ho : o = none :=
      map_val_eq_none (h2.symm.trans (nonfinite_ideal h hn))
    subst ho
    dsimp only
    simp only [if_pos hn]
  · have hb : decide (f32Exp h ≠ 255) = true := by simp [hn]
    rw [hb]
    simp only [if_true]
    rw [h1]
    simp only [bind_tc_ok]
    cases o with
    | none =>
      dsimp only
      rw [core.option.Option.ok_or_none]
      simp only [if_neg hn]
    | some q => rfl

/-- The non-finite branch of the extracted conversion: exponent field 255 is `none`. -/
theorem to_q32_nonfinite (h : U32) (he : (h.val >>> 23) &&& 255 = 255) :
    fp.F32.to_q32 h = ok none := by
  obtain ⟨o, h1, h2⟩ := to_q32_ideal h
  have hn : f32Exp h = 255 := he
  have ho : o = none :=
    map_val_eq_none (h2.symm.trans (nonfinite_ideal h hn))
  subst ho
  exact h1

/-- The ideal out of range is the extracted `none`. -/
theorem to_q32_out_of_range (h : U32) (ho : q32Ideal h = none) :
    fp.F32.to_q32 h = ok none := by
  obtain ⟨o, h1, h2⟩ := to_q32_ideal h
  have hno : o = none := map_val_eq_none (h2.symm.trans ho)
  subst hno
  exact h1

/-! ## The two-pass reconstruction bound -/

/-- The ideal value of a binary32 pattern, the decoding the pure integer code performs; the
sign bit is applied, so exponent 255 denotes a finite number (out of the chart's scope). -/
def f32Val (h : U32) : ℚ :=
  (if h.val &&& 0x80000000 = 0 then 1 else -1) * (f32Man h : ℚ) * 2 ^ ((f32Ee h : ℤ) - 150)

theorem f32Val_lit (h : U32) (e m s : ℕ) (he1 : 1 ≤ e) (he : f32Exp h = e) (hm : f32Man h = m)
    (hs : h.val &&& 0x80000000 = s) :
    f32Val h = (if s = 0 then 1 else -1) * (m : ℚ) * 2 ^ ((e : ℤ) - 150) := by
  unfold f32Val f32Ee
  have : max (f32Exp h) 1 = e := by rw [he]; exact max_eq_left he1
  rw [this, hm, hs]

/-- `max(0, max |v|)` over a grid: the block's `amax` before the `tiny` floor. -/
def maxAbs (xs : List ℚ) : ℚ := xs.foldr (fun v m => max |v| m) 0

/-- The residual of one pass: `x_j − s · q_j`. -/
def resid (s : ℚ) (xs : List ℚ) (q : List ℤ) : List ℚ :=
  (xs.zip q).map (fun p => p.1 - s * p.2)

/-- The code of `v` at scale `s`: round half away from zero, clamped to `[-127, 127]`
(the extracted `v / s`, the `± 1/2` adjust, the `±127` clamp and `to_i32_sat`). -/
def chartCode (s v : ℚ) : ℤ := max (-127) (min 127 (roundHalfAway (v / s)))

theorem maxAbs_le_of_idx {l : List ℚ} {b : ℚ} (hb : 0 ≤ b) (h : ∀ j (hj : j < l.length), |l[j]| ≤ b) :
    maxAbs l ≤ b := by
  induction l with
  | nil => show (0 : ℚ) ≤ b; exact hb
  | cons v l ih =>
    show max |v| (maxAbs l) ≤ b
    have h0 := h 0 (by simp)
    have hrest : maxAbs l ≤ b := by
      apply ih
      intro j hj
      have := h (j + 1) (by simpa using hj)
      rw [List.getElem_cons_succ] at this
      exact this
    rw [List.getElem_cons_zero] at h0
    exact max_le h0 hrest

theorem le_maxAbs_idx {l : List ℚ} (j : ℕ) (hj : j < l.length) : |l[j]| ≤ maxAbs l := by
  induction l generalizing j with
  | nil => simp at hj
  | cons v l ih =>
    cases j with
    | zero =>
      show |v| ≤ max |v| (maxAbs l)
      exact le_max_left _ _
    | succ j =>
      have hj' : j < l.length := by simpa using hj
      show |l[j]| ≤ max |v| (maxAbs l)
      exact le_trans (ih j hj') (le_max_right _ _)

theorem maxAbs_nonneg (l : List ℚ) : 0 ≤ maxAbs l := by
  induction l with
  | nil => show (0 : ℚ) ≤ 0; exact le_refl _
  | cons v l ih => show 0 ≤ max |v| (maxAbs l); exact le_trans ih (le_max_right _ _)

theorem resid_len (s : ℚ) (xs : List ℚ) (q : List ℤ) (hq : q.length = xs.length) :
    (resid s xs q).length = xs.length := by
  unfold resid
  rw [List.length_map, List.length_zip, hq, Nat.min_eq_left (le_refl _)]

theorem resid_get (s : ℚ) (xs : List ℚ) (q : List ℤ) (j : ℕ) (hj : j < xs.length)
    (hq : q.length = xs.length) :
    (resid s xs q)[j]'(by rw [resid_len s xs q hq]; exact hj) =
      xs[j]'(hj) - s * (q[j]'(by rw [hq]; exact hj)) := by
  unfold resid
  have hj0 : j < (xs.zip q).length := by
    rw [List.length_zip, Nat.min_eq_left (le_of_eq hq.symm)]
    exact hj
  rw [List.getElem_map, List.getElem_zip (h := hj0)]

/-- A value strictly below the clamp rounds within it. -/
theorem roundHalfAway_lt_of_abs_lt {r : ℚ} (h : |r| < 127 + 1 / 2) : |roundHalfAway r| ≤ 127 := by
  rw [abs_lt] at h
  have herr := roundHalfAway_err r
  rw [abs_le] at herr
  rw [abs_le]
  constructor
  · by_contra hcon
    have hq : roundHalfAway r ≤ -128 := by omega
    have hqc : ((roundHalfAway r : ℤ) : ℚ) ≤ ((-128 : ℤ) : ℚ) := by exact_mod_cast hq
    norm_num at hqc
    linarith
  · by_contra hcon
    have hq : 128 ≤ roundHalfAway r := by omega
    have hqc : ((128 : ℤ) : ℚ) ≤ ((roundHalfAway r : ℤ) : ℚ) := by exact_mod_cast hq
    norm_num at hqc
    linarith

/-- One code is within half a scale of its value when the value is below the clamp: the one-pass
and the two-pass step. -/
theorem chartCode_bound {s v : ℚ} (hs : 0 < s) (hv : |v| / s < 127 + 1 / 2) :
    |v - s * chartCode s v| ≤ s / 2 := by
  have habs : |v / s| = |v| / s := by rw [abs_div, abs_of_pos hs]
  have hlt : |v / s| < 127 + 1 / 2 := by rw [habs]; exact hv
  have hq : |roundHalfAway (v / s)| ≤ 127 := roundHalfAway_lt_of_abs_lt hlt
  have hclamp : chartCode s v = roundHalfAway (v / s) := by
    unfold chartCode
    rw [abs_le] at hq
    omega
  rw [hclamp]
  have hcancel : s * (v / s) = v := by field_simp [ne_of_gt hs]
  have hfactor : v - s * (roundHalfAway (v / s) : ℚ) = s * (v / s - (roundHalfAway (v / s) : ℚ)) := by
    rw [mul_sub, hcancel]
  rw [hfactor, abs_mul, abs_of_pos hs]
  have herr := roundHalfAway_err (v / s)
  rw [abs_le] at herr
  have habs' : |v / s - (roundHalfAway (v / s) : ℚ)| ≤ 1 / 2 := by
    rw [abs_le]
    constructor <;> linarith
  calc s * |v / s - (roundHalfAway (v / s) : ℚ)| ≤ s * (1 / 2) :=
        mul_le_mul_of_nonneg_left habs' (le_of_lt hs)
    _ = s / 2 := by ring

/-- The value over scale ratio stays below the clamp: `|x| ≤ A` and `sx = A · inv` with
`1/inv < 127 + 1/2` give `|x| / sx < 127 + 1/2`. -/
theorem ratio_lt_clamp {x A inv : ℚ} (hA : 0 < A) (hx : |x| ≤ A) (hinv : 1 / (127 + 1 / 2) < inv) :
    |x| / (A * inv) < 127 + 1 / 2 := by
  have h127 : (0 : ℚ) < 127 + 1 / 2 := by norm_num
  have h1 : (1 : ℚ) < (127 + 1 / 2) * inv := by
    calc (1 : ℚ) = (127 + 1 / 2) * (1 / (127 + 1 / 2)) := by field_simp
      _ < (127 + 1 / 2) * inv := mul_lt_mul_of_pos_left hinv h127
  rw [div_lt_iff₀ (by positivity : 0 < A * inv)]
  calc |x| ≤ A := hx
    _ = A * 1 := by ring
    _ < A * ((127 + 1 / 2) * inv) := mul_lt_mul_of_pos_left h1 hA
    _ = (127 + 1 / 2) * (A * inv) := by ring

theorem inv_pos {inv : ℚ} (hinv : 1 / (127 + 1 / 2) < inv) : 0 < inv := by
  have : (0 : ℚ) < 1 / (127 + 1 / 2) := by positivity
  linarith

/-- What the extracted two-pass chart asserts of one block, with the `F32` primitives abstract:
the first-pass scale is `max(tiny, max|x|) · inv127` (the `loop0_loop0` fold, the `tiny` floor
and the `mul`), the codes are `clamp127 (roundHalfAway (v / s))` (the `loop0_loop1` body:
`div`, `gt`, `add`, the `±127` clamp, `to_i32_sat`), the residual is `x − s·c` (the
`quantize_residual_ref_loop` body: `mul`, `sub`) and the second chart is the first chart of the
residual. The theorems below name none of the primitives. -/
structure ResidualChart (tiny inv : ℚ) (xs : List ℚ) where
  /-- The first-pass scale. -/
  sx : ℚ
  /-- The first-pass codes. -/
  q1 : List ℤ
  /-- The second-pass scale. -/
  rx : ℚ
  /-- The second-pass codes. -/
  q2 : List ℤ
  hlen1 : q1.length = xs.length
  hlen2 : q2.length = xs.length
  hsx : sx = max tiny (maxAbs xs) * inv
  hrx : rx = max tiny (maxAbs (resid sx xs q1)) * inv
  hq1 : ∀ j (hj : j < xs.length), (q1[j]'(by rw [hlen1]; exact hj)) = chartCode sx (xs[j]'(hj))
  hq2 : ∀ j (hj : j < xs.length) (hr : j < (resid sx xs q1).length),
    (q2[j]'(by rw [hlen2]; exact hj)) = chartCode rx ((resid sx xs q1)[j]'(hr))

/-- The one-pass step at the extracted scale: `|x_j − sx·q1_j| ≤ sx/2`. -/
theorem one_pass_residual_bound {xs : List ℚ} {sx : ℚ} {q1 : List ℤ} {tiny inv : ℚ}
    (htiny : 0 < tiny) (hinv : 1 / (127 + 1 / 2) < inv)
    (hsx : sx = max tiny (maxAbs xs) * inv) (hq1len : q1.length = xs.length)
    (hq1 : ∀ j (hj : j < xs.length), q1[j]'(by rw [hq1len]; exact hj) = chartCode sx (xs[j]'(hj)))
    (j : ℕ) (hj : j < xs.length) :
    |(resid sx xs q1)[j]'(by rw [resid_len sx xs q1 hq1len]; exact hj)| ≤ sx / 2 := by
  have hA : 0 < max tiny (maxAbs xs) := lt_of_lt_of_le htiny (le_max_left _ _)
  have hsxpos : 0 < sx := by rw [hsx]; positivity
  have hratio : |xs[j]'(hj)| / sx < 127 + 1 / 2 := by
    rw [hsx]
    exact ratio_lt_clamp hA (le_trans (le_maxAbs_idx j hj) (le_max_right _ _)) hinv
  rw [resid_get sx xs q1 j hj hq1len, hq1 j hj]
  exact chartCode_bound hsxpos hratio

/-- **The two-pass reconstruction bound.** Over the int8 grids of one block: `|x − (sx·q1 +
rx·q2)| ≤ rx/2`, which is the residual of the second pass. -/
theorem two_pass_reconstruction_bound {xs : List ℚ} (tiny inv : ℚ) (c : ResidualChart tiny inv xs)
    (htiny : 0 < tiny) (hinv : 1 / (127 + 1 / 2) < inv) (j : ℕ) (hj : j < xs.length) :
    |xs[j]'(hj) - (c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj) +
      c.rx * c.q2[j]'(by rw [c.hlen2]; exact hj))| ≤ c.rx / 2 := by
  have hr : |(resid c.sx xs c.q1)[j]'(by rw [resid_len c.sx xs c.q1 c.hlen1]; exact hj)| ≤
      c.sx / 2 :=
    one_pass_residual_bound htiny hinv c.hsx c.hlen1 c.hq1 j hj
  have hlenr : (resid c.sx xs c.q1).length = xs.length := resid_len c.sx xs c.q1 c.hlen1
  have hjr : j < (resid c.sx xs c.q1).length := by rw [hlenr]; exact hj
  have hA2 : 0 < max tiny (maxAbs (resid c.sx xs c.q1)) :=
    lt_of_lt_of_le htiny (le_max_left _ _)
  have hrxpos : 0 < c.rx := by rw [c.hrx]; positivity
  have hratio : |(resid c.sx xs c.q1)[j]'(hjr)| / c.rx < 127 + 1 / 2 := by
    rw [c.hrx]
    exact ratio_lt_clamp hA2 (le_trans (le_maxAbs_idx j hjr) (le_max_right _ _)) hinv
  have hstep := chartCode_bound (s := c.rx) (v := (resid c.sx xs c.q1)[j]'(hjr)) hrxpos hratio
  rw [← c.hq2 j hj hjr] at hstep
  rw [resid_get c.sx xs c.q1 j hj c.hlen1] at hstep
  have hsplit : xs[j]'(hj) - (c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj) +
      c.rx * c.q2[j]'(by rw [c.hlen2]; exact hj)) =
      (xs[j]'(hj) - c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj)) - c.rx * c.q2[j]'(by rw [c.hlen2]; exact hj) := by
    ring
  rw [hsplit]
  exact hstep

/-- The one-pass bound: `|x − sx·q1| ≤ sx/2`. -/
theorem one_pass_reconstruction_bound {xs : List ℚ} (tiny inv : ℚ) (c : ResidualChart tiny inv xs)
    (htiny : 0 < tiny) (hinv : 1 / (127 + 1 / 2) < inv) (j : ℕ) (hj : j < xs.length) :
    |xs[j]'(hj) - c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj)| ≤ c.sx / 2 := by
  have h := one_pass_residual_bound htiny hinv c.hsx c.hlen1 c.hq1 j hj
  rw [resid_get c.sx xs c.q1 j hj c.hlen1] at h
  exact h

/-- The residual of the first pass is at most `sx/2` everywhere, so the second scale is at most
`max(tiny, sx/2) · inv127`; when `2·tiny ≤ A · inv127 = sx`, that is `sx·inv127/2 ≤ sx/254`
because `inv127 ≤ 1/127`: the second pass is at least 254 times finer than the first. -/
theorem two_pass_residual_scale_le {xs : List ℚ} (tiny inv : ℚ) (c : ResidualChart tiny inv xs)
    (htiny : 0 < tiny) (hinv : 1 / (127 + 1 / 2) < inv ∧ inv ≤ 1 / 127)
    (hA : 2 * tiny ≤ maxAbs xs * inv) :
    c.rx ≤ c.sx / 254 := by
  have hinvpos : 0 < inv := inv_pos hinv.1
  have hrall : ∀ j (hj : j < (resid c.sx xs c.q1).length),
      |(resid c.sx xs c.q1)[j]'(hj)| ≤ c.sx / 2 := by
    intro j hj
    have hj' : j < xs.length := by rw [← resid_len c.sx xs c.q1 c.hlen1]; exact hj
    exact one_pass_residual_bound htiny hinv.1 c.hsx c.hlen1 c.hq1 j hj'
  have hsxpos : 0 < c.sx := by
    rw [c.hsx]
    have := inv_pos hinv.1
    positivity
  have hmax : maxAbs (resid c.sx xs c.q1) ≤ c.sx / 2 :=
    maxAbs_le_of_idx (div_nonneg (le_of_lt hsxpos) (by norm_num)) hrall
  have hmaxA : maxAbs xs ≤ max tiny (maxAbs xs) := le_max_right _ _
  have htiny' : tiny ≤ c.sx / 2 := by
    rw [c.hsx]
    have hstep : maxAbs xs * inv ≤ max tiny (maxAbs xs) * inv :=
      mul_le_mul_of_nonneg_right hmaxA (le_of_lt hinvpos)
    linarith
  have hmax' : max tiny (maxAbs (resid c.sx xs c.q1)) ≤ c.sx / 2 := max_le htiny' hmax
  calc c.rx = max tiny (maxAbs (resid c.sx xs c.q1)) * inv := c.hrx
    _ ≤ c.sx / 2 * inv := mul_le_mul_of_nonneg_right hmax' (le_of_lt hinvpos)
    _ ≤ c.sx / 2 * (1 / 127) :=
        mul_le_mul_of_nonneg_left hinv.2 (div_nonneg (le_of_lt hsxpos) (by norm_num : (0 : ℚ) ≤ 2))
    _ = c.sx / 254 := by ring

/-- Relative to the one-pass bound: the two-pass error is at most `sx/508`. -/
theorem two_pass_refines_one_pass {xs : List ℚ} (tiny inv : ℚ) (c : ResidualChart tiny inv xs)
    (htiny : 0 < tiny) (hinv : 1 / (127 + 1 / 2) < inv ∧ inv ≤ 1 / 127)
    (hA : 2 * tiny ≤ maxAbs xs * inv) (j : ℕ) (hj : j < xs.length) :
    |xs[j]'(hj) - (c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj) +
      c.rx * c.q2[j]'(by rw [c.hlen2]; exact hj))| ≤ c.sx / 508 := by
  have h := two_pass_reconstruction_bound tiny inv c htiny hinv.1 j hj
  have hs := two_pass_residual_scale_le tiny inv c htiny hinv hA
  calc |xs[j]'(hj) - (c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj) +
      c.rx * c.q2[j]'(by rw [c.hlen2]; exact hj))| ≤ c.rx / 2 := h
    _ ≤ c.sx / 254 / 2 := by linarith
    _ = c.sx / 508 := by ring

/-! ### At the extracted constants -/

/-- The extracted clamp high end `hi = 0x42fe_0000` is `127`. -/
theorem glue_hi : f32Val 1123942400#u32 = 127 := by
  have he : f32Exp 1123942400#u32 = 133 := by unfold f32Exp; rfl
  have hv : (1123942400#u32).val = 1123942400 := by norm_num
  have hm : f32Man 1123942400#u32 = 16646144 := by
    unfold f32Man f32Frac
    rw [he, if_neg (by decide), hv]
    decide
  have hs : (1123942400#u32).val &&& 0x80000000 = 0 := by rw [hv]; decide
  rw [f32Val_lit _ _ _ _ (by norm_num) he hm hs]
  norm_num

/-- The extracted clamp low end `lo = 0xc2fe_0000` is `-127`. -/
theorem glue_lo : f32Val 3271426048#u32 = -127 := by
  have he : f32Exp 3271426048#u32 = 133 := by unfold f32Exp; rfl
  have hv : (3271426048#u32).val = 3271426048 := by norm_num
  have hm : f32Man 3271426048#u32 = 16646144 := by
    unfold f32Man f32Frac
    rw [he, if_neg (by decide), hv]
    decide
  have hs : (3271426048#u32).val &&& 0x80000000 = 0x80000000 := by rw [hv]; decide
  rw [f32Val_lit _ _ _ _ (by norm_num) he hm hs]
  norm_num

/-- The extracted `half = 0x3f00_0000` is `1/2`. -/
theorem glue_half : f32Val 1056964608#u32 = 1 / 2 := by
  have he : f32Exp 1056964608#u32 = 126 := by unfold f32Exp; rfl
  have hv : (1056964608#u32).val = 1056964608 := by norm_num
  have hm : f32Man 1056964608#u32 = 8388608 := by
    unfold f32Man f32Frac
    rw [he, if_neg (by decide), hv]
    decide
  have hs : (1056964608#u32).val &&& 0x80000000 = 0 := by rw [hv]; decide
  rw [f32Val_lit _ _ _ _ (by norm_num) he hm hs]
  norm_num

/-- The extracted `nhalf = 0xbf00_0000` is `-1/2`. -/
theorem glue_nhalf : f32Val 3204448256#u32 = -1 / 2 := by
  have he : f32Exp 3204448256#u32 = 126 := by unfold f32Exp; rfl
  have hv : (3204448256#u32).val = 3204448256 := by norm_num
  have hm : f32Man 3204448256#u32 = 8388608 := by
    unfold f32Man f32Frac
    rw [he, if_neg (by decide), hv]
    decide
  have hs : (3204448256#u32).val &&& 0x80000000 = 0x80000000 := by rw [hv]; decide
  rw [f32Val_lit _ _ _ _ (by norm_num) he hm hs]
  norm_num

/-- The extracted `tiny = 0x2b8c_bccc` is the binary32 `1e-12`: `9223372 / 2^63`. -/
theorem glue_tiny_val : f32Val 730643660#u32 = (9223372 / 2 ^ 63 : ℚ) := by
  have he : f32Exp 730643660#u32 = 87 := by unfold f32Exp; rfl
  have hv : (730643660#u32).val = 730643660 := by norm_num
  have hm : f32Man 730643660#u32 = 9223372 := by
    unfold f32Man f32Frac
    rw [he, if_neg (by decide), hv]
    decide
  have hs : (730643660#u32).val &&& 0x80000000 = 0 := by rw [hv]; decide
  rw [f32Val_lit _ _ _ _ (by norm_num) he hm hs]
  norm_num

theorem glue_tiny_pos : 0 < f32Val 730643660#u32 := by
  rw [glue_tiny_val]
  positivity

/-- The extracted `inv127 = 0x3c01_0204` is the binary32 `1/127`: `8454660 / 2^30`, within
`(1/(127 + 1/2), 1/127]`: a value at the block maximum stays below the clamp. -/
theorem glue_inv127_val : f32Val 1006699012#u32 = (8454660 / 2 ^ 30 : ℚ) := by
  have he : f32Exp 1006699012#u32 = 120 := by unfold f32Exp; rfl
  have hv : (1006699012#u32).val = 1006699012 := by norm_num
  have hm : f32Man 1006699012#u32 = 8454660 := by
    unfold f32Man f32Frac
    rw [he, if_neg (by decide), hv]
    decide
  have hs : (1006699012#u32).val &&& 0x80000000 = 0 := by rw [hv]; decide
  rw [f32Val_lit _ _ _ _ (by norm_num) he hm hs]
  norm_num

theorem glue_inv127_bounds :
    1 / (127 + 1 / 2 : ℚ) < f32Val 1006699012#u32 ∧ f32Val 1006699012#u32 ≤ 1 / 127 := by
  rw [glue_inv127_val]
  constructor
  · rw [lt_div_iff₀ (by norm_num : (0 : ℚ) < 2 ^ 30)]
    field_simp
    norm_num
  · rw [div_le_iff₀ (by norm_num : (0 : ℚ) < 2 ^ 30)]
    field_simp
    norm_num

/-- **The two-pass reconstruction bound at the extracted constants** `tiny = 0x2b8c_bccc`,
`inv127 = 0x3c01_0204`, `hi = 0x42fe_0000`, `lo = 0xc2fe_0000` of `quantize_chart_ref`. -/
theorem glue_two_pass_reconstruction_bound {xs : List ℚ}
    (c : ResidualChart (f32Val 730643660#u32) (f32Val 1006699012#u32) xs)
    (j : ℕ) (hj : j < xs.length) :
    |xs[j]'(hj) - (c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj) +
      c.rx * c.q2[j]'(by rw [c.hlen2]; exact hj))| ≤ c.rx / 2 :=
  two_pass_reconstruction_bound _ _ c glue_tiny_pos glue_inv127_bounds.1 j hj

/-- The one-pass bound at the extracted constants. -/
theorem glue_one_pass_reconstruction_bound {xs : List ℚ}
    (c : ResidualChart (f32Val 730643660#u32) (f32Val 1006699012#u32) xs)
    (j : ℕ) (hj : j < xs.length) :
    |xs[j]'(hj) - c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj)| ≤ c.sx / 2 :=
  one_pass_reconstruction_bound _ _ c glue_tiny_pos glue_inv127_bounds.1 j hj

/-- The second-pass scale at the extracted constants: `rx ≤ sx/254` when `2·tiny ≤ A · inv127`. -/
theorem glue_two_pass_residual_scale_le {xs : List ℚ}
    (c : ResidualChart (f32Val 730643660#u32) (f32Val 1006699012#u32) xs)
    (hA : 2 * f32Val 730643660#u32 ≤ maxAbs xs * f32Val 1006699012#u32) :
    c.rx ≤ c.sx / 254 :=
  two_pass_residual_scale_le _ _ c glue_tiny_pos glue_inv127_bounds hA

/-- Relative to the one-pass at the extracted constants: the two-pass error is at most `sx/508`. -/
theorem glue_two_pass_refines_one_pass {xs : List ℚ}
    (c : ResidualChart (f32Val 730643660#u32) (f32Val 1006699012#u32) xs)
    (hA : 2 * f32Val 730643660#u32 ≤ maxAbs xs * f32Val 1006699012#u32)
    (j : ℕ) (hj : j < xs.length) :
    |xs[j]'(hj) - (c.sx * c.q1[j]'(by rw [c.hlen1]; exact hj) +
      c.rx * c.q2[j]'(by rw [c.hlen2]; exact hj))| ≤ c.sx / 508 :=
  two_pass_refines_one_pass _ _ c glue_tiny_pos glue_inv127_bounds hA j hj

end

end apeiron_word

#print axioms apeiron_word.roundHalfAway_mul_pow
#print axioms apeiron_word.floor_div_cast
#print axioms apeiron_word.roundHalfAway_div_pow
#print axioms apeiron_word.roundHalfAway_err
#print axioms apeiron_word.roundHalfAway_neg
#print axioms apeiron_word.roundHalfAway_le_of_abs_le
#print axioms apeiron_word.is_finite_eq
#print axioms apeiron_word.to_q32_nonfinite
#print axioms apeiron_word.nonfinite_ideal
#print axioms apeiron_word.U128_shiftLeft_63
#print axioms apeiron_word.to_q32_tail_eq
#print axioms apeiron_word.to_q32_mag_phase
#print axioms apeiron_word.to_q32_simulation
#print axioms apeiron_word.to_q32_mag_eq_round
#print axioms apeiron_word.to_q32_mag_none
#print axioms apeiron_word.to_q32_sign_ideal
#print axioms apeiron_word.to_q32_spec_ideal
#print axioms apeiron_word.to_q32_ideal
#print axioms apeiron_word.to_q32_within_half_ulp
#print axioms apeiron_word.word_f32_to_q32_ideal
#print axioms apeiron_word.to_q32_out_of_range
#print axioms apeiron_word.chartCode_bound
#print axioms apeiron_word.ratio_lt_clamp
#print axioms apeiron_word.one_pass_residual_bound
#print axioms apeiron_word.two_pass_reconstruction_bound
#print axioms apeiron_word.one_pass_reconstruction_bound
#print axioms apeiron_word.two_pass_residual_scale_le
#print axioms apeiron_word.two_pass_refines_one_pass
#print axioms apeiron_word.glue_hi
#print axioms apeiron_word.glue_lo
#print axioms apeiron_word.glue_half
#print axioms apeiron_word.glue_nhalf
#print axioms apeiron_word.glue_tiny_val
#print axioms apeiron_word.glue_tiny_pos
#print axioms apeiron_word.glue_inv127_val
#print axioms apeiron_word.glue_inv127_bounds
#print axioms apeiron_word.glue_two_pass_reconstruction_bound
#print axioms apeiron_word.glue_one_pass_reconstruction_bound
#print axioms apeiron_word.glue_two_pass_residual_scale_le
#print axioms apeiron_word.glue_two_pass_refines_one_pass
#print axioms apeiron_word.u32_val_lt
#print axioms apeiron_word.f32Exp_lt
#print axioms apeiron_word.f32Frac_lt
#print axioms apeiron_word.f32Man_lt
#print axioms apeiron_word.f32Man_ge
#print axioms apeiron_word.f32Ee_bounds
#print axioms apeiron_word.f32Man_sub
#print axioms apeiron_word.f32Man_norm
#print axioms apeiron_word.f32Ee_sub
#print axioms apeiron_word.f32Ee_norm
#print axioms apeiron_word.and_mask_eq
#print axioms apeiron_word.u32_bne_iff
#print axioms apeiron_word.u32_bne_false_iff
#print axioms apeiron_word.to_q32_mag_none_signed
#print axioms apeiron_word.map_val_eq_none
#print axioms apeiron_word.f32Val_lit
#print axioms apeiron_word.maxAbs_le_of_idx
#print axioms apeiron_word.le_maxAbs_idx
#print axioms apeiron_word.maxAbs_nonneg
#print axioms apeiron_word.resid_len
#print axioms apeiron_word.resid_get
#print axioms apeiron_word.roundHalfAway_lt_of_abs_lt
#print axioms apeiron_word.inv_pos
