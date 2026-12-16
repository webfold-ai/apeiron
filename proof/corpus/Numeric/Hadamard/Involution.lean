/-
The involution of the exact-integer Walsh–Hadamard core.

`fwht_int` is the unnormalized transform: `k` butterfly stages over `block = 2^k`-sized
segments. The Sylvester matrix satisfies `H · H = 2^k · 1` (`sylvester_mul_self`), so applying
the core twice returns `block` times the input. The activation-side fold rotates by
`R = H·S/√block` (the sign vector `S`, then the butterflies, then the one normalization) and relies
on `R` being orthogonal, `RᵀR = 1`: in integer form signs, `fwht_int`, `fwht_int`, signs return
`block` times the input (`fwht_int_signed_orthogonal`), the sign square `S·S = 1`
(`smulList_involution`) cancelling on both sides.

The normalized `fwht_fixed` is not an involution: it multiplies by `C[k] / 2^32 ≈ 1/√(2^k)`
with one rounding per pass, so two passes return the input only up to that rounding (the Rust
test `fwht_fixed_involution_even_k` bounds the deviation by 2). This module therefore proves
the exact law of the core, not a false exact law of the normalized form.

No `sorry`, no `axiom`, no `decide` over an extracted body.
-/
import Numeric.Hadamard.FixedSpec

set_option linter.apeiron.notation false
set_option linter.apeiron.citation false

namespace apeiron_word

open Aeneas Aeneas.Std Result

open scoped Matrix

noncomputable section

/-- **One block.** On a `2^k`-long block the reference transform applied twice scales every
entry by `2^k`: the Sylvester matrix squares to `2^k · 1` (`sylvester_mul_self`). -/
theorem fwhtRef_involution_block (k : ℕ) (seg : List ℤ) (hlen : seg.length = 2 ^ k) :
    fwhtRef k (fwhtRef k seg) = seg.map (fun v => (2 : ℤ) ^ k * v) := by
  have hlen1 : (fwhtRef k seg).length = 2 ^ k := by rw [fwhtRef_length, hlen]
  have hlen2 : (fwhtRef k (fwhtRef k seg)).length = 2 ^ k := by rw [fwhtRef_length, hlen1]
  apply List.ext_getElem
  · rw [List.length_map, hlen2, hlen]
  · intro i hi hi2
    rw [List.getElem_map]
    have hi1 : i < (fwhtRef k seg).length := by rw [hlen1]; omega
    have h2 := fwhtRef_getElem k (fwhtRef k seg) hlen1 i hi1
    have hfun : (fun j : Fin (2 ^ k) => (fwhtRef k seg).get (Fin.cast hlen1.symm j)) =
        (sylvesterH k).mulVec (fun l : Fin (2 ^ k) => seg.get (Fin.cast hlen.symm l)) := by
      funext j
      have h1 := fwhtRef_getElem k seg hlen j.val (by rw [hlen]; exact j.isLt)
      simpa using h1
    rw [h2, hfun, Matrix.mulVec_mulVec, sylvester_mul_self, Matrix.smul_mulVec,
      Matrix.one_mulVec, Pi.smul_apply, smul_eq_mul]
    have hsegget : seg.get (Fin.cast hlen.symm ⟨i, by omega⟩) = seg[i]'(by rw [hlen]; omega) := by
      simp [List.get_eq_getElem]
    rw [hsegget]

/-- **The reference involution.** On a length-`m·2^k` list, applying the `k`-stage integer
transform twice scales every entry by `2^k`: split at the last block, transform block by block
(`fwhtRef_split`, `fwhtRef_append`) and apply [`fwhtRef_involution_block`] to each. -/
theorem fwhtRef_involution (k m : ℕ) (xs : List ℤ) (hm : xs.length = m * 2 ^ k) :
    fwhtRef k (fwhtRef k xs) = xs.map (fun v => (2 : ℤ) ^ k * v) := by
  induction m generalizing xs with
  | zero =>
      have h0 : xs = [] := List.eq_nil_of_length_eq_zero (by omega)
      subst h0
      have h1 : fwhtRef k [] = [] := by
        apply List.eq_nil_of_length_eq_zero
        rw [fwhtRef_length]
        rfl
      simp only [h1, List.map_nil]
  | succ m ih =>
      have hpow : (m + 1) * 2 ^ k = m * 2 ^ k + 2 ^ k := by ring
      have hpx : m * 2 ^ k ≤ xs.length := by
        rw [hm]
        exact Nat.mul_le_mul_right _ (Nat.le_succ m)
      have hptake : (xs.take (m * 2 ^ k)).length = m * 2 ^ k := by
        rw [List.length_take, Nat.min_eq_left hpx]
      have hpdrop : (xs.drop (m * 2 ^ k)).length = 2 ^ k := by
        rw [List.length_drop, hm, hpow]
        omega
      have hxs : 2 ^ k ∣ xs.length := by rw [hm]; exact dvd_mul_left _ _
      have hx1 : 2 ^ k ∣ (fwhtRef k (xs.take (m * 2 ^ k))).length := by
        rw [fwhtRef_length, hptake]
        exact dvd_mul_left _ _
      have hy1 : 2 ^ k ∣ (fwhtRef k (xs.drop (m * 2 ^ k))).length := by
        rw [fwhtRef_length, hpdrop]
      have h1 : fwhtRef k xs =
          fwhtRef k (xs.take (m * 2 ^ k)) ++ fwhtRef k (xs.drop (m * 2 ^ k)) :=
        fwhtRef_split k xs (m * 2 ^ k) (dvd_mul_left _ _) hpx hxs
      have h2 : fwhtRef k (fwhtRef k xs) =
          fwhtRef k (fwhtRef k (xs.take (m * 2 ^ k))) ++
            fwhtRef k (fwhtRef k (xs.drop (m * 2 ^ k))) :=
        Eq.trans (congrArg (fwhtRef k) h1) (fwhtRef_append k _ _ hx1 hy1)
      rw [h2, fwhtRef_involution_block k (xs.drop (m * 2 ^ k)) hpdrop,
        ih (xs.take (m * 2 ^ k)) hptake, ← List.map_append, List.take_append_drop]

/-- **The sign square.** A `±1` sign vector applied twice is the identity: `s ⊙ (s ⊙ x) = x`. -/
theorem smulList_involution (ss xs : List ℤ) (hlen : ss.length = xs.length)
    (hgood : ∀ v ∈ ss, |v| = 1) : smulList ss (smulList ss xs) = xs := by
  have hlen' : (smulList ss xs).length = ss.length := by rw [smulList_length, hlen, Nat.min_self]
  have hlen2 : (smulList ss (smulList ss xs)).length = xs.length := by
    rw [smulList_length, hlen', Nat.min_self, hlen]
  apply List.ext_getElem
  · exact hlen2
  · intro i _ hi
    have hss : i < ss.length := by omega
    have hile : i < (smulList ss xs).length := by omega
    have e1 : (smulList ss xs)[i]? = some (ss[i] * xs[i]) :=
      smulList_getElem?_some ss xs i (List.getElem?_eq_getElem hss) (List.getElem?_eq_getElem hi)
    have e1' : (smulList ss xs)[i] = ss[i] * xs[i] :=
      Option.some.inj ((List.getElem?_eq_getElem hile).symm.trans e1)
    have e2 : (smulList ss (smulList ss xs))[i]? = some (ss[i] * (smulList ss xs)[i]) :=
      smulList_getElem?_some ss (smulList ss xs) i (List.getElem?_eq_getElem hss)
        (List.getElem?_eq_getElem hile)
    rw [e1'] at e2
    have hv : ss[i] ∈ ss := List.getElem_mem hss
    have habs := hgood _ hv
    have hsq : ss[i] * ss[i] = 1 := by
      nlinarith [sq_abs (ss[i]), habs]
    have hile2 : i < (smulList ss (smulList ss xs)).length := by omega
    have e2' : (smulList ss (smulList ss xs))[i] = ss[i] * (ss[i] * xs[i]) :=
      Option.some.inj ((List.getElem?_eq_getElem hile2).symm.trans e2)
    rw [e2', show ss[i] * (ss[i] * xs[i]) = ss[i] * ss[i] * xs[i] by ring, hsq, one_mul]

/-- The sign multiply passes through a left scaling: `s ⊙ (c · xs) = c · (s ⊙ xs)`. -/
theorem smulList_map_mul_left (ss xs : List ℤ) (c : ℤ) :
    smulList ss (xs.map (fun v => c * v)) = (smulList ss xs).map (fun v => c * v) := by
  apply List.ext_getElem?
  intro i
  by_cases h1 : i < ss.length
  · by_cases h2 : i < xs.length
    · have e1 := smulList_getElem?_some ss xs i (List.getElem?_eq_getElem h1)
        (List.getElem?_eq_getElem h2)
      have e2 := smulList_getElem?_some ss (xs.map (fun v => c * v)) i
        (List.getElem?_eq_getElem h1)
        (List.getElem?_eq_getElem (by rw [List.length_map]; exact h2))
      rw [e2, List.getElem?_map, e1]
      simp only [Option.map_some]
      rw [List.getElem_map]
      exact congrArg some (by ring)
    · rw [List.getElem?_eq_none (by simp only [smulList_length, List.length_map]; omega),
        List.getElem?_map, List.getElem?_eq_none (by simp only [smulList_length]; omega)]
      rfl
  · rw [List.getElem?_eq_none (by simp only [smulList_length, List.length_map]; omega),
      List.getElem?_map, List.getElem?_eq_none (by simp only [smulList_length]; omega)]
    rfl

/-- **The extracted involution.** Under `block = 2^k`, `block ∣ x.len` and the double window
`|x_i| · 2^(2k) ≤ 2^63 − 1` (the bound that keeps the second pass's checked arithmetic from
overflowing on cancellation), `fwht_int` applied twice returns `Ok ()` and the input scaled by
`block`. The first pass's window and the second pass's window are both instances of the double
window via `fwhtRef_abs_le`. -/
theorem fwht_int_involution (x : Slice I64) (block k : Usize)
    (hb : block.val = 2 ^ k.val) (hk1 : 1 ≤ k.val) (hk16 : k.val ≤ 16)
    (hdiv : block.val ∣ x.val.length)
    (hwin : ∀ i (hi : i < x.val.length), |(x.val[i]).val| * 2 ^ (2 * k.val) ≤ i64Ceil) :
    ∃ x' x'', hadamard.fwht_int x block = ok (core.result.Result.Ok (), x') ∧
      hadamard.fwht_int x' block = ok (core.result.Result.Ok (), x'') ∧
      x''.val.map (·.val) = x.val.map (fun v => 2 ^ k.val * v.val) := by
  have h2k : (2 : ℕ) ^ k.val ≤ 2 ^ (2 * k.val) :=
    Nat.pow_le_pow_right (by norm_num) (by omega)
  have hwin1 : ∀ i (hi : i < x.val.length), |(x.val[i]).val| * 2 ^ k.val ≤ i64Ceil := by
    intro i hi
    have h := hwin i hi
    have h2kz : (2 : ℤ) ^ k.val ≤ 2 ^ (2 * k.val) := by exact_mod_cast h2k
    nlinarith [abs_nonneg (x.val[i]).val]
  obtain ⟨x1, hok1, hmap1⟩ := fwht_int_spec x block k hb hk1 hk16 hdiv hwin1
  have hlen : x1.val.length = x.val.length := by
    have h := congrArg List.length hmap1
    rw [fwhtRef_length, List.length_map, List.length_map] at h
    exact h
  have hdiv1 : block.val ∣ x1.val.length := by rw [hlen]; exact hdiv
  have hwinm : ∀ y ∈ (x.val.map (·.val)), |y| * 2 ^ (2 * k.val) ≤ i64Ceil := by
    intro y hy
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hy
    obtain ⟨i, hi, hiv⟩ := List.mem_iff_getElem.mp hv
    rw [← hiv]
    exact hwin i hi
  have hwin2 : ∀ i (hi : i < x1.val.length), |(x1.val[i]).val| * 2 ^ k.val ≤ i64Ceil := by
    intro i hi
    have hmapi : (x1.val.map (·.val))[i]? = some (x1.val[i]'hi).val := by
      rw [List.getElem?_map, List.getElem?_eq_getElem hi]
      rfl
    rw [hmap1] at hmapi
    have hy : (x1.val[i]'hi).val ∈ fwhtRef k.val (x.val.map (·.val)) :=
      List.mem_iff_getElem?.mpr ⟨i, hmapi⟩
    have hbound := fwhtRef_abs_le (2 * k.val) k.val (by omega) (x.val.map (·.val)) hwinm
      (x1.val[i]'hi).val hy
    rw [show 2 * k.val - k.val = k.val by omega] at hbound
    exact hbound
  obtain ⟨x2, hok2, hmap2⟩ := fwht_int_spec x1 block k hb hk1 hk16 hdiv1 hwin2
  refine ⟨x1, x2, hok1, hok2, ?_⟩
  rw [hmap2, hmap1]
  have hm' : (x.val.map (·.val)).length = x.val.length / 2 ^ k.val * 2 ^ k.val := by
    rw [List.length_map]
    exact (Nat.div_mul_cancel (by rw [← hb]; exact hdiv)).symm
  have hinv : fwhtRef k.val (fwhtRef k.val (x.val.map (·.val))) =
      (x.val.map (·.val)).map (fun v => (2 : ℤ) ^ k.val * v) :=
    fwhtRef_involution k.val _ _ hm'
  have h4 : (x.val.map (·.val)).map (fun v => (2 : ℤ) ^ k.val * v) =
      x.val.map (fun v => (2 : ℤ) ^ k.val * v.val) := by
    rw [List.map_map]
    rfl
  exact hinv.trans h4

/-- **The signed rotation's inverse — the law the activation-side fold relies on.** The fold
rotates by `R = H·S/√block` (`fwht_fixed`: the signs, then the butterflies, then the one
normalization), and `R` is orthogonal: `RᵀR = I` with `Rᵀ = S·H/√block`. In integer form, with
the extracted bodies: the extracted sign multiply (`fwht_fixed_loop2`), `fwht_int` twice, the
sign multiply again, returns the input scaled by `block`. This is what `⟨R w, R x⟩ = ⟨w, x⟩`
rests on. The one-sided composition is not an involution and no theorem claims it: at
`block = 2`, `(H·S)² = [[0, −2], [2, 0]]` is a quarter-turn, and the normalization adds one
rounding per pass (`fwht_fixed_involution_even_k` bounds that by 2). -/
theorem fwht_int_signed_orthogonal (x : Slice I64) (s : Slice I8) (block k : Usize)
    (hb : block.val = 2 ^ k.val) (hk1 : 1 ≤ k.val) (hk16 : k.val ≤ 16)
    (hlen : s.val.length = x.val.length) (hsgood : signsGood s)
    (hdiv : block.val ∣ x.val.length)
    (hwin : ∀ i (hi : i < x.val.length), |(x.val[i]'hi).val| * 2 ^ (3 * k.val) ≤ i64Ceil) :
    ∃ x1 x2 x3 x4 : Slice I64,
      hadamard.fwht_fixed_loop2 x s 0#usize true none = ok (x1, none) ∧
      hadamard.fwht_int x1 block = ok (core.result.Result.Ok (), x2) ∧
      hadamard.fwht_int x2 block = ok (core.result.Result.Ok (), x3) ∧
      hadamard.fwht_fixed_loop2 x3 s 0#usize true none = ok (x4, none) ∧
      x4.val.map (·.val) = x.val.map (fun v => 2 ^ k.val * v.val) := by
  have hsabs : ∀ v ∈ s.val.map (·.val), |v| = 1 := by
    intro v hv
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hv
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp ha
    rcases signsGood_good s hsgood i a hi with h | h <;> rw [h] <;> norm_num
  -- every smaller window follows from the `3k` window
  have hwin_le : ∀ e (he : e ≤ 3 * k.val) (i : ℕ) (hi : i < x.val.length),
      |(x.val[i]'hi).val| * 2 ^ e ≤ i64Ceil := by
    intro e he i hi
    have hp : (2 : ℤ) ^ e ≤ 2 ^ (3 * k.val) := pow_le_pow_right₀ (by norm_num) he
    exact le_trans (mul_le_mul_of_nonneg_left hp (abs_nonneg _)) (hwin i hi)
  have hslen : ∀ (j : ℕ) (a : I8), s.val[j]? = some a → a.val = 1 ∨ a.val = -1 :=
    signsGood_good s hsgood
  have hne : ∀ (j : ℕ) (a : I8) (b : I64), s.val[j]? = some a → x.val[j]? = some b →
      a.val = -1 → b.val ≠ I64.min := by
    intro j a b _ hjb _
    exact i64_ne_min_of_win x k hk1 (hwin_le k.val (by omega)) hjb
  obtain ⟨x1, hloop1, hmap1⟩ := fwht_fixed_loop2_spec x s hlen hslen hne
  have hlen1 : x1.val.length = x.val.length := by
    have h := congrArg List.length hmap1
    simp only [smulList_length, List.length_map, hlen, Nat.min_self] at h
    exact h
  -- the signed input: entry `i` of `x1` is entry `i` of `s ⊙ x`
  have hx1 : ∀ i (hi : i < x1.val.length), (x1.val[i]'hi).val =
      (smulList (s.val.map (·.val)) (x.val.map (·.val)))[i]'(by
        simpa only [smulList_length, List.length_map, hlen, Nat.min_self, hlen1] using hi) := by
    intro i hi
    have hile : i < (smulList (s.val.map (·.val)) (x.val.map (·.val))).length :=
      by simpa only [smulList_length, List.length_map, hlen, Nat.min_self, hlen1] using hi
    have hmapi : (x1.val.map (·.val))[i]? = some (x1.val[i]'hi).val := by
      rw [List.getElem?_map, List.getElem?_eq_getElem hi]
      rfl
    rw [hmap1, List.getElem?_eq_getElem hile] at hmapi
    exact (Option.some.inj hmapi).symm
  -- the sign multiply keeps the `2k` window
  have hwinx1 : ∀ i (hi : i < x1.val.length), |(x1.val[i]'hi).val| * 2 ^ (2 * k.val) ≤ i64Ceil := by
    intro i hi
    rw [hx1 i hi]
    exact smulList_window (s.val.map (·.val)) (x.val.map (·.val)) hsabs (2 * k.val)
      (by
        intro j hjj
        have hjj' : j < x.val.length := by simpa only [List.length_map] using hjj
        rw [List.getElem_map]
        exact hwin_le (2 * k.val) (by omega) j hjj')
      i (by
        simpa only [smulList_length, List.length_map, hlen, Nat.min_self, hlen1] using hi)
  obtain ⟨x2, x3, hok1, hok2, hmap2⟩ := fwht_int_involution x1 block k hb hk1 hk16
    (by rw [hlen1]; exact hdiv) hwinx1
  have hlen3 : x3.val.length = x.val.length := by
    have h := congrArg List.length hmap2
    simp only [List.length_map] at h
    rw [hlen1] at h
    exact h
  -- entry `i` of `x3` is `2^k ·` entry `i` of `s ⊙ x`
  have hx3 : ∀ i (hi : i < x3.val.length), (x3.val[i]'hi).val =
      (2 : ℤ) ^ k.val *
        (smulList (s.val.map (·.val)) (x.val.map (·.val)))[i]'(by
          simpa only [smulList_length, List.length_map, hlen, Nat.min_self, hlen3] using hi) := by
    intro i hi
    have hile : i < (smulList (s.val.map (·.val)) (x.val.map (·.val))).length :=
      by simpa only [smulList_length, List.length_map, hlen, Nat.min_self, hlen3] using hi
    have hmapi : (x3.val.map (·.val))[i]? = some (x3.val[i]'hi).val := by
      rw [List.getElem?_map, List.getElem?_eq_getElem hi]
      rfl
    rw [hmap2] at hmapi
    rw [show List.map (fun v : I64 => (2 : ℤ) ^ k.val * v.val) ↑x1 =
      List.map (fun z : ℤ => (2 : ℤ) ^ k.val * z) (List.map (fun x : I64 => x.val) ↑x1) from
      (List.map_map).symm] at hmapi
    rw [hmap1, List.getElem?_map, List.getElem?_eq_getElem hile, Option.map_some] at hmapi
    exact (Option.some.inj hmapi).symm
  -- so `x3` carries the `2k` window again
  have hwin3 : ∀ i (hi : i < x3.val.length), |(x3.val[i]'hi).val| * 2 ^ (2 * k.val) ≤ i64Ceil := by
    intro i hi
    have hile : i < (smulList (s.val.map (·.val)) (x.val.map (·.val))).length :=
      by simpa only [smulList_length, List.length_map, hlen, Nat.min_self, hlen3] using hi
    have hbound := smulList_window (s.val.map (·.val)) (x.val.map (·.val)) hsabs (3 * k.val)
      (by
        intro j hjj
        have hjj' : j < x.val.length := by simpa only [List.length_map] using hjj
        rw [List.getElem_map]
        exact hwin j hjj')
      i hile
    rw [hx3 i hi, abs_mul, abs_of_nonneg (by positivity : (0 : ℤ) ≤ 2 ^ k.val)]
    have hpow : (2 : ℤ) ^ k.val * 2 ^ (2 * k.val) = 2 ^ (3 * k.val) := by
      rw [← pow_add]
      congr 1
      omega
    calc ((2 : ℤ) ^ k.val * |(smulList (s.val.map (·.val)) (x.val.map (·.val)))[i]'hile|) *
          2 ^ (2 * k.val) =
        ((2 : ℤ) ^ k.val * 2 ^ (2 * k.val)) *
          |(smulList (s.val.map (·.val)) (x.val.map (·.val)))[i]'hile| := by ring
      _ = |(smulList (s.val.map (·.val)) (x.val.map (·.val)))[i]'hile| * 2 ^ (3 * k.val) := by
        rw [hpow]
        ring
      _ ≤ i64Ceil := hbound
  have hne3 : ∀ (j : ℕ) (a : I8) (b : I64), s.val[j]? = some a → x3.val[j]? = some b →
      a.val = -1 → b.val ≠ I64.min := by
    intro j a b _ hjb _
    exact i64_ne_min_of_win x3 k hk1 (by
      intro i hi
      exact le_trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_right₀ (by norm_num) (by omega : k.val ≤ 2 * k.val)) (abs_nonneg _))
        (hwin3 i hi)) hjb
  obtain ⟨x4, hloop4, hmap4⟩ := fwht_fixed_loop2_spec x3 s (by rw [hlen3]; exact hlen) hslen hne3
  refine ⟨x1, x2, x3, x4, hloop1, hok1, hok2, hloop4, ?_⟩
  rw [hmap4, hmap2,
    show List.map (fun v : I64 => (2 : ℤ) ^ k.val * v.val) ↑x1 =
      List.map (fun z : ℤ => (2 : ℤ) ^ k.val * z) (List.map (fun x : I64 => x.val) ↑x1) from
      (List.map_map).symm,
    hmap1, smulList_map_mul_left,
    smulList_involution _ _ (by simp only [List.length_map, hlen]) hsabs,
    List.map_map]
  rfl
end

end apeiron_word
