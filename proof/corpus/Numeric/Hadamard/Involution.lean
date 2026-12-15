/-
The involution of the exact-integer Walsh–Hadamard core.

`fwht_int` is the unnormalized transform: `k` butterfly stages over `block = 2^k`-sized
segments. The Sylvester matrix satisfies `H · H = 2^k · 1` (`sylvester_mul_self`), so applying
the core twice returns `block` times the input. That is the involution the activation-side fold
relies on.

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

/-- **The reference involution.** On a length-`m·2^k` list, applying the `k`-stage integer
transform twice scales every entry by `2^k`. -/
theorem fwhtRef_involution (k m : ℕ) (xs : List ℤ) (hm : xs.length = m * 2 ^ k) :
    fwhtRef k (fwhtRef k xs) = xs.map (fun v => (2 : ℤ) ^ k * v) := by
  have hm' : (fwhtRef k xs).length = m * 2 ^ k := by rw [fwhtRef_length, hm]
  apply List.ext_getElem
  · rw [fwhtRef_length, fwhtRef_length, List.length_map]
  · intro i hi h2
    have hi0 : i < xs.length := by simpa [List.length_map] using hi
    rw [List.getElem_map]
    have hB : 0 < 2 ^ k := by positivity
    have hblk : i / 2 ^ k < m := Nat.div_lt_of_lt_mul (by rwa [hm] at hi0)
    have hj : i % 2 ^ k < 2 ^ k := Nat.mod_lt _ hB
    set seg := (xs.drop (i / 2 ^ k * 2 ^ k)).take (2 ^ k) with hsegdef
    have hlen1 : seg.length = 2 ^ k :=
      sylvester_seg_length k m xs hm (i / 2 ^ k) hblk
    have hseg1 : ((fwhtRef k xs).drop (i / 2 ^ k * 2 ^ k)).take (2 ^ k) = fwhtRef k seg :=
      fwhtRef_segment k m xs hm (i / 2 ^ k) hblk
    have hlen2 : (fwhtRef k seg).length = 2 ^ k := by rw [fwhtRef_length, hlen1]
    have hseg2 : ((fwhtRef k (fwhtRef k xs)).drop (i / 2 ^ k * 2 ^ k)).take (2 ^ k)
        = fwhtRef k (fwhtRef k seg) := by
      rw [fwhtRef_segment k m (fwhtRef k xs) hm' (i / 2 ^ k) hblk, hseg1]
    have hget1 : ((fwhtRef k (fwhtRef k xs)).drop (i / 2 ^ k * 2 ^ k))[i % 2 ^ k]?
        = some (((fwhtRef k (fwhtRef k xs)).drop (i / 2 ^ k * 2 ^ k)).take (2 ^ k))[i % 2 ^ k]? := by
      rw [List.getElem?_take_of_lt]
      rw [List.length_drop]
      omega
    have hget2 : ((fwhtRef k (fwhtRef k xs)).drop (i / 2 ^ k * 2 ^ k))[i % 2 ^ k]?
        = (fwhtRef k (fwhtRef k xs))[i]? := by
      rw [List.getElem?_drop]
      congr 1
      omega
    have hget3 : (fwhtRef k (fwhtRef k seg))[i % 2 ^ k]?
        = (sylvesterH k).mulVec
            (fun l : Fin (2 ^ k) => seg.get (Fin.cast hlen1.symm l)) ⟨i % 2 ^ k, hj⟩ := by
      have h := fwhtRef_getElem k seg hlen1 (i % 2 ^ k) hj
      rw [List.get_eq_getElem] at h
      rw [← h]
      rw [List.getElem?_eq_getElem (by rw [hlen2]; exact hj)]
      rfl
    have hget4 : ((fwhtRef k seg).get (Fin.cast hlen2.symm ⟨i % 2 ^ k, hj⟩))
        = (sylvesterH k).mulVec
            (fun l : Fin (2 ^ k) => seg.get (Fin.cast hlen1.symm l)) ⟨i % 2 ^ k, hj⟩ := by
      have h := fwhtRef_getElem k seg hlen1 (Fin.cast hlen2.symm ⟨i % 2 ^ k, hj⟩).val
        (Fin.cast hlen2.symm ⟨i % 2 ^ k, hj⟩).isLt
      rw [List.get_eq_getElem] at h
      rw [← h]
    have hfun : (fun l : Fin (2 ^ k) => (fwhtRef k seg).get (Fin.cast hlen2.symm l))
        = (fun l : Fin (2 ^ k) =>
            (sylvesterH k).mulVec (fun j : Fin (2 ^ k) => seg.get (Fin.cast hlen1.symm j)) l) := by
      funext l
      exact hget4
    have hget : (fwhtRef k (fwhtRef k xs))[i]'hi
        = (sylvesterH k).mulVec
            (fun l : Fin (2 ^ k) =>
              (sylvesterH k).mulVec (fun j : Fin (2 ^ k) => seg.get (Fin.cast hlen1.symm j)) l)
            ⟨i % 2 ^ k, hj⟩ := by
      have h1 : (fwhtRef k (fwhtRef k xs))[i]'hi
          = ((fwhtRef k (fwhtRef k xs)).drop (i / 2 ^ k * 2 ^ k))[i % 2 ^ k]'(by
              rw [List.length_drop]; omega) := by
        rw [List.getElem_drop]
        congr 1
        omega
      have h2 : ((fwhtRef k (fwhtRef k xs)).drop (i / 2 ^ k * 2 ^ k))[i % 2 ^ k]'(by
              rw [List.length_drop]; omega)
          = (((fwhtRef k (fwhtRef k xs)).drop (i / 2 ^ k * 2 ^ k)).take (2 ^ k))[i % 2 ^ k]'(by
              rw [List.length_take]
              exact ⟨by omega, hj⟩) := by
        rw [List.getElem_take]
      rw [h1, h2, hseg2]
      rw [← hget3]
      rw [List.getElem?_eq_getElem (by rw [hlen2]; exact hj)] at hget3
      rw [Option.some.inj hget3]
      rw [hfun]
    rw [hget, ← Matrix.mulVec_mulVec, sylvester_mul_self, Matrix.smul_mulVec,
      Matrix.one_mulVec]
    have hsegget : seg.get (Fin.cast hlen1.symm ⟨i % 2 ^ k, hj⟩) = xs[i]'hi0 := by
      rw [List.get_eq_getElem]
      rw [List.getElem_take, List.getElem_drop]
      congr 1
      omega
    rw [hsegget, smul_eq_mul]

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
  simpa [List.map_map] using
    fwhtRef_involution k.val (x.val.length / 2 ^ k.val) (x.val.map (·.val))
    (by
      rw [List.length_map]
      exact (Nat.div_mul_cancel (by rw [← hb]; exact hdiv)).symm)

end

end apeiron_word
