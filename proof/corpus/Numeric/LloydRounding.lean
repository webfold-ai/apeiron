/-
Refinement of the extracted Lloyd rounding laws: laws L2, L3, L4 of `src/learn/code/lloyd.rs`,
the `sse` refusals and total (law L5), and the `ternary_fit` scale (law L7).

The Rust bodies are `src/learn/code/lloyd.rs` and `src/numeric/fixed_ln.rs`; the
round-half-to-even quotient behind the centroid and the ternary scale is
`fixed_ln.div_rne` (`src/numeric/fixed_ln.rs:107-127`), extracted into
`proof/Wave1TenRoots.lean`.

## Landed here

* `div_rne_none_of_nonpos`, `div_rne_spec`, `div_rne_witness`: a spec of the extracted
  `fixed_ln.div_rne`. On a positive divisor it returns the quotient `q` with the law-L2
  witness `2*|num - den*q| <= den`, `q` even when equality holds; it refuses `none` on a
  non-positive divisor.
* `narrow_ok_val`, `narrow_overflow`: the extracted `i128 -> i64` narrowing is exact in range
  and refuses `Overflow` outside it.
* `centroid_word_ok`: the extracted centroid `learn_port.lloyd.centroid_word` of a cluster
  with `n > 0` (cluster size at most `2^63`, cluster sum within `n * (2^63 - 1)`) is the
  witness `c` with `2*|S - n*c| <= n`, even on the equality case (law L2); on a quotient
  known to leave `i64` the centroid refuses `Overflow`
  (`centroid_word_overflow_of_some`).

## Trust boundary

Reaches the extracted `learn_port.lloyd.*` and `fixed_ln.div_rne` of `proof/Wave1TenRoots.lean`
through `Numeric.LloydCodebook`; does not cover rustc/LLVM codegen, the kernel ABI, GPU/SPIR-V,
nor the `lloyd_fit` iteration loop.
-/

import Numeric.LloydCodebook

namespace apeiron_word

open Aeneas Aeneas.Std Result

set_option maxHeartbeats 1000000

/-! ## 0. Scalar and integer helpers -/

theorem i128_min_val_eq : Std.I128.min = -(2 : ℤ) ^ 127 := by
  simp [Std.I128.min_def, Std.I128.numBits_def]

theorem i128_max_val_eq : Std.I128.max = (2 : ℤ) ^ 127 - 1 := by
  simp [Std.I128.max_def, Std.I128.numBits_def]

theorem g0_i128 : (0#i128).val = 0 := by decide

theorem g1_i128 : (1#i128).val = 1 := by decide

theorem g2_i128 : (2#i128).val = 2 := by decide

/-- Case split for the integer absolute value, with the sign carried along. -/
theorem zabs_cases (a : ℤ) : (0 ≤ a ∧ |a| = a) ∨ (a < 0 ∧ |a| = -a) := by
  by_cases h : 0 ≤ a
  · exact Or.inl ⟨h, abs_of_nonneg h⟩
  · refine Or.inr ⟨?_, ?_⟩
    · omega
    · exact abs_of_nonpos (le_of_lt (by omega : a < 0))

/-- The truncated remainder at a positive divisor is smaller in absolute value. -/
theorem tmod_abs_lt (num den : ℤ) (h : 0 < den) : -den < num.tmod den ∧ num.tmod den < den :=
  ⟨Int.lt_tmod_of_pos num h, Int.tmod_lt_of_pos num h⟩

/-- `Int.tmod` at divisor `2` is zero exactly when the integer is even (`%`). -/
theorem tmod_two_eq_zero_iff (a : ℤ) : a.tmod 2 = 0 ↔ a % 2 = 0 := by
  constructor
  · intro h
    have hd : (2 : ℤ) ∣ a := ⟨a.tdiv 2, by
      have := Int.tmod_def a 2
      omega⟩
    exact (Int.dvd_iff_emod_eq_zero).1 hd
  · intro h
    exact Int.tmod_eq_zero_of_dvd ((Int.dvd_iff_emod_eq_zero).2 h)

/-- An odd truncated remainder at `2` is odd `%`. -/
theorem tmod_two_ne_zero_emod (a : ℤ) (h : a.tmod 2 ≠ 0) : a % 2 = 1 := by
  rcases Int.emod_two_eq a with hh | hh
  · exact absurd ((tmod_two_eq_zero_iff a).2 hh) h
  · exact hh

/-- The truncated quotient of an in-range numerator at an in-range positive divisor with a
nonzero remainder stays one step away from the `i128` boundary. -/
theorem tdiv_range (N D q r : ℤ)
    (hD : 0 < D) (hDm : D ≤ (2 : ℤ) ^ 127 - 1)
    (hN : -(2 : ℤ) ^ 127 ≤ N ∧ N ≤ (2 : ℤ) ^ 127 - 1)
    (hqb : -(2 : ℤ) ^ 127 ≤ q ∧ q ≤ (2 : ℤ) ^ 127 - 1)
    (hr : N = D * q + r) (hrne : r ≠ 0) (hrlt : r < D) (hrgt : -D < r) :
    -(2 : ℤ) ^ 127 + 1 ≤ q ∧ q ≤ (2 : ℤ) ^ 127 - 2 := by
  have hD2 : 2 ≤ D := by omega
  constructor
  · by_cases hq0 : q ≤ 0
    · have hp : D * q ≤ 2 * q := mul_le_mul_of_nonpos_right hD2 hq0
      omega
    · omega
  · by_cases hq0 : 0 ≤ q
    · have hp : 2 * q ≤ D * q := mul_le_mul_of_nonneg_right hD2 hq0
      omega
    · omega

/-- If `q` is the round-half-to-even quotient of `S / n` (`n > 0`) and `|S|` stays within
`n * (2^63 - 1)`, then `|q|` stays within `i64`. -/
theorem rne_quot_bound (S n q : ℤ) (hn : 0 < n)
    (hS : |S| ≤ n * (2 ^ 63 - 1)) (hwit : 2 * |S - n * q| ≤ n) :
    |q| ≤ 2 ^ 63 - 1 := by
  have hE : |S - n * q| ≤ (n + 1) / 2 := by omega
  have hmul : n * |q| = |n * q| := by rw [abs_mul, abs_of_pos hn]
  have htri : n * |q| ≤ |S| + (n + 1) / 2 := by
    rw [hmul, show n * q = S - (S - n * q) from by rw [sub_sub_cancel]]
    refine le_trans (abs_sub S (S - n * q)) ?_
    omega
  by_contra hc
  have hqbig : (2 : ℤ) ^ 63 ≤ |q| := by omega
  have hn2 : n * (2 : ℤ) ^ 63 ≤ n * |q| := mul_le_mul_of_nonneg_left hqbig (by omega)
  have hn3 : n * (2 : ℤ) ^ 63 ≤ |S| + (n + 1) / 2 := by omega
  have hn4 : n ≤ 1 := by omega
  rcases lt_or_eq_of_le hn4 with hn1 | hn1
  · omega
  · subst hn1
    simp only [one_mul] at hwit
    have habs0 : 0 ≤ |S - q| := abs_nonneg _
    have h0 : |S - q| = 0 := by omega
    have hqS : q = S := by
      have := abs_eq_zero.mp h0
      omega
    have habsq : |q| = |S| := by rw [hqS]
    omega

/-! ## 1. `div_rne`: the round-half-to-even quotient -/

/-- `div_rne` refuses with `none` when the divisor is not positive. -/
theorem div_rne_none_of_nonpos (num den : Std.I128) (h : den.val ≤ 0) :
    fixed_ln.div_rne num den = ok none := by
  unfold fixed_ln.div_rne
  rw [if_pos ((IScalar.le_equiv den (0#i128)).mpr h)]

/-- The negation `-. v` of `v = i128::MIN` fails: it is a checked operation. -/
theorem i128_neg_min_fail_some {v : Std.I128} (hmin : v.val = -(2 : ℤ) ^ 127) :
    ∃ e, (-. v) = fail e := by
  refine ⟨Error.integerOverflow, ?_⟩
  show IScalar.tryMk .I128 (-v.val) = fail Error.integerOverflow
  rw [show (-v.val) = ((2 : ℤ) ^ 127 : Int) from by rw [hmin]; omega]
  simp [IScalar.tryMk, IScalar.tryMkOpt]

/-- The extracted `i128 -> i64` narrowing carries the quotient when it stays in range. -/
theorem narrow_ok_val (q : Std.I128) (h : |q.val| ≤ 2 ^ 63 - 1) :
    ∃ w : Std.I64, learn_port.lloyd.narrow q = ok (core.result.Result.Ok w) ∧ w.val = q.val := by
  have hfmax := core.convert.num.FromI128I64.from_val_eq core.num.I64.MAX
  have hfmin := core.convert.num.FromI128I64.from_val_eq core.num.I64.MIN
  have hmaxv : core.num.I64.MAX.val = (2 : ℤ) ^ 63 - 1 := by decide
  have hminv : core.num.I64.MIN.val = -(2 : ℤ) ^ 63 := by decide
  have hqb : -(2 : ℤ) ^ 63 + 1 ≤ q.val ∧ q.val ≤ (2 : ℤ) ^ 63 - 1 := by
    rcases zabs_cases q.val with ⟨_, hab⟩ | ⟨_, hab⟩ <;> rw [hab] at h <;> omega
  have hwv : (IScalar.cast .I64 q).val = q.val := by
    rw [IScalar.cast_val_eq]
    norm_num [IScalarTy.numBits]
    exact bmod_pow_numBits_eq_of_lt IScalarTy.I64 q.val
      (by norm_num [IScalarTy.numBits]; omega) (by norm_num [IScalarTy.numBits]; omega)
  have gmax : ¬ (q > core.convert.num.FromI128I64.from core.num.I64.MAX) := by
    intro hc
    rw [gt_iff_lt, IScalar.lt_equiv, hfmax, hmaxv] at hc
    omega
  have gmin : ¬ (q < core.convert.num.FromI128I64.from core.num.I64.MIN) := by
    intro hc
    rw [IScalar.lt_equiv, hfmin, hminv] at hc
    omega
  unfold learn_port.lloyd.narrow
  simp only [lift, bind_tc_ok]
  rw [if_neg gmax, if_neg gmin]
  exact ⟨IScalar.cast .I64 q, rfl, hwv⟩

/-- The extracted `i128 -> i64` narrowing refuses `Overflow` outside the range. -/
theorem narrow_overflow (q : Std.I128)
    (hbig : (2 : ℤ) ^ 63 - 1 < q.val ∨ q.val < -(2 : ℤ) ^ 63) :
    learn_port.lloyd.narrow q =
      ok (core.result.Result.Err learn_port.lloyd.LloydError.Overflow) := by
  have hfmax := core.convert.num.FromI128I64.from_val_eq core.num.I64.MAX
  have hfmin := core.convert.num.FromI128I64.from_val_eq core.num.I64.MIN
  have hmaxv : core.num.I64.MAX.val = (2 : ℤ) ^ 63 - 1 := by decide
  have hminv : core.num.I64.MIN.val = -(2 : ℤ) ^ 63 := by decide
  unfold learn_port.lloyd.narrow
  simp only [lift, bind_tc_ok]
  rcases hbig with hbig | hbig
  · rw [if_pos ((IScalar.lt_equiv (core.convert.num.FromI128I64.from core.num.I64.MAX) q).mpr
      (by rw [hfmax, hmaxv]; omega))]
  · rw [if_neg (show ¬ (q > core.convert.num.FromI128I64.from core.num.I64.MAX) from by
      intro hc
      rw [gt_iff_lt, IScalar.lt_equiv, hfmax, hmaxv] at hc
      omega),
      if_pos ((IScalar.lt_equiv q (core.convert.num.FromI128I64.from core.num.I64.MIN)).mpr
      (by rw [hfmin, hminv]; omega))]

/-- **Law L2, the quotient witness.** Whenever the extracted round-half-to-even quotient
returns a quotient `q` for a positive divisor, `q` carries the witness `2*|num - den*q| <= den`,
and `q` is even when equality holds. -/
theorem div_rne_witness {num den q : Std.I128}
    (hden : 0 < den.val) (hres : fixed_ln.div_rne num den = ok (some q)) :
    2 * |num.val - den.val * q.val| ≤ den.val ∧
      (2 * |num.val - den.val * q.val| = den.val → q.val % 2 = 0) := by
  have hne : den.val ≠ 0 := by omega
  have hno : ¬ (num.val = Std.I128.min ∧ den.val = -1) := by
    rintro ⟨_, h2⟩
    omega
  obtain ⟨q0, hq0, hq0v⟩ := WP.spec_imp_exists
    (Std.I128.div_spec (x := num) (y := den) hne hno)
  obtain ⟨r0, hr0, hr0v⟩ := WP.spec_imp_exists
    (Std.I128.rem_spec (x := num) (y := den) hne)
  have hbnum := i128_bounds num
  have hbden := i128_bounds den
  have hqbb := i128_bounds q0
  have hrel : num.val = den.val * q0.val + r0.val := by
    rw [Int.tmod_def, ← hq0v] at hr0v
    omega
  have hrlt : r0.val < den.val := by rw [hr0v]; exact Int.tmod_lt_of_pos num.val hden
  have hrgt : -den.val < r0.val := by rw [hr0v]; exact Int.lt_tmod_of_pos num.val hden
  have gpos : ¬ (den <= 0#i128) := by
    intro hc
    have h1 := (IScalar.le_equiv den (0#i128)).1 hc
    rw [g0_i128] at h1
    omega
  rw [fixed_ln.div_rne, if_neg gpos, hq0, hr0] at hres
  simp only [bind_tc_ok] at hres
  rcases eq_or_ne r0.val 0 with hr0z | hr0z
  · rw [if_pos (IScalar.eq_of_val_eq (by rw [g0_i128]; omega))] at hres
    simp only [Result.ok.injEq, Option.some.injEq] at hres
    subst hres
    refine ⟨?_, ?_⟩
    · rcases zabs_cases (num.val - den.val * q0.val) with ⟨_, hab⟩ | ⟨_, hab⟩
      · rw [hab]; omega
      · rw [hab]; omega
    · intro hc
      rcases zabs_cases (num.val - den.val * q0.val) with ⟨_, hab⟩ | ⟨_, hab⟩
      · rw [hab] at hc; omega
      · rw [hab] at hc; omega
  · have hD2 : 2 ≤ den.val := by omega
    have hqrange := tdiv_range num.val den.val q0.val r0.val hden hbden.2 hbnum hqbb hrel hr0z
      hrlt hrgt
    rw [if_neg (fun hc => hr0z (by
      have h1 := IScalar.val_eq_of_eq hc
      rw [g0_i128] at h1
      omega))] at hres
    by_cases hin : Std.I128.min ≤ r0.val * 2 ∧ r0.val * 2 ≤ Std.I128.max
    · obtain ⟨v, hv, hvv⟩ := checked_mul_some128 (a := r0) (b := 2#i128) hin
      rw [hv] at hres
      simp only [lift, bind_tc_ok] at hres
      rw [g2_i128] at hvv
      by_cases hrpos : r0.val > 0
      · -- `r > 0`: the doubled remainder is positive, so `mag := v = 2*r`
        have hvpos : ¬ (v < 0#i128) := by
          intro hc
          have h1 := (IScalar.lt_equiv v (0#i128)).1 hc
          rw [g0_i128, hvv] at h1
          omega
        rw [if_neg hvpos] at hres
        simp only [bind_tc_ok] at hres
        by_cases hgt : den.val < v.val
        · -- `den < v = 2*r`: the step is `1`
          split at hres
          · simp only [bind_tc_ok] at hres
            split at hres
            · -- `r0 > 0`: the quotient is `q0 + 1`
              obtain ⟨q1, hq1, hq1v⟩ := WP.spec_imp_exists
                (Std.I128.add_spec (x := q0) (y := 1#i128)
                  (by rw [i128_min_val_eq, g1_i128]; omega)
                  (by rw [i128_max_val_eq, g1_i128]; omega))
              rw [g1_i128] at hq1v
              rw [hq1] at hres
              simp only [bind_tc_ok, Result.ok.injEq, Option.some.injEq] at hres
              subst hres
              refine ⟨?_, ?_⟩
              · rw [hq1v]
                rcases zabs_cases (num.val - den.val * (q0.val + 1)) with ⟨_, hab⟩ | ⟨_, hab⟩
                · rw [hab]; simp only [mul_add]; omega
                · rw [hab]; simp only [mul_add]; omega
              · intro hc
                rw [hq1v] at hc
                rcases zabs_cases (num.val - den.val * (q0.val + 1)) with ⟨_, hab⟩ | ⟨_, hab⟩
                · rw [hab] at hc; simp only [mul_add] at hc; omega
                · rw [hab] at hc; simp only [mul_add] at hc; omega
            · rename_i h0
              exact absurd hrpos (fun hh =>
                h0 (gt_iff_lt.mpr ((IScalar.lt_equiv (0#i128) r0).mpr hh)))
          · rename_i h0
            exact absurd hgt (fun hh =>
              h0 (gt_iff_lt.mpr ((IScalar.lt_equiv den v).mpr hh)))
        · by_cases heq : v.val = den.val
          · -- `v = den`: the step is the parity correction
            split at hres
            · rename_i hgtS
              have h1 := (IScalar.lt_equiv den v).1 (gt_iff_lt.mp hgtS)
              omega
            · rw [if_pos (IScalar.eq_of_val_eq heq)] at hres
              obtain ⟨qm, hqm, hqmv⟩ := WP.spec_imp_exists
                (Std.I128.rem_spec (x := q0) (y := 2#i128) (by rw [g2_i128]; omega))
              rw [g2_i128] at hqmv
              rw [hqm] at hres
              simp only [bind_tc_ok] at hres
              rcases eq_or_ne qm.val 0 with hqmz | hqmz
              · rw [if_neg (fun hc => (bne_iff_ne.mp hc)
                  (IScalar.eq_of_val_eq (hqmz.trans g0_i128.symm)))] at hres
                simp only [bind_tc_ok] at hres
                split at hres
                · obtain ⟨q1, hq1, hq1v⟩ := WP.spec_imp_exists
                    (Std.I128.add_spec (x := q0) (y := 0#i128)
                      (by rw [i128_min_val_eq, g0_i128]; omega)
                      (by rw [i128_max_val_eq, g0_i128]; omega))
                  rw [g0_i128, add_zero] at hq1v
                  rw [hq1] at hres
                  simp only [bind_tc_ok, Result.ok.injEq, Option.some.injEq] at hres
                  subst hres
                  refine ⟨?_, ?_⟩
                  · rw [hq1v]
                    rcases zabs_cases (num.val - den.val * q0.val) with ⟨_, hab⟩ | ⟨_, hab⟩
                    · rw [hab]; omega
                    · rw [hab]; omega
                  · intro hc
                    rw [hq1v]
                    have hpar : q0.val % 2 = 0 :=
                      (tmod_two_eq_zero_iff q0.val).mp (by rw [← hqmv, hqmz])
                    omega
                · rename_i h0
                  exact absurd hrpos (fun hh =>
                    h0 (gt_iff_lt.mpr ((IScalar.lt_equiv (0#i128) r0).mpr hh)))
              · rw [if_pos (bne_iff_ne.mpr (by
                  intro hcEq
                  have h1 := IScalar.val_eq_of_eq hcEq
                  rw [g0_i128] at h1
                  omega))] at hres
                simp only [bind_tc_ok] at hres
                split at hres
                · obtain ⟨q1, hq1, hq1v⟩ := WP.spec_imp_exists
                    (Std.I128.add_spec (x := q0) (y := 1#i128)
                      (by rw [i128_min_val_eq, g1_i128]; omega)
                      (by rw [i128_max_val_eq, g1_i128]; omega))
                  rw [g1_i128] at hq1v
                  rw [hq1] at hres
                  simp only [bind_tc_ok, Result.ok.injEq, Option.some.injEq] at hres
                  subst hres
                  refine ⟨?_, ?_⟩
                  · rw [hq1v]
                    rcases zabs_cases (num.val - den.val * (q0.val + 1)) with ⟨_, hab⟩ | ⟨_, hab⟩
                    · rw [hab]; simp only [mul_add]; omega
                    · rw [hab]; simp only [mul_add]; omega
                  · intro hc
                    have hodd : q0.val % 2 = 1 :=
                      tmod_two_ne_zero_emod q0.val (by rw [← hqmv]; exact hqmz)
                    rw [hq1v] at hc
                    omega
                · rename_i h0
                  exact absurd hrpos (fun hh =>
                    h0 (gt_iff_lt.mpr ((IScalar.lt_equiv (0#i128) r0).mpr hh)))
          · -- `v < den`: the step is `0`
            split at hres
            · rename_i hgtS
              have h1 := (IScalar.lt_equiv den v).1 (gt_iff_lt.mp hgtS)
              omega
            · rename_i h0
              have hnl : ¬ (den.val < v.val) := fun hh =>
                h0 (gt_iff_lt.mpr ((IScalar.lt_equiv den v).mpr hh))
              rw [if_neg (fun hc => heq (IScalar.val_eq_of_eq hc))] at hres
              simp only [bind_tc_ok] at hres
              split at hres
              · obtain ⟨q1, hq1, hq1v⟩ := WP.spec_imp_exists
                  (Std.I128.add_spec (x := q0) (y := 0#i128)
                    (by rw [i128_min_val_eq, g0_i128]; omega)
                    (by rw [i128_max_val_eq, g0_i128]; omega))
                rw [g0_i128, add_zero] at hq1v
                rw [hq1] at hres
                simp only [bind_tc_ok, Result.ok.injEq, Option.some.injEq] at hres
                subst hres
                refine ⟨?_, ?_⟩
                · rw [hq1v]
                  rcases zabs_cases (num.val - den.val * q0.val) with ⟨_, hab⟩ | ⟨_, hab⟩
                  · rw [hab]; omega
                  · rw [hab]; omega
                · intro hc
                  rw [hq1v] at hc
                  rcases zabs_cases (num.val - den.val * q0.val) with ⟨_, hab⟩ | ⟨_, hab⟩
                  · rw [hab] at hc; omega
                  · rw [hab] at hc; omega
              · rename_i h0
                exact absurd hrpos (fun hh =>
                  h0 (gt_iff_lt.mpr ((IScalar.lt_equiv (0#i128) r0).mpr hh)))
      · -- `r < 0`: the doubled remainder is negative, so `mag := -. v = -2*r`
        have hrneg : r0.val < 0 := by omega
        have hvneg : v.val < 0 := by rw [hvv]; omega
        rw [if_pos ((IScalar.lt_equiv v (0#i128)).mpr hvneg)] at hres
        by_cases hb2 : -v.val ≤ Std.I128.max
        · rw [i128_max_val_eq] at hb2
          obtain ⟨mag, hmag, hmagv⟩ := WP.spec_imp_exists (HNeg.hNeg.step v
            (h := by
              have hvs := i128_bounds v
              have hmin2 : IScalar.min IScalarTy.I128 = Std.I128.min :=
                IScalar.min_IScalarTy_I128_eq
              intro hc
              rw [hmin2, i128_min_val_eq] at hc
              omega))
          rw [hmag] at hres
          simp only [bind_tc_ok] at hres
          by_cases hgt : den.val < mag.val
          · -- `den < mag = -2*r`: the step is `1`
            split at hres
            · simp only [bind_tc_ok] at hres
              split at hres
              · rename_i hgt0
                have hl : (0#i128).val < r0.val :=
                  (IScalar.lt_equiv (0#i128) r0).1 (gt_iff_lt.mp hgt0)
                rw [g0_i128] at hl
                exact absurd hl (by omega)
              · -- `r0 < 0`: the quotient is `q0 - 1`
                obtain ⟨q1, hq1, hq1v⟩ := WP.spec_imp_exists
                  (Std.I128.sub_spec (x := q0) (y := 1#i128)
                    (by rw [i128_min_val_eq, g1_i128]; omega)
                    (by rw [i128_max_val_eq, g1_i128]; omega))
                rw [g1_i128] at hq1v
                rw [hq1] at hres
                simp only [bind_tc_ok, Result.ok.injEq, Option.some.injEq] at hres
                subst hres
                refine ⟨?_, ?_⟩
                · rw [hq1v]
                  rcases zabs_cases (num.val - den.val * (q0.val - 1)) with ⟨_, hab⟩ | ⟨_, hab⟩
                  · rw [hab]; simp only [mul_sub]; omega
                  · rw [hab]; simp only [mul_sub]; omega
                · intro hc
                  rw [hq1v] at hc
                  rcases zabs_cases (num.val - den.val * (q0.val - 1)) with ⟨_, hab⟩ | ⟨_, hab⟩
                  · rw [hab] at hc; simp only [mul_sub] at hc; omega
                  · rw [hab] at hc; simp only [mul_sub] at hc; omega
            · rename_i h0
              exact absurd hgt (fun hh =>
                h0 (gt_iff_lt.mpr ((IScalar.lt_equiv den mag).mpr hh)))
          · by_cases heq : mag.val = den.val
            · -- `mag = den`: the step is the parity correction
              split at hres
              · rename_i hgtS
                have h1 := (IScalar.lt_equiv den mag).1 (gt_iff_lt.mp hgtS)
                omega
              · rw [if_pos (IScalar.eq_of_val_eq heq)] at hres
                obtain ⟨qm, hqm, hqmv⟩ := WP.spec_imp_exists
                  (Std.I128.rem_spec (x := q0) (y := 2#i128) (by rw [g2_i128]; omega))
                rw [g2_i128] at hqmv
                rw [hqm] at hres
                simp only [bind_tc_ok] at hres
                rcases eq_or_ne qm.val 0 with hqmz | hqmz
                · rw [if_neg (fun hc => (bne_iff_ne.mp hc)
                    (IScalar.eq_of_val_eq (hqmz.trans g0_i128.symm)))] at hres
                  simp only [bind_tc_ok] at hres
                  split at hres
                  · rename_i hgt0
                    have hl : (0#i128).val < r0.val :=
                      (IScalar.lt_equiv (0#i128) r0).1 (gt_iff_lt.mp hgt0)
                    rw [g0_i128] at hl
                    exact absurd hl (by omega)
                  · -- `r0 < 0`: the quotient is `q0`
                    obtain ⟨q1, hq1, hq1v⟩ := WP.spec_imp_exists
                      (Std.I128.sub_spec (x := q0) (y := 0#i128)
                        (by rw [i128_min_val_eq, g0_i128]; omega)
                        (by rw [i128_max_val_eq, g0_i128]; omega))
                    rw [g0_i128, sub_zero] at hq1v
                    rw [hq1] at hres
                    simp only [bind_tc_ok, Result.ok.injEq, Option.some.injEq] at hres
                    subst hres
                    refine ⟨?_, ?_⟩
                    · rw [hq1v]
                      rcases zabs_cases (num.val - den.val * q0.val) with ⟨_, hab⟩ | ⟨_, hab⟩
                      · rw [hab]; omega
                      · rw [hab]; omega
                    · intro hc
                      rw [hq1v]
                      have hpar : q0.val % 2 = 0 :=
                        (tmod_two_eq_zero_iff q0.val).mp (by rw [← hqmv, hqmz])
                      omega
                · rw [if_pos (bne_iff_ne.mpr (by
                    intro hcEq
                    have h1 := IScalar.val_eq_of_eq hcEq
                    rw [g0_i128] at h1
                    omega))] at hres
                  simp only [bind_tc_ok] at hres
                  split at hres
                  · rename_i hgt0
                    have hl : (0#i128).val < r0.val :=
                      (IScalar.lt_equiv (0#i128) r0).1 (gt_iff_lt.mp hgt0)
                    rw [g0_i128] at hl
                    exact absurd hl (by omega)
                  · -- `r0 < 0`: the quotient is `q0 - 1`
                    obtain ⟨q1, hq1, hq1v⟩ := WP.spec_imp_exists
                      (Std.I128.sub_spec (x := q0) (y := 1#i128)
                        (by rw [i128_min_val_eq, g1_i128]; omega)
                        (by rw [i128_max_val_eq, g1_i128]; omega))
                    rw [g1_i128] at hq1v
                    rw [hq1] at hres
                    simp only [bind_tc_ok, Result.ok.injEq, Option.some.injEq] at hres
                    subst hres
                    refine ⟨?_, ?_⟩
                    · rw [hq1v]
                      rcases zabs_cases (num.val - den.val * (q0.val - 1)) with ⟨_, hab⟩ | ⟨_, hab⟩
                      · rw [hab]; simp only [mul_sub]; omega
                      · rw [hab]; simp only [mul_sub]; omega
                    · intro hc
                      have hodd : q0.val % 2 = 1 :=
                        tmod_two_ne_zero_emod q0.val (by rw [← hqmv]; exact hqmz)
                      rw [hq1v] at hc
                      omega
            · -- `mag < den`: the step is `0`
              split at hres
              · rename_i hgtS
                have h1 := (IScalar.lt_equiv den mag).1 (gt_iff_lt.mp hgtS)
                omega
              · rename_i h0
                have hnl : ¬ (den.val < mag.val) := fun hh =>
                  h0 (gt_iff_lt.mpr ((IScalar.lt_equiv den mag).mpr hh))
                rw [if_neg (fun hc => heq (IScalar.val_eq_of_eq hc))] at hres
                simp only [bind_tc_ok] at hres
                split at hres
                · rename_i hgt0
                  have hl : (0#i128).val < r0.val :=
                    (IScalar.lt_equiv (0#i128) r0).1 (gt_iff_lt.mp hgt0)
                  rw [g0_i128] at hl
                  exact absurd hl (by omega)
                · -- `r0 < 0`: the quotient is `q0`
                  obtain ⟨q1, hq1, hq1v⟩ := WP.spec_imp_exists
                    (Std.I128.sub_spec (x := q0) (y := 0#i128)
                      (by rw [i128_min_val_eq, g0_i128]; omega)
                      (by rw [i128_max_val_eq, g0_i128]; omega))
                  rw [g0_i128, sub_zero] at hq1v
                  rw [hq1] at hres
                  simp only [bind_tc_ok, Result.ok.injEq, Option.some.injEq] at hres
                  subst hres
                  refine ⟨?_, ?_⟩
                  · rw [hq1v]
                    rcases zabs_cases (num.val - den.val * q0.val) with ⟨_, hab⟩ | ⟨_, hab⟩
                    · rw [hab]; omega
                    · rw [hab]; omega
                  · intro hc
                    rw [hq1v] at hc
                    rcases zabs_cases (num.val - den.val * q0.val) with ⟨_, hab⟩ | ⟨_, hab⟩
                    · rw [hab] at hc; omega
                    · rw [hab] at hc; omega
        · exfalso
          rw [i128_max_val_eq] at hb2
          have hvs := i128_bounds v
          obtain ⟨e, he⟩ := i128_neg_min_fail_some (v := v) (by omega)
          rw [he] at hres
          simp only [bind_tc_fail] at hres
          simp at hres
    · -- the doubled remainder cannot leave `i128` when `div_rne` returned a quotient:
      -- `checked_mul` is then `none` and the extracted body answers `ok none`
      have hnone := checked_mul_none128 (a := r0) (b := 2#i128) hin
      rw [hnone] at hres
      simp only [lift, bind_tc_ok] at hres
      simp at hres

/-- The extracted round-half-to-even quotient on a positive divisor: existence and the law-L2
witness together. -/
theorem div_rne_spec (num den : Std.I128) (hden : 0 < den.val)
    (hr : 2 * |num.val.tmod den.val| ≤ Std.I128.max) :
    ∃ q : Std.I128, fixed_ln.div_rne num den = ok (some q) ∧
      2 * |num.val - den.val * q.val| ≤ den.val ∧
      (2 * |num.val - den.val * q.val| = den.val → q.val % 2 = 0) := by
  have hne : den.val ≠ 0 := by omega
  have hno : ¬ (num.val = Std.I128.min ∧ den.val = -1) := by
    rintro ⟨_, h2⟩
    omega
  obtain ⟨q0, hq0, hq0v⟩ := WP.spec_imp_exists
    (Std.I128.div_spec (x := num) (y := den) hne hno)
  obtain ⟨r0, hr0, hr0v⟩ := WP.spec_imp_exists
    (Std.I128.rem_spec (x := num) (y := den) hne)
  have hbnum := i128_bounds num
  have hbden := i128_bounds den
  have hqbb := i128_bounds q0
  have hr' : 2 * |r0.val| ≤ Std.I128.max := by rw [hr0v]; exact hr
  have gpos : ¬ (den <= 0#i128) := by
    intro hc
    have h1 := (IScalar.le_equiv den (0#i128)).1 hc
    rw [g0_i128] at h1
    omega
  have hex : ∃ q : Std.I128, fixed_ln.div_rne num den = ok (some q) := by
    unfold fixed_ln.div_rne
    rw [if_neg gpos, hq0, hr0]
    simp only [bind_tc_ok]
    rcases eq_or_ne r0.val 0 with hr0z | hr0z
    · rw [if_pos (IScalar.eq_of_val_eq (by rw [g0_i128]; omega))]
      exact ⟨q0, rfl⟩
    · rw [if_neg (fun hc => hr0z (by
        have h1 := IScalar.val_eq_of_eq hc
        rw [g0_i128] at h1
        omega))]
      have hrlt : r0.val < den.val := by rw [hr0v]; exact (tmod_abs_lt num.val den.val hden).2
      have hrgt : -den.val < r0.val := by rw [hr0v]; exact (tmod_abs_lt num.val den.val hden).1
      have hD2 : 2 ≤ den.val := by omega
      have hqrange := tdiv_range num.val den.val q0.val r0.val hden hbden.2 hbnum hqbb
        (by rw [Int.tmod_def, ← hq0v] at hr0v; omega) hr0z hrlt hrgt
      by_cases hin : Std.I128.min ≤ r0.val * 2 ∧ r0.val * 2 ≤ Std.I128.max
      · obtain ⟨v, hv, hvv⟩ := checked_mul_some128 (a := r0) (b := 2#i128) hin
        rw [hv]
        simp only [lift, bind_tc_ok]
        rw [g2_i128] at hvv
        by_cases hrpos : r0.val > 0
        · -- `r > 0`: the doubled remainder is positive, so `mag := v = 2*r`
          have hvpos : ¬ (v < 0#i128) := by
            intro hc
            have h1 := (IScalar.lt_equiv v (0#i128)).1 hc
            rw [g0_i128, hvv] at h1
            omega
          rw [if_neg hvpos]
          simp only [bind_tc_ok]
          by_cases hgt : den.val < v.val
          · -- `den < v = 2*r`: the step is `1`
            split
            · simp only [bind_tc_ok]
              split
              · obtain ⟨q1, hq1, _⟩ := WP.spec_imp_exists
                  (Std.I128.add_spec (x := q0) (y := 1#i128)
                    (by rw [i128_min_val_eq, g1_i128]; omega)
                    (by rw [i128_max_val_eq, g1_i128]; omega))
                rw [hq1]
                simp only [bind_tc_ok]
                exact ⟨q1, rfl⟩
              · rename_i h0
                exact absurd hrpos (fun hh =>
                  h0 (gt_iff_lt.mpr ((IScalar.lt_equiv (0#i128) r0).mpr hh)))
            · rename_i h0
              exact absurd hgt (fun hh =>
                h0 (gt_iff_lt.mpr ((IScalar.lt_equiv den v).mpr hh)))
          · by_cases heq : v.val = den.val
            · -- `v = den`: the step is the parity correction
              split
              · rename_i hgtS
                have h1 := (IScalar.lt_equiv den v).1 (gt_iff_lt.mp hgtS)
                omega
              · rw [if_pos (IScalar.eq_of_val_eq heq)]
                obtain ⟨qm, hqm, -⟩ := WP.spec_imp_exists
                  (Std.I128.rem_spec (x := q0) (y := 2#i128) (by rw [g2_i128]; omega))
                rw [hqm]
                simp only [bind_tc_ok]
                rcases eq_or_ne qm.val 0 with hqmz | hqmz
                · rw [if_neg (fun hc => (bne_iff_ne.mp hc)
                    (IScalar.eq_of_val_eq (hqmz.trans g0_i128.symm)))]
                  simp only [bind_tc_ok]
                  split
                  · obtain ⟨q1, hq1, _⟩ := WP.spec_imp_exists
                      (Std.I128.add_spec (x := q0) (y := 0#i128)
                        (by rw [i128_min_val_eq, g0_i128]; omega)
                        (by rw [i128_max_val_eq, g0_i128]; omega))
                    rw [hq1]
                    simp only [bind_tc_ok]
                    exact ⟨q1, rfl⟩
                  · rename_i h0
                    exact absurd hrpos (fun hh =>
                      h0 (gt_iff_lt.mpr ((IScalar.lt_equiv (0#i128) r0).mpr hh)))
                · rw [if_pos (bne_iff_ne.mpr (by
                    intro hcEq
                    have h1 := IScalar.val_eq_of_eq hcEq
                    rw [g0_i128] at h1
                    omega))]
                  simp only [bind_tc_ok]
                  split
                  · obtain ⟨q1, hq1, _⟩ := WP.spec_imp_exists
                      (Std.I128.add_spec (x := q0) (y := 1#i128)
                        (by rw [i128_min_val_eq, g1_i128]; omega)
                        (by rw [i128_max_val_eq, g1_i128]; omega))
                    rw [hq1]
                    simp only [bind_tc_ok]
                    exact ⟨q1, rfl⟩
                  · rename_i h0
                    exact absurd hrpos (fun hh =>
                      h0 (gt_iff_lt.mpr ((IScalar.lt_equiv (0#i128) r0).mpr hh)))
            · -- `v < den`: the step is `0`
              split
              · rename_i hgtS
                have h1 := (IScalar.lt_equiv den v).1 (gt_iff_lt.mp hgtS)
                omega
              · rw [if_neg (fun hc => heq (IScalar.val_eq_of_eq hc))]
                simp only [bind_tc_ok]
                split
                · obtain ⟨q1, hq1, _⟩ := WP.spec_imp_exists
                    (Std.I128.add_spec (x := q0) (y := 0#i128)
                      (by rw [i128_min_val_eq, g0_i128]; omega)
                      (by rw [i128_max_val_eq, g0_i128]; omega))
                  rw [hq1]
                  simp only [bind_tc_ok]
                  exact ⟨q1, rfl⟩
                · rename_i h0
                  exact absurd hrpos (fun hh =>
                    h0 (gt_iff_lt.mpr ((IScalar.lt_equiv (0#i128) r0).mpr hh)))
        · -- `r < 0`: the doubled remainder is negative, so `mag := -. v = -2*r`
          have hrneg : r0.val < 0 := by omega
          have hvneg : v.val < 0 := by rw [hvv]; omega
          rw [if_pos ((IScalar.lt_equiv v (0#i128)).mpr hvneg)]
          by_cases hb2 : -v.val ≤ Std.I128.max
          · rw [i128_max_val_eq] at hb2
            obtain ⟨mag, hmag, hmagv⟩ := WP.spec_imp_exists (HNeg.hNeg.step v
              (h := by
                have hvs := i128_bounds v
                have hmin2 : IScalar.min IScalarTy.I128 = Std.I128.min :=
                  IScalar.min_IScalarTy_I128_eq
                intro hc
                rw [hmin2, i128_min_val_eq] at hc
                omega))
            rw [hmag]
            simp only [bind_tc_ok]
            by_cases hgt : den.val < mag.val
            · -- `den < mag = -2*r`: the step is `1`
              split
              · simp only [bind_tc_ok]
                split
                · rename_i hgt0
                  have hl : (0#i128).val < r0.val :=
                    (IScalar.lt_equiv (0#i128) r0).1 (gt_iff_lt.mp hgt0)
                  rw [g0_i128] at hl
                  exact absurd hl (by omega)
                · obtain ⟨q1, hq1, _⟩ := WP.spec_imp_exists
                    (Std.I128.sub_spec (x := q0) (y := 1#i128)
                      (by rw [i128_min_val_eq, g1_i128]; omega)
                      (by rw [i128_max_val_eq, g1_i128]; omega))
                  rw [hq1]
                  simp only [bind_tc_ok]
                  exact ⟨q1, rfl⟩
              · rename_i h0
                exact absurd hgt (fun hh =>
                  h0 (gt_iff_lt.mpr ((IScalar.lt_equiv den mag).mpr hh)))
            · by_cases heq : mag.val = den.val
              · -- `mag = den`: the step is the parity correction
                split
                · rename_i hgtS
                  have h1 := (IScalar.lt_equiv den mag).1 (gt_iff_lt.mp hgtS)
                  omega
                · rw [if_pos (IScalar.eq_of_val_eq heq)]
                  obtain ⟨qm, hqm, -⟩ := WP.spec_imp_exists
                    (Std.I128.rem_spec (x := q0) (y := 2#i128) (by rw [g2_i128]; omega))
                  rw [hqm]
                  simp only [bind_tc_ok]
                  rcases eq_or_ne qm.val 0 with hqmz | hqmz
                  · rw [if_neg (fun hc => (bne_iff_ne.mp hc)
                      (IScalar.eq_of_val_eq (hqmz.trans g0_i128.symm)))]
                    simp only [bind_tc_ok]
                    split
                    · rename_i hgt0
                      have hl : (0#i128).val < r0.val :=
                        (IScalar.lt_equiv (0#i128) r0).1 (gt_iff_lt.mp hgt0)
                      rw [g0_i128] at hl
                      exact absurd hl (by omega)
                    · obtain ⟨q1, hq1, _⟩ := WP.spec_imp_exists
                        (Std.I128.sub_spec (x := q0) (y := 0#i128)
                          (by rw [i128_min_val_eq, g0_i128]; omega)
                          (by rw [i128_max_val_eq, g0_i128]; omega))
                      rw [hq1]
                      simp only [bind_tc_ok]
                      exact ⟨q1, rfl⟩
                  · rw [if_pos (bne_iff_ne.mpr (by
                      intro hcEq
                      have h1 := IScalar.val_eq_of_eq hcEq
                      rw [g0_i128] at h1
                      omega))]
                    simp only [bind_tc_ok]
                    split
                    · rename_i hgt0
                      have hl : (0#i128).val < r0.val :=
                        (IScalar.lt_equiv (0#i128) r0).1 (gt_iff_lt.mp hgt0)
                      rw [g0_i128] at hl
                      exact absurd hl (by omega)
                    · obtain ⟨q1, hq1, _⟩ := WP.spec_imp_exists
                        (Std.I128.sub_spec (x := q0) (y := 1#i128)
                          (by rw [i128_min_val_eq, g1_i128]; omega)
                          (by rw [i128_max_val_eq, g1_i128]; omega))
                      rw [hq1]
                      simp only [bind_tc_ok]
                      exact ⟨q1, rfl⟩
              · -- `mag < den`: the step is `0`
                split
                · rename_i hgtS
                  have h1 := (IScalar.lt_equiv den mag).1 (gt_iff_lt.mp hgtS)
                  omega
                · rw [if_neg (fun hc => heq (IScalar.val_eq_of_eq hc))]
                  simp only [bind_tc_ok]
                  split
                  · rename_i hgt0
                    have hl : (0#i128).val < r0.val :=
                      (IScalar.lt_equiv (0#i128) r0).1 (gt_iff_lt.mp hgt0)
                    rw [g0_i128] at hl
                    exact absurd hl (by omega)
                  · obtain ⟨q1, hq1, _⟩ := WP.spec_imp_exists
                      (Std.I128.sub_spec (x := q0) (y := 0#i128)
                        (by rw [i128_min_val_eq, g0_i128]; omega)
                        (by rw [i128_max_val_eq, g0_i128]; omega))
                    rw [hq1]
                    simp only [bind_tc_ok]
                    exact ⟨q1, rfl⟩
          · -- `v = 2*r = i128::MIN` would double to `2^127`, beyond the hypothesis
            exfalso
            rw [i128_max_val_eq] at hb2
            have hvs := i128_bounds v
            have hmin2 : Std.I128.min = -(2 : ℤ) ^ 127 := i128_min_val_eq
            have hmax2 : Std.I128.max = (2 : ℤ) ^ 127 - 1 := i128_max_val_eq
            rcases zabs_cases r0.val with ⟨hsg, hab⟩ | ⟨hsg, hab⟩ <;>
              rw [hab] at hr' <;> omega
      · exfalso
        have hmin2 : Std.I128.min = -(2 : ℤ) ^ 127 := i128_min_val_eq
        have hmax2 : Std.I128.max = (2 : ℤ) ^ 127 - 1 := i128_max_val_eq
        rcases zabs_cases r0.val with ⟨hsg, hab⟩ | ⟨hsg, hab⟩ <;>
          rw [hab] at hr' <;> omega
  obtain ⟨q, hq⟩ := hex
  exact ⟨q, hq, div_rne_witness hden hq⟩

/-! ## 2. The centroid of a cluster (law L2) -/

/-- **Law L2 (centroid witness).** The extracted centroid of a cluster with `n > 0` (cluster
size at most `2^63`, cluster sum within `n * (2^63 - 1)`) is the witness `c` with
`2*|S - n*c| <= n`, even on the equality case. -/
theorem centroid_word_ok (sum n : Std.I128)
    (hn : 0 < n.val) (hn64 : n.val ≤ 2 ^ 63)
    (hsum : |sum.val| ≤ n.val * (2 ^ 63 - 1)) :
    ∃ c : Std.I64, learn_port.lloyd.centroid_word sum n = ok (core.result.Result.Ok c) ∧
      2 * |sum.val - n.val * c.val| ≤ n.val ∧
      (2 * |sum.val - n.val * c.val| = n.val → c.val % 2 = 0) := by
  have hr : 2 * |sum.val.tmod n.val| ≤ Std.I128.max := by
    rw [i128_max_val_eq]
    rcases tmod_abs_lt sum.val n.val hn with ⟨h2, h1⟩
    rcases zabs_cases (sum.val.tmod n.val) with ⟨_, hab⟩ | ⟨_, hab⟩
    · rw [hab]; omega
    · rw [hab]; omega
  obtain ⟨q, hq, hw1, hw2⟩ := div_rne_spec sum n hn hr
  have hqb : |q.val| ≤ 2 ^ 63 - 1 := rne_quot_bound sum.val n.val q.val hn hsum hw1
  obtain ⟨c, hc, hcv⟩ := narrow_ok_val q hqb
  refine ⟨c, ?_, ?_, ?_⟩
  · unfold learn_port.lloyd.centroid_word
    rw [hq]
    simp only [bind_tc_ok]
    exact hc
  · rw [hcv]
    exact hw1
  · intro hcq
    rw [hcv] at hcq ⊢
    exact hw2 hcq

/-- On a quotient known to leave `i64`, the extracted centroid refuses `Overflow`. -/
theorem centroid_word_overflow_of_some (sum n : Std.I128) (q : Std.I128)
    (hq : fixed_ln.div_rne sum n = ok (some q))
    (hbig : (2 : ℤ) ^ 63 + 1 ≤ |q.val|) :
    learn_port.lloyd.centroid_word sum n =
      ok (core.result.Result.Err learn_port.lloyd.LloydError.Overflow) := by
  unfold learn_port.lloyd.centroid_word
  rw [hq]
  simp only [bind_tc_ok]
  exact narrow_overflow q (by
    rcases zabs_cases q.val with ⟨_, hab⟩ | ⟨_, hab⟩
    · rw [hab] at hbig; omega
    · rw [hab] at hbig; omega)

/-! ## 3. Law L3: the exact centroid and its minimality -/

/-- **Law L3, the code value.** When the divisor divides the dividend, the extracted
round-half-to-even quotient is the exact quotient. -/
theorem div_rne_exact (num den : Std.I128) (hden : 0 < den.val)
    (hdvd : den.val ∣ num.val) :
    ∃ q : Std.I128, fixed_ln.div_rne num den = ok (some q) ∧ q.val = num.val / den.val := by
  have hne : den.val ≠ 0 := by omega
  have hno : ¬ (num.val = Std.I128.min ∧ den.val = -1) := by
    rintro ⟨_, h2⟩
    omega
  obtain ⟨q0, hq0, hq0v⟩ := WP.spec_imp_exists
    (Std.I128.div_spec (x := num) (y := den) hne hno)
  obtain ⟨r0, hr0, hr0v⟩ := WP.spec_imp_exists
    (Std.I128.rem_spec (x := num) (y := den) hne)
  have hr0z : r0.val = 0 := by
    rw [hr0v]
    exact Int.tmod_eq_zero_of_dvd hdvd
  have gpos : ¬ (den <= 0#i128) := by
    intro hc
    have h1 := (IScalar.le_equiv den (0#i128)).1 hc
    rw [g0_i128] at h1
    omega
  refine ⟨q0, ?_, ?_⟩
  · unfold fixed_ln.div_rne
    rw [if_neg gpos, hq0, hr0]
    simp only [bind_tc_ok]
    rw [if_pos (IScalar.eq_of_val_eq (by rw [g0_i128]; omega))]
  · rw [hq0v]
    have h := Int.ediv_eq_tdiv (a := num.val) (b := den.val)
    simp [hdvd] at h
    rw [h]

/-- **Law L3 (exact centroid, code value).** When the divisor divides the sum, the extracted
centroid is the exact integer mean `S / n`. -/
theorem centroid_word_exact (sum n : Std.I128) (hden : 0 < n.val)
    (hdvd : n.val ∣ sum.val) (hq64 : |sum.val / n.val| ≤ 2 ^ 63 - 1) :
    ∃ c : Std.I64, learn_port.lloyd.centroid_word sum n = ok (core.result.Result.Ok c) ∧
      c.val = sum.val / n.val := by
  obtain ⟨q, hq, hqv⟩ := div_rne_exact sum n hden hdvd
  obtain ⟨c, hc, hcv⟩ := narrow_ok_val q (by rw [hqv]; exact hq64)
  refine ⟨c, ?_, ?_⟩
  · unfold learn_port.lloyd.centroid_word
    rw [hq]
    simp only [bind_tc_ok]
    exact hc
  · rw [hcv, hqv]

/-- Shift identity for the squared error about a centre `c`: the cluster's squared error is
the energy minus twice the centre times the sum, plus the card times the centre squared. -/
theorem sum_sq_shift {ι : Type*} (s : Finset ι) (f : ι → ℤ) (c : ℤ) :
    (∑ x ∈ s, (f x - c) ^ 2)
      = (∑ x ∈ s, (f x) ^ 2) - 2 * c * (∑ x ∈ s, f x) + (s.card : ℤ) * c ^ 2 := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert x s hx ih =>
    rw [Finset.sum_insert hx, Finset.sum_insert hx, Finset.sum_insert hx, ih,
      Finset.card_insert_of_notMem hx]
    push_cast
    ring

/-- **Law L3, the pure minimality step.** For a cluster of `n > 0` points with sum `S`
divisible by `n`, the exact centroid `S / n` minimises the squared error `∑(f x - c)²` and is
its unique minimiser. -/
theorem cluster_sq_error_min' {ι : Type*} (s : Finset ι) (f : ι → ℤ) (hn : 0 < s.card)
    (hdvd : (s.card : ℤ) ∣ ∑ x ∈ s, f x) (c : ℤ) :
    (∑ x ∈ s, (f x - (∑ y ∈ s, f y) / (s.card : ℤ)) ^ 2) ≤ (∑ x ∈ s, (f x - c) ^ 2) ∧
      ((∑ x ∈ s, (f x - (∑ y ∈ s, f y) / (s.card : ℤ)) ^ 2) = (∑ x ∈ s, (f x - c) ^ 2) →
        c = (∑ y ∈ s, f y) / (s.card : ℤ)) := by
  set S : ℤ := ∑ y ∈ s, f y with hS_def
  set k : ℤ := S / (s.card : ℤ) with hk_def
  have hmod0 : S % (s.card : ℤ) = 0 := Int.emod_eq_zero_of_dvd hdvd
  have hnk : S = (s.card : ℤ) * k := by
    have h := Int.mul_ediv_add_emod S (s.card : ℤ)
    rw [← hk_def] at h
    rw [hmod0] at h
    linarith
  have h1 := sum_sq_shift s f c
  have h2 := sum_sq_shift s f k
  rw [← hS_def] at h1 h2
  have hdiff : (s.card : ℤ) * c ^ 2 - 2 * c * S
      - ((s.card : ℤ) * k ^ 2 - 2 * k * S) = (s.card : ℤ) * (c - k) ^ 2 := by
    rw [hnk]
    ring
  refine ⟨?_, ?_⟩
  · rw [h2, h1]
    have hge : (s.card : ℤ) * c ^ 2 - 2 * c * S
        - ((s.card : ℤ) * k ^ 2 - 2 * k * S) ≥ 0 := by
      rw [hdiff]
      exact mul_nonneg (by omega) (sq_nonneg _)
    linarith
  · intro heq
    rw [h2, h1] at heq
    have h0 : (s.card : ℤ) * (c - k) ^ 2 = 0 := by
      rw [← hdiff]
      linarith
    rcases mul_eq_zero.mp h0 with h | h
    · omega
    · have hck : c - k = 0 := sq_eq_zero_iff.mp h
      omega

/-- The ℤ-cluster instance of the minimality step. -/
theorem cluster_sq_error_min (s : Finset ℤ) (hn : 0 < s.card)
    (hdvd : (s.card : ℤ) ∣ ∑ x ∈ s, x) (c : ℤ) :
    (∑ x ∈ s, (x - (∑ y ∈ s, y) / (s.card : ℤ)) ^ 2) ≤ (∑ x ∈ s, (x - c) ^ 2) ∧
      ((∑ x ∈ s, (x - (∑ y ∈ s, y) / (s.card : ℤ)) ^ 2) = (∑ x ∈ s, (x - c) ^ 2) →
        c = (∑ y ∈ s, y) / (s.card : ℤ)) :=
  cluster_sq_error_min' s id hn hdvd c

/-! ## 4. Law L4: the pure descent -/

/-- **Law L4, the pure descent.** If the recentred codebook assigns each non-empty cluster its
exact integer mean and keeps the old value on empty clusters, the recentred squared error over
the point assignment does not exceed the previous one. -/
theorem sse_descent (N : ℕ) (x : ℕ → ℤ) (a : ℕ → ℕ) (cb cb' : ℕ → ℤ)
    (hstep : ∀ j : ℕ,
      if (Finset.range N).filter (fun i => a i = j) = ∅ then cb' j = cb j
      else 0 < ((Finset.range N).filter (fun i => a i = j)).card ∧
        (((Finset.range N).filter (fun i => a i = j)).card : ℤ) ∣
          ∑ i ∈ (Finset.range N).filter (fun i => a i = j), x i ∧
        cb' j = (∑ i ∈ (Finset.range N).filter (fun i => a i = j), x i) /
          (((Finset.range N).filter (fun i => a i = j)).card : ℤ)) :
    (∑ i ∈ Finset.range N, (x i - cb' (a i)) ^ 2)
      ≤ (∑ i ∈ Finset.range N, (x i - cb (a i)) ^ 2) := by
  classical
  have hsplit : (∑ i ∈ Finset.range N, (x i - cb' (a i)) ^ 2)
      = ∑ j ∈ Finset.image a (Finset.range N),
        ∑ i ∈ (Finset.range N).filter (fun k => a k = j), (x i - cb' (a i)) ^ 2 :=
    (Finset.sum_fiberwise_of_maps_to (t := Finset.image a (Finset.range N))
      (fun i hi => Finset.mem_image_of_mem a hi)
      (fun i => (x i - cb' (a i)) ^ 2)).symm
  have hsplit2 : (∑ i ∈ Finset.range N, (x i - cb (a i)) ^ 2)
      = ∑ j ∈ Finset.image a (Finset.range N),
        ∑ i ∈ (Finset.range N).filter (fun k => a k = j), (x i - cb (a i)) ^ 2 :=
    (Finset.sum_fiberwise_of_maps_to (t := Finset.image a (Finset.range N))
      (fun i hi => Finset.mem_image_of_mem a hi)
      (fun i => (x i - cb (a i)) ^ 2)).symm
  rw [hsplit, hsplit2]
  refine Finset.sum_le_sum fun j hj => ?_
  by_cases hf : (Finset.range N).filter (fun i => a i = j) = ∅
  · rw [hf, Finset.sum_empty, Finset.sum_empty]
  · have hstepj := hstep j
    rw [if_neg hf] at hstepj
    obtain ⟨hpos, hdvd, hmean⟩ := hstepj
    have hmem : ∀ i ∈ (Finset.range N).filter (fun k => a k = j), a i = j := fun i hi =>
      (Finset.mem_filter.1 hi).2
    calc (∑ i ∈ (Finset.range N).filter (fun k => a k = j), (x i - cb' (a i)) ^ 2)
        = ∑ i ∈ (Finset.range N).filter (fun k => a k = j), (x i - cb' j) ^ 2 :=
          Finset.sum_congr rfl fun i hi => by rw [hmem i hi]
      _ ≤ ∑ i ∈ (Finset.range N).filter (fun k => a k = j), (x i - cb j) ^ 2 := by
          rw [hmean]
          exact (cluster_sq_error_min'
            ((Finset.range N).filter (fun k => a k = j)) x hpos hdvd (cb j)).1
      _ = ∑ i ∈ (Finset.range N).filter (fun k => a k = j), (x i - cb (a i)) ^ 2 :=
          Finset.sum_congr rfl fun i hi => by rw [hmem i hi]

end apeiron_word
