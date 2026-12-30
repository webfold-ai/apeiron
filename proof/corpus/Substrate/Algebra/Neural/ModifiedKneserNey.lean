import Mathlib.Tactic

/-!
# Modified Kneser–Ney: the three-discount read normalizes at every depth

`nous/src/token_kn.rs` reads a token with modified Kneser–Ney: one discount per count bucket
(`D1` for a successor seen once, `D2` for twice, `D3` for three or more), and a backoff mass
`(D1·n1 + D2·n2 + D3·n3)/N` handed to the next-shorter context. `KneserNey.lean` proves the
one-discount normalization. This file proves the three-discount one, and then proves that a
cascade of such levels — the `reads_view` loop — is a distribution at every depth.

The statement is exact real arithmetic. The Rust body computes in `f64`; the difference between
the real sum and one is the floating-point error the decoder prints. No theorem here bounds that
error, and no theorem here is stated over the extracted Rust body.

## What is proved

* `discountedMass_eq`: the three buckets shave exactly `D1·n1 + D2·n2 + D3·n3` from the counts.
* `histBackoff_le_total`: the backoff mass is at most the context total, so the interpolation is
  a convex combination of the discounted read and the lower distribution.
* `pLevel_normalizes`: one level is a probability distribution when the lower one is.
* `pLevel_nonneg`: one level is nonnegative when the lower one is and the discounts are.
* `readFrom_normalizes`: every depth of a level cascade is a distribution.
* `readFrom_take_normalizes`: stopping the cascade at any depth (`min_total`) keeps it a
  distribution.
* `singleton_read`: a context seen once hands its successor `1 - D1 + D1·pLower` and every other
  token `D1·pLower`; the `1 - D1` floor is what a long singleton context adds.
* `histogram_update`: one more observation of a successor moves its old count bucket to the next
  and leaves every other bucket alone; the total rises by one.

The extracted `ContextStat::increment` is refined to `histStep` in `proof/TokenKnRefine.lean`; the
bridge `proof/corpus/Count/TokenKn.lean` turns that into `histogram_update`. Both are checked under
the pinned 4.31 tools.

## What is not proved

* Floating-point rounding, and therefore the exact `∑ = 1` of the `f64` implementation.
* That the chosen discounts are the Chen–Goodman estimates; this file takes them as parameters in
  their admissible range.
-/

noncomputable section

namespace Sanguine
namespace ModifiedKneserNey

open scoped BigOperators

variable {V : ℕ}

/-- Total count in a context — `N = Σ_w c(w)`. -/
def total (c : Fin V → ℕ) : ℝ := ∑ w, (c w : ℝ)

/-- Successors of the context seen exactly once. -/
def n1 (c : Fin V → ℕ) : ℕ := (Finset.univ.filter fun w => c w = 1).card

/-- Successors of the context seen exactly twice. -/
def n2 (c : Fin V → ℕ) : ℕ := (Finset.univ.filter fun w => c w = 2).card

/-- Successors of the context seen three or more times. -/
def n3 (c : Fin V → ℕ) : ℕ := (Finset.univ.filter fun w => 3 ≤ c w).card

/-- The mass the three discounts remove: `D1·n1 + D2·n2 + D3·n3`. -/
def histBackoff (D1 D2 D3 : ℝ) (c : Fin V → ℕ) : ℝ :=
  D1 * (n1 c : ℝ) + D2 * (n2 c : ℝ) + D3 * (n3 c : ℝ)

/-- The discount of a successor with `k` observations. A count of zero carries no mass and is
discounted by zero; the first bucket is `D1` for both zero and one so the branch matches
`Level::discount_of`, whose zero case is never read. -/
def discountMass (D1 D2 D3 : ℝ) (k : ℕ) : ℝ :=
  if k = 0 then 0 else if k = 1 then D1 else if k = 2 then D2 else D3

/-- One interpolated level: the discounted seen counts plus the backoff mass on the lower
distribution. A context with no observations returns the lower distribution unchanged, which is
the `stat.total < min_total` stop in `reads_view`. -/
def pLevel (c : Fin V → ℕ) (pLower : Fin V → ℝ) (D1 D2 D3 : ℝ) (w : Fin V) : ℝ :=
  if total c = 0 then pLower w
  else
    max ((c w : ℝ) - discountMass D1 D2 D3 (c w)) 0 / total c
      + (histBackoff D1 D2 D3 c / total c) * pLower w

/-- A finite sum of an indicator times a constant is the constant times the cardinality of the
filtered set. -/
theorem sum_indicator (p : Fin V → Prop) [DecidablePred p] (a : ℝ) :
    (∑ w, if p w then a else 0) = a * ((Finset.univ.filter p).card : ℝ) := by
  rw [← Finset.sum_filter]
  rw [Finset.sum_const]
  simp [nsmul_eq_mul, mul_comm]

/-- The histogram backoff is the sum of the per-word discount masses. This is the identity the
`ContextStat` counters implement: `n1`, `n2`, `n3` count the words whose `discountMass` is
`D1`, `D2`, `D3`. -/
theorem sum_discountMass_eq_histBackoff (c : Fin V → ℕ) (D1 D2 D3 : ℝ) :
    (∑ w, discountMass D1 D2 D3 (c w)) = histBackoff D1 D2 D3 c := by
  unfold histBackoff n1 n2 n3
  have hterm : ∀ w, discountMass D1 D2 D3 (c w) =
      (if c w = 1 then D1 else 0) + (if c w = 2 then D2 else 0) +
        (if 3 ≤ c w then D3 else 0) := by
    intro w
    unfold discountMass
    by_cases h0 : c w = 0
    · simp [h0]
    · by_cases h1 : c w = 1
      · simp [h1]
      · by_cases h2 : c w = 2
        · simp [h2]
        · have h3 : 3 ≤ c w := by omega
          simp [h0, h1, h2, h3]
  rw [Finset.sum_congr rfl fun w _ => hterm w]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
  rw [sum_indicator (fun w => c w = 1) D1,
    sum_indicator (fun w => c w = 2) D2,
    sum_indicator (fun w => 3 ≤ c w) D3]

/-- **The three buckets shave exactly their histogram mass.** Subtracting `D(k)` from every seen
count and clipping at zero removes `D1·n1 + D2·n2 + D3·n3`; this is the mass the backoff must
hand back, and it is what fixes the interpolation weight. -/
theorem discountedMass_eq (c : Fin V → ℕ) (D1 D2 D3 : ℝ)
    (_hD1 : 0 ≤ D1) (hD1' : D1 ≤ 1)
    (_hD2 : 0 ≤ D2) (hD2' : D2 ≤ 2)
    (_hD3 : 0 ≤ D3) (hD3' : D3 ≤ 3) :
    (∑ w, max ((c w : ℝ) - discountMass D1 D2 D3 (c w)) 0) =
      total c - histBackoff D1 D2 D3 c := by
  calc
    (∑ w, max ((c w : ℝ) - discountMass D1 D2 D3 (c w)) 0) =
        ∑ w, ((c w : ℝ) - discountMass D1 D2 D3 (c w)) := by
      apply Finset.sum_congr rfl
      intro w _
      have hle : discountMass D1 D2 D3 (c w) ≤ (c w : ℝ) := by
        unfold discountMass
        split_ifs with h0 h1 h2
        · exact_mod_cast Nat.zero_le (c w)
        · rw [h1]
          simpa using hD1'
        · rw [h2]
          simpa using hD2'
        · have h3 : (3 : ℝ) ≤ (c w : ℝ) := by
            exact_mod_cast (show 3 ≤ c w by omega)
          linarith
      rw [max_eq_left (sub_nonneg.mpr hle)]
    _ = total c - ∑ w, discountMass D1 D2 D3 (c w) := by
      rw [total, Finset.sum_sub_distrib]
    _ = total c - histBackoff D1 D2 D3 c := by
      rw [sum_discountMass_eq_histBackoff]

/-- The backoff mass never exceeds the context total: `total - backoff` is a sum of maxima, so it
is nonnegative. Equivalently, the interpolation is a convex combination. -/
theorem histBackoff_le_total (c : Fin V → ℕ) (D1 D2 D3 : ℝ)
    (hD1 : 0 ≤ D1) (hD1' : D1 ≤ 1)
    (hD2 : 0 ≤ D2) (hD2' : D2 ≤ 2)
    (hD3 : 0 ≤ D3) (hD3' : D3 ≤ 3) :
    histBackoff D1 D2 D3 c ≤ total c := by
  have h := discountedMass_eq c D1 D2 D3 hD1 hD1' hD2 hD2' hD3 hD3'
  have hnonneg :
      0 ≤ ∑ w, max ((c w : ℝ) - discountMass D1 D2 D3 (c w)) 0 :=
    Finset.sum_nonneg fun w _ => le_max_right _ _
  linarith

/-- **One modified-KN level is a distribution.** The seen mass `(N - B)/N` plus the backoff mass
`(B/N)·1` sums to one. -/
theorem pLevel_normalizes (c : Fin V → ℕ) (pLower : Fin V → ℝ) (D1 D2 D3 : ℝ)
    (hD1 : 0 ≤ D1) (hD1' : D1 ≤ 1)
    (hD2 : 0 ≤ D2) (hD2' : D2 ≤ 2)
    (hD3 : 0 ≤ D3) (hD3' : D3 ≤ 3)
    (hlower : (∑ w, pLower w) = 1) :
    (∑ w, pLevel c pLower D1 D2 D3 w) = 1 := by
  unfold pLevel
  by_cases htot : total c = 0
  · simp [htot, hlower]
  · simp only [htot, ite_false]
    have hpos : 0 < total c :=
      lt_of_le_of_ne (by unfold total; positivity) (Ne.symm htot)
    rw [Finset.sum_add_distrib]
    have h1 : (∑ w, max ((c w : ℝ) - discountMass D1 D2 D3 (c w)) 0 / total c) =
        (total c - histBackoff D1 D2 D3 c) / total c := by
      rw [← Finset.sum_div, discountedMass_eq c D1 D2 D3 hD1 hD1' hD2 hD2' hD3 hD3']
    have h2 : (∑ w, histBackoff D1 D2 D3 c / total c * pLower w) =
        histBackoff D1 D2 D3 c / total c := by
      rw [← Finset.mul_sum, hlower, mul_one]
    rw [h1, h2, ← add_div,
      show total c - histBackoff D1 D2 D3 c + histBackoff D1 D2 D3 c = total c by ring]
    exact div_self hpos.ne'

/-- **One modified-KN level is nonnegative** when the lower distribution is and the three
discounts are in their admissible range. -/
theorem pLevel_nonneg (c : Fin V → ℕ) (pLower : Fin V → ℝ) (D1 D2 D3 : ℝ)
    (hD1 : 0 ≤ D1) (hD2 : 0 ≤ D2) (hD3 : 0 ≤ D3)
    (hlower : ∀ w, 0 ≤ pLower w) (w : Fin V) :
    0 ≤ pLevel c pLower D1 D2 D3 w := by
  unfold pLevel
  by_cases htot : total c = 0
  · simp [htot, hlower w]
  · simp only [htot, ite_false]
    have hpos : 0 < total c :=
      lt_of_le_of_ne (by unfold total; positivity) (Ne.symm htot)
    have hdisc : 0 ≤ discountMass D1 D2 D3 (c w) := by
      unfold discountMass
      split_ifs with h0 h1 h2
      · norm_num
      · exact hD1
      · exact hD2
      · exact hD3
    have hback : 0 ≤ histBackoff D1 D2 D3 c := by
      unfold histBackoff
      positivity
    apply add_nonneg
    · exact div_nonneg (le_max_right _ _) (le_of_lt hpos)
    · exact mul_nonneg (div_nonneg hback (le_of_lt hpos)) (hlower w)

/-- A cascade of modified-KN levels, shallowest first. Each level is a context distribution; the
list length is the number of levels actually read, which is the `depth_max` loop bound. -/
structure ContextLevel (V : ℕ) where
  count : Fin V → ℕ
  d1 : ℝ
  d2 : ℝ
  d3 : ℝ

/-- Apply a list of levels to a lower distribution, in list order. -/
def readFrom : List (ContextLevel V) → (Fin V → ℝ) → Fin V → ℝ
  | [], base => base
  | level :: rest, base =>
      readFrom rest (pLevel level.count base level.d1 level.d2 level.d3)

/-- **Every depth of the cascade is a distribution.** If the unigram base sums to one and each
level's discounts are admissible, then after any prefix of levels the read still sums to one. -/
theorem readFrom_normalizes (levels : List (ContextLevel V)) (base : Fin V → ℝ)
    (hbase : (∑ w, base w) = 1)
    (hlevels : ∀ level ∈ levels,
      0 ≤ level.d1 ∧ level.d1 ≤ 1 ∧
      0 ≤ level.d2 ∧ level.d2 ≤ 2 ∧
      0 ≤ level.d3 ∧ level.d3 ≤ 3) :
    (∑ w, readFrom levels base w) = 1 := by
  induction levels generalizing base with
  | nil => simpa [readFrom] using hbase
  | cons level rest ih =>
    simp only [readFrom]
    have hlevel := hlevels level (by simp)
    apply ih
    · exact pLevel_normalizes level.count base level.d1 level.d2 level.d3
        hlevel.1 hlevel.2.1 hlevel.2.2.1 hlevel.2.2.2.1 hlevel.2.2.2.2.1
        hlevel.2.2.2.2.2 hbase
    · intro level' hmem
      exact hlevels level' (by simp [hmem])

/-- **Stopping the cascade keeps the distribution property.** The `reads_view` loop stops at the
first level whose `stat.total < min_total`; the read is `readFrom` of the levels before that stop,
so the result is a distribution for every stopping depth. -/
theorem readFrom_take_normalizes (levels : List (ContextLevel V)) (base : Fin V → ℝ)
    (depth : ℕ)
    (hbase : (∑ w, base w) = 1)
    (hlevels : ∀ level ∈ levels,
      0 ≤ level.d1 ∧ level.d1 ≤ 1 ∧
      0 ≤ level.d2 ∧ level.d2 ≤ 2 ∧
      0 ≤ level.d3 ∧ level.d3 ≤ 3) :
    (∑ w, readFrom (levels.take depth) base w) = 1 := by
  apply readFrom_normalizes
  · exact hbase
  · intro level hmem
    exact hlevels level (List.mem_of_mem_take hmem)

/-- A level with no observations is the identity on the lower read. -/
theorem pLevel_unseen (c : Fin V → ℕ) (pLower : Fin V → ℝ) (D1 D2 D3 : ℝ)
    (h : total c = 0) :
    pLevel c pLower D1 D2 D3 = pLower := by
  funext w
  simp [pLevel, h]

/-- A level with no observations cannot invent mass: it is the identity on the lower read. This is
the formal content of the `stat.total < min_total` stop. -/
theorem readFrom_unseen_level (level : ContextLevel V) (rest : List (ContextLevel V))
    (base : Fin V → ℝ) (h : total level.count = 0) :
    readFrom (level :: rest) base = readFrom rest base := by
  change readFrom rest (pLevel level.count base level.d1 level.d2 level.d3) = readFrom rest base
  rw [pLevel_unseen level.count base level.d1 level.d2 level.d3 h]

/-- **A singleton context hands its successor `1 - D1` of the mass.** For a context with exactly
one observation, the read is a fixed convex combination: the observed successor keeps
`1 - D1 + D1·pLower` and every other token gets `D1·pLower`. At `D1 = 1/2` one observation buys
half the distribution, independent of how rare the context is. This is the mechanism behind the
confident but unsupported continuations of a deep, sparse order; more data lowers the variance by
making `D1` meaningful, not by making a single observation more reliable. -/
theorem singleton_read (c : Fin V → ℕ) (pLower : Fin V → ℝ) (D1 D2 D3 : ℝ)
    (w0 : Fin V) (h : ∀ w, c w = if w = w0 then 1 else 0)
    (_hD1 : 0 ≤ D1) (hD1' : D1 ≤ 1) :
    pLevel c pLower D1 D2 D3 w0 = (1 - D1) + D1 * pLower w0 ∧
      ∀ w, w ≠ w0 → pLevel c pLower D1 D2 D3 w = D1 * pLower w := by
  have htotal : total c = 1 := by
    unfold total
    rw [Finset.sum_congr rfl (fun w _ => by rw [h w])]
    simp
  have hback : histBackoff D1 D2 D3 c = D1 := by
    unfold histBackoff n1 n2 n3
    have h1 : (Finset.univ.filter fun w => c w = 1) = {w0} := by
      ext w
      by_cases hw : w = w0
      · subst hw
        simp [h]
      · simp [h, hw]
    have h2 : (Finset.univ.filter fun w => c w = 2) = ∅ := by
      ext w
      by_cases hw : w = w0
      · subst hw
        simp [h]
      · simp [h, hw]
    have h3 : (Finset.univ.filter fun w => 3 ≤ c w) = ∅ := by
      ext w
      by_cases hw : w = w0
      · subst hw
        simp [h]
      · simp [h, hw]
    rw [h1, h2, h3]
    simp
  constructor
  · unfold pLevel
    have hne : ¬ total c = 0 := by rw [htotal]; norm_num
    simp only [hne, ite_false]
    rw [htotal, hback]
    rw [show c w0 = 1 by simpa using h w0]
    have hdisc : discountMass D1 D2 D3 1 = D1 := by
      unfold discountMass
      norm_num
    rw [hdisc]
    have hnonneg : 0 ≤ (1 : ℝ) - D1 := by linarith
    rw [show ((1 : ℕ) : ℝ) = 1 by norm_num]
    rw [max_eq_left hnonneg]
    norm_num
  · intro w hw
    unfold pLevel
    have hne : ¬ total c = 0 := by rw [htotal]; norm_num
    simp only [hne, ite_false]
    rw [htotal, hback]
    rw [show c w = 0 by simp [h w, hw]]
    have hdisc : discountMass D1 D2 D3 0 = 0 := by
      unfold discountMass
      simp
    rw [hdisc]
    simp

/-! ## The histogram update

`ContextStat::increment` (`nous/src/token_kn.rs`) is the integer transition below. These lemmas connect
it to the count function the read is defined over: observing `w` once moves `w`'s old bucket to the
next and leaves every other successor's bucket alone; the total rises by one. -/

/-- The bucket transition of one successor whose previous count is `old`, as a natural-number
function. The extracted Rust body computes this function on its no-overflow domain; the refinement
is `proof/token_extract/`. -/
def histStep (n1 n2 n3 old : ℕ) : ℕ × ℕ × ℕ :=
  match old with
  | 0 => (n1 + 1, n2, n3)
  | 1 => (n1 - 1, n2 + 1, n3)
  | 2 => (n1, n2 - 1, n3 + 1)
  | _ => (n1, n2, n3)

lemma histStep_ge (n1 n2 n3 k : ℕ) (h : 3 ≤ k) : histStep n1 n2 n3 k = (n1, n2, n3) := by
  unfold histStep
  split <;> first | rfl | omega

/-- Replacing one entry changes a filtered cardinality by the difference of the two membership
indicators. This is the combinatorial content of `ContextStat::increment`: the old bucket loses the
successor, the new bucket gains it, and every other successor is untouched. -/
theorem card_filter_update (c : Fin V → ℕ) (w : Fin V) (k : ℕ) (P : ℕ → Prop)
    [DecidablePred P] :
    (Finset.univ.filter (fun x => P (Function.update c w k x))).card =
      (Finset.univ.filter (fun x => P (c x))).card
        - (if P (c w) then 1 else 0) + (if P k then 1 else 0) := by
  classical
  rw [Finset.card_eq_sum_ones, Finset.card_eq_sum_ones]
  rw [Finset.sum_filter, Finset.sum_filter]
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ w),
      ← Finset.sum_erase_add _ _ (Finset.mem_univ w)]
  have hfix : ∀ x ∈ Finset.univ.erase w, Function.update c w k x = c x := by
    intro x hx
    unfold Function.update
    rw [dif_neg (Finset.ne_of_mem_erase hx)]
  rw [Finset.sum_congr rfl (fun x hx => by rw [hfix x hx])]
  simp only [Function.update_self]
  by_cases hcw : P (c w) <;> by_cases hk : P k <;> simp [hcw, hk]

/-- The successors seen once, after one more observation of `w`. -/
theorem n1_update (c : Fin V → ℕ) (w : Fin V) :
    n1 (Function.update c w (c w + 1)) =
      (histStep (n1 c) (n2 c) (n3 c) (c w)).1 := by
  unfold n1 histStep
  rw [card_filter_update c w (c w + 1) (fun x => x = 1)]
  rcases h : c w with _ | _ | _ | k <;> simp

/-- The successors seen twice, after one more observation of `w`. -/
theorem n2_update (c : Fin V → ℕ) (w : Fin V) :
    n2 (Function.update c w (c w + 1)) =
      (histStep (n1 c) (n2 c) (n3 c) (c w)).2.1 := by
  unfold n2 histStep
  rw [card_filter_update c w (c w + 1) (fun x => x = 2)]
  rcases h : c w with _ | _ | _ | k <;> simp

/-- The successors seen at least three times, after one more observation of `w`. -/
theorem n3_update (c : Fin V → ℕ) (w : Fin V) :
    n3 (Function.update c w (c w + 1)) =
      (histStep (n1 c) (n2 c) (n3 c) (c w)).2.2 := by
  unfold n3
  rw [card_filter_update c w (c w + 1) (fun x => 3 ≤ x)]
  by_cases h3 : 3 ≤ c w
  · have h3' : 3 ≤ c w + 1 := by omega
    have hpos : 0 < (Finset.univ.filter (fun x => 3 ≤ c x)).card :=
      Finset.card_pos.mpr ⟨w, by simpa using h3⟩
    rw [if_pos h3, if_pos h3', histStep_ge _ _ _ _ h3, Nat.sub_add_cancel hpos]
  · have h0 : c w = 0 ∨ c w = 1 ∨ c w = 2 := by omega
    rcases h0 with h0 | h0 | h0 <;> simp [histStep, h0]

/-- The total count rises by exactly one. -/
theorem total_update (c : Fin V → ℕ) (w : Fin V) :
    total (Function.update c w (c w + 1)) = total c + 1 := by
  unfold total
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ w),
      ← Finset.sum_erase_add _ _ (Finset.mem_univ w)]
  have hfix : ∀ x ∈ Finset.univ.erase w, Function.update c w (c w + 1) x = c x := by
    intro x hx
    unfold Function.update
    rw [dif_neg (Finset.ne_of_mem_erase hx)]
  rw [Finset.sum_congr rfl (fun x hx => by rw [hfix x hx])]
  simp only [Function.update_self]
  push_cast
  ring

/-- **The histogram update is `histStep`.** One observation of `w` moves its old bucket to the
next and leaves every other successor's bucket alone; the total rises by one. This is the count
function form of the extracted `ContextStat::increment`. -/
theorem histogram_update (c : Fin V → ℕ) (w : Fin V) :
    n1 (Function.update c w (c w + 1)) =
        (histStep (n1 c) (n2 c) (n3 c) (c w)).1 ∧
      n2 (Function.update c w (c w + 1)) =
        (histStep (n1 c) (n2 c) (n3 c) (c w)).2.1 ∧
      n3 (Function.update c w (c w + 1)) =
        (histStep (n1 c) (n2 c) (n3 c) (c w)).2.2 ∧
      total (Function.update c w (c w + 1)) = total c + 1 :=
  ⟨n1_update c w, n2_update c w, n3_update c w, total_update c w⟩

end ModifiedKneserNey
end Sanguine

end
