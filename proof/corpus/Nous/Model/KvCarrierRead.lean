import ApeironWord
import Mathlib

/-!
# The quantised KV carrier read: int4 keys, one scale per 32-code group

The KV state may be stored as signed codes with one scale per group rather than as Q32.32
words (`KvCarrier::{Q32,F32,I8,Q4}`, `src/engine/attn.rs`). The read against the codes is a
carrier value: the stored code times its group's scale, and a dot folds those products against
the query.

This module states the arithmetic the read rests on, independent of any kernel:

* `read` is exactly `code * scale` (`read_eq`);
* if every stored value is within half a scale unit of its reference, then the weighted read
  error is at most half the scale times the sum of the absolute weights (`dot_error`, the
  single-scale form Orca item 672 states for the int8 carrier in PR 104);
* the int4 key carrier has ONE scale per 32-code group, so the bound applies group by group
  (`dot_error_groups`): each weight meets its own group's scale, and the dot of the weights
  against the errors is at most the sum over slots of half that slot's group scale times the
  weight's magnitude — `Σ_g (|k_g| / 2) · Σ_{i ∈ g} |q_i|` when the per-slot scales are
  `groups k n`, the row's scales at `i / 32`;
* the per-value premise is what the quantiser supplies. `engine::attn::i8::quantise_row_i4`
  rounds with `round_ties_even`, not half away, so `roundTiesEven` is that rule and
  `roundTiesEven_err` its half-unit bound; `quantise_i4_value_error` turns the two into the
  premise `2 · |code · scale − x| ≤ scale` for a value within the carrier's range;
* the code range for four bits is 7 (`codeMax_four`), the most negative code `-8` being
  representable but never produced by a value within range (`roundTiesEven_le_of_abs_le`).

The layout (`engine::attn::i8::i4_nibble_slot`: code `8w + 4h + b` in byte `b`'s nibble `h` of
word `w`) is a permutation of the codes and does not enter these statements; the extracted
roots `apeiron_word.word_i4_{quantise_row,dot_codes,sign4,nibble_slot}` are the real bodies,
audited below for their axiom cone. The link from an extracted body to `read` is not proved
here: that is the maintainer step the item names, as it is for the int8 carrier.

The single-scale statements are core Lean (no Mathlib dependency beyond the module's imports,
no axioms); the ties-even rounding uses the rational casts of Mathlib. Every headline is
audited in `AxiomAudit/Remaining.lean`.
-/

namespace Nous
namespace Model
namespace KvCarrier

/-- The largest code magnitude at `b` bits: `2^(b-1) - 1`. The most negative code
`-2^(b-1)` is never stored by a value within range, so negation of a code is exact (the
int8 contract's `CODE_MAX = 127` at `b = 8`). -/
def codeMax (b : Nat) : Int := 2 ^ (b - 1) - 1

/-- A quantised row: signed codes and one scale for the group. -/
structure Row where
  /-- The stored codes, one per slot. -/
  codes : List Int
  /-- The group scale, in the same fixed-point unit as the reference values. -/
  scale : Int

/-- The carrier read of slot `i`: the stored code times the row scale. -/
def Row.read (r : Row) (i : Nat) : Int := r.codes.getD i 0 * r.scale

/-- The read is the code times the scale, by definition. -/
theorem read_eq (r : Row) (i : Nat) : r.read i = r.codes.getD i 0 * r.scale := rfl

/-- **The weighted read error.** If every stored value is within half a scale unit of
its reference (`2·|read i - x i| ≤ scale`) and the scale is positive, then for any
query weights the dot of the weights against the errors is bounded by half the scale
times the sum of the absolute weights. No vocabulary or sequence length appears. -/
theorem dot_error (s : Int) (_hs : 0 < s) :
    ∀ (qs es : List Int), qs.length = es.length →
      (∀ e ∈ es, 2 * e.natAbs ≤ s.natAbs) →
      ((qs.zip es).map (fun p : Int × Int => p.1 * p.2)).sum.natAbs
        ≤ (s.natAbs / 2) * (qs.map (fun q => q.natAbs)).sum := by
  intro qs
  induction qs with
  | nil =>
    intro es _ _
    simp
  | cons q qs ih =>
    intro es hlen herr
    cases es with
    | nil => simp at hlen
    | cons e es =>
      simp only [List.length_cons] at hlen
      have hqs : qs.length = es.length := Nat.succ.inj hlen
      have he : 2 * e.natAbs ≤ s.natAbs := herr e (by simp)
      have hes : ∀ e' ∈ es, 2 * e'.natAbs ≤ s.natAbs := fun e' h => herr e' (by simp [h])
      have htail := ih es hqs hes
      have hstep :
          ((q :: qs).zip (e :: es)).map (fun p : Int × Int => p.1 * p.2) =
            q * e :: (qs.zip es).map (fun p : Int × Int => p.1 * p.2) := by
        simp
      rw [hstep, List.map_cons, List.sum_cons]
      have hmul : (q * e).natAbs ≤ q.natAbs * (s.natAbs / 2) := by
        rw [Int.natAbs_mul]
        have hle : e.natAbs ≤ s.natAbs / 2 := by omega
        exact Nat.mul_le_mul_left _ hle
      have hadd : (q * e + ((qs.zip es).map (fun p : Int × Int => p.1 * p.2)).sum).natAbs
          ≤ (q * e).natAbs + ((qs.zip es).map (fun p : Int × Int => p.1 * p.2)).sum.natAbs :=
        Int.natAbs_add_le _ _
      have hsum : (q * e).natAbs + ((qs.zip es).map (fun p : Int × Int => p.1 * p.2)).sum.natAbs
          ≤ q.natAbs * (s.natAbs / 2) + (s.natAbs / 2) * (qs.map (fun q => q.natAbs)).sum :=
        Nat.add_le_add hmul htail
      have hmul' : q.natAbs * (s.natAbs / 2) = (s.natAbs / 2) * q.natAbs :=
        Nat.mul_comm _ _
      have hfac : (s.natAbs / 2) * (q.natAbs + (qs.map (fun q => q.natAbs)).sum)
          = (s.natAbs / 2) * q.natAbs + (s.natAbs / 2) * (qs.map (fun q => q.natAbs)).sum :=
        Nat.mul_add _ _ _
      rw [List.sum_cons]
      omega

/-- The four-bit carrier's code range: `7`. -/
theorem codeMax_four : codeMax 4 = 7 := by decide

/-- The two-bit carrier's code range: `1`. -/
theorem codeMax_two : codeMax 2 = 1 := by decide

/-! ## The group form: one scale per 32-code group -/

/-- **The weighted read error, group by group.** Each weight `q i` meets an error `e i` whose
bound is that slot's group scale `g i` (`2·|e i| ≤ |g i|`). The dot of the weights against the
errors is at most the sum over slots of half the slot's group scale times the weight's
magnitude. When `g i = k_{i / 32}` (the row's scales, [`groups`]) that sum is
`Σ_g (|k_g| / 2) · Σ_{i ∈ g} |q i|`: the single-scale bound [`dot_error`] on each group, summed.
No positivity is needed here; the scales' magnitudes carry the bound. -/
theorem dot_error_groups :
    ∀ (qs es gs : List Int), qs.length = es.length → gs.length = es.length →
      (∀ i, i < es.length → 2 * (es.getD i 0).natAbs ≤ (gs.getD i 0).natAbs) →
      ((qs.zip es).map (fun p : Int × Int => p.1 * p.2)).sum.natAbs
        ≤ ((qs.zip gs).map (fun p : Int × Int => (p.2.natAbs / 2) * p.1.natAbs)).sum := by
  intro qs
  induction qs with
  | nil =>
    intro es gs hlen hglen _
    simp at hlen
    subst hlen
    simp
  | cons q qs ih =>
    intro es gs hlen hglen herr
    cases es with
    | nil => simp at hlen
    | cons e es =>
      cases gs with
      | nil => simp at hglen
      | cons g gs =>
        simp only [List.length_cons] at hlen hglen
        have hqs : qs.length = es.length := Nat.succ.inj hlen
        have hgs : gs.length = es.length := Nat.succ.inj hglen
        have he : 2 * e.natAbs ≤ g.natAbs := by
          have := herr 0 (by simp)
          simpa using this
        have hes : ∀ i, i < es.length → 2 * (es.getD i 0).natAbs ≤ (gs.getD i 0).natAbs := by
          intro i hi
          have := herr (i + 1) (by simp [hi])
          simpa using this
        have htail := ih es gs hqs hgs hes
        have hstep :
            ((q :: qs).zip (e :: es)).map (fun p : Int × Int => p.1 * p.2) =
              q * e :: (qs.zip es).map (fun p : Int × Int => p.1 * p.2) := by
          simp
        have hstep' :
            ((q :: qs).zip (g :: gs)).map (fun p : Int × Int => (p.2.natAbs / 2) * p.1.natAbs) =
              (g.natAbs / 2) * q.natAbs ::
                (qs.zip gs).map (fun p : Int × Int => (p.2.natAbs / 2) * p.1.natAbs) := by
          simp
        rw [hstep, hstep', List.sum_cons, List.sum_cons]
        have hmul : (q * e).natAbs ≤ (g.natAbs / 2) * q.natAbs := by
          rw [Int.natAbs_mul]
          have hle : e.natAbs ≤ g.natAbs / 2 := by omega
          calc q.natAbs * e.natAbs = e.natAbs * q.natAbs := Nat.mul_comm _ _
            _ ≤ (g.natAbs / 2) * q.natAbs := Nat.mul_le_mul hle (le_refl _)
        have hadd : (q * e + ((qs.zip es).map (fun p : Int × Int => p.1 * p.2)).sum).natAbs
            ≤ (q * e).natAbs + ((qs.zip es).map (fun p : Int × Int => p.1 * p.2)).sum.natAbs :=
          Int.natAbs_add_le _ _
        have hsum := Nat.add_le_add hmul htail
        omega

/-- The per-slot scales of a row of `n` codes at `g` codes per group: slot `i` takes the
`i / g`-th of the row's scales (the int4 carrier's `g = 32`). -/
def groups (g : Nat) (ks : List Int) (n : Nat) : List Int :=
  (List.range n).map (fun i => ks.getD (i / g) 0)

theorem groups_length (g : Nat) (ks : List Int) (n : Nat) : (groups g ks n).length = n := by
  simp [groups]

theorem groups_get (g : Nat) (ks : List Int) (n i : Nat) (hi : i < n) :
    (groups g ks n).getD i 0 = ks.getD (i / g) 0 := by
  simp [groups, hi]

/-! ## The quantiser's rounding: nearest, ties to even -/

/-- Round to the nearest integer, ties to even: `engine::attn::i8::quantise_row_i4`'s rule
(`F32::round_ties_even`), against `roundHalfAway` of the int8 chart. -/
def roundTiesEven (r : ℚ) : ℤ :=
  if r - ((⌊r⌋ : ℤ) : ℚ) < 1 / 2 then ⌊r⌋
  else if (1 / 2 : ℚ) < r - ((⌊r⌋ : ℤ) : ℚ) then ⌊r⌋ + 1
  else if Even (⌊r⌋ : ℤ) then ⌊r⌋ else ⌊r⌋ + 1

/-- The rounded value is within one half-unit of its argument, ties included. -/
theorem roundTiesEven_err (r : ℚ) : |((roundTiesEven r : ℤ) : ℚ) - r| ≤ 1 / 2 := by
  have hf : ((⌊r⌋ : ℤ) : ℚ) ≤ r := Int.floor_le r
  have hf1 : r < ((⌊r⌋ : ℤ) : ℚ) + 1 := Int.lt_floor_add_one r
  unfold roundTiesEven
  split
  · have hle : ((⌊r⌋ : ℤ) : ℚ) - r ≤ 0 := by linarith
    rw [abs_of_nonpos hle]
    linarith
  · split
    · have hge : (0 : ℚ) ≤ (((⌊r⌋ : ℤ) + 1 : ℤ) : ℚ) - r := by push_cast; linarith
      rw [abs_of_nonneg hge]
      push_cast
      linarith
    · split
      · have hneg : ((⌊r⌋ : ℤ) : ℚ) - r < 0 := by linarith
        rw [abs_of_neg hneg]
        linarith
      · have hge : (0 : ℚ) ≤ (((⌊r⌋ : ℤ) + 1 : ℤ) : ℚ) - r := by push_cast; linarith
        rw [abs_of_nonneg hge]
        push_cast
        linarith

/-- A value within the four-bit range rounds within it: the clamp never binds. -/
theorem roundTiesEven_le_of_abs_le {r : ℚ} (h : |r| ≤ 7) :
    |((roundTiesEven r : ℤ) : ℚ)| ≤ 7 := by
  have herr := roundTiesEven_err r
  rw [abs_le] at h herr
  rw [abs_le]
  have hlo : (-8 : ℤ) < roundTiesEven r := by
    have h : ((-8 : ℤ) : ℚ) < ((roundTiesEven r : ℤ) : ℚ) := by push_cast; linarith
    exact_mod_cast h
  have hhi : roundTiesEven r < (8 : ℤ) := by
    have h : ((roundTiesEven r : ℤ) : ℚ) < ((8 : ℤ) : ℚ) := by push_cast; linarith
    exact_mod_cast h
  have hlo' : (-7 : ℤ) ≤ roundTiesEven r := by omega
  have hhi' : roundTiesEven r ≤ (7 : ℤ) := by omega
  constructor
  · exact_mod_cast hlo'
  · exact_mod_cast hhi'

/-- **The quantiser's per-value premise.** For a value within the four-bit range of its group
(`|x / k| ≤ 7`, `k` the positive group scale), the stored code times the scale is within half
a scale unit of the value: `2 · |code · k − x| ≤ k` in the integer unit — the hypothesis
[`dot_error_groups`] takes with `g = k` (`Int.abs_eq_natAbs`). -/
theorem quantise_i4_value_error {x k : ℤ} (hk : 0 < k) (_hx : |(x : ℚ) / k| ≤ 7) :
    2 * |roundTiesEven ((x : ℚ) / k) * k - x| ≤ k := by
  have herr := roundTiesEven_err ((x : ℚ) / k)
  rw [abs_le] at herr
  have hkq : (0 : ℚ) < k := by exact_mod_cast hk
  have hkn : (k : ℚ) ≠ 0 := ne_of_gt hkq
  set c := roundTiesEven ((x : ℚ) / k) with hc
  have hmul :
      ((c : ℤ) : ℚ) * k - (x : ℚ) = (k : ℚ) * (((c : ℤ) : ℚ) - (x : ℚ) / k) := by
    field_simp [hkn]
  have habs :
      |((c : ℤ) : ℚ) * k - (x : ℚ)| = (k : ℚ) * |((c : ℤ) : ℚ) - (x : ℚ) / k| := by
    rw [hmul, abs_mul, abs_of_pos hkq]
  have hcast : |((c : ℤ) : ℚ) * k - (x : ℚ)| = ((|(c * k - x : ℤ)| : ℤ) : ℚ) := by
    have h1 : ((c : ℤ) : ℚ) * k - (x : ℚ) = (((c * k - x : ℤ) : ℚ)) := by push_cast; ring
    rw [h1, Int.cast_abs]
  have hnonneg : 0 ≤ |((c : ℤ) : ℚ) - (x : ℚ) / k| := abs_nonneg _
  have habs' : 2 * |((c : ℤ) : ℚ) - (x : ℚ) / k| ≤ 1 := by
    have h1 : |((c : ℤ) : ℚ) - (x : ℚ) / k| ≤ 1 / 2 := by
      rw [abs_le]
      constructor <;> linarith
    linarith
  have hfinal : 2 * ((|(c * k - x : ℤ)| : ℤ) : ℚ) ≤ (k : ℚ) := by
    rw [← hcast, habs]
    calc (2 : ℚ) * ((k : ℚ) * |((c : ℤ) : ℚ) - (x : ℚ) / k|)
        = (k : ℚ) * (2 * |((c : ℤ) : ℚ) - (x : ℚ) / k|) := by ring
      _ ≤ (k : ℚ) * 1 := mul_le_mul (le_refl _) habs' (by positivity) hkq.le
      _ = (k : ℚ) := mul_one _
  exact_mod_cast hfinal

end KvCarrier
end Model
end Nous
