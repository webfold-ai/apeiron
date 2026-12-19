/-!
# The quantised KV carrier read

The KV state may be stored as signed codes with one scale per group rather than as
Q32.32 words (`KvCarrier::{Q32,F32,I8}`, `src/engine/attn.rs`). The read against the
codes is a carrier value: the stored code times the group's scale, and a dot folds
those products against the query.

This module states the arithmetic the read rests on, independent of any kernel:

* `read` is exactly `code * scale` (`read_eq`);
* if every stored value is within half a scale unit of its reference, then the
  weighted read error is at most half the scale times the sum of the absolute
  weights (`dot_error`). The per-value premise is what the quantiser supplies:
  `apeiron_word.roundHalfAway_err` proves the round-to-nearest error is at most
  `1/2` in units of the scale (`proof/corpus/Numeric/Engine/Q32Glue.lean`), and
  `roundHalfAway_le_of_abs_le` bounds the code once the row is in range.
* the code ranges for the two carriers named in the serving work: 7 for four bits,
  1 for two bits (`codeMax_four`, `codeMax_two`).

Everything here is core Lean: no Mathlib import, no axioms. It is not yet wired to an
`#audit` row because the corpus build that would check it is not available in this
worktree; that registration is the maintainer step.
-/

namespace Nous
namespace Model
namespace KvCarrier

/-- The largest code magnitude at `b` bits: `2^(b-1) - 1`. The most negative code
`-2^(b-1)` is never stored, so negation of a code is exact (the int8 contract's
`CODE_MAX = 127` at `b = 8`). -/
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

end KvCarrier
end Model
end Nous
