import TokenKnRefine
import Substrate.Algebra.Neural.ModifiedKneserNey

open Aeneas Aeneas.Std Result apeiron_token
open Sanguine.ModifiedKneserNey

namespace Apeiron.TokenKn

/-- The extracted body's specification function is the canonical histogram transition. The two
definitions are the same match; this closes the only syntactic gap between the two packages. -/
lemma histStep_eq_canonical (n1 n2 n3 old : Nat) :
    histStep n1 n2 n3 old = Sanguine.ModifiedKneserNey.histStep n1 n2 n3 old := rfl

/-- **The extracted `ContextStat::increment` realises the count-function histogram update.** If the
Rust state carries the bucket cardinalities of a count function `c`, and `count` is the old count of
the successor `w`, then one `increment` returns the state whose buckets are the cardinalities of
`Function.update c w (c w + 1)`. The no-overflow hypotheses are the domain of the extracted body;
`increment_spec` returns `none` outside it. -/
theorem increment_refines_histogram
    {V : ℕ} (c : Fin V → ℕ) (w : Fin V)
    (st : token_kn.ContextStat) (count : Std.U32)
    (hcount : count.val = c w)
    (hn1 : st.n1.val = Sanguine.ModifiedKneserNey.n1 c)
    (hn2 : st.n2.val = Sanguine.ModifiedKneserNey.n2 c)
    (hn3 : st.n3.val = Sanguine.ModifiedKneserNey.n3 c)
    (h1 : st.n1.val + 1 ≤ U32.max)
    (h2 : st.n2.val + 1 ≤ U32.max)
    (h3 : st.n3.val + 1 ≤ U32.max)
    (ht : st.total.val + 1 ≤ U32.max) :
    ∃ r : token_kn.ContextStat,
      token_kn.ContextStat.increment st count = ok (some r) ∧
      r.n1.val = Sanguine.ModifiedKneserNey.n1 (Function.update c w (c w + 1)) ∧
      r.n2.val = Sanguine.ModifiedKneserNey.n2 (Function.update c w (c w + 1)) ∧
      r.n3.val = Sanguine.ModifiedKneserNey.n3 (Function.update c w (c w + 1)) ∧
      r.total.val = st.total.val + 1 := by
  obtain ⟨r, hbody, hr1, hr2, hr3, hrtotal⟩ :=
    increment_spec st count h1 h2 h3 ht
  refine ⟨r, hbody, ?_, ?_, ?_, hrtotal⟩
  · rw [hr1, hcount, hn1, hn2, hn3,
      histStep_eq_canonical, Sanguine.ModifiedKneserNey.n1_update]
  · rw [hr2, hcount, hn1, hn2, hn3,
      histStep_eq_canonical, Sanguine.ModifiedKneserNey.n2_update]
  · rw [hr3, hcount, hn1, hn2, hn3,
      histStep_eq_canonical, Sanguine.ModifiedKneserNey.n3_update]

/-- Updating one count moves at most one element into any count predicate: every other element
keeps its old count. -/
lemma card_update_le {V : ℕ} (c : Fin V → ℕ) (a : Fin V) (p : ℕ → Prop)
    [DecidablePred p] :
    (Finset.univ.filter (fun w => p (Function.update c a (c a + 1) w))).card ≤
      (Finset.univ.filter (fun w => p (c w))).card + 1 := by
  have hsub : (Finset.univ.filter (fun w => p (Function.update c a (c a + 1) w))) ⊆
      insert a (Finset.univ.filter (fun w => p (c w))) := by
    intro w hw
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hw
    by_cases hwa : w = a
    · simp [hwa]
    · have hw' : p (c w) := by
        simpa [Function.update, hwa] using hw
      simp [hw', hwa]
  calc
    (Finset.univ.filter (fun w => p (Function.update c a (c a + 1) w))).card
        ≤ (insert a (Finset.univ.filter (fun w => p (c w)))).card :=
          Finset.card_le_card hsub
    _ ≤ (Finset.univ.filter (fun w => p (c w))).card + 1 :=
          Finset.card_insert_le a _

lemma n1_update_le {V : ℕ} (c : Fin V → ℕ) (a : Fin V) :
    n1 (Function.update c a (c a + 1)) ≤ n1 c + 1 := by
  simpa [n1] using card_update_le c a (fun k => k = 1)

lemma n2_update_le {V : ℕ} (c : Fin V → ℕ) (a : Fin V) :
    n2 (Function.update c a (c a + 1)) ≤ n2 c + 1 := by
  simpa [n2] using card_update_le c a (fun k => k = 2)

lemma n3_update_le {V : ℕ} (c : Fin V → ℕ) (a : Fin V) :
    n3 (Function.update c a (c a + 1)) ≤ n3 c + 1 := by
  simpa [n3] using card_update_le c a (fun k => 3 ≤ k)

/-- Two distinct count observations commute: the extracted `increment` reaches the same count
state in either order. This is the extracted body's order-invariance, and the reason the document
cache is a bag. -/
theorem increment_swap_of_ne
    {V : ℕ} (c : Fin V → ℕ) {a b : Fin V} (hab : a ≠ b)
    (st : token_kn.ContextStat) (ca cb : Std.U32)
    (hca : ca.val = c a) (hcb : cb.val = c b)
    (hn1 : st.n1.val = n1 c) (hn2 : st.n2.val = n2 c) (hn3 : st.n3.val = n3 c)
    (h1 : st.n1.val + 2 ≤ U32.max) (h2 : st.n2.val + 2 ≤ U32.max)
    (h3 : st.n3.val + 2 ≤ U32.max) (ht : st.total.val + 2 ≤ U32.max) :
    ∃ t t' : token_kn.ContextStat,
      (∃ s, token_kn.ContextStat.increment st ca = ok (some s) ∧
        token_kn.ContextStat.increment s cb = ok (some t)) ∧
      (∃ s', token_kn.ContextStat.increment st cb = ok (some s') ∧
        token_kn.ContextStat.increment s' ca = ok (some t')) ∧
      t.n1 = t'.n1 ∧ t.n2 = t'.n2 ∧ t.n3 = t'.n3 ∧ t.total = t'.total := by
  -- The forward order: increment `a`, then `b`.
  obtain ⟨s, hs, hs1, hs2, hs3, hst⟩ :=
    increment_refines_histogram c a st ca hca hn1 hn2 hn3
      (by omega) (by omega) (by omega) (by omega)
  have hcbA : cb.val = Function.update c a (c a + 1) b := by
    simpa [Function.update, Ne.symm hab] using hcb
  have hs1_bound : s.n1.val + 1 ≤ U32.max := by
    have hle := n1_update_le c a
    omega
  have hs2_bound : s.n2.val + 1 ≤ U32.max := by
    have hle := n2_update_le c a
    omega
  have hs3_bound : s.n3.val + 1 ≤ U32.max := by
    have hle := n3_update_le c a
    omega
  have hst_bound : s.total.val + 1 ≤ U32.max := by omega
  obtain ⟨t, ht_run, ht1, ht2, ht3, httotal⟩ :=
    increment_refines_histogram (Function.update c a (c a + 1)) b s cb hcbA
      hs1 hs2 hs3 hs1_bound hs2_bound hs3_bound hst_bound
  -- The reverse order: increment `b`, then `a`.
  obtain ⟨s', hs', hs1', hs2', hs3', hs'total⟩ :=
    increment_refines_histogram c b st cb hcb hn1 hn2 hn3
      (by omega) (by omega) (by omega) (by omega)
  have hcaB : ca.val = Function.update c b (c b + 1) a := by
    simpa [Function.update, hab] using hca
  have hs1'_bound : s'.n1.val + 1 ≤ U32.max := by
    have hle := n1_update_le c b
    omega
  have hs2'_bound : s'.n2.val + 1 ≤ U32.max := by
    have hle := n2_update_le c b
    omega
  have hs3'_bound : s'.n3.val + 1 ≤ U32.max := by
    have hle := n3_update_le c b
    omega
  have hs'total' : s'.total.val + 1 ≤ U32.max := by omega
  obtain ⟨t', ht_run', ht1', ht2', ht3', httotal'⟩ :=
    increment_refines_histogram (Function.update c b (c b + 1)) a s' ca hcaB
      hs1' hs2' hs3' hs1'_bound hs2'_bound hs3'_bound hs'total'
  -- The two count functions are equal, so the final count states are equal.
  have hcomm : Function.update (Function.update c a (c a + 1)) b
        (Function.update c a (c a + 1) b + 1) =
      Function.update (Function.update c b (c b + 1)) a
        (Function.update c b (c b + 1) a + 1) := by
    funext w
    by_cases hwa : w = a
    · subst hwa
      simp [Function.update, hab]
    · by_cases hwb : w = b
      · subst hwb
        simp [Function.update, Ne.symm hab]
      · simp [Function.update, hwa, hwb]
  have ht1eq : t.n1 = t'.n1 := by
    apply UScalar.eq_of_val_eq
    rw [ht1, ht1', hcomm]
  have ht2eq : t.n2 = t'.n2 := by
    apply UScalar.eq_of_val_eq
    rw [ht2, ht2', hcomm]
  have ht3eq : t.n3 = t'.n3 := by
    apply UScalar.eq_of_val_eq
    rw [ht3, ht3', hcomm]
  have ht_eq : t.total = t'.total := by
    apply UScalar.eq_of_val_eq
    omega
  exact ⟨t, t', ⟨s, hs, ht_run⟩, ⟨s', hs', ht_run'⟩, ht1eq, ht2eq, ht3eq, ht_eq⟩

end Apeiron.TokenKn
