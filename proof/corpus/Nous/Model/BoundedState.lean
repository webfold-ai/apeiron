/-
# The bounded-state impossibility for exact attention

The attention read over the causal prefix is the bulk ratio
`(Σ_s w(q, k_s) · v_s) / (Σ_s w(q, k_s))` (`attnOut_is_bulk_ratio`,
`Substrate/Algebra/Neural/NullTransformer/Core.lean`). This module asks what a
bounded state must hold to answer that read exactly.

A store is `n` positions with one value per position; the value alphabet here is
`{0, 1}`. A needle query isolates one position (`w = 1` there, `0` elsewhere), so
the bulk ratio is that position's value (`read_needle`). Two stores that share a
state must agree at every position, so the state map is injective on the `2^n`
stores (`digitStore_injective` gives the `2^n` distinct stores inside
`Fin (2^n)`). Pigeonhole then forces `2^n ≤ m` for any state encoded in `m`
values (`bounded_state_exact_implies_card`).

Consequently no state of fewer than `2^n` values answers every needle query
exactly (`not_exact_of_lt`): the KV cache is the minimal exact state for exact
softmax retrieval over needles.

This is core Lean, no Mathlib import, like the item 672 KV carrier module (PR
104): the
cardinality of the state is carried by an explicit encoding `State → Fin m`
rather than by `Nat.card`, which is a Mathlib definition. `Fin m` is the state
space of cardinality `m`.

## What this does not cover

The counting argument is for needle queries and binary values. It does not bound
the state for approximate answering (that is the bounded-error way, certified
elsewhere: `attnOut_budget_gap` and the quantised KV carrier read bound), and it
does not say which of the `2^n` stores a trained state keeps.
-/

namespace Nous
namespace Model
namespace BoundedState

/-- A store of `n` positions, one Boolean value per position: the value alphabet
    `{0, 1}`. -/
abbrev Store (n : Nat) : Type := Fin n → Bool

/-- The needle weight: `1` at the queried position, `0` elsewhere. -/
def needle {n : Nat} (q k : Fin n) : Nat := if q = k then 1 else 0

/-- The weighted sum `Σ_s w_s · v_s` over the `n` positions. -/
def dot (n : Nat) (w v : Fin n → Nat) : Nat :=
  ((List.finRange n).map (fun s => w s * v s)).sum

theorem sum_map_const_zero {α : Type} : ∀ l : List α, (l.map (fun _ => 0)).sum = 0
  | [] => rfl
  | a :: t => by rw [List.map_cons, List.sum_cons, sum_map_const_zero t, Nat.add_zero]

/-- **The needle read collapses the bulk ratio.** For the needle query that
    isolates `q`, the ratio `(Σ w v) / (Σ w)` is exactly `v q`: the denominator is
    one. Time `O(n)` (the list walk), space `O(1)`. -/
theorem dot_needle (n : Nat) (v : Fin n → Nat) (q : Fin n) :
    dot n (needle q) v = v q := by
  induction n with
  | zero => exact Fin.elim0 q
  | succ n ih =>
    induction q using Fin.cases with
    | zero =>
      unfold dot
      rw [List.finRange_succ]
      rw [List.map_cons, List.sum_cons]
      have htail : ((List.map Fin.succ (List.finRange n)).map
          (fun s => needle (0 : Fin (n + 1)) s * v s)).sum = 0 := by
        rw [List.map_map]
        have hfun : (fun s => needle (0 : Fin (n + 1)) (Fin.succ s) * v (Fin.succ s))
            = fun _ => 0 := by
          funext s
          rw [needle, if_neg (Ne.symm (Fin.succ_ne_zero s)), Nat.zero_mul]
        change (List.map (fun s => needle (0 : Fin (n + 1)) (Fin.succ s) * v (Fin.succ s))
          (List.finRange n)).sum = 0
        rw [hfun]
        exact sum_map_const_zero _
      rw [htail]
      rw [needle, if_pos rfl, Nat.one_mul, Nat.add_zero]
    | succ q =>
      unfold dot
      rw [List.finRange_succ]
      rw [List.map_cons, List.sum_cons]
      have hzero : needle (Fin.succ q) (0 : Fin (n + 1)) * v 0 = 0 := by
        rw [needle, if_neg (Fin.succ_ne_zero q), Nat.zero_mul]
      rw [hzero, Nat.zero_add]
      have htail : ((List.map Fin.succ (List.finRange n)).map
          (fun s => needle (Fin.succ q) s * v s)).sum
          = dot n (needle q) (fun s => v (Fin.succ s)) := by
        unfold dot
        rw [List.map_map]
        congr 1
        apply List.map_congr_left
        intro s _
        by_cases h : q = s
        · subst h
          simp [needle]
        · have hne : ¬ (Fin.succ q = Fin.succ s) := by
            intro hs
            apply h
            apply Fin.eq_of_val_eq
            have hv := congrArg Fin.val hs
            simpa [Fin.val_succ] using hv
          simp [needle, h, hne]
      rw [htail]
      exact ih (fun s => v (Fin.succ s)) q

/-- The bulk-ratio read: the weighted value sum over the weighted key sum. -/
def read (n : Nat) (S : Store n) (q : Fin n) : Nat :=
  dot n (needle q) (fun s => if S s then 1 else 0) / dot n (needle q) (fun _ => 1)

/-- **The needle read is the stored value.** -/
theorem read_needle (n : Nat) (S : Store n) (q : Fin n) :
    read n S q = if S q then 1 else 0 := by
  unfold read
  rw [dot_needle, dot_needle, Nat.div_one]

/-- The `j`-th store: position `i` holds bit `i` of `j`. The `2^n` stores are the
    `2^n` values of the state a needle-exact map must distinguish. -/
def digitStore (n : Nat) (j : Fin (2 ^ n)) : Store n :=
  fun i => j.val.testBit i.val

/-- The `2^n` digit stores are pairwise distinct: below `2^n` the bits determine
    the number (`Nat.eq_of_testBit_eq`), and above `n` every bit is `false`
    (`Nat.testBit_lt_two_pow`). -/
theorem digitStore_injective (n : Nat) : Function.Injective (digitStore n) := by
  intro j j' h
  apply Fin.eq_of_val_eq
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < n
  · have := congrFun h ⟨i, hi⟩
    simpa [digitStore] using this
  · have hle : n ≤ i := Nat.le_of_not_lt hi
    have hlt : j.val < 2 ^ i :=
      Nat.lt_of_lt_of_le j.is_lt (Nat.pow_le_pow_right (by decide) hle)
    have hlt' : j'.val < 2 ^ i :=
      Nat.lt_of_lt_of_le j'.is_lt (Nat.pow_le_pow_right (by decide) hle)
    rw [Nat.testBit_lt_two_pow hlt, Nat.testBit_lt_two_pow hlt']

/-- If `x ∈ l` and `x ≠ a` then `x ∈ l.erase a`. -/
theorem mem_erase_of_mem_of_ne {α : Type} [BEq α] [LawfulBEq α] {a x : α} :
    ∀ {l : List α}, x ∈ l → x ≠ a → x ∈ l.erase a
  | [], hx, _ => absurd hx (by simp)
  | b :: t, hx, hne => by
    rw [List.erase_cons]
    by_cases h : (b == a) = true
    · rw [if_pos h]
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact absurd (LawfulBEq.eq_of_beq h) hne
      · exact hx'
    · rw [if_neg h]
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem b (mem_erase_of_mem_of_ne hx' hne)

/-- A nodup list contained in another is no longer. -/
theorem nodup_length_le_of_subset {α : Type} [BEq α] [LawfulBEq α] {l1 l2 : List α}
    (h1 : l1.Nodup) (h2 : ∀ x, x ∈ l1 → x ∈ l2) : l1.length ≤ l2.length := by
  induction l1 generalizing l2 with
  | nil => exact Nat.zero_le _
  | cons a t ih =>
    rw [List.nodup_cons] at h1
    obtain ⟨ha, ht⟩ := h1
    have ha_mem : a ∈ l2 := h2 a List.mem_cons_self
    have hsub : ∀ x, x ∈ t → x ∈ l2.erase a := by
      intro x hx
      exact mem_erase_of_mem_of_ne (h2 x (List.mem_cons_of_mem a hx)) (fun h => ha (h ▸ hx))
    have hlen := ih ht hsub
    have hpos : 1 ≤ l2.length := Nat.succ_le_of_lt (List.length_pos_of_mem ha_mem)
    have herase := List.length_erase_of_mem ha_mem
    have hlen2 : (l2.erase a).length + 1 = l2.length := by
      rw [herase]
      exact Nat.sub_add_cancel hpos
    rw [List.length_cons]
    exact hlen2 ▸ Nat.succ_le_succ hlen

theorem succ_inj' {n : Nat} {i j : Fin n} (h : Fin.succ i = Fin.succ j) : i = j := by
  apply Fin.eq_of_val_eq
  have hv := congrArg Fin.val h
  simpa [Fin.val_succ] using hv

theorem nodup_finRange : ∀ n : Nat, (List.finRange n).Nodup
  | 0 => by rw [List.finRange_zero]; exact List.nodup_nil
  | n + 1 => by
    rw [List.finRange_succ, List.nodup_cons]
    constructor
    · intro h
      obtain ⟨s, _, hs⟩ := List.mem_map.mp h
      exact Fin.succ_ne_zero s hs
    · have hnd := nodup_finRange n
      exact List.Pairwise.map Fin.succ (fun _ _ hne heq => hne (succ_inj' heq))
        (show (List.finRange n).Pairwise (fun a b => a ≠ b) from hnd)

theorem nodup_map_of_injective {α β : Type} {f : α → β} {l : List α}
    (hl : l.Nodup) (hf : Function.Injective f) : (l.map f).Nodup :=
  List.Pairwise.map f (fun _ _ hne heq => hne (hf heq))
    (show l.Pairwise (fun a b => a ≠ b) from hl)

/-- Pigeonhole: an injection `Fin a → Fin b` forces `a ≤ b`. The proof counts the
    nodup image list against `finRange b`. -/
theorem fin_injective_le {a b : Nat} (f : Fin a → Fin b) (hf : Function.Injective f) :
    a ≤ b := by
  have h1 : ((List.finRange a).map f).Nodup :=
    nodup_map_of_injective (nodup_finRange a) hf
  have h2 : ∀ x, x ∈ (List.finRange a).map f → x ∈ List.finRange b := by
    intro x hx
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx
    exact List.mem_finRange (f i)
  have hlen := nodup_length_le_of_subset h1 h2
  rwa [List.length_map, List.length_finRange, List.length_finRange] at hlen

/-- **The bounded-state impossibility, needle-query family.** If `σ` answers every
    needle query exactly (two stores with one state read the same at every
    position) and the state is encoded in `m` values, then `2^n ≤ m`: the state
    must hold every position's value. -/
theorem bounded_state_exact_implies_card {State : Type} {n m : Nat}
    (σ : Store n → State) (encode : State → Fin m)
    (hencode : Function.Injective encode)
    (h : ∀ (S S' : Store n) (q : Fin n), σ S = σ S' → read n S q = read n S' q) :
    2 ^ n ≤ m := by
  have hσ : Function.Injective σ := by
    intro S S' hSS
    funext q
    have hq := h S S' q hSS
    rw [read_needle, read_needle] at hq
    by_cases hS : S q <;> by_cases hS' : S' q <;> simp [hS, hS'] at hq ⊢
  have hcomp : Function.Injective (fun j : Fin (2 ^ n) => encode (σ (digitStore n j))) :=
    hencode.comp (hσ.comp (digitStore_injective n))
  exact fin_injective_le _ hcomp

/-- The same statement with the state space literally `Fin m`, the cardinality-`m`
    state. -/
theorem bounded_state_exact_implies_card_fin {n m : Nat}
    (σ : Store n → Fin m)
    (h : ∀ (S S' : Store n) (q : Fin n), σ S = σ S' → read n S q = read n S' q) :
    2 ^ n ≤ m :=
  bounded_state_exact_implies_card σ id (fun _ _ h => h) h

/-- No state of fewer than `2^n` values answers every needle query exactly. -/
theorem not_exact_of_lt {n m : Nat} (hm : m < 2 ^ n) (σ : Store n → Fin m)
    (h : ∀ (S S' : Store n) (q : Fin n), σ S = σ S' → read n S q = read n S' q) :
    False :=
  absurd (bounded_state_exact_implies_card_fin σ h) (Nat.not_le_of_lt hm)

end BoundedState
end Model
end Nous
