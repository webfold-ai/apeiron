import Init

/- The semantic contract for SemiJoinIndex. These are mathematical models.
   No theorem here assumes the Rust builder or its allocation succeeds. -/
namespace Apeiron.SemiJoin

/-- The capacity boundary for a prospective primary insertion. -/
theorem fits (live slots : Nat) :
    ¬ ((live + 1) * 8 > slots * 7) ↔ live + 1 ≤ (slots * 7) / 8 := by
  omega

/-- The range arm rejects probes below the start even with wrapping subtraction.
    The end is exclusive and can be exactly 2^64. -/
theorem run (k first : UInt64) (n : Nat) (bound : first.toNat + n ≤ 2^64) :
    (k - first).toNat < n ↔ first.toNat ≤ k.toNat ∧ k.toNat < first.toNat + n := by
  have hk := k.toNat_lt
  have hf := first.toNat_lt
  rw [UInt64.toNat_sub]
  by_cases h : k.toNat < first.toNat
  · rw [Nat.mod_eq_of_lt (by omega)]
    omega
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    omega

/-- Membership in a successfully validated sequence of offsets. -/
theorem run_mem (k first : UInt64) (keys : List UInt64)
    (bound : first.toNat + keys.length ≤ 2^64)
    (checked : ∀ i (h : i < keys.length), keys[i].toNat = first.toNat + i) :
    (k - first).toNat < keys.length ↔ k ∈ keys := by
  rw [run k first _ bound, List.mem_iff_getElem]
  constructor
  · intro h
    have hi : k.toNat - first.toNat < keys.length := by omega
    refine ⟨_, hi, ?_⟩
    have := checked _ hi
    apply UInt64.toNat_inj.mp
    omega
  · rintro ⟨i, hi, eq⟩
    have := checked i hi
    have := congrArg UInt64.toNat eq
    omega

/-- The bits of one word, independent of traversal order and duplicate writes. -/
def word (lo : UInt64) (j : Nat) : List UInt64 → Nat
  | [] => 0
  | x :: xs =>
    let d := (x - lo).toNat
    if d / 64 = j then (2 ^ (d % 64)) ||| word lo j xs else word lo j xs

theorem word_mem (k lo : UInt64) (keys : List UInt64) :
    (word lo ((k - lo).toNat / 64) keys).testBit ((k - lo).toNat % 64) = true ↔
      k ∈ keys := by
  induction keys with
  | nil => simp [word]
  | cons a xs ih =>
    rw [List.mem_cons, word]
    split
    · rw [Nat.testBit_or, Nat.testBit_two_pow, Bool.or_eq_true, decide_eq_true_eq, ih]
      have h : (a - lo).toNat % 64 = (k - lo).toNat % 64 ↔ k = a := by
        constructor
        · intro hmod
          have heq : k - lo = a - lo := by apply UInt64.toNat_inj.mp; omega
          exact (UInt64.sub_left_inj lo).mp heq
        · rintro rfl
          rfl
      rw [h]
    · rw [ih]
      have : k ≠ a := by intro heq; subst k; contradiction
      simp [this]

/-- A min/max scan bounds every index and the word count fits the input budget. -/
theorem packed (lo hi x : UInt64) (n : Nat)
    (lower : lo.toNat ≤ x.toNat) (upper : x.toNat ≤ hi.toNat)
    (admit : (hi - lo).toNat / 64 < n) :
    (x - lo).toNat / 64 < (hi - lo).toNat / 64 + 1 ∧
    (hi - lo).toNat / 64 + 1 ≤ n := by
  have diff (a : UInt64) (h : lo.toNat ≤ a.toNat) :
      (a - lo).toNat = a.toNat - lo.toNat := by
    have := a.toNat_lt
    have := lo.toNat_lt
    rw [UInt64.toNat_sub, Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    omega
  rw [diff hi (by omega)] at admit ⊢
  rw [diff x lower]
  omega

/-- A bounds check may reject before reading any word. -/
theorem bitmap (k lo : UInt64) (keys : List UInt64) (size : Nat)
    (packed : ∀ x ∈ keys, (x - lo).toNat / 64 < size) :
    ((k - lo).toNat / 64 < size ∧
      (word lo ((k - lo).toNat / 64) keys).testBit ((k - lo).toNat % 64) = true) ↔
    k ∈ keys := by
  rw [word_mem]
  exact ⟨And.right, fun h => ⟨packed k h, h⟩⟩

/-- An exact insertion of unit values has set semantics. -/
theorem sparse (k : UInt64) (keys : List UInt64) :
    (keys.foldr (fun x old => if k = x then some () else old) none).isSome = true ↔
      k ∈ keys := by
  induction keys with
  | nil => simp
  | cons x xs ih =>
    by_cases h : k = x <;> simp [h, ih]

/-- Count each matching probe once, regardless of build multiplicity. -/
theorem count (keys probes : List UInt64) (hit : UInt64 → Bool)
    (exactHit : ∀ k, hit k = true ↔ k ∈ keys) :
    probes.countP hit = (probes.filter fun k => decide (k ∈ keys)).length := by
  rw [← List.countP_eq_length_filter]
  exact List.countP_congr fun k _ => by simp [exactHit]

end Apeiron.SemiJoin
