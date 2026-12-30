
theorem run_exact (k first n : UInt64) (bound : first.toNat + n.toNat ≤ 2^64) :
    join_kernel.in_run k first n = true ↔
      first.toNat ≤ k.toNat ∧ k.toNat < first.toNat + n.toNat := by
  change decide (k - first < n) = true ↔ _
  rw [decide_eq_true_eq]
  exact Apeiron.SemiJoin.run k first n.toNat bound

theorem word_exact (k first : UInt64) :
    (join_kernel.word_index k first : UInt64).toNat = (k - first).toNat / 64 := by
  change ((k - first) / 64).toNat = _
  rw [UInt64.toNat_div]
  rfl

#print axioms run_exact
#print axioms word_exact
end NativeCheck
