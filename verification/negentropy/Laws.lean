namespace reconcile_word
theorem addExact (a b : Std.U8) (c : Bool) :
    reconcile_word.add_byte a b c ⦃ v =>
      (v.1.val : Int) + (if v.2 then 256 else 0) =
      (a.val : Int) + b.val + (if c then 1 else 0) ⦄ := by
  unfold reconcile_word.add_byte
  cases c <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_tc_ok] <;>
    step* <;> simp_all <;> (try split_ifs) <;> scalar_tac

theorem subExact (a b : Std.U8) (c : Bool) :
    reconcile_word.sub_byte a b c ⦃ v =>
      (v.1.val : Int) - (if v.2 then 256 else 0) =
      (a.val : Int) - b.val - (if c then 1 else 0) ⦄ := by
  unfold reconcile_word.sub_byte
  cases c <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_tc_ok] <;>
    step* <;> simp_all <;> (try split_ifs) <;> scalar_tac

#print axioms addExact
#print axioms subExact
end reconcile_word
