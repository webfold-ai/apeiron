import TokenKn

open Aeneas Aeneas.Std Result ControlFlow apeiron_token

namespace Apeiron.TokenKn

/-- The bucket transition of one successor whose previous count is `old`. This is the arithmetic
`ContextStat::increment` is supposed to perform, independent of any integer width. -/
def histStep (n1 n2 n3 old : Nat) : Nat × Nat × Nat :=
  match old with
  | 0 => (n1 + 1, n2, n3)
  | 1 => (n1 - 1, n2 + 1, n3)
  | 2 => (n1, n2 - 1, n3 + 1)
  | _ => (n1, n2, n3)

@[simp] lemma histStep_zero (n1 n2 n3 : Nat) : histStep n1 n2 n3 0 = (n1 + 1, n2, n3) := rfl
@[simp] lemma histStep_one (n1 n2 n3 : Nat) : histStep n1 n2 n3 1 = (n1 - 1, n2 + 1, n3) := rfl
@[simp] lemma histStep_two (n1 n2 n3 : Nat) : histStep n1 n2 n3 2 = (n1, n2 - 1, n3 + 1) := rfl
lemma histStep_ge (n1 n2 n3 k : Nat) (h : 3 ≤ k) : histStep n1 n2 n3 k = (n1, n2, n3) := by
  unfold histStep
  split <;> first | rfl | omega

lemma uscalar_zero_val : (0#32#uscalar : U32).val = 0 := by decide
lemma uscalar_one_val : (1#32#uscalar : U32).val = 1 := by decide
lemma uscalar_two_val : (2#32#uscalar : U32).val = 2 := by decide

lemma u32_add_one_ok (a : U32) (h : a.val + 1 ≤ U32.max) :
    a + 1#u32 = ok (U32.ofNatCore (a.val + 1) (by scalar_tac)) := by
  show UScalar.add a 1#u32 = _
  simp only [UScalar.add]
  show UScalar.tryMk .U32 (a.val + 1) = _
  have hin : UScalar.inBounds .U32 (a.val + 1) := by
    scalar_tac
  have hck : UScalar.check_bounds .U32 (a.val + 1) = true :=
    (UScalar.check_bounds_eq_inBounds _ _).mpr hin
  simp only [UScalar.tryMk, UScalar.tryMkOpt]
  rw [dif_pos hck]
  simp only [Result.ofOption]
  rfl

lemma u32_checked_add_one_ok (a : U32) (h : a.val + 1 ≤ U32.max) :
    a.checked_add 1#u32 = some (U32.ofNatCore (a.val + 1) (by scalar_tac)) := by
  unfold U32.checked_add core.num.checked_add_UScalar
  rw [u32_add_one_ok a h]
  rfl

lemma u32_saturating_sub_one_val (a : U32) :
    (core.num.U32.saturating_sub a 1#u32).val = a.val - 1 := by
  unfold core.num.U32.saturating_sub UScalar.saturating_sub
  simp only [UScalar.val, BitVec.toNat_ofNat, UScalarTy.U32_numBits_eq]
  have h1 : (1#u32).bv.toNat = 1 := rfl
  rw [h1]
  rw [Nat.mod_eq_of_lt (by have := a.bv.isLt; omega)]
  omega

theorem increment_spec (st : token_kn.ContextStat) (count : Std.U32)
    (h1 : st.n1.val + 1 ≤ U32.max)
    (h2 : st.n2.val + 1 ≤ U32.max)
    (h3 : st.n3.val + 1 ≤ U32.max)
    (ht : st.total.val + 1 ≤ U32.max) :
    ∃ r : token_kn.ContextStat,
      token_kn.ContextStat.increment st count = ok (some r) ∧
      r.n1.val = (histStep st.n1.val st.n2.val st.n3.val count.val).1 ∧
      r.n2.val = (histStep st.n1.val st.n2.val st.n3.val count.val).2.1 ∧
      r.n3.val = (histStep st.n1.val st.n2.val st.n3.val count.val).2.2 ∧
      r.total.val = st.total.val + 1 := by
  unfold token_kn.ContextStat.increment
  split
  case h_1 =>
    rw [u32_add_one_ok st.n1 h1, u32_checked_add_one_ok st.total ht]
    simp only [bind_tc_ok, lift,
      core.option.Option.Insts.CoreOpsTry_traitTry.branch]
    refine ⟨{ n1 := U32.ofNatCore (st.n1.val + 1) (by scalar_tac)
              n2 := st.n2, n3 := st.n3
              total := U32.ofNatCore (st.total.val + 1) (by scalar_tac) },
            rfl, ?_, ?_, ?_, ?_⟩
    all_goals simp [U32.ofNatCore_val_eq, histStep, uscalar_zero_val]
  case h_2 =>
    rw [u32_checked_add_one_ok st.total ht, u32_add_one_ok st.n2 h2]
    simp only [bind_tc_ok, lift,
      core.option.Option.Insts.CoreOpsTry_traitTry.branch]
    refine ⟨{ n1 := core.num.U32.saturating_sub st.n1 1#u32
              n2 := U32.ofNatCore (st.n2.val + 1) (by scalar_tac)
              n3 := st.n3
              total := U32.ofNatCore (st.total.val + 1) (by scalar_tac) },
            rfl, ?_, ?_, ?_, ?_⟩
    · simp [u32_saturating_sub_one_val, histStep, uscalar_one_val]
    · simp [U32.ofNatCore_val_eq, histStep, uscalar_one_val]
    · simp [histStep, uscalar_one_val]
    · simp [U32.ofNatCore_val_eq]
  case h_3 =>
    rw [u32_checked_add_one_ok st.total ht, u32_add_one_ok st.n3 h3]
    simp only [bind_tc_ok, lift,
      core.option.Option.Insts.CoreOpsTry_traitTry.branch]
    refine ⟨{ n1 := st.n1
              n2 := core.num.U32.saturating_sub st.n2 1#u32
              n3 := U32.ofNatCore (st.n3.val + 1) (by scalar_tac)
              total := U32.ofNatCore (st.total.val + 1) (by scalar_tac) },
            rfl, ?_, ?_, ?_, ?_⟩
    · simp [histStep, uscalar_two_val]
    · simp [u32_saturating_sub_one_val, histStep, uscalar_two_val]
    · simp [U32.ofNatCore_val_eq, histStep, uscalar_two_val]
    · simp [U32.ofNatCore_val_eq]
  case h_4 =>
    rename_i _countv h0 h1' h2'
    rw [u32_checked_add_one_ok st.total ht]
    simp only [bind_tc_ok, lift,
      core.option.Option.Insts.CoreOpsTry_traitTry.branch]
    have h0v : count.val ≠ 0 := fun hc =>
      h0 (UScalar.eq_of_val_eq (by rw [uscalar_zero_val]; exact hc))
    have h1v : count.val ≠ 1 := fun hc =>
      h1' (UScalar.eq_of_val_eq (by rw [uscalar_one_val]; exact hc))
    have h2v : count.val ≠ 2 := fun hc =>
      h2' (UScalar.eq_of_val_eq (by rw [uscalar_two_val]; exact hc))
    have hge : 3 ≤ count.val := by
      have hb := UScalar.hBounds count
      simp only [UScalarTy.U32_numBits_eq] at hb
      omega
    refine ⟨{ n1 := st.n1, n2 := st.n2, n3 := st.n3
              total := U32.ofNatCore (st.total.val + 1) (by scalar_tac) },
            rfl, ?_, ?_, ?_, ?_⟩
    all_goals simp [U32.ofNatCore_val_eq, histStep_ge _ _ _ _ hge]

/-! ## The exact read's decision value -/

/-- The stored total at level `d`, or zero when the array has no such entry. -/
def statTotal (stat : Std.Array token_kn.ContextStat 8#usize) (d : Nat) : Nat :=
  match stat.val[d]? with
  | some s => s.total.val
  | none => 0

lemma statTotal_of_lt {stat : Std.Array token_kn.ContextStat 8#usize} {d : Nat} (h : d < 8) :
    statTotal stat d = (stat.val[d]'(by simpa [Array.property] using h)).total.val := by
  have hd : d < stat.val.length := by simpa [Array.property] using h
  simp [statTotal, List.getElem?_eq_getElem hd]

/-- The deepest level `≤ d` whose stored total reaches `minTotal`; `0` marks the fallback. -/
def deepest (total : Nat → Nat) (minTotal : Nat) : Nat → Nat
  | 0 => 0
  | d + 1 => if minTotal ≤ total (d + 1) then d + 1 else deepest total minTotal d

lemma deepest_le (total : Nat → Nat) (minTotal : Nat) (d : Nat) :
    deepest total minTotal d ≤ d := by
  induction d with
  | zero => simp [deepest]
  | succ d ih =>
      simp only [deepest]
      split <;> omega

lemma deepest_zero_or_found (total : Nat → Nat) (minTotal : Nat) (d : Nat) :
    deepest total minTotal d = 0 ∨ minTotal ≤ total (deepest total minTotal d) := by
  induction d with
  | zero => exact Or.inl rfl
  | succ d ih =>
      simp only [deepest]
      split
      · exact Or.inr ‹minTotal ≤ total (d + 1)›
      · exact ih

lemma deepest_above (total : Nat → Nat) (minTotal : Nat) (d : Nat) :
    ∀ e, deepest total minTotal d < e → e ≤ d → total e < minTotal := by
  induction d with
  | zero =>
      intro e h1 h2
      omega
  | succ d ih =>
      intro e h1 h2
      simp only [deepest] at h1
      split at h1
      · omega
      · rename_i hq
        by_cases he : e = d + 1
        · subst he
          exact not_le.mp hq
        · exact ih e h1 (by omega)

/-! ## The two branches of the extracted loop body -/

/-- One level of the exact row: the stored count for `token` at `depth`, with the level's total. -/
def readLevel (self : token_kn.TokenKn) (view : token_kn.KnView) (token : Std.U32)
    (depth : Std.Usize) : Result (ControlFlow Std.Usize (Std.U64 × Std.U64)) := do
  let stat ← Array.index_usize view.stat depth
  let key ← Array.index_usize view.keys depth
  let shard ← token_kn.shard_of key self.shard_mask
  let levels ← alloc.vec.Vec.index
    (core.slice.index.SliceIndexUsizeSlice (alloc.vec.Vec token_kn.Level)) self.shards shard
  let level ← alloc.vec.Vec.index
    (core.slice.index.SliceIndexUsizeSlice token_kn.Level) levels depth
  let ekey ← token_kn.entry_key key token self.keying
  let seen ← token_kn.table_get level.counts ekey
  ok (ControlFlow.done
    (core.convert.num.FromU64U32.from seen, core.convert.num.FromU64U32.from stat.total))

/-- The depth-zero fallback: the continuation unigram, else the raw unigram row. -/
def fallbackRead (self : token_kn.TokenKn) (token : Std.U32) :
    Result (ControlFlow Std.Usize (Std.U64 × Std.U64)) := do
  if self.cont_total > 0#u64
  then
    let i3 ← lift (UScalar.cast .Usize token)
    let i4 ← alloc.vec.Vec.index
      (core.slice.index.SliceIndexUsizeSlice Std.U32) self.cont i3
    let count ← lift (core.convert.num.FromU64U32.from i4)
    ok (ControlFlow.done (count, self.cont_total))
  else
    let v2 ← alloc.vec.Vec.index
      (core.slice.index.SliceIndexUsizeSlice (alloc.vec.Vec token_kn.Level)) self.shards 0#usize
    let unigram ← alloc.vec.Vec.index
      (core.slice.index.SliceIndexUsizeSlice token_kn.Level) v2 0#usize
    let r ← U64.Insts.CoreConvertTryFromI64TryFromIntError.try_from self.total
    let total1 ←
      match r with
      | core.result.Result.Ok total2 => ok total2
      | core.result.Result.Err _ => ok 0#u64
    let i3 ← lift (core.convert.num.FromU64U32.from token)
    let i4 ← token_kn.table_get unigram.counts i3
    let count ← lift (core.convert.num.FromU64U32.from i4)
    ok (ControlFlow.done (count, total1))

/-- The body at depth zero is the fallback. -/
lemma body_zero (self : token_kn.TokenKn) (view : token_kn.KnView) (token : Std.U32) :
    token_kn.TokenKn.read_exact_count_at_loop.body self.keying self.min_total self.shards
        self.shard_mask self.total self.cont self.cont_total view.stat view.keys token 0#usize
      = fallbackRead self token := by
  have h : ¬ (0#usize ≥ 1#usize) := by decide
  unfold token_kn.TokenKn.read_exact_count_at_loop.body fallbackRead
  rw [if_neg h]
  rfl

/-- At a level whose stored total reaches the cut, the body is the level read. -/
lemma body_found (self : token_kn.TokenKn) (view : token_kn.KnView) (token : Std.U32)
    (d : Std.Usize) (c t : Std.U64)
    (hd8 : d.val < 8)
    (h1 : 1 ≤ d.val)
    (hfound : self.min_total.val ≤ statTotal view.stat d.val)
    (hread : readLevel self view token d = ok (ControlFlow.done (c, t))) :
    token_kn.TokenKn.read_exact_count_at_loop.body self.keying self.min_total self.shards
        self.shard_mask self.total self.cont self.cont_total view.stat view.keys token d
      = ok (ControlFlow.done (c, t)) := by
  obtain ⟨stat, hstat, hstatv⟩ :=
    WP.spec_imp_exists (Array.index_usize_spec view.stat d (by simpa using hd8))
  have hcond : stat.total ≥ self.min_total := by
    rw [ge_iff_le, UScalar.le_equiv]
    rw [hstatv]
    simpa [statTotal_of_lt hd8] using hfound
  have hge1 : d ≥ 1#usize := by
    rw [ge_iff_le, UScalar.le_equiv]
    simpa using h1
  unfold readLevel at hread
  unfold token_kn.TokenKn.read_exact_count_at_loop.body
  simp only [hge1, if_true, hstat, bind_tc_ok, lift]
  simp only [hcond, if_true]
  rw [hstat] at hread
  simp only [bind_tc_ok] at hread
  exact hread

/-- At a level below the cut, the body steps down one level. -/
lemma body_cont (self : token_kn.TokenKn) (view : token_kn.KnView) (token : Std.U32)
    (d d' : Std.Usize)
    (hd8 : d.val < 8)
    (h1 : 1 ≤ d.val)
    (hbelow : statTotal view.stat d.val < self.min_total.val)
    (hsub : d - 1#usize = ok d') :
    token_kn.TokenKn.read_exact_count_at_loop.body self.keying self.min_total self.shards
        self.shard_mask self.total self.cont self.cont_total view.stat view.keys token d
      = ok (ControlFlow.cont d') := by
  obtain ⟨stat, hstat, hstatv⟩ :=
    WP.spec_imp_exists (Array.index_usize_spec view.stat d (by simpa using hd8))
  have hcond : ¬ stat.total ≥ self.min_total := by
    rw [ge_iff_le, UScalar.le_equiv, hstatv]
    simpa [statTotal_of_lt hd8] using hbelow
  have hge1 : d ≥ 1#usize := by
    rw [ge_iff_le, UScalar.le_equiv]
    simpa using h1
  unfold token_kn.TokenKn.read_exact_count_at_loop.body
  simp only [hge1, if_true, hstat, bind_tc_ok]
  simp only [hcond, if_false]
  simp only [hsub, bind_tc_ok]

/-! ## The downward scan -/

/-- A downward scan from `start` returns the pair at `dStar`, the deepest level at which
`totalAt` reaches `minTotal`, or the fallback when `dStar = 0`. -/
theorem exactScan_spec
    (body : Std.Usize → Result (ControlFlow Std.Usize (Std.U64 × Std.U64)))
    (totalAt : Nat → Nat) (minTotal d0 dStar : Nat) (c t : Std.U64)
    (start : Std.Usize) (hstart : start.val = d0)
    (hstar : dStar ≤ d0)
    (habove : ∀ e, dStar < e → e ≤ d0 → totalAt e < minTotal)
    (hdone : ∀ d : Std.Usize, d.val = dStar → body d = ok (ControlFlow.done (c, t)))
    (hcont : ∀ (d d' : Std.Usize), 1 ≤ d.val → d.val ≤ d0 → totalAt d.val < minTotal →
      d - 1#usize = ok d' → body d = ok (ControlFlow.cont d')) :
    loop body start ⦃ fun p => p = (c, t) ⦄ := by
  apply loop.spec_decr_nat (measure := fun d => d.val)
    (inv := fun d => dStar ≤ d.val ∧ d.val ≤ d0 ∧
      ∀ e, d.val < e → e ≤ d0 → totalAt e < minTotal)
  · intro d ⟨hge, hle, habv⟩
    by_cases h0 : d.val = 0
    · rw [hdone d (by omega)]
      simp only [WP.spec_ok]
    · have h1 : 1 ≤ d.val := by omega
      by_cases hd : d.val = dStar
      · rw [hdone d hd]
        simp only [WP.spec_ok]
      · have hdlt : dStar < d.val := by omega
        have hlt : totalAt d.val < minTotal := habove d.val hdlt hle
        obtain ⟨d', hsub, hd'v, _⟩ :=
          WP.spec_imp_exists (UScalar.sub_spec (x := d) (y := 1#usize) h1)
        have hd'v' : d'.val = d.val - 1 := by simpa using hd'v
        rw [hcont d d' h1 hle hlt hsub]
        simp only [WP.spec_ok]
        refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
        · rw [hd'v']
          exact Nat.le_sub_one_of_lt hdlt
        · rw [hd'v']
          exact le_trans (Nat.sub_le d.val 1) hle
        · intro e he1 he2
          rw [hd'v'] at he1
          by_cases he : e = d.val
          · subst he; exact hlt
          · exact habv e (by omega) he2
        · rw [hd'v']
          exact Nat.sub_one_lt (by omega)
  · refine ⟨?_, ?_, ?_⟩
    · rw [hstart]; exact hstar
    · rw [hstart]
    · intro e h1 h2
      omega

/-! ## The wrapper -/

/-- A token outside the vocabulary has no exact row: the extracted read returns `none`. -/
theorem read_exact_count_at_oov
    (self : token_kn.TokenKn) (view : token_kn.KnView) (token : Std.U32)
    (cap : Std.Usize) (hvocab : self.vocab.val ≤ token.val) :
    token_kn.TokenKn.read_exact_count_at self view token cap = ok none := by
  have hge : token ≥ self.vocab := by
    rw [ge_iff_le, UScalar.le_equiv]
    exact hvocab
  unfold token_kn.TokenKn.read_exact_count_at
  rw [if_pos hge]

/-- The exact read: for a token in the vocabulary, the deepest level at or below the cap whose
stored total reaches `min_total`, else the depth-zero fallback. The hash probe is the `readLevel`
hypothesis; the fallback is `fallbackRead`. -/
theorem read_exact_count_at_spec
    (self : token_kn.TokenKn) (view : token_kn.KnView) (token : Std.U32) (cap : Std.Usize)
    (c t : Std.U64)
    (hvocab : token.val < self.vocab.val)
    (hdepth : view.depth_max.val < 8)
    (hread : 1 ≤ deepest (statTotal view.stat) self.min_total.val
        (Nat.min view.depth_max.val cap.val) →
        ∀ d : Std.Usize, d.val = deepest (statTotal view.stat) self.min_total.val
          (Nat.min view.depth_max.val cap.val) →
        readLevel self view token d = ok (ControlFlow.done (c, t)))
    (hfall : deepest (statTotal view.stat) self.min_total.val
        (Nat.min view.depth_max.val cap.val) = 0 →
        fallbackRead self token = ok (ControlFlow.done (c, t))) :
    token_kn.TokenKn.read_exact_count_at self view token cap = ok (some (c, t)) := by
  let d0 := Nat.min view.depth_max.val cap.val
  let dStar := deepest (statTotal view.stat) self.min_total.val d0
  have hlt : ¬ (token ≥ self.vocab) := by
    rw [ge_iff_le, UScalar.le_equiv]
    exact Nat.not_le.mpr hvocab
  unfold token_kn.TokenKn.read_exact_count_at
  rw [if_neg hlt]
  obtain ⟨depth, hmin, hminv⟩ :=
    WP.spec_imp_exists (core.cmp.Ord.min.trait_default_Usize.spec view.depth_max cap)
  rw [hmin]
  simp only [bind_tc_ok]
  have hd0 : depth.val = d0 := by
    rw [hminv, core.cmp.impls.OrdUsize.min_val]
  have hmin8 : d0 < 8 := lt_of_le_of_lt (Nat.min_le_left _ _) hdepth
  have hscan : loop (fun d => token_kn.TokenKn.read_exact_count_at_loop.body self.keying
      self.min_total self.shards self.shard_mask self.total self.cont self.cont_total
      view.stat view.keys token d) depth ⦃ fun p => p = (c, t) ⦄ := by
    refine exactScan_spec _ (statTotal view.stat) self.min_total.val d0 dStar c t depth
      hd0 (deepest_le _ _ _) (deepest_above _ _ _) ?_ ?_
    · intro d hd
      by_cases h0 : dStar = 0
      · have hdz : d.val = 0 := by omega
        have heq : d = 0#usize := UScalar.eq_of_val_eq (by simpa using hdz)
        rw [heq]
        change token_kn.TokenKn.read_exact_count_at_loop.body self.keying self.min_total
          self.shards self.shard_mask self.total self.cont self.cont_total
          view.stat view.keys token 0#usize = ok (ControlFlow.done (c, t))
        rw [body_zero self view token]
        exact hfall h0
      · have hdStar1 : 1 ≤ dStar := Nat.pos_of_ne_zero h0
        have hd1 : 1 ≤ d.val := by omega
        have hdv8 : d.val < 8 := by
          rw [hd]
          exact lt_of_le_of_lt (deepest_le _ _ _) hmin8
        have hfound : self.min_total.val ≤ statTotal view.stat d.val := by
          rw [hd]
          rcases deepest_zero_or_found (statTotal view.stat) self.min_total.val d0 with h | h
          · exact absurd h h0
          · exact h
        change token_kn.TokenKn.read_exact_count_at_loop.body self.keying self.min_total
          self.shards self.shard_mask self.total self.cont self.cont_total
          view.stat view.keys token d = ok (ControlFlow.done (c, t))
        rw [body_found self view token d c t hdv8 hd1 hfound (hread (by exact hdStar1) d hd)]
    · intro d d' h1 hle hlt hsub
      have hdv8 : d.val < 8 := lt_of_le_of_lt hle hmin8
      change token_kn.TokenKn.read_exact_count_at_loop.body self.keying self.min_total
        self.shards self.shard_mask self.total self.cont self.cont_total
        view.stat view.keys token d = ok (ControlFlow.cont d')
      exact body_cont self view token d d' hdv8 h1 hlt hsub
  obtain ⟨p, hp, hpv⟩ := WP.spec_imp_exists hscan
  unfold token_kn.TokenKn.read_exact_count_at_loop
  rw [hp]
  simp only [hpv, bind_tc_ok]
  rfl

end Apeiron.TokenKn
