/-
Refinement of the extracted MoE planner format choice and route tally (epic `ten-roots`).

The Rust bodies are `src/engine/ops/planner.rs`. `planner.choose_format`
(`src/engine/ops/planner.rs:127-152`) scans the format table once for the first admissible index
of least bytes — `err[j] <= bound` admits `j`, a strictly smaller `bytes[j]` takes over, equal
bytes keep the earlier index — and refuses `EmptyTable`, `LengthMismatch` (checked after the
empty table) and `NoAdmissibleFormat`. `planner.tally_routes`
(`src/engine/ops/planner.rs:361-387`) zeroes one `u64` counter per expert and adds one per
selection, stopping at the first refusal: `IndexOutOfRange` at the least out-of-range selection,
or `Overflow` when a count would leave `u64`.

## Landed here

* `word_choose_format_empty`, `word_choose_format_len`, `word_choose_format_no_admissible`:
  the three refusal arms as exact equalities, at the error variant and argument order the
  extracted body produces.
* `word_choose_format_ok`: on a non-empty table of equal lengths with some admissible entry, the
  result is `Ok m` with `m` a valid index, `err[m] <= bound` (law C1), `bytes[m] <= bytes[j]` for
  every admissible `j`, and `bytes[j] > bytes[m]` for every admissible `j < m`, so equal bytes go
  to the lower index (law C2).
* `word_tally_routes_ok`: with every selection in range, the result is `Ok counts` with
  `counts.len == n_experts` and `counts[e]` the exact number of selections equal to `e` (law T1).
* `word_tally_routes_refuse`: when `i` is the least selection at or past `n_experts`, the result
  is `Err (IndexOutOfRange sel[i] n_experts)` (law T2). No overflow can fire on this path: every
  increment happens at a position below the first refusal, so each counter stays below `2^64-1`.

The pure bridges are `cfScan`, the `(best, bytes of best)` scan of `choose_format`, and
`tallyCount`, the count of selections equal to `e` below a position.

## Trust boundary

Reaches the extracted `planner.choose_format(.loop.body)`, `planner.tally_routes(.loop.body)` and
the wrappers `word_choose_format`, `word_tally_routes` of `proof/Wave1TenRoots.lean`. Does not
cover rustc/LLVM codegen, the kernel ABI, GPU/SPIR-V, `plan_tiers` (laws P1 to P4 are open; its `first_fit` body is in the module
since the kernel loop was reshaped), nor the count-range arm T3: no equality here pins
`Overflow`, which needs `2^64` selections of one expert.
-/
import Wave1TenRoots

namespace apeiron_word

open Aeneas Aeneas.Std Result

set_option maxHeartbeats 1000000

private theorem usize_zero_val : (0#usize).val = 0 := by decide

private theorem u64_zero_val : (0#u64).val = 0 := by decide

private theorem u64_one_val : (1#u64).val = 1 := by decide

private theorem u32_cast_usize_val (u : U32) :
    (UScalar.cast UScalarTy.Usize u).val = u.val := by
  have hb : u.val < 2^32 := by simpa using u.hBounds
  rw [UScalar.cast_val_eq, UScalarTy.Usize_numBits_eq]
  rcases System.Platform.numBits_eq with h | h
  · rw [h]; exact Nat.mod_eq_of_lt hb
  · rw [h]; exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hb (by norm_num))

/-! ## 1. The pure admissible-minimum scan -/

/-- The pure scan of `choose_format` after `j` steps: the best index so far (the sentinel `S` when
no admissible index has been seen) with its byte size. An admissible `j` replaces the sentinel or
a best of more bytes; equal bytes keep the earlier index, so the winner is the first admissible
index of least bytes. -/
def cfScan (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S : ℕ) : ℕ → ℕ × ℕ
  | 0 => (S, 0)
  | (j+1) =>
    if errval j ≤ b then
      if (cfScan errval bytv b S j).1 = S then (j, bytv j)
      else if bytv j < (cfScan errval bytv b S j).2 then (j, bytv j)
      else cfScan errval bytv b S j
    else cfScan errval bytv b S j

theorem cfScan_succ_inadm (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S j : ℕ)
    (h : ¬ errval j ≤ b) :
    cfScan errval bytv b S (j+1) = cfScan errval bytv b S j := by
  rw [cfScan, if_neg h]

theorem cfScan_succ_none (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S j : ℕ)
    (hadm : errval j ≤ b) (hprev : (cfScan errval bytv b S j).1 = S) :
    cfScan errval bytv b S (j+1) = (j, bytv j) := by
  rw [cfScan, if_pos hadm, if_pos hprev]

theorem cfScan_succ_less (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S j : ℕ)
    (hadm : errval j ≤ b) (hprev : (cfScan errval bytv b S j).1 ≠ S)
    (hlt : bytv j < (cfScan errval bytv b S j).2) :
    cfScan errval bytv b S (j+1) = (j, bytv j) := by
  rw [cfScan, if_pos hadm, if_neg hprev, if_pos hlt]

theorem cfScan_succ_keep (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S j : ℕ)
    (hadm : errval j ≤ b) (hprev : (cfScan errval bytv b S j).1 ≠ S)
    (hlt : ¬ bytv j < (cfScan errval bytv b S j).2) :
    cfScan errval bytv b S (j+1) = cfScan errval bytv b S j := by
  rw [cfScan, if_pos hadm, if_neg hprev, if_neg hlt]

theorem cfScan_zero (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S : ℕ) :
    cfScan errval bytv b S 0 = (S, 0) := rfl

theorem cfScan_fst_le (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S : ℕ) :
    ∀ j, j ≤ S → (cfScan errval bytv b S j).1 ≤ S := by
  intro j
  induction j with
  | zero => intro _; simp [cfScan]
  | succ j ih =>
    intro hj
    have hj' : j ≤ S := by omega
    by_cases hadm : errval j ≤ b
    · rw [cfScan, if_pos hadm]
      by_cases hprev : (cfScan errval bytv b S j).1 = S
      · rw [if_pos hprev]; omega
      · by_cases hless : bytv j < (cfScan errval bytv b S j).2
        · rw [if_neg hprev, if_pos hless]; omega
        · rw [if_neg hprev, if_neg hless]; exact ih hj'
    · rw [cfScan, if_neg hadm]; exact ih hj'

/-- The scan carries the sentinel exactly while no admissible index lies below `j`. -/
theorem cfScan_fst_eq_S (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S : ℕ) :
    ∀ j, j ≤ S → ((cfScan errval bytv b S j).1 = S ↔ ∀ i < j, ¬ errval i ≤ b) := by
  intro j
  induction j with
  | zero => intro _; simp [cfScan]
  | succ j ih =>
    intro hj
    have hj' : j ≤ S := by omega
    have hjS : j < S := by omega
    by_cases hadm : errval j ≤ b
    · rw [cfScan, if_pos hadm]
      by_cases hprev : (cfScan errval bytv b S j).1 = S
      · rw [if_pos hprev]
        constructor
        · intro h; simp at h; omega
        · intro h; exact absurd hadm (h j (by omega))
      · by_cases hless : bytv j < (cfScan errval bytv b S j).2
        · rw [if_neg hprev, if_pos hless]
          constructor
          · intro h; simp at h; omega
          · intro h; exact absurd hadm (h j (by omega))
        · rw [if_neg hprev, if_neg hless, ih hj']
          constructor
          · intro hall; exact absurd ((ih hj').mpr hall) hprev
          · intro hall; exact absurd hadm (hall j (by omega))
    · rw [cfScan, if_neg hadm, ih hj']
      constructor
      · intro hall i hi
        by_cases hij : i < j
        · exact hall i hij
        · have hij' : i = j := by omega
          rw [hij']; exact hadm
      · intro hall i hi
        by_cases hij : i < j
        · exact hall i (by omega)
        · have hij' : i = j := by omega
          rw [hij']; exact hadm

theorem cfScan_fst_lt (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S : ℕ) :
    ∀ j, j ≤ S → (∃ i < j, errval i ≤ b) → (cfScan errval bytv b S j).1 < S := by
  intro j hj hex
  by_contra hc
  obtain ⟨i, hi, hadm⟩ := hex
  have hle := cfScan_fst_le errval bytv b S j hj
  have hEqS : (cfScan errval bytv b S j).1 = S := by omega
  have hEq := (cfScan_fst_eq_S errval bytv b S j hj).mp hEqS
  exact absurd hadm (hEq i hi)

/-- The full law-C shape of a finished scan: the winner lies below `j`, is admissible, has its
byte size carried in the scan, dominates every admissible index below `j`, and no admissible
index below the winner ties it. -/
theorem cfScan_props (errval : ℕ → ℤ) (bytv : ℕ → ℕ) (b : ℤ) (S : ℕ) :
    ∀ j, j ≤ S → (cfScan errval bytv b S j).1 < S →
      (cfScan errval bytv b S j).1 < j ∧
      errval (cfScan errval bytv b S j).1 ≤ b ∧
      (cfScan errval bytv b S j).2 = bytv (cfScan errval bytv b S j).1 ∧
      (∀ i < j, errval i ≤ b → bytv (cfScan errval bytv b S j).1 ≤ bytv i) ∧
      (∀ i < (cfScan errval bytv b S j).1, errval i ≤ b →
        bytv i > bytv (cfScan errval bytv b S j).1) := by
  intro j
  induction j with
  | zero => intro _ h; simp [cfScan] at h
  | succ j ih =>
    intro hj hlt
    have hj' : j ≤ S := by omega
    by_cases hadm : errval j ≤ b
    · by_cases hprev : (cfScan errval bytv b S j).1 = S
      · have hscan1 : cfScan errval bytv b S (j+1) = (j, bytv j) :=
          cfScan_succ_none errval bytv b S j hadm hprev
        rw [hscan1] at hlt ⊢
        refine ⟨Nat.lt_succ_self j, hadm, rfl, ?_, ?_⟩
        · intro i hi hiadm
          rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hj2 | hj2
          · exact absurd hiadm ((cfScan_fst_eq_S errval bytv b S j hj').mp hprev i hj2)
          · rw [hj2]
        · intro i hi hiadm
          exact absurd hiadm ((cfScan_fst_eq_S errval bytv b S j hj').mp hprev i hi)
      · have hprevF : (cfScan errval bytv b S j).1 < S := by
          have := cfScan_fst_le errval bytv b S j hj'; omega
        obtain ⟨plt, padm, psnd, pmin, ptie⟩ := ih hj' hprevF
        by_cases hless : bytv j < (cfScan errval bytv b S j).2
        · have hscan1 : cfScan errval bytv b S (j+1) = (j, bytv j) :=
            cfScan_succ_less errval bytv b S j hadm hprev hless
          rw [hscan1] at hlt ⊢
          refine ⟨Nat.lt_succ_self j, hadm, rfl, ?_, ?_⟩
          · intro i hi hiadm
            rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hj2 | hj2
            · have hpmin := pmin i hj2 hiadm
              have hpsnd := psnd
              have hproj : bytv (j, bytv j).1 = bytv j := rfl
              omega
            · rw [hj2]
          · intro i hi hiadm
            rcases Nat.lt_or_ge i (cfScan errval bytv b S j).1 with hj2 | hj2
            · have hptie := ptie i hj2 hiadm
              have hpsnd := psnd
              have hproj : bytv (j, bytv j).1 = bytv j := rfl
              omega
            · have hpmin := pmin i hi hiadm
              have hpsnd := psnd
              have hproj : bytv (j, bytv j).1 = bytv j := rfl
              omega
        · have hscan1 : cfScan errval bytv b S (j+1) = cfScan errval bytv b S j :=
            cfScan_succ_keep errval bytv b S j hadm hprev hless
          rw [hscan1] at hlt ⊢
          refine ⟨Nat.lt_succ_of_lt plt, padm, psnd, ?_, ptie⟩
          · intro i hi hiadm
            rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hj2 | hj2
            · exact pmin i hj2 hiadm
            · rw [hj2]
              have hpsnd := psnd
              have hnlt := hless
              omega
    · rw [cfScan, if_neg hadm] at hlt ⊢
      have hprevF : (cfScan errval bytv b S j).1 < S := by
        have := cfScan_fst_le errval bytv b S j hj'; omega
      obtain ⟨plt, padm, psnd, pmin, ptie⟩ := ih hj' hprevF
      refine ⟨Nat.lt_succ_of_lt plt, padm, psnd, ?_, ptie⟩
      intro i hi hiadm
      rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hj2 | hj2
      · exact pmin i hj2 hiadm
      · rw [hj2] at hiadm
        exact absurd hiadm hadm

/-! ## 2. The `choose_format` loop -/

/-- The loop invariant of `choose_format`: `j` is past the scanned prefix, `best` stays below the
table length, and the running pair is the pure scan of the prefix. -/
def cfLoopInv (err : Slice I64) (bytes : Slice U64) (bound : I64) (n : Usize)
    (best : Usize) (best_bytes : U64) (j : Usize) : Prop :=
  j.val ≤ n.val ∧ best.val ≤ n.val ∧
  ((best.val, best_bytes.val) =
    cfScan (fun i => (err.val.getD i 0#i64).val) (fun i => (bytes.val.getD i 0#u64).val)
      bound.val n.val j.val)

theorem choose_format_loop_body_step (err : Slice I64) (bytes : Slice U64) (bound : I64)
    (n : Usize) (hn : n.val = err.val.length) (hblen : bytes.val.length = err.val.length)
    (best : Usize) (best_bytes : U64) (j : Usize)
    (hjn : j.val < n.val) (hinv : cfLoopInv err bytes bound n best best_bytes j) :
    WP.spec (planner.choose_format_loop.body err bytes bound n best best_bytes j)
      (fun cf => ∃ best2 : Usize, ∃ best_bytes2 : U64, ∃ j2 : Usize,
        cf = ControlFlow.cont (best2, best_bytes2, j2) ∧
        cfLoopInv err bytes bound n best2 best_bytes2 j2 ∧ j2.val = j.val + 1) := by
  obtain ⟨hjle, hble, hscan⟩ := hinv
  have hb1 : best.val = (cfScan (fun i => (err.val.getD i 0#i64).val)
      (fun i => (bytes.val.getD i 0#u64).val) bound.val n.val j.val).1 := (Prod.ext_iff.mp hscan).1
  have hb2 : best_bytes.val = (cfScan (fun i => (err.val.getD i 0#i64).val)
      (fun i => (bytes.val.getD i 0#u64).val) bound.val n.val j.val).2 := (Prod.ext_iff.mp hscan).2
  have hjk : j.val < err.val.length := by rw [← hn]; exact hjn
  have hjkb : j.val < bytes.val.length := by rw [hblen, ← hn]; exact hjn
  have hjlt : j < n := (UScalar.lt_equiv j n).2 hjn
  have hidxe : Slice.index_usize err j = ok (err.val.getD j.val 0#i64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hjk, List.getD_eq_getElem _ _ hjk]
  have hidxb : Slice.index_usize bytes j = ok (bytes.val.getD j.val 0#u64) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hjkb, List.getD_eq_getElem _ _ hjkb]
  have h1 : (1#usize).val = 1 := by decide
  have hjmax : j.val + (1#usize).val ≤ Usize.max := by
    rw [h1]
    have hnm : n.val ≤ Usize.max := by rw [hn]; exact Slice.property err
    omega
  obtain ⟨j2, haddj, hj2⟩ := WP.spec_imp_exists (Usize.add_spec (x := j) (y := 1#usize) hjmax)
  have hj2' : j2.val = j.val + 1 := by rw [hj2, h1]
  rw [WP.spec_equiv_exists]
  by_cases hadm : (err.val.getD j.val 0#i64).val ≤ bound.val
  · have hle : err.val.getD j.val 0#i64 ≤ bound := (IScalar.le_equiv _ _).mpr hadm
    by_cases hbn : best = n
    · have hbnv : best.val = n.val := by rw [hbn]
      have hSval : (cfScan (fun i => (err.val.getD i 0#i64).val)
          (fun i => (bytes.val.getD i 0#u64).val) bound.val n.val j.val).1 = n.val := by
        rw [← hb1]; exact hbnv
      refine ⟨ControlFlow.cont (j, bytes.val.getD j.val 0#u64, j2), ?_, j,
        bytes.val.getD j.val 0#u64, j2, rfl, ?_, hj2'⟩
      · rw [planner.choose_format_loop.body, if_pos hjlt]
        simp only [hidxe, bind_tc_ok, if_pos hle, if_pos hbn, hidxb, haddj]
        rfl
      · refine ⟨by omega, by omega, ?_⟩
        rw [hj2', cfScan_succ_none _ _ _ _ _ hadm hSval]
    · by_cases hlt : (bytes.val.getD j.val 0#u64).val < best_bytes.val
      · have hbne : ¬ (best = n) := hbn
        have hne : best.val ≠ n.val := by
          intro hc; exact hbn (UScalar.eq_of_val_eq hc)
        have hltS : bytes.val.getD j.val 0#u64 < best_bytes := (UScalar.lt_equiv _ _).mpr hlt
        have hneS : (cfScan (fun i => (err.val.getD i 0#i64).val)
            (fun i => (bytes.val.getD i 0#u64).val) bound.val n.val j.val).1 ≠ n.val := by
          rw [← hb1]; exact hne
        have hlt' : (bytes.val.getD j.val 0#u64).val <
            (cfScan (fun i => (err.val.getD i 0#i64).val)
              (fun i => (bytes.val.getD i 0#u64).val) bound.val n.val j.val).2 := by
          rw [← hb2]; exact hlt
        refine ⟨ControlFlow.cont (j, bytes.val.getD j.val 0#u64, j2), ?_, j,
          bytes.val.getD j.val 0#u64, j2, rfl, ?_, hj2'⟩
        · rw [planner.choose_format_loop.body, if_pos hjlt]
          simp only [hidxe, bind_tc_ok, if_pos hle, if_neg hbne, hidxb, if_pos hltS, haddj]
          rfl
        · refine ⟨by omega, by omega, ?_⟩
          rw [hj2', cfScan_succ_less _ _ _ _ _ hadm hneS hlt']
      · have hbne : ¬ (best = n) := hbn
        have hne : best.val ≠ n.val := by
          intro hc; exact hbn (UScalar.eq_of_val_eq hc)
        have hltN : ¬ (bytes.val.getD j.val 0#u64 < best_bytes) :=
          (UScalar.lt_equiv _ _).not.mpr hlt
        have hneS : (cfScan (fun i => (err.val.getD i 0#i64).val)
            (fun i => (bytes.val.getD i 0#u64).val) bound.val n.val j.val).1 ≠ n.val := by
          rw [← hb1]; exact hne
        have hnlt' : ¬ (bytes.val.getD j.val 0#u64).val <
            (cfScan (fun i => (err.val.getD i 0#i64).val)
              (fun i => (bytes.val.getD i 0#u64).val) bound.val n.val j.val).2 := by
          rw [← hb2]; exact hlt
        refine ⟨ControlFlow.cont (best, best_bytes, j2), ?_, best, best_bytes, j2, rfl, ?_, hj2'⟩
        · rw [planner.choose_format_loop.body, if_pos hjlt]
          simp only [hidxe, bind_tc_ok, if_pos hle, if_neg hbne, hidxb, if_neg hltN, haddj]
          rfl
        · refine ⟨by omega, hble, ?_⟩
          rw [hj2', cfScan_succ_keep _ _ _ _ _ hadm hneS hnlt']
          exact hscan
  · have hleN : ¬ (err.val.getD j.val 0#i64 ≤ bound) := fun hc =>
      hadm ((IScalar.le_equiv _ _).1 hc)
    refine ⟨ControlFlow.cont (best, best_bytes, j2), ?_, best, best_bytes, j2, rfl, ?_, hj2'⟩
    · rw [planner.choose_format_loop.body, if_pos hjlt]
      simp only [hidxe, bind_tc_ok, if_neg hleN, haddj]
      rfl
    · refine ⟨by omega, hble, ?_⟩
      rw [hj2', cfScan_succ_inadm _ _ _ _ _ hadm]
      exact hscan

theorem choose_format_loop_spec (err : Slice I64) (bytes : Slice U64) (bound : I64) (n : Usize)
    (hn : n.val = err.val.length) (hblen : bytes.val.length = err.val.length)
    (best : Usize) (best_bytes : U64) (j : Usize)
    (hj : j.val ≤ n.val) (hb : best.val ≤ n.val)
    (hscan : (best.val, best_bytes.val) =
      cfScan (fun i => (err.val.getD i 0#i64).val) (fun i => (bytes.val.getD i 0#u64).val)
        bound.val n.val j.val) :
    WP.spec (planner.choose_format_loop err bytes bound n best best_bytes j)
      (fun b : Usize => b.val =
        (cfScan (fun i => (err.val.getD i 0#i64).val) (fun i => (bytes.val.getD i 0#u64).val)
          bound.val n.val n.val).1) := by
  have hgoal : WP.spec
      (loop (fun (st : Usize × U64 × Usize) =>
        planner.choose_format_loop.body err bytes bound n st.1 st.2.1 st.2.2)
        (best, best_bytes, j))
      (fun b : Usize => b.val =
        (cfScan (fun i => (err.val.getD i 0#i64).val) (fun i => (bytes.val.getD i 0#u64).val)
          bound.val n.val n.val).1) := by
    apply loop.spec_decr_nat
      (measure := fun st : Usize × U64 × Usize => n.val - st.2.2.val)
      (inv := fun st : Usize × U64 × Usize =>
        st.2.2.val ≤ n.val ∧ st.1.val ≤ n.val ∧
        ((st.1.val, st.2.1.val) =
          cfScan (fun i => (err.val.getD i 0#i64).val) (fun i => (bytes.val.getD i 0#u64).val)
            bound.val n.val st.2.2.val))
      (post := fun b : Usize => b.val =
        (cfScan (fun i => (err.val.getD i 0#i64).val) (fun i => (bytes.val.getD i 0#u64).val)
          bound.val n.val n.val).1)
    · intro st hst
      obtain ⟨hjle, hble, hsc⟩ := hst
      by_cases hlt : st.2.2.val < n.val
      · obtain ⟨cf, hcf, hpost⟩ := WP.spec_imp_exists
          (choose_format_loop_body_step err bytes bound n hn hblen st.1 st.2.1 st.2.2 hlt
            ⟨hjle, hble, hsc⟩)
        obtain ⟨best2, bb2, j2, hcfg, hinv2, hj2⟩ := hpost
        rw [hcfg] at hcf
        simp only [hcf]
        have hj2v : (best2, bb2, j2).2.2.val = st.2.2.val + 1 := hj2
        exact ⟨hinv2, by omega⟩
      · have hnot : ¬ (st.2.2 < n) := fun hc => hlt ((UScalar.lt_equiv _ _).1 hc)
        have hbody : planner.choose_format_loop.body err bytes bound n st.1 st.2.1 st.2.2
            = ok (ControlFlow.done st.1) := by
          rw [planner.choose_format_loop.body, if_neg hnot]
        rw [hbody]
        simp only [WP.spec_ok]
        have heqj : st.2.2.val = n.val := by omega
        rw [heqj] at hsc
        exact congrArg Prod.fst hsc
    · exact ⟨hj, hb, hscan⟩
  unfold planner.choose_format_loop
  exact hgoal

/-! ## 3. `word_choose_format`: the refusal arms and laws C1, C2 -/

/-- A non-empty error table has a nonzero extracted length. -/
private theorem slice_len_pos {err : Slice I64} (h0 : 0 < err.val.length) :
    ¬ (Slice.len err = 0#usize) := by
  have h0' : 0 < err.val.length := h0
  intro hc
  have hv := congrArg UScalar.val hc
  rw [Slice.len_val err] at hv
  have hv' : err.val.length = 0 := hv
  omega

/-- **Empty table.** `choose_format` refuses with `EmptyTable` on an empty error table. -/
theorem word_choose_format_empty (err : Slice I64) (bytes : Slice U64) (bound : I64)
    (h : err.val.length = 0) :
    word_choose_format err bytes bound =
      ok (core.result.Result.Err planner.PlannerError.EmptyTable) := by
  have h0 : Slice.len err = 0#usize := by
    apply UScalar.eq_of_val_eq
    rw [Slice.len_val err, usize_zero_val]
    exact h
  rw [word_choose_format, planner.choose_format, if_pos h0]

/-- **Length mismatch.** On a non-empty table whose byte sizes have another length, `choose_format`
refuses with `LengthMismatch err.len bytes.len` — `err`'s length is `left`, checked after the
empty table. -/
theorem word_choose_format_len (err : Slice I64) (bytes : Slice U64) (bound : I64)
    (h0 : 0 < err.val.length) (h : bytes.val.length ≠ err.val.length) :
    word_choose_format err bytes bound =
      ok (core.result.Result.Err
        (planner.PlannerError.LengthMismatch (Slice.len err) (Slice.len bytes))) := by
  have hne0 : ¬ (Slice.len err = 0#usize) := slice_len_pos h0
  have hne : (Slice.len bytes != Slice.len err) = true := by
    refine bne_iff_ne.mpr ?_
    intro hc
    refine h ?_
    have hv := congrArg UScalar.val hc
    rw [Slice.len_val bytes, Slice.len_val err] at hv
    exact hv
  rw [word_choose_format, planner.choose_format, if_neg hne0, if_pos hne]

/-- **No admissible format (law C3).** On a non-empty table of equal lengths where every
reconstruction error is above the bound, `choose_format` refuses with `NoAdmissibleFormat`. -/
theorem word_choose_format_no_admissible (err : Slice I64) (bytes : Slice U64) (bound : I64)
    (h0 : 0 < err.val.length) (hlen : bytes.val.length = err.val.length)
    (hex : ∀ j < err.val.length, bound.val < (err.val.getD j 0#i64).val) :
    word_choose_format err bytes bound =
      ok (core.result.Result.Err planner.PlannerError.NoAdmissibleFormat) := by
  have hn : (Slice.len err).val = err.val.length := Slice.len_val err
  have hne0 : ¬ (Slice.len err = 0#usize) := slice_len_pos h0
  have hbne : ¬ ((Slice.len bytes != Slice.len err) = true) := by
    intro hc
    exact (bne_iff_ne.mp hc)
      (UScalar.eq_of_val_eq (by rw [Slice.len_val bytes, Slice.len_val err]; exact hlen))
  have hsent : ∀ i < (Slice.len err).val, ¬ ((err.val.getD i 0#i64).val ≤ bound.val) := by
    intro i hi hle
    rw [Slice.len_val err] at hi
    have hi' : i < err.val.length := hi
    have := hex i hi'
    omega
  have hS : (cfScan (fun i => (err.val.getD i 0#i64).val) (fun i => (bytes.val.getD i 0#u64).val)
      bound.val (Slice.len err).val (Slice.len err).val).1 = (Slice.len err).val :=
    (cfScan_fst_eq_S _ _ _ _ _ (le_refl _)).mpr hsent
  obtain ⟨best, hloop, hpost⟩ := WP.spec_imp_exists
    (choose_format_loop_spec err bytes bound (Slice.len err) hn hlen (Slice.len err) 0#u64
      0#usize (by simp) (le_refl _) (by rw [usize_zero_val, u64_zero_val, cfScan_zero]))
  have hbest : best = Slice.len err := UScalar.eq_of_val_eq (by rw [hpost]; exact hS)
  rw [word_choose_format, planner.choose_format, if_neg hne0, if_neg hbne]
  simp only [bind_tc_ok, hloop]
  rw [if_pos hbest]

/-- **Laws C1 and C2.** On a non-empty table of equal lengths with some admissible entry,
`choose_format` returns `Ok m` where `m` is a valid index, `err[m] ≤ bound` (C1), `bytes[m]` is
least among admissible byte sizes, and every admissible index below `m` has strictly more bytes,
so equal bytes go to the lower index (C2). -/
theorem word_choose_format_ok (err : Slice I64) (bytes : Slice U64) (bound : I64)
    (h0 : 0 < err.val.length) (hlen : bytes.val.length = err.val.length)
    (hex : ∃ j < err.val.length, (err.val.getD j 0#i64).val ≤ bound.val) :
    ∃ m : Usize, word_choose_format err bytes bound = ok (core.result.Result.Ok m) ∧
      m.val < err.val.length ∧
      (err.val.getD m.val 0#i64).val ≤ bound.val ∧
      (∀ j < err.val.length, (err.val.getD j 0#i64).val ≤ bound.val →
        (bytes.val.getD m.val 0#u64).val ≤ (bytes.val.getD j 0#u64).val) ∧
      (∀ j < m.val, (err.val.getD j 0#i64).val ≤ bound.val →
        (bytes.val.getD j 0#u64).val > (bytes.val.getD m.val 0#u64).val) := by
  have hn : (Slice.len err).val = err.val.length := Slice.len_val err
  have hne0 : ¬ (Slice.len err = 0#usize) := slice_len_pos h0
  have hbne : ¬ ((Slice.len bytes != Slice.len err) = true) := by
    intro hc
    exact (bne_iff_ne.mp hc)
      (UScalar.eq_of_val_eq (by rw [Slice.len_val bytes, Slice.len_val err]; exact hlen))
  have hex' : ∃ i < err.val.length, (err.val.getD i 0#i64).val ≤ bound.val := hex
  have hltS : (cfScan (fun i => (err.val.getD i 0#i64).val) (fun i => (bytes.val.getD i 0#u64).val)
      bound.val err.val.length err.val.length).1 < err.val.length :=
    cfScan_fst_lt _ _ _ _ _ (le_refl _) hex'
  obtain ⟨best, hloop, hpost⟩ := WP.spec_imp_exists
    (choose_format_loop_spec err bytes bound (Slice.len err) hn hlen (Slice.len err) 0#u64
      0#usize (by simp) (le_refl _) (by rw [usize_zero_val, u64_zero_val, cfScan_zero]))
  have hb : best.val = (cfScan (fun i => (err.val.getD i 0#i64).val)
      (fun i => (bytes.val.getD i 0#u64).val) bound.val err.val.length err.val.length).1 := by
    have h' := hpost
    rw [Slice.len_val err] at h'
    exact h'
  have hbestne : ¬ (best = Slice.len err) := by
    intro hc
    rw [hc] at hb
    omega
  refine ⟨best, ?_, ?_, ?_, ?_, ?_⟩
  · rw [word_choose_format, planner.choose_format, if_neg hne0, if_neg hbne]
    simp only [bind_tc_ok, hloop]
    rw [if_neg hbestne]
  · rw [hb]
    exact (cfScan_props _ _ _ _ _ (le_refl _) hltS).1
  · rw [hb]
    exact (cfScan_props _ _ _ _ _ (le_refl _) hltS).2.1
  · rw [hb]
    exact (cfScan_props _ _ _ _ _ (le_refl _) hltS).2.2.2.1
  · rw [hb]
    exact (cfScan_props _ _ _ _ _ (le_refl _) hltS).2.2.2.2



/-! ## 4. The pure tally of the scanned prefix -/

/-- The number of selections below `pos` equal to `e` (pure tally of the scanned prefix). -/
def tallyCount (selv : ℕ → ℕ) (e : ℕ) : ℕ → ℕ
  | 0 => 0
  | (pos+1) => (if selv pos = e then 1 else 0) + tallyCount selv e pos

theorem tallyCount_succ (selv : ℕ → ℕ) (e pos : ℕ) :
    tallyCount selv e (pos+1) = (if selv pos = e then 1 else 0) + tallyCount selv e pos := rfl

theorem tallyCount_le (selv : ℕ → ℕ) (e : ℕ) : ∀ pos, tallyCount selv e pos ≤ pos := by
  intro pos
  induction pos with
  | zero => simp [tallyCount]
  | succ pos ih =>
    rw [tallyCount]
    by_cases h : selv pos = e
    · rw [if_pos h]; omega
    · rw [if_neg h]; omega

/-- The tally is the filter-count of the selections below `pos`. -/
theorem tallyCount_eq_count (selv : ℕ → ℕ) (e : ℕ) : ∀ pos,
    tallyCount selv e pos = ((List.range pos).filter (fun k => selv k = e)).length := by
  intro pos
  induction pos with
  | zero => simp [tallyCount]
  | succ pos ih =>
    rw [tallyCount, ih, List.range_succ, List.filter_append, List.length_append]
    by_cases h : selv pos = e
    · rw [if_pos h]; simp [h]; omega
    · rw [if_neg h]; simp [h]

theorem list_getD_set_self {α : Type} (l : List α) (i : ℕ) (a d : α) (h : i < l.length) :
    (l.set i a).getD i d = a := by
  rw [List.getD_eq_getElem _ _ (by rw [List.length_set]; exact h), List.getElem_set_self]

theorem list_getD_set_ne {α : Type} {l : List α} {i j : ℕ} (hne : i ≠ j) (a d : α)
    (h : j < l.length) :
    (l.set i a).getD j d = l.getD j d := by
  rw [List.getD_eq_getElem _ _ (by rw [List.length_set]; exact h),
    List.getElem_set_ne (by omega) (by rw [List.length_set]; exact h),
    List.getD_eq_getElem _ _ h]

/-! ## 5. The `tally_routes` loop -/

/-- The loop invariant of `tally_routes`: either the scan is live over the scanned prefix with the
exact tally and every scanned selection in range, or the loop has stopped at an out-of-range
index below which every selection is in range. -/
def tallyLoopInv (sel : Slice U32) (n_experts n : Usize)
    (counts : alloc.vec.Vec U64) (pos : Usize) (ok1 : Bool)
    (err : Option planner.PlannerError) : Prop :=
  (ok1 = true ∧ err = none ∧ pos.val ≤ n.val ∧ counts.val.length = n_experts.val ∧
    (∀ e < n_experts.val, (counts.val.getD e 0#u64).val =
      tallyCount (fun k => (sel.val.getD k 0#u32).val) e pos.val) ∧
    (∀ k < pos.val, (sel.val.getD k 0#u32).val < n_experts.val))
  ∨ (ok1 = false ∧ ∃ i, i + 1 = pos.val ∧ i < n.val ∧
      n_experts.val ≤ (sel.val.getD i 0#u32).val ∧
      (∀ k < i, (sel.val.getD k 0#u32).val < n_experts.val) ∧
      err = some (planner.PlannerError.IndexOutOfRange (sel.val.getD i 0#u32) n_experts))

/-- The post of the `tally_routes` loop: either a complete tally over the whole window with no
refusal and every selection in range, or a refusal at an out-of-range index below which every
selection is in range. -/
def tallyPost (sel : Slice U32) (n_experts n : Usize)
    (b : alloc.vec.Vec U64 × Option planner.PlannerError) : Prop :=
  (b.2 = none ∧ b.1.val.length = n_experts.val ∧
    (∀ e < n_experts.val, (b.1.val.getD e 0#u64).val =
      tallyCount (fun k => (sel.val.getD k 0#u32).val) e n.val) ∧
    (∀ k < n.val, (sel.val.getD k 0#u32).val < n_experts.val))
  ∨ ∃ i, i < n.val ∧ n_experts.val ≤ (sel.val.getD i 0#u32).val ∧
    (∀ k < i, (sel.val.getD k 0#u32).val < n_experts.val) ∧
    b.2 = some (planner.PlannerError.IndexOutOfRange (sel.val.getD i 0#u32) n_experts)

/-- One live step of the `tally_routes` body. -/
theorem tally_routes_loop_body_step (sel : Slice U32) (n_experts n : Usize)
    (hn : n.val = sel.val.length)
    (counts : alloc.vec.Vec U64) (pos : Usize) (ok1 : Bool) (err : Option planner.PlannerError)
    (hat : pos.val < n.val)
    (hok : ok1 = true) (herr : err = none) (hclen : counts.val.length = n_experts.val)
    (htally : ∀ e < n_experts.val, (counts.val.getD e 0#u64).val =
      tallyCount (fun k => (sel.val.getD k 0#u32).val) e pos.val)
    (hrange : ∀ k < pos.val, (sel.val.getD k 0#u32).val < n_experts.val) :
    WP.spec (planner.tally_routes_loop.body sel n_experts n counts pos ok1 err)
      (fun cf => ∃ counts2 : alloc.vec.Vec U64, ∃ at2 : Usize, ∃ ok2 : Bool,
        ∃ err2 : Option planner.PlannerError,
        cf = ControlFlow.cont (counts2, at2, ok2, err2) ∧
        tallyLoopInv sel n_experts n counts2 at2 ok2 err2 ∧ at2.val = pos.val + 1) := by
  have hatk : pos.val < sel.val.length := by
    rw [hn] at hat
    exact hat
  have hidx : Slice.index_usize sel pos = ok (sel.val.getD pos.val 0#u32) := by
    unfold Slice.index_usize
    rw [Slice.getElem?_Usize_eq, List.getElem?_eq_getElem hatk, List.getD_eq_getElem _ _ hatk]
  have hcast : (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
      = (sel.val.getD pos.val 0#u32).val := u32_cast_usize_val _
  have h1 : (1#usize).val = 1 := by decide
  have hatmax : pos.val + (1#usize).val ≤ Usize.max := by
    rw [h1]
    have hnm : n.val ≤ Usize.max := by rw [hn]; exact Slice.property sel
    omega
  obtain ⟨at1, haddat, hat1v⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := pos) (y := 1#usize) hatmax)
  have hat1' : at1.val = pos.val + 1 := by rw [hat1v, h1]
  have hatU : pos < n := (UScalar.lt_equiv pos n).2 hat
  rw [WP.spec_equiv_exists]
  by_cases hge : n_experts.val ≤ (sel.val.getD pos.val 0#u32).val
  · have hgeS : n_experts ≤ UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32) :=
      (UScalar.le_equiv _ _).mpr (by rw [hcast]; exact hge)
    refine ⟨ControlFlow.cont (counts, at1, false,
        some (planner.PlannerError.IndexOutOfRange (sel.val.getD pos.val 0#u32) n_experts)),
      ?_, counts, at1, false,
      some (planner.PlannerError.IndexOutOfRange (sel.val.getD pos.val 0#u32) n_experts),
      rfl, ?_, hat1'⟩
    · rw [planner.tally_routes_loop.body, if_pos hatU, if_pos hok]
      simp only [hidx, bind_tc_ok, lift, if_pos hgeS, haddat]
      rfl
    · refine Or.inr ⟨rfl, pos.val, hat1'.symm, hat, hge, ?_, rfl⟩
      intro k hk
      exact hrange k hk
  · have hlt : (sel.val.getD pos.val 0#u32).val < n_experts.val := by omega
    have hgeN : ¬ (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32) >= n_experts) := by
      intro hc
      have h1' := (UScalar.le_equiv _ _).1 hc
      rw [hcast] at h1'
      omega
    have hexpv : (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
        < n_experts.val := by rw [hcast]; exact hlt
    have hexpb : (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
        < counts.val.length := by rw [hclen]; exact hexpv
    have hviU : alloc.vec.Vec.index_usize counts
        (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32))
        = ok (counts.val.getD (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
          0#u64) := by
      rw [alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq,
        List.getElem?_eq_getElem hexpb, List.getD_eq_getElem _ _ hexpb]
    have hvi : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.U64) counts
        (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32))
        = ok (counts.val.getD (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
          0#u64) := by
      rw [alloc.vec.Vec.index_slice_index]; exact hviU
    have him : alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice Std.U64) counts
        (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32))
        = ok (counts.val.getD (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
          0#u64, alloc.vec.Vec.set counts
            (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32))) := by
      rw [alloc.vec.Vec.index_mut_slice_index]
      unfold alloc.vec.Vec.index_mut_usize
      rw [hviU]
      simp only [bind_tc_ok]
    have hmaxle : Usize.max ≤ U64.max := by
      rcases Usize.bounds_eq with h | h
      · rw [h, U32.max_eq, U64.max_eq]; norm_num
      · rw [h, U64.max_eq]
    have hxbound : (counts.val.getD
        (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val 0#u64).val + 1 ≤ U64.max := by
      have htc := tallyCount_le (fun k => (sel.val.getD k 0#u32).val)
        (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val pos.val
      have hxv : (counts.val.getD
          (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val 0#u64).val
          = tallyCount (fun k => (sel.val.getD k 0#u32).val)
            (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val pos.val :=
        htally _ hexpv
      omega
    have hs := U64.checked_add_bv_spec
      (counts.val.getD (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val 0#u64)
      1#u64
    have hcadd : ∃ cnt : U64,
        U64.checked_add
          (counts.val.getD (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
            0#u64) 1#u64 = some cnt := by
      cases h : U64.checked_add
          (counts.val.getD (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
            0#u64) 1#u64 with
      | none =>
        rw [h] at hs
        have hs' : U64.max < (counts.val.getD
            (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val 0#u64).val +
            (1#u64).val := hs
        have h1 := u64_one_val
        omega
      | some cnt => exact ⟨cnt, rfl⟩
    obtain ⟨cnt, hcadd⟩ := hcadd
    rw [hcadd] at hs
    have hcntv : cnt.val = (counts.val.getD
        (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val 0#u64).val +
        (1#u64).val := hs.2.1
    rw [u64_one_val] at hcntv
    have h1 := u64_one_val
    refine ⟨ControlFlow.cont (alloc.vec.Vec.set counts
        (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)) cnt, at1, true, err),
      ?_, alloc.vec.Vec.set counts
        (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)) cnt, at1, true, err,
      rfl, ?_, hat1'⟩
    · rw [planner.tally_routes_loop.body, if_pos hatU, if_pos hok]
      simp only [hidx, bind_tc_ok, lift, if_neg hgeN, hvi, hcadd, him, haddat]
      first
      | rfl
      | simp
    · refine Or.inl ⟨rfl, herr, ?_, ?_, ?_, ?_⟩
      · rw [hat1']; omega
      · rw [alloc.vec.Vec.set_val_eq, List.length_set]; exact hclen
      · intro e he
        rw [hat1']
        by_cases heq : e = (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)).val
        · rw [heq, alloc.vec.Vec.set_val_eq, list_getD_set_self _ _ _ _ hexpb, hcntv,
            htally _ hexpv, tallyCount_succ, if_pos hcast.symm]
          omega
        · have hneC : ¬ ((sel.val.getD pos.val 0#u32).val = e) := by
            intro hcc
            exact heq (hcc.symm.trans hcast.symm)
          have helen : e < counts.val.length := by rw [hclen]; exact he
          have hset : (alloc.vec.Vec.set counts
              (UScalar.cast UScalarTy.Usize (sel.val.getD pos.val 0#u32)) cnt).val.getD e
              0#u64 = counts.val.getD e 0#u64 := by
            rw [alloc.vec.Vec.set_val_eq]
            exact list_getD_set_ne (Ne.symm heq) _ _ helen
          rw [hset, htally e he, tallyCount_succ, if_neg hneC]
          omega
      · intro k hk
        rw [hat1'] at hk
        rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk2 | hk2
        · exact hrange k hk2
        · rw [hk2]
          exact hlt

theorem tally_routes_loop_spec (sel : Slice U32) (n_experts n : Usize)
    (hn : n.val = sel.val.length)
    (counts : alloc.vec.Vec U64) (pos : Usize) (ok1 : Bool) (err : Option planner.PlannerError)
    (_hat : pos.val ≤ n.val) (hinv : tallyLoopInv sel n_experts n counts pos ok1 err) :
    WP.spec (planner.tally_routes_loop sel n_experts counts n pos ok1 err)
      (tallyPost sel n_experts n) := by
  have hgoal : WP.spec
      (loop (fun (st : alloc.vec.Vec U64 × Usize × Bool × Option planner.PlannerError) =>
        planner.tally_routes_loop.body sel n_experts n st.1 st.2.1 st.2.2.1 st.2.2.2)
        (counts, pos, ok1, err))
      (tallyPost sel n_experts n) := by
    apply loop.spec_decr_nat
      (measure := fun st : alloc.vec.Vec U64 × Usize × Bool × Option planner.PlannerError =>
        n.val - st.2.1.val)
      (inv := fun st : alloc.vec.Vec U64 × Usize × Bool × Option planner.PlannerError =>
        tallyLoopInv sel n_experts n st.1 st.2.1 st.2.2.1 st.2.2.2)
      (post := tallyPost sel n_experts n)
    · intro st hst
      by_cases hlt : st.2.1.val < n.val
      · rcases hst with hl | ⟨hok, i, _hiat, hin, hout, hleast, herr⟩
        · obtain ⟨cf, hcf, hpost⟩ := WP.spec_imp_exists
            (tally_routes_loop_body_step sel n_experts n hn st.1 st.2.1 st.2.2.1 st.2.2.2 hlt
              hl.1 hl.2.1 hl.2.2.2.1 hl.2.2.2.2.1 hl.2.2.2.2.2)
          obtain ⟨c2, a2, o2, e2, hcfg, hinv2, ha2⟩ := hpost
          rw [hcfg] at hcf
          simp only [hcf]
          have ha2v : (c2, a2, o2, e2).2.1.val = st.2.1.val + 1 := ha2
          exact ⟨hinv2, by omega⟩
        · have hokF : ¬ (st.2.2.1 = true) := by rw [hok]; simp
          have hbody : planner.tally_routes_loop.body sel n_experts n st.1 st.2.1 st.2.2.1
              st.2.2.2 = ok (ControlFlow.done (st.1, st.2.2.2)) := by
            rw [planner.tally_routes_loop.body,
              if_pos ((UScalar.lt_equiv _ _).2 hlt), if_neg hokF]
          rw [hbody]
          simp only [WP.spec_ok]
          exact Or.inr ⟨i, hin, hout, hleast, herr⟩
      · have hnot : ¬ (st.2.1 < n) := fun hc => hlt ((UScalar.lt_equiv _ _).1 hc)
        have hbody : planner.tally_routes_loop.body sel n_experts n st.1 st.2.1 st.2.2.1
            st.2.2.2 = ok (ControlFlow.done (st.1, st.2.2.2)) := by
          rw [planner.tally_routes_loop.body, if_neg hnot]
        rw [hbody]
        simp only [WP.spec_ok]
        rcases hst with ⟨hok, herr, _hatle, hclen, htally, hrange⟩ |
          ⟨_hok, i, _hiat, hin, hout, hleast, herr⟩
        · have heqat : st.2.1.val = n.val := by omega
          refine Or.inl ⟨herr, hclen, ?_, ?_⟩
          · intro e he
            have ht := htally e he
            rw [heqat] at ht
            exact ht
          · intro k hk
            exact hrange k (by omega)
        · exact Or.inr ⟨i, hin, hout, hleast, herr⟩
    · exact hinv
  unfold planner.tally_routes_loop
  exact hgoal

/-! ## 6. `word_tally_routes`: laws T1, T2 -/

/-- The zeroed count vector is the live invariant at `at = 0`. -/
private theorem tallyInit_inv (sel : Slice U32) (n_experts : Usize)
    (counts0 : alloc.vec.Vec U64)
    (hc0 : counts0.val = List.replicate n_experts.val 0#u64) :
    tallyLoopInv sel n_experts (Slice.len sel) counts0 0#usize true none := by
  refine Or.inl ⟨rfl, rfl, by simp, ?_, ?_, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  · rw [hc0]; simp
  · intro e he
    rw [hc0]
    have he' : e < (List.replicate n_experts.val 0#u64).length := by
      rw [List.length_replicate]; exact he
    rw [List.getD_eq_getElem _ _ he', List.getElem_replicate]
    simp [tallyCount]

/-- **Law T1.** With every selection below `n_experts`, `tally_routes` returns `Ok counts` with
`counts.len == n_experts` and `counts[e]` the exact number of selections equal to `e`. Nothing is
rounded and no `Overflow` can fire: every increment happens below the window length. -/
theorem word_tally_routes_ok (sel : Slice U32) (n_experts : Usize)
    (hrange : ∀ k < sel.val.length, (sel.val.getD k 0#u32).val < n_experts.val) :
    ∃ counts : alloc.vec.Vec U64,
      word_tally_routes sel n_experts = ok (core.result.Result.Ok counts) ∧
      counts.val.length = n_experts.val ∧
      ∀ e < n_experts.val, (counts.val.getD e 0#u64).val =
        tallyCount (fun k => (sel.val.getD k 0#u32).val) e sel.val.length := by
  obtain ⟨counts0, hfrom, hc0val, _⟩ := WP.spec_imp_exists
    (alloc.vec.from_elem_spec core.clone.CloneU64 0#u64 n_experts (by rfl))
  have hn : (Slice.len sel).val = sel.val.length := Slice.len_val sel
  have hinv0 : tallyLoopInv sel n_experts (Slice.len sel) counts0 0#usize true none :=
    tallyInit_inv sel n_experts counts0 hc0val
  obtain ⟨cs, hloop, hpost⟩ := WP.spec_imp_exists
    (tally_routes_loop_spec sel n_experts (Slice.len sel) hn counts0 0#usize true none
      (by simp) hinv0)
  rcases hpost with ⟨herr, hclen, htally, _hrangep⟩ | ⟨i, hin, hout, _hleast, _herr⟩
  · obtain ⟨c1, e1⟩ := cs
    have hn0 : e1 = none := herr
    refine ⟨c1, ?_, hclen, ?_⟩
    · rw [word_tally_routes, planner.tally_routes, hfrom]
      simp only [bind_tc_ok]
      rw [hloop]
      simp only [bind_tc_ok, hn0]
      rfl
    · intro e he
      have h' := htally e he
      rw [Slice.len_val sel] at h'
      exact h'
  · exfalso
    exact Nat.not_le.mpr (hrange i (by omega)) hout

/-- **Law T2.** When `i` is the least selection at or past `n_experts`, `tally_routes` refuses
with `IndexOutOfRange sel[i] n_experts`. No `Overflow` can fire first: every increment happens at
a position below `i`, so each counter stays below `2^64-1`. -/
theorem word_tally_routes_refuse (sel : Slice U32) (n_experts : Usize) (i : Usize)
    (hi : i.val < sel.val.length)
    (hout : n_experts.val ≤ (sel.val.getD i.val 0#u32).val)
    (hleast : ∀ k < i.val, (sel.val.getD k 0#u32).val < n_experts.val) :
    word_tally_routes sel n_experts =
      ok (core.result.Result.Err
        (planner.PlannerError.IndexOutOfRange (sel.val.getD i.val 0#u32) n_experts)) := by
  have hn : (Slice.len sel).val = sel.val.length := Slice.len_val sel
  obtain ⟨counts0, hfrom, hc0val, _⟩ := WP.spec_imp_exists
    (alloc.vec.from_elem_spec core.clone.CloneU64 0#u64 n_experts (by rfl))
  have hinv0 : tallyLoopInv sel n_experts (Slice.len sel) counts0 0#usize true none :=
    tallyInit_inv sel n_experts counts0 hc0val
  obtain ⟨cs, hloop, hpost⟩ := WP.spec_imp_exists
    (tally_routes_loop_spec sel n_experts (Slice.len sel) hn counts0 0#usize true none
      (by simp) hinv0)
  rcases hpost with ⟨_herr, _hclen, _htally, hrangep⟩ | ⟨i2, _hi2, hout2, hleast2, herr2⟩
  · exfalso
    exact Nat.not_le.mpr (hrangep i.val (by exact hi)) hout
  · have hle1 : i2 ≤ i.val := by
      rcases Nat.lt_or_ge i.val i2 with hlt | hge
      · exact absurd hout (Nat.not_le.mpr (hleast2 i.val hlt))
      · exact hge
    have hle2 : i.val ≤ i2 := by
      rcases Nat.lt_or_ge i2 i.val with hlt | hge
      · exact absurd hout2 (Nat.not_le.mpr (hleast i2 hlt))
      · exact hge
    have hii : i2 = i.val := le_antisymm hle1 hle2
    obtain ⟨c1, e1⟩ := cs
    have hn0 : e1 = some (planner.PlannerError.IndexOutOfRange
        (sel.val.getD i.val 0#u32) n_experts) := by
      rw [hii] at herr2
      exact herr2
    rw [word_tally_routes, planner.tally_routes, hfrom]
    simp only [bind_tc_ok]
    rw [hloop]
    simp only [bind_tc_ok, hn0]
    rfl
end apeiron_word
