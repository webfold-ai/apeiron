/-
  `Numeric/MixerChunk.lean` — refinement of the extracted chunked DeltaNet head kernel.

  The Rust body is `src/engine/mixer.rs`. `mixer.delta_head_chunk`
  (`src/engine/mixer.rs:1711-1861`) is the `chunk`-step Gated DeltaNet composition at the
  fixed intermediate precision `CHUNK_PREC`, and `mixer.delta_head_step_ref`
  (`src/engine/mixer.rs:1340-1454`) is its per-step oracle; both reach Lean through the
  restricted ten-root extraction `proof/Wave1TenRoots.lean` as
  `apeiron_word.word_delta_head_chunk` and `apeiron_word.word_delta_head_step_ref`.

  ## Landed here

  * Refusal equalities for `mixer.delta_head_chunk`, stated as plain equalities on the
    extracted body: `chunk = 0` and `chunk > CHUNK_MAX` and a `decay`/`beta` length mismatch
    refuse `BadConfig "affine chunk length"`; `dk = 0`, `dv = 0` and a `s`/`q`/`k`/`v` length
    mismatch refuse `BadConfig "affine head geometry"`; a non-positive entry `c` refuses
    `Overflow`; and the entry state-bound scan (`delta_head_chunk_loop0`, the loop behind the
    `|s[i]| > STATE_BOUND` check) propagates its error. No refusal writes `s` or `c`.
  * `word_delta_head_chunk_one_eq_step_ref`: with `dk, dv >= 1`, `chunk = 1`, the geometry
    fixed (`s` holds `dk*dv` words, `q` and `k` hold `dk`, `v` holds `dv`, `decay` and `beta`
    hold one word), `c > 0` and the entry bound scan passing, the chunked kernel returns
    exactly the per-step oracle applied to `(decay[0], beta[0])` — the same readout vector,
    the same exit `s` and the same exit `c`, errors included. The extracted body takes the
    same shortcut the Rust body takes (`src/engine/mixer.rs:1751`): a one-step chunk has no
    composition to amortise, so the `chunk >= 2` machinery (`chunk_step`, the grid products,
    the exit accumulation) never runs and the law is a guard-by-guard reduction of the
    generated body plus the two `Slice.index_usize` reads of `decay[0]` and `beta[0]`, not a
    loop-to-loop simulation.

  ## Trust boundary

  Every theorem is stated on the generated `Wave1TenRoots.lean` definitions and carries that
  module's std-model axioms in its `#print axioms` cone (`alloc.string…from` behind the
  `BadConfig` message, the opaque `i64::abs` and `i128 -> i64` narrowing, `Result::ok`,
  `Option::branch`/`from_residual`); no `sorry` is used and no axiom beyond those enters.
  Trust boundary otherwise: nothing here covers rustc/LLVM codegen, the AVX2 twin
  `delta_head_step_fast`, or the `chunk >= 2` composition path.
-/
import Wave1TenRoots

set_option maxHeartbeats 1000000
set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySimpa false

namespace apeiron_word

open Aeneas Aeneas.Std Result ControlFlow

/-! ## 0. Constants and scalar helpers -/

/-- `CHUNK_MAX` is `64`. -/
theorem mixer.CHUNK_MAX_val : mixer.CHUNK_MAX = 64#usize := by simp [mixer.CHUNK_MAX]

/-- The `usize` zero literal's value. -/
theorem usize_zero_val : (0#usize).val = 0 := by decide

/-- The `usize` literal `64`'s value. -/
theorem usize_val_64 : (64#usize).val = 64 := by decide

/-- The `i64` zero literal's value. -/
theorem i64_zero_val : (0#i64).val = 0 := by decide

/-- `chunk > CHUNK_MAX` is the integer comparison against `64`. -/
theorem chunk_gt_max_of (chunk : Usize) (h : 64 < chunk.val) : chunk > mixer.CHUNK_MAX := by
  rw [mixer.CHUNK_MAX_val]
  exact (UScalar.lt_equiv (64#usize) chunk).2 h

/-- Below `CHUNK_MAX` the `chunk > CHUNK_MAX` guard is false. -/
theorem chunk_not_gt_max {chunk : Usize} (h : chunk.val ≤ 64) : ¬(chunk > mixer.CHUNK_MAX) := by
  intro hc
  rw [mixer.CHUNK_MAX_val] at hc
  have hv := (UScalar.lt_equiv (64#usize) chunk).1 hc
  rw [usize_val_64] at hv
  omega

/-- The scalar `x != y` probe is true exactly when the values differ. -/
theorem usize_bne_true {x y : Usize} (h : ¬(x.val = y.val)) : (x != y) = true := by
  by_contra hc
  simp at hc
  exact h hc

/-- The scalar `x != y` probe is false when the values agree. -/
theorem usize_not_bne_true {x y : Usize} (h : x.val = y.val) : ¬((x != y) = true) := by
  intro hc
  simp at hc
  exact hc h

/-! ## 1. The chunk-length refusals -/

/-- **`chunk = 0` refuses.** The first guard returns `BadConfig "affine chunk length"` and
leaves `s` and `c` untouched. -/
theorem word_delta_head_chunk_zero (s : Slice I64) (c : I64) (q k v decay beta : Slice I64)
    (dk dv : Usize) (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine chunk length") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv 0#usize
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  rw [mixer.delta_head_chunk, if_pos rfl, hmsg]
  simp only [bind_tc_ok]

/-- **`chunk > CHUNK_MAX = 64` refuses.** -/
theorem word_delta_head_chunk_too_long (s : Slice I64) (c : I64) (q k v decay beta : Slice I64)
    (dk dv chunk : Usize) (h64 : 64 < chunk.val) (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine chunk length") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := by
    intro hcz
    have hv : chunk.val = (0#usize).val := UScalar.val_eq_of_eq hcz
    rw [usize_zero_val] at hv
    omega
  rw [mixer.delta_head_chunk, if_neg g0, if_pos (chunk_gt_max_of chunk h64), hmsg]
  simp only [bind_tc_ok]

/-- **A `decay` length mismatch refuses.** -/
theorem word_delta_head_chunk_bad_decay (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length ≠ chunk.val)
    (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine chunk length") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ((Slice.len decay != chunk) = true) := usize_bne_true hde
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_pos gde, hmsg]
  simp only [bind_tc_ok]

/-- **A `beta` length mismatch refuses.** -/
theorem word_delta_head_chunk_bad_beta (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length ≠ chunk.val) (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine chunk length") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ((Slice.len beta != chunk) = true) := usize_bne_true hbe
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_pos gbe, hmsg]
  simp only [bind_tc_ok]

/-! ## 2. The head-geometry refusals -/

/-- **`dk = 0` refuses.** With the chunk-length guards passed, the geometry check returns
`BadConfig "affine head geometry"`. -/
theorem word_delta_head_chunk_zero_dk (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length = chunk.val) (hdk : dk.val = 0) (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine head geometry") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ¬((Slice.len beta != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hbe)
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_neg gbe, if_pos (UScalar.eq_of_val_eq hdk), hmsg]
  simp only [bind_tc_ok]

/-- **`dv = 0` refuses.** -/
theorem word_delta_head_chunk_zero_dv (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length = chunk.val) (hdk0 : dk.val ≠ 0) (hdv : dv.val = 0)
    (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine head geometry") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ¬((Slice.len beta != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hbe)
  have gdk : ¬(dk = 0#usize) := UScalar.ne_of_val_ne hdk0
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_neg gbe, if_neg gdk, if_pos (UScalar.eq_of_val_eq hdv), hmsg]
  simp only [bind_tc_ok]

/-- **A state length mismatch refuses.** `s` must hold `dk·dv` words; the checked `dk*dv`
multiply is assumed not to overflow (it cannot when the geometry holds, and the Rust caller's
head geometry supplies it). -/
theorem word_delta_head_chunk_bad_s_len (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length = chunk.val) (hdk0 : dk.val ≠ 0) (hdv0 : dv.val ≠ 0)
    (hm1safe : dk.val * dv.val ≤ Usize.max) (hsm : s.val.length ≠ dk.val * dv.val)
    (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine head geometry") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ¬((Slice.len beta != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hbe)
  have gdk : ¬(dk = 0#usize) := UScalar.ne_of_val_ne hdk0
  have gdv : ¬(dv = 0#usize) := UScalar.ne_of_val_ne hdv0
  obtain ⟨m1, hm1, hm1v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := dk) (y := dv) hm1safe)
  have gsm : ((Slice.len s != m1) = true) :=
    usize_bne_true (by rw [Slice.len_val, hm1v]; exact hsm)
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_neg gbe, if_neg gdk, if_neg gdv]
  rw [hm1]
  simp only [bind_tc_ok]
  rw [if_pos gsm, hmsg]
  simp only [bind_tc_ok]

/-- **A query length mismatch refuses.** `q` must hold `chunk·dk` words. -/
theorem word_delta_head_chunk_bad_q_len (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length = chunk.val) (hdk0 : dk.val ≠ 0) (hdv0 : dv.val ≠ 0)
    (hm1safe : dk.val * dv.val ≤ Usize.max) (hs : s.val.length = dk.val * dv.val)
    (hm2safe : chunk.val * dk.val ≤ Usize.max) (hq : q.val.length ≠ chunk.val * dk.val)
    (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine head geometry") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ¬((Slice.len beta != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hbe)
  have gdk : ¬(dk = 0#usize) := UScalar.ne_of_val_ne hdk0
  have gdv : ¬(dv = 0#usize) := UScalar.ne_of_val_ne hdv0
  obtain ⟨m1, hm1, hm1v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := dk) (y := dv) hm1safe)
  obtain ⟨m2, hm2, hm2v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := chunk) (y := dk) hm2safe)
  have hsl : Slice.len s = m1 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm1v]; exact hs)
  have gne_s : ¬((Slice.len s != m1) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hsl)
  have gqm : ((Slice.len q != m2) = true) :=
    usize_bne_true (by rw [Slice.len_val, hm2v]; exact hq)
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_neg gbe, if_neg gdk, if_neg gdv]
  rw [hm1]
  simp only [bind_tc_ok]
  rw [if_neg gne_s]
  rw [hm2]
  simp only [bind_tc_ok]
  rw [if_pos gqm, hmsg]
  simp only [bind_tc_ok]

/-- **A key length mismatch refuses.** `k` must hold `chunk·dk` words. -/
theorem word_delta_head_chunk_bad_k_len (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length = chunk.val) (hdk0 : dk.val ≠ 0) (hdv0 : dv.val ≠ 0)
    (hm1safe : dk.val * dv.val ≤ Usize.max) (hs : s.val.length = dk.val * dv.val)
    (hm2safe : chunk.val * dk.val ≤ Usize.max) (hq : q.val.length = chunk.val * dk.val)
    (hk : k.val.length ≠ chunk.val * dk.val) (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine head geometry") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ¬((Slice.len beta != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hbe)
  have gdk : ¬(dk = 0#usize) := UScalar.ne_of_val_ne hdk0
  have gdv : ¬(dv = 0#usize) := UScalar.ne_of_val_ne hdv0
  obtain ⟨m1, hm1, hm1v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := dk) (y := dv) hm1safe)
  obtain ⟨m2, hm2, hm2v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := chunk) (y := dk) hm2safe)
  have hsl : Slice.len s = m1 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm1v]; exact hs)
  have hql : Slice.len q = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v]; exact hq)
  have gne_s : ¬((Slice.len s != m1) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hsl)
  have gne_q : ¬((Slice.len q != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hql)
  have gkm : ((Slice.len k != m2) = true) :=
    usize_bne_true (by rw [Slice.len_val, hm2v]; exact hk)
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_neg gbe, if_neg gdk, if_neg gdv]
  rw [hm1]
  simp only [bind_tc_ok]
  rw [if_neg gne_s]
  rw [hm2]
  simp only [bind_tc_ok]
  rw [if_neg gne_q, if_pos gkm, hmsg]
  simp only [bind_tc_ok]

/-- **A value length mismatch refuses.** `v` must hold `chunk·dv` words. -/
theorem word_delta_head_chunk_bad_v_len (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length = chunk.val) (hdk0 : dk.val ≠ 0) (hdv0 : dv.val ≠ 0)
    (hm1safe : dk.val * dv.val ≤ Usize.max) (hs : s.val.length = dk.val * dv.val)
    (hm2safe : chunk.val * dk.val ≤ Usize.max) (hq : q.val.length = chunk.val * dk.val)
    (hk : k.val.length = chunk.val * dk.val)
    (hm3safe : chunk.val * dv.val ≤ Usize.max) (hv : v.val.length ≠ chunk.val * dv.val)
    (msg : String)
    (hmsg : alloc.string.String.Insts.CoreConvertFromShared0Str.from
      (toStr "affine head geometry") = ok msg) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err (step.StepError.BadConfig msg), s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ¬((Slice.len beta != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hbe)
  have gdk : ¬(dk = 0#usize) := UScalar.ne_of_val_ne hdk0
  have gdv : ¬(dv = 0#usize) := UScalar.ne_of_val_ne hdv0
  obtain ⟨m1, hm1, hm1v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := dk) (y := dv) hm1safe)
  obtain ⟨m2, hm2, hm2v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := chunk) (y := dk) hm2safe)
  obtain ⟨m3, hm3, hm3v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := chunk) (y := dv) hm3safe)
  have hsl : Slice.len s = m1 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm1v]; exact hs)
  have hql : Slice.len q = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v]; exact hq)
  have hkl : Slice.len k = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v]; exact hk)
  have gne_s : ¬((Slice.len s != m1) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hsl)
  have gne_q : ¬((Slice.len q != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hql)
  have gne_k : ¬((Slice.len k != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hkl)
  have gvm : ((Slice.len v != m3) = true) :=
    usize_bne_true (by rw [Slice.len_val, hm3v]; exact hv)
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_neg gbe, if_neg gdk, if_neg gdv]
  rw [hm1]
  simp only [bind_tc_ok]
  rw [if_neg gne_s]
  rw [hm2]
  simp only [bind_tc_ok]
  rw [if_neg gne_q, if_neg gne_k]
  rw [hm3]
  simp only [bind_tc_ok]
  rw [if_pos gvm, hmsg]
  simp only [bind_tc_ok]

/-! ## 3. The entry-width refusals -/

/-- **A non-positive entry decay refuses.** With the chunk-length and geometry guards
passed, `c <= 0` returns `Overflow` and writes nothing. -/
theorem word_delta_head_chunk_nonpos_c (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length = chunk.val) (hdk0 : dk.val ≠ 0) (hdv0 : dv.val ≠ 0)
    (hm1safe : dk.val * dv.val ≤ Usize.max) (hs : s.val.length = dk.val * dv.val)
    (hm2safe : chunk.val * dk.val ≤ Usize.max) (hq : q.val.length = chunk.val * dk.val)
    (hk : k.val.length = chunk.val * dk.val)
    (hm3safe : chunk.val * dv.val ≤ Usize.max) (hv : v.val.length = chunk.val * dv.val)
    (hc : c.val ≤ 0) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err step.StepError.Overflow, s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ¬((Slice.len beta != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hbe)
  have gdk : ¬(dk = 0#usize) := UScalar.ne_of_val_ne hdk0
  have gdv : ¬(dv = 0#usize) := UScalar.ne_of_val_ne hdv0
  obtain ⟨m1, hm1, hm1v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := dk) (y := dv) hm1safe)
  obtain ⟨m2, hm2, hm2v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := chunk) (y := dk) hm2safe)
  obtain ⟨m3, hm3, hm3v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := chunk) (y := dv) hm3safe)
  have hsl : Slice.len s = m1 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm1v]; exact hs)
  have hql : Slice.len q = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v]; exact hq)
  have hkl : Slice.len k = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v]; exact hk)
  have hvl : Slice.len v = m3 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm3v]; exact hv)
  have gne_s : ¬((Slice.len s != m1) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hsl)
  have gne_q : ¬((Slice.len q != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hql)
  have gne_k : ¬((Slice.len k != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hkl)
  have gne_v : ¬((Slice.len v != m3) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hvl)
  have gcl : c ≤ 0#i64 := (IScalar.le_equiv c (0#i64)).mpr hc
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_neg gbe, if_neg gdk, if_neg gdv]
  rw [hm1]
  simp only [bind_tc_ok]
  rw [if_neg gne_s]
  rw [hm2]
  simp only [bind_tc_ok]
  rw [if_neg gne_q, if_neg gne_k]
  rw [hm3]
  simp only [bind_tc_ok]
  rw [if_neg gne_v, if_pos gcl]

/-- **The entry state-bound scan propagates.** With the chunk-length and geometry guards
passed and `c > 0`, a bound violation found by `delta_head_chunk_loop0` (the extracted
`|s[i]| > STATE_BOUND` scan) returns that error with `s` and `c` untouched. The scan itself is
stated as the hypothesis: its body tests words through the opaque `i64::abs` of the
extraction's std model, so a value-level characterization of when it passes lives behind that
axiom. -/
theorem word_delta_head_chunk_entry_bound (s : Slice I64) (c : I64)
    (q k v decay beta : Slice I64) (dk dv chunk : Usize)
    (h0 : chunk.val ≠ 0) (h64 : chunk.val ≤ 64) (hde : decay.val.length = chunk.val)
    (hbe : beta.val.length = chunk.val) (hdk0 : dk.val ≠ 0) (hdv0 : dv.val ≠ 0)
    (hm1safe : dk.val * dv.val ≤ Usize.max) (hs : s.val.length = dk.val * dv.val)
    (hm2safe : chunk.val * dk.val ≤ Usize.max) (hq : q.val.length = chunk.val * dk.val)
    (hk : k.val.length = chunk.val * dk.val)
    (hm3safe : chunk.val * dv.val ≤ Usize.max) (hv : v.val.length = chunk.val * dv.val)
    (hc : 0 < c.val) (e : step.StepError)
    (hloop : mixer.delta_head_chunk_loop0 s none 0#usize = ok (some e)) :
    mixer.delta_head_chunk s c q k v decay beta dk dv chunk
      = ok (core.result.Result.Err e, s, c) := by
  have g0 : ¬(chunk = 0#usize) := UScalar.ne_of_val_ne h0
  have gmax : ¬(chunk > mixer.CHUNK_MAX) := chunk_not_gt_max h64
  have gde : ¬((Slice.len decay != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hde)
  have gbe : ¬((Slice.len beta != chunk) = true) :=
    usize_not_bne_true (by simp only [Slice.len_val]; exact hbe)
  have gdk : ¬(dk = 0#usize) := UScalar.ne_of_val_ne hdk0
  have gdv : ¬(dv = 0#usize) := UScalar.ne_of_val_ne hdv0
  obtain ⟨m1, hm1, hm1v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := dk) (y := dv) hm1safe)
  obtain ⟨m2, hm2, hm2v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := chunk) (y := dk) hm2safe)
  obtain ⟨m3, hm3, hm3v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := chunk) (y := dv) hm3safe)
  have hsl : Slice.len s = m1 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm1v]; exact hs)
  have hql : Slice.len q = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v]; exact hq)
  have hkl : Slice.len k = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v]; exact hk)
  have hvl : Slice.len v = m3 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm3v]; exact hv)
  have gne_s : ¬((Slice.len s != m1) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hsl)
  have gne_q : ¬((Slice.len q != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hql)
  have gne_k : ¬((Slice.len k != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hkl)
  have gne_v : ¬((Slice.len v != m3) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hvl)
  have gcl : ¬(c ≤ 0#i64) := by
    intro hcz
    have hc' := (IScalar.le_equiv c (0#i64)).1 hcz
    rw [i64_zero_val] at hc'
    omega
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax]
  simp only [bind_tc_ok]
  rw [if_neg gde, if_neg gbe, if_neg gdk, if_neg gdv]
  rw [hm1]
  simp only [bind_tc_ok]
  rw [if_neg gne_s]
  rw [hm2]
  simp only [bind_tc_ok]
  rw [if_neg gne_q, if_neg gne_k]
  rw [hm3]
  simp only [bind_tc_ok]
  rw [if_neg gne_v, if_neg gcl]
  simp only [bind_tc_ok, hloop]

/-! ## 4. `chunk = 1` is the per-step oracle -/

/-- **Statement 2 of the canonical law at `C = 1`.** For `dk, dv >= 1`, one-step chunks, the
geometry fixed (`s` holds `dk*dv` words, `q` and `k` hold `dk`, `v` holds `dv`, `decay` and
`beta` hold one word), `c > 0` and the entry state-bound scan passing, `delta_head_chunk`
returns exactly `delta_head_step_ref` applied to `(decay[0], beta[0])`: the same `Result`
(readout vector or error), the same exit state `s` and the same exit decay `c`. The extracted
body of `delta_head_chunk` tail-calls the oracle on this path (`src/engine/mixer.rs:1751`), so
the proof is the guard chain of the generated body plus the two `Slice.index_usize` reads;
the `chunk >= 2` composition machinery never runs and no loop-to-loop simulation is needed.
The entry scan is a hypothesis (`delta_head_chunk_loop0` reads the words through the opaque
`i64::abs` of the std model), and the oracle side of the equality is left exactly as the
generated `delta_head_step_ref` computes it. -/
theorem word_delta_head_chunk_one_eq_step_ref
    (s : Slice I64) (c : I64) (q k v decay beta : Slice I64) (dk dv : Usize)
    (hdk0 : 0 < dk.val) (hdv0 : 0 < dv.val)
    (hs : s.val.length = dk.val * dv.val) (hq : q.val.length = dk.val)
    (hk : k.val.length = dk.val) (hv : v.val.length = dv.val)
    (hde : decay.val.length = 1) (hbe : beta.val.length = 1)
    (hc : 0 < c.val)
    (hscan : mixer.delta_head_chunk_loop0 s none 0#usize = ok none) :
    mixer.delta_head_chunk s c q k v decay beta dk dv 1#usize
      = mixer.delta_head_step_ref s c q k v (decay.val.getD 0 0#i64)
          (beta.val.getD 0 0#i64) := by
  have h1u : (1#usize).val = 1 := by decide
  have hlen_de : Slice.len decay = 1#usize :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hde, h1u])
  have hlen_be : Slice.len beta = 1#usize :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hbe, h1u])
  have g0 : ¬((1#usize : Usize) = 0#usize) := by decide
  have gmax : ¬((1#usize : Usize) > mixer.CHUNK_MAX) := by
    rw [mixer.CHUNK_MAX_val]; decide
  have gdk : ¬(dk = 0#usize) := by
    intro hz
    have hzz : dk.val = 0 := by rw [hz]; decide
    omega
  have gdv : ¬(dv = 0#usize) := by
    intro hz
    have hzz : dv.val = 0 := by rw [hz]; decide
    omega
  have hsmax : dk.val * dv.val ≤ Usize.max := by
    have hp := Slice.property s
    rw [hs] at hp
    omega
  have h2max : (1#usize).val * dk.val ≤ Usize.max := by
    have hp := Slice.property k
    rw [hk] at hp
    rw [h1u]
    omega
  have h3max : (1#usize).val * dv.val ≤ Usize.max := by
    have hp := Slice.property v
    rw [hv] at hp
    rw [h1u]
    omega
  obtain ⟨m1, hm1, hm1v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := dk) (y := dv) hsmax)
  obtain ⟨m2, hm2, hm2v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := 1#usize) (y := dk) h2max)
  obtain ⟨m3, hm3, hm3v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := 1#usize) (y := dv) h3max)
  have hsl : Slice.len s = m1 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm1v]; exact hs)
  have hql : Slice.len q = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v, h1u, hq, one_mul])
  have hkl : Slice.len k = m2 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm2v, h1u, hk, one_mul])
  have hvl : Slice.len v = m3 :=
    UScalar.eq_of_val_eq (by simp only [Slice.len_val, hm3v, h1u, hv, one_mul])
  have gde : ¬((Slice.len decay != 1#usize) = true) :=
    usize_not_bne_true (UScalar.val_eq_of_eq hlen_de)
  have gbe : ¬((Slice.len beta != 1#usize) = true) :=
    usize_not_bne_true (UScalar.val_eq_of_eq hlen_be)
  have gne1 : ¬((Slice.len s != m1) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hsl)
  have gne2 : ¬((Slice.len q != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hql)
  have gne3 : ¬((Slice.len k != m2) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hkl)
  have gne4 : ¬((Slice.len v != m3) = true) := usize_not_bne_true (UScalar.val_eq_of_eq hvl)
  have gcl : ¬(c ≤ 0#i64) := by
    intro hcz
    have hc' := (IScalar.le_equiv c (0#i64)).1 hcz
    rw [i64_zero_val] at hc'
    omega
  have h0lt : 0 < decay.val.length := by rw [hde]; decide
  have h0ltb : 0 < beta.val.length := by rw [hbe]; decide
  obtain ⟨xd, hxd, hxdv⟩ := WP.spec_imp_exists (Slice.index_usize_spec decay 0#usize h0lt)
  obtain ⟨xb, hxb, hxbv⟩ := WP.spec_imp_exists (Slice.index_usize_spec beta 0#usize h0ltb)
  have hxd' : xd = decay.val.getD 0 0#i64 := by
    rw [hxdv, List.getD_eq_getElem _ _ h0lt]
    rfl
  have hxb' : xb = beta.val.getD 0 0#i64 := by
    rw [hxbv, List.getD_eq_getElem _ _ h0ltb]
    rfl
  rw [mixer.delta_head_chunk, if_neg g0, if_neg gmax, if_neg gde, if_neg gbe, if_neg gdk,
    if_neg gdv]
  rw [hm1]
  simp only [bind_tc_ok]
  rw [if_neg gne1]
  rw [hm2]
  simp only [bind_tc_ok]
  rw [if_neg gne2, if_neg gne3]
  rw [hm3]
  simp only [bind_tc_ok]
  rw [if_neg gne4, if_neg gcl]
  simp only [bind_tc_ok, hscan, if_true, hxd, hxd', hxb, hxb']

#print axioms word_delta_head_chunk_zero
#print axioms word_delta_head_chunk_too_long
#print axioms word_delta_head_chunk_bad_decay
#print axioms word_delta_head_chunk_bad_beta
#print axioms word_delta_head_chunk_zero_dk
#print axioms word_delta_head_chunk_zero_dv
#print axioms word_delta_head_chunk_bad_s_len
#print axioms word_delta_head_chunk_bad_q_len
#print axioms word_delta_head_chunk_bad_k_len
#print axioms word_delta_head_chunk_bad_v_len
#print axioms word_delta_head_chunk_nonpos_c
#print axioms word_delta_head_chunk_entry_bound
#print axioms word_delta_head_chunk_one_eq_step_ref

end apeiron_word
