/-
  `Serve/Block/R4/Ffn5.lean` — the block body `chart.quant_act_grouped_loop0.body` of the Q8
  activation quantiser `chart.quant_act` (`nous/src/engine/chart/mod.rs:284`), composed from the lane
  loop of `Serve/Block/Ffn4.lean`, the absmax/scale references of `Serve/Block/Ffn3.lean` and the
  grouped part loop `chart.quant_act_grouped_loop0_loop1` at `group = 1`.

  `Serve/Block/Ffn4.lean` §2 refined the lane loop `chart.quant_act_grouped_loop0_loop1_loop0` to
  `ffn4LaneStep`, leaving `chart.quant_act_grouped_loop0`, `chart.quant_act_grouped` and
  `chart.QuantAct.dequantizes` open. This file closes the block body at `group = 1`; `group > 1`
  runs `run = group` lanes per scale and is not covered here.

  Group coverage:
  * `chart.quant_act_grouped_loop0_loop1` (the part loop) — §1b `ffn5_loop1_single`: at `run = 1` it
    is one `cont` turn that pushes the block scale and runs the lane loop over
    `[block·ACT_QK, block·ACT_QK + take)`, where `take = min ACT_QK (len x - block·ACT_QK)`.
  * `chart.quant_act_grouped_loop0.body` — §2 the turn arm `word_quant_act_loop0_body_ok`: it
    determines `base = block·ACT_QK`, `run = 1`, `end = min ((block+1)·ACT_QK) (len x)`, the absmax
    (`ffn3AbsMaxRef`), the power-of-two scale (`ffn3ScaleLeast`), takes the non-refusing branch
    (unreachable refusal, §2), and returns the lane loop's codes as the reference `ffn5BlockStep`;
    §2 the refusing arm `word_quant_act_loop0_body_refuses` and the two stopping arms.

  Reference: `ffn5Take` (the lanes a block offers), `ffn5ScaleLeast` (per-block absmax scale, from
  `Serve/Block/Ffn3.lean`), `ffn5BlockStep` (the scale pushed and the round-to-nearest lane codes
  `ffn4LaneStep` of `Serve/Block/Ffn4.lean`).

  Open in this file, not yet proved (the residual of this task):
  * `chart.quant_act_grouped_loop0` (`ApeironWord:10578`), the block loop: it needs a
    `loop.spec_decr_nat` over the block counter with an invariant relating the accumulated
    `scales`/`codes` to a recursive block reference, including the early stop when the refusing arm
    or a lane refusal clears the flag (`word_quant_act_loop0_body_refuses`, `ffn5_block_body_stop`
    supply the arms);
  * `chart.quant_act_grouped` (`ApeironWord:10591`): `Vec::with_capacity`, `Usize.div_ceil`, the
    group `max`, the block loop and the `QuantAct.dequantizes` guard;
  * `chart.QuantAct.dequantizes` (`ApeironWord:10387`) and its nested loops
    (`dequantizes_loop0`, `dequantizes_loop0_loop0`): the `scale·127` overflow guard and the
    per-lane `scale·code` overflow check, not attempted here.
  * `group > 1`: the part loop's `run > 1` turns are not refined here; `run = 1` is the
    `chart.quant_act` instance.

  Boundaries, with reason:
  * `core.num.I64.unsigned_abs` and `core.ops.range.RangeInclusive.contains` — the two externals
    `Serve/Block/Ffn3.lean` §7 names. The lane code family is the hypothesis `hinner` (as in
    `Serve/Block/Ffn4.lean` §1/§2); no proof step invokes an axiom.
  * the `F32`/`AVX2` bodies, `swiglu_one_f32_scalar`, the pool dispatch
    (`chart.pool.chunks.for_vec_chunks`) and the `unsafe` pointer writes: named boundaries, skipped.

  Trust boundary: nothing here covers rustc/LLVM codegen, the `unsafe` pointer writes, the `F32`
  arithmetic, the pool dispatch, the growable `Vec` allocation, or the two externals above. The
  statements are about the Aeneas-extracted bodies over the model `Slice`, `Vec` and word scalars.
-/

import ApeironWord
import Serve.Block.Ffn4

set_option autoImplicit false
set_option warningAsError true
set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySimpa false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false

namespace apeiron_word

open Aeneas Aeneas.Std Result ControlFlow Error

/-! ## §0 · Word helpers -/

/-- `chart.ACT_QK` is `32`. -/
theorem ffn5_act_qk : chart.ACT_QK = (32#usize : Std.Usize) := by
  unfold chart.ACT_QK; rfl

/-- `chart.ACT_QK.val = 32`. -/
theorem ffn5_act_qk_val : chart.ACT_QK.val = 32 := by
  rw [ffn5_act_qk]; rfl

/-- `i64::MAX` as `|i64::MAX|` in `u64` is `2^63 - 1`. -/
theorem ffn5_i64max_abs_val :
    (⟨BitVec.ofNat 64 core.num.I64.MAX.val.natAbs⟩ : Std.U64).val = 2 ^ 63 - 1 := by
  decide

/-- Adding the zero word is the identity: `x + 0 = ok x`. -/
theorem ffn5_add_zero (x : Std.Usize) : x + 0#usize = ok x := by
  obtain ⟨y, hy, hyv⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := x) (y := 0#usize) (by
      show x.val + (0#usize : Std.Usize).val ≤ Usize.max
      rw [show (0#usize : Std.Usize).val = 0 from rfl, Nat.add_zero]
      scalar_tac))
  have hxy : y = x := UScalar.eq_of_val_eq (by simpa using hyv)
  subst hxy
  exact hy

/-- `0 + 1 = ok 1` on `usize`. -/
theorem ffn5_zero_add_one : (0#usize : Std.Usize) + 1#usize = ok 1#usize := by
  obtain ⟨y, hy, hyv⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := 0#usize) (y := 1#usize) (by
      show (0#usize : Std.Usize).val + (1#usize : Std.Usize).val ≤ Usize.max
      rw [show (0#usize : Std.Usize).val = 0 from rfl,
        show (1#usize : Std.Usize).val = 1 from rfl]
      scalar_tac))
  have hy1 : y = 1#usize := UScalar.eq_of_val_eq (by simpa using hyv)
  subst hy1
  exact hy

/-! ## §1 · The block reference

One block `b` offers the lanes `base, …, base + take - 1` with `base = b·ACT_QK` and
`take = min ACT_QK (len x - base)`; the scale is the least power of two at least `⌈absmax/127⌉`
(`ffn3ScaleLeast`, `Serve/Block/Ffn3.lean`), and each lane contributes the round-to-nearest code
`ffn4LaneStep` (`Serve/Block/Ffn4.lean`). -/

/-- The lanes a block offers: `min ACT_QK (len - base)`, `0` when `base` is past the end. -/
def ffn5Take (len base : Nat) : Nat := min 32 (len - base)

/-- The scale value one block selects, as a natural: `2^k` where `ffn3ScaleLeast (ffn3Need absmax) k`
holds, and `0` at `absmax = 0`. Stated as the least power of two, not the search loop. -/
def ffn5ScaleLeast (absmax : Nat) (s : Nat) : Prop :=
  (absmax = 0 ∧ s = 0) ∨ ∃ k : Nat, ffn3ScaleLeast (ffn3Need absmax) k ∧ s = 2 ^ k

/-- One block's contribution: the scale is appended to the scale list and the reference per-lane
codes to the code list, with the running flag. Temporal cost `O(take)` appends; spatial `O(take)`. -/
def ffn5BlockStep (scales : List Std.I64) (codes : List Std.I8) (scale : Std.I64)
    (codeOf : Nat → Bool × Std.I8) (l0 n : Nat) : List Std.I64 × List Std.I8 × Bool :=
  (scales ++ [scale], codes ++ (ffn4LaneStep codeOf l0 n).1, (ffn4LaneStep codeOf l0 n).2)

/-- Unfolding of `ffn5BlockStep`. -/
theorem ffn5BlockStep_eq (scales : List Std.I64) (codes : List Std.I8) (scale : Std.I64)
    (codeOf : Nat → Bool × Std.I8) (l0 n : Nat) :
    ffn5BlockStep scales codes scale codeOf l0 n
      = (scales ++ [scale], codes ++ (ffn4LaneStep codeOf l0 n).1,
         (ffn4LaneStep codeOf l0 n).2) := rfl

/-! ## §1b · The part loop `chart.quant_act_grouped_loop0_loop1` at `run = 1`

`nous/src/engine/chart/mod.rs:315-349`. The part loop pushes one scale per part and runs the lane loop
over each part's block. At `run = 1` it is one `cont` turn from part `0`: push the scale, run the
lane loop over `[block·ACT_QK, block·ACT_QK + take)` with `take = min ACT_QK (len x - block·ACT_QK)`,
advance to part `1`, and stop. -/

/-- **The part loop's turn at `part = 0`.** With `run = 1`, the block's `base = block·ACT_QK`, the
inner `take`, the push and the lane-loop outcome, the body pushes the scale, runs the lane loop and
advances to part `1`. -/
theorem ffn5_loop1_body_turn (x : Slice Std.I64) (scales1 : alloc.vec.Vec Std.I64)
    (scales : alloc.vec.Vec Std.I64) (codes codes1 : alloc.vec.Vec Std.I8)
    (block run : Std.Usize) (scale : Std.I64) (s : Std.U64) (pow2 : Bool)
    (shift : Std.U32) (mask : Std.U64) (base j take : Std.Usize) (ok2 : Bool)
    (part : Std.Usize) (ok1 : Bool)
    (hrun : run.val = 1) (hpart : part.val = 0) (hok : ok1 = true)
    (hbase : block * chart.ACT_QK = ok base)
    (hlen : Slice.len x - base = ok j)
    (htake : core.cmp.Ord.min.trait_default core.cmp.OrdUsize chart.ACT_QK j = ok take)
    (hpush : scales.push scale = ok scales1)
    (hlane : chart.quant_act_grouped_loop0_loop1_loop0 x codes true s pow2 shift mask base take 0#usize
      = ok (codes1, ok2)) :
    chart.quant_act_grouped_loop0_loop1.body x block run scale s pow2 shift mask scales codes ok1 part
      = ok (ControlFlow.cont (scales1, codes1, ok2, 1#usize)) := by
  have hp : part = 0#usize := UScalar.eq_of_val_eq (by rw [hpart]; rfl)
  subst hp
  subst hok
  unfold chart.quant_act_grouped_loop0_loop1.body
  rw [if_pos (by
    rw [UScalar.lt_equiv, show (0#usize : Std.Usize).val = 0 from rfl, hrun]; omega)]
  rw [if_pos rfl]
  rw [ffn5_add_zero]; simp only [bind_tc_ok]
  rw [hbase]; simp only [bind_tc_ok]
  rw [hlen]; simp only [bind_tc_ok]
  rw [htake]; simp only [bind_tc_ok]
  rw [hpush]; simp only [bind_tc_ok]
  rw [hlane]
  rw [ffn5_zero_add_one]
  simp only [bind_tc_ok]
  rfl

/-- **The part loop's turn at or past `run`.** With `part` not below `run`, the body stops with the
current state. -/
theorem ffn5_loop1_body_done (x : Slice Std.I64) (block run : Std.Usize) (scale : Std.I64)
    (s : Std.U64) (pow2 : Bool) (shift : Std.U32) (mask : Std.U64)
    (scales : alloc.vec.Vec Std.I64) (codes : alloc.vec.Vec Std.I8) (ok1 : Bool)
    (part : Std.Usize) (hge : ¬ part.val < run.val) :
    chart.quant_act_grouped_loop0_loop1.body x block run scale s pow2 shift mask scales codes ok1 part
      = ok (ControlFlow.done (scales, codes, ok1)) := by
  unfold chart.quant_act_grouped_loop0_loop1.body
  rw [if_neg (by rw [UScalar.lt_equiv]; exact hge)]

/-- **The part loop at `run = 1`.** With `run = 1`, the block's `base = block·ACT_QK` in range, the
inner `take` and push as the loop computes them, and the lane loop's outcome at `part = 0`, the part
loop from part `0` returns the pushed scale and the lane codes. `proved` relative to the lane-loop
hypotheses. -/
theorem ffn5_loop1_single (x : Slice Std.I64) (scales1 : alloc.vec.Vec Std.I64)
    (scales : alloc.vec.Vec Std.I64) (codes codes1 : alloc.vec.Vec Std.I8)
    (block run : Std.Usize) (scale : Std.I64) (s : Std.U64) (pow2 : Bool)
    (shift : Std.U32) (mask : Std.U64) (base j take : Std.Usize) (ok2 : Bool)
    (hrun : run.val = 1)
    (hbase : block * chart.ACT_QK = ok base)
    (hlen : Slice.len x - base = ok j)
    (htake : core.cmp.Ord.min.trait_default core.cmp.OrdUsize chart.ACT_QK j = ok take)
    (hpush : scales.push scale = ok scales1)
    (hlane : chart.quant_act_grouped_loop0_loop1_loop0 x codes true s pow2 shift mask base take 0#usize
      = ok (codes1, ok2)) :
    chart.quant_act_grouped_loop0_loop1 x scales codes block true run scale s pow2 shift mask 0#usize
      = ok (scales1, codes1, ok2) := by
  have hspec :
      chart.quant_act_grouped_loop0_loop1 x scales codes block true run scale s pow2 shift mask 0#usize
        ⦃ out => out = (scales1, codes1, ok2) ⦄ := by
    unfold chart.quant_act_grouped_loop0_loop1
    apply loop.spec_decr_nat
      (measure := fun st : (alloc.vec.Vec Std.I64) × (alloc.vec.Vec Std.I8) × Bool × Std.Usize =>
        run.val - st.2.2.2.val)
      (inv := fun st : (alloc.vec.Vec Std.I64) × (alloc.vec.Vec Std.I8) × Bool × Std.Usize =>
        st.2.2.2.val ≤ run.val ∧
        (st.2.2.2.val = 0 → st.1 = scales ∧ st.2.1 = codes ∧ st.2.2.1 = true) ∧
        (st.2.2.2.val = 1 → st.1 = scales1 ∧ st.2.1 = codes1 ∧ st.2.2.1 = ok2))
      (post := fun out : (alloc.vec.Vec Std.I64) × (alloc.vec.Vec Std.I8) × Bool =>
        out = (scales1, codes1, ok2))
    · rintro ⟨scales', codes', ok1, part⟩ ⟨hle, hz, hone⟩
      dsimp only at hle hz hone ⊢
      by_cases hlt : part.val < run.val
      · have hp : part.val = 0 := by rw [hrun] at hlt; omega
        obtain ⟨hs, hc, hok⟩ := hz hp
        rw [hs, hc, hok]
        rw [ffn5_loop1_body_turn x scales1 scales codes codes1 block run scale s pow2 shift mask
          base j take ok2 part true hrun hp rfl hbase hlen htake hpush hlane, WP.spec_ok]
        refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
        · change (1#usize : Std.Usize).val ≤ run.val
          rw [show (1#usize : Std.Usize).val = 1 from rfl, hrun]
        · intro h1
          have h1' : (1#usize : Std.Usize).val = 0 := h1
          rw [show (1#usize : Std.Usize).val = 1 from rfl] at h1'
          omega
        · intro _; exact ⟨rfl, rfl, rfl⟩
        · change run.val - 1 < run.val - part.val
          rw [hrun, hp]; omega
      · have hp : part.val = 1 := by rw [hrun] at hlt; omega
        obtain ⟨hs, hc, hok⟩ := hone hp
        rw [ffn5_loop1_body_done x block run scale s pow2 shift mask scales' codes' ok1 part hlt,
          WP.spec_ok]
        rw [hs, hc, hok]
    · refine ⟨?_, ?_, ?_⟩
      · rw [show (0#usize : Std.Usize).val = 0 from rfl, hrun]
        exact Nat.zero_le 1
      · intro _
        exact ⟨rfl, rfl, rfl⟩
      · intro h
        rw [show (0#usize : Std.Usize).val = 0 from rfl] at h
        omega
  obtain ⟨out, hout, houtv⟩ := WP.spec_imp_exists hspec
  rw [houtv] at hout
  exact hout

/-! ## §2 · The block body `chart.quant_act_grouped_loop0.body`

`nous/src/engine/chart/mod.rs:284-352`. On `block < blocks` with the running flag set the body computes
`run = min group (blocks - block)` (one, at `group = 1`), `base = block · ACT_QK`,
`end = min ((block + run) · ACT_QK) (len x)`, the absmax of the segment, the scale, and — when the
scale does not exceed `|i64::MIN|` — runs the part loop, which pushes the scale and the lane codes and
advances by `run`. -/

/-- **The external behaviour of `i64::unsigned_abs`.** `core.num.I64.unsigned_abs` (defined in the
model `Aeneas/Std/Num2.lean`) returns the magnitude as a `u64`; the statements below carry this as
the named hypothesis `Serve/Block/Ffn3.lean` uses, so the block proofs invoke no axiom. -/
theorem ffn5_unsigned_abs_ok (z : Std.I64) :
    ∃ u : Std.U64, core.num.I64.unsigned_abs z = ok u ∧ u.val = z.val.natAbs := by
  refine ⟨⟨BitVec.ofNat 64 z.val.natAbs⟩, core.num.I64.unsigned_abs_val z, ?_⟩
  have hb := z.hBounds
  rw [IScalarTy.I64_numBits_eq] at hb
  norm_num at hb
  have h1 : z.val.natAbs < 2 ^ 64 := by
    have habs : |z.val| ≤ 2 ^ 63 := by
      rw [abs_le]; exact ⟨hb.1, le_of_lt hb.2⟩
    rw [Int.abs_eq_natAbs] at habs
    have : (z.val.natAbs : ℤ) < 2 ^ 64 := by omega
    omega
  simp only [UScalar.val, BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt h1

/-- **One `chart.quant_act_grouped_loop0.body` turn at `group = 1`.** With `block < blocks`, the
segment inside `x`, enough capacity, and the lane code family `hinner`, the body determines
`run = 1`, `base = block · ACT_QK`, `end = min ((block + 1) · ACT_QK) (len x)`, the absmax
`ffn3AbsMaxRef`, and a scale `s` (a power of two at least `⌈absmax/127⌉`), takes the non-refusing
branch (unreachable refusal because `s ≤ 2^62`), pushes the scale `cast_signed s` and runs the lane
loop. The result refines `ffn5BlockStep`: `scales1.val` is `scales.val` followed by the scale,
`codes1.val` is `codes.val` followed by the reference codes and `ok2` is the reference flag.
`proved` relative to `hinner` (the opaque externals). -/
theorem word_quant_act_loop0_body_ok (x : Slice Std.I64) (blocks : Std.Usize)
    (scales : alloc.vec.Vec Std.I64) (codes : alloc.vec.Vec Std.I8) (block : Std.Usize)
    (codeOf : Nat → Bool × Std.I8)
    (hblock : block.val < blocks.val)
    (hmul : block.val * 32 ≤ Usize.max)
    (hadd : block.val + 1 ≤ Usize.max)
    (hmul2 : (block.val + 1) * 32 ≤ Usize.max)
    (hlen : block.val * 32 ≤ (Slice.len x).val)
    (hscap : scales.val.length < Usize.max)
    (hcap : codes.val.length + ffn5Take (Slice.len x).val (block.val * 32) < Usize.max)
    (hinner : ∀ (s : Std.U64) (pow2 : Bool) (shift : Std.U32) (mask : Std.U64)
        (lane : Std.Usize) (v : Std.I64),
      (if s = 0#u64 then ok (true, 0#i8)
       else
        do
        let m ← core.num.I64.unsigned_abs v
        let (quotient, remainder) ← chart.act_quot_rem m s pow2 shift mask
        let i1 ← 2#u64 * remainder
        let i2 ← lift (core.convert.num.FromU64Bool.from (i1 >= s))
        let magnitude ← quotient + i2
        let signed ←
          if v < 0#i64
          then
            do
            let i3 ← I128.Insts.CoreConvertFromU64.from magnitude
            -. i3
          else I128.Insts.CoreConvertFromU64.from magnitude
        let ri ← core.ops.range.RangeInclusive.new (-127)#i128 127#i128
        let b ←
          core.ops.range.RangeInclusive.contains core.cmp.PartialOrdI128
            core.cmp.PartialOrdI128 core.cmp.PartialOrdI128 ri signed
        let i3 ← if b
                   then ok (IScalar.cast .I8 signed)
                   else ok 0#i8
        ok (b, i3)) = ok (codeOf lane.val)) :
    ∃ scales1 : alloc.vec.Vec Std.I64, ∃ codes1 : alloc.vec.Vec Std.I8,
      ∃ ok2 : Bool, ∃ block1 : Std.Usize,
      chart.quant_act_grouped_loop0.body x blocks 1#usize scales codes block true
        = ok (ControlFlow.cont (scales1, codes1, block1, ok2)) ∧
      block1.val = block.val + 1 ∧ scales1.val.length = scales.val.length + 1 ∧
      codes1.val = codes.val ++ (ffn4LaneStep codeOf 0
        (ffn5Take (Slice.len x).val (block.val * 32))).1 ∧
      ok2 = (ffn4LaneStep codeOf 0 (ffn5Take (Slice.len x).val (block.val * 32))).2 := by
  -- `i = blocks - block`, `run = min 1 i = 1`
  obtain ⟨i, hi, hiv⟩ := WP.spec_imp_exists
    (Usize.sub_spec (x := blocks) (y := block) (le_of_lt hblock))
  obtain ⟨run, hrun, hrunv⟩ := ordUsize_min_spec 1#usize i
  have hrun1 : run.val = 1 := by
    rw [hrunv, show (1#usize : Std.Usize).val = 1 from rfl, hiv.1]
    exact Nat.min_eq_left (by omega)
  -- `base = block · ACT_QK`
  obtain ⟨base, hbase, hbasev⟩ := WP.spec_imp_exists
    (Usize.mul_spec (x := block) (y := chart.ACT_QK) (by rw [ffn5_act_qk_val]; exact hmul))
  have hbasev' : base.val = block.val * 32 := by rw [hbasev, ffn5_act_qk_val]
  -- `i1 = block + run`, `i2 = i1 · ACT_QK`, `end = min i2 (len x)`
  obtain ⟨i1, hi1, hi1v⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := block) (y := run) (by rw [hrun1]; exact hadd))
  have hi1v' : i1.val = block.val + 1 := by rw [hi1v, hrun1]
  obtain ⟨i2, hi2, hi2v⟩ := WP.spec_imp_exists
    (Usize.mul_spec (x := i1) (y := chart.ACT_QK)
      (by rw [hi1v', ffn5_act_qk_val]; exact hmul2))
  have hi2v' : i2.val = (block.val + 1) * 32 := by rw [hi2v, ffn5_act_qk_val, hi1v']
  obtain ⟨e, he, hev⟩ := ordUsize_min_spec i2 (Slice.len x)
  have hev' : e.val = Nat.min ((block.val + 1) * 32) (Slice.len x).val := by rw [hev, hi2v']
  -- the segment `[base, end)` is inside `x`
  have hstart : base.val ≤ e.val := by
    rw [hev', hbasev']
    exact le_min (by omega) hlen
  have hend : e.val ≤ x.val.length := by
    rw [hev']
    exact le_trans (Nat.min_le_right _ _) (le_of_eq (Slice.len_val x))
  obtain ⟨absmax, habsmax, _⟩ := WP.spec_imp_exists
    (ffn3_absmax_loop_spec x base e ffn5_unsigned_abs_ok hstart hend)
  -- the scale is a power of two at most `2^62`, so the refusing branch is unreachable
  obtain ⟨o, ho, hok⟩ := word_act_scale_ok absmax
  have ho_some : ∃ s0 : Std.U64, o = some s0 ∧ s0.val ≤ 2 ^ 62 := by
    rcases hok with ⟨_, hs0⟩ | ⟨_, s0, k, hsome, hk, hsv, _⟩
    · exact ⟨0#u64, hs0, by norm_num⟩
    · exact ⟨s0, hsome, by rw [hsv]; exact Nat.pow_le_pow_right (by norm_num) hk⟩
  obtain ⟨s, hos, hsle⟩ := ho_some
  rw [hos] at ho
  -- the lane loop's sub-values
  obtain ⟨scales1, hpush, hpushv⟩ := WP.spec_imp_exists
    (alloc.vec.Vec.push_spec scales ⟨s.bv⟩ hscap)
  obtain ⟨s2, hs2, _⟩ := ffn5_unsigned_abs_ok ⟨s.bv⟩
  obtain ⟨pow2, hpow2, _⟩ := WP.spec_imp_exists
    (show core.num.U64.is_power_of_two s2 ⦃ p => p = decide s2.val.isPowerOfTwo ⦄ from by
      rw [core.num.U64.is_power_of_two_val]; exact (WP.spec_ok _).mpr rfl)
  obtain ⟨shift, hshift, _⟩ := WP.spec_imp_exists
    (show core.num.U64.trailing_zeros s2 ⦃ u => u = ⟨BitVec.ofNat 32 (numGap_trailingZeros s2.bv)⟩ ⦄
      from by rw [core.num.U64.trailing_zeros_val]; exact (WP.spec_ok _).mpr rfl)
  -- the lane loop's inner `take`
  obtain ⟨j, hj, hjv⟩ := WP.spec_imp_exists
    (Usize.sub_spec (x := Slice.len x) (y := base) (by rw [hbasev']; exact hlen))
  obtain ⟨take, htake, htakev⟩ := ordUsize_min_spec chart.ACT_QK j
  have htakev' : take.val = ffn5Take (Slice.len x).val (block.val * 32) := by
    rw [htakev, ffn5_act_qk_val, ffn5Take, hjv.1, hbasev']
  have hbound : base.val + take.val ≤ x.val.length := by
    have h1 : take.val ≤ (Slice.len x).val - base.val := by
      rw [htakev', ffn5Take, hbasev']; exact Nat.min_le_right 32 _
    have h2 : base.val ≤ (Slice.len x).val := by rw [hbasev']; exact hlen
    have h3 : (Slice.len x).val = x.val.length := Slice.len_val x
    omega
  have hcap' : codes.val.length + take.val < Usize.max := by rw [htakev']; exact hcap
  have hl0 : (0#usize : Std.Usize).val ≤ take.val := by
    rw [show (0#usize : Std.Usize).val = 0 from rfl]; exact Nat.zero_le _
  obtain ⟨codes1, ok2, hlane, hlane2, hlane1⟩ :=
    ffn4_lane_loop_ok x base take s2 pow2 shift (core.num.U64.wrapping_sub s2 1#u64) codes
      codeOf 0#usize hbound hcap' hl0
      (hinner s2 pow2 shift (core.num.U64.wrapping_sub s2 1#u64))
  -- the part loop at run = 1
  have hloop1 := ffn5_loop1_single x scales1 scales codes codes1 block run ⟨s.bv⟩ s2 pow2 shift
    (core.num.U64.wrapping_sub s2 1#u64) base j take ok2 hrun1 hbase hj htake hpush hlane
  -- the body equation (the final `block + run` is the same term as `i1`)
  have hbody : chart.quant_act_grouped_loop0.body x blocks 1#usize scales codes block true
      = ok (ControlFlow.cont (scales1, codes1, i1, ok2)) := by
    unfold chart.quant_act_grouped_loop0.body
    rw [if_pos (by rw [UScalar.lt_equiv]; exact hblock)]
    rw [if_pos rfl]
    rw [hi]; simp only [bind_tc_ok]
    rw [hrun]; simp only [bind_tc_ok]
    rw [hbase]; simp only [bind_tc_ok]
    rw [hi1]; simp only [bind_tc_ok]
    rw [hi2]; simp only [bind_tc_ok]
    rw [he]; simp only [bind_tc_ok]
    rw [habsmax]; simp only [bind_tc_ok]
    rw [ho]; simp only [bind_tc_ok]
    simp only [core.option.Option.unwrap_or_some, lift, bind_tc_ok]
    rw [core.num.I64.unsigned_abs_val]; simp only [bind_tc_ok]
    rw [if_neg (by rw [gt_iff_lt, UScalar.lt_equiv, ffn5_i64max_abs_val]; omega)]
    have hcast : core.num.U64.cast_signed s = ok ⟨s.bv⟩ := rfl
    rw [hcast]; simp only [bind_tc_ok]
    rw [hs2]; simp only [bind_tc_ok]
    rw [hpow2]; simp only [bind_tc_ok]
    rw [hshift]; simp only [lift, bind_tc_ok]
    rw [hloop1]; simp only [bind_tc_ok]
    rfl
  refine ⟨scales1, codes1, ok2, i1, hbody, ?_, ?_, ?_, ?_⟩
  · rw [hi1v, hrun1]
  · rw [hpushv]; simp
  · simpa only [show (0#usize : Std.Usize).val = 0 from rfl, Nat.sub_zero, htakev'] using hlane1
  · simpa only [show (0#usize : Std.Usize).val = 0 from rfl, Nat.sub_zero, htakev'] using hlane2

/-- **The refusing arm of `chart.quant_act_grouped_loop0.body`.** When the block's scale `s` exceeds
`|i64::MIN|` the body takes the refusing branch: it drops the block's scale and codes, clears the
flag and advances the block counter by `run`, so the result refines the refusing `ffn5BlockStep` (no
scale appended, no codes). Unreachable from `chart.quant_act`: `word_quant_act_loop0_body_ok` shows
the scale is at most `2^62`. -/
theorem word_quant_act_loop0_body_refuses (x : Slice Std.I64) (blocks : Std.Usize)
    (scales : alloc.vec.Vec Std.I64) (codes : alloc.vec.Vec Std.I8) (block : Std.Usize)
    (i run base i1 i2 e : Std.Usize) (absmax s : Std.U64)
    (hblock : block.val < blocks.val)
    (hsub : blocks - block = ok i)
    (hmin : core.cmp.Ord.min.trait_default core.cmp.OrdUsize 1#usize i = ok run)
    (hbase : block * chart.ACT_QK = ok base)
    (hi1 : block + run = ok i1)
    (hi2 : i1 * chart.ACT_QK = ok i2)
    (he : core.cmp.Ord.min.trait_default core.cmp.OrdUsize i2 (Slice.len x) = ok e)
    (habsmax : chart.quant_act_grouped_loop0_loop0 x e 0#u64 base = ok absmax)
    (hscale : kern.pow2.act_scale absmax = ok (some s))
    (hgt : 2 ^ 63 - 1 < s.val)
    (hi1v : i1.val = block.val + run.val)
    (hadd : block.val + run.val ≤ Usize.max) :
    ∃ block1 : Std.Usize,
      chart.quant_act_grouped_loop0.body x blocks 1#usize scales codes block true
        = ok (ControlFlow.cont (scales, codes, block1, false)) ∧
      block1.val = block.val + run.val := by
  refine ⟨i1, ?_, hi1v⟩
  · unfold chart.quant_act_grouped_loop0.body
    rw [if_pos (by rw [UScalar.lt_equiv]; exact hblock)]
    rw [if_pos rfl]
    rw [hsub]; simp only [bind_tc_ok]
    rw [hmin]; simp only [bind_tc_ok]
    rw [hbase]; simp only [bind_tc_ok]
    rw [hi1]; simp only [bind_tc_ok]
    rw [hi2]; simp only [bind_tc_ok]
    rw [he]; simp only [bind_tc_ok]
    rw [habsmax]; simp only [bind_tc_ok]
    rw [hscale]; simp only [bind_tc_ok]
    simp only [core.option.Option.unwrap_or_some, lift, bind_tc_ok]
    rw [core.num.I64.unsigned_abs_val]; simp only [bind_tc_ok]
    rw [if_pos (by rw [gt_iff_lt, UScalar.lt_equiv, ffn5_i64max_abs_val]; exact hgt)]

/-- **One `chart.quant_act_grouped_loop0.body` turn at or past the stopping bound.** -/
theorem ffn5_block_body_done (x : Slice Std.I64) (blocks : Std.Usize)
    (scales : alloc.vec.Vec Std.I64) (codes : alloc.vec.Vec Std.I8) (block : Std.Usize)
    (ok1 : Bool) (hge : ¬ block.val < blocks.val) :
    chart.quant_act_grouped_loop0.body x blocks 1#usize scales codes block ok1
      = ok (ControlFlow.done (scales, codes, ok1)) := by
  unfold chart.quant_act_grouped_loop0.body
  rw [if_neg (by rw [UScalar.lt_equiv]; exact hge)]

/-- **One `chart.quant_act_grouped_loop0.body` turn after a cleared flag.** -/
theorem ffn5_block_body_stop (x : Slice Std.I64) (blocks : Std.Usize)
    (scales : alloc.vec.Vec Std.I64) (codes : alloc.vec.Vec Std.I8) (block : Std.Usize)
    (hblock : block.val < blocks.val) :
    chart.quant_act_grouped_loop0.body x blocks 1#usize scales codes block false
      = ok (ControlFlow.done (scales, codes, false)) := by
  unfold chart.quant_act_grouped_loop0.body
  rw [if_pos (by rw [UScalar.lt_equiv]; exact hblock)]
  rw [if_neg (by decide)]

/-- Non-vacuity of §1/§2: the reference reaches a concrete input — a two-word block at `2^2` and
the round-to-nearest codes of the constant flag `true`/code `3`. -/
example : ffn5Take 2 0 = 2 ∧
    ffn5BlockStep [1#i64] [] 4#i64 (fun _ => (true, 3#i8)) 0 2
      = ([1#i64, 4#i64], [3#i8, 3#i8], true) := by
  refine ⟨by decide, ?_⟩
  unfold ffn5BlockStep
  rfl

end apeiron_word
