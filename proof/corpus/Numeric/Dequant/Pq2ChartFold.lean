/-
The PQ2_0 chart fold on the extraction basis: the code order of the extracted block reader and
the reference the extracted `chart_fold_pq2_row` is proved against.

`pq2_0_block` fills its 32-byte `qs` image from the 34-byte PQ2_0 block and returns
`(d, qs)`; this module names the order the chart fold reads it in: weight `4m + l` sits at
bits `2l..2l+2` of `qs` byte `m`. It is the extraction-basis statement, not a restatement of
the packing formula: it is proved from `pq2_0_block_ok` and the reference `pq2_0Code`.

No `sorry`, no `axiom`, no `decide` over an extracted body.
-/
import Numeric.Dequant.Q1Q2Block
import WordRefinement

set_option linter.apeiron.notation false
set_option linter.apeiron.citation false

namespace apeiron_word

open Aeneas Aeneas.Std Result

noncomputable section

/-- **`pq2_code_order`.** On a whole 34-byte block with a finite `f16` scale, the extracted
`pq2_0_block` returns `(d, qs)` with weight `4m + l` at bits `2l..2l+2` of byte `m`:
`(qs[m] >>> 2l) &&& 3 = pq2_0Code raw block (4m + l)`. -/
theorem pq2_code_order (raw : Slice U8) (block : Usize)
    (hlen : block.val * 34 + 34 ≤ raw.val.length)
    (hd : f16Exp (f16LeHalf raw (34 * block.val)) ≠ 31) :
    ∃ (d : I64) (qs : Array U8 32#usize),
      dequant.lowbit.pq2_0_block raw block = ok (.Ok (d, qs)) ∧
      ∀ (m l : ℕ) (hm : m < 32) (_hl : l < 4),
        ((qs.val[m]'(by rw [Array.property qs]; exact hm)).val >>> (2 * l)) &&& 3 =
          pq2_0Code raw block.val (4 * m + l) := by
  obtain ⟨d, qs, hok, _hdval, hqs⟩ := pq2_0_block_ok raw block hlen hd
  refine ⟨d, qs, hok, ?_⟩
  intro m l hm hl
  have hmlt : m < qs.val.length := by rw [Array.property qs]; exact hm
  have hq := hqs m hm
  rw [getD_of_lt (l := qs.val) hmlt] at hq
  rw [hq]
  unfold pq2_0Code
  rw [show (4 * m + l) / 4 = m by omega, show (4 * m + l) % 4 = l by omega]

/-! ## The reference -/

/-- The signed code of lane `i` of a PQ2_0 row: `q_i − 1 ∈ {-1, 0, 1, 2}`, read in `pq2_0_block`'s
order (block `i / 128`, lane `i % 128`). -/
def pq2_0Trit (raw : Slice U8) (i : Nat) : ℤ := (pq2_0Code raw (i / 128) (i % 128) : ℤ) - 1

/-- One lane's contribution to the fold, in `ZMod (2^64)`: `(q_i − 1)·d_{b(i)}·x_i` under `denote`;
a lane past `x` reads `0`, which is the kernel's "lanes with no `x` are skipped". -/
def laneTerm (raw : Slice U8) (x : Slice I64) (i : Nat) : ZMod (2 ^ 64) :=
  (pq2_0Trit raw i : ZMod (2 ^ 64)) * ((pq2_0ScaleRef raw (i / 128) : ℤ) : ZMod (2 ^ 64)) *
    denote (x.val.getD i 0#i64)

/-- The per-block code sum the kernel accumulates before its one scale multiply: lanes
`base … base + take − 1`, `base` a multiple of 128. -/
def laneSum (raw : Slice U8) (x : Slice I64) (base take : Nat) : ZMod (2 ^ 64) :=
  ∑ l ∈ Finset.range take,
    (pq2_0Trit raw (base + l) : ZMod (2 ^ 64)) * denote (x.val.getD (base + l) 0#i64)

/-- **The reference.** `chart_fold_pq2_row row x k` denotes the signed sum over the first `n`
lanes, `n = min k x.len`. -/
def chartFoldRef (raw : Slice U8) (x : Slice I64) (n : Nat) : ZMod (2 ^ 64) :=
  ∑ i ∈ Finset.range n, laneTerm raw x i

/-- A lane past `x` contributes nothing. -/
@[simp] theorem laneTerm_past (raw : Slice U8) (x : Slice I64) {i : Nat} (h : x.val.length ≤ i) :
    laneTerm raw x i = 0 := by
  have hd : x.val.getD i 0#i64 = 0#i64 := by
    rw [List.getD_eq_default]
    exact h
  unfold laneTerm
  rw [hd]
  simp

/-- The block scale times the block's code sum is the block's signed contribution. -/
theorem scale_mul_laneSum (raw : Slice U8) (x : Slice I64) (b take : Nat) (htake : take ≤ 128) :
    ((pq2_0ScaleRef raw b : ℤ) : ZMod (2 ^ 64)) * laneSum raw x (128 * b) take =
      ∑ l ∈ Finset.range take, laneTerm raw x (128 * b + l) := by
  unfold laneSum
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun l hl => ?_
  have hl128 : l < 128 := by have := Finset.mem_range.mp hl; omega
  unfold laneTerm pq2_0Trit
  rw [show (128 * b + l) / 128 = b by omega]
  push_cast
  ring

/-- **The partition.** The lanes below `k` are the `B` blocks' lanes, `B` enough to cover `k`:
`Σ_{i<k} g i = Σ_{b<B} Σ_{l < min 128 (k − 128·b)} g (128·b + l)`; a block past `k` contributes an
empty sum. -/
theorem sum_range_partition {M : Type*} [AddCommMonoid M] (g : Nat → M) (k B : Nat)
    (hB : k ≤ 128 * B) :
    (∑ i ∈ Finset.range k, g i) =
      ∑ b ∈ Finset.range B, ∑ l ∈ Finset.range (min 128 (k - 128 * b)), g (128 * b + l) := by
  induction B generalizing k with
  | zero =>
      have hk0 : k = 0 := by omega
      subst hk0
      simp
  | succ B ih =>
      rw [Finset.sum_range_succ]
      by_cases hle : k ≤ 128 * B
      · rw [ih k hle]
        have hlast : min 128 (k - 128 * B) = 0 := by omega
        rw [hlast]
        simp
      · have hBlt : 128 * B < k := by omega
        have hlast128 : k - 128 * B ≤ 128 := by
          have h := Nat.sub_le_sub_right hB (128 * B)
          simpa [Nat.mul_add, Nat.add_sub_cancel_left] using h
        have hsplit := Finset.sum_range_add (f := g) (m := k - 128 * B) (n := 128 * B)
        rw [show 128 * B + (k - 128 * B) = k by omega] at hsplit
        have hih := ih (128 * B) (le_refl _)
        have hsame : (∑ b ∈ Finset.range B,
              ∑ l ∈ Finset.range (min 128 (128 * B - 128 * b)), g (128 * b + l)) =
            ∑ b ∈ Finset.range B, ∑ l ∈ Finset.range (min 128 (k - 128 * b)), g (128 * b + l) := by
          refine Finset.sum_congr rfl fun b hb => ?_
          have hbB : b < B := Finset.mem_range.mp hb
          rw [show min 128 (128 * B - 128 * b) = 128 by omega,
            show min 128 (k - 128 * b) = 128 by omega]
        rw [hsplit, hih, hsame, min_eq_right hlast128]

/-- **The reference over the blocks.** With `B = ⌈k/128⌉` and `n = min k x.len`, the reference is
the `B` blocks' signed contributions. -/
theorem chartFoldRef_partition (raw : Slice U8) (x : Slice I64) (k : Nat) :
    chartFoldRef raw x (min k x.val.length) =
      ∑ b ∈ Finset.range ((k + 127) / 128),
        ∑ l ∈ Finset.range (min 128 (k - 128 * b)), laneTerm raw x (128 * b + l) := by
  unfold chartFoldRef
  by_cases h : k ≤ x.val.length
  · rw [min_eq_left h]
    exact sum_range_partition (laneTerm raw x) k ((k + 127) / 128) (by omega)
  · have hlt : x.val.length < k := lt_of_not_ge h
    rw [min_eq_right (le_of_lt hlt),
      ← sum_range_partition (laneTerm raw x) k ((k + 127) / 128) (by omega)]
    have hsub : Finset.range x.val.length ⊆ Finset.range k := fun i hi =>
      Finset.mem_range.mpr (Nat.lt_of_lt_of_le (Finset.mem_range.mp hi) hlt.le)
    exact Finset.sum_subset hsub (fun i _ hi' => laneTerm_past raw x (by simpa using hi'))

/-! ## The extracted fold -/

/-- Lane-loop invariant: after `lane` lanes of the block at `base` (a multiple of 128), `acc`
denotes the block's signed code sum [`laneSum`] over the lanes that have an `x` (a lane past `x`
reads `0`, which is the kernel's "lanes with no `x` are skipped"). -/
def foldLaneInv (row : Slice U8) (x : Slice I64) (base take lane : Usize) (acc : I64) : Prop :=
  lane.val ≤ take.val ∧ denote acc = laneSum row x base.val lane.val

/-- One lane-loop body step: the code `qs[lane/4] >>> 2·(lane%4) &&& 3` is `pq2_0Code` of the
lane, and the accumulator advances by that lane's signed term. `hno` keeps the extracted checked
`base + lane` on its `ok` side. -/
theorem foldLane_body_step (row : Slice U8) (x : Slice I64) (qs : Array U8 32#usize)
    (base take lane : Usize) (acc : I64) (b : ℕ) (hb : base.val = 128 * b)
    (hcd : ∀ j, j < 32 → (qs.val.getD j 0#u8).val = pq2_0CodeByte row b j)
    (htake : take.val ≤ 128) (hlane : lane.val < take.val)
    (hno : base.val + lane.val ≤ Usize.max)
    (hinv : foldLaneInv row x base take lane acc) :
    ∃ (acc2 : I64) (lane2 : Usize),
      dequant.lowbit.chart_fold_pq2_row_loop0_loop0.body x qs base take acc lane
          = ok (ControlFlow.cont (acc2, lane2)) ∧
      foldLaneInv row x base take lane2 acc2 ∧ lane2.val = lane.val + 1 := by
  have hl128 : lane.val < 128 := by have := hinv.1; omega
  obtain ⟨i, hi, hiv⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := base) (y := lane) hno)
  have hiv' : i.val = base.val + lane.val := hiv
  obtain ⟨lane2, hl2, hl2v⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := lane) (y := 1#usize) (by scalar_tac))
  have hl2' : lane2.val = lane.val + 1 := by rw [hl2v]; simp
  have hilt : i < Slice.len x ↔ i.val < x.val.length := by
    rw [UScalar.lt_equiv, Slice.len_val]
  -- the code of this lane, read through `pq2_0_block`'s order
  obtain ⟨byte, hdiv, hbytev⟩ := UScalar.div_spec lane (y := 4#usize) (by decide)
  have hbyte : byte.val = lane.val / 4 := by simpa using hbytev
  have hbyte32 : byte.val < 32 := by rw [hbyte]; omega
  obtain ⟨i1, hidx, hi1v⟩ := WP.spec_imp_exists
    (Array.index_usize_spec qs byte
      (by show byte.val < qs.val.length; rw [Array.property qs]; exact hbyte32))
  obtain ⟨phase, hrem, hphasev⟩ := WP.spec_imp_exists
    (UScalar.rem_spec lane (y := 4#usize) (by decide))
  have hphase : phase.val = lane.val % 4 := by simpa using hphasev
  obtain ⟨i3, hmul, hi3v⟩ := WP.spec_imp_exists
    (Usize.mul_spec (x := 2#usize) (y := phase) (by rw [hphase]; scalar_tac))
  have hi3 : i3.val = 2 * (lane.val % 4) := by rw [hi3v, hphase]; simp
  obtain ⟨i4, hshr, hi4v, -⟩ := WP.spec_imp_exists
    (UScalar.ShiftRight_spec (x := i1) (y := i3)
      (by rw [hi3]; simp only [UScalarTy.U8_numBits_eq]; omega))
  have hi1val : i1.val = pq2_0CodeByte row b (lane.val / 4) := by
    have h1 : i1.val = (qs.val.getD byte.val 0#u8).val := by
      rw [hi1v]
      exact congrArg (fun z : U8 => z.val)
        (getD_of_lt (l := qs.val) (by rw [Array.property qs]; exact hbyte32)).symm
    rw [h1, hbyte, hcd (lane.val / 4) (by omega)]
  have hcodeval : (i4 &&& 3#u8).val = pq2_0Code row b lane.val := by
    rw [UScalar.val_and]
    have h3 : (3#u8).val = 3 := rfl
    rw [h3, hi4v, hi3, hi1val]
    rfl
  let code : I64 := UScalar.hcast .I64 (i4 &&& 3#u8)
  have hcast : I64.Insts.CoreConvertFromU8.from (i4 &&& 3#u8) = ok code := rfl
  have hcode : code.val = (pq2_0Code row b lane.val : ℤ) := by
    dsimp only [code]
    rw [low_hcast_u8_I64_val, hcodeval]
  have ht : pq2_0Trit row (base.val + lane.val) = (pq2_0Code row b lane.val : ℤ) - 1 := by
    unfold pq2_0Trit
    rw [hb, show (128 * b + lane.val) / 128 = b by omega,
      show (128 * b + lane.val) % 128 = lane.val by omega]
  by_cases hix : i.val < x.val.length
  · obtain ⟨xv, hxidx, hxv⟩ := WP.spec_imp_exists (Slice.index_usize_spec x i hix)
    have hxval : xv.val = (x.val.getD i.val 0#i64).val := by
      rw [hxv, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hix]
      rfl
    have hdenote : denote (core.num.I64.wrapping_add acc
          (core.num.I64.wrapping_mul (core.num.I64.wrapping_sub code 1#i64) xv)) =
        laneSum row x base.val lane.val +
          (pq2_0Trit row (base.val + lane.val) : ZMod (2 ^ 64)) *
            denote (x.val.getD (base.val + lane.val) 0#i64) := by
      rw [denote_wrapping_add, hinv.2, denote_wrapping_mul, denote_wrapping_sub,
        denote_eq_intCast code, hcode, denote_one]
      have hxd : denote (x.val.getD (base.val + lane.val) 0#i64) = denote xv := by
        rw [denote_eq_intCast, denote_eq_intCast, ← hiv', hxval]
      rw [hxd, ht]
      push_cast
      ring
    refine ⟨core.num.I64.wrapping_add acc
        (core.num.I64.wrapping_mul (core.num.I64.wrapping_sub code 1#i64) xv), lane2, ?_,
      ⟨by omega, ?_⟩, hl2'⟩
    · rw [dequant.lowbit.chart_fold_pq2_row_loop0_loop0.body,
        if_pos (show lane < take by exact (UScalar.lt_equiv lane take).mpr hlane)]
      dsimp only
      simp only [hilt, hix, if_true, hi, hdiv, hidx, hrem, hmul, hshr, hcast, hxidx, hl2, lift,
        bind_tc_ok]
    · rw [hdenote]
      unfold laneSum
      rw [hl2', Finset.sum_range_succ]
  · have hd : x.val.getD i.val 0#i64 = 0#i64 := by
      rw [List.getD_eq_default]
      have := hilt.not.mp hix
      simpa using this
    have hd' : x.val.getD (base.val + lane.val) 0#i64 = 0#i64 := by
      rw [← hiv']
      exact hd
    have hzero : denote (x.val.getD (base.val + lane.val) 0#i64) = 0 := by
      rw [hd']
      simp
    have hdenote : denote acc = laneSum row x base.val lane.val +
        (pq2_0Trit row (base.val + lane.val) : ZMod (2 ^ 64)) *
          denote (x.val.getD (base.val + lane.val) 0#i64) := by
      rw [hzero, mul_zero, add_zero]
      exact hinv.2
    refine ⟨acc, lane2, ?_, ⟨by omega, ?_⟩, hl2'⟩
    · rw [dequant.lowbit.chart_fold_pq2_row_loop0_loop0.body,
        if_pos (show lane < take by exact (UScalar.lt_equiv lane take).mpr hlane)]
      dsimp only
      simp only [hi, hilt, hix, if_false, lift, bind_tc_ok, hl2]
    · rw [hdenote]
      unfold laneSum
      rw [hl2', Finset.sum_range_succ]

/-- The lane loop: `loop.spec_decr_nat` with [`foldLaneInv`] and measure `take - lane`.

Complexity: `take` iterations, each O(1) (one byte read, the bit operations, one wrapping
multiply and one wrapping add). -/
theorem foldLane_loop_spec (row : Slice U8) (x : Slice I64) (qs : Array U8 32#usize)
    (base take : Usize) (b : ℕ) (hb : base.val = 128 * b)
    (hcd : ∀ j, j < 32 → (qs.val.getD j 0#u8).val = pq2_0CodeByte row b j)
    (htake : take.val ≤ 128) (hno : base.val + take.val ≤ Usize.max) :
    WP.spec (dequant.lowbit.chart_fold_pq2_row_loop0_loop0 x qs base take 0#i64 0#usize)
      (fun acc => denote acc = laneSum row x base.val take.val) := by
  unfold dequant.lowbit.chart_fold_pq2_row_loop0_loop0
  apply loop.spec_decr_nat
    (measure := fun s : I64 × Usize => take.val - s.2.val)
    (inv := fun s => foldLaneInv row x base take s.2 s.1)
  · rintro ⟨acc, lane⟩ hinv'
    dsimp only at hinv' ⊢
    by_cases hlt : lane.val < take.val
    · obtain ⟨acc2, lane2, hbody, hinv2, hlane2⟩ :=
        foldLane_body_step row x qs base take lane acc b hb hcd htake hlt
          (by omega) hinv'
      simp only [hbody]
      refine ⟨by simpa [hlane2] using hinv2, ?_⟩
      show take.val - lane2.val < take.val - lane.val
      omega
    · have hnot : ¬ (lane < take) := fun hc => hlt ((UScalar.lt_equiv lane take).1 hc)
      have hbody : dequant.lowbit.chart_fold_pq2_row_loop0_loop0.body x qs base take acc lane
          = ok (ControlFlow.done acc) := by
        rw [dequant.lowbit.chart_fold_pq2_row_loop0_loop0.body, if_neg hnot]
      simp only [hbody]
      have hlane_take : lane.val = take.val := by have := hinv'.1; omega
      simpa [hlane_take] using hinv'.2
  · exact ⟨by simp, by simp [laneSum]⟩

/-- Block-loop invariant: after `block` blocks, `sum` denotes the signed sum over the lanes of
those blocks, block `b` contributing its first `min 128 (k − 128·b)` lanes. -/
def foldBlockInv (row : Slice U8) (x : Slice I64) (k blocks block : Usize) (sum : I64) : Prop :=
  block.val ≤ blocks.val ∧
  denote sum = ∑ b ∈ Finset.range block.val,
    ∑ l ∈ Finset.range (min 128 (k.val - 128 * b)), laneTerm row x (128 * b + l)

/-- One block-loop body step: the block reads `(d, qs)` through `pq2_0_block`, the lane loop
accumulates the code sum, and the one scale multiply extends the signed sum by the block.
`hk` keeps the extracted checked `block · 128`, `k − block · 128` and `block · 128 + lane` on
their `ok` sides. -/
theorem foldBlock_body_step (row : Slice U8) (x : Slice I64) (k blocks block : Usize) (sum : I64)
    (hblock : block.val < blocks.val) (hblocks : blocks.val = (k.val + 127) / 128)
    (hk : k.val + 128 ≤ Usize.max)
    (hlen : block.val * 34 + 34 ≤ row.val.length)
    (hfin : f16Exp (f16LeHalf row (34 * block.val)) ≠ 31)
    (hinv : foldBlockInv row x k blocks block sum) :
    ∃ (sum2 : I64) (block2 : Usize),
      dequant.lowbit.chart_fold_pq2_row_loop0.body row x k blocks sum block
          = ok (ControlFlow.cont (sum2, block2)) ∧
      foldBlockInv row x k blocks block2 sum2 ∧ block2.val = block.val + 1 := by
  obtain ⟨d, qs, hblk, hdv, hcodes⟩ := pq2_0_block_ok row block hlen hfin
  have hltmul : 128 * block.val < k.val :=
    lt_mul_of_lt_div_ceil_128 (by rw [← hblocks]; exact hblock)
  have hmulmax : block.val * 128 ≤ Usize.max := by omega
  have h128 : (128#usize : Usize).val = 128 := by decide
  have hmulmax' : block.val * quant.PQ2_0_QK.val ≤ Usize.max := by
    rw [quant_PQ2_0_QK_eq, h128]
    omega
  obtain ⟨base, hbas, hbasev⟩ := WP.spec_imp_exists
    (Usize.mul_spec (x := block) (y := quant.PQ2_0_QK) hmulmax')
  have hbase : base.val = 128 * block.val := by
    rw [hbasev, quant_PQ2_0_QK_eq, h128, mul_comm]
  obtain ⟨i, hi, hiv⟩ := WP.spec_imp_exists
    (Usize.sub_spec (x := k) (y := base) (by rw [hbase]; omega))
  have hiv' : i.val = k.val - 128 * block.val := by rw [hiv.1, hbase]
  obtain ⟨take, htake, htakev⟩ := q6k_min_ok quant.PQ2_0_QK i
  have htake' : take.val = min 128 (k.val - 128 * block.val) := by
    rw [htakev, hiv', quant_PQ2_0_QK_eq]; simp
  have htake128 : take.val ≤ 128 := by rw [htake']; exact min_le_left _ _
  obtain ⟨block2, hb2, hb2v⟩ := WP.spec_imp_exists
    (Usize.add_spec (x := block) (y := 1#usize) (by scalar_tac))
  have hb2' : block2.val = block.val + 1 := by rw [hb2v]; simp
  obtain ⟨acc, hloop, hacc⟩ := WP.spec_imp_exists
    (foldLane_loop_spec row x qs base take block.val hbase hcodes htake128 (by omega))
  have hdenote : denote (core.num.I64.wrapping_add sum
        (core.num.I64.wrapping_mul d acc)) =
      ∑ b ∈ Finset.range (block.val + 1),
        ∑ l ∈ Finset.range (min 128 (k.val - 128 * b)), laneTerm row x (128 * b + l) := by
    rw [denote_wrapping_add, hinv.2, Finset.sum_range_succ, denote_wrapping_mul,
      denote_eq_intCast d, hdv, hacc, hbase, scale_mul_laneSum row x block.val take.val htake128,
      htake']
  refine ⟨core.num.I64.wrapping_add sum (core.num.I64.wrapping_mul d acc), block2, ?_,
    ⟨by omega, by rw [hb2']; exact hdenote⟩, hb2'⟩
  rw [dequant.lowbit.chart_fold_pq2_row_loop0.body,
    if_pos (show block < blocks by exact (UScalar.lt_equiv block blocks).mpr hblock)]
  simp only [hblk, hbas, hi, htake, hb2, bind_tc_ok]
  change (do
    let acc ← dequant.lowbit.chart_fold_pq2_row_loop0_loop0 x qs base take 0#i64 0#usize
    let i1 ← lift (core.num.I64.wrapping_mul d acc)
    let sum1 ← lift (core.num.I64.wrapping_add sum i1)
    ok (ControlFlow.cont
      (sum1, block2))) =
    ok (ControlFlow.cont
      (core.num.I64.wrapping_add sum (core.num.I64.wrapping_mul d acc), block2))
  rw [hloop]
  simp only [lift, bind_tc_ok]

/-- The block loop: `loop.spec_decr_nat` with [`foldBlockInv`] and measure `blocks - block`.

Complexity: `blocks = ⌈k/128⌉` iterations, each the block read and a lane loop of at most 128
steps, so O(k) lane steps. -/
theorem foldBlock_loop_spec (row : Slice U8) (x : Slice I64) (k blocks : Usize)
    (hblocks : blocks.val = (k.val + 127) / 128)
    (hk : k.val + 128 ≤ Usize.max)
    (hlen : ∀ b : ℕ, b < (k.val + 127) / 128 → b * 34 + 34 ≤ row.val.length)
    (hfin : ∀ b : ℕ, b < (k.val + 127) / 128 → f16Exp (f16LeHalf row (34 * b)) ≠ 31) :
    WP.spec (dequant.lowbit.chart_fold_pq2_row_loop0 row x k blocks 0#i64 0#usize)
      (fun sum => foldBlockInv row x k blocks blocks sum) := by
  unfold dequant.lowbit.chart_fold_pq2_row_loop0
  apply loop.spec_decr_nat
    (measure := fun s : I64 × Usize => blocks.val - s.2.val)
    (inv := fun s => foldBlockInv row x k blocks s.2 s.1)
  · rintro ⟨sum, block⟩ hs
    dsimp only at hs ⊢
    by_cases hlt : block.val < blocks.val
    · obtain ⟨sum2, block2, hbody, hinv2, hb2⟩ :=
        foldBlock_body_step row x k blocks block sum hlt hblocks hk
          (hlen block.val (by rw [← hblocks]; exact hlt))
          (hfin block.val (by rw [← hblocks]; exact hlt)) hs
      simp only [hbody]
      refine ⟨by simpa [hb2] using hinv2, ?_⟩
      show blocks.val - block2.val < blocks.val - block.val
      omega
    · have hnot : ¬ (block < blocks) := fun hc => hlt ((UScalar.lt_equiv block blocks).1 hc)
      have hbody : dequant.lowbit.chart_fold_pq2_row_loop0.body row x k blocks sum block
          = ok (ControlFlow.done sum) := by
        rw [dequant.lowbit.chart_fold_pq2_row_loop0.body, if_neg hnot]
      simp only [hbody]
      have hblock_blocks : block.val = blocks.val := by have := hs.1; omega
      exact ⟨le_refl _, by rw [← hblock_blocks]; exact hs.2⟩
  · exact ⟨by simp, by simp⟩

/-- **`chart_fold_pq2_eq`.** On a row whose `⌈k/128⌉` blocks are whole with finite scales, with
`k + 128` within `usize` (the extracted checked `block · 128` and `base + lane` stay on their
`ok` sides), the extracted `chart_fold_pq2_row` returns `y`, and `y` denotes the signed sum
`Σ (q_i − 1)·d_{b(i)}·x_i` over the first `min k x.len` lanes, the codes read in `pq2_0_block`'s
order and no weight value formed: `d` multiplies each block's code sum once. -/
theorem chart_fold_pq2_eq (row : Slice U8) (x : Slice I64) (k : Usize)
    (hk : k.val + 128 ≤ Usize.max)
    (hlen : ∀ b : ℕ, b < (k.val + 127) / 128 → b * 34 + 34 ≤ row.val.length)
    (hfin : ∀ b : ℕ, b < (k.val + 127) / 128 → f16Exp (f16LeHalf row (34 * b)) ≠ 31) :
    ∃ y : I64, dequant.lowbit.chart_fold_pq2_row row x k = ok y ∧
      denote y = chartFoldRef row x (min k.val x.val.length) := by
  obtain ⟨blocks, hdiv, hblocks⟩ := dequant_div_ceil_128pq_ok k
  obtain ⟨sum, hrun, hpost⟩ := WP.spec_imp_exists
    (foldBlock_loop_spec row x k blocks hblocks hk hlen hfin)
  obtain ⟨hle, hdenote⟩ := hpost
  refine ⟨sum, ?_, ?_⟩
  · unfold dequant.lowbit.chart_fold_pq2_row
    rw [hdiv]
    simp only [bind_tc_ok]
    rw [hrun]
  · rw [hdenote, chartFoldRef_partition, hblocks]

end

end apeiron_word
