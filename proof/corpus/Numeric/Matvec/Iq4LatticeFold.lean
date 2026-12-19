/-
The IQ4 lattice-lookup fold: the IQ4_NL block, the IQ4_XS super-block, and the refinement of the
extracted `chart.Iq4XsDecoder` portable decode step (Orca item 676).

`iq4_nl : Fin 16 → ℤ` is the sixteen-entry `IQ4_NL` lattice `kvalues_iq4nl`
(`nous/src/format/quant.rs`); the dequantized weight of a 4-bit code `c` at scale `s` is
`s · iq4_nl c`. `KVALUES_IQ4NL_val` identifies the extracted `quant.KVALUES_IQ4NL` table with it.

## The two block forms

* `iq4_nl_fold` (IQ4_NL block: 32 codes, one scale `d`): the row-dot with every weight expanded
  before the fold is `d · Σ_i iq4_nl c_i · x_i` — the lattice lookup inside the signed partial
  sum, the scale in the epilogue.
* `iq4_xs_fold`, `iq4_xs_flat` (IQ4_XS super-block: 256 weights, `d` and the signed 6-bit
  sub-scales `dm`): the row-dot over the expanded weights `d · dm_b · iq4_nl c_{b,i}` is
  `Σ_b (d · dm_b) · Σ_i iq4_nl c_{b,i} · x_{b,i}`.
* `iq4_xs_epilogue`: the row accumulator's epilogue `acc += s_b · (w_scale_b · dot_b −
  w_min_b · xsum_b)` at the IQ4_XS emission `(d · dm_b, 0, dot_b, 0)` is that sum.
* `iq4XsSubScale_range` / `iq4XsSubScale_zero`: the sub-scale is signed, `−32 ≤ dm ≤ 31`; the
  all-zero bytes decode to `−32`, not `0`.

## The refinement to the extracted root

* `iq4_u8_i8_dot_spec`: the extracted `chart.portable.portable_u8_i8_dot` is the signed
  `Σ_{l<32} î8(lut_l) · x_l` (the `i32` fold cannot overflow: `32 · 128 · 128 < 2³¹`).
* `iq4_lut_loop_spec`: the extracted `…Iq4XsDecoder…decode_step_portable_loop` fills the 32-entry
  LUT with the lattice values of the low and high nibbles of the sixteen code bytes.
* `iq4_decode_step_portable_spec`: the extracted portable decode step
  `chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable` emits
  `(0, d · dm, 0, Σ_j iq4_nl c_j · x_j, 0)` for group `g` of the raw block bytes and returns `1`.
  The two refusal arms return `none` with the sink unchanged (`iq4_decode_step_portable_refuses_*`).
* `iq4_rowAcc_emit_val`, `iq4_row_body_spec`, `iq4_row_portable_spec`: the extracted
  `RowAcc::emit` and the extracted `chart.q8act_accumulate_row_portable` accumulate exactly the
  epilogue sum, stated over any `FastBlockDecoder` instance whose portable step is the extracted
  `decode_step_portable` (the `Iq4XsDecoder` instance itself carries the opaque AVX2 twin).
* `iq4_lane_loop_spec`: the extracted IQ4_NL lane decode
  `dequant.dequant_iq4_xs_row_loop0_loop0_loop0` writes `slope · iq4_nl c` at each of the 32
  lanes of a group.

The AVX2 twin `…decode_step_avx2` is an `axiom` of the extraction (`chart.Iq4XsDecoder…`: Charon
has no translation for `core::arch` intrinsics); it is opaque here, every statement below is about
the portable twin, and no theorem uses the axiom.

## The bound

`iq4_carrier_error_le` (ℝ): if every weight is within half a lattice step `δ` of its lattice
value, the scaled row-dot is within `|s| · δ/2 · Σ|x|` of the true one; `iq4_step_le_24` bounds the
step by `24`. This is the per-slot form `2 · |read − x| ≤ s` of
`Nous.Model.BoundedStateError.abs_weighted_average_sub_le` (webfold-ai/apeiron main `b8d67044`),
which this branch's tree does not carry (its base predates that merge); the weighted-average form
is that theorem, not restated here.

## Trust boundary

Kernel-checked against the Aeneas model of `u16::from_le_bytes`, `i8::from_ne_bytes`, the
`core::arch`-free nibble arithmetic, `i64::checked_mul`, `Array` index/update, slice range
indexing and the `loop` combinator (`target/aeneas-model/lean`), over the committed
`proof/ApeironWord.lean`. Not covered: rustc/LLVM codegen, the kernel ABI, the AVX2 twin, GPU or
SPIR-V, and the `unsafe` container. The `f16` scale decode `chart.portable.f16_to_fixed_fast` is a
premise, not a theorem of this module.

No `sorry`/`axiom`/`native_decide`/`bv_decide`/`set_option maxHeartbeats 0`. `decide` is not used
on an extracted body.
-/
import ApeironWord
import Mathlib

set_option maxErrors 2000

set_option autoImplicit false
set_option warningAsError true

namespace apeiron_word

namespace Iq4LatticeFold

open Aeneas Aeneas.Std Result
open scoped BigOperators

noncomputable section

/-! ## The lattice -/

/-- The sixteen `IQ4_NL` lattice values `kvalues_iq4nl`, total on the code: codes are below `16`;
the reading of a code `≥ 16` is `0`. -/
def iq4_nlNat : Nat → ℤ
  | 0 => -127 | 1 => -104 | 2 => -83 | 3 => -65
  | 4 => -49 | 5 => -35 | 6 => -22 | 7 => -10
  | 8 => 1 | 9 => 13 | 10 => 25 | 11 => 38
  | 12 => 53 | 13 => 69 | 14 => 89 | 15 => 113
  | _ => 0

/-- The lattice as a total function of the 4-bit code. -/
def iq4_nl (c : Fin 16) : ℤ := iq4_nlNat c.val

@[simp] theorem iq4_nl_val (c : Fin 16) : iq4_nl c = iq4_nlNat c.val := rfl

theorem iq4_nlNat_fin (c : Nat) (h : c < 16) : iq4_nlNat c = iq4_nl ⟨c, h⟩ := rfl

theorem iq4_nl_bounds (c : Fin 16) : -127 ≤ iq4_nl c ∧ iq4_nl c ≤ 113 := by
  fin_cases c <;> decide

theorem iq4_nl_lt_succ : ∀ c : Fin 15, iq4_nl (Fin.castSucc c) < iq4_nl (Fin.succ c) := by
  intro c
  fin_cases c <;> decide

/-- The lattice is strictly increasing in the code, up to the largest code `15`. -/
theorem iq4_nlNat_lt : ∀ k m : ℕ, k < m → m ≤ 15 → iq4_nlNat k < iq4_nlNat m := by
  intro k m hkm hm
  induction m with
  | zero => exact absurd hkm (Nat.not_lt_zero k)
  | succ m ih =>
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hkm) with hlt | heq
      · exact lt_trans (ih hlt (by omega)) (iq4_nl_lt_succ ⟨m, by omega⟩)
      · subst m
        exact iq4_nl_lt_succ ⟨k, by omega⟩

/-- The lattice is strictly increasing in the code. -/
theorem iq4_nl_strictMono : StrictMono iq4_nl := fun a b hab =>
  iq4_nlNat_lt a.val b.val hab (Nat.le_of_lt_succ b.isLt)

/-- The lattice step at code `c`: the gap to the next code. -/
def iq4_step (c : Nat) (_h : c < 15) : ℤ := iq4_nlNat (c + 1) - iq4_nlNat c

theorem iq4_step_bounds (c : Nat) (h : c < 15) : 11 ≤ iq4_step c h ∧ iq4_step c h ≤ 24 := by
  interval_cases c
  all_goals norm_num [iq4_step, iq4_nlNat]

/-- The largest lattice step is `24` (between `89` and `113`). -/
theorem iq4_step_le_24 (c : Nat) (h : c < 15) : iq4_step c h ≤ 24 := (iq4_step_bounds c h).2

/-- The extracted `quant.KVALUES_IQ4NL` table is the lattice. -/
theorem KVALUES_IQ4NL_list : (quant.KVALUES_IQ4NL).val =
    [(-127)#i8, (-104)#i8, (-83)#i8, (-65)#i8, (-49)#i8, (-35)#i8, (-22)#i8, (-10)#i8,
      1#i8, 13#i8, 25#i8, 38#i8, 53#i8, 69#i8, 89#i8, 113#i8] := by
  with_unfolding_all rfl

theorem KVALUES_IQ4NL_val (c : Nat) (_h : c < 16) :
    ((quant.KVALUES_IQ4NL).val.getD c 0#i8).val = iq4_nlNat c := by
  interval_cases c
  all_goals (rw [KVALUES_IQ4NL_list]; norm_num [iq4_nlNat, IScalar.val]) <;> try decide

/-- The extracted block geometry: `IQ4_XS_BLOCK_BYTES = 2 + 2 + 256/64 + 256/2 = 136`, eight
32-weight groups per 256-weight block, 32 activation lanes per group. -/
theorem QK_K_eq : quant.QK_K = 256#usize := by with_unfolding_all rfl

theorem ACT_QK_eq : chart.ACT_QK = 32#usize := by with_unfolding_all rfl

theorem QK_K_val : (quant.QK_K : Usize).val = 256 := by rw [QK_K_eq]; norm_num

theorem ACT_QK_val : (chart.ACT_QK : Usize).val = 32 := by rw [ACT_QK_eq]; norm_num

theorem IQ4_XS_BLOCK_BYTES_eq : quant.IQ4_XS_BLOCK_BYTES = ok 136#usize := by
  have h : quant.IQ4_XS_BLOCK_BYTES ⦃ z => z = 136#usize ⦄ := by
    unfold quant.IQ4_XS_BLOCK_BYTES
    rw [QK_K_eq]
    step*
  rcases (WP.spec_equiv_exists _ _).1 h with ⟨y, hy, hyv⟩
  rw [hyv] at hy
  exact hy

theorem IQ4_XS_GROUPS_eq : quant.IQ4_XS_GROUPS = ok 8#usize := by
  have h : quant.IQ4_XS_GROUPS ⦃ z => z = 8#usize ⦄ := by
    unfold quant.IQ4_XS_GROUPS
    rw [QK_K_eq]
    step*
  rcases (WP.spec_equiv_exists _ _).1 h with ⟨y, hy, hyv⟩
  rw [hyv] at hy
  exact hy

/-! ## The two block forms -/

/-- The IQ4_NL lattice dot of one 32-lane group: the lattice lookup folded against the activation
lanes inside the signed partial sum, before any scale. -/
def iq4Dot (c : Nat → Nat) (x : Nat → ℤ) : ℤ := ∑ i ∈ Finset.range 32, iq4_nlNat (c i) * x i

/-- The dequantized weight of code `c` at scale `s`: `s · iq4_nl c`. -/
def iq4Weight (s : ℤ) (c : Fin 16) : ℤ := s * iq4_nl c

/-- The IQ4_NL block row-dot as the kernel computes it: the lattice dot first, the scale `d` in
the epilogue. -/
def iq4NlBlockDot (d : ℤ) (c : Nat → Nat) (x : Nat → ℤ) : ℤ := d * iq4Dot c x

/-- The same row-dot with every weight expanded to `d · iq4_nl c_i` before the fold. -/
def iq4NlExpandedDot (d : ℤ) (c : Nat → Nat) (x : Nat → ℤ) : ℤ :=
  ∑ i ∈ Finset.range 32, (d * iq4_nlNat (c i)) * x i

/-- **The IQ4_NL fold.** Expanding the weights before the fold and scaling the lattice dot after
it are the same row-dot. -/
theorem iq4_nl_fold (d : ℤ) (c : Nat → Nat) (x : Nat → ℤ) :
    iq4NlExpandedDot d c x = iq4NlBlockDot d c x := by
  simp only [iq4NlExpandedDot, iq4NlBlockDot, iq4Dot, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The IQ4_NL block row-dot as one 32-term sum over the dequantized weights `iq4Weight`. -/
theorem iq4_nl_weight_dot (d : ℤ) (c : Nat → Nat) (hc : ∀ i, c i < 16) (x : Nat → ℤ) :
    ∑ i ∈ Finset.range 32, iq4Weight d ⟨c i, hc i⟩ * x i = iq4NlBlockDot d c x := by
  simp only [iq4Weight, iq4NlBlockDot, iq4Dot, iq4_nl_val, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- A `range` sum over `m·n` regroups into `m` blocks of `n`. -/
theorem sum_range_mul (m n : Nat) (g : Nat → ℤ) :
    (∑ l ∈ Finset.range (m * n), g l) =
      ∑ j ∈ Finset.range m, ∑ k ∈ Finset.range n, g (n * j + k) := by
  induction m with
  | zero => simp
  | succ m ih =>
      rw [Nat.succ_mul, Finset.sum_range_add, ih, Finset.sum_range_succ]
      congr 1
      apply Finset.sum_congr rfl
      intro k _
      rw [Nat.mul_comm m n]

/-- The IQ4_XS sub-scale of a group: the signed 6-bit `ls − 32`, `ls = lo | hi << 4` on the
extracted bit operations (`lo` the 4-bit low field, `hi` the 2-bit high field). -/
def iq4XsSubScale (lo hi : Nat) : ℤ := ((lo ||| (hi <<< 4) : Nat) : ℤ) - 32

theorem nat_or_shiftLeft_eq (lo hi : Nat) (hlo : lo < 16) (_hhi : hi < 16) :
    lo ||| (hi <<< 4) = lo + 16 * hi := by
  have hpow : (2 : ℕ) ^ 4 = 16 := by norm_num
  have h1 : (lo ||| (hi <<< 4)) % 16 = lo := by
    rw [← hpow, Nat.or_mod_two_pow]
    rw [Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.or_zero, Nat.mod_eq_of_lt hlo]
  have h2 : (lo ||| (hi <<< 4)) / 16 = hi := by
    rw [← hpow, Nat.or_div_two_pow]
    rw [Nat.shiftLeft_eq, Nat.div_eq_of_lt hlo, Nat.zero_or, hpow]
    rw [Nat.mul_div_cancel _ (by norm_num : (0 : ℕ) < 16)]
  have hdm := Nat.div_add_mod (lo ||| (hi <<< 4)) 16
  rw [h1, h2] at hdm
  omega

theorem iq4XsSubScale_eq (lo hi : Nat) (hlo : lo < 16) (hhi : hi < 16) :
    iq4XsSubScale lo hi = (lo + 16 * hi : ℤ) - 32 := by
  rw [iq4XsSubScale, nat_or_shiftLeft_eq lo hi hlo hhi]
  push_cast
  ring

/-- The sub-scale is signed: `−32 ≤ dm ≤ 31`. -/
theorem iq4XsSubScale_range (lo hi : Nat) (hlo : lo < 16) (hhi : hi < 4) :
    -32 ≤ iq4XsSubScale lo hi ∧ iq4XsSubScale lo hi ≤ 31 := by
  rw [iq4XsSubScale_eq lo hi hlo (by omega)]
  omega

/-- The all-zero sub-scale bytes decode to the signed `−32`, not `0`. -/
theorem iq4XsSubScale_zero : iq4XsSubScale 0 0 = -32 := by
  norm_num [iq4XsSubScale]

/-- The IQ4_XS super-block row-dot as the kernel computes it: eight groups, each the lattice dot
times the group scale `d · dm_b` formed once in the epilogue. -/
def iq4XsBlockDot (d : ℤ) (dm : Nat → ℤ) (c : Nat → Nat → Nat) (x : Nat → Nat → ℤ) : ℤ :=
  ∑ b ∈ Finset.range 8, (d * dm b) * iq4Dot (c b) (x b)

/-- The same row-dot over the 256 expanded weights `d · dm_b · iq4_nl c_{b,i}`. -/
def iq4XsExpandedDot (d : ℤ) (dm : Nat → ℤ) (c : Nat → Nat → Nat) (x : Nat → Nat → ℤ) : ℤ :=
  ∑ b ∈ Finset.range 8, ∑ i ∈ Finset.range 32, (d * dm b * iq4_nlNat (c b i)) * x b i

/-- **The IQ4_XS fold.** -/
theorem iq4_xs_fold (d : ℤ) (dm : Nat → ℤ) (c : Nat → Nat → Nat) (x : Nat → Nat → ℤ) :
    iq4XsExpandedDot d dm c x = iq4XsBlockDot d dm c x := by
  rw [iq4XsExpandedDot, iq4XsBlockDot]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [iq4Dot, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The flat form over the 256 weights `32·b + i`. -/
def iq4XsFlatDot (d : ℤ) (dm : Nat → ℤ) (c : Nat → Nat → Nat) (x : Nat → Nat → ℤ) : ℤ :=
  ∑ l ∈ Finset.range 256, (d * dm (l / 32) * iq4_nlNat (c (l / 32) (l % 32))) * x (l / 32) (l % 32)

theorem iq4_xs_flat (d : ℤ) (dm : Nat → ℤ) (c : Nat → Nat → Nat) (x : Nat → Nat → ℤ) :
    iq4XsFlatDot d dm c x = iq4XsBlockDot d dm c x := by
  rw [iq4XsFlatDot, iq4XsBlockDot, show (256 : Nat) = 8 * 32 by norm_num, sum_range_mul]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [iq4Dot, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hi32 : i < 32 := Finset.mem_range.mp hi
  rw [show (32 * b + i) / 32 = b from by omega, show (32 * b + i) % 32 = i from by omega]
  ring

/-- The epilogue of the row accumulator: `acc += s_b · (w_scale_b · dot_b − w_min_b · xsum_b)` per
group, with `s` the activation scales (`chart.RowAcc::emit`). -/
def iq4Epilogue (s wScale wMin dot xsum : Nat → ℤ) : ℤ :=
  ∑ b ∈ Finset.range 8, s b * (wScale b * dot b - wMin b * xsum b)

/-- **The IQ4_XS epilogue.** The IQ4_XS decoder emits `w_min = 0`, `xsum = 0` and
`w_scale = d · dm_b`, so the accumulated row-dot is the activation-scaled super-block fold. -/
theorem iq4_xs_epilogue (s : Nat → ℤ) (d : ℤ) (dm : Nat → ℤ) (c : Nat → Nat → Nat)
    (x : Nat → Nat → ℤ) :
    iq4Epilogue s (fun b => d * dm b) (fun _ => 0) (fun b => iq4Dot (c b) (x b)) (fun _ => 0)
      = ∑ b ∈ Finset.range 8, s b * ((d * dm b) * iq4Dot (c b) (x b)) := by
  simp only [iq4Epilogue, mul_zero, sub_zero]

/-- With unit activation scales the epilogue is the super-block fold. -/
theorem iq4_xs_epilogue_one (d : ℤ) (dm : Nat → ℤ) (c : Nat → Nat → Nat) (x : Nat → Nat → ℤ) :
    iq4Epilogue (fun _ => 1) (fun b => d * dm b) (fun _ => 0) (fun b => iq4Dot (c b) (x b)) (fun _ => 0)
      = iq4XsBlockDot d dm c x := by
  rw [iq4_xs_epilogue]
  unfold iq4XsBlockDot
  exact Finset.sum_congr rfl fun b _ => by ring

/-! ## Reference reads off the raw block bytes -/

/-- Block `b`'s byte `k` of the raw row, as a `Nat` (bytes past the end read as `0`). -/
def iq4Byte (row : List U8) (b k : Nat) : Nat := (row.getD (136 * b + k) 0#u8).val

/-- The `f16` scale word of block `b`: the little-endian `u16` at bytes `0..2`, as the extracted
`core.num.U16.from_le_bytes` of the two bytes. -/
def iq4DWord (row : List U8) (b : Nat) : U16 :=
  core.num.U16.from_le_bytes
    (Array.make 2#usize [row.getD (136 * b) 0#u8, row.getD (136 * b + 1) 0#u8])

/-- The packed sub-scale word of block `b`: the little-endian `u16` at bytes `2..4`. -/
def iq4ScalesH (row : List U8) (b : Nat) : U16 :=
  core.num.U16.from_le_bytes
    (Array.make 2#usize [row.getD (136 * b + 2) 0#u8, row.getD (136 * b + 3) 0#u8])

/-- The little-endian `u16` of two bytes, as a `BitVec` word. -/
def iq4Word2 (a b : U8) : U16 := ⟨BitVec.fromLEBytes [a.bv, b.bv]⟩

/-- The extracted `U16::from_le_bytes` of two bytes is the little-endian word. -/
theorem from_le_bytes_eq (a b : U8) :
    core.num.U16.from_le_bytes (Array.make 2#usize [a, b]) = iq4Word2 a b := by
  with_unfolding_all rfl

theorem fromLEBytes2_val (a b : U8) :
    (BitVec.fromLEBytes [a.bv, b.bv]).toNat = a.bv.toNat + 256 * b.bv.toNat := by
  have ha : a.bv.toNat < 256 := a.bv.isLt
  have hb : b.bv.toNat < 256 := b.bv.isLt
  simp only [BitVec.fromLEBytes, List.length_cons, List.length_nil, Nat.reduceMul, Nat.reduceAdd,
    BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth, BitVec.toNat_ofNat,
    Nat.shiftLeft_eq]
  norm_num only [Nat.reducePow, Nat.reduceMul, Nat.reduceMod]
  simp only [Nat.or_zero]
  have h0 : b.bv.toNat % 256 % 65536 = b.bv.toNat % 256 := Nat.mod_eq_of_lt (by omega)
  have h1 : b.bv.toNat % 256 * 256 % 65536 = b.bv.toNat % 256 * 256 := Nat.mod_eq_of_lt (by omega)
  have h2 : a.bv.toNat % 65536 = a.bv.toNat := Nat.mod_eq_of_lt (by omega)
  rw [h0, h1, h2, Nat.or_comm, Nat.mul_comm (b.bv.toNat % 256) 256]
  show (2 ^ 8) * (b.bv.toNat % 256) ||| a.bv.toNat = _
  rw [← Nat.two_pow_add_eq_or_of_lt (b_lt := ha) (a := b.bv.toNat % 256)]
  norm_num only [Nat.reducePow, Nat.reduceMul]
  omega

/-- The little-endian word of two bytes is `lo + 256·hi`. -/
theorem iq4Word2_val (a b : U8) : (iq4Word2 a b).val = a.val + 256 * b.val :=
  fromLEBytes2_val a b

theorem iq4ScalesH_val (row : List U8) (b : Nat) :
    (iq4ScalesH row b).val = iq4Byte row b 2 + 256 * iq4Byte row b 3 := by
  rw [iq4ScalesH, from_le_bytes_eq, iq4Word2_val, iq4Byte, iq4Byte]

/-- The low nibble of group `ib`'s 6-bit sub-scale: `(row[136b + 4 + ib/2] >> (4·(ib%2))) & 0xF`. -/
def iq4Lo (row : List U8) (b ib : Nat) : Nat :=
  (iq4Byte row b (4 + ib / 2) >>> (4 * (ib % 2))) &&& 15

/-- The high two bits of group `ib`'s sub-scale: `(scales_h >> (2·ib)) & 3`. -/
def iq4Hi (row : List U8) (b ib : Nat) : Nat := ((iq4ScalesH row b).val >>> (2 * ib)) &&& 3

/-- The signed 6-bit sub-scale `dm` of group `ib` of block `b`. -/
def iq4Dm (row : List U8) (b ib : Nat) : ℤ := iq4XsSubScale (iq4Lo row b ib) (iq4Hi row b ib)

/-- The 4-bit code of lane `j < 32` of group `ib` of block `b`: the low nibbles of the sixteen
code bytes at `8 + 16·ib` are lanes `0..16`, their high nibbles lanes `16..32`. -/
def iq4Code (row : List U8) (b ib j : Nat) : Nat :=
  if j < 16 then (iq4Byte row b (8 + 16 * ib + j)) &&& 15
  else (iq4Byte row b (8 + 16 * ib + (j - 16))) >>> 4

/-- The activation code of lane `j` of group `g` (`32·g + j`). -/
def iq4Act (codes : List I8) (g j : Nat) : ℤ := (codes.getD (32 * g + j) 0#i8).val

/-- The IQ4_XS group lattice dot of group `g`: `Σ_{j<32} iq4_nl c_j · x_j` on the raw bytes. -/
def iq4GroupDot (row : List U8) (codes : List I8) (g : Nat) : ℤ :=
  ∑ j ∈ Finset.range 32, iq4_nlNat (iq4Code row (g / 8) (g % 8) j) * iq4Act codes g j

theorem iq4Lo_lt (row : List U8) (b ib : Nat) : iq4Lo row b ib < 16 :=
  Nat.and_lt_two_pow _ (n := 4) (by norm_num : (15 : ℕ) < 2 ^ 4)

theorem iq4Hi_lt (row : List U8) (b ib : Nat) : iq4Hi row b ib < 4 :=
  Nat.and_lt_two_pow _ (n := 2) (by norm_num : (3 : ℕ) < 2 ^ 2)

/-- On the raw bytes, the sub-scale is the signed `lo + 16·hi − 32` with `lo < 16`, `hi < 4`. -/
theorem iq4Dm_eq (row : List U8) (b ib : Nat) :
    iq4Dm row b ib = (iq4Lo row b ib : ℤ) + 16 * (iq4Hi row b ib : ℤ) - 32 := by
  rw [iq4Dm, iq4XsSubScale_eq _ _ (iq4Lo_lt row b ib) (lt_of_lt_of_le (iq4Hi_lt row b ib) (by omega))]

theorem iq4Dm_range (row : List U8) (b ib : Nat) : -32 ≤ iq4Dm row b ib ∧ iq4Dm row b ib ≤ 31 :=
  iq4XsSubScale_range _ _ (iq4Lo_lt row b ib) (iq4Hi_lt row b ib)

theorem iq4Byte_lt (row : List U8) (b k : Nat) : iq4Byte row b k < 256 := U8.lt_succ_max _

/-- In-bounds `getD` of a list is its `getElem`. -/
theorem getD_of_lt {α : Type} (d : α) {l : List α} {i : Nat} (h : i < l.length) :
    l.getD i d = l[i] := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]
  rfl

theorem iq4Code_lt (row : List U8) (b ib j : Nat) : iq4Code row b ib j < 16 := by
  unfold iq4Code
  split
  · exact Nat.and_lt_two_pow _ (n := 4) (by norm_num : (15 : ℕ) < 2 ^ 4)
  · have h := iq4Byte_lt row b (8 + 16 * ib + (j - 16))
    omega

/-! ## Extracted-body helpers -/

/-- `Slice.index_usize` returns the indexed element in bounds. -/
theorem slice_index_usize_ok {α : Type} (v : Slice α) (i : Usize) (h : i.val < v.val.length) :
    v.index_usize i = ok (v.val[i.val]'h) := by
  obtain ⟨x, hx, hxv⟩ := WP.spec_imp_exists (Slice.index_usize_spec v i h)
  rw [hx, hxv]

/-- `Slice.index_usize` is the `getD` read in bounds. -/
theorem slice_index_usize_getD (row : Slice U8) (i : Usize) (h : i.val < row.val.length) :
    Slice.index_usize row i = ok (row.val.getD i.val 0#u8) := by
  rw [slice_index_usize_ok row i h, getD_of_lt 0#u8 h]

/-- In-bounds `getElem` of a byte slice is its `getD`. -/
theorem u8_getD_getElem (xs : Slice U8) (i : Usize) (h : i.val < xs.val.length) :
    (xs.val[i.val]'h).val = (xs.val.getD i.val 0#u8).val := by
  rw [List.getD, List.getElem?_eq_getElem h]
  rfl

/-- In-bounds `getElem` of an `i8` slice is its `getD`. -/
theorem i8_getD_getElem (xs : Slice I8) (i : Usize) (h : i.val < xs.val.length) :
    (xs.val[i.val]'h).val = (xs.val.getD i.val 0#i8).val := by
  rw [List.getD, List.getElem?_eq_getElem h]
  rfl

/-- `(l.slice s e).getD i` is `l.getD (s + i)`. -/
theorem getD_slice {α : Type} (d : α) (l : List α) (s e i : Nat) (he : e ≤ l.length)
    (hi : i < e - s) : (l.slice s e).getD i d = l.getD (s + i) d := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_slice s e i l ⟨he, by omega⟩,
    List.getD_eq_getElem?_getD]

/-- `(l.set i x).getD k` is `x` at `k = i` and `l.getD k` elsewhere, for `i` in bounds. -/
theorem getD_set {α : Type} (d : α) (l : List α) (i : Nat) (x : α) (k : Nat) (hi : i < l.length) :
    (l.set i x).getD k d = if k = i then x else l.getD k d := by
  rw [List.getD, List.getD, List.getElem?_set]
  by_cases h : k = i
  · simp [h, hi]
  · have h' : i ≠ k := fun e => h e.symm
    rw [if_neg h, if_neg h']

/-- `I64::checked_mul` succeeds with the product when it fits `i64`. -/
theorem I64_checked_mul_some' (x y : I64) (hlo : I64.min ≤ x.val * y.val)
    (hhi : x.val * y.val ≤ I64.max) :
    ∃ z, I64.checked_mul x y = some z ∧ z.val = x.val * y.val := by
  have hspec := I64.checked_mul_bv_spec x y
  cases hc : core.num.checked_mul_IScalar x y with
  | none => rw [hc] at hspec; exact absurd ⟨hlo, hhi⟩ hspec
  | some z =>
      rw [hc] at hspec
      obtain ⟨h1, h2, h3, h4⟩ := hspec
      exact ⟨z, by rw [show I64.checked_mul x y = core.num.checked_mul_IScalar x y from rfl, hc], h3⟩

/-- `dequant.mul` is `i64::checked_mul` in `Ok`. -/
theorem dequant_mul_ok' (a b : I64) (hlo : I64.min ≤ a.val * b.val)
    (hhi : a.val * b.val ≤ I64.max) :
    ∃ z, dequant.mul a b = ok (.Ok z) ∧ z.val = a.val * b.val := by
  obtain ⟨z, hz, hzv⟩ := I64_checked_mul_some' a b hlo hhi
  refine ⟨z, ?_, hzv⟩
  unfold dequant.mul
  rw [hz]
  simp only [lift, bind_tc_ok]
  rw [core.option.Option.ok_or_some]

theorem i8_val_bounds (x : I8) : -128 ≤ x.val ∧ x.val ≤ 127 := by
  have hb := x.hBounds
  have hbits : IScalarTy.I8.numBits = 8 := by decide
  rw [hbits] at hb
  constructor
  · norm_num [IScalar.min] at hb ⊢; omega
  · norm_num [IScalar.max] at hb ⊢; omega

theorem abs_mul_le {a b A B : ℤ} (hA : 0 ≤ A) (_hB : 0 ≤ B) (ha : |a| ≤ A) (hb : |b| ≤ B) :
    |a * b| ≤ A * B := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg _) hA

theorem abs_le_of_bounds {a : ℤ} {A : ℤ} (h1 : -A ≤ a) (h2 : a ≤ A) : |a| ≤ A :=
  abs_le.mpr ⟨h1, h2⟩

theorem UScalar_and_val {ty : UScalarTy} (x y : UScalar ty) : (x &&& y).val = x.val &&& y.val := by
  cases x; cases y; rfl

theorem UScalar_or_val {ty : UScalarTy} (x y : UScalar ty) : (x ||| y).val = x.val ||| y.val := by
  cases x; cases y; rfl

/-- The `u8 → i64` widening cast of a byte is its value. -/
theorem hcast_u8_I64_val (c : U8) : (UScalar.hcast .I64 c).val = (c.val : ℤ) := by
  rw [UScalar.hcast_val_eq, IScalarTy.I64_numBits_eq]
  apply Int.bmod_eq_of_le
  · norm_num
  · have h := U8.lt_succ_max c
    omega

/-- The signed reading of a byte: two's complement (`i8::from_ne_bytes`). -/
def iq4I8 (b : U8) : ℤ := if 2 * b.val < 256 then (b.val : ℤ) else (b.val : ℤ) - 256

theorem iq4I8_bounds (b : U8) : -128 ≤ iq4I8 b ∧ iq4I8 b ≤ 127 := by
  have h := U8.lt_succ_max b
  unfold iq4I8
  split <;> omega

theorem i8_of_bv_val (b : U8) : (⟨b.bv⟩ : I8).val = iq4I8 b := by
  simp only [iq4I8, IScalar.val, UScalar.val, BitVec.toInt_eq_toNat_cond]
  norm_num

/-- A byte carrying a lattice value's bit pattern reads back as that value. -/
theorem iq4I8_of_bv (x : I8) (b : U8) (h : b.bv = x.bv) : iq4I8 b = x.val := by
  rw [← i8_of_bv_val b, h]

/-! ## The extracted `portable_u8_i8_dot` -/

/-- The signed prefix dot `Σ_{l<n} î8(lut_l) · x_l` of the extracted `portable_u8_i8_dot`. -/
def iq4LutDot (lut : List U8) (xq : List I8) : Nat → ℤ
  | 0 => 0
  | l + 1 => iq4LutDot lut xq l + iq4I8 (lut.getD l 0#u8) * (xq.getD l 0#i8).val

theorem iq4LutDot_eq_sum (lut : List U8) (xq : List I8) (n : Nat) :
    iq4LutDot lut xq n = ∑ l ∈ Finset.range n, iq4I8 (lut.getD l 0#u8) * (xq.getD l 0#i8).val := by
  induction n with
  | zero => simp [iq4LutDot]
  | succ n ih => rw [iq4LutDot, ih, Finset.sum_range_succ]

theorem iq4LutDot_bound (lut : List U8) (xq : List I8) (l : Nat) :
    |iq4LutDot lut xq l| ≤ (l : ℤ) * 16384 := by
  induction l with
  | zero => simp [iq4LutDot]
  | succ l ih =>
      rw [iq4LutDot]
      have h1 := iq4I8_bounds (lut.getD l 0#u8)
      have h2 := i8_val_bounds (xq.getD l 0#i8)
      have hprod : |iq4I8 (lut.getD l 0#u8) * (xq.getD l 0#i8).val| ≤ 16384 :=
        le_trans (abs_mul_le (by norm_num) (by norm_num) (abs_le_of_bounds h1.1 (by linarith [h1.2]))
          (abs_le_of_bounds h2.1 (by linarith [h2.2]))) (by norm_num)
      calc |iq4LutDot lut xq l + iq4I8 (lut.getD l 0#u8) * (xq.getD l 0#i8).val|
          ≤ |iq4LutDot lut xq l| + |iq4I8 (lut.getD l 0#u8) * (xq.getD l 0#i8).val| :=
            abs_add_le _ _
        _ ≤ (l : ℤ) * 16384 + 16384 := add_le_add ih hprod
        _ = ((l + 1 : ℕ) : ℤ) * 16384 := by push_cast; ring

theorem I32_mul_fits {a b : ℤ} (ha : |a| ≤ 128) (hb : |b| ≤ 128) :
    I32.min ≤ a * b ∧ a * b ≤ I32.max := by
  rw [I32.min_eq, I32.max_eq]
  have h := abs_mul_le (by norm_num) (by norm_num) ha hb
  rw [abs_le] at h
  omega

theorem I32_add_fits {a b : ℤ} (ha : |a| ≤ 524288) (hb : |b| ≤ 16384) :
    I32.min ≤ a + b ∧ a + b ≤ I32.max := by
  rw [I32.min_eq, I32.max_eq]
  have h1 := neg_abs_le a
  have h2 := neg_abs_le b
  have h3 := le_abs_self a
  have h4 := le_abs_self b
  omega

/-- Invariant of the `portable_u8_i8_dot` loop: the lane counter is at most the slice length and
the accumulator is the reference prefix sum. -/
def Iq4LutDotInv (lut : List U8) (xq : List I8) (st : I32 × Usize) : Prop :=
  st.2.val ≤ 32 ∧ st.1.val = iq4LutDot lut xq st.2.val

theorem u8_i8_dot_body_spec (codes : Slice U8) (xq : Slice I8)
    (hlen : codes.val.length = 32) (hxq : 32 ≤ xq.val.length)
    (acc : I32) (l : Usize) (hinv : Iq4LutDotInv codes.val xq.val (acc, l)) :
    chart.portable.portable_u8_i8_dot_loop.body codes xq acc l ⦃ r =>
      match r with
      | ControlFlow.done y => y.val = iq4LutDot codes.val xq.val 32
      | ControlFlow.cont st' => Iq4LutDotInv codes.val xq.val st' ∧ 32 - st'.2.val < 32 - l.val ⦄ := by
  obtain ⟨hle, hacc⟩ := hinv
  have hle : l.val ≤ 32 := hle
  have hacc : acc.val = iq4LutDot codes.val xq.val l.val := hacc
  have hlen32 : (Slice.len codes).val = 32 := by rw [Slice.len_val]; exact hlen
  by_cases hlt : l < Slice.len codes
  · have hl32 : l.val < 32 := by
      have h := (UScalar.lt_equiv l (Slice.len codes)).1 hlt
      rw [hlen32] at h; exact h
    unfold chart.portable.portable_u8_i8_dot_loop.body
    rw [if_pos hlt]
    have hlb : l.val < codes.val.length := by rw [hlen]; exact hl32
    refine WP.spec_bind (Slice.index_usize_spec codes l hlb) ?_
    intro b hb
    have hbv : b = codes.val.getD l.val 0#u8 := by
      apply UScalar.eq_of_val_eq
      rw [hb, u8_getD_getElem codes l hlb]
    have hne : core.num.I8.from_ne_bytes (Array.make 1#usize [b]) = ok (⟨b.bv⟩ : I8) :=
      core.num.I8.from_ne_bytes_val _ b (Array.make_val _ _ _)
    rw [hne]
    simp only [bind_tc_ok]
    refine WP.spec_bind ((WP.spec_ok (core.convert.num.FromI32I8.from (⟨b.bv⟩ : I8))).mpr rfl) ?_
    intro i3 hi3
    have hi3v : i3.val = iq4I8 b := by
      rw [← hi3, core.convert.num.FromI32I8.from_val_eq]
      exact (i8_of_bv_val b).symm
    refine WP.spec_bind (Slice.index_usize_spec xq l (by have := hl32; have := hxq; show l.val < xq.val.length; omega)) ?_
    intro x hx
    have hxv : x.val = (xq.val.getD l.val 0#i8).val := by
      rw [hx]; exact i8_getD_getElem xq l (by omega)
    refine WP.spec_bind ((WP.spec_ok (core.convert.num.FromI32I8.from x)).mpr rfl) ?_
    intro i5 hi5
    have hi5v : i5.val = (xq.val.getD l.val 0#i8).val := by
      rw [← hi5, core.convert.num.FromI32I8.from_val_eq, hxv]
    have hb8 := iq4I8_bounds b
    have hx8 := i8_val_bounds (xq.val.getD l.val 0#i8)
    have hfit := I32_mul_fits (a := i3.val) (b := i5.val)
      (by rw [hi3v]; exact abs_le_of_bounds hb8.1 (by linarith [hb8.2]))
      (by rw [hi5v]; exact abs_le_of_bounds hx8.1 (by linarith [hx8.2]))
    refine WP.spec_bind (I32.mul_spec (x := i3) (y := i5) hfit.1 hfit.2) ?_
    intro i6 hi6
    have hi6v : i6.val = iq4I8 b * (xq.val.getD l.val 0#i8).val := by rw [hi6, hi3v, hi5v]
    have haccb : |acc.val| ≤ 524288 := by
      rw [hacc]
      refine le_trans (iq4LutDot_bound codes.val xq.val l.val) ?_
      calc (l.val : ℤ) * 16384 ≤ 32 * 16384 := mul_le_mul_of_nonneg_right (by omega) (by norm_num)
        _ = 524288 := by norm_num
    have hprod6 : |i6.val| ≤ 16384 := by
      calc |i6.val| = |iq4I8 b * (xq.val.getD l.val 0#i8).val| := by rw [hi6v]
        _ ≤ 128 * 128 := abs_mul_le (by norm_num) (by norm_num)
          (abs_le_of_bounds hb8.1 (by linarith [hb8.2])) (abs_le_of_bounds hx8.1 (by linarith [hx8.2]))
        _ = 16384 := by norm_num
    have hfit2 := I32_add_fits (a := acc.val) (b := i6.val) haccb hprod6
    refine WP.spec_bind (I32.add_spec (x := acc) (y := i6) hfit2.1 hfit2.2) ?_
    intro acc1 hacc1
    have hacc1v : acc1.val = acc.val + i6.val := hacc1
    refine WP.spec_bind (Usize.add_spec (x := l) (y := 1#usize) (by scalar_tac)) ?_
    intro l1 hl1
    have hl1v : l1.val = l.val + 1 := hl1
    refine (WP.spec_ok _).mpr ⟨⟨?_, ?_⟩, ?_⟩
    · rw [hl1v]; omega
    · dsimp only
      rw [hacc1v, hacc, hi6v, hbv, hl1v]
      rfl
    · rw [hl1v]; omega
  · unfold chart.portable.portable_u8_i8_dot_loop.body
    rw [if_neg hlt]
    simp only [WP.spec_ok]
    have hl32 : l.val = 32 := by
      have h := (UScalar.lt_equiv l (Slice.len codes)).not.mp hlt
      rw [hlen32] at h; omega
    rw [hacc, hl32]

/-- **The extracted `portable_u8_i8_dot`.** On a 32-byte code slice the `i32` fold is exactly the
signed lattice dot; the fold cannot overflow (`32 · 128 · 128 < 2³¹`), so no fit hypothesis is
needed. -/
theorem iq4_u8_i8_dot_spec (codes : Slice U8) (xq : Slice I8) (hlen : codes.val.length = 32)
    (hxq : 32 ≤ xq.val.length) :
    chart.portable.portable_u8_i8_dot codes xq ⦃ r => r.val = iq4LutDot codes.val xq.val 32 ⦄ := by
  unfold chart.portable.portable_u8_i8_dot chart.portable.portable_u8_i8_dot_loop
  apply loop.spec_decr_nat
    (measure := fun s : I32 × Usize => 32 - s.2.val)
    (inv := fun s => Iq4LutDotInv codes.val xq.val s)
    (post := fun y : I32 => y.val = iq4LutDot codes.val xq.val 32)
  · rintro ⟨acc', l'⟩ hinv'
    dsimp only at hinv' ⊢
    obtain ⟨r, hr, hpost⟩ := WP.spec_imp_exists (u8_i8_dot_body_spec codes xq hlen hxq acc' l' hinv')
    rw [hr]
    rcases r with y | s'
    · exact (WP.spec_ok _).mpr hpost
    · exact (WP.spec_ok _).mpr hpost
  · unfold Iq4LutDotInv
    refine ⟨by simp, ?_⟩
    have h0 : (0#i32).val = 0 := by decide
    rw [h0]
    simp [iq4LutDot]

/-! ## The extracted LUT fill loop -/

/-- The 4-bit code of LUT lane `k`: the low nibbles of the sixteen code bytes are lanes `0..16`,
their high nibbles lanes `16..32`. -/
def iq4CodeOfBytes (qs : List U8) (k : Nat) : Nat :=
  if k < 16 then (qs.getD k 0#u8).val &&& 15 else (qs.getD (k - 16) 0#u8).val >>> 4

/-- The LUT lane `k` after `l` of the sixteen iterations: the lattice value once written (lane `k`
at iteration `k`, lane `16 + k` at iteration `k − 16`), `0` before. -/
def iq4LutValAt (qs : List U8) (l k : Nat) : ℤ :=
  if k < l ∨ (16 ≤ k ∧ k < 16 + l) then iq4_nlNat (iq4CodeOfBytes qs k) else 0

/-- Invariant of `decode_step_portable_loop`: at most sixteen iterations done, every lane's signed
reading is its reference value. -/
def Iq4LutInv (qs : List U8) (st : Array U8 32#usize × Usize) : Prop :=
  st.2.val ≤ 16 ∧ ∀ k, k < 32 → iq4I8 (st.1.val.getD k 0#u8) = iq4LutValAt qs st.2.val k

theorem kvalues_len : quant.KVALUES_IQ4NL.val.length = 16 := by
  rw [KVALUES_IQ4NL_list]; norm_num

theorem lut_body_spec (qs : Slice U8) (hqs : 16 ≤ qs.val.length) (lut : Array U8 32#usize) (j : Usize)
    (hinv : Iq4LutInv qs.val (lut, j)) :
    chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable_loop.body qs lut j
      ⦃ r =>
      match r with
      | ControlFlow.done a => ∀ k, k < 32 → iq4I8 (a.val.getD k 0#u8) = iq4_nlNat (iq4CodeOfBytes qs.val k)
      | ControlFlow.cont st' => Iq4LutInv qs.val st' ∧ 16 - st'.2.val < 16 - j.val ⦄ := by
  obtain ⟨hj0, hvals0⟩ := hinv
  have hj : j.val ≤ 16 := hj0
  have hvals : ∀ k, k < 32 → iq4I8 (lut.val.getD k 0#u8) = iq4LutValAt qs.val j.val k := hvals0
  have h16 : ((16#usize : Usize).val) = 16 := by norm_num
  by_cases hlt : j < 16#usize
  · have hj16 : j.val < 16 := by
      have h := (UScalar.lt_equiv j 16#usize).1 hlt
      rw [h16] at h; exact h
    unfold chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable_loop.body
    rw [if_pos hlt]
    refine WP.spec_bind (Slice.index_usize_spec qs j
      (by have h1 := hj16; have h2 := hqs; show j.val < qs.val.length; omega)) ?_
    intro i hi
    have hival : i.val = (qs.val.getD j.val 0#u8).val := by
      rw [← u8_getD_getElem qs j (by omega)]
      exact congrArg UScalar.val hi
    have hilt : i.val < 256 := by rw [hival]; exact U8.lt_succ_max _
    refine WP.spec_bind (UScalar.and_spec i 15#u8) ?_
    intro i1 hi1
    have hi1v : i1.val = i.val &&& 15 := by
      rw [hi1.1, UScalar_and_val]
      rfl
    have hi1lt : i1.val < 16 := by
      rw [hi1v]
      exact Nat.and_lt_two_pow _ (n := 4) (by norm_num : (15 : ℕ) < 2 ^ 4)
    refine WP.spec_bind ((WP.spec_ok (core.convert.num.FromUsizeU8.from i1)).mpr rfl) ?_
    intro i2 hi2
    have hi2v : i2.val = i1.val := by rw [← hi2, core.convert.num.FromUsizeU8.from_val_eq]
    have hi2lt : i2.val < 16 := by rw [hi2v]; exact hi1lt
    have hi2len : i2.val < quant.KVALUES_IQ4NL.val.length := by rw [kvalues_len]; exact hi2lt
    refine WP.spec_bind (Array.index_usize_spec quant.KVALUES_IQ4NL i2 hi2len) ?_
    intro i3 hi3
    have hi3v : i3.val = iq4_nlNat i2.val := by
      rw [← KVALUES_IQ4NL_val i2.val hi2lt, getD_of_lt 0#i8 hi2len, hi3]
    refine WP.spec_bind (core.num.I8.cast_unsigned.step_spec i3) ?_
    intro i4 hi4
    have hi4v : iq4I8 i4 = iq4_nlNat i2.val := by rw [← hi3v]; exact iq4I8_of_bv i3 i4 hi4
    have hjlen : j.val < lut.val.length := by rw [Array.property lut]; scalar_tac
    refine WP.spec_bind (Array.update_spec lut j i4 hjlen) ?_
    intro lut1 hlut1
    have hlut1 : lut1 = lut.set j i4 := hlut1
    have hlut1len : lut1.val.length = 32 := Array.property lut1
    refine WP.spec_bind (U8.ShiftRight_IScalar_spec i 4#i32 (by simp) (by simp)) ?_
    intro i5 hi5
    have hi5v : i5.val = i.val >>> 4 := hi5.1
    refine WP.spec_bind ((WP.spec_ok (core.convert.num.FromUsizeU8.from i5)).mpr rfl) ?_
    intro i6 hi6
    have hi6v : i6.val = i5.val := by rw [← hi6, core.convert.num.FromUsizeU8.from_val_eq]
    have hi6lt : i6.val < 16 := by
      rw [hi6v, hi5v, hival, Nat.shiftRight_eq_div_pow]
      omega
    have hi6len : i6.val < quant.KVALUES_IQ4NL.val.length := by rw [kvalues_len]; exact hi6lt
    refine WP.spec_bind (Array.index_usize_spec quant.KVALUES_IQ4NL i6 hi6len) ?_
    intro i7 hi7
    have hi7v : i7.val = iq4_nlNat i6.val := by
      rw [← KVALUES_IQ4NL_val i6.val hi6lt, getD_of_lt 0#i8 hi6len, hi7]
    refine WP.spec_bind (core.num.I8.cast_unsigned.step_spec i7) ?_
    intro i8 hi8
    have hi8v : iq4I8 i8 = iq4_nlNat i6.val := by rw [← hi7v]; exact iq4I8_of_bv i7 i8 hi8
    refine WP.spec_bind (Usize.add_spec (x := j) (y := 16#usize) (by scalar_tac)) ?_
    intro i9 hi9
    have hi9v : i9.val = j.val + 16 := hi9
    have hi9len : i9.val < lut1.val.length := by rw [hlut1len]; omega
    refine WP.spec_bind (Array.update_spec lut1 i9 i8 hi9len) ?_
    intro a ha
    have hav : a = lut1.set i9 i8 := ha
    refine WP.spec_bind (Usize.add_spec (x := j) (y := 1#usize) (by scalar_tac)) ?_
    intro j1 hj1
    have hj1v : j1.val = j.val + 1 := hj1
    refine (WP.spec_ok _).mpr ⟨⟨?_, ?_⟩, ?_⟩
    · dsimp only
      rw [hj1v]; omega
    · dsimp only
      intro k hk
      have hi9k : i9.val < (lut.val.set j.val i4).length := by
        rw [List.length_set]
        have h32 : lut.val.length = 32 := by rw [Array.property lut]; decide
        omega
      rw [hav, hlut1, Array.set_val_eq, Array.set_val_eq, getD_set 0#u8 _ _ _ _ hi9k,
        getD_set 0#u8 _ _ _ _ hjlen, hi9v, hj1v]
      by_cases hkj16 : k = j.val + 16
      · subst k
        rw [if_pos rfl, hi8v, iq4LutValAt,
          if_pos (Or.inr ⟨by omega, by omega⟩),
          iq4CodeOfBytes, if_neg (show ¬ j.val + 16 < 16 by omega),
          show j.val + 16 - 16 = j.val from by omega, hi6v, hi5v, hival]
      · rw [if_neg hkj16]
        by_cases hkj : k = j.val
        · subst k
          rw [if_pos rfl, hi4v, iq4LutValAt, if_pos (Or.inl (by omega)),
            iq4CodeOfBytes, if_pos hj16, hi2v, hi1v, hival]
        · rw [if_neg hkj, hvals k hk, iq4LutValAt, iq4LutValAt]
          have hiff : (k < j.val ∨ (16 ≤ k ∧ k < 16 + j.val))
              ↔ (k < j.val + 1 ∨ (16 ≤ k ∧ k < 16 + (j.val + 1))) := by
            constructor
            · rintro (h | ⟨h1, h2⟩)
              · exact Or.inl (by omega)
              · exact Or.inr ⟨h1, by omega⟩
            · rintro (h | ⟨h1, h2⟩)
              · by_cases hkj' : k = j.val
                · exact absurd hkj' hkj
                · exact Or.inl (by omega)
              · rcases lt_or_eq_of_le (show k ≤ 16 + j.val by omega) with h | h
                · exact Or.inr ⟨h1, h⟩
                · exact absurd (show k = j.val + 16 by omega) hkj16
          by_cases hc : k < j.val ∨ (16 ≤ k ∧ k < 16 + j.val)
          · rw [if_pos hc, if_pos (hiff.mp hc)]
          · rw [if_neg hc, if_neg (fun h' => hc (hiff.mpr h'))]
    · dsimp only
      rw [hj1v]
      omega
  · unfold chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable_loop.body
    rw [if_neg hlt]
    simp only [WP.spec_ok]
    have hj16 : j.val = 16 := by
      have h := (UScalar.lt_equiv j 16#usize).not.mp hlt
      rw [h16] at h; omega
    intro k hk
    rw [hvals k hk, hj16, iq4LutValAt,
      if_pos (Or.elim (Nat.lt_or_ge k 16) Or.inl (fun h => Or.inr ⟨h, by omega⟩))]

/-- **The extracted LUT fill.** From the all-zero 32-entry array the loop fills every lane with
its lattice value's bit pattern. -/
theorem iq4_lut_loop_spec (qs : Slice U8) (hqs : 16 ≤ qs.val.length) :
    chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable_loop qs
        (Array.repeat 32#usize 0#u8) 0#usize
      ⦃ r => ∀ k, k < 32 → iq4I8 (r.val.getD k 0#u8) = iq4_nlNat (iq4CodeOfBytes qs.val k) ⦄ := by
  unfold chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable_loop
  apply loop.spec_decr_nat
    (measure := fun s : Array U8 32#usize × Usize => 16 - s.2.val)
    (inv := fun s => Iq4LutInv qs.val s)
    (post := fun a : Array U8 32#usize => ∀ k, k < 32 →
      iq4I8 (a.val.getD k 0#u8) = iq4_nlNat (iq4CodeOfBytes qs.val k))
  · rintro ⟨lut', j'⟩ hinv'
    dsimp only at hinv' ⊢
    obtain ⟨r, hr, hpost⟩ := WP.spec_imp_exists (lut_body_spec qs hqs lut' j' hinv')
    rw [hr]
    rcases r with a | s'
    · exact (WP.spec_ok _).mpr hpost
    · exact (WP.spec_ok _).mpr hpost
  · unfold Iq4LutInv
    refine ⟨by simp, ?_⟩
    intro k hk
    have h0 : (0#usize).val = 0 := by decide
    have hrep : (Array.repeat 32#usize 0#u8).val.getD k 0#u8 = 0#u8 := by
      have h32 : ((32#usize : Usize).val) = 32 := by decide
      simp only [Array.repeat_val, List.getD_eq_getElem?_getD, List.getElem?_replicate, h32, if_pos hk,
        Option.getD_some]
    have hi0 : iq4I8 0#u8 = 0 := by decide
    have hzero : iq4LutValAt qs.val (0#usize).val k = 0 := by
      unfold iq4LutValAt
      rw [h0]
      simp
    show iq4I8 ((Array.repeat 32#usize 0#u8).val.getD k 0#u8) = iq4LutValAt qs.val (0#usize).val k
    rw [hrep, hi0, hzero]

/-! ## The extracted portable decode step -/

/-- The code bytes of group `ib` of block `b` as the model's code function of the slice. -/
theorem iq4CodeOfBytes_slice (row : List U8) (b ib l : Nat)
    (he : 136 * b + 8 + 16 * ib + 16 ≤ row.length) (hl : l < 32) :
    iq4CodeOfBytes (row.slice (136 * b + 8 + 16 * ib) (136 * b + 8 + 16 * ib + 16)) l
      = iq4Code row b ib l := by
  unfold iq4CodeOfBytes iq4Code iq4Byte
  by_cases h : l < 16
  · rw [if_pos h, if_pos h, getD_slice 0#u8 row _ _ l he (by omega),
      show (136 * b + 8 + 16 * ib) + l = 136 * b + (8 + 16 * ib + l) by omega]
  · rw [if_neg h, if_neg h, getD_slice 0#u8 row _ _ (l - 16) he (by omega),
      show (136 * b + 8 + 16 * ib) + (l - 16) = 136 * b + (8 + 16 * ib + (l - 16)) by omega]

theorem usize1 : ((1#usize : Usize).val) = 1 := by decide
theorem usize2 : ((2#usize : Usize).val) = 2 := by decide
theorem usize3 : ((3#usize : Usize).val) = 3 := by decide
theorem usize4 : ((4#usize : Usize).val) = 4 := by decide
theorem usize8 : ((8#usize : Usize).val) = 8 := by decide
theorem usize16 : ((16#usize : Usize).val) = 16 := by decide
theorem usize32 : ((32#usize : Usize).val) = 32 := by decide
theorem usize136 : ((136#usize : Usize).val) = 136 := by decide

/-- `Usize.max` is at least `2¹⁶`: every offset this module forms fits on both width models. -/
theorem usize_max_big : (2 ^ 16 : ℕ) ≤ Usize.max := by
  have h := Usize.cMax_bound_concrete.1
  omega

theorem Usize_add1_spec (x : Usize) (h : x.val + 1 ≤ Usize.max) :
    ∃ z, x + 1#usize = ok z ∧ z.val = x.val + 1 := by
  obtain ⟨z, hz, hzv⟩ := WP.spec_imp_exists (Usize.add_spec (x := x) (y := 1#usize) (by rw [usize1]; exact h))
  exact ⟨z, hz, by rw [hzv, usize1]⟩

theorem Usize_add2_spec (x : Usize) (h : x.val + 2 ≤ Usize.max) :
    ∃ z, x + 2#usize = ok z ∧ z.val = x.val + 2 := by
  obtain ⟨z, hz, hzv⟩ := WP.spec_imp_exists (Usize.add_spec (x := x) (y := 2#usize) (by rw [usize2]; exact h))
  exact ⟨z, hz, by rw [hzv, usize2]⟩

theorem Usize_add3_spec (x : Usize) (h : x.val + 3 ≤ Usize.max) :
    ∃ z, x + 3#usize = ok z ∧ z.val = x.val + 3 := by
  obtain ⟨z, hz, hzv⟩ := WP.spec_imp_exists (Usize.add_spec (x := x) (y := 3#usize) (by rw [usize3]; exact h))
  exact ⟨z, hz, by rw [hzv, usize3]⟩

theorem Usize_add4_spec (x : Usize) (h : x.val + 4 ≤ Usize.max) :
    ∃ z, x + 4#usize = ok z ∧ z.val = x.val + 4 := by
  obtain ⟨z, hz, hzv⟩ := WP.spec_imp_exists (Usize.add_spec (x := x) (y := 4#usize) (by rw [usize4]; exact h))
  exact ⟨z, hz, by rw [hzv, usize4]⟩

theorem Usize_add8_spec (x : Usize) (h : x.val + 8 ≤ Usize.max) :
    ∃ z, x + 8#usize = ok z ∧ z.val = x.val + 8 := by
  obtain ⟨z, hz, hzv⟩ := WP.spec_imp_exists (Usize.add_spec (x := x) (y := 8#usize) (by rw [usize8]; exact h))
  exact ⟨z, hz, by rw [hzv, usize8]⟩

theorem Usize_add16_spec (x : Usize) (h : x.val + 16 ≤ Usize.max) :
    ∃ z, x + 16#usize = ok z ∧ z.val = x.val + 16 := by
  obtain ⟨z, hz, hzv⟩ := WP.spec_imp_exists (Usize.add_spec (x := x) (y := 16#usize) (by rw [usize16]; exact h))
  exact ⟨z, hz, by rw [hzv, usize16]⟩

/-- The intermediate values of one extracted decode step, each with its extracted equality and its
model value. Shared by the success theorem and the two refusal theorems. -/
structure Iq4StepFacts (row : Slice U8) (g : Usize) where
  b : Usize
  hdiv : g / 8#usize = ok b
  hb : b.val = g.val / 8
  ib : Usize
  hrem : g % 8#usize = ok ib
  hib : ib.val = g.val % 8
  hiblt : ib.val < 8
  hbrow : 136 * b.val + 136 ≤ row.val.length
  off : Usize
  hoff : b * 136#usize = ok off
  hoffv : off.val = 136 * b.val
  hbyte0 : Slice.index_usize row off = ok (row.val.getD (136 * b.val) 0#u8)
  i3 : Usize
  h3 : off + 1#usize = ok i3
  hbyte1 : Slice.index_usize row i3 = ok (row.val.getD (136 * b.val + 1) 0#u8)
  i6 : Usize
  h6 : off + 2#usize = ok i6
  hbyte2 : Slice.index_usize row i6 = ok (row.val.getD (136 * b.val + 2) 0#u8)
  i8 : Usize
  h8 : off + 3#usize = ok i8
  hbyte3 : Slice.index_usize row i8 = ok (row.val.getD (136 * b.val + 3) 0#u8)
  i10 : Usize
  h10 : off + 4#usize = ok i10
  i11 : Usize
  h11 : ib / 2#usize = ok i11
  h11v : i11.val = ib.val / 2
  i12 : Usize
  h12 : i10 + i11 = ok i12
  h12v : i12.val = 136 * b.val + 4 + ib.val / 2
  hbyteLo : Slice.index_usize row i12 = ok (row.val.getD (136 * b.val + 4 + ib.val / 2) 0#u8)
  i14 : Usize
  h14 : ib % 2#usize = ok i14
  h14v : i14.val = ib.val % 2
  i15 : Usize
  h15 : 4#usize * i14 = ok i15
  h15v : i15.val = 4 * (ib.val % 2)
  i16 : U8
  h16 : (row.val.getD (136 * b.val + 4 + ib.val / 2) 0#u8) >>> i15 = ok i16
  h16v : i16.val = (row.val.getD (136 * b.val + 4 + ib.val / 2) 0#u8).val >>> (4 * (ib.val % 2))
  lo : U8
  hlo : lift (i16 &&& 15#u8) = ok lo
  hlov : lo.val = (row.val.getD (136 * b.val + 4 + ib.val / 2) 0#u8).val >>> (4 * (ib.val % 2)) &&& 15
  hlolt : lo.val < 16
  i17 : Usize
  h17 : 2#usize * ib = ok i17
  h17v : i17.val = 2 * ib.val
  i18 : U16
  h18 : (iq4ScalesH row.val b.val) >>> i17 = ok i18
  h18v : i18.val = (iq4ScalesH row.val b.val).val >>> (2 * ib.val)
  i19 : U16
  h19 : lift (i18 &&& 3#u16) = ok i19
  h19v : i19.val = ((iq4ScalesH row.val b.val).val >>> (2 * ib.val)) &&& 3
  hi : U8
  hhi : lift (UScalar.cast .U8 i19) = ok hi
  hhiv : hi.val = ((iq4ScalesH row.val b.val).val >>> (2 * ib.val)) &&& 3
  hhilt : hi.val < 4
  i20 : U8
  h20 : hi <<< 4#i32 = ok i20
  h20v : i20.val = hi.val * 16
  i21 : U8
  h21 : lift (lo ||| i20) = ok i21
  h21v : i21.val = (iq4Lo row.val b.val ib.val) + 16 * (iq4Hi row.val b.val ib.val)
  i23 : I64
  h23 : UScalar.hcast .I64 i21 - 32#i64 = ok i23
  h23v : i23.val = iq4Dm row.val b.val ib.val
  i24 : Usize
  h24 : off + 8#usize = ok i24
  i25 : Usize
  h25 : 16#usize * ib = ok i25
  h25v : i25.val = 16 * ib.val
  i26 : Usize
  h26 : i24 + i25 = ok i26
  h26v : i26.val = 136 * b.val + 8 + 16 * ib.val
  i28 : Usize
  h28 : i26 + 16#usize = ok i28
  h28v : i28.val = 136 * b.val + 8 + 16 * ib.val + 16
  qs : Slice U8
  hqs : core.slice.index.Slice.index (core.slice.index.SliceIndexRangeUsizeSlice Std.U8) row
      { start := i26, «end» := i28 } = ok qs
  hqsval : qs.val = row.val.slice (136 * b.val + 8 + 16 * ib.val) (136 * b.val + 8 + 16 * ib.val + 16)
  hqslen : qs.val.length = 16
  xbase : Usize
  hxbase : g * chart.ACT_QK = ok xbase
  hxbasev : xbase.val = 32 * g.val
  i29 : Usize
  h29 : xbase + chart.ACT_QK = ok i29
  h29v : i29.val = 32 * g.val + 32

theorem iq4_step_facts (row : Slice U8) (codes : Slice I8) (g : Usize)
    (hrow : 136 * (g.val / 8 + 1) ≤ row.val.length)
    (hcodes : 32 * (g.val + 1) ≤ codes.val.length) : ∃ _f : Iq4StepFacts row g, True := by
  have hbig : (2 ^ 16 : ℕ) ≤ Usize.max := usize_max_big
  have hrowmax : row.val.length ≤ Usize.max := Slice.property row
  have hcmax : codes.val.length ≤ Usize.max := Slice.property codes
  obtain ⟨b, hb, hbv⟩ := WP.spec_imp_exists (Usize.div_spec (x := g) (y := 8#usize) (by simp))
  have hb8 : b.val = g.val / 8 := by rw [hbv, usize8]
  obtain ⟨ib, hib, hibv⟩ := WP.spec_imp_exists (Usize.rem_spec g (y := 8#usize) (by simp))
  have hib8 : ib.val = g.val % 8 := by rw [hibv, usize8]
  have hiblt : ib.val < 8 := by rw [hib8]; omega
  have hbrow : 136 * b.val + 136 ≤ row.val.length := by
    have h : 136 * (g.val / 8 + 1) = 136 * b.val + 136 := by rw [← hb8]; ring
    rw [h] at hrow
    exact hrow
  obtain ⟨off, hoff, hoffv2⟩ :=
    WP.spec_imp_exists (Usize.mul_spec (x := b) (y := 136#usize)
      (by rw [usize136]; have := hbrow; have := hrowmax; omega))
  have hoffeq : off.val = 136 * b.val := by rw [hoffv2, usize136]; omega
  have hoffb : off.val + 4 ≤ Usize.max := by rw [hoffeq]; have := hbrow; have := hrowmax; omega
  have hbyte0 : Slice.index_usize row off = ok (row.val.getD (136 * b.val) 0#u8) := by
    rw [slice_index_usize_getD row off (by rw [hoffeq]; have := hbrow; omega), ← hoffeq]
  obtain ⟨i3, hi3, hi3v⟩ := Usize_add1_spec off (by rw [hoffeq]; have := hbrow; have := hrowmax; omega)
  have hbyte1 : Slice.index_usize row i3 = ok (row.val.getD (136 * b.val + 1) 0#u8) := by
    rw [slice_index_usize_getD row i3 (by rw [hi3v, hoffeq]; have := hbrow; omega), ← hoffeq, ← hi3v]
  obtain ⟨i6, hi6, hi6v⟩ := Usize_add2_spec off (by rw [hoffeq]; have := hbrow; have := hrowmax; omega)
  have hbyte2 : Slice.index_usize row i6 = ok (row.val.getD (136 * b.val + 2) 0#u8) := by
    rw [slice_index_usize_getD row i6 (by rw [hi6v, hoffeq]; have := hbrow; omega), ← hoffeq, ← hi6v]
  obtain ⟨i8, hi8, hi8v⟩ := Usize_add3_spec off (by rw [hoffeq]; have := hbrow; have := hrowmax; omega)
  have hbyte3 : Slice.index_usize row i8 = ok (row.val.getD (136 * b.val + 3) 0#u8) := by
    rw [slice_index_usize_getD row i8 (by rw [hi8v, hoffeq]; have := hbrow; omega), ← hoffeq, ← hi8v]
  obtain ⟨i10, hi10, hi10v⟩ := Usize_add4_spec off hoffb
  obtain ⟨i11, hi11, hi11v⟩ := WP.spec_imp_exists (Usize.div_spec (x := ib) (y := 2#usize) (by simp))
  have h11v : i11.val = ib.val / 2 := by rw [hi11v, usize2]
  obtain ⟨i12, hi12, hi12v⟩ := WP.spec_imp_exists (Usize.add_spec (x := i10) (y := i11)
    (by rw [hi10v, hoffeq]; have := hbrow; have := hiblt; have := hrowmax; omega))
  have h12v : i12.val = 136 * b.val + 4 + ib.val / 2 := by rw [hi12v, hi10v, hoffeq, h11v]
  have hbyteLo : Slice.index_usize row i12 = ok (row.val.getD (136 * b.val + 4 + ib.val / 2) 0#u8) := by
    rw [slice_index_usize_getD row i12 (by rw [h12v]; have := hbrow; have := hiblt; omega),
      ← hoffeq, ← hi10v, ← h11v, ← hi12v]
  obtain ⟨i14, hi14, hi14v⟩ := WP.spec_imp_exists (Usize.rem_spec ib (y := 2#usize) (by simp))
  have h14v : i14.val = ib.val % 2 := by rw [hi14v, usize2]
  have hi14lt : i14.val < 2 := by rw [h14v]; omega
  obtain ⟨i15, hi15, hi15v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := 4#usize) (y := i14)
    (by rw [usize4]; have := hi14lt; have := hbig; omega))
  have h15v : i15.val = 4 * (ib.val % 2) := by rw [hi15v, usize4, h14v]
  have hi4 : ((4#i32 : I32)).toNat = 4 := rfl
  obtain ⟨i16, hi16, hi16v⟩ :=
    WP.spec_imp_exists (U8.ShiftRight_spec (row.val.getD (136 * b.val + 4 + ib.val / 2) 0#u8) i15
      (by rw [h15v]; omega))
  have h16v : i16.val = (row.val.getD (136 * b.val + 4 + ib.val / 2) 0#u8).val >>> (4 * (ib.val % 2)) := by
    rw [hi16v.1, h15v]
  obtain ⟨lo, hlo, hlo_and⟩ := WP.spec_imp_exists (UScalar.and_spec i16 15#u8)
  have h15v' : ((15#u8 : U8).val) = 15 := by decide
  have hlov : lo.val = (row.val.getD (136 * b.val + 4 + ib.val / 2) 0#u8).val >>> (4 * (ib.val % 2)) &&& 15 := by
    simp only [hlo_and.1, UScalar_and_val, h16v, h15v']
  have hlolt : lo.val < 16 := by
    rw [hlov]
    exact Nat.and_lt_two_pow _ (n := 4) (by norm_num : (15 : ℕ) < 2 ^ 4)
  obtain ⟨i17, hi17, hi17v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := 2#usize) (y := ib)
    (by rw [usize2]; have := hiblt; have := hbig; omega))
  have h17v : i17.val = 2 * ib.val := by rw [hi17v, usize2]
  obtain ⟨i18, hi18, hi18v⟩ :=
    WP.spec_imp_exists (U16.ShiftRight_spec (iq4ScalesH row.val b.val) i17
      (by rw [h17v]; have := hiblt; omega))
  have h18v : i18.val = (iq4ScalesH row.val b.val).val >>> (2 * ib.val) := by
    simp only [hi18v.1, h17v]
  obtain ⟨i19, hi19, hi19_and⟩ := WP.spec_imp_exists (UScalar.and_spec i18 3#u16)
  have h3v' : ((3#u16 : U16).val) = 3 := by decide
  have h19v : i19.val = ((iq4ScalesH row.val b.val).val >>> (2 * ib.val)) &&& 3 := by
    simp only [hi19_and.1, UScalar_and_val, h18v, h3v']
  have hi19lt : i19.val < 4 := by
    rw [h19v]
    exact Nat.and_lt_two_pow _ (n := 2) (by norm_num : (3 : ℕ) < 2 ^ 2)
  obtain ⟨hi, hhi, hhiv0⟩ := WP.spec_imp_exists (UScalar.cast_inBounds_spec .U8 i19
    (by have := hi19lt; simp only [UScalar.max, UScalarTy.U8_numBits_eq]; omega))
  have hhiv : hi.val = ((iq4ScalesH row.val b.val).val >>> (2 * ib.val)) &&& 3 := by
    simp only [hhiv0, h19v]
  have hhilt : hi.val < 4 := by
    rw [hhiv]
    exact Nat.and_lt_two_pow _ (n := 2) (by norm_num : (3 : ℕ) < 2 ^ 2)
  obtain ⟨i20, hi20, hi20v⟩ :=
    WP.spec_imp_exists (U8.ShiftLeft_IScalar_spec hi 4#i32 (by simp) (by simp))
  have h20v : i20.val = hi.val * 16 := by
    obtain ⟨h1, h2⟩ := hi20v
    rw [h1]
    have hs : (4#i32 : I32).toNat = 4 := rfl
    have hlt : hi.val * 2 ^ 4 < U8.size := by
      have hsize : U8.size = 256 := by simp [U8.size, U8.numBits]
      rw [hsize]
      have := hhilt
      omega
    rw [Nat.shiftLeft_eq, hs, Nat.mod_eq_of_lt hlt]
    ring
  obtain ⟨i21, hi21, hi21_or⟩ := WP.spec_imp_exists (UScalar.or_spec lo i20)
  have h21v : i21.val = (iq4Lo row.val b.val ib.val) + 16 * (iq4Hi row.val b.val ib.val) := by
    rw [hi21_or.1, UScalar_or_val, h20v]
    unfold iq4Lo iq4Hi iq4Byte
    rw [← Nat.add_assoc, ← hlov, hhiv]
    have hshift : (((iq4ScalesH row.val b.val).val >>> (2 * ib.val) &&& 3) * 16)
        = ((iq4ScalesH row.val b.val).val >>> (2 * ib.val) &&& 3) <<< 4 := by
      rw [Nat.shiftLeft_eq]
    rw [hshift]
    exact nat_or_shiftLeft_eq lo.val ((iq4ScalesH row.val b.val).val >>> (2 * ib.val) &&& 3) hlolt
      (lt_trans (Nat.and_lt_two_pow _ (n := 2) (by norm_num : (3 : ℕ) < 2 ^ 2))
        (by norm_num : (4 : ℕ) < 16))
  have hi22 : I64.Insts.CoreConvertFromU8.from i21 = ok (UScalar.hcast .I64 i21) := rfl
  have hi22v : (UScalar.hcast .I64 i21).val
      = ((iq4Lo row.val b.val ib.val + 16 * iq4Hi row.val b.val ib.val : ℕ) : ℤ) := by
    rw [hcast_u8_I64_val, h21v]
  have h32i : ((32#i64 : I64).val) = 32 := by decide
  have hloq : iq4Lo row.val b.val ib.val < 16 := by
    unfold iq4Lo iq4Byte
    rw [← Nat.add_assoc, ← hlov]
    exact hlolt
  have hhiq : iq4Hi row.val b.val ib.val < 16 := by
    show ((iq4ScalesH row.val b.val).val >>> (2 * ib.val)) &&& 3 < 16
    rw [← hhiv]
    have := hhilt
    omega
  have hlohi : I64.min ≤ ((iq4Lo row.val b.val ib.val + 16 * iq4Hi row.val b.val ib.val : ℕ) : ℤ) - 32 ∧
      ((iq4Lo row.val b.val ib.val + 16 * iq4Hi row.val b.val ib.val : ℕ) : ℤ) - 32 ≤ I64.max := by
    rw [I64.min_eq, I64.max_eq]
    have := hlolt
    have := hhilt
    have := hloq
    have := hhiq
    push_cast
    omega
  obtain ⟨i23, hi23, hi23v⟩ :=
    WP.spec_imp_exists (I64.sub_spec (x := UScalar.hcast .I64 i21) (y := 32#i64)
      (by rw [hi22v, h32i]; exact hlohi.1)
      (by rw [hi22v, h32i]; exact hlohi.2))
  have h23v : i23.val = iq4Dm row.val b.val ib.val := by
    rw [hi23v, hi22v, iq4Dm, h32i]
    exact (iq4XsSubScale_eq (iq4Lo row.val b.val ib.val) (iq4Hi row.val b.val ib.val) hloq hhiq).symm
  obtain ⟨i24, hi24, hi24v⟩ := Usize_add8_spec off (by rw [hoffeq]; have := hbrow; have := hrowmax; omega)
  obtain ⟨i25, hi25, hi25v⟩ := WP.spec_imp_exists (Usize.mul_spec (x := 16#usize) (y := ib)
    (by rw [usize16]; have := hiblt; have := hbig; omega))
  have h25v : i25.val = 16 * ib.val := by rw [hi25v, usize16]
  obtain ⟨i26, hi26, hi26v⟩ := WP.spec_imp_exists (Usize.add_spec (x := i24) (y := i25)
    (by rw [hi24v, hoffeq, h25v]; have := hbrow; have := hiblt; have := hrowmax; omega))
  have h26v : i26.val = 136 * b.val + 8 + 16 * ib.val := by rw [hi26v, hi24v, hoffeq, h25v]
  obtain ⟨i28, hi28, hi28v⟩ := Usize_add16_spec i26
    (by rw [h26v]; have := hbrow; have := hiblt; have := hrowmax; omega)
  have h28v : i28.val = 136 * b.val + 8 + 16 * ib.val + 16 := by
    rw [hi28v, hi26v]; omega
  obtain ⟨qs, hqs, hqsval⟩ : ∃ qs, core.slice.index.Slice.index
      (core.slice.index.SliceIndexRangeUsizeSlice Std.U8) row
      { start := i26, «end» := i28 } = ok qs ∧
      qs.val = row.val.slice (136 * b.val + 8 + 16 * ib.val) (136 * b.val + 8 + 16 * ib.val + 16) := by
    simp only [core.slice.index.Slice.index, core.slice.index.SliceIndexRangeUsizeSlice.index]
    rw [if_pos ⟨by rw [UScalar.le_equiv, h26v, h28v]; omega,
      by simp [Slice.length, h28v]; omega⟩]
    exact ⟨_, rfl, by rw [Slice.from_val, h26v, h28v]⟩
  have hqslen : qs.val.length = 16 := by
    rw [hqsval, List.slice_length]
    omega
  have hgbound : 32 * g.val + 32 ≤ Usize.max := by omega
  obtain ⟨xbase, hxbase, hxbasev⟩ := WP.spec_imp_exists (Usize.mul_spec (x := g) (y := chart.ACT_QK)
    (by rw [ACT_QK_val]; omega))
  have hxbasev : xbase.val = 32 * g.val := by rw [hxbasev, ACT_QK_val]; omega
  obtain ⟨i29, hi29, hi29v⟩ := WP.spec_imp_exists (Usize.add_spec (x := xbase) (y := chart.ACT_QK)
    (by rw [ACT_QK_val, hxbasev]; omega))
  have h29v : i29.val = 32 * g.val + 32 := by rw [hi29v, ACT_QK_val, hxbasev]
  exact ⟨⟨b, hb, hb8, ib, hib, hib8, hiblt, hbrow, off, hoff, hoffeq, hbyte0, i3, hi3, hbyte1, i6, hi6, hbyte2, i8, hi8, hbyte3, i10, hi10, i11, hi11, h11v, i12, hi12, h12v, hbyteLo, i14, hi14, h14v, i15, hi15, h15v, i16, hi16, h16v, lo, hlo, hlov, hlolt, i17, hi17, h17v, i18, hi18, h18v, i19, hi19, h19v, hi, hhi, hhiv, hhilt, i20, hi20, h20v, i21, hi21, h21v, i23, hi23, h23v, i24, hi24, i25, hi25, h25v, i26, hi26, h26v, i28, hi28, h28v, qs, hqs, hqsval, hqslen, xbase, hxbase, hxbasev, i29, hi29, h29v⟩, trivial⟩

/-- **The extracted portable decode step.** For group `g` (block `b = g / 8`, sub-block
`ib = g % 8`) of a row whose first `136·(b+1)` bytes are present and whose activation codes cover
the group's 32 lanes: if the block's `f16` scale decodes to `d` and `d · dm` fits `i64`, the step
emits `(0, d · dm, 0, Σ_j iq4_nl c_j · x_j, 0)` to the sink and returns `1`. -/
theorem iq4_decode_step_portable_spec {S : Type} (sink : chart.GroupSink S) (row : Slice U8)
    (g total : Usize) (codes : Slice I8) (xsums : Slice I32) (emit : S) (d : I64)
    (hrow : 136 * (g.val / 8 + 1) ≤ row.length)
    (hcodes : 32 * (g.val + 1) ≤ codes.length)
    (hd : chart.portable.f16_to_fixed_fast (iq4DWord row.val (g.val / 8)) = ok (some d))
    (hmul : I64.min ≤ d.val * iq4Dm row.val (g.val / 8) (g.val % 8) ∧
      d.val * iq4Dm row.val (g.val / 8) (g.val % 8) ≤ I64.max) :
    ∃ ws dot : I64,
      chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable
          sink row g total codes xsums emit
        = (do let emit1 ← sink.emit emit 0#usize ws 0#i64 dot 0#i32; ok (some 1#usize, emit1)) ∧
      ws.val = d.val * iq4Dm row.val (g.val / 8) (g.val % 8) ∧
      dot.val = iq4GroupDot row.val codes.val g.val := by
  obtain ⟨⟨b, hdiv, hb, ib, hrem, hib, hiblt, hbrow, off, hoff, hoffv, hbyte0, i3, h3, hbyte1, i6, h6, hbyte2, i8, h8, hbyte3, i10, h10, i11, h11, h11v, i12, h12, h12v, hbyteLo, i14, h14, h14v, i15, h15, h15v, i16, h16, h16v, lo, hlo, hlov, hlolt, i17, h17, h17v, i18, h18, h18v, i19, h19, h19v, hi, hhi, hhiv, hhilt, i20, h20, h20v, i21, h21, h21v, i23, h23, h23v, i24, h24, i25, h25, i25v, i26, h26, h26v, i28, h28, h28v, qs, hqs, hqsval, hqslen, xbase, hxbase, hxbasev, i29, h29, h29v⟩, -⟩ :=
    iq4_step_facts row codes g hrow hcodes
  have hd' : chart.portable.f16_to_fixed_fast (iq4DWord row.val b.val) = ok (some d) := by
    rw [hb]; exact hd
  have hmul' : I64.min ≤ d.val * i23.val ∧ d.val * i23.val ≤ I64.max := by
    rw [h23v, hb, hib]; exact hmul
  obtain ⟨ws, hws, hwsv⟩ := I64_checked_mul_some' d i23 hmul'.1 hmul'.2
  have hws' : lift (I64.checked_mul d i23) = ok (some ws) := by rw [hws]; rfl
  have hi22 : I64.Insts.CoreConvertFromU8.from i21 = ok (UScalar.hcast .I64 i21) := rfl
  -- the LUT fill
  obtain ⟨lut1, hlut1, hlut1v⟩ := WP.spec_imp_exists (iq4_lut_loop_spec qs (by rw [hqslen]))
  rw [hqsval] at hlut1v
  -- the activation window
  obtain ⟨s1, hs1, hs1val⟩ : ∃ s1, core.slice.index.Slice.index
      (core.slice.index.SliceIndexRangeUsizeSlice Std.I8) codes
      { start := xbase, «end» := i29 } = ok s1 ∧
      s1.val = codes.val.slice (32 * g.val) (32 * g.val + 32) := by
    simp only [core.slice.index.Slice.index, core.slice.index.SliceIndexRangeUsizeSlice.index]
    rw [if_pos ⟨by rw [UScalar.le_equiv, hxbasev, h29v]; omega,
      by simp [Slice.length, h29v]; omega⟩]
    exact ⟨_, rfl, by rw [Slice.from_val, hxbasev, h29v]⟩
  have hs1len : 32 ≤ s1.val.length := by
    rw [hs1val, List.slice_length]
    have : 32 * (g.val + 1) ≤ codes.val.length := hcodes
    omega
  have hlens : (Array.to_slice lut1).val.length = 32 := by
    have h := Array.property lut1
    rw [usize32] at h
    rw [Array.to_slice, Slice.from_val]
    exact h
  -- the dot
  obtain ⟨dot, hdot, hdotv⟩ := WP.spec_imp_exists
    (iq4_u8_i8_dot_spec (Array.to_slice lut1) s1 hlens hs1len)
  have hluget : ∀ l, l < 32 →
      iq4I8 (lut1.val.getD l 0#u8) = iq4_nlNat (iq4Code row.val b.val ib.val l) := by
    intro l hl
    rw [hlut1v l hl, iq4CodeOfBytes_slice row.val b.val ib.val l (by have := hbrow; have := hiblt; omega) hl]
  have hdotgroup : dot.val = iq4GroupDot row.val codes.val g.val := by
    rw [hdotv, Array.to_slice, Slice.from_val, iq4LutDot_eq_sum, iq4GroupDot]
    refine Finset.sum_congr rfl fun l hl => ?_
    have hl32 : l < 32 := Finset.mem_range.mp hl
    have hcode : s1.val.getD l 0#i8
        = codes.val.getD (32 * g.val + l) 0#i8 := by
      rw [hs1val, getD_slice 0#i8 codes.val _ _ l (by omega) (by omega)]
    rw [hluget l hl32, hcode]
    unfold iq4Act
    rw [hb, hib]
  obtain ⟨i30, hi30, hi30e⟩ := WP.spec_imp_exists ((WP.spec_ok (core.convert.num.FromI64I32.from dot)).mpr rfl)
  have hi30v : i30.val = dot.val := by rw [← hi30e, core.convert.num.FromI64I32.from_val_eq]
  -- assemble: the first `simp only` applies the extracted equations (each `lift` has its own
  -- equation) and reduces the binds in order; the second unfolds the two remaining `lift`s.
  unfold chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable
  have hi5 : (lift (core.num.U16.from_le_bytes (Array.make 2#usize
      [row.val.getD (136 * b.val) 0#u8, row.val.getD (136 * b.val + 1) 0#u8])))
      = ok (iq4DWord row.val b.val) := rfl
  have hscales : (lift (core.num.U16.from_le_bytes (Array.make 2#usize
      [row.val.getD (136 * b.val + 2) 0#u8, row.val.getD (136 * b.val + 3) 0#u8])))
      = ok (iq4ScalesH row.val b.val) := rfl
  simp only [IQ4_XS_GROUPS_eq, hdiv, hrem, IQ4_XS_BLOCK_BYTES_eq, hoff, bind_tc_ok, hbyte0, h3,
    hbyte1, hi5, hd', core.option.Option.Insts.CoreOpsTry_traitTry.branch, h6, hbyte2, h8,
    hbyte3, hscales, h10, h11, h12, hbyteLo, h14, h15, h16, hlo, h17, h18,
    h19, hhi, h20, h21, hi22, h23, hws', h24, h25, h26, h28, hqs, hlut1]
  simp only [lift, bind_tc_ok, hxbase, h29, hs1, hdot, hi30e]
  exact ⟨ws, i30, rfl, by rw [hwsv, h23v, hb, hib], by rw [hi30v, hdotgroup]⟩

/-- The extracted portable decode step refuses (returns `none`, sink unchanged) when the block's
`f16` scale word is non-finite. -/
theorem iq4_decode_step_portable_refuses_nonfinite {S : Type} (sink : chart.GroupSink S)
    (row : Slice U8) (g total : Usize) (codes : Slice I8) (xsums : Slice I32) (emit : S)
    (hrow : 136 * (g.val / 8 + 1) ≤ row.length)
    (hcodes : 32 * (g.val + 1) ≤ codes.length)
    (hd : chart.portable.f16_to_fixed_fast (iq4DWord row.val (g.val / 8)) = ok none) :
    chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable
        sink row g total codes xsums emit = ok (none, emit) := by
  obtain ⟨f, -⟩ := iq4_step_facts row codes g hrow hcodes
  have hd' : chart.portable.f16_to_fixed_fast (iq4DWord row.val f.b.val) = ok none := by
    rw [f.hb]; exact hd
  unfold chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable
  have hi5 : (lift (core.num.U16.from_le_bytes (Array.make 2#usize
      [row.val.getD (136 * f.b.val) 0#u8, row.val.getD (136 * f.b.val + 1) 0#u8])))
      = ok (iq4DWord row.val f.b.val) := rfl
  simp only [IQ4_XS_GROUPS_eq, f.hdiv, f.hrem, IQ4_XS_BLOCK_BYTES_eq, f.hoff, f.hbyte0, f.h3,
    f.hbyte1, hi5, hd', core.option.Option.Insts.CoreOpsTry_traitTry.branch,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual, bind_tc_ok]

/-- The extracted portable decode step refuses (returns `none`, sink unchanged) when `d · dm`
does not fit `i64`. -/
theorem iq4_decode_step_portable_refuses_overflow {S : Type} (sink : chart.GroupSink S)
    (row : Slice U8) (g total : Usize) (codes : Slice I8) (xsums : Slice I32) (emit : S) (d : I64)
    (hrow : 136 * (g.val / 8 + 1) ≤ row.length)
    (hcodes : 32 * (g.val + 1) ≤ codes.length)
    (hd : chart.portable.f16_to_fixed_fast (iq4DWord row.val (g.val / 8)) = ok (some d))
    (hmul : ¬ (I64.min ≤ d.val * iq4Dm row.val (g.val / 8) (g.val % 8) ∧
      d.val * iq4Dm row.val (g.val / 8) (g.val % 8) ≤ I64.max)) :
    chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable
        sink row g total codes xsums emit = ok (none, emit) := by
  obtain ⟨f, -⟩ := iq4_step_facts row codes g hrow hcodes
  have hd' : chart.portable.f16_to_fixed_fast (iq4DWord row.val f.b.val) = ok (some d) := by
    rw [f.hb]; exact hd
  have hmul' : ¬ (I64.min ≤ d.val * f.i23.val ∧ d.val * f.i23.val ≤ I64.max) := by
    rw [f.h23v, f.hb, f.hib]; exact hmul
  have hck : I64.checked_mul d f.i23 = none := by
    rw [show I64.checked_mul d f.i23 = core.num.checked_mul_IScalar d f.i23 from rfl]
    cases hc : core.num.checked_mul_IScalar d f.i23 with
    | none => rfl
    | some z =>
        have hspec := I64.checked_mul_bv_spec d f.i23
        rw [hc] at hspec
        obtain ⟨h1, h2, h3, h4⟩ := hspec
        exact absurd ⟨h1, h2⟩ hmul'
  have hws' : lift (I64.checked_mul d f.i23) = ok none := by rw [hck]; rfl
  have hi22 : I64.Insts.CoreConvertFromU8.from f.i21 = ok (UScalar.hcast .I64 f.i21) := rfl
  unfold chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable
  have hi5 : (lift (core.num.U16.from_le_bytes (Array.make 2#usize
      [row.val.getD (136 * f.b.val) 0#u8, row.val.getD (136 * f.b.val + 1) 0#u8])))
      = ok (iq4DWord row.val f.b.val) := rfl
  have hscales : (lift (core.num.U16.from_le_bytes (Array.make 2#usize
      [row.val.getD (136 * f.b.val + 2) 0#u8, row.val.getD (136 * f.b.val + 3) 0#u8])))
      = ok (iq4ScalesH row.val f.b.val) := rfl
  simp only [IQ4_XS_GROUPS_eq, f.hdiv, f.hrem, IQ4_XS_BLOCK_BYTES_eq, f.hoff, f.hbyte0, f.h3,
    f.hbyte1, hi5, hd', core.option.Option.Insts.CoreOpsTry_traitTry.branch, f.h6, f.hbyte2, f.h8,
    f.hbyte3, hscales, f.h10, f.h11, f.h12, f.hbyteLo, f.h14, f.h15, f.h16, f.hlo, f.h17, f.h18,
    f.h19, f.hhi, f.h20, f.h21, hi22, f.h23, hws',
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual, bind_tc_ok]

/-! ## The extracted row accumulator -/

/-- **The extracted `RowAcc::emit`.** On the `i128` fit domain the emission is
`acc + act_scales[base + i] · (w_scale · dot − w_min · xsum)`. -/
theorem iq4_rowAcc_emit_val (self : chart.RowAcc) (i : Usize) (ws wmin dot : I64) (xsum : I32)
    (hidx : self.base.val + i.val < self.act_scales.val.length)
    (hfit1 : |ws.val * dot.val| ≤ I128.max)
    (hfit2 : |wmin.val * xsum.val| ≤ I128.max)
    (hfit3 : |ws.val * dot.val - wmin.val * xsum.val| ≤ I128.max)
    (hfit4 : |(self.act_scales.val.getD (self.base.val + i.val) 0#i64).val *
      (ws.val * dot.val - wmin.val * xsum.val)| ≤ I128.max)
    (hfit5 : |self.acc.val + (self.act_scales.val.getD (self.base.val + i.val) 0#i64).val *
      (ws.val * dot.val - wmin.val * xsum.val)| ≤ I128.max) :
    ∃ acc' : I128,
      chart.RowAcc.Insts.Apeiron_wordChartGroupSink.emit self i ws wmin dot xsum
        = ok { self with acc := acc' } ∧
      acc'.val = self.acc.val + (self.act_scales.val.getD (self.base.val + i.val) 0#i64).val *
        (ws.val * dot.val - wmin.val * xsum.val) := by
  have h128 : ∀ v : ℤ, |v| ≤ I128.max → I128.min ≤ v ∧ v ≤ I128.max := by
    intro v hv
    rw [abs_le] at hv
    simp only [I128.min_eq, I128.max_eq] at hv ⊢
    omega
  obtain ⟨i1, hi1, hi1v⟩ :=
    WP.spec_imp_exists (Usize.add_spec (x := self.base) (y := i) (by scalar_tac))
  have hi1v : i1.val = self.base.val + i.val := hi1v
  have hscale : Slice.index_usize self.act_scales i1
      = ok (self.act_scales.val.getD (self.base.val + i.val) 0#i64) := by
    rw [slice_index_usize_ok self.act_scales i1 (by rw [hi1v]; exact hidx)]
    apply congrArg ok
    rw [← getD_of_lt 0#i64 (show i1.val < self.act_scales.val.length by rw [hi1v]; exact hidx), hi1v]
  have hi2 : (lift (core.convert.num.FromI128I64.from ws)) = ok (core.convert.num.FromI128I64.from ws) := rfl
  have hi3 : (lift (core.convert.num.FromI128I64.from dot)) = ok (core.convert.num.FromI128I64.from dot) := rfl
  have hi5 : (lift (core.convert.num.FromI128I64.from wmin)) = ok (core.convert.num.FromI128I64.from wmin) := rfl
  have hi6 : (lift (core.convert.num.FromI128I32.from xsum)) = ok (core.convert.num.FromI128I32.from xsum) := rfl
  have hi8 : (lift (core.convert.num.FromI128I64.from (self.act_scales.val.getD (self.base.val + i.val) 0#i64)))
      = ok (core.convert.num.FromI128I64.from (self.act_scales.val.getD (self.base.val + i.val) 0#i64)) := rfl
  have hwsv : (core.convert.num.FromI128I64.from ws).val = ws.val := core.convert.num.FromI128I64.from_val_eq _
  have hdotv : (core.convert.num.FromI128I64.from dot).val = dot.val := core.convert.num.FromI128I64.from_val_eq _
  have hminv : (core.convert.num.FromI128I64.from wmin).val = wmin.val := core.convert.num.FromI128I64.from_val_eq _
  have hxsumv : (core.convert.num.FromI128I32.from xsum).val = xsum.val := core.convert.num.FromI128I32.from_val_eq _
  have hscalev : (core.convert.num.FromI128I64.from (self.act_scales.val.getD (self.base.val + i.val) 0#i64)).val
      = (self.act_scales.val.getD (self.base.val + i.val) 0#i64).val :=
    core.convert.num.FromI128I64.from_val_eq _
  obtain ⟨i4, hi4, hi4v⟩ := WP.spec_imp_exists
    (I128.mul_spec (x := core.convert.num.FromI128I64.from ws) (y := core.convert.num.FromI128I64.from dot)
      (by rw [hwsv, hdotv]; exact (h128 _ hfit1).1) (by rw [hwsv, hdotv]; exact (h128 _ hfit1).2))
  have hi4v : i4.val = ws.val * dot.val := by rw [hi4v, hwsv, hdotv]
  obtain ⟨i7, hi7, hi7v⟩ := WP.spec_imp_exists
    (I128.mul_spec (x := core.convert.num.FromI128I64.from wmin) (y := core.convert.num.FromI128I32.from xsum)
      (by rw [hminv, hxsumv]; exact (h128 _ hfit2).1) (by rw [hminv, hxsumv]; exact (h128 _ hfit2).2))
  have hi7v : i7.val = wmin.val * xsum.val := by rw [hi7v, hminv, hxsumv]
  obtain ⟨inner, hinner, hinnerv⟩ := WP.spec_imp_exists
    (I128.sub_spec (x := i4) (y := i7) (by rw [hi4v, hi7v]; exact (h128 _ hfit3).1) (by rw [hi4v, hi7v]; exact (h128 _ hfit3).2))
  have hinnerv : inner.val = ws.val * dot.val - wmin.val * xsum.val := by rw [hinnerv, hi4v, hi7v]
  obtain ⟨i9, hi9, hi9v⟩ := WP.spec_imp_exists
    (I128.mul_spec (x := core.convert.num.FromI128I64.from (self.act_scales.val.getD (self.base.val + i.val) 0#i64)) (y := inner)
      (by rw [hscalev, hinnerv]; exact (h128 _ hfit4).1) (by rw [hscalev, hinnerv]; exact (h128 _ hfit4).2))
  have hi9v : i9.val = (self.act_scales.val.getD (self.base.val + i.val) 0#i64).val *
      (ws.val * dot.val - wmin.val * xsum.val) := by rw [hi9v, hscalev, hinnerv]
  obtain ⟨i10, hi10, hi10v⟩ := WP.spec_imp_exists
    (I128.add_spec (x := self.acc) (y := i9) (by rw [hi9v]; exact (h128 _ hfit5).1) (by rw [hi9v]; exact (h128 _ hfit5).2))
  have hi10v : i10.val = self.acc.val + (self.act_scales.val.getD (self.base.val + i.val) 0#i64).val *
      (ws.val * dot.val - wmin.val * xsum.val) := by rw [hi10v, hi9v]
  refine ⟨i10, ?_, hi10v⟩
  unfold chart.RowAcc.Insts.Apeiron_wordChartGroupSink.emit
  simp only [bind_tc_ok, hi1, hscale, hi2, hi3, hi4, hi5, hi6, hi7, hinner, hi8, hi9, hi10]

/-- The row domain: at most `8192` groups, every group's block bytes and activation lanes are
present, the activation scales cover the groups, every present block's `f16` scale decodes to
`d b` with `|d b| ≤ 2⁴⁸` (the Q32.32 of a finite binary16), and every activation scale is within
`2⁴⁰`. -/
def Iq4RowDomain (row : List U8) (codes : List I8) (s : List I64) (d : Nat → I64) (G : Nat) : Prop :=
  G ≤ 8192 ∧
  (∀ g, g < G → 136 * (g / 8 + 1) ≤ row.length) ∧
  (∀ g, g < G → 32 * (g + 1) ≤ codes.length) ∧
  G ≤ s.length ∧
  (∀ b, 136 * (b + 1) ≤ row.length →
    chart.portable.f16_to_fixed_fast (iq4DWord row b) = ok (some (d b))) ∧
  (∀ b, 136 * (b + 1) ≤ row.length → |(d b).val| ≤ 2 ^ 48) ∧
  (∀ g, g < G → |(s.getD g 0#i64).val| ≤ 2 ^ 40)

/-- The row accumulator after `g` groups: the epilogue sum. -/
def iq4RowAcc (row : List U8) (codes : List I8) (s : List I64) (d : Nat → I64) : Nat → ℤ
  | 0 => 0
  | g + 1 =>
      iq4RowAcc row codes s d g +
        (s.getD g 0#i64).val * ((d (g / 8)).val * iq4Dm row (g / 8) (g % 8) * iq4GroupDot row codes g)

/-- The group lattice dot is bounded by `32 · 127 · 128 < 2²⁰`: every lattice value is in
`[−127, 113]` and every activation code in `[−128, 127]`. -/
theorem iq4GroupDot_lt (row : List U8) (codes : List I8) (g : Nat) :
    |iq4GroupDot row codes g| < 2 ^ 20 := by
  unfold iq4GroupDot
  calc |∑ j ∈ Finset.range 32, iq4_nlNat (iq4Code row (g / 8) (g % 8) j) * iq4Act codes g j|
      ≤ ∑ j ∈ Finset.range 32, |iq4_nlNat (iq4Code row (g / 8) (g % 8) j) * iq4Act codes g j| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ Finset.range 32, 127 * 128 := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [abs_mul]
        have h1 : |iq4_nlNat (iq4Code row (g / 8) (g % 8) j)| ≤ 127 := by
          rw [iq4_nlNat_fin (iq4Code row (g / 8) (g % 8) j) (iq4Code_lt row (g / 8) (g % 8) j)]
          exact abs_le_of_bounds
            (iq4_nl_bounds ⟨iq4Code row (g / 8) (g % 8) j, iq4Code_lt row (g / 8) (g % 8) j⟩).1
            (by linarith [(iq4_nl_bounds ⟨iq4Code row (g / 8) (g % 8) j, iq4Code_lt row (g / 8) (g % 8) j⟩).2])
        have h2 := i8_val_bounds (codes.getD (32 * g + j) 0#i8)
        have h2' : |iq4Act codes g j| ≤ 128 := by
          unfold iq4Act
          exact abs_le_of_bounds h2.1 (by linarith [h2.2])
        exact mul_le_mul h1 h2' (abs_nonneg _) (by norm_num)
    _ = 32 * 16256 := by simp
    _ = 520192 := by norm_num
    _ < 2 ^ 20 := by norm_num

theorem iq4RowAcc_bound (row : List U8) (codes : List I8) (s : List I64) (d : Nat → I64)
    (G : Nat) (hs : ∀ g, g < G → |(s.getD g 0#i64).val| ≤ 2 ^ 40)
    (hd : ∀ g, g < G → |(d (g / 8)).val| ≤ 2 ^ 48) : ∀ g, g ≤ G →
    |iq4RowAcc row codes s d g| ≤ (g : ℤ) * 2 ^ 113 := by
  intro g
  induction g with
  | zero => intro _; simp [iq4RowAcc]
  | succ g ih =>
      intro hg
      rw [iq4RowAcc]
      have hterm : |(s.getD g 0#i64).val *
          ((d (g / 8)).val * iq4Dm row (g / 8) (g % 8) * iq4GroupDot row codes g)| ≤ 2 ^ 113 := by
        have h1 := hs g (by omega)
        have h2 := hd g (by omega)
        have h3 := iq4Dm_range row (g / 8) (g % 8)
        have h4 := iq4GroupDot_lt row codes g
        have hdm : |iq4Dm row (g / 8) (g % 8)| ≤ 32 := abs_le_of_bounds h3.1 (by linarith [h3.2])
        calc |(s.getD g 0#i64).val *
            ((d (g / 8)).val * iq4Dm row (g / 8) (g % 8) * iq4GroupDot row codes g)|
            = |(s.getD g 0#i64).val| *
              (|(d (g / 8)).val| * |iq4Dm row (g / 8) (g % 8)| * |iq4GroupDot row codes g|) := by
              rw [abs_mul, abs_mul, abs_mul]
          _ ≤ 2 ^ 40 * (2 ^ 48 * 32 * 2 ^ 20) := by
              have e1 : |(d (g / 8)).val| * |iq4Dm row (g / 8) (g % 8)| ≤ 2 ^ 48 * 32 :=
                mul_le_mul h2 hdm (abs_nonneg _) (by positivity)
              have e2 : |(d (g / 8)).val| * |iq4Dm row (g / 8) (g % 8)| * |iq4GroupDot row codes g|
                  ≤ 2 ^ 48 * 32 * 2 ^ 20 :=
                mul_le_mul e1 (le_of_lt h4) (abs_nonneg _) (by positivity)
              exact mul_le_mul h1 e2 (by positivity) (by positivity)
          _ = 2 ^ 113 := by norm_num
      calc |iq4RowAcc row codes s d g +
          (s.getD g 0#i64).val * ((d (g / 8)).val * iq4Dm row (g / 8) (g % 8) * iq4GroupDot row codes g)|
          ≤ |iq4RowAcc row codes s d g| +
            |(s.getD g 0#i64).val *
              ((d (g / 8)).val * iq4Dm row (g / 8) (g % 8) * iq4GroupDot row codes g)| :=
            abs_add_le _ _
        _ ≤ (g : ℤ) * 2 ^ 113 + 2 ^ 113 := add_le_add (ih (by omega)) hterm
        _ = ((g + 1 : ℕ) : ℤ) * 2 ^ 113 := by push_cast; ring

theorem I128_fits_of_abs {v : ℤ} (h : |v| ≤ I128.max) : I128.min ≤ v ∧ v ≤ I128.max := by
  rw [abs_le] at h
  simp only [I128.min_eq, I128.max_eq] at h ⊢
  omega

/-- The row loop state: the group counter is at most the total, the sink's activation scales are
the row's, and the accumulator is the reference epilogue sum. -/
def Iq4RowInv (row : List U8) (codes : List I8) (s : List I64) (d : Nat → I64) (total : Usize)
    (st : chart.RowAcc × Usize) : Prop :=
  st.2.val ≤ total.val ∧ st.1.act_scales.val = s ∧ st.1.acc.val = iq4RowAcc row codes s d st.2.val

theorem pow2_le_I128_max {k : ℕ} (hk : k ≤ 126) : (2 : ℤ) ^ k ≤ I128.max := by
  calc (2 : ℤ) ^ k ≤ (2 : ℤ) ^ 126 := by
        exact_mod_cast Nat.pow_le_pow_right (by norm_num : (1 : ℕ) ≤ 2) hk
    _ ≤ I128.max := by
        simp only [I128.max_eq]
        norm_num

/-- **The extracted row-loop body over the IQ4_XS portable step.** One iteration on the row domain,
for any decoder instance whose portable step is the extracted one: either it stops with the
reference sum, or it continues with the next group's accumulated sum. -/
theorem iq4_row_body_spec {S : Type} (D : chart.FastBlockDecoder S)
    (hD : @chart.FastBlockDecoder.decode_step_portable S D
      = @chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable)
    (row : Slice U8) (codes : Slice I8) (xsums : Slice I32)
    (act_scales : Slice I64) (total : Usize) (d : Nat → I64) (sink : chart.RowAcc) (g : Usize)
    (hrow : ∀ g, g < total.val → 136 * (g / 8 + 1) ≤ row.val.length)
    (hcodes : ∀ g, g < total.val → 32 * (g + 1) ≤ codes.val.length)
    (hs : ∀ g, g < total.val → |(act_scales.val.getD g 0#i64).val| ≤ 2 ^ 40)
    (hd : ∀ b, 136 * (b + 1) ≤ row.val.length →
      chart.portable.f16_to_fixed_fast (iq4DWord row.val b) = ok (some (d b)))
    (hdbound : ∀ b, 136 * (b + 1) ≤ row.val.length → |(d b).val| ≤ 2 ^ 48)
    (hG : total.val ≤ 8192) (hslen : total.val ≤ act_scales.val.length)
    (hinv : Iq4RowInv row.val codes.val act_scales.val d total (sink, g)) :
    chart.q8act_accumulate_row_portable_loop.body D row codes xsums total sink g
      ⦃ r =>
      match r with
      | ControlFlow.done y => ∃ acc' : I128, y = some acc' ∧
          acc'.val = iq4RowAcc row.val codes.val act_scales.val d total.val
      | ControlFlow.cont x' => Iq4RowInv row.val codes.val act_scales.val d total x' ∧
          total.val - x'.2.val < total.val - g.val ⦄ := by
  obtain ⟨hg0, hact0, hacc0⟩ := hinv
  have hg : g.val ≤ total.val := hg0
  have hact' : sink.act_scales.val = act_scales.val := hact0
  have hacc' : sink.acc.val = iq4RowAcc row.val codes.val act_scales.val d g.val := hacc0
  unfold chart.q8act_accumulate_row_portable_loop.body
  by_cases hlt : g < total
  · rw [if_pos hlt]
    simp only [hD]
    have hg'lt : g.val < total.val := (UScalar.lt_equiv g total).1 hlt
    -- the decode step on this group
    have hrowg : 136 * (g.val / 8 + 1) ≤ row.val.length := hrow g.val hg'lt
    have hcodesg : 32 * (g.val + 1) ≤ codes.val.length := hcodes g.val hg'lt
    have hdg : chart.portable.f16_to_fixed_fast (iq4DWord row.val (g.val / 8))
        = ok (some (d (g.val / 8))) := hd _ hrowg
    have hdbg : |(d (g.val / 8)).val| ≤ 2 ^ 48 := hdbound _ hrowg
    have hmul : I64.min ≤ (d (g.val / 8)).val * iq4Dm row.val (g.val / 8) (g.val % 8) ∧
        (d (g.val / 8)).val * iq4Dm row.val (g.val / 8) (g.val % 8) ≤ I64.max := by
      have hdm := iq4Dm_range row.val (g.val / 8) (g.val % 8)
      have habs : |(d (g.val / 8)).val * iq4Dm row.val (g.val / 8) (g.val % 8)| ≤ 2 ^ 53 :=
        le_trans (abs_mul_le (by norm_num) (by norm_num) hdbg
          (abs_le_of_bounds hdm.1 (by linarith [hdm.2]))) (by norm_num)
      rw [abs_le] at habs
      rw [I64.min_eq, I64.max_eq]
      have hp : (2 : ℤ) ^ 53 = 9007199254740992 := by norm_num
      omega
    obtain ⟨ws, dot, hdec, hwsv, hdotv⟩ :=
      iq4_decode_step_portable_spec chart.RowAcc.Insts.Apeiron_wordChartGroupSink row g total
        codes xsums { sink with base := g } (d (g.val / 8)) hrowg hcodesg hdg hmul
    -- the fits
    have hdotb : |dot.val| ≤ 2 ^ 20 := by
      rw [hdotv]; exact le_of_lt (iq4GroupDot_lt row.val codes.val g.val)
    have hwsb : |ws.val| ≤ 2 ^ 53 := by
      rw [hwsv]
      have hdm := iq4Dm_range row.val (g.val / 8) (g.val % 8)
      exact le_trans (abs_mul_le (by norm_num) (by norm_num) hdbg
        (abs_le_of_bounds hdm.1 (by linarith [hdm.2]))) (by norm_num)
    have haccb : |sink.acc.val| ≤ 2 ^ 126 := by
      rw [hacc']
      refine le_trans (iq4RowAcc_bound row.val codes.val act_scales.val d total.val
        (fun g hg => hs g hg) (fun g hg => hdbound _ (hrow g hg)) g.val (Nat.le_of_lt hg'lt)) ?_
      have h8192 : (8192 : ℤ) = 2 ^ 13 := by norm_num
      calc (g.val : ℤ) * 2 ^ 113 ≤ (total.val : ℤ) * 2 ^ 113 :=
          mul_le_mul_of_nonneg_right (by exact_mod_cast (Nat.le_of_lt hg'lt)) (by positivity)
        _ ≤ 8192 * 2 ^ 113 :=
            mul_le_mul_of_nonneg_right (by exact_mod_cast hG) (by positivity)
        _ = 2 ^ 126 := by rw [h8192, ← pow_add]
    have hp73 : (2 : ℤ) ^ 53 * (2 : ℤ) ^ 20 = (2 : ℤ) ^ 73 := by rw [← pow_add]
    have hp113 : (2 : ℤ) ^ 40 * (2 : ℤ) ^ 73 = (2 : ℤ) ^ 113 := by rw [← pow_add]
    have hws_dot73 : |ws.val * dot.val| ≤ 2 ^ 73 := by
      rw [abs_mul]
      calc |ws.val| * |dot.val| ≤ 2 ^ 53 * 2 ^ 20 := mul_le_mul hwsb hdotb (abs_nonneg _) (by positivity)
        _ = 2 ^ 73 := hp73
    have hfit_s113 : |(act_scales.val.getD g.val 0#i64).val * (ws.val * dot.val)| ≤ 2 ^ 113 := by
      rw [abs_mul]
      calc |(act_scales.val.getD g.val 0#i64).val| * |ws.val * dot.val| ≤ 2 ^ 40 * 2 ^ 73 :=
          mul_le_mul (hs g.val hg'lt) hws_dot73 (abs_nonneg _) (by positivity)
        _ = 2 ^ 113 := hp113
    have hsum : (2 : ℤ) ^ 126 + 2 ^ 113 ≤ I128.max := by
      simp only [I128.max_eq]
      norm_num
    have hfit_ws_dot : |ws.val * dot.val| ≤ I128.max :=
      le_trans hws_dot73 (pow2_le_I128_max (by norm_num))
    have hfit_s : |(act_scales.val.getD g.val 0#i64).val * (ws.val * dot.val)| ≤ I128.max :=
      le_trans hfit_s113 (pow2_le_I128_max (by norm_num))
    have hfit_acc : |sink.acc.val +
        (act_scales.val.getD g.val 0#i64).val * (ws.val * dot.val)| ≤ I128.max := by
      calc _ ≤ |sink.acc.val| + |(act_scales.val.getD g.val 0#i64).val * (ws.val * dot.val)| :=
          abs_add_le _ _
        _ ≤ 2 ^ 126 + 2 ^ 113 := add_le_add haccb hfit_s113
        _ ≤ I128.max := hsum
    have h0i : (0#i64).val = 0 := by decide
    have h0ii : (0#i32).val = 0 := by decide
    have h0u : (0#usize).val = 0 := by decide
    -- the sink's scales read as the row's
    have hidx : (chart.RowAcc.mk sink.act_scales g sink.acc).base.val + (0#usize).val <
        (chart.RowAcc.mk sink.act_scales g sink.acc).act_scales.val.length := by
      simp only [h0u, Nat.add_zero]
      have hlen : total.val ≤ sink.act_scales.val.length := by rw [hact']; exact hslen
      omega
    have hread : (chart.RowAcc.mk sink.act_scales g sink.acc).act_scales.val.getD
        ((chart.RowAcc.mk sink.act_scales g sink.acc).base.val + (0#usize).val) 0#i64
        = act_scales.val.getD g.val 0#i64 := by
      simp only [h0u, Nat.add_zero, hact']
    obtain ⟨acc'', hemit, hacc''⟩ :=
      iq4_rowAcc_emit_val { sink with base := g } 0#usize ws 0#i64 dot 0#i32 hidx hfit_ws_dot
        (by rw [h0i, h0ii]; simp [abs_zero, I128.max_eq])
        (by rw [h0i, h0ii]; simp only [mul_zero, sub_zero]; exact hfit_ws_dot)
        (by simp only [h0u, Nat.add_zero, hact', h0i, h0ii, mul_zero, sub_zero]; exact hfit_s)
        (by simp only [h0u, Nat.add_zero, hact', h0i, h0ii, mul_zero, sub_zero]; exact hfit_acc)
    have hstep : chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable
        chart.RowAcc.Insts.Apeiron_wordChartGroupSink row g total codes xsums { sink with base := g }
        = ok (some 1#usize, chart.RowAcc.mk sink.act_scales g acc'') := by
      rw [hdec]
      simp only [bind_tc_ok, hemit]
    have hspec : chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable
        chart.RowAcc.Insts.Apeiron_wordChartGroupSink row g total codes xsums
        { sink with base := g }
      ⦃ r => r = (some 1#usize, chart.RowAcc.mk sink.act_scales g acc'') ⦄ :=
      hstep ▸ (WP.spec_ok _).mpr rfl
    refine WP.spec_bind (Pₘ := fun r => r = (some 1#usize, chart.RowAcc.mk sink.act_scales g acc''))
      hspec ?_
    intro r hr
    subst hr
    show (do let cf ← core.option.Option.Insts.CoreOpsTry_traitTry.branch (some 1#usize)
             match cf with
             | Aeneas.Std.core.ops.control_flow.ControlFlow.Continue val => do
               let g1 ← g + val
               ok (ControlFlow.cont (chart.RowAcc.mk sink.act_scales g acc'', g1))
             | Aeneas.Std.core.ops.control_flow.ControlFlow.Break residual => do
               let o1 ← core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual
                 I128 residual
               ok (ControlFlow.done o1)) ⦃ _ ⦄
    simp only [core.option.Option.Insts.CoreOpsTry_traitTry.branch, bind_tc_ok]
    refine WP.spec_bind (Usize.add_spec (x := g) (y := 1#usize) (by rw [usize1]; scalar_tac)) ?_
    intro g1 hg1v
    have hg1v' : g1.val = g.val + 1 := by rw [hg1v, usize1]
    refine (WP.spec_ok _).mpr ⟨⟨by rw [hg1v']; omega, hact', ?_⟩, by rw [hg1v']; omega⟩
    show acc''.val = iq4RowAcc row.val codes.val act_scales.val d g1.val
    rw [hacc'', hg1v']
    simp only [h0u, Nat.add_zero, hact', h0i, h0ii, mul_zero, sub_zero, hwsv, hdotv, hacc', iq4RowAcc]
  · rw [if_neg hlt]
    simp only [WP.spec_ok]
    have hgt : g.val = total.val := by
      have h := (UScalar.lt_equiv g total).not.mp hlt; omega
    exact ⟨sink.acc, rfl, by rw [← hgt, ← hacc']⟩

/-- **The extracted row loop over the IQ4_XS portable step.** On the row domain, for any decoder
instance whose portable step is the extracted one, `chart.q8act_accumulate_row_portable` returns
the epilogue sum `Σ_g s_g · ((d · dm_g) · Σ_j iq4_nl c_{g,j} · x_{g,j})`. The instance
`chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder` is the one; its statement carries the
opaque AVX2 twin `decode_step_avx2` in its cone, named as such, so the theorem is stated over the
instance hypothesis and stays within the three standard axioms. -/
theorem iq4_row_portable_spec {S : Type} (D : chart.FastBlockDecoder S)
    (hD : @chart.FastBlockDecoder.decode_step_portable S D
      = @chart.Iq4XsDecoder.Insts.Apeiron_wordChartFastBlockDecoder.decode_step_portable)
    (row : Slice U8) (codes : Slice I8) (act_scales : Slice I64)
    (xsums : Slice I32) (cols : Usize) (d : Nat → I64)
    (hdom : Iq4RowDomain row.val codes.val act_scales.val d (cols.val / 32)) :
    ∃ acc' : I128,
      chart.q8act_accumulate_row_portable D row cols codes act_scales xsums
        = ok (some acc') ∧
      acc'.val = iq4RowAcc row.val codes.val act_scales.val d (cols.val / 32) := by
  obtain ⟨hG, hrow, hcodes, hs, hd, hdbound, hsbound⟩ := hdom
  have h32nz : (chart.ACT_QK : Usize).val ≠ 0 := by rw [ACT_QK_val]; norm_num
  obtain ⟨total, htotal, htotalv⟩ :=
    WP.spec_imp_exists (Usize.div_spec (x := cols) (y := chart.ACT_QK) h32nz)
  have htotalv : total.val = cols.val / 32 := by rw [htotalv, ACT_QK_val]
  have hG' : total.val ≤ 8192 := by rw [htotalv]; exact hG
  have hG'' : cols.val / 32 = total.val := htotalv.symm
  have hrow' : ∀ g, g < total.val → 136 * (g / 8 + 1) ≤ row.val.length := by
    intro g hg; exact hrow g (by rw [hG'']; exact hg)
  have hcodes' : ∀ g, g < total.val → 32 * (g + 1) ≤ codes.val.length := by
    intro g hg; exact hcodes g (by rw [hG'']; exact hg)
  have hs' : ∀ g, g < total.val → |(act_scales.val.getD g 0#i64).val| ≤ 2 ^ 40 := by
    intro g hg; exact hsbound g (by rw [hG'']; exact hg)
  have hloop : ∀ (sink : chart.RowAcc) (g : Usize),
      g.val ≤ total.val → sink.act_scales.val = act_scales.val →
      sink.acc.val = iq4RowAcc row.val codes.val act_scales.val d g.val →
      chart.q8act_accumulate_row_portable_loop D row codes xsums total sink g
        ⦃ r => ∃ acc' : I128, r = some acc' ∧
          acc'.val = iq4RowAcc row.val codes.val act_scales.val d total.val ⦄ := by
    intro sink g hg hact hacc
    unfold chart.q8act_accumulate_row_portable_loop
    apply loop.spec_decr_nat
      (measure := fun s : chart.RowAcc × Usize => total.val - s.2.val)
      (inv := fun s => Iq4RowInv row.val codes.val act_scales.val d total s)
      (post := fun r => ∃ acc' : I128, r = some acc' ∧
        acc'.val = iq4RowAcc row.val codes.val act_scales.val d total.val)
    · rintro ⟨sink', g'⟩ hinv'
      obtain ⟨r, hr, hpost⟩ := WP.spec_imp_exists
        (iq4_row_body_spec D hD row codes xsums act_scales total d sink' g' hrow' hcodes' hs' hd hdbound hG'
          (by rw [← hG'']; exact hs) hinv')
      dsimp only at ⊢
      rw [hr]
      rcases r with y | s'
      · simpa only [WP.spec_ok] using hpost
      · simpa only [WP.spec_ok] using hpost
    · exact ⟨hg, hact, hacc⟩
  unfold chart.q8act_accumulate_row_portable
  rw [htotal]
  simp only [bind_tc_ok]
  obtain ⟨r, hr, hpost⟩ := WP.spec_imp_exists
    (hloop { act_scales := act_scales, base := 0#usize, acc := 0#i128 } 0#usize
      (by
        have h0 : (0#usize).val = 0 := by decide
        rw [h0]
        simp) rfl
      (by
        have h0 : (0#i128).val = 0 := by decide
        have h0u : (0#usize).val = 0 := by decide
        show (chart.RowAcc.mk act_scales 0#usize 0#i128).acc.val = iq4RowAcc row.val codes.val act_scales.val d (0#usize).val
        simp only [h0, h0u]
        simp [iq4RowAcc]))
  obtain ⟨acc', hr', hacc'⟩ := hpost
  exact ⟨acc', by rw [hr, hr'], by rw [hacc', htotalv]⟩

/-! ## The extracted IQ4_NL lane decode -/

/-- Invariant of the IQ4_NL lane loop: the lanes below the counter carry `slope · iq4_nl c`, the
flag is set and the error clear. -/
def Iq4LaneInv (codes : Array U8 256#usize) (group : Usize) (slope : I64)
    (st : Bool × Option error.EngineError × Array I64 256#usize × Usize) : Prop :=
  st.2.2.2.val ≤ 32 ∧ st.1 = true ∧ st.2.1 = none ∧
  ∀ lane, lane < st.2.2.2.val →
    (st.2.2.1.val.getD (32 * group.val + lane) 0#i64).val =
      slope.val * iq4_nlNat (codes.val.getD (32 * group.val + lane) 0#u8).val

/-- **The extracted IQ4_NL lane decode.** From lane `0` with a clear flag, the loop writes
`slope · iq4_nl c` at each of the 32 lanes of the group (every code `< 16`, every product fitting
`i64`). -/
theorem iq4_lane_loop_spec (codes : Array U8 256#usize) (group : Usize) (slope : I64)
    (vals : Array I64 256#usize)
    (hgroup : group.val < 8)
    (hcode : ∀ k, k < 256 → (codes.val.getD k 0#u8).val < 16)
    (hfit : ∀ lane, lane < 32 →
      I64.min ≤ slope.val * iq4_nlNat (codes.val.getD (32 * group.val + lane) 0#u8).val ∧
        slope.val * iq4_nlNat (codes.val.getD (32 * group.val + lane) 0#u8).val ≤ I64.max) :
    dequant.dequant_iq4_xs_row_loop0_loop0_loop0 true none codes vals group slope 0#usize
      ⦃ r => Iq4LaneInv codes group slope (r.1, r.2.1, r.2.2, 32#usize) ⦄ := by
  have hbody : ∀ (ok1 : Bool) (err : Option error.EngineError) (vals' : Array I64 256#usize) (lane : Usize),
      Iq4LaneInv codes group slope (ok1, err, vals', lane) →
      dequant.dequant_iq4_xs_row_loop0_loop0_loop0.body codes group slope ok1 err vals' lane
        ⦃ r => match r with
          | ControlFlow.done y => Iq4LaneInv codes group slope (y.1, y.2.1, y.2.2, 32#usize)
          | ControlFlow.cont st' => Iq4LaneInv codes group slope st' ∧ 32 - st'.2.2.2.val < 32 - lane.val ⦄ := by
    intro ok1 err vals' lane hinv
    unfold Iq4LaneInv at hinv
    dsimp only at hinv
    obtain ⟨hle0, hok, herr, hvals⟩ := hinv
    have hle : lane.val ≤ 32 := hle0
    have h32 : ((32#usize : Usize).val) = 32 := by norm_num
    by_cases hlt : lane < 32#usize
    · have hl32 : lane.val < 32 := by have h := (UScalar.lt_equiv lane 32#usize).1 hlt; rw [h32] at h; exact h
      unfold dequant.dequant_iq4_xs_row_loop0_loop0_loop0.body
      rw [if_pos hlt, hok, if_pos rfl]
      have hmax : (2 ^ 16 : ℕ) ≤ Usize.max := usize_max_big
      refine WP.spec_bind (Usize.mul_spec (x := 32#usize) (y := group)
        (by rw [usize32]; omega)) ?_
      intro i hiv
      have hiv : i.val = 32 * group.val := by rw [hiv, usize32]
      have hadd : i.val + lane.val ≤ Usize.max := by omega
      refine WP.spec_bind (Usize.add_spec (x := i) (y := lane) hadd) ?_
      intro i1 hi1v
      have hi1v : i1.val = 32 * group.val + lane.val := by rw [hi1v, hiv]
      have hclen : codes.val.length = 256 := by rw [Array.property codes]; norm_num
      have hi1lt : i1.val < codes.val.length := by rw [hclen, hi1v]; omega
      refine WP.spec_bind (Array.index_usize_spec codes i1 hi1lt) ?_
      intro i2 hi2v
      have hi2v : i2 = codes.val.getD (32 * group.val + lane.val) 0#u8 := by
        rw [hi2v, ← hi1v, getD_of_lt 0#u8 hi1lt]
      refine WP.spec_bind ((WP.spec_ok (core.convert.num.FromUsizeU8.from i2)).mpr rfl) ?_
      intro i3 hi3v
      have hi3v : i3.val = (codes.val.getD (32 * group.val + lane.val) 0#u8).val := by
        rw [← hi3v, core.convert.num.FromUsizeU8.from_val_eq, hi2v]
      have hi3lt : i3.val < 16 := by rw [hi3v]; exact hcode _ (by omega)
      have hklen : quant.KVALUES_IQ4NL.val.length = 16 := by rw [KVALUES_IQ4NL_list]; norm_num
      have hi3lt' : i3.val < quant.KVALUES_IQ4NL.val.length := by rw [hklen]; exact hi3lt
      refine WP.spec_bind (Array.index_usize_spec quant.KVALUES_IQ4NL i3 hi3lt') ?_
      intro i4 hi4v
      have hi4v : i4.val = iq4_nlNat (codes.val.getD (32 * group.val + lane.val) 0#u8).val := by
        rw [hi4v, ← getD_of_lt 0#i8 hi3lt', KVALUES_IQ4NL_val _ hi3lt, hi3v]
      refine WP.spec_bind ((WP.spec_ok (core.convert.num.FromI64I8.from i4)).mpr rfl) ?_
      intro lattice hlatticev
      have hlatticev : lattice.val = iq4_nlNat (codes.val.getD (32 * group.val + lane.val) 0#u8).val := by
        rw [← hlatticev, core.convert.num.FromI64I8.from_val_eq, hi4v]
      have hfit' : I64.min ≤ slope.val * lattice.val ∧ slope.val * lattice.val ≤ I64.max := by
        rw [hlatticev]
        exact hfit lane.val hl32
      obtain ⟨v, hv, hvv⟩ := dequant_mul_ok' slope lattice hfit'.1 hfit'.2
      have hvlen : vals'.val.length = 256 := by rw [Array.property vals']; norm_num
      have hinner : (do let i5 ← i + lane
                         let a ← vals'.update i5 v
                         ok (true, err, a))
          ⦃ r => ∃ a i5, r = (true, err, a) ∧ a = vals'.set i5 v ∧ i5.val = 32 * group.val + lane.val ⦄ := by
        refine WP.spec_bind (Usize.add_spec (x := i) (y := lane) hadd) ?_
        intro i5 hi5v
        have hi5v : i5.val = 32 * group.val + lane.val := by rw [hi5v, hiv]
        have hi5lt : i5.val < vals'.val.length := by rw [hvlen, hi5v]; omega
        refine WP.spec_bind (Array.update_spec vals' i5 v hi5lt) ?_
        intro a hav
        exact (WP.spec_ok _).mpr ⟨a, i5, rfl, hav, hi5v⟩
      rw [hv]
      simp only [bind_tc_ok]
      refine WP.spec_bind hinner ?_
      intro r hst
      obtain ⟨a, i5, heq, hav, hi5v⟩ := hst
      subst heq
      refine WP.spec_bind (Usize.add_spec (x := lane) (y := 1#usize) (by rw [usize1]; omega)) ?_
      intro lane1 hlane1v
      have hlane1v : lane1.val = lane.val + 1 := hlane1v
      refine (WP.spec_ok _).mpr ?_
      show Iq4LaneInv codes group slope (true, err, a, lane1) ∧ 32 - lane1.val < 32 - lane.val
      refine ⟨⟨?_, rfl, herr, ?_⟩, by rw [hlane1v]; omega⟩
      · rw [hlane1v]; omega
      · intro k hk0
        have hk : k < lane1.val := hk0
        rw [hav, Array.set_val_eq]
        have hi5lt : i5.val < vals'.val.length := by rw [hvlen, hi5v]; omega
        by_cases hkl : 32 * group.val + k = i5.val
        · rw [getD_set 0#i64 _ _ _ _ hi5lt, if_pos hkl, hvv, hlatticev, hkl, hi5v]
        · rw [getD_set 0#i64 _ _ _ _ hi5lt, if_neg hkl]
          have hklt : k < lane.val := by
            have h : k < lane.val + 1 := by rw [← hlane1v]; exact hk
            have hne : k ≠ lane.val := fun e => hkl (by rw [e, hi5v])
            omega
          exact hvals k hklt
    · unfold dequant.dequant_iq4_xs_row_loop0_loop0_loop0.body
      rw [if_neg hlt]
      simp only [WP.spec_ok]
      have hl32 : lane.val = 32 := by
        have h := (UScalar.lt_equiv lane 32#usize).not.mp hlt; rw [h32] at h; omega
      refine ⟨?_, hok, herr, ?_⟩
      · rw [h32]
      · intro k hk
        have hk32 : k < lane.val := by rw [hl32]; exact hk
        exact hvals k hk32
  unfold dequant.dequant_iq4_xs_row_loop0_loop0_loop0
  apply loop.spec_decr_nat
    (measure := fun s : Bool × Option error.EngineError × Array I64 256#usize × Usize => 32 - s.2.2.2.val)
    (inv := fun s => Iq4LaneInv codes group slope s)
    (post := fun r : Bool × Option error.EngineError × Array I64 256#usize =>
      Iq4LaneInv codes group slope (r.1, r.2.1, r.2.2, 32#usize))
  · rintro ⟨ok1', err', vals', lane'⟩ hinv'
    dsimp only at hinv' ⊢
    obtain ⟨r, hr, hpost⟩ := WP.spec_imp_exists (hbody ok1' err' vals' lane' hinv')
    rw [hr]
    rcases r with y | s'
    · exact (WP.spec_ok _).mpr hpost
    · exact (WP.spec_ok _).mpr hpost
  · unfold Iq4LaneInv
    refine ⟨by simp, rfl, rfl, ?_⟩
    intro k hk
    have : k < (0#usize).val := hk
    simp at this

/-! ## The bound -/

/-- **The carrier read error.** If every weight `w_i` is within half a lattice step `δ` of its
lattice value `iq4_nl c_i`, the scaled lattice row-dot is within `|s| · δ/2 · Σ|x|` of the true
row-dot (the doubling form `2 · |read − x| ≤ s` of the per-slot premise). -/
theorem iq4_carrier_error_le {n : Nat} (w x : Nat → ℝ) (c : Nat → Nat) (s δ : ℝ)
    (h : ∀ i, i < n → 2 * |w i - (iq4_nlNat (c i) : ℝ)| ≤ δ) :
    2 * |∑ i ∈ Finset.range n, x i * (s * (iq4_nlNat (c i) : ℝ) - s * w i)|
      ≤ |s| * δ * ∑ i ∈ Finset.range n, |x i| := by
  have hterm : ∀ i ∈ Finset.range n,
      2 * |x i * (s * (iq4_nlNat (c i) : ℝ) - s * w i)| ≤ |s| * δ * |x i| := by
    intro i hi
    have hi' := h i (Finset.mem_range.mp hi)
    have hrew : x i * (s * (iq4_nlNat (c i) : ℝ) - s * w i) = s * ((iq4_nlNat (c i) : ℝ) - w i) * x i := by ring
    rw [hrew, mul_assoc, abs_mul, abs_mul, abs_sub_comm]
    calc 2 * (|s| * (|w i - (iq4_nlNat (c i) : ℝ)| * |x i|))
        = |s| * (2 * |w i - (iq4_nlNat (c i) : ℝ)|) * |x i| := by ring
      _ ≤ |s| * δ * |x i| := by
          have hs : 0 ≤ |s| := abs_nonneg s
          have hx : 0 ≤ |x i| := abs_nonneg (x i)
          have hm := mul_le_mul_of_nonneg_left hi' hs
          nlinarith
  calc 2 * |∑ i ∈ Finset.range n, x i * (s * (iq4_nlNat (c i) : ℝ) - s * w i)|
      = |∑ i ∈ Finset.range n, 2 * (x i * (s * (iq4_nlNat (c i) : ℝ) - s * w i))| := by
        rw [← Finset.mul_sum, abs_mul, abs_two]
    _ ≤ ∑ i ∈ Finset.range n, |2 * (x i * (s * (iq4_nlNat (c i) : ℝ) - s * w i))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i ∈ Finset.range n, 2 * |x i * (s * (iq4_nlNat (c i) : ℝ) - s * w i)| := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    _ ≤ ∑ i ∈ Finset.range n, |s| * δ * |x i| := Finset.sum_le_sum fun i hi => hterm i hi
    _ = |s| * δ * ∑ i ∈ Finset.range n, |x i| := by rw [Finset.mul_sum]

/-- **The bound at the maximal lattice step.** The IQ4_NL lattice step is at most `24`, so the
carrier read error of an IQ4 group is at most `|s| · 12 · Σ|x|`. -/
theorem iq4_carrier_error_le_24 (w x : Nat → ℝ) (c : Nat → Nat) (s : ℝ)
    (h : ∀ i, i < 32 → 2 * |w i - (iq4_nlNat (c i) : ℝ)| ≤ 24) :
    |∑ i ∈ Finset.range 32, x i * (s * (iq4_nlNat (c i) : ℝ) - s * w i)|
      ≤ |s| * 12 * ∑ i ∈ Finset.range 32, |x i| := by
  have h2 := iq4_carrier_error_le (n := 32) w x c s 24 h
  have hnn : 0 ≤ ∑ i ∈ Finset.range 32, |x i| := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hs : 0 ≤ |s| := abs_nonneg s
  nlinarith

end

end Iq4LatticeFold

end apeiron_word
