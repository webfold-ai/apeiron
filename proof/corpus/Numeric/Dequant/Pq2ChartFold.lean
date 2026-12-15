/-
The PQ2_0 code order of the extracted block reader.

`pq2_0_block` fills its 32-byte `qs` image from the 34-byte PQ2_0 block and returns
`(d, qs)`; this module names the order the chart fold reads it in: weight `4m + l` sits at
bits `2l..2l+2` of `qs` byte `m`. It is the extraction-basis statement, not a restatement of
the packing formula: it is proved from `pq2_0_block_ok` and the reference `pq2_0Code`.

No `sorry`, no `axiom`, no `decide` over an extracted body.
-/
import Numeric.Dequant.Q1Q2Block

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
      ∀ (m l : ℕ) (hm : m < 32) (hl : l < 4),
        ((qs.val[m]'hm).val >>> (2 * l)) &&& 3 = pq2_0Code raw block.val (4 * m + l) := by
  obtain ⟨d, qs, hok, _hdval, hqs⟩ := pq2_0_block_ok raw block hlen hd
  refine ⟨d, qs, hok, ?_⟩
  intro m l hm hl
  have hmlt : m < qs.val.length := by rw [Array.property qs]; exact hm
  have hq := hqs m hm
  rw [getD_of_lt (l := qs.val) hmlt] at hq
  rw [hq]
  unfold pq2_0Code
  rw [show (4 * m + l) / 4 = m by omega, show (4 * m + l) % 4 = l by omega]

end

end apeiron_word
