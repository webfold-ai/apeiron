# Item 748: the Bonsai GDN tail through the chunked DeltaNet form

Operately task: `orca-item-748-the-bonsai-HqIQYLrMAckowEof07XYG9` (the mirror the dispatched worker binds; the Orca item is the owner-facing record).

Where-measured: `[real ededc9fc0a8a]` is the official `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`, `[real 9b4490db3a8a]` the capture `bonsai-capture-v1.bin`, `[projection]` an arithmetic consequence or a target, `[receipt: item709 §1f]` the chain's stage table.

The item's goal is `GOAL.md` T1/T2 through the Bonsai GDN tail: the tail is 55.3 % of the prefill step's device time and the projection gemv 30.3 % (item 709, §1f) [real ededc9fc0a8a].

So the tail's parallel form is the order-of-magnitude lever and the gemv occupancy the second.

## The mapping

| Bonsai GDN tail (chain, f32) | apeiron (Q32.32) |
|---|---|
| `conv_silu` over the `[q\|k\|v]` window, `d_conv = 4` | input formation only (not part of the recurrence) |
| `l2_heads` on q and k per key head | input formation; q carries `1/√hd` as the chain's rule kernel does |
| `gk`: `β = σ(b)`, `g = softplus(α + dt)·a` | `β`, `decay = exp(g)` as Q32.32 |
| `rule`: `M ← αM`, `d = β(v − Mᵀk)`, `M += k dᵀ`, `o = Mᵀq/√hd` | `delta_head_step_ref` (the per-token rule) |
| a chunk of rows in parallel (WY/UT) | `delta_head_chunk`, `CHUNK_PREC = 40`, `CHUNK_MAX = 64` |
| a monoid over chunks | `ChunkAffine`: `S ↦ A·S + B`, `A` `dk×dk`, `B` `dk×dv` |

The apeiron entry is `nous::engine::{delta_head_chunk, delta_head_step_ref, delta_chunk_pair, delta_chunk_compose, delta_chunk_apply, delta_chunk_decays, ChunkAffine}`.

## The exactness question, written before any code

### (a) Can the chunked form be bit-identical to the per-token rule?

**No, and the arithmetic says so in two independent ways.**

1. **A different summation order with a different rounding grid.** The per-token rule rounds every written word to Q32.32 (`mul_q32`) after each token: `α_t`, the two state reads, `d`, the rank-1 write. [projection]
   The chunk composes `C` tokens by forward substitution at `CHUNK_PREC = 40` fractional bits and narrows once at the chunk boundary, `chunk_narrow(·, CHUNK_PREC − 32)`. [projection]
   `Σ_j D(t←j)(k_jᵀq_t) u_j` and the per-token chain `((((t_0 + t_1) + t_2) + …)` are different bracketings of the same sum; each intermediate in the chunk carries 8 guard bits, each in the per-token chain 0. [projection]
   Rounding is not associative, so the two words differ whenever a discarded tail is non-zero. [projection]
2. **The chunk's state map is not a scalar decay.** One token's map is `S ↦ α(I − β k kᵀ)S + β k vᵀ`. [projection]
   Over a chunk, `∏_{t=1..C} α_t(I − β_t k_t k_tᵀ) = G·(I − K W Kᵀ)` with `G = ∏ α_t`, `K` the `dk×C` keys and `W` a `C×C` matrix from the forward substitution. [projection]
   The correction is `Θ(β‖k‖²)` per token, not a rounding: at `‖k‖ = 1`, `β = 1/2`, `dk = 128` its diagonal is `β‖k‖² = 1/2`. [projection]
   The readout has the same correction, `o_t = (B_t + D_t(I − K_{≤t}W_{≤t}K_{≤t}ᵀ)S_in)ᵀ q_t`, so the PHOTON note's `(q_t·D_t)·S_in` correction is the decay term only. [projection]
   A scalar pair `(a, B)` is therefore not the chunk's monoid element; the exact element is `(A, B)`. [projection]

### (b) The measured deviation on the capture rows

The rows are the capture `bonsai-capture-v1.bin` (sha256 `9b4490db…`) over the official artifact (`ededc9fc…`): one GDN layer (layer 0), 8 real tokens, the tail's inputs formed by the chain's law (item 720's transcription), 48 value heads, `dk = dv = 128` [real 9b4490db3a8a].

State words `48·128·128 = 786,432`; readout words `48·8·128 = 49,152`; 1 LSB = 2⁻³²; relative is against the oracle's own row scale [real 9b4490db3a8a].

| chunk | readout max | rel | words differ | state max | rel | words differ | exact scan | decay-only scan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 LSB | 2.76e-5 | 13,405 / 49,152 | 144 LSB | 2.09e-5 | 347,691 / 786,432 | 143 LSB | 44,238,382,994 LSB |
| 4 | 8 LSB | 2.76e-5 | 13,363 / 49,152 | 144 LSB | 2.09e-5 | 326,700 / 786,432 | 143 LSB | 25,658,718,266 LSB |
| 8 | 8 LSB | 2.76e-5 | 13,371 / 49,152 | 144 LSB | 2.09e-5 | 315,152 / 786,432 | 144 LSB | 144 LSB |

Every cell of the table is [real 9b4490db3a8a].

The exact scan row is the `(A, B)` composition applied to the entry; it is the direct chunk's own deviation [real 9b4490db3a8a].

The decay-only row is the scalar `(∏α, B)` monoid: one chunk is exact by construction (chunk 8, a single chunk), two or more diverge by four orders of magnitude more than the chunk form itself [real 9b4490db3a8a].

That is the measured refutation of the scalar monoid, not a rounding [real 9b4490db3a8a].

Command (the 3060 host, the artifact at `<the item 523 checkpoint>`):

```sh
ITEM720_CAPTURE=$HOME/item720-data/bonsai-capture-v1.bin \
ITEM720_CAPTURE_SHA256=9b4490db3a8ac106f7185c70a5c5caa7a7d4266d635675c404092f45d8d646a8 \
PQ2_BONSAI=<Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf> \
cargo test -p nous --features gpu --test gdn_chunk_exactness -- --ignored --nocapture
```

### (c) The model-behaviour consequence

**NOT RUN.** The chain's Bonsai forward is in `omniguous serving/peregrine`; this seat has the apeiron tree and the artifact, not the chain's chunked GDN wiring, so no perplexity or logits row exists from this work.

The magnitude the row would test: the chunk's worst state word is 144 LSB = 3.35e-8 absolute, 2.09e-5 relative to its row, and the worst readout word 8 LSB, 2.76e-5 relative - one order above the f32 GDN's own last-bit noise (2⁻²⁴ ≈ 6e-8 relative) rather than below it [real 9b4490db3a8a].

The owner's acceptance for this activation reassociation is asked once, on the item, with these numbers; it is not assumed here.

## The pre-registered target (written before the run)

On the item 709 stage table the GDN tail's phase ceiling is `1/(1 − 0.553) = 2.24×` on the prefill step [receipt: item709 §1f].

The table's top stages at the 3090 Ti, device read, chunk 32: `gdn conv+silu` 74,551.3 µs (55.3 %), gemv 40,777.7 µs (30.3 %), the step 85-91 % device [receipt: item709 §1f].

The 2K Engine baseline is 15.3 tok/s (host twin, chunk 64) and 13.6 (device read) [receipt: item709 §1f].

- **Go** iff the 2K Engine prefill is at least **1.5×** the same-arm baseline (≥ 20.5 tok/s from 13.6) with the GDN tail's state deviation at most **1e-4 relative**, and no greedy token changes on the item 709 prompts [projection].
- **No-go** otherwise, or if the chunk's own deviation (2.09e-5 relative) grows past 1e-4 on the model's logits row [real 9b4490db3a8a].

The rows are run: the GDN tail's time per token at the Bonsai shape on the 3060 is in `evidence/item748/rows-receipt.md` [split 9b4490db3a8a, like-for-like on one split] - the device chunk is 5.85x the per-token rule and 6.93x the host chunk at chunk 32; the 3090 Ti leg is NOT RUN (no host answers).

The host form and the exactness study are this seat's deliverable.

## What is established, and what is not

- Established, measured: the chunked form deviates from the per-token rule by the table above; the deviation is a reassociation, not a failure of the WY algebra (the exact `(A, B)` scan reproduces the direct chunk within 1 LSB) [real 9b4490db3a8a].
- Established, arithmetic: bit-identity is impossible; the scalar monoid is not the chunk map [projection].
- Not established: the model-behaviour row (perplexity/logits), the 2K rows, the chain wiring of the API shape on item 709 (the shape is posted; the chain is item 709's).

## The device form

The chunk affine monoid on the device (`nous/src/gpu/nn/delta_chunk.rs`) is the SAME arithmetic, not
a float approximation of it: the host form's checked `i128` accumulator is reproduced from two
64-bit limbs (`mul64` = `mulhs`/`mulhu` over 32-bit halves, `add128` with the carry, `round128` =
`(v + 2^{shift-1}) >> shift`), so every rounded word is the host's word. Three kernels:

| kernel | host form | shape |
|---|---|---|
| `delta_chunk_module` | `delta_head_chunk` | one workgroup a head, `dv` lanes, column `j` of the state and of `u` |
| `delta_chunk_compose_module` | `delta_chunk_compose` | `(A₂A₁, A₂B₁ + B₂)`, a lane a column |
| `delta_chunk_apply_module` | `delta_chunk_apply` | `A·S + B`, a lane a column |

The pair `(A, B)` is the host's own definition - `dk + 1` chunk runs on the basis entries - so the
driver runs the chunk kernel `dk + 1` times; there is no second formula to disagree with.

**The result: bit-identical, NOT bounded.** On the capture rows (`bonsai-capture-v1.bin`, sha
`9b4490db…`, 48 value heads, `dk = dv = 128`, 8 tokens) the device form against the host chunk form
is **0 of 49,152 readout words and 0 of 786,432 exit-state words** differing, at chunk 8 and at
chunk 32 [real 9b4490db3a8a]. The synthetic suite (`nous/tests/gpu_delta_chunk.rs`) holds the same
zero at eleven shapes, from `dk 2 × dv 16` through the Bonsai `128 × 128`, for chunk 2, 4, 7, 8 and
a short tail chunk of 5 rows in a chunk of 8, and the pair, the compose and the apply word for
word. No bound is asserted because none is needed: the form is exact.

Two facts the device form had to respect, both found by the test:

- **A cross-lane write inside one dispatch is a race.** The host form ends with `c = 1`. A lane
  writing that word while the other lanes of the workgroup still read the entry `c` is unordered
  (no barrier orders storage-buffer writes across the workgroup's lanes), and it was observed: the
  lanes past the first subgroup decoded the entry with the exit `c`. The kernel therefore leaves
  `c` to its caller, which sets it after the dispatch - the one-word epilogue of the host form's
  last line.
- **A loop-carried `i64` accumulator in a nested loop did not create a pipeline** on either the
  Intel or the Mesa driver (`vkCreateComputePipelines` `VK_ERROR_UNKNOWN`). The dots are unrolled
  in the module instead: `dk` is a module constant, so the SSA chain is the same bracketing with
  no loop and no function variable.
