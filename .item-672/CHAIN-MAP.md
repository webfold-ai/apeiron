# Item 672: which chain path consumes each pattern

Owner redirect (2026-12-19): the patterns are implemented and measured on THE CHAIN
(omniguous `serving/peregrine`, consuming the apeiron gpu module), not on nous
`GpuDecode`; item 523 owns the chain harness. This file maps each pattern to its chain
path and to the apeiron-side contract it consumes. Nothing in this file is a
measurement of the chain.

| pattern | chain path (omniguous serving/peregrine) | apeiron surface it consumes | contract (kept) |
|---|---|---|---|
| q4/q2 carrier read | the device chain's KV read: int8 K cache and the compact int8-V pool through the dot | `src/gpu/decode/state.rs` (int8 K cache `[kn · tmax]`, layer buffers); `src/gpu/simt/dp4a.rs` (the Q4 DP4A dot, item 673's); `src/gpu/nn` (`pool_fill`, `flash_partial`); the CPU/code-width side `src/engine/attn/i8.rs` (`APEIRON_KV_BITS` 8/4/2) | `Nous.Model.KvCarrierRead.dot_error` (`proof/corpus/Nous/Model/KvCarrierRead.lean`): the weighted read error is at most half the scale times the absolute weight sum; `codeMax 4 = 7`, `codeMax 2 = 1` |
| prefix caching | `serve::gpu_chunk` chunked prefill over a warm KV pool | `src/gpu/decode/{state,prefill}.rs` (the pool and the prefill plan); Rust `PrefixCache` (`src/engine/prefix`) | `Nous.Model.tokenFold_append` (`State.lean:101`); `Sanguine.TrainingCollapse.gram_stack` (`TrainingCollapse.lean:245`); the Rust equality test `warm_prefill_equals_cold_prefill_bit_for_bit` |
| paged KV | the chain's KV pool plus the SSD block tier | `src/gpu/decode/state.rs`; `src/engine/tier/kv.rs` (one sealed file per block) | `Apeiron.Table` laws (`proof/canonical/Apeiron/Table/Basic.lean`); `MapFace.map_get_refines_canonical_get` (`proof/corpus/Map/Read.lean:97`) |
| speculative / MTP | the chain's MTP decode rounds | `word_engine_generate_speculative` (extraction root, `proof/regen.sh:927`); `src/engine/step/spec.rs` | `Nous.Model.SpeculativeRollback.spec_decode_eq_greedy` (`:246`) and `specStep_eq_target` (`SpeculativeAccept.lean:110`) |
| continuous batching | `serve::gpu_chunk`'s chunk dial and the scheduler | `word_schedule_is_complete` (root, `proof/regen.sh:479`) | `Apeiron.Machine.foldl_chunks` (`proof/canonical/Apeiron/Machine/Encoding.lean:151`) |

## What this item wrote on the apeiron side

- `proof/corpus/Nous/Model/KvCarrierRead.lean`: the carrier-read contract (core Lean, no
  axioms, checked with the pinned 4.31.0 on the 3060 box).
- `src/engine/attn/i8.rs`: `APEIRON_KV_BITS` selects the stored code width (8 default,
  4, 2) in the I8 carrier. The storage stays signed codes plus one per-row scale, so the
  read is the same dot with the scale in the epilogue and the state is never
  dequantised. The test asserts the range and the half-scale bound of `dot_error`,
  measured on the box: 6 passed, 0 failed (the five existing i8 tests unchanged).
- State bytes at 200k from the measured 10,400 B/position int8: q4 5,200 B/position =
  1.04 GB, q2 2,600 = 0.52 GB.

The Q4 DP4A dot and its GPU/CPU first-token bisect are item 673's and were not touched.
