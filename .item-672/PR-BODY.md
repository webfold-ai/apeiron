The KV carrier is a signed code plane with one scale per row, and the read is a dot of the query against those codes with the scale applied once in the epilogue. This PR makes the code width a dial (8, 4 or 2 bits) and states the arithmetic bound the read rests on.

## Code widths

`APEIRON_KV_BITS` selects the stored width in the int8 carrier: 8 (default), 4 or 2. The storage is unchanged in kind - signed codes plus one binary32 scale per row - so the read is the same dot over codes, the state is never dequantised into a full row, and only the code range changes: 127 at 8 bits, 7 at 4, 1 at 2. The quantiser clamps to that range, and `-2^(b-1)` is never stored, so negation stays exact.

State bytes per position at the qwen-expert chain geometry (2 KV heads, 256 head dim, 10 attention layers, measured at 10,400 B/position for int8): 5,200 B at 4 bits and 2,600 B at 2 bits, so 1.04 GB and 0.52 GB at 200k positions. These are arithmetic from the measured per-position figure, not new measurements.

## The bound

`proof/corpus/Nous/Model/KvCarrierRead.lean`:

- `Row.read i = codes i * scale` (`read_eq`).
- `dot_error`: if every stored value is within half a scale unit of its reference and the scale is positive, then for any query weights the weighted read error is at most `(scale / 2) * sum |w|`. No vocabulary or sequence length appears in the bound.
- `codeMax_four : codeMax 4 = 7` and `codeMax_two : codeMax 2 = 1`.

The module is core Lean: no Mathlib import, no axioms. It was checked with the pinned Lean 4.31.0 toolchain. It is not yet registered in `AxiomAudit`; that registration needs the corpus build.

## Which serving path consumes each contract

- Carrier read: the device KV read of the serving chain (int8 K cache and the compact int8-V pool) through the dot; the CPU-side width dial is in `src/engine/attn/i8.rs`. Contract: `KvCarrierRead.dot_error`.
- Prefix caching: the chain's chunked prefill over a warm KV pool (`src/gpu/decode/{state,prefill}.rs`). Contract: `Nous.Model.tokenFold_append` and `Sanguine.TrainingCollapse.gram_stack`; the Rust equality is `warm_prefill_equals_cold_prefill_bit_for_bit`.
- Paged KV: the KV pool and the SSD block tier (`src/engine/tier/kv.rs`). Contract: the `Apeiron.Table` laws.
- Speculative / MTP: the chain's MTP decode rounds. Contract: `Nous.Model.SpeculativeRollback.spec_decode_eq_greedy`.
- Continuous batching: the chain's chunk dial and scheduler. Contract: `Apeiron.Machine.foldl_chunks`.

## Checks

- `cargo test --release --locked --lib engine::attn::i8::tests`: 6 passed, 0 failed (five existing tests unchanged, one new).
- `cargo test --release --locked --lib engine::prefix`: 11 passed, 0 failed before this branch's new row; the new row prints, on the synthetic fixture, prefix 128/192: cold 71.074 ms, warm 58.921 ms, 1.21x.
- The Lean module checked standalone with 4.31.0.

## Not covered

The GPU DP4A form of the carrier read (the device dot path is a separate lane), the corpus `AxiomAudit` row, and rustc/LLVM code generation, the kernel ABI, Vulkan drivers and the GPU.
