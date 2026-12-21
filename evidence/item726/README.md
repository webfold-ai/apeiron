# item 726 receipts — the Q5_K probe

Head: `90055a50` (branch `yokoszn/item726-q5k`, the one code commit off main `ef192fb0`; this
evidence is the second commit) [receipt: head.txt]. Every receipt names the head its tree ran at in
its first line; `MANIFEST.sha256` carries each file's sha256. `/home/user` is the neutral
placeholder for the run's home directory (item 663); "the box" is the RTX 3060 host (8 threads),
here CPU only: `VK_ICD_FILENAMES` pointed at a nonexistent ICD so no device test of this lane
touched the card another lane held [receipt: gate/contributor-gate-box.log].

## The verdict

**`Q5_K` is SERVED as stored through `chart_native` at main — both faces; no carrier was built.**
The chain's `REFUSED_AS_STORED` derivation probes `row_dot_native` and `row_dot_fast` by type id;
both know ggml type 13 (`Ok(0)` / `Ok(0.0)` on the empty probe) [receipt: cpu/pin.out], so the
chain does not refuse `Q5_K` and its native row dot serves it. The item's "unserved" finding read
the DP4A pack table (`format::quant::block_geom(13)` is `None`), which that derivation does not
read [receipt: directory/whole-file-fact.out].

The other table, recorded and pinned rather than assumed: `block_geom(13)` is `None`
[receipt: directory/whole-file-fact.out], `Carrier::lattice_of_ggml_type(13)` is `None`
[receipt: cpu/pin.out], and the GPU decode chain's `pack_group` refuses a `Q5_K` tensor
(`output.weight: unknown type`) — it does not expand it. The DP4A decode chain therefore does not
serve `Q5_K` as stored at this head; `chart_native` does [receipt: directory/whole-file-fact.out].

## Provenance

| stream | bytes | sha256 |
|---|---:|---|
| the main GSQ-RCO shard (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at `38e9fe26`, split 1 of 2) [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | 13,386,391,840 | `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11` |
| the `Q5_K` synthetic stream (65,536 blocks; `tools/item726-q5k-synth.py`) [synthetic] | 11,534,336 | `6aa7f6a6f60b6b29406cf150783114d70051db2f81074b4bc7453f3d53b5bab1` |

The synthetic stream carries every six-bit `(scale, min)` pair at every one of the eight sub-block
positions, every five-bit code at every one of the 256 lanes, and the 81 `(d, dmin)` pairs of nine
finite `f16` values (0.5, the smallest subnormal, −1, the largest finite, the smallest normal, a
plain fraction, −14, 1024, 1) over an LCG code stream [synthetic]; the generator asserts the
coverage before writing [receipt: oracle/synth.txt]. It is deterministic; the sha256 is the one the
box produced [synthetic] [receipt: oracle/synth-oracle.out].

## The oracle

llama.cpp `af6528e`'s own `dequantize_row_q5_K`, dlopen'd from the box's `libggml-base.so`
(`6cd815a4…`; `ggml-common.h` `33667042…`), through `tools/item719-llama-oracle.c` (which gains the
`Q5_K` row), over every `Q5_K` block of the shard and over the whole synthetic stream
[receipt: oracle/real-oracle.out] [receipt: oracle/synth-oracle.out] [receipt: oracle/provenance.txt].
The stored block (`ggml-common.h`): `f16 d`, `f16 dmin`, `scales[12]`, `qh[32]`, `qs[128]` —
176 B per 256-weight block (q5_k weights / no KV / gguf rows) [receipt: oracle/provenance.txt].
The library's emitted `dequantize_row_q5_K` contains no FMA (`objdump`: `mulps`/`subps` and
`mulss`/`subss`,
0 `vfmadd`) [receipt: oracle/provenance.txt] [receipt: oracle/objdump-q5k.txt], so the test's `f32` transcription in llama.cpp's
operation order (`d1 = d·sc`, `m1 = min·m`, `y = d1·(lo + qh?16:0) − m1`) is the same arithmetic
[receipt: cpu/pin.out]. The order-independent aggregates — the u64 sum, xor and mix of the `f32`
bit patterns, the NaN count, max |w| — are equal on both inputs [receipt: cpu/pin.out]:

| input | blocks | nan | max \|w\| | Σ bits | ⊕ bits | mix |
|---|---:|---:|---:|---|---|---|
| real shard, 24 tensors [real d7d93422…] | 3,264,512 | 0 | 2.9123764 | `0x183669a40eb001f0` | `0x00000000f1dab758` | `0x9d0387d914c068b0` |
| synthetic [synthetic] | 65,536 | 0 | 127930176 | `0x007f71120bebe3c7` | `0x000000004e8cd0eb` | `0x463c263fcd341353` |

llama.cpp's side: `oracle/real-oracle.out`, `oracle/synth-oracle.out`; the transcription's:
`cpu/pin.out` (the `synthetic Q5_K: blocks …` line and the per-tensor `aggregates …` lines, whose
order-independent combination the test asserts equal to the oracle's totals)
[receipt: oracle/real-oracle.out] [receipt: cpu/pin.out].

## The claim → file map

| claim | receipt |
|---|---|
| the chain's two type-id probes know `Q5_K`: `row_dot_native(13, …) = Ok(0)`, `row_dot_fast(13, …) = Ok(0.0)`; `block_geom(13) = None`, `lattice_of_ggml_type(13) = None` | `cpu/pin.out` (line 8, the non-ignored test) |
| the transcription reproduces llama.cpp's aggregates over every synthetic block (65,536) [synthetic] and every real `Q5_K` block (q5_k weights / no KV / gguf rows: 24 tensors, 3,264,512 blocks, 835,715,072 weights, 574,554,112 stored bytes [receipt: cpu/pin.out]) [real d7d93422…] | `oracle/*.out`, `cpu/pin.out` |
| every row of every tensor — 379,392 rows: `output.weight` 248,320 × 2048; 12 `ssm_out` and 2 `attn_output` 2,048 × 4,096; 7 `attn_qkv_gate` 12,288 × 2048; 2 `attn_q` 8,192 × 2048 — through `row_dot_plan` (the exact `i128` face) is bit-identical to the exact fold of the transcription's own fields (`d·sc·q − dmin·m` in Q32.32): 0 mismatches; AVX2 and portable twins equal on every row [real d7d93422…] | `cpu/pin.out` |
| `row_dot_fast` inside the `fastrows` bound on every row: max abs 1.940e5 = 17.9% of the bound on the synthetic stream (weights up to 1.28e8), 9.605e-4 = 11.7% at worst on the real tensors; both twins bit-identical [synthetic] [real d7d93422…] | `cpu/pin.out` |
| the exact face against llama.cpp's own `f32` weights: 0.0 on every real row (the subtraction `d1·q − m1` is exact there: the min term cancels the product's low bits); 1.601e0 = 4.5% of the rounding bound `Σ_j \|x̂_j\|·(2^-22·\|y_j\| + 2^-148)` on the synthetic stream [real d7d93422…] [synthetic] | `cpu/pin.out` |
| the counting pin: 0 `f32` expansions through both faces over all 24 tensors (the control reads 2048 first) [real d7d93422…] | `cpu/pin.out` |
| the whole-file fact against both tables (below) | `directory/whole-file-fact.out` |
| fmt, clippy `-D warnings` (all targets, all features), check, the loader tests 13/13, the kv4 suite per-test 8/8, check-claims, book-check; the two new tests once more under the gate | `gate/contributor-gate-box.log` |

## The whole-file fact — both tables

`directory/whole-file-fact.out` (the test `q5_k_whole_file_fact.rs`): the shard's 911 tensors in 14
types [real d7d93422…], each read against the `chart_native` family tables (the chain's derivation:
`native` = the exact face `row_dot_native`/`row_dot_plan`, `fast` = `row_dot_fast`) and the DP4A
pack table (`lattice` = `Carrier::lattice_of_ggml_type`, `block_geom`, and what `pack_group` does
with the type's first tensor at the shard's own `k` under the Q4 head)
[receipt: directory/whole-file-fact.out].

| type | tensors | chart_native | DP4A (`pack_group`) | served as stored by |
|---|---:|---|---|---|
| F32 | 335 | — | float row faces | the chain's f32 row face [receipt: directory/whole-file-fact.out] |
| BF16 | 78 | — | float row faces | the chain's f16/bf16 row face [receipt: directory/whole-file-fact.out] |
| Q8_0 | 280 | exact, fast | **re-charted to q8** — an f32 expansion of 2,097,152 weights on its first tensor (q8_0 weights / no KV / gguf rows) [receipt: directory/whole-file-fact.out] [real d7d93422…] | `chart_native` |
| Q4_K | 36 | exact | as stored (`q4`) [receipt: directory/whole-file-fact.out] | both |
| **Q5_K** | **24** | **exact, fast** | **refused** ("unknown type"; `block_geom(13)` None, no lattice carrier) [real d7d93422…] | **`chart_native`** |
| Q6_K | 2 | exact, fast | as stored (`q6`) [receipt: directory/whole-file-fact.out] | both |
| IQ4_XS | 36 | — | as stored (`iq4_xs`) [receipt: directory/whole-file-fact.out] | DP4A |
| IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S | 33 / 28 / 15 / 6 | — | as stored [receipt: directory/whole-file-fact.out] | DP4A (item 719) |
| IQ3_XXS / IQ3_S / IQ1_M | 2 / 30 / 6 | — | refused ("unknown type") [real d7d93422…] | **neither at this head** — PR 131 (item 724) adds them to the DP4A table [projection] |

Two findings beyond `Q5_K`'s own row, both for the owner:

- `Q8_0` is served by `chart_native` but the GPU decode chain's `pack_group` **expands it to f32
  and re-charts it**: `RE-CHARTED to q8 (2097152 f32 weights expanded)` (q8_0 weights / no KV / gguf rows) [receipt: directory/whole-file-fact.out] [real d7d93422…].
  Against the owner law for a chain file that carries `Q8_0` tensors; filed as its own item by the
  coordinator with this receipt as the lead (the `Q8_0` row and the `re-charted through f32` line).
- `IQ3_XXS`, `IQ3_S` and `IQ1_M` are served by neither table at `ef192fb0`
  [receipt: directory/whole-file-fact.out]; PR 131 lands their DP4A carriers. With it merged, every
  type the shard carries is served as stored by at least one table [projection].

## The API shape for the chain

The face that serves `Q5_K` is the one the chain already calls (`serving/peregrine`
`matvec.rs::native_row_dot`; `chain_native_able` already lists type 13) [receipt: cpu/pin.out]:

- geometry: `QK_K = 256` weights per block and `Q5_K_BLOCK_BYTES = 176` per block (q5_k weights / no KV / gguf rows) [receipt: oracle/provenance.txt],
  `blocks = k / 256` (the shard's `k`: 2048 and 4096) [real d7d93422…]; `act_scales` of `k / 32`
  Q32.32 power-of-two scales and — the affine family — `xsums` of `k / 32` per-group `Σ xq`, both
  from `build_act_plan` (with the pre-shift `native_plan` applies when the admission needs it)
  [receipt: cpu/pin.out];
- admission: `act_plan_admitted(GGML_TYPE_Q5_K, k, &plan)` — the family's magnitude top is
  `63·31 + 63 = 2016` [receipt: cpu/pin.out];
- the dot: `row_dot_fast(GGML_TYPE_Q5_K, row, blocks, &plan, true)` (the default on an AVX2 build;
  `f32` within the `fastrows` bound) with `row_dot_plan(GGML_TYPE_Q5_K, row, blocks, &plan, true)`
  and the `native_dot_to_f32` finisher as the exact fallback — any refusal falls through as today
  [receipt: cpu/pin.out];
- no offsets: the item 714 dynamic-offset dispatch is a device-kernel entry; the CPU faces take the
  row slice itself.

`GGML_TYPE_Q5_K` is `chart_native`'s constant (13); `format::quant`'s id table does not carry the
type at this head [receipt: directory/whole-file-fact.out].

## Gates

On the box at `90055a50`, CPU only [receipt: gate/contributor-gate-box.log]: `cargo fmt --all --
--check`; `cargo clippy --workspace --all-features --all-targets --locked -- -D warnings`; `cargo
check --workspace --all-features --locked`; the nous lib loader tests (13/13)
[receipt: gate/contributor-gate-box.log]; the kv4 suite per test, each alone with `--test-threads 1`
(8/8, `kv_seed_k4_writes_the_cpu_pack` included — the parallel stall is environmental, item 725)
[receipt: gate/contributor-gate-box.log]; `python3 tools/check-claims.py`; `python3
tools/book-check.py`; the two new tests with both inputs staged [receipt: gate/contributor-gate-box.log].

Not run: the gpu lib suite under the lease and the device correctness gate. This diff touches no
device path — `nous/src/gpu/`, `nous/src/engine/chart/` and every shader are byte-identical to
main; the pin is CPU only and SKIPs (counted as a pass) in the gate without the staged shard. The
new `PINS` entry runs exactly the command `cpu/pin.out` names [receipt: gate/contributor-gate-box.log].

## What this does not cover

- A DP4A `Q5_K` carrier for the GPU decode chain. `pack_group` refuses the type without expanding
  it, so the decode chain is safe but cannot serve a `Q5_K` tensor as stored; whether to build that
  carrier (the item's original scope: `pack_iq_q5_k_raw`, the affine `pack_group` branch, the DP4A
  decode arm, the scalar GEMV arm with the item 714 offsets) is the owner's call now that the CPU
  face is shown to serve the shard.
- The serving crate's own table at its pinned tag (item 710): the chain derives `REFUSED_AS_STORED`
  from the `chart_native` probes and does not refuse `Q5_K`; the IQ types move from refused to
  served when the derivation reads `Carrier::lattice_of_ggml_type`.
- The item 523 GSQ-RCO row itself (the rate and quality on both cards): this item lands the probe
  and the fact, not a measurement of the model.
