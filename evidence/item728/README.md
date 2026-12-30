# item 728 kernel receipts

Head: the merge of `origin/main` `d4c5b884` at `60244235` (the fmt fix `b29b0232`; the merge-gate receipts follow in the next commit) on `yokoszn/item728-q5k-dp4a`: the carrier `d7a59c7f`, main `a4754ab8` merged `fe8421c1`, the receipts `201ea2db`, the device legs `a9ba1e68` [receipt: gate/item728-workspace-merged.log]. `/home/user` is the neutral placeholder for the run's home directory (item 663); the box and the owner desktop are named by role.

The Q5_K as-stored carrier: `Carrier::Q5K` is six code words and one `dm` word per 32-lane block (four nibble words, the fifth-bit word, the `(sc, m)` pair; `dm = f16(d) | f16(dmin)<<16`). The CPU face (`chart_native`, item 726) and the DP4A chain (`pack_q5_k_raw`, this item) read the same stored block, ggml type 13.

## Provenance

- host: the box, 8 threads, 72 GiB, Ubuntu; `cargo 1.96.0`, `rustc 1.96.0` [receipt: oracle/provenance.txt].
- CPU-only runs set `VK_ICD_FILENAMES=/nonexistent`; the llvmpipe runs use `lvp_icd.json` with `DEC_PDL=0` [receipt: lavapipe/chain-pin-gsq.out].
- llama.cpp `af6528e6df5d798f7f1363ec1141699be0f638e2`; `libggml-base.so` `6cd815a4cd8faaf94495e0e1ac50ce3885936d0050fa26d32b5a52401437587c`; `ggml-common.h` `33667042e675da25d8ea0c6d5d0999506f1edfce2b7d97c2d78830ac5fb3fa46` [receipt: oracle/provenance.txt].
- shard GSQ-RCO `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11` [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11].
- shard UD-Q4_K_M `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433].
- the synthetic stream (`tools/item726-q5k-synth.py`, 65,536 blocks, 11,534,336 B) `6aa7f6a6f60b6b29406cf150783114d70051db2f81074b4bc7453f3d53b5bab1`; not committed [synthetic].
- the oracle is `tools/item719-llama-oracle.c` at `1b14c7bc…` compiled `-O2` against the box's `libggml-base.so` [receipt: oracle/provenance.txt].

## The oracle (llama.cpp's `dequantize_row_q5_K`)

The order-independent aggregates of the f32 bit patterns: the u64 sum, xor, a mixed hash, the NaN count and max |w|.

| input | blocks | elements | max abs | sum | xor | mix |
|---|---:|---:|---:|---|---|---|
| synthetic [synthetic] | 65,536 | 16,777,216 | 1.27930176e8 | `0x007f71120bebe3c7` | `0x000000004e8cd0eb` | `0x463c263fcd341353` |
| GSQ-RCO, 24 tensors [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | 3,264,512 | 835,715,072 | 2.9123764 | `0x183669a40eb001f0` | `0x00000000f1dab758` | `0x9d0387d914c068b0` |
| UD-Q4_K_M, 66 tensors [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] | 55,664,896 | 14,250,213,376 | 13.4893341 | `0x9cb737ce61670210` | `0x00000000f20ec408` | `0x82e3da786b12eb50` |

[receipt: oracle/synth-oracle.txt, oracle/real-gsq.txt, oracle/real-ud.txt]

## The merge of main d4c5b884 (Orca item 727: Q8_0 as stored)

The merge commit `60244235` merges `origin/main` `d4c5b884` into `4e716f39` with no rewrite. Three
files conflicted: `nous/src/gpu/decode/pack.rs`, `nous/src/gpu/decode/state.rs` and
`tools/gpu-correctness-gate.sh`. The resolution is the union: `pack_q5_k_raw` beside
`q8_0_offset_bits`/`pack_q8_0_raw`; `GGML_TYPE_Q5_K` beside `GGML_TYPE_Q8_0` in the imports and in
the test module; `pack_group` keeps BOTH the Q5_K and the Q8_0 stored branches and both named
refusals; the gate keeps `gpu_q5_k_offset` beside `gpu_attn_read_exact` and every pin (IQ2/IQ1,
IQ3/IQ1_M, Q5_K chain, Q5_K whole-file, Q5_K chart_native); the oracle TYPES table keeps the Q5_K,
IQ3_XXS, IQ3_S, IQ1_M and Q8_0 rows. One semantic conflict git did not flag: `q8_0_chain_pin.rs`'s
`q5_k_through_pack_group_is_refused_not_expanded` asserted `block_geom(13).is_none()`, true before
this carrier; at this head the type has geometry and is served, so the pin is renamed
`q5_k_through_pack_group_is_served_as_stored_not_expanded` and asserts every Q5_K tensor is served
as stored with 0 f32 expansions.

The gates at the merged head `b29b0232` (the box, CPU only, rustc 1.96.0):

| gate | result |
|---|---|
| fmt | rc 0 |
| clippy `--workspace --all-features --all-targets --locked -D warnings` | rc 0; the only warning is the pre-existing manifest one (`gpu_decode_bench` required-features) |
| check `-p nous --all-features` | rc 0, the `Checking nous` line |
| the loader tests | 15 passed, 0 failed |
| kv4 per-test (`--test-threads 1`) | 8 passed, 0 failed |
| the unit tests (lib, all features, CPU only) | 884 passed, 18 failed, 74 ignored (the full run; the `--skip stress_100k` rerun that names them: 882 passed, 18 failed, 2 filtered). 13 are the box's missing `glslc` byte comparisons and 5 are device tests with no ICD (`attn_bwd` x3, `delta_bwd`); none in this item's modules |
| chain pin Q5_K, GSQ and UD | 4/4 each; the oracle aggregates equal (see the table above), the counting pin 0 |
| chain pin Q8_0, GSQ and UD | 5/5 each; the oracle aggregates against the pinned values, the counting pin 0 |
| check-claims | rc 0 |
| book-check | rc 0, 0 findings |
| exposure | 0 over the diff, the commits and the evidence |

The whole-file fact at this head, 911 tensors per file: GSQ 14 types, UD 8 types, and every type
each file carries is served as stored by at least one table; `Q8_0` (280 GSQ / 413 UD tensors) and
`Q5_K` (24 / 66) by BOTH tables now [receipt: `merge/whole-file.out`].

## The claim → file map

| claim | receipt |
|---|---|
| the CHART's face (`d_b·q + lo_b` from the packed words and `dm`) reproduces every oracle aggregate above, on the synthetic stream and on every Q5_K tensor of both shards | `lavapipe/chain-pin-gsq.out`, `lavapipe/chain-pin-ud.out` |
| the counting pin: GSQ 24 tensors / 24 groups (24 slots), stored 574,554,112 B (0.6875 B/w), carrier 731,250,688 B (0.875 B/w), 0 f32 expansions; UD 66 tensors / 77 groups (89 slots), stored 13,133,328,384 B, carrier 16,715,145,216 B, 0 f32 expansions; the mixed group and the ragged `k` refused by name | `cpu/pin-gsq.out`, `cpu/pin-ud.out` |
| every served row's chart fold is the stored block's exact `i128` fold and `chart_native::row_dot_native`'s value: 2,560 rows over 5 classes (GSQ), 8,456 rows over 18 classes (UD), 0 f32 expansions | `lavapipe/chain-pin-gsq.out`, `lavapipe/chain-pin-ud.out` |
| the row DP4A decode kernel against the exact fold over 512 rows per class: GSQ worst max abs 6.41e-8 (rel 9.35e-5) against worst bound 2.39e-5; UD worst 3.21e-7 (rel 2.71e-4) against 4.28e-4 | the same two files |
| the scalar GEMV against the exact f64 fold: GSQ worst 3.01e-8 against 8.93e-4; UD worst 1.36e-7 against 1.93e-2 | the same two files |
| the item 714 offset dispatch: zero offset bit-identical to the static path for both kernels; a row chunk `[4, 36)` through DYNAMIC offsets equals the copied chunk bit for bit | `lavapipe/offsets.out` |
| the Q5_K SPIR-V images (`gemv_q5_k`, `dp4a_dyn_q5_k`, `dp4a_moe_q5_k`) pass the box's `spirv-val` v2025.3 at `--target-env vulkan1.1`; sha256 `85b6864586a3b04c…`, `0488e5a55e354bed…`, `b495e7049ca6fe6e…` | `cpu/spirv-val.txt` |
| the whole-file fact for both shards: every type each file carries is served as stored by at least one table; Q5_K (66 and 24 tensors) by BOTH (`chart_native` exact and `pack_group` at `q5_k`) | `cpu/whole-file-gsq.out`, `cpu/whole-file-ud.out` |
| the in-tree Q5_K unit tests (16: format readers, the packer, the state table, the spec, the loader, the chart faces) pass | `gate/item728-workspace-merged.log` |
| `cargo check -p nous --all-features`, clippy `-D warnings` and `cargo fmt --check` are clean on the box (fmt rc 0) | `gate/item728-check.log`, `gate/item728-clippy.log` |
| the workspace suite: 800 passed, 1 failed, 63 ignored; the failure is the documented box one, `gpu::nn::coopmat_gemm::tests::coopmat_spirv_is_the_glsl`, which needs the pinned `glslc` the box does not have | `gate/item728-workspace-merged.log` |
| the 3060 device legs: offsets 2/2, the chain pin 4/4 on GSQ and UD, both harnesses rc 0, every row within bound, the counting pin 0 through the 90 tensors | `3060/legs/*.out`, `3060/lease-3060.log` |
| the 3090 Ti legs (both shards): offsets, the synthetic oracle, the GSQ and UD chain pins, the GSQ and UD harnesses; every DP4A and scalar row digit for digit the 3060's on all 46 classes | `3090ti/legs/*.out`, `3090ti/lease-3090ti.log` |
| the gpu lib suite on the 3060 under the lease: 153 passed, 22 failed, 12 ignored; every failure a missing-`glslc` byte comparison or the item 723 device base list | `3060/gpu-suite.out` |

The all-features lib suite on the box is 863 passed, 18 failed, 74 ignored; the 18 are the box's missing `glslc` (14 byte comparisons) and missing ICD (4 device tests), in `gpu::limb`, `gpu::nn::attn::kd`, `gpu::nn::coopmat_gemm`, `gpu::nn::train` [receipt: `gate/item728-unit-run.log`].

## The device runs

**RTX 3060 (the box), under the item 523 bench lock: RUN.** One hold, 2026-12-21T01:19:37Z to 01:22:24Z, granted after the foreign holder (pid 3862597) released with four lanes queued ahead; the granted FLOCK was verified on the lock's current inode (15001906), the binaries ran with fd 9 closed, and the lock was released [receipt: `3060/lease-3060.log`, `3060/gpu-suite.out`, `3060/legs/*.out`].

- the Q5_K legs: the offsets 2/2 on the device (zero-offset identity and the dynamic chunk bit for bit); the chain pin on the GSQ shard (24 tensors) and on UD-Q4_K_M (66 tensors) 4/4 each; the GEMV harness rc 0 on both. Every DP4A and scalar row is within its epilogue bound (GSQ DP4A worst max abs 4.67e-8 against 2.39e-5, scalar 3.88e-8 against 8.93e-4; UD DP4A 3.80e-7 against 4.28e-4, scalar 1.25e-7 against 1.93e-2), the counting pin reads 0 f32 expansions through the 90 tensors, and the offsets are bit for bit.
- the gpu lib suite under the lease: 153 passed, 22 failed, 12 ignored (767 filtered out) in 142.21 s. 15 failures are the box's missing `glslc` byte comparisons and the 7 device failures are exactly the item 723 base list's (`attn_kd*`, `kv_seed_k4`, `block_importance_loss`, `kd_head`, `attn_bwd` x2); none is in this item's modules.

**RTX 3090 Ti (the owner desktop), under the shared GPU lease: RUN on both shards.** Hold A, 2026-12-21T05:13:34Z (GSQ); hold B, 2026-12-21T07:03:15Z (UD, after the shard was staged); the 12,000 MiB gate read 13,492 and 13,606 MiB available, the lock was granted on its current inode (13274056), the binaries ran with fd 9 closed, and the lock was released each time [receipt: `3090ti/lease-3090ti.log`, `3090ti/legs/*.out`].

- hold A: the offsets 2/2, the synthetic-stream oracle, the chain pin on GSQ (24 tensors, the staged file at the pinned sha256 d7d93422) 4/4, and the GEMV harness rc 0.
- hold B: the chain pin on UD-Q4_K_M (66 tensors, the shard at the pinned sha256 d37d1909) 4/4 and the GEMV harness rc 0.
- Every DP4A and scalar GEMV row agrees **digit for digit** with the 3060 on all 46 classes (10 GSQ + 36 UD; identical max abs, max rel and bound to the last digit): the two NVIDIA cards agree with each other, while llvmpipe's epilogue differs as expected (the driver contracts the multiply-add).
- The UD shard was not staged on that host at first: the measured relay from the box was 3.4-5.2 MB/s (64 MiB in 19.8 s / 13.2 s), and the 23,664,328,800 B transfer completed with the sha256 verified on both hosts [receipt: `3090ti/NOT-RUN.txt`].

The kernels are within bound on llvmpipe, the 3060 and (GSQ) the 3090 Ti. No timed claim is made here.
