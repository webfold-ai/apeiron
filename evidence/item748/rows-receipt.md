# Item 748 - the rows, the suite and the API shape

Operately task: `orca-item-748-the-bonsai-HqIQYLrMAckowEof07XYG9`.
Criterion advanced: `GOAL.md` T1/T2 through the Bonsai GDN tail (the tail's parallel form).
Grade: `measured` for the rows on the named host, `tested` for the suite, `projection` for the API shape's constants.

The head is `bb7d48cc` (the merge of `origin/main` at `b02aecfa` into the branch), pushed. The rows were measured at `179074a4`; the merge does not touch the kernel, the host chunk or the capture path.

Where-measured: `[real 9b4490db3a8a]` is the capture `bonsai-capture-v1.bin`; `[real ededc9fc0a8a]` the official `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`; `[projection]` an arithmetic consequence or a source constant.

## The rows

The GDN tail's time per token at the Bonsai shape: 48 value heads, `dk = dv = 128` - the state and readout widths the capture records - on the capture's real rows, all three forms in one process, one run pair [real 9b4490db3a8a]. The capture is 8 tokens, so a dial's stream is its rows cycled to the dial's chunk: every word is the capture's own, and each dial runs one full chunk rather than a short tail [real 9b4490db3a8a]. The device form is timed with the device's timestamps (`Gpu::time`, the Vulkan timestamp queries around the recorded dispatch), not the wall; the host forms with `Instant` [real 9b4490db3a8a]. Three repeats a dial, the spread shown [real 9b4490db3a8a].

Host: the RTX 3060 host (the i5 laptop is not the device host). Release build.

| chunk | per-token rule us/token | host chunk us/token | device chunk us/token | device vs rule | device vs host chunk |
|---:|---:|---:|---:|---:|---:|
| 32 | 3,850.4 (3.2 %) | 4,464.7 (4.1 %) | **671.7 (0.5 %)** | 5.73x | 6.65x |
| 64 | 3,968.2 (4.1 %) | 5,448.6 (9.7 %) | **1,135.5 (0.5 %)** | 3.49x | 4.80x |
| 128 | 3,938.7 (2.2 %) | REFUSED (`CHUNK_MAX` = 64) | **2,105.4 (0.1 %)** | 1.87x | device-only, no host oracle |

Every cell [real 9b4490db3a8a]; every ratio in the table is `[split 9b4490db3a8a, like-for-like on one split]` - the same rows through all three forms.

- The chunk 32 and 64 rows are like-for-like: the same rows through all three forms `[split 9b4490db3a8a, like-for-like on one split]`.
- These rows are the head after the refusal channel (a per-head status, the workgroup barrier and the gated state copy): about 2 % above the pre-channel head's 659.0 / 1,115.0 / 2,088.0 us/token `[split 9b4490db3a8a, like-for-like on one split]`, the price of matching the host's no-write-on-refusal.
- The chunk 128 row is DEVICE-ONLY [real 9b4490db3a8a]: the host form refuses `128 > CHUNK_MAX` with `BadConfig("affine chunk length")` [projection: `CHUNK_MAX = 64`], so the device figure has no host oracle and is stated with that bound.
- Chunk 32 is the best device point; the device's per-token cost rises with the chunk (the WY/UT forward substitution is quadratic in the chunk) [projection] `[split 9b4490db3a8a, like-for-like on one split]`.
- On this host the HOST chunk form is slower than the per-token rule (0.85x at 32, 0.73x at 64) [real 9b4490db3a8a] `[split 9b4490db3a8a, like-for-like on one split]`: the WY/UT host loop does not amortise at `dk = dv = 128`, which is why the device form, not the host chunk, is the lever.

Command: `evidence/item748/lease-run.sh` under the item 523 bench lease (flock -w 1800 on fd 9, the inode verified, the binary with fd 9 closed, the 900 s gap from the latest release), running `run/rows-3060.sh`: `gdn_chunk_exactness the_chunk_rows_on_capture_rows --ignored --nocapture --test-threads=1`. The lease was held by a foreign lane for 2,234 s of this wait; the hold was granted at 16:32:42Z and released at 16:33:03Z. Log: `evidence/item748/3060/rows-3060.out`.

### The 3090 Ti

**NOT RUN.** No 3090 Ti host answers from this seat: `$HOME/gpu.lock` is absent on both hosts this seat can reach (the laptop and the 3060 host), so the 12,000 MiB gate was not read.

## The GPU lib suite at the head

The copied debug binaries under the lease, on the 3060, one thread, at the merged head `bb7d48cc`:

| run | result |
|---|---|
| the lib suite (`nous_lib_748_merged`, complete) | 907 passed, 22 failed, 74 ignored, 2,087 s |
| `gpu_delta_chunk` (the integration device suite) | 5 passed, 75 s |
| the loader tests (`gpu::vulkan::loader_tests`) | 5 passed |
| `attn_read_spirv_val` (spirv-val v2025.1, the 24 modules, the chunk's 4 among them) | accepted |
| `delta_bwd_ref_matches_fd` alone (before the merge) | ok, 11.66 s: an earlier leg cut at a 3,600 s cap was the run's cap, not this test |
| `f64_maps_match_cpu` alone | FAILED: `glslc: Os { code: 2, kind: NotFound }` - the missing GLSL compiler, not a numeric failure |

- The 22 failures are the item 720 base list exactly (no entry missing) plus six GLSL byte-check tests (`gpu::limb::tests::{f64_maps_match_cpu, finish_spirv_is_the_glsl, inv_map_spirv_is_the_glsl, place_spirv_is_the_glsl}`, `gpu::nn::coopmat_gemm::tests::coopmat_spirv_is_the_glsl`, `gpu::nn::train::block_mask::tests::block_map_spirv_is_the_glsl`), each the missing or differing `glslc` `[split 9b4490db3a8a, like-for-like on one split]`.
- **The coopmat SIGSEGV the previous seat saw** is `gpu::nn::attn::kd::tests::attn_kd_bwd_face_matches_f64`, on the CPU (llvmpipe) Vulkan device: the driver's SPIR-V compiler prints `Unsupported intrinsic: @cmat_*` and then segfaults. It is **not new**: the test is in the known base lists (item 720's `evidence/item720/gates/gpulib.log` records it FAILED on a device without cooperative matrices); the SIGSEGV is llvmpipe's crash instead of a clean failure. Log: `evidence/item748/3060/lib-cpu.out`.

### kv4 per test

| test | result |
|---|---|
| `gpu::nn::attn::kv4_pack_tests::fused_rope_kv_fold_k4_writes_the_cpu_pack` | ok |
| `gpu::nn::attn::kv4_pack_tests::kv_seed_k4_writes_the_cpu_pack` | FAILED (base list) |
| `gpu::nn::attn::kv4_pack_tests::pool_fill_v8_k4_is_a_copy` | ok |
| `gpu::nn::attn::kv4_pack_tests::qkv_rope_absmax_layout_follows_the_subgroup_width` | ok |
| `gpu::nn::attn::kv4_pack_tests::qkv_rope_batch_k4_seeds_the_cpu_pack` | ok |
| `gpu::nn::attn::kv4_pack_tests::qkv_rope_batch_v_absmax_is_the_row_at_the_device_width` | ok |
| `gpu::nn::attn::kv4_read_tests::flash_partial_fold_k4_writes_and_reads_the_cpu_carrier` | ok |
| `gpu::nn::attn::kv4_read_tests::flash_partial_k4_reads_the_cpu_carrier` | ok |

## The API shape

`evidence/item748/api-shape.md`: the three modules, their bindings and dispatch shapes, the per-chunk call pattern with `c` left to the caller, the direct and scan routes, and where the chain would call them. **The chain wiring is NOT RUN**: it is item 709's, on the 523 line.

## Gates

At the merged head `bb7d48cc` (origin/main's `b02aecfa` merged into the branch; pushed, no force).

| gate | result |
|---|---|
| `cargo fmt --all -- --check` | pass |
| `cargo clippy --workspace --all-features --all-targets --locked -- -D warnings` (rustc 1.96.0) | pass (one cargo manifest warning at base: `gpu_decode_bench`'s `required-features`) |
| `cargo check --workspace --all-features --locked` | pass |
| the loader tests (`gpu::vulkan::loader_tests`) | 5 passed |
| the workspace suite (`cargo test --workspace --locked --no-fail-fast`) | `nous` lib 843 passed / 1 failed (the coopmat GLSL byte check, no `glslc`); `q5_k_chart_native_pin` 1 failed (`q5_k_is_served_by_both_chart_native_faces_and_by_no_dp4a_pack_form`: `block_geom` carries Q5_K at `origin/main` while the test asserts `None` - a base failure in main's own tree, untouched by this diff); `spirv_storage_race` 2 failed (both GLSL byte checks, no `glslc`) |
| `python3 tools/check-claims.py` | pass (63 graded claims) |
| `python3 tools/book-check.py` | pass (25 glossary entries, 0 findings) |
| exposure over the diff and evidence | 0: `evidence/item748/exposure.txt` (15 text files, 0 binaries) |
| the SPIR-V validator, mutated | the reverted `store_u32` access chain is rejected by spirv-val through the test (`0 passed; 1 failed`), the restored source accepts all 24 modules: the test cannot silently pass |
| DCO | the author identity `Clay` with the `Signed-off-by` trailer on both authored commits (`git log`) |
| the Operately id | `orca-item-748-the-bonsai-HqIQYLrMAckowEof07XYG9` in both authored commits |

## Not done

The extraction regen: `CHUNK_MAX` is re-exported from `nous/src/engine/mod.rs`, which is in the extraction unit (`proof/extract/lib.rs` mirrors the `crate::engine::*` closure), so `proof/regen.sh --check` may report the closure change. No new function body is added (the constant already lives in `mixer.rs`; the device module is under `nous/src/gpu/`, outside the extraction). The regen and its Lean build are owed at the maintainer gate, item 725.
