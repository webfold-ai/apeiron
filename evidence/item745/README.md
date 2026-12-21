# item 745 kernel receipts

`upload_rows` - the dense `GpuDecode` chain's path for the embedding and the LM head - re-charted
a stored `Q8_0` `output.weight` / `token_embd.weight` through `dequant_rows` + `pack_proj_f32`,
the same second quantization item 727 measured in `pack_group`. `head_chart` (in `upload.rs`) now
reads a `Q8_0` tensor through `pack_q8_0_raw` into the `Q8` carrier (the stored `f16` scale, the
32 int8 codes with their sign bit inverted, `dm = f16(d) | f16(−128·d)`), refuses a `Q8_0` tensor
at any other carrier by name, and keeps the `Q6_K` two-plane face and the float face unchanged.
The stored block is the one face; no dequantization; 0 f32 expansions through a `Q8_0` head.

Branch `item745-errata`, off main `d765804f` (this item's as-stored head, PR 139, merged; under it `d4057b4d`, PR 136's Q5_K carrier). Every receipt names the head and the binary it ran in its first line, and the binary is a COPY: the shared target dir races (a copy of `q8_0_chain_pin` was once another lane's rebuild; its device leg was re-run and only the verified binary's receipt is evidence). `/home/user` is the neutral placeholder for the run's home directory (item 663); "the box" is the 3060 host, "the owner desktop host" the 3090 Ti host. `MANIFEST.sha256` carries each file's sha256.

The two chain files: the UD-Q4_K_M shard 1, sha256 `d37d1909…`, and the GSQ-RCO shard 1, sha256 `d7d93422…` (each receipt's `TOTAL`/`file` line names it; the oracle provenance is `oracle/provenance.txt`).

## The head tensors, measured

| file | tensor | ggml type | dims | `upload_rows` at this head |
|---|---|---|---:|---|
| UD-Q4_K_M shard 1 [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] | `output.weight` (the LM head) | `Q8_0` (8) | [2048, 248320] | **served as stored**, 0 f32 expansions (Q8_0 weights / no KV on this path / gguf rows) [receipt: cpu/chain-pin-ud.out] |
| UD-Q4_K_M shard 1 [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] | `token_embd.weight` (the embedding) | `Q5_K` (13) | [2048, 248320] | REFUSED by name, 0 f32 expansions (Q5_K weights / no KV on this path / gguf rows) [receipt: cpu/chain-pin-ud.out] |
| GSQ-RCO shard 1 [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `output.weight` | `Q5_K` (13) | [2048, 248320] | REFUSED by name, 0 f32 expansions (Q5_K weights / no KV on this path / gguf rows) [receipt: cpu/chain-pin-gsq.out] |
| GSQ-RCO shard 1 [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `token_embd.weight` | `BF16` (30) | [2048, 248320] | the float row face (exact widening), not a quantized re-chart (BF16 weights / no KV on this path / gguf rows) [receipt: cpu/chain-pin-gsq.out] |

So exactly one of the four head tensors is `Q8_0` at this head: the UD file's LM head.

The `Q5_K` pair is refused because `format::quant::block_geom(13)` is `None` (Q5_K weights / no KV on this path / gguf rows), the same refusal `pack_group` makes; the DP4A `Q5_K` carrier is item 728's.

The GSQ embedding is `BF16` - a float tensor, widened exactly to f32 and packed at `Q8` as the chain always has (BF16 weights / no KV on this path / gguf rows): the counting pin reads 1,017,118,720 = 2 x 508,559,360 because the row dequantizer and `dequant_rows` each note it, and a float widening is not a stored block re-charted [receipt: cpu/chain-pin-gsq.out].

## The finding: the head was a second quantization

The item 727 identity probe at this head (`chain-pin-ud.out`, `the_previous_f32_chart_was_a_lossy_rechart_the_as_stored_chart_is_the_stored_face`) over the LM head's 15,892,480 blocks: the previous chart (`dequant_rows` + `pack_proj_f32(Carrier::Q8)`) identical to the stored block on **0** blocks, `d` equal 0, `lo` equal 0, words equal 0, max abs **8.297e-4** and max rel **4.980e-1** per code (Q8_0 weights / no KV on this path / gguf rows) [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/chain-pin-ud.out]. Mechanism as item 727: the chart re-derives `d = (hi − lo)/255` while llama.cpp's `Q8_0` quantizer puts the max-abs code at ±127, so the stored code range is 128..254 and the re-derived scale is below the stored one; every code re-rounds onto the new grid.

The as-stored chart is the stored face on every weight: `d·u + lo` against `d·q` bit for bit, 0 zero-sign differences, over all 508,559,360 weights of the UD head (Q8_0 weights / no KV on this path / gguf rows; 127,139,840 code words + 15,892,480 `dm` words = 572,129,280 B, 1.125 B/w, against the GGUF's 540,344,320 B of stored blocks, 1.0625 B/w) [receipt: cpu/chain-pin-ud.out].

## The oracle: llama.cpp `dequantize_row_q8_0`

`tools/item719-llama-oracle.c` (the `Q8_0` row added by item 727) now takes an optional `--only <name>` filter, so one tensor's aggregates can be pinned; without the flag its output is unchanged. It dlopens the box's `libggml-base.so` (sha256 `6cd815a4…`) built at llama.cpp `af6528e6df5d798f7f1363ec1141699be0f638e2` and scores `dequantize_row_q8_0` over the named tensors (`oracle/ud-output.weight.txt`; the other three head tensors are not `Q8_0` and score 0 blocks). The Rust pin (`the_head_and_embedding_through_upload_rows_are_as_stored_or_refused_by_name`) reproduces every aggregate from the chart face [receipt: cpu/chain-pin-ud.out]:

| tensor (Q8_0 weights / no KV on this path / gguf rows) | blocks | NaN | max abs | Σ bits | ⊕ bits | mixed bits |
|---|---:|---:|---:|---|---|---|
| UD `output.weight` (Q8_0 weights / no KV on this path / gguf rows) [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: oracle/ud-output.weight.txt, cpu/chain-pin-ud.out] | 15,892,480 | 0 | 0.382728577 | 0x0ea2262ff72e6780 | 0x000000003dffef00 | 0x5f3e21ec2bf07d80 |

## The counting pin, extended to the head

`the_head_and_embedding_through_upload_rows_are_as_stored_or_refused_by_name`: for `token_embd.weight` at `head_carrier()` and `output.weight` at `lm` (both `Q8` on this chain), a control first proves the counter is live (4 rows of the UD head through `dequant_rows` read 4 x 2048 = 8192, the old path), then the head chart:

| file (Q8_0/Q5_K/BF16 weights as the row says / no KV on this path / gguf rows) | Q8_0 heads served as stored | refused by name | f32 expansions through a Q8_0 head |
|---|---:|---:|---:|
| UD-Q4_K_M shard 1 [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/chain-pin-ud.out] | 1 (the LM head) | 1 (the `Q5_K` embedding) | 0 |
| GSQ-RCO shard 1 [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/chain-pin-gsq.out] | 0 | 1 (the `Q5_K` LM head) | 0 |

On the GSQ file no head tensor is `Q8_0` (`token_embd` is BF16, `output` is Q5_K), so the head's
`Q8_0` expansion pin has nothing to assert on the real head there: it is stated **NOT APPLICABLE**
and the as-stored path is exercised on the file's first `Q8_0` tensor
(`blk.0.ffn_down_shexp.weight`, 32,768 blocks) through the same `head_chart` - 0 f32 expansions,
every weight equal to the stored face, 686 differing only in a zero's sign (+0 on the affine face
where `d·q` is −0) [receipt: cpu/chain-pin-gsq.out]. On the UD file the pin is real: 1 `Q8_0` head
served as stored, 0 f32 expansions [receipt: cpu/chain-pin-ud.out].

## The chain identity table at the head

`cpu/chain-identity-table-gsq.out` (item 726's `the_directory_by_type_against_both_served_tables` re-run at this head on the GSQ shard, gguf rows): `Q8_0 280 … as stored: q8`; "served as stored by neither table at this head: none"; "re-charted through f32 by the DP4A loader (the expansion path, not as stored): **none**" [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11]. Together with the head pin above (no `Q8_0` tensor re-charted through `upload_rows`, and no other head tensor re-charted as a stored block): **no f32 re-chart anywhere**, `pack_group` and `upload_rows` both. The one float face the chain widens is the GSQ `BF16` embedding, named.

## The device leg

`q8_0_dp4a_row_against_the_cpu_carrier` on blk.0 `ffn_gate_shexp` + `ffn_up_shexp` (1024 rows x 2048) of the UD file, under the item 523 lease (Q8_0 weights / no KV on this path / gguf rows) [receipt: 3060/device-leg-head.out]:

| device | DP4A decode kernel max abs | epilogue bound | rows off the exact value | scalar GEMV max abs | bound |
|---|---:|---:|---:|---:|---:|
| RTX 3060 (driver 580.196.07), the box | 1.3969838619232178e-8 | 6.2236428218093165e-6 | 959 | 1.4204601939127315e-8 | 3.3040142066109723e-4 |
| RTX 3090 Ti | NOT RUN | - | - | NOT RUN | - |

The 3060's digits are item 727's UD 3060 row digit for digit: the head now reads the same stored chart through the same kernel as a `pack_group` projection. The 3090 Ti leg is NOT RUN: that host is not reachable from this session. llvmpipe is NOT RUN.

The errata round's leg goes through `head_chart` itself: `the_head_chart_q8_0_dp4a_row_against_the_cpu_carrier` packs the first 512 rows of the UD `Q8_0` LM head with the function `upload_rows` calls, asserts the chart's exact i128 fold equals the stored block's, and runs the row DP4A decode kernel on the RTX 3060 against that fold [receipt: 3060/device-leg-head-chart.out]:

| device | rows | DP4A max abs | worst epilogue bound |
|---|---:|---:|---:|
| RTX 3060 (driver 580.196.07), the box | 512 | 1.6530975699424744e-8 | 4.644212370175094e-6 |

## Gates (the box, rustc 1.96.0)

At the errata head (main `d765804f` + this branch, rustc 1.96.0, the box): fmt 0; `clippy --workspace --all-features --all-targets --locked -D warnings` 0; `check` 0; the loader tests 5 passed / 0 failed; the workspace unit tests **815 passed / 2 failed / 63 ignored** [receipt: gates/unit.log]; the kv4 tests one process each 7 passed / 1 failed (the known `kv_seed_k4_writes_the_cpu_pack`); check-claims 0; book-check 0 findings [receipts: gates/]. The two unit-test failures are not this change: `gpu::nn::coopmat_gemm::tests::coopmat_spirv_is_the_glsl` (the box's `glslc` is not the pinned compiler) and `session::tests::one_hundred_thousand_cells_load_under_one_second` (a timing test that passes alone under load) [receipt: gates/session-load-alone.log]. The gpu lib suite under the lease (123 passed / 22 failed / 11 ignored, every failure in the known classes: 16 named by `evidence/item717/gates/base/failing-at-head.txt`, 5 `*_spirv_is_the_glsl` byte comparisons of the box's non-pinned `glslc`, `gpu::limb::tests::f64_maps_match_cpu`) was at the previous head [receipt: `3060/hold.out`].

## The leases

RTX 3060, the item 523 bench lock at the lease script's default path, through `tools/item727-lease-run.sh` [receipt: 3060/lease.log]: `flock -w 900` on fd 9, the held inode `15001906` verified equal to the path's current inode and its holder verified in `/proc/locks`, the device name asserted, the binary run with fd 9 closed and a run timeout, 900 s after the latest release by time across every lease log. The holds: 07:22:24Z → 08:00:49Z (38 min 25 s; the gpu lib suite 2290 s serial, the kv4 tests, and the first device leg), the 900 s gap (slept 373 s), 08:15:49Z (0.61 s, the device leg re-run); then in the errata round one attempt was NOT RUN at 14:15:13Z (the foreign holder pid 1774497 released after 651 s, the 900 s gap, then `flock -w 900` timed out against a new holder), and the final hold 16:32:15Z → 16:32:25Z (10 s; the foreign holder pid 2078944 waited out for 3,907 s, the 900 s gap, then the head-chart device leg and the kv4 tests). The first round's first hold ran a `q8_0_chain_pin` copy that the shared target dir had overwritten with another lane's rebuild; it is not evidence, and the leg was re-run under the verified binary `bc913de0…`.

## The receipts

`cpu/` holds the two chain-pin runs and the chain identity table; `oracle/` the llama.cpp `Q8_0` rows and their provenance; `gates/` the contributor gates; `3060/` the lease log, the scripts, the suite and kv4 per-test outputs and the device leg. Each section above cites the file it reads.
