# item 727 kernel receipts

The Q8_0 as-stored carrier on the DP4A decode chain: `pack_group` reads the stored `block_q8_0`
(the `f16` scale, the 32 int8 codes) straight into the `Carrier::Q8` chart (`pack_q8_0_raw`: the
int8 byte with its sign bit inverted as the carrier's unsigned code `u = q + 128`, `dm = f16(d) |
f16(−128·d)<<16`), with no `f32` step, and refuses a group that mixes a `Q8_0` tensor with any other
type by name. Before this item `pack_group` dequantized every `Q8_0` tensor to `f32` and re-charted
the result at `Q8` through `pack_proj_f32`, which re-derives `d = (hi − lo)/255`, rounds `lo` to
`f16` and re-rounds every code: a second quantization, not the stored face.

Head: `02766fb3` (the merge of main `a4754ab8` — PRs 131 and 135 — into this branch; the code
commits are `44eadd45` and `688d8513`). Every receipt names the head and the binaries it ran in its
first line: the CPU legs, lavapipe and the 3060 `device-ud`, `kv4-per-test` and the re-run `gpulib`
holds ran the merged head's binaries (`2953d608…` the chain-pin, `864477ea…` the all-features lib
tests); the 3060 `device-gsq` hold, the first `gpulib` hold and the 3090 Ti holds ran the binaries
built from `688d8513`'s tree (`af55ee20…` / `10ee9809…` on the box, `86ac02b0…` on the 3090 Ti
host) — the merge touches no `Q8_0` code path (`pack_q8_0_raw`, `q8_0_offset_bits`, the
`pack_group` branch and its refusal are byte-identical across the merge). The CPU receipts of the
pre-merge tree are kept under `cpu/pre-merge/` and `lavapipe/pre-merge/`. `MANIFEST.sha256` carries
each file's sha256. `/home/user` is the neutral placeholder for the run's home directory (item 663);
"the box" is the 3060 host, "the owner desktop host" the 3090 Ti host.

The two chain files (`provenance.txt`): the UD-Q4_K_M shard 1, sha256 `d37d1909…`, with 413 `Q8_0`
tensors [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/pin-ud.out]; the GSQ-RCO shard 1, sha256 `d7d93422…`, with 280 [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/pin-gsq.out].

## The finding: the previous chart was not the stored block

`cpu/identity-ud.out`, `cpu/identity-gsq.out` (`the_previous_f32_chart_was_a_lossy_rechart_the_as_stored_chart_is_the_stored_face`):
every `Q8_0` tensor of each file, block by block, the previous chart (`pack_proj_f32(Carrier::Q8)`
over the f32 dequantization) against the as-stored chart and both against the stored face `d·q`.
Every row below is from those two receipts, which name the file sha256 in their `TOTAL` line; the
ladder is Q8_0 weights read as gguf rows, and the error columns are per Q8_0 code value.

| file (gguf rows) | Q8_0 blocks | previous chart identical | `d` equal | `lo` equal | previous chart max abs / max rel per code | previous chart RMSE per code | as-stored face |
|---|---:|---:|---:|---:|---|---:|---|
| UD-Q4_K_M shard 1 [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/identity-ud.out] | 70,623,232 | 0 | 85 | 0 | 1.797e-2 / 0.989 | 2.236e-4 | 0 error, every code |
| GSQ-RCO shard 1 [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/identity-gsq.out] | 14,499,840 | 15,944 | 15,944 | 967,373 | 1.694e-2 / 0.498 | 4.172e-4 | 0 error, every code |

Mechanism: llama.cpp's `Q8_0` quantizer puts the max-abs code at ±127, so a block's code range is
128..254 and never the 255 the chart's `d = (hi − lo)/255` assumes (mean range 218.2 in the UD file
and 207.1 in the GSQ shard; the range 255 appears in 0 and 23,768 blocks) [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/identity-ud.out, cpu/identity-gsq.out]; the re-derived `d` is 0.39–50 % below the stored one and rounds off its `f16`, `lo = d·q_min` rounds, and every code re-rounds onto the new grid. A zero code comes back as up to `d` (max rel 0.989). The as-stored chart's face `d·u + lo` is the stored face `d·q` bit for bit on every code of both files (a zero's sign of zero aside: +0 on the affine face where `q·d` carries the sign of `d`; both are zero).

The classes the lossy path touched in the UD file — every `Q8_0` tensor of it; `cpu/identity-ud.out`
has one line per tensor — Q8_0 weights read as gguf rows [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/identity-ud.out]:

| class | tensors | Q8_0 blocks | identical | previous chart max abs | max rel |
|---|---:|---:|---:|---:|---:|
| `attn_qkv_gate` | 30 | 23,592,960 | 0 | 5.707e-3 | 0.498 |
| `output` (the LM head) | 1 | 15,892,480 | 0 | 8.297e-4 | 0.498 |
| `ssm_out` | 30 | 7,864,320 | 0 | 5.318e-3 | 0.498 |
| `attn_q` | 20 | 5,242,880 | 0 | 3.876e-3 | 0.498 |
| `attn_output` | 10 | 2,621,440 | 0 | 5.066e-3 | 0.498 |
| `hc_attn_up` | 40 | 2,621,440 | 0 | 1.630e-2 | 0.498 |
| `hc_ffn_up` | 40 | 2,621,440 | 0 | 1.797e-2 | 0.498 |
| `hc_attn_down_inject` | 40 | 2,662,400 | 0 | 9.995e-3 | 0.498 |
| `hc_ffn_down_inject` | 40 | 2,662,400 | 0 | 7.263e-3 | 0.498 |
| `ffn_down_shexp` | 40 | 1,310,720 | 0 | 3.258e-3 | 0.498 |
| `ffn_gate_shexp` | 40 | 1,310,720 | 0 | 2.785e-3 | 0.498 |
| `ffn_up_shexp` | 40 | 1,310,720 | 0 | 3.391e-3 | 0.498 |
| `attn_k`, `attn_v` | 20 + 20 | 327,680 each | 0 | 1.862e-3 / 4.440e-3 | 0.498 |
| `ssm_beta_alpha` | 30 | 122,880 | 0 | 1.953e-3 | 0.989 |
| `output_hc_down`, `output_hc_up` | 1 + 1 | 65,536 each | 0 | 7.339e-3 / 5.814e-3 | 0.497 |

The GSQ shard carries seven of these classes (`ffn_{down,gate,up}_shexp`, `hc_*`), identical on
1,427–3,422 blocks each — the blocks whose range is 255 and whose re-derived `d` rounds back [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/identity-gsq.out]. A chain row measured on the old chart carries this re-quantization on every `Q8_0` projection it served; the item 709 / 711 rows name their head.

## The oracle: llama.cpp `dequantize_row_q8_0`

`tools/item719-llama-oracle.c` (the `Q8_0` row added) dlopens the box's `libggml-base.so` built at
llama.cpp `af6528e` and scores `dequantize_row_q8_0` over the synthetic stream and every `Q8_0`
tensor of both files (`oracle/synth-oracle.txt`, `oracle/real-oracle.txt`). The Rust pin
(`q8_0_blocks_agree_with_llama_cpp`, `cpu/oracle-ud.out`, `cpu/oracle-gsq.out`) reproduces every
aggregate — blocks, NaN count, max |w|, the order-independent u64 Σ bits, ⊕ bits and Σ bits·0x9E3779B97F4A7C15 of the f32 bit patterns — on the three inputs, pinned by file sha256; every row names its receipt:

| input | blocks | NaN | max abs | Σ bits | ⊕ bits | mixed bits |
|---|---:|---:|---:|---|---|---|
| synthetic, 65,536 blocks [synthetic] [receipt: oracle/synth-oracle.txt, cpu/oracle-ud.out] | 65,536 | 0 | 65504 | 0x001030a40f5f1700 | 0x0000000035ba1e00 | 0x4a86b1ccf7f0e300 |
| UD-Q4_K_M shard 1, Q8_0 weights as gguf rows [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: oracle/real-oracle.txt, cpu/oracle-ud.out] | 70,623,232 | 0 | 7.90649414 | 0x40ce2dc21bb28780 | 0x00000000c733bb00 | 0x377cc4aa6a471d80 |
| GSQ-RCO shard 1, Q8_0 weights as gguf rows [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: oracle/real-oracle.txt, cpu/oracle-gsq.out] | 14,499,840 | 0 | 7.89453125 | 0x0d47b9563eb29a40 | 0x0000000001d38940 | 0x8e6a6cd7fddda740 |

The synthetic stream (`tools/item727-q8-synth.py`, sha256 in `provenance.txt`) carries every `f16`
scale the pack admits and every `(lane, code)` pair; on it and on both real files the as-stored chart's face is the stored face bit for bit (`pack::q8_0_pack_tests::q8_0_raw_pack_is_the_stored_block_on_the_synthetic_stream`, the identity probe) [synthetic] [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/unit.out, cpu/identity-ud.out, cpu/identity-gsq.out].

## The counting pin

`cpu/pin-ud.out`, `cpu/pin-gsq.out` (`q8_0_through_the_chain_loader_expands_nothing`): a control
first (`dequant_rows` of four rows of the first `Q8_0` tensor counts its codes), then every `Q8_0`
tensor of the file as a one-tensor group and the chain-shaped groups (each layer's `ffn_gate_shexp`
+ `ffn_up_shexp`, the ten Q8_0 attention layers' `attn_q`/`k`/`v`) through `pack_group`: every group
comes out `Carrier::Q8` with an empty `dmf`, `cpu`, `qsub`, `qsup` and `tldm`, and the counter reads
0 after each and at the end.

| file (gguf rows) | tensors | groups | stored Q8_0 weights (the gguf file's own bytes) | carrier (the Q8 chart the kernels read) | f32 expansions |
|---|---:|---:|---:|---:|---:|
| UD-Q4_K_M shard 1 [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/pin-ud.out] | 413 | 463 | 2,690,859,008 B (1.0625 B/w) | 2,849,144,832 B (1.125 B/w: codes + `dm`) | 0 |
| GSQ-RCO shard 1 [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/pin-gsq.out] | 280 | 320 | 582,123,520 B (1.0625 B/w) | 616,366,080 B (1.125 B/w: codes + `dm`) | 0 |

(the weights column of the receipts counts a tensor once per group it is in [receipt: cpu/pin-ud.out, cpu/pin-gsq.out]). The refusals, by name:
a group mixing a `Q8_0` tensor with another type (`[blk.0.ffn_down_shexp.weight, blk.40.ffn_down_exps.weight]`
on the GSQ shard, `[blk.0.hc_attn_down_inject.weight, blk.0.hc_attn_norm.weight]` on the UD file) and
a `k` that is not a whole 32-weight block are refused with the `Q8_0` tensor's name and "served only
as stored" — never re-charted [receipt: cpu/pin-ud.out, cpu/pin-gsq.out].

`cpu/q5k-ud.out`, `cpu/q5k-gsq.out` (`q5_k_through_pack_group_is_refused_not_expanded`): every
`Q5_K` tensor of both files (66 on the UD shard — the routed experts `ffn_down_exps` of 33 layers
and `ffn_gate/up_exps` of 9, one layer's attention and `hc_*` tensors, the `nextn` MTP tensors,
`token_embd.weight`; 24 on the GSQ shard, gguf rows) is refused by `pack_group` as "unknown type":
`block_geom(13)` is `None`, so the f32 branch's `dequant_rows` refuses before reading a byte, 0
f32 expansions [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/q5k-ud.out, cpu/q5k-gsq.out];
the chain serves those tensors on the CPU `chart_native` face (item 726's record; the DP4A carrier is item 728's).

## The chain identity table and the chain pin at the merged head

`cpu/chain-identity-table-gsq.out` (item 726's `the_directory_by_type_against_both_served_tables`
re-run at `02766fb3` on the GSQ shard): `Q8_0 280 … as stored: q8`; `Q5_K 24 … REFUSED: unknown
type`; "served as stored by neither table at this head: none"; "re-charted through f32 by the DP4A
loader (the expansion path, not as stored): none" [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/chain-identity-table-gsq.out].
`cpu/chain-pin-ud.out` (item 676's `iq4_xs_chain_pin` re-run at the same head on the UD shard): the
16 IQ4_XS tensors of layers 0-7 through `pack_group`, 0 f32 expansions, the CPU carrier over 262,144
rows [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/chain-pin-ud.out].

## The device leg

`q8_0_dp4a_row_against_the_cpu_carrier` on blk.0 `ffn_gate_shexp` + `ffn_up_shexp` (1024 rows ×
2048): the chart's affine fold (`d·u + lo`, in i128) equals the stored block's fold exactly; the
serving CPU row (`chart_native`'s fast family) is within 1.86e-9 of the exact fold on both files
[real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/device-cpu-leg-ud.out, cpu/device-cpu-leg-gsq.out];
then the row DP4A decode kernel (`gemv_dp4a_dyn_bytes_sc`, `Carrier::Q8`) and the scalar GEMV
(`gemv_bytes`, `Carrier::Q8`, the `dmf` pair of the same `dm` words) on the device against the
exact fold, within the f32 epilogue bound:

| device | group | DP4A decode kernel max abs | epilogue bound | rows off the exact value | scalar GEMV max abs | bound | receipt |
|---|---|---:|---:|---:|---:|---:|---|
| llvmpipe (LLVM 20.1.2, 256 bits), the box | GSQ blk.0 shexp gate/up [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: lavapipe/device-gsq.out] | 2.1886080503463745e-8 | 6.340262867512991e-6 | 977 | 2.7891815079783555e-8 | 3.302750191643833e-4 | `lavapipe/device-gsq.out` |
| llvmpipe, the box | UD blk.0 shexp gate/up [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: lavapipe/device-ud.out] | 2.1420419216156006e-8 | 6.2236428218093165e-6 | 974 | 2.272918209200725e-8 | 3.3040142066109723e-4 | `lavapipe/device-ud.out` |
| RTX 3060 (driver 580.196.07), the box | GSQ blk.0 shexp gate/up [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: 3060/device-gsq.out] | 1.4435499906539917e-8 | 6.340262867512991e-6 | 970 | 2.671595211722888e-8 | 3.302750191643833e-4 | `3060/device-gsq.out` |
| RTX 3060, the box | UD blk.0 shexp gate/up [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: 3060/device-ud.out] | 1.3969838619232178e-8 | 6.2236428218093165e-6 | 959 | 1.4204601939127315e-8 | 3.3040142066109723e-4 | `3060/device-ud.out` |
| RTX 3090 Ti (driver 550.163.01), the owner desktop host | GSQ blk.0 shexp gate/up [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: 3090ti/device-gsq-shared-lease.out, 3090ti/device-gsq.out] | 1.4435499906539917e-8 | 6.340262867512991e-6 | 970 | 2.671595211722888e-8 | 3.302750191643833e-4 | `3090ti/device-gsq-shared-lease.out` |

The RTX 3060 and the RTX 3090 Ti read the same digits on the GSQ group (both NVIDIA drivers
contract the epilogue's `d·dot·sx + m·xs` into one multiply-add); llvmpipe reads a different max abs
within the same bound (the software ICD does not contract it) — the integer dot is exact on every
device and the bound is a property of the chart and the activation, so "within bound, the same
digits on the two NVIDIA devices, a different rounding on llvmpipe" is the measured statement [receipt: lavapipe/device-gsq.out, 3060/device-gsq.out, 3090ti/device-gsq-shared-lease.out]. The 3090 Ti host carries the GSQ shard, not the UD file. Each device hold ran the kernel leg only: 1 s of device time, the CPU phases of the test 0.15 s on 1024 rows (the whole-file folds are the CPU receipts, run with no device and no lease).

## The other 3060 holds

- The gpu lib suite (`nous_lib_all gpu:: --test-threads 1`, under the lease): 107 passed, 22 failed,
  11 ignored of 140 — at 02:40:58Z (2 min 27 s, the pre-merge binary, the first queue). The re-run at the merged head's
  binary is queued behind a foreign holder at the time of this commit (`3060/gpulib.out` carries
  its wait lines); it is the next commit's receipt if it lands, and the suite receipt above stands
  (the merge changes no file under `gpu/nn`, `gpu/simt`, `gpu/limb` or `gpu/vulkan.rs`). Every failure is in the known classes: 16 in item 717's base list
  (`evidence/item717/gates/base/failing-at-head.txt`), 5 glslc byte comparisons of the box's
  non-pinned compiler and `gpu::limb::tests::f64_maps_match_cpu`, which spawns a bare `glslc` the
  box does not have; no Q8_0 test fails [receipt: 3060/gpulib.out, 3060/gpulib-failures.txt, 3060/gpulib-failures-not-in-717-base.txt, 3060/gpulib.pre-merge-binary.out].
- The kv4 tests, one process each inside one hold (05:34:47Z, 8 s, under the gap): 7 of 8 pass in
  about a second each; `kv_seed_k4_writes_the_cpu_pack` fails on an assertion at
  `kv4_pack_tests.rs:234` in 0.5 s — the failure at head that item 717's base list and item 719's
  gate log name at the same line, on a `gpu/nn` tree byte-identical to main across this branch
  (item 725's hot-fix carries it), not the parallel stall (every test ran alone and none hung) [receipt: 3060/kv4-per-test.out, 3060/kv4-gpu__nn__attn__kv4_pack_tests__kv_seed_k4_writes_the_cpu_pack.out].

## The claim → file map

| claim | receipt |
|---|---|
| the previous f32 chart is the stored block on 0 of 70,623,232 UD blocks and 15,944 of 14,499,840 GSQ blocks; max abs 1.797e-2 / 1.694e-2 per code off the stored face [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `cpu/identity-ud.out`, `cpu/identity-gsq.out` |
| the as-stored chart's face is the stored face `d·q` bit for bit on every code of both files and of the synthetic stream [synthetic] [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `cpu/identity-*.out`, `cpu/unit.out` |
| the stored face's aggregates equal `dequantize_row_q8_0` of `libggml-base.so` at `af6528e` on the synthetic stream and both files [synthetic] [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `oracle/*.txt`, `cpu/oracle-ud.out`, `cpu/oracle-gsq.out` |
| every `Q8_0` tensor of both files through `pack_group` at `Carrier::Q8`, 0 f32 expansions, the mixed group and the ragged `k` refused by name [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `cpu/pin-ud.out`, `cpu/pin-gsq.out` |
| every `Q5_K` tensor of both files is refused by `pack_group` ("unknown type"), 0 f32 expansions [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `cpu/q5k-ud.out`, `cpu/q5k-gsq.out` |
| the chain identity table at the merged head: Q8_0 "as stored: q8", "re-charted through f32 by the DP4A loader: none" [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11]; the item 676 chain pin at the same head, 0 f32 expansions [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] | `cpu/chain-identity-table-gsq.out`, `cpu/chain-pin-ud.out` |
| the DP4A decode kernel and the scalar GEMV within bound of the exact fold on llvmpipe, the 3060 and the 3090 Ti — the same digits on the two NVIDIA devices, a different rounding on llvmpipe [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `lavapipe/*.out`, `3060/device-*.out`, `3090ti/*.out` |
| the offset table `−128·d` for every `f16` (exact to 511.75, refused from 512, the infinities and the NaNs), the short payload, the ragged `k`, the overflow [synthetic] | `cpu/unit.out` (`q8_0_pack_tests`) |
| the gate at the merged head: fmt 0, clippy 0 (`--workspace --all-features --all-targets -D warnings`), check 0, the loader tests 14/0, the new unit tests 5/0, check-claims OK, book-check 0 findings; the gpu lib suite under the lease 107/22/11 with every failure in the known classes; the kv4 per-test hold 7/8 with the known `kv_seed_k4_writes_the_cpu_pack` | `gate/contributor-gate-box.log`, `3060/gpulib*.txt`, `3060/kv4-*.out` |

## The leases

- RTX 3060 (`3060/lease.log`, `tools/item727-lease-run.sh`): `flock -w 900` on fd 9 of the item 523
  bench lock (NOT RUN on timeout), the held fd's inode equal to the path's current inode, the
  holder pid in `/proc/locks`, the device name asserted, the binary run with fd 9 closed inside the
  hold's own run timeout, and 900 s after the latest release by time across every lease log on the
  host before each hold; a foreign holder is polled (not queued on) and the gap kept again after its
  release [receipt: 3060/lease.log]. Every hold's length is in the log: `device-leg-gsq` 1 s
  (22:33:17Z), `gpulib` 2 min 27 s (02:40:58Z), `kv4-per-test` 1 s (02:43:25Z, the defective first
  run below), `device-leg-ud` 1 s (05:19:46Z), `kv4-per-test` 8 s (05:34:47Z); the `gpulib` re-run at the merged
  head waits its turn behind a foreign holder at the time of this commit. Four foreign holders were waited out (pids 3577035, 3621504, 3786184,
  4028231: 871 s, 2384 s, and two whose wait ended at this lane's own ceiling — the first
  `device-leg-ud` wait timed out NOT RUN at 01:46:00Z after 7200 s,
  `3060/device-ud.not-run-1st-attempt.out`). A lease-run process that lives long is a wait, not a
  hold: the log's "lease taken" line is the hold [receipt: 3060/lease.log].
- TWO LEASE DEFECTS OF THIS LANE, on record. (1) The release-line scan of the lease script carried
  a broken interval pattern from its 22:14Z edit (`[0-9]{8}T` against lines that begin with a
  dashed date), so the gap before a hold was computed from nothing and only the foreign-holder path
  kept it: the first `kv4-per-test` hold (02:43:25Z) took the lock 0 s after this lane's own
  `gpulib` release at 02:43:25Z — the 900 s gap rule broken once, by this lane, for a hold that ran
  no test. (2) That hold's per-test list had a sed quoting defect and listed nothing (`rc=0` with
  no test, `3060/kv4-per-test.defective-1st-run.out`). Both are fixed in the committed scripts; the
  kv4 hold re-ran under the gap at 05:34:47Z with every test [receipt: 3060/kv4-per-test.out, 3060/lease.log].
- The first hold queue died after its first hold: a running `sh` reads its script incrementally,
  and the lease script was re-synced over it while it ran; the holds were re-queued from a copy
  outside the tree (`3060/run-3060.sh` is the committed form, `kv4-per-test.sh` the per-test list).
- RTX 3090 Ti (`3090ti/lease.log`): the first hold (22:43:45Z, 1 s) took a per-item lock with no
  gap (the item 719 protocol, before the owner rule of that hour); the second (23:09:36Z, 1 s) the
  host's ONE shared lease `/home/user/gpu.lock` — `flock -w 900`, the inode verified, the binary
  with fd 9 closed, the 900 s gap after the latest release across the host's lease logs — with
  `free -m` read (13,749 MiB available) and no 27B load (the 12,000 MiB gate is for those) [receipt: 3090ti/lease.log, 3090ti/device-gsq-shared-lease.out]. The host had refused its ssh banner for two hours under a load average of 53 before answering.
- lavapipe (`lavapipe/*.out`): the software ICD on the box, no GPU touched, no lease (the item 719
  precedent) [receipt: lavapipe/device-ud.out, lavapipe/device-gsq.out]; every CPU-only run set
  `VK_ICD_FILENAMES` to a nonexistent ICD so the device tests SKIP [receipt: cpu/identity-ud.out, gate/contributor-gate-box.log].

## Notes on the receipts

- The target dir is shared with the other lanes and two trees building the same package with the
  same features write the same artifacts: during this lane's run another lane's build replaced this
  tree's `nous` artifacts between compile and link (the chain-pin binary failed to link three times
  with an unresolved import of this item's own functions, then built) and made `cargo test --lib`
  run the other tree's test binary (0 of this tree's new tests listed, 944 tests instead of 949;
  `cargo check` finished in 0.04 s without checking `nous`). The gate therefore re-touches the
  changed sources, requires `nous` to be checked or compiled in each step's own output, retries
  otherwise, and runs the test binaries copied out of the target dir; the first, clobbered gate
  log is kept as `gate/contributor-gate-box.clobbered-1st-run.log` (a rule for every lane's gate
  on this box) [receipt: gate/contributor-gate-box.clobbered-1st-run.log, cpu/build.out].
- The previous chart's figures are the same arithmetic `pack_proj_f32` still performs for the
  affine types a mode re-charts (`Q4_K` outside `Q4` mode, for one); nothing in this item changes
  that path. `Q5_K` never reaches it on the DP4A table (`block_geom(13)` is `None`).

## What this does not cover

- `upload_rows` (the dense `GpuDecode` chain's embedding and LM head, `nous/src/gpu/decode/upload.rs`)
  still dequantizes a `Q8_0` `token_embd.weight` / `output.weight` to `f32` and re-charts it at
  `Q8` through `pack_proj_f32`: the same law and the same lossy re-chart, outside this item's named
  scope (`pack_group`). The UD file's `output.weight` (`Q8_0` gguf rows, 248,320 × 2048) is served
  as stored through `pack_group` (one of the 413) [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/pin-ud.out], and re-charted through `upload_rows`. A follow-up item.
- `Q5_K` on the DP4A table (refused by `pack_group` today, served on the CPU face: item 726's
  record; the carrier is item 728's — on the critical path, since the UD file's routed experts
  `ffn_down_exps` of 33 layers are `Q5_K`). The serving crate's identity table and chain pin are
  owed at the merge result (item 710). The item 523 rows: this item changes the served face of
  every `Q8_0` projection; a rate measured on the old chart is not this chart's rate, and the
  quality column is where the difference shows.
