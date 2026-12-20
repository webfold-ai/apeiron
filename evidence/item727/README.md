# item 727 kernel receipts

The Q8_0 as-stored carrier on the DP4A decode chain: `pack_group` reads the stored `block_q8_0`
(the `f16` scale, the 32 int8 codes) straight into the `Carrier::Q8` chart (`pack_q8_0_raw`: the
int8 byte with its sign bit inverted as the carrier's unsigned code `u = q + 128`, `dm = f16(d) |
f16(−128·d)<<16`), with no `f32` step, and refuses a group that mixes a `Q8_0` tensor with any other
type by name. Before this item `pack_group` dequantized every `Q8_0` tensor to `f32` and re-charted
the result at `Q8` through `pack_proj_f32`, which re-derives `d = (hi − lo)/255`, rounds `lo` to
`f16` and re-rounds every code: a second quantization, not the stored face.

Head: `HEAD_PLACEHOLDER` (every receipt names the head its binary was built at in its first line;
`MANIFEST.sha256` carries each file's sha256). `/home/user` is the neutral placeholder for the run's
home directory (item 663); "the box" is the 3060 host.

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

## The device leg

`q8_0_dp4a_row_against_the_cpu_carrier` on blk.0 `ffn_gate_shexp` + `ffn_up_shexp` (1024 rows ×
2048): the chart's affine fold (`d·u + lo`, in i128) equals the stored block's fold exactly; the
serving CPU row (`chart_native`'s fast family) is within 1.86e-9 of the exact fold on both files
[real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/device-cpu-leg-ud.out, cpu/device-cpu-leg-gsq.out];
then the row DP4A decode kernel (`gemv_dp4a_dyn_bytes_sc`, `Carrier::Q8`) and the scalar GEMV
(`gemv_bytes`, `Carrier::Q8`, the `dmf` pair of the same `dm` words) on the device against the
exact fold, within the f32 epilogue bound:

DEVICE_LEG_TABLE

## The claim → file map

| claim | receipt |
|---|---|
| the previous f32 chart is the stored block on 0 of 70,623,232 UD blocks and 15,944 of 14,499,840 GSQ blocks; max abs 1.797e-2 / 1.694e-2 per code off the stored face [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `cpu/identity-ud.out`, `cpu/identity-gsq.out` |
| the as-stored chart's face is the stored face `d·q` bit for bit on every code of both files and of the synthetic stream [synthetic] [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `cpu/identity-*.out`, `cpu/unit.out` |
| the stored face's aggregates equal `dequantize_row_q8_0` of `libggml-base.so` at `af6528e` on the synthetic stream and both files [synthetic] [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `oracle/*.txt`, `cpu/oracle-ud.out`, `cpu/oracle-gsq.out` |
| every `Q5_K` tensor of both files is refused by `pack_group` ("unknown type": `block_geom(13)` is `None`), 0 f32 expansions [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `cpu/q5k-ud.out`, `cpu/q5k-gsq.out` |
| every `Q8_0` tensor of both files through `pack_group` at `Carrier::Q8`, 0 f32 expansions, the mixed group and the ragged `k` refused by name [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `cpu/pin-ud.out`, `cpu/pin-gsq.out` |
| the DP4A decode kernel and the scalar GEMV within bound of the exact fold on llvmpipe, the 3060 and the 3090 Ti [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `lavapipe/*.out`, `3060/*.out`, `3090ti/*.out` |
| the offset table `−128·d` for every `f16` (exact to 511.75, refused from 512, the infinities and the NaNs), the short payload, the ragged `k`, the overflow [synthetic] | `cpu/unit.out` (`q8_0_pack_tests`) |
| fmt 0, clippy 0 (`--workspace --all-features --all-targets -D warnings`), check, the loader tests 13/0, the new unit tests 5/0, check-claims, book-check; the kv4 per-test holds and the gpu lib suite under the lease | `gate/contributor-gate-box.log`, `3060/*.out` |

## The leases

- RTX 3060 (`3060/lease.log`, `tools/item727-lease-run.sh`): `flock -w 900` on fd 9 of the item 523
  bench lock (NOT RUN on timeout), the held fd's inode equal to the path's current inode, the
  holder pid in `/proc/locks`, the device name asserted, one binary per hold with fd 9 closed, and
  900 s after the latest release by time across every lease log on the host before each hold (a
  foreign holder waited out and the gap kept again) [receipt: 3060/lease.log].
- RTX 3090 Ti (`3090ti/lease.log`): a per-run `flock` on the host's own lock file, no gap rule
  (the item 719 protocol) [receipt: 3090ti/lease.log].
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
  log is kept as `gate/contributor-gate-box.clobbered-1st-run.log` [receipt: gate/contributor-gate-box.clobbered-1st-run.log, cpu/build.out].
- The previous chart's figures are the same arithmetic `pack_proj_f32` still performs for the
  affine types a mode re-charts (`Q4_K` outside `Q4` mode, a `Q5_K` group today); nothing in this
  item changes that path. `Q5_K` never reaches it on the DP4A table (`block_geom(13)` is `None`).

## What this does not cover

- `upload_rows` (the dense `GpuDecode` chain's embedding and LM head, `nous/src/gpu/decode/upload.rs`)
  still dequantizes a `Q8_0` `token_embd.weight` / `output.weight` to `f32` and re-charts it at
  `Q8` through `pack_proj_f32`: the same law and the same lossy re-chart, outside this item's named
  scope (`pack_group`). The UD file's `output.weight` (`Q8_0` gguf rows, 248,320 × 2048) is served
  as stored through `pack_group` (one of the 413) [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [receipt: cpu/pin-ud.out], and re-charted through `upload_rows`. A follow-up item.
- The whole-file fact on the DP4A table at this head: `Q8_0` joins `Q4_K`, `Q6_K`, `IQ4_XS`,
  `IQ4_NL`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S` as served as stored by `pack_group`. `Q5_K`
  (66 UD tensors as gguf rows: the routed experts `ffn_down_exps` of 33 layers and
  `ffn_gate/up_exps` of 9, one layer's attention and `hc_*` tensors, the `nextn` MTP tensors,
  `token_embd.weight`; 24 on the GSQ shard) is refused by `pack_group` — `block_geom(13)` is
  `None`, so the f32 branch's `dequant_rows` refuses the tensor as "unknown type" before reading a
  byte, 0 f32 expansions (`q5_k_through_pack_group_is_refused_not_expanded`) [real d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433] [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] [receipt: cpu/q5k-ud.out, cpu/q5k-gsq.out]; the chain serves those tensors on the CPU `chart_native` face (item 726's record; the DP4A carrier is item 728's). The `F32`/`BF16`/`F16` row faces are read as stored on the CPU table and charted at `Q8` on the DP4A one, as before.
- The serving crate's identity table and its chain pin are owed at the merge result (item 710).
- The item 523 rows: this item changes the served face of every `Q8_0` projection (the stored one,
  against the re-quantized one); a rate measured on the old chart is not this chart's rate, and the
  quality column is where the difference shows.
