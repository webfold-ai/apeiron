# item 724 kernel receipts

Head: `47ec5110` plus the receipts commits on it (branch `yokoszn/item724-iq3` off apeiron main
`ef192fb0`: the carrier commit `b6bf669d`, the evidence commits, and `47ec5110`, which reverts
`c0767e3a` — the `fused::iq_fields` rewrite ceded to item 725 — so that the head's source is
byte-identical to `b6bf669d`'s: `git diff b6bf669d 47ec5110 -- nous/ tools/` is empty; `head.txt`).
Which binaries produced which receipt:
- the 3060 holds at the head's source are the `3060/*-b6bf669d.out` files (`harness`, `offsets`,
  `chain-pin`; binaries in `3060/binaries.sha256`), taken under the lease on the shared card;
- llvmpipe (`lavapipe/*.out`), the 3090 Ti (`3090ti/*.out`) and the 3060's `*-head.out` holds were
  re-run at `1b33d95c`'s binaries (`b6bf669d` + the since-reverted loop shape of `iq_fields`, same
  arithmetic; `3090ti/binaries.sha256`, `3060/binaries-head-1b33d95c.sha256`), same digits — on the
  3060 `harness` and `chain-pin` rc 0, `offsets` NOT RUN (the lease timed out under another lane's
  hold, the reading in `3060/lease.log`);
- `gate/gpu-suite-3060.log` ran the lib test binary of the `b6bf669d` tree.
The earlier 3060 files (`harness.out`, `chain-pin.out`, the `*-aborted`, `*-notrun`, `*-killed`
files) are the holds this lane made before those, kept because the lease notes below cite them.
Every device receipt names the head its binary was built at in its first line; `MANIFEST.sha256`
carries each file's sha256. `/home/user` is the neutral placeholder for the run's home directory
(item 663); the box and the 3090 Ti host are named by role, not by host name.

The staged streams are not committed. Their sha256 is in `provenance.txt` and `oracle/synth.txt`
[receipt: provenance.txt, oracle/synth.txt]:

| stream | bytes | sha256 |
|---|---:|---|
| the main GSQ-RCO shard (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at revision `38e9fe26`, split 1 of 2) [split d7d93422] | 13,386,391,840 | `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11` |
| IQ3_XXS synthetic (65,536 blocks) [synthetic] | 6,422,528 | `22fc4981d3bdf16448cf4e6bee4c224190b6edb21c9536125aedd8ed773461c7` |
| IQ3_S synthetic [synthetic] | 7,208,960 | `5e783adc97408e91b110a27c4916f9ba63c7a8135ae6f05bb0acdcb143f0c195` |
| IQ1_M synthetic [synthetic] | 3,670,016 | `020741f28197a60ae7ff51724849bb541f4649b88e9e82d6024b789059e6d7fc` |

The synthetic streams are the LCG code stream of `tools/item719-iq-synth.py` (extended for the
three types) over every lattice index, sign pattern and scale code (coverage asserted by the
script) with nine finite `f16` `d` values; `IQ1_M` carries its scale in the high nibbles of its
odd `scales` bytes, as `dequantize_row_iq1_m` assembles it. The extended script reproduces the
four item 719 streams byte for byte. The shard is the same bytes item 719 scored (its sha256 is
re-read here: `oracle/provenance.txt`).

## The type ids, from the header

`ggml.h` at `af6528e` (sha256 `36c1c93e440db4efd9f045685e5e15a074ce89ef7a07b7231cddc89b7107e156`)
[receipt: oracle/provenance.txt]: `IQ3_XXS = 18`, `IQ1_S = 19`, `IQ4_NL = 20`, `IQ3_S = 21`,
`IQ2_S = 22`, `IQ4_XS = 23`, `I8 = 24`, `I16 = 25`, `I32 = 26`, `I64 = 27`, `F64 = 28`,
`IQ1_M = 29`. The item's sentence had `IQ3_S = 18, IQ3_XXS = 21, IQ1_M = 20`; the header is as
above, and `tools/item719-gguf-dir.py`'s table (which mislabelled ids 24-29) is corrected to it.
`ggml-common.h` (sha256 `33667042…`, unchanged from item 719, so the generator's pin stands):
`block_iq3_xxs` = `f16 d` + `qs[96]` (98 B), `block_iq3_s` = `f16 d` + `qs[64]` + `qh[8]` +
`signs[32]` + `scales[4]` (110 B), `block_iq1_m` = `qs[32]` + `qh[8]` as `uint16` + `scales[8]`
(56 B, no `d` field). `IQ1_M` indexes `iq1s_grid` with `IQ1M_DELTA` (`dequantize_row_iq1_m` reads
`IQ1S_DELTA`, the same `0.125f`); it has no table of its own. The IQ3 grids are `uint32_t` tables
of FOUR lanes (`iq3xxs_grid` 256 entries over `{4, 12, 20, 28, 36, 44, 52, 62}`, `iq3s_grid` 512
over `{1, 3, …, 15}`), so an 8-weight group reads two entries; `KSIGNS_IQ2XS` is `IQ3_XXS`'s sign
table and `IQ3_S` stores raw sign bytes.

## The whole-file fact

The shard's directory by type (`oracle/directory.txt`, `tools/item719-gguf-dir.py` on the real
shard, split 1 of 2 [split d7d93422]), 911 tensors, against the served table
(`Carrier::lattice_of_ggml_type`, the table the chain's `REFUSED_AS_STORED` derivation reads, and
`format::quant::block_geom` for the affine types):

| type | id | tensors | blocks | served as stored by |
|---|---:|---:|---:|---|
| IQ2_XXS | 16 | 33 | 34,603,008 | `Carrier::IQ2_XXS` (item 719) |
| IQ3_S | 21 | 30 | 31,457,280 | `Carrier::IQ3_S` (this item) |
| IQ2_XS | 17 | 28 | 29,360,128 | `Carrier::IQ2_XS` (item 719) |
| IQ2_S | 22 | 15 | 15,728,640 | `Carrier::IQ2_S` (item 719) |
| IQ1_M | 29 | 6 | 6,291,456 | `Carrier::IQ1_M` (this item) |
| IQ1_S | 19 | 6 | 6,291,456 | `Carrier::IQ1_S` (item 719) |
| IQ3_XXS | 18 | 2 | 2,097,152 | `Carrier::IQ3_XXS` (this item) |
| IQ4_XS | 23 | 36 | 2,555,904 | `Carrier::IQ4_XS` (item 676) |
| Q4_K | 12 | 36 | 4,362,496 | `pack_group`'s Q4 branch; `dequant_row_fixed` |
| Q6_K | 14 | 2 | 65,536 | `pack_group`'s Q6 branch; `dequant_row_fixed` |
| F32 | 0 | 335 | 92,999,872 | native |
| Q8_0 | 8 | 280 | 492,994,560 | `dequant_row_fixed` (the chart's Q8 carrier) |
| BF16 | 30 | 78 | 1,146,159,104 | `dequant_row_fixed` |
| Q5_K | 13 | 24 | 3,264,512 | `chart_native::row_dot_native` / `row_dot_fast` (`chart::kcols_q5`) on the CPU; no geometry in `format::quant`, so no GPU carrier in `pack_group`'s table — not a lattice type; outside this item |

Every LATTICE type the shard carries is served as stored after this item: the seven IQ carriers
plus `IQ4_XS`/`IQ4_NL`, nine rows in `lattice_of_ggml_type`. The directory's other types are the
affine and native ones the chain already handles by its own table. `Q5_K` (24 tensors: the
`ssm_out`, `attn_qkv_gate`, `attn_q`, `attn_output` and `output` projections) is served on the CPU
by `chart_native::row_dot_native` / `row_dot_fast` (`chart::kcols_q5::q8act_q5_k_row_fast`); it has
no geometry in `format::quant` (`block_geom(13)` is `None`), so no GPU carrier in `pack_group`'s
table, and it is not a lattice type: named here so the chain's re-derivation reads both tables
(the DP4A pack table and the `chart_native` served table) for what each serves.

## The oracle

`tools/item719-llama-oracle.c` (extended with the three types) dlopens the box's
`libggml-base.so` (built at llama.cpp `af6528e`, sha256 in `oracle/provenance.txt`) and runs
llama.cpp's own dequantizers over the three synthetic streams (`oracle/synth-oracle.txt`) and over
every tensor of the three types in the shard (`oracle/real-oracle.txt`: 39,745,888 real blocks,
like-for-like on one split [split d7d93422]). The CPU carrier (`format::quant`'s group view, in
llama.cpp's operation order) reproduces every aggregate — the order-independent u64 sum, xor and
mix of the f32 bit patterns, the NaN count and max |w| — on all six inputs
(`format::quant::tests::iq3_iq1m_blocks_agree_with_llama_cpp`, with the four item 719 types
re-scored beside them) [receipt: cpu/pin.out]:

| type | stream | blocks | max |w| | Σ bits | ⊕ bits | mix |
|---|---|---:|---:|---|---|---|
| IQ3_XXS | synth | 65,536 | 31,474,672 | `0081cb4c3c26af50` | `000000000ca93a80` | `4a00af5b09372190` |
| IQ3_XXS | real (2 tensors) | 2,097,152 | 1.24020576 | `0f8e8ca4a532af08` | `000000000604a238` | `897073c9aa403ba8` |
| IQ3_S | synth | 65,536 | 30,459,360 | `0081cec89a8be9f0` | `00000000887b67d0` | `68b5b540222a70b0` |
| IQ3_S | real (30 tensors) | 31,457,280 | 2.11572647 | `e962bad13a603b10` | `0000000078e118d0` | `ffec871e69209850` |
| IQ1_M | synth | 65,536 | 1,105,380 | `007fabc2095901c0` | `000000000e8a8380` | `7dcaf2caa2a624c0` |
| IQ1_M | real (6 tensors) | 6,291,456 | 1.48727417 | `2e9d1b578e474900` | `0000000082b10b00` | `750ae5eb4d34fd00` |

The carrier identity (`format::quant::tests::iq_lattice_times_slope_is_the_oracle`, all seven
types): the kernel form `d·(2·sub + 1)/2^slope_shift·lattice` is bit-identical lane by lane to the
llama.cpp-order oracle on random blocks with `d` normal, subnormal, negative and maximal, and the
Q32.32 slopes are whole. `slope_shift` is 3 for the IQ2/IQ1 carriers, 2 for `IQ3_XXS`
(`d·(0.5 + ls)·0.5`), 0 for `IQ3_S` (`d·(1 + 2·sc)`): one table, `format::quant::iq_slope_shift`,
read by the CPU row and both kernels.

## The claim → file map

| PR-body claim | receipt |
|---|---|
| the CPU face is bit-identical to llama.cpp's `dequantize_row_iq3_xxs` / `_iq3_s` / `_iq1_m` on every synthetic block (3 × 65,536) [synthetic] and on the real GSQ-RCO tensors (IQ3_XXS 2 tensors / 2,097,152 blocks, IQ3_S 30 / 31,457,280, IQ1_M 6 / 6,291,456), like-for-like on one split [split d7d93422] | `oracle/*.txt`, `cpu/pin.out` |
| the row DP4A decode kernel vs the CPU carrier on real rows (512 rows per type: IQ3_XXS `blk.26.ffn_down_exps` k=512, IQ3_S `blk.3.ffn_down_exps` k=512, IQ1_M `blk.0.ffn_gate_exps` k=2048), like-for-like on one split [split d7d93422]: max abs 4.889443516731262e-9 / 3.259629011154175e-9 / 1.1874362826347351e-8 against epilogue bounds 6.705971983267389e-8 / 6.709348820965744e-8 / 4.927708703306166e-7 — the same digits on llvmpipe, the RTX 3060 and the RTX 3090 Ti | `3060/harness-b6bf669d.out` (and `harness-head.out`), `3090ti/harness.out`, `lavapipe/harness.out` |
| the scalar GEMV vs the exact f64 fold on the same real rows within `Σ|w·x|·k·eps32` on every device, like-for-like on one split [split d7d93422] | the same files |
| the synthetic rows (512 rows × k = 2048): DP4A and scalar within the epilogue bounds on llvmpipe [synthetic] | `lavapipe/harness-synth.out` |
| the counting pin: the 38 IQ3_XXS / IQ3_S / IQ1_M tensors through the chain loader's `pack_group`, 0 f32 expansions at every stage; the gguf file's own rows store 0.3828 / 0.4297 / 0.2188 B/w (weight format IQ3_XXS / IQ3_S / IQ1_M as stored, gguf rows) and the lattice chart the kernels read carries 0.5000 / 0.5000 / 0.3750 B/w (3 words + dm per 32-block for the IQ3 charts, 2 + dm for `IQ1_M`) [receipt: 3060/chain-pin-b6bf669d.out]; the DP4A kernel over 262,144 rows per type within the epilogue bound (max abs 1.0011717677116394e-8 / 4.0279701352119446e-8 / 3.282912075519562e-8 against worst bounds 1.34e-7 / 8.17e-7 / 9.80e-7), the same digits on llvmpipe, the 3060 and the 3090 Ti, like-for-like on one split [split d7d93422] | `3060/chain-pin-b6bf669d.out` (and `chain-pin-head.out`), `3090ti/chain-pin.out`, `lavapipe/chain-pin.out` |
| the item 714 dynamic-offset entry: zero-offset identity bit for bit on both kernels, a row chunk through offsets equal to the copied chunk, DP4A = the CPU carrier (rel 0) [synthetic] | `3060/offsets-b6bf669d.out`, `3090ti/offsets.out`, `lavapipe/offsets.out` |
| GitHub CI on the PR at the head: clippy, fmt, DCO, claims, tree pass; the Test Suite job 859 passed / 13 failed — the 13 are main's own 13 by name at `ef192fb0` (run 50647501862: 857 passed, the same 13: the glslc-absent `*_spirv_is_the_glsl` byte checks and the train tests that spawn glslc), this PR adding two passes; the Proof job fails as main's does (`iq_fields`, owed via item 725) [receipt: the PR's checks]. On the box: fmt, clippy (0.1.96), check, check-claims, book-check; the loader tests including `table_records_iq3_iq1m_as_stored` and the kv4 suite: 22 passed, 0 failed (`kv_seed_k4_writes_the_cpu_pack`, in the item 717 base list, passes at this head); the engine + format suites 522 passed, 0 failed, 58 ignored [receipt: gate/contributor-gate-box.log]; the gpu lib suite on the 3060 under the lease (`--test-threads 1`): 102 passed, 22 failed, 11 ignored — the 22 are item 719's 22 by name (7 in the item 717 base list, 15 glslc-absent byte checks and `f64_maps_match_cpu`, which spawns glslc); no IQ3 / IQ1_M test fails [receipt: gate/gpu-suite-3060.log] | `gate/` |
| the 22 IQ modules (7 carriers × scalar, DP4A dense, DP4A MoE + the two IQ4 scalar) valid under spirv-val v2025.3 (vulkan1.1) [receipt: gate/spirv-val.txt] | `gate/spirv-val.txt` |

## The leases

- RTX 3060 (`3060/lease.log`, `tools/item719-lease-run.sh` with `ITEM719_LOG` on this item's
  log): `flock -w 1800` on fd 9 of the item 523 bench lock, the held fd's inode equal to the
  path's current inode, the holder pid found in `/proc/locks`, the device asserted
  (`APEIRON_EXPECT_DEVICE`), one binary per hold, 900 s between holds.
- RTX 3090 Ti (`3090ti/lease.log`): a per-run `flock` on the host's own lock file
  (`item724-gpu.lock`), no gap rule; `nvidia-smi` read before each hold; the device asserted.
  The final holds ran as correctness runs while the device read 33–45 % utilisation and about
  380 MiB in use (a household process): a timed result under that load is not evidence and none is
  claimed; the digits are the deterministic ones the other two devices print. The first harness
  hold of the preliminary run (17:24:19Z–17:31:56Z, 913 MiB in use at the lease, host load average
  28) stalled for 7.5 min and ended in `vkAllocateMemory` -2 (`3090ti/harness-prelim.out` was
  lost to a later sync before it was copied; this note and the lane's record carry it); its repeat
  on the idle device ran in 1 s with the same digits as the final hold.
- llvmpipe (`lavapipe/`): CPU-only (`VK_ICD_FILENAMES=VK_DRIVER_FILES=lvp_icd.json`, `DEC_PDL=0`),
  the device asserted `llvmpipe`; not a hold on the 3060's lock (the item 719 form).

**Five lease-rule faults of this lane are on record** (`3060/lease-aborted-1.log`,
`3060/lease.log`, `3060/offsets-notrun-1.out`):
1. The first hold (17:11:31Z, the harness with an empty `VK_DRIVER_FILES`, `vkCreateInstance`
   failed before any kernel ran, rc 101) followed a foreign lane's release (17:06:41Z, the item
   720 log) by 290 s, not 900 s: the lock was free and this lane's log held no release of its own,
   and the foreign release was only read afterwards.
2. That hold was stopped by its recorded pid and the lease log renamed; the relaunched script then
   read no release in the (new) log and took the harness hold at 17:12:04Z, 34 s after this lane's
   own 17:11:31Z release. The digits of that hold are kept (`3060/harness.out`) and the hold was
   repeated under a clean gap (`3060/harness-b6bf669d.out`, fault 4), same digits. Every later hold waited
   the 900 s gap after the previous release in the log, including the chain-pin hold at 17:27:06Z.
3. The offsets hold of the first script did not run: its `timeout 900` was consumed by the gap
   sleep inside the lease script (`3060/offsets-notrun-1.out`, rc 124, no binary executed); it was
   re-run with the gap outside the timeout (`3060/offsets-b6bf669d.out`).
4. The harness hold of the final script was killed by its own `timeout 2400` while the lease
   script waited, inside the gap, for a foreign holder that then took 8.5 min to release
   (`3060/harness-gap-killed-2.out`, rc 124, the binary started and was terminated); a second
   attempt through the lease script waited 26 min while another lane's holds ran back to back (the
   script's foreign-release gap never found the lock free) and was stopped by its recorded pid. The
   hold was then taken through the task's own protocol — `exec 9>>`, the held fd's inode verified
   against the lock's current inode, `flock -w 900`, the binary with fd 9 closed, `flock -u`,
   this lane's own last release more than 900 s earlier (`3060/lease.log`, 20:19:31Z) — the
   reading is in the log; `3060/harness-b6bf669d.out` is that hold, the same digits as
   `3060/harness.out`.
5. The launcher of the `1b33d95c` holds slept on a mis-signed gap (2706 s) and was stopped by its
   recorded pid before any hold; the lease log carries the note. Those holds then ran through the
   same task protocol with this lane's 900 s gap after each of its own releases (`3060/lease.log`,
   after 20:52Z): `offsets` NOT RUN (`flock -w 900` timed out at 21:07:36Z under another lane's
   hold, the reading in the log; the `b6bf669d` offsets hold at the same source stands), `harness`
   at 21:10:16Z and `chain-pin` at 21:25:17Z, rc 0, the same digits (`3060/*-head.out`).

The 3060 was shared with the item 720 and 723 lanes throughout: the lease log records a foreign
holder waited out inside the offsets gap (17:57:27Z, released 17:58:48Z, the gap kept), another
before the chain-pin hold (18:22:27Z), and the back-to-back holds above. One hold per binary; every
hold's device line reads `RTX 3060, 580.196.07`; at most 1 MiB VRAM at the end of each hold.

## Notes on the receipts

- Found and fixed on the way, each caught by `spirv-val` or the one-hot probe: the IQ3 chart's
  `A`/`B` words were the sub-block's entries 0-3 / 4-7 instead of the groups' first / second
  entries; the IQ3_S ninth index bit was ORed at bit 0 after a `>> 8` (it stays at bit 8); the
  scalar GEMV shifted `qh` by `e` instead of `8 − e` for that bit; the IQ1_M per-group delta sign
  reached the scalar's `1 − 2·cond` as `8` (the bit's mask) instead of `1`; three SSA ids were
  defined twice (the IQ3 `C` index, the IQ3_XXS scale word's index, the scalar's entry index).
- The DP4A kernel's numbers are the same digits on llvmpipe and on both NVIDIA devices: the
  integer dot is exact and the f32 epilogue is one deterministic expression per block. The scalar
  GEMV's differ in the last digits between devices (fma contraction).
- The decode-shape timings in the harness outputs are a per-dispatch microbench on the device,
  not a rate claim: a token's rate is the product's split (AGENTS.md § The dominant term), and the
  five-prompt harness row is item 523's, not this item's.
- The box's disk stayed between 8.5 and 13 GB free against the 8,000 MB floor through the run; the
  shared target directory was reused, not rebuilt.

## What this does not cover

- The serving crate's identity table and its chain pin are owed at the merge result (item 710):
  the three types move from REFUSED to SERVED here, and the serving crate's table reads the served
  set. `Q5_K` (24 tensors of the shard) is not a lattice type and has no GPU carrier; its CPU face
  is `chart_native`'s (item 726's probe), not this item's.
- The committed extraction (`proof/ApeironWord.lean`) is not regenerated: the Proof job's
  extraction step is red on main since `ef192fb0` on item 719's `fused::iq_fields` (Aeneas: early
  returns inside loops), and the pinned Aeneas/Charon/Lean are not reachable from this session. By
  the coordinator's deconfliction item 725 owns the `iq_fields` rewrite and the regeneration on
  main (this lane's rewrite, `c0767e3a`, is reverted in `47ec5110`); the extraction is owed at the
  maintainer gate via item 725, and this branch rebases on main once 725 merges. The Lean axiom
  audit the job runs after the comparison is red on main since `16c65413`
  (`Map/Selected.lean:446`).
- The cooperative-matrix batch form for the three carriers is not landed (the item 719 projection
  stands: the per-group fold runs once per k-tile per n-tile in a batch form; `IQ1_M` carries two
  scale codes per block, so an int8 tile wider than 16 lanes folds the slopes after the tile).
- The item 523 GSQ-RCO row (the five-prompt harness, the rate on both cards) is the owner's
  measurement; this item lands the last carriers it serves.
