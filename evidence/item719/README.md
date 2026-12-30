# item 719 kernel receipts

Head: `d4c4cd10` (branch `yokoszn/item719-iq2-iq1`: the CPU half `3d3e0e26`, the device half `3c92f320`,
the test and gate fix `ff16575f`, the merge of main `16c65413`). The device receipts name the head
their binary was built at: `3c92f320` for the first holds, `d4c4cd10` for the post-merge re-check on
the 3090 Ti (`3090ti/*-merged.out`), the same digits. Every receipt names the head it ran at in its first line; `MANIFEST.sha256` carries
each file's sha256. `/home/user` is the neutral placeholder for the run's home directory (item 663).

The staged streams are not committed. Their sha256 is in `provenance.txt` [receipt: provenance.txt]:

| stream | bytes | sha256 |
|---|---:|---|
| the main GSQ-RCO shard (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at revision `38e9fe26`, split 1 of 2) [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | 13,386,391,840 | `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11` |
| IQ2_XXS synthetic (65,536 blocks) [synthetic] | 4,325,376 | `137c5ada6e36f05f3758434a3743031dd1eca87f0a243b707ecb1ad96513a89d` |
| IQ2_XS synthetic [synthetic] | 4,849,664 | `11efb891dfe600eb72c01ff444b427ce5992cf51c982ea05aafe7a73d304e39c` |
| IQ2_S synthetic [synthetic] | 5,373,952 | `682a78a5abec9302753c518e7d6da943d4b63efdccaa2bda4ac1ae760c64adde` |
| IQ1_S synthetic [synthetic] | 3,276,800 | `aaf5951c34b2e70713cffccc3f6b6db3846d109126906803a254efd09685a76b` |

The synthetic streams are the LCG code stream of `tools/item719-iq-synth.py` over every lattice index
and scale code (coverage asserted by the generator) with nine finite f16 `d` values including the
subnormal, the largest finite and negatives; they are deterministic and were regenerated on the box
with the same sha256 [receipt: provenance.txt]. The same shard bytes were downloaded twice (the box
and the 3090 Ti host) and hash equal [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11].

## The oracle

`tools/item719-llama-oracle.c` dlopens the box's `libggml-base.so` (built at llama.cpp `af6528e`,
sha256 in `provenance.txt`) and runs llama.cpp's own dequantizers for the four types over the four
streams and over every tensor of the four types in the shard (`oracle/synth-oracle.txt`,
`oracle/real-oracle.txt`: 85,983,232 real blocks) [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11].
The CPU carrier (`format::quant`'s group view, in llama.cpp's operation order) reproduces every
aggregate — the order-independent u64 sum, xor and mix of the f32 bit patterns, the NaN count and
max |w| — on all eight inputs (`format::quant::tests::iq2_iq1_blocks_agree_with_llama_cpp`)
[receipt: cpu/pin.out].

## The claim → file map

| PR-body claim | receipt |
|---|---|
| the CPU face is bit-identical to llama.cpp's dequantizers on every synthetic block (4 × 65,536) [synthetic] and on the real GSQ-RCO tensors (IQ2_XXS 33 tensors / 34,603,008 blocks, IQ2_XS 28 / 29,360,128, IQ2_S 15 / 15,728,640, IQ1_S 6 / 6,291,456) [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | `oracle/*.txt`, `cpu/pin.out` |
| the row DP4A decode kernel vs the CPU carrier on real rows (512 rows): IQ2_XXS max abs 3.026798367500305e-9 (bound 6.17e-8), IQ2_XS 3.725290298461914e-9 (6.33e-8), IQ2_S 5.587935447692871e-9 (9.79e-8), IQ1_S 1.5599653124809265e-8 (5.70e-7) [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] — the same digits on llvmpipe, the RTX 3060 and the RTX 3090 Ti | `3060/harness.out`, `3090ti/harness.out`, `lavapipe/harness.out` |
| the scalar GEMV vs the exact f64 fold on the same real rows within `Σ|w·x|·k·eps32`: 5.25e-9, 5.70e-9, 5.32e-9, 1.51e-8 on both devices [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11] | the same three files |
| the synthetic rows (256 or 512 rows × k = 2048): DP4A max rel 1.3e-6 … 5.7e-6, scalar 8.7e-6 … 2.0e-5 [synthetic] | `3090ti/harness-synth.out`, `lavapipe/harness-synth.out` |
| the counting pin: the 82 IQ2/IQ1 tensors through the chain loader's `pack_group`, 0 f32 expansions at every stage; stored 0.2578 / 0.2891 / 0.3203 / 0.1953 B/w, carrier 0.3750 / 0.3750 / 0.3750 / 0.2500 B/w [real d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11]; the DP4A kernel over 262,144 rows × 2048 per type within the epilogue bound (max abs 4.0e-8 … 3.6e-8 against 8.5e-7 … 7.9e-7) [synthetic], bit-identical on llvmpipe and the 3090 Ti | `3090ti/chain-pin.out`, `lavapipe/chain-pin.out`, `3060/chain-pin.out` |
| the item 714 dynamic-offset entry: zero-offset identity bit for bit on both kernels, a row chunk through offsets equal to the copied chunk; DP4A = the Q8 carrier (rel 0), scalar within 8.5e-6 … 4.7e-5 of the exact fold [synthetic] | `3090ti/offsets.out`, `lavapipe/offsets.out`, `3060/offsets.out` |
| fmt, clippy (0.1.96, the box), check, check-claims, book-check; the kv4 suite 5/6 with `kv_seed_k4_writes_the_cpu_pack` failing at head (named in `evidence/item717/gates/base/failing-at-head.txt`); the loader tests including `table_records_iq2_iq1_as_stored`; the gpu lib suite on the 3060 under the lease: 100 passed, 22 failed, 11 ignored of the `gpu::` filter — the 14 glslc byte comparisons AGENTS.md documents for the box's non-pinned compiler, 7 device tests in 717's base list, and `gpu::limb::tests::f64_maps_match_cpu`, which spawns a bare `glslc` the box does not have (`glslc: NotFound` at `limb/tests.rs:678`, before any changed code; `gpu/limb`, `gpu/nn`, `gpu/spirv` are byte-identical to main) [receipt: gate/contributor-gate-box.log, gate/limb-probe-box.log] | `gate/contributor-gate-box.log`, `gate/limb-probe-box.log` |
| the workspace suite on the 3090 Ti host before and after the merge of main (toolchain 1.100; no glslc on that host, so every test that compiles a shader at test time fails with `glslc: NotFound`) [receipt: gate/contributor-gate-3090ti-toolchain-1.100.log] | `gate/contributor-gate-3090ti-toolchain-1.100.log`, `gate/contributor-gate-merged.log` |

## The leases

- RTX 3060 (`3060/lease.log`, `tools/item719-lease-run.sh`): `flock -w 1800` on fd 9 of the item 523
  bench lock, the held fd's inode equal to the path's current inode, the holder pid found in
  `/proc/locks`, the device name asserted, one binary per hold, 900 s between holds. The first hold
  followed a gap this lane cannot vouch for (the lock was free and no earlier release of this lane's
  is recorded); every later hold leaves 900 s after the previous release, another lane's included
  (a foreign hold was waited out and the gap kept, and a third lane took the lock inside that gap,
  as the protocol intends) [receipt: 3060/lease.log].
- RTX 3090 Ti (`3090ti/lease.log`): a per-run `flock` on the host's own lock file, no gap rule;
  `nvidia-smi` idle and `free -m` with 13.6 GB available before the shard loads; at most 71 MiB VRAM
  at the end of each hold [receipt: 3090ti/lease.log].

## Notes on the receipts

- The gate's gpu-suite verdict is the box's leased run (the lease line is inside the gate log's gpu-suite
  section; the probe of `f64_maps_match_cpu` alone is `gate/limb-probe-box.log`). The 3090 Ti host's two gate logs are
  informational: its clippy 0.1.100 flags a pre-existing `as_chunks` lint in `src/crt_complex/`
  the item does not touch, it has no `glslc`, and its non-ignored device tests run in parallel test
  threads, so a second run of the same suite failed tests (`admm_rank1_matches_cpu`,
  `kd_head_full_vocab_wall`) that pass alone under the host's lease [receipt:
  `3090ti/lease.log`, the limb-probe hold]. No IQ2/IQ1 test fails in any of the three gate logs.
- One lease-rule fault of this lane is on record: the box gate's gpu-suite step first ran the
  all-features lib tests with the 3060 visible and no lease (14:05Z); it was stopped at 14:10Z by
  pid, each proven this lane's by its cwd, and the step was re-run under the lease. CPU-only lib
  runs from that point set `VK_ICD_FILENAMES` to a nonexistent ICD so the device tests SKIP.
- The box's disk was 9,008 MB free against the 8,000 MB floor before the gate; `~/item710-target`
  (a cargo cache idle since the day before, no live process) was removed under the owner's factory
  rule to 24,774 MB free [receipt: box/df-before-cache-removal.txt, box/df-after-cache-removal.txt].

- The DP4A kernel's numbers are the same digits on llvmpipe and on both NVIDIA devices: the integer
  dot is exact and the f32 epilogue is one deterministic expression per block, so the device does not
  change the row. The scalar GEMV's differ in the last digits between devices (fma contraction).
- `3090ti/lease.log` and `3090ti/offsets.out` record the iteration on the offsets test's scoring: the
  first form compared the scalar GEMV (the true f32 activation) with the DP4A kernel (the Q8 chart's
  codes) on a cancelling row and read a 60 % difference that is the activation's quantisation, not a
  kernel defect [synthetic]; the committed test scores the scalar against the exact f64 fold, as the
  harness does. Every hold of that iteration is in the lease log.
- The decode-shape timings in the harness outputs (under 0.03 µs/row DP4A at m = 512, k = 512; under
  0.06 at k = 2048, both devices) [receipt: 3060/harness.out] are a per-dispatch microbench on the
  device, not a rate claim: a token's rate is the product's split (AGENTS.md § The dominant term),
  and the five-prompt harness row is item 523's, not this item's.

## What this does not cover

- The serving crate's identity table and its chain pin are owed at the merge result (item 710): the
  four types move from REFUSED to SERVED here, and the serving crate's table reads the served set.
- The cooperative-matrix batch form for the four carriers is not landed. The bound [projection]: the
  per-group fold (lattice lookup, sign or delta, a few integer ops per 8 lanes) runs once per k-tile
  per n-tile in a batch form and once per row in the DP4A kernel, so prefill at n columns pays it
  n/8 times less; IQ2_XS and IQ2_S carry two scale codes per 32-lane block (one per 16-lane half), so
  an int8 tile wider than 16 lanes must fold the two slopes after the tile, not before it. IQ2_XXS
  and IQ1_S carry one code per block and take any tile width.
- The item 523 GSQ-RCO row (the five-prompt harness, the rate on both cards) is the next item's
  measurement; this item lands the carriers it serves.
