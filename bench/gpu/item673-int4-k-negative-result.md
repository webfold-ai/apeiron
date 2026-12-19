# Item 673: the device int4 K carrier is faithful and less accurate than int8 — a negative result

Model Qwen2.5-0.5B (`models/gguf/qwen05b-Q4_K_M.gguf`, and the Q8_0 file for the Q8 rows). The
device carrier under test: int4 K codes (two per byte, the DP4A phase order of
`docs/design/item673-device-q4-kv.md`), one f32 scale per 32-code group, int8 V with one scale per
row; dial `APEIRON_KV_BITS=4` against `8` (int8 K, one scale per row on this branch). Every device
row below was taken before the merge of `origin/main d609fc20` (which lands the per-8-dim-block
int8 K scale); the rows are labelled with their commit.

## The migration is faithful

`tested`, lavapipe, at `c993c83b` and `8f510486` (`src/gpu/nn/attn/kv4_pack_tests.rs`,
`kv4_read_tests.rs`, six tests):

| identity | words compared | differ |
|---|---:|---:|
| `fused_rope_kv_fold_k4` K plane against the CPU `quantise_row_i4` pack (bias / no bias × v8 f16 / int8 V) | 20+40+80+20+20+80+80 | 0 |
| `kv_seed_k4` against the CPU pack | 160 | 0 |
| `qkv_rope_batch_k4` against the CPU pack | 20 | 0 |
| `pool_fill_v8_k4` (compact form) against the source bytes | 1080+4200 | 0 |
| `flash_partial_k4` / `flash_partial_fold_k4` / `escore_k4` read against the CPU `dot_codes_i4` on the same codes, scales and query | per key | ≤ 1.6e-7 rel |
| the half-scale bound `|code·scale − x| ≤ scale/2` over every packed value | all | 0 violations |
| dense `flash_partial_k4` against the CPU `attn_core_i4k_group` row | 37,120 values | 2.9e-4 row-rel |
| compact (pool) against dense | 37,120 positions | 0 differ |

At `APEIRON_KV_BITS=8` every int8 emission is word for word the pre-item emission (the footprint
fingerprints pass), and the int8 device tests pass unchanged.

## The carrier is the defect

The first-token harness (`nous/tests/gpu_decode_step.rs`): the served decode's first token at each
of the five fixture prompts against the exact CPU engine (`KernelMode::Exact`, Q32 KV).

| carrier | weights | lavapipe, `DEC_PDL=0` | RTX 3060, `DEC_PDL=3` |
|---|---|---:|---:|
| device int8 K (`APEIRON_KV_BITS=8`) | Q4 | 3/5 | 3/5 |
| device int8 K | Q8 | 2/5 | 2/5 |
| device int4 K (`APEIRON_KV_BITS=4`) | Q4 | 1/5 | 0/5 at the first prompt |
| device int4 K | Q8 | 1/5 | 1/5 |
| CPU `KvCarrier::I8` | Q4 | 3/5 (`[12095,220,220,32671,1304]`) | — |
| CPU `KvCarrier::Q4` | Q4 | 1/5 (`[279,1447,220,5267,311]`) | — |
| exact (`[12095,49689,220,32671,32671]`) | Q4 | 5/5 by definition | — |

Per prompt, device int8 K on the 3060 at Q4 weights: capital-of-France ✓, largest-planet ✗
(gpu 220), Water ✓, Hamlet ✓, two-plus-two ✗ (gpu 1304). Device int4 K on the 3060 at Q8 weights:
capital-of-France ✗ (gpu 486), largest-planet ✗ (279), Water ✓, Hamlet ✗ (264), two-plus-two ✗
(311). The 3060 int4 K at Q4 weights stops at the first prompt with gpu 279 — the token the CPU
`KvCarrier::Q4` returns for the same prompt; on lavapipe the device returns 796 against the host
carrier's 279 (`harness3-kv4-cq4`), and all three disagree with the exact 12095.

Teacher-forced perplexity over the fixture's 135-token line (134 predictions; `gpu_kv_ppl` for the
device, the CPU engine's `KvCarrier` for the host):

| KV carrier | where | Q4 weights | Q8 weights |
|---|---|---:|---:|
| exact Q32 | CPU | 24.063 | — |
| int8 K per row, int8 V | CPU (`i8`) | 24.983 | — |
| int4 K per 32-group, int8 V | CPU (`q4`) | 76.170 | — |
| int8 K per row | device, lavapipe | 25.379 | — |
| int8 K per row | device, RTX 3060 | 25.449 | 25.906 |
| int4 K per 32-group | device, lavapipe | 115.468 | — |
| int4 K per 32-group | device, RTX 3060 | 101.909 | 93.279 |

Resident device KV state per position per layer in the served path (f16 V plane, 24 layers):
int8 K 392 B (9,408 B), int4 K 336 B (8,064 B) — the int4 plane saves 14 percent of the state and
costs 4x the perplexity.

## The mechanism

`model`. With one scale per 32 codes, `scale_g = max_g |k| / 7`. A Qwen key row carries a few
dimensions near 130 among 64 of typical magnitude 1-3 (the same outlier the int8 carrier's
`fused_rope_kv_fold` comment names). The group that holds the outlier gets `scale ≈ 18`, and the
other 31 dimensions of that group quantise to codes 0 or ±1: their contribution to `q·k` is lost,
and the row's dot is decided by the outlier dimensions alone. The score collapses on exactly the
pairs whose attention the small dimensions decide. The int8 chart with one scale per row has the
same defect at half the quantum (the 3/5 and the 25.4 against 24.06); the per-32-group int4 chart
has it at double the quantum and four times the code granularity, and loses 3 of 5 prompts.

The device int4 rows are worse than the CPU carrier's (ppl 115.5 against 76.2 on the same tokens):
the remaining gap is the served path's other quantisations read through a worse K (the int8 query
chart's absmax is taken over the same outlier-bearing row, the f16 V plane, the fold at
`pos ≥ 1`), and is not measured separately here.

## The lavapipe limitation

`measured`. On llvmpipe the default `DEC_PDL=3` chain (programmatic dependent launch) emits
garbage at both widths: the whole-model decode is wrong with `APEIRON_KV_BITS=8` as with `4`.
PDL is device-only; every lavapipe whole-model row in this note is `DEC_PDL=0`, and the 3060 rows
keep the default.

## Throughput (RTX 3060, the one lease hold, box load 50-88: re-run pending the item 523 window)

| row | int4 K | int8 K |
|---|---:|---:|
| pp512, tok/s (3 runs) | 1594 / 1452 / 1628 | 2250 / 1833 / 1717 |
| tg128, `tmax = 2048`, tok/s | 333 / 341 / 255 | 333 / 324 / 342 |
| tg128, `tmax = 32768`, tok/s | 316 / 239 / 319 | 317 / 339 / 242 |

`ppprof` (one prefill of 512, per-dispatch GPU timestamps summed by node over the 24 layers):
int8 K GPU-active 22,596 µs against a 0.280 s wall (1,827 tok/s); int4 K 22,043 µs against
0.369 s. The prefill's dispatches are 8-12 percent of its wall; the largest node is the FFN GEMM
(`gemm_9728_896_Q5_cm_swiglu2`, 9,661 µs = 43 percent of GPU-active), the attention node is
1,380 µs and the rope/K-seed node 968-980 µs at both widths. The int4 K plane is not what the
prefill waits on.

## The rotation experiment (pre-registered): a second negative result

Rule (fixed before any run, `docs/design/item673-device-q4-kv.md`): adopt the rotated int4 K
carrier only if its device perplexity over the same 134 predictions is within 2 percent of the
int8 K carrier's on the same device and weight file, and the first-token harness is 5/5 against
the exact engine at both weight files. `tested`, lavapipe, `DEC_PDL=0`, `DEC_UNROLL=1` (the
unrolled GEMV fold, `DEC_UNROLL=2`, NaNs the whole model on llvmpipe - see below), merged head
with `APEIRON_KV_HADAMARD=1`:

| carrier | Q4 weights ppl | Q8 weights ppl | first tokens (Q4 weights) |
|---|---:|---:|---|
| int8 K, per-8-block scale (`APEIRON_KV_BITS=8`) | 24.983 | 25.179 | `[12095, 49689, 220, 264, 1304]` |
| int4 K per 32-group, unrotated | 115.468 | 107.139 | `[279, 279, 220, 12375, 311]` |
| int4 K per 32-group, Hadamard-rotated | 5448.29 | 5220.93 | `[220, 220, 220, 220, 5519]` |

The rotated carrier is 218x the int8 perplexity, not within 2 percent; the harness is 1/5. NOT
adopted. The int4 K carrier stays refused by name on this model, rotated or not; the int8 K
carrier (the per-8-block chart) remains.

`model`, the mechanism: the per-head Hadamard spreads the outlier over all `hd` dims, so every
32-code group's scale becomes `|outlier|/8/7` (~2.3) where before one group's was (~18) and the
other 31 groups' were their own (~0.4). The one crushed group gains nothing it can use (its 31
typical dims sit at codes 0/±1 either way), and the 31 fine groups lose their fine scale: the
typical dims' quantisation error grows about 5x everywhere. The rotation is the right tool when
one scale serves a whole row (the QuaRot class, W4A4 per-token scales); the per-32-group scale
already isolates the outlier to one group, and the rotation destroys that isolation. The int8
baseline's 24.983 against the fork's 25.379 is the per-8-block chart's own gain.

The int8 rows on lavapipe at `DEC_UNROLL=1` are the first whole-model rows at the merged head:
upstream's `DEC_UNROLL=2` default (58da1604, two blocks per fold iteration in `dp4a_chart_fold`)
NaNs the model on llvmpipe from a data-dependent position (pos 54 with one layer, pos 7 with two,
pos 0 with twenty-four; the KV written there goes non-finite and poisons every later position)
while every per-kernel GEMV test passes at `u = 2`; the 3060 run of the pairs oracle at
`DEC_UNROLL` 1 and 2 decides whether the unrolled path is wrong on NVIDIA too.

## Decision

Step 4's acceptance (5 of 5 at both weight files) fails on the carrier. The int4 K carrier with one
scale per 32 codes is refused by name on this model; the int8 K carrier remains. The device
kernels, the one layout (`i4_nibble_slot`) and the dial stand, byte-identical at 8. The next
step is the pre-registered rotation experiment in `docs/design/item673-device-q4-kv.md`.

Rows: `logs/i673-3060-*.txt` (lease hold 09:20-09:27 UTC), `logs/i673-harness2-*.log` (lavapipe),
`logs/i673-cpuppl-*.txt`, `logs/i673-ppl-*.txt` on the build box.
