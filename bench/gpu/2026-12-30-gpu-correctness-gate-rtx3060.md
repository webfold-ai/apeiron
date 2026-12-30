# The GPU correctness gate on the authorized physical runner: the RTX 3060, the pinned SDK, and the two stale oracles

Criterion: **V1** (the Vulkan path runs a whole model end to end, GPU/CPU agreement run) and the
device arms of the training rows. Grade: `measured` — every number below was read from a command on
a named host. Scope: the device correctness gate (`tools/gpu-correctness-gate.sh`) on one physical
Vulkan device, the shader-provenance checks, and the two device rows the gate failed on. What the
run does **not** cover is in the last section, and the three model-gated rows that could not run at
all are named with their root cause.

## The runner, the device, the compiler

- host: the shared build host of the brief, 8 threads, 72 GiB, Ubuntu 24.04.
- device lease: the item 523 bench lock, taken by `tools/item728-lease-run.sh` — it opens the lock
  file, waits for it, runs the binary with the lock's descriptor closed, and logs the hold and the
  release in the lane's own lease log (the artifact of this row: that lease log). The wait is
  `flock -w 900`, the gap the protocol leaves between two holds on the card.
- device, as the Vulkan loader reports it (`vulkaninfo --summary`):

  | field | value |
  |---|---|
  | `deviceName` | NVIDIA GeForce RTX 3060 |
  | `deviceType` | `PHYSICAL_DEVICE_TYPE_DISCRETE_GPU` |
  | `apiVersion` | 1.4.312 |
  | `driverVersion` / `driverInfo` | 580.196.7.0 / 580.196.07 |
  | `vendorID` / `deviceID` | 0x10de / 0x2544 |
  | `driverID` | `DRIVER_ID_NVIDIA_PROPRIETARY` |
  | `conformanceVersion` | 1.4.1.3 |
  | `deviceUUID` | 5836219c-5a77-ffb3-4665-3ce0c3b0f952 |
  | `shaderFloat16` / `shaderInt64` / `cooperativeMatrix` | true / true / true |

- software Vulkan on the same host, **reported separately and never as a physical GPU result**:
  `llvmpipe (LLVM 20.1.2, 256 bits)`, Mesa 25.2.8-0ubuntu0.24.04.2, `deviceType`
  `PHYSICAL_DEVICE_TYPE_CPU`, driver `DRIVER_ID_MESA_LLVMPIPE`.
- compiler and validator, fetched by the repository's own script (`tools/fetch-glslc.sh`, Vulkan SDK
  1.4.363.1, SHA-256 checked against the tarball): `shaderc v2026.4 v2026.4`, `spirv-tools v2026.4
  v2022.4-1347-gef96ed76`, `glslang 11.1.0-1566-ge1b562a8`; `spirv-val` v2026.4
  v2026.4-0-gef96ed76.
- tree: `main` at `54c523954aca9ba4a12109c8186f6343472c39f7` (tag `v0.5.1`), cloned on the host at
  that SHA. The section 1 merge facts were verified against live GitHub: PRs #73, #106, #43 and #149
  are `closed`/`merged` with the merge commits `e6b510145`, `6c0ea93af`, `b22402e18` and
  `54c523954`, and `main` was `54c523954` when the lane started. Main advanced afterwards — PRs
  #160, #161, #162 and #163 merged, `main` now `6a456e621f5c6bb9d1d0ca2e69cca457d90dd649` — so this
  branch merges that tree rather than rebasing onto it; the measurements below are against
  `54c523954`.

## The fixtures

Each fixture names its ladder (the weight format, the KV carrier, the file's own rows) and the
artifact the reading comes from.

- `models/gguf/qwen05b-Q4_K_M.gguf` — ladder: Q4_K_M weights, gguf file rows, carrier Q8, no KV carrier in the file; artifact and receipt: the official publisher's file `Qwen/Qwen2.5-0.5B-Instruct-GGUF` → `qwen2.5-0.5b-instruct-q4_k_m.gguf`, the hash the receipt `bench/gpu/1796333400-pp512-oracle.md` names; 491,400,032 B; sha256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
- `models/qwen2.5-0.5b/tokenizer.json` — ladder: the model's own tokenizer rows, no weights, no KV carrier; artifact and receipt: the host's file of that tokenizer, the hash the receipt `bench/gpu/1796245065-7b-coop.md` names; 7,031,645 B; sha256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`.
- `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` — ladder: GSQ-RCO IQ2_S weights, gguf file rows, no KV carrier; artifact and receipt: the item 523 checkpoint's `SHA256SUMS`; 13,386,391,840 B; sha256 `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11`.
- `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` — ladder: PQ2_0 ternary weights, gguf file rows, no KV carrier; artifact and receipt: the item 523 checkpoint's `SHA256SUMS`; 7,492,338,944 B; sha256 `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23`.
- the host's own 0.5B fixture file — ladder: Q4_K_M weights, gguf file rows, no KV carrier; artifact and receipt: the host's file itself and its own directory listing; 397,807,520 B; sha256 `42c9a3d724d69bdc7ce476de9b2ea028b7af99c1aefd7838d0ff7782ec123c69`. It is **not** the fixture the repository's receipts name, so the named one was provisioned from the official publisher instead (staged under `/dev/shm`; the host's root disk is at 99 % and the shared-host floor of 8,000 MiB was in force).

## What ran, and what it said

**The provenance checks** (`python3 tools/check-provenance.py`, the pinned `glslc` on PATH):

| check | result |
|---|---|
| structural | `provenance: 6 ported, 7 origin entries, 0 failures` |
| `--self-test` | 9 of 9 controls ok (baseline, four seeded NOTICE/toml/origin defects, the containment pair, `coverage: 20/20 shaders`, `recompile baseline: 0 failures`, the mutated `splitk_reduce.spv` byte) |
| `--recompile` | 0 failures — all 20 committed `.spv` are the pinned compiler's output byte for byte (20 `.spv`, 20 `.comp` under `nous/src/gpu/spirv`) |

**The gate's control tests** (`tools/test-gpu-gate.sh`, no device): 6 of 6 ok — `fixture`, `complete`,
`empty`, `missing`, `cpu`, `failed`. The gate's own interpretation of Cargo's exit is what these
control; the six are the reason the gate's verdicts can be read.

**The correctness gate** (`tools/gpu-correctness-gate.sh`, 20 device rows and 8 counting pins, under
the lease): 67 passed, 7 failed. The rows, with what each compares:

| row | result | compares |
|---|---|---|
| `parattt_decode` | 1 ok | the ParaTTT decode kernel against the Q32.32 CPU definition |
| `gpu_gemv_match` | 4 ok | the DP4A chart GEMV against the mirrored chart |
| `gpu_splitk` | 1 ok | the split-K reduce against the serial sum |
| `gpu_pq2_offset` | 10 ok | the PQ2 as-stored family: dynamic offsets against static, chunk against copied chunk, batch against gemv |
| `gpu_iq2_iq1_offset` | 2 ok | the IQ2/IQ1 as-stored carriers, the same rows |
| `gpu_iq3_iq1m_offset` | 2 ok | the IQ3_XXS / IQ3_S / IQ1_M as-stored carriers |
| `gpu_q5_k_offset` | 2 ok | the Q5_K as-stored carrier |
| `q5_k_moe_gemv` | 1 ok | the Q5_K MoE DP4A kernel on real expert rows: the exact fold, the CPU carrier, the dense kernel bit for bit (digest `0xafda241ae4a7fec7`) |
| `gpu_attn_read_exact` | 7 ok | the pinned `exp` on the device against the host over every binary32 pattern; the device attention read bit-identical to the host twin |
| `gpu_pq2_coopmat` | 7 ok | the PQ2_0 carrier through the cooperative-matrix int8 GEMM: integer face bit for bit, f32 face bounded against f64 |
| `gpu_fold_batch` | 1 ok | the fold's batch forms: one dispatch over the chunk against the per-row dispatches |
| `gpu_gdn_tail_batch` | 1 ok | the GDN tail's row-batched kernels against the per-row kernels |
| `gpu_pq2_gemv` | 5 ok | the PQ2_0 gemv's dials: integer face bit for bit, the occupancy measured, the dial modules through `spirv-val` |
| `simt_spirv_val` | 5 ok | every emitted simt module through the pinned `spirv-val` |
| `attn_read_spirv_val` | 1 ok | every emitted nn module through the pinned `spirv-val` |
| `iq2_iq1_chain_pin` | 1 ok | the IQ2/IQ1 tensors through the chain loader and both kernels expand nothing |
| `iq3_iq1m_chain_pin` | 1 ok | the IQ3_XXS / IQ3_S / IQ1_M tensors, the same |
| `q5_k_chain_pin` | 4 ok | the Q5_K tensors of both chain files expand nothing |
| `q5_k_whole_file_dp4a` | 1 ok | the whole-file fact: every type of a chain file served as stored |
| `q5_k_chart_native_pin` | 2 ok | the Q5_K tensors through both `chart_native` faces (CPU): word for word llama.cpp's `dequantize_row_q5_K`, 0 f32 expansions |
| `gpu_prefill_match` | **3 failed** | whole-model prefill against the CPU exact engine — **blocked, see below** |
| `gpu_layer_match` | **1 failed** | one layer: device against the CPU dequantised reference — **blocked, see below** |
| `gpu_unroll_identity` | **1 failed** | the fold unroll, `u = 1` against `u = 2`, bit for bit — **blocked, see below** |
| `gpu_attn_step` | **1 failed** | two Adam steps through one attention block against the Q32.32 CPU oracles — **fixed in this PR** |
| `gpu_linear_tiled` | **1 failed** | the linear GEMMs against a bit-identical CPU reference — **fixed in this PR** |

## The three rows that could not run: the fused QKV group mixes carriers

`gpu_prefill_match`, `gpu_layer_match` and `gpu_unroll_identity` all fail in the same place, before
any kernel runs:

```
GpuDecode::new_with_prefill: "[\"blk.0.attn_q.weight\", \"blk.0.attn_k.weight\", \"blk.0.attn_v.weight\"]:
a Q8_0 tensor (blk.0.attn_v.weight) is served only as stored — whole 32-weight blocks of one type
per group (k = 896); pack_group refuses it rather than re-chart it"
```

The cause is the fixture's type mix, not a defect in the kernels. The fixture named above — ladder:
Q4_K_M weights, gguf file rows, no KV carrier; artifact and receipt:
`bench/gpu/1796333400-pp512-oracle.md` — carries, per layer, `attn_q.weight` and `attn_k.weight` as
`Q5_0`, `attn_v.weight` as `Q8_0`, `ffn_gate.weight` and `ffn_up.weight` as `Q5_0`,
`ffn_down.weight` as `Q6_K`, `token_embd.weight` as `Q5_0` and `output.weight` as `Q8_0`
(`gguf-dump` on the fixture named above). The device's loader fuses `attn_q`, `attn_k` and `attn_v`
into one chart (`nous/src/gpu/decode/state.rs:481`), and one chart carries one carrier: the
as-stored `Q8_0` arm (`nous/src/gpu/decode/state.rs:339`) requires the whole group to be `Q8_0`, so
the mixed group falls through to the refusal at `nous/src/gpu/decode/state.rs:386` — by name, before
any device work.

So the model-gated rows execute **zero** device work with the repository's own named fixture, and
the GPU-against-exact-CPU comparison the gate exists for does not run. The refusal is the law
("the stored block is the one face; no dequantization") meeting a one-chart-per-group architecture:
the `Q8_0` member must not be re-charted, and the `Q5_0` members have no stored chart to share
with it. The way out is a group that carries more than one carrier — the `QKV` projection split
into three charts (a chain change), or the `Q8_0` member re-charted (which the counting pin
`q8_0_chain_pin.rs` forbids and the law forbids). That is a decision about the serving path, not a
test change, and it is not taken here.

The refusal is not new in the tree: `d4c5b884f` ("Q8_0 served as stored on the DP4A chain — no
f32 re-chart", 2026-12-21) added the as-stored arm, and the mixed-group refusal with it. Before
that commit the same group was re-charted through f32, and the device rows ran (the `item 673`
receipt `bench/gpu/673-q4km-3060-vs-llama.md` measured the 0.5B's `pp512`/`tg128` on this card with
that fixture). The rows' *oracle* was not revisited when the face changed, which is what the two
rows below are about.

## The two rows this PR fixes: the KD port's bf16 face, and the oracles that predate it

The KD port replaced the f32 register-tiled linear body with the cooperative-matrix bf16 face
(`nous/src/gpu/spirv/coopmat_gemm.comp` with `-DOPF=1`): the operands are narrowed to bf16 once at
the shared-tile store (`narrow()`) and the products are accumulated in f32. The rows' oracles still
described the f32 body. Both rows were re-run on the RTX 3060 under the item 523 bench lock after
the change: `gpu_linear_tiled` 3 passed / 0 failed, `gpu_attn_step` 1 passed / 0 failed.

- `gpu_linear_tiled` demanded **bit patterns** identical to an f32 `mul_add` reference. That is
  unsatisfiable by construction: a product of two f32 operands and a product of the same operands
  narrowed to bf16 differ by up to `2·2^-8` relative. Measured on the RTX 3060: the `1x1x1` forward
  output is the narrowed product bit for bit (`0x3dd74800` against the exact engine's
  `0x3dd7c97d`, a 2.344e-3 relative difference), and the input adjoint's is the *truncated* narrowing
  (`bfloat16_t`'s rounding is the implementation's; this driver truncates toward zero, which the
  probe reads off the device's own words). The row now compares the device against **the face's own
  arithmetic** — the narrowing read from the device, then the same f32 accumulation — with the
  summation order's bound (`k·2^-24` of the terms' absolute sum), and against **the exact engine**
  with the face's precision-loss bound (`2·2^-8` of the terms' absolute sum). Both bounds are
  stated and derived; neither is an observation. Measured over the five shapes: the face difference
  ≤ 6.6e-7 of the terms' absolute sum (bound 2.1e-4 at the production shape) and the exact
  difference ≤ 6.0e-3 (bound 7.8e-3).
- `gpu_attn_step`'s pins were measured on the RTX 5080 with the f32 body (step 1: loss 1752, Wq
  167077, Wk 1325918, Wv 168, U 295; the artifact is that row's own print). With the bf16 face the
  logits move by up to 19,701,326 Q32.32 units (the artifact is `gpu_attn_step`'s own logits' print,
  in Q32.32 words of the student's logits) and, through them, the loss and the second step's
  gradients: on the RTX 3060, step 1 loss 2,561,831, Wq 163,557, Wk 1,254,494, Wv 168, U 295; step 2
  loss 3,712,849, Wq 1,320,840, Wk 994,121, Wv 8,379, U 9,043 (two runs, identical; the artifact is
  the same print). The loss row's bound is now **derived**: the loss is `L = -Σ_v p_t[v]·ls[v]` with
  `ls = log_softmax(z_s)`, so `∂L/∂z_s[v] = p_s[v] - p_t[v]` and `|∂L/∂z_s[v]| ≤ 1` — the logits'
  error reaches the loss weighted by at most one per element, and the device's own `log_softmax`
  (the driver's `GLSL LogApprox`/`ExpApprox`, whose accuracy the SPIR-V spec leaves to the
  implementation) reaches it through `p_t`, whose mass is one. The row's bound is therefore the
  logits' error summed over the row (measured on the device, 32.0M–77.5M Q32.32 units) plus the
  driver's logarithmic error; the weight rows are pinned on the runner that measured them, with the
  reading each row's own scale gives.

## What this does not cover

- **The GPU-against-exact-CPU comparison did not run.** Three model-gated rows execute zero device
  work with the named fixture (the refusal above). The gate's exit is 1 for that reason, not because
  a kernel diverged.
- **No 7B pack ran end to end**, and no logits-against-CPU run exists (V1 stays open).
- The device's Vulkan driver, the GPU's silicon and the `unsafe` container are outside every
  statement here: the numbers are the driver's arithmetic on one card.
- The physical device is one RTX 3060 on a shared host; the timings in the gate's own rows carry
  the host's load, and this receipt claims no rate.
- The software Vulkan on the same host (`llvmpipe`) was not used for any row above, and no
  software-Vulkan number is presented as a physical-GPU result.
- The rows that pass are the ones the gate names; a row that is not in the gate's list is not
  verified by this run.
