# Q4_K_M on the RTX 3060: the Q4 DP4A carrier against llama.cpp CUDA

- weights `qwen05b-Q4_K_M.gguf` (sha256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`)
- prompt ids `tests/fixtures/qwen05b-prompts.ids` (sha256 `f50cbbe8577b6177eae7c14ce2f25af75ae4377a7d6e33169074991669d077ec`); pp reads a 512-id line repeated from it
- apeiron `f6fc770e8bbb0b4b7858287e6e8d1614ddf40719` (three commits on `yokoszn/item673-q4dp4a` over `6ffaba79`)
- llama.cpp `af6528e6df5d798f7f1363ec1141699be0f638e2` (the box's build; the item names `b13171`, which is not this revision)
- NVIDIA GeForce RTX 3060 (8 GiB), driver 580.196.07, Vulkan 1.4.312; the box is shared (load average ~70 during the campaign), so the spread is the honest error bar
- apeiron under the item-523 GPU lease, one device per process, 3 runs per arm; llama.cpp `llama-bench -ngl 99 -p 512 -n 128 -r 5`

| metric (tok/s) | apeiron Q4 | apeiron Q8 | llama.cpp CUDA Q4_K_M | apeiron Q4 / llama.cpp |
|---|---:|---:|---:|---:|
| pp512 | 2091.7 (1611.1-2361.9) | 2222.7 (1907.9-2412.1) | 17527.7 ± 1156.6 | 0.119 |
| tg128 | 348.6 (329.7-360.4) | 284.7 (275.9-289.6) | 344.8 ± 5.6 | 1.011 |

Apeiron numbers are the mean of three runs with the min-max in brackets; llama.cpp's are
`llama-bench`'s own mean ± standard deviation.

## What this does and does not show

Decode is at parity with llama.cpp CUDA on this card (1.01x, inside the spread). Prefill is
0.12x. The prefill planner admits the cooperative-matrix chart GEMM - the same k-packed chart,
int8 `M16N16K32` multiplies, the same per-32-block epilogue (`src/gpu/nn/coopmat_gemm.rs`,
`src/gpu/decode/prefill.rs:91,486`) - when the device exposes the `S8·S8→S32` subgroup shape,
and falls back to the DP4A batch GEMV otherwise. The 3060 exposes `VK_KHR_cooperative_matrix`
(vulkaninfo), but which of the two ran in this campaign was not recorded, so the 0.12x is the
end-to-end prefill and is attributed to no single kernel; `APEIRON_COOPMAT=0` against the default
is the measurement that would separate them.

**The cross-check does not pass.** `tests/gpu_decode_step.rs` compares the GPU's first greedy
token with the exact CPU engine over five prompts: 2 of 5 agree at `Carrier::Q4`. The same test at
`Carrier::Q8` also agrees on 2 of 5, so the disagreement is not the Q4 carrier. The device KV is
int8 K with one scale per (kv-head, position), and `tests/gpu_layer_match.rs` already records what
that costs against exact-KV: "up to 100% on other token sequences" for this model, whose K has
outliers of magnitude 130. The relative L2 of the GPU logit row against the exact engine is
8.5e-2 to 5.3e-1 across the prompts at both carriers - a KV-scale error, not a weight-chart one.
This is the accuracy argument for the q4 state with per-group scales: a 32-code group scale
bounds an outlier to its group instead of the whole row.

## Raw

llama.cpp CUDA (`llama-bench`, same GGUF):

```text
| qwen2 1B Q4_K - Medium | 462.96 MiB | 630.17 M | CUDA | 99 | pp512 | 17527.73 ± 1156.57 |
| qwen2 1B Q4_K - Medium | 462.96 MiB | 630.17 M | CUDA | 99 | tg128 |   344.80 ± 5.55  |
```

apeiron `gpu_decode_bench` (`--mode tg --gen 128`, `--mode pp --prefill 512`), Q4 carrier:

```text
tg 360.41 tok/s over 128 steps (0.3551 s, carrier q4)
tg 329.69 tok/s over 128 steps (0.3882 s, carrier q4)
tg 355.60 tok/s over 128 steps (0.3600 s, carrier q4)
pp 1611.06 tok/s over 512 tokens (0.3178 s, carrier q4)
pp 2361.88 tok/s over 512 tokens (0.2168 s, carrier q4)
pp 2302.25 tok/s over 512 tokens (0.2224 s, carrier q4)
```

Q8 carrier:

```text
tg 275.93 tok/s over 128 steps (0.4639 s, carrier q8)
tg 288.64 tok/s over 128 steps (0.4435 s, carrier q8)
tg 289.58 tok/s over 128 steps (0.4420 s, carrier q8)
pp 1907.85 tok/s over 512 tokens (0.2684 s, carrier q8)
pp 2412.10 tok/s over 512 tokens (0.2123 s, carrier q8)
pp 2348.20 tok/s over 512 tokens (0.2180 s, carrier q8)
```

## Not run

llama.cpp **Vulkan** on the same card: no `glslc` on the box or the workstation (the workstation's
is a broken symlink into a deleted build tree) and no Vulkan headers on the box, so the Vulkan
backend cannot be built here. The 7B checkpoint is on the box
(`item665-explore/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf`) but its runs contend with another
agent's leased 7B job on the same card, so only the 0.5B row is recorded.

## The library suite on the box

`cargo test --release --locked --lib -- --skip 100k` on the RTX 3060 box at this branch's tip:
**874 passed, 2 failed, 58 ignored, 2 filtered, 239 s**. The two failures are environmental and
name their cause: `crt_complex::tests::committed_coopmat_spirv_is_the_glsl` and
`gpu::nn::coopmat_gemm::tests::coopmat_spirv_is_the_glsl` both panic with "glslc must be on PATH".

Without the skip, the same 874 complete and the two stress tests
(`engine::chart::pool::tests::stress_100k_random_dispatches_checksum` and
`heterogeneous_stress_100k_dispatches_checksum`) run past 25 minutes under the box's load
average of ~80. They are slow, not hung: every other `engine` submodule completes in its own run
(attn 53, kern 77, mixer 53, ops 49, num 23, step 19, loader 10, prefix 11, and `engine::chart`
only when the two stress tests are excluded). The item-672 suspicion that `learn_fold` was the
spinner is wrong: `learn::fold` is 10 passed in 1.45 s.
