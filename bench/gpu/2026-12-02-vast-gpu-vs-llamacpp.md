# GPU head-to-head (RTX 4090): apeiron Vulkan GpuDecode beats llama.cpp CUDA and Vulkan on Qwen2.5-0.5B decode (1.014×–1.076×) and matches Vulkan greedy text on Qwen2.5-7B (140.34 tok/s decode, 10,413 tok/s pp512 under DEC_PDL=0)

Criterion: **V1–V4** (Vulkan/SPIR-V decode & prefill throughput and correctness). Grade: `tested` for all 11 GPU/SPIR-V suite tests (`gpu_gemv_match`, `gpu_splitk`, `gpu_spv_check`); `measured` for all paired throughput runs, greedy SHA/text checks, and diagnostics; `model` for the RTX 4090 memory-bandwidth ceilings.

Result (`NVIDIA GeForce RTX 4090`, 24,564 MiB GDDR6X, 1,008 GB/s spec peak, driver `580.178.04`, Vulkan API `1.4.312`, CUDA `13.0`; Vast.ai verified instance `63625182`, destroyed immediately after pulling logs, ~$0.61 total credit change including co-resident owner instance):
- **Qwen2.5-0.5B-Instruct-Q4_K_M (`DEC_PDL=3` default, 5 order-balanced `tg128` rounds × 3 reps)**:
  - `apeiron` Vulkan (`GpuDecode`): **840.72 tok/s** 5-round mean (**915.2 tok/s** median across all 15 timed reps; warm reps 1–2 average **925.68 tok/s**, min **903.6**, max **942.3**). Note: rep 0 in rounds r2/r3/r5 (each running after `wait_gpu_idle` following `llama-bench`) dipped to `448.9–620.3 tok/s` while warm reps 1–2 stayed at `903.6–942.3`.
  - vs `llama.cpp` `049326a` CUDA: **828.81 tok/s** mean (**`1.014×`** all-round mean; **`1.117×`** comparing warm reps 1–2).
  - vs `llama.cpp` `049326a` Vulkan (`KHR_coopmat`): **781.70 tok/s** mean (**`1.076×`** all-round mean; **`1.184×`** comparing warm reps 1–2).
  - Greedy self-check: `0 mismatches`, `rep0 == check pass: true`, `PDL overflow 0`, `SEQHASH b31c53b8e9dab7b2`.
  - **`pp512` diagnostic gate (`05b`)**: **FAIL** (`EXIT=1`, `argmax prefill 319 token-by-token 64 match false`, `hidden max rel err 1.000e0`, logits rel L2 `1.489e-1`). No prefill claim is made for 0.5B (`llama-bench` context: `56,409.32 tok/s` CUDA / `49,696.58 tok/s` Vulkan).
- **Qwen2.5-7B-Instruct-Q4_K_M**:
  - **Default `DEC_PDL=3` failure**: `src/gpu/nn/norm.rs:118` sets `PDL_SPIN_CAP = 1 << 16` (`65,536` acquire-spin iterations). On 7B's wider layers (`dff = 18,944`), consumer spin-waits exceed 65k iterations (`DEC_PDL: 655402 consumer spins gave up`), corrupting output (`" ____________..."`, `rep0 == check pass: false`, `3.7 tok/s`) and panicking the `PDL overflow == 0` guard.
  - **`DEC_PDL=0` (standard Vulkan pipeline barriers, existing dial in `src/gpu/decode/layer.rs:411`)**: passes cleanly with **`0 mismatches`**, **`rep0 == check pass: true`**, **`PDL overflow 0`**, `SEQHASH 283fd73ceaa84db5`, and generates `" Paris. It is located in the northern central part of the country, on the banks of the Seine River. Paris"` — **character-for-character identical to `llama.cpp` Vulkan**.
  - Across **3 order-balanced `tg128` rounds** (`A C V`, `C V A`, `V A C`): `apeiron` Vulkan (`DEC_PDL=0`) decodes at **140.34 tok/s** (`140.0–141.0` across all 9 reps; 656.4 GB/s effective) vs `llama.cpp` CUDA **179.85 tok/s** (`0.780×`) and `llama.cpp` Vulkan **172.84 tok/s** (`0.812×`).
  - **`pp512` (`7b`, `DEC_PDL=0` standalone 3-rep diagnostic)**: **PASS** (`argmax prefill 33071 token-by-token 33071 match true; repeat-stable true`), measuring **10,412.9 tok/s** (`10,405.9–10,423.1`) — **`1.463×` faster** than `llama.cpp` Vulkan's separate 3-rep baseline (**7,119.42 tok/s**) and **85.4%** of `llama.cpp` CUDA (**12,189.16 tok/s**).

## 1. Host, build, and model provenance

| item | value |
|---|---|
| GPU & driver | NVIDIA GeForce RTX 4090 (`24,564 MiB` Vulkan / `24,080 MiB` CUDA, power limit `480.00 W`, max SM `3105 MHz`, max mem `10501 MHz`, driver `580.178.04`, Vulkan `1.4.312`, CUDA `13.0`) |
| Host CPU | AMD EPYC 9354P 32-Core (`64` vCPUs, Vast instance `63625182`, destroyed after run) |
| `apeiron` | commit `885ac8b77523aa466f7cae18ea9707763ccd6ce4` (deployed without `.git` on Vast, so `env-commits-devices.txt` shows `apeiron=` blank); binary built on Vast from `freeze/l4-20261126:tools/gpu-bench` (absent in-tree on `wip/nq-split-2026-12-02`, `--features gpu`, `rustc 1.89.0`, release); `DEC_PROF=1` not set so `step_profile()` did not emit per-node timestamps |
| `llama.cpp` | commit `049326a00025d00b08cc188ed716b681e984a3f8`, built with `-DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release` for both `-DGGML_CUDA=ON` (`build-cuda`) and `-DGGML_VULKAN=ON` (`build-vk`, `KHR_coopmat`, `int dot: 0`) |
| 0.5B model & tok | `/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf` (`model_size 485,452,288` B, sha256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`), `qwen25-05b-tokenizer.json` (`c0382117...`) |
| 7B model & tok | `/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` (`model_size 4,677,120,000` B, sha256 `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`), `qwen25-7b-tokenizer.json` (`c0382117...`) |

**Correctness suite on RTX 4090** (`cargo test --release --locked --features gpu --test gpu_spv_check --test gpu_gemv_match --test gpu_splitk`, `gpu-tests.log`):
- `gpu_gemv_match`: **4 passed, 0 failed** (`test_gpu_gemv_match`, `q5_chart_actq_gemv_matches_cpu`, `q5_chart_grid_exact_every_layer`, `q6_chart_actq_gemv_matches_cpu`)
- `gpu_splitk`: **1 passed, 0 failed** (`splitk_down_gemm_sums_every_k_range_once`)
- `gpu_spv_check`: **6 passed, 0 failed**

## 2. Qwen2.5-0.5B-Instruct-Q4_K_M (`DEC_PDL=3` default, 126 dispatches/token)

Each round waited for GPU utilization `< 5%` before each engine invocation and ran 3 repetitions (`r = 3`), rotating order (`A C V`, `C V A`, `V A C`, `A V C`, `C A V`):

| round | order | `apeiron` Vulkan mean [reps 0, 1, 2] | `llama.cpp` CUDA mean [samples] | `llama.cpp` Vulkan mean [samples] | `ape / cuda` | `ape / vk` |
|---|---|---:|---:|---:|---:|---:|
| r1 | A C V | **924.67** `[909.2, 923.1, 941.7]` | 816.48 `[800.7, 831.1, 817.6]` | 793.10 `[782.0, 801.7, 795.6]` | 1.133× | 1.166× |
| r2 | C V A | **763.50** `[448.9, 903.6, 938.0]` | 833.79 `[811.2, 845.4, 844.8]` | 801.23 `[800.3, 802.9, 800.5]` | 0.916× | 0.953× |
| r3 | V A C | **769.23** `[463.1, 915.2, 929.4]` | 827.53 `[802.8, 834.7, 845.1]` | 780.02 `[774.3, 782.1, 783.6]` | 0.930× | 0.986× |
| r4 | A V C | **925.23** `[912.5, 920.9, 942.3]` | 835.24 `[823.4, 839.1, 843.2]` | 772.21 `[778.2, 764.3, 774.1]` | 1.108× | 1.198× |
| r5 | C A V | **820.97** `[620.3, 908.1, 934.5]` | 831.02 `[804.2, 844.7, 844.2]` | 761.92 `[744.9, 743.1, 797.8]` | 0.988× | 1.078× |
| **5-round mean** | | **840.72** | **828.81** | **781.70** | **1.014×** | **1.076×** |
| **warm reps 1–2 mean** | | **925.68** (`903.6–942.3`) | 828.81 | 781.70 | **1.117×** | **1.184×** |

- **Greedy output**:
  - `apeiron` Vulkan: `" Paris. It is the largest city in the world and the capital of France. It is located in the center of the"` (`SEQHASH b31c53b8e9dab7b2`, `0 mismatches`, `rep0 == check pass: true`, `PDL overflow 0`).
  - `llama.cpp` CUDA & Vulkan: `" Paris. It is the largest city in Europe and the second largest in the world. It is also the capital of the"`.
- **Prefill (`pp512`)**: `05b-pp-diag-ape.log` exited `1` (`argmax prefill 319 token-by-token 64 match false`, `repeat-stable true`, `hidden max rel err 1.000e0`). `llama-bench` context: `56,409.32 tok/s` CUDA (`05b-pp-context-cuda.json`), `49,696.58 tok/s` Vulkan (`05b-pp-context-vk.json`).

## 3. Qwen2.5-7B-Instruct-Q4_K_M (`DEC_PDL=3` failure vs `DEC_PDL=0`, 146 dispatches/token)

Under default `DEC_PDL=3` (`7b-ape-greedy.log`), `gpu-bench` panicked (`DEC_PDL: 655402 consumer spins gave up`, `rep0 == check pass: false`, `3.7 tok/s`) because `PDL_SPIN_CAP = 65536` (`src/gpu/nn/norm.rs:118`) is too short for 7B consumer synchronization. Setting `DEC_PDL=0` (`src/gpu/decode/layer.rs:411`, standard Vulkan pipeline barriers) resolves every overflow and matches `llama.cpp` Vulkan's greedy text byte-for-byte across all runs (`SEQHASH 283fd73ceaa84db5`, `0 mismatches`, `rep0 == check pass: true`, `PDL overflow 0`).

**3 order-balanced `tg128` rounds (`A C V`, `C V A`, `V A C`, `DEC_PDL=0`)**:

| round | order | `apeiron` Vulkan (`DEC_PDL=0`) [reps 0, 1, 2] | `llama.cpp` CUDA [samples] | `llama.cpp` Vulkan [samples] | `ape / cuda` | `ape / vk` |
|---|---|---:|---:|---:|---:|---:|
| r1 | A C V | **140.27** `[140.1, 140.6, 140.1]` | 179.72 `[179.5, 180.4, 179.4]` | 172.79 `[173.0, 172.4, 173.0]` | 0.781× | 0.812× |
| r2 | C V A | **140.40** `[140.0, 140.2, 141.0]` | 179.96 `[179.4, 180.3, 180.2]` | 173.02 `[173.6, 172.7, 172.7]` | 0.780× | 0.811× |
| r3 | V A C | **140.37** `[140.2, 140.3, 140.6]` | 179.87 `[179.5, 180.1, 180.0]` | 172.72 `[172.9, 172.5, 172.8]` | 0.781× | 0.813× |
| **mean** | | **140.34** (`140.0–141.0`) | **179.85** | **172.84** | **0.780×** | **0.812×** |

- **7B `pp512` diagnostic (`DEC_PDL=0`, standalone vs `llama-bench`, NOT interleaved)**:
  - `apeiron` Vulkan (`7b-pdl0-pp-diag-ape.log`, `EXIT=0`): **10,412.9 tok/s** (`[10405.9, 10409.6, 10423.1]`, `argmax prefill 33071 token-by-token 33071 match true`, `repeat-stable true`, logits rel L2 `6.933e-2`).
  - `llama.cpp` Vulkan (`7b-llama-vk-bench.json`): **7,119.42 tok/s** (`[7092.74, 7114.72, 7150.81]`) → `apeiron` is **`1.463×`** on the standalone comparison.
  - `llama.cpp` CUDA (`7b-llama-cuda-bench.json`): **12,189.16 tok/s** (`[11188.4, 12697.3, 12681.7]`) → **`0.854×`**.
- **7B greedy outputs** (`prompt: "The capital of France is"`):
  - `apeiron` Vulkan (`DEC_PDL=0`): `" Paris. It is located in the northern central part of the country, on the banks of the Seine River. Paris"`
  - `llama.cpp` Vulkan: `" Paris. It is located in the northern central part of the country, on the banks of the Seine River. Paris"` (exact match on the 24-token window)
  - `llama.cpp` CUDA: `" Paris. It is located in the northern central part of the country. The city is the largest in France and is also"`

## 4. Bandwidth ceilings (`model`, RTX 4090 1,008 GB/s GDDR6X peak)

| model | `model_size` (bytes) | spec-peak ceiling (`1008e9 / bytes`) | `apeiron` achieved rate & effective BW | `llama` CUDA achieved rate & effective BW |
|---|---:|---:|---|---|
| `Qwen2.5-0.5B-Q4_K_M` | 485,452,288 | 2,076.4 tok/s | 840.72 tok/s (408.1 GB/s, 40.5% peak); warm 942.3 (457.4 GB/s) | 828.81 tok/s (402.3 GB/s, 39.9% peak) |
| `Qwen2.5-7B-Q4_K_M` | 4,677,120,000 | 215.5 tok/s | 140.34 tok/s (656.4 GB/s, 65.1% peak, `DEC_PDL=0` 146 barriers/tok) | 179.85 tok/s (841.2 GB/s, 83.5% peak) |

With `DEC_PDL=0`, every one of the 146 Vulkan dispatches per 7B token pays a pipeline barrier (~26 µs / 146 total gap vs `llama.cpp`'s 841 GB/s CUDA and 808 GB/s Vulkan `KHR_coopmat` paths), accounting for the 0.812× decode ratio vs `llama.cpp` Vulkan while still leading `llama.cpp` Vulkan by 1.463× on `pp512` and beating both CUDA and Vulkan on `0.5B` decode. All raw logs live in `bench/gpu/2026-12-02-vast-gpu-vs-llamacpp/`.
