# 8B CPU decode: repacked 64-row nibble LUT, zero-alloc fused prologue, and 4-dispatch FFN reach 22.32 tok/s on OVH (1.288× llama.cpp) and 8.17 tok/s on laptop (2.45× short of T1)

Criterion: **T1** (decode at 2k: 20 tok/s target; 200k: 16 tok/s), with **Q1** (0.999998 b/w pack) and **M1** (laptop RSS) as context. Grade: `measured` for every wall time, rate, split, RSS, and greedy sha256; `tested` for all kernel and fusion bit-exactness suites; `model` for the instruction-rate and bandwidth ceilings computed from the emitted disassemblies.

Result:
- **OVH box (engine comparison host, 8 vCPU AMD EPYC-Milan, AVX2, `APEIRON_THREADS=8`, `i8` KV, `Q8_0` head, 128 greedy tokens)**: on the 6-run order-balanced `prompt-2k.txt` pair, the 1.00 b/w pack decodes at **22.32 tok/s** mean (21.92–22.48, median 22.38, prefill 56.84 tok/s) against `llama.cpp` (`049326a`, `Qwen3-8B-Q4_K_M`) at **17.33 tok/s** mean (16.95–17.77, median 17.28, prefill 49.42 tok/s) — **1.288× faster than `llama.cpp`** (+28.8% decode, +15.0% prefill), up **1.377×** from the prior parity pass's 16.21 tok/s (`bench/cpu/2026-12-02-parity-pass.md`) and **2.14×** from Dec 1's 10.44 tok/s. On the held-out code stream (`prompt-code.txt`, 2,010 ids, 3 runs), the pack decodes at **21.95 tok/s** mean (21.86–22.01, prefill 56.84 tok/s). All greedy outputs are bit-identical to the prior binary (`text-64.txt` sha256 `5c89adf8…`, 128-tok prose `41667c17…`, 128-tok code `55b6bdde…`).
- **Laptop (target device, Intel i5-10210U, 4C/8T, 15 W, AVX2, 6.6 GiB RAM, `APEIRON_THREADS=4`, `i8` KV, `Q6_K` head)**: at 2k (`prefix=1800`, 8 steps), decode moves from **3.98 tok/s** (251.44 ms/token, `bench/cpu/2026-12-01-nq8b-20tps.md`) to **8.17 tok/s** (122.46 ms/token, **2.05× faster**, still **2.45× short of 20 tok/s**), with NQ projections (`ffn` + `proj_in` + `proj_out`) dropping **3.10×** from 161.74 ms to 52.21 ms. At short context (`prefix=128`, 16 steps, cool thermals), decode reaches **11.27 tok/s** (88.71 ms/token; transformer trunk alone **17.75 tok/s** at 56.33 ms, `Q6_K` head 32.38 ms). Max RSS is 2.06–2.26 GiB (repacked panels coexist with resident `model.nqp` mmap pages).

This receipt advances **T1** (surpassing `llama.cpp` by 1.288× and clearing 20 tok/s on the 8-vCPU box; doubling laptop 2k decode and breaking Dec 1's 3.24× instruction ceiling), and closes no criterion: the target laptop remains 2.45× short of 20 tok/s at 2k (bounded by the 510.5 MB `Q6_K` head, thermally soaked ~13–16 GB/s DRAM bandwidth, and 2k `i8` attention), 200k context is untested here, and `proof/` extraction on branch `wip/nq-split-2026-12-02` awaits owner regeneration via `proof/regen.sh`.

## 1. Hosts, artifacts, and commands

| host | CPU & ISA | RAM | threads | head carrier | role |
|---|---|---:|---:|---|---|
| OVH box (`ubuntu@139.99.223.161`) | AMD EPYC-Milan, 8 vCPU, AVX2/FMA/BMI2 (no AVX-512, no AVX-VNNI) | 32 GiB | 8 | `Q8_0` (`skeleton.gguf`, 661.23 MB head) | Engine comparison host (`host.txt`) |
| Laptop (local target) | Intel Core i5-10210U, 4C/8T, 15 W, 6 MB L3, AVX2/FMA/BMI2 (no AVX-512, no AVX-VNNI) | 6.6 GiB | 4 | `Q6_K` (`skeleton-q6k-q4kembed.gguf`, 510.50 MB head) | Target device (`laptop/split-q6k-4t.log`) |

Model files (unchanged from `bench/cpu/2026-12-02-parity-pass.md` and `bench/cpu/2026-12-01-nq8b-20tps.md`):
- Pack: `model.nqp`, 868,229,312 B (868,219,200 factor bytes, 252 linears, 0.999998 b/w, 7,623,016,448 sign terms/token, 6,945,767,424 dense weights), sha256 `3930803ac97dd768a21c135c34ef1cf686e6e6477d45a6b69618d72ecb9a94a0`.
- Box skeleton: `skeleton.gguf`, 1,329,625,696 B (`Q8_0` `output.weight` = 661,225,472 B), sha256 `3927454ca530ce26afdcd5dafe78f2d29d5ac006ea09151c8387d973a2ceaa28`.
- Laptop skeleton: `skeleton-q6k-q4kembed.gguf`, 867,740,256 B (`Q6_K` `output.weight` = 510,504,960 B), sha256 `4a1978ceca0424ca37d244b1909f4eb6dcfc1748dc1447db923a49ea95eec59b`.
- Baseline GGUF: `Qwen3-8B-Q4_K_M.gguf`, 5,027,783,488 B, sha256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`, run with `llama.cpp` commit `049326a` (`GCC 13.3.0`, `-DGGML_NATIVE=ON -DGGML_LTO=OFF`).
- Prompts: `prompt-2k.txt` (7,600 B, sha256 `5dadb9ad…`, 1,795 ids in apeiron / 1,802 ids in `llama.cpp`) and `prompt-code.txt` (7,600 B of `src/format/bpe.rs`, sha256 `3619db78…`, 2,010 ids in apeiron).

```sh
# OVH box: phase split gate (exits 0: ffn dominant at 39.2%, ceiling 1.64x)
APEIRON_THREADS=8 APEIRON_KV_CARRIER=i8 target/release/examples/phase_split \
  --model ~/models/nq8b-v4-s0/skeleton.gguf --pack ~/models/nq8b-v4-s0/model.nqp \
  --steps 8 --prefix 1800 --target ffn

# OVH box: 6-run order-balanced pair (L,P,P,L repeated 3 rounds) on prompt-2k.txt
llama-completion -m ~/models/qwen3-8b-q4km/Qwen3-8B-Q4_K_M.gguf \
  -p "$(cat ~/prompts/prompt-2k.txt)" -n 128 -c 2048 -t 8 --temp 0 -st
APEIRON_THREADS=8 APEIRON_KV_CARRIER=i8 target/release/examples/generate \
  --model ~/models/nq8b-v4-s0/skeleton.gguf --pack ~/models/nq8b-v4-s0/model.nqp \
  --tokenizer ~/models/qwen3-8b/tokenizer.json --n 128 < ~/prompts/prompt-2k.txt

# OVH box: held-out code stream (3 runs)
APEIRON_THREADS=8 APEIRON_KV_CARRIER=i8 target/release/examples/generate \
  --model ~/models/nq8b-v4-s0/skeleton.gguf --pack ~/models/nq8b-v4-s0/model.nqp \
  --tokenizer ~/models/qwen3-8b/tokenizer.json --n 128 < ~/prompts/prompt-code.txt

# Laptop: 4-thread phase split (prefix=128 and prefix=1800, Q6_K head)
/usr/bin/time -f "rss_kib=%M wall=%e" env APEIRON_THREADS=4 APEIRON_KV_CARRIER=i8 \
  phase_split --model ~/models/arelath/nq8b/skeleton-q6k-q4kembed.gguf \
  --pack ~/models/arelath/nq8b-v4-s0/model.nqp --steps 8 --prefix 1800
```

All raw logs, greedy outputs, LLVM IR, and disassemblies live under `bench/cpu/2026-12-02-tmac-prologue-22tps/`.

## 2. Mechanism: llama.cpp analysis and what we changed

### 2.1 llama.cpp IR and disassembly provenance

Built from `~/llama-src` (commit `049326a`, `-DGGML_NATIVE=ON -DGGML_LTO=OFF`), LLVM IR emitted with `clang -O3 -march=native -S -emit-llvm` and symbols disassembled via `objdump -d`:
- `bench/cpu/2026-12-02-tmac-prologue-22tps/llama-ir/quants.ll` and `repack.ll`
- `bench/cpu/2026-12-02-tmac-prologue-22tps/llama-ir/ggml_vec_dot_q8_0_q8_0.s` (46 total insts; 17-inst inner loop `0xcc680..=0xcc6cc` per 32 weights = `0.531 inst/weight`)
- `bench/cpu/2026-12-02-tmac-prologue-22tps/llama-ir/ggml_vec_dot_q6_K_q8_K.s` (155 total insts; **99-inst** inner loop `0xcdb80..=0xcdda4` per 256 weights = `0.387 inst/weight`, using unsigned 6-bit `vpmaddubsw` plus `32 * bsums` offset subtraction)
- `bench/cpu/2026-12-02-tmac-prologue-22tps/llama-ir/ggml_gemv_q4_K_8x8_q8_K.s` (366 total insts) and `ggml_gemv_q8_0_4x8_q8_0.s` (207 total insts)

Our emitted AVX2 disassemblies from `target/release/examples/generate`:
- `bench/cpu/2026-12-02-tmac-prologue-22tps/asm/code_select_64rows_entries_avx2.s`
- `bench/cpu/2026-12-02-tmac-prologue-22tps/asm/q8_0_rows2_avx2.s`
- `bench/cpu/2026-12-02-tmac-prologue-22tps/asm/attn_core_i8_group_avx2_inner.s`

### 2.2 Why the prior reader stalled and the four changes that broke past 20 tok/s

All changes sit inside the single projection path (`matmat_q8act` / `NqLinear`) and existing carrier modules; no sibling `gemm_*` API was added, and every `unsafe` kernel keeps its safe twin and bit-exact equality test:

1. **Repacked 32-row and 64-row 4-bit nibble LUT (`src/engine/kern/nq/lut.rs`, `code.rs`, `nq.rs`)**: Instead of expanding every 32-bit sign word bit-by-bit (9 AVX2 instructions per 32 sign terms on Dec 1; 7–8 in the parity pass), load-time repacking groups 32 rows × 4 columns into 32-byte nibble tiles indexed via `vpshufb` against a precomputed 16-entry `CodeLut` (`lo`/`hi` byte halves). Pairing two 32-row panels into a 64-row tile (`code_select_64rows_entries_avx2`) shares every `vbroadcasti128` LUT load across 64 rows. From `asm/code_select_64rows_entries_avx2.s`:
   - Inner loop (`0x121280..=0x1215e8`): **170 instructions per 64 × 32 = 2,048 sign terms** (32 `vpshufb`, 32 `vpand`, 32 `vpaddw`, 24 `vpsrlw`, 16 `vbroadcasti128`, 16 `vpaddb`, 12 `vmovdqu` [8 panel loads + 4 register-pressure spills], 6 misc) = **2.656 instructions per 32 sign terms**.
   - 8-block flush (`0x12103d..=0x1211f8`, once per 16,384 terms): **85 instructions** = `0.166 inst / 32 terms`.
   - **Amortized total**: **2.822 instructions per 32 sign terms** (`0.0882 inst/term`; **0.672 × 10⁹ instructions/token** for the pack's 7.6230e9 sign terms, **3.19× fewer** than Dec 1's 2.144 × 10⁹).
2. **Zero-allocation L1-tiled fused Q8 prologue (`src/engine/kern/nq/prologue.rs`)**: Microbenchmarking (`nq_projection_shape_rate`, `nq_real_pack_rate`) revealed that once the 64-row LUT kernel ran at ~750 Gterm/s across 8 threads, ~63–119 µs per linear (~17.6 ms/token across 252 linears) was serial prologue overhead: 12 heap allocations/zeroings per call, separate `s_pre` `mul_q32` pass, `ones` vector allocation, `code_select_avx2` sum pass, and store-forwarding stalls building `CodeLut`. `NqScratch` (thread-local ~420 KiB) + `prepare_q8_stage` fuses `s_pre` scaling, `absmax`, power-of-two quantization, pure-YMM `LutEntry` construction, and inline group code sums over L1-resident 1,024-element tiles.
3. **Shared QKV `V` and 4-dispatch fused FFN (`src/engine/kern/nq/prologue.rs`, `ffn_fused.rs`, `loader/nq.rs`, `step/cols.rs`)**: `project_qkv_shared_q8_fast` shares `V` across Q/K/V and folds `U_q`/`U_k`/`U_v` in one dispatch. `project_ffn_q8_fused` merges `V_gate` + `V_up` into one dispatch and `U_gate` + `U_up` + `swiglu_lanes8` + `down.s_pre` into one load-balanced dispatch straight into `scratch.t`, eliminating 96 KiB intermediate buffers, the standalone `swiglu_cols` dispatch, and serial `down.s_pre` scaling (398 pool dispatches/token vs 650 before).
4. **Attention and head carrier ports (`src/engine/attn/i8.rs`, `src/engine/chart/x86.rs`)**:
   - `attn/i8.rs`: stack scratch arrays (eliminates 864 heap allocs/token), 4-head GQA band loop (converts `i8` K/V to `f32` once per 4 query heads), 8-chain V accumulators, and skips `exp_f32_avx2(0.0)` when `!any_new_max` (bit-exact).
   - `chart/x86.rs`: `q8_0_rows2_avx2` hoists VNNI via const generic, uses branchless `f16_split_raw` (dropping the 512 KiB `F16_FIXED_TABLE`), and uses 4-lane `i64` SIMD shift-accum with exact `i128` spill; `q6_k_rows2_avx2` ports `llama.cpp`'s unsigned `vpmaddubsw` + `32 * xsum16` offset trick and 2-row tiling.

## 3. Performance gate: phase splits before and after

### 3.1 OVH box (`prefix=1800`, 8 steps, 8 threads, `Q8_0` head, `i8` KV)

`phase_split --target ffn` exits **0** (`dominant term: ffn at 39.2%, ceiling 1.64x`, `split-2k.log`):

| phase | parity pass (ms) | share | now (ms) | share | speedup | ceiling `1/(1−s)` |
|---|---:|---:|---:|---:|---:|---:|
| **ffn** | **32.283** | **47.9%** | **17.816** | **39.2%** | **1.81×** | **1.64×** |
| head (`Q8_0`) | 9.650 | 14.3% | 9.721 | 21.4% | 0.99× | 1.27× |
| attn.core (`i8`) | 8.855 | 13.1% | 6.646 | 14.6% | 1.33× | 1.17× |
| attn.proj_in | 8.698 | 12.9% | 4.173 | 9.2% | 2.08× | 1.10× |
| attn.proj_out | 4.873 | 7.2% | 3.510 | 7.7% | 1.39× | 1.08× |
| norm | 2.367 | 3.5% | 2.682 | 5.9% | 0.88× | 1.06× |
| residual + embed + untraced | 0.654 | 1.0% | 0.911 | 2.0% | — | — |
| **wall / token** | **67.38** | **100%** | **45.46** | **100%** | **1.482×** | |
| NQ projections (`ffn+in+out`) | 45.854 | 68.1% | 25.499 | 56.1% | **1.798×** | 2.28× |
| pool.wait (overlay) | 2.328 | 3.5% | 2.003 | 4.4% | 398 vs 650 calls/tok | |

### 3.2 Laptop target host (`i5-10210U`, 4 threads, `Q6_K` head, `i8` KV)

Logs: `laptop/split-q6k-4t.log` (`prefix=1800` vs Dec 1's `bench/cpu/2026-12-01-nq8b-20tps.md` `prefix=2048`: `i8` KV mean **3.98 tok/s = 251.44 ms/token**, and `F32` run-1 phase breakdown summing to 253.08 ms):

| phase | Dec 1 2k `F32` r1 (ms) | now 2k `i8` soaked (ms) | share | speedup (vs Dec 1 col) | now p=128 cool (ms) | share |
|---|---:|---:|---:|---:|---:|---:|
| **ffn** | **111.874** | **39.501** | **32.3%** | **2.83×** | **34.190** | **38.5%** |
| head (`Q6_K`) | 34.920 | 39.388 | 32.2% | 0.89× | 32.381 | 36.5% |
| attn.core (`i8`, Dec 1 `F32`) | 50.377 | 25.483 | 20.8% | 1.98× | 7.445 | 8.4% |
| attn.proj_in | 36.200 | 7.509 | 6.1% | 4.82× | 6.349 | 7.2% |
| attn.proj_out | 13.665 | 5.196 | 4.2% | 2.63× | 4.369 | 4.9% |
| norm + residual + embed + untraced | 6.037 | 5.380 | 4.4% | 1.12× | 3.974 | 4.5% |
| **wall / token** | **251.44 (`i8` mean)** | **122.46** | **100%** | **2.05×** | **88.71** | **100%** |
| **tok/s** | **3.98** | **8.17** | | **2.05×** | **11.27** | |
| NQ projections (`ffn+in+out`) | 161.739 | 52.206 | 42.6% | **3.10×** | 44.908 | 50.6% |
| pass (trunk w/o head) | 218.154 | 83.069 (12.04 tok/s) | 67.8% | 2.63× | 56.327 (17.75 tok/s) | 63.5% |
| Max RSS | 1.986 GB | 2.255 GiB | | | 2.064 GiB | |

On the laptop, `ffn` (32.3%, ceiling 1.48×) and `Q6_K` `head` (32.2%, ceiling 1.47×) are tied as the top phases at 2k; the 207.26 s single-token-at-a-time prefix loop (`phase_split`) thermally saturates the 15 W package, reducing `Q6_K` head bandwidth from 15.77 GB/s (cool, `prefix=128`) to 12.96 GB/s (soaked, `prefix=1800`).

## 4. Order-balanced paired benchmark and held-out stream (OVH box)

### 4.1 Prose stream (`prompt-2k.txt`, 128 tokens, 8 threads, idle box `load 0.34`)

Three order-balanced rounds (`L,P,P,L` -> 6 runs each, `balanced/{llama,pack}-r{1a..3b}.{err,txt}`):

| slot | order | `llama.cpp` decode (tok/s) | `llama.cpp` prefill | `apeiron` decode (tok/s) | `apeiron` prefill | decode ratio (`pack / llama`) | `apeiron` stdout sha256 |
|---|---|---:|---:|---:|---:|---:|---|
| r1a | L → P | 17.48 | 49.83 | 21.92 (5.839 s) | 56.68 | 1.254× | `41667c173bf5e49d…` |
| r1b | P → L | 17.24 | 45.34 | 22.42 (5.709 s) | 57.00 | 1.300× | `41667c173bf5e49d…` |
| r2a | L → P | 17.31 | 50.00 | 22.48 (5.694 s) | 57.14 | 1.299× | `41667c173bf5e49d…` |
| r2b | P → L | 17.77 | 50.68 | 22.32 (5.734 s) | 56.64 | 1.256× | `41667c173bf5e49d…` |
| r3a | L → P | 16.95 | 50.46 | 22.37 (5.722 s) | 56.80 | 1.320× | `41667c173bf5e49d…` |
| r3b | P → L | 17.23 | 50.22 | 22.39 (5.718 s) | 56.81 | 1.300× | `41667c173bf5e49d…` |
| **mean** | | **17.33** | **49.42** | **22.32** | **56.84** | **1.288×** | all 6 identical |
| range | | 16.95–17.77 | 45.34–50.68 | 21.92–22.48 | 56.64–57.14 | 1.254–1.320× | |

### 4.2 Held-out code stream (`prompt-code.txt`, 2,010 ids, 128 tokens, 8 threads)

As established in `bench/cpu/2026-12-02-parity-pass.md`, `llama.cpp` `Q4_K_M` hits EOS at 29 tokens on `prompt-code.txt`, so only the pack's full 128-token decode is logged (`code/code-r{1,2,3}.{err,txt}`):

| run | prefill (tok/s) | decode (tok/s) | wall (s) | stdout sha256 |
|---|---:|---:|---:|---|
| r1 | 57.33 | 21.98 | 5.823 | `55b6bdde5f6e2caf…` |
| r2 | 57.50 | 21.86 | 5.855 | `55b6bdde5f6e2caf…` |
| r3 | 55.68 | 22.01 | 5.816 | `55b6bdde5f6e2caf…` |
| **mean** | **56.84** | **21.95** | **5.831** | all 3 identical |

Up **1.484×** from `sameday/`'s 14.79 tok/s (14.66–14.91) and **1.513×** from `pair2b/`'s 14.51 tok/s on the same stream.

### 4.3 Bit-exact greedy verification

- 64-token `prompt-2k.txt` (`text-64.txt`, 772 B): sha256 `5c89adf89f54364faa369af0a3bb2fd9d47df6deef8ecdf3d5ca2d09ae768f49` — byte-identical to `bench/cpu/2026-12-02-parity-pass/text-bp0.txt`.
- 128-token `prompt-2k.txt` (`balanced/pack-r{1a..3b}.txt`, 1,796 B): sha256 `41667c173bf5e49d190bcfa6eb4669518718c62ebf844d5ba39c8ad625b882e9` — identical across all 6 runs and to the pre-prologue binary.
- 128-token `prompt-code.txt` (`code/code-r{1,2,3}.txt`, 2,049 B): sha256 `55b6bdde5f6e2caffc5539d8f32ce7f698a67f265885f1d32dfe22c0e4a4bce8` — identical across all 3 runs.

## 5. Ceilings (`model`, counted from disassembly and pack geometry)

Per-token read bytes at `pos = 1800` (`i8` KV = `36 · 8 · (2 · 128 + 8) · 1800` = 136,857,600 B, `src/engine/attn/i8.rs:21`):
- **OVH box** (`Q8_0` head 661.23 MB + NQ 868.22 MB + `i8` KV 136.86 MB): **1,666.30 MB/token**.
- **Laptop** (`Q6_K` head 510.50 MB + NQ 868.22 MB + `i8` KV 136.86 MB): **1,515.58 MB/token**.
- **NQ fold instructions/token**: `238,219,264` 32-term blocks × `2.822` amortized insts/block (`asm/code_select_64rows_entries_avx2.s`) = **0.672 × 10⁹ insts/token** (`0.0968 inst/dense-weight`).

| bound | OVH box (8 vCPU, `Q8_0` head) | Laptop (4C 15 W, `Q6_K` head) |
|---|---|---|
| Spec peak bandwidth | ~204.8 GB/s (8-ch DDR4-3200 EPYC host, shared VM) → 122.9 tok/s | 42.7 GB/s (2-ch DDR4-2666) → 28.17 tok/s (T1 20 tok/s = 71.0% of spec peak) |
| Measured bandwidth (head / total) | 68.02 GB/s (`Q8_0` head) / 85.73 GB/s (`llama.cpp` `Q4_K_M`, 4,946,919,424 B at `pos=1800` per `bench/cpu/2026-12-02-parity-pass.md:210`) → 40.8–51.4 tok/s | **15.77 GB/s cool / 12.96 GB/s soaked** (`Q6_K` head) → **10.41 / 8.55 tok/s** (binding!) |
| Measured NQ fold instruction rate | 0.672e9 / 25.50 ms = 26.35e9 inst/s (3.29e9/vCPU) → 39.2 tok/s NQ-only | 0.672e9 / 52.21 ms = 12.87e9 inst/s (14.96e9 cool; 3.22–3.74e9/core) → 19.2–22.3 tok/s NQ-only |
| Measured decode vs T1 (20 tok/s) | **22.32 tok/s** (+11.6% above 20; 37.19 GB/s effective) | **8.17 tok/s** (**2.45× short of 20**; 95.6% of 8.55 tok/s soaked BW ceiling) |
| Pipeline ceiling on dominant phase | `ffn` 39.2% → 1.64× (36.6 tok/s max) | `ffn` 32.3% → 1.48× (12.1 tok/s max); `head` 32.2% → 1.47× |

Key takeaway: on the laptop, the 64-row nibble LUT eliminates the Dec 1 instruction wall (NQ projections dropped 3.10×, matching the 3.19× instruction reduction from 9.000 to 2.822 insts/32 terms). Reaching 20 tok/s on the 15 W laptop is now blocked by bytes/token: reading 510.5 MB for the `Q6_K` head alone consumes 32.4–39.4 ms (leaving 10.6–17.6 ms for all 36 layers), and total reads (1,515.6 MB/token) exceed 50 ms × 15.8 GB/s = 790 MB/token by 1.92×.

## 6. Gates and non-coverage

| gate | result | log |
|---|---|---|
| `cargo test --workspace --locked` (OVH box) | **1,306 passed, 0 failed**, 96 ignored (94 suites) | `gates/cargo-test-ws.log` |
| `cargo clippy --lib --all-features --locked -- -D warnings` (OVH box) | **PASS** (exit 0, 0 warnings) | `gates/clippy-lib.log` |
| `cargo clippy --lib --tests --all-features --locked -- -D warnings` (OVH box) | lib & lib unit-tests clean; aborted compiling untouched integration test `tests/engine_tap.rs:377` (`clippy::assert_is_empty`) | `gates/clippy-lib-tests.log` |
| `rustfmt --edition 2021 --check` (all modified/new files) | **PASS** | local |
| `python3 tools/check-claims.py` | **PASS** (53/53 graded claims OK) | local |
| `python3 tools/book-check.py` | **PASS** (20 glossary entries, 0 findings) | local |
| `mdbook build book && mdbook test book -L ~/mdbook-libs` (OVH box) | **PASS** (all chapters) | `gates/mdbook-test.log` |
| Line-count rule (`src/engine/kern/nq.rs`, `nq/*.rs` < 1,500 lines) | **PASS** (max 1,495 lines) | local |

Not covered by this receipt:
- **Maintainer gate (`proof/regen.sh`, `lake build`)**: branch `wip/nq-split-2026-12-02` splits `src/engine/kern/nq.rs` into `nq/*.rs`; `proof/regen.sh` `SOURCE_FILES` and the committed extraction have not yet been regenerated with pinned Aeneas/Charon (do not merge to `main` until done).
- **One-path consolidation (`AGENTS.md` § One path)**: `project_q8_fast` / `project_qkv_shared_q8_fast` / `project_ffn_q8_fused` serve single-column (`k = 1`) decode over `NqLinear` while `k > 1` uses `project_with` / `nq_ffn_swiglu_pooled`; unifying prefill (`k > 1`) onto the same thread-local LUT prologue remains future cleanup.
- **VNNI (`VNNI = true`) paths in `chart/x86.rs`**: neither the laptop (i5-10210U) nor the OVH box (EPYC-Milan) exposes `avxvnni`, so `q8_0_rows2_inner::<true>` and `q6_k_rows2_inner::<true>` are not executed here.
- **GPU/SPIR-V tier**: not run (CPU-only task; box lacks GPU and pinned `glslc`).
- **200k context (T1 at 200k) and PPL**: not re-measured; arithmetic is bit-identical to the parity pass, so PPL is unchanged.
- **Laptop M1 RSS**: repacked planes (~868 MB) coexist with mapped `model.nqp` pages, bringing laptop RSS to 2.06–2.26 GiB; advising `MADV_DONTNEED` on the mapped planes after repacking is left as a separate M1 follow-up (requires touching extracted `src/format/nq.rs`).

## 7. Review

Reviewed independently by a fresh `research` subagent (`759d1103-11b6-427a-ad17-a0da4c68e56c`; external `agy` CLI invocations inside the session timed out after 300 s and were cancelled). Refusals raised and fixed:
1. **`src/engine/chart/x86.rs` `i64` scale-dot overflow**: `q8_0_rows2_inner` and `q5_0_rows2_avx2` multiplied `s0 * i64::from(dots[0])` in `i64` before `i128::from(...)`, overflowing for `QuantAct` scales `s >= 2^45`. Fixed by widening to `i128::from(s) * i128::from(dot)` first, and updated `tiled2_equals_scalar` to compare against portable scalar (`fast_avx = false`) with wide scales (`<< 48`).
2. **`src/engine/kern/nq/prologue.rs` and `lut.rs` twins/tests**: removed `unsafe { get_unchecked }` from `prescale_group`, added safe twins `absmax_group_scalar` and `quant_lut_group_scalar` (also wired for non-x86_64), added direct unit tests `absmax_group_avx2_equals_scalar`, `quant_lut_group_avx2_equals_scalar_and_build_lut_scalar`, and `build_lut_avx2_equals_scalar` (`lut.rs`).
3. **`src/engine/attn/i8.rs` test coverage**: expanded `the_vector_source_equals_the_scalar_source` to cover `group = 5` (band + tail) and `(hd = 64, group = 17)` (`> 1024`-lane / `> 16`-group heap fallback).
4. **Receipt precision**: corrected `ggml_vec_dot_q6_K_q8_K.s` loop count from `105` to `99` (`0.387 inst/weight`), `llama.cpp` `Q4_K_M` bandwidth from `87.13` to `85.73 GB/s` (`4,946,919,424 B` at `pos=1800`), `--lib --tests` clippy scope, and Dec-1 F32/i8 baseline labeling.
5. **Open refusals noted (non-blocking for this wip branch)**: VNNI hardware paths unexecuted on non-VNNI CPUs, `k = 1` vs `k > 1` path consolidation, and stale `proof/` extraction pending owner regeneration before any merge to `main`.
