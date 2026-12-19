# Laptop CPU head-to-head: Qwen3-0.6B-Q8_0 (AVX2 without AVX-VNNI) trails llama.cpp on dense Q8_0 decode (0.75×) and prefill (0.22×) while using 44 MiB less RAM

Criterion: **T1** (CPU decode) and **M1** (laptop memory). Grade: `measured` for every wall time, rate, RSS, split, and greedy SHA-256; `model` for the bandwidth ceiling.

Result (`Intel Core i5-10210U`, 4 threads, `APEIRON_KV_CARRIER=f32`, 513-token prompt + 128 generated tokens, 6 order-balanced paired rounds vs `llama.cpp` `049326a`):
- **Unthrottled rounds (`r1a..r3a`, 5 pairs)**: `apeiron` decodes at **16.40 tok/s** mean (median 16.64, range 15.37–16.81) against `llama.cpp` at **21.80 tok/s** mean (median 21.99, range 19.19–25.03) — **`0.753×`** (`llama.cpp` is **1.33× faster**). Prefill averages **23.88 tok/s** vs **110.28 tok/s** (**`0.217×`**; `llama.cpp` is **4.62× faster** without AVX-VNNI).
- **All 6 rounds (`r1a..r3b`, including round `r3b` where 15 W thermal throttling hit both engines)**: `apeiron` decodes at **14.50 tok/s** mean (median 16.54, range 5.01–16.81) vs `llama.cpp` at **19.28 tok/s** mean (median 21.35, range 6.69–25.03) — **`0.752×` mean / `0.774×` median**; prefill **21.93** vs **97.53 tok/s** (**`0.225×`**).
- **Memory & agreement**: `apeiron` uses **871.0–875.8 MiB** max RSS (`891,888–896,816 KiB`) vs `llama.cpp` **919.1–919.8 MiB** (`941,196–941,840 KiB`, **~44 MiB lower**). Both engines are 100% deterministic across all 6 runs and match word-for-word over the first **95 characters**, diverging only on space-before-period formatting (`.` vs ` .`) and the final clause (`and in` vs `; he starred alongside...`).

This closes no criterion and is reported alongside our AVX-VNNI dense GGUF wins (`bench/cpu/1792648053-qwen08b-q8-cpu.md`, `1.80× tg128` / `2.24× pp512` on i9-14900KF) and our OVH 8B NanoQuant win (`bench/cpu/2026-12-02-tmac-prologue-22tps.md`, `22.32 vs 17.33 tok/s = 1.288×`): on non-VNNI AVX2 hardware, `apeiron` wins on 1.00 b/w packed models, while dense un-repacked `Q8_0` prefill (`kcols` without VNNI) trails `llama.cpp` by 4.5–4.6×.

## 1. Host, model, and commands

| item | value |
|---|---|
| Host CPU | Intel Core i5-10210U (4 cores / 8 threads hardware, 15 W TDP, 6 MB L3, AVX2/FMA/BMI2, no AVX-VNNI) |
| Host RAM | 6.6 GiB |
| `apeiron` commit & binary | `885ac8b77523aa466f7cae18ea9707763ccd6ce4`, `target/release/examples/generate` (`APEIRON_THREADS=4`, `APEIRON_KV_CARRIER=f32`) |
| `llama.cpp` commit & binary | `049326a`, `/home/lucas/llama.cpp/build/bin/llama-completion` (`SSE3=1 SSSE3=1 AVX=1 AVX2=1 F16C=1 FMA=1 BMI2=1 LLAMAFILE=1 OPENMP=1 REPACK=1`, `-t 4`) |
| Model GGUF | `~/models/qwen3-0.6b-q8/Qwen3-0.6B-Q8_0.gguf` (`639,446,688` B, sha256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`) |
| Tokenizer | `~/models/qwen3-0.6b-base-e8/tokenizer.json` (`7,031,645` B, sha256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`) |
| Prompt | `bench/cpu/2026-12-02-laptop-head-to-head/prompt-513tok.txt` (`2,000` B, sha256 `2126662ffb9d11c3c8cb0abf1e4ecea7752d43c39c57061f216f266dce8c07b4`, 513 tokens in both engines) |

```sh
# apeiron
/usr/bin/time -f "rss_kib=%M wall=%e" env APEIRON_THREADS=4 APEIRON_KV_CARRIER=f32 \
  target/release/examples/generate \
  --model ~/models/qwen3-0.6b-q8/Qwen3-0.6B-Q8_0.gguf \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --n 128 < bench/cpu/2026-12-02-laptop-head-to-head/prompt-513tok.txt

# llama.cpp (exact greedy flags)
/usr/bin/time -f "rss_kib=%M wall=%e" \
  ~/llama.cpp/build/bin/llama-completion \
  -m ~/models/qwen3-0.6b-q8/Qwen3-0.6B-Q8_0.gguf \
  -f bench/cpu/2026-12-02-laptop-head-to-head/prompt-513tok.txt \
  -n 128 -c 2048 -t 4 --temp 0 --top-k 1 --no-conversation --no-display-prompt
```

All raw logs live in `bench/cpu/2026-12-02-laptop-head-to-head/{ape,llama}-r{1a..3b}.{err,meta,txt}` and `phase_split-cool.log`.

## 2. Paired runs (`L -> A` and `A -> L`, 3 alternating pairs)

`llama.cpp` reports `prompt eval time` over 513 tokens and `eval time` over 127 runs; `apeiron` reports 513 prompt tokens and 128 decoded tokens. Round `r3b` suffered severe 15 W thermal throttling on both engines back-to-back (`llama` dropped from 22.05 to 6.69 tok/s; `apeiron` from 16.81 to 5.01 tok/s).

| round | order | `llama.cpp` pp513 (tok/s) | `llama.cpp` tg128 (tok/s) | `llama.cpp` RSS | `apeiron` pp513 (tok/s) | `apeiron` tg128 (tok/s) | `apeiron` RSS | tg ratio (`ape / llama`) | pp ratio (`ape / llama`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r1a | L -> A | 142.42 | 25.03 | 919.7 MiB | 26.01 | 16.43 | 875.8 MiB | 0.656× | 0.183× |
| r1b | A -> L | 93.50 | 19.19 | 919.1 MiB | 21.84 | 15.37 | 871.0 MiB | 0.801× | 0.234× |
| r2a | L -> A | 96.71 | 21.99 | 919.8 MiB | 23.80 | 16.76 | 875.7 MiB | 0.762× | 0.246× |
| r2b | A -> L | 107.17 | 20.72 | 919.6 MiB | 23.85 | 16.64 | 875.6 MiB | 0.803× | 0.223× |
| r3a | L -> A | 111.62 | 22.05 | 919.7 MiB | 23.90 | 16.81 | 875.6 MiB | 0.762× | 0.214× |
| r3b (throttled) | A -> L | 33.76 | 6.69 | 919.2 MiB | 12.15 | 5.01 | 875.5 MiB | 0.749× | 0.360× |
| **mean (all 6)** | | **97.53** | **19.28** | **919.5 MiB** | **21.93** | **14.50** | **874.9 MiB** | **0.752×** | **0.225×** |
| **median (all 6)** | | **101.94** | **21.35** | **919.6 MiB** | **23.83** | **16.54** | **875.6 MiB** | **0.774×** | **0.234×** |
| **mean (r1a..r3a)** | | **110.28** | **21.80** | **919.6 MiB** | **23.88** | **16.40** | **874.7 MiB** | **0.753×** | **0.217×** |
| **median (r1a..r3a)** | | **107.17** | **21.99** | **919.7 MiB** | **23.85** | **16.64** | **875.6 MiB** | **0.757×** | **0.223×** |

## 3. Cool phase split, ceiling, and greedy determinism

A cool 16-step `phase_split` at `prefix=128` (`phase_split-cool.log`, `F32` KV, 4 threads) measured **44.25 ms/token (22.60 tok/s)** before sustained prefill heated the 15 W chassis:
- `ffn`: 16.690 ms (37.7%, dominant, ceiling 1.61×)
- `head`: 10.152 ms (22.9%)
- `attn.proj_in`: 7.817 ms (17.7%)
- `attn.core`: 4.515 ms (10.2%)
- `attn.proj_out`: 3.958 ms (8.9%)
- `norm` + `residual` + `embed` + `untraced`: 1.117 ms (2.5%)

**Ceilings (`model`)**: `Qwen3-0.6B-Q8_0.gguf` is `639,446,688` B total. On 2-ch DDR4-2666 (`42.7 GB/s` spec peak, ~15.8 GB/s cool sustained on this 15 W chassis per `bench/cpu/2026-12-02-tmac-prologue-22tps.md`), the bandwidth upper bound is ~`66.8 tok/s` at spec peak and ~`24.7 tok/s` at 15.8 GB/s; dense `kcols` without AVX-VNNI also pays scalar-like int8×int8 unpack pressure across 4 threads during 513-token prefill.

**Greedy outputs**:
- `apeiron`: SHA-256 `f2f4423a11d8e54b…` identical on all 6 runs (`ape-r{1a..3b}.txt`).
- `llama.cpp`: SHA-256 `a2001792de98a814…` identical on all 6 runs (`llama-r{1a..3b}.txt`).
- Common prefix length between the two outputs: **95 characters** (`ten by Simon Stephens ; he was also in the episode " The Last of the Old Man " of the same play`), followed by matching facts across 2001, 2002, and 2004 with punctuation-spacing (` .` vs `.`) and final-clause divergence.
