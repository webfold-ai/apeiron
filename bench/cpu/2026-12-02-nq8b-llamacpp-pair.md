# The 8B pair on the box: llama.cpp 16.6 tok/s, the 1.0 b/w pack 10.4, and the reader's 4.7× byte gap

Criterion: **T1** (decode at 2k), with **Q1** as the byte context. Grade: `measured` for the box
pair, the i8 carrier and the 0.6B laptop rows; `model` for the laptop 8B estimate and the port
projection. Result: on the OVH box (8 vCPU EPYC Milan, 32 GiB), llama.cpp at `049326a` decodes
`Qwen3-8B-Q4_K_M` at **16.62 tok/s** (16.32 / 16.56 / 16.99) and the 1.00 b/w pack at **10.44**
(10.53 / 10.24 / 10.55) on the i8 carrier, **10.61** (10.58 / 10.64 / 10.60) on F32, on the same 2k
prompt, 128 tokens, 8 threads. llama.cpp is **1.59×** faster than the matched i8 row while reading
**2.97×** more bytes per token (4.947 GB against 1.668 GB); per byte its kernel sustains
**82.2 GB/s** against the pack reader's **17.4 GB/s**, a **4.7×** gap. Cutting the pack's KV from
F32 to i8 (2.079 → 1.668 GB/token) leaves the wall at 10.44, 1.6% slower and inside the host
variation, so the pack is issue-bound, not bandwidth-bound. The box is not the target device; the
laptop's 8B llama.cpp is unmeasured. The box's i8-matched 4.7× gap applied to the laptop's 6.08 GB/s
gives 28.7 GB/s: **5.8 tok/s** on `Q4_K_M` and **18.8 tok/s** on the pack, 0.94× the target, under
the laptop's measured-stream caps of 6.5 and 21.0. So the measured direction is that llama.cpp is
faster than 3.98 tok/s on the laptop by 1.2–1.6×, not by 5×, and a llama.cpp-class reader on the pack
is close to 20 but still short. The 20 tok/s target is still refused, and the pair says why:
`Q4_K_M` needs **98.9 GB/s**, while the pack needs **30.6 GB/s**, **95.4%** of the laptop's measured
32.06 GB/s stream, against the reader's **6.08** (19%).

Quality is not matched: the pack is 0.999998 b/w, `Q4_K_M` is about 4.9 b/w. This receipt compares
decode speed and bytes, not PPL.

**Later.** The pack's reader and its greedy head default changed after this receipt:
`bench/cpu/2026-12-02-parity-pass.md` re-runs both engines same-day, interleaved in both positions,
at **18.06** (llama.cpp) and **16.21** (pack) tok/s on the prose stream, **1.115×**, against
**1.592×** here. The pack's two changes are 1.392× on the same tree (11.64 → 16.19). The same-day
llama.cpp row is 8.7% faster than the 16.62 here, so this receipt's absolute rows are a slower
window; the ratio is the comparison that carries. The per-byte gap quoted below tightens from 4.72×
to 3.31×.

## 1. Host, build and files

OVH box: AMD EPYC-Milan, 8 vCPU, 1 thread/core, 32,091,960 kB RAM, Ubuntu 24.04, no GPU.

| item | value |
|---|---|
| llama.cpp source | GitHub tarball `049326a00025d00b08cc188ed716b681e984a3f8` |
| build | `Release`, `GGML_NATIVE=ON`, `GGML_LTO=OFF`, `GGML_CPU_REPACK=ON`; `llama-completion --version` prints `0 (unknown)` because the tarball carries no git metadata, so the tarball hash is the pin |
| `Q4_K_M` | 5,027,783,488 B, sha256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| pack | 868,229,312 B file, 868,219,200 factor bytes, sha256 `3930803ac97dd768a21c135c34ef1cf686e6e6477d45a6b69618d72ecb9a94a0` |
| skeleton | 1,329,625,696 B, sha256 `3927454ca530ce26afdcd5dafe78f2d29d5ac006ea09151c8387d973a2ceaa28` |
| prompt | `prompt-2k.txt`, 7,600 B, sha256 `5dadb9ad…`; 1,795 ids in apeiron, 1,802 in llama.cpp |

The 7-token difference is the same 7,600 bytes tokenizing to 1,795 ids in apeiron and 1,802 in
llama.cpp; the KV difference is 0.4% and does not change the comparison.

## 2. The pair

Same prompt, 2k context, 128 output tokens, `APEIRON_THREADS=8` for the pack and `-t 8` for
llama.cpp, three runs each. Weights are the tensors a decode reads: `output.weight` plus the pack,
not `token_embd.weight`, which is a lookup. KV is the mean decode position (1,866 for llama.cpp's
1,802-token prompt, 1,859.5 for apeiron's 1,795). The byte arithmetic is
`bench/cpu/2026-12-02-box-pair/gguf-bytes.py` and its `*-bytes.txt` output.

| engine | format | weights | KV | bytes/token | ms/token | tok/s | GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| llama.cpp | `Q4_K_M` | 4,671,766,528 | 275,152,896 | 4,946,919,424 | 60.2 | **16.62** | **82.2** |
| apeiron | 1.0 b/w pack, F32 KV | 1,530,677,568 | 548,388,864 | 2,079,066,432 | 94.3 | **10.61** | **22.1** |
| apeiron | 1.0 b/w pack, i8 KV | 1,530,677,568 | 137,097,216 | 1,667,774,784 | 95.8 | **10.44** | 17.4 |
| apeiron | 1.0 b/w pack, F32 KV, `APEIRON_ATTN_TILE=0` | 1,530,677,568 | 548,388,864 | 2,079,066,432 | 93.0 | **10.75** | 22.4 |

Runs:

| row | tok/s |
|---|---|
| llama.cpp `Q4_K_M` | 16.32 / 16.56 / 16.99 |
| apeiron F32 | 10.58 / 10.64 / 10.60 |
| apeiron i8 | 10.53 / 10.24 / 10.55 |
| apeiron exact | 10.85 / 10.65 |

Prefill: llama.cpp 48.4 tok/s (45.1–50.1), apeiron 56.9 tok/s (56.0–57.6) on F32 KV and 55.3 on i8.
The pack's prefill is 1.18× llama.cpp's on this host; decode is the T1 phase and goes the other way.

The i8 carrier cuts the bytes/token by 19.8% and the wall is 1.6% slower (10.44 against 10.61), so
the reader is issue-bound. The exact attention path is 1.3% faster (10.75 against 10.61), so the
tile is not the box's decode bottleneck either. The first i8 pass hit one 2.99 tok/s host transient
and is kept as `apeiron-i8-r*.log`; the clean re-run is `apeiron-i8b-r*.log`.

## 3. The 4.7× per-byte gap

`82.2 / 17.4 = 4.72` on the matched i8 carrier; `4.947 / 1.668 = 2.97`; `2.97 / 4.72 = 0.63`, and
`1 / 0.63 = 1.59`. On the F32 carrier the gap is `82.2 / 22.1 = 3.73`, the byte ratio
`4.947 / 2.079 = 2.38`, and the product is 1.57 tok/s. The pack reads 2.4–3.0× fewer bytes and
loses because its reader is 3.7–4.7× slower per byte. That is the same direction as the laptop's
instruction bound: 9 instructions per 32 terms, 2.144e9 instructions per token, and 3.24× the whole
50 ms budget at the 13.3e9 instructions/s the same kernel sustains
(`bench/cpu/2026-12-01-nq8b-20tps.md` §3). The box does not have a second instruction count; the
per-byte ratio is the measured form of the same deficit.

## 4. The laptop row is a model

On the laptop the pack decodes at **3.977 tok/s** with 1,529,729,216 B/token (i8 KV, `Q6_K` head),
or **6.08 GB/s** (`bench/cpu/2026-12-01-nq8b-20tps.md` §4 for the rate, §3 for the byte row). Three
ways to bound llama.cpp's 8B `Q4_K_M` there:

| bound | rate | tok/s on 4.947 GB |
|---|---:|---:|
| box i8-matched per-byte ratio (4.72×) applied to 6.08 GB/s | 28.7 GB/s | 5.8 |
| box F32 per-byte ratio (3.73×) applied to 6.08 GB/s | 22.7 GB/s | 4.6 |
| laptop measured 32.06 GB/s stream | 32.06 GB/s | 6.48 |
| laptop spec peak 42.656 GB/s | 42.656 GB/s | 8.62 |

So the laptop's 8B llama.cpp is unmeasured but bounded at **4.6–8.62 tok/s**; at the measured
stream that is **4.6–6.48 tok/s**, a **1.2–1.6×** win over 3.98, not a route to 20. The 8B run on
the laptop is the one measurement this receipt does not have: no standard-quant 8B GGUF is on the
laptop, so the box run is the substitute, not the laptop result.

For 20 tok/s: `Q4_K_M` needs `20 × 4.947 = 98.9 GB/s`, above the 42.656 GB/s spec peak, so no kernel
reaches T1 on that format on this laptop. The pack needs
`20 × 1.529729216 = 30.59 GB/s`, which is 95.4% of the measured 32.06 GB/s stream; the reader's 6.08
is 19% of the stream and 5.03× short of the target. A reader that matched the box's i8 per-byte gap
would reach 28.7 GB/s, or **18.8 tok/s** on the pack — 0.94× the target, not 1.0×. So the port is
necessary and nearly sufficient: it leaves a 6% gap between the box's measured per-byte ratio and
the laptop's 95.4%-of-stream requirement.

## 5. The 0.6B laptop rows

The only models llama.cpp can load on the laptop are two 0.6B GGUFs: 2k prompt, 40 tokens, threads
4, `Q8_0` three runs and `F16` two. Both have a tied head, so the payload is the read. Bytes include
the F16 KV read at 1,822 positions (28 layers, 8 KV heads, 128 dim, 114,688 B/position).

| engine | model | weights | KV | bytes/token | ms/token | tok/s | GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| llama.cpp | 0.6B `Q8_0`, tied head | 633,495,552 | 208,961,536 | 842,457,088 | 74.9 | 13.36 | 11.3 |
| llama.cpp | 0.6B-Base `F16`, tied head | 1,192,230,912 | 208,961,536 | 1,401,192,448 | 92.2 | 10.85 | 15.2 |
| apeiron (cited, not rerun) | 0.6B v3 fixture, 32 output tokens | 219,121,840 | — | 219,121,840 | 46.7 | 21.42 | 4.69 |

The fixture row is `bench/cpu/1794813322-q8-head-fixture.md` §1: 53,815,472 B pack + 165,306,368 B
`Q8_0` head, prompt "The capital of France is", `--n 32`, `performance` governor. The llama.cpp rows
were run under `powersave`; the fixture is not a like-for-like row and is not presented as one.

Two things survive. The laptop llama.cpp's bytes/s rises with the read (11.3 → 15.2 GB/s), so the
0.6B is not a per-byte proxy for the 8B. And the fixture's tok/s advantage is its 3.8–6.4× smaller
read than the two llama.cpp rows: its reader is 4.69 GB/s, slower per byte than every llama.cpp row
here.

## 6. What this does not cover

- The box is not the target device. Its memory bandwidth is not characterized; 82.2 GB/s is an
  effective rate, not a STREAM number.
- Quality is not matched (1.0 against ~4.9 b/w), and no PPL is run for `Q4_K_M`.
- The laptop's 8B llama.cpp is unmeasured; 4.6–8.62 is `model`.
- 128 decode tokens at 2k only. No 200k: the box can hold the i8 KV (14.7 GB at 200k) but a 200k
  prefill is about an hour at 56 tok/s.
- The box's i8 row matches llama.cpp's F16 KV; the F32 row is the control and shows the KV width
  does not move the wall.
- The box's `generate` binary was built 2026-12-01 09:32, before the count/fold commit; the engine
  step path that this receipt times is unchanged by that commit.

## 7. Commands and logs

```sh
# on the box, under ~/bin/adg
~/box-build-llama.sh
~/box-bench.sh
~/box-bench-i8.sh
```

Logs and scripts: `bench/cpu/2026-12-02-box-pair/` (`llamacpp-q4km-r{1,2,3}.log`,
`apeiron-tile-r{1,2,3}.log`, `apeiron-tile0-r{1,2}.log`, `apeiron-i8b-r{1,2,3}.log`,
`apeiron-i8-r{1,2,3}.log`, `box-provenance.txt`, `gguf-bytes.py`, `laptop-bytes.txt`,
`q4km-bytes.txt`, `box-*.sh`). Laptop 0.6B:
`bench/cpu/2026-12-01-20tps-logs/llamacpp-06b-r{1,2,3}.log`,
`llamacpp-06b-f16-r{1,2}.log`, `llamacpp-06b-t{1,8}.log`, `llamacpp-nq8b-refusal.log`.
