# The 8B parity pass: the folded reader and the dense head take the pack from 1.59× to 1.12× behind llama.cpp; 16.21 against 18.06 tok/s

Criterion: **T1** (decode at 2k), with **Q1** as the byte context. Grade: `measured` for the pair,
the split, the head A/B and the byte and term counts; `tested` for the reader's equality with its
twin and for the head's argmax; `model` for the 8 → 7 uop count, the uop-per-cycle reading and the
per-part attribution below. Host: OVH box (AMD EPYC-Milan, 8 vCPU, 2.4 GHz, 32 GiB, no GPU, no
AVX-512, no AVX-VNNI), `APEIRON_THREADS=8`, i8 KV carrier, 128 greedy tokens. Result: with both
engines interleaved in both positions over four runs, llama.cpp at `049326a` decodes
`Qwen3-8B-Q4_K_M` at **18.06 tok/s** (17.68 / 18.19 / 18.23 / 18.14) and the 1.00 b/w pack at
**16.21** (16.29 / 16.34 / 16.19 / 16.00), **1.114× faster**. The pack's two changes are the greedy
head's default moving from the bit-plane argmax to the dense `Q8_0` reader and the blocked sign
reader taking the equal-scale runs its `CodeTerms` already computed; together they measure
**11.64 → 16.19 tok/s (1.392×)** on the same tree in the pair2b window, and the pack's gap to
llama.cpp narrows from **1.59×** (Dec-1 pair, 16.62 / 10.44) to **1.114×**. The arithmetic is
unchanged — the head returns the same argmax and the reader is bit-equal to its twin — so no quality
or rate number moves. This receipt closes no criterion: 16.21 is **81%** of T1's 20 tok/s, the box is
not the target device, and the measured head and KV excesses (9.4 ms at llama.cpp's average rate)
exceed the 6.3 ms gap; the projection fold is within llama.cpp's own range, so the head and the i8
attention are the terms to attack.

## 1. Host, files and command

| item | value |
|---|---|
| pack | `~/models/nq8b-v4-s0/model.nqp`, 868,229,312 B, 868,219,200 factor bytes, sha256 `3930803ac97dd768a21c135c34ef1cf686e6e6477d45a6b69618d72ecb9a94a0` |
| rate | 0.999998 b/w, 252 linears, rank sum 667,424, **7.6230e9** sign terms/token, 13.892 GFLOP dense equivalent (`nq_stats`) |
| skeleton | `~/models/nq8b-v4-s0/skeleton.gguf`, 1,329,625,696 B, sha256 `3927454ca530ce26afdcd5dafe78f2d29d5ac006ea09151c8387d973a2ceaa28` |
| `Q4_K_M` | `~/models/qwen3-8b-q4km/Qwen3-8B-Q4_K_M.gguf`, 5,027,783,488 B, sha256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`; the Dec-1 receipt's artifact, re-downloaded for the same-day row |
| prompt | `prompt-2k.txt`, 7,600 B, sha256 `5dadb9adb2b2f46c498991323a20d0487bb07d6fdb744a6a964da8df4783f6f1`, 1,795 ids in apeiron and 1,802 in llama.cpp |

```sh
APEIRON_THREADS=8 APEIRON_KV_CARRIER=i8 target/release/examples/generate \
  --model ~/models/nq8b-v4-s0/skeleton.gguf --pack ~/models/nq8b-v4-s0/model.nqp \
  --tokenizer ~/models/qwen3-8b/tokenizer.json --n 128 < prompt-2k.txt

llama-completion -m ~/models/qwen3-8b-q4km/Qwen3-8B-Q4_K_M.gguf -p "$(cat prompt-2k.txt)" \
  -n 128 -c 2048 -t 8 --temp 0 -st

# before/after: before is src/engine/{kern/nq,step}.rs at c53d906a, after is this tree's
# grouped reader + dense head with the 8-uop selector
APEIRON_THREADS=8 APEIRON_KV_CARRIER=i8 ~/bin/generate-{before,after} \
  --model ~/models/nq8b-v4-s0/skeleton.gguf --pack ~/models/nq8b-v4-s0/model.nqp \
  --tokenizer ~/models/qwen3-8b/tokenizer.json --n 128 < prompt-2k.txt

# the split and the head A/B
APEIRON_THREADS=8 APEIRON_KV_CARRIER=i8 APEIRON_BITPLANE={0,1} \
  target/release/examples/phase_split --model ~/models/nq8b-v4-s0/skeleton.gguf \
  --pack ~/models/nq8b-v4-s0/model.nqp --steps 8 --prefix 1800 [--target ffn]

# the selector A/B (after/lut are the 8- and 7-uop forms) and the thread sweep
APEIRON_THREADS={6,7,8} APEIRON_KV_CARRIER=i8 ~/bin/generate-{after,lut} \
  --model ~/models/nq8b-v4-s0/skeleton.gguf --pack ~/models/nq8b-v4-s0/model.nqp \
  --tokenizer ~/models/qwen3-8b/tokenizer.json --n 128 < prompt-2k.txt

# the head's greedy text, 64 tokens
APEIRON_BITPLANE={0,1} APEIRON_THREADS=8 APEIRON_KV_CARRIER=i8 \
  target/release/examples/generate --model ~/models/nq8b-v4-s0/skeleton.gguf \
  --pack ~/models/nq8b-v4-s0/model.nqp --tokenizer ~/models/qwen3-8b/tokenizer.json \
  --n 64 < prompt-2k.txt > text-bp{0,1}.txt 2> text-bp{0,1}.err

# the pack geometry
target/release/examples/nq_stats --pack ~/models/nq8b-v4-s0/model.nqp
```

`prompt-code.txt` is the first 7,600 B of `src/format/bpe.rs`, sha256
`3619db7897d818eec90565e07f5a98becdca2d4a46f17fd6f80bc2350c78312c`, 2,010 ids. The `nq_stats` rows
for this pack are `nq-stats-v4-s0.out`; its 13.892 GFLOP dense equivalent is 6.946e9 weights. The
pack's 6,945,767,424 fitted weights (`bench/cpu/1796019241-nq8b-share-logs/box-convert.out:10`) are
the `Q4_K_M` GGUF's 6,946,075,648 non-head elements (`q4km-elems.txt`) to 0.004%.

The `before` rows are `src/engine/{kern/nq,step}.rs` at `c53d906a`; `after` is this tree. Logs:
`bench/cpu/2026-12-02-parity-pass/balanced/` (the pair), `sameday/` (the first window),
`head-ab/` (the head), `lut-ab/`, `lut-ab-rev/` (the selector, both orders), `final-split/` (the
post-change split),
`before-split-{2k,ctx0}.log` (the Dec-1 tree), `pair2b/` (the before/after window) and the untagged
`{before,after}-prompt-{2k,code}.log` (its first, single-run window).

## 2. The pair: order-balanced, same day

The first same-day window ran llama.cpp first in every round: 17.55 / 17.23 / 17.25 against
15.17 / 15.08 / 14.65, **1.159×**. It is kept as `sameday/`, not used as the estimate: the pack's
three rows sit 8% below its next window while llama.cpp's sit 4% below, and the order was fixed
(llama first, after the 5 GB re-download). The balanced design alternates the order inside each
round, so each engine runs first once and second once:

| round | first | tok/s | second | tok/s |
|---|---|---:|---|---:|
| 1 | llama.cpp | 17.68 | pack | 16.29 |
| 1 | pack | 16.34 | llama.cpp | 18.19 |
| 2 | llama.cpp | 18.23 | pack | 16.19 |
| 2 | pack | 16.00 | llama.cpp | 18.14 |
| **mean** | | **18.06** | | **16.21** |

Per-position ratios 1.085, 1.113, 1.126, 1.134; **mean 1.115**. Prefill: llama.cpp 45.2–50.1 tok/s,
pack 56.6–57.3 (1.19× on the means). The code stream is not a llama.cpp row: `Q4_K_M` stops at 29 tokens on it
(EOS), so only the 1,795-id prose stream is compared; the pack's code row is 14.79 tok/s
(14.66 / 14.91 / 14.79) in `sameday/`.

The two changes, measured as the before/after binaries over two runs per cell, the order alternating
between the rounds (before first in round 1, after first in round 2):

| stream | before tok/s | after tok/s | ratio |
|---|---:|---:|---:|
| prose, 1,795 ids | 11.64 (11.80 / 11.47) | **16.19** (16.19 / 16.19) | **1.392** |
| code, 2,010 ids | 11.25 (11.23 / 11.27) | 14.51 (14.49 / 14.52) | 1.289 |

The first window's absolute rows are 14.97 (mean) and the balanced window's are 16.21; the direct
1.392× is same-window and is the change's estimate. Against the Dec-1 pair the pack's gap shrinks
from 16.62/10.44 = **1.592×** to 18.06/16.21 = **1.114×** (the mean of the four per-position ratios
is 1.115); the ratio of ratios is 1.429, against the 1.392 direct measurement, inside the host's
window-to-window drift. The final tree adds the
`len == n` guard in `selected_rows` and the short-length test; `~/bin/generate-final` decodes the 2k
prose at **16.11 tok/s** (one run, `final-2k.log`), 0.5% below the 16.19 pair mean and not resolved
as a change by one run.

## 3. The head default: 27.04 → 9.39 ms

`head_greedy_state` reads `output.weight` (622.3 M `Q8_0` weights, 661,225,472 B) either through the
bit-plane argmax or through `matvec_q8act`; both return the same argmax
(`bitplane_argmax_equals_dense_argmax`), so the choice is a time dial. Same tree, same window, 2k,
8 threads, 8 steps (`head-ab/bp{0,1}.log`):

| head kernel | ms/token | head ms/token | head share |
|---|---:|---:|---:|
| bit-plane argmax (old default) | 86.73 | 27.042 | 31.2% |
| dense `Q8_0` reader (new default) | **66.47** | **9.385** | 14.1% |

The head is **2.88×** slower on the bit-plane path; the token is 1.305×. The path reads 18/34 of the
`Q8_0` bytes, so it is the narrower read; the bit-plane decode is the slower kernel, so the byte
saving buys no time. The dense head runs at 70.5 GB/s, the nearer-bandwidth path. The greedy text is
identical under both kernels on the 8B at 2k: `text-bp1.txt` and `text-bp0.txt` are both 772 B and
`cmp` equal, 64 greedy tokens each (`text-bp{0,1}.err`).

## 4. The blocked reader: equal-scale runs and a 7-uop selector

`CodeTerms::new` already computed `group`, the run of aligned 32-block blocks sharing one scale
(`uniform_group`, bounded at `254·group ≤ 32767`), and the wide column tile used it; the blocked
reader that serves decode (`selected_rows` → `code_select_rows_avx2` → `code_select_block_avx2`)
did not. It now does: a run folds its pair sums in `i16` and pays one
`vpmaddwd`/`vpsllvd`/`vpaddd` per row per run instead of one per block, and the final aligned run
may be shorter than `group` (the 8B's ranks are 2,016–3,328, so 63–104 blocks; most rows end in a
partial run). The per-block chain remains for `group == 1` and a one-block remainder. The selector
inside the chain also changed: the `vpand` result is one of `0, 1, 2, 4, 8` per byte, so a 16-entry
`vpshufb` table maps any set bit to one, replacing the compare-and-mask pair a `min(x, 1)` spelling
lowers to. The count is **8 → 7 uops per 32 terms per row** under the port model; this receipt
carries no disassembly, so the count and the port attribution are `model`, not `measured`.

The result is bit-equal to `code_select_rows_twin` over every row count 1..=8, lengths 64–4,096,
both exponent bases, a 19-block final run and a one-block tail
(`the_grouped_block_source_equals_the_per_row_source`); a length shorter than the activation falls
back to the twin and stays bit-equal (`a_short_length_falls_back_to_the_per_row_source`);
`the_blocked_code_source_equals_the_per_row_source` still passes. The 7-uop form was A/B'd against
the 8-uop one, interleaved, three rounds (`lut-ab/`):

| round | 8 uops (tok/s) | 7 uops (tok/s) | ratio |
|---|---:|---:|---:|
| 1 | 16.21 | 16.32 | 1.007 |
| 2 | 15.95 | 16.28 | 1.021 |
| 3 | 16.05 | 16.25 | 1.012 |
| **mean** | **16.07** | **16.28** | **1.013** |

The order was 8-uop first in every round, so the run repeated with the 7-uop binary first
(`lut-ab-rev/`):

| round | 7 uops (tok/s) | 8 uops (tok/s) | ratio |
|---|---:|---:|---:|
| 1 | 16.20 | 15.91 | 1.018 |
| 2 | 16.33 | 16.33 | 1.000 |
| 3 | 16.38 | 15.79 | 1.037 |
| **mean** | **16.30** | **16.01** | **1.018** |

**+1.3% and +1.8%** in the two orders; the 7-uop binary is 16.28–16.30 in either position, the
8-uop binary 16.01–16.07, so the gain is not the order. It is not the 12% the 8 → 7 count suggests:
on the model, the second `vpshufb` is a shuffle-port op and the first is already there, so the port
pressure moves rather than disappears. The fold is not purely uop-bound; the 7-uop form is kept
because it wins both orders and the arithmetic is identical.

## 5. The post-change split

2k, i8 KV, 8 threads, 8 steps after a 1,800-token prefix (`final-split/split-2k-r2.log`; r1 is
69.57 ms, a 3% host spread, same shares):

| phase | ms/token | share | ceiling `1/(1−s)` |
|---|---:|---:|---:|
| ffn | 32.283 | 47.9% | 1.92 |
| norm | 2.367 | 3.5% | 1.04 |
| residual | 0.523 | 0.8% | 1.01 |
| attn.proj_in | 8.698 | 12.9% | 1.15 |
| attn.core | 8.855 | 13.1% | 1.15 |
| attn.proj_out | 4.873 | 7.2% | 1.08 |
| head | 9.650 | 14.3% | 1.17 |
| pool.wait (overlay) | 2.328 | 3.5% | overlay |
| untraced | 0.118 | 0.2% | |

`phase_split --target ffn` exits 0 at share 47.3–47.9%, ceiling 1.90–1.92×. The NQ fold
(ffn + proj_in + proj_out) is 45.854 ms, 68.1% of 67.38; at 7.6230e9 terms that is
**166.2e9 terms/s**, 20.8e9 per core, **8.66 terms/cycle/core** at 2.4 GHz. The Dec-1 tree's split
(`before-split-2k.log`) was 94.48 ms with ffn 39.443, head 27.025 and the fold 56.891 (60.2%): the
fold fell 19.4% and the head 64.3% between the windows, and the head's share fell from 28.6% to
14.3%.

## 6. Where the 1.114× lives

Both engines, per-token bytes and the measured wall:

| item | llama.cpp `Q4_K_M` | pack |
|---|---:|---:|
| weights (head included) | 4,671,766,528 | 1,530,677,568 |
| KV | 275,152,896 | 137,097,216 |
| total | 4,946,919,424 | 1,667,774,784 |
| ms/token | 55.37 | 61.71 |
| GB/s | **89.3** | 27.0 |
| head bytes (row) | 510,504,960 | 661,225,472 |
| head ms | 5.71 at 89.3 GB/s | **9.385** measured (70.5 GB/s) |
| KV ms | 3.08 at 89.3 GB/s | **8.855** measured (15.5 GB/s) |

llama.cpp's 4.947 GB at 89.3 GB/s accounts for its whole wall, so 89.3 is its average rate. The
pack's per-part rates are not uniform: the fold is **18.9 GB/s** (issue-bound at 8.66 terms/cycle),
the head 70.5, the attention 15.5 (compute-bound; its AVX2 body runs eight-position tiles and eight
independent dot chains, ~1.1 uops per term). The 61.71 ms wall is the four untraced 128-token runs;
the KV row and the fold are the 8-step traced split (`final-split/`, 67.38 ms with trace overhead),
and the head row is the separate 8-step head A/B (`head-ab/bp0.log`, 66.47 ms). Charging both
engines' head and KV at llama.cpp's average 89.3 GB/s isolates the two structural losses:

- **head +3.7 ms**: 661.2 MB at 89.3 is 7.40 ms, against 9.385 measured (1.98 ms above the byte
  rate), plus 150.7 MB more bytes than llama.cpp's `Q6_K` head (1.69 ms).
- **attention +5.8 ms**: 137.1 MB at 89.3 is 1.53 ms, against 8.855 measured (7.32 ms above the byte
  rate), less the 1.55 ms llama.cpp spends on its 138.1 MB larger `F16` KV.

The 9.5 ms is an attribution at llama.cpp's average rate, against the measured 6.3 ms gap;
llama.cpp's own norm and the pack's fold absorb the difference. The fold is not separable from that
arithmetic as the loss: llama.cpp has at most 46.6 ms for its 6.946e9 non-head linear weights after
its head and KV are charged, so its projection rate is **at least** 149.1e9 weights/s (its norm sits
inside that remainder, so the true rate is higher). The pack folds 7.623e9 sign terms in 45.85 ms
(166.2e9/s), 151.5e9 dense-equivalent weights/s; the r1 split is 47.88 ms (145.1e9) and the
`--target ffn` run is 44.69 ms (155.4e9), so the pack's traced fold spans 145.1–155.4e9. llama.cpp's
≥149.1e9 has no measured upper bound, so the ranges overlap but neither projection loop is isolated
as the loss. **The head and attention are the measured excesses; the fold's deficit cannot be
bounded from these runs.** The head's 8.5 bits/weight against llama.cpp's 6.56 is a quality choice,
not a kernel deficit: the bit-plane head is the narrower carrier and is 2.88× slower.

## 7. What remains

- **Attention** is the one bit-exact lever left: the AVX2 body converts the same K and V code rows to
  `f32` once per query group (`group = 4`), so each row is converted four times per token. Hoisting
  that conversion across the group loop, with the dot order unchanged, is bit-identical to the
  scalar twin and is projected at 20–30% of 8.855 ms; it is not implemented here. Even the
  attention's top end (2.7 ms) leaves 3.6 ms, **1.07×** short.
- **The head** cannot be narrowed at a lower cost: a 4-bit head changes every score, and the `Q8_0`
  head is the pack's quality anchor; the bit-plane head reconstructs the same `Q8_0` values and
  returns the same argmax, but it is a 2.88× time loss. Its `round_logit` narrows to `i64` without
  `matvec_q8act`'s checked conversion; that is pre-existing, and the dense default takes it off the
  greedy path.
- **T1** is refused on the target device: the laptop's 8B pack row is 3.98 tok/s
  (`bench/cpu/2026-12-01-nq8b-20tps.md`), 5.0× short of 20 and 4.0× short of the 16 tok/s at 200k,
  and the box's 16.21 is a different host. The pool thread sweep on the box is monotone to the core
  count (6 → 12.30, 7 → 13.24, 8 → 16.02 tok/s), so fewer threads is not the missing lever;
  oversubscription above 8 is untested.
- Not covered: PPL or any quality measurement (the arithmetic and the argmax are unchanged), the
  laptop's 8B row, the GPU, and llama.cpp's code stream (it stops at 29 tokens).

## 8. Gates

`cargo fmt --all -- --check` (laptop, clean before the last kernel edit; `rustfmt --edition 2021
--check src/engine/kern/nq.rs` clean after it — the box's stable toolchain has no rustfmt
component); `cargo clippy --lib --all-features --locked -j 1 -- -D warnings` (box, clean); `cargo
test --release --locked --lib -- nq::` (50 passed, including the short-length fallback);
`python3 tools/check-claims.py`; `python3
tools/book-check.py`; `mdbook build book` and `mdbook test book` (box). Cargo 1.100 on the box no
longer writes `target/debug/deps/`; the doc tests ran with `-L ~/mdbook-libs`, a directory of
symlinks to the crate's rlib, the derive `.so` and `libc`'s rlib/rmeta, and all chapters passed. The
box's `--all-targets` clippy is red for two pre-existing lints outside this change
(`tests/engine_tap.rs:377` `assert_is_empty`, `examples/hybrid_read.rs:93`
`chunks_exact_to_as_chunks`); the `--lib` sweep this change needs is clean. The box has no `glslc`,
so the GPU byte-comparison suite is not part of this run; no GPU file changed.
