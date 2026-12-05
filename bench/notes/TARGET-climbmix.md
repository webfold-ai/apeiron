# The ClimbMix target

The number to beat, fixed before the run. A count fold on an OVH Cloud box (8 vCPU, 31 GB) or the
i5-10210U laptop has to reach these bits/byte at these walls. Every row is bits per **UTF-8 byte**
on ClimbMix validation, so the tokenizer cancels.

## The bar

| model | hardware | wall | text seen | ClimbMix bpb | source |
|---|---|---:|---:|---:|---|
| **nanochat d24, GPT-2 grade** | 8×H100 | **2.02 h** | 6.93B tokens (~26 GB) | **0.7185** | `karpathy/nanochat` `dev/LEADERBOARD.md`, run 4, commit `324e69c` |
| Maccy 106M | 1 GPU (unspecified) | not stated | 2.12B tokens | 0.9916 | `bgub/maccy-106m-base`, harness `reference-bpb-v1` |
| GPT-2 Small 124M | — | — | not disclosed | 0.9668 | same harness |
| SmolLM2 135M | — | — | 2T tokens | 0.8119 | same harness |
| Pythia 70M | — | — | 299.9B tokens | 1.0815 | same harness |
| NanoWhale 100M | — | — | 2.6B tokens | 1.2516 | same harness |

The d24 row is the real target: same corpus, same recipe, GPT-2 capability. The small-model rows are
the quality references at their own data budgets; the fold's state at 4.79 GB is reported with the
result.

## The d24 arithmetic

Run 4: `--depth=24 --target-param-data-ratio=9.5`, 8×H100, `total_training_time` 2.02 h.

```text
per layer       4·1536² (q,k,v,proj) + 2·1536·6144 (MLP) = 28,311,552
ve gates        12 · 32·12 (half the layers)                = 4,608
scaling params  24 · 28,311,552 + 1536·32768 + 4,608        = 729,813,504
tokens          9.5 · 729,813,504                            = 6.933e9
throughput      6.933e9 / 7272 s                             = 953k tokens/s
one pass over our 4.794 GB slice                             = 1.262e9 tokens
                                                            = 1323 s ≈ **22 min**
```

The 604M value embeddings are lookups; `get_scaling_params` and `estimate_flops` both exclude them.
The 3.8 bytes/token is the 32k-vocab tokenizer's compression on ClimbMix; 3.6–4.2 gives 20–23 min.

Two different questions, two different numbers:

- **One pass** over 4.79 GB: ~22 min on 8×H100. At 1.26B tokens d24 is heavily undertrained, so
  0.7185 does **not** belong to this row.
- **The published recipe**: 2.02 h on 8×H100 for 6.93B tokens, 5.5× the tokens of this slice
  (≈26 GB of unique text). That is the row that scores 0.7185.

In bytes/s the d24 node trains at ~3.6 MB/s of text.

## The scoreboard

Measured on this corpus; the full row is filled when the 4.79 GB fit lands.

| model | hardware | fit wall | bpb frozen | bpb streaming | state | artifact |
|---|---|---:|---:|---:|---:|---|
| CountFold order 5, 200 MB probe | 8 vCPU OVH | 48.0 s | 2.1153 | 2.0909 | 216 MB RSS | `2026-11-28-climbmix.md` |
| **CountFold order 5, 4.79 GB** | 8 vCPU OVH | **1,273.8 s** | **2.0714** | **2.0654** | **1.33 GB RSS** | `2026-11-28-climbmix.md` |
| **d24 target** | 8×H100 | 7272 s | — | — | 1.38B params | run 4 |

Verdict:

| mark | result |
|---|---|
| (1) < 0.7185 at ≤2.02 h, ~26 GB | not attempted; this slice is 18% of that token budget |
| (2) < 0.9916 at ≤22 min, one pass | **fails**: 2.0714, +1.080 b/B; the wall passes at 21.2 min |
| (3) > 3.6 MB/s | **passes**: 3.76 MB/s |

Mark (2) is the live failure: the wall is met, the bits are 2.09× the mark. Mark (3) is the speed
receipt, not a language result. Longer byte keys do not rescue (2): at 1 GB, order 6 is 1.9173 and
order 7 is 1.8388, and order 8 is the `u64` ceiling. The next lever is the alphabet, not the order.

## Protocol

| field | value |
|---|---|
| train | `gs://apeiron-climbmix/train.bin`, sha256 `a2351cae…6bae98`, 4,793,844,725 B, 1,609,728 docs |
| val | `gs://apeiron-climbmix/val.bin`, sha256 `8c7b1f05…a5ca86`, 83,886,118 B, 28,120 docs, disjoint shard |
| metric | `−log2 p(byte)` summed ÷ scored bytes; the first `order − 1` bytes after each NUL are unscored |
| arms | **frozen**: fit, then score without updating; **streaming**: read, then fold the scored byte |
| wall | fit + read from `cargo run --release --example count_fold`; one process, one thread |
| state | peak `VmHWM` from `/proc/self/status` |
| hardware | OVH box 8 vCPU / 31 GB, or the i5-10210U laptop; never a GPU |
| reference | published numbers only; no transformer is trained or run |

## What counts as beating it

1. **Quality at the recipe's wall.** Below 0.7185 bpb after ≤2.02 h of fit on the OVH box or laptop,
   over the run's ~26 GB of unique ClimbMix text (6.93B tokens). This is GPT-2 grade. The current
   4.79 GB slice is 18% of that token budget.
2. **Quality at one pass.** Below 0.9916 bpb (Maccy 106M) after ≤22 min of fit on the box, one pass
   over 4.79 GB. This is the nearest like-size mark; Maccy saw 2.12B tokens to this slice's 1.26B,
   60% more data, so the comparison is generous to the fold.
3. **Throughput.** Above 3.6 MB/s of text during the fit on the box or laptop. The 200 MB probe is
   already at 4.16 MB/s; the full-table rate decides.

The full fold is at 2.0714 bpb, so (2) is the live failure and (1) is the ceiling the corpus sets.
A result that beats (3) but not (1) or (2) is a speed receipt, not a language result.

The document-class route to the gap is measured and closed: the rolling-sketch soft key is
**+0.0035 b/B** at 200 MB (`2026-11-28-soft-key.md`). The next lever is the token alphabet: a 32k
BPE at order 4 spends 15–20 bytes of context per event and fits d24's 6.93B-token budget in a
30-minute pass at token rate, before the learned read.
