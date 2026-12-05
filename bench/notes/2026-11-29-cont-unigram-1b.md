# Continuation unigram at 1.109B: 1.3555 → 1.3518

The base-level change measured at 200M (`2026-11-29-cont-unigram.md`, 1.4243 → 1.4182) transfers.

```sh
$B convex --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8
```

| | control | continuation unigram |
|---|---:|---:|
| kn base | 1.5125 | **1.5080** |
| convex mix | 1.3555 | **1.3518** |
| tuned (1/4 stride, em) | 1.3531 | 1.3492 |
| wall | 2:41.09 | 2:48.76 |
| RSS | 13,790,536 KiB | 13,735,624 KiB |

Score half: 4,619,935 tokens, 20.0 MB. Doc-covered 2,736,778 tokens: base 5.6053, mix 4.4037.
Novel 1,883,157 tokens: base 7.8623, mix 7.9510.

The gain is **0.0037 b/B**, 0.27% relative, below the build-order item-2 threshold (≥ 0.02) but
consistent in sign and size with the 200M gain (0.0061) and with the base's own move (0.0045). The
wall and peak are unchanged within run-to-run variance.

## Reading

The continuation unigram fixes the *base* of the backoff chain and nothing above it. At 1.109B the
observed levels are deeper and more often present, so the base carries less of each prediction than
at 200M: that is why the gain shrinks with scale rather than growing.

Full MKN needs the continuation counts at levels 1–3 as well. That is not a read-time change: each
level needs a second count table for `|{v : c(v, h, w) > 0}|` and discounts re-derived from the
continuation histogram. At 1.109B the trigram and 4-gram levels are 226.5M and 231.2M pairs; a
second u32 per pair at the three upper levels is 2.7 GB, above the 16 GiB cap on top of the 13.7 GB
fold. A compact continuation count (u16 or a sampled type count) would have to fit in under 2 GB
to make the full version runnable here.

## What this does not rule out

- Level-1–3 continuation counts are unmeasured; the unigram result is evidence about the direction,
  not the size.
- The mixture's novel-token deficit is unchanged: mix 7.9510 against base 7.8623 on 1.88M tokens.
  The base change helps both heads and does not close the gap between them.
- The 200M→1.109B slope of this mechanism (−0.0024 per 5.5× data) says a full-MKN version must be
  measured at 1.109B, not extrapolated from 200M.
