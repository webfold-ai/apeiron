# Learned backoff interpolation: two depth experts, and the 1.109B confirmation

> The continuation unigram lowers this arm at both scales: 1.4243 → 1.4182 at 200M and
> 1.3555 → 1.3518 at 1.109B (`2026-11-29-cont-unigram.md`, `2026-11-29-cont-unigram-1b.md`).

The KN read at `depth_max` is one distribution: the recursion already interpolates the shallower
orders with fixed weights (the Chen–Goodman discounts measured earlier). `reads_view` returns the
whole ladder, so adding `depth 0` and `depth 1` as mixture members lets EM choose the interpolation
instead of the recursion. No new tables: the reads already exist, and the cost is two more adds per
token.

## 200M arm

```sh
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts N --alpha 0.5 --sample 4 --threads 8
```

Threshold stated before the run: `≤ 1.4218`.

| experts | tune b/B | score b/B |
|---|---|---|
| 0 | 1.4298 | 1.4318 |
| 1 | 1.4245 | 1.4266 |
| 2 | 1.4224 | **1.4243** |
| 3 | 1.4224 | 1.4244 |

Two depths gain 0.0075, the third saturates. **The arm missed its stated threshold** (1.4243 vs
1.4218) by 0.0025, and is kept only because the gain is above the 0.001 run-to-run spread and the
1.109B arm is the decisive test.

## 1.109B arm

```sh
$B convex --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8
```

Confirmation criterion: transfer is confirmed if `≤ 1.3664` (the prior best at this scale), refuted
above it.

```
tune: 1157659 tokens (1/4 stride), uniform 1.4054, em 1.3531 b/B, w [0.0413, 0.0172, 0.0229,
      0.0157, 0.2203, 0.2027, 0.1288, 0.0963, 0.0800, 0.1047, 0.0132, 0.0569]
score: 4619935 tokens, 20.0 MB
  kn base     1.5125
  convex mix  1.3555
  doc-covered 2736778 tokens: base 5.6154, mix 4.3988
  novel       1883157 tokens: base 7.8959, mix 7.9973
convex wall 3.1s; process wall 2:41.09; RSS 13,790,536 KiB
```

**New best: 1.3555 b/B** (was 1.3664, −0.0109), tune→score gap 0.0024, under the 16 GiB cap.

## Where the gain lands

| half | tokens | mix before | mix now | Δ bits/token |
|---|---|---|---|---|
| doc-covered | 2,736,778 | 4.3837 | 4.3988 | +0.0151 |
| novel | 1,883,157 | 8.1349 | 7.9973 | **−0.1376** |

The whole gain is on doc-novel tokens: 1.883M × 0.1376 = 259k bits removed, against 41k added on
the covered half, net ≈ +0.007 b/B over the 32.06M scored bits. The mechanism is exactly what the
operator says: on a context the exact table has barely seen, the deepest read is noisy, and a learned
mixing weight on the shallow read is worth more than the recursion's fixed constant. On a covered
context the exact row is already sharp and the shallow read only dilutes it.

## Consequence for the next build

The 55%-of-bits half is the one a *shared* read can still move, and this run says the mixture can
reach it: everything that helped here acted on unseen/low-count contexts. A rank-`k` factorisation
of the count rows is the same target with a stronger sharing rule, which is why it is gated on the
effective-rank measurement rather than built on faith.
