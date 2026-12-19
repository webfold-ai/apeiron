# Per-context discounts lose: 1.6570 → 1.6616–1.6724 b/B on 49M

`pLevel_normalizes` holds for every context and every `0 ≤ D1 ≤ 1`, `0 ≤ D2 ≤ 2`, `0 ≤ D3 ≤ 3`
independently, so the read may choose a discount from the context's own histogram. This note
measures whether it should.

## Mechanism

`src/token_kn.rs::local_discounts` blends the context's count-of-counts estimate toward the level
estimate with weight `m/(m + κ)`, `m = n1 + n2 + n3`:

```text
D1(h) = w·n1/(n1 + 2·n2) + (1−w)·D1(level)
D2(h) = w·2·n2/(n2 + 2·n3) + (1−w)·D2(level)
D3(h) = D3(level)                    no n4 per context
```

Every blended value stays inside the theorem's bounds, so the read remains a distribution at every
context. `--kn-local κ` selects it; `κ = 0` is the level discount.

## Command

```sh
token_bank convex --fit ~/corpus/combined.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 8 --kn-deep-min-total 12 --alpha 0.5 --sample 4 --threads 8 --kn-local "$K"
```

151,187 score tokens, 48,892,119 fit tokens, one fit per arm, 21.4–22.0 s. The 8-level tables are
2.76 GB; the absolute score is not the ladder's 1.4132 because this arm has no document, decay or
depth experts. Only the `K` column varies.

| κ | kn base | convex mix |
|---:|---:|---:|
| 0 (level) | **1.6570** | **1.5590** |
| 1 | 1.6724 | 1.5734 |
| 4 | 1.6646 | 1.5651 |
| 16 | 1.6616 | 1.5620 |

## Reading

Every local weight raises the score, and the loss grows with the local weight. The decisive case is
the common one: a context whose successors were all seen once has `n1 = m`, `n2 = 0`, so the local
`D1` is 1 and the observed successor keeps nothing; the level `D1 = 0.65` keeps 35%. The local
histogram is too small to estimate a discount, and the level estimate is already the shrinkage
target. Licensing a per-context discount is not evidence that the per-context estimate is better.

## What this does not establish

- The 1.109B fit, where contexts are denser and the local histogram is less noisy. The product
  regime is the sparse one, so a dense-only win would not change the recommendation.
- `D3`; no per-context `n4` exists, so only `D1` and `D2` were blended.
- More than one corpus or tokenizer.

## Artifacts

- `src/token_kn.rs::local_discounts`, `TokenKn::set_local_discount`, `KnView::discount`.
- Unit tests `local_discounts_stay_inside_the_theorem_bounds` and
  `a_local_discount_changes_the_read_and_keeps_it_normalised`; `cargo test --lib token_kn` 34
  passed on the box.
- Grade: `measured`. Falsifier set before the run: a local arm must lower `kn base` by at least
  0.005 b/B; none did.
