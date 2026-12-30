# The KN continuation unigram: the base level is a type count

Kneser–Ney's base level is not the token frequency. It is the **continuation count**: how many
distinct contexts a token follows, `|{v : c(v, w) > 0}|`. The fold kept raw frequency there, which
makes the base of every backoff chain a frequency estimate, not a type estimate — the variant Chen &
Goodman (1999) call KN without continuation counts. The fold's own note names this gap
(`2026-11-29-chen-goodman.md`, "Not covered").

The operator is the same parabolic fold, `A = I`, exact counts. What changes is the statistic the
base level counts: token occurrences become distinct left contexts. No new face, no new parameter,
and `p1` remains a proper distribution because the denominator is `Σ_w cont(w)`.

## Falsifier

Stated before the run: **score ≤ 1.4193** at 200M, a gain ≥ 0.005 over 1.4243.

## Result: positive

```sh
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8
```

| | before | after |
|---|---:|---:|
| kn base | 1.6044 | **1.5956** |
| convex mix | 1.4243 | **1.4182** |
| tuned (1/4 stride) | 1.4224 | 1.4160 |
| doc-covered 2,736,778 tok: base / mix | 5.9412 / 4.5460 | 5.9230 / 4.5543 |
| novel 1,883,157 tok: base / mix | 8.3984 / 8.5136 | **8.3307 / 8.4369** |
| wall | 28.8 s | 29.2 s |
| RSS | 3,599,396 KiB | 3,612,400 KiB |

The gain is 0.0061 b/B, 128k bits over the 20.0 MB score half. It is concentrated exactly where the
mechanism predicts: 0.077 bits/token on doc-novel tokens (144k bits), against a 0.008 bits/token
regression on covered tokens (23k bits). The base and the mixture move together; the mixture's
relative gain is unchanged.

## Why it works

The continuation unigram reweights tokens by context diversity instead of frequency. A token that
appears many times in one or two contexts (a name, a formula) keeps a high raw frequency but a low
continuation count; a function word that follows thousands of different tokens keeps a high type
count. On a doc-novel token the read has backed off through the observed levels and lands on this
base, so the base's shape is the entire prediction: the frequency base over-commits to the
document's repeated content words, the continuation base does not.

## Implementation

- `fold_token` returns whether it created a bigram type (`count_next == 1`); a new type bumps
  `cont[token]`.
- Parallel fits accumulate one `Vec<u32>` per worker and merge after the scope: two workers can
  create a new bigram ending in the same token, so the arrays cannot be shared. A type belongs to
  one shard, so no type is counted twice.
- `reads_view` uses `(cont[w] + α) / (Σ cont + αV)` when `Σ cont > 0`; an order-1 fold or an
  unfitted table keeps the raw unigram. The change is 4 bytes per vocab per worker (0.6 MB at
  151,646 ids, 8 workers).
- Tests: `the_base_level_is_the_continuation_unigram`; `a_seen_context_moves_mass_to_its_successor`
  now uses the default discount because the count-of-counts estimate on ten tokens returns a
  degenerate `D3`.

## What this does not rule out

- Continuation counts at levels 1–3 (bigram through 3-gram). The unigram is the level KN defines by
  types; the higher levels still count raw occurrences, and their type counts are the next
  correction. Cost is a second count table per level, which at 1.109B does not obviously fit the
  16 GiB cap.
- The 0.077 bits/token novel-token improvement leaves the mixture (8.4369) still 0.106 bits/token
  worse than the base (8.3307) there. This mechanism improves both heads; it does not close the
  mixture's novel-token deficit.
- The transfer is measured: 1.3555 → 1.3518 at 1.109B (`2026-11-29-cont-unigram-1b.md`), a gain of
  0.0037, below the 0.02 item-2 threshold. Full MKN needs levels 1–3, whose second count tables do
  not fit the 16 GiB cap at that scale without a compact representation.
