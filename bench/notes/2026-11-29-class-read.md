# The class bigram as a convex expert: negative, weight 0.008

The first shared read tested against the doc-novel deficit is a hard-class bigram:

```text
p(w | u) = p(c_w | c_u) · p(w | c_w)
```

with 512 classes from a random-indexing sketch of the co-occurrence matrix (32 dimensions,
Rademacher rows, both directions) and six k-means sweeps. Both factors are counted and normalised,
so the read is a proper distribution and enters the convex mixture as a 13th expert with no hidden
mass. Class fit: 3.2 s on 200M tokens, `O(1)` per query.

Falsifier, stated before the run: **score ≤ 1.4143** at 200M.

## Result

```sh
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --class-k 512
```

| | 12 experts | + class 512 |
|---|---:|---:|
| score | 1.4182 | **1.4181** |
| tuned (1/4 stride, em) | 1.4160 | 1.4159 |
| doc-covered mix | 4.5543 | 4.5541 |
| novel mix | 8.4369 | 8.4358 |
| class weight | — | **0.0081** |
| wall | 29.2 s | 33.2 s |
| RSS | 3,612,400 KiB | 3,599,676 KiB |

The gain is 0.0001 b/B, inside the 0.001 run-to-run spread. EM gives the class expert 0.8% of the
mixture mass: the two-token class context is not competitive with the 4-gram at the same token.

## Why

The expert supplies a class-conditional bigram; the other twelve supply up to four exact tokens of
context plus within-document counts. On the tokens where the mixture is weak (the doc-novel split)
the base is already the best available head at 8.33 bits/token, and a two-token class read is a
strictly coarser model there. The mixture has no region where the class read is the best of the
thirteen, so the fitted weight goes to zero.

The class read is *not* a bad model — it is a redundant one. Its mass is spread over the same
successors the KN base already ranks, with less context.

## What this does not rule out

- **Soft classes or Brown clustering.** Hard k-means classes from a 32-dim sketch are one
  instantiation; the weight measures this one, not the class idea. A read with classes from the
  bigram mutual-information objective (Brown) would be a different operator.
- **Class read as the backoff base** instead of an expert. As a 13th member it competes with the
  base and loses; replacing the unigram inside `p0` would change every backoff chain. That is the
  next variant if the doc-discount sweep (below) does not move the novel split.
- **Longer class context** (`c_{t-1}, c_{t-2}`), which would use as much context as the base but
  with pooled statistics. The 4-gram is the bar; a class trigram over 512 classes is ~134M cells
  and needs a hash table, not a dense one.

## Artifacts

- `src/class_read.rs`: `ClassRead::fit/prob/bits`, the sketch, k-means and counts.
- `examples/token_bank.rs`: `--class-k`, `--class-dims`, `--class-iters`, expert index and name.
- The expert-name chain had an unconditional `phase` label that shifted the last names when the
  phase expert was off; fixed to `Some/None` so the class expert's sole line prints under its own
  name.
