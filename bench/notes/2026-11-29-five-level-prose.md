# Five levels: lower bits, not better prose

Status: measured negative for prose, measured positive for bits and local repetition. The five-level
arm is the 1.3363 b/B configuration (`2026-11-29-order5-1b.md`); this note asks whether the b/B win
is visible in what the model writes.

## The question and the falsifier

The depth ladder was selected on bits per UTF-8 byte. A prose win needs three things on the same
prompts: lower repeated-8-gram fraction, higher distinct-2, and no loss of prompt adherence. The
falsifier: if the continuations are unrelated to the prompt in both arms, or if the lexical gain
reverses, then depth buys a better distribution and not better prose, and the b/B number must not be
presented as a writing result.

Metric: over the tokens after the prompt, `rep8` is the fraction of 8-grams that repeat an earlier
8-gram, `dist2` is distinct bigrams over all bigrams, and adherence is whether the continuation
answers the prompt at all (read by hand; no automatic judge).

## Command

Six prompts, 96 tokens, temperature 0.8, best-of-8 ranked by `gen_rank` with `--no-repeat 4`, seed 7.
The four-level control and the five-level arm differ only in `--kn`; both use
`--kn-deep-min-total 12`, so the five-level arm leaves the 4-gram unpruned (the configuration whose
1.109B table is 13.19 GB). The 49M screen reruns the same flags on `combined.tok`.

```sh
token_bank convex --fit "$HOME/corpus/combined.tok" --val "$HOME/corpus/dolly_val.tok" \
  --tokenizer "$HOME/models/qwen3-0.6b-base-e8/tokenizer.json" \
  --kn 5 --kn-deep-min-total 12 --decay 64,512 \
  --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 \
  --prompt "Write a short paragraph about a lighthouse keeper who finds a message in a bottle." \
  --gen 96 --temp 0.8 --attempts 8 --no-repeat 4 --seed 7
```

The 1.109B arm is the same command with `--fit "$HOME/data/tok/train.tok" --val
"$HOME/data/tok/val40.tok"`.

## Result

| fit | levels | tables | val b/B | tok/s | rep8 | dist2 | answers prompt |
|---|---:|---:|---:|---:|---:|---:|---|
| 49M, 6 prompts | 4 | 0.44 GB | 1.4731 | 31.8 | 0.010 | 0.810 | no |
| 49M, 6 prompts | 5 | 0.76 GB | 1.4401 | 28.4 | 0.000 | 0.901 | no |
| 1.109B, 1 prompt | 4 | 5.87 GB | 1.3518 | 6.0 | 0.000 | 0.974 | no |
| 1.109B, 1 prompt | 5 | 13.19 GB | 1.3363 | 5.3 | 0.000 | 0.944 | no |

- **Bits move.** Five levels buy 0.033 b/B at 49M and 0.0155 at 1.109B. That is the measured depth
  effect and it replicates the ladder.
- **Local repetition moves.** At 49M the five-level arm repeats no 8-gram in any of the six
  continuations and raises distinct-2 from 0.810 to 0.901. The four-level arm repeats an 8-gram in
  one of six (prompt 1, 0.058).
- **Diversity reverses at 1.109B.** On the single 1.109B prompt the four-level arm has the higher
  distinct-2 (0.974 vs 0.944) and both arms repeat no 8-gram. One prompt cannot separate the arms;
  the 49M mean is the only multi-prompt estimate, and it is not a prose measure.
- **Adherence does not move.** Every run continues after the prompt's final period with text
  unrelated to it; the 1.109B samples are locally fluent, the 49M samples are fragments. Five levels
  at 1.109B: "But what about all other medicines out of the fridge for a few hours and then stops."
  Four levels: "At first, we must act now if they are the best ways to train your dog." Neither
  mentions a lighthouse, a keeper or a bottle.
- **Cost.** 2.25× table bytes at 1.109B (5.87 → 13.19 GB) and 11–12% lower decode rate.

The mechanism is the read, not the prose. The five-level read extends the exact context by one
token, so a continuation that occurs in the fit corpus is less surprising. It cannot make the model
choose a continuation that answers a 19-token prompt: the relation "lighthouse keeper / message in a
bottle" is outside the 5-gram context, and no span in the table carries it. The depth lever improves
the distribution; the cascade's span stages are the ones that can produce an on-topic answer.

## What this does not rule out

- A fit containing the prompt's relation in a turn or a declarative sentence. The turn table then
  answers as a copied span, not as a sampled continuation (`2026-11-29-cascade-probe.md`).
- A selector that ranks attempts by agreement, not likelihood. The current rank is likelihood plus
  a repetition penalty; no agreement term is measured here.
- A 6- or 7-level table on prose. The ladder stops at 5 for the laptop budget, and the 1.109B
  6/7-level tables are 1.97/2.76 GB at 49M and were not run at 1.109B.
- A human preference judgment. The adherence column is one reader's verdict on seven runs, not a
  rated suite. The negative is strong enough to withhold a prose claim; it is not an effect size.
