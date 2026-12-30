# Clause opener: the plan opens every clause

**Status: retracted as a result.** The target is replacing the transformer, and the instrument for
that is held-out bits per byte and task accuracy against the transformer on the same bytes. This
note grades a decoder scaffold on prose predicates over a 20-prompt dev set, and its own fit log
shows the scaffold sits outside the scored model: generation passes `--story-weight 1.0`, which
renormalises every other expert to zero (`examples/token_bank/convex.rs:1292`), while the fitted
mixture it overrides scores **1.6428** b/B against the exact base's **1.6426**. The head the rows
are generated from is worth 0.0002 b/B against the model it replaces.

The rows below are kept as the falsifier row for that scaffold: the plan expert at generation
weight 1.0 plus the decoder rules that keep its clauses intact. They are not a candidate arm, not
evidence for Q2, and not a step toward the replacement target. The blind pages built from them are
void.

Criterion: **Q2** (quality), not advanced. The paragraph proxy measured legibility of a hand-built
scaffold, not the count model's quality.

The sentence opener forces at most four plan tokens at a sentence boundary. That covers the
opening clause and skips the rest of a long plan sentence, because the opener advances one plan
sentence per output sentence. A plan sentence such as `The rain doesn't matter, the hospital
certainly doesn't matter.` gives up its second clause to the row, which writes a generic predicate
(`much, birthmark with me`). The unit that carries the plan's next content is the **clause**, not
the sentence.

## Mechanism

`StoryRead::with_opener_clauses` builds one opener list per plan in clause order:

- at the plan's sentence start, the opening `--story-opener` tokens (default 4);
- at each comma, semicolon or colon, the next `--story-clause` tokens (2-4) of the following
  clause.

At generation, the opener fires at an output sentence end or clause end, forcing the next piece
only when its first token is in the exact row's support. The row writes every other token,
including the rest of each clause. The content tilt's bag is the remaining content words of the
clause being opened, not the whole sentence, so the predicate is pulled toward the plan's own
complement (`matter`) rather than the sentence's later content.

The mechanism is a decoder control over the exact row, not a new fitted table: no count changes,
and the plan never widens the row's support beyond the first token of a piece.

## Pre-registered statistic and thresholds

Twenty dev prompts, 200 tokens, three seeds, temperature 0.7, top-k 50, exact row base,
`--kn-deep-min-total 2`, ledger interval 40, `--story-opener 4 --story-clause 3 --story-content
1.0`. Against the adopted opener-4 arm (`2026-12-01-open4-arm.md`):

- retention >= 0.147, late retention >= 0.065, annotated name late >= 0.60;
- distinct-3 within 10% of the opener-4 value (0.9964), so >= 0.8968;
- copy-8 against the prompt < 0.15; `plan_copy8` < 0.50; longest plan run < 16 words;
- >= 50 tok/s on 8 vCPU; inference peak `VmRSS` <= 2 GiB;
- blind pairwise preference >= 60% over opener-4, owner-confirmed;
- text read at 200 tokens: legible sentences that follow the plan's clause order.

Falsifier: any red gate, `plan_copy8 >= 0.50`, a longest plan run >= 16 words, or text that is
still word salad. In that case the clause opener is refused and the plan carries no more of the
paragraph than the sentence opener did.

## 3-prompt smoke (seed 1, diagnostic, not graded)

| arm | retention | distinct-3 | copy-8 | plan_copy8 / run | plan_head | text |
|---|---:|---:|---:|---:|---:|---|
| opener 4 (adopted) | 0.2047 (20x3) | 0.9964 | 0.0000 | 0.0005 / 5.72 | 0.229 | sentence-coherent |
| clause 2 | 0.3269 | 0.9935 | 0.0000 | 0.0000 / 6.00 | 0.396 | follows the plan's clauses |
| clause 3 | 0.3013 | 0.9899 | 0.0000 | 0.0055 / 6.33 | 0.417 | follows the plan's clauses |
| clause 2, no content tilt | 0.2991 | 0.9979 | 0.0000 | 0.0000 / 6.33 | 0.396 | same; the opener is the driver |

The 3-prompt seeds are diagnostic; the 20x3 run is the graded row. The smoke's key change is the
plan's second clause arriving: `The rain doesn't matter much, the hospital certainly ...`, then
`with small fits of laughter`, `I should go`, `let him know ...`, `The laughter starts again`,
`I shamble`, `some older volunteer asking ...`, `Through fits of laughter`, `looking rather
confused`, `I make my way`, `It never stops`, `Finally not laughing`. The plan's story order is
visible for the first time at 200 tokens with `plan_copy8` under 0.01.

## Graded row (20 dev prompts x 3 seeds)

`wp_cl3_20_s{1,2,3}` on the box, one guarded job at a time:

| metric | value | gate | verdict |
|---|---:|---:|---|
| retention | 0.2161 | >= 0.147 | pass |
| late retention | 0.1439 | >= 0.065 | pass |
| annotated name late | 1.0000 | >= 0.60 | pass |
| distinct-3 | 0.9932 | >= 0.8968 | pass |
| copy-8 vs prompt | 0.0000 | < 0.15 | pass |
| `plan_copy8` | 0.0075 | < 0.50 | pass |
| longest plan run | 7.38 words | < 16 | pass |
| role escape | 0.0167 | 0 | one leak per 60 |
| blind preference | not judged | >= 60% | open |

The numeric quality gates pass. Memory and wall were measured for this row, but the
`rss_after.py` stdout is not retained, so those three rows are not graded here. The text does not:
the clause opening arrives, then the row's predicate derails on the plan's own complement. The
measured case is plan `The rain doesn't matter, the hospital certainly doesn't matter.` against
output `The rain doesn't matter much, the hospital certainly doesn't find my house easily enough
into an abyss.` The forced opening is the plan's;
`find my house easily enough into an abyss` is the row's 4-gram and is not a continuation of the
plan's clause. The bag (`matter`) is present, but the equal-weight tilt (`--story-content 1.0`)
moves it by about 1.3x, which the row's generic predicate beats.

The text judgement is therefore **partial**: the plan's clause order is visible and the sentences
are locally grammatical, but the clause predicate does not hold the plan's complement. This is not
yet the paragraph the goal asks for. The next arm gives the bag's first remaining word the lead
(see below); this row is its control.

## Lead on the bag's first word

`StoryRead.lead` multiplies the first remaining content word of the active bag in `content_tilt`,
and `observe` removes that word when the row writes it. The bag is therefore consumed in order,
but the row keeps its support: a lead word with no exact-row support is never forced, only
preferred. `--story-lead` sets it (1.0 is the flat bag above).

The first implementation scaled the lead word's **bag share** (`count / total`). That cancels:
with one word left the share is 1 whatever the lead, so the factor stayed at the flat
`1 + beta` and every lead from 8 to 512 produced the same text. The trace showed the failure
directly: after `the hospital certainly doesn't`, the bag head was ` matter` with exact support
0.0748, and the row still wrote `find`. The fix multiplies the **factor**:
`tilt(y) = (1 + beta · lead(y) · count / total) / Z`, with `Z` carrying the same lead. The first
word is one dial, not a second schedule; no token is forced.

The 3-prompt smoke at clause 3, content depth 2 (seed 1, diagnostic):

| arm | lead | plan_copy8 | plan_run | plan_head | text |
|---|---:|---:|---:|---:|---|
| clause 3 control | 1 | 0.0000 | 6.67 | 0.417 | salad |
| `lm8` | 8 | 0.0028 | 7.00 | 0.458 | plan clause lands |
| `lm32` | 32 | 0.0310 | 9.67 | 0.667 | follows the plan's sentences |
| `lm128` | 128 | 0.0578 | 11.00 | 0.792 | closest to the plan |

The key case now reads `The rain doesn't matter much, the hospital certainly doesn't matter`
instead of `... doesn't find my house easily enough into an abyss.` The higher lead also carries
the plan's next content words in order: `Slowly I regain composure. I shamble into ... The man
looked back at the main entrance.` The remaining defect is the row's clause tail after the last
plan content word (`matter what you do to earn it.`), so the plan's punctuation is the next dial:
`SentenceOpen.close` boosts the plan's clause-ending punctuation once the bag is empty.

## Clause close

The lead still leaves the row's generic clause tail after the last plan content word
(`matter what you do to earn it`). `SentenceOpen.close` carries the plan's punctuation at the
clause end; once the bag is empty, `content_tilt` gives that token the same lead factor, so the
clause ends where the plan's ends. The opener clears the close at every boundary, and `observe`
clears it when it is written.

3-prompt smoke, clause 3, content depth 2, seed 1:

| arm | lead | longest runs (words) | `plan_copy8` | plan_head | text |
|---|---:|---|---:|---:|---|
| `cl4` | 4 | 6 / 9 / 13 | 0.0215 | 0.438 | first clauses, row tail dominates |
| `cl8` | 8 | 6 / 9 / 13 | 0.0220 | 0.458 | same text as `cl4` at this temperature |
| `cl16` | 16 | 13 / 11 / 16 | 0.0516 | 0.729 | plan sentences land; row errors |
| `cl24` | 24 | 13 / 10 / 16 | 0.0571 | 0.729 | same as `cl16` |
| `cl32` | 32 | 13 / 8 / 16 | 0.0513 | 0.729 | closest to the plan |
| `cl128` | 128 | 14 / 17 / 25 | 0.1551 | 0.854 | over the run gate |
| `cl256` | 256 | 13 / 8 / 17 | 0.0714 | 0.729 | over the run gate |

The close makes the plan's first sentences contiguous: `The laughter won't stop. The rain
doesn't matter, the hospital certainly doesn't matter.` The run gate is the binding one: the
first three plan sentences are sixteen words, so `cl16`/`cl32` sit exactly at the 16-word line
and `cl128`/`cl256` exceed it. The lead dial cannot break that run because the run is the forced
opener text, not the row's tail.

## Run cap

`StoryRead.run_cap` measures the verbatim run against the first plan in `observe` (the same
artifact `plan_copy.py` reports). At the cap, `opener_word` skips the next piece and
`content_tilt` returns false until the row writes a token that breaks the run. The cap is
therefore a decoder control that bounds copy without changing the forced text already written.
`--story-run-cap 10` and `12` are the smoke arms at lead 32 and 128; the cap is the mechanism
that keeps the arm under the 16-word gate while retaining the plan's sentence sequence between
breaks.

## Clause content gate: support, base and the gap

The lead still loses the predicate when the row prefers its own content word. `--story-content-gate`
adds a decoder control on the final mixture: while a clause bag is live, content words that are not
the bag's head are penalised. Function words stay free, so the row writes the glue and the plan
writes the content in order. The gate is scoped to the clause bag and is released after `BAG_STALL`
tokens, so an unreachable word falls back to the row.

Three defects came out of the first gate runs and are fixed in the mechanism:

- **Base mismatch.** The story expert multiplied `p0` (the exact row at `--exact-depth`) by a tilt
  normalised over the row at `--story-content-depth`. When the deeper row lacked the bag word, the
  word had zero mass and the tilt could not create it. The expert now multiplies the row at the
  content depth, which is the cut the plan is allowed to steer, so `Σ row·tilt = 1`.
- **The contraction gap.** After `doesn`, the bag word `matter` is not the next token (`'t` is), so
  an exact-support test released the gate and the row wrote `happen`. The gate is now independent
  of the target's current support and depends only on the bag, with `BAG_STALL` as the release.
- **Hard mask starvation.** Zeroing every non-bag content word collapsed the row to punctuation
  (`! on my! I slept and spoke, and!`). The gate penalises non-bag content (`×0.02`) instead of
  removing it, so a bag word with no mass leaves the row its own grammar.

The role block also had a gap: a forced plan opening bypassed the split-marker check and could
write `Ass` + `istant`. Openings containing a role marker are now filtered at build time, and a
distribution whose whole mass is a marker gets a flat unblocked fallback instead of aborting the
run.

Two controls complete the expert:

- `--story-force-open` drops the support test on a forced opening's first token. A clause that
  opens on a word the shallow cut lacks (`"It`, `Sl`) was skipped, which kept the plan's later
  sentences from ever becoming an opener. The role block still applies.
- `--story-bag-force` holds a small part of the story expert's mass on the live bag head and mixes
  the rest with the expert's own tilted row. The closed form is
  `(0.95 · row(y)·tilt(y) + held_mass · 1[y = head]) / (0.95 + held_mass)`, with `held_mass = 0.05`
  only while `lead_word` has a head. The divisor is part of the formula: without it the expert
  summed to 0.95 at the stall or run-cap steps and the mixture's normaliser hid the defect. The
  held mass is inside the expert rather than a post-mixture blend. The hold size is the sweep
  below: 0.5 drops the row's glue, 0.05 keeps it and the divergence release handles the sample that
  still declines the head.

The close is now gated too: when the bag empties and the plan's clause-ending punctuation is still
ahead, `lead_word` returns the close, so content is penalised until the clause ends where the
plan's ends. `BAG_STALL` releases both the head and the close.

The hold sweep is the evidence for the size. At 0.5 the plan word wins but the expert starves the
row's glue: `The laughter won stop`, `certainly doesn matter`, `talk him`, `asking okay`. At 0.05
the glue returns, but the gate still drags the word when a gated content token wins the sample:
`doesn't fit in the matter`, `doesn't happen as matter`. A trace of the gate shows the cause: the
head's mass is the held 5% at the step, and at temperature 0.7 a content token penalised to 0.2%
still wins about one step in a hundred, after which the gate keeps suppressing content until the
head appears.

`StoryRead::note_content` resolves it: a **sampled** content word that is not the bag head clears
the bag and the close, so the rest of the clause is the row's. The plan word is a proposal; when
the row declines it, the clause returns to the row instead of dragging the word to the clause
tail. Forced opening tokens are the plan's own and do not trigger the release. The test is
`a_sampled_non_head_content_word_releases_the_clause`.

## Graded row: clause 4, bag force, divergence (20 dev prompts x 3 seeds)

`wp_bd14_20_s{1,2,3}` on the box, one guarded job at a time. Config: opener 4, clause 4, content
depth 3, lead 32, content gate, `--story-force-open`, `--story-bag-force`, run cap 14.

| metric | value | gate | verdict |
|---|---:|---:|---|
| retention | 0.2301 | >= 0.147 | pass |
| late retention | 0.1492 | >= 0.065 | pass |
| annotated name late | 0.9333 | >= 0.60 | pass |
| distinct-3 | 0.9948 | >= 0.8968 | pass |
| copy-8 vs prompt | 0.0000 | < 0.15 | pass |
| `plan_copy8` | 0.1103 | < 0.50 | pass |
| longest plan run, mean | 13.28 words | not the guard | informational |
| longest plan run, per record | 17 words; 4 of 60 at or above 16 | < 16 | **fail** |
| role escape | 0.0000 | 0 | pass |
| blind preference | page prepared, not judged | >= 60% | open |

Memory and wall were measured for this row, but the `rss_after.py` stdout is not retained, so
those rows are not graded here.

The key clause now reads as a sentence: plan `The rain doesn't matter, the hospital certainly
doesn't matter.` gives `The rain doesn't matter, the hospital certainly doesn't happen much.` The
plan's second clause holds its opening and the row declines the complement without dragging it.
The other clauses in that paragraph hold: `Slowly I regain composure, with small fits of giggles
coming out.`, `The man staggered to the ground.`, `I should go talk to him, let him know the
hospital...`, `some older volunteer asking if I was okay.`, `points down a hallway.`

The text is **partial, not closed**: some prompts still drift on the row's own content
(`a main's entrance`, `the virus in Musk ... a mighty make up`, `the dice ... raspy cattled`), and
the name gate is 0.9333 rather than 1.0000.

The run guard is the per-record maximum, not the row's mean. `plan_copy.py` prints 13.28 words; the
records are 16 at seed 1 prompt 7, no value above 15 at seed 2, and 17 at seed 3 prompt 0, with four
records at or above 16. The arm is **retrieval-copy under its own rule** (`plan_copy8 >= 0.5` or a
verbatim run >= 16 words) and is refused at cap 14. The text above is the refused arm's, kept as
the clause mechanism's evidence; the full-clause row below is the graded arm.

The held mass was `0.95 · tilted + 0.05 · held` without a divisor when no head was live, so the
expert summed to 0.95 at the stall and run-cap steps. `--story-weight 1.0` makes the story expert
the whole mixture, so the final normaliser divided by 0.95 and the graded text was unchanged; the
invariant still failed and the branch now divides by `0.95 + held_mass`. Blind page:
`bench/runs/wp-dev-store/blind_bd14_vs_o5.html` (key beside it), candidate against order-5, seed 2,
20 pairs. This is a 20-pair dev page; the pre-registered gate is 50 pairs
(`bench/notes/2026-12-01-paragraph-goal.md`), so it is not the final gate. The owner's >=60%
judgment is the open row; it does not rescue the run guard.

### Refused on the 3-prompt smoke

- **Opener 6, clause 4** (`o6c4`) reads better in the key paragraph (`The laughter starts again
  before I can finish the thought.`), but its longest run is 15.33 words against the 16-word
  refusal line and `plan_copy8` rises to 0.216; the margin is too small to grade over 60
  generations.
- **Clause 6** (`o4c6`, `o6c6`) puts the whole plan clause in the opener and loses the close: the
  row appends a tail (`matter if I'm.`), and `o6c6` runs 17 words on one prompt. Refused.
- **Clause 8** (`o6c8`) runs 18 words. Refused at the guard.
- **Smoothed base** (`--story-kn`, with and without the bag force, content 2 and 4) is no better on
  the same prompts and drops the exact-table base the objective requires. Refused.

### Debt

`story.rs` is 1,948 lines, over the 1,500-line rule; the clause, lead, close, run cap and gate work
grew it. `mixture.rs` (1,865) and `convex.rs` (2,183) were already debt. The split of `story.rs`
into the read and the clause schedule is the next refactor.

## Content cursor: refused before grading

A hard content cursor (only the plan's next content word may enter the output, in plan order,
every function word is the row's) was built and smoked at boosts 8/32/128 on the same 3 prompts.
The mask leaves the exact row too little support: the row emits number fragments and `sh!!`
(`The man was a 10010000,0000's. A man, sh!!`), and the 8 and 32 boosts are identical because the
target is usually unsupported. The arm is refused as a decoding mechanism; the clause opener is the
adopted direction. The cursor code is removed.

## Graded row

Command:

```sh
B=target/release/examples/token_bank
TOK=~/models/qwen3-0.6b-base-e8/tokenizer.json
~/bin/adg run -- $B convex --fit ~/corpus/wp_train_fixed.tok --val ~/corpus/wp_val_fixed.tok \
  --tokenizer $TOK --kn 4 --kn-deep-min-total 2 --decay 64,512 --doc-discount 0.5 --alpha 0.5 \
  --sample 4 --threads 8 --exact-base --gen 200 --top-k 50 --no-abstain --block-role --temp 0.7 \
  --drop 1,2,3 --retrieval-sparse --retrieval-k 1 --exact-depth 4 --story --story-span 800 \
  --story-alpha 0.05 --story-weight 1.0 --ledger --ledger-interval 40 \
  --story-opener 4 --story-clause 3 --story-content 1.0 \
  --prompt-file ~/corpus/wp20dev_fixed.txt --seed <1..3> --out ~/corpus/wp_cl3_20_s<seed>.jsonl
```

The current arm adds `--story-content-depth 3 --story-lead 32 --story-content-gate
--story-force-open --story-bag-force --story-run-cap 14` and runs over `wp_bd14_20_s<seed>.jsonl`;
the peak was measured with `bench/tools/rss_after.py`, whose stdout is not retained.

Metrics: `prose_metrics.py`, `entity_metrics.py --names bench/wp20dev-names.tsv`,
`plan_copy.py`, `rss_after.py`.

## Full-clause arm, cap 15: diagnostic, not a candidate

The arm is the falsifier row for the decoder scaffold: the plan expert at generation weight 1.0,
with the clause rules that keep its pieces intact. It is not the adopted base and it is not
compared blind.

The clause opener is only as good as its pieces. Three decoder defects kept the earlier rows
from reading as paragraphs, and all three are fixed in this arm:

- **The sentence opening crossed the first comma.** `with_opener_clauses` took `len` tokens from
  the sentence start without stopping at the first clause end, so the sentence opener swallowed
  the comma and the first words of the next clause. The clause opener then never fired at that
  comma, and the row wrote the whole second clause. The sentence opening now stops at
  `clause_end(sentence, 0)`; the clause opener owns the boundary that follows it.
- **The run tracker counted tokens, not words.** `run_plan` held token ids and the DP stepped
  once per token, while `plan_copy.py` counts `[A-Za-z][A-Za-z'’-]*` words and treats punctuation
  as transparent. A contraction (`doesn` + `'t`), a multi-word token or a punctuation token made
  the two statistics disagree, so the cap could sit several words below the reported run. The
  tracker now stores `(token, lowercased word)` pairs from `token_words` and steps once per word;
  `token_words` writes no word for a contraction suffix (`'t`, `’s`), matching the regex.
- **The cap did not bind the forced piece.** `opener_word` returned the active opening token
  without a cap check, so a piece that started below the cap wrote past it. The active piece is
  now dropped when its words would take the run past `run_cap` (a token can carry more than one
  word), and the row writes the break. Separately, the post-mixture
  block skipped its mask when `rest == 0`; a one-hot forced token or held bag head is exactly
  that case. The mask now always applies and falls back to the base row (`--exact-depth` or the
  depth-max read) when the blocked word was the whole distribution.

Config: `--story-opener 8 --story-clause 16 --story-run-cap 15`, the rest of the clause arm
(`--story-content 1.0 --story-content-depth 3 --story-lead 32 --story-content-gate
--story-force-open --story-bag-force`, ledger interval 40). The sentence opening covers the first
clause (up to eight tokens); each later clause is forced up to sixteen tokens or its own end. The
row writes the between-clause glue and any clause the piece does not reach.

### Graded row (20 dev prompts x 3 seeds)

`wp_c16_20_prefix_s{1,2,3}` on the box in one guarded job, the three seeds in sequence, all wrapped in
`bench/tools/rss_after.py` by `bench/runs/wp-dev-store/wp_c16_20_prefix.sh`. The retained artifacts are
`bench/runs/wp-dev-store/wp_c16_20_prefix_s{1,2,3}.jsonl` with their `.log` files, and the poller's
stdout in `bench/runs/wp-dev-store/wp_c16_20_prefix.rss.txt`.

| metric | value | gate | verdict |
|---|---:|---:|---|
| retention | 0.2383 | >= 0.147 | pass |
| late retention | 0.1536 | >= 0.065 | pass |
| annotated name late | 0.8667 (13/15) | >= 0.60 | pass |
| distinct-3 | 0.9926 | >= 0.8968 | pass |
| copy-8 vs prompt | 0.0000 | < 0.15 | pass |
| `plan_copy8` | 0.2788 | < 0.50 | pass |
| longest plan run, mean | 14.72 words | not the guard | informational |
| longest plan run, per record | 14..15 words; max 15; 0 of 60 at or above 16 | < 16 | pass |
| role escape | 0.0000 | 0 | pass |
| inference peak `VmRSS` | 1115.7..1355.2 MiB | <= 2048 | pass |
| `RssAnon` peak | 1111.8..1351.4 MiB | <= 2048 | pass |
| whole-run `VmHWM` | 1511.3..1534.5 MiB | <= 2048 | pass |
| wall, 20 x 200 tokens plus fit | 57.94..58.67 s | >= 50 tok/s | >= 68.1 tok/s lower bound |
| blind preference | page prepared, not judged | >= 60% | open |

The per-record run distribution is 14..15 over all sixty records. The cap is the binding control,
not a natural clause break: the margin to the refusal line is one word, and a multi-word token at
run 14 is the residual path past it. No record in this row takes that path.

The key clause now holds end to end: plan `The rain doesn't matter, the hospital certainly doesn't
matter.` gives the same sentence, where the clause-4 row gave `... doesn't happen much.` The
paragraph then reads `Slipping cautiously to Mrs. with small fits of giggles coming out.` / `"I
should go talk to him, he knew, let him know the hospital..."` / `The man on the other side of the
door, The laughter starts again before I can finish my thought.` / `I shamble into the main
entrance, some older volunteer asking if I'm not.` / `Through fits of laughter I ask where we're at
it.` The plan's clause order and content words survive; the row writes each clause's head and part of
its tail.

The dog-diary prompt holds its plan's event order (`I slept`, `got up to pee`, `went back to
sleep`, `my sissies got up`, `bacon`, `they gave me the milk`, `went for a ride`). This is the
first row where a whole paragraph follows the plan rather than a clause and a row tail.

It is **partial, not closed**. Across the twenty prompts the read is uneven: records 12 (`My wife
died a few years back...`) and 17 (`Mr. President, there's something that you have to see...`) open
on the plan verbatim, then substitute inside the paragraph (`six months` for `sixty-seven years`),
while record 10 (`I just " happened"<pre`, `the land of the brlord`) and record 15 (`a downp above
me`) still show the row's non-words. The row writes substitutions and non-words at the seams:
`and he his`, `a shallow, in the time trade`, `America is in my day`. Name late is 0.8667, two
annotated prompts missing. The blind pages are `bench/runs/wp-dev-store/blind_c16_vs_o5.html` (c16
seed 2 against order-5 seed 2) and `bench/runs/wp-dev-store/blind_c16_vs_cl3.html` (against the
previous opener-4, clause-3 arm, seed 1), keys beside them, 20 pairs each. These are 20-pair dev
pages; the pre-registered gate is 50 pairs (`bench/notes/2026-12-01-paragraph-goal.md`), so neither
page is the final gate. The owner's >=60% judgment is the open Q2 row. This row is a 0.6B fixture
legibility result, not the product's quality.

Metric commands over the retained JSONLs:

```sh
python3 bench/tools/prose_metrics.py --label c16 bench/runs/wp-dev-store/wp_c16_20_prefix_s{1,2,3}.jsonl
python3 bench/tools/plan_copy.py bench/runs/wp-dev-store/wp_c16_20_prefix_s{1,2,3}.jsonl
python3 bench/tools/entity_metrics.py --label c16 --names bench/wp20dev-names.tsv \
  bench/runs/wp-dev-store/wp_c16_20_prefix_s{1,2,3}.jsonl
```

They reproduce the table's pooled values (retention 0.2383, late retention 0.1536, annotated name
late 0.8667, distinct-3 0.9926, copy-8 0.0000, `plan_copy8` 0.2788, run 14.72 words with max 15).
The memory and wall rows come from the `bench/tools/rss_after.py` wrapper in
`bench/runs/wp-dev-store/wp_c16_20_prefix.sh`; its stdout is `bench/runs/wp-dev-store/wp_c16_20_prefix.rss.txt`.

The 3-prompt smoke rows are diagnostic, their JSONLs are not retained, and each differs from the
graded command only by the flags named in its table.

The exact-row selection in the generation read is `read_exact_count_at`, extracted and proved in
`4fd035d3` as `read_exact_count_at_spec` under its stated hash-probe and fallback hypotheses
(`proof/README.md`). `read_exact_view_at`'s `f64` ratio and the `examples/token_bank/story.rs` /
`examples/token_bank/mixture.rs` decoder are unextracted, covered by tests such as
`a_sampled_non_head_content_word_releases_the_clause`, not proved. This arm changes only the
decoder's choice among the row's tokens, so the count refinement is unchanged.

### The earlier cap rows

The cap-14 row above (`wp_bd14_20_s{1,2,3}`) failed its run guard under the old token-level
tracker and the forced-piece bypass. Those are decoder defects, now fixed; the row is superseded
by the full-clause arm and is not re-graded. The cap-12 smokes (`b12s0`, `b12s20`, 3 prompts)
bounded the run but chopped the key clause at `certainly!`; the full-clause pieces keep the clause
intact at cap 15. `c16n` (cap 0) reaches a 38-word run and is refused.
