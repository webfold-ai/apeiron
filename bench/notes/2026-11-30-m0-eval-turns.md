# M0 protocol: held-out turn-table audit on Dolly fit/val

Status: measured. The turn table fails both gates on held-out Dolly: precision 0.129 and exact span
0.024 on 85 fired turns. It is a narrow exact-recall head, not a general answerer. M5 moves ahead of
table tuning.

## Artifact

`token_bank eval-turns` on the box, fitting the turn table on `~/corpus/dolly_fit.tok` (13,509
turns) and reading every turn in `~/corpus/dolly_val.tok` (1,502 turns). The val half is disjoint
from the fit half. Tokenizer: `~/models/qwen3-0.6b-base-e8/tokenizer.json`.

## Command

```sh
token_bank eval-turns --fit ~/corpus/dolly_fit.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json
```

## Statistic

For every val turn `(question, answer)`:

- `fired`: `TurnTable::read(question)` returned a probe.
- `first`: the probe's first answer token equals the val answer's first token.
- `exact`: the probe's span equals the val answer capped at the table's 32-token span limit. A
  correct copy whose reference is longer than 32 tokens counts here when the first 32 tokens match;
  the full-answer match is reported separately as `full`.
- `prefix`: the probe's span is a prefix of the full val answer (the copy is a correct beginning).
- `wrong`: fired and the first token differs.
- `abstain`: no probe.
- `malformed`: a val document with no parseable `User:`/`Assistant:` turn, or an empty question or
  answer.

The table is fitted with the same `doc_turns` parser the table uses, so the audit does not measure a
different turn boundary than the fit. Fired cells are broken down by key width (1–8) and by `u`
(1, 2, 3–4, 5+).

The read is timed per val question (`Instant` around `TurnTable::read`); report mean, p50 and p95,
and the table attempts per second = 1 / mean read. That is the read plus the span allocation, not
the decoder's end-to-end attempts/s; the decoder rate is the measured `convex` rate.

## Threshold and falsifier

- Precision on fired, `first/fired`, at least **0.90**.
- Exact span on fired, `exact/fired`, at least **0.90**.
- Falsifier: either rate below 0.90. With at most 69 expected fires, report the Wilson 95% interval;
  if the interval contains 0.90, the gate is **undecided**, not passed. If the point estimate is
  below 0.90, the gate fails and the turn table is a narrow exact-recall head; M5 moves ahead of
  table tuning.

The run also reports the fire rate over all 1,502 val turns. The coverage proxy bounds it at 1.40%
exact and 4.59% by repeated 8-gram; the audit's fire rate cannot exceed the proxy's upper bound.

## What this does not establish

- Generalization beyond Dolly's short, context-heavy QA turns and this tokenizer.
- The abstain threshold: this audit measures the table's `read`, not the generator's `ABSTAIN_BITS`
  gate. The gate's held-out ROC is M9.
- A tool path: a miss is an abstain here, not a corpus search.

## Result

`token_bank eval-turns` on the box, 2026-11-30, release build, `agent-guard` not applicable (box
run), 7.48 s wall, 1.09 GiB maximum RSS.

```text
turn table: 13509 turns, 6828519 keys, 9036016 cells, 321194 answer tokens
turn table fit 4.9s on 13509 fit docs
turn eval: fit 13509 docs, val 1502 turns in 1502 docs (0 malformed)
fired 85 / 1502 = 0.0566 [0.0460,0.0694], abstain 1417
    all: fired    85  first 0.129 [0.074,0.217]  exact 0.024 [0.006,0.082] full    2  prefix    2  wrong   74
precision gate >= 0.90: fail; exact gate >= 0.90: fail
by key width:
      1: fired     1  first 0.000 [0.000,0.793]  exact 0.000 [0.000,0.793] full    0  prefix    0  wrong    1
      2: fired    24  first 0.083 [0.023,0.258]  exact 0.000 [0.000,0.138] full    0  prefix    0  wrong   22
      3: fired    21  first 0.143 [0.050,0.346]  exact 0.095 [0.027,0.289] full    2  prefix    2  wrong   18
      4: fired    14  first 0.143 [0.040,0.399]  exact 0.000 [0.000,0.215] full    0  prefix    0  wrong   12
      5: fired     9  first 0.222 [0.063,0.547]  exact 0.000 [0.000,0.299] full    0  prefix    0  wrong    7
      6: fired     4  first 0.250 [0.046,0.699]  exact 0.000 [0.000,0.490] full    0  prefix    0  wrong    3
      7: fired     5  first 0.200 [0.036,0.624]  exact 0.000 [0.000,0.434] full    0  prefix    0  wrong    4
      8: fired     7  first 0.000 [0.000,0.354]  exact 0.000 [0.000,0.354] full    0  prefix    0  wrong    7
by u:
      1: fired     2  first 1.000 [0.342,1.000]  exact 0.000 [0.000,0.658] full    0  prefix    0  wrong    0
      2: fired    68  first 0.059 [0.023,0.142]  exact 0.000 [0.000,0.053] full    0  prefix    0  wrong   64
    3-4: fired    13  first 0.231 [0.082,0.503]  exact 0.000 [0.000,0.228] full    0  prefix    0  wrong   10
     5+: fired     2  first 1.000 [0.342,1.000]  exact 1.000 [0.342,1.000] full    2  prefix    2  wrong    0
read: mean 535.0 us, p50 161.7 us, p95 2233.8 us, 1869 attempts/s
```

## Reading

- Fire rate 5.66% is above the repeated-8-gram proxy's 4.59% because the read admits 1..7-token
  keys. The gate is not about coverage: on the turns it does fire, it copies the wrong answer
  74 times out of 85.
- The strict span-majority guard is necessary but not sufficient. A two-token key such as
  `" What"` is a majority span in the fit and a different val question shares it; the guard sees a
  pure lane, not the object. Longer keys do not fix it because the answer lane can still be
  unanimous in the fit (`u = 2, l = 0`) and differ in val.
- Only the `5+` lane (2 fires, both exact) shows the exact-recall behaviour the turn table was
  fitted for. That is too few turns to carry an answerer.
- The read costs 535 us mean / 2.23 ms p95 because each call builds a fresh `HashMap` of up to 64
  question n-grams and allocates the span. At 1,869 attempts/s it is below the 20 tok/s serving
  target's per-token budget if used per token; it is a per-turn stage, not a decode step.

## Consequence

M0 fails. Do not tune the table's thresholds against this probe: the failure is coverage of the
relation, not the gate constant. M5 (corpus tool / declarative read) moves ahead. The turn table
stays as an exact-recall head behind the cascade, with its `--turn-table` default unchanged until a
replacement stage is measured.

## What this does not establish

- Dolly val turns are short, context-heavy QA; another corpus could have a different fire rate.
- The audit does not measure the generator's `ABSTAIN_BITS` gate or the best-of-N rank; it measures
  `TurnTable::read` alone.
