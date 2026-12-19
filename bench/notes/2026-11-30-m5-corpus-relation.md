# M5: the corpus relation tool answers the capital pattern and fails natural held-out questions

Status: measured, fail. The tool is conservative and exact on the pattern it indexes (`Paris is the
capital of France` → `What is the capital of France?` → `Paris`), but on the held-out Dolly split it
fires 6 times over 824 copula questions, matches 3, and gets 3 wrong. Coverage is 0.36% against a
60% gate; the wrong rate is 50% against a 5% gate. The 100 unseen-object unknowns abstain. The
specified ClimbMix 100-question set does not exist in the repository, so this audit uses Dolly val
as the available natural held-out proxy and says so.

## Artifacts

- `examples/token_bank.rs`: `RelationIndex`, `eval-relation`, and the generation stage behind
  `--corpus-relation`.
- `bench/notes/2026-11-30-m0-eval-turns.md`: the turn-table audit that moved M5 ahead of table
  tuning.
- `ARCHITECTURE.md` §M5: the gate and the ClimbMix test definition.

## Mechanism

The index is built from the fit stream at fit time:

- Split each document into sentences at tokens carrying `.` or `\n`.
- Skip a leading `User:`/`Assistant:` marker, matched through `marker_start` so a split marker and a
  leading-space token both work.
- Take the **first** copula cue (`is`, `was`, `are`, `were`, `=`) in the sentence. Later cues sit in
  relative clauses, where the text before them is a fragment.
- Cut each side at its first colon and the complement at the first `and`/`but`/`or`/`;` or second
  cue. Strip trailing punctuation.
- Index the complement side as the key and the subject as the answer. The reverse direction is not
  indexed: `a credit score` as a subject maps to whatever predicate the corpus asserts, which is not
  the asked relation.
- Read key: the question's post-cue side in its last `?` sentence, full side only. There is no
  backoff to 3-token suffixes; a suffix such as ` the` occurs in thousands of relations and picks an
  arbitrary phrase.
- Fire only when the key has exactly one distinct answer in the corpus. Two answers are ambiguity,
  not a majority vote.
- Reject a key whose last token is a function word and an answer whose first token is a pronoun,
  wh-word or connective.

The generation path copies the returned span and stops, exactly like the session read. The trace
prints `relation span: "..."` before the answer.

## Commands and results

Final audit, box `ubuntu@139.99.223.161`, 2026-11-30:

```sh
~/count-target/release/examples/token_bank eval-relation \
  --fit ~/corpus/combined.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --show 0
```

```text
relation fit: 4468364 keys, 5250902 cells, 31254945 answer tokens, 4.4s on 81535 fit docs
relation eval: 1502 val turns, 824 copula questions with an answer
fired 6 = 0.0073, exact 0 = 0.0000, contained 3 = 0.0036 [0.0012,0.0106], wrong 3 = 0.0036, abstain 818 = 0.9927
precision contained/fired 0.5000 [0.1876,0.8124], coverage gate >= 0.60: false, wrong/fired <= 0.05: false
unknowns: unseen object fired 0/100, truncated relation fired 6/100; gate >= 0.95 abstain: false
```

`/usr/bin/time -v`: 5.81 s wall, 1,079,056 KiB maximum RSS. One run; this is a size and time
reading, not a performance claim.

The correctness label is lowercase word containment: the read's words must occur contiguously in
the held-out answer's first line. `exact` is word equality. The first metric compared token ids and
scored `"The process…"` against `" The process…"` as a miss; the word metric fixes that.

`cargo test --example token_bank` on the box: 8 passed. A mutation that relaxes the one-answer guard
from `row.len() != 1` to `row.len() > 2` turns
`relation_index_declines_two_answers_for_one_key` red; restoring the guard turns it green. The other
tests cover the complement read, the bare-subject decline, the function-word decline and the
question-sentence split.

The five-prompt generation probe (`/tmp/relation-probe.sh`) on the same fit:

```text
===== france
corpus relation: 297287 keys, 332174 cells, 1877419 answer tokens, 0.2s
  relation span: "Paris"
Assistant:Paris
===== germany
  relation span: " Berlin"
Assistant: Berlin
===== japan
Assistant: The: What is the difference between a: What
===== unknown
Assistant: The: What is the difference between a: What
===== long_question
Assistant: The following are the most common types of the the
```

Japan, Qzxv and the long question produce no `relation span`, so the mixture samples; they are
abstentions by the tool, not answers. The earlier two-sided version returned `Assistant: Tokyo` for
Japan and ` Berlin: This` for Germany; both were artifacts (a marker not skipped and a colon not
cut) and are fixed.

## Iterations, and what each one changed

| version | fires | contained | wrong | note |
|---|---:|---:|---:|---|
| two-sided, suffix backoff, whole turn | 139 | 4 | 135 | 3-token keys pick arbitrary relations |
| full side, whole turn | 8 | 1 | 7 | removes the suffix guesses |
| full side, last/question sentence | 12 | 1 | 11 | context cues no longer fire; metric still token equality |
| one key, one answer | 12 | 3 | 9 | after the word metric; ambiguity declines |
| complement→subject only | 8 | 3 | 5 | subject-side definitions no longer fire |
| first cue + contentful subject | 6 | 3 | 3 | fragments and pronoun answers removed |

The metric changed from token equality to word containment between rows 3 and 4, so the table is a
record of the design, not a controlled ablation.

## Gate reading

| gate | threshold | measured | result |
|---|---|---:|---|
| coverage | ≥ 60% of held-out | 3/824 = 0.36% | fail |
| wrong | ≤ 5% of fired | 3/6 = 50% | fail |
| unseen unknowns abstain | ≥ 95% | 100/100 abstain | pass |
| truncated relation abstains | not a gate; ambiguity falsifier | 94/100 abstain | 6% fire |

The M5 row in `ARCHITECTURE.md` records the coverage and wrong-rate fail. The unseen-object arm
passes: a question whose entity is absent from the corpus (`the capital of Qzxv`) does not fire.
The truncated arm is a stricter falsifier I added: a known relation ending in a function word
(`What is the capital of`) still fires 6/100, so the function-word guard is not sufficient.

## Why it fails

- **Coverage is corpus coverage.** `combined.tok` is `fit200.tok` (ClimbMix subset) plus
  `dolly_fit.tok`. Dolly val answers are largely absent from it, so a search tool cannot retrieve
  them. The 0.36% coverage is the fraction of val questions whose relation phrase exists as a
  complement in the index, not the fraction the index can answer.
- **The three wrong reads are different relations on the same key.** `High-functioning autism`
  for Asperger is a synonym the reference does not contain; `Marguerite Henry` answers the key
  ` a prolific writer` that the Kafka question embeds in a subordinate clause; `HDFS` answers a
  corpus sentence whose complement is the bare term ` MapReduce`. The key is matched, the asked
  subject or predicate is not.
- **The tool answers relations, not entities.** `What is the capital of France?` works because the
  entity is inside the key. `What is a credit score?` has a bare entity key and now abstains rather
  than returning `based off information ...`.

## What this does not establish

- It is not the specified M5 test: 100 questions whose answers are in ClimbMix and not in the turn
  table. No such question set exists here. Dolly val is natural language but its answers are not in
  the indexed corpus, so the coverage number is a lower bound on a different corpus.
- The 5-prompt probe is selected, not held out; 2/2 on France and Germany is a mechanism check.
- The three contained reads are not a prose-quality claim. The tool copies a span; it does not
  compose an answer.
- The index does not normalize case or number. `The capital of Japan` and ` the capital of Japan`
  are different keys; `current` in `the current capital of Japan` blocks the read. That is why
  Japan abstains while France and Germany fire.
- The index is in the example, not a library type. The 2 GB laptop budget is not tested here: the
  fit used 1.08 GiB on the 49M-token corpus, and the 1.109B fit would be larger.
