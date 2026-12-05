# The turn table's held-out ceiling on Dolly: 1.4% exact, at most 4.6% by repeated 8-gram

The two-lane turn table answered France and Germany from one occurrence each. That is a mechanism,
not a coverage number. The honest question before building on it is: on held-out turns, how often
can this table fire at all?

Command, on the box, over the same split the Dolly score uses:

```sh
python3 bench/probes/turn_coverage.py \
  --fit ~/corpus/dolly_fit.txt --val ~/corpus/dolly_val.txt
```

Output:

```text
fit turns 13509  val turns 1502  width 8
exact full block in fit: 21/1502 = 0.0140  (<= 8 words: 9)
first line in fit: 33/1502 = 0.0220  seen >= 2: 13 = 0.0087
any 8-gram in fit: 202/1502 = 0.1345  cell u >= 2: 69 = 0.0459
val questions <= 8 words: 426/1502 = 0.2836  median 12
```

| bound | val turns | share | what it counts |
|---|---:|---:|---|
| exact full question block | 21 / 1502 | **1.40%** | the whole block is a whole-question key; a lower bound |
| exact block, <= 8 words | 9 / 1502 | 0.60% | the only exact case the whole-question guard can admit |
| first line (question without context) seen | 33 / 1502 | 2.20% | a question-only key, not the block the table indexes |
| any 8-gram seen | 202 / 1502 | 13.45% | an upper bound before the `u >= 2` rule |
| 8-gram with one answer-first word count >= 2 | 69 / 1502 | **4.59%** | the closest proxy to the table's cell rule |

The cell rule is narrower than "any 8-gram seen": a cell is `(key, first answer token)`, and a
partial key needs `u >= 2` for that same first token. Conditioning the 8-gram count on the first
answer word drops the upper bound from 13.45% to **4.59%**. The table's fire rate on Dolly val is
therefore between **1.4% and 4.6%**, before the answer-span check.

## Reading

The France and Germany reads are real: a short, single-line question that occurs once in the fit half
is the one case the whole-question guard was built for, and it fires at `u 1 l 0`. But that case is
**0.6% of val questions** (9 of 1502); the median val question is 12 words and carries a context
paragraph, and only 28% are <= 8 words. The table is an exact-recall mechanism for a narrow class,
not a question-answering layer.

This changes the order of work. More turn-table tuning cannot raise the ceiling: the keys are not
there. The next mechanism is coverage — a declarative corpus read for facts the fit QA pairs do not
contain (`capital of Japan`), and a tool call when the read declines. The table stays as the exact,
high-precision head at the top of the cascade.

## What this does not establish

- **The tokenizer-level number.** The script counts whitespace words, not BPE tokens. The real
  8-grams split punctuation and digits differently; the bound is a proxy, not the table's counter.
- **Precision.** A fire is not a right answer. The 21 exact blocks may still read a different answer
  if the fit turn's answer differs; that needs the `--eval-turns` run (A0), not this script.
- **The span check.** A right first token can be followed by a wrong span; the exact-span rate is
  unmeasured.
- **Other corpora.** Dolly is short, context-heavy QA. A codebase or a chat log with repeated
  questions has a different key distribution; `intent/crates` compressed at 1.16 b/B, but its
  question/answer turns were not counted.

Code: `bench/probes/turn_coverage.py`. Mechanism: `bench/notes/2026-11-29-two-lane-turn-table.md`.
