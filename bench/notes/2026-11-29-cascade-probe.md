# Cascade probe: the turn guard fires, the corpus scan does not

Status: measured. The turn table gains a span-majority guard that removes a wrong span on a
10-question probe; the corpus sentence read is built behind `--corpus-span` and stays off by
default because it answers with a mention, not the asked relation.

## The probe

Ten questions, temperature 0, `--turn-table`, the 49M `combined.tok` fit, 5 levels. Six are
questions the fit corpus contains, four are not. The answer is read from the last three lines of the
transcript. No question was used to tune the guard beyond this probe; the threshold is a strict
majority, not a fitted value.

## Failure 1: a shared prefix answers another object

Before the guard, `Who painted the Mona Lisa?` read the key `" Who painted the"` at `u 2 l 0` and
copied `" The ‘Girl with the Pearl Earring’ and the ‘Milkmaid’ were painted by Johannes Vermeer."`
The key lost the object; two turns with that prefix have answers that both start `" The"`, and the
cell stored the first span inserted. The log-odds are high because the lane is pure, so the old
gates cannot see the conflict.

The same probe read `What is the tallest mountain in the world?` at key `" the tallest mountain in"`
with `u 2 l 1` and copied `" Mount Everest"`. That answer is right; the second `" Mount"` answer is
not, which the cell could not show.

## The guard

A cell now stores the span's own count. On insert, an answer that starts with the cell's first token
but differs from the stored span increments `value` and not `span_value`. `TurnTable::read` skips a
cell unless `2 · span_value > value`: the stored span must be a strict majority of the answers that
start with that token. The span comparison is the arena slice, not a hash, so a collision cannot
merge two answers.

`TurnCell` grows from 12 to 16 bytes (one `u32` count). At 9,036,016 cells on the 49M fit that is
about 36 MB; the table fit moves 5.3 → 5.7 s. Two unit tests pin the rule: two turns that share the
key and the first answer token but differ in the span decline, and two turns with the same span
fire. Replacing the guard with `if false` fails the decline test; restoring it passes both.

## Result

| probe | fired | exact | wrong | abstain |
|---|---:|---:|---:|---:|
| before guard | 5 | 4 | 1 | 5 |
| after guard | 3 | 3 | 0 | 7 |

After the guard: France → `The capital of France is Paris`; Australia → `The capital of Australia is
Canberra`; telephone → `In 1876, Alexander Graham Bell ...`; Japan, Hamlet, Mona Lisa, boiling point,
largest planet, gold and tallest mountain → `I don't know.` The wrong Mona Lisa span is gone at the
cost of the Everest span, whose cell was conflated. Precision on this probe is 3/3 and coverage 3/10;
the seven declines are the stage's honest output, not a claim that the facts are absent from the
corpus.

## Failure 2: a sentence that mentions the key is not the answer

Stage 4 (`--corpus-span`) scans the fit corpus for the longest question suffix (3..=8 tokens, trailing
punctuation trimmed) whose sentence has a copula cue (`is`, `was`, `=`) after the key, rejects a
sentence containing `?`, and copies it. On the four questions the turn table declines, it fires 4/4:

| question | corpus span | verdict |
|---|---|---|
| Who painted the Mona Lisa? | `Indeed, the Mona Lisa is a very realistic portrait.` | mentions the painting; no painter |
| What is the boiling point of water? | `He placed the boiling point of water at 212°F, ...` | states the fact in a narrative frame |
| What is the largest planet in the solar system? | `Every comet, asteroid and planet in the solar system is exposed ...` | no planet named |
| What is the tallest mountain in the world? | `... the only developed country in the world with a larger percentage of children living in poverty ...` | no mountain named |

The mechanism is the read's width, not the scan. A 5-gram cannot check the question's relation: the
wh-word is outside the context window by the time the key repeats, and the matched sentence is a
different relation over the same noun phrase. A relation-keyed cell (the turn table) carries the
question→answer binding; a plain sentence index carries only the noun phrase.

A first version also returned `User: What is the capital of Australia and when was it founded?` as
the answer. The `?` gate rejects a question frame, but that leaves the mention problem above.

## Decision

- `--corpus-span` is opt-in; the default path does not use it. Stage 4 in `ARCHITECTURE.md` is
  `model` until it has a relation key or a type check.
- The turn guard is on by default: strict span majority inside the answer lane.
- The refusal remains `I don't know.`; naming the missing key and the source is M0's refusal
  sentence, not built here.

## What this does not establish

- A held-out precision. Ten questions, one corpus, one reader. The 1.40% coverage proxy still bounds
  how often the table can fire on Dolly val, and the guard can only lower it.
- A general majority rule. The strict-majority threshold was chosen from one tie and one clean cell;
  a 2/3 cell is refused, which may cost right answers on other keys.
- A relation reader. The corpus stage has no relation key; the probe shows the need, not the fix.
