# The two-lane turn table: a projected pointer, not a mixture expert

The count attention as a 13th expert was priced at weight 0.0031 and changed nothing
(`2026-11-29-count-attn-integration.md`). The reason is arithmetic: a convex mixture is paid per
token, and a pointer that is right 63% of the time in its best bucket cannot pay for the 37% it is
wrong. The turn table is the same binding read with the composition fixed: each candidate is a cell
`u·e₊ + l·e₋`, the read is the channel ratio `u/l`, and selection is the idempotent projection
`e₊`, which keeps the winner and zeroes the rest.

## Mechanism

Face: hyperbolic, `σ = +1`, `R[e]/(e² − 1)`. A cell is written in channel coordinates

```text
x = u·e₊ + l·e₋,   e± = (1 ± e)/2,   e₊² = e₊,  e₋² = e₋,  e₊e₋ = 0
```

with `u` the turns whose question contains the key and whose answer starts with the cell's first
token, and `l` the turns whose question contains the key and whose answer starts elsewhere. The norm
form is `x·x̄ = u·l`. The read is

```text
r(k, v) = log2((u + 1/2) / (l + 1/2))
```

- `u > l`: the value lane outweighs the complement, read positive.
- `u = l`: the scalar axis `b = 0`; the two lanes carry equal mass and the read is zero. A key
  followed by everything falls here or below. This is the common-key guard; it is measured, not
  fitted: `the` reads −1.89 at every capital question.
- `u = 0` or `l = 0`: the zero divisors. No value evidence is rejected; unanimous evidence
  (`l = 0`) is admitted only when the key is the whole question.

The table indexes `User:`/`Assistant:` turns of the fit corpus. For each turn, every n-gram of the
question (widths 1-8) gets one cell per answer-first token; the answer span is stored once per turn
and shared by the cells. At generation the question is the text from the last `User:` marker to the
`Assistant:` cue, the cue excluded. The winning cell is the longest key above the scalar axis; ties
go to the higher `u/l`. Its stored span is copied, and generation stops at the end of the span.

Why the projection and not a weight: in the convex mixture the pointer's contribution is
`w·p_pointer + (1−w)·p_rest`; any wrong cell spreads `1−q` over 33k tokens and costs ~17 bits, so EM
sets `w` near zero. `e₊` is not an average: it multiplies the losing lane by zero. The count
attention's argmax was already this projection; the table makes the read explicit and gives it a
span to emit.

## Result, Dolly fit half + the document

Command: `run_attn.sh prompt_<name>.txt` on the box, six prompts, one binary. The turn table fits in
**4.1 s** over 13,509 turns: 6,828,519 keys, 9,036,016 cells, 321,194 answer tokens (~1.3 MB arena,
~0.5 GB table). The Dolly score is **1.4729 b/B**, identical to the 13-expert run, because the table
is not an expert and never enters the mixture.

| prompt | read | transcript |
|---|---|---|
| `What is the capital of France?` | full question, `u 1 l 0 r 1.58` | `The capital of France is Paris` |
| `What is the capital of Germany?` | full question, `u 1 l 0 r 1.58` | `The capital of Germany is Berlin` |
| `What is the capital of Japan?` | none; partial keys below the axis | `I don't know.` |
| `What is the capital of Italy?` | none | `I don't know.` |
| `What is the capital of Qzxv?` | none | `I don't know.` |
| `My name is Zqxwv. ... What is my name?` | document span | `My name is Zqxwv.` |
| `The access code is 4182. ...` | document span | `4182.` |

The control at each capital question prints `turn common: " the" r -1.89`: the most common key in
the question sits below the scalar axis and cannot select. The name and code answers come from the
document span read and win over the corpus table by order; the turn table is consulted only when
the document has no earlier occurrence.

## The negative: Japan and Italy are coverage, not selection

Dolly's fit half contains no capital-of-Japan question and no capital-of-Italy question:

```sh
grep -c -i 'capital of japan' ~/corpus/dolly_fit.txt   # 3, all history sentences
grep -c -i 'capital of italy' ~/corpus/dolly_fit.txt   # 0
```

Before the whole-question guard, Japan read the 4-gram `the capital of Japan` (`u 1 l 0`) and
returned `The emperors of Japan ruled from Kyoto...`. That key fires once, and a single partial
match says nothing about the answer to the whole question. The guard rejects it: a one-occurrence
key counts only when its width equals the question length. Japan and Italy then decline and replay.
A wrong answer is replaced by a measured miss.

What this does not rule out: a corpus-scope declarative read. The Japan fact is in the 48.9M
ClimbMix tokens, not in the Dolly question-answer pairs. The same two-lane read keyed on
`capital of Japan` and reading the sentence around its occurrences (`Tokyo is the capital of Japan`)
is the next test; it is a new index, not a change to this one.

## Abstain: the refusal is the mixture's own surprise

When the prompt ends at an `Assistant:` cue and no span read fired, the first-step distribution is
the model's whole answer. If its best token carries less than `2^-ABSTAIN_BITS` mass, the mixture has
no candidate and continuing writes the question back. `ABSTAIN_BITS = 2.0`:

```text
top1    = max_y p(y | cue)
surprise = -log2(top1)
surprise > 2.0  ->  emit " I don't know." and stop
```

| prompt | top-1 | surprise | decision |
|---|---:|---:|---|
| capital of Japan | 0.151 | 2.73 bits | refuse |
| capital of Italy | 0.151 | 2.73 bits | refuse |
| capital of Qzxv | 0.150 | 2.74 bits | refuse |
| read cases (France, Germany, name, code) | - | 1.90 bits at the cue | not consulted; the span read answers |

The threshold sits in the measured gap between the read cases (1.90 bits, but a span answers them)
and the three declines (2.73-2.74). It is hand-set inside that gap; no held-out calibration. The
refusal is a fixed span, not a generated one: the gate decides *whether* to answer, and a fixed span
cannot hallucinate.

## What this establishes

- **A rare pointer must be projected, not averaged.** The table answers where the 13th expert was
  inert: same read, different composition. France and Germany answer from one corpus occurrence
  each (`u 1 l 0`) because the key is the whole question.
- **The common-key guard is the scalar axis, and it measures.** `the` reads −1.89 on the same
  questions that read +1.58 for the whole question; no rarity threshold is hand-set.
- **A span, not a token, is the unit.** Copying the answer span and stopping at its end removes the
  replay tail. France and Germany end at `Paris` and `Berlin`; the name and code runs end at the
  answer, not at a repeated exchange.

## What it does not establish

- **A held-out rate.** Seven prompts, one corpus, one tokenizer. The fire rate and the
  right-span rate over Dolly's val turns are not measured yet; the val half is disjoint from the
  fit half, so a table fitted on the fit half is the honest instrument.
- **Parametric facts outside the indexed turns.** Japan and Italy are absent from the fit QA pairs.
  ClimbMix declarative text is unindexed.
- **A fitted boundary.** `TURN_KEY_MAX = 8`, the whole-question guard, the 32-token span cap and
  stop-at-span are hand-set; no sweep, no held-out selection.
- **The abstain threshold.** `ABSTAIN_BITS = 2.0` separates one observed gap (1.90 vs 2.73). Text
  whose first-step surprise lands near 2 bits is untested, and the gate has not been calibrated on
  the score half.
- **A tool path.** The refusal does not seek the missing fact. A local corpus search on the abstain
  branch is the next mechanism; a network client is outside this tree's boundary
  (`AGENTS.md`, no client in `src/` or `examples/`).
- **The exemplar rule.** The stored span is the first occurrence of the cell. A strict-majority
  guard now refuses a cell whose stored span is not the majority of its answer lane
  (`2026-11-29-cascade-probe.md`); a full modal-span vote over the cell's turns is untested.
- **Generation cost.** The table never enters the score; its 0.5 GB and 4.1 s fit are not in the
  1.4729 b/B.

## Code

`examples/token_bank.rs`: `TurnTable`, `TurnCell`, `TurnProbe`, `ngram_hash`, `marker_start`,
`last_question`, `answer_cue_at_end`, `TurnTable::fit`, `TurnTable::read`, `ABSTAIN_BITS`,
`--turn-table`. Probe and prior mechanism: `bench/notes/2026-11-29-count-attention.md`,
`bench/notes/2026-11-29-count-attn-integration.md`.
