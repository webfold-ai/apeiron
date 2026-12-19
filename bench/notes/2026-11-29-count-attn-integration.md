# Count attention: inert as an expert, answers in-document questions as a span read

The head was integrated as a 13th expert and the prior generation prompts re-run. As a per-token
expert it is priced out by EM (weight 0.0031) and the transcript is unchanged. As a **span read** it
answers the two prompts whose fact is in the document, and the control with no in-document fact
still replays the question.

## What was built

- `--count-attn`, 13th expert: cells `(key length 1-2, query offset rho 1-12, read offset delta
  1-6)`; at `t` a cell takes the key ending at `t-rho`, finds its most recent earlier occurrence `i`,
  and predicts `doc[i + key_len - 1 + delta]`. Cell weight is precision on the fit corpus,
  conditioned on an 8-bucket corpus count of the key; the head reads the single cell maximising
  `rarity + log2 precision`. Fit: every 8th position over 48.9M tokens, **4.9-5.2 s**, 5.05M
  distinct bigrams.
- `--attn-copy`: once a rare distant key matches (`rho >= 4`, corpus count `<= 30,000`), copy its
  earlier continuation as a span: up to 16 tokens, stop at `.` or newline, skip a leading
  ` is`/` was`/` =`. The key choice is rarity per named token (`count * 2 / key_len`).

## Expert result, Dolly val (151,187 score tokens, 0.6 MB)

| arm | score b/B | count attn weight |
|---|---:|---:|
| 12 experts (`2026-11-29-chat-read.md`) | 1.4731 | - |
| 13 experts | **1.4729** | **0.0031** |

Sole count attention: **3.3650 b/B**, coverage 0.908. Tune 1.4991, base 1.7152. The expert is free
and inert: it changes the score by 0.0002 and EM does not use it.

The information is present at high precision, but the head is a worse average predictor and EM
prices the average:

| read precision | tokens | head b/token | mixture b/token | candidate right |
|---|---:|---:|---:|---:|
| no fire | 13,844 | 15.011 | 6.130 | 0.000 |
| q < .25 | 106,261 | 14.437 | 6.204 | 0.056 |
| q .25-.5 | 22,551 | 10.885 | 5.252 | 0.335 |
| q .5-.75 | 8,531 | 6.570 | 3.739 | **0.629** |

No token reaches q >= .75. In its best bucket the head is right 63% and wrong 37%; a wrong cell
assigns the true token `(1-q)/(V-1)`, so those tokens cost ~17 bits each. That is why the convex
weight is 0.0031: a rare pointer cannot pay for its errors on the 94% of tokens where it is not the
answer.

## Why the per-token read cannot answer

Code prompt, at the answer position the head selects the rare key `access code` (corpus count 10)
but the winning cell is `k2 rho5 delta5`, candidate `"8"` - the last digit. The value is a span
(`"4","1","8","2"`); one cell at one delta cannot emit it. The mixture's first step is `" Not"`
0.2682, so the model writes `Noted.` and replays the exchange.

Name prompt, first step `" Hello"` 0.2684; the head agrees with the replay (`Assistant:` occurred
earlier and was followed by `Hello`). The name is not the first token.

## Span read result

| prompt | generated answer | read |
|---|---|---|
| `My name is Zqxwv.` ... `What is my name?` | `My name is Zqxwv.` | key at the first `User:` turn; copies the user sentence |
| `The access code is 4182.` ... `What is the access code?` | **`4182.`** | key `access code` (count 10), cue ` is` skipped |
| `What is the capital of France?` (control) | `What is the capital of France?` | no earlier occurrence, no copy; mixture replays |

The code answer is the exact span. The name answer is the user's sentence, which contains the name:
the selector picks the rarest key, not a role. The control fires no copy and falls back to the
mixture, which replays the question.

## What this establishes

- **The lookup works, and its unit is a span.** The head finds the rare key and the earlier
  occurrence; a fixed-delta single-token read is the wrong output shape for multi-token values.
- **A convex EM mixture cannot host a rare pointer.** The pointer is right 63% in its best bucket
  and still gets 0.0031, because the mixture is paid per token and the pointer is rare.
- **The expert is free but adds nothing to b/B**: 1.4729 vs 1.4731. The gain, if any, is in
  answering, not in the score.

## What it does not establish

- **Parametric facts.** France has no earlier occurrence in the document, and the mixture replays
  the question: `What` 0.1508, `The` 0.1347. Whether the base would finish `The capital of France
  is Paris` is untested; the fact requires the corpus table, not the document lookup. A
  corpus-level lookup or an unpruned context is the next test.
- **A fitted boundary.** The stop set, cue set, `rho >= 4`, count `<= 30,000` and 16-token cap are
  hand-set. No sweep, no held-out selection.
- **A generation metric.** The copy override emits tokens outside the mixture; the reported
  bits/token are the mixture's, not the copy's.
- **Generalisation.** Three prompts, one corpus, one tokenizer.

## Command

`run_attn.sh <prompt>` on the box:

```sh
token_bank convex --fit ~/corpus/combined.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 12 --decay 64,512 \
  --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 --depth-experts 2 \
  --alpha 0.5 --sample 4 --threads 8 --count-attn --attn-copy \
  --prompt "$PROMPT" --gen 12 --temp 0 --show-top 8
```

Code: `examples/token_bank.rs` (`CountAttn`, `AttnDoc`, `span_source`, `--count-attn`,
`--attn-copy`). Probe that established the mechanism: `bench/notes/2026-11-29-count-attention.md`.

Follow-up: the convex weight of 0.0031 is the composition failure, not the read. The same binding
as a projected two-lane table answers `capital of France` and `capital of Germany` from the Dolly
fit half and stops at the span: `bench/notes/2026-11-29-two-lane-turn-table.md`.
