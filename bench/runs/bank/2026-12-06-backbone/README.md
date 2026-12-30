# The count ladder stops at 1.33 b/B; the pretrained class reads 0.769–0.838 on the same corpus

Question: after the causal pool's last move was +0.0002 b/B, can the count model go further, and what
does the alternative cost on this box?

Answer: **the ladder's tested causal moves are exhausted (≤ 0.0004 b/B), and the pretrained class
sits 0.49–0.56 b/B below it on the same corpus — at a budget the count fit does not have.** Frozen
Qwen3-0.6B-Base (`q8_0`, the file's own weights, no pack, no fitting) reads **0.7853** and
**0.7692 b/B** at 2048-token context on two 2 MB chunks of the `val40` score half, and
**0.8378 / 0.8030** at 512 / 1024 on the first. The count ladder's best causal row is **1.3300**.
The gap is a budget gap, not a tuning gap: the backbone inherits GPU pretraining (order 36T tokens)
while the ladder's fit is 284 s on 8 vCPU. The row prices the product target. It does not compare
learners, and it does not decide the fork.

Date: 2026-12-06. Host: the OVH box (Sydney, 8 vCPU EPYC Milan, 32 GiB, no GPU). Grade: `measured`
for the backbone rows; the corpus anchors are `measured` elsewhere and are quoted, not re-run.

Criterion: **Q2** (quality), mechanism screen. Scope: ClimbMix `val40` (Qwen3-0.6B tokenizer,
151,646 ids), two 2 MB chunks of the score half, 18.4k–19.9k scored tokens each, `q8_0` weights,
context 512–2048, **no adaptation**. This is not the 7B pack, not the product artifact, not the
laptop, and not the pool's strided sample.

## The ladder's last state

`bench/runs/bank/2026-12-05-pool/README.md`: global pool 1.3327, constant-key refit 1.3303,
refit + candidate interaction 1.3300, corrected `prev repeat` split 1.3305, split + interaction
1.3303, convex 1.3484 b/B. The interaction is +0.0004 over global, +0.0003 over the refit and
+0.0002 over the split; the split's tune gain (0.0042) reverses on score (−0.0002). T3's gate needs
0.02 over the control, so the ladder stops by its own rule.

## The backbone rows

```sh
target/release/examples/ppl --model ~/models/qwen3-0.6b-base-f16/Qwen3-0.6B-Base.q8_0.gguf \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --data /tmp/val_score_<30m|34m>.txt \
  --tokens 20000 --ctx <ctx> --head-batch 16 --ids-out /tmp/ids20k_<...>.u32
```

| chunk | docs | ctx | scored | PPL | bits/token | B/token | b/B | tok/s | wall | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A, 30 MiB | 777 | 512 | 19,929 | 16.233091 | 4.0209 | 4.7995 | **0.8378** | 101.9 | 195.6 s | 851 MiB |
| A, 30 MiB | 777 | 1024 | 19,437 | 14.542035 | 3.8622 | 4.8100 | **0.8030** | 99.5 | 195.3 s | 1,050 MiB |
| A, 30 MiB | 777 | 2048 | 18,423 | 13.719890 | 3.7782 | 4.8110 | **0.7853** | 92.0 | 200.2 s | 1,446 MiB |
| B, 34 MiB | 757 | 2048 | 18,423 | 12.751909 | 3.6726 | 4.7747 | **0.7692** | 90.7 | 203.1 s | 1,446 MiB |

`b/B = (mean nll / ln 2) / (UTF-8 bytes / scored token)`. The denominator is per scored id from the
tokenizer's byte-level vocabulary (`bytes-per-token.py`), not the corpus mean. The scored set drops
the first id of every window and the tail the window loop never reaches, which is why the token
counts fall as the context grows.

Context is still buying: 512 → 1024 is −0.035 b/B, 1024 → 2048 is −0.018. The two 2048 rows differ
by 0.016 across chunks, so a 20k window is stable to about ±0.01.

The pilot (first 2,044 tokens of chunk A, ctx 512) read PPL 9.754010 at 103.1 tok/s in 19.8 s. The
chunk's opening 96 KB are much easier than its mean; the 20k rows are the ones to quote.

## The count control is refused by the guard

`bench_bpb --kn 4 --fit train.tok --val <the same chunk>` was the intended paired row. It is killed
at the 16 GiB guard cap before the first table finishes; `--kn 5` is killed the same way. The ladder's
KN4 table fits only with `--kn-deep-min-total 4` (5.13 GB of tables in the pool receipt), which
`bench_bpb` does not expose (`set_min_total(1)` is hardcoded). So there is **no paired count row on
this text**; the count reference is the ladder's own 1.3300 on the same corpus half.

That refusal is itself a fact about the count path: at 1.1B tokens the unpruned order-4 count model
does not fit this box, and the ladder's configuration is already at the memory edge.

`bench_bpb` reports vocab 151,646 on `train.tok` because 4 stray ids appear in the stream (151,643 ×2,
151,644, 151,645 — the Qwen3 specials as text). The stream is otherwise the 32,768-merge cap: max
content id 33,023, the same cap as `val40` and the same 4.32 B/token.

## The corpus anchors (quoted, same corpus)

`bench/notes/TARGET-climbmix.md`, ClimbMix validation, `reference-bpb-v1`:

| model | b/B |
| --- | ---: |
| nanochat d24, GPT-2 grade, 2.02 h on 8×H100 | 0.7185 |
| SmolLM2 135M | 0.8119 |
| GPT-2 Small 124M | 0.9668 |
| Pythia 70M | 1.0815 |
| NanoWhale 100M | 1.2516 |

The frozen 0.6B at 2048 (0.769–0.785) is below the 135M anchor and above d24. Adjacent rows, not
pairs: the anchors use their own tokenizers, context and sample.

## What the row does and does not decide

The row measures one thing: **on this corpus, the pretrained class reads 0.49–0.56 b/B below the count
ladder's best causal row.** That is a distance to the product target, not a comparison of learners.

- **It does not rank the count method.** Frozen Qwen3-0.6B inherits GPU pretraining this box does not
  have: the Qwen3 family's ~36T-token pretraining against 284 s on 8 vCPU (0.63 CPU-hours) for the
  ladder's fit — 6ND for 36T tokens is ~1.3×10^23 FLOPs, against a count fit that hashes and counts.
  A 30-minute count fit losing to that is the expected result. Nothing here says the ladder's
  mechanism is exhausted at a larger CPU budget, and nothing here prices the count method's
  efficiency.
- **Within its own budget the ladder is the strongest learner in the tree.** Its only measured
  comparisons are its own controls (convex 1.3484, global 1.3327, refit 1.3303); every corpus anchor
  (0.7185–1.2516) is a pretrained model at a GPU budget. There is no equal-budget neural control, so
  "counts beat a 30-minute neural fit" is untested, not refuted.
- **The absolute target is what fails, and not for lack of FLOPs.** 1.3300 is 1.48× the 0.9 b/B point
  and 1.19–1.33× the 1.00–1.12 band. The count fit uses on the order of 10 operations per token, while
  the box's 30-minute budget is 4.3×10^4–5.8×10^4 FLOP/token: the ladder leaves the budget almost
  unspent, so the wall is the information in its features, not the machine. Whether another count
  feature or readout finds it is untested.
- **The fork is scope, not measurement.** If the artifact must stay a CPU-fit count model, Path A is
  the only continuation, and the 0.9 target has no measured route at 30 minutes. If the product needs
  0.9–1.1, the only measured route is imported pretraining (Path B), and the result is not a count
  model; calling it "the count model plus adaptation" would be the same category error in the other
  direction. This row prices the second route; it cannot choose between them.

If imported pretraining is chosen, the measured prices are: 20k positions at 92–102 tok/s is 195–203 s
of backbone, and the pool's own full-row scan is **265.3 s per 20,000 positions** (`t1-causal2.log`:
75.4 positions/s). Those are scores, not a fit; an adaptation pass adds its own cost and has not been
measured.

The missing control is the one the method question needs: **a neural model trained on this box for the
same 284 s and the same 1.1B tokens**, scored on the same chunks. It does not exist, and its score is
not predicted here.

## Caveats

- **Not the pool's sample.** The pool rows are 20,000 positions on stride 231 of the score half; these
  are contiguous 2 MB chunks at 30 MiB and 34 MiB of `val.bin`. The score half (second half of the
  documents, the split `pool.rs` uses) starts at `val40` token 4,517,848 = text byte 19,489,949 of
  39,986,649; chunk A starts ~12.0 MB later and chunk B ~16.2 MB later, so both are inside it. Both
  are b/B on the same half, but the positions are not paired. Scoring the pool's stride through
  the backbone needs the whole half prefilled for attention (hours), not a 20k window.
- **Two tokenizations.** The ladder's streams are the 32,768-merge cap (4.3226 B/token over `val40`);
  the backbone uses the full 151,646-id vocabulary its weights were trained with (4.80 B/token). b/B
  is the byte denominator, so the rows compare; the token streams do not.
- One `q8_0` file, two chunks, base model on web text. `f16`, a third chunk and the chat corpus
  (`bench/data/chat`) are not scored; the product line's corpus may rank the backbone differently.
- 2048 is the largest context the example takes without changing its window loop. The context curve
  has not turned over.

## Review

`agy --model gemini-4-hydrogen-high`, 2026-12-06, five files and five questions. It verified the four
b/B rows against the logs and the arithmetic, and corrected the 1024 row's rounding (0.8029 → 0.8030,
`3.862157 / 4.809950 = 0.802952`). It refused:

- the universal bound "no count fit at 4.3×10^4–5.8×10^4 FLOP/token reaches 0.9, whatever its tree or
  readout" — dropped; the receipt now says the 0.9 target has no measured route at 30 minutes;
- the additive mixer projection 0.751–0.769 and the "~8 min fit + score pass" — dropped; the measured
  prices are scores, and a fit adds its own cost;
- the predicted result of the unrun equal-budget neural control — dropped; the control is named as
  missing, not predicted;
- "the product route" as a label for Path B — dropped;
- the `~10^10` total read as contradicting the 4.3×10^4–5.8×10^4 FLOP/token budget — the bullet now
  separates the fit's own work (~10 operations/token) from the budget available to a learner.

Its "no artifact in these five files" list is a scope artifact, not a defect: the files it was told not
to read (`bench/runs/bank/2026-12-05-pool/README.md`, `t1-causal2.log`, `bench/notes/TARGET-climbmix.md`,
`run-backbone.sh`, `kn4-chunk.log`, `bytes-per-token.py`) exist at the cited paths.

## Files

| file | contents |
| --- | --- |
| `run-backbone.sh` | the four backbone commands, the byte counts, and the refused count control |
| `backbone-pilot.log` | the 2,048-token speed pilot |
| `backbone-512.log`, `backbone-1024.log`, `backbone-2048.log`, `backbone-2048b.log` | the program's stdout |
| `kn4-chunk.log` | the count control's guard kill |
| `bytes-per-token.py`, `bytes.log` | the b/B denominator per scored set |
