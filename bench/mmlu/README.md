# MMLU zero-shot on the count table

Protocol `mmlu-1`. The question: does the count table carry world knowledge that ranks MMLU's four
choices above chance? The answer is the zero-shot score on a fixed 200-item sample, with the
letter-target artifact measured separately from the knowledge signal.

## 1. Inputs

Source: the authors' `data.tar`, test split, one CSV per subject.

| input | locator | sha256 |
|---|---|---|
| `data.tar` | `https://people.eecs.berkeley.edu/~hendrycks/data.tar`, 166,184,960 bytes | `bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b` |
| `mmlu-200.jsonl` (letter) | 200 items, 57 subjects | `0f4503a2cf3303bdeb51c3c982c68f49c91183e32bc5d6aa8b977d62bf72219c` |
| `mmlu-200.tsv` | 800 candidate rows | `d9bebd0cf61b6516c4b9680c3d4ae5baa097cfd86a43563052216c1cf7e7bc9f` |
| `mmlu-200-text.jsonl` (text) | 200 items, same keys | `252d7d67fccc6cdc44b5991b7250ff82fea79e50cabf85060d77520010575379` |
| `mmlu-200-text.tsv` | 800 candidate rows | `c11fdfc751036d60e4f72fb82a1fd5c0e83c483d6c80e53fb87603bd1579c867` |

`tools/mmlu-items.py` reads the 57 subject CSVs in the repository's order, concatenates the 14,042
test rows, and takes the centred systematic sample `floor((2k + 1) · 14042 / 400)` for `k` in
`0..200`. The sample is fixed by that rule and the item hash. It is not the `cais/mmlu` config order.

Template, zero-shot:

```text
Question: <question>
A. <choice 0>
B. <choice 1>
C. <choice 2>
D. <choice 3>
Answer:
```

The letter form continues `" A"`, `" B"`, `" C"`, `" D"` with `norm_len` 1; this is the MMLU `acc`
arm. The text form continues the choice text with `norm_len` its character length; that is the
`acc_norm` diagnostic, not the MMLU metric. Both files share the prompt and the gold index.

## 2. Scorer

`examples/bench_items.rs` fits the KN table on the token stream, then scores each candidate as

```text
Σ ln P(continuation_t | prompt, continuation_<t)
```

with the prompt and the continuation encoded separately and the prompt used only as context. `acc`
is the argmax of the sum, `acc_norm` divides by the item's `norm_len`, `acc_tok` by the
continuation's token count; ties go to the first candidate. The item text is never fitted.

The scorer is native and reads the lm-eval JSONL schema; it is **not** `lm_evaluation_harness`.
The package is not installed on either host, so these numbers are `lm-eval-format` scores, not
harness scores.

Hand check, item 0 of the letter file: the four prompt choices match the `abstract_algebra` CSV row,
the gold `B` is index 1, the stored `ll` array is `[-2.35452, -1.346925, -1.017092, -2.252675]`,
the argmax is 2, and the stored `acc` is 0. The same recomputation over all 200 rows finds no
stored `acc` that disagrees with its `ll` array.

## 3. Command and host

OVH: 8 vCPU, 30 GB RAM, no GPU. Fit is one pass; the score is single-threaded over the frozen table.

```sh
~/count-target/release/examples/bench_items \
  --fit ~/corpus/combined.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --items bench/mmlu/mmlu-200-text.tsv \
  --out ~/count-out/mmlu-200-text-49m.jsonl \
  --kn 5 --threads 8
```

`--kn` is the KN order, `--fit` the token stream. The tokenizer is applied with
`with_merge_cap(32_768)` to match the 33,024-id fit vocabulary.

| fit stream | tokens | order | table entries | table bytes | fit wall | peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `corpus/combined.tok` (`f5bb8616…`) | 48,892,119 | 5 | 103,647,175 | 1.290 GB | 10.9 s | 4.29 GB |
| `corpus/combined.tok` | 48,892,119 | 4 | 61,463,895 | 0.723 GB | 7.6 s | — |
| `corpus/combined.tok` | 48,892,119 | 1 | 29,090 | 0.001 GB | 2.6 s | — |
| `data/tok/train.tok` (`ae6f5d7b…`) | 1,109,029,017 | 4 | 805,147,149 | 11.586 GB | 192.2 s | 23.68 GB |

The 1.109B fit is a box-only research arm; 11.586 GB is over the laptop budget before runtime.

## 4. Result

200 items, chance 0.25. Interval is Wilson 95 % on `acc_norm`.

| fit | order | target | acc | acc_norm | 95 % CI | predicted A/B/C/D |
|---|---:|---|---:|---:|---|---|
| 49M | 5 | letter | 0.225 | 0.225 | 0.173–0.288 | 5 / 68 / 127 / 0 |
| 49M | 4 | letter | 0.225 | 0.225 | 0.173–0.288 | 4 / 69 / 127 / 0 |
| 1.109B | 4 | letter | 0.220 | 0.220 | 0.168–0.282 | 77 / 0 / 120 / 3 |
| 49M | 5 | text | 0.260 | 0.270 | 0.213–0.335 | 62 / 51 / 47 / 40 |
| 49M | 2 | text | 0.260 | 0.280 | 0.222–0.346 | 70 / 47 / 43 / 40 |
| 49M | 1 | text | 0.255 | 0.285 | 0.227–0.351 | 61 / 49 / 42 / 48 |
| 1.109B | 4 | text | 0.255 | 0.240 | 0.186–0.304 | 65 / 44 / 44 / 47 |

Every row is within sampling error of 0.25, and the intervals overlap each other.

### The letter target measures the prior

The letter arm is not a knowledge test for this model. The continuation is one token, so the score
is dominated by the table's unconditional preference for the string. Mean `ll` per position on the
49M fit is A −2.499, B −1.789, C −1.597, D −2.872: `" C"` wins on 127 of 200 items before the
question is read. A per-position debiasing (subtract each position's mean `ll` over the 200 items)
moves the 49M score to 0.26 and the 1.109B score to 0.22 — still chance. The collapse is a property
of the target, not of the question.

The text target removes the artifact: the prediction shares spread to roughly 62/51/47/40 and
65/44/44/47. The score remains chance.

### Context adds nothing on this task

On the same 200 items, the 49M unigram reaches 0.285 `acc_norm`, the order-2 table 0.280, the
order-5 table 0.270. The ordering is unigram ≥ bigram ≥ 5-gram, all inside the interval. Whatever
the 5-gram table knows about the continuation, it does not rank MMLU answers better than the
unigram prior over answer strings. The parameter that would carry world knowledge — long context
over facts — is not doing so here.

## 5. Six-task screen

The same 49M/order-5 table on the 100-item even-indexed halves (`bench/quality/items/six-100.tsv`,
sha256 `7d04ef49…`). Primary metric per task is the one in `bench/quality/README.md`.

| task | primary | score | 95 % CI | chance |
|---|---|---:|---|---:|
| arc_challenge | acc_norm | 0.250 | 0.175–0.343 | 0.25 |
| arc_easy | acc_norm | 0.330 | 0.246–0.427 | 0.25 |
| boolq | acc | 0.560 | 0.462–0.653 | 0.50 |
| hellaswag | acc_norm | 0.230 | 0.158–0.322 | 0.25 |
| piqa | acc_norm | 0.520 | 0.423–0.615 | 0.50 |
| winogrande | acc | 0.550 | 0.452–0.644 | 0.50 |
| **mean** | | **0.407** | | **0.375** |

The +0.032 mean over chance is carried by the three binary tasks at n = 100; no task is
distinguishable from its chance rate. HellaSwag is below chance.

## 6. What this establishes

- The count table at 49M and at 1.109B tokens ranks MMLU choices at chance under a target that is
  not dominated by the letter prior.
- The letter-target MMLU number for this model is not interpretable: it reports `" C"`'s unigram
  probability.
- More context does not help on MMLU: unigram ≥ order-2 ≥ order-5 within noise.

This refutes "the table has usable world knowledge at these scales" for MMLU. It does not refute the
writing target: MMLU ranks declarative answers, and the product question is whether the table
continues prose in the user's distribution. That is W1, and it is measured in bits per byte plus
samples, not here.

## 7. What this does not cover

- The lm-evaluation-harness itself; the package and `torch` are absent on both hosts.
- Few-shot and chain-of-thought MMLU; those change the prompt and are separate protocol versions.
- The full 14,042-item test set; 200 items give a ±0.06 interval, enough to separate chance from a
  knowledge signal of the size a usable model would show, not enough to rank two near-chance arms.
- The dense baseline on these same items; `bench/quality/results/` holds the NQ/Q4 campaign, not a
  paired dense run on this sample.
- Any claim about longer contexts or a larger table; the 1.109B/order-5 table needs 13.19 GB and does
  not fit the laptop.

## 8. Files

```text
bench/mmlu/mmlu-200.jsonl            letter items
bench/mmlu/mmlu-200-text.jsonl       text items
bench/mmlu/mmlu-200.tsv              letter rows, scorer input
bench/mmlu/mmlu-200-text.tsv         text rows, scorer input
bench/mmlu/results/*.jsonl           per-item ll and the three metrics
tools/mmlu-items.py                  builder
bench/tools/items_to_tsv.py          JSONL → TSV
examples/bench_items.rs              scorer
```
