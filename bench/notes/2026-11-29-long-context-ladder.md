# Long-context ladder: 4 levels 1.4436, 7 levels 1.4132 on Dolly val

The fixed 4-gram fit leaves context on the table. This note measures what each additional level buys on
the same 49M-token corpus, and what it costs in bytes and RSS.

## Command

On the box, one binary, `--kn 8`, no prompt:

```sh
./target/release/examples/token_bank convex \
  --fit ~/corpus/combined.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 8 --kn-deep-min-total 12 --decay 64,512 \
  --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 --depth-experts 2 \
  --alpha 0.5 --sample 4 --threads 8 --count-attn --attn-copy --turn-table
```

`combined.tok` is 195,894,616 B = 48,973,654 `u32` tokens. Fit wall 36.45 s, RSS 11,779,616 KB
(11.78 GB). The 1.109B ClimbMix fit in the main note is a different corpus and is not comparable.

## Table bytes by level

```text
[839161, 59716872, 231710040, 430762248, 566760608, 680102448, 793448453, 1811184]
```

| levels kept | cumulative bytes | GB | Dolly val mix |
|---:|---:|---:|---:|
| 1 | 839,161 | 0.0008 | 2.3869 |
| 2 | 60,556,033 | 0.061 | 1.6657 |
| 3 | 292,266,073 | 0.292 | 1.4962 |
| 4 | 723,028,321 | 0.723 | 1.4436 |
| 5 | 1,289,788,929 | 1.290 | 1.4254 |
| 6 | 1,969,891,377 | 1.970 | 1.4175 |
| 7 | 2,763,339,830 | 2.763 | 1.4132 |
| 8 | 2,765,151,014 | 2.765 | 1.4132 |

The layer line prints `cap d` for a read stopped after level `d`; `cap 7` adds only 1.8 MB and no
score. The score saturates at `cap 6` (7 levels).

## Reading

- **4 → 5 levels: +0.0182 b/B for 0.567 GB.** The best marginal level.
- **5 → 6: +0.0079 for 0.680 GB.**
- **6 → 7: +0.0043 for 0.793 GB.**
- **7 → 8: +0.0000 for 0.002 GB.**

The laptop's 2 GB cap fits 5 levels (1.29 GB table + ~0.3 GB session/arena/cache) with ~0.4 GB
margin; 6 levels (1.97 GB) leaves no runtime. The box fits 7 levels at 2.76 GB and 11.78 GB RSS.
The 11.78 GB is the measured process ceiling; the table bytes are 2.76 GB, so the gap is hash
overhead, `Level::stats`, and the score pass, not the counts.

The read is already variable-order per position: `reads_view` stops at a level whose
`ContextStat::total < min_total`, so a rare context backs off even when the fit kept the level.
What is fixed is the **fit order**; the ladder is the policy for choosing it from the corpus's
conditional-entropy gain per byte.

## Generation

Prompt `The Roman Empire was`, `--gen 32 --temp 0.7 --seed 1`, order 4:

```text
The Roman Empire was! I'm glad for kids to learn more about the evolution of the evolution of the
evolution of the evolution of the evolution of the evolution of the evolution of the
```

Order 8, same prompt, same seed:

```text
The Roman Empire was! I'm glad you enjoyed it and if you have made a huge difference in the appearance
or feel of your skin after using the oil at all? If so
```

The 4-gram loop is gone at order 8. The text is still weak, but the long-range dependency is the
mechanism that changes it, not a repetition penalty. A hard `--no-repeat 3` also breaks the exact
3-gram loop (`...evolution of the evolutionary process of the block farm`) at order 4; it is a
decoder control, not a substitute for context.

## Attempts and selection

Eight attempts, 32 tokens, temperature 0.7, order 4, no `--no-repeat`, one seed sequence:

| attempt | raw bits | repeated 3-gram share | penalised rank |
|---:|---:|---:|---:|
| 0 | 2.303 | 0.57 | 4.570 |
| 1 | 3.043 | 0.30 | 4.243 |
| 2 | 1.966 | 0.67 | 4.632 |
| 3 | **1.220** | 0.77 | 4.286 |
| 4 | 4.272 | 0.20 | 5.072 |
| 5 | 1.651 | 0.63 | 4.184 |
| 6 | 1.859 | 0.40 | **3.459** |
| 7 | 2.262 | 0.30 | 3.462 |

Raw likelihood selects attempt 3, the `the most recent version of the ...` loop. A loop is the
model's most likely continuation, so **raw bits are not a selector**. A 4-bit penalty per repeated
3-gram moves the choice to attempt 6, which is still a 1-gram digit loop
(`...in the early 19555555555555555`). The hard `--no-repeat 3` run selects a non-looping attempt at
3.055 bits, but its text is factually wrong (`an American politician`). Selection ranks the candidates
it has; it cannot add quality the candidate set lacks. The order-8 continuation is the mechanism that
changes the candidate set.

The 4-bit weight is hand-set above the measured 3.05-bit gap between the loop (1.220) and the most
diverse attempt (4.272). It is a decoder control, not a fitted parameter.

Decode rate with the full 151,646-way vocabulary scan. Single-threaded: **41.3 tok/s at order 4
(0.775 s / 32 tokens)** and **30.9 tok/s at order 8 (1.035 s / 32 tokens)**. The vocabulary loop is
independent per token, so it now runs over `--threads` workers: **232–237 tok/s at order 4** and
**184.6 tok/s at order 8** with 8 workers, same seed, same text, distribution-sum error 8.4e-15.
The count reads are O(1); the scan is the cost, and the parallel split is the first exact fix. A
successor-list sampler is the next throughput step, not a larger cap.

## What this does not establish

- **The 1.109B ClimbMix score at order 8.** The table would be roughly 10× the 49M fit; it was not
  run.
- **A laptop number.** 11.78 GB RSS is the box; the laptop cannot resident this fit.
- **Precision at the longer context.** Dolly val scores a distribution, not a copied answer; the
  turn-table precision run is M0.
- **A per-document adaptive order.** The read backs off by support, but the fit order is still one
  constant per corpus.

## Code

`examples/token_bank.rs`: `--kn`, `--kn-deep-min-total`, `--no-repeat`, `--attempts`,
`generate_chunk`, `gen_rank`, `repeated_three`.
`src/token_kn.rs`: `MAX_ORDER = 8`, `KnView::depth_max`, `reads_view`.
