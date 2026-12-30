# The learned trailing layer does not move the count mixture

Question: the realized 12-expert count mixture is 1.3518 b/B at 1.109B tokens and its per-token
best is 1.1070. A dense gate over the same experts collects 0.0024 of that 0.2449 gap. This batch
asks the other question: does a member whose state the n-gram table cannot hold collect more of it?

Two members were built: one Mamba-3-shaped state-space expert, read as a per-token tilt against the
base's own row, and one single-head attention layer fitted as a candidate proposer and scored on
`recall@32`. With them, a per-document partition of the fit documents into eight count leaves.

Date: 2026-12-05. Grade: `measured` for the mamba3 rows and the leaves rows, cited to
`bench/runs/bank/2026-12-05-tournament/c1-mamba3.log`, `bench/runs/bank/2026-12-04-gain/` and
`bench/runs/bank/2026-12-05-leaves/`; `model` for the proposer's cost figures. Status: the
state-space arm ran, the proposer arm did not. Host: the OVH box (Sydney, 8 vCPU EPYC Milan). The
three modules are removed from the tree; the logs and this note are the receipt for them.

## Result

Fit 1,109.0M tokens, val 9.3M tokens, 13 experts, `--kn-gain-pairs 231203669 --kn-deep-rank count`,
1,157,659 tuning tokens, 4,619,935 score tokens.

| read | b/B | against the reference | log |
| --- | --- | --- | --- |
| base expert alone (`--kn 4`, cut 231.2M) | 1.5080 | — | `c1-mamba3.log:19` |
| mamba3 `d32 r8` expert alone | 1.5089 | +0.0009 | `c1-mamba3.log:31` |
| 12-expert mix, same table and cut | 1.3518 | — | `cut4-count-231m.log:17` |
| 13-expert mix with mamba3 | 1.3520 | +0.0002 | `c1-mamba3.log:18` |
| 12-expert mix + token gate | 1.3494 | −0.0024 | `a4-gate.log:20` |
| per-token ceiling, 12 experts | 1.1070 | — | `cut4-count-231m.log:38` |
| per-token ceiling, 13 experts | 1.1069 | −0.0001 | `c1-mamba3.log:40` |

The two arms are separate runs: the 12-expert row is `cut4-count-231m.log`, the 13-expert rows are
`c1-mamba3.log`. Both fit the same shard, take the same 231,203,669-pair cut and score the same
4,619,935 tokens. The tune-half EM they report differs by 0.0002 (1.3492 against 1.3494), which is
the resolution of the ±0.0002 the 13th member is credited with. `c1-mamba3.log` was terminated after
the score lines printed, so it carries no wall, RSS or exit status; every row quoted here is a
printed line.

The Mamba-3 expert: 1,215,024 parameters (1,213,168 of them the vocab readout), fitted on 150,000
tokens in 76.2 s, mean loss 4.9653, last 8.4259 bits/token, no divergence. EM weight 0.0324. It was
the max-probability expert on 1,915,243 of the 4,619,935 score tokens.

## Findings

1. **The expert adds nothing beyond the prior it was anchored on.** Alone it scores 1.5089 against
   the base read's 1.5080: 0.0009 worse. It was initialised at the base table's own continuation
   unigram, so this row says the fitted correction does not improve on that start. It does not
   distinguish a learned marginal from near-zero weights; the log has no weight-norm row.
2. **The mixture does not read it.** 1.3520 with the expert against 1.3518 without it, and the arm
   stays 0.0026 above the gate. The oracle-wins line names the mechanism: the expert takes 1,915,174
   of the base's 2,193,921 max-probability wins (`base` falls to 278,747), while the `doc*` and
   `decay*` experts move by 51 tokens or fewer. It replaces the base as argmax where the base was
   already argmax; it does not add reach, which is why its ceiling moves 0.0001.
3. **The bound has not moved.** The 13-expert per-token ceiling is 1.1069 against 1.1070 for twelve.
   The mixture sits 0.2450 above its own ceiling: credit assignment over fixed reads, as
   `2026-12-05-tournament/README.md` found.
4. **The fit cannot be scaled on this host.** 150,000 tokens in 76.2 s is 1,969 tok/s, so one pass
   over the 1.109B-token shard is about 156 h on the box's 8 vCPU. The subsample is not a budget
   choice; the full-shard arm is a different host.
5. **The proposer never ran.** The layer is a hashed-embedding (4096 buckets), single-head causal
   attention, `d = 32`, window 64, rank-4 readout, fitted to rank the target inside `top-32`; at an
   in-cut cost of 1 bit and a 0.6-bit normaliser penalty, `recall@32` of 0.70 is what reaches
   0.9 b/B on this corpus. There is no recall row, so the mechanism is untested, not refuted, and
   the 0.70 is an `anchor` from the tilted read's algebra, not a measurement.
6. **The document partition is refuted separately**, at 48.4M tokens: 0.0008 b/B under the
   deployable routed read and 0.0063 under an omniscient selector, against a 0.02 bar; the router
   is at chance (13.5% best-leaf selections against 12.5%) and the best-leaf oracle buys the same
   0.184 b/B over eight content-free leaves. See `2026-12-05-count-partition.md`.

## What was removed and what stays

Removed from `examples/token_bank/`: `tilt.rs`, `proposer.rs`, `leaves.rs`, and their wiring in
`convex.rs`, `mixture.rs` and `main.rs` (`--mamba3`, the `--m3-*` dials, `--propose`, the `--pro-*`
dials, `token_bank leaves`). None of the three was ever committed.

Kept: the deep-cut arm (`--kn-gain-pairs`, `--kn-deep-rank`), the token gate, the elliptic
count-attention head in `attn.rs` and its tests, and every log above. The deep cut's deployed rank is
`count` at 1.3518; `gain` scores 1.3502 at the same 231.2M-pair budget, which is 0.0016 and below
the 0.005 bar that arm pre-registered, so the gain rank stays as the mechanism both receipts name
and not as a win (`2026-12-04-count-pack.md`).

## Defects the review found in the kept head

Three, all in the generation path and all older than this batch:

1. **`--count-attn` never fired a token during generation.** `CountAttn::window` returned `None`
   when `index.cells.len() <= t`, and generation indexes `0..doc.len()` then reads at `doc.len()`,
   so the head indexed every step and was refused every step. The query cell at that position is
   the fold's current state, which is the value `push` would have stored; `window` now takes it
   from the fold. `the_generation_position_reads_the_fold_it_has_not_indexed` fails on the old
   guard and passes on the new one.
2. **`--attn-power` reached the score pass and not the generated tokens.** `generate_chunk` read
   the head with `CountAttn::prob`, which is the row at `power = 1`. It now calls
   `CountAttn::pool` with the model's power over the same base function the pass uses.
3. **`--attn-alpha` set the bandwidth and left `alpha` at the constant.** `CountAttn::fit` took its
   fourth argument as `bandwidth` and wrote `alpha: ATTN_ALPHA`; the pilot bandwidth was then
   overwritten per expert, so the flag changed nothing. `fit` now takes `alpha` and the bandwidth
   defaults to [`ATTN_BANDWIDTH`].

None of the three is measured: the head still has no arm, and the fixes are read and tested, not
scored. They are named here because the alternative was committing a flag that runs, a path that
cannot fire, and a doc comment saying the flag works.

## Command

```sh
~/bin/adg run -- ./target/release/examples/token_bank convex \
  --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle \
  --mamba3 --m3-d 32 --m3-r 8 --m3-tokens 150000
```

`--mamba3` and the `--m3-*` dials no longer exist; the command is the one that produced the log, not
one that reruns against today's tree. The token-gate row is `a4-gate.log`, whose flags are the `BASE`
block in `2026-12-05-tournament/README.md` plus `--token-gate`.

## What this does not cover

- 150,000 fit tokens of 1.109B: the arm is a 1/7000 subsample of the corpus the count table reads.
- One size (`d32 r8`) and one Mamba-3 reading. No sweep of `d`, rank, learning rate or fit tokens.
- No proposer row at all: `recall@32` is unknown, so no arm here tests adding reach inside the cut.
- No arm for the elliptic count-attention head: every b/B row above is the committed precision-cell
  head, so the rewrite's own quality is unmeasured in both directions, and the three generation-path
  fixes above have a test each and no score.
- The 12-expert and 13-expert rows are two runs, not an interleaved pair; the 0.0002 is at the tune
  difference's scale and is not resolved from zero.
- No phone-resident figure and no 1M context. This changes no row in `GOAL.md`; it is a receipt for
  the count research line at 0.9 b/B, not a Q1/Q2/T1 result.
