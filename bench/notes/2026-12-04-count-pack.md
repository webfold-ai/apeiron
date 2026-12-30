# Packing the count fold: 8-bit is free, whole-context ranking is a small tight-budget win

Date: 2026-12-04. Status: **the packed table is score-neutral; ranking whole contexts by gain beats
ranking them by count, by 0.0016–0.0045 b/B at 1.1B tokens, below the pre-registered 0.005 bar**.
Grade: `measured` on `bench/notes/2026-12-04-count-pack-probe.py` and its order-5 and order-4 `.out`
logs (byte fold, this laptop), and on the `token_bank convex` arms below (OVH EPYC Milan, 8 vCPU,
32 GiB).

## The question

The COUNT format stores 8-bit scores and a top-K row per history; CP stores 2-bit row codes; GateRQ
allocates precision by the gate rather than by access frequency. Which of those helps a standalone
count fold, and which only buys bytes? The byte fold at order 5 is the testbed: 2.4657 b/B frozen,
2.1954 streaming, 5.93 MiB (`bench/notes/2026-11-28-count-stream.md`).

## Protocol, byte fold

Tiny Shakespeare, sha256 `86c4e6aa…65ed`, 81 % fit, 9 % calibration folded unscored, 10 % test
scored. Every byte predicted before it is folded. Discounts from the count-of-counts, clipped to
[0.1, 0.9]. Vocab 65.

The exact arm reproduces the committed rows (`bench/notes/2026-11-28-count-stream.md`): 2.4657
frozen and 2.1954 streaming at order 5, 2.5941 and 2.3649 at order 4. That is the check that the
replica is the same read. The rows are produced by
the probe's argument order, `path then order`:

```sh
python3 bench/notes/2026-12-04-count-pack-probe.py /tmp/opencode/tinyshakespeare.txt 5 \
  > bench/notes/2026-12-04-count-pack-probe.out
python3 bench/notes/2026-12-04-count-pack-probe.py /tmp/opencode/tinyshakespeare.txt 4 \
  > bench/notes/2026-12-04-count-pack-probe-order4.out
```

Variants are applied to the frozen table only, at the deepest level:

- **count-prune**: keep the highest-count `(context, symbol)` pairs. This can break a row.
- **count-context**: keep whole contexts, ranked by total count, until the pair budget is spent.
- **gain-prune**: keep whole contexts, ranked by
  `Σ_c count(h,c) · ln(p_full(c|h) / p_backoff(c|h))`, the fit-time log-loss gain over the order-4
  read, accumulated from the fit split.
- **count-quant**: per-context `b`-bit counts, rescaled by the context maximum.

`count-context` is the token table's control: the Rust port ranks whole contexts in both arms, so
the pair cut is a different table geometry, not a paired comparison.

## Results, order 5

Pair cut and quantisation:

| variant | kept / 133,293 | b/B | Δ vs exact |
|---|---:|---:|---:|
| exact frozen | 100 % | 2.4657 | — |
| count-prune 50 % | 66,646 | 2.5820 | +0.1163 |
| count-prune 25 % | 33,323 | 2.7707 | +0.3050 |
| count-prune 10 % | 13,329 | 3.0973 | +0.6316 |
| count-prune 5 % | 6,664 | 3.2642 | +0.7985 |
| 8-bit counts | 100 % | 2.4659 | +0.0002 |
| 4-bit counts | 100 % | 2.5023 | +0.0366 |
| 2-bit counts | 100 % | 2.7741 | +0.3084 |

Whole-context cut, both arms at the same pair budget:

| budget | count-context | gain-prune | gap |
|---|---:|---:|---:|
| 75 % | 2.4756 | 2.4753 | 0.0003 |
| 50 % | 2.5026 | 2.4673 | 0.0353 |
| 25 % | 2.5310 | 2.4711 | 0.0599 |
| 20 % | 2.5420 | 2.4756 | 0.0664 |
| 15 % | 2.5502 | 2.4838 | 0.0664 |
| 10 % | 2.5628 | 2.4969 | 0.0659 |
| 5 % | 2.5749 | 2.5234 | 0.0515 |

Order 4 reproduces the tight-budget advantage: at 25 % of 48,539 pairs, the pair cut is 3.0735 against
gain 2.6876; at 50 %, 2.7205 against 2.6402; at 75 % the pair cut and gain tie (2.6310 / 2.6302).
The whole-context count arm on order 4 is 2.7875 at 25 %, 2.6843 at 50 % and 2.6179 at 75 %, so the
gain's advantage is a tight-budget effect and reverses by 0.012 at 75 % there
(`bench/notes/2026-12-04-count-pack-probe-order4.out`).

## Results, 1.109B token table

ClimbMix `train.tok`, 1,109,029,017 tokens, `val40.tok` 9.3M tokens held out, Qwen3 0.6B tokenizer
(151,646 tokens), 4 levels, scored with the recorded 12-expert mix. `--kn-deep-min-total` cuts the
candidate set; `--kn-gain-pairs` sets the deepest-level pair budget; `--kn-deep-rank` chooses the
ordering. Table bytes and the pair counts are from `kn tables`; the score is `convex mix` b/B. The
paired arms differ only in the value of `--kn-deep-rank`:

```sh
./target/release/examples/token_bank convex \
  --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle
```

The recorded cut-12 control is the same command with `--kn-deep-min-total 12` and no
`--kn-gain-pairs`/`--kn-deep-rank`. The 100M and 50M arms change `--kn-gain-pairs`; the cut-2 arm
changes `--kn-deep-min-total`.

| arm | candidate pairs | kept pairs | b/B | kn base | table bytes | peak RSS | command wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| count threshold, cut 12 (recorded) | — | 231,203,669 | 1.3518 | 1.5080 | 5,125,801,030 | 11.30 GiB | 3:44 |
| cut 4, count rank, 231.2M | 317,682,966 | 231,203,665 | 1.3518 | 1.5080 | 5,125,801,003 | 13.47 GiB | 5:20 |
| cut 4, gain rank, 231.2M | 317,682,966 | 231,203,665 | **1.3502** | 1.5047 | 5,125,801,003 | 13.47 GiB | 6:23 |
| cut 2, gain rank, 231.2M | 396,185,957 | 231,203,665 | **1.3502** | 1.5047 | 5,125,801,003 | 15.96 GiB | 7:01 |
| cut 4, count rank, 100M | 317,682,966 | 99,999,997 | 1.3659 | 1.5200 | 3,749,287,093 | 13.47 GiB | 5:04 |
| cut 4, gain rank, 100M | 317,682,966 | 99,999,997 | 1.3621 | 1.5137 | 3,749,287,093 | 13.47 GiB | 6:13 |
| cut 4, count rank, 50M | 317,682,966 | 49,999,997 | 1.3752 | 1.5278 | 3,224,715,658 | 13.47 GiB | 4:54 |
| cut 4, gain rank, 50M | 317,682,966 | 49,999,997 | **1.3707** | 1.5207 | 3,222,905,226 | 13.47 GiB | 6:09 |

Logs: `bench/runs/bank/2026-12-04-gain/` holds the eight arm logs, the post-fix count rerun,
`workspace-test.log`, and the two clippy logs.

The uncut 4-gram level is 549,612,467 pairs (`bench/notes/2026-11-29-order5-1b.md`), so 231.2M is
42 % and 100M is 18 % of the uncut pairs. The candidate set at cut 4 is 58 % of uncut; at cut 2,
72 %. A cut-2 count arm was run and terminated by the 16 GiB guard before scoring; it is not part of
the comparison, and the cut-2 gain arm is used only to show the candidate set is neutral against
cut 4's gain arm.

## What the numbers say

1. **The packed format does not improve the score.** 8-bit counts cost 0.0002 b/B at order 5 and
   0.0004 at order 4 — inside any run-to-run difference on this corpus. 4-bit is not free (0.037)
   and 2-bit is a different model (0.308). CP's 2-bit code is not a free compression of the byte
   table; whether it helps the token table is untested here.
2. **The ranking is real but second-order.** On the byte fold, whole-context count costs 0.065 b/B
   at a quarter of the pairs; gain costs 0.005. At 1.109B the same ordering wins 0.0016 b/B at 42 %
   of the uncut pairs, 0.0038 at 18 % and 0.0045 at 9 %. The pre-registered falsifier — 0.005 at a
   matched budget — fires: 1.3502 against 1.3518 at the recorded 231.2M-pair budget, and the
   advantage stays below 0.005 at every budget tested.
3. **The pair budget is first-order.** Count at 231M scores 1.3518; gain at 100M scores 1.3621;
   gain at 50M scores 1.3707. An ordering cannot buy back a budget halved. The gain's advantage
   grows as the budget tightens (0.0016, 0.0038, 0.0045), but the tightest budget, where its margin
   is largest, scores 1.3707 — 0.0189 b/B worse than the count threshold at the recorded 231.2M
   budget.
4. **The candidate set and the refold are neutral.** Cut 4 + count rank reproduces the cut-12
   threshold's 1.3518 to four decimals, and gain ranks 1.3502 at both cut 2 and cut 4; the two
   candidate sets differ by 25 % of the pairs and cost the same score. The count control was rerun
   after the port's `f64`/unigram fixes and reproduces 1.3518 again. The only difference between the
   paired arms is which contexts survive.
5. **The byte fold's 0.305 was the unit, not the ranking.** A pair cut fragments rows; a whole-context
   count cut at 25 % costs 0.065. The token port ranks whole contexts in both arms, so
   its 0.0016 is the same statistic at a larger alphabet and a milder budget cut. The 0.305 row is
   a count-threshold result, not a gain-ranking result, and the earlier claim that it was the
   ranking's margin was wrong.
6. **Gain keeps more, smaller contexts.** At 231.2M pairs, count keeps 9.57M contexts and gain 10.35M
   (+8.2 %); at 100M, 0.85M against 0.88M (+3.5 %); at 50M, 179,331 against 190,648 (+6.3 %). Mean
   row size falls by the same proportion. The gain criterion spends the budget on contexts the
   backoff cannot predict, which are slightly more numerous and individually smaller. That suggests,
   but does not measure, the direction an explicit top-K row cap would take: cut bytes per context
   instead of dropping whole contexts.

## The port

`TokenKn::fit_pruned_parallel` filters the deepest contexts by `deep_min_total`, a count threshold,
before folding their pairs. `fit_gain_parallel` keeps that two-pass fit as the candidate filter and
then ranks the survivors by fit-time gain, recomputing each read from the token history because a
hashed order-4/5 key cannot be backed off by truncation. It refolds only the kept contexts, re-derives
the discounts on the refolded table, and returns the same layout the threshold fit returns.
`fit_rank_parallel` takes `DeepRank::Gain` or `DeepRank::Count`; the count arm is the control and
differs only in the ordering. The accumulator is one `f32` per context slot (12 B/slot, open
addressed), not a pair table.

The falsifier was named before the port: on the 1.109B token corpus, gain-ranked contexts at a
matched pair budget must beat the count threshold by at least 0.005 b/B, the gain arm's own cost at
a quarter of the byte pairs. It does not: 0.0016 at the recorded 231.2M pairs and 0.0045 at 50M.
The threshold stays the default; the gain rank is available for a pack that must cut below the
recorded budget, where its margin is larger and the absolute score is already worse.

## Review

`agy --model gemini-4-hydrogen-high` read the port, the table and the logs. It refused the order-4
rows and the probe command (no artifact in this note; both are now logged), the `fit wall` label
(the values are total command elapsed, so the column is `command wall`), the `0.020` gap (0.0189),
the `6–8 %` context difference (3–8 %), and the CP 2-bit `capacity lever` sentence (untested here).
It found the `order == 1` underflow in the gain walk and the `u32 → f32` total tie above 2^24; both
are fixed, and the unigram refusal is asserted in the test. The 39 `token_kn` tests pass on the box,
and `cargo test --workspace --locked` passes there with 0 failures. A second pass refused the missing
log paths and the unbacked workspace-test claim; both resolve under
`bench/runs/bank/2026-12-04-gain/`.

## What this does not establish

The byte variants are frozen-table only; the streaming arm is the exact read and no streaming variant
was scored. The gain is computed on the fit split against the candidate table's backoff, so it is an
estimate, not an oracle. The 1.109B table is a standalone compression artifact, not the 7B pack; one
corpus and one tokenizer; `val40` is 0.8 % of the fit tokens. The wall is the full command on box
CPU, not the laptop's. The Rust port is covered by one unit test and the 1.109B arms; the maintainer
gate has not run.
