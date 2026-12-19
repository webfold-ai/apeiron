# The 1.00 b/w point: 0-shot falls to 0.68–0.70×, and the rank allocation buys 0.25 PPL

Criterion **Q2** (the quality point at 1.00 b/w). Grade `measured` for every PPL, 0-shot, byte
count and ratio, including the per-section trim map and its verifier. **Q2 stays open and is
refuted at 1.00 b/w for this upstream factor set (`nq8b-v4`) and its rank-64 trims**: the best
measured PPL is **1.8384×** Q4_K_M against the 1.5× bar, and the 0-shot is **0.6802–0.6959×**
against the 0.90 bar. The rank allocation moves PPL by 0.25 at best
(0.08 between the two locations) and the 0-shot by +0.0117 accuracy (+0.0158 in Q4 ratio), **7.2 %** of the 0.2198 ratio gap to 0.90
(6.1 % for the late arm).

## 1. Result

Three trimmed packs from the same source factors, same skeleton (`4a1978ce…`, `Q6_K` head,
`Q4_K` embeddings, byte-identical to the bar's, `1794921128-nq8b-tensor-audit.md`), same PPL binary
(`5f4f9b5c…`), same 0-shot binary (`041588d6…`), tokenizer (`9ac67dd6…`) and 2,048-token
second-half window; their PPLs are `1796026439-nq8b-head-skeleton-logs/ppl-r64-q6k-2048.out`
(14.171265), `ppl-sel-2048.out`
(13.996580) and `ppl-early-2048.out` (13.917270). The control is the untrimmed `nq8b-v4` pack
(`35613a0a…`); its PPL **12.247327** is on the raw `Q8_0` skeleton (`3927454c…`,
`1796019241-nq8b-share-logs/ppl-k33-2048.out`) and its 0-shot is on the `Q6_K` skeleton
(`q2-ctrl.out`). The Q4 denominators are **7.570416** PPL
(`1796019241-nq8b-share-logs/ppl-q4km-2048.out`) and **0.740000** mean 0-shot:
Q4_K_M re-run on this binary (`041588d6…`) on the same 600 items, `q4-replay-*.jsonl`,
`q4-replay-compare.out`. The committed campaign Q4 files agree on 596 of 600 items and differ on
four (`arc_easy` two swaps that cancel, `arc_challenge` two losses); the replay is the denominator.

| pack | trim | file B | payload B | b/w | PPL | × Q4 7.570416 | 0-shot | × Q4 0.740000 |
|---|---|---|---|---:|---:|---:|---:|---:|
| control | none | 884,601,680 | 884,591,568 | 1.018855 | 12.247327 | 1.6178 | 0.5417 | 0.7320 |
| uniform Q1 | −64 on 252 sections | 865,114,448 | 865,104,336 | 0.996410 | 14.171265 | 1.8719 | 0.5033 | 0.6802 |
| spare late | −64 on layers 0–30 | 867,821,008 | 867,810,896 | 0.999528 | 13.996580 | 1.8489 | 0.5133 | 0.6937 |
| spare early | −64 on layers 5–35 | 867,821,008 | 867,810,896 | 0.999528 | **13.917270** | **1.8384** | 0.5150 | 0.6959 |

The Q1 pack's 0-shot is **0.6802×**: **0.5033** against Q4_K_M's **0.7400**, paired difference
**−0.2367 ± 0.0947** (95 % t, df 5), verdict `refute` (`compare-r64.txt`). The untrimmed control at
**1.018855 b/w** scores **0.5417**, ratio **0.7320**, paired **−0.1983 ± 0.0833**
(`compare-ctrl.txt`): the trim to 0.996410 costs **0.0383** of the paired difference, but the
**untrimmed pack is itself 0.732×, below 0.90**. The 1.00-point 0-shot failure is this upstream
factor set's at this rate, not the trim's alone; a fresh refit is not measured. The 1.178785 b/w pack scored **0.7534×**
(`1794937300-nq8b-q2-rented-host.md`) on the committed Q4 files: the 0.996410 pack is **0.0567**
absolute below it (0.5600 → 0.5033) and the untrimmed control **0.0183** below it (0.5600 →
0.5417).

The trim allocation is a real but small PPL lever. The uniform pack leaves **3,116,592 B** of rate
headroom under 1.00 (`0.003590 b/w`); spending **2,706,560 B** (`0.003117 b/w`) of it with the late
block at full rank buys **1.23 %** PPL, 14.171265 → 13.996580. A uniform trim of the same bytes
predicts **13.904838**: the
raw control **12.247327** (`1796019241-nq8b-share-logs/ppl-k33-2048.out`) plus the measured
skeleton offset **0.005667** (14.171265 − 14.165598,
`1796026439-nq8b-head-skeleton.md`) plus the raw rate slope
`(14.165598 − 12.247327) / 19,487,232 = 9.8437e-8 PPL/B` over 16,780,672 B
(`1796019241-nq8b-share-logs/ppl-r64-2048.out`). The late-block location is therefore **0.0917 PPL
worse** than uniform at equal bytes. The early-block control is **13.917270**, **0.57 %** better
than the late-block pack at the same rate: the PPL-optimal allocation spares the **early** layers and
trims the late ones. The depth law measured for residual planes (late 8.92× more sensitive,
`1794896874-nq8b-depth.md`) does not transfer to rank truncation.

The 0-shot does not resolve the allocation. The early pack is **+0.0117** absolute over the uniform
pack (0.5150 against 0.5033) and **+0.0017** over the late pack; the item-level paired flips are
**18 early-only against 11 uniform-only of 600** (exact two-sided binomial p **0.265**) and
**17 early-only against 16 late-only** (p **1.000**). The largest shift, +0.0158 in ratio, is 7.2 %
of the 0.2198 ratio gap to the 0.90 bar; the allocation is not the lever that closes it.

## 2. Why the tail is flat, and what the map does

`src/format/nq.rs` stores `Ŵ = diag(s_post)·U·diag(s_mid)·V·diag(s_pre)`. In the control pack
(`35613a0a…`) the last 32 components carry **1.117 %** of the factor energy pooled (**1.238 %**
per-section mean) and the last 64 **2.233 %** (2.476 %), so no section has cheap trailing ranks:
the uniform trim's **+15.66 %** PPL on the raw pair (14.165598 / 12.247327) is the price of the
19,487,232 B, not of a few bad sections (`rank-energy-32.out`, `rank-energy-64.out`; the PPL pair
is `1796019241-nq8b-share-logs/ppl-r64-2048.out` and `ppl-k33-2048.out`, and the 19,487,232 B is
that receipt's §3 delta).

The component **order** is not a lever either. The component energy is
`s_mid_i² · ||s_post||² · ||s_pre||²` (U and V are sign planes); the 72 `k`/`v` members take their
`qkv` head's `s_mid` and `s_pre` and their own `s_post`. Pooled over all 252 sections (180 heads,
72 members), the 64 smallest components carry **2.149 %** (per-section mean 2.355 %), the last 64 —
the ones `--trim-rank` drops — **2.233 %** (2.476 %), and the 64 largest **2.323 %** (2.603 %). No
head is sorted ascending or descending; all 180 are unordered. A permutation that cut the smallest
components would remove **3.8 %** less diagonal energy than the suffix cut. That fraction is a proxy,
not a PPL bound: the off-diagonal and activation terms are not in it, and a sorted trim is not
scored. The rank lever is the bytes, not which rank. The allocation can only choose *where* the
16,780,672 B comes from.

`tools/nq_convert.py` now takes `--trim-map <file>` of `layer kind trim` lines (`*` for all seven
kinds), overriding `--trim-rank` per section. The q/k/v kinds of one layer share the fused block's
`V`, `s_pre`, `s_mid` and `idx`, so `trim_of` refuses a map that gives them different ranks. The
two probe packs trim **217 of 252 sections by 64 ranks**, payload delta **16,780,672 B**; the
uniform Q1 pack trims all 252 sections, delta 19,487,232 B. The uniform
path is unchanged: a fresh `--trim-rank 64` run reproduces the Q1 pack **byte for byte**,
`66d63fd2…`.

## 3. Verification

`verify-trim.py <full.nqp> <cut.nqp> <trim-map.txt>` checks all 252 sections: `rank − trim`,
`u_words − trim/32`, U as a word prefix, `V` and `s_mid` as prefixes on the heads, and `s_pre`,
`s_post`, `salient_idx` and the salient values equal. It also enforces the reader's invariants — the
same layer count and section order, `rank > 0`, `u_words = ceil(rank/32)`, a non-negative trim in
multiples of 32, q/k/v trims that agree, and each `k`/`v` member's rank equal to its `q` head's — so
a pack `src/format/nq.rs` would refuse cannot pass. The salient values are equal because `s_pre` is
zero at every salient column, so the trim's refit is exactly zero. The payload delta equals the
file delta, 16,780,672 B, in `verify-trim-sel.out` and `verify-trim-early.out`. Two mutations turn
it red (`mutate-check.out`): flipping one `s_post` byte reports `section 1: post differs`, and
setting the header's layer count to 35 fails the section bounds. `pack-sum.py`
reads **0.999528 b/w** and rank sum **653,536** from both probe packs (`pack-sum-sel.out`,
`pack-sum-early.out`). The maps are `trim-map.txt` (late) and `trim-map-early.txt` (early).

## 4. Commands

```sh
bash bench/cpu/1796027574-nq8b-trim-alloc-logs/convert-repro.sh # convert-repro.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/verify-trim.py \
  /home/lucas/models/arelath/nq8b-v4/model.nqp \
  /home/lucas/models/arelath/nq8b-v4-sel/model.nqp \
  bench/cpu/1796027574-nq8b-trim-alloc-logs/trim-map.txt       # verify-trim-sel.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/verify-trim.py \
  /home/lucas/models/arelath/nq8b-v4/model.nqp \
  /home/lucas/models/arelath/nq8b-v4-early/model.nqp \
  bench/cpu/1796027574-nq8b-trim-alloc-logs/trim-map-early.txt # verify-trim-early.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/pack-sum.py \
  /home/lucas/models/arelath/nq8b-v4-sel/model.nqp             # pack-sum-sel.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/pack-sum.py \
  /home/lucas/models/arelath/nq8b-v4-early/model.nqp           # pack-sum-early.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/rank-energy.py \
  /home/lucas/models/arelath/nq8b-v4/model.nqp 32              # rank-energy-32.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/rank-energy.py \
  /home/lucas/models/arelath/nq8b-v4/model.nqp 64              # rank-energy-64.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/mutate-check.py \
  bench/cpu/1796027574-nq8b-trim-alloc-logs/verify-trim.py \
  /home/lucas/models/arelath/nq8b-v4/model.nqp \
  /home/lucas/models/arelath/nq8b-v4-sel/model.nqp             # mutate-check.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/flips.py \
  bench/cpu/1796027574-nq8b-trim-alloc-logs r64 sel            # flips.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/flips.py \
  bench/cpu/1796027574-nq8b-trim-alloc-logs r64 early          # flips-early.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/flips.py \
  bench/cpu/1796027574-nq8b-trim-alloc-logs sel early          # flips-sel-early.out
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/arithmetic.py # arithmetic.out
bash bench/cpu/1796027574-nq8b-trim-alloc-logs/q4-replay.sh       # q4-replay.out (boolq)
bash bench/cpu/1796027574-nq8b-trim-alloc-logs/q4-replay-rest.sh  # q4-replay-rest.out (five tasks)
python3 bench/cpu/1796027574-nq8b-trim-alloc-logs/q4-replay-compare.py \
  bench/cpu/1794937300-nq8b-q2-rented-host-logs \
  bench/cpu/1796027574-nq8b-trim-alloc-logs                     # q4-replay-compare.out
Q=bench/cpu/1796027574-nq8b-trim-alloc-logs
python3 tools/quality-compare.py --nq $Q/r64-*.jsonl --q4 $Q/q4-replay-*.jsonl \
  > $Q/compare-r64.txt
python3 tools/quality-compare.py --nq $Q/sel-*.jsonl --q4 $Q/q4-replay-*.jsonl \
  > $Q/compare-sel.txt
python3 tools/quality-compare.py --nq $Q/early-*.jsonl --q4 $Q/q4-replay-*.jsonl \
  > $Q/compare-early.txt
python3 tools/quality-compare.py --nq $Q/ctrl-*.jsonl --q4 $Q/q4-replay-*.jsonl \
  > $Q/compare-ctrl.txt
```

`convert-repro.sh` hashes `tools/nq_convert.py` before the three conversions and prints each pack
hash; the late and early packs reproduce `9807226b…` and `4339bccc…` from the final converter, and
a fresh uniform `--trim-rank 64` run reproduces `66d63fd2…`. The probe packs that were scored
originally came from an earlier copy of the script (`cece8a40…`, in `convert-sel.out` and
`convert-early.out`); the reproduction is byte-identical, so the scored artifacts are the final
file's output. The earlier uniform regression (`convert-regress.out`) is superseded by the uniform
run in `convert-repro.out`.

PPL and 0-shot run on the OVH box (`ubuntu@139.99.223.161`, 8 vCPU EPYC Milan) through
`~/bin/adg run --`; the PPL scripts are `ppl-sel.sh` and `ppl-early.sh`, the 0-shot scripts
`q2-r64.sh`, `q2-sel.sh`, `q2-early.sh` and `q2-ctrl.sh`; the Q4 replay is `q4-replay.sh` (boolq)
and `q4-replay-rest.sh` (five tasks). The PPL logs hash the binary, skeleton, pack,
tokenizer, data and the Q4_K_M file; the 0-shot logs hash the quality binary, skeleton, pack,
tokenizer and the six item files. The 0-shot arms are the 100-item systematic halves of
`bench/quality/items/`; the Q4 arms are the same-binary replay in this directory, and the
committed campaign files in `bench/cpu/1794937300-nq8b-q2-rented-host-logs/` are the cross-check
(`q4-replay-compare.out`). `tools/quality-compare.py` prints the tables: `compare-r64.txt`,
`compare-sel.txt`, `compare-early.txt` and `compare-ctrl.txt`; `flips.out`, `flips-early.out` and
`flips-sel-early.out` print the item-level flips and the exact binomial p.

Hydrogen `-xhigh` reviewed this receipt twice. The first review (`review-hydrogen.out`) refused a
stale converter hash, missing inline sources, the verifier gaps, the cross-binary Q4 denominator,
unit mixing and the unweighted energy pool; the second (`review2-hydrogen.out`) refused the
control's skeleton attribution, the headroom arithmetic, the missing flips logs, the partial Q4
replay and a Q2 scope wider than the tested factor set. Every finding is applied in the sections
above; the review is critique, and each accepted claim resolves to the named `.out` file.

The uniform 0-shot task means (NQ/Q4/ratio): boolq 0.56/0.88/0.6364, piqa 0.68/0.77/0.8831,
hellaswag 0.53/0.74/0.7162, winogrande 0.46/0.76/0.6053, arc_easy 0.48/0.79/0.6076,
arc_challenge 0.31/0.50/0.6200. The late-spared arm (NQ/Q4/ratio): 0.54/0.6136, 0.68/0.8831,
0.54/0.7297, 0.49/0.6447, 0.51/0.6456, 0.32/0.6400. The early-spared arm: 0.55/0.6250,
0.69/0.8961, 0.53/0.7162, 0.48/0.6316, 0.52/0.6582, 0.32/0.6400. The control: 0.60/0.6818,
0.70/0.9091, 0.53/0.7162, 0.50/0.6579, 0.56/0.7089, 0.36/0.7200.

## 5. What this does not cover

- One dataset, one 2,048-token window at ctx 2048, one binary and one host. The 25-window pooled line
  and the 8,192-token row are not measured on these packs.
- The 0-shot screen is 100 items per task; the task means move by a few points on a different
  subsample, and the 0.010–0.012 allocation differences are inside that noise. The Q4 denominator
  is the replayed same-binary run, not the committed campaign files: those differ on four of 600
  items and put the mean at 0.743333 against the replay's 0.740000.
- The early-spared pack is the best of the three on both PPL and the 0-shot mean, but the early
  control was chosen after the late one and its 0-shot is not separated from the late arm
  (flips 17–16, p 1.000); the Q2 verdict does not rest on which of the two locations wins.
- The Q4 0-shot denominators are the same-binary replay (`q4-replay-*.jsonl`), measured on the box
  with `041588d6…`; the replay is item-identical to the committed campaign on 596 of 600 items.
  `arc_challenge` moves 0.52 → 0.50 and every ratio in this receipt uses 0.50.
- Q2's bars are 1.5× Q4 PPL and 0.90× Q4 0-shot. The measured 1.00-b/w range is 1.8384–1.8719× and
  0.6802–0.6959×; the untrimmed control is 0.7320×. Neither closes, and the 0.80 b/w point and every
  `nq_fit` pack remain outside.
