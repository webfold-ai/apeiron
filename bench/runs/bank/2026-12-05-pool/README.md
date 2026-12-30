# The per-bucket pool's 0.143 b/B is retracted; the causal pool buys 0.016–0.018, the prefix split and the interaction 0.000

Question: does the log-linear pool over the twelve count experts beat the convex mixture on held-out
positions, and how much of the gain is the pool's global weights versus the eight context buckets?

Answer: **the per-bucket row is retracted.** The bucket was chosen with `doc.count(y) > 0`, where `y`
is the target token, and `pool_bits` then used that bucket's weights for the normalizer over every
candidate. The weights were selected by the label, so the reported 1.2052 b/B is not a normalized
held-out cross-entropy. The causal line is the **global pool at 1.3327 b/B** (+0.0157 over convex
1.3484), a **bucket-wise refit with the constant key at 1.3303** (+0.0182; +0.0025 over global),
and **1.3300 with the candidate interaction** (+0.0184). The corrected `prev repeat` split scores
**1.3305** (+0.0179) and **1.3303** with the interaction (+0.0181): **0.0002 worse than the refit
(0.0003 with the interaction).** The split is real (198/311 depth-3 tune rows) but buys nothing; the
+0.0022–0.0027 over global is the second-stage refit at ridge 1, which the constant key already
produced. The interaction — `1[y ∈ D_t] · log p_doc(y)` as one candidate feature inside the same
normalizer — adds 0.0003 over the refit and 0.0002 over the split, also nothing. The leaked gain was
the target's label, not an effect this candidate feature recovers. The T2 receipt's 1.2046 inherits
the leak and is retracted with this one.

Date: 2026-12-05. Host: the OVH box (Sydney, 8 vCPU EPYC Milan, 32 GiB). Grade: `measured` for the
causal rows; the leaked bucket row is `retracted`, not evidence.

Criterion: **Q2** (quality), mechanism screen. Scope: the Qwen3-0.6B tokenizer (151,646 ids),
ClimbMix `val40`, 20,000 score positions on stride 231 and 512 tune positions on stride 9,045. This
is not the 7B pack, not the laptop, not the product artifact.

## The corrected bucket key (review finding)

The first "causal" key was `prev.is_some_and(|token| doc.count(token) > 0)`. At position `t`, `doc`
already contains the token at `t-1`, so that predicate is true whenever a previous token exists: it
is `prev.is_some()`, not "the previous token was already in the document". The log confirms it —
511 of 512 tune rows are `prev doc 1` (509 in bucket 7, one each in buckets 3 and 5) and one row in
bucket 0 is `prev doc 0` because it has no previous token. The 1.3303 b/B row from that key is
therefore not a context split; it is the global prior re-fitted on the 509-row bucket 7, and its
+0.0025 b/B is that re-fit.

The corrected key tests the prior token before the push: `doc.count(prev) > 1`, i.e. the previous
token had an earlier occurrence. The depth-3 tune rows split 198 (`prev repeat 0`) / 311
(`prev repeat 1`); buckets 0, 2 and 4 hold one row each below depth 3 and keep the global prior. The
split fit is **1.3775 b/B on tune** (+0.0498 over convex, +0.0073 over global) and **1.3305 on
score** (+0.0179 over convex, +0.0022 over global). The control is the same second-stage fit with
the constant key (`prev.is_some()`, 509 rows in bucket 7): **1.3817 on tune** (+0.0425, +0.0031
over global) and **1.3303 on score** (+0.0182, +0.0025 over global). The split improves tune by
0.0042 b/B and loses **0.0002** on score, so the tune gain is overfitting on 512 rows and the
+0.0022 over global is the refit, not the split. The slices say the same: against the refit, the
split is worse on covered (4.1332 → 4.1457) and better on novel (8.1403 → 8.1246), a near-cancel
that leaves the −0.0002 score; against global, the novel slice is still worse (8.1246 vs 8.1070).
This does not say no prefix key can help; it says this key, at ridge 1 on 512 rows, loses to the
constant-key refit. The interaction global row does not use the bucket and is unaffected; its bucket
row is rerun with the corrected key.

## Retraction

The code in `collect_tune` and `score_sample` set

```rust
let doc_covered = doc.count(y) > 0;            // y is the target
let bucket = depth * 2 + usize::from(doc_covered);
```

and `pool_bits` used `pool[bucket]` for `Z(x) = Σ_{y'} exp(Σ_k a_k log p_k(y' | x))`. A model may
use a candidate feature such as `1[y ∈ D_t]`, but then the normalizer must use each candidate's own
feature; here the target's bucket was used for the whole sum. The score is therefore not normalized,
and the bucket fit was free to choose the regime that suits the label. The leak's size is bounded by
the binary entropy of the target-in-document split: the covered share is 11,865/20,000 = 59.3%, so
`H(0.593) = 0.975 b/t = 0.225 b/B`. The measured bucket gain of 0.1275 b/B is 57% of that, which is
the signature of label routing rather than a context effect.

The receipt's bucket labels were also inverted: `bucket 6` is depth 3 with the target **not** in the
document (193 tune rows), and `bucket 7` is depth 3 with the target **in** the document (316 rows).
The doc weight is −0.1577 in bucket 6 and +0.2715 in bucket 7. Read correctly, the fit suppresses the
document expert when the target is novel and boosts it when the target is covered — exactly the
label-conditioned sign flip the leak allows.

The corrected key is the previous token's earlier occurrence, tested before the push:

```rust
let prev_repeat = prev.is_some_and(|token| doc.count(token) > 1);
let bucket = depth * 2 + usize::from(prev_repeat);
```

The target's own status is still reported as the covered/novel slice, never used to choose the
weights. The `--pool-interact` arm takes the direct route: `1[y ∈ D_t] · log p_doc(y)` is one
candidate feature inside the same normalized sum, so each candidate's own indicator is used, not the
target's for the whole sum.

## Command

```sh
bench/runs/bank/2026-12-05-pool/run-t0-t1.sh
```

which is the §7 control plus `--pool-probe 20000 --pool-tune 512 --pool-ridge 1`, exiting after the
measurement. The corrected run fits the KN fold first (284.1 s; 1,109,029,017 tokens; tables 1.8 MB
+ 313.7 MB + 2.381 GB + 2.429 GB = 5.13 GB; count-1 discounts 0.601/0.719/0.732 by depth, the
deepest level's triple 0.732/1.136/1.426). Log:
`bench/runs/bank/2026-12-05-pool/t0-t1-global.log` is the retracted target-key run;
`t1-causal.log` is the degenerate `prev doc` key and `t1-causal2.log` the corrected `prev repeat`
key. The global rows agree bit-for-bit across the two causal runs.

Sample: 512 tune positions on stride 9,045 of the tune half, 20,000 score positions on stride 231
of the score half. The score half is disjoint from the tune half. Base read 6.5284 bits/token
= 1.5069 b/B at 4.33 B/token, the same 6.5284 the rerank probe measured on the same stride
(`bench/runs/bank/2026-12-05-rerank/step0-cuts.log`), so this is the intended sample.

## T0: the rate the design's budget equation asks for

| row | value | grade |
| --- | ---: | --- |
| sgemm f32, 8 threads, `n = 256`, 8 reps, six T1 probes | 26.33–35.57 GFLOP/s | measured |
| design's assumed `R` | 0.3–0.5 TFLOP/s | model |
| measured / assumed | 8.4–19× below | measured |

The probe's kernel is a naive i-k-j f32 loop, not a blocked library GEMM, so these rates are a
lower bound on the machine and not a hardware peak. They are still the numbers the design's
equation would consume: at `R = 0.026–0.036` TFLOP/s the 30-minute budget over 1,109,029,017
tokens is `R × 1,800 s / 1.109×10^9` = **4.3×10^4–5.8×10^4 FLOP/token**, 8.4–19× below the
design's 5×10^5–8×10^5, so its training-budget column is not supported by this probe. The six T1
probes are `t0-t1`, `t0-t1-global`, `t1-causal`, `t1-causal2`, `t1-interact` and `t1-interact2`;
the two T2 runs' probes are 21.93–22.95 GFLOP/s and are not in this row. The ladder does not depend
on that column: every step is one pass of sufficient statistics and the 30-minute cap is enforced by
the wall clock below, not by the FLOP estimate.

## T1: tune and score

| arm | tune bits/token | tune b/B | score bits/token | score b/B | grade |
| --- | ---: | ---: | ---: | ---: | --- |
| base (deepest KN read) | 6.5861 | 1.5525 | 6.5284 | 1.5069 | measured |
| convex EM, 12 experts | — | 1.4273 | 5.8418 | 1.3484 | measured |
| pool, one global weight vector | 5.8746 | 1.3848 | 5.7738 | 1.3327 | measured (causal) |
| pool global + doc interaction | 5.8659 | 1.3828 | 5.7720 | 1.3323 | measured (causal) |
| pool, bucket-wise refit, constant key | 5.8614 | 1.3817 | 5.7631 | 1.3303 | measured (causal refit) |
| pool, bucket-wise refit + interaction, constant key | 5.8523 | 1.3795 | 5.7619 | **1.3300** | measured (causal refit) |
| pool, per-bucket, leaked target key | 5.2722 | 1.2428 | 5.2213 | 1.2052 | **retracted** |
| pool, `prev repeat` split | 5.8435 | 1.3775 | 5.7641 | 1.3305 | measured (causal) |
| pool, `prev repeat` split + interaction | 5.8340 | 1.3752 | 5.7633 | 1.3303 | measured (causal) |

Gains over the convex control on score: global **+0.0157 b/B**, constant-key refit **+0.0182**,
constant-key refit plus interaction **+0.0184**, split **+0.0179**, split plus interaction
**+0.0181**. The split adds **−0.0002** over the refit (and **−0.0003** with the interaction); the
interaction adds **+0.0003** over the refit and **+0.0002** over the split. Over global, the refit
adds +0.0025 and the split +0.0022, both second-stage ridge effects: the split does not beat the
constant key. The leaked per-bucket row's +0.1432 b/B is 7.8× the best causal gain (0.0184) and is
not evidence; neither is its 0.0413 tune-to-score shrinkage. The causal rows are `t1-causal.log`,
`t1-causal2.log`, `t1-interact.log` and `t1-interact2.log`; the constant-key rows are causal refits,
not context splits. The global rows agree bit-for-bit across the causal runs.

The score pass reads a full row per position: 265.3 s for 20,000 positions (75.4 positions/s) in
the corrected causal run, and 264.2 s (75.7 positions/s) with the interaction; the tune pass is
7.3 s for 512 positions in both. The interaction adds no table read — its row is computed from the
document bag — so the thirteenth expert costs no score wall. The full 4,619,935-token score half is
`265.3 s × 231 = 17.0 h` (`model`: probe wall × token count, same read path); the design's §6 CSR
row store is what would make that a production read. This receipt does not build it.

## Where the leaked gain was

This table is the retracted target-key fit. It is kept to name the mechanism, not as a result.

| bucket (depth, target in doc) | tune rows | `a` sum | `doc` | `doc 0` (last token) |
| --- | ---: | ---: | ---: | ---: |
| 0–5, the global fit | 1, 0, 1, 0, 1, 0 | 0.7723 | 0.0910 | 0.3282 |
| 6 (depth 3, target **not** in doc) | 193 | 0.7317 | −0.1577 | 0.3580 |
| 7 (depth 3, target **in** doc) | 316 | 0.8889 | 0.2715 | 0.3482 |

The global fit and the two fitted buckets put the same mass on the previous-token pattern
(`doc 0`, 0.33–0.36) and differ on the document bag: −0.16 in the target-novel bucket, +0.27 in the
target-covered bucket, +0.09 globally. The document bag's mass on an unseen token is
`alpha · base / (total + alpha)`: its value scales with the document length, so the target-key fit
could read it as a confidence dial and give it opposite signs in the two regimes. That is the leak:
the fit was told which side of the split the target was on. A single global vector cannot express
the sign flip, which is why the target-key bucket moved the score row by 0.1275 b/B more than the
global pool; the prefix split is a different key and moves it −0.0002 against the constant-key refit
(`t1-causal2.log`), which itself moves +0.0025 (`t1-causal.log`).

## The causal rerun

`t1-causal2.log` is the split's run: 5.7641/1.3305, covered 4.1457, novel 8.1246. `t1-causal.log`
is the constant-key refit: 5.7631/1.3303, covered 4.1332, novel 8.1403. The split's tune gain
(1.3775 vs 1.3817) does not survive the score: 1.3305 vs 1.3303, −0.0002.

## The causal interaction arm

The direct causal form of the leaked mechanism is one candidate feature inside the same normalizer:

```text
s(y) = Σ_k a_k log p_k(y) + a_i · 1[y ∈ D_t] · log p_doc(y)
```

For a repeat the document bag's exponent is `a_doc + a_i`; for a first occurrence it is `a_doc`.
That is the differential the leaked fit chose (doc weight −0.1577 for novel targets, +0.2715 for
covered), but each candidate carries its own indicator and the sum over candidates is normalized.
`--pool-interact` adds the row; `run-t1-interact.sh` is the command and `t1-interact2.log` the log
on the split (`t1-interact.log` is the constant-key run).

| arm | tune bits/token | tune b/B | score bits/token | score b/B | `a_i` |
| --- | ---: | ---: | ---: | ---: | ---: |
| pool global, no interaction | 5.8746 | 1.3848 | 5.7738 | 1.3327 | — |
| pool global, interaction | 5.8659 | 1.3828 | 5.7720 | 1.3323 | −0.0675 |
| pool constant-key refit, no interaction | 5.8614 | 1.3817 | 5.7631 | 1.3303 | — |
| pool constant-key refit, interaction | 5.8523 | 1.3795 | 5.7619 | **1.3300** | −0.0820 |
| pool `prev repeat` split, no interaction | 5.8435 | 1.3775 | 5.7641 | 1.3305 | — |
| pool `prev repeat` split, interaction | 5.8340 | 1.3752 | 5.7633 | 1.3303 | −0.0826 |

The interaction moves the score by **+0.0004 b/B** global, **+0.0003** over the constant-key refit
and **+0.0002** over the split. The run does not compute a standard error, so these are point
estimates and the interaction is not claimed as a gain. The fitted `a_i` is −0.0675 global, −0.0820
in the constant-key 509-row bucket, and −0.0826 in both split cells. The interaction's own weight is
the same in the two split cells, but it is not zero: the total document exponent is `a_doc + a_i`
for a repeat and `a_doc` for a first occurrence, so covered moves 4.1457 → 4.1100 and novel 8.1246 →
8.1747. The two moves cancel, which is why the score is flat. The leaked fit's doc-weight gap
(−0.1577 novel / +0.2715 covered) is not reproduced. The best causal T1 arm measured here is
**1.3300 b/B** (constant-key refit plus interaction), and it is a refit effect, not a context effect.
This bounds one candidate feature at one ridge on 512 tune rows; it does not bound every pool
feature, and the next rung adds count information rather than another reweighting of the same
twelve rows.

## Slices

The document-covered and novel (first-occurrence) slices, in bits/token:

| slice | positions | base | convex | global | refit | split | global + int | refit + int | split + int | leaked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| target already in document | 11,865 | 5.6185 | 4.3810 | 4.1742 | 4.1332 | 4.1457 | 4.1373 | **4.0955** | 4.1100 | 3.7662 |
| first occurrence in document | 8,135 | 7.8556 | 7.9724 | 8.1070 | 8.1403 | 8.1246 | 8.1561 | 8.1924 | 8.1747 | 7.3437 |

On the novel slice the global pool is **worse** than convex (+0.1346 b/t), the split is worse still
(8.1246), and the split plus interaction is worse again (8.1747): the pool's reweighting helps
repeats and hurts first occurrences, and the split does not change that. Against the constant-key
refit, the split trades covered (4.1332 → 4.1457, worse) for novel (8.1403 → 8.1246, better), a
near-cancel that leaves the split 0.0002 b/B behind the refit. The interaction's covered gain over
the refit (4.1332 → 4.0955) is cancelled by its novel loss (8.1403 → 8.1924), which is why its
score row is flat. The retracted bucket column's 7.3437 is the leak: the bucket knew the target was
novel, so the 0.6287 b/t "gain" on this slice is not a context effect. The design's T2 gate asked
for 0.3 b/t on this slice over the bucket pool; the T2 receipt is retracted with this one, and any
gate must be restated over the best causal arm (1.3300 b/B, novel 8.1924 b/t). The novel slice, not
the bucket key, is what the next arm has to move.

## Review

Hydrogen (`gemini-4-hydrogen-xhigh`, 2026-12-05) reviewed the retraction, the interaction feature
and both receipts. It confirmed the leak and the interaction's per-candidate normalization, and it
refused:

- **The `prev doc` key.** `doc.count(prev) > 0` runs after `prev` is in `doc`, so it is
  `prev.is_some()`, and 511 of 512 tune rows are `prev doc 1` by construction. That row is the
  constant-key refit, not a split. Fixed to `doc.count(prev) > 1` and rerun; the split is 1.3305
  (`t1-causal2.log`), 198/311 depth-3 rows.
- **One feature, one ridge.** The interaction is a single candidate feature at ridge 1 on 512 tune
  rows. The receipt no longer says "reweighting cannot move it"; it says this feature adds 0.0002
  and a different pool feature is untested.
- **The table sizes and discounts.** The log's table bytes are 1.8 MB + 313.7 MB + 2.381 GB +
  2.429 GB = 5.13 GB, not 1.8 + 3.1 + 2.4 + 2.4 GB; 0.601/0.719/0.732 are the count-1 discounts
  across depths, not the deepest level's triple. Corrected.
- **The cost figures.** 281.4 s and 266.5 s are the retracted run's; the corrected causal run is
  284.1 s and 265.3 s, and the earlier causal run 274.5/264.5. The T2 receipt's 908 s had no log
  line; it now sums its phases (833.7 s). Corrected.
- **The 4,096 termination claim.** It needed a log; `t1-tune4096.log` is added and ends at the
  sgemm line, so the memory arithmetic is the evidence, not a guard message.
- **"Inside the resolution"** with no standard error. Replaced with point estimates and no gain
  claim.
- **The `q`-alone impossibility claim.** The T2 receipt now rests on the causal global Δ of
  0.0002 b/B, not on the standalone cross-entropy; a tuned `q` is a different artifact.
- **Scope.** The header now names Q2, the 0.6B tokenizer, `val40`, the 20,000-position stride and
  the 512 tune rows. The reviewer's C2 mapping is not used: GOAL.md C2 is context quality at 200k;
  this probe is the Q2 mechanism screen.
- **Gate claims without logs.** The Rust checks are `gate.log` beside this receipt.

### Second review (corrected rows)

Hydrogen re-reviewed the corrected receipt and logs. It confirmed every corrected row matches
`t1-causal2.log` / `t1-interact2.log`, and that `doc.count(prev) > 1` is evaluated before
`doc.push(y)` in both workers. It refused:

- **The split's attribution.** The +0.0022 over global is the second-stage refit at ridge 1; the
  split itself scores 0.0002 worse than the constant-key refit (0.0003 worse with the interaction).
  Corrected: the refit is the control, and the split is not a gain.
- **The T0 budget unit.** 43–58 FLOP/token was 1000× low. `R × 1,800 s / 1.109×10^9` is
  4.3×10^4–5.8×10^4 FLOP/token, 8.4–19× below the design's 5×10^5–8×10^5. Corrected.
- **The T3 stop inequality.** Lower b/B is better, so the stop is above 1.3100, not below.
  Corrected.
- **The T2 receipt's stitching.** It cites corrected T1 timings without `t1-causal2.log`, and its
  "exact command" reproduces the causal global rows but not the retracted bucket rows; both are now
  stated in that receipt.
- **The gate's scope.** `gate.log` is the example/lib Rust suite plus the two documentation checks,
  not the full workspace gate; the box has no `glslc`/device and the Python checks ran on the
  laptop. Relabeled.
- **The 4,096 cause and units.** The log has no guard message; the arithmetic is the evidence, and
  34.9 GB is 32.5 GiB against the 16 GiB cap. Corrected.
- **The interaction weight.** `a_i` is nonzero (−0.0826) and the same in the two split cells, but
  the total document exponent still differs (`a_doc + a_i` vs `a_doc`). Corrected.
- **The probe range.** The T0 row now names the T1 probes; the T2 probes (21.93–22.95 GFLOP/s) are
  lower and are not in that range.

## Next

The design's T3 gate was written against the retracted T2 row. Restated over the best causal T1 row
(1.3300 b/B, constant-key refit plus interaction) and scoped to this 512-tune / 20,000-score sample:
supervised cells pass at **≤ 1.2900** (Δ 0.04) and **≤ 1.3100** against the random-cut control
(Δ 0.02); stop when the move is below 0.02 (score above 1.3100). The novel slice — 8.19 b/t against
convex 7.97 — is the target. The one candidate feature tested moves it the wrong way (8.1403 →
8.1924), so the next arm adds count information (T3 cells, triggers, class n-grams) rather than
another reweighting of the same twelve rows. Whether a different prefix key or a different pool
feature moves the novel slice is not tested here.

## What this does not cover

- **A production read.** The probe materialises `log p_k(y)` for every expert (twelve, or thirteen
  with the interaction) and all 151,646 tokens at each position; the production path cannot. The
  CSR row store is T5.
- **The smooth readout.** T2's `q` is not in this run. The T2 receipt's 1.2046 inherits the target
  key and is retracted; the causal `q`-alone row (15.7489 b/t on score) stands and says the readout
  is weak (`bench/runs/bank/2026-12-05-smooth/README.md`).
- **The bucket fit's scope.** The split puts 198 tune rows in bucket 6 (depth 3, previous token not
  a repeat) and 311 in bucket 7 (repeat); buckets 0, 2 and 4 hold one row each below depth 3 and
  keep the global prior. The control is the same second-stage fit with the constant key (509 rows in
  one depth-3 bucket). The split's tune gain is 0.0042 b/B and its score change is −0.0002, so the
  two regimes differ only in-sample; the +0.0022 over global is the refit's +0.0025, not the split.
  The interaction adds 0.0003 over the refit.
- **The 4,096-row tune.** A 4,096-position tune was attempted; `t1-tune4096.log` ends at the sgemm
  line, before the first tune print, and records no guard message or exit code. The arithmetic is
  the evidence: each position holds `12 × 151,646` f32 logs = 7.28 MB, so 4,096 positions is
  29.8 GB (27.8 GiB) on top of 5.13 GB (4.8 GiB) of KN tables — 34.9 GB (32.5 GiB) against the
  16 GiB cap. The run did not reach the fit; the memory limit, not the 30-minute cap, is the
  binding resource. `run-t1-tune4096.sh` is the command. A larger tune needs a streaming fit or a
  compact row store.
- **Sample size.** 512 tune positions and 20,000 score positions. The score stride is the rerank
  probe's; the tune stride is smaller because the fit touches every row repeatedly.
- **The product line.** 0.6B/Qwen tokenizer on ClimbMix `val40`, not the 7B, not the laptop, not
  the GPU; generation and the turn are not measured.
- **The f32 rows.** The probe keeps natural logs in f32 and normalises in f64; a production row
  store would choose its own precision and the pool's arithmetic is not re-measured there.

## Artifacts

- `examples/token_bank/pool.rs`: `pool_probe`, the tune/score workers, the Newton fit, the row
  scan and the sgemm rate.
- `examples/token_bank/convex.rs`: `--pool-probe`, `--pool-tune`, `--pool-ridge`,
  `--pool-interact` and the early exit.
- `bench/runs/bank/2026-12-05-pool/run-t0-t1.sh`: the exact command.
- `bench/runs/bank/2026-12-05-pool/t0-t1-global.log`: the retracted target-key run; its global row
  is the causal 1.3327, its bucket row is not evidence. `t0-t1.log` is the first run before the
  global-pool row was added.
- `bench/runs/bank/2026-12-05-pool/t1-causal.log`: the constant-key refit; `t1-causal2.log` the
  `prev repeat` split.
- `bench/runs/bank/2026-12-05-pool/run-t1-interact.sh`, `t1-interact.log` and `t1-interact2.log`:
  the interaction arm on the constant key and on the split.
- `bench/runs/bank/2026-12-05-pool/run-t1-tune4096.sh` and `t1-tune4096.log`: the tune-size attempt;
  the log ends before the fit and the 29.8 GB row arithmetic is the memory-limit record.
- `bench/runs/bank/2026-12-05-pool/gate.log`: the Rust checks for this example and the two
  documentation checks — fmt, `cargo test --example token_bank --features count,engine --locked`
  (97 passed), `cargo test --lib --features count,engine --locked` (857 passed, 64 ignored), clippy
  `--example token_bank --all-features --locked -- -D warnings`, `check-claims.py` and
  `book-check.py`. It is not the full workspace gate: the box has no `glslc` and no GPU, and the
  Python checks ran on the laptop. This change touches no GPU code.
