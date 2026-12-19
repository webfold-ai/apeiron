# The candidate reranker stops at its cut: the mass it needs is not a row the score pass can read

Question: does the candidate-conditional rerank clear the Step-0 kill test at `K = 32`, and can the
cut it needs be built at the score pass's read cost?

Answer: **no on both counts.** On a 20,000-token uniform stride of the 4,619,935 score tokens, the
exact `p0` top-32 cut union the document bag holds **m = 0.8082** of the base mass at **recall
0.8196**, below the 0.90 mass target and below the 0.85 mass line at which the task says `s` cannot
reach the target. `m` is a probability mass in `[0,1]`, not a cross-entropy: the probe measures the
cut, and the realized reranker b/B is not measured. The cuts a score pass can build without the full
row hold **0.4496** (document bag), **0.4967** (document bag ∪ unigram top-32), **0.7011** (bigram
top-32 ∪ document bag) and **0.7069** (bigram ∪ unigram ∪ document bag). The exact cut reaches 0.90
only at `K = 256` (m = 0.9308), and that cut needs a full row per token: 151,646 candidates at
10.8 ms/position, 13.8 h for the score half against the 9.7 s score pass. Per §3 of the task, the
work stops before the fit; the receipt is the refutation.

Date: 2026-12-05. Host: the OVH box (Sydney, 8 vCPU EPYC Milan). Decision grade: `measured` (the
probe) with one `model` extrapolation (the full-set wall).

## Step 0

Command: the §7 control with `--rerank-probe 20000`, which exits after the fold fit and the
measurement, so no factor, mixture or score pass runs.

```sh
cargo run --release --locked --example token_bank -- convex \
  --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle \
  --rerank-probe 20000
```

Sample: 20,000 of 4,619,935 score tokens, global stride 231. Base read 6.5284 bits/token
= 1.5080 b/B at 4.329 B/token, identical to the control's `kn base 1.5080` on the full set.
Document-covered fraction 0.5933. Probe wall 215.5 s. Log:
`bench/runs/bank/2026-12-05-rerank/step0-cuts.log`.

The two exact sources read a full `p0` row per position; sources 3-6 use only state the score pass
already holds, plus the global unigram row and the depth-1 row.

| source | K | recall | base mass m | log2(1/m) | grade |
| --- | ---: | ---: | ---: | ---: | --- |
| `p0` | 8 | 0.5123 | 0.6101 | 0.7129 | measured |
| `p0` | 16 | 0.6008 | 0.6996 | 0.5153 | measured |
| `p0` | 32 | 0.6736 | 0.7753 | 0.3672 | measured |
| `p0` | 64 | 0.7367 | 0.8374 | 0.2560 | measured |
| `p0` | 128 | 0.7929 | 0.8869 | 0.1732 | measured |
| `p0` | 256 | 0.8398 | 0.9251 | 0.1123 | measured |
| `p0` ∪ doc | 8 | 0.7518 | 0.6988 | 0.5170 | measured |
| `p0` ∪ doc | 16 | 0.7864 | 0.7546 | 0.4062 | measured |
| `p0` ∪ doc | 32 | **0.8196** | **0.8082** | **0.3073** | measured |
| `p0` ∪ doc | 64 | 0.8508 | 0.8565 | 0.2235 | measured |
| `p0` ∪ doc | 128 | 0.8809 | 0.8976 | 0.1558 | measured |
| `p0` ∪ doc | 256 | 0.9082 | 0.9308 | 0.1034 | measured |
| doc bag | — | 0.5933 | 0.4496 | 1.1532 | measured |
| doc ∪ unigram | 8 | 0.6020 | 0.4645 | 1.1061 | measured |
| doc ∪ unigram | 16 | 0.6088 | 0.4777 | 1.0659 | measured |
| doc ∪ unigram | 32 | 0.6234 | 0.4967 | 1.0095 | measured |
| doc ∪ unigram | 64 | 0.6373 | 0.5181 | 0.9488 | measured |
| doc ∪ unigram | 128 | 0.6587 | 0.5470 | 0.8704 | measured |
| doc ∪ unigram | 256 | 0.6879 | 0.5834 | 0.7774 | measured |
| bigram(1) ∪ doc | 8 | 0.6899 | 0.5980 | 0.7419 | measured |
| bigram(1) ∪ doc | 16 | 0.7240 | 0.6488 | 0.6242 | measured |
| bigram(1) ∪ doc | 32 | 0.7594 | 0.7011 | 0.5122 | measured |
| bigram(1) ∪ doc | 64 | 0.7982 | 0.7552 | 0.4051 | measured |
| bigram(1) ∪ doc | 128 | 0.8366 | 0.8063 | 0.3107 | measured |
| bigram(1) ∪ doc | 256 | 0.8726 | 0.8544 | 0.2270 | measured |
| bigram(1) ∪ doc ∪ unigram | 8 | 0.6926 | 0.6039 | 0.7277 | measured |
| bigram(1) ∪ doc ∪ unigram | 16 | 0.7279 | 0.6559 | 0.6085 | measured |
| bigram(1) ∪ doc ∪ unigram | 32 | 0.7638 | 0.7069 | 0.5003 | measured |
| bigram(1) ∪ doc ∪ unigram | 64 | 0.8031 | 0.7616 | 0.3929 | measured |
| bigram(1) ∪ doc ∪ unigram | 128 | 0.8430 | 0.8135 | 0.2978 | measured |
| bigram(1) ∪ doc ∪ unigram | 256 | 0.8795 | 0.8616 | 0.2149 | measured |

The depth-1 distribution's own top-K mass, for the record: K = 8 0.3974, 16 0.4870, 32 0.5712,
64 0.6478, 128 0.7187, 256 0.7840 (`measured`, same log). A reranker whose base were the depth-1
read would still miss the target at every cut.

## Why the exact cut is not a candidate

- `TokenKn::reads_view` is pointwise; the count table is keyed by `mix(context, token)`, so a row
  cannot be enumerated without probing every token (`anchor`: `src/token_kn.rs:1925-2090`). The
  hashed order-4 fold also makes `for_each_count` return `None` (`anchor`: the task's §5; commit
  `646ff268`).
- The probe's full row costs 215.5 s for 20,000 positions, 10.8 ms/position. The same read on the
  4,619,935 score tokens is `4,619,935 × 10.775 ms = 13.8 h` (`model`: probe wall × token count,
  same read path), against `convex wall 9.7s` for the score pass (`measured`:
  `bench/runs/bank/2026-12-04-gain/cut4-count-231m.log:44`).
- The widest buildable cut measured (`bigram(1) ∪ doc ∪ unigram`, K = 256) holds 0.8616, below the
  0.90 mass target, and needs a 151,646-context bigram table (151,646 × 256 × 4 B = 155 MB) plus a `p0`
  read per candidate (`model`: the table size from the alphabet and K).
- At `s = 0` the cut renormalization gives an in-cut gain of at most
  `log2(1/0.8082) = 0.3073 bits/token` on the 82.0% it holds, while the 18.0% outside pays
  `log2(1/alpha)`. At `alpha = 0.05` that is `0.1804 × 4.3219 = 0.7798 bits/token = 0.1802 b/B`,
  39.9% of the 0.4518 b/B gap, before the fit's `s` moves the in-cut read at all (`model`: the
  measured recall and the model's backoff; `p(y) = alpha p0(y)` outside the cut, so the penalty is
  exact).

## Control and treatment

| arm | mix | oracle | base | tokens | grade |
| --- | ---: | ---: | ---: | ---: | --- |
| control, §7 command with no reranker flags | 1.3518 b/B | 1.1070 b/B | 1.5080 b/B | 4,619,935 | measured |
| treatment | — | — | — | — | not run |

Control citation: `bench/runs/bank/2026-12-04-gain/cut4-count-231m.log:15-17,38`. The probe's
sample base 6.5284 bits/token is the control's 1.5080 b/B at the control's 4.329 B/token, so the
probe measures the same score split (`measured`: both logs).

No `theta` was fitted and no Newton pass ran. The task's §3 stops the arm when the K = 32 design is
far short; the exact K = 32 cut is 0.0918 below the target, the deployable K = 32 cuts are
0.19-0.45 below it, and the only cut that clears 0.90 is the un-buildable K = 256 row. The
fitted-theta row, the Newton wall and the treatment score are therefore absent by the stop, not by
omission.

## What this does not cover

- **The fit's quality.** `s` can tilt a cut's mass onto the observed candidate; the kill is the
  cut's mass and the cost of building it, not a theorem that no candidate-conditional `s` can beat
  1.3518. The task's `m >= 0.90` bar is the bar this arm is measured against.
- **A private row store.** Per-context successor lists would make the exact cut buildable at
  `O(N · K)` instead of `O(N · vocab)`. The three count levels hold 231,203,665 + 226,547,534 +
  28,954,812 pairs; a 4-byte per-pair row store is about 1.95 GB plus offsets. That is a separate
  data-structure project, not this arm, and it is not built.
- **The full 4,619,935-token probe.** The exact row is a 13.8 h read, so the table is a 20,000-token
  uniform stride. A bounded-mean bound (each per-token mass is in `[0, 1]`) puts the 95% half-width
  below 0.004; the 0.0918 shortfall at K = 32 is not sampling noise. The buildable cuts could be
  measured on the full set with the 155 MB bigram table; the mass shortfall does not change.
- **Generation.** The cut must be precomputed before the `eval` closure in `generate_chunk` and kept
  `Fn`; that wiring was not built. No 13th expert slot was added; `MAX_EXPERTS` is untouched.
- **The product line.** The measurement is the 0.6B/Qwen tokenizer on ClimbMix `val40`, not the 7B
  product, not the laptop, not the GPU. The 1.3518 control is the 12-expert count mixture, not a
  shipped model.

## Artifacts

- `examples/token_bank/rerank.rs`: the cut sources and the probe. The two read tests the task asks
  for do not exist because the read does not; the probe is the artifact this arm produced.
- `examples/token_bank/convex.rs`: `--rerank-probe N` and the early exit after the score split.
- `examples/token_bank/main.rs`: the module registration and the usage line.
- Logs: `step0-20k.log` (four sources, K = 8..64), `step0-sources.log` (four sources, K = 8..256),
  `step0-cuts.log` (six sources; the table above).
- Gates on the box: `cargo test --example token_bank --locked` 89 passed; `cargo clippy
  --all-features --example token_bank --locked -- -D warnings` clean; `cargo fmt --all -- --check`
  clean. Locally `python3 tools/check-claims.py` reports OK.
