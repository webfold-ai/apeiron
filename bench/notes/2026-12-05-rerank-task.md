# Task: build the candidate reranker in `examples/token_bank/`

Handoff prompt for another agent. Repo: `/home/lucas/Workspace/apeiron`. Read `AGENTS.md` first.

Heavy builds run on `ubuntu@139.99.223.161:~/Workspace/apeiron-nq` via `~/bin/box-push` /
`~/bin/box-run` (see `AGENTS.md` § Resource discipline). The laptop has neither the memory nor the
disk for them. Timed results for the *laptop* must be confirmed on the laptop in a quiet window; a
result from the box is evidence for correctness and the CPU gate, not for a laptop speed claim.

## 1. Why this exists

A 12-expert convex count mixture scores **1.3518 b/B** on 1.109B ClimbMix tokens / `val40`
(4,619,935 scored tokens). The target for this research line is **0.9 b/B** (stretch 0.7), which is
a **0.4518 b/B cut** — not a polish. Every previous lever returned 0.0001-0.0155 b/B and is listed
as refuted in `2026-12-05-count-architecture.md` §9. Do not re-run them.

The blocking fact. Any predictor that reads the expert row `(p_1(y) ... p_m(y))` at the target token
`y` and returns one scalar is a weighted power mean of that row, and a power mean is at most its
maximum, so

    -log2 P_r(p_1(y) ... p_m(y))  >=  -log2 max_k p_k(y)  =  the per-token oracle  =  1.1070 b/B

That rules out the convex mixture, the log-linear pool, the gate, buckets, stacking, and any network
that eats the row. **The only escape is weights that depend on the candidate and are renormalised
over a candidate set.** Nothing in the tree does this. That is what you are building.

The gap decomposes as 1.3518 -> 1.1070 (0.2448, 54%) and 1.1070 -> 0.9 (0.2070, 46%). The first
half is inside the row-read family and is mostly selection noise (12 -> 16 experts moved the oracle
0.0157 and the realized mixture 0.0001). The reranker attacks both halves at once by making the
weights a function of the candidate instead of the row.

## 2. The model

Cut `C(x)` = the top-K candidates at position `x`, `K in {8, 32, 64}`, default 32. Read:

    r(y)   = p0(y) * exp(s(x,y)) / Z_C        for y in C
    Z_C    = sum_{y' in C} p0(y') * exp(s(x,y'))
    p(y|x) = (1 - alpha) * r(y) + alpha * p0(y)
    s(x,y) = theta . f(x,y)                    (log-linear)

`p0` is the base expert (the KN read). `alpha` is one fitted scalar, or a fixed 0.05. This is proper
by construction: `sum_C r = 1` and `sum_y p0 = 1`, so `sum_y p(y|x) = 1`. It has the same backoff
shape as `LongHead::prob` (`examples/token_bank/long_head.rs:236`) and `CountAttn::prob`
(`examples/token_bank/attn.rs`) already in the tree — match that shape rather than inventing one.

`f(x,y)`, about 20 dims, every one causal (no target lookahead):

- `log p0(y)`; `log rank of y under p0` (1-based, clamped)
- `log1p(document count of y)`; `1[y in the document cache]`
- the twelve values `log p_k(y)` for the existing experts
- `log1p(document total)`; `log1p(position)`; `depth_max` (the KN depth the context matched)
- the interaction `log p0(y) * depth_max`

Keep `|f|` in `[16, 32]`. A feature that reads the target token is a defect, not a tuning choice.

**Fit is convex.** With `alpha = 0` the conditional likelihood over each cut,

    sum_t log softmax_{y in C_t} s(x_t, y)

is a multinomial logistic regression with candidate-specific features: convex in `theta`, no step
size, no SGD, no schedule. Fit it with a few Newton/IRLS iterations on sampled positions (start
`--rerank-n 200000`, striding the tune half). This matters: the repo's fit-cost constraint is
approximately `O(N)` with a counting-sized constant, so a gradient loop over a large parameter set
is out and a convex Newton solve on a `|f| x K` design is in.

## 3. Step 0 — the kill test, run before writing any fit code

`-log2 p(y|x)` for a cut-conditional model decomposes as

    -log2 p(y|x)  ~=  -log2 p0(y)  +  log2(m)  -  log2( exp(s(y)) / Z_C ),      m = sum_{y in C} p0(y)

so the model pays `-log2 m` where `m` is the base mass the cut holds. At 0.9 b/B = 3.897 b/t, if
`m` is below about 0.85 the reranker cannot reach the target no matter how good `s` is.

Deliverable 0: a measurement on the 4,619,935 score tokens of `m` and of `recall@K` for
`K in {8, 16, 32, 64}`, for each candidate-source design below. `RECALL_AT = [8, 16, 32, 64]`
already exists at `examples/token_bank/main.rs:93`; reuse it.

Report `log2(1/m)` beside every row. Target is `m >= 0.90`. If the K=32 design is far short, stop
and report the number — the design needs a larger cut or a wider union before anything else is
worth building.

Candidate sources, in order of attempt:

1. top-K of `p0` over the vocabulary.
2. `p0` top-K, union the document-cache tokens and the `DocOrders` successors.
3. (2), union the `CountSoftmax` top components.

## 4. Integration points

Read every one of these before editing; the line numbers are from `783c491b` and will drift.

- `examples/token_bank/mixture.rs`
  - `convex_chunk` (~line 135) — the score pass. `p[0] = p0` at ~1202, then one read per expert.
    The reranker is computed here for the observed `y` only.
  - `convex_pass` (~1637) — the threading wrapper; add the model as a parameter beside `soft`.
  - `generate_chunk` (~599) — the generation pass. **Trap:** its `eval` closure is shared across
    worker threads (`let eval = &eval;` at ~1371), so it must stay `Fn`. The `low` and `soft`
    experts handle this by precomputing a full row (`low_probs`, `soft_probs`) before `eval`; do
    the same. Precompute the cut and its `p0` values once per position, then read per candidate.
- `examples/token_bank/convex.rs` — flag parsing (~300), the `experts` count (~834), the `names`
  chain (~847), and the five `convex_pass` / `generate_chunk` call sites that already forward
  `factors.low_rank.as_ref()` and `soft_model`.
- `examples/token_bank/factor.rs` — `Factors` (~57) and `fit_factors` (~67). Add
  `rerank: Option<Rerank>` and a `--rerank` flag. Keep the existing convention: a diagnostic-only
  flag never moves a score.
- New file `examples/token_bank/rerank.rs`. Register it in `examples/token_bank/main.rs` near the
  other `mod` lines (~300) and add a usage line to the `convex` help text.
- `MAX_EXPERTS = 24` (`examples/token_bank/attn.rs:7`). **The reranker is not an expert slot.** It
  wraps the mixture read. Adding it as a 13th convex member puts it straight back under the
  power-mean bound and makes the work pointless.
- `TokenKn::reads_view(&view, token) -> Option<[f64; MAX_ORDER]>` gives the pointwise base read.
  There is no API that materialises a full row; building the cut is the work.

## 5. Known traps

- The order-4 fold is **hashed** at an 18-bit symbol (151,646 vocab -> 72 bits > 64), so
  `TokenKn::for_each_count` cannot decode its keys and returns `None`. If you need the count tensor,
  enumerate from the stream instead — see the fix at commit `646ff268` in `factor.rs`.
- `examples/token_bank/story.rs` and `bench/notes/2026-12-01-clause-arm.md` are uncommitted work
  from another line. Do not stage, revert or touch them.
- Do not re-add `tilt.rs`, `proposer.rs` or `leaves.rs`. All three are refuted and removed; see
  `bench/notes/2026-12-05-count-transformer-mamba.md`.
- The churn guard can pin at 40/40 and `git commit` does not clear it (filed as
  `f-182e9d59d2c7`). If `write` refuses, commit in pieces and use the shell for the file.

## 6. Gates

All must pass before reporting:

```sh
~/bin/box-push apeiron-nq
~/bin/box-run apeiron-nq cargo test --example token_bank --locked
~/bin/box-run apeiron-nq cargo clippy --all-features --example token_bank --locked -- -D warnings
cargo fmt --all -- --check
python3 tools/check-claims.py
```

Plus two tests in `rerank.rs`, each of which must be able to fail:

- the read is a distribution: `sum_y p(y|x) = 1` over a small vocabulary, and `p(y|x) > 0` for
  every `y` the base gives mass;
- the renormaliser is live: with `s` constant the read equals `p0` on the cut, and with a nonzero
  `theta` a candidate's own score moves its probability while the cut's total stays one.

A check that cannot fail carries no weight. A `theta` that never moves `Z_C` means the
implementation fell back under the bound.

## 7. The measured arm

```sh
BASE=(convex --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle)
```

The control is that exact command with no reranker flags: **1.3518 b/B, oracle 1.1070**. The
`expert ceiling` line it prints is the number to beat; a reranker landing between 1.3518 and 1.1070
has not done its job.

Report `convex mix`, `expert ceiling`, and the held-out score, and state the delta in both b/B and
as a percentage of the 0.4518 gap.

## 8. Deliverable

A receipt at `bench/runs/bank/2026-12-05-rerank/README.md` containing:

- the Step-0 mass and recall table, with `log2(1/m)` per row;
- the fitted `theta` size, the Newton wall, and the number of positions;
- the control and treatment scores, side by side, from the same binary;
- an explicit "What this does not cover" section.

Grade every row `measured`, `model` or `anchor`, and cite a log per row. If the arm fails, the
receipt is the refutation and that is a success. The one unacceptable outcome is a number with no
log behind it.
