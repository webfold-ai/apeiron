# M8: the 20-task coding suite, 0/20 on the count model

Status: measured fail. The M8 harness exists and is reproducible; the local count model completes no
coding task, and the DeepSeek baseline is absent from the repository, so the gate's completion ratio
cannot be computed. The 4-level configuration stays inside the 2 GB budget; the five-level
configuration peaks above it during the fit.

## Artifacts

- `bench/m8/suite.json`: 20 tasks, one Rust function each, with a compile-and-run check
  (add, fib, reverse, vowels, palindrome, max, fizzbuzz, factorial, binary search, gcd, digit sum,
  Celsius, dedup, word count, flatten, parse ints, capitalize, RLE encode, RLE decode, primality).
- `bench/m8/run.py`: fits the model per task, sends `User: <instruction>\nAssistant:`, extracts one
  balanced function from the answer, compiles it with the task's check, and records completion,
  generation seconds, wall time and peak RSS.
- `bench/m8/results-4level.json`, `bench/m8/results-5level.json`: the per-task records.
- `bench/m8/run-4level.log`, `bench/m8/run-5level.log`: the stdout transcripts.

The suite did not exist before this measurement. The tasks are synthetic and were not selected
against the model. A completed task requires compilation and a passing check, not a string match.

## Command

```sh
python3 bench/m8/run.py \
  --token-bank ~/count-target/release/examples/token_bank \
  --fit ~/corpus/combined.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --gen 160 --seed 1 \
  --extra '--kn 5 --kn-deep-min-total 12 --decay 64,512 \
           --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
           --depth-experts 2 --alpha 0.5 --sample 4'
```

The 4-level control is the same command without `--extra` (it keeps `--kn 4 --sample 1`). Both run
on the box, `combined.tok` (48.9M tokens) fit, greedy decoding, temperature 0, `--no-repeat 8`,
160 generated tokens, one attempt per task. The M6 selector admits only the session head; these
prompts declare no session fact, so the admitted cascade's answer path for a coding turn is the base
mixture measured here.

Cost: no external API spend. Each task pays one local fit plus one generation: p50 wall 8.338 s at
4 levels and 11.763 s at 5 levels, at the RSS above.

## Result

| config | produced `fn` | compiled | complete | gen p50 | gen p95 | attempts/s | wall p50 | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4-level | 0/20 | 0/20 | **0/20** | 0.321 s | 0.343 s | 3.10 | 8.338 s | 1,112,976 KiB (1.06 GiB) |
| 5-level | 1/20 | 0/20 | **0/20** | 0.682 s | 0.707 s | 1.47 | 11.763 s | 2,170,688 KiB (2.07 GiB) |

The one five-level `fn` is the prompt echoed with a stray backtick:
`fn fizzbuzz(n: u32) -> String` that returns "FizzBuzz" for 2015, ...`; `rustc` rejects it at the
backtick. Every other answer is a Dolly-prose continuation such as
`the most common type of the most common type ...` or
`The 1990s, the 1990s, and the 1990s`. Attempts/s is 20 divided by the summed generation seconds.

The five-level arm is confirmed in the run transcript (`bench/m8/levels-check.log`): `kn order 5`,
five tables `[29090, 5047270, 21134860, 35252675, 2482899]` entries, 12 experts and a 1/4 tune
stride. The table bytes sum to 755,290,917 (0.755 GB); the 2.07 GiB peak is the fit, not the tables.

Positive control: a stub binary that answers every task with `fn add(a: i32, b: i32) -> i32 { a + b }`
scores 1/20 (the add check passes, the other 19 checks do not compile). A harness that cannot pass a
correct answer would score 0/20, so the completion path is live. `run.py --self-test` checks the
fence stripping and the balanced-function extractor.

## Gate reading

| gate | threshold | measured | result |
|---|---|---|---|
| local share | ≥ 50% of Intent turns | 20/20 attempted locally; Intent is not wired to the count model | not a product share |
| completion vs DeepSeek | ≥ 0.90× | local 0/20; baseline absent | fail; ratio undefined |
| best-of-`N` attempts/s | measured | 3.10 (4-level), 1.47 (5-level) | reported |
| p50/p95 latency | reported | 0.321/0.343 s and 0.682/0.707 s | reported |
| resident | ≤ 2 GB | 1.06 GiB (4-level), 2.07 GiB fit peak (5-level) | pass 4-level, fail 5-level |

The DeepSeek baseline is missing: no API key in the environment, no provider endpoint or recorded
outcomes in the repository, and `.intent/` holds friction logs only. The 0/20 is therefore not
divided by anything; the M8 comparison is recorded as fail with an undefined ratio, not as `0.00×`.

The five-level peak includes the fit. Its tables are 0.76 GB and a query-only process would not
repeat the fit, but the measured peak is what the run used, so the ≤ 2 GB claim is not made for that
configuration.

## Why the fail is structural

`combined.tok` is Dolly prose plus `fit200.tok`; it contains no code corpus. A count model can only
copy or continue what its tables hold, and no 5-gram in the fit carries a Rust function. The
five-level prompt echo is the nearest thing to an answer: the instruction itself is in the prompt,
not the table. This measures corpus coverage for code, not the count mechanism's ceiling.

Best-of-`N` cannot repair a set with no candidate: at temperature 0 the attempts are identical, and
at temperature > 0 no measured attempt produced a compilable function. The attempt loop's throughput
is reported, not a completion gain.

M9 later enabled the mixture's abstain gate for every answer cue; the code changed after this run.
The M8 completion result is unchanged by that gate (a refused continuation is still not a function),
but the sample continuations quoted above predate it.

## What this does not rule out

- A fit corpus that contains code. The same tables would then have code spans to copy; that is a new
  corpus and a new M8 run, not a tuning of this one.
- A tool stage that retrieves code from an external index. M8's tool head is absent.
- The retrieval heads on factual turns: the session head passes its M2 audit, while the turn and
  corpus heads fail their natural held-out gates (M0, M5).
- Intent integration. `serve/` is the only listener and is not wired to the count model; this run
  calls the model binary with the assembled prompt, not the Intent local provider.
