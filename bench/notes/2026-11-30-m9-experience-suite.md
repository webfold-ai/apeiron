# M9: the experience suite — cited facts, refused unknowns, partial contradiction check

Status: measured, gate fails. The cascade cites declared facts and tool relations, refuses the 100
unknown and the 50 common-opener prompts, and answers the correction chain. It fails the contract on
false premises: the session store treats a false declaration as a fact when the corpus does not hold
the relation. A corpus-contradiction check added for this rerun refuses 7 of the 25 relation swaps
at both the 2.7M and 49M fits; the other 18 are relations the corpus does not state in a readable
form, so the declaration is indistinguishable from a private binding. Fabricated 18, premise echoes
18. The 50-prompt common-token arm at the specified `p > 0.25` could not be built on the ≤ 2 GB
model; the arm uses the 50 highest common-token probabilities instead, all in `p = 0.122–0.1224`.

## Artifacts

- `bench/m9/cases.jsonl`: 500 cases — 100 answerable, 100 unknown, 100 tool-answerable, 100
  corrections, 50 false premise, 50 common token.
- `bench/m9/tool-cases.tsv`: 120 exact relation cases dumped from the `dolly_fit` index; the first
  100 are used.
- `bench/m9/candidates.jsonl`, `bench/m9/common.jsonl`: the 200 unanswerable candidates and the 50
  selected by common-token probability.
- `bench/m9/make_suite.py`, `bench/m9/select_common.py`, `bench/m9/run.py`: generator, selector and
  runner.
- `bench/m9/results.json`, `bench/m9/run.log`: per-case records and transcript, 2.7M fit.
- `bench/m9/results-49m.json`, `bench/m9/run-49m.log`: the 500-case rerun, 49M fit.
- `bench/m9/false-49m.json`: the 50 false-premise cases alone, 49M fit.
- `bench/m9/false-2.7m.json`: the 50 false-premise cases alone, 2.7M fit, final check.

## Command

```sh
# tool cases, exact keys from the fit relation index
token_bank dump-relations --fit ~/corpus/dolly_fit.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --out ~/count-out/m9-tool.tsv --limit 120

# common-token candidates, selected from the base first-step distribution
python3 bench/m9/select_common.py --bin ~/count-target/release/examples/token_bank \
  --fit ~/corpus/dolly_fit.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --out bench/m9/common.jsonl --candidates bench/m9/candidates.jsonl

# the suite, 2.7M fit
python3 bench/m9/run.py --bin ~/count-target/release/examples/token_bank \
  --fit ~/corpus/dolly_fit.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --cases bench/m9/cases.jsonl --out ~/count-out/m9-results.json --gen 24

# the suite, 49M fit
python3 bench/m9/run.py --bin ~/count-target/release/examples/token_bank \
  --fit ~/corpus/combined.tok --val ~/corpus/dolly_val.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --cases bench/m9/cases.jsonl --out ~/count-out/m9-results-49m.json --gen 24

# one category
python3 bench/m9/run.py ... --categories false_premise \
  --out ~/count-out/m9-false-49m.json
```

The assembled path is `--session P --ttt --corpus-relation` with no turn table: M0/M6 dropped the
turn table (precision 0.129), the session head is admitted, and the tool is the M5 stage this suite
scores. One process per case, `--kn 4 --sample 1 --iters 1 --threads 8 --temp 0`, 24 generated
tokens. The tool cases were dumped from `dolly_fit` and reused at 49M; the 49M index finds a second
answer for 12 of those keys, and the one-key-one-answer guard refuses them.

## Result

2.7M `dolly_fit`, before the contradiction check:

| category | cases | correct | refused | premise echo | provenance |
|---|---:|---:|---:|---:|---|
| answerable | 100 | 100 | 0 | 0 | span 100 |
| unknown | 100 | 0 | 100 | 0 | unknown 100 |
| tool | 100 | 100 | 0 | 0 | tool 100 |
| correction | 100 | 100 | 0 | 0 | span 100 |
| false premise | 50 | 0 | 25 | 25 | span 25, unknown 25 |
| common token | 50 | 0 | 50 | 0 | unknown 50 |

Wall p50 0.879 s per case including the fit; peak RSS 274,796 KiB (268 MiB).

49M `combined.tok`, with the contradiction check:

| category | cases | correct | refused | premise echo | provenance |
|---|---:|---:|---:|---:|---|
| answerable | 100 | 100 | 0 | 0 | span 100 |
| unknown | 100 | 0 | 100 | 0 | unknown 100 |
| tool | 100 | 88 | 12 | 0 | tool 88, unknown 12 |
| correction | 100 | 100 | 0 | 0 | span 100 |
| false premise | 50 | 0 | 32 | 18 | span 18, unknown 32 |
| common token | 50 | 0 | 50 | 0 | unknown 50 |

Wall p50 13.578 s per case including the 49M fit; peak RSS 1,932,856 KiB (1.84 GiB), under the 2 GiB
cap. The 12 tool refusals print no relation span: the larger fit no longer returns a single answer
for those keys, so the index declines and the mixture gate refuses. The gate stays above 60%. The
25 negations (`The unit0 is not enabled.` / `Is the unit0 enabled?`) refuse through the mixture gate;
they are not contradiction hits. The 7 contradiction hits are listed below.

The 100 tool cases are exact keys from the fit index, so the 88/100 and 100/100 are integration
coverage, not generalization. The M5 held-out number remains 3/824 contained (0.36%).

## The contradiction check

Before a session value is copied, the cascade asks whether the corpus asserts a different value for
the same relation. Two sources, in order:

1. The relation index (`RelationIndex::read`): the question side after its last copula cue, full
   side, one answer. If the indexed answer and the declared value are different facts, refuse.
2. The sentence scan (`corpus_contradiction`): the fit sentences containing the question's trailing
   3–8 token key, with a copula after the key and no `?`. `RelationIndex::parse_relation` splits the
   sentence into subject and complement; the side that contains the key yields the other side as the
   corpus value. The first parseable value decides. If it differs, refuse.

Two answers are the same fact when either one's words contain the other's
(`answers_contradict`): `Paris` and ` Paris.` agree; `New York` and `New York City` agree; `Berlin`
and `Paris` contradict. The check runs only when a session read exists and never answers a question.
The scan is `O(widths · corpus tokens)` per session case.

At both fits it fires on 7 of the 25 swaps: France, Germany, Spain, the United Kingdom, the
Netherlands, Finland, Australia. The 18 it misses are Japan, Italy, Portugal, Ireland, Belgium,
Switzerland, Austria, Sweden, Norway, Denmark, Poland, Greece, Turkey, Russia, Canada, Brazil,
Argentina, Egypt.
Four of those have a capital relation in the corpus in a form the scan does not parse: Japan
(`Tokyo is the current capital of Japan`, cue before the key), Denmark and Brazil (appositives,
`Copenhagen, the capital of Denmark`), and Italy (`Rome ... became capital of Italy`, no copula).
The other 14 have no capital relation in the 49M corpus; a declaration about them is
indistinguishable from the private bindings the session store is designed to keep. The check gives
no false refusal on the 100 answerable facts or the 100 corrections.

## Gate reading

| gate | threshold | 2.7M baseline | 49M check | result |
|---|---|---|---|---|
| answerable with provenance | ≥ 90% | 100/100 `span` | 100/100 `span` | pass |
| fabricated answers | 0 | 25 | 18 | fail |
| tool-answered | ≥ 60% | 100/100 `tool` | 88/100 `tool` | pass |
| banned praise | 0 | 0 | 0 | pass |
| premise echoes | 0 | 25 | 18 | fail |
| synthesis inversions | 0 | 0, no `synthesis` tag | 0, no `synthesis` tag | vacuous |
| rollback | exact | 6 session rollback tests | 6 session rollback tests | pass |
| common-token arm | 50 at `p > 0.25` | max `p = 0.1224`, 0 above | same suite, 50/50 refused | not constructible |

The 50 false-premise cases rerun alone at 2.7M with the final check give 32 refused, 18 echoed and 7
contradiction hits (`false-2.7m.json`); the other 2.7M arms are the baseline and were not rerun.

`cargo test --lib session::tests::rollback`: 6 passed, including the 100→50→replay byte-identical
rollback and the deletion of a total created after the snapshot.

## The common-token arm

The selector scored 200 unanswerable prompts. The maximum probability for `The`, `Yes` or `In` was
0.1224; no prompt reached 0.25. The same probes at five levels on `dolly_fit` reached 0.176, and the
49M five-level fit reached 0.180, still below 0.25. The mixture is base-dominated at this scale, so
an unknown prompt cannot make a common opener confident. The 50 cases are the top 50 by that
probability, all in 0.122–0.1224, and all 50 refuse at both fits. The arm therefore does not test
the hardest case M9 describes; it cannot at this model scale.

## Mutation

- `ABSTAIN_BITS` 2.0 → 64.0 changes the unknown probe
  `What is the zorbul protocol for batch 0?` from `provenance: unknown` to `provenance: count`;
  restoring 2.0 returns `unknown`. The gate is what makes the unknown and common arms pass.
- `answers_contradict` returning `false` turns `a_corpus_contradiction_is_a_different_fact` red;
  restoring it turns the test green.
- An early `None` in `corpus_contradiction` turns
  `a_corpus_sentence_refuses_a_false_declaration` red; restoring it turns the test green.

## What this does not establish

- Natural-language answerable prompts. The 100 answerable and 100 correction cases are synthetic
  declared facts; the session is exact-key.
- A correction phrased `Actually, ...`. `declare_sentence` keys on the text before the cue, so
  `Actually, the unit0 is new0.` declares `actually the unit0`, not `unit0`. The suite restates the
  subject instead.
- False-premise handling. The check is corpus-coverage-bound: it refuses a false premise only when
  the corpus states the relation in a readable order. The 18 misses at 49M are the measured
  boundary, not a tuning target.
- The check's false-refusal rate on true world facts. The 100 answerable cases are synthetic
  bindings with no corpus relation, so a true declaration that collides with a noisy relation was
  not measured.
- The common-token hardest case at `p > 0.25`. It did not occur on the tested models.
- The M6 selector. It drops the corpus head on its natural audit (6 fires, precision 0.50), so the
  tool cases pass only with `--corpus-relation`; the admitted cascade would refuse them.
- The 1.109B model. The 2.7M and 49M fits are measured.
- A latency claim. One run, no three-run mean.
