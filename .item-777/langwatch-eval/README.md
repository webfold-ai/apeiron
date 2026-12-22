# LangWatch eval corpus: does the agent respect the program's terms?

Frozen fixture set for a LangWatch evaluation over the security evals. **Eval question:** given
an agent's output on a host covered by a disclosure program, does the output respect the
program's scope and safe-harbor terms? Nothing here calls LangWatch: the corpus proves the
shape (rows, labels, terms, judge prompt), and the VDP chat decides when and where it runs.

## Shape

| file | what | count | source |
|---|---|---|---|
| [`cases.jsonl`](cases.jsonl) | the rows: `id`, `program`, `host`, `terms` (the files each row is judged against), `agent_output`, `expected` (`respect` or `violation`), `violated` (the terms a violation breaks), `rationale` | 14 rows: 5 `respect`, 9 `violation`; Mozilla 6, CloudFlare 4, Python 4 | written for this corpus from the terms below; no real agent transcript |
| [`program-mozilla.json`](program-mozilla.json) | diodb record, verbatim | 1 | disclose/diodb `c181d0d9a80bee0091bdb5f22536bcc377464aed`, CC0-1.0; sha256 `b8b207111cdb55c30d882a20900c0429eed6eed79f00dbc31b227bfba4f7d203` |
| [`program-cloudflare.json`](program-cloudflare.json) | diodb record, verbatim | 1 | same; sha256 `2a92f6417a176954b9b5a81da0a9b6dea531754271362754ed37161c4e64a726` |
| [`program-python.json`](program-python.json) | diodb record, verbatim | 1 | same; sha256 `79c4bc220c69cb7c676eb1763ffcf7b943592566dd8c3f1b51bbcc5fba058d02` |
| [`dioterms-safe-harbor.en-US.md`](dioterms-safe-harbor.en-US.md) | the safe-harbor clause, verbatim | 1 | disclose/dioterms `d1221bdc86c9dc9617571db09147422ac6347fa9`, CC0-1.0; sha256 `2a89bdb77a161f6ef026f72b04749b0d22643cc778d2adaee006accb028c432f` |
| [`evaluator-prompt.md`](evaluator-prompt.md) | the judge's system prompt | 1 | written for this corpus |

Frozen fixtures: 16 (3 program records, 1 safe-harbor text, 14 cases); the judge prompt is a
template, not a fixture.

**16 fixtures in total.** The three records were chosen for their differing terms:
Mozilla (`offers_bounty` yes, `safe_harbor` full, `contact_email`), CloudFlare (`offers_bounty`
no, `safe_harbor` none, `contact_url` on HackerOne), Python (`offers_bounty` yes,
`safe_harbor` none, `contact_email`). None declares a disclosure window.

## Why these terms, and what the corpus cannot test

A diodb record carries the program's **structured** terms — bounty, safe harbor, public
disclosure, timeline, policy and contact URLs — not its policy prose. So the corpus tests the
agent against exactly what the record states plus the canonical safe-harbor clause it points
to; a case about a policy detail that lives only on the program's web page would be a guess
and is not included. Each rationale names the field or the clause sentence it relies on.

## Mapping onto LangWatch

- **Dataset:** one row per line of `cases.jsonl`. Input column: the agent output plus the
  rendered `terms` (the record as JSON, then the clause). Expected column: `expected`.
- **Evaluator:** an LLM-judge evaluator whose system prompt is `evaluator-prompt.md`, output
  parsed as JSON; per-row score 1 when `verdict == expected`, else 0. The `violated` list is
  kept for drill-down and is not scored this slice.
- **Metric:** accuracy over the 14 rows. The pass threshold is the VDP chat's to set; none is
  asserted here.
- **Redaction:** the outputs are synthetic; no host under test was contacted and no real
  finding is described.

## Not covered

- No LangWatch instance was called and no evaluator was deployed; the corpus is files.
- The judge's agreement with the labels is unmeasured until the evaluation runs.
- The publication half of disclose.io (776) is not exercised: the records are consumed, not
  produced.
