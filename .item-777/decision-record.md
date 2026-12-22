# Item 777, slice 1 — disclose.io capability: adopt or convert

Decision record for the first adoption slice. Owner order (Home chat): strix already uses
caido, zap and the rest — adopt or convert the disclose.io tooling to our stack for talon, the
0sec/strix setup and the LangWatch security evals. Lane: `Clay/disclose-capability-777`.
Operately: `orchestrate-active-pi-11-FJNEflstpE6xKp7tB2o4OR`, dispatch `ctx_d616b9b72401`.

Scope of this slice: the decision (this record), the nuclei-enrichment wiring into the
scanning config ([`scanner-wiring.md`](scanner-wiring.md)), the talon capability seam (talon PR,
below) and the frozen LangWatch eval corpus ([`langwatch-eval/`](langwatch-eval/README.md)).
The lookup engine is **not** built here: item 780 (dispatch `ctx_c71366d851bc`, Operately task
`webfold-port-disclose-to-C8S0id1ACxOKSNWTHHLRlb`) owns the disclosure-lookup CLI, and the talon
seam consumes that CLI's output. The publication half (dioterms, diosts, dnssecuritytxt,
policymaker) rides item 776 with the VDP chat.

## Sources: licence, head, verdict

Licence is the GitHub licence detection, cross-checked against the `LICENSE` file in a shallow
clone under the lane cache; head is `git log -1` of that clone. bbot-lookup was **not cloned**:
its licence and head are the GitHub API's, and only its README was read (through the API) as an
idea reference. Checked this slice (2026-12-22).

| source | licence | head | verdict | the licence (or fact) that forces it |
|---|---|---|---|---|
| disclose/nuclei-templates | MIT | `eb6d4c56d4077a08ee375cc00d5fd45e130f17f4` (2026-12-08) | **adopt-as-config** | MIT YAML: one `http` enrichment template, `http/osint/disclose-io-lookup.yaml`, adopted byte-for-byte ([sha256 `45b0299e…`](nuclei/disclose-io-lookup.yaml)) with the upstream `LICENSE` beside it; a template is data a scanner reads, so there is nothing to build |
| disclose/diodb | CC0-1.0 (`LICENSE`); the README footer says CC-BY-4.0 — attribution is given regardless | `c181d0d9a80bee0091bdb5f22536bcc377464aed` (2026-11-08) | **adopt-as-data** | CC0 data: `program-list.json`, 2,433 records. Three records are frozen verbatim into the eval corpus; the derived host index below is computed from it. Not a lookup engine — see "Data path" |
| disclose/dio-lookup | MIT | `7a0fe924a13996646f95f46edbc812d46467d520` (2026-12-08) | **ideas-only** | A Bun/TypeScript CLI. Its behaviour is recorded, not ported: `POST https://lookup.disclose.io/api/lookup` with `{"input": <asset>}`, JSONL out, `Retry-After` honoured on 429 and 503, 45 s timeout, a free key only raises rate limits, `--nuclei` de-duplicates hosts before lookup. Our engine is item 780's Rust CLI |
| disclose/caido-lookup | MIT | `d1cf1a744ee271176ab69b02426af84cc512b327` (2026-12-08) | **ideas-only** | A Caido host-app plugin (TypeScript). Its capability — for a request's host, show the owning organisation and server-ranked route groups — is what talon's report seam replicates. No code taken |
| disclose/zap-lookup | MIT | `f08fea92d4ef4153a34ad067ff631648fdb3cb9b` (2026-12-08) | **ideas-only** | A ZAP add-on (Java). Same capability, same treatment. Its 5-minute in-memory cache is an idea for the seam, not a copy |
| disclose/bbot-lookup | **AGPL-3.0** | `6010d38eb27fa96c1e82d07fcb0ee1e6db52e305` (2026-12-12), from the API | **QUARANTINE — never vendor, never link; read as an idea reference only** | See "Quarantine" below |
| disclose/dioterms | CC0-1.0 | `d1221bdc86c9dc9617571db09147422ac6347fa9` (2026-07-30) | **adopt-as-data** (776) | CC0 prose. `terms/safe-harbor/en-US.md` is frozen verbatim into the eval corpus ([sha256 `2a89bdb7…`](langwatch-eval/dioterms-safe-harbor.en-US.md)); its VDP and BBP templates are 776's publication material |
| disclose/diosts | MIT | `370dc12b15b7f2277cc39eb96a287b1ee83344d6` (2026-08-10) | **ideas-only** (776) | A Go security.txt validator that emits "disclose.io JSON". That field set (Contact, Expires, Encryption, Acknowledgments, Policy, Hiring, Preferred-Languages, Canonical, CSAF plus compliance metadata) is the natural output shape for 776's publication check; nothing is ported here |
| disclose/dnssecuritytxt | MIT | `45bcbef30967f1b436d066c1aee03538088abc6c` (2026-12-09) | **ideas-only** (776) | A draft standard, not code: `_security.<domain>` TXT with an RFC 3339 `security_expires`, registration of `_security` requested under RFC 8552. 776 publishes the record; there is nothing to adopt but the spec |
| disclose/policymaker | CC0-1.0 | `e431aa43abde1d15669c9f985f3a3362608b78b5` (2026-12-01) | **ideas-only** (776) | A Nuxt generator whose generated material is CC0; it pins dioterms as the wording source of truth. 776 uses dioterms directly, so the generator is reference, not dependency |

Framework law for this lane, applied in every row: **nothing AGPL in any tree**, and **nothing
copied from the TypeScript or Java plugins** — their behaviour is described, never ported.

## Quarantine: bbot-lookup

`disclose/bbot-lookup` is AGPL-3.0. It is a contamination stop for every tree this lane
touches:

- Nothing from it is vendored, linked, imported or transcribed into apeiron, talon, 0sec, strix
  or the eval corpus. It was not cloned.
- Its README was read as an idea reference only. The ideas it states are facts about the lookup
  service, restated here in our own words: send the registered domain only (never an IP, an
  internal name or anything not under a public suffix); one request per domain; off by default
  and never on load; a reporting route is not permission to test. Those restatements carry no
  code and no text from the repository.
- Item 780 ports that module to a Rust CLI. The port is that dispatch's work and lives under
  the VDP chat's contract; the licensing of a port of an AGPL work is 780's question and this
  record does not resolve it. Nothing in this slice depends on the outcome: the talon seam reads
  a JSON Lines shape, whoever produces it.

## Data path: live lookup service, no vendored snapshot

The stack's lookup engine is item 780's disclosure-lookup CLI. Its contract (Operately task
above): domains in from args or stdin; JSONL out with owner and disclosure routes
(`route_class`, `status`); the registered domain only is sent; TLS verified; no offline mode
stated in `--help`; recorded-fixture tests, no live network in tests. That fixes the data path
to **the live lookup.disclose.io API**. The trade, named:

| | live service (chosen) | a vendored diodb snapshot (declined) |
|---|---|---|
| freshness | live: the service's attribution at request time | frozen at the diodb commit; a program added or moved since is wrong until the snapshot is regenerated |
| coverage | attribution: the service resolves a host to an owner through registry, routing, security.txt and diodb data | diodb records **no hostnames** (verified: the 2,433 records' keys are `program_name`, `policy_url`, `contact_url`, `contact_email`, `offers_bounty`, `safe_harbor`, … — no `hostnames`). A snapshot can only be a derived literal host index |
| egress | every registered domain is sent to lookup.disclose.io, which logs requests; rate limits; up to 45 s; 503 under load | none |
| offline | no (780 states none) | yes |

What a snapshot would actually cover, so the number is on record rather than assumed: the
derived index takes the host of `policy_url`, the host of `securitytxt_url` and the domain of
`contact_email`, lower-cases, drops `www.`, and drops every host claimed by more than one
program (a shared policy page, a bug-bounty platform, a shortener) rather than guess. On diodb
`c181d0d` that indexes **1,466 hosts for 2,433 programs**, dropping 174 ambiguous hosts
(`g.co` 272 programs, `atlassian.com` 268, `bugcrowd.com` 128, `hackerone.com` 98, …). The
script is [`tools/derive_diodb_host_index.py`](tools/derive_diodb_host_index.py); it is kept
as evidence and as the ready-made offline tier if a later slice needs one, with that coverage
limit in its header. It is not wired into anything.

The offline need this slice has is met by recording: the talon seam's tests read a frozen
JSON Lines fixture in 780's shape, and the eval corpus is frozen files.

## Layout

- The talon seam lands in talon (`webfold-ai/talon`), the repository whose scan report carries
  the contact: `src/web/contact.rs` plus a `--disclosure-contacts <FILE>` option on
  `talon-scan --web`. Talon is a single-package repository, so the seam is a module, not a
  crate, and the PR adds no dependency and no lock change.
- The nuclei template and the wiring diff live in this lane under `.item-777/` and are
  installed by the commands in [`scanner-wiring.md`](scanner-wiring.md); nothing is committed
  into 0sec or strix this slice.
- The eval corpus lives in [`.item-777/langwatch-eval/`](langwatch-eval/README.md); fixtures
  are frozen and no LangWatch instance is called.

## Not covered

- No scanner was run against any third-party host; the template's one live behaviour (a POST
  per scanned host) is documented from its source, not exercised.
- 780's exact JSONL key names are not fixed by its contract; the talon seam parses the stated
  contract leniently (`domain|input|host`, `owner|organization`, `routes|contacts|contactGroups`,
  `route_class|routeClass`) and its fixture names the keys it assumes. Reconcile the fixture
  when 780 publishes its first output.
- The licence of 780's port of an AGPL module is not decided here.
- The publication half (776) is untouched.

## Review (talon PR 56, independent)

Verdict NOT MERGE-READY on two gating items, both addressed. (1) The PR body named an internal
hostname and address on a public repository; patched to "the build box". (2) A byte that is not
UTF-8 anywhere in the contacts file aborted the scan (exit 2, no report). Fixed in
[talon PR 57](https://github.com/webfold-ai/talon/pull/57), commit `8e7d993`: the file is read
as bytes and decoded per line, a bad line is `line N: not UTF-8`, a leading BOM is dropped; the
module docs state that the later line wins for a duplicated host and that `raw` echoes unknown
keys verbatim. Gate on `8e7d993` ([receipt](talon-pr-57-box-gate.log)): lib tests 175 passed /
0 failed / 5 ignored (171 before), integration 8 + 10 + 17 passed (16 before), clippy unchanged
from `main` outside the seam files. PR 56 was merged (`be29abf`) before the review posted, so
the fix lands through PR 57. Open from the review, not addressed: no size bound on the contacts
file (finding 3), IPv6 and trailing-dot host normalisation (6), adjacent-only route dedup (8).
