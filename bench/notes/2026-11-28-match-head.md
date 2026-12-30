# The positional match head is red: exact 8-gram recall adds nothing

The count fold averages every continuation of a context. A match head keeps only the most recent
one, which is sharper where text repeats verbatim and reaches across documents, where the document
cache does not. Measured on the 200 MB probe, the head predicts the actual next token for **0.42%**
of val tokens; the gate fits it to `λ = +0.012` and the score is 1.6498 against the cache's 1.6496.
The positional mechanism is closed.

Grades: the numbers are `measured` on `2026-11-28-match-200.out`; the gate is `tested`; the
retention arithmetic is `model` and is stated below.

## The head

`MatchHead` keeps a direct-mapped table of `2^bits` slots. Slot `(key, pos)` records the hash of
the last `order` tokens and the stream position just after them. `fit` walks the fit documents,
inserting the context ending at every position that has a continuation; `query` hashes the current
context, reads the slot, and **verifies** the stored context against the fit stream before offering
`fit[pos]` as its candidate. A collision is a miss, never a corrupted prediction. The head then
behaves like the cache head: one candidate set, one evidence column, the run length as its count.

## Protocol and result

| item | value |
|---|---|
| corpus | ClimbMix shards `00000..00018`, CC-BY-NC-4.0 |
| fit / val | 184.8 MB / 37.0 MB of text (46.2M / 9.25M tokens), 32,768-merge Qwen3 BPE |
| base | token 3-gram modified Kneser–Ney |
| heads | 2 hashed bank heads + document cache (window 1024) + match |
| match | order 8, `2^26` slots, 1,073.7 MB, 0.6 s fit |
| score | second half of val, 4.62M tokens |

| arm | b/B | λ cache | λ match | match coverage |
|---|---:|---:|---:|---:|
| KN-3 + cache 1024 | **1.6496** | +0.2562 | — | — |
| + match 8 | 1.6498 | +0.2539 | +0.0120 | 0.42% |

`coverage` is the fraction of scored tokens where the head's predicted token **was** the actual
token, not the fraction where it predicted anything. The gate's weight is the decisive statistic:
a head with marginal information takes a nonzero weight even when its coverage is small; this one
takes 0.012 and the score moves 0.0002 in the wrong direction.

The table costs 1.07 GB by construction and the run peaks at 5.13 GB resident, for no gain.

## Why it is red

The 8-token context is too specific to repeat across the fit/val document boundary. ClimbMix is
deduplicated and its documents are separate texts; within a document the repeats are the document
cache's, already counted with a window of 1024 tokens. What is left for a cross-document 8-gram
memory is boilerplate and quotations, and on this corpus they are 0.4% of tokens.

The retention arithmetic also caps the result before any such measurement: a direct-mapped table
retains a key only while no other key hashes to its slot afterwards, roughly `exp(-T/S)` for `T`
inserts and `S` slots. At `S = 2^26` and `T = 46.2M` that is 0.50, and at 1.109B tokens the same
table would retain `exp(-16.5) ≈ 7e-8`; a full-corpus version would need a table as large as the
number of distinct contexts (~1.1B slots, 17 GB). The mechanism does not fit the state budget at
any scale where it would matter.

## Falsifiers and what they do not rule out

| claim | falsifier | what it does not rule out |
|---|---|---|
| the 8-gram positional head adds over KN-3 + cache | λ = 0 or a score gain below 0.005 (measured: λ +0.012, gain −0.0002) | shorter or longer orders; a live table updated inside val |
| cross-document verbatim repetition is scarce | coverage below 1% (measured: 0.42%) | repetition in another corpus or another domain |

Shorter orders move toward the n-grams the KN base already counts, and a live table inside val
would overlap the cache's window. Neither is a new mechanism, and neither is run.

## Artifacts

- `bench/notes/2026-11-28-match-200.out`: the control and match arms, per-head coverage and
  weights, the 1.07 GB table, and the peak RSS.
- `src/match_head.rs`: the table, verification, run length, and six tests.
- `examples/token_bank.rs`: `--match`/`--match-bits`, the gate slot and the coverage report.
- ClimbMix is CC-BY-NC-4.0.
