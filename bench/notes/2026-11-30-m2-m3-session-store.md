# M2/M3: the session store passes recall, restart and rollback; the negative-write gate has one exception

Status: measured. M2 passes every gate. M3's rollback, correction and partial-key negative gate pass;
the whole-question one-shot pointer writes on a single negative observation by design, so the abstain
gate is what must keep unanswerable questions out of `observe`. The drift gate is 0.0000 because the
session stage is an exact copy, not a mixture expert; that is a structural zero, not evidence that TTT
improves the base score.

## Artifacts

- `src/session.rs`: `SessionStore`, `DeltaOp`, `Snapshot`, the write gate, serialization and rollback.
- `examples/session_probe.rs`: the M2/M3 measurement harness.
- `examples/token_bank.rs --session P --ttt`: the generation-path integration. It scans completed
  `User:` turns for declarations, reads the last question from the store before the turn table, and
  saves the store after the answer.

## Commands and results

`cargo test --lib session` on the box, 2026-11-30, debug profile: **15 passed**, including the
byte-identical rollback, corrupt-file rejection, total deletion and the 100,000-cell load. A mutation
that restores a rolled-back total as zero instead of deleting it turns
`rollback_deletes_a_total_created_after_the_snapshot` red; restoring the code turns it green.

`cargo run --release --example session_probe`:

```text
m2: same-session recall 100/100, restart 100/100, negative false reads 0/100
m2: slots after negatives 100 (no negative write)
m2: live load 0.0 ms for 100 slots
m2: load 34.4 ms mean (min 31.3, max 36.4) for 100000 cells, 3777828 bytes (gate < 1000 ms)
m3: negative partial keys 0/100 cells, 100/100 pending; negative whole questions 100/100 cells (one-shot pointer)
m3: rollback 100->50->replay byte-identical true, accepted true
m3: correction -> SQLite true, rollback accepted true, rollback -> Postgres true
```

The 100 facts are declared as sentences (`"The service7 is value7"`), stored under the normalized key
(`service7`), and read through question text (`"what is the service7?"`). The restart arm loads the
serialized store and reads all 100. The negatives are 100 undeclared `service100..199` keys; the
loaded store still has 100 slots.

The generation arm, `examples/token_bank.rs convex ... --prompt` with the three-turn prompt

```text
User: The database is Postgres.
Assistant: Noted.
User: Which database are we using?
Assistant:
```

and `--session /tmp/apeiron-session-demo.bin --ttt`:

```text
  session: 1 slots after 1 declarations, question " Which database are we using?\n"
  session read: " Which database are we using?\n" -> " Postgres\n"
...
User: The database is Postgres.
Assistant: Noted.
User: Which database are we using?
Assistant: Postgres

  session saved: /tmp/apeiron-session-demo.bin (1 slots)
```

The second run without `--ttt` loads the 80-byte store, reports `0 declarations`, and answers
`Postgres` again. The score in both runs is `convex mix 1.7386` on the 2.7M-token Dolly fit with 4
experts; the store is not consulted by the mixture, so the drift is exactly 0.0000.

## Gate reading

| gate | threshold | measured | result |
|---|---|---|---|
| M2 same-session recall | ≥ 0.90 | 100/100 | pass |
| M2 negative false writes | 0 / 100 | 0 slots created, 0 false reads | pass |
| M2 restart | 100/100 | 100/100 | pass |
| M2 load | < 1 s for 100k cells | 34.4 ms mean (31.3–36.4) | pass |
| M3 negative partial-key writes | ≤ 5% | 0/100 cells (100 pending) | pass |
| M3 rollback 100→50→replay 50 | byte-identical | true | pass |
| M3 3-turn correction | Postgres → SQLite → rollback → Postgres | all four checks true | pass |
| M3 drift | ≤ 0.01 b/B | 0.0000 (structural) | pass, with the caveat below |

## The exception and what it costs

The gate in `SessionStore::observe` admits a whole question with `lower == 0` on one observation:
the one-shot pointer from §4. A negative whole question that reaches `observe` therefore writes a
cell (100/100 in the probe). The guard is not the store; it is the generator's abstain decision. If
the first-step surprise crosses `ABSTAIN_BITS`, the turn produces no `(key, first)` observation and
the store never sees it. The probe does not exercise that composition: it measures the store alone.
M9's unanswerable split is the held-out test of the composition.

The count gate also writes a cell when a key already has a value (`u > 0`) or when a pending entry is
observed a second time. Those are distributional evidence, not facts, and the store cannot tell a
repeated truth from a repeated error. The declaration path is the only one-mention correction.

## What this does not establish

- Paraphrase: `normalize_key` strips stop words, not meaning. `"which DB are we on"` does not match a
  `database` slot; the store refuses rather than guessing.
- The declaration parser splits on `" is "`, `" are "` or `": "`; a sentence with no cue is not a
  declaration. Direction is the writer's: `"Postgres is the database"` declares the wrong subject.
- The drift is 0.0000 because the store is an exact stage. The gate does not show that TTT improves
  the held-out b/B; it shows that the exact stage does not enter the mixture.
- The 100-fact probe is synthetic and the questions share the content word with the declaration. It
  measures the store, not natural-language recall.
- Serialization persists the live state, epoch and arena; it does not persist the delta log or
  snapshots. A restart begins a new log with no earlier rollback point.
