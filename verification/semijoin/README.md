# Semi-join checks

Run from this directory. The isolated Cargo package keeps proptest out of production builds.
The driver links the parent Apeiron crate and compares the count map and the index with an
independent BTreeMap. Keys are unsigned 64-bit words. Build duplicates add to the count map
but cannot multiply a semi-join hit. Each probe occurrence counts separately.

`INVARIANTS.md` maps every check here to its formal counterpart and names the invariants
that have none.

## The whole stack

```sh
export PROPTEST_RNG_SEED=41073 PROPTEST_CASES=1024 HASHTRINITY_POOL_WIDTH=4
sh run.sh
```

`run.sh` runs every stage below, prints one line per stage and exits non-zero when a stage
fails. A stage whose tool is absent is reported as `NOT EXECUTED` with the reason; it is
never counted as a pass. The tools it needs are `cargo`, Python with `hegeltest` 0.6.3,
`everystate` 0.4.14 and `@antithesishq/bombadil` 0.9.0.

## Rust and Hegel

```sh
export PROPTEST_RNG_SEED=41073 PROPTEST_CASES=1024 HASHTRINITY_POOL_WIDTH=4
cargo test --locked -j1
cargo build --locked -j1
driver="${CARGO_TARGET_DIR:-target}/debug/apeiron-join-check"
printf '0 0 64 18446744073709551615 | 0 0 1 64\n' | "$driver"
python3 hegel_join.py "$driver"
```

The replay example prints 3. Hegel uses Python hegeltest 0.6.3, seed 41073 and 2,000 cases.
Each line sends one build and probe pair to the same process. The Python oracle uses a set.
Rust checks individual counts and membership before returning the total. The two proptest
properties exercise permutation, duplicate expansion, range wraparound and removal of an
interior key. The larger deterministic test probes 100,000 positions through get_all and
get_each. Time and space are linear in input length apart from ordered oracle lookups and
inserts, which cost logarithmic time per key.

`src/differential.rs` holds the differential tests. They compare the index and the count map
against a `BTreeMap`/`BTreeSet` oracle over eleven named shapes — the run at the `u64`
boundary, a build that would wrap, the bitmap across word boundaries and with an interior
hole, the sparse map over far-apart and reserved-marker keys, repeated keys, order
permutations, collision-heavy distributions, a misleading reservation prefix, the threaded
read against the serial one — and over a fixed-seed fuzz pass of 2,000 rounds. The fuzz
stream is a xorshift64\* with a fixed seed, so a failure replays from the seed alone.

`tests/replay.rs` replays `replay.tsv`, the committed trace of driver inputs and their
expected hit counts. The expected counts come from a Python set (`make_replay.py`), not from
the driver's own output, and the driver runs as a separate process, so the trace pins the
line protocol and the results across processes.

`hegel_join.py` has two arms: the hit count against a Python set, and the count map against
a Python counter through the driver's `--counts` mode. The generated builds reach each
representation: a consecutive run, a run with an interior hole, a set inside one word, a set
of far-apart keys and a set of arbitrary keys.

## TLA+

```sh
everystate -workers 1 SemiJoin.tla
java -Xmx80m -XX:ActiveProcessorCount=1 -XX:+UseSerialGC -XX:TieredStopAtLevel=1 \
  -cp "$TLA2TOOLS" tlc2.TLC -workers 1 -fpmem 0.1 -cleanup SemiJoin.tla
sh negative.sh
```

The model exhausts builds of up to three entries and probes of up to two over six keys.
It checks membership for all 16 four-bit keys at every sealed state. Four bits per bitmap
word let the small model cross word boundaries. It represents sparse membership by a set.
A completed probe sequence stutters. These are bounded safety checks. Allocation, parallel
schedules, Rust memory safety and the sparse map internals are outside this model.

`negative.sh` takes the name of a control and changes only a temporary copy:

| control | the rule it drops |
|---|---|
| `endpoint-only` | the run's per-offset check, replaced by its last offset |
| `run-first-only` | the run's per-offset check, replaced by its first offset |
| `bits-bound` | the bitmap's last word, which then loses its members |

A successful negative control must report a Membership violation.

## Bombadil

```sh
bombadil terminal test --time-limit 8s --exit-on-violation \
  --specification terminal.ts -- "$driver" --terminal
```

The terminal driver accepts edits to the input lists. Digits append boundary keys, a appends
a successor, s reverses, d deletes the tail, p adds probes, c repeats the last key, x clears
the probes and r resets. It rebuilds and checks the index after every edit, and the display
carries the count of distinct members beside the hit count. The terminal property rejects a
panic, an impossible hit count and a member count above the number of build entries. The
following deliberately inconsistent display must violate validCounts.

```sh
bombadil terminal test --time-limit 2s --exit-on-violation --specification terminal.ts \
  -- sh -c 'printf "OK step=1 keys=1 probes=0 hits=1\n"; sleep 1'
```

## Mutation controls

```sh
sh mutation.sh
```

`mutation.sh` copies the tree, changes the production source in the copy and requires the
suite to fail; the unmutated copy must stay green. `mutate.py` holds the mutations and
refuses to continue unless its pattern is found exactly once, so a drifted source is a loud
failure rather than a silent no-op. The script copies the tree once per mutation and needs
about 1.5 GiB of scratch; point `MUTATION_WORK` at a scratch filesystem.

| mutation | the rule it breaks |
|---|---|
| `run-end-off-by-one` | the run's end is exclusive |
| `word-divisor` | the bitmap's word is 64 bits wide |
| `bitmap-word-bound` | the bitmap read is bounded by the word count |
| `endpoint-only-run` | the run's validation reads every offset |
| `bitmap-bit-shift` | the bitmap's bit position is the offset inside the word |
| `run-count-end` | the hit count over a run counts the probes the run holds |
| `run-first-key-only` | the run's validation reads every offset, not only the first key |

## Local evidence

Combined Rust tree from Webfold Apeiron c61fa98, 15d3e52 and ea80f76, Rust 1.97.0 on Linux.

| Check | Observed |
|---|---|
| Everystate 0.4.14 and TLC 52a6ba2 | Both generated 20,720 states, 11,396 distinct, depth 7, queue empty |
| Endpoint-only mutation | Everystate rejected build [1, 0, 3] |
| proptest | Two properties passed with 1,024 cases configured each |
| Parallel bulk read | Passed |
| Hegel | 2,000 passed, 0 invalid |
| Bombadil 0.9.0 | Reached step 481 within 8 seconds, no violation |
| Impossible display | validCounts violated |

The measurements below are from the release tree at main 54c52395 (Webfold Apeiron 0.5.1),
Rust 1.96.0 on Linux x86-64, with `PROPTEST_RNG_SEED=41073`, `PROPTEST_CASES=1024` and
`HASHTRINITY_POOL_WIDTH=4`.

| Check | Observed |
|---|---|
| Differential and property tests | 17 passed, 0 failed (four pre-existing, thirteen added) |
| Replay trace | 14 cases replayed across a process boundary |
| Hegel, hit count | 2,000 calls |
| Hegel, count map | 2,000 calls |
| Everystate 0.4.14 | 20,720 states generated, 11,396 distinct, depth 7, queue empty |
| Negative controls | three controls, each reported a Membership violation |
| Bombadil 0.9.0 | no violation in 8 seconds |
| Mutation controls | seven mutations, each turning the suite red; the unmutated copy green |

The bounded model and executable tests do not substitute for Charon extraction or a Lean
refinement from the actual Rust functions.
