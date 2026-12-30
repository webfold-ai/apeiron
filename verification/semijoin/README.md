# Semi-join checks

Run from this directory. The isolated Cargo package keeps proptest out of production builds.
The driver links the parent Apeiron crate and compares the count map and the index with an
independent BTreeMap. Keys are unsigned 64-bit words. Build duplicates add to the count map
but cannot multiply a semi-join hit. Each probe occurrence counts separately.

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
The negative control changes only a temporary copy to trust the endpoints of a run.
A successful negative control must report a Membership violation.

## Bombadil

```sh
bombadil terminal test --time-limit 8s --exit-on-violation \
  --specification terminal.ts -- "$driver" --terminal
```

The terminal driver accepts edits to the input lists. Digits append boundary keys, a appends
a successor, s reverses, d deletes the tail, p adds probes and r resets. It rebuilds and
checks the index after every edit. The terminal property rejects a panic or an impossible
hit count. The following deliberately inconsistent display must violate validCounts.

```sh
bombadil terminal test --time-limit 2s --exit-on-violation --specification terminal.ts \
  -- sh -c 'printf "OK step=1 keys=1 probes=0 hits=1\n"; sleep 1'
```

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

The bounded model and executable tests do not substitute for Charon extraction or a Lean
refinement from the actual Rust functions.
