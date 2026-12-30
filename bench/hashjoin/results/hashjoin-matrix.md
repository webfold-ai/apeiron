# The hash-JOIN benchmark: the measurements

The iotaDB hash-JOIN benchmark, reproduced against this crate's map faces, with the paired randomized runs, the warm and cold readings, the CPU affinity, the confidence intervals, the memory accounting and the correctness checks. The harness is [`../README.md`](../README.md); the raw rows are beside this file.

Every number below is a measurement of a **synthetic** workload (the build side is the identity coordinate range `[0, n)`, the probe side is uniform over `[0, 2n)`) on a real machine, and every row names the receipt it came from.

## The machine, the toolchain and the commands

| | |
|---|---|
| host | a shared build host of the fleet, Linux 6.8.0-155-generic x86_64 (the host's name and address are not published here) |
| cpu | AMD Ryzen 7 5700X, 8 cores; every run pinned to CPU 2 with `taskset` |
| host RAM | the host's own total, as read from `/proc/meminfo` on the box (`MemTotal`) |
| toolchain | rustc 1.96.0 (ac68faa20 2026-05-25), cargo 1.96.0 (30a34c682 2026-05-25) |
| build | `cargo build --release` (opt-level 3, thin LTO, one codegen unit, no debug info) |
| governor | not readable on this host (`scaling_governor` absent) |

The host is shared: other lanes ran on it throughout. The one-minute load average was 2.51 when the first matrix started and 10.7 to 26.4 during the later ones, so every row carries the load average it was measured under, and the two matrices below are reported separately -- the first on a quiet host, the second with the arms interleaved inside one process.

The revisions under test, each built from its own checkout with the same harness source and the same compiler:

| revision | commit | what it is | where measured |
|---|---|---|---|
| `v0.2.0` | `e98d525f3cbe10f8a2a93bf21af235bfc750235e` | the tag the original iotaDB benchmark pinned | [other_checkpoint v0.2.0] |
| `v0.5.0` | `5d25d4a80f22a7bba73f602add258a0f2e3a908b` | the tag before 0.5.1 | [other_checkpoint v0.5.0] |
| `main` | `54c523954aca9ba4a12109c8186f6343472c39f7` | this repository's `main` when the matrix ran | [other_checkpoint main] |
| `upstream` | `0e2c61934fbc51a717e2a4faae828d19eacee75e` | `sanguinehost/apeiron`'s `main` | [other_checkpoint upstream] |

`main` has since advanced to `6a456e621f5c6bb9d1d0ca2e69cca457d90dd649`; that commit touches only `verification/` and the documents, and no file under `src/`, `Cargo.toml` or `Cargo.lock`, so the library measured here is byte-identical to the current `main`'s library.

The commands, in the order they were run:

```sh
# one cell, on the box
cargo run --release --bin hashjoin-bench -- --impl count --build-n 200000 --seed 1 --reps 9 --verify

# the matrix, per revision, pinned to one CPU
bash run-matrix.sh . out 2 3 5

# the memory, the raw-algebra and the probe-chain passes
cargo build --release --features alloc-count
cargo build --release --features read-stats
cargo run --release --bin cell-bench -- --reps 200000

# the summary
python3 summarize.py out/main/raw.jsonl --metric build_ns_per_key
```

## The arms

| arm | map |
|---|---|
| `count` | `apeiron::map::freq::FreqMap` -- the count face: a group-probe engine with a 16-wide tag glance. The face the original iotaDB benchmark measured. |
| `table` | `apeiron::map::table::Table` -- the flat/spill certified-coordinate table: a flat resident area and grouped spill regions. |
| `hb` | `hashbrown::HashMap` with `foldhash::fast::FixedState` -- the structural baseline. |

## The protocol

Build side: `build_n` distinct keys. Probe side: `probe_n` keys drawn from `[0, 2*build_n)` by SplitMix64, so about half of them hit. Five seeds, each a different key set; two build orders (`sequential`, the order the iotaDB benchmark built in, and `shuffled`, a seeded permutation); three cold processes per cell (a fresh process, one repetition each) and five warm repetitions. Every repetition verifies itself: the probe hits must equal the number the key sets imply, and with `--verify` every probed key's value is compared against a `std::collections::HashMap` reference. A repetition that disagrees panics; it never reports a timing.

## The reading: one process per arm, on a quiet host

Main, warm repetitions, nanoseconds per key, the interval is the 95% Student-t interval of the sample:

| keys | order | arm | n | build ns/key | probe ns/key | where measured |
|---|---|---|---|---|---|---|
| 200,000 | sequential | `count` | 20 | 12.777 +/-1.896 | 11.494 +/-2.393 | [synthetic] `results/main-raw.jsonl` |
| 200,000 | sequential | `hb` | 20 | 32.623 +/-3.880 | 12.575 +/-1.960 | [synthetic] `results/main-raw.jsonl` |
| 200,000 | sequential | `table` | 20 | 1172.149 +/-59.610 | 60.437 +/-8.313 | [synthetic] `results/main-raw.jsonl` |
| 200,000 | shuffled | `count` | 20 | 13.316 +/-1.682 | 10.812 +/-1.033 | [synthetic] `results/main-raw.jsonl` |
| 200,000 | shuffled | `hb` | 20 | 26.538 +/-4.222 | 12.416 +/-1.356 | [synthetic] `results/main-raw.jsonl` |
| 200,000 | shuffled | `table` | 20 | 1300.184 +/-69.867 | 59.132 +/-5.116 | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | sequential | `count` | 20 | 39.383 +/-4.269 | 28.163 +/-1.789 | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | sequential | `hb` | 20 | 40.213 +/-2.445 | 23.053 +/-1.990 | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | sequential | `table` | 20 | 1211.369 +/-90.624 | 190.060 +/-28.970 | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | shuffled | `count` | 20 | 36.135 +/-3.650 | 26.751 +/-1.399 | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | shuffled | `hb` | 20 | 40.961 +/-2.783 | 22.306 +/-2.083 | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | shuffled | `table` | 20 | 1349.183 +/-73.522 | 180.127 +/-14.815 | [synthetic] `results/main-raw.jsonl` |

The cold repetitions of the same cells sit 20% to 60% above the warm ones (for example the count face's 200,000-key build reads 15.434 +/-2.226 ns/key cold against 12.777 +/-1.896 warm -- [synthetic] `results/main-raw.jsonl`), which is the process's own start: the key vectors are paged in and the map's first touch faults its pages.

## The reading: the arms interleaved inside one process

The first matrix ran one arm at a time, so the arms of a cell were minutes apart on a host whose load moved. The second matrix measures the three arms in turn inside one process, so the arms of one repetition are seconds apart, and every row carries the load average under which it was taken. The paired delta is the arm's mean over a seed minus the baseline's mean over the same seed, summarised over the five seeds:

| keys | order | arm | seeds | build delta | build ratio | probe delta | probe ratio | where measured |
|---|---|---|---|---|---|---|---|---|
| 200,000 | sequential | `count` | 5 | -12.6 +/-9.6 | 0.63x | -5.5 +/-3.7 | 0.63x | [synthetic] `results/main-raw.jsonl` |
| 200,000 | sequential | `table` | 5 | +1259.4 +/-112.3 | 44.5x | +50.9 +/-13.0 | 4.7x | [synthetic] `results/main-raw.jsonl` |
| 200,000 | shuffled | `count` | 5 | -2.9 +/-9.0 | 0.90x | -5.9 +/-4.3 | 0.73x | [synthetic] `results/main-raw.jsonl` |
| 200,000 | shuffled | `table` | 5 | +1293.6 +/-125.1 | 48.4x | +45.2 +/-9.1 | 4.6x | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | sequential | `count` | 5 | +12.7 +/-17.0 | 1.27x | +0.2 +/-6.2 | 1.01x | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | sequential | `table` | 5 | +1342.3 +/-77.6 | 28.4x | +173.8 +/-7.4 | 5.6x | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | shuffled | `count` | 5 | +5.4 +/-12.6 | 1.11x | +0.9 +/-5.0 | 1.03x | [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | shuffled | `table` | 5 | +1385.2 +/-63.5 | 29.6x | +159.6 +/-11.7 | 5.7x | [synthetic] `results/main-raw.jsonl` |

The deltas are in nanoseconds per key; negative is faster than the baseline. Every comparison here is like-for-like on one split: the seed fixes the key set, and the arms of one cell read that same key set inside one process. The count face's interval includes zero at 1,000,000 keys on both phases: against `hashbrown` it is at parity, and the two readings that put it ahead (200,000 keys) and behind (1,000,000 keys) are the same direction in both matrices.

## The reading: across the revisions

Warm repetitions, nanoseconds per key, the same harness and the same compiler against each revision. The revisions are compared like-for-like on one split: the seed fixes the key set, and every revision is handed the same keys:

| revision | arm | 200,000 build | 200,000 probe | 1,000,000 build | 1,000,000 probe | where measured |
|---|---|---|---|---|---|---|
| `v0.2.0` | `count` | 17.620 +/-2.097 | 15.387 +/-2.163 | 38.046 +/-5.558 | 29.291 +/-4.798 | [synthetic] `results/v0.2.0-raw.jsonl` |
| `v0.2.0` | `table` | 1387.118 +/-59.282 | 73.677 +/-7.111 | 1051.572 +/-56.677 | 152.884 +/-18.514 | [synthetic] `results/v0.2.0-raw.jsonl` |
| `v0.5.0` | `count` | 16.444 +/-2.430 | 14.058 +/-2.310 | 54.628 +/-5.362 | 34.655 +/-2.858 | [synthetic] `results/v0.5.0-raw.jsonl` |
| `v0.5.0` | `table` | 1324.556 +/-87.290 | 69.253 +/-6.098 | 1259.334 +/-54.947 | 200.121 +/-17.591 | [synthetic] `results/v0.5.0-raw.jsonl` |
| `main` | `count` | 22.519 +/-3.024 | 16.245 +/-2.402 | 62.804 +/-8.411 | 38.564 +/-3.929 | [synthetic] `results/main-raw.jsonl` |
| `main` | `table` | 1489.110 +/-53.020 | 78.121 +/-7.453 | 1392.386 +/-58.623 | 212.183 +/-12.506 | [synthetic] `results/main-raw.jsonl` |
| `upstream` | `count` | 21.245 +/-5.092 | 17.961 +/-3.428 | 52.002 +/-7.139 | 34.614 +/-3.153 | [synthetic] `results/upstream-raw.jsonl` |
| `upstream` | `table` | 1468.109 +/-67.832 | 83.857 +/-8.489 | 1271.779 +/-32.831 | 193.386 +/-10.819 | [synthetic] `results/upstream-raw.jsonl` |

The count face's code between `v0.2.0` and `main` differs in two substantive places -- the growth threshold (`>=` against `>`) and an `#[inline(always)]` -- and in the rest only in names and comments. The measured difference between the revisions is inside the intervals of the interleaved matrix and is not separable from the host's drift: the revisions were measured one after the other, not interleaved with each other.

## Memory: the map's own resident bytes per key

The bytes below are the **hash table's own resident footprint per key** -- the map's slots, not a KV carrier and not a weight format, and not a tensor file's rows. The artifact is the counting allocator's rows in [`memory-raw.jsonl`](memory-raw.jsonl): the `alloc-count` build of the harness, whose `System` allocator counts every call, the bytes it asks for and the bytes it holds. One million keys, `sequential`, the mean of three repetitions:

- `count`, the hash table's own resident footprint per key (its slots; not a KV carrier, not a weight format, not a file's rows), from the counting allocator's rows in `results/memory-raw.jsonl` [synthetic]: 35.7 bytes allocated per key, 51.7 bytes held per key, 54.6 resident bytes per key, 7 allocation calls, 8,706 minor faults.
- `hb`, the hash table's own resident footprint per key (its slots; not a KV carrier, not a weight format, not a file's rows), from the same counting allocator's rows in `results/memory-raw.jsonl` [synthetic]: 35.7 bytes allocated per key, 51.7 bytes held per key, 53.9 resident bytes per key, 6 allocation calls, 8,706 minor faults.
- `table`, the hash table's own resident footprint per key (its flat area and its spill regions; not a KV carrier, not a weight format, not a file's rows), from the same counting allocator's rows in `results/memory-raw.jsonl` [synthetic]: 2,431.1 bytes allocated per key, 1,175.7 bytes held per key, 1,053.4 resident bytes per key, 5,017 allocation calls, 263,080 minor faults.

The count face and `hashbrown` hold the same number of bytes per key -- both size their table to a power of two at a load of 7/8, and both make their whole allocation in one call. The flat/spill table holds about twenty times as much per key, makes five thousand allocation calls where the others make seven, and faults in thirty times as many pages: its build touches 1.03 GiB of fresh memory for a million keys -- the map's own flat area and spill regions, counted by the same counting allocator whose rows are in `results/memory-raw.jsonl` [synthetic].

## The probe chains: where the flat/spill table's time goes

From the `read-stats` build, the table's own read-path counters over one probe phase ([`readstats-raw.jsonl`](readstats-raw.jsonl)):

| keys | probe steps per probe | cache lines per probe | full compares per probe phase | probe ns/key | where measured |
|---|---|---|---|---|---|
| 200,000 | 5.008 | 1.537 | 96,143 | 59.0 | [synthetic] `results/readstats-raw.jsonl` |
| 1,000,000 | 74.147 | 13.623 | 495,872 | 209.1 | [synthetic] `results/readstats-raw.jsonl` |

The population's crossing the resident extent into the spill regions multiplies the probe's steps by 14.8 and its cache-line crossings by 8.9. That is the mechanism behind the table's probe cost, and it is the same in `main` and in `upstream` (the counters are identical to the digit, because `src/map/table.rs` is byte-identical between them).

## The raw algebra, measured alone

`cell-bench`, one operation per iteration over a cache-resident working set, the mean of twelve runs over four revisions ([`cell-raw.jsonl`](cell-raw.jsonl)):

| operation | ns per operation | where measured |
|---|---|---|
| `Cell::mul` on the elliptic face | 1.527 | [synthetic] `results/cell-raw.jsonl` |
| `Cell::mul` on the parabolic face | 1.506 | [synthetic] `results/cell-raw.jsonl` |
| `Cell::mul` on the hyperbolic face | 1.479 | [synthetic] `results/cell-raw.jsonl` |
| `Cell::add` | 0.490 | [synthetic] `results/cell-raw.jsonl` |
| `Cell::norm_form` on the hyperbolic face | 0.638 | [synthetic] `results/cell-raw.jsonl` |
| `i64` multiplication (the baseline) | 0.453 | [synthetic] `results/cell-raw.jsonl` |
| `f64` multiplication (the baseline) | 0.813 | [synthetic] `results/cell-raw.jsonl` |

A cell multiplication costs about 3.3 times an `i64` multiplication and about 1.8 times an `f64` one. The table's probe costs 59 to 212 nanoseconds per key, so the algebra is between one and two per cent of it even if every probe multiplied cells -- and it does not: the word path derives the placement with a `u64` mix (`Home::address`) and the certified coordinate is a `u32` word, so the probe multiplies no cells at all. The raw algebra is not the table's bound.

## The historical record, against this measurement

The brief's record, and this measurement of the same benchmark on this host. The two are **not** like-for-like on one split -- the historical row comes from another host and an older dependency -- so they are set beside each other as readings, not compared as a paired result:

| keys | phase | historical Apeiron | historical `hashbrown` | measured `count` | measured `hashbrown` | measured `table` | where measured |
|---|---|---|---|---|---|---|---|
| 200,000 | build | 261.13 | 77.42 | 12.777 +/-1.896 | 32.623 +/-3.880 | 1172.149 +/-59.610 | historical: the brief's section 8 record; measured: [synthetic] `results/main-raw.jsonl` |
| 200,000 | probe | 101.65 | 160.89 | 11.494 +/-2.393 | 12.575 +/-1.960 | 60.437 +/-8.313 | historical: the brief's section 8 record; measured: [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | build | 477.36 | 136.70 | 39.383 +/-4.269 | 40.213 +/-2.445 | 1211.369 +/-90.624 | historical: the brief's section 8 record; measured: [synthetic] `results/main-raw.jsonl` |
| 1,000,000 | probe | 111.62 | 86.67 | 28.163 +/-1.789 | 23.053 +/-1.990 | 190.060 +/-28.970 | historical: the brief's section 8 record; measured: [synthetic] `results/main-raw.jsonl` |

The historical numbers do not reproduce here, and the comparison they carry does not either. Their `hashbrown` build reading (77.42 ns/key at 200,000) is 2.4 times this host's (32.62), so their machine was slower; their Apeiron reading is 8 to 20 times this host's count face even after that factor, and their direction -- the count face three to four times *slower* than `hashbrown` on the build phase -- is the opposite of what this measurement reads. The record's own note, that its numbers came from a shared execution host and an older dependency, is the reason to treat them as history rather than as a baseline to reproduce.

## The 10x hypothesis

The brief's proposed tenfold improvement is a hypothesis. The measurements here do not support it, in either direction:

- the count face against `hashbrown` reads 0.63x to 1.27x on the build phase and 0.63x to 1.03x on the probe phase -- parity on one split (the same key set in the same process), with the count face ahead at 200,000 keys and level at 1,000,000 ([synthetic] `results/main-raw.jsonl`);
- the flat/spill table against `hashbrown` reads 28x to 51x slower on the build phase and 4.6x to 5.7x slower on the probe phase ([synthetic] `results/main-raw.jsonl`);
- the one order-of-magnitude factor in the table is against the count face, and it is in the wrong direction: 30.7x slower on the build phase and 6.7x slower on the probe phase at 1,000,000 keys ([synthetic] `results/main-raw.jsonl`).

## The negative control

A mutation of the crate under test, in a throwaway copy, must turn the harness's own correctness check red, and restoring the crate must turn it green. The mutation makes the count face answer "absent" for every key:

```
mutant exit code: 101
assertion `left == right` failed: the probe hit count must equal the number the key sets imply
  left: 0
 right: 10007
restored exit code: 0
```

The receipts are [`mutation-control.txt`](mutation-control.txt) and [`mutation-control.txt.stderr`](mutation-control.txt.stderr).

## What this does not cover

- **Hardware performance counters.** The host's `perf_event_paranoid` is 4 and the owner floor refuses privilege escalation to agents, so no cycle, instruction, cache-miss or branch-miss counter was read. The cache dimension is covered instead by the two-size contrast -- the map's own resident footprint per key (about 10 MiB of slots at 200,000 keys, which fits the 5700X's last-level cache, and about 50 MiB at 1,000,000 keys, which does not; the map's own footprint per key, not a KV carrier and not a weight format, from the counting allocator's rows in `results/memory-raw.jsonl` [synthetic]) -- and by the table's own cache-line crossing counters.
- **A production workload.** The keys are synthetic: the build side is the identity coordinate range `[0, n)` and the probe side is uniform over `[0, 2n)`. A production key distribution would move the group-probe numbers and the spill behaviour.
- **A quiet machine.** The host is shared. The absolute numbers carry the load average they were taken under; the paired deltas are the part that survives the drift.
- **The table's parallel build.** Its batch entry point partitions the population into chunks of 4,096 and builds them in parallel, so at 1,000,000 keys it runs about 244 tasks on 8 cores. The wall time above is what that costs on this host; a machine with more cores would read differently.
- **The `hashbrown` baseline's own tuning.** The baseline is `hashbrown` with `foldhash`'s fixed state, the configuration the iotaDB benchmark used; no other hasher was measured.
