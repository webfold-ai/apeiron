# The hash-JOIN benchmark

The benchmark the iotaDB analytical bench crate runs, reproduced here against this crate's map
faces, so that the crate's own table can be measured the way a consumer measures it.

The shape is `webfold-ai/iotadb`'s `bench/crates/iotadb-bench-analytical/examples/join_hash.rs`:
build a hash map over `build_n` distinct keys, then probe it with `probe_n` keys drawn from
`[0, 2*build_n)` so that about half of them hit, and report nanoseconds per key for the build
phase and for the probe phase. The probe stream is SplitMix64, the same generator the iotaDB
benchmark draws from.

## The arms

| arm | map | what it is |
|---|---|---|
| `count` | `apeiron::map::freq::FreqMap` | the NB count face: a group-probe engine with a 16-wide tag glance. This is the face the original iotaDB benchmark measured, through Apeiron 0.2.0. |
| `table` | `apeiron::map::table::Table` | the flat/spill certified-coordinate table: a flat resident area and grouped spill regions. |
| `hb` | `hashbrown::HashMap` with `foldhash::fast::FixedState` | the structural baseline, the same one the iotaDB benchmark compares against. |

The two crate faces answer different questions. The count face is the incumbent the iotaDB
benchmark measured, so it is the arm that answers "did the crate get faster than the number in
the record". The flat/spill table is the crate's own table, so it answers "what does the crate's
table cost".

## The protocol

One process runs `--reps` repetitions over one (arm, size, seed, order) cell and prints one JSON
object per repetition. The run harness (`run-matrix.sh`) drives the matrix:

- **arms**: `count`, `table`, `hb`.
- **sizes**: 200,000 and 1,000,000 keys -- the two sizes of the historical record.
- **seeds**: 1..5. The key sets depend only on the size, the order and the seed, so two arms
  measured with the same seed measured the same work. The arms are **paired**, and the paired
  delta is computed per seed and then summarised across the seeds.
- **orders**: `sequential` (the build side sees `0..n` in order, the order the iotaDB benchmark
  built in) and `shuffled` (a seeded permutation of `0..n`).
- **cold**: fresh processes, one repetition each. The first repetition of a process pays for the
  page-in of the key vectors and the map.
- **warm**: one process, several repetitions; the repetitions after the first are the warm
  samples. The first repetition of a warm process is reported separately: the process is running,
  but its first repetition still carries the process's own start.

Every run is pinned to one CPU with `taskset`, so the reading does not depend on where the
scheduler puts the thread.

## Correctness

Every repetition checks itself:

- the number of probe hits must equal the number the key sets imply, and
- with `--verify`, every probed key's value is compared against a `std::collections::HashMap`
  reference built from the same keys.

A repetition that disagrees panics; it never reports a timing.

## Memory

The row carries the resident set size after the build, the process's high-water mark, and -- in
the build with the `alloc-count` feature -- the number of allocation calls the build made, the
bytes those calls asked for and the bytes held afterwards. The counting allocator is a separate
build from the timed one: every counted allocation costs a pair of atomic operations, and that
cost would land inside the measurement.

## The raw algebra

`cell-bench` measures the algebra of `R[x]/(x^2 - sigma)` away from the table: one `Cell`
multiplication, addition or norm form per iteration over a cache-resident working set, with the
same shape over `i64` and over `f64` as the baselines. The flat/spill table's word path does not
multiply cells on the probe -- `Home::address` derives the placement with a `u64` mix and the
certified coordinate is a `u32` word -- so the algebra is not the table's bound, and this
measurement says what the algebra costs when it is used at all.

## Running it

```sh
# one cell
cargo run --release --bin hashjoin-bench -- --impl count --build-n 200000 --seed 1 --reps 9 --verify

# the whole matrix, pinned to one CPU
bash run-matrix.sh . out 2 3 5

# the summary: per-cell statistics and the paired deltas against the baseline
python3 summarize.py out/raw.jsonl --metric build_ns_per_key
```

The harness is its own workspace (`bench/hashjoin/Cargo.toml` carries its own `[workspace]`), so
the library's ordinary build keeps its zero dependencies. Its `apeiron` dependency is a path
dependency on the repository root; to measure another revision, point that path at the checkout
of that revision and let cargo regenerate the lock, whose `apeiron` entry carries the version.

## The results

The measured tables, with the machine, the commands and the intervals, are in
[`results/hashjoin-matrix.md`](results/hashjoin-matrix.md).
