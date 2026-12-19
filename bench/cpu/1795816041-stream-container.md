# The stream container: the cell array wins dense state ids, the index wins the 64 MiB sparse set

Criterion: none in `GOAL.md`; this is the container for the finite-state build in
`bench/notes/2026-11-28-fsa-from-fold.md`. Grade: `tested` for the container arithmetic and its
refusals, `measured` for every time. Result: `Streams` is a correct `u64 -> Parabolic` table. The
**cell stream is faster on the mean at 8 of 9 random-access rows on both hosts** and at every
dense-id row; all twelve stride-1 rows are 1.46–1.67× and every one is outside the run's spread. Two
of the eight random wins are inside the laptop's spread (4,096 keys × 64 stride at 1.12, 512 keys ×
512 stride at 1.03), so the box has eight outside and the laptop six. The table wins the
**4,096-key × 512-stride random row**,
where the direct array is 2,097,152 slots (64 MiB): 0.87 on the box and 0.50 on the laptop. It also
wins three of the laptop's ordered rows (0.81 and 0.41 at 4,096 keys, 0.91 at 512 keys × 512
stride); the box's prefetcher keeps the array ahead on every ordered row. The table is the container
for a sparse key space, not a replacement for the state vector.

## 1. The container

`src/streams.rs` holds one `Parabolic` per key, indexed by the in-tree hashtrinity `Table<u64, u32>`
(`crate::map::freq::Table`):

- `push(key, k, v)` advances the key's stream, creating it on first use. The state is advanced
  before the index is written, so a refused `i64` lane leaves no slot behind; the table's merge is
  infallible, so the two are sequenced rather than merged.
- `push_read(key, k, v, q)` is the decode step: one probe for the push and the read, against two
  for `push` followed by `read`. A read refusal returns `None` with the push already committed.
- `read(key, q)` returns `(0, 0)` for an absent key — the empty state's read for every `q`, the
  merge identity, not a sentinel.

Seven container tests (beside the fourteen [`Parabolic`](crate::stream::Parabolic) tests — eight
push/read and six channel — 21 under `stream`): the pairwise sum per key over `i128`, a key that
matches the single stream, absent reads, a refused push that leaves every key unchanged, the decode
step against `push`+`read`, a refused first-use push that creates no slot and a read refusal that
commits the push, and 300 keys across a resize. `Streams` is not extracted to Lean: its arithmetic
is `Parabolic`, which has the Lean specification `Nous.Model.ParabolicAttention`. The committed
extraction predates the module move and the channel method, so the container and the channel read
are `tested`, not `proved`, until `proof/regen.sh` runs on a bootstrapped host.

## 2. The measurement

One binary (`stream_bench`, sha256
`5370303b969afa2d60bdcbb23762e23cbab67d35c9bff456aaf99b6b151cd1da`; source
`803972107affc61b3670466b0709a4f532e6a14ad3e4feb4582d250cf4eb2f58`), two hosts, three runs,
mean `[min,max]`. Keys `0, stride, 2·stride, …` at 64, 512 and 4,096 keys. `table` is `push_read`,
`2probe` is `push`+`read`, `cell` is `Vec<Parabolic>` addressed by `key·stride`, `scan` is a
linear search over `(key, Parabolic)`. At stride 1 the keys `0..keys` sit below the table's capacity
and address directly; at stride 64 and 512 at least 62 of 64 keys sit above it and pay the home fold,
as an opaque key does. `cell`, `table`
and `2probe` run 2,000,000 push+read pairs;
`scan` runs `pairs / (keys / 64)` pairs (250,000 at 512 keys, 31,250 at 4,096) so its quadratic
total stays inside a second, and every arm is normalized to ns per push+read pair. The tables below
report means; the raw logs hold each `[min,max]`.

Random key order, which is how a transition visits states — laptop (i5-10210U, 6 MB L3):

| stride | keys | cell ns | table ns | 2probe ns | scan ns | table/cell |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 6.177 | 10.089 | 14.329 | 27.317 | 1.63 |
| 1 | 512 | 6.275 | 10.290 | 14.858 | 90.075 | 1.64 |
| 1 | 4,096 | 7.471 | 12.463 | 15.772 | 728.210 | 1.67 |
| 64 | 64 | 7.790 | 11.944 | 17.051 | 28.081 | 1.53 |
| 64 | 512 | 10.185 | 12.304 | 17.596 | 95.427 | 1.21 |
| 64 | 4,096 | 21.338 | 23.796 | 30.327 | 772.070 | 1.12 |
| 512 | 64 | 10.001 | 19.784 | 24.454 | 27.600 | 1.98 |
| 512 | 512 | 11.577 | 11.900 | 16.838 | 92.501 | 1.03 |
| 512 | 4,096 | 26.700 | 13.281 | 19.262 | 745.383 | **0.50** |

Box (EPYC Milan), same binary and order: `table/cell` at stride 1 is 1.57 / 1.66 / 1.46; at stride
64, 1.32 / 1.30 / 1.89; at stride 512, 2.07 / 1.39 / **0.87**. The table wins exactly the 4,096-key
× 512-stride row on both hosts: box 9.948 against 8.626 ns, laptop 26.700 against 13.281. Every
stride-1 row (random and ordered) has the cell array ahead by 1.46–1.67×. `2probe/table` over the
18 random rows is 1.24–1.55 (box 1.32–1.55, laptop 1.24–1.45): the one-probe decode step is real,
but it does not close the gap. Over all 36 rows, including the ordered walk, `2probe/table` is
1.04–1.61.

## 3. Where the table wins

Ordered walk, laptop: at 4,096 keys × stride 64 `cell` 20.540 against `table` 16.707 (0.81); at
4,096 keys × stride 512 `cell` 30.141 against `table` 12.230 (0.41); at 512 keys × stride 512
`cell` 13.137 against `table` 11.958 (0.91). A `Parabolic` is 32 B, so the strides are 2 KB and
16 KB: stride 64 crosses a 4 KB page every second access, stride 512 on every access, and the direct
array's working set is 8.4 MB and 64 MiB. The index reserves 8,192 slots for 4,096 keys (grow
threshold 3/4: 4,096 · 4/3 + 1 = 5,462, next power of two 8,192); with 128 KiB of states the
container is a few hundred KiB, at or above the 256 KiB L2 and served from L3. The box's prefetcher
keeps the array ahead on every ordered row (table/cell 1.13–2.21, including 2.21 and 1.67 at 4,096
keys), so the ordered win is a laptop pattern, not a host-independent one.

Under random addressing the table still wins the 4,096-key × 512-stride row on both hosts: 0.87 on
the box and 0.50 on the laptop. It is the only random row it wins. The other eight go to the cell
array on the mean (box 1.30–2.07, laptop 1.03–1.98), including every dense-id row at 1.46–1.67; two
of the laptop's eight wins are inside its spread. The 64 MiB
array pays a page walk per access and the index does not; a direct array that stays small does not
pay it.

## 4. What this does not cover

- The table's wins are the 4,096-key × 512-stride random row (0.87 box, 0.50 laptop) and three
  laptop ordered rows (0.81 and 0.41 at 4,096 keys, 0.91 at 512 keys × 512 stride); the box's
  ordered rows go to the array. At dense ids and on the other random rows the array wins.
- No opaque keys. The table's domain is exact `u64` keys with key storage; `str1`/`String` keys pay
  the fold and are not measured.
- No key recovery, deletion, iteration or merge. `Streams` exposes the decode path only.
- No Lean extraction of `Streams`; the arithmetic claim is `Parabolic`'s, and the container is
  `tested`.
- No GPU, no engine path. The 8B pair is a different artifact (`1795814289-nq8b-pair.md`).

## 5. Commands and artifacts

```sh
cargo build --release --locked --example stream_bench
for stride in 1 64 512; do
  target/release/examples/stream_bench --keys 64,512,4096 --pairs 2000000 --reps 3 --stride "$stride"
  target/release/examples/stream_bench --keys 64,512,4096 --pairs 2000000 --reps 3 --stride "$stride" --random
done
```

Raw output in `1795816041-stream-container-logs/stream-bench-box.out` and
`stream-bench-laptop.out`; `1795816041-stream-container-logs/mutation.out` is the channel mutation
run (four of six tests red, then green); `sha256sums.txt` records the logs, the source and the
binary. `gate.out`
is the targeted stream gate on the box, each command echoed with its flags: `cargo fmt --all --
--check`, `cargo test --lib --locked stream` (21 passed), `cargo test --workspace --locked` (729
passed, 1 failed, 58 ignored: the `coopmat` byte check, the box's documented GPU-tier failure
without the `glslc` pin), `python3 tools/check-claims.py`, `python3 tools/book-check.py`, `cargo
clippy --workspace --all-features --all-targets --locked -- -D warnings`, `mdbook build book` and
`mdbook test book -L $HOME/apeiron-mdbook/debug/deps` over a library built in its own target
directory. The GPU tier needs the `glslc` pin and a device and runs where both are installed; this
change adds no GPU path.
