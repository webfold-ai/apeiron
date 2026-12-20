# evidence/item720-hotfix — the extraction of `iq_fields` and the kv4 parallel stall (Orca item 720)

The two defects the item 720 lane measured on `main` at `ef192fb0` (the item 719 merge), each with
its attribution and its fix. Home paths read `$HOME`, the 3060 box reads `$BOX` and its login
`$BOX_LOGIN`; every number below was read from the file named beside it. The binaries are
`cargo test --release --locked -p nous --features gpu --lib --no-run` builds of the `nous` unit
test binary, copied aside by sha256: `main` = `ef192fb0` unmodified (`a4548060…`), `pre` = `16c65413`
(the commit before item 719, `83afc8a0…`), `fix` = this change (`f4d05fea…`). The device runs
are each ONE lease hold on the 3060 box (`kv4/lease.log`): the 900 s gap from the latest release
across the lease logs, the FLOCK on the lease's current inode verified in `/proc/locks`, the
device idle at the start, the binary run with fd 9 closed [receipt: evidence/item720-hotfix/kv4/lease.log].
The lease log carries two holds that took the lease and released at once — 17:36:52Z (the hold's
arguments ran the test binary on the hold's own arguments, rc=0) and 19:44:34Z (the proof script
was not yet on the box, rc=127) — each followed by the full gap before the next hold; the hold
script now refuses a binary or path argument that does not exist before it waits the gap.

## 1. The extraction: `apeiron_word::fused::iq_fields`

**The refusal.** The CI `Proof (extraction + Lean)` job on `main` at `ef192fb0` (run 50647501862,
job 156281319328) fails at `Extraction is fresh` (`/usr/bin/time -v proof/regen.sh --check`): Aeneas
prints `[Error] Early returns inside of loops are not supported yet` / `Source:
'../../nous/src/engine/ops/fused.rs', lines 361:0-382:1` / `Ignoring the body of
'apeiron_word::fused::iq_fields'` and generates a partial file (`Maximum resident set size`
9791168 kB, wall 5 min 47 s) [receipt: evidence/item720-hotfix/extraction/ci-proof-before.log]. The
item 720 lane's merged-tree regen on the box (88a4e640, 16:45Z) prints the same two errors; its
pre-merge regen was fresh because the PR 128 branch's `chart/mod.rs` did not yet import `iq_fields`
[receipt: evidence/item720-hotfix/extraction/README.txt].

**The fix.** `iq_fields` stops through the `ok` flag instead of two `?` inside the group loop — the
item 673 `KvState::append` shape (070e17c2), which every `*_row` in `fused.rs` already uses. The
partial `slopes`/`codes` are discarded either way. **Bit-identical:** the unit test
`engine::ops::fused::tests::iq_fields_is_bit_identical_to_the_item719_form_over_the_oracle_rows`
keeps the item 719 body verbatim as its reference and equals it over the item 719 oracle rows —
the four lattice types × the oracle's five `d` classes (normal, subnormal, negative, maximal, a
power of two) × its 23 seeds, each a two-block row read at both block indices (920 reads, 0
differ) — and over the refusals (an unknown type, a type with no IQ reader, a block past the row,
an index that overflows, a truncated row, an infinite and a `NaN` `d`); the fields are also the
oracle's own, group by group. On the final source: 1 passed, and the fused module plus the chart
IQ2/IQ1 equality rows (`iq2_iq1_carriers_equal_the_dequant_reference`) 9 passed
[receipt: evidence/item720-hotfix/extraction/unit-test.log]. The serving path is unchanged: the
chart's `q8act_iq_row` reads `iq_fields`, and its equality rows pass. A mutation of the body
(`slopes[2 * ib + 1] = s[1]` → `s[0]`, applied to the body and, by the same `sed`, to the test's
reference copy) turns the test red on the oracle check (`left: [6710886400, 6710886400]`,
`right: [6710886400, 2415919104]`); the restore turns it green and the rebuilt binary is the one
the proof loop ran, by sha256 [receipt: evidence/item720-hotfix/gates/mutation.log].

**The regen.** `proof/regen.sh` under `MemoryMax=48G MemorySwapMax=0` (a `systemd-run --user
--scope`), alone (`pgrep aeneas` empty at the start), the whole regen under `timeout 21600`:
`regen rc=0` in 6 min 04 s, the cgroup's `memory.peak=11414061056` and `memory.max=51539607552`,
`memory.events` `oom 0 oom_kill 0`; no process died at the limit. `proof/regen.sh --check` the same
way: `extraction is fresh`, `check rc=0` in 5 min 52 s, `memory.peak=11609309184`. The audit on
both the regenerated and the fresh file: `no sorry/admit; 0 unlisted axioms`, `boundary items
admitted (229)`; `audit-extraction-test.py` rc=0
[receipt: evidence/item720-hotfix/extraction/regen-box.log]. The generated Lean now carries
`def fused.iq_fields` with its two loops (`fused.iq_fields_loop0`, `fused.iq_fields_loop0_loop0`)
[receipt: proof/ApeironWord.lean].

**A second defect the Lean build found: the lattice tables.** `lake build ApeironWord` on the
regenerated file fails on `main`'s IQ2/IQ1 lattice tables: `ApeironWord.lean:12798:0` (IQ1_S, 2048
entries), `13856:0`/`13857:2` (IQ2_S, 1024), `14464:0` (IQ2_XS, 512) — `maximum recursion depth has
been reached`, and `could not synthesize default value for parameter 'hl' using tactics` for
`Array.make n [..]`'s `by simp` length side condition; the 256-entry `IQ2_XXS` lattice elaborates,
as `aes.SBOX` (256) does. At `maxRecDepth=6000` the same three lines fail (236 s). Charon's
`--opaque` does not reach constants: with the item form and with the module form the four tables
are still emitted as `def`s [receipt: evidence/item720-hotfix/extraction/lake-build-before.log]
[receipt: evidence/item720-hotfix/extraction/regen-run2.log].
The fix is a step on the generated file: `proof/opaque-tables.py` (run by `regen.sh` after
`strip-modeled-axioms.py`, in both the regenerate and the `--check` paths) turns the four lattices
of `LEAN_OPAQUE_TABLES` into `axiom`s and exits 1 on a name with no `def`; `boundary-axioms.txt`
admits them as one family (format tables: transcribed by `tools/item719-iq-grids.py` and checked
by `iq_grids_are_the_llama_cpp_tables`). The same audit admits five SIMD-twin entries the item 719
chart code reaches and no regeneration had yet listed: the four IQ2/IQ1 `FastBlockDecoder`
`decode_step_avx2` steps and `chart.x86.dot32_ptr` (each with its scalar twin and equality test in
`engine::chart::tests`). `lake build ApeironWord` (the patched backend from `model-patches.sh`,
`LEAN_NUM_THREADS=4`): `Build completed successfully (1713 jobs)`, `Built ApeironWord (172s)`,
0 error lines [receipt: evidence/item720-hotfix/extraction/lake-build.log].

The gates on the fixed tree (box, CPU): `cargo check --workspace --all-features --locked` rc=0,
`cargo fmt --all -- --check` rc=0, `cargo clippy --workspace --all-features --all-targets --locked
-- -D warnings` rc=0, `python3 tools/check-claims.py` rc=0, `python3 tools/book-check.py` rc=0
[receipt: evidence/item720-hotfix/gates/summary-cpu.txt].

**The CI Proof job at the head** (PR 130, run 50675472759, job 156368908153): `Extraction is fresh`
success and `Extraction audit and freshness` success — the two steps that read the extraction, red on
`main` at `ef192fb0` — and `Lean bridge (Mathlib cache, then build)` failure
[receipt: evidence/item720-hotfix/extraction/ci-proof-state.txt]. The bridge step's ten errors
(`Numeric/Engine/Attn.lean:360, 373, 393, 414, 433, 536, 581`, `rewrite` failed, and
`Numeric/Engine/Sampler.lean:400, 417, 452`) are the same set, file and line, the same step already
carries on `main` at e8b6b161, c705a095 and 16c65413 with the committed extraction
[receipt: evidence/item720-hotfix/extraction/ci-proof-head.log]
[receipt: evidence/item720-hotfix/extraction/ci-bridge-errors-717.log]: theorems last adapted to the
extraction at dd9bd97e (item 676), before the later regenerations moved `attn`'s bodies. The bridge
repair is the proof lane's; this change adds and removes no bridge error. **The regenerated
extraction covers `main` at this head:** a later merge that adds carrier symbols (PR 131, the IQ3 /
IQ1_M carriers) needs the maintainer gate's regeneration again.

## 2. The kv4 parallel stall

**The symptom (the item 720 lane).** The kv4 filter with libtest's default threads hangs
intermittently on the 3060 on the `main` binary (1 of 2, 1 of 3; 0 of 7 pre-merge), each test alone
passing in about a second; in one form the process exits minutes after its summary.

**The capture** (one hold, 12 parallel runs of the `kv4` filter on the `main` binary, `nproc` 8,
default threads, alternating a plain run with one under `strace -f`; `timeout` ends a stalled run
at 90 s): 4 of 12 stall, 3 of them under strace (runs 3, 6, 8, 11)
[receipt: evidence/item720-hotfix/kv4/diag/summary.txt].
In every stall the device is idle — utilization 0 %, 15.6 W, 210 MHz, `memory.used` at its idle
floor, the figure in the snapshot — [receipt: evidence/item720-hotfix/kv4/diag/snap-run3-30s.txt]
and the harness has reported 4 of 8: the four that finished their device work and printed every
report never print their `ok` [receipt: evidence/item720-hotfix/kv4/diag/run-3.out].

**The mechanism.** libtest gives each test a thread of its own, and that thread exits when the test
returns or panics. Each kv4 device test creates a `Vk` (instance and device) on its own thread, and
the NVIDIA driver spawns its per-thread workers under the creating thread — `[vkcf] Analysis`,
`[vkrt] Analysis`, `[vkps] Update`, three per device, children of the test thread (the `clone3`
tree in the trace). At a test thread's exit the driver joins those workers under its process-wide
PI futex (one address for the whole process). The two strace-captured stalls have the same
signature: one test thread takes `FUTEX_LOCK_PI_PRIVATE` on that mutex (`= 0`), polls its device
event fd, broadcasts `FUTEX_WAKE` to its worker, then blocks in
`futex(FUTEX_WAIT_BITSET|FUTEX_CLOCK_REALTIME, val = <its own worker's tid>)` — the join — and never
returns; the other three test threads still alive block on `FUTEX_LOCK_PI_PRIVATE` for the same
mutex; the worker threads sit in plain futex waits. The `/proc` snapshot at 30 s and 60 s shows the
same threads in the same states (`rt_mutex_schedule` for the three waiters, `futex_wait_queue` for
the rest) and nothing on the device [receipt: evidence/item720-hotfix/kv4/diag/stall-threads.txt]
[receipt: evidence/item720-hotfix/kv4/diag/snap-run3-60s.txt]. The GPU never hangs; the host does.

**The attribution** (one hold, three arms of 10 parallel runs, `timeout` 60 s)
[receipt: evidence/item720-hotfix/kv4/attr/summary.txt]:

| arm | binary | runs | stalled | reads |
|---|---|---:|---:|---|
| A | `main`, the filter without the panicking `kv_seed_k4` row (`--skip`) | 10 | 3 | the early exit of that thread is not the trigger |
| B | `main`, the whole filter (control) | 10 | 1 | the stall reproduces on this head |
| C | `pre` (16c65413, before item 719), the whole filter | 10 | 3 | the stall predates item 719 |

The item 719 diff spawns no thread and holds no shared state (no `thread::`, `spawn`, `static`,
`OnceLock` or pool in its `nous/src` changes) and the kv4 tests share no file with it
(`git diff 16c65413 ef192fb0 --stat -- nous/src`). The stall is environmental — the driver's
thread-exit join under concurrent per-thread devices — and the lane's 0 of 7 was chance at this
rate (about 25 % here: 5 of 22 on `main` across the two holds before the fix).

**The fix.** The seven kv4 device tests run their bodies on ONE long-lived device thread
(`kv4_test_support::on_device_thread`): a `Vk` is created on that thread, so the driver's workers
are its children and no libtest thread owns workers to be joined at its exit; the bodies serialize
on the device, in call order. A body's panic is caught on the device thread and resumed on the
test's own thread, so the known `kv_seed_k4_writes_the_cpu_pack` row still fails by name. The
CPU-only run (a nonexistent ICD) passes 8 of 8 through the same path (the bodies `SKIP` on the
device thread) [receipt: evidence/item720-hotfix/gates/build-fix.log].

**The proof** (one hold, 20:00:31Z–20:19:31Z; `timeout` 120 s per parallel run, the default
threads, `nproc` 8) [receipt: evidence/item720-hotfix/kv4/proof/summary.txt]:

| loop | binary | runs | clean (`7 passed; 1 failed`, the known row the one failure) | stalled |
|---|---|---:|---:|---:|
| fixed | `fix` (this change) | 20 | 20 | 0 |
| pre-merge | `pre` (16c65413) | 20 | 13 | 7 |

The fixed binary's parallel run ends in 5.3–6.0 s (the bodies serialize; the pre-merge binary's
non-stalled runs take 4–5 s); the same loop on the pre-merge binary stalls 7 of 20 under the same
hold, the device and the clock.
[receipt: evidence/item720-hotfix/kv4/proof/loop-fix.summary.txt] [receipt: evidence/item720-hotfix/kv4/proof/loop-pre.summary.txt]

The per-test runs (`--exact`, `--test-threads=1`) are unchanged on both binaries: each of the eight
tests ends in 0.00–2.64 s, the seven device tests `ok` and the known row `FAILED` with the same
three code words and sixteen scale words [receipt: evidence/item720-hotfix/kv4/proof/loop-fix.summary.txt]
[receipt: evidence/item720-hotfix/kv4/proof/loop-pre.summary.txt].
The loader tests (`gpu::vulkan`, default threads) through the fixed binary: `test result: ok. 5
passed; 0 failed` in 0.25 s, rc=0 [receipt: evidence/item720-hotfix/kv4/proof/loader.out]. The gpu
lib suite through the fixed binary (default threads, under the lease): `test result: FAILED. 855
passed; 16 failed; 74 ignored` in 111.58 s, rc=101 [receipt: evidence/item720-hotfix/kv4/proof/gpulib.result.txt] —
the 16 failures are 16 names of the base list (`evidence/item717/gates/base/failing-at-head.txt`
on the PR 128 branch, a copy at `evidence/item720-hotfix/kv4/base-failing-at-head.txt`; its
seventeenth, `engine::tests::qwen25_two_columns_equal_two_single_steps`, passes here), 0 outside
it [receipt: evidence/item720-hotfix/kv4/proof/gpulib.failed.txt]; no stall in the whole suite.

## What this does not cover

- The kernel ABI, rustc and LLVM code generation, the `unsafe` container, the Vulkan driver: the
  extraction proves the bodies against the model's axioms; the stall fix changes where the test
  bodies run, not a kernel.
- The other device tests of the lib suite (41 `Vk::load()` sites outside the kv4 files) still
  create a device on their own libtest thread. The gpu lib suite's runs on this box today ended
  without a stall; the device-thread form is the precedent to copy if one does.
- The CI `Test Suite` job on `main` fails on the device/glslc classes (13 rows, none an IQ2/IQ1
  row); this change does not touch them. The CI `Proof` job's `Lean bridge` step fails on the ten
  `attn` bridge errors `main` has carried since the item 663 round-1 regenerations; this change
  does not touch them either.
