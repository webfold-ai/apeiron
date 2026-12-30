# The cost of the verification, and the queue that runs it

Bound Operately task: `orca-dispatch-task-ctx-ci-e14d5EVWw4XxQsm5FGMOy`.
Orca dispatch: `task_8f3fe64dd105` (`ctx_7ea8de48835e`).
Base: `origin/main` `54c523954`. Branch: `pi-roam/infra-ci-memory`, then
`pi-roam/infra-ci-followup`.

Pull request #163 carried the CI and vendor changes and was merged into `main`
as `541a8d6fe` while this work was in flight. Two fixes that the merge
revealed follow on the branch this note is on: the Proof job still named the
old cache variable, and the spinor test target carried lints the red library
had masked.

The lane is infrastructure: the CI/CD of the repository, the memory each
verification phase uses, and the release preconditions. Every number below was
read from a named command on a named machine. Where a claim is `measured`, the
command that produced it is in the same row.

## 1. What the queue does

`python3 tools/actions-queue.py 120` reads the Actions API for the last 120 runs
(409 jobs) and separates a job that has a runner from a job that is still
waiting for one. Measured on 2026-12-30, GitHub-hosted runners only: the
repository has no self-hosted runner.

| quantity | value |
|---|---|
| jobs inspected | 409 |
| wait for a runner | median 211 s, p90 4641 s, max 7326 s |
| job duration | median 19 s, max 5274 s, 1676.9 runner-minutes in total |
| runs that never concluded | 88 queued, 18 in progress, 92 cancelled |

The cost is concentrated in two jobs. The Proof job has a median duration of
2204 s and a maximum of 5274 s; the Test Suite has a median of 1254 s. Every
other job is under a minute. A run therefore occupies a runner for about
fourteen minutes, and the burst of four merges that produced the release
candidate queued five complete runs inside ninety seconds:

```text
52814805309 CI main queued   created 2026-12-30T18:37:35Z
52814775142 CI main queued   created 2026-12-30T18:37:25Z
52814726378 CI main queued   created 2026-12-30T18:37:08Z
52814669411 CI main queued   created 2026-12-30T18:36:49Z
```

The CI workflow has never concluded `success`. Over all 895 runs on the
repository: 400 failures, 17 cancellations, 14 queued, 3 in progress, 0
successes. The per-job outcome over the last 200 CI runs:

| job | success | failure | cancelled | queued | in progress |
|---|---:|---:|---:|---:|---:|
| Format Check | 75 | 0 | 9 | 13 | 0 |
| Claims and citations | 77 | 0 | 7 | 13 | 0 |
| Tree structure | 75 | 0 | 9 | 13 | 0 |
| Clippy Linter | 73 | 4 | 6 | 5 | 0 |
| Locked Nix and Crane inputs | 0 | 1 | 3 | 9 | 0 |
| Focused arithmetic | 1 | 0 | 5 | 11 | 0 |
| Test Suite | 0 | 71 | 10 | 5 | 2 |
| Proof (extraction + Lean) | 0 | 71 | 10 | 3 | 4 |

`main` is not protected by a branch rule, so no check is required and none was
disabled to reach these results.

## 2. Why the queue holds runs that would not pass

Two jobs are red for reasons that have nothing to do with the runner.

**The vendor job fails before it does anything.** It installed Nix from the
distribution package and started `nix-daemon.socket`:

```text
Failed to start nix-daemon.socket: Unit nix-daemon.socket not found.
##[error]Process completed with exit code 5.
```

The package ships no such unit. The job therefore fails, and because Clippy,
the Test Suite and the Proof job all declare `needs: vendor`, they are skipped
with it. The cache it was meant to produce does not exist: the repository holds
19 caches, of which 14 are `Linux-cargo-clippy-*`, 2 are `Linux-aeneas-*` and 3
are `Linux-X64-*` (the focused tool cache). There is no `cargo-test` cache, no
Mathlib cache and no crate-source cache, because the job that writes them has
never completed.

The closure it was fetching is small: the workspace lockfile holds 32
packages and the extraction crate's lockfile holds one. The Nix path fetched a
nixpkgs tarball and evaluated it to vendor twenty-five crates.

**The Test Suite and the Proof job are red on the content, not the
infrastructure.** The Test Suite fails nine shader-freshness gates
(`*.spv is stale: re-run glslc`) and one device gate
(`vulkan: "vkCreateInstance failed (no ICD?)"`). The Proof job fails
`proof/regen.sh --check` with `stale: ApeironWord.lean does not match
regeneration from current source`, and the diff it prints is the source-span
line numbers of `nous/src/gpu/nn/mod.rs` moving from 872 to 879. The device
gate is red by design: commit `de01e8831` rejects a skipped device test, so a
runner without a Vulkan device cannot pass it.

## 3. What each phase costs

The Proof job runs every phase in its own cgroup, under the budget
`tools/ci-memory.sh` sets, and reports the peak in the job summary. Three runs
of the extraction phase, all GitHub-hosted `ubuntu-24.04`:

| run | wall | cgroup peak | swap peak | reclaim events | exit |
|---|---:|---:|---:|---:|---:|
| 52799134074 | 693 s | 6443487232 B | 8460271616 B | 125913 | 1 |
| 52799210100 | 3022 s | 6443499520 B | 9492865024 B | 192258 | 1 |
| 52831536127 | 611 s | 6442975232 B | 2111062016 B | 4090 | 1 |

The resident peak sits exactly on the reclaim threshold in all three runs, so
the phase spends its whole run in the reclaim path. The swap peak and the
wall differ by 4.4x and 5x between runs while the footprint does not: the
phase is swap-bound, not CPU-bound, and a busy host makes it swap more. The
13.7 GB peak the route cost records in `proof/README.md` is the same total,
split between resident memory and swap. The runner cannot give the phase that
resident memory: the recorded run `28932ecf` died with "lost communication
with the server" when the extraction starved the runner agent, so the 8 GiB
cap with swap is the boundary that keeps the phase running at all.

The other phases of the same run are cheap beside it: the OCaml closure
peaked at 1209913344 B with no swap, and the Mathlib resolution at
6444572672 B with no swap.

## 4. What changed

**The vendor job no longer needs Nix.** `tools/cloud-proof/vendor` now builds
the cache with `cargo vendor --locked --versioned-dirs`. Cargo checks every
crate against the checksum in the lockfile, so the vendored tree is pinned
exactly as the build that reads it. `tools/cloud-proof/vendor.nix` is gone. On
the pull request the job passed in 17 s; the Nix path it replaced failed, and
its median over the last 120 runs was 991 s.

**The caches are published even when the job is red.** The Clippy and Test
Suite jobs restore the Cargo target cache explicitly and save it in a separate
step that runs `if: always()`. A failing run still compiled the workspace, and
the next run reuses those artefacts instead of rebuilding the dependency tree
from the registry. Before this change the Test Suite cache never existed,
because the job that writes it never succeeded.

Measured on the repository's cache list, before and after:

| cache | before | after | size |
|---|---|---|---:|
| `Linux-cargo-test-*` | absent | 1 | 271013161 B |
| `mathlib-v1-*` | absent | 1 | 423647577 B |
| `vendor-v2-*` | absent | 3 | 2897035 B |
| `Linux-cargo-clippy-*` | 14 | 18 | 93587069 B |
| `Linux-aeneas-*` | 2 | 2 | 1010122764 B |
| `Linux-X64-focus-*` | 3 | 4 | 346491613 B |

The crate-source cache is 2.7 MiB: the twenty-five crates the Nix path
fetched a nixpkgs tarball to vendor.

**The cache keys name the lockfile that the job actually reads.** The Clippy
and Test Suite jobs build the root workspace, so their key hashes
`Cargo.lock`. The old key hashed `**/Cargo.lock`, which included the lockfile
of `nous/serve`, `nous/fuzz` and `verification/semijoin`: a change to any of
them invalidated the cache of a job that never reads them.

**The Mathlib archives are fetched before the extraction gate.** The proof job
failed at the extraction check before it ever reached the Mathlib steps, so the
Mathlib cache could not populate. The archives are now resolved and published
first, and the extraction and the corpus run after them.

**Every stage is bounded and independently executable.** `tools/ci-memory.sh`
now takes its three limits from the environment, so a phase that needs a
different budget states it. The vendor, the focused and the Mathlib phases
run under the same wrapper as the rest. The workflow takes a `stage` input
(`all`, `focused`, `extraction`, `corpus`), so one bounded stage can be run
and read on its own instead of waiting for the whole pipeline.

**A burst of merges costs one verification.** The workflow's concurrency
group is `ci-${{ github.event.pull_request.number || github.ref }}`. A push to
main shares one group with the pushes before it, so GitHub keeps the in-flight
run and cancels the queued duplicates. The in-flight main verification is
never cancelled.

**The release preconditions are checked, read-only.** `tools/release-check.py`
reads the manifest, the workspace lockfile, the changelog and the remote tag,
and writes nothing. `python3 tools/release-check.py` on `main` at `54c523954`:

```text
declared version: 0.5.1
lockfile apeiron: 0.5.1
changelog sections: 0.5.1, 0.5.0, 0.4.2, 0.4.1
tag v0.5.1: 54c523954aca9ba4a12109c8186f6343472c39f7
```

**The path that runs outside Actions is covered by Actions.**
`tools/cloud-proof/test` runs the orchestration controls of the box and OCI
worker path: a stale cache, a modified binary and a failed extraction are each
refused there too. It is now a step of the focused job, so correctness does
not depend on GitHub Actions being available.

## 5. The contributor gate, on the build host

The build host `10.0.63.10` (8 cores), the pinned toolchain
`nightly-2026-04-14`, the tree copied to `/root/apeiron-ci`, the memory
sampler summing the resident set of the whole process tree every 200 ms:

| phase | command | peak resident set | wall | exit |
|---|---|---:|---:|---:|
| format | `cargo fmt --all -- --check` | 206905344 B | 3.9 s | 0 |
| linter | `cargo clippy --workspace --all-features --all-targets --locked -- -D warnings` | 756334592 B | 73 s | 1 |
| tests | `cargo test --workspace --all-features --locked` | 21642956800 B | 3569.8 s | 101 |

The linter row is the pull request run; the format and test rows are the build
host. The test phase peaks at 20.15 GiB in one `nous` test binary, on a host
with room for it. The CI caps the same phase at 8 GiB of resident memory with
12 GiB of swap, so there the suite runs under heavy reclaim: 915 passed, 10
failed and 74 ignored in 997 s on the hosted runner, against 914 passed, 22
failed and 78 ignored in 3199 s on the build host. The extra twelve failures
on the host are the device gates: the host has a software Vulkan ICD, so they
execute and fail, where the hosted runner has no ICD and skips them.

The linter is red on `main`: eleven lints, all in
`nous/src/numeric/register/spinor.rs`, the file the spinor register landed in
with pull request #43. They are an `allow` attribute without a reason, two
functions with more than four single-character bindings, three functions
without an `# Errors` section, a documentation line with four unbacked
identifiers and a function without a `# Panics` section. The same commit
carries their fix.

With the library green, the test target is checked and six more lints appear
in `nous/tests/spinor.rs`: three precision-loss casts, one function with more
than four single-character bindings and two strict float comparisons. The
casts are exact below 2^53 and the two comparisons become bit comparisons.
The follow-up branch carries that fix.

The linter phase is cheap in memory: on the pull request run its cgroup peak
was 756334592 B with no swap and no reclaim event.

The vendor cache, on the same host, with the script the CI runs:

```text
tools/cloud-proof/vendor Cargo.toml          exit 0
tools/cloud-proof/vendor                     exit 0
tools/cloud-proof/vendor Cargo.toml cargo check --locked --offline --workspace --lib
                                              exit 0, 10.96 s
```

The last line is the consumer path: the workspace builds offline from the
vendored tree, so the cache the producer writes is the cache the other jobs
read.

The host was left as it was found: the toolchain this lane installed and the
tree it copied are removed, and the host reports 8787 MiB free against the
8000 MiB floor.

## 6. What only a human can do

- Sign the commits with a `Signed-off-by:` trailer for their author. The DCO
  check fails every agent commit by design; only a human may provide the legal
  sign-off. The DCO workflow reports 227 successes and 122 failures, all of
  them from unsigned commits.
- Review and merge the pull request. This worker opened it as a draft and
  will not merge it.
- Publish the package to the authorized registry and confirm that a consumer
  resolves `0.5.1`.
- Run the device tests on an authorized physical Vulkan runner and record the
  device identity. Nine shader gates and one device gate cannot be answered by
  a hosted runner without a GPU.
- Regenerate `proof/ApeironWord.lean` and re-elaborate the corpus. The
  extraction is stale against the current source; the diff is the moved source
  spans, not a changed body. The regeneration needs the pinned Aeneas and
  Charon, which this worker does not have.
