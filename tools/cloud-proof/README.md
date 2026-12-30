# Apeiron cloud proof worker

## Small Linux agents

Run `proof/join/check.sh --install` on Linux x86-64 with Bash, GNU tar, xz,
gzip, zstd, curl, coreutils, findutils and flock. Then run `proof/join/check.sh`
offline in any checkout with the same pins. The install downloads four release
archives sequentially, checks each SHA-256 before extraction and publishes the
cache by rename under an exclusive lock. No root, rustup, elan or Docker required.

```sh
tools/cloud-proof/focus check
tools/cloud-proof/focus exec lean --version
tools/cloud-proof/focus numeric
```

The cache takes approximately 1.06 GiB installed. Set `APEIRON_FOCUS_CACHE` to
an absolute path on a persistent volume. For disconnected installation, set
`APEIRON_FOCUS_ARCHIVES` to the directory holding the four original archives
named in `focus`. Cache hits recheck the installed manifest. Only restore from
a trusted builder because a local manifest cannot authenticate its own origin.

The compact rustc sysroot carries metadata for extraction. Keep the normal Cargo
toolchain for building Rust binaries. The Lean subset carries Init and its runtime.
The [join check](../../proof/join/README.md) verifies two arithmetic contracts
under a native interpretation. It does not load Mathlib, Lake or the full backend.

The numeric check runs Charon once on three production modules, then compares the
default Aeneas output with a translation using `OCAMLRUNPARAM=o=40`. This lowers
the OCaml heap space overhead target and can increase collection time. External
definitions can still trigger translator warnings. Byte equality checks translation
consistency only. The full job retains the extraction audit and corpus build.

## Full verification

Use a connected Linux x86-64 builder once per toolchain change. Run each job in a
fresh writable checkout on a disposable worker. Budget 24 GiB RAM and 80 GiB free
disk as starting estimates. The [measured extraction](../../proof/README.md#route-cost-measured)
peaks at 13.7 GB and fails under a 12 GB cap. A cached compiler does not reduce that peak.

## OCI worker

From the repository root, with BuildKit and a checkout writable by UID 1000, run

```sh
image=apeiron-proof:$(tools/cloud-proof/run key)
docker build --platform linux/amd64 -f tools/cloud-proof/Dockerfile -t "$image" .
docker run --rm --network none -v "$PWD:/work" "$image" tools/cloud-proof/run check
docker run --rm --network none --memory=8g --memory-swap=20g -v "$PWD:/work" "$image"
```

The full command allows 8 GiB of RAM plus up to 12 GiB of swap, matching the
CI limits. The host needs actual swap space. The cap can still terminate the
job if the working set exceeds available resources.

Pass the resulting immutable image digest to each agent through the private OCI
registry or a VM snapshot. Only promote a build after the disconnected run passes.
The key selects proof inputs. The image digest also captures the OS, Cargo workspace
dependencies and builder changes. Rebuild on Dockerfile or workspace lock changes.
Use the Dockerfile-specific ignore file with BuildKit. Keep credentials out of the
build context and never let a job publish its own cache to trusted workers.

The separate workspace stage fetches Linux dependencies from Cargo.lock. Run
`cargo check --locked --offline --workspace --lib` in the container for a Rust-only
check. Other Webfold repositories can reuse the Rust base with their own manifests
and lockfiles. They need their own proof cache if their proof inputs differ.

## VM without Docker

Install rustup with a default Rust toolchain, elan, and the system packages listed
in the Dockerfile plus git, curl, make, GCC, G++, tar and gzip. Use a dedicated
non-root account. Keep its Cargo, rustup, elan and proof caches together in the VM
snapshot at their original absolute paths. Use a clean builder checkout.

```sh
export APEIRON_PROOF_CACHE="$HOME/.cache/apeiron/proof"
tools/cloud-proof/run prepare
cargo fetch --locked --target x86_64-unknown-linux-gnu
tools/cloud-proof/run check
# In a fresh checkout on a clone of the snapshot
tools/cloud-proof/run verify
```

The container build disables opam sandboxing inside its isolated build stage.
Native preparation keeps the sandbox. Use `tools/cloud-proof/run doctor` to inspect
disk, memory, installed commands and cache location. A runtime image omits the
OCaml switch and can pass `check` without being a builder.

## What passes

- `prepare` installs Charon's nightly components and the package's Lean version,
  imports the opam export, runs the repository bootstrap, and warms Cargo, Miri
  and the corpus Lake package cache. Interrupted builds without a ready marker
  cannot run verification. Retry from a fresh checkout.
- `check` validates the three translator binaries against the repository identity
  checker and version checks, then probes the pinned Rust, Miri, Lean and Lake.
  The receipt checks consistency. It cannot authenticate a malicious publisher.
- `verify` checks the cache, stages private copies, applies the Lean model patch,
  then requires both `proof/regen.sh --check` and `cd proof/corpus && lake build`.
  A stale extraction fails. No generated source is automatically accepted.
  The corpus default target covers its declared roots. A new index needs its own
  linked refinement and inclusion in the build. Native Windows tests run separately.
- `tools/cloud-proof/test` tests orchestration with stand-ins, including refusal of
  a stale cache, modified binary, conflicting package directory and failed extraction.

## Consumer repositories

Set `APEIRON_HOME` to the absolute path of this checkout. From a different
repository's directory containing `lean-toolchain`, run

```sh
"$APEIRON_HOME/tools/cloud-proof/core" --install lean --version
"$APEIRON_HOME/tools/cloud-proof/core" lean -j1 Model.lean
```

The launcher preserves the caller's directory and selects the exact Init
runtime. The 4.30.0-rc2 runtime is independent of the 4.31.0 release tools.
Use the following commands from the respective consumer roots when their
adapters are present. Append `--install` on first use.

| Consumer | Command | Scope |
| --- | --- | --- |
| omnigenous | `proof/check-core.sh` | Quorum, serving and vendored core models |
| modelfold | `proof/check-core.sh` | FoldExact, GramExact and WorkModel |
| difffold | `proof/compact.sh` | Plain Lean models and comparisons with committed translations |
| wirefold, iotadb | `proofs/compact.sh` | Rust runner with standalone Charon extraction and generated file comparison |

Keep the normal Lake, Mathlib, axiom and receipt gates for full checks. A matching
Lean version alone does not select a translator. Caretaker fleet-lease, Telos
and h5i have their own translator or backend revisions. Linkfold depends on
Song, and NanoFold's example pins Lean 4.15. A Cargo dependency on Apeiron
alone does not warrant installing proof tools or changing the dependency pin.

### Full CI run

`tools/cloud-proof/corpus --list` enumerates the canonical library, the extraction
package and the libraries declared in the bridge Lake file. CI runs each
separately with one Lean thread after the pinned bootstrap, checked regeneration
and Mathlib download. Each library gets a fresh cgroup. A failed target keeps
the job red even if later targets succeed. The Actions summary reports peak
resident cgroup memory (including charged page cache), swap peak when supported,
OOM kills, elapsed time and status. The 6 GiB reclaim threshold, 8 GiB hard RAM
limit and 12 GiB swap ceiling are budgets. The host must provide swap.

Set `APEIRON_VENDOR_CACHE` to an absolute writable directory and run
`tools/cloud-proof/vendor` to populate a portable, locked crate cache. A warm
run needs only Cargo. The cache holds the unpacked sources of every crate in
the lockfile; Cargo checks each against the checksum in that lockfile, so the
vendored tree is pinned exactly as the build that reads it. Use
`tools/cloud-proof/vendor Cargo.toml` for the root workspace. CI saves both
source sets in one job and validates them offline before Clippy, tests and
extraction. The normal Cargo target cache remains separate. On a miss in a
consumer job, Cargo fetches the locked inputs directly and emits a warning.
Failure of the cache producer still fails CI. Translator and Mathlib caches are
saved before the proof checks so an unrelated theorem failure retains the
completed setup.
The pinned Charon compiler still runs the extraction. Mathlib archives
and the pinned patched translator build have separate cache keys.
