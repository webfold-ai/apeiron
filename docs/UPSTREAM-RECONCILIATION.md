# Upstream reconciliation: `webfold-ai/apeiron` against `sanguinehost/apeiron`

Read on 2026-12-30 (UTC) from the reading host (git 2.51.0). The two heads read were
`webfold-ai/apeiron` `main` at `54c523954aca9ba4a12109c8186f6343472c39f7` and
`sanguinehost/apeiron` `main` at `0e2c61934fbc51a717e2a4faae828d19eacee75e`.

This is a reconciliation record, not a release note. It states the merge base, classifies every
divergence, and gives the reason for accepting or rejecting each substantive change. The
downstream consumer audit (section 9) is part of the same lane, because a divergence that
changes the public surface is only a risk once a consumer names that surface.

## How to read this page

- **measured** — a named command ran on the reading host and its output was read here. Every
  number in sections 1-6, 9 and 10.1 comes from such a command; the commands are listed in
  section 11.
- **model** — a mapping or a design assumption. True as a mapping, not evidence of correctness.
- **tested** — a named test ran the path and its boundary cases. Nothing in this document is
  graded `tested`: no Rust build ran, for the reason in section 10.
- **proved** — a Lean kernel check passes for a named theorem. Nothing in this document is graded
  `proved`: no Lean build ran, for the reason in section 10.

The house evidence grades are defined in `AGENTS.md`. A pull request is not a merge, a green
merge is not a green gate, and a sync is not a port: this document records which of those the
evidence supports.

## 1. The facts

| fact | value | grade |
|---|---|---|
| `webfold-ai/apeiron` `main` head | `54c523954aca9ba4a12109c8186f6343472c39f7` (2026-12-30T18:37:32Z) | measured |
| `sanguinehost/apeiron` `main` head | `0e2c61934fbc51a717e2a4faae828d19eacee75e` (2026-12-25T14:23:14Z) | measured |
| merge base | `17ce51e9e1bad2f2698c8393b3e178391f7fc38f` (2026-10-05, "MAP-HASH-CONSTANT: home mixes by fxhash SEED64; batch install") | measured |
| commits ahead of the merge base | `webfold-ai` 1524, `sanguinehost` 970 | measured |
| version declared in `Cargo.toml` | `webfold-ai` 0.5.1, `sanguinehost` 0.1.0 | measured |
| upstream commits whose patch is already in `main` | 946 of 969 | measured |
| upstream commits whose patch is **not** in `main` | 23 | measured |
| files differing between the two heads | 3120 (11147 insertions, 514989 deletions, reading `webfold-ai` to `sanguinehost`) | measured |
| of those, files changed on both sides since the merge base | 215 | measured |
| of those, files only the upstream side changed | 4 | measured |
| the four brief pull requests | #73, #106, #43, #149 — all `MERGED` into `webfold-ai/apeiron` `main` | measured |
| the brief's "last verified merge" | `54c523954aca9ba4a12109c8186f6343472c39f7` — still the live `main` head | measured |

The brief's section 1 facts hold against live GitHub. `main` has not advanced past the commit the
brief names. The four pull requests carry these merge commits: #73 `e6b510145a40`, #106
`6c0ea93af425`, #43 `b22402e18cc4`, #149 `54c523954aca`. A successful merge establishes that the
merge happened; it does not establish that the gates ran, and this document does not claim that
they did.

## 2. Method

1. Fetch both remotes into one clone, so both histories are present in one object store.
2. `git merge-base` for the common ancestor; `git rev-list --left-right --count` for the distance.
3. `git cherry origin/main sanguine/main` for every upstream commit: git compares patch ids, so a
   commit marked `-` has an equivalent patch somewhere in `main` and a commit marked `+` does
   not. This is the level that matters for "is the work already here", and it is independent of
   commit ids, which differ across the two repositories for the same work.
4. File-level three-way classification against the merge base: for each of the 3120 differing
   files, `git diff <base> <head>` on each side, to separate "only the upstream side moved this"
   from "both sides moved this".
5. Line-level presence check for the upstream commits after the last sync point: every added line
   of those commits was searched for in `main`'s version of the same file.
6. For the consumers: the manifests and lockfiles were read from the GitHub API, and the public
   API surface was compared by extracting the `pub` items of each consumed module at the pinned
   tag and at `main`.

## 3. The two lineages

The merge base is `17ce51e9e`. On 2026-10-10 the upstream side was cut into a public form
(commit `4f4c6db37`, "rename: the language is Iota throughout; the cut drops pointers to stripped
notes"): the internal tree's documents, receipts and host-specific tooling were stripped, and the
continuing history was replayed with new commit ids. That is why the two repositories share
content without sharing commit ids, and why the merge base is older than either side's history
suggests.

The fork took the upstream state of 2026-12-17 through the sync merge `eb7afe4bf` (2026-12-19,
recorded in `proof/README.md` as the item-663 sync) and then continued on its own: the item-663
rounds 0 and 1,
the IQ4 carriers, the cooperative-matrix GEMM, the GPU verification fixes, the spinor register and
the ParaTTT work, and the 0.5.1 release.

After the sync point the upstream side has exactly four commits:

| upstream commit | subject | date |
|---|---|---|
| `10570da0a` | platform: build and run workspace on Windows | 2026-12-25 |
| `e25a1431b` | AGENTS: drop the fixed model goal and host-specific workflow | 2026-12-25 |
| `e324f1523` | cleanup: retire old receipts and refocus workspace docs | 2026-12-25 |
| `0e2c61934` | tests: make default suite portable and practical on Windows | 2026-12-26 |

Everything upstream did before the sync point is already in `main`, either directly or through
the sync. The reconciliation below is therefore about four commits, four upstream-only files, and
the 215 files both sides moved.

## 4. Divergence by category

| category | direction | what the difference is | disposition |
|---|---|---|---|
| correctness fixes | upstream → `main` | none outstanding. Upstream's post-sync commits carry no correctness fix; the map-face identity work, the constant-time crypto masks and the Ed25519 canonical-form rejection are already in `main` and absent upstream | keep `main` |
| mathematical developments | upstream → `main` | the `x = B/U` ontology migration: upstream rewrote 42 corpus modules to the second-order principal part and renamed `Bulk/UniversalEquation.lean` to `Bulk/PrincipalForm.lean` (`0ee36b1cb`, `6d502f129`). `main` carries the old vocabulary in three restored modules and in no other file | defer to the maintainer gate (section 8) |
| formal proofs | `main` → upstream | `main` holds the `Map/Executed*` refinement set, the semi-join laws (`proof/corpus/Count/SemiJoin.lean`, PR #151), the Q32.32 glue laws and the int4 carrier arms; upstream holds none of these | keep `main` |
| extraction and translator updates | `main` → upstream | `main` identifies the translator by version (`proof/translator-version.sh`, `proof/patches/PINS`), upstream by digest (`proof/tool-identity.py check`). `main`'s `proof/regen.sh` carries the IQ lattice opaque-table family, the int4 roots and the `attn.kv_bits` boundary; upstream's carries none of the three | keep `main`; reject upstream's digest form (the owner's recorded answer on the tool-identity question is version-based) |
| GPU optimisations | `main` → upstream | the cooperative-matrix GEMM, the IQ4_XS/IQ4_NL as-stored carriers, the cross-layer KV pool and the device-side subgroup queries are `main`'s work; upstream's GPU tree is at the pre-sync state | keep `main` |
| performance improvements | both | upstream's post-sync commits lower a test default (`HASHTRINITY_POOL_STRESS_ITERS` 400000 → 40000) and mark three slow RSA keygen tests `#[ignore]`; `main` keeps the stricter default and the tests running | reject upstream's change: it reduces default coverage to shorten a suite |
| memory reductions | `main` → upstream | `main`'s CI is the memory-bounded pipeline (the Crane vendor job, `tools/ci-memory.sh`, the runner swap headroom, the `focused-proof` job); upstream's CI is the earlier, unbounded one | keep `main` |
| CI infrastructure | `main` → upstream | as above, plus upstream's `dependabot.yml`, which `main` retired on purpose (commit `c2bcdfd33`, "retire dependabot - caretaker owns dependency updates") | keep `main` |
| public API and compatibility | `main` → upstream | `main` keeps `map::hashtrinity` public and exports `FoldKey`; upstream makes the module private and drops `FoldKey` from the `freq` re-export. Upstream's public cut is therefore **not** consumable by the house graph (section 9.2) | keep `main` |

## 5. The 23 upstream commits not in `main`

Grouped by what they carry. The research block (18 commits) is upstream's count/softmax research
line (`examples/token_bank`, `nous/src/token_kn.rs`, `nous/src/session.rs`, `nous/src/phase.rs`,
`nous/src/doc_cache.rs`, `nous/src/class_read.rs`, `proof/corpus/Count/{CountState,TokenKn}.lean`).
That content **is** in `main`: `examples/token_bank/` is byte-identical between the two heads, and
the five `nous/src` modules are byte-identical apart from two doc-comment edits in
`nous/src/token_kn.rs` that cite a receipt path the public cut does not carry. The patch ids
differ because the sync resolved them, not because the work is missing.

| upstream commit | subject | disposition | reason |
|---|---|---|---|
| `b24288ad8`, `172984a2c`, `63f9e50db`, `4c993bfd5`, `2e326f597`, `bc26ada3a`, `7406329e3`, `8d737ec1b`, `a00607298`, `78c20a283`, `b05ec2a6a`, `0fccd5abf`, `f8a162697`, `473183c41`, `52c2f91bf`, `5d8ffd84f`, `525a79356`, `abe81d46c` | the count/softmax research line, and its `proof/corpus/Count` modules | accept, nothing to do | the content is already in `main`; the difference is commit identity and two doc comments |
| `e4b485dfc` | proof: regenerate the extraction and publish the host receipts | reject the form, keep the intent | the commit's `proof/regen.sh` and `proof/bootstrap.sh` changes move the tool identity from version-based to digest-based, which `main` already replaced on the owner's answer; the regenerated `proof/ApeironWord.lean` is generated from `main`'s own sources and cannot be taken from the other repository |
| `10570da0a` | platform: build and run workspace on Windows | already ported, keep `main`'s form | `main` carries the Windows support through PR #152 with deliberate differences: the entropy path stays fallible (`src/os_rand.rs` returns `io::Result` and has its own tests) where upstream's panics on a provider error, and the `os_rand` gate covers `hashtrinity` **or** `table` where upstream's covers `hashtrinity` only |
| `0e2c61934` | tests: make default suite portable and practical on Windows | already ported, keep `main`'s form | the portable-test edits are in `main`; the two that are not are the ones that reduce coverage (the RSA keygen tests marked `#[ignore]`) and the pool-stress default lowered from 400000 to 40000 iterations |
| `e25a1431b` | AGENTS: drop the fixed model goal and host-specific workflow | reject | `AGENTS.md` is the fork's contributor contract; upstream's rewrite drops the fork's goals and workflow. It also carries a host-specific path layout this repository does not use |
| `e324f1523` | cleanup: retire old receipts and refocus workspace docs | reject in part, accept the receipts part | the receipts it deletes are upstream's own (the upstream tree carries no `bench/`, `evidence/`, `docs/`, `verification/`, `mlperf/` or `demo/` tree at all); the source deletions it makes would remove modules this fork still uses: `src/map/hashtrinity/{dense,link,reduce,join_kernel}.rs` are referenced by `main`'s `src/map/hashtrinity/mod.rs` and `src/map/hashtrinity/freq.rs`, `src/attn_cut.rs` and `src/kepler.rs` are this fork's experiment faces named in its `Cargo.toml` features, and `tests/ed25519_rfc8032.rs` and `tests/ht_seeded.rs` are live tests |

## 6. The four files only the upstream side changed

| file | what upstream did | disposition |
|---|---|---|
| `.github/dependabot.yml` | added a weekly updater for GitHub Actions and Cargo | reject: `main` retired dependabot deliberately on 2026-12-19 because the caretaker owns dependency updates |
| `proof/corpus/Substrate/Algebra/Bulk/UniversalEquation.lean` | deleted (renamed to `PrincipalForm.lean` and rewritten) | defer to the gate with the rest of the ontology sweep (section 8) |
| `proof/corpus/Substrate/Algebra/Trinity/BeingMonism.lean` | deleted | defer to the gate with the rest of the ontology sweep |
| `proof/corpus/Substrate/Algebra/Trinity/NonBeing.lean` | deleted | defer to the gate with the rest of the ontology sweep |

The three corpus modules are the only files in the whole tree that still name the removed
ontology: `git grep -l "B/U" main -- proof/corpus` returns exactly these three, and the same
search on the upstream tree returns nothing. `main`'s own `proof/corpus/Substrate/Algebra/NullCell/Flow.lean`
already calls `BeingMonism` retired, and `proof/README.md` records the three modules as restored
byte for byte after the item-663 sync. Nothing imports them, and `proof/corpus/lakefile.lean`
lists its roots explicitly with no glob, so they are on no build path.

## 7. What `main` has that the upstream side lacks

This is the other half of the reconciliation, and it is the larger half. Read at the two heads,
`main` is ahead in:

- **the map face**: the secret-keyed fold (`FoldKey`, `Table::with_random_seed`), the exact key
  comparison in `Table` equality, the reserved-coordinate refusal for `CoordMap`, and the
  `unsafe` `KeyStore` slot contract with its invariant stated at each access. Upstream's map
  face is the pre-contract version.
- **crypto**: the constant-time masked selects (seven `black_box` sites) and the two boundary
  axioms they force (`core.hint.black_box`, `core.num.U64.wrapping_neg`). Upstream's
  `src/map/hashtrinity/crypto.rs` has no `black_box` at all and is 708 lines shorter.
- **the proof tooling**: version-based translator identity, the IQ lattice opaque-table family
  (`proof/opaque-tables.py`, `LEAN_OPAQUE_TABLES`), the int4 extraction roots, the
  `attn.kv_bits` boundary, and the `Map/Executed*` refinement set.
- **CI**: the Crane vendor job, `tools/ci-memory.sh`, the runner swap headroom, the
  `focused-proof` job, the corpus enumeration and translator-identity controls.
- **the GPU and the engine**: the cooperative-matrix GEMM, the IQ4 carriers, the cross-layer KV
  pool, the device-side subgroup queries, the ParaTTT mixer and the spinor register.
- **release**: version 0.5.1, the changelog, the private-registry publish rule.

## 8. Import candidates

No import in this reconciliation is safe to land without the maintainer gate. That is a
conclusion, not a gap: each candidate is listed with the gate it needs.

| candidate | benefit | why it is not landed here | gate |
|---|---|---|---|
| the upstream `x = B/U` ontology sweep (42 corpus modules, the `UniversalEquation` → `PrincipalForm` rename, the `Substrate/adapted.sha256` and `Substrate/vendor.sha256` manifests, the `AxiomAudit` registrations) | the corpus stops naming a removed ontology; the upstream mathematics is the newer one | a change under `proof/`; the sweep re-expresses theorems and renames a module, so the axiom audit and the corpus build must both re-run | `proof/bootstrap.sh --jobs 1 --step-timeout 3000`, `proof/regen.sh --check`, `cd proof/corpus && lake build`, `python3 proof/audit-extraction.py proof/ApeironWord.lean proof/boundary-axioms.txt` |
| deleting the three retired corpus modules on their own | the tree stops carrying files nothing imports | deleting them without the sweep drops theorems the fork restored on purpose; the README sentence that records the restoration must change with them | as above |
| upstream's `proof/corpus/Count/FreqInsert.lean` case analysis (`split at hself1` → `by_cases` on `i1 >= i3`) | the proof names the guard it splits on instead of splitting the hypothesis | a change under `proof/`, and the change is robustness rather than a correctness fix: `main`'s form compiles | `cd proof/corpus && lake build` (the corpus build) |
| upstream's `holds_value_at` / `contains_value` value scan | a coordinate-only value lookup on the map face | `main` removed this API deliberately on 2026-11-07 ("remove the coordinate-only value scan that PartialEq no longer uses"); re-importing it would restore dead code | none — reject |
| upstream's `src/os_rand.rs` (panic on provider error) | none over `main` | `main`'s version is fallible, tested, and returns the error to the caller; upstream's panics. The house rule is that a partial operation states its domain | none — reject |
| upstream's `proof/regen.sh`, `proof/bootstrap.sh`, `proof/boundary-axioms.txt` | none over `main` | these are `main`'s later adaptations of the same upstream work (version-based identity, the lattice family, the int4 roots, the crypto boundary axioms). Taking the upstream form would walk `main` backwards | none — reject |
| upstream's `.github/dependabot.yml` | automated dependency updates | `main` retired dependabot on purpose | none — reject |
| upstream's `.github/workflows/release-on-main.yml` | an automated release | `main` has no release-on-push workflow: the release tag and the registry publication are an owner action, not a CI side effect | none — reject |
| upstream's `AGENTS.md` | none over `main` | it is the upstream repository's contributor contract, written for the upstream tree's layout and goals | none — reject |

## 9. Consumer audit

### 9.1 The pins

Every house consumer of `apeiron` pins the same tag, and every lockfile resolves the same commit.

| consumer | manifest pin | resolved in its lockfile | one `apeiron` SourceId |
|---|---|---|---|
| `webfold-ai/wirefold` | `tag = "v0.2.0"` | `e98d525f3cbe10f8a2a93bf21af235bfc750235e` | yes |
| `webfold-ai/iotadb` | `tag = "v0.2.0"` | `e98d525f3cbe10f8a2a93bf21af235bfc750235e` | yes |
| `webfold-ai/superdocuments` | `tag = "v0.2.0"` | `e98d525f3cbe10f8a2a93bf21af235bfc750235e` | yes |
| `webfold-ai/webfold` | `tag = "v0.2.0"` | `e98d525f3cbe10f8a2a93bf21af235bfc750235e` | yes |
| `webfold-ai/webfold-saas-api` | `tag = "v0.2.0"` | `e98d525f3cbe10f8a2a93bf21af235bfc750235e` | yes |
| `webfold-ai/transport` | `tag = "v0.2.0"` (twice: the package and the workspace table) | `e98d525f3cbe10f8a2a93bf21af235bfc750235e` **and** `1c3d4a1da565cde409f6f3cb343086aa6853eb9c` | **no — two** |
| `webfold-ai/webfold` (`tests/apeiron-resonance`) | `branch = "main"` (a floating branch) | no lockfile in the tree | not pinned at all |

`webfold-ai/webfold`'s `build.rs` counts the resolved `apeiron` packages and prints
`FAIL — n apeiron SourceIds in the resolved dependency graph (want 1)` when the graph carries
more than one. `webfold-ai/transport`'s `Cargo.toml` states the same rule: "One apeiron for every
crate in the graph: `apeiron::map::hashtrinity::Table<K, V>` crosses crate boundaries, so two
apeiron SourceIds would be two incompatible types (E0308). This URL at this rev, no branch, no
`.git`."

### 9.2 The one-`apeiron` invariant

`apeiron::map::hashtrinity::Table<K, V>` crosses the crate boundary between `wirefold`,
`superdocuments`, `iotadb`, `transport` and `webfold`: `wirefold` re-exports the module wholesale
(`pub use apeiron::map::hashtrinity::*;`), and `webfold-saas-api`'s search index holds two
`wirefold::Table`s.
Two `apeiron` versions in one graph are therefore two distinct `Table` types, and the boundary
between them fails to compile (E0308). The consequence for a version bump is mechanical: the
bump is ordered, and it is atomic per graph.

Two things follow that are worth stating plainly:

- The upstream public cut **cannot** be consumed by this graph as it stands: upstream's
  `src/map/mod.rs` makes the module private (`mod hashtrinity;`), and its `freq` re-export drops
  `FoldKey`. `wirefold`'s glob re-export, `superdocuments`' `apeiron::map::hashtrinity::Table`
  paths and `webfold`'s 41 `apeiron::map::hashtrinity::Table` paths all stop resolving against it.
- A consumer that bumps `apeiron` alone, without the `wirefold` revision that carries the same
  `apeiron`, splits the graph. The bump has to move `wirefold` first.

### 9.3 What changed in the consumed surface between the pinned tag and `main`

The pinned tag `v0.2.0` is the annotated tag over `e98d525f` (the release commit of 2026-12-15).
`main` is 0.5.1, and the tag `v0.5.1` is an annotated tag over `54c523954aca…` — the head this
document reconciles. A consumer that bumps to `tag = "v0.5.1"` therefore lands on exactly the
tree audited below.

File-level identity between `v0.2.0` and `main` for the modules the consumers name:

| file | `v0.2.0` vs `main` |
|---|---|
| `src/cell.rs` | byte-identical |
| `src/crypto/sha256.rs`, `src/crypto/aes.rs`, `src/crypto/chacha.rs` | byte-identical |
| `src/map/freq.rs` | byte-identical |
| `src/map/hashtrinity/face.rs`, `overflow.rs`, `side.rs`, `par.rs` | byte-identical |
| `src/map/hashtrinity/mod.rs` | three doc-comment edits (the ontology sweep) |
| `src/map/keystore.rs` | doc-comment edits only |
| `src/map/merge.rs` | `Species::Being` → `Species::Fusible`, `Species::Null` → `Species::Directional` |
| `src/map/hashtrinity/algebra.rs` | the same `Species` rename, plus a doc edit |
| `src/map/hashtrinity/freq.rs` | the `FreqMap` growth threshold and the new semi-join index |

The public `pub` items of every module the consumers name are unchanged between `v0.2.0` and
`main`, with one exception: the two `Species` variants above were renamed. No consumer names
them (`grep -rn "Species|Fusible|Directional"` over the three consumers' sources returns
nothing), so the rename does not reach a call site.

The behavioural deltas that do reach a consumer:

- **`FreqMap` growth threshold.** `main` grows the count face one insert earlier at the load
  limit (`(len + 1) * 8 >= slots * 7` becomes `>`), with a boundary test
  (`reserved_capacity_includes_last_lane_at_load_limit`). This is a memory and rehash-timing
  change, not a result change: the lookups the consumers perform are unaffected. It reaches
  `wirefold`, which uses `FreqMap` in twelve places.
- **Feature surface.** `v0.2.0` had no `default` feature and no `cfg`-gated modules; the whole
  library was always built, with `derive`, `read-stats`, `gpu`, `injection` and `cold-tier` as
  opt-ins. `main` gates the modules behind `algebra`, `hashtrinity`, `table`, `hash`, `crypto` and
  `experiments`, with `default = ["full"]`. A consumer that asked for `default-features = false`
  would silently lose the entire library at 0.5.1. None of the seven does; all of them take the
  default, so the surface they see is the same. The two features upstream retired (`gpu` and
  `cold-tier`, whose subjects moved to the `nous` crate) are gone; no consumer asks for them.
- **What the consumers use, and where it resolves at 0.5.1.** `apeiron::{Cell, Sigma}`,
  `apeiron::cell::fold`, `apeiron::crypto::sha256::sha256`, `apeiron::freq::Table`,
  `apeiron::map::hashtrinity::{Table, Coord, CoordMap, FreqMap, PHI, par}`,
  `apeiron::map::hashtrinity::tregex::{Regex, mem::find_literal}`,
  `apeiron::map::hashtrinity::{crypto::blake3, base64, hex}` and the `wirefold` glob re-export all
  resolve at `main`, under the default feature set.

Numerical compatibility follows from the byte-identical algebra and crypto: `iotadb`'s scoring
(`Cell` folds) and `wirefold`'s `ContentId` (SHA-256 over the first 16 bytes) are unchanged
between the pinned tag and `main`, so a stored content id stays valid and a stored score stays
reproducible.

### 9.4 Findings

| id | finding | grade |
|---|---|---|
| F1 | `webfold-ai/transport`'s lockfile carries **two** `apeiron` SourceIds: 0.1.0 at `rev = 1c3d4a1d…` and 0.2.0 at `tag = v0.2.0`. The old rev arrives through `wirefold` at `rev = 98df8bfb…` (which pins `apeiron` by that rev) and through `Tasmanian-Cloud/saga` at `rev = c82647b7…` (which pins the same rev); transport's own manifest pins `v0.2.0`. This is the split the repository's own `Cargo.toml` and `webfold`'s `build.rs` both forbid | measured |
| F2 | `webfold-ai/webfold`'s `tests/apeiron-resonance` pins `apeiron` by a floating `branch = "main"`, against the house rule that a dependency is pinned at a rev or a tag, and it has no lockfile in the tree | measured |
| F3 | the same crate uses `apeiron::Set`, which is not a public item of `apeiron` at `v0.2.0`, at `main`, or at the upstream head. The crate cannot compile against any revision of `apeiron` | measured |
| F4 | the API of the consumed surface is unchanged between the pinned tag and `main`, apart from the `Species` variant rename that no consumer names | measured |
| F5 | the `FreqMap` growth threshold moved; `wirefold`'s `FreqMap` memory profile changes at the load limit, results do not | measured |
| F6 | the upstream public cut is not consumable by the house graph: it makes `map::hashtrinity` private | measured |
| F7 | `webfold`'s `docs/dag/planning/claims-and-inventory.md` cites `apeiron::learn::gram`, a path that no longer exists in the crate (the `learn` face moved to the `nous` crate) | measured |
| F8 | `webfold-ai/transport`'s `ci` workflow is red on `main` at `3cbd96ec` (run 51758185070, 2026-12-25) and at `0ac7fea0` before it: the step "Reject hosting dependencies (including dev/build and Nix)" fails and both `cargo test` steps are skipped. The step's log was not retrievable from the API, so the cause is not established here | measured |
| F9 | `webfold-ai/wirefold`'s and `webfold-ai/webfold-saas-api`'s "Supply chain" workflows fail at startup (no job ran). That is an infrastructure failure, not a code result | measured |
| F10 | `webfold-ai/webfold`'s `tests/apeiron-resonance` sources carry an embedded third-party attribution and instruction header naming an unrelated product. It is in a public tree, it is not this repository's, and it reads as an instruction to any agent that edits the file | measured |

### 9.5 Proposed consumer pull requests

These are proposals with their evidence, in the order they must be applied. None is opened here:
each needs its own repository's build and gates, which this lane did not run (section 10), and
each needs a human sign-off.

| order | repository | change | evidence it rests on | what must be green before merge |
|---|---|---|---|---|
| 1 | `webfold-ai/wirefold` | bump `apeiron` to `tag = "v0.5.1"`, re-cut the tag as `v0.2.2` | F4, F5: the consumed surface is unchanged, the one behavioural delta is a growth threshold in `FreqMap` | `cargo test --locked --all-features` on the remote route; the crate's `CI` workflow; a `cargo tree` that shows one `apeiron` |
| 2 | `webfold-ai/transport` | move `wirefold` off `rev = 98df8bfb…` onto the tag from step 1, and move `saga` off the `rev = 1c3d4a1d…` apeiron pin | F1: the graph currently carries two `apeiron` SourceIds, and the second one is reached through two dependencies | the `ci` workflow, including the hosting-dependency gate that is already red (F8) |
| 3 | `webfold-ai/iotadb`, `webfold-ai/superdocuments`, `webfold-ai/webfold`, `webfold-ai/webfold-saas-api` | bump `apeiron` to `v0.5.1` and `wirefold` to the step-1 tag in **one** lockfile update | F1, F4, F6: a partial bump splits the graph; the surface is unchanged | each repository's `CI`; `webfold`'s `build.rs` SourceId check prints `OK — 1 apeiron SourceId`; the `lock-drift` workflow |
| 4 | `webfold-ai/webfold` | `tests/apeiron-resonance`: give the crate a dependency it can compile against, or remove it; and replace the floating branch pin with a tag | F2, F3, F10 | the `CI` workflow; the crate's own `cargo test` if it stays |

Step 3 is the one that carries the release risk, and the reason is mechanical: the `apeiron` types
cross crate boundaries, so the four consumers can only move together.

## 10. What was checked here, and what this document does not establish

### 10.1 The checks that ran

These are the checks this lane could run without a Rust toolchain. They ran against the tree at
this document's commit.

| check | command | result |
|---|---|---|
| the extraction's axiom audit | `python3 proof/audit-extraction.py proof/ApeironWord.lean proof/boundary-axioms.txt` | exit 0 — "no sorry/admit; 0 unlisted axioms", 160 boundary items admitted |
| the graded claims | `python3 tools/check-claims.py` | exit 0 — 31 graded claims checked, every one names a resolvable artifact, 0 failures |
| the book's claims | `python3 tools/book-check.py` | exit 0 — 20 glossary entries, 0 findings |

The axiom audit is a static audit of the **committed** extraction: it reads `proof/ApeironWord.lean`
and the boundary list and reports every `sorry`, every `admit` and every `axiom` that the boundary
list does not name. It is not a kernel check, and it does not establish that the extraction is
fresh against the sources — that is `proof/regen.sh --check`, which needs the pinned translator.

### 10.2 What this document does not establish

- **No build and no test ran.** Every Rust build in this repository runs on the remote route; that
  route is not configured on the reading host (no `cargo remote`, and no remote-runner
  configuration), and the reading host's own policy forbids cargo work on it. So nothing here is
  graded `tested`, and the consumer proposals in section 9.5 are proposals, not verified bumps.
- **No Lean build ran.** The proof-lane dispositions in section 8 name the gate each needs; they
  are not claims that the gate passes. The static axiom audit in section 10.1 is not a substitute:
  it reads the committed extraction, it does not elaborate it.
- **No GPU execution ran**, and no physical Vulkan device was involved.
- **The extraction was not regenerated.** `proof/ApeironWord.lean` is generated from this
  repository's own sources; the upstream copy is not a candidate.
- **The upstream side was read at one head.** `sanguinehost/apeiron` `main` at
  `0e2c61934fbc51a717e2a4faae828d19eacee75e`. A later upstream commit changes these numbers.
- **A green merge is not a green gate.** The four merged pull requests named in section 1 are
  merges; whether their workflows ran and passed is not established here.
- **The consumer audit covers the public surface and the dependency graph.** It does not cover
  each consumer's production workload, its persisted data or its performance profile; the
  workload test is what a bump needs before it is merged, and it is the owner's to run.

## 11. Commands

Every number in this document comes from one of these, run in a clone of
`webfold-ai/apeiron` with both remotes fetched:

```sh
git fetch origin --prune && git fetch sanguine --prune
git rev-parse origin/main sanguine/main
git merge-base origin/main sanguine/main
git rev-list --left-right --count origin/main...sanguine/main
git cherry origin/main sanguine/main
git log --format='%h %ad %s' --date=short 6afa459f3..sanguine/main
git diff --shortstat origin/main sanguine/main
git diff --name-status 17ce51e9e..origin/main
git diff --name-status 17ce51e9e..sanguine/main
git grep -l "B/U" origin/main -- proof/corpus
git grep -l "B/U" sanguine/main -- proof/corpus
git show v0.2.0:src/lib.rs | grep -n "^pub use"
git show origin/main:src/lib.rs | grep -n "^pub use"
git diff v0.2.0 origin/main -- src/cell.rs src/crypto/ src/map/
gh pr view 73 --repo webfold-ai/apeiron --json state,mergedAt,mergeCommit
gh api repos/webfold-ai/apeiron/commits/main --jq '.sha'
gh api repos/sanguinehost/apeiron/commits/main --jq '.sha'
gh api "repos/webfold-ai/<consumer>/contents/Cargo.toml?ref=main" --jq .content
gh api "repos/webfold-ai/<consumer>/contents/Cargo.lock?ref=main" --jq .content
gh run list --repo webfold-ai/<consumer> --limit 6 --json conclusion,workflowName,headSha
python3 proof/audit-extraction.py proof/ApeironWord.lean proof/boundary-axioms.txt
python3 tools/check-claims.py
python3 tools/book-check.py
```

The public API comparison of section 9.3 extracted the `pub` items of each consumed module at
`v0.2.0` and at `main` and diffed the two lists:

```sh
git show <rev>:src/cell.rs | grep -E "^\s*pub (fn|struct|enum|trait|const|type|use)" | sort
```
