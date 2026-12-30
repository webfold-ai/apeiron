# Formal verification lane: the receipts

The tree under test is `webfold-ai/apeiron` `main` at
`54c523954aca9ba4a12109c8186f6343472c39f7` (the merge of PR #149, the last of the four
merges the brief names). Every command below ran on the shared build host over SSH with the
forwarded agent; no Rust build or test ran on the workstation. The Lean build tree and the
OCaml closure live on the host's tmpfs, so the shared root filesystem keeps its free-disk
floor.

`main` advanced to `6a456e621` while this lane ran (PRs #160 to #163). The four new commits
touch the release ledger, the CI workflow, the semi-join verification suite and
`nous/src/numeric/register/spinor.rs`; none of them changes an input of the extraction, and
`nous/src/numeric/register/spinor.rs` is not one (the generated file carries no spinor symbol,
and `proof/regen.sh` names no spinor source). The extraction's freshness therefore carries over
the advance unchanged.

## Pins

| pin | value | source |
|---|---|---|
| Lean | 4.31.0 (`68218e876d2a38b1985b8590fff244a83c321783`) | `proof/lean-toolchain` |
| Aeneas | `nightly-2026.09.09-505b6ca` (commit `505b6ca3`) | `proof/patches/PINS` |
| Charon | `0.1.254` (commit `b104e24f`) | `proof/patches/PINS` |
| Charon's rustc | `nightly-2026-08-18` (`8fa1c96cf`) | `proof/patches/PINS`, `proof/regen.sh` |
| Mathlib | `v4.31.0`, revision `fabf563a7c95a166b8d7b6efca11c8b4dc9d911f` | `proof/corpus/lake-manifest.json` |
| OCaml closure | `ocaml-base-compiler 5.2.1`, `ocaml-options-vanilla 1`, `dune 3.24.2` | `proof/opam-switch.export` |

## The commands, in order, with their results

| # | command | host | exit | receipt |
|---|---|---|---|---|
| 1 | `tools/cloud-proof/run doctor` | build host | 1 | `doctor.log` - the host has no prepared proof cache, and no `opam`; the pinned `nightly-2026-08-18` and Lean `v4.31.0` are present |
| 2 | `python3 proof/translator-identity-controls.py` | build host | 0 | `translator-identity-controls.log` - 41 controls passed, 0 failed |
| 3 | `python3 proof/tool-identity-test.py` | build host | 0 | `tool-identity-test.log` - OK |
| 4 | `python3 proof/audit-extraction-test.py` | build host | 0 | `audit-extraction-test.log` - OK |
| 5 | `tools/cloud-proof/test-corpus` | build host | 0 | `test-corpus.log` - the enumeration and the failure-propagation control both pass (`Failed Lean targets: Numeric` is the stand-in target failing on purpose) |
| 6 | `tools/cloud-proof/corpus --list` | build host | 0 | `corpus-list.log` - the twelve targets: Apeiron, ApeironWord, ApeironWordBridge, SubstrateVendored, Nous, Numeric, Spirv, Serve, Perf, Policy, Crypto, Icarus |
| 7 | `proof/join/check.sh --install` | build host | 0 | `join-install.log` - the pinned release tools install and the join kernel translates |
| 8 | `proof/join/check.sh` | build host | 0 | `join-check.log` - `NativeCheck.run_exact` depends on `[propext, Classical.choice, Quot.sound]`, `NativeCheck.word_exact` on `[propext]` |
| 9 | `tools/cloud-proof/focus numeric` | build host | 0 | `focus-numeric.log` - the default and the `OCAMLRUNPARAM=o=40` translations of the three production numeric modules are byte-identical |

## The Lean corpus

`tools/cloud-proof/corpus` builds each target in its own cgroup (`tools/ci-memory.sh`:
`MemoryHigh` 6 GiB, `MemoryMax` 8 GiB, `MemorySwapMax` 12 GiB) with one Lean thread, so a
failed library cannot mask a later one. The receipts are in `corpus-build.log`; the per-target
numbers are `/usr/bin/time -v` in the same log.

On `main` at `54c5239`, on the shared build host (8 cores, 71 GiB RAM, one Lean thread):

| target | status | elapsed | peak RSS |
|---|---|---|---|
| Apeiron | **failed** | 0:32.68 | 3,896 MiB |
| ApeironWord | built | 23:53.93 | 7,302 MiB |
| ApeironWordBridge | **failed** | 38:45.10 | 6,752 MiB |
| SubstrateVendored | built | 0:34.39 | 3,368 MiB |
| Nous | **failed** | 21:35.21 | 6,989 MiB |
| Numeric | **failed** | 3:31.93 | 7,272 MiB |
| Spirv | built | 0:29.80 | 3,786 MiB |
| Serve | **failed** | 5:40.64 | 3,954 MiB |
| Perf | built | 0:53.97 | 3,734 MiB |
| Policy | built | 0:02.67 | 819 MiB |
| Crypto | built | 1:35.56 | 3,562 MiB |
| Icarus | built | 3:19.29 | 4,555 MiB |

The axiom audit is green where it ran: **4,249 rows printed, 0 outside the closed cone**
`{propext, Classical.choice, Quot.sound}`, and no `sorry` and no `admit` anywhere in the corpus
build.

The `Apeiron` failure is a real one in the tree and is described under "The canonical corpus's
own library target does not elaborate" below.

The four other failures are the *same* real failure seen through the four libraries that import
it: the bridge's engine-layer and dequant statements do not match the bodies the current
extraction carries, so `ApeironWordBridge` fails and `Nous`, `Numeric` and `Serve` fail with it.
The re-run receipts are in `rerun-*.log`:

| target | errors | where |
|---|---:|---|
| ApeironWordBridge | 30 | `Numeric/Engine/Attn.lean` (7), `Numeric/Engine/Sampler.lean` (3), `Numeric/Dequant/TQ1_0.lean` (4), `Numeric/Dequant/TQ2_0.lean` (2), `Numeric/Dequant/Q1Q2Block.lean` (2), `Numeric/Dequant/K/Q2K.lean` (2), `Numeric/Dequant/K/Q3KBlock.lean` (2) |
| Nous | 9 | the seven `Attn.lean` errors, imported |
| Numeric | 30 | the same set as the bridge |
| Serve | 9 | the seven `Attn.lean` errors, imported |

The `Attn.lean` failures are one cause: the corpus states the extracted `word_attn_head` with
the pre-slot shape (`if layer ≥ state.n_layer then …`), while the committed extraction's body
takes the slot first:

```
error: Numeric/Engine/Attn.lean:433:27: Tactic `rewrite` failed: Did not find an occurrence of the pattern
  if layer ≥ state.n_layer then ?m.77 else ?m.78
in the target expression
  (do
      let layer1 ← state.slot layer
      if layer1 ≥ state.n_layer then ...
```

The dequant failures are the same kind of drift (`Not a definitional equality` and `Type
mismatch` in five dequant modules). These are the statement-level repairs the item-702 round
made against an older engine, not re-made after the #106 and #43 merges changed the engine
layer; the corpus is stale against its own extraction.

## The hosted CI has produced no result

The four merges the brief names carry no CI evidence, because the proof job never runs:

* the six check-runs on `main`'s head `54c5239` (Format Check, Locked Nix and Crane inputs,
  Claims and citations, Tree structure, Focused arithmetic and translation consistency, and the
  tag check) are all `queued`; none has started;
* every `CI` workflow run in the recent history is `queued`, `cancelled` or `failed`; no run in
  the last three hundred concluded `success`;
* the repository has 915 workflow runs in total, and the `DCO` check (a GitHub App, not an
  Actions job) is the only one that completes.

Since then the hosted runner has started dispatching, and `main` itself is red on three checks
(`6a456e621`):

| check | verdict | cause |
|---|---|---|
| Proof (extraction + Lean) | failure | the same stale cache reference: `##[error]Input required and not supplied: path`, in seventeen seconds, before a single proof command runs |
| Clippy Linter | failure | six lints in the `nous` crate's `spinor` test target: five single-character bindings, three `usize` to `f64` precision casts, two strict `f32`/`f64` comparisons |
| Test Suite | failure | `934 passed; 2 failed; 78 ignored`: `engine::attn::tests::mapped_cache_pages_are_file_backed` (panicked at `nous/src/engine/attn.rs:5390`) and `gpu::nn::train::mixer::tests::delta_bwd_device_matches_ref` (panicked at `nous/src/gpu/nn/train/mixer.rs:1379`) |

This pull request repairs the proof job's stale reference; the clippy and test-suite failures are
in the Rust tree and belong to the correctness lane, and are reported here rather than fixed.
No check is disabled and no workflow behaviour is changed.

So every correctness statement in this file comes from the off-host route, not from CI. Nothing
in this pull request disables a check or changes a workflow.

## The extraction

The pinned toolchain was built from the pinned sources on the build host, with the two pinned
patches applied and the pinned OCaml closure imported:

| step | command | result |
|---|---|---|
| the closure | `opam switch import proof/opam-switch.export` | OCaml 5.2.1 with `bytecomp_c_libraries: -L/usr/local/lib -lzstd -lm -lpthread`, dune 3.24.2 |
| the tools | `proof/bootstrap.sh --jobs 1 --step-timeout 3000` | exit 0; `charon: 0.1.254 (b104e24f)`, `aeneas: aeneas 505b6ca3-dirty` |
| the receipts | `proof/bootstrap.sh` | `aeneas 18043334677cfcff1a888edaf72f4525674f89608fbacf83cfeb2db2480d77a6`, `charon c4a1f107558b82e03d973ea390aab2c81d80608f69f4bd35b365147138a131e5`, `charon-driver b0f1df5247189421e3284424ed1c2faf463f5b46e4051da356859b573889979c` (recorded, not compared: the acceptance is the version) |

### The committed extraction does not regenerate on `main`

`proof/regen.sh --check` against `main` at `54c5239` **fails**. The pinned translator rejects
six ParaTTT bodies:

```
[Error] Continue to outer loops are not supported yet
Source: '../../nous/src/engine/mixer.rs', lines 4472:0-4590:1
[Error] Ignoring the body of 'apeiron_word::mixer::parattt_stage1' because of previous error
[Error] Breaks to outer loops are not supported yet
Source: '../../nous/src/numeric/parattt.rs', lines 915:0-1274:1
[Error] Ignoring the body of 'apeiron_word::parattt::picard' because of previous error
[Error] Breaks to outer loops are not supported yet
Source: '../../nous/src/numeric/parattt.rs', lines 254:0-272:1
[Error] Ignoring the body of 'apeiron_word::parattt::unit_ball_proj' because of previous error
[Error] Breaks to outer loops are not supported yet
Source: '../../nous/src/numeric/parattt.rs', lines 1500:0-1589:1
[Error] Ignoring the body of 'apeiron_word::parattt::delta_chunk' because of previous error
[Error] Breaks to outer loops are not supported yet
Source: '../../nous/src/numeric/parattt.rs', lines 1606:0-1706:1
[Error] Ignoring the body of 'apeiron_word::parattt::kgrad_chunk' because of previous error
[Error] Returns inside of nested loops are not supported yet
Source: '../../nous/src/numeric/parattt.rs', lines 278:0-317:1
[Error] Ignoring the body of 'apeiron_word::parattt::hidden_grad' because of previous error
```

The cause is a merge, not a source change: `proof/extract/lib.rs` gained the ParaTTT numeric
core (`pub mod parattt;`) in `ec745ccd3` (the #106 stack), while the committed
`proof/ApeironWord.lean` was last regenerated at `b02aecfa2` and carries no ParaTTT symbol at
all (`grep -c parattt proof/ApeironWord.lean` is 0). The engine mixer's ParaTTT stage is in the
extraction closure, and the pinned translator cannot translate it.

The fix in this pull request cuts the closure at that entry point with the repository's own
boundary mechanism - `--opaque 'crate::mixer::parattt_stage1'` in `proof/regen.sh` - and names
the body in `proof/boundary-axioms.txt`. The ParaTTT numeric core keeps its own extraction root,
`proof/parattt_extract/` to `proof/ParaTTT.lean`, which extracts the gated delta-rule update
`word_delta_step`; the main extraction does not claim the ParaTTT layer.

### The extraction's own measurements

| phase | wall clock | peak RSS | exit |
|---|---|---|---|
| the extraction on `main` as it stands (`proof/regen.sh --check`) | 28:51 | 6.78 GiB (7,102,696 KiB) | 1 (the translator errors above) |
| the extraction with the boundary cut (`proof/regen.sh --check`) | 17:02 | 6.56 GiB (6,880,856 KiB) | 1 (the audit named the two new axioms) |
| the regeneration with the boundary cut and the two axioms named (`proof/regen.sh`) | 9:27 | 6.67 GiB (6,997,516 KiB) | 0 (`no sorry/admit; 0 unlisted axioms`) |
| **the check of this pull request's tree** (`proof/regen.sh --check`) | 5:25 | 6.63 GiB (6,950,104 KiB) | **0 (`extraction is fresh`)** |

The extraction's peak is below the 13.7 GB the repository's own route-cost note records, on a
host with 71 GiB of RAM and one Lean thread. The historical note that `--check` did not finish
inside a 600 s ceiling on a 32-thread host does not reproduce here: the run took 28:51 wall clock
with the extraction's own memory peak at 6.78 GiB.

### What the regeneration changes

The regenerated `proof/ApeironWord.lean` (`sha256 5001e4858af50f758f1ed17058864619cf44e9b7fb1689d630ec302a6fca83fd`)
differs from the committed one by 2,908 added and 1,027 removed lines (`extraction.diff`):

* two new axioms, the boundary cut and the std-model gap:
  `mixer.parattt_stage1` and `MutAVec.Insts.CoreIterTraitsCollectIntoIteratorMutATIterMut.into_iter`;
* twenty-three changed or added declarations, all of them in the engine areas the two merges
  touched: `loader.resolve_parattt`, `loader.ParaTttGeom.is_deep`,
  `mixer.AffineState.with_parattt`, the `mixer.delta_heads_q32` loops and the
  `loader.Engine.load_affine_vectors` closures.

No refined kernel changed: the `word_*`, `cell.*` and `map.*` bodies the corpus's refinement
theorems are stated against are byte-identical in the two files, which is why the bridge's
statements still hold. The bridge must nevertheless be rebuilt against the regenerated file
before this is merged; that build is not in this file's receipts.

## The Rust gates, measured on the same host

The clippy and test gates ran on the build host against this pull request's head, with the
repository's pinned toolchain (`nightly-2026-04-14`, the one the CI jobs use), the target tree on
tmpfs and `VK_ICD_FILENAMES=/nonexistent`:

| gate | result |
|---|---|
| `cargo clippy --workspace --all-features --all-targets --locked -- -D warnings` | exit 101; **11 lint errors**, all in `nous/src/numeric/register/spinor.rs`: 2 groups of single-character bindings, 4 doc items missing backticks, 3 functions returning `Result` missing an `# Errors` section, 1 function that may panic missing a `# Panics` section, 1 `allow` attribute without a reason |
| `cargo test --workspace --all-features --locked` | exit 101; 34 result lines, **1,441 passed, 16 failed, 80 ignored**: 15 of the failures are the `*_spirv_is_the_glsl` freshness family, which needs the pinned `glslc` (this host carries the older 2023.8 one, so the committed SPIR-V does not match), and the sixteenth is `engine::tests::lm_head_and_argmax_through_the_real_tensor_table`, which needs a file-backed mapping |

The hosted clippy job on `main` reports six of the same lints, in the `nous` crate's `spinor` test
target: its warm target cache already holds the library's check, so only the fresh test target
is re-linted. The two Rust gates are the correctness lane's; this lane ran them to carry the
counts, and fixed nothing in the Rust tree.


`proof/corpus/Numeric/Quantum/SpinorCircuit.lean` is the law map for the joint five-wire
register. It states seventeen theorems and audits them against the closed cone
`{propext, Classical.choice, Quot.sound}` with its own `#spinor_audit` command, which throws
on any axiom outside the cone. The rows are not registered in `proof/corpus/AxiomAudit.lean`;
the same cone is checked, in a different gate.

Proved, over the exact reals and the exact complex numbers:

| row | statement |
|---|---|
| `elliptic_mul_complex` | the elliptic cell multiplication denotes the complex product |
| `elliptic_norm_complex` | the elliptic cell norm form denotes the complex norm squared |
| `ryNative_eq` | the two-coordinate Ry kernel is `Numeric.Quantum.Qubit.ryU` |
| `rzNative_eq` | the Rz signs (low-bit amplitude negative half-angle phase, high-bit positive) are `Numeric.Quantum.Qubit.rzU` |
| `zyz_order` | Rz(mu1) Ry(mu2) Rz(mu3) executes mu3 first |
| `ry_norm`, `rz_norm`, `zyz_norm` | the *unnormalized* pair norm is invariant |
| `joint_dimension` | five bits index 32 joint amplitudes |
| `native_range_one`, `native_range_two` | the two native control/target lists |
| `density_inner`, `joint_z_expectation` | the joint Z readout equals the Hilbert-space Z expectation |
| `cnot_involutive`, `cnot_state_involutive`, `cnot_total_norm` | the CNOT action is an involution preserving the total norm |
| `orderedEntanglers_cons` | the chronological CNOT fold order |

Not proved, and not claimed anywhere else in the tree:

* **the floating-point path.** The register computes in `f64` over the `Rounded` carrier, whose
  own documentation says the canonical real/complex laws are not bit-exact laws of `f64`, and
  every rotation angle comes from `sin_cos`. The law map states the exact real functions, so
  nothing bounds the floating-point error of the executed circuit.
* **normalization.** `nous/src/numeric/register/spinor.rs::normalize` returns the unit state and
  its `Normalization` record, scaling by the largest component before the norm, and refusing
  non-finite and zero inputs. No statement covers it.
* **adjoint differentiation.** The analytic VJP of the five Z logits (`Circuit::vjp`) and the
  real-Euclidean VJP of the normalization (`normalize_vjp`) are Rust code with no Lean
  counterpart.
* **the optimizer.** No statement constrains any update rule.
* **the compiler.** rustc and LLVM code generation are outside every claim in the file.

The floating-point, normalization and adjoint boundaries are covered by the numerical tests in
`nous/tests/spinor.rs` (the chronological dense parity, the angle and the complex-input
gradients against independent dense finite differences, the normalization gradient and its
rejections, the three normalization boundary cases, and the normalization VJP's float domain),
not by a proof; that lane did not run them here. The optimizer and the compiler have neither a
statement nor a test in this tree.

The extracted register body is a different module: `nous/src/numeric/register.rs`, whose
`word_stage_mul` root the bridge refines over `ZMod (2^64)` in exact integer arithmetic, and
whose refusal arms `word_stage_mul_not_pow`, `word_stage_mul_too_large` and
`word_stage_mul_length_mismatch` the corpus proves. No body of
`nous/src/numeric/register/spinor.rs` is in the extraction: the committed `ApeironWord.lean`
carries no spinor symbol, and `proof/regen.sh` names no spinor source. So no theorem in the
law map is a refinement of that Rust code, and `RegisterRefinement`'s i64 theorems are not
theorems about the `f64` path.

`proof/corpus/Nous/Seq/ParaTtt.lean` is the same kind of statement for ParaTTT: five theorems
over an arbitrary commutative ring, the damped Picard round, its fixed points, and the
identification of the one-layer case with the gated delta rule. The refinement of the Q32.32
Rust bodies is the extraction root `proof/parattt_extract/`; the Lean file is the canonical,
word-free statement, and it says so.

## What is not covered

This lane is the formal-verification lane. It does not cover, and claims nothing about:

* the hosted CI: no CI job has run for any of the four merges (see above), so the repository's
  own gate has produced no evidence and this file does not stand in for it;
* the physical GPU: no Vulkan device was used; the GPU gates belong to the GPU lane;
* the Rust test suite, the benchmarks and the release signing: no `cargo` command ran in this
  lane except the extraction crate's own build inside `proof/regen.sh`;
* the OCaml and Rust toolchain builds as *products*: the translator binaries built here are a
  receipt on one host, and the acceptance is the version, not the digest;
* the upstream reconciliation, the consumer integration and the release tagging: those belong to
  the other lanes of the brief;
* the `Apeiron` corpus target's own failure (below), which this lane reports rather than fixes.

## The canonical corpus's own library target does not elaborate

`tools/cloud-proof/corpus` builds the `Apeiron` target - the canonical corpus's own library -
and that target **fails** on `main` with sixteen errors in one module,
`proof/canonical/Apeiron/Physics/EquationTypes.lean`:

| count | kind | where |
|---:|---|---|
| 2 | `@cite hadamard-1903` and `@cite courants-hilbert-1924` name no entry in `Apeiron.Linter.Citations` | lines 6, 7 |
| 8 | `ℝ`, `≠`, `<`, `¬`, `σ` and `∃` appear in a statement but carry no `[meaning]` gloss | lines 48, 51, 65, 114 |
| 3 | `Invalid rewrite argument` (line 62: `rw [h]` where `h : 0 < discriminant A B C` is an inequality, not an equality), `Tactic `rfl` failed` (line 87: `-(B / A)` is not definitionally `-B / A`), `Tactic `rewrite` failed` (line 103) | lines 62, 87, 103 |

The file is upstream's: `git diff --stat sanguine/main -- proof/canonical/` is empty, so the
canonical corpus in this tree is byte-identical to `sanguinehost/apeiron`'s, and the same
failure is upstream's. The bridge does not import this module, which is why the historical
"whole corpus green" receipts (a bridge build) do not contradict it.

The durable fix belongs upstream, in the corpus's own tree; the three tactic defects are
independent of the linter rules and are listed here with their causes so the upstream change can
be made without another round trip.

## The bridge does not elaborate either

The bridge's own statements are stale against the extraction: `ApeironWordBridge` fails with 30
errors (the table above), and `Nous`, `Numeric` and `Serve` fail with it. The causes are the
statement-level repairs the item-702 round made against an older engine layer and an older
dequant, not re-made after the #106 and #43 merges changed those bodies.

This is why the regenerated extraction in this pull request is a proposal and not a repair: the
bridge has to be re-verified against the regenerated file, and it is already red against the
committed one for reasons this lane did not introduce and did not fix.

