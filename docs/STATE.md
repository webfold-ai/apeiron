# State of this fork, 9 December 2026

The branches, what each holds, and the evidence for every row. `main` is at `3cf1ee4`. Every
number links to a file in a branch or to the description of the pull request that holds it.

## How to read this page

- "Our run" means measured by us, on the named machine, at the named commit.
- The gates and the proof pipeline ran on one Linux build box (8 cores, 71 GB RAM, nightly-2026-04-14,
  the pinned Charon, Aeneas, Lean and glslc). Hosted CI has not run on these branches: the account
  has no CI minutes.
- The theorem counts are counts of `theorem` lines in each module, read on 9 December 2026.

## 1. `main` at `3cf1ee4`

Pull requests #51, #52, #53, #54, #55 and #56 were merged into `main` by yokoszn between
2026-12-08T23:59:00Z and 2026-12-09T00:01:10Z (10:59 to 11:01 +1100 on 9 December 2026). #57
was merged into `peewee/gate-honesty` fifteen seconds after that (2026-12-09T00:01:25Z, merge
commit `5a8d4f9`), after #56 had merged that branch into `main`, so it is not on `main`. From a
clean clone on the build box ([receipt](../bench-results/clean-clone-main-3cf1ee4.log),
nightly-2026-04-14, rustc 1.97.0-nightly, offline, locked):

- `cargo check --lib --locked`: exit 0.
- `cargo test --lib --locked`: 793 passed, 1 failed, 56 ignored. The failure is
  `gpu::nn::coopmat_gemm::tests::coopmat_spirv_is_the_glsl`, the SPIR-V freshness test, which
  needs a `glslc` on `PATH`; this clean clone ran without one, so the comparison could not run
  ("glslc must be on PATH"). It is the same test that failed on 8 December for the opposite
  reason (a wrong glslc on `PATH`); the committed SPIR-V is pinned to LunarG SDK 1.4.321.1.
- `python3 proof/audit-extraction.py proof/ApeironWord.lean proof/boundary-axioms.txt`: exit 0,
  "no sorry/admit; 0 unlisted axioms", "boundary items admitted (166)" — the extraction that #52
  regenerated matches its 166-entry boundary list at `3cf1ee4`.
- `cargo fmt --all -- --check`: exit 1 with exactly one diff, the `#[allow(..., reason = ...)]`
  attribute at `src/engine/loader/nq.rs:218`; the fix is draft PR #61.
- On `main`: the MoE planner (`src/engine/ops/planner.rs`), the Lloyd codebook
  (`src/learn/code/lloyd.rs`), the chunked DeltaNet laws (`src/engine/mixer.rs`), the host
  translator identities in `PINS`, the pinned glslc and the regenerated SPIR-V, the relational
  links of #45, the boundary holds with the regenerated `proof/ApeironWord.lean` and the
  166-entry `proof/boundary-axioms.txt` (#52), the `smaps` region-header fix (#53), the opt-in
  tiled attention core (#54), the DeltaNet chunk pair, its composition and the readout
  correction with the three-root extraction `proof/ChunkScanRoots.lean` (#55), and the
  gate-honesty report of #56 (a missing model fixture is reported, never silently skipped);
  four Lean modules with 78 theorems.

## 2. Branches

| branch, head | what it holds | pull request |
|---|---|---|
| `main`, `3cf1ee4` | as above | #51, #52, #53, #54, #55 and #56 merged; heads read 9 December 2026 |
| `peewee/land-q5k`, `e5c49d2e` | `main` (`85f0c38c`) plus `peewee/q5k-export` (`2c2d0f19`, [#58](https://github.com/webfold-ai/apeiron/pull/58), [#60](https://github.com/webfold-ai/apeiron/pull/60)) in one merge (`Orca item: orca-item-10`): `main`'s line now holds the fast rows and the native row facade; the extraction and the corpus follow. Box gate 12 December 2026 against a baseline on `main` itself: fmt, `cargo check`, clippy and the `attn_cut` tests green on both sides, clippy warnings only on the baseline, one recorded glslc-environment red named identically on both sides and green under the pinned glslc, the extraction unit compiling under the pinned nightly on both; `proof/regen.sh --check` started and stopped by order before completion (box RAM), so the committed `proof/ApeironWord.lean` reads stale on this tree by construction — the next slice's input | none yet; not pushed |
| `peewee/main-primitives` | `main`'s kernels as #46 had them, with the SSD cold tier of #49 merged in: `src/engine/tier` behind the `iotadb` feature (`SsdStore` over iotaDB blobs, `ExpertTier` with a byte-budgeted LRU, a prefetch worker, `moe_ffn_fixed_tiered` and a prerouter seam, `SsdKvTier`), `docs/design/moe-ssd-tier.md`, the `moe_tier_bench` harness and its receipts | #49 merged into this branch, not into `main` |
| `peewee/lean-proofs`, `f076f3bc` | the five Lean modules on the ten roots (137 theorems): the first three of `main` and `PlannerTiers.lean`, `LloydRounding.lean` | none yet |
| `peewee/q5k-kernel`, `52e664c7`, and `peewee/q5k-export`, `32ce0a5c` | `q5k-export` holds the facade commit `c4632984`, which omnigenous pins, and since #58 merged into it on 9 December 2026 (00:02:11Z) the fast row kernels of `23b133b` | #58 merged into this branch; the follow-up is [#60](https://github.com/webfold-ai/apeiron/pull/60), draft, onto this branch |
| `peewee/fast-rows`, `ab09ecc` | the fast row kernels for Q5_K, Q6_K, Q8_0 and Q2_K beside the exact plan kernels, with the extraction unit compiling and the seven AVX2 bodies held at the boundary | [#60](https://github.com/webfold-ai/apeiron/pull/60), draft, onto `peewee/q5k-export` |
| `peewee/fmt-nq-attribute`, `edf75a3` | the one-attribute fix for the `nq.rs:218` fmt diff above | [#61](https://github.com/webfold-ai/apeiron/pull/61), draft, onto `main` |
| `peewee/proof-gate-main` | the audited gate line: the holds of #52 as merged, and on the build box (only) the branch continues at `8106c80` at the time of reading (13:18 +1100 on 9 December), porting the Lean corpus under `proof/corpus` onto that extraction; not pushed | #52 merged into `main` |
| `peewee/gate-honesty`, `5a8d4f9` | #56 merged this branch into `main` at `2222860`, so the missing-fixture report of #56 is on `main`; #57 then merged `peewee/gate-device` into this branch, so `51314d3` — `gpu_train_baseline` reporting an absent Vulkan device instead of panicking — is on this branch and not on `main` | #56 merged into `main`; #57 merged into this branch after that |

## 3. What is proved

The Rust bodies are extracted by `proof/regen.sh` (Charon, then Aeneas, at pinned revisions) into
`proof/Wave1TenRoots.lean`; `proof/reproduce-ten-roots.sh` re-extracts them in 13 seconds and matches
the file byte for byte. The three DeltaNet roots of `MixerChunkScan.lean` have their own restricted
extraction, `proof/ChunkScanRoots.lean`, regenerated byte-identically by
`proof/reproduce-chunk-scan-roots.sh` from `proof/chunk-scan-roots.txt`. Each module proves laws
about the extracted body.

| module | branch | theorems | laws |
|---|---|---:|---|
| [`MixerChunk.lean`](https://github.com/webfold-ai/apeiron/blob/main/proof/corpus/Numeric/MixerChunk.lean) | `main` | 21 | the twelve refusals of `delta_head_chunk`; a one-step chunk equals the per-step oracle `delta_head_step_ref` on the readout, the exit state and the exit decay |
| [`MixerChunkScan.lean`](https://github.com/webfold-ai/apeiron/blob/main/proof/corpus/Numeric/MixerChunkScan.lean) | `main` | 16 | the chunk scan of the Gated DeltaNet head: refinement of the extracted exit-pair, affine-composition and readout-correction primitives (`word_delta_chunk_pair`, `word_delta_chunk_compose`, `word_delta_readout_correct`) |
| [`LloydCodebook.lean`](https://github.com/webfold-ai/apeiron/blob/main/proof/corpus/Numeric/LloydCodebook.lean) | `main` | 17 | L1: `word_nearest_index` returns the codebook index of least squared distance, lowest on ties |
| [`Planner.lean`](https://github.com/webfold-ai/apeiron/blob/main/proof/corpus/Numeric/Planner.lean) | `main` | 24 | the refusals of `word_choose_format`; C1 and C2 in `word_choose_format_ok`; T1 in `word_tally_routes_ok`; T2 in `word_tally_routes_refuse` |
| [`PlannerTiers.lean`](https://github.com/webfold-ai/apeiron/blob/peewee/lean-proofs/proof/corpus/Numeric/PlannerTiers.lean) | `peewee/lean-proofs` | 50 | `plan_tiers_ok_spec`; P1 `word_plan_tiers_fits`; P2 `word_plan_tiers_one_home`; P3 `word_plan_tiers_maximal`; T3 `word_tally_routes_no_overflow` |
| [`LloydRounding.lean`](https://github.com/webfold-ai/apeiron/blob/peewee/lean-proofs/proof/corpus/Numeric/LloydRounding.lean) | `peewee/lean-proofs` | 25 | the round-half-to-even quotient `div_rne` (L2); the i128 to i64 narrowing; the centroid word; L3, L4; the `sse` refusals and total (L5); the `ternary_fit` scale (L7); `sse_descent` |

Axioms: the three standard ones (`propext`, `Classical.choice`, `Quot.sound`) and, in
`MixerChunk.lean`, four standard-library boundary declarations of the generated module. No `sorry`.
That read is of 8 December 2026, before #55 added `MixerChunkScan.lean`; it has not been repeated
at `3cf1ee4`.

Not proved: P4 of the planner, L6 of the codebook, the chunk laws for two steps or more.

## 4. What is not done

- The two-pass regeneration of `proof/ApeironWord.lean` from `main`'s own source (Charon, then
  Aeneas) has not been run since #53, #54, #55 and #56 merged: there is no record of a run, and
  the extraction on `main` is the one #52 regenerated and audited.
- The Lean corpus under `proof/corpus` is being ported onto that extraction on the branch that
  continues `peewee/proof-gate-main` (on the build box only, `8106c80` at the time of reading,
  not pushed). No corpus `lake build` of `main` at `3cf1ee4` is on record, so the theorem counts
  above are counts of `theorem` lines, not a build result.
- The fmt diff at `src/engine/loader/nq.rs:218` ([#61](https://github.com/webfold-ai/apeiron/pull/61), draft) is not on `main`.
- The fastrows follow-up of #58 ([#60](https://github.com/webfold-ai/apeiron/pull/60), draft) is
  drafted onto `peewee/q5k-export`, not onto `main`; its seven boundary entries return when a
  word root reaches the fastrows kernels.
- `peewee/lean-proofs` is not on `main`, so the corpus `lake build` on `main` does not compile
  the two later modules.
- The SSD cold tier (#49) is on `peewee/main-primitives`, not on `main`.
- The regenerated SPIR-V was not executed: the build box has no GPU.

## 5. Measurements (our runs, no llama.cpp)

| what | machine | result | receipt |
|---|---|---|---|
| `moe_tier_bench`: a synthetic checkpoint of 4 layers by 32 experts (width 512, 384 MiB of expert payloads), `ExpertTier` against static RAM, logits asserted bit-identical, 64 decode steps by 3 passes | desktop, Ryzen 9 9950X3D, rustc 1.100, offline iotaDB build | experts static in RAM 81.23 tok/s; tiered to SSD 26.90 tok/s, 30.07 with the prerouter; prerouter hit rate 111 of 384 against 21 of 384 at a 12 MiB budget | [`bench/moe-tier/moe_tier_bench.md`](https://github.com/webfold-ai/apeiron/blob/twn-lloyd/feat-ssd-moe-cold/bench/moe-tier/moe_tier_bench.md) on the branch of #49. A micro-benchmark of the expert tier, about 24 MiB of expert weights a token, not a model's generation speed; the prerouter is fitted on the synthetic fixture's routing traces |
| `examples/generate`, Qwen2.5-0.5B-Instruct Q8_0 | build box, CPU, release, tree `f85f16e` of #46 | decode 1.58 tok/s, prefill 7.86 tok/s | recorded in the description of #46; the log is not in the repository |
| `--kernel exact` against a float64 reference from the file's weights | build box, CPU | top 8 logits within 3e-6 on Qwen3-0.6B, within 1e-4 on Qwen2.5-0.5B | recorded in the description of #46; the log is not in the repository |

The larger serving result built on these kernels, Qwen4-35B-A3B on one machine, is in
[omnigenous](https://github.com/webfold-ai/omnigenous): the first sections of its README and its
`docs/STATE.md`.

## 6. Upstream

This repository is a fork of [sanguinehost/apeiron](https://github.com/sanguinehost/apeiron). The
upstream README, with its own benchmark tables and receipts, is kept unchanged below the fork
section of this repository's README. Its figures were not re-run for this fork.
