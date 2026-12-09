# State of this fork, 8 December 2026

The branches, what each holds, and the evidence for every row. `main` is at `1be86dd2`. Every
number links to a file in a branch or to the description of the pull request that holds it.

## How to read this page

- "Our run" means measured by us, on the named machine, at the named commit.
- The gates and the proof pipeline ran on one Linux build box (8 cores, 71 GB RAM, nightly-2026-04-14,
  the pinned Charon, Aeneas, Lean and glslc). Hosted CI has not run on these branches: the account
  has no CI minutes.
- The theorem counts are counts of `theorem` lines in each module, read on 8 December 2026.

## 1. Branches

| branch, head | what it holds | pull request |
|---|---|---|
| `main`, `1be86dd2` | upstream's library with the engine layer taken from sanguinehost (#31), the proof and book layers, the spinor examples. It does not pass its own gate: the library does not compile and the extraction unit does not build under the pinned toolchain | |
| `peewee/main-primitives`, `32b95310` | the repair that makes the gate run at `main` again; the MoE planner, the Lloyd codebook and the chunked DeltaNet law with ten extraction roots; host translator identities in `PINS`; the pinned glslc and the 20 regenerated SPIR-V files; three Lean modules (62 theorems) | [#46](https://github.com/webfold-ai/apeiron/pull/46), draft |
| `peewee/lean-proofs`, `f076f3bc` | the five Lean modules on the ten roots (137 theorems): the three of #46 and `PlannerTiers.lean`, `LloydRounding.lean` | none yet |
| `peewee/q5k-kernel`, `52e664c7`, and `peewee/q5k-export`, `c4632984` | the Q5_K row kernel computed from the file's own bytes, and the public facade `apeiron::engine::chart_native` | none yet; omnigenous [#34](https://github.com/webfold-ai/omnigenous/pull/34) pins `c4632984` |
| `twn-lloyd/feat-ssd-moe-cold`, `117424c1` | `src/engine/tier` behind the `iotadb` feature: `SsdStore` over iotaDB blobs, `ExpertTier` (byte-budgeted LRU, prefetch, `moe_ffn_fixed_tiered`, a prerouter seam), `SsdKvTier`; `docs/design/moe-ssd-tier.md`; the `moe_tier_bench` harness and its receipts | [#49](https://github.com/webfold-ai/apeiron/pull/49), based on `peewee/main-primitives` |
| `peewee/relational-links`, `726a1c70` | hashtrinity: a CSR link store, the anchor cut and time-window kernels | [#45](https://github.com/webfold-ai/apeiron/pull/45) |
| `peewee/proof-gate-attn` `920d23e5`, `peewee/proof-gate-cols` `dc49c05d`, `peewee/proof-gate-nq` `46db532f` | the proof-gate repairs: bodies the translator refuses are held at the boundary with an entry, or reshaped; `kern/nq.rs` has 17 such entries and no refusal left | none; they are being merged onto `peewee/main-primitives` |
| `peewee/proof-gate-run`, `d5e28b08` | the Proof runner keeps a swap step, `/usr/bin/time -v` and a 350-minute limit; its run showed the extraction peak at 15.5 GB on the 16 GB runner | [#47](https://github.com/webfold-ai/apeiron/pull/47), draft |
| `peewee/gate-tests`, `bd1b89f5` | a pinned glslc (LunarG SDK 1.4.321.1) and the 20 SPIR-V files regenerated; 18 freshness tests, fmt and clippy green on the build box | [#48](https://github.com/webfold-ai/apeiron/pull/48), closed; the commit is on the branch of #46 |
| `peewee/tap-test2`, `b5e790f7` | the `engine_tap` repair | none |

## 2. What is proved

The Rust bodies are extracted by `proof/regen.sh` (Charon, then Aeneas, at pinned revisions) into
`proof/Wave1TenRoots.lean`; `proof/reproduce-ten-roots.sh` re-extracts them in 13 seconds and matches
the file byte for byte. Each module proves laws about the extracted body.

| module | branch | theorems | laws |
|---|---|---:|---|
| [`MixerChunk.lean`](https://github.com/webfold-ai/apeiron/blob/peewee/main-primitives/proof/corpus/Numeric/MixerChunk.lean) | `peewee/main-primitives` | 21 | the twelve refusals of `delta_head_chunk`; a one-step chunk equals the per-step oracle `delta_head_step_ref` on the readout, the exit state and the exit decay |
| [`LloydCodebook.lean`](https://github.com/webfold-ai/apeiron/blob/peewee/main-primitives/proof/corpus/Numeric/LloydCodebook.lean) | `peewee/main-primitives` | 17 | L1: `word_nearest_index` returns the codebook index of least squared distance, lowest on ties |
| [`Planner.lean`](https://github.com/webfold-ai/apeiron/blob/peewee/main-primitives/proof/corpus/Numeric/Planner.lean) | `peewee/main-primitives` | 24 | the refusals of `word_choose_format`; C1 and C2 in `word_choose_format_ok`; T1 in `word_tally_routes_ok`; T2 in `word_tally_routes_refuse` |
| [`PlannerTiers.lean`](https://github.com/webfold-ai/apeiron/blob/peewee/lean-proofs/proof/corpus/Numeric/PlannerTiers.lean) | `peewee/lean-proofs` | 50 | `plan_tiers_ok_spec`; P1 `word_plan_tiers_fits`; P2 `word_plan_tiers_one_home`; P3 `word_plan_tiers_maximal`; T3 `word_tally_routes_no_overflow` |
| [`LloydRounding.lean`](https://github.com/webfold-ai/apeiron/blob/peewee/lean-proofs/proof/corpus/Numeric/LloydRounding.lean) | `peewee/lean-proofs` | 25 | the round-half-to-even quotient `div_rne` (L2); the i128 to i64 narrowing; the centroid word; L3, L4; the `sse` refusals and total (L5); the `ternary_fit` scale (L7); `sse_descent` |

Axioms: the three standard ones (`propext`, `Classical.choice`, `Quot.sound`) and, in
`MixerChunk.lean`, four standard-library boundary declarations of the generated module. No `sorry`.

Not proved: P4 of the planner, L6 of the codebook, the chunk laws for two steps or more.

## 3. What is not done

- `proof/ApeironWord.lean`, the full corpus, is not regenerated. On the merged tree the translator
  still refuses or crashes on bodies of `main`'s own code outside the ten roots; one run of the
  extraction takes about two hours and each repair round is one run.
- `peewee/lean-proofs` is not on the branch of #46, so the corpus `lake build` there does not yet
  compile the two later modules.
- The regenerated SPIR-V was not executed: the build box has no GPU.
- apeiron #46 and #49 are open.

## 4. Measurements (our runs, no llama.cpp)

| what | machine | result | receipt |
|---|---|---|---|
| `moe_tier_bench`: 384 experts, `ExpertTier` against static RAM, logits asserted bit-identical | desktop, Ryzen 9 9950X3D, rustc 1.100, offline iotaDB build | experts static in RAM 81.2 tok/s; tiered to SSD 26.9 tok/s, 30.1 tok/s with the prerouter; prerouter hit rate 111 of 384 against 21 of 384 at a 12 MiB budget | [`bench/moe-tier/moe_tier_bench.md`](https://github.com/webfold-ai/apeiron/blob/twn-lloyd/feat-ssd-moe-cold/bench/moe-tier/moe_tier_bench.md) on the branch of #49. The prerouter is fitted on a synthetic fixture's routing traces, not a real model's |
| `examples/generate`, Qwen2.5-0.5B-Instruct Q8_0 | build box, CPU, release, tree `f85f16e` of #46 | decode 1.58 tok/s, prefill 7.86 tok/s | recorded in the description of #46; the log is not in the repository |
| `--kernel exact` against a float64 reference from the file's weights | build box, CPU | top 8 logits within 3e-6 on Qwen3-0.6B, within 1e-4 on Qwen2.5-0.5B | recorded in the description of #46; the log is not in the repository |

The larger serving result built on these kernels, Qwen4-35B-A3B on one machine, is in
[omnigenous](https://github.com/webfold-ai/omnigenous): the first sections of its README and its
`docs/STATE.md`.

## 5. Upstream

This repository is a fork of [sanguinehost/apeiron](https://github.com/sanguinehost/apeiron). The
upstream README, with its own benchmark tables and receipts, is kept unchanged below the fork
section of this repository's README. Its figures were not re-run for this fork.
