# Item 663 phase 2 - upstream sync dispositions

| | |
|---|---|
| source | `sanguinehost/apeiron` `ebd90af5` (upstream main, 17 Dec) |
| target | `webfold-ai/apeiron` main `6ffaba79` |
| merge base | `56b79436` |
| branch | `sync-upstream-ebd90af5` |
| Operately task | `item-663-reconcile-the-1-Go5MQsfjBUWg5gwnHlAunF` |
| worktree | `/home/ctown/orca/workspaces/apeiron/item663-sync` |

The fork is 275 commits ahead and 313 behind. The merge is `git merge --no-ff
ebd90af5`; every conflict below is resolved to the disposition in the table.

## Method

1. The merge's unmerged set is the conflict list: 127 paths (72 content, 25
   modify/delete, 26 add-by-us, 3 add/add, 1 delete-by-us).
2. Upstream's `nous` crate is taken wholesale (`nous/` reset to `ebd90af5`).
   Upstream moved the engine, format, GPU, learn, numeric, serve, token-bank and
   count-fold stack into it; the fork's edits to those files are deltas on paths
   upstream relocated, and no per-hunk resolution of them is ported in this sync
   (see "Dropped").
3. The root crate keeps the fork-only modules that upstream does not have
   (`src/crt_complex/`, its SPIR-V builders and the committed
   `crt_i8_coopmat.spv`), and takes upstream's root module tree otherwise.
4. `proof/` takes upstream's regenerated tree.

## Table

| path | conflict | disposition |
|---|---|---|
| `.github/CODEOWNERS` | UU | keep the fork's (fork-only owner file) |
| `.github/workflows/ci.yml` | UU | merge both; upstream on conflict |
| `Cargo.toml` | UU | merge both (upstream workspace + fork package/features) |
| `README.md` | UU | merge both; upstream on conflict |
| `book/src/engine/formats.md` | UU | merge both; upstream on conflict |
| `book/src/reference/bibliography.md` | UU | merge both; upstream on conflict |
| `book/src/start/table.md` | UU | merge both; upstream on conflict |
| `nous/examples/generate.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/attn/cert.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/attn/i8.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/attn/kvplane.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/attn/pool.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/chart/fastrows.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/chart/kcols_q5.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/chart/mod.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/chart/pool.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/chart/tests.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/chart/x86.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/chart_native.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/kern/bitplane.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/kern/matmat.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/kern/nq.rs` | AA | take upstream (nous split / regenerated proof) |
| `nous/src/engine/loader/nq.rs` | AA | take upstream (nous split / regenerated proof) |
| `nous/src/engine/mixer/scan_geometry_tests.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/mod.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/ops/planner.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/prefix/mod.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/step.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/step/cols.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/step/softmax.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/tests.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/tier/experts.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/tier/kv.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/tier/mod.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/tier/quant.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/tier/ssd.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/engine/tier/validation.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/format/bpe.rs` | DU | take upstream (nous split / regenerated proof) |
| `nous/src/format/integrity.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/format/nq.rs` | AA | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/decode/prefill.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/nn/attn/pool.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/nn/fwd/lin.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/nn/fwd/mod.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/nn/glue_q32.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/nn/pool.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/simt/hadamard.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/spirv/crt_i8_coopmat.comp` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/spirv/crt_i8_coopmat.spv` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/gpu/vulkan.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/learn/code/lloyd.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/learn/count.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/src/learn/fold/stats/capture.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/learn/fold/stats/mod.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/learn/solve/gemm.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/src/learn/syrk_i8.rs` | AU | take upstream (nous split / regenerated proof) |
| `nous/tests/engine_tap.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/tests/fixtures/qwen05b-prompts.ids` | AU | take upstream (nous split / regenerated proof) |
| `nous/tests/gpu_decode_step.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/tests/gpu_prefill_match.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/tests/learn_fold_capture.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/tests/learn_fold_capture_engine.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/tests/learn_fold_corrector.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/tests/learn_nanoquant.rs` | UU | take upstream (nous split / regenerated proof) |
| `nous/tests/support/gguf_vocab.rs` | AU | take upstream (nous split / regenerated proof) |
| `proof/ApeironWord.lean` | UU | take upstream; must be regenerated from the merged source |
| `proof/README.md` | UU | take upstream (nous split / regenerated proof) |
| `proof/bootstrap.sh` | UU | take upstream (nous split / regenerated proof) |
| `proof/boundary-axioms.txt` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/AxiomAudit.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/AxiomAudit/Remaining.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/AxiomAudit/Serve.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Learn/Grad/DenseNorm.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Learn/Grad/DenseNormBwd.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Learn/SyrkExact.lean` | UD | take upstream (nous split / regenerated proof) |
| `proof/corpus/Nous/Model/AttnStage.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Numeric/Attn/SoftmaxPerturb.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Numeric/Engine/Attn.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Numeric/Engine/Sampler.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Block/Attn.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Block/Attn2.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Block/Cols3.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Block/Ffn2.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Block/Ffn3.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Block/R4/Attn3.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Engine/Step.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Kern/Bitplane2.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Kern/Matmat4.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Kern/R4/Matmat5.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/Serve/Kern/R4/Matmat9.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/corpus/lakefile.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/extract/fold_port.rs` | UU | take upstream (nous split / regenerated proof) |
| `proof/extract/grad_solve_port.rs` | UU | take upstream (nous split / regenerated proof) |
| `proof/extract/learn_port.rs` | UU | take upstream (nous split / regenerated proof) |
| `proof/extract/lib.rs` | UU | take upstream (nous split / regenerated proof) |
| `proof/extract/ports/fit_port.rs` | UD | take upstream (nous split / regenerated proof) |
| `proof/extract/ports/format_port.rs` | UU | take upstream (nous split / regenerated proof) |
| `proof/lakefile.lean` | UU | take upstream (nous split / regenerated proof) |
| `proof/patches/PINS` | UU | take upstream (nous split / regenerated proof) |
| `proof/regen.sh` | UU | take upstream (nous split / regenerated proof) |
| `src/engine/attn.rs` | UD | merge both; upstream on conflict |
| `src/engine/attn/f32_core.rs` | UD | merge both; upstream on conflict |
| `src/engine/attn/f32_core/tests.rs` | UD | merge both; upstream on conflict |
| `src/gpu/spirv/attn_coopmat.spv` | UD | merge both; upstream on conflict |
| `src/learn/code/mod.rs` | UD | merge both; upstream on conflict |
| `src/learn/fold/fit/fold_fit.rs` | UD | merge both; upstream on conflict |
| `src/learn/fold/fit/icm.rs` | UD | merge both; upstream on conflict |
| `src/learn/fold/fit/steps.rs` | UD | merge both; upstream on conflict |
| `src/learn/fold/layer/resq.rs` | UD | merge both; upstream on conflict |
| `src/learn/fold/mod.rs` | UD | merge both; upstream on conflict |
| `src/learn/fold/stats/basis.rs` | UD | merge both; upstream on conflict |
| `src/learn/mod.rs` | UD | merge both; upstream on conflict |
| `src/lib.rs` | UU | merge both; upstream on conflict |
| `src/map/hashtrinity/mod.rs` | UU | merge both; upstream on conflict |
| `src/map/mod.rs` | UU | merge both; upstream on conflict |
| `tests/learn_down_code.rs` | UD | merge both; upstream on conflict |
| `tests/learn_fold_basis.rs` | UD | merge both; upstream on conflict |
| `tests/learn_fold_fold_fit.rs` | UD | merge both; upstream on conflict |
| `tests/learn_fold_gen.rs` | UD | merge both; upstream on conflict |
| `tests/learn_fold_icm_gibbs.rs` | UD | merge both; upstream on conflict |
| `tests/learn_fold_profile_down.rs` | UD | merge both; upstream on conflict |
| `tests/learn_fold_stage.rs` | UD | merge both; upstream on conflict |
| `tests/learn_fold_steps.rs` | UD | merge both; upstream on conflict |
| `tests/learn_gate_code.rs` | UD | merge both; upstream on conflict |
| `tests/learn_syrk_i8.rs` | UD | merge both; upstream on conflict |
| `tests/support/fold_fit_xref.rs` | UD | merge both; upstream on conflict |
| `tools/provenance.toml` | UU | merge both; upstream on conflict |

## Kept

- `src/crt_complex/` (CRT over `Z[i]`, baselines, SPIR-V builders) and
  `src/crt_complex/crt_i8_coopmat.spv`, relocated from `nous` because the root
  crate cannot depend on the `nous` crate. `gpu_spv.rs` is self-contained: local
  SPIR-V constants, and the device pipeline test (which needs the `nous` GPU
  runtime) is removed with the GPU stack's move.
- The fork's package identity (`version 0.4.2`, `publish = ["freighter"]`,
  `repository = webfold-ai/apeiron`) merged with upstream's `include` list,
  features and workspace members (`derive`, `fold-abi`, `nous`, `nous/wasm`).
- `src/map/hashtrinity/` stays the fork's port; upstream's `freq` is its public face.

## Dropped

- The fork's deltas on files upstream moved into `nous/`: the attention KV
  carriers (`KvCarrier`, file-backed KV, certified reads, grouped reads), the NQ
  kernels, the GPU allocation high-water counters, the SSR/tier stack and the
  Q32.32 learning migration. Upstream's `nous` is taken as-is. These are the
  fork's serving-chain work; re-porting them onto `nous` is a follow-up, not a
  silent loss: the fork's own history (`yokoszn/item663-sync`, `6ffaba79`)
  carries every one.
- The fork's proof tree (`proof/ApeironWord.lean` and the 45 corpus files). It
  was generated against the pre-split source. `proof/ApeironWord.lean` must be
  regenerated from the merged source before any proved claim is re-derived.

## Gates

Measured on the merge tree (`cargo` on the build box, its own target dir):

| gate | result |
|---|---|
| `cargo check --workspace --all-features --locked` | exit 0 |
| `cargo build --workspace --all-features --locked` | exit 0 (19.97 s) |
| `cargo test --workspace --all-features --locked --no-fail-fast` | 5 targets failed, each named below |
| `cargo fmt --all -- --check` | exit 0 |
| `cargo clippy --workspace --all-features --all-targets --locked -- -D warnings` | exit 0 |
| `python3 tools/check-claims.py` | exit 0, every graded claim resolves |
| `cargo test -p apeiron --doc --all-features --locked` | exit 0, 9 passed, 4 ignored |

The five failed test targets are environment, not the merge:

| target | failures | cause |
|---|---|---|
| `-p nous --lib` | 738 passed, 19 failed, 74 ignored | 11 `glslc must be on PATH`, 8 Vulkan device tests (no GPU on the build box) |
| `-p nous --test gpu_coopmat_gemm` | 5 passed, 1 failed | `glslc` absent |
| `-p nous --test gpu_train_baseline` | device test | no GPU |
| `-p nous --test spirv_storage_race` | 2 passed, 2 failed | `glslc` absent |
| `-p apeiron --doc` | 1 failed in the full run | `use hashtrinity::Dense` in the dense doc comment; fixed to the crate's own path, re-run green |

Not run, and why:

- **The Lean proof tree.** `proof/ApeironWord.lean` is upstream's, generated from
  upstream's source; it does not describe the merged source. `proof/regen.sh
  --check` (Aeneas + Charon + the pinned Lean model) must regenerate it before
  `cd proof/corpus && lake build` is a gate on this tree. That needs the
  maintainer toolchain; it was not run here.
- **The serving crate (omnigious) gates.** No `omnigious` checkout exists on
  this machine, so `every_width_pins_the_sequential_greedy_tokens`,
  `vram_pool_device_chain_weighted_sum_and_eviction` and `basis_identity`
  could not be built against this tree.
- **The named device tests** (`gpu_glue_q32`, `gpu_quantize_bound`,
  `gpu_quantize_identity`, `gpu_flash_partial_repeat`, `gpu_kv_int8v_compact`,
  `gpu_kv_int8v_footprint`): their subject is the fork's GPU stack, which this
  sync did not port into `nous`; the root targets are removed in `280d89c8`
  and the originals stay at `6ffaba79`.
- **`mdbook`**: `python3 tools/book-check.py` was not run; the book is upstream's.

## Remaining

The fork's serving-chain deltas have to be re-ported onto the `nous` crate
(attention KV carriers, file-backed KV, certified and grouped reads, NQ
kernels, GPU allocation counters, the cold tier, the Q32.32 learning
migration), then the extraction regenerated and the proof tree re-derived.
Until then this branch is upstream's core plus the fork's root-crate modules,
not the chain.

## Round 2 - the PINS / tool-identity resolution

The translator is identified by version, not by a digest (owner ruling on item
618, PR 90's shape). The merge moved neither source pin: Aeneas
`nightly-2026.09.09-505b6ca` (`505b6ca3…`), Charon `0.1.254` (`b104e24f…`); the
opam packages are the merged `proof/opam-switch.export` (ocaml-base-compiler
5.2.1, ocaml-options-vanilla 1, dune 3.24.2). `proof/bootstrap.sh --check` exits
0 on the box install. Every known digest is recorded in PINS and none is
compared: `7b698238…` (upstream), `d5e8a171…` (the box), `b882c2f3…` (the
runner), the canonical and host receipts.

`proof/regen.sh --check` under `MemoryMax=48G` now passes tool identity, runs
the extraction (2667.8 s), and stops at the freshness diff: the merged root map
source does not match upstream's committed `ApeironWord.lean`. The audit of the
regenerated file accepts it once three boundary items are admitted
(`MutAArray…into_iter`, `core.hint.black_box`, `core.num.U64.wrapping_neg`);
they are not committed because the committed extraction does not declare them.
The detail is in `.item-663/step0/0-step0-report.md`.
