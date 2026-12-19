# Item 663 round 0: the dropped-file list

Fork `6ffaba79` (`src/`, `tests/`, `benches/`, `examples/`) against origin/main `d609fc20`: a file is **dropped** when neither its own path nor its `nous/`-split path exists at main. 114 files, 73,204 lines. Chain = `webfold-ai/omnigenous` main `3ef5c3c0`.

| disposition | files |
|---|---:|
| RESTORE | 9 |
| PORT/ADAPT | 1 |
| ADAPT | 1 |
| NOT ON THE SERVING PATH | 103 |

## RESTORE (7)

| lines | file | note |
|---:|---|---|
| 867 | `tests/gpu_kv_int8v_compact.rs` | the 646 compact int8-V test, restored; `gpu::decode::{make_step_named, rec_step}` are present in nous (an earlier grep missed their `pub unsafe fn` form) |
| 421 | `src/engine/attn/pool.rs` | round 0, this branch: `Pool`, `PoolError`, `convert_to_pool`, frozen read mode; the chain names no `KvState` symbol at 3ef5c3c0 - API parity with the v0.4.2 pin it consumes |
| 289 | `src/gpu/nn/pool.rs` | PR 107 (item 649, head 53acb89a): `pool_alloc_bytes` is called by `serving/peregrine/src/serve/gpu.rs:2777` through `use apeiron::gpu::nn::*`; this branch is stacked on it and does not duplicate it |
| 264 | `tests/gpu_kv_int8v_footprint.rs` | the 646 footprint test, restored; pins re-based on the merge base 768fbfa7 |
| 2 | `src/learn/code/mod.rs` | the module declaration for `lloyd`; the chain imports `apeiron::learn::code::lloyd` |
| 1151 | `src/learn/code/lloyd.rs` | the chain imports `LloydError`, `lloyd_fit`, `nearest_index`, `sse` (codebook.rs, fold_profile.rs, tests) |
| 1069 | `src/engine/ops/planner.rs` | the chain imports `PlannerError`, `choose_format`, `plan_tiers`, `tally_routes` (moe.rs, tiers.rs, fold_prune.rs, tests) |

## PORT/ADAPT (1)

| lines | file | note |
|---:|---|---|
| 603 | `src/learn/syrk_i8.rs` | the chain imports `syrk_fold` (decider.rs, banking77_fold example); the map names `nous::learn::solve::syrk` / `engine::kern::limb::syrk_q32` |

## ADAPT (1)

| lines | file | note |
|---:|---|---|
| 949 | `src/engine/chart_native.rs` | the chain imports `ActPlan`, `act_plan_admitted`, `build_act_plan`, `native_dot_to_f32`, `row_dot_fast`, `row_dot_plan`; the map names `nous::engine::{row_dot_fixed, matvec_fixed}` |

## NOT ON THE SERVING PATH (105)

| lines | file | note |
|---:|---|---|
| 973 | `tests/learn_fold_train.rs` | fork test |
| 96 | `src/learn/sigma_delta.rs` | fork research/training |
| 957 | `tests/learn_fold_driver.rs` | fork test |
| 956 | `tests/learn_down_code.rs` | fork test |
| 956 | `src/learn/seal.rs` | fork research/training |
| 933 | `src/gpu/simt/hadamard.rs` | RESTORE (PR 112: `fwht_fixed_module`, imported through `apeiron::gpu::*`) |
| 894 | `src/learn/fold/layer/resq.rs` | fork research/training |
| 87 | `tests/gpu_quantize_identity.rs` | fork test |
<<<<<<< HEAD
| 867 | `tests/gpu_kv_int8v_compact.rs` | RESTORE: the 646 compact int8-V test. `gpu::decode::{make_step_named, rec_step}` are present in nous (`decode.rs:426/628`) - an earlier grep missed their `pub unsafe fn` form |
=======
>>>>>>> yokoszn/item663-round0
| 838 | `tests/learn_fold_basis.rs` | fork test |
| 818 | `tests/learn_fold_nb_refine.rs` | fork test |
| 804 | `tests/gpu_dp4a_batch_parity.rs` | fork test |
| 792 | `src/gpu/nn/glue_q32.rs` | RESTORE (PR 112: the chain imports `f32_to_q32`/`q32_to_f32` through `apeiron::gpu::*`) |
| 786 | `examples/checkpoint_roundtrip.rs` | fork example |
| 769 | `src/learn/fold/layer/stage.rs` | fork research/training |
| 767 | `src/learn/fold/fit/fold_fit.rs` | fork research/training |
| 761 | `tests/learn_fold_plane.rs` | fork test |
| 760 | `tests/learn_fold_icm_speed.rs` | fork test |
| 76 | `tests/learn_iq1s.rs` | fork test |
| 721 | `src/learn/fold/finish/plane.rs` | fork research/training |
| 718 | `tests/learn_fold_tensor.rs` | fork test |
| 703 | `tests/learn_fold_run_finish.rs` | fork test |
| 70 | `tests/support/gguf_vocab.rs` | fork test |
| 7 | `src/gpu/spirv/crt_i8_coopmat.spv` | fork GPU extra |
| 648 | `tests/learn_fold_fnorm.rs` | fork test |
| 621 | `tests/learn_fold_profile_down.rs` | fork test |
| 6 | `tests/fixtures/qwen05b-prompts.ids` | fork test |
| 578 | `tests/learn_fold_resq.rs` | fork test |
| 559 | `tests/learn_fold_gptq_e8_beam.rs` | fork test |
| 541 | `tests/support/fold_fit_xref.rs` | fork test |
| 532 | `examples/harness_adapter_model.rs` | fork example |
| 526 | `tests/gpu_qsa_idx.rs` | fork test |
| 500 | `src/engine/tier/ssd.rs` | fork engine extra |
| 498 | `src/engine/tier/kv.rs` | fork engine extra |
| 496 | `src/learn/fold/run/finish.rs` | fork research/training |
| 468 | `src/learn/fold/run/pack.rs` | fork research/training |
| 46 | `examples/prefill_vs_decode.rs` | fork example |
| 446 | `tests/learn_fold_lw.rs` | fork test |
| 430 | `tests/gpu_glue_moe_folds.rs` | fork test |
| 428 | `tests/learn_fold_gptq_e8_feedback.rs` | fork test |
| 411 | `src/learn/code/e8.rs` | fork research/training |
| 405 | `src/learn/fold/fit/nb_refine.rs` | fork research/training |
| 391 | `tests/gpu_flash_partial_repeat.rs` | fork test |
| 388 | `src/learn/imatrix.rs` | fork research/training |
| 382 | `src/engine/mixer/scan_geometry_tests.rs` | fork engine extra |
| 378 | `tests/gpu_deltanet_forms.rs` | fork test |
| 378 | `src/learn/iq1s.rs` | fork research/training |
| 371 | `src/engine/tier/validation.rs` | fork engine extra |
| 368 | `src/learn/fold/fit/fnorm.rs` | fork research/training |
| 356 | `src/learn/fold/run/npy.rs` | fork research/training |
| 342 | `src/engine/tier/quant.rs` | fork engine extra |
| 334 | `tests/gpu_glue_q32.rs` | fork test |
| 324 | `tests/learn_fold_run_npy.rs` | fork test |
| 321 | `tests/learn_fold_pack.rs` | fork test |
| 3193 | `src/learn/fold/fit/icm.rs` | fork research/training |
| 313 | `tests/learn_seal.rs` | fork test |
| 305 | `examples/submit_overhead.rs` | fork example |
| 304 | `tests/gpu_quantize_bound.rs` | fork test |
| 293 | `tests/learn_fold_icm_gibbs.rs` | fork test |
| 269 | `src/engine/loader/fold.rs` | fork engine extra |
| 253 | `tests/learn_fold_q32_range.rs` | fork test |
| 251 | `tests/learn_fold_budget.rs` | fork test |
| 246 | `src/learn/fold/stats/lw.rs` | fork research/training |
| 246 | `src/learn/fold/stats/budget.rs` | fork research/training |
| 238 | `tests/learn_syrk_i8.rs` | fork test |
| 223 | `src/learn/onebit_bits.rs` | fork research/training |
| 2054 | `src/learn/count.rs` | fork research/training |
| 20 | `tests/support/fwht_oracle.rs` | fork test |
| 1977 | `examples/mi_oracles.rs` | fork example |
| 192 | `tests/gpu_fwht_fixed.rs` | fork test |
| 191 | `src/format/integrity.rs` | fork extra |
| 19 | `src/learn/fold/layer/mod.rs` | fork research/training |
| 180 | `src/learn/fold/finish/assemble.rs` | fork research/training |
| 175 | `tests/learn_onebit_bits.rs` | fork test |
| 173 | `tests/learn_fold_gptq_pool.rs` | fork test |
| 163 | `tests/learn_fold_capture_shard.rs` | fork test |
| 1574 | `tests/learn_fold_icm.rs` | fork test |
| 156 | `src/learn/iq1s_grid.rs` | fork research/training |
| 151 | `tests/gpu_dp4a_pq2.rs` | fork test |
| 151 | `tests/fixtures/onebit/t3-nb-3seed.json` | fork test |
| 1501 | `tests/learn_gate_code.rs` | fork test |
| 1500 | `src/learn/fold/layer/driver.rs` | fork research/training |
| 1500 | `src/learn/fold/fit/gptq_e8_carrier.rs` | fork research/training |
| 1499 | `tests/learn_fold_gptq_e8.rs` | fork test |
| 1481 | `tests/learn_fold_steps.rs` | fork test |
| 148 | `src/engine/tier/mod.rs` | fork engine extra |
| 147 | `tests/gpu_runtime_audit.rs` | fork test |
| 146 | `tests/pool_perplexity.rs` | fork test |
| 1454 | `src/learn/fold/fit/gptq_e8.rs` | fork research/training |
| 143 | `tests/learn_fold_gptq_e8_words.rs` | fork test |
| 1402 | `src/learn/fold/finish/train.rs` | fork research/training |
| 1388 | `tests/learn_fold_run_transfer.rs` | fork test |
| 1363 | `src/engine/chart/fastrows.rs` | fork engine extra |
| 1307 | `examples/moe_tier_bench.rs` | fork example |
| 13 | `src/learn/fold/finish/mod.rs` | fork research/training |
| 1278 | `src/learn/fold/stats/basis.rs` | fork research/training |
| 1246 | `tests/learn_fold_stage.rs` | fork test |
| 1225 | `tests/learn_fold_gen.rs` | fork test |
| 1159 | `src/learn/fold/run/transfer.rs` | fork research/training |
| 1159 | `src/engine/tier/experts.rs` | fork engine extra |
| 1111 | `src/learn/fold/fit/steps.rs` | fork research/training |
| 1091 | `src/learn/fold/layer/tensor.rs` | fork research/training |
| 1079 | `tests/learn_fold_fold_fit.rs` | fork test |
| 1062 | `src/engine/kern/fold/mod.rs` | fork engine extra |
| 1059 | `src/engine/chart/kcols_q5.rs` | fork engine extra |
| 104 | `src/gpu/spirv/crt_i8_coopmat.comp` | fork GPU extra |

## Feature drops in files that are not absent

| file | dropped | disposition |
|---|---|---|
| `src/engine/attn.rs` -> `nous/src/engine/attn.rs` | the cross-layer KV pool, the frozen read mode, the slot routing every plane-indexed read goes through (98 references at 6ffaba79, 34 at main), and the statements `word_kv_state_new_geometry`, `word_kv_append_ok`, `stp_kplaneSetRows`, `stp_kplaneDerefMut_Owned` (`proof/corpus/Numeric/Engine/Sampler.lean` at the fork) | **restored in this branch** (`nous/src/engine/attn/pool.rs`, the fields and methods on the nous form) |
<<<<<<< HEAD
| `src/gpu/nn/attn/{pool,sparse}.rs`, `src/gpu/nn/tests.rs` | the 646 compact int8-V form: `pool_fill` with the `psv` plane, `flash_partial` compact reading int8 V (PR 95 at 6ffaba79) | **restored in this branch**: one definition, the footprint test green at the merge-base pins |
| `src/gpu/vulkan.rs` -> `nous/src/gpu/vulkan.rs` | the device entry-point KHR/EXT alias fallback (`vkGetDeviceProcAddr` NULL for core-1.3 names on an API 1.1 instance), the NUL-terminated soname (8c4066aa), the instance-version gating | owned by the 673 lane's loader hot-fix PR (`yokoszn/vulkan-loader-hotfix`): not duplicated here. The device proof ran with a local-only NUL fix on the box, not with this branch's tree. |
| `src/gpu/nn/pool.rs` | the whole module (`pool_alloc_bytes`, `pool_alloc_module`) | restored by PR 107 (item 649) at `nous/src/gpu/nn/pool.rs`; this branch is stacked on it and does not duplicate it |
=======
| `src/gpu/nn/attn/{pool,sparse}.rs`, `src/gpu/nn/tests.rs` | the 646 compact int8-V form: `pool_fill` with the `psv` plane, `flash_partial` compact reading int8 V (PR 95 at 6ffaba79) | **restored in this branch**; main 768fbfa7 now carries the fill and the k4 form, this branch carries the compact capability and the tests |
| `src/gpu/vulkan.rs` -> `nous/src/gpu/vulkan.rs` | the device entry-point KHR/EXT alias fallback (`vkGetDeviceProcAddr` NULL for core-1.3 names on an API 1.1 instance), the NUL-terminated soname (8c4066aa), the instance-version gating | merged from main 768fbfa7 (PR 113); not duplicated here |
>>>>>>> yokoszn/item663-round0
| `src/gpu/nn/pool.rs` | the whole module (`pool_alloc_bytes`, `pool_alloc_module`) | restored by PR 107 (item 649) at `nous/src/gpu/nn/pool.rs`; this branch is stacked on it and does not duplicate it |
