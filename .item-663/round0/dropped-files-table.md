| file | lines | symbols | chain callers | disposition |
|---|---:|---:|---|---|
| `src/learn/fold/fit/icm.rs` | 3193 | 33 | nearest_index: 2; new: 17; seed: 2 | NOT ON THE SERVING PATH |
| `src/learn/count.rs` | 2054 | 39 | CountLM: 1; fold: 2; new: 17; with_capacity: 1 | NOT ON THE SERVING PATH |
| `examples/mi_oracles.rs` | 1977 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_icm.rs` | 1574 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_gate_code.rs` | 1501 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/layer/driver.rs` | 1500 | 20 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/fit/gptq_e8_carrier.rs` | 1500 | 29 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_gptq_e8.rs` | 1499 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_steps.rs` | 1481 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/fit/gptq_e8.rs` | 1454 | 16 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/finish/train.rs` | 1402 | 31 | new: 17 | NOT ON THE SERVING PATH |
| `tests/learn_fold_run_transfer.rs` | 1388 | 0 | - | NOT ON THE SERVING PATH |
| `src/engine/chart/fastrows.rs` | 1363 | 5 | - | NOT ON THE SERVING PATH |
| `examples/moe_tier_bench.rs` | 1307 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/stats/basis.rs` | 1278 | 29 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_stage.rs` | 1246 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_gen.rs` | 1225 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/run/transfer.rs` | 1159 | 8 | load: 2 | NOT ON THE SERVING PATH |
| `src/engine/tier/experts.rs` | 1159 | 17 | stats: 1 | NOT ON THE SERVING PATH |
| `src/learn/code/lloyd.rs` | 1151 | 8 | LloydError: 1; lloyd_fit: 5; nearest_index: 2; sse: 1 | RESTORE |
| `src/learn/fold/fit/steps.rs` | 1111 | 13 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/layer/tensor.rs` | 1091 | 18 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_fold_fit.rs` | 1079 | 0 | - | NOT ON THE SERVING PATH |
| `src/engine/ops/planner.rs` | 1069 | 4 | PlannerError: 7; choose_format: 7; plan_tiers: 9; tally_routes: 6 | RESTORE |
| `src/engine/kern/fold/mod.rs` | 1062 | 14 | - | NOT ON THE SERVING PATH |
| `src/engine/chart/kcols_q5.rs` | 1059 | 6 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_train.rs` | 973 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_driver.rs` | 957 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_down_code.rs` | 956 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/seal.rs` | 956 | 8 | - | NOT ON THE SERVING PATH |
| `src/engine/chart_native.rs` | 949 | 9 | ActPlan: 4; ChartNativeError: 2; act_plan_admitted: 3; build_act_plan: 8; native_dot_to_f32: 3; row_dot_fast: 3; row_dot_native: 2; row_dot_plan: 3 | ADAPT |
| `src/gpu/simt/hadamard.rs` | 933 | 6 | - | RESTORE |
| `src/learn/fold/layer/resq.rs` | 894 | 7 | - | NOT ON THE SERVING PATH |
| `tests/gpu_kv_int8v_compact.rs` | 867 | 0 | - | RESTORE |
| `tests/learn_fold_basis.rs` | 838 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_nb_refine.rs` | 818 | 0 | - | NOT ON THE SERVING PATH |
| `tests/gpu_dp4a_batch_parity.rs` | 804 | 0 | - | NOT ON THE SERVING PATH |
| `src/gpu/nn/glue_q32.rs` | 792 | 16 | - | RESTORE |
| `examples/checkpoint_roundtrip.rs` | 786 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/layer/stage.rs` | 769 | 12 | new: 17 | NOT ON THE SERVING PATH |
| `src/learn/fold/fit/fold_fit.rs` | 767 | 9 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_plane.rs` | 761 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_icm_speed.rs` | 760 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/finish/plane.rs` | 721 | 17 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_tensor.rs` | 718 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_run_finish.rs` | 703 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_fnorm.rs` | 648 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_profile_down.rs` | 621 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/syrk_i8.rs` | 603 | 12 | solve: 3; syrk_fold: 7 | PORT/ADAPT |
| `tests/learn_fold_resq.rs` | 578 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_gptq_e8_beam.rs` | 559 | 0 | - | NOT ON THE SERVING PATH |
| `tests/support/fold_fit_xref.rs` | 541 | 9 | wsyrk: 6 | NOT ON THE SERVING PATH |
| `examples/harness_adapter_model.rs` | 532 | 0 | - | NOT ON THE SERVING PATH |
| `tests/gpu_qsa_idx.rs` | 526 | 0 | - | NOT ON THE SERVING PATH |
| `src/engine/tier/ssd.rs` | 500 | 19 | - | NOT ON THE SERVING PATH |
| `src/engine/tier/kv.rs` | 498 | 16 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/run/finish.rs` | 496 | 5 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/run/pack.rs` | 468 | 6 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_lw.rs` | 446 | 0 | - | NOT ON THE SERVING PATH |
| `tests/gpu_glue_moe_folds.rs` | 430 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_gptq_e8_feedback.rs` | 428 | 0 | - | NOT ON THE SERVING PATH |
| `src/engine/attn/pool.rs` | 421 | 6 | Pool: 7 | RESTORE |
| `src/learn/code/e8.rs` | 411 | 6 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/fit/nb_refine.rs` | 405 | 7 | - | NOT ON THE SERVING PATH |
| `tests/gpu_flash_partial_repeat.rs` | 391 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/imatrix.rs` | 388 | 8 | - | NOT ON THE SERVING PATH |
| `src/engine/mixer/scan_geometry_tests.rs` | 382 | 0 | - | NOT ON THE SERVING PATH |
| `tests/gpu_deltanet_forms.rs` | 378 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/iq1s.rs` | 378 | 9 | new: 17 | NOT ON THE SERVING PATH |
| `src/engine/tier/validation.rs` | 371 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/fit/fnorm.rs` | 368 | 2 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/run/npy.rs` | 356 | 5 | - | NOT ON THE SERVING PATH |
| `src/engine/tier/quant.rs` | 342 | 4 | - | NOT ON THE SERVING PATH |
| `tests/gpu_glue_q32.rs` | 334 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_run_npy.rs` | 324 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_pack.rs` | 321 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_seal.rs` | 313 | 0 | - | NOT ON THE SERVING PATH |
| `examples/submit_overhead.rs` | 305 | 0 | - | NOT ON THE SERVING PATH |
| `tests/gpu_quantize_bound.rs` | 304 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_icm_gibbs.rs` | 293 | 0 | - | NOT ON THE SERVING PATH |
| `src/gpu/nn/pool.rs` | 289 | 2 | pool_alloc_bytes: 1 (glob) | RESTORE |
| `src/engine/loader/fold.rs` | 269 | 10 | - | NOT ON THE SERVING PATH |
| `tests/gpu_kv_int8v_footprint.rs` | 264 | 0 | - | RESTORE |
| `tests/learn_fold_q32_range.rs` | 253 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_budget.rs` | 251 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/stats/lw.rs` | 246 | 4 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/stats/budget.rs` | 246 | 6 | - | NOT ON THE SERVING PATH |
| `tests/learn_syrk_i8.rs` | 238 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/onebit_bits.rs` | 223 | 10 | - | NOT ON THE SERVING PATH |
| `tests/gpu_fwht_fixed.rs` | 192 | 0 | - | NOT ON THE SERVING PATH |
| `src/format/integrity.rs` | 191 | 18 | new: 17 | NOT ON THE SERVING PATH |
| `src/learn/fold/finish/assemble.rs` | 180 | 2 | - | NOT ON THE SERVING PATH |
| `tests/learn_onebit_bits.rs` | 175 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_gptq_pool.rs` | 173 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_capture_shard.rs` | 163 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/iq1s_grid.rs` | 156 | 1 | - | NOT ON THE SERVING PATH |
| `tests/gpu_dp4a_pq2.rs` | 151 | 0 | - | NOT ON THE SERVING PATH |
| `tests/fixtures/onebit/t3-nb-3seed.json` | 151 | 0 | - | NOT ON THE SERVING PATH |
| `src/engine/tier/mod.rs` | 148 | 15 | quant: 8 | NOT ON THE SERVING PATH |
| `tests/gpu_runtime_audit.rs` | 147 | 0 | - | NOT ON THE SERVING PATH |
| `tests/pool_perplexity.rs` | 146 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_fold_gptq_e8_words.rs` | 143 | 0 | - | NOT ON THE SERVING PATH |
| `src/gpu/spirv/crt_i8_coopmat.comp` | 104 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/sigma_delta.rs` | 96 | 1 | - | NOT ON THE SERVING PATH |
| `tests/gpu_quantize_identity.rs` | 87 | 0 | - | NOT ON THE SERVING PATH |
| `tests/learn_iq1s.rs` | 76 | 0 | - | NOT ON THE SERVING PATH |
| `tests/support/gguf_vocab.rs` | 70 | 4 | - | NOT ON THE SERVING PATH |
| `examples/prefill_vs_decode.rs` | 46 | 0 | - | NOT ON THE SERVING PATH |
| `tests/support/fwht_oracle.rs` | 20 | 1 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/layer/mod.rs` | 19 | 4 | - | NOT ON THE SERVING PATH |
| `src/learn/fold/finish/mod.rs` | 13 | 3 | - | NOT ON THE SERVING PATH |
| `src/gpu/spirv/crt_i8_coopmat.spv` | 7 | 0 | - | NOT ON THE SERVING PATH |
| `tests/fixtures/qwen05b-prompts.ids` | 6 | 0 | - | NOT ON THE SERVING PATH |
| `src/learn/code/mod.rs` | 2 | 2 | lloyd: 5 | RESTORE |
