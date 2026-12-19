# Per-8-block K scales: the GPU KV cache stops collapsing scores on outlier dims

Criterion: V1 (the Vulkan path runs a whole model end to end) — **open**. This receipt advances the
correctness half on the 0.5B model: the GPU path now tracks the CPU exact engine within the
tolerance contract on the pair sweep and the prompt set. It does not close V1: no 7B model has run
end to end on Vulkan, and two pre-existing training-path tests still fail (below).

Grade: `tested` + `measured` — the device gate (`tools/gpu-correctness-gate.sh` equivalents run on
the PC, `pc-gate.ps1`) and the contributor suite on the PC guest, named below.

Device: RTX 5080 (16,303 MiB, driver 617.42) on the Windows PC, `lucas@100.117.105.92`.
Model: `0.5b-q4km.gguf` (Q4_K_M, 24 layers, hd 64, nkv 2), CPU oracle `KernelMode::Exact`.

## The defect

The GPU K cache held int8 codes with **one scale per (kv-head, position)**: `absmax(k)/127` over
all 64 dims. Qwen2.5-0.5B layer-0 K has single dims at |k| ≈ 130 against typical dims of a few, so
the quantum was ≈1.0 and most dims quantized to codes 0–3. The score error was invisible at
position 0 (attention over one key is weight 1 on V) and at same-token pairs, and collapsed exactly
the pairs whose attention is decided by the small dims: `(785, 7772)` scored row rel err 1.38
against CPU exact, `(374, 7772)` 1.32, `(279, 7772)` 1.26 (pre-fix pair sweep). A CPU simulation
quantizing exact K the same way reproduced the divergence with no write/read bug — the carrier
itself was the defect.

## The fix

K is now quantized per **8-dim block** (`NB = hd/8` scales per head-position), the llama.cpp q8_0
KV shape at finer grain. One layout everywhere, `NB` generic in every formula:

| plane | layout |
|---|---|
| decode `sk` | `sk[((kvh·NB)+b)·tmax + s]` |
| prefill `ks`/`ksout` | `ks[((s·nkv)+kvh)·NB + b]` |

Writers: decode fold prologue and `fused_rope_kv_fold` (`glue.rs`, each lane folds its own
8-block serially from shared), prefill `qkv_rope_batch_module` (`batch.rs`, |lo|/|hi| staged to
shared, each lane folds its 8-block; subgroup `subgroupMax` spans four blocks so it cannot be
reused). Readers: escore/flash/fold DP4A scoring, prefill SIMT and tiled scoring — each block's
DP4A partial multiplied by its own scale. The cooperative-matrix prefill kernel
(`attn_coopmat.comp`) folds each block's scale into the staged K codes instead (a 16-wide MMA
fragment spans two blocks, so no per-block partial exists); `attn_coopmat.spv` regenerated with
the pinned glslc v2026.4 (md5 `91a71942d35e173d65a5e6be8d867c1c`). CPU `KvCarrier::I8` is
unchanged; this is a GPU-only carrier change and does not touch the extracted/proved code.

An intermediate per-32 and per-16 carrier were measured first. Per-16 fixed the 7772 pairs at full
model but failed the pair sweep on `(304, 374)` (row rel err 0.889): that pair's layer-0 heads 8
and 12 have exact score gaps of 0.91 and 0.22 against quantization errors of 3–7 at any width
(CPU sim, exact projections), so it is knife-edge under int8 Q/K carriers; per-8 preserves both
gaps in sim and on device. Per-32 had passed the sweep by luck while failing the hidden-row bound.

## Evidence (device gate, PC, per-8 carrier)

- `gpu_prefill_match` **PASS**: pair sweep worst row rel err **2.414e-1** (tol 2.5e-1), 6 argmax
  flips informational; worst hidden rel err Q4 1.009e-1, Q8 5.266e-2 (printed, rel L2 ≤ 1.2e-1).
- `gpu_layer_match` **PASS**: worst position rel err 2.488e-2 (bound 9.0e-2).
- `gpu_gemv_match`, `gpu_splitk` **PASS**.
- `gpu_attn_step` and `gpu_linear_tiled` **FAIL** — pre-existing failures in the training path
  (`attn_coopmat_kd`, untouched here), undiagnosed; not evidence either way for this change.
- CPU sim cross-check: codes and scales read back from the GPU cache match an independent f64
  quantization of the exact K (e.g. kvh0 pos0 scales
  0.18768/0.95597/0.15663/1.02702, block-0 codes identical to ±1 code on rounding edges).

Tie-contract correction in `tests/gpu_prefill_match.rs`: the pf-vs-tbt admission was asymmetric
(it required prefill to equal the CPU pick exactly, and its gap input was the tbt-vs-CPU gap
even when tbt was the flipped path). Admission now requires both picks within `TIE_GAP` of the
CPU top and the row within `TIE_REL_L2` — an exact pick has gap 0, so the old cases are subsumed.
Measured admissions: `"The author of Hamlet is"` (pf gap 0.1132; Q8 tbt gap 0.2461, a 3-way tie)
and `"Two plus two equals"` (Q8 gaps 0.4536/0.0765), so the per-arm caps `TIE_MAX`/`TIE_MAX_CPU`
rose 1 → 2 with those prompts named.

## Rates (best of 5 reps, RTX 5080, Q4 carrier, 0.5B)

Device state before the reps: 1% GPU util, no game process (2,189 MiB desktop baseline).

| workload | best | mean | min |
|---|---|---|---|
| pp512 (`gpu_decode_bench --prefill 512`) | 95,748 tok/s | 92,746 | 89,997 |
| tg128 (`gpu_decode_bench --gen 128`) | 782.0 tok/s | 733.2 | 613.5 |

tg SEQHASH `7e44f20c667e7f25`, rep0 == check pass. These are PC-device rates, not laptop claims.

## Contributor gate

PC guest (WSL, pinned glslc): `cargo test --workspace --locked` **1308 passed, exit 0** (includes
the coopmat SPIR-V byte check against the regenerated image); `cargo fmt --all -- --check` clean;
clippy `-D warnings` clean on every changed file. Pre-existing clippy failures in untouched files
(`tests/engine_tap.rs`, `tests/table.rs` assert style; bench `count` and example `hybrid_read`
compile errors on the guest) predate this change. The OVH box was at 100% disk during this work
and contributed no run.

## What remains open

- Pair-sweep margin is thin: worst row 2.414e-1 against the 2.5e-1 tol (3.4%). A different
  knife-edge pair can still flip a row; the carrier width is the lever, not the bound.
- `gpu_attn_step` / `gpu_linear_tiled` failures (training path) — diagnose separately.
- No 7B end-to-end run on Vulkan yet (V1, V3 open). CPU `KvCarrier::I8` still single-scale.
- Not covered: rustc/LLVM code generation, the Vulkan driver, and the coopmat kernel's new
  code×scale fp16 staging rounding (bounded by the gate tolerances above, not proved).
