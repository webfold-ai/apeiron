#!/usr/bin/env bash
# The GPU correctness gate. Runs every device test that scores a kernel against an oracle, on a host
# that has a Vulkan device, and fails if any of them diverges.
#
# Why this file exists: `nous/tests/gpu_prefill_match.rs` scores prefill against the CPU exact engine but
# it is `#[ignore]`d, and no gate, script or CI job ever invoked it, so an unmeasured engine looked
# green. A correctness test nobody runs is not a correctness test. This is the one command that runs
# them, and it is the command a receipt for a GPU change quotes.
#
# The tests compare by relative error on the value (logit row, hidden row), never by token identity
# (AGENTS.md § Gates, "Compare numerics with tolerances"): a differently-broken tie is expected.
#
#   tools/gpu-correctness-gate.sh [--model <gguf>] [--tokenizer <json>] [--allow-missing-model]
#
# The fixture is found through `APEIRON_MODELS` (see `engine::testdata::model_path`); with
# `--model` its directory and the tokenizer are staged under the layout the tests expect.
#
# A missing model is a FAILURE of this gate, never a skip (Orca item 909 defect 9): every
# model-gated test here prints `SKIP` and passes without its fixture, so a dangling fixture made
# the suite green with `gpu_gemv_match`, `gpu_layer_match`, `gpu_prefill_match`,
# `gpu_unroll_identity` and the decode-chart tests never running. The gate refuses to start
# without `models/gguf/qwen05b-Q4_K_M.gguf`, and a `SKIP` that names the model fails its row.
# `--allow-missing-model` turns the model-gated rows off for a host that has no fixture; the gate
# then says so in its output, row by row.
#
# The validator rows (`simt_spirv_val`, `attn_read_spirv_val`, the dial validation inside
# `gpu_pq2_gemv`) need the pinned `spirv-val` beside the pinned `glslc` (`tools/fetch-glslc.sh`
# puts both on PATH); without it the gate refuses to start too (Orca item 909 defect 6).
#
# ParaTTT reports the Vulkan device selected by the loader. A CPU driver can
# check numerical parity locally, but it cannot satisfy the GPU release gate.
set -uo pipefail

MODEL=""
TOK=""
ALLOW_MISSING_MODEL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --tokenizer) TOK="$2"; shift 2 ;;
    --allow-missing-model) ALLOW_MISSING_MODEL=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 1

if [ -n "$MODEL" ]; then
  root=$(dirname "$MODEL")
  mkdir -p models/gguf models/qwen2.5-0.5b
  [ -f models/gguf/qwen05b-Q4_K_M.gguf ] || cp "$MODEL" models/gguf/qwen05b-Q4_K_M.gguf
  if [ -n "$TOK" ] && [ ! -f models/qwen2.5-0.5b/tokenizer.json ]; then
    cp "$TOK" models/qwen2.5-0.5b/tokenizer.json
  fi
  export APEIRON_MODELS="$PWD"
  echo "fixture: $root -> $PWD/models (APEIRON_MODELS=$APEIRON_MODELS)"
fi

# The fixture the model-gated tests open (`engine::testdata::model_path`): `APEIRON_MODELS` or
# `$HOME`, then `models/gguf/qwen05b-Q4_K_M.gguf`. Absent: the gate fails before it builds, unless
# the row was turned off by name.
MODELS_ROOT="${APEIRON_MODELS:-$HOME}"
FIXTURE="$MODELS_ROOT/models/gguf/qwen05b-Q4_K_M.gguf"
if [ ! -f "$FIXTURE" ]; then
  if [ -n "$ALLOW_MISSING_MODEL" ]; then
    echo "== fixture: MISSING ($FIXTURE) and --allow-missing-model given: the model-gated rows SKIP by request"
  else
    echo "GPU correctness gate: FAILED before the build - no model fixture at $FIXTURE"
    echo "  (APEIRON_MODELS is ${APEIRON_MODELS:-unset}; pass --model <gguf> or stage the fixture;"
    echo "   --allow-missing-model turns the model-gated rows off and says so)"
    exit 1
  fi
else
  echo "== fixture: $FIXTURE"
fi

# The pinned validator, named: every emitted module is re-validated with it on every run.
if ! command -v spirv-val >/dev/null 2>&1; then
  echo "GPU correctness gate: FAILED before the build - spirv-val is not on PATH"
  echo "  (tools/fetch-glslc.sh extracts the pinned glslc and spirv-val from the pinned SDK)"
  exit 1
fi
echo "== validator: $(spirv-val --version | head -1)"

# Compile only the named targets. A workspace-wide --tests build also links
# unrelated integration tests and the full library test harness.
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"

# Every test that compares a device kernel with a CPU oracle. Add a test here when you add one; the
# list is explicit so a new device test cannot be silently unrouted.
TESTS=(
  parattt_decode         # the ParaTTT decode kernel vs the Q32.32 CPU definition
  gpu_prefill_match      # whole-model prefill vs CPU exact, incl. the ordered-pair sweep
  gpu_unroll_identity    # the DEC_UNROLL fold unroll: u=1 vs u=2 logit rows, bit for bit
  gpu_layer_match        # one layer: device vs CPU dequantised reference
  gpu_gemv_match         # DP4A chart GEMV vs the mirrored chart
  gpu_attn_step          # attention step vs reference
  gpu_linear_tiled       # tiled linear vs reference
  gpu_splitk             # split-K reduce vs the serial sum
  gpu_pq2_offset         # the PQ2 as-stored family: dynamic offsets vs static, chunk vs copied chunk, batch vs gemv under DM32
  gpu_iq2_iq1_offset     # the IQ2/IQ1 as-stored carriers: dynamic offsets vs static, chunk vs copied chunk, both kernels
  gpu_iq3_iq1m_offset    # the IQ3_XXS / IQ3_S / IQ1_M as-stored carriers: the same item 714 entry
  gpu_q5_k_offset        # the Q5_K as-stored carrier: the same item 714 entry (item 728)
  q5_k_moe_gemv          # the Q5_K MoE DP4A kernel on real expert rows: the exact fold, the CPU carrier, the dense kernel bit for bit (item 758)
  gpu_attn_read_exact    # the pinned exp on the device vs the host over every binary32 pattern; the device attention read (the f32 carrier and the int8/int4/f16 device planes) bit-identical to the host twin with the pin on the real Bonsai rows, the differences localized (Orca item 720 / item 723)
  gpu_pq2_coopmat        # the PQ2_0 carrier through the cooperative-matrix int8 GEMM: integer face bit for bit vs the as-stored gemv, f32 face bounded vs f64; the tail vs the padded 64-token tile
  gpu_fold_batch         # the fold's batch forms (item 720): one dispatch a kernel over the chunk vs the per-row dispatches, the Q32.32 words and the f32 out bit for bit
  gpu_gdn_tail_batch     # the GDN tail's row-batched kernels vs the per-row kernels, the readout, the state and the conv history bit for bit
  gpu_pq2_gemv           # the PQ2_0 gemv's dials (Orca item 749): integer face bit for bit vs the default kernel on the real Bonsai rows, f32 face bit-identical or bounded; the occupancy measured; the dial modules through spirv-val
  simt_spirv_val         # every emitted simt module (the twelve ops, the carriers' GEMVs, the rmsnorm) through the pinned spirv-val; a corrupt module refused (Orca item 909 defect 6)
  attn_read_spirv_val    # every emitted nn module (the attention read, the pinned exp, the Q32 glue, the deltanet rows) through the pinned spirv-val (Orca item 909 defect 6)
)

# Counting pins: the same device tests with the f32-expansion counter compiled in (feature
# `expand-count`). A pin reads a real shard and SKIPs, counted as a pass, when it is not set.
PINS=(
  iq2_iq1_chain_pin      # the IQ2/IQ1 tensors through the chain loader and both kernels expand nothing
  iq3_iq1m_chain_pin     # the IQ3_XXS / IQ3_S / IQ1_M tensors through the chain loader and both kernels expand nothing
  q5_k_chain_pin         # the Q5_K tensors of both chain files through the DP4A chain loader and both kernels expand nothing (item 728)
  q5_k_moe_gemv          # the Q5_K MoE DP4A kernel and the dense kernel on real expert rows expand nothing (item 758)
  q5_k_whole_file_dp4a   # the whole-file fact on the DP4A table: every type of a chain file served as stored (item 728)
  q5_k_chart_native_pin  # the Q5_K tensors through both chart_native faces (CPU): bit-identical to llama.cpp's dequantize_row_q5_K, 0 f32 expansions (item 726)
  gpu_pq2_gemv           # the PQ2_0 gemv's dial modules and dispatches expand nothing (Orca item 749)
)

fail=0
run_test() {
  local t=$1 features=$2 needs_model=${3:-0}
  if [ ! -f "nous/tests/$t.rs" ]; then
    echo "   FAIL: missing test source nous/tests/$t.rs"
    fail=1
    return 1
  fi
  echo "== $t"
  # Include ignored oracle tests. A successful Cargo exit can still mean zero tests
  # or a missing Vulkan device, so require evidence that this row actually ran.
  local out
  local selection=(--include-ignored)
  if [ "$t" = parattt_decode ]; then
    selection=(--exact decode_kernel_matches_cpu)
  fi
  out=$(cargo test --release --locked -p nous --features "$features" --test "$t" -- "${selection[@]}" --nocapture 2>&1)
  local rc=$?
  echo "$out" | grep -E "test result|SKIP|device: |spirv-val:|panicked|assertion|MISMATCH|diverges" | sed 's/^/   /'
  if [ $rc -ne 0 ]; then
    tail -n 20 <<<"$out"
    echo "   FAIL: $t (exit $rc)"
    fail=1
  fi
  if ! grep -Eq 'test result: ok\. [1-9][0-9]* passed' <<<"$out"; then
    echo "   FAIL: $t did not run any passing tests"
    fail=1
  fi
  if grep -Eiq 'SKIP.*no Vulkan device' <<<"$out"; then
    echo "   FAIL: $t skipped because Vulkan was unavailable"
    fail=1
  fi
  if [ "$t" = parattt_decode ] && ! grep -Eq 'device: .*\[type (integrated|discrete|virtual),' <<<"$out"; then
    echo "   FAIL: ParaTTT did not report a hardware Vulkan device"
    fail=1
  fi
  # A skip that names the model is a failure of the gate, not a pass of the row (defect 9): the
  # fixture is present (checked above), so a test that still cannot find it is broken. Only the
  # oracle rows are held to it: the counting pins read other shards (GSQ_IQ_GGUF, Q5_K_GGUF) and
  # keep their counted-as-a-pass skip when those are not set.
  if [ "$needs_model" = 1 ] && [ -z "$ALLOW_MISSING_MODEL" ] &&
     grep -qE "SKIP.*([Mm]odel file|model not found|model or tokenizer|model fixture|decode walk|Failed to open GGUF)" <<<"$out"; then
    echo "   FAIL: $t skipped on a missing model (the fixture is staged; the test's lookup is broken)"
    fail=1
  fi
}
for t in "${TESTS[@]}"; do run_test "$t" gpu 1; done
for t in "${PINS[@]}"; do run_test "$t" gpu,expand-count; done

if [ $fail -ne 0 ]; then
  echo
  echo "GPU correctness gate: FAILED (see the tests above)"
  exit 1
fi
echo
if [ -n "$ALLOW_MISSING_MODEL" ] && [ ! -f "$FIXTURE" ]; then
  echo "GPU correctness gate: partial run without the model fixture"
else
  echo "GPU correctness gate: passed"
fi
