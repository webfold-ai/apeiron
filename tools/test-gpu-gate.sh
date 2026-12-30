#!/usr/bin/env bash
# Control tests for the gate's interpretation of Cargo results. No device required.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/models/gguf" "$tmp/bin"
export APEIRON_MODELS="$tmp" PATH="$tmp/bin:$PATH"
cat > "$tmp/bin/spirv-val" <<'MOCK'
#!/usr/bin/env bash
echo "validator control"
MOCK
cat > "$tmp/bin/cargo" <<'MOCK'
#!/usr/bin/env bash
echo "$*" >> "$APEIRON_MODELS/calls"
if [[ "$*" == *"--test parattt_decode "* ]]; then
    case "$CONTROL" in
        empty) echo 'test result: ok. 0 passed; 0 failed'; exit 0 ;;
        missing) echo 'SKIP: No Vulkan device present' ;;
        cpu) echo 'device: llvmpipe [type cpu, vendor 0x10005]' ;;
        failed) exit 101 ;;
        *) echo 'device: sample [type discrete, vendor 0x0000]' ;;
    esac
fi
echo 'test result: ok. 1 passed; 0 failed'
MOCK
chmod +x "$tmp/bin/"*
run() {
    local rc=0
    CONTROL="$1" tools/gpu-correctness-gate.sh > "$tmp/log" 2>&1 || rc=$?
    if [[ $rc != "$2" ]] || ! grep -Fq "$3" "$tmp/log"; then
        cat "$tmp/log" >&2
        echo "unexpected gate result for $1" >&2
        exit 1
    fi
    echo "ok $1"
}
run fixture 1 'no model fixture'
touch "$tmp/models/gguf/qwen05b-Q4_K_M.gguf"
run complete 0 'GPU correctness gate: passed'
grep -Fq -- '--features gpu --test q5_k_moe_gemv ' "$tmp/calls"
grep -Fq -- '--features gpu --test parattt_decode -- --exact decode_kernel_matches_cpu' "$tmp/calls"
run empty 1 'did not run any passing tests'
run missing 1 'skipped because Vulkan was unavailable'
run cpu 1 'did not report a hardware Vulkan device'
run failed 1 'exit 101'
