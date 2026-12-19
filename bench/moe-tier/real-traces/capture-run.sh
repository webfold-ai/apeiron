#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
# Instrumented real-trace capture on twn-desktop-liam (PeeWee-lane protocol).
# Staged 2026-12-08; runs only after the serving lane releases the desktop and
# names the head (peewee/vram-pool caeee854 or later). Builds on the desktop
# only; never on twnlpt01. 4 jobs, nice 10, one build, one loaded model.
set -euo pipefail

BOX_REPO=$HOME_ROOT/factory/peewee-omniguous.git
HEAD=${1:-caeee854}
TREE=~/src/webfold/omnigenous
MODEL=/srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
LOG=~/real-trace-capture.log
SCOPE="systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0"

cd "$TREE"
git fetch "ctown-admin@10.0.63.10:$HOME_ROOT/factory/peewee-omniguous.git" peewee/vram-pool
git checkout -q -B twn-lloyd/trace-capture "$HEAD"

export PATH="$HOME/.cargo/bin:$PATH"
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR=target-native
nice -n 10 cargo build --release -p peregrine --example qwen4_serve 2>&1 | tail -3

# Tier ladder: 50 MiB/layer tier0, 96 MiB/layer tier1 (both per-layer), pool on.
export SERVEFOLD_MOE_TIERS=100663296
export SERVEFOLD_MOE_TIER0_BYTES=52428800
export SERVEFOLD_VRAM_POOL=1
export SERVEFOLD_VRAM_POOL_BYTES=4294967296
# Vulkan under sudo must pin the NVIDIA ICD (vkCreateDevice -8 on the Radeon iGPU otherwise).
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json

"$SCOPE" bash -c '
  ./target-native/release/examples/qwen4_serve '"$MODEL"' > '"$LOG"' 2>&1 &
  SRV=$!
  # watcher: kill the server if available memory drops under 2 GiB
  ( while kill -0 $SRV 2>/dev/null; do
      avail=$(free -m | awk "NR==2{print \$7}")
      [ "$avail" -lt 2000 ] && { echo "[watcher] available ${avail}MiB < 2000, killing" >> '"$LOG"'; kill $SRV; }
      sleep 2
    done ) &
  WATCH=$!
  sleep 75   # load completes (~35-45 s tiered)
  for i in 1 2 3 4 5 6 7 8 9 10; do
    curl -s --max-time 120 http://127.0.0.1:8090/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"Trace prompt $i: The capital of France is\"}],\"max_tokens\":24}" \
      | head -c 200 >> '"$LOG"'
    echo >> '"$LOG"'
  done
  kill $SRV 2>/dev/null || true
  kill $WATCH 2>/dev/null || true
'
echo "capture window done; harvest:"
journalctl --user --since "-10 min" --no-pager | grep -E "moe-tiers|fetched" > bench/moe-tier/real-traces/capture-journal.txt
wc -l bench/moe-tier/real-traces/capture-journal.txt
