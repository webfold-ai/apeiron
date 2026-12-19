#!/bin/bash
# Item 672: wait for a free-memory window on the RTX 3060, then run the GpuDecode
# decode row. The two live programme lanes hold the card under their own item
# locks, so the wait is the coordination; this item's lock is taken for the run.
set -u
cd "$HOME/factory/item672-patterns" || exit 1
B=$(ls -t .target/release/deps/gpu_decode_step-* | grep -v '\.d$' | head -1)
LOG="$HOME/factory/item672-patterns/.item-672/gpu/decode-step.log"
WAIT="$HOME/factory/item672-patterns/.item-672/gpu/wait.log"
: > "$WAIT"
for i in $(seq 1 80); do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  echo "$(date -u +%FT%TZ) free=${f}MiB" >> "$WAIT"
  [ "$f" -ge 1500 ] && break
  sleep 30
done
echo "=== run at $(date -u +%FT%TZ) free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) ===" >> "$LOG"
flock -o -w 900 "$HOME/factory/item672-patterns/gpu.lock" -c \
  "APEIRON_MODELS=$HOME/factory/peewee-models APEIRON_GPU_CPU_TOKENS=1 timeout 1800 '$B' --ignored --nocapture test_gpu_decode_step_q4" >> "$LOG" 2>&1
echo DONE >> "$LOG"
