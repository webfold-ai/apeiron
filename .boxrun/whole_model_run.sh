#!/bin/sh
HOME_ROOT=${HOME_ROOT:-$HOME}
# The box root is FULL (other jobs), so this script is piped over stdin (no file write)
# and the export goes to RAM-backed tmpfs (/dev/shm, 36 GB). The example binary is
# already built in $HOME_ROOT/factory/.target/apeiron-rt.
set -u
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$HOME_ROOT/factory/.target/apeiron-rt
BOXDIR=$HOME_ROOT/factory/apeiron-rt
SRC=$HOME_ROOT/models/roundtrip/qwen2.5-0.5b-instruct
OUT=/dev/shm/rt_full
mkdir -p "$OUT"
echo "=== whole-model round-trip (background) ==="
nohup "$CARGO_TARGET_DIR/release/examples/checkpoint_roundtrip" \
  --input "safetensors:$SRC" --out "$OUT" --all --calib-rows 512 --seed 7 --threads 8 \
  > /dev/shm/rt_full.log 2>&1 &
echo "pid $!"
sleep 60
tail -n 4 /dev/shm/rt_full.log
wc -l "$OUT/rows.jsonl" 2>/dev/null || true
df -h /dev/shm | tail -1
