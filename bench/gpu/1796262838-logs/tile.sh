#!/bin/bash
cd /root/apeiron-new
export CARGO_TARGET_DIR=/root/target-shared
cargo build --release --features gpu --locked 2>&1 | tail -2 || exit 1
cd tools/gpu-bench && touch src/main.rs && cargo build --release 2>&1 | tail -1 || exit 1
cp $CARGO_TARGET_DIR/release/gpu-bench /root/gpu-bench-tile || exit 1
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
for t in 128x2 64x4 32x8 256x1; do
  env DEC_PDL=0 DEC_TILE=$t DEC_PROF=5 /root/gpu-bench-tile $M --gen 128 --reps 2 --tmax 512 --tokenizer $T > /root/tile-$t.log 2>&1
  echo "done $t $(grep BENCH /root/tile-$t.log | tail -1)"
done
echo TILE_DONE
