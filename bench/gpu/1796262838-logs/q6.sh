#!/bin/bash
set -o pipefail
cd /root/apeiron-new
export CARGO_TARGET_DIR=/root/target-shared
cargo build --release --features gpu --locked 2>&1 | tail -3 || exit 1
cd tools/gpu-bench && touch src/main.rs && cargo build --release 2>&1 | tail -2 || exit 1
cp $CARGO_TARGET_DIR/release/gpu-bench /root/gpu-bench-q6 || exit 1
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
env DEC_PDL=0 DEC_PROF=5 /root/gpu-bench-q6 $M --gen 128 --reps 2 --tmax 512 --tokenizer $T > /root/q6-7b.log 2>&1
echo "7b rc=$?"
env DEC_PDL=3 /root/gpu-bench-q6 /root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --gen 128 --reps 2 --tmax 512 --tokenizer /root/models/qwen25-05b-tokenizer.json > /root/q6-05b.log 2>&1
echo "05b rc=$?"
grep -H "BENCH\|SEQHASH\|mismatch\|prompt" /root/q6-7b.log /root/q6-05b.log
echo Q6DONE
