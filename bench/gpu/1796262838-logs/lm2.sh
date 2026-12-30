#!/bin/bash
set -o pipefail
cd /root/apeiron-new
export CARGO_TARGET_DIR=/root/target-shared
cargo build --release --features gpu --locked 2>&1 | tail -2 || exit 1
cd tools/gpu-bench && touch src/main.rs && cargo build --release 2>&1 | tail -1 || exit 1
cp $CARGO_TARGET_DIR/release/gpu-bench /root/gpu-bench-lm || exit 1
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
run() { name=$1; shift; env DEC_PDL=0 "$@" /root/gpu-bench-lm $M --gen 128 --reps 1 --tmax 512 --tokenizer $T > /root/lm2-$name.log 2>&1; echo "$name rc=$?"; }
run control DEC_LM_Q6=0
run actq8 DEC_LM_Q6=0 DEC_LM_ACTQ=1 --prof
run q6 --prof
grep -H "BENCH\|SEQHASH\|prompt\|mismatch" /root/lm2-*.log
echo LM2DONE
