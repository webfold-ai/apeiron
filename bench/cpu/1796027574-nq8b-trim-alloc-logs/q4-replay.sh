#!/bin/bash
set -euo pipefail
cd ~/Workspace/apeiron-nq
export APEIRON_THREADS=8
Q=target/release/examples/quality
{
  echo "== Q4_K_M boolq replay, current quality binary, 100 items, ctx 2048 $(date -u)"
  sha256sum "$Q" ~/models/qwen3-8b/Qwen3-8B-Q4_K_M.gguf \
    ~/models/qwen3-8b/tokenizer.json bench/quality/items/boolq-100.jsonl
  /usr/bin/time -f "wall %e s maxrss %M KB" "$Q" \
    --model ~/models/qwen3-8b/Qwen3-8B-Q4_K_M.gguf \
    --tokenizer ~/models/qwen3-8b/tokenizer.json \
    --items bench/quality/items/boolq-100.jsonl \
    --out "$HOME/q4-replay-boolq.jsonl" \
    --ctx 2048 --head-batch 16 --kernel q8act
  echo "== done $(date -u)"
} > ~/q4-replay.out 2>&1
