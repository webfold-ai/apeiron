#!/bin/bash
set -euo pipefail
cd ~/Workspace/apeiron-nq
export APEIRON_THREADS=8
Q=target/release/examples/quality
MODEL=~/models/qwen3-8b/skeleton-q6k-q4kembed.gguf
TOK=~/models/qwen3-8b/tokenizer.json
G=~/models/qwen3-8b/Qwen3-8B-Q4_K_M.gguf
{
  echo "== Q4_K_M 0-shot replay, current quality binary, five tasks left, ctx 2048 $(date -u)"
  sha256sum "$Q" "$G" "$TOK" bench/quality/items/*-100.jsonl
  for t in piqa hellaswag winogrande arc_easy arc_challenge; do
    echo "== $t $(date -u)"
    /usr/bin/time -f "wall %e s maxrss %M KB" "$Q" \
      --model "$G" --tokenizer "$TOK" \
      --items "bench/quality/items/$t-100.jsonl" \
      --out "$HOME/q4-replay-$t.jsonl" \
      --ctx 2048 --head-batch 16 --kernel q8act
    echo "== $t done $(date -u)"
  done
  echo "== done $(date -u)"
} > ~/q4-replay-rest.out 2>&1
