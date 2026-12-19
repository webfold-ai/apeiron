#!/bin/bash
set -euo pipefail
cd ~/Workspace/apeiron-nq
export APEIRON_THREADS=8
Q=target/release/examples/quality
MODEL=~/models/qwen3-8b/skeleton-q6k-q4kembed.gguf
PACK=~/models/nq8b-v4k33/model.nqp
TOK=~/models/qwen3-8b/tokenizer.json
{
  echo "== untrimmed 1.018855 control 0-shot, 100-item systematic half, ctx 2048 $(date -u)"
  sha256sum "$Q" "$MODEL" "$PACK" "$TOK" bench/quality/items/*-100.jsonl
  for t in boolq piqa hellaswag winogrande arc_easy arc_challenge; do
    echo "== $t $(date -u)"
    /usr/bin/time -f "wall %e s maxrss %M KB" "$Q" \
      --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" \
      --items "bench/quality/items/$t-100.jsonl" \
      --out "$HOME/q2-ctrl-$t.jsonl" \
      --ctx 2048 --head-batch 16 --kernel q8act
    echo "== $t done $(date -u)"
  done
  echo "== all done $(date -u)"
} > ~/q2-ctrl.out 2>&1
