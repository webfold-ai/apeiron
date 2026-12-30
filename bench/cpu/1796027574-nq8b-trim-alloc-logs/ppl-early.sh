#!/bin/bash
set -euo pipefail
cd ~/Workspace/apeiron-nq
export APEIRON_THREADS=8
{
  echo "== early-spared control, q6k skeleton, ctx 2048 $(date -u)"
  sha256sum target/release/examples/ppl ~/models/qwen3-8b/skeleton-q6k-q4kembed.gguf \
    ~/models/nq8b-v4-early/model.nqp ~/models/qwen3-8b/tokenizer.json ~/models/wiki.test.raw \
    ~/models/qwen3-8b/Qwen3-8B-Q4_K_M.gguf
  /usr/bin/time -f "wall %e s maxrss %M KB" target/release/examples/ppl \
    --model ~/models/qwen3-8b/skeleton-q6k-q4kembed.gguf \
    --pack ~/models/nq8b-v4-early/model.nqp \
    --tokenizer ~/models/qwen3-8b/tokenizer.json \
    --data ~/models/wiki.test.raw --tokens 2048 --skip 0 --ctx 2048 \
    --head-batch 16 --kernel q8act --second-half
} > ~/nq8b-ppl-early-2048.out 2>&1
cat ~/nq8b-ppl-early-2048.out
