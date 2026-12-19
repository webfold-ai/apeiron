#!/bin/bash
set -e
cd ~/Workspace/apeiron-nq
export APEIRON_THREADS=8
{
  echo "== r64 pack, q6k skeleton, ctx 2048 $(date -u)"
  sha256sum target/release/examples/ppl ~/models/qwen3-8b/skeleton-q6k-q4kembed.gguf \
    ~/models/nq8b-v4-r64/model.nqp ~/models/qwen3-8b/tokenizer.json ~/models/wiki.test.raw
  /usr/bin/time -f "wall %e s maxrss %M KB" target/release/examples/ppl \
    --model ~/models/qwen3-8b/skeleton-q6k-q4kembed.gguf \
    --pack ~/models/nq8b-v4-r64/model.nqp \
    --tokenizer ~/models/qwen3-8b/tokenizer.json \
    --data ~/models/wiki.test.raw --tokens 2048 --skip 0 --ctx 2048 \
    --head-batch 16 --kernel q8act --second-half
} > ~/nq8b-ppl-r64-q6k-2048.out 2>&1
cat ~/nq8b-ppl-r64-q6k-2048.out
