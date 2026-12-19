#!/bin/bash
# Q2 refit campaign on the GCP L4, run as `lucas` on the host. The layer-0 preflight has already
# written l0/done and pack-l0.nqp; the block stage reuses them. ITERATION is the measured sum of
# one outer ADMM iteration over every fitted linear, from the preflight's block wall:
#   iteration-seconds = block_wall / 400 * 36
# Usage: q2-refit-full.sh <iteration-seconds> [cap-hours]
set -euo pipefail
ITER=${1:?usage: q2-refit-full.sh <iteration-seconds> [cap-hours]}
CAP=${2:-60}
exec >> "$HOME/q2-stages.log" 2>&1
set -x
cd "$HOME/apeiron"
export DISPLAY=:99
export RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
export PATH="$CARGO_HOME/bin:$PATH"
ROOT=$HOME/nq-q2
python3 tools/fit-budget.py --iteration-seconds "$ITER" --iters 400 --cap-hours "$CAP"
tools/nq_campaign.sh \
  --model "$HOME/models/qwen3-8b-base-bf16.gguf" \
  --skeleton "$HOME/models/qwen3-8b/skeleton-q6k-q4kembed.gguf" \
  --base "$ROOT/calib.s128.kld" \
  --cache "$ROOT/cache" \
  --dump "$ROOT/dump" \
  --loop "$ROOT/loop" \
  --tag nq-100 \
  --tokenizer "$HOME/models/qwen3-8b/tokenizer.json" \
  --data "$HOME/wiki.test.raw" \
  --samples 128 --nctx 2048 --iters 400 --epochs 8 \
  --stages block,kd,ppl --blocks 0..36 \
  --iteration-seconds "$ITER" --cap-hours "$CAP" \
  --tokens 2048 --ctx 2048 --second-half --head-batch 16
echo "== full campaign done $(date -u)"
