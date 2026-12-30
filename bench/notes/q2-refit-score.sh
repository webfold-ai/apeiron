#!/bin/bash
# Scores the refit pack on the box against the same-binary Q4 denominator. Runs under
# `~/bin/adg run --` (8 threads, the box's cap). Usage:
#   q2-refit-score.sh <pack.nqp> <outdir>
# Writes <outdir>/score.out, the six <task>.jsonl files and the quality-compare table.
set -euo pipefail
PACK=${1:?usage: q2-refit-score.sh <pack.nqp> <outdir>}
OUT=${2:?usage: q2-refit-score.sh <pack.nqp> <outdir>}
cd "$HOME/Workspace/apeiron-nq"
mkdir -p "$OUT"
export APEIRON_THREADS=8
SKEL=$HOME/models/qwen3-8b/skeleton-q6k-q4kembed.gguf
TOK=$HOME/models/qwen3-8b/tokenizer.json
DATA=$HOME/models/wiki.test.raw
Q4=$HOME/models/qwen3-8b/Qwen3-8B-Q4_K_M.gguf
{
  echo "== refit score $(date -u)"
  sha256sum target/release/examples/ppl target/release/examples/quality "$SKEL" "$PACK" \
    "$TOK" "$DATA" "$Q4"
  echo "== ppl refit $(date -u)"
  /usr/bin/time -f "wall %e s maxrss %M KB" target/release/examples/ppl \
    --model "$SKEL" --pack "$PACK" --tokenizer "$TOK" \
    --data "$DATA" --tokens 2048 --skip 0 --ctx 2048 \
    --head-batch 16 --kernel q8act --second-half
  echo "== ppl q4 $(date -u)"
  /usr/bin/time -f "wall %e s maxrss %M KB" target/release/examples/ppl \
    --model "$Q4" --tokenizer "$TOK" \
    --data "$DATA" --tokens 2048 --skip 0 --ctx 2048 \
    --head-batch 16 --kernel q8act --second-half
  for t in boolq piqa hellaswag winogrande arc_easy arc_challenge; do
    echo "== $t $(date -u)"
    /usr/bin/time -f "wall %e s maxrss %M KB" target/release/examples/quality \
      --model "$SKEL" --pack "$PACK" --tokenizer "$TOK" \
      --items "bench/quality/items/$t-100.jsonl" --out "$OUT/$t.jsonl" \
      --ctx 2048 --head-batch 16 --kernel q8act
  done
  echo "== compare $(date -u)"
  python3 tools/quality-compare.py \
    --nq "$OUT"/*.jsonl \
    --q4 bench/cpu/1796027574-nq8b-trim-alloc-logs/q4-replay-*.jsonl
  echo "== done $(date -u)"
} > "$OUT/score.out" 2>&1
cat "$OUT/score.out"
