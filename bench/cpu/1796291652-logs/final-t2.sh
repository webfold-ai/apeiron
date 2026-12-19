#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
set -u
BIN=$HOME_ROOT/Workspace/apeiron/serve/target/release/nq-serve
OUT=$HOME_ROOT/Workspace/apeiron/bench/cpu/1796291652-logs
run_model() {
  local M=$1 TAG=$2 PORT=$3 THREADS=$4
  local LOG=$OUT/final$TAG-turn2-server.log
  : > "$LOG"
  APEIRON_THREADS=$THREADS taskset -c 0-$((THREADS-1)) nice -n 10 "$BIN" --model "$M" \
    --bind 127.0.0.1:$PORT --model-name q$TAG --max-tokens 64 --prefix-mb 0 >"$LOG" 2>&1 &
  local pid=$!
  for _ in $(seq 1 900); do grep -q listening "$LOG" && break; kill -0 $pid 2>/dev/null || break; sleep 0.1; done
  for i in 1 2 3; do
    sed "s/\"model\":\"[^\"]*\"/\"model\":\"q$TAG\"/" /tmp/opencode/final06-turn2.json > /tmp/opencode/final$TAG-t2.json
    cp /tmp/opencode/final$TAG-t2.json "$OUT/final$TAG-turn2-run$i.request.json"
    curl -sS -i --max-time 240 http://127.0.0.1:$PORT/v1/chat/completions \
      -H 'Content-Type: application/json' -d @/tmp/opencode/final$TAG-t2.json \
      > "$OUT/final$TAG-turn2-run$i.http" 2>&1
  done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "== $TAG turn 2"
  grep -E "request" "$LOG" | tail -3
}
run_model $HOME_ROOT/models/qwen3-0.6b-q8/Qwen3-0.6B-Q8_0.gguf 06b 8110 4
run_model $HOME_ROOT/models/qwen15b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf 15b 8111 3
