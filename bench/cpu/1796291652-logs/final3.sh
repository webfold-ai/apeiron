#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
set -u
BIN=$HOME_ROOT/Workspace/apeiron/serve/target/release/nq-serve
OUT=$HOME_ROOT/Workspace/apeiron/bench/cpu/1796291652-logs
run_model() {
  local M=$1 TAG=$2 PORT=$3 THREADS=$4
  local LOG=$OUT/final$TAG-server.log RSS=$OUT/final$TAG.rss
  : > "$LOG"; : > "$RSS"
  APEIRON_THREADS=$THREADS taskset -c 0-$((THREADS-1)) nice -n 10 "$BIN" --model "$M" \
    --bind 127.0.0.1:$PORT --model-name q$TAG --max-tokens 64 --prefix-mb 0 >"$LOG" 2>&1 &
  local pid=$!
  for _ in $(seq 1 900); do grep -q listening "$LOG" && break; kill -0 $pid 2>/dev/null || break; sleep 0.1; done
  ( while kill -0 $pid 2>/dev/null; do awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null >>"$RSS"; sleep 0.1; done ) & local smp=$!
  for i in 1 2 3; do
    sed "s/\"model\":\"[^\"]*\"/\"model\":\"q$TAG\"/" /tmp/opencode/final06-turn1.json > /tmp/opencode/final$TAG-run.json
    curl -sS -i --max-time 240 http://127.0.0.1:$PORT/v1/chat/completions \
      -H 'Content-Type: application/json' -d @/tmp/opencode/final$TAG-run.json \
      > "$OUT/final$TAG-run$i.http" 2>&1
  done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; kill $smp 2>/dev/null
  echo "== $TAG rss_peak_kb=$(sort -n "$RSS" | tail -1) samples=$(wc -l <"$RSS")"
  grep -E "template|loaded|listening|request" "$LOG" | tail -6
}
run_model $HOME_ROOT/models/qwen3-0.6b-q8/Qwen3-0.6B-Q8_0.gguf 06b 8107 4
run_model $HOME_ROOT/models/qwen15b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf 15b 8108 3
