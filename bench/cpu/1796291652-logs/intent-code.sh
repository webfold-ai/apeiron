#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
set -u
BIN=$HOME_ROOT/Workspace/apeiron/serve/target/release/nq-serve
M=$HOME_ROOT/models/qwen15b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
OUT=$HOME_ROOT/Workspace/apeiron/bench/cpu/1796291652-logs
LOG=$OUT/final-intent-server.log
: > "$LOG"
rm -rf /tmp/opencode/intent-code && mkdir -p /tmp/opencode/intent-code
APEIRON_THREADS=3 taskset -c 0-2 nice -n 10 "$BIN" --model "$M" \
  --bind 127.0.0.1:8109 --model-name npc15 --max-tokens 192 --prefix-mb 0 >"$LOG" 2>&1 &
pid=$!
for _ in $(seq 1 900); do grep -q listening "$LOG" && break; kill -0 $pid 2>/dev/null || break; sleep 0.1; done
head -5 "$LOG"
t0=$(date +%s)
INTENT_LOCAL_BASE_URL=http://127.0.0.1:8109/v1 INTENT_TIMEOUT_SECS=900 \
  intent agent -p "Write a Rust function that returns the sum of a slice of i64." \
  --model local/npc15 --work /tmp/opencode/intent-code > "$OUT/final-intent-client.log" 2>&1
code=$?
t1=$(date +%s)
echo "intent_exit=$code intent_wall_s=$((t1 - t0))" >> "$OUT/final-intent-client.log"
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo "intent_exit=$code wall=$((t1 - t0))"
tail -12 "$OUT/final-intent-client.log"
grep -E "template|loaded|request|failed" "$LOG" | tail -6
