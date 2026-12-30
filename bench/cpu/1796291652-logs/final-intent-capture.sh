#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
# I1 capture: Intent's full assembled prompt through serve/, with the served request body teed.
# Writes final-intent-{server,client}.log, -request.txt and -events.jsonl beside this script.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${NQ_SERVE:-$HOME_ROOT/Workspace/apeiron/serve/target/release/nq-serve}
M=${MODEL:-$HOME_ROOT/models/qwen15b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf}
WORK=${WORK:-/tmp/opencode/intent-code}
OUT=$HERE
LOG=$OUT/final-intent-server.log
: > "$LOG"
: > "$OUT/final-intent-request.txt"
rm -rf "$WORK" && mkdir -p "$WORK"
APEIRON_THREADS=3 taskset -c 0-2 nice -n 10 "$BIN" --model "$M" \
  --bind 127.0.0.1:8113 --model-name npc15 --max-tokens 192 --prefix-mb 0 >"$LOG" 2>&1 &
pid=$!
for _ in $(seq 1 900); do grep -q listening "$LOG" && break; kill -0 $pid 2>/dev/null || break; sleep 0.1; done
python3 "$HERE/final-intent-tee.py" 8114 8113 "$OUT/final-intent-request.txt" &
ppid=$!
sleep 0.3
t0=$(date +%s)
INTENT_LOCAL_BASE_URL=http://127.0.0.1:8114/v1 INTENT_TIMEOUT_SECS=900 \
  intent agent -p "Write a Rust function that returns the sum of a slice of i64." \
  --model local/npc15 --work "$WORK" >"$OUT/final-intent-client.log" 2>&1
code=$?
t1=$(date +%s)
echo "intent_exit=$code intent_wall_s=$((t1 - t0))" >>"$OUT/final-intent-client.log"
cp "$WORK/.intent/events.jsonl" "$OUT/final-intent-events.jsonl"
kill $ppid 2>/dev/null; wait $ppid 2>/dev/null
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo "intent_exit=$code wall=$((t1 - t0))"
tail -8 "$OUT/final-intent-client.log"
grep -E "template|loaded|request|failed" "$LOG" | tail -4
ls -l "$OUT/final-intent-request.txt"
