#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
set -u
BIN=$HOME_ROOT/Workspace/apeiron/serve/target/release/nq-serve
M=$HOME_ROOT/models/qwen3-0.6b-q8/Qwen3-0.6B-Q8_0.gguf
OUT=$HOME_ROOT/Workspace/apeiron/bench/cpu/1796291652-logs
LOG=$OUT/final06-server.log
RSS=$OUT/final06.rss
: > "$LOG"; : > "$RSS"
APEIRON_THREADS=4 taskset -c 0-3 nice -n 10 "$BIN" --model "$M" \
  --bind 127.0.0.1:8106 --model-name q06i --max-tokens 64 --prefix-mb 0 >"$LOG" 2>&1 &
pid=$!
for _ in $(seq 1 900); do grep -q listening "$LOG" && break; kill -0 $pid 2>/dev/null || break; sleep 0.1; done
( while kill -0 $pid 2>/dev/null; do awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null >>"$RSS"; sleep 0.1; done ) & smp=$!

cat > /tmp/opencode/final06-turn1.json <<'EOF'
{
 "model":"q06i",
 "messages":[
  {"role":"system","content":"You are Old Marek, a fisherman in the coastal village of Reedbank. Reply in one short sentence, in character, with no reasoning."},
  {"role":"user","content":"What is biting today, Marek?"}],
 "max_tokens":48,"stop":["\n"]}
EOF
cat > /tmp/opencode/final06-turn2.json <<'EOF'
{
 "model":"q06i",
 "messages":[
  {"role":"system","content":"You are Old Marek, a fisherman in the coastal village of Reedbank. Reply in one short sentence, in character, with no reasoning."},
  {"role":"user","content":"What is biting today, Marek?"},
  {"role":"assistant","content":"Mackerel, if the tide turns."},
  {"role":"user","content":"Where should I cast?"}],
 "max_tokens":48,"stop":["\n"]}
EOF
cp /tmp/opencode/final06-turn1.json "$OUT/final06-turn1.request.json"
cp /tmp/opencode/final06-turn2.json "$OUT/final06-turn2.request.json"

curl -sS -i -X OPTIONS http://127.0.0.1:8106/v1/chat/completions \
  -H 'Origin: http://127.0.0.1:9000' -H 'Access-Control-Request-Method: POST' \
  > "$OUT/final06-options.http" 2>&1
curl -sS -i http://127.0.0.1:8106/v1/models/q06i > "$OUT/final06-model.http" 2>&1
curl -sS -i http://127.0.0.1:8106/v1/models/nope > "$OUT/final06-404.http" 2>&1
curl -sS -i --max-time 180 http://127.0.0.1:8106/v1/chat/completions \
  -H 'Content-Type: application/json' -d @/tmp/opencode/final06-turn1.json \
  > "$OUT/final06-turn1.http" 2>&1
curl -sS -i --max-time 180 http://127.0.0.1:8106/v1/chat/completions \
  -H 'Content-Type: application/json' -d @/tmp/opencode/final06-turn2.json \
  > "$OUT/final06-turn2.http" 2>&1

# The same turn 2 as SSE, request body saved beside the stream.
cp /tmp/opencode/final06-turn2.json "$OUT/final06-stream.request.json"
curl -sS -N --max-time 180 http://127.0.0.1:8106/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"q06i","messages":[{"role":"system","content":"You are Old Marek, a fisherman. Reply in one short sentence, in character, with no reasoning."},{"role":"user","content":"Where should I cast?"}],"max_tokens":48,"stop":["\n"],"stream":true}' \
  > "$OUT/final06-stream.sse" 2>&1

kill $pid 2>/dev/null; wait $pid 2>/dev/null; kill $smp 2>/dev/null
echo "rss_peak_kb=$(sort -n "$RSS" | tail -1) samples=$(wc -l <"$RSS")"
grep -E "template|loaded|warmup|listening|request|failed" "$LOG" | tail -10
