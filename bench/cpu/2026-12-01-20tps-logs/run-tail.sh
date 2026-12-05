#!/bin/sh
# Runs after the i8 sequence: the exactness A/B, then the 2k-context PPL pair.
cd /home/lucas/Workspace/apeiron
LOG=bench/cpu/2026-12-01-20tps-logs
while kill -0 884597 2>/dev/null; do sleep 10; done
echo TAIL_START >> "$LOG/seq.log"
sh bench/cpu/2026-12-01-20tps-logs/run-tile.sh

MODEL=/home/lucas/models/arelath/nq8b/skeleton-q6k-q4kembed.gguf
PACK=/home/lucas/models/arelath/nq8b-v4-s0/model.nqp
TOK=/home/lucas/models/arelath/nq8b/tokenizer.json
TEST=/home/lucas/models/wikitext2/wikitext-2-raw/wiki.test.raw
export APEIRON_THREADS=4

/usr/bin/time -v ./target/release/examples/ppl --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" \
  --data "$TEST" --tokens 2048 --ctx 2048 > "$LOG/ppl-2k-f32.log" 2>&1 \
  || echo "PPLa FAILED: $?" >> "$LOG/seq.log"
APEIRON_KV_CARRIER=i8 /usr/bin/time -v ./target/release/examples/ppl --model "$MODEL" --pack "$PACK" \
  --tokenizer "$TOK" --data "$TEST" --tokens 2048 --ctx 2048 > "$LOG/ppl-2k-i8.log" 2>&1 \
  || echo "PPLb FAILED: $?" >> "$LOG/seq.log"
echo PPL2K_DONE >> "$LOG/seq.log"
