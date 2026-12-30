#!/bin/sh
HOME_ROOT=${HOME_ROOT:-$HOME}
# The i8 KV carrier at 2k (three runs) and its PPL cost at ctx 512.
cd $HOME_ROOT/Workspace/apeiron
LOG=bench/cpu/2026-12-01-20tps-logs
MODEL=$HOME_ROOT/models/arelath/nq8b/skeleton-q6k-q4kembed.gguf
PACK=$HOME_ROOT/models/arelath/nq8b-v4-s0/model.nqp
TOK=$HOME_ROOT/models/arelath/nq8b/tokenizer.json
TEST=$HOME_ROOT/models/wikitext2/wikitext-2-raw/wiki.test.raw
export APEIRON_THREADS=4

for r in 1 2 3; do
  APEIRON_KV_CARRIER=i8 /usr/bin/time -v ./target/release/examples/phase_split \
    --model "$MODEL" --pack "$PACK" --prefix 2048 --steps 16 \
    > "$LOG/split-i8-r$r.log" 2>&1 || echo "STEP 4.$r FAILED $?" >> "$LOG/seq.log"
done

/usr/bin/time -v ./target/release/examples/ppl --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" \
  --data "$TEST" --tokens 1024 --ctx 512 > "$LOG/ppl-f32.log" 2>&1 \
  || echo "STEP 5a FAILED $?" >> "$LOG/seq.log"
APEIRON_KV_CARRIER=i8 /usr/bin/time -v ./target/release/examples/ppl --model "$MODEL" --pack "$PACK" \
  --tokenizer "$TOK" --data "$TEST" --tokens 1024 --ctx 512 > "$LOG/ppl-i8.log" 2>&1 \
  || echo "STEP 5b FAILED $?" >> "$LOG/seq.log"
echo DONE >> "$LOG/seq.log"
