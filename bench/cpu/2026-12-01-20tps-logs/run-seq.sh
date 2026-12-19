#!/bin/sh
HOME_ROOT=${HOME_ROOT:-$HOME}
# The evidence sequence after the 2k baseline: count acceptance on two held-out documents,
# the lookup exactness check at ctx 0 and at 2k, the i8 KV carrier at 2k, and the carrier's PPL.
# Every step is independent; a refusal is logged and the next step still runs.
cd $HOME_ROOT/Workspace/apeiron
LOG=bench/cpu/2026-12-01-20tps-logs
MODEL=$HOME_ROOT/models/arelath/nq8b/skeleton-q6k-q4kembed.gguf
PACK=$HOME_ROOT/models/arelath/nq8b-v4-s0/model.nqp
TOK=$HOME_ROOT/models/arelath/nq8b/tokenizer.json
TRAIN=$HOME_ROOT/models/wikitext2/wikitext-2-raw/wiki.train.raw
TEST=$HOME_ROOT/models/wikitext2/wikitext-2-raw/wiki.test.raw
export APEIRON_THREADS=4

# 1. count drafter acceptance on two held-out documents, and the order-1 control.
for p in 1 2; do
  ./target/release/examples/count_accept.new \
    --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" --train "$TRAIN" \
    --prompt-file "/tmp/opencode/count-p$p.txt" --n 512 --order 4 --draft 8 \
    > "$LOG/count-p$p.log" 2>&1 || echo "STEP 1.$p FAILED $?" >> "$LOG/seq.log"
done
./target/release/examples/count_accept.new \
  --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" --train "$TRAIN" \
  --prompt-file /tmp/opencode/count-p1.txt --n 512 --order 1 --draft 8 \
  > "$LOG/count-p1-order1.log" 2>&1 || echo "STEP 1c FAILED $?" >> "$LOG/seq.log"

# 2. exactness at ctx 0 on a real prompt: does a reject round reproduce the greedy id?
APEIRON_LOOKUP_DEBUG=1 ./target/release/examples/lookup_accept \
  --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" \
  --prompt-file /tmp/opencode/count-p1.txt --n 64 --ngram 3 --draft 8 \
  > "$LOG/lookup-ctx0.log" 2>&1 || echo "STEP 2 FAILED $?" >> "$LOG/seq.log"

# 3. exactness and wall at 2k, 40 ids so the mismatch is recorded without a 512-token run.
APEIRON_LOOKUP_DEBUG=1 /usr/bin/time -v ./target/release/examples/lookup_accept \
  --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" \
  --prompt-file /tmp/opencode/prompt-2k.txt --n 40 --ngram 3 --draft 8 \
  > "$LOG/lookup-2k-40.log" 2>&1 || echo "STEP 3 FAILED $?" >> "$LOG/seq.log"

# 4. the i8 KV carrier at 2k, three runs.
for r in 1 2 3; do
  APEIRON_KV_CARRIER=i8 /usr/bin/time -v ./target/release/examples/phase_split \
    --model "$MODEL" --pack "$PACK" --prefix 2048 --steps 16 \
    > "$LOG/split-i8-r$r.log" 2>&1 || echo "STEP 4.$r FAILED $?" >> "$LOG/seq.log"
done

# 5. the carrier's quality cost at ctx 512, 1024 scored tokens, both carriers.
/usr/bin/time -v ./target/release/examples/ppl --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" \
  --data "$TEST" --tokens 1024 --ctx 512 > "$LOG/ppl-f32.log" 2>&1 \
  || echo "STEP 5a FAILED $?" >> "$LOG/seq.log"
APEIRON_KV_CARRIER=i8 /usr/bin/time -v ./target/release/examples/ppl --model "$MODEL" --pack "$PACK" \
  --tokenizer "$TOK" --data "$TEST" --tokens 1024 --ctx 512 > "$LOG/ppl-i8.log" 2>&1 \
  || echo "STEP 5b FAILED $?" >> "$LOG/seq.log"
echo DONE >> "$LOG/seq.log"
