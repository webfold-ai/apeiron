#!/bin/sh
HOME_ROOT=${HOME_ROOT:-$HOME}
# End-to-end exact speculation at 2k, 512 ids, three runs. `APEIRON_ATTN_TILE=0` is the exact path;
# the default tile is not bit-identical to the sequential read (receipt §5).
cd $HOME_ROOT/Workspace/apeiron
LOG=bench/cpu/2026-12-01-20tps-logs
MODEL=$HOME_ROOT/models/arelath/nq8b/skeleton-q6k-q4kembed.gguf
PACK=$HOME_ROOT/models/arelath/nq8b-v4-s0/model.nqp
TOK=$HOME_ROOT/models/arelath/nq8b/tokenizer.json
export APEIRON_THREADS=4
while ! grep -q PPL2K_DONE "$LOG/seq.log" 2>/dev/null; do sleep 10; done
for r in 1 2 3; do
  APEIRON_ATTN_TILE=0 /usr/bin/time -v ./target/release/examples/lookup_accept \
    --model "$MODEL" --pack "$PACK" --tokenizer "$TOK" \
    --prompt-file /tmp/opencode/prompt-2k.txt --n 512 --ngram 3 --draft 8 \
    > "$LOG/e2e-2k-tile0-r$r.log" 2>&1 || echo "E2E r$r FAILED: $?" >> "$LOG/seq.log"
done
echo E2E_DONE >> "$LOG/seq.log"
