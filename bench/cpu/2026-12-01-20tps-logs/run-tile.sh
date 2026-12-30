#!/bin/sh
HOME_ROOT=${HOME_ROOT:-$HOME}
# The exactness A/B and the round slope. `--n 1` is the prefill probe: the same call, stopped after
# the first emitted id, so `(wall(n) - wall(1)) / (rounds(n) - 1)` is the per-round cost.
cd $HOME_ROOT/Workspace/apeiron
LOG=bench/cpu/2026-12-01-20tps-logs
MODEL=$HOME_ROOT/models/arelath/nq8b/skeleton-q6k-q4kembed.gguf
PACK=$HOME_ROOT/models/arelath/nq8b-v4-s0/model.nqp
TOK=$HOME_ROOT/models/arelath/nq8b/tokenizer.json
export APEIRON_THREADS=4
RUN=./target/release/examples/lookup_accept
COMMON="--model $MODEL --pack $PACK --tokenizer $TOK --ngram 3 --draft 8"

# ctx 0: prefill probes for both tiles, then the exact 64-id run with the tile off.
/usr/bin/time -v $RUN $COMMON --prompt-file /tmp/opencode/count-p1.txt --n 1 \
  > "$LOG/lookup-ctx0-n1.log" 2>&1 || echo "A n1 tile-on FAILED: $?" >> "$LOG/seq.log"
APEIRON_ATTN_TILE=0 /usr/bin/time -v $RUN $COMMON --prompt-file /tmp/opencode/count-p1.txt --n 1 \
  > "$LOG/lookup-ctx0-tile0-n1.log" 2>&1 || echo "B n1 tile0 FAILED: $?" >> "$LOG/seq.log"
APEIRON_ATTN_TILE=0 /usr/bin/time -v $RUN $COMMON --prompt-file /tmp/opencode/count-p1.txt --n 64 \
  > "$LOG/lookup-ctx0-tile0-r2.log" 2>&1 || echo "C tile0 ctx0 mismatch: $?" >> "$LOG/seq.log"

# 2k: the exact path on the same 40 ids, total wall reported. Prefill dominates; no slope probe.
APEIRON_ATTN_TILE=0 /usr/bin/time -v $RUN $COMMON --prompt-file /tmp/opencode/prompt-2k.txt --n 40 \
  > "$LOG/lookup-2k-tile0.log" 2>&1 || echo "D tile0 2k mismatch: $?" >> "$LOG/seq.log"
echo TILE_DONE >> "$LOG/seq.log"
