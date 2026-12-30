#!/bin/sh
HOME_ROOT=${HOME_ROOT:-$HOME}
# 3-run 2k decode baseline on the 1.00 b/w pack, plus the dominant-term gate on run 3.
# Machine: i5-10210U (4C/8T, 15 W). Threads: 4. Command per run is the same; only the log differs.
set -e
cd $HOME_ROOT/Workspace/apeiron
BIN=target/release/examples/phase_split
MODEL=$HOME_ROOT/models/arelath/nq8b/skeleton-q6k-q4kembed.gguf
PACK=$HOME_ROOT/models/arelath/nq8b-v4-s0/model.nqp
LOG=bench/cpu/2026-12-01-20tps-logs
mkdir -p "$LOG"
for r in 1 2 3; do
  if [ "$r" = 3 ]; then
    /usr/bin/time -v env APEIRON_THREADS=4 "$BIN" --model "$MODEL" --pack "$PACK" \
      --prefix 2048 --steps 16 --target ffn > "$LOG/split-2k-r$r.log" 2>&1 || echo "target gate exit $?" >> "$LOG/split-2k-r$r.log"
  else
    /usr/bin/time -v env APEIRON_THREADS=4 "$BIN" --model "$MODEL" --pack "$PACK" \
      --prefix 2048 --steps 16 > "$LOG/split-2k-r$r.log" 2>&1
  fi
  grep -E 'decode split|dominant term|REFUSED|Maximum resident' "$LOG/split-2k-r$r.log"
done
