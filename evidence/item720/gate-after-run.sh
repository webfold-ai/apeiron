#!/usr/bin/env bash
# item 720: the contributor gate on the 3060 box AFTER this lane's gapped device runs end (the box
# runs one heavy job at a time). Launched in the background through sync.sh; the gate's logs are
# evidence/item720/gates/*.log and the summary evidence/item720/gates/summary.txt; the gate's test
# steps take the item lease themselves (gates-3060.sh).
set -u
export ITEM720_DATA=$HOME/item720-data
cd ~/factory/item720-perrow
. ./evidence/item720/env.sh
LOG=$HOME/item720-3060-gate.log
{
  echo "start $(date -u +%FT%TZ)"
  while pgrep -f "run-3060-" > /dev/null; do sleep 30; done
  echo "device runs ended $(date -u +%FT%TZ); tail of their logs:"
  tail -5 "$HOME/item720-3060-all.log"
  tail -5 "$HOME/item720-3060-rest.log"
  df -m / | tail -1
} > "$LOG"
bash evidence/item720/gates-3060.sh >> "$LOG" 2>&1
echo "end $(date -u +%FT%TZ)" >> "$LOG"
