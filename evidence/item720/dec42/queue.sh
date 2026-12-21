#!/usr/bin/env bash
# item 720 (the Decoration-42 round): a persistent queue of device runs on a host under the lease.
# Each run goes through run-test.sh (one binary per hold; the gap and the FLOCK are hold.sh's); a
# lease refusal (NOT RUN: the flock not granted in 900 s, a busy device) is re-queued after 60 s
# until the run has happened - the lease log keeps every refusal with its reading - and a test's
# own result (rc of the binary) ends that run and moves the queue on.
# Usage (through sync.sh / sync-3090.sh): nohup bash evidence/item720/dec42/queue.sh <card> <test>... &
set -u
: "${CHECKPOINT:?set CHECKPOINT to the directory holding the chain artifact}"
cd "$(dirname "$0")/../../.." || exit 1
CARD=$1; shift
LOG=$HOME/item720-dec42-queue-$CARD.log
echo "queue start $(date -u +%FT%TZ) head $(cat .head 2>/dev/null) runs: $*" >> "$LOG"
for t in "$@"; do
  tries=0
  while :; do
    tries=$((tries + 1))
    bash evidence/item720/dec42/run-test.sh "$CARD" "$t" >> "$LOG" 2>&1
    rc=$?
    f=evidence/item720/dec42/$CARD/$t.txt
    if grep -q "lease: NOT RUN" "$f" 2>/dev/null; then
      echo "requeue $t (the lease refused; try $tries) $(date -u +%FT%TZ)" >> "$LOG"
      sleep 60
      continue
    fi
    echo "done $t rc=$rc tries=$tries $(date -u +%FT%TZ)" >> "$LOG"
    break
  done
done
echo "queue end $(date -u +%FT%TZ)" >> "$LOG"
