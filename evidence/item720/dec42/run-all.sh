#!/usr/bin/env bash
# item 720 (the Decoration-42 round): the device suites on a host under the lease, one binary per
# hold (run-test.sh), in the order given. Launched in the background through sync.sh /
# sync-3090.sh; every hold's output is evidence/item720/dec42/<card>/<test>.txt and the lease log
# (hold.sh's) records the holds and the gap. Usage: nohup bash evidence/item720/dec42/run-all.sh <card> <test>... &
set -u
: "${CHECKPOINT:?set CHECKPOINT to the directory holding the chain artifact}"
cd "$(dirname "$0")/../../.." || exit 1
CARD=$1; shift
LOG=$HOME/item720-dec42-run-$CARD.log
{
  echo "start $(date -u +%FT%TZ) head $(cat .head 2>/dev/null) tests: $*"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,clocks.sm --format=csv,noheader
  df -m / | tail -1
} > "$LOG"
for t in "$@"; do
  bash evidence/item720/dec42/run-test.sh "$CARD" "$t" >> "$LOG" 2>&1
  rc=$?
  echo "done $t rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
  # a refused lease (NOT RUN: the device taken between the check and the hold, or the flock timed
  # out) is retried once when the refusal is the lease's, not the test's
  if [ "$rc" -ne 0 ] && grep -q "lease: NOT RUN" "evidence/item720/dec42/$CARD/$t.txt"; then
    echo "retry $t (the lease refused) $(date -u +%FT%TZ)" >> "$LOG"
    sleep 120
    bash evidence/item720/dec42/run-test.sh "$CARD" "$t" >> "$LOG" 2>&1
    echo "done $t rc=$? $(date -u +%FT%TZ) (the retry)" >> "$LOG"
  fi
done
echo "end $(date -u +%FT%TZ)" >> "$LOG"
