#!/bin/sh
# The RTX 3060 gapped lease for item 748 (the item 523 bench lock): `exec 9>>` the lock,
# `flock -w 1800` on fd 9 (NOT RUN, exit 75, on timeout), the held fd's inode equal to the path's
# CURRENT inode, the binary run with fd 9 CLOSED, the release recorded, and 900 s after the
# LATEST release by time across every lease log on the host before a hold. A foreign holder is
# waited out and the gap kept again after it releases; a long-lived lease-run of another lane is
# a WAIT, not a fault.
# usage: lease-run.sh <label> <binary> [args...]
#   ITEM748_LOCK   the lock file (the item 523 bench lease; required, no default path in the tree)
#   ITEM748_LOG    this lane's lease log
#   ITEM748_LOGS   the lease logs scanned for the latest release
#   ITEM748_GAP    the gap before a hold (default 900 s; the 3090 Ti host's own lock uses 0)
#   ITEM748_RUN_TIMEOUT  the binary's own timeout inside the hold (default 1800 s)
set -u
LOCK=${ITEM748_LOCK:?set ITEM748_LOCK to the item 523 bench lease path}
LOG=${ITEM748_LOG:-$HOME/factory/item748-lease.log}
LOGS=${ITEM748_LOGS:-"$HOME/factory/*lease*.log $HOME/factory/item*/evidence/*/3060/lease.log"}
GAP=${ITEM748_GAP:-900}
LABEL=$1; shift
mkdir -p "$(dirname "$LOG")"
[ -f "$LOG" ] || : > "$LOG"
now() { date -u +%s; }
latest=$(cat $LOGS 2>/dev/null | grep -oE "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}Z released" | cut -c1-20 | sort | tail -1)
if [ -n "$latest" ]; then
  wait=$((GAP - ($(now) - $(date -u -d "$latest" +%s))))
  if [ "$wait" -gt 0 ]; then
    echo "$(date -u +%FT%TZ) gap: sleeping ${wait}s to keep the ${GAP}s gap after the latest release $latest" | tee -a "$LOG"
    sleep "$wait"
  fi
fi
exec 9>>"$LOCK"
cur=$(stat -c %i "$LOCK")
# (/proc/locks lists a waiter as "-> FLOCK"; only the holders count)
foreign_since=
while holders=$(grep ":$cur " /proc/locks | grep -v -- "->"); [ -n "$holders" ]; do
  holder=$(echo "$holders" | head -1 | awk '{print $5}')
  [ -z "$foreign_since" ] && foreign_since=$(now) && echo "$(date -u +%FT%TZ) foreign holder pid $holder on inode $cur: waiting for its release" | tee -a "$LOG"
  sleep 10
done
if [ -n "$foreign_since" ]; then
  echo "$(date -u +%FT%TZ) foreign holder released after $(( $(now) - foreign_since ))s of this wait; gap ${GAP}s" | tee -a "$LOG"
  sleep "$GAP"
fi
flock -w 1800 9 || { echo "$(date -u +%FT%TZ) lease: flock -w 1800 timed out - NOT RUN" | tee -a "$LOG"; flock -u 9; exit 75; }
held=$(stat -Lc %i /proc/$$/fd/9); cur=$(stat -c %i "$LOCK")
if [ "$held" != "$cur" ]; then echo "$(date -u +%FT%TZ) lease: inode mismatch held=$held cur=$cur - NOT RUN" | tee -a "$LOG"; flock -u 9; exit 76; fi
dev=$(nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader)
echo "$(date -u +%FT%TZ) lease taken (flock inode $cur, holder pid $$, verified in /proc/locks: $(grep -c ":$cur" /proc/locks) entry) device: $dev label: $LABEL binary: $1 (fd 9 closed for it, run timeout ${ITEM748_RUN_TIMEOUT:-1800}s)" | tee -a "$LOG"
timeout "${ITEM748_RUN_TIMEOUT:-1800}" "$@" 9>&-
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" | tee -a "$LOG"
flock -u 9
echo "$(date -u +%FT%TZ) released" | tee -a "$LOG"
exit $rc
