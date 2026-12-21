#!/bin/sh
# The item 728 device lease (the item 727 script, renamed) on the RTX 3060 (the item 523 bench lock, binding): EVERY device run is
# a hold — fd 9 appended to the lock, `flock -w 900` (NOT RUN on timeout, exit 75), the held fd's
# inode equal to the path's CURRENT inode, the binary run with fd 9 CLOSED, the release recorded —
# and 900 s after the LATEST release by time across every lease log on the host before a hold
# (this lane's and every other lane's; a foreign holder is waited out and the gap kept again).
# A release line carries its own timestamp; when one does not (or the timestamp does not parse)
# the gap cannot be established, and the script refuses with exit 75 (NOT RUN) rather than
# silently holding early.
# usage: item728-lease-run.sh <label> <binary> [args...]
#   ITEM728_LOCK   the lock file (default: the item 523 bench lock)
#   ITEM728_LOG    this lane's lease log (default: evidence/item728/3060/lease.log)
#   ITEM728_LOGS   the lease logs scanned for the latest release (default: every *lease*.log under
#                  ~/factory and every item lane's 3060 lease log)
#   ITEM728_GAP    the gap before a hold (default 900 s; the 3090 Ti host runs its own lock with
#                  ITEM728_GAP=0, the item 719 protocol)
#   ITEM728_RUN_TIMEOUT  the binary's own timeout inside the hold (default 1800 s; rc 124 = the run
#                  was cut, the hold still released and logged)
#   ITEM728_CHECK_ONLY=1  compute the gap and exit before taking the lease (a parser check with
#                  no device; the exit is 0 when the gap was established, 75 when it was not)
set -u
LOCK=${ITEM728_LOCK:-$HOME/.cache/item523-models/item523-bench.lock}
LOG=${ITEM728_LOG:-$HOME/factory/item728-q5k/evidence/item728/3060/lease.log}
LOGS=${ITEM728_LOGS:-"$HOME/factory/*lease*.log $HOME/factory/item*/evidence/*/3060/lease.log"}
GAP=${ITEM728_GAP:-900}
LABEL=$1; shift
mkdir -p "$(dirname "$LOG")"
[ -f "$LOG" ] || : > "$LOG"
now() { date -u +%s; }
not_run() { echo "$(date -u +%FT%TZ) lease: $* - NOT RUN" | tee -a "$LOG"; exit 75; }
# The release lines of the lease logs, in every format the host writes (one per lane's script):
#   item728:      2026-12-21T07:12:30Z released
#   item 523:     == 2026-12-21T07:12:30Z lease released: build rc=0 min_mem_mib=... floor_breach=0
#   item717/720:  lease release inode=... end=2026-12-21T07:12:30Z rc=0
#   the wait:     gap: a release landed during the wait (2026-12-21T06:44:16Z); holding ...
#   the reading:  latest release across the lease logs: 2026-12-21T05:55:54Z; device: ...
# The timestamp is the ISO-8601 UTC stamp every one of them prints; the regex is that stamp,
# not a guessed field. It was `^[0-9]{8}T[0-9:]{8}Z released`, which no log ever writes.
TS='[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z'
release_lines=$(cat $LOGS 2>/dev/null | grep -E 'lease release|lease released| released$|release landed|latest release' || true)
# SELF-CHECK: a release line with no readable timestamp means the latest release by time is
# unknown, so the gap cannot be established - refuse instead of holding early.
if [ -n "$release_lines" ]; then
  bad=$(printf '%s\n' "$release_lines" | grep -v -E "$TS" || true)
  [ -n "$bad" ] && not_run "a release line carries no timestamp, the gap cannot be established: $bad"
fi
# the latest release by time across every lease log
latest=$(printf '%s\n' "$release_lines" | grep -oE "$TS" | sort | tail -1)
if [ -n "$latest" ]; then
  rel=$(date -u -d "$latest" +%s 2>/dev/null) || rel=
  [ -z "$rel" ] && not_run "the latest release '$latest' does not parse as a time, the gap cannot be established"
  n=$(now)
  wait=$((GAP - (n - rel)))
  if [ "$wait" -gt 0 ]; then
    echo "$(date -u +%FT%TZ) gap: latest release $latest ($((n - rel))s ago, across $LOGS); a hold now would wait ${wait}s of the ${GAP}s gap" | tee -a "$LOG"
    [ "${ITEM728_CHECK_ONLY:-0}" = 1 ] && exit 0
    sleep "$wait"
  else
    echo "$(date -u +%FT%TZ) gap: latest release $latest ($((n - rel))s ago, across $LOGS); the ${GAP}s gap is satisfied" | tee -a "$LOG"
  fi
else
  echo "$(date -u +%FT%TZ) gap: no release in any lease log ($LOGS); nothing to wait for" | tee -a "$LOG"
fi
# the parser check: the gap above is the whole reading, no device needed
[ "${ITEM728_CHECK_ONLY:-0}" = 1 ] && exit 0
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
flock -w 900 9 || { echo "$(date -u +%FT%TZ) lease: flock -w 900 timed out — NOT RUN" | tee -a "$LOG"; flock -u 9; exit 75; }
held=$(stat -Lc %i /proc/$$/fd/9); cur=$(stat -c %i "$LOCK")
if [ "$held" != "$cur" ]; then echo "$(date -u +%FT%TZ) lease: inode mismatch held=$held cur=$cur — NOT RUN" | tee -a "$LOG"; flock -u 9; exit 76; fi
dev=$(nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader)
echo "$(date -u +%FT%TZ) lease taken (flock inode $cur, holder pid $$, verified in /proc/locks: $(grep -c ":$cur" /proc/locks) entry) device: $dev label: $LABEL binary: $1 (fd 9 closed for it, run timeout ${ITEM728_RUN_TIMEOUT:-1800}s)" | tee -a "$LOG"
timeout "${ITEM728_RUN_TIMEOUT:-1800}" "$@" 9>&-
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" | tee -a "$LOG"
flock -u 9
echo "$(date -u +%FT%TZ) released" | tee -a "$LOG"
exit $rc
