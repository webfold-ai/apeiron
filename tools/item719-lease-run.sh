#!/bin/sh
# The RTX 3060 gapped lease (item 523 bench lock): flock -w 1800 on fd 9, the held fd inode
# checked against the path CURRENT inode, the device asserted, ONE binary per hold, 900 s between
# holds (this lane last release recorded in the lease log; a hold that would break the gap waits).
# usage: item719-lease-run.sh <label> <binary> [args...]
set -u
# The 3090 Ti host takes a per-run lease (ITEM719_LOCK=$HOME/item719-gpu.lock, ITEM719_GAP=0).
LOCK=${ITEM719_LOCK:-$HOME/.cache/item523-models/item523-bench.lock}
LOG=${ITEM719_LOG:-$HOME/factory/item719-iq2/evidence/item719/3060/lease.log}
GAP=${ITEM719_GAP:-900}
LABEL=$1; shift
mkdir -p "$(dirname "$LOG")"
[ -f "$LOG" ] || : > "$LOG"
last=$(grep -oE "^[0-9T:-]+Z released" "$LOG" | tail -1 | cut -c1-20)
if [ -n "$last" ]; then
  last_s=$(date -u -d "$last" +%s)
  now_s=$(date -u +%s)
  wait=$((GAP - (now_s - last_s)))
  if [ "$wait" -gt 0 ]; then echo "$(date -u +%FT%TZ) gap: sleeping ${wait}s to keep the ${GAP}s gap after $last" | tee -a "$LOG"; sleep "$wait"; fi
fi
# A foreign holder (another lane) is respected the same way: wait for it to release, then leave the
# 900 s gap before taking the lock, so no lane ever follows another's release immediately.
exec 9>>"$LOCK"
cur=$(stat -c %i "$LOCK")
# (/proc/locks lists a waiter as "-> FLOCK"; only the holders count)
while holders=$(grep ":$cur " /proc/locks | grep -v -- "->"); [ -n "$holders" ]; do
  holder=$(echo "$holders" | head -1 | awk '{print $5}')
  [ -z "${foreign_since:-}" ] && foreign_since=$(date -u +%s) && echo "$(date -u +%FT%TZ) foreign holder pid $holder on inode $cur: waiting for its release" | tee -a "$LOG"
  sleep 10
done
if [ -n "${foreign_since:-}" ]; then
  echo "$(date -u +%FT%TZ) foreign holder released after $(( $(date -u +%s) - foreign_since ))s of this wait; gap ${GAP}s" | tee -a "$LOG"
  sleep "$GAP"
fi
flock -w 1800 9 || { echo "$(date -u +%FT%TZ) lease: flock timed out" | tee -a "$LOG"; exit 75; }
held=$(stat -Lc %i /proc/$$/fd/9); cur=$(stat -c %i "$LOCK")
if [ "$held" != "$cur" ]; then echo "$(date -u +%FT%TZ) lease: inode mismatch held=$held cur=$cur" | tee -a "$LOG"; flock -u 9; exit 76; fi
dev=$(nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader)
echo "$(date -u +%FT%TZ) lease taken (flock inode $cur, holder pid $$, verified in /proc/locks: $(grep -c ":$cur" /proc/locks) entry) device: $dev label: $LABEL binary: $1" | tee -a "$LOG"
"$@"
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" | tee -a "$LOG"
flock -u 9
echo "$(date -u +%FT%TZ) released" | tee -a "$LOG"
exit $rc
