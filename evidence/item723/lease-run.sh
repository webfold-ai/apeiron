#!/usr/bin/env bash
# The RTX 3060 gapped lease (item 723; the item 523 bench lock, the item 719/720 protocol):
#   the 900 s gap from the LAST release of ANY lane on the device (the item 7xx lease logs),
#   flock -w 1800 on fd 9 of the bench lock, a foreign holder waited out and the gap kept after it,
#   the held fd's inode checked against the path's CURRENT inode, the device asserted and idle
#   (> 10 % or > 2048 MiB used refuses), ONE binary per hold, the binary run with fd 9 CLOSED
#   (9>&-: the hold is this shell's, not the binary's), release, the release time logged for the
#   next lane's gap.
# usage: lease-run.sh <label> <binary> [args...]
#   ITEM723_LOCK  the lock file (default: the item 523 bench lock)
#   ITEM723_LOG   this lane's lease log (default: $HOME/factory/item723-lease.log)
#   ITEM723_GAP   seconds between holds (default 900)
#   ITEM723_DEVICE  the device name asserted (default: NVIDIA GeForce RTX 3060)
set -u
LOCK=${ITEM723_LOCK:-$HOME/.cache/item523-models/item523-bench.lock}
LOG=${ITEM723_LOG:-$HOME/factory/item723-lease.log}
GAP=${ITEM723_GAP:-900}
DEV=${ITEM723_DEVICE:-NVIDIA GeForce RTX 3060}
LABEL=$1; shift
mkdir -p "$(dirname "$LOG")"
[ -f "$LOG" ] || : > "$LOG"
gap_from_last() {
  # the last release in every lane's lease log on this host (item 717's, 720's, this lane's, …)
  last=$(grep -h "released" "$HOME"/factory/item7*-lease.log "$HOME"/factory/item7*/evidence/item7*/3060/lease.log 2>/dev/null \
    | grep -oE "^[0-9T:-]+Z released" | sort | tail -1 | cut -c1-20)
  [ -z "$last" ] && return 0
  last_s=$(date -u -d "$last" +%s) || return 0
  now_s=$(date -u +%s)
  wait=$((GAP - (now_s - last_s)))
  if [ "$wait" -gt 0 ]; then
    echo "$(date -u +%FT%TZ) gap: sleeping ${wait}s to keep the ${GAP}s gap after $last (the last release on this device, any lane)" | tee -a "$LOG"
    sleep "$wait"
  fi
}
busy() {
  read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
  [ "${util:-0}" -gt 10 ] || [ "${mem:-0}" -gt 2048 ]
}
gap_from_last
exec 9>>"$LOCK"
cur=$(stat -c %i "$LOCK")
# (/proc/locks lists a waiter as "-> FLOCK"; only the holders that are LIVE processes count — a
# FUSE lock entry can outlive its holder on this box, and a dead pid is not a lane)
while holders=$(grep ":$cur " /proc/locks | grep -v -- "->" | awk '{print $5}' | while read -r p; do [ -d "/proc/$p" ] && echo "$p"; done); [ -n "$holders" ]; do
  holder=$(echo "$holders" | head -1)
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
case "$dev" in
  *"$DEV"*) ;;
  *) echo "$(date -u +%FT%TZ) lease: the device is not the $DEV: $dev" | tee -a "$LOG"; flock -u 9; exit 77 ;;
esac
if busy; then
  echo "$(date -u +%FT%TZ) lease: GPU busy ($(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | head -1)): another job holds the device" | tee -a "$LOG"
  flock -u 9; exit 78
fi
echo "$(date -u +%FT%TZ) lease taken (flock inode $cur, holder pid $$, verified in /proc/locks: $(grep -c ":$cur" /proc/locks) entry) device: $dev label: $LABEL binary: $1" | tee -a "$LOG"
"$@" 9>&-
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" | tee -a "$LOG"
flock -u 9
echo "$(date -u +%FT%TZ) released" | tee -a "$LOG"
exit $rc
