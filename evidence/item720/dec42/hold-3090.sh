#!/usr/bin/env bash
# item 720, the Decoration-42 round: the 3090 Ti host lease — the host's ONE shared lease (the
# owner's rule: no per-item lock files): `~/gpu.lock`, the log `~/gpu-lease.log`. One hold = one
# device run. Before the hold the host's free memory is read: a device test adds no load to a host
# whose available memory is under FLOOR_MIB (another lane's job holding it): NOT RUN, the reading
# recorded. No run under this script is in this round's receipts (the host read 61 MiB available).
#   exec 9>> the bench lock ONCE; flock -w 900 9 || NOT RUN (recorded, with the reading: the holder
#   on the lock, the latest release, the device); the granted FLOCK verified on the lease's CURRENT
#   inode (the fd's inode == the path's inode, a granted FLOCK WRITE entry in /proc/locks, a second
#   process's non-blocking flock refused); the 900 s gap computed from the LATEST release by time
#   across EVERY lease log and slept UNDER the same open file description (fd 9 is never re-opened:
#   re-opening it releases the lock for the instant another lane's blocked flock takes it); the
#   device asserted idle; the binary run with fd 9 CLOSED; the release logged; flock -u 9.
# Usage: hold.sh <binary> [args...]
set -u
LOCK=$HOME/gpu.lock
LOG=$HOME/gpu-lease.log
FLOOR_MIB=${FLOOR_MIB:-4096}
LABEL=${LABEL:-item720-dec42}
latest_release() {  # the latest release timestamp on any lease log's release line
  grep -h -iE "release(d)?\b" "$HOME"/*lease*.log 2>/dev/null | grep -v -iE "lease hold|waiting|NOT RUN|gap:" \
    | grep -oE '20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z' | sort | tail -1
}
reading() {  # who holds the lock and what the device does, for a NOT RUN
  local pids p
  pids=$(fuser "$LOCK" 2>/dev/null | tr -s ' \n' ' ' | sed 's/^ *//; s/ *$//')
  echo "reading: $(date -u +%FT%TZ) lock=$LOCK inode=$(stat -Lc %i "$LOCK") holders: ${pids:-none}"
  for p in $pids; do echo "  holder pid $p: $(ps -o args= -p "$p" 2>/dev/null | cut -c1-120)"; done
  echo "  latest release across the lease logs: $(latest_release); device: $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader | head -1)"
}
avail=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
if [ "${avail:-0}" -lt "$FLOOR_MIB" ]; then
  echo "lease: NOT RUN: the host has ${avail} MiB available (< $FLOOR_MIB): another lane's job holds it; a device test adds no load ($(date -u +%FT%TZ)); top RSS: $(ps -eo rss,args --sort=-rss | sed -n 2p | cut -c1-100)" | tee -a "$LOG"
  exit 1
fi
# the gap, once, outside the lock (so the flock is not held idle for a whole gap)
last=$(latest_release)
if [ -n "$last" ]; then
  now=$(date -u +%s); ls=$(date -u -d "$last" +%s); wait=$((900 - (now - ls)))
  echo "gap: latest release across the lease logs $last; now $(date -u +%FT%TZ); ${wait}s remain of 900"
  [ "$wait" -gt 0 ] && sleep "$wait"
fi
exec 9>>"$LOCK"
flock -w 900 9 || { echo "lease: NOT RUN: flock -w 900 timed out on $LOCK ($(date -u +%FT%TZ))" | tee -a "$LOG"; reading | tee -a "$LOG"; exit 1; }
fd_inode=$(stat -Lc %i /proc/self/fd/9)
cur_inode=$(stat -Lc %i "$LOCK")
if [ "$fd_inode" != "$cur_inode" ]; then
  echo "lease: stale hold: fd inode $fd_inode, CURRENT $cur_inode: NOT RUN" | tee -a "$LOG"; exit 1
fi
granted=$(awk -v i="$cur_inode" '$2 == "FLOCK" && $4 == "WRITE" && $6 ~ (":" i "$") { print; exit }' /proc/locks)
if [ -z "$granted" ]; then
  echo "lease: no granted FLOCK WRITE on inode $cur_inode in /proc/locks: NOT RUN" | tee -a "$LOG"; flock -u 9; exit 1
fi
if flock -n "$LOCK" -c true 2>/dev/null; then
  echo "lease: a second process took $LOCK: the hold is not exclusive: NOT RUN" | tee -a "$LOG"; flock -u 9; exit 1
fi
# the gap re-checked UNDER the lock, slept under the SAME fd 9; a release that landed while the
# flock was waited for is honoured (fd 9 is not re-opened here)
tries=0
while :; do
  last=$(latest_release)
  now=$(date -u +%s); ls=$(date -u -d "$last" +%s); wait=$((900 - (now - ls)))
  [ "$wait" -le 0 ] && break
  tries=$((tries + 1))
  if [ "$tries" -gt 20 ]; then echo "lease: gap not reachable after $tries re-waits: NOT RUN" | tee -a "$LOG"; flock -u 9; exit 1; fi
  echo "gap: a release landed during the wait ($last); holding the lock ${wait}s more" | tee -a "$LOG"
  sleep "$wait"
done
dev=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$dev" in
  *"RTX 3090 Ti") ;;
  *) echo "lease: device is not the RTX 3090 Ti ($dev): NOT RUN" | tee -a "$LOG"; flock -u 9; exit 1 ;;
esac
read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
if [ "${util:-0}" -gt 10 ] || [ "${mem:-0}" -gt 2048 ]; then
  echo "lease: GPU busy (utilization ${util}%, ${mem} MiB used; $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | head -3)): NOT RUN" | tee -a "$LOG"; flock -u 9; exit 1
fi
echo "lease hold label=$LABEL inode=$fd_inode granted=$(date -u +%FT%TZ) flock='$granted' device=$dev util=${util}% mem=${mem}MiB gap_from=$last cmd=$*" >> "$LOG"
"$@" 9>&-
rc=$?
echo "lease release inode=$fd_inode end=$(date -u +%FT%TZ) rc=$rc" >> "$LOG"
flock -u 9
exit $rc
