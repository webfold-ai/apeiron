#!/usr/bin/env bash
# item 723: the 3090 Ti host lease — THE ONE SHARED LEASE of that host (the owner's rule after two
# overlapping model loads overlap-killed a lane): /home/liam/gpu.lock, flock -w 900 || NOT RUN (rc
# 75, the reading recorded), the granted FLOCK verified on the lock's CURRENT inode, the binary run
# with fd 9 CLOSED (9>&-), flock -u 9, the gap after every release (this lane's and any lane's that
# writes the shared log), never forced; no per-item lock files. The device is asserted and idle
# (> 10 % or > 2048 MiB used refuses: a kernel measured beside a game is measured beside a game),
# and the available-memory reading is recorded on every hold — the owner's model-load gate is
# applied by the loader, not here; this item's holds load the capture only, no model.
# Usage: hold-3090.sh <label> <binary> [args...]
set -u
export PATH=$HOME/.cargo/bin:$PATH
LOCK=/home/liam/gpu.lock
LOG=$HOME/item723-lease.log
SHARED_LOG=$HOME/gpu-lease.log
GAP=${ITEM723_GAP:-900}
LABEL=$1; shift
mkdir -p "$(dirname "$LOG")"
[ -f "$LOG" ] || : > "$LOG"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG" >> "$SHARED_LOG"; }
# the gap from the last release in this lane's log or the shared log (any lane's)
last=$(cat "$LOG" "$SHARED_LOG" 2>/dev/null | grep -oE "^[0-9T:-]+Z released" | sort | tail -1 | cut -c1-20)
if [ -n "$last" ]; then
  last_s=$(date -u -d "$last" +%s 2>/dev/null) || last_s=
  if [ -n "$last_s" ]; then
    wait=$((GAP - ($(date -u +%s) - last_s)))
    if [ "$wait" -gt 0 ]; then
      log "gap: sleeping ${wait}s to keep the ${GAP}s gap after $last"
      sleep "$wait"
    fi
  fi
fi
exec 9>>"$LOCK"
if ! flock -w 900 9; then
  log "NOT RUN: lease $LOCK not granted within the wait (another lane holds the device) label: $LABEL"
  exit 75
fi
held=$(stat -Lc %i /proc/$$/fd/9); cur=$(stat -c %i "$LOCK")
if [ "$held" != "$cur" ]; then log "lease: stale hold: fd inode $held, CURRENT $cur"; flock -u 9; exit 76; fi
holders=$(grep ":$cur " /proc/locks | grep -vc -- "->" || true)
dev=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$dev" in
  *"RTX 3090 Ti"*) ;;
  *) log "lease: device is not the RTX 3090 Ti ($dev)"; flock -u 9; exit 77 ;;
esac
read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
if [ "${util:-0}" -gt 10 ] || [ "${mem:-0}" -gt 2048 ]; then
  log "NOT RUN: lease held but the GPU is busy (utilization ${util}%, ${mem} MiB used): another job holds the device; label: $LABEL"
  flock -u 9
  log "released (no run)"
  exit 78
fi
log "lease taken (flock inode $cur, holder pid $$, /proc/locks holders $holders, device: $dev util=${util}% mem=${mem}MiB MemAvailable=${avail}MiB; no model load in this hold) label: $LABEL cmd=$*"
"$@" 9>&-
rc=$?
log "rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
flock -u 9
log "released"
exit $rc
