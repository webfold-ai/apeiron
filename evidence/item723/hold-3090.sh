#!/usr/bin/env bash
# item 723: the 3090 Ti host lease — the per-run flock on the host's own lock, the device asserted
# and idle (> 10 % or > 2048 MiB used refuses: a kernel measured beside a game is measured beside
# a game), ONE binary per hold, the binary run with fd 9 CLOSED, release.
# Usage: hold-3090.sh <label> <binary> [args...]
set -u
export PATH=$HOME/.cargo/bin:$PATH
LOCK=$HOME/item723-gpu.lock
LOG=$HOME/item723-lease.log
LABEL=$1; shift
exec 9>>"$LOCK"
flock -w 1800 9 || { echo "lease: timeout waiting for $LOCK" >&2; exit 1; }
held=$(stat -Lc %i /proc/$$/fd/9); cur=$(stat -c %i "$LOCK")
if [ "$held" != "$cur" ]; then echo "lease: stale hold: fd inode $held, CURRENT $cur" >&2; exit 1; fi
dev=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$dev" in
  *"RTX 3090 Ti"*) ;;
  *) echo "lease: device is not the RTX 3090 Ti" >&2; exit 1 ;;
esac
read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
if [ "${util:-0}" -gt 10 ] || [ "${mem:-0}" -gt 2048 ]; then
  echo "lease: GPU busy (utilization ${util}%, ${mem} MiB used): another job holds the device" >&2
  exit 1
fi
echo "$(date -u +%FT%TZ) lease taken (flock inode $cur, holder pid $$) device: $dev util=${util}% mem=${mem}MiB free_mib=$(awk '/MemAvailable/ {print $2}' /proc/meminfo) label: $LABEL cmd=$*" >> "$LOG"
"$@" 9>&-
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" >> "$LOG"
flock -u 9
echo "$(date -u +%FT%TZ) released" >> "$LOG"
exit $rc
