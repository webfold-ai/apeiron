#!/usr/bin/env bash
# item 717: the 3090 Ti host lease - flock the item's own lock, assert the device and that it is
# idle (> 10 % or > 2048 MiB used refuses: a kernel measured beside a game is measured beside a
# game), run exactly ONE binary, release. Usage: hold-3090.sh <binary> [args...]
set -u
export PATH=$HOME/.cargo/bin:$PATH
LOCK=$HOME/item717-gpu.lock
LOG=$HOME/item717-lease.log
exec 9>>"$LOCK"
flock -w 1800 9 || { echo "lease: timeout waiting for $LOCK" >&2; exit 1; }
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
echo "lease hold device=$dev util=${util}% mem=${mem}MiB free_mib=$(awk '/MemAvailable/ {print $2}' /proc/meminfo | tr -dc 0-9 | sed "s/\(...\)\(...\)\(...\)$/\1/") start=$(date -u +%FT%TZ) cmd=$*" >>"$LOG"
"$@"
rc=$?
echo "lease release end=$(date -u +%FT%TZ) rc=$rc" >>"$LOG"
exit $rc
