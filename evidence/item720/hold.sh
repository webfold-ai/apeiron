#!/usr/bin/env bash
# Gapped GPU lease (item 720), the item 712 protocol with the device-idle check: flock the bench lock,
# verify the held fd is the CURRENT inode, assert the device, refuse a busy GPU (> 10 % or > 2048 MiB:
# a kernel measured beside another job is measured beside a job), run exactly ONE binary, release.
# Callers keep the 900 s gap between holds. Usage: hold.sh <binary> [args...]
set -u
LOCK=$HOME/.cache/item523-models/item523-bench.lock
LOG=$HOME/factory/item720-lease.log
exec 9>>"$LOCK"
flock -w 1800 9 || { echo "lease: timeout waiting for $LOCK" >&2; exit 1; }
fd_inode=$(stat -Lc %i /proc/self/fd/9)
cur_inode=$(stat -Lc %i "$LOCK")
if [ "$fd_inode" != "$cur_inode" ]; then
  echo "lease: stale hold: fd inode $fd_inode, CURRENT $cur_inode" >&2
  exit 1
fi
dev=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$dev" in
  *"RTX 3060"*) ;;
  *) echo "lease: device is not the RTX 3060" >&2; exit 1 ;;
esac
read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
if [ "${util:-0}" -gt 10 ] || [ "${mem:-0}" -gt 2048 ]; then
  echo "lease: GPU busy (utilization ${util}%, ${mem} MiB used): another job holds the device" >&2
  exit 1
fi
echo "lease hold inode=$fd_inode device=$dev util=${util}% mem=${mem}MiB start=$(date -u +%FT%TZ) cmd=$*" >>"$LOG"
"$@"
rc=$?
echo "lease release inode=$fd_inode end=$(date -u +%FT%TZ) rc=$rc" >>"$LOG"
exit $rc
