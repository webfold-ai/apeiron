#!/bin/sh
# item 749: the 3090 Ti host lease - the shared /home/liam/gpu.lock, the 12,000 MiB gate (the
# host's MemAvailable: a 27B load holds about 8.5 GB of the 14.9 GB host, so beside one the gate
# refuses), the device asserted idle (> 10 % or > 2048 MiB used refuses: a kernel measured beside
# a game is measured beside a game), ONE binary with fd 9 closed, release. NOT RUN, with the
# reading, when the gate or the lock refuses.
# usage: lease-run-3090.sh <label> <binary> [args...]
set -u
export PATH=$HOME/.cargo/bin:$PATH
LOCK=${ITEM749_TI_LOCK:-/home/liam/gpu.lock}
LOG=${ITEM749_TI_LOG:-$HOME/item749-lease.log}
LABEL=$1; shift
ts() { date -u +%FT%TZ; }
exec 9>>"$LOCK"
flock -w 900 9 || { echo "$(ts) NOT RUN: flock -w 900 did not grant on $LOCK" | tee -a "$LOG"; exit 75; }
cur=$(stat -Lc %i /proc/$$/fd/9)
dev=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$dev" in
  *"RTX 3090 Ti"*) ;;
  *) echo "$(ts) NOT RUN: the device is $dev, not the RTX 3090 Ti" | tee -a "$LOG"; flock -u 9; exit 1 ;;
esac
read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
if [ "${util:-0}" -gt 10 ] || [ "${mem:-0}" -gt 2048 ]; then
  echo "$(ts) NOT RUN: GPU busy (utilization ${util}%, ${mem} MiB used)" | tee -a "$LOG"; flock -u 9; exit 1
fi
if [ "${avail:-0}" -lt 12000000 ]; then
  echo "$(ts) NOT RUN: the 12,000 MiB gate: MemAvailable ${avail} kB (a 27B load resident?)" | tee -a "$LOG"; flock -u 9; exit 1
fi
echo "$(ts) lease taken (flock inode $cur, holder pid $$) device: $dev util=${util}% mem=${mem}MiB host_avail_kib=${avail} label: $LABEL cmd: $1 (fd 9 closed for it)" | tee -a "$LOG"
"$@" 9>&-
rc=$?
echo "$(ts) rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" | tee -a "$LOG"
flock -u 9
echo "$(ts) released" | tee -a "$LOG"
exit $rc
