#!/bin/sh
# item 749: the RTX 3090 Ti host lease - the ONE shared $HOME/gpu.lock, the 900 s gap after
# every release (the newest release line in any lease log on the host), a foreign holder waited
# for and its release gapped too, `flock -w 900` on fd 9 (NOT RUN, exit 75, with the reading when
# it does not grant), the held fd's inode checked against the path's CURRENT inode and the granted
# FLOCK verified in /proc/locks, the device asserted idle (> 10 % or > 2048 MiB used refuses), the
# 12,000 MiB host-available gate BEFORE any load, ONE binary with fd 9 CLOSED, the release logged.
# It never signals a process it did not start: a foreign holder is waited for, not killed.
# usage: lease-run-3090.sh <label> <binary> [args...]
set -u
export PATH=$HOME/.cargo/bin:$PATH
LOCK=${ITEM749_TI_LOCK:-$HOME/gpu.lock}
LOG=${ITEM749_TI_LOG:-$HOME/item749-lease.log}
GAP=${ITEM749_TI_GAP:-900}
LOGS=${ITEM749_TI_LOGS:-"$HOME"/*lease*.log "$HOME"/*/*lease*.log}
LABEL=$1; shift
mkdir -p "$(dirname "$LOG")"
[ -f "$LOG" ] || : > "$LOG"
ts() { date -u +%FT%TZ; }
# the latest release on this host, any lane: the newest timestamp on a release line of any log
latest=$(cat $LOGS 2>/dev/null | grep -i -E "released|lease release" \
  | grep -oE "[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z" | sort | tail -1)
now_s=$(date -u +%s)
if [ -n "$latest" ]; then
  last_s=$(date -u -d "$latest" +%s)
  wait_s=$((GAP - (now_s - last_s)))
  if [ "$wait_s" -gt 0 ]; then
    echo "$(ts) gap: sleeping ${wait_s}s to keep the ${GAP}s gap after the latest release $latest (any lane)" | tee -a "$LOG"
    sleep "$wait_s"
  else
    echo "$(ts) gap: the latest release is $latest, $((now_s - last_s))s ago (>= ${GAP}s)" | tee -a "$LOG"
  fi
else
  echo "$(ts) gap: no release line in any lease log; taking the lock cold" | tee -a "$LOG"
fi
exec 9>>"$LOCK"
cur=$(stat -c %i "$LOCK")
# a foreign holder (another lane's granted FLOCK on the current inode) is waited for, then gapped
foreign_since=
while holders=$(grep ":$cur " /proc/locks 2>/dev/null | grep -v -- "->"); [ -n "$holders" ]; do
  holder=$(echo "$holders" | head -1 | awk '{print $5}')
  [ -z "$foreign_since" ] && foreign_since=$(date -u +%s) && echo "$(ts) foreign holder pid $holder on inode $cur ($holders): waiting for its release" | tee -a "$LOG"
  sleep 10
done
if [ -n "$foreign_since" ]; then
  echo "$(ts) foreign holder released after $(( $(date -u +%s) - foreign_since ))s of this wait; holding the ${GAP}s gap from its release" | tee -a "$LOG"
  sleep "$GAP"
fi
flock -w 900 9 || {
  echo "$(ts) NOT RUN: flock -w 900 did not grant on $LOCK (inode $cur); /proc/locks: $(grep ":$cur " /proc/locks 2>/dev/null | tr '\n' ';'); nvidia-smi: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | head -1); MemAvailable: $(awk '/MemAvailable/ {print $2}' /proc/meminfo) kB" | tee -a "$LOG"
  exit 75
}
held=$(stat -Lc %i /proc/$$/fd/9)
cur=$(stat -c %i "$LOCK")
if [ "$held" != "$cur" ]; then
  echo "$(ts) NOT RUN: the held fd's inode $held is not the path's current inode $cur" | tee -a "$LOG"
  flock -u 9
  exit 76
fi
if ! grep ":$cur " /proc/locks 2>/dev/null | grep -q "FLOCK"; then
  echo "$(ts) NOT RUN: no granted FLOCK on inode $cur; /proc/locks: $(grep ":$cur " /proc/locks 2>/dev/null | tr '\n' ';')" | tee -a "$LOG"
  flock -u 9
  exit 77
fi
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
if [ "${util:-0}" -gt 10 ] || [ "${mem:-0}" -gt 2048 ]; then
  echo "$(ts) NOT RUN: GPU busy (utilization ${util}%, ${mem} MiB used)" | tee -a "$LOG"; flock -u 9; exit 1
fi
avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
# 12,000 MiB = 12,288,000 kB
if [ "${avail:-0}" -lt 12288000 ]; then
  echo "$(ts) NOT RUN: the 12,000 MiB gate: MemAvailable ${avail} kB (a 27B load resident?)" | tee -a "$LOG"; flock -u 9; exit 1
fi
dev=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "$(ts) lease taken (flock inode $cur, holder pid $$, /proc/locks: $(grep ":$cur " /proc/locks | tr '\n' ';')) device: $dev util=${util}% mem=${mem}MiB host_avail_kib=${avail} label: $LABEL binary: $1 (fd 9 closed for it)" | tee -a "$LOG"
"$@" 9>&-
rc=$?
echo "$(ts) rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) clocks_sm_mhz=$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1) temp_c=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)" | tee -a "$LOG"
flock -u 9
echo "$(ts) released" | tee -a "$LOG"
exit $rc
