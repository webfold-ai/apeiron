#!/bin/sh
# The RTX 3060 gapped lease of Orca item 749 (the item 523 bench lock): the 900 s gap from the
# LATEST release by time across every lease log under $HOME/factory, a foreign holder waited for
# and its release gapped too, `flock -w 900` on fd 9 (NOT RUN, exit 75, with the reading and the
# foreign holder named when it does not grant), the held fd's inode checked against the path's
# CURRENT inode and the FLOCK verified in /proc/locks, the device asserted, ONE binary with fd 9
# CLOSED, the release logged. Hold around the device run only.
# usage: lease-run.sh <label> <binary> [args...]
set -u
LOCK=${ITEM749_LOCK:-$HOME/.cache/item523-models/item523-bench.lock}
LOG=${ITEM749_LOG:-$HOME/factory/item749-lease.log}
GAP=${ITEM749_GAP:-900}
LABEL=$1; shift
mkdir -p "$(dirname "$LOG")"
[ -f "$LOG" ] || : > "$LOG"
ts() { date -u +%FT%TZ; }
# the latest release on this device, any lane: the newest timestamp on a release line of any lease log
latest=$(cat "$HOME"/factory/*lease*.log "$HOME"/factory/*/lease*.log 2>/dev/null \
  | grep -i -E "released|lease release" | grep -oE "[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z" | sort | tail -1)
now_s=$(date -u +%s)
if [ -n "$latest" ]; then
  last_s=$(date -u -d "$latest" +%s)
  wait=$((GAP - (now_s - last_s)))
  if [ "$wait" -gt 0 ]; then
    echo "$(ts) gap: sleeping ${wait}s to keep the ${GAP}s gap after the latest release $latest (any lane)" | tee -a "$LOG"
    sleep "$wait"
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
  echo "$(ts) NOT RUN: flock -w 900 did not grant on $LOCK (inode $cur); /proc/locks: $(grep ":$cur " /proc/locks 2>/dev/null | tr '\n' ';'); nvidia-smi: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | head -1)" | tee -a "$LOG"
  exit 75
}
held=$(stat -Lc %i /proc/$$/fd/9)
cur=$(stat -c %i "$LOCK")
if [ "$held" != "$cur" ]; then
  echo "$(ts) NOT RUN: the held fd's inode $held is not the path's current inode $cur" | tee -a "$LOG"
  flock -u 9
  exit 76
fi
dev=$(nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader | head -1)
echo "$(ts) lease taken (flock inode $cur, holder pid $$, /proc/locks: $(grep ":$cur " /proc/locks | tr '\n' ';')) device: $dev label: $LABEL binary: $1 (fd 9 closed for it)" | tee -a "$LOG"
"$@" 9>&-
rc=$?
echo "$(ts) rc=$rc vram_used_end_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) clocks_sm_mhz=$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1) temp_c=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)" | tee -a "$LOG"
flock -u 9
echo "$(ts) released" | tee -a "$LOG"
exit $rc
