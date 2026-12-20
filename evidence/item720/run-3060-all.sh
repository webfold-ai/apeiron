#!/usr/bin/env bash
# item 720: the four device suites on the 3060 box under the gapped lease, one binary per hold,
# the 900 s gap between holds kept by the clock (the item 712/717 protocol). Launched in the
# background on the box through sync.sh; every hold's output is evidence/item720/3060/<test>.txt
# and the lease log records the holds. Usage (through sync.sh): nohup bash evidence/item720/run-3060-all.sh &
set -u
export ITEM720_DATA=$HOME/item720-data
: "${CHECKPOINT:?set CHECKPOINT to the directory holding the artifact}"
cd ~/factory/item720-perrow
LOG=$HOME/item720-3060-all.log
{
  echo "start $(date -u +%FT%TZ) head $(git rev-parse HEAD 2>/dev/null || echo no-git)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,clocks.sm --format=csv,noheader
  df -m / | tail -1
} > "$LOG"
gap() {
  # the gap from the last lease release in the item 717/720 lease logs
  local last
  last=$(grep -h "lease release" "$HOME/factory/item717-lease.log" "$HOME/factory/item720-lease.log" 2>/dev/null | tail -1 | sed -E 's/.*end=([^ ]+) rc=.*/\1/')
  [ -z "$last" ] && return 0
  local now ls
  now=$(date -u +%s)
  ls=$(date -u -d "$last" +%s 2>/dev/null) || return 0
  local wait=$((900 - (now - ls)))
  if [ "$wait" -gt 0 ]; then
    echo "gap: waiting ${wait}s from the last release $last" >> "$LOG"
    sleep "$wait"
  fi
}
run() {
  local test=$1 features=$2
  gap
  bash evidence/item720/run-test.sh 3060 "$test" "" "$features" >> "$LOG" 2>&1
  echo "done $test rc=$? $(date -u +%FT%TZ)" >> "$LOG"
}
run gpu_fold_batch gpu
run gpu_gdn_tail_batch gpu
run gpu_attn_read_exact gpu
run gpu_pq2_coopmat gpu,expand-count
echo "end $(date -u +%FT%TZ)" >> "$LOG"
