#!/usr/bin/env bash
# item 720: the attention read's oracle at the Decoration-42 head on the 3060 box, one binary
# under the item lease with the 900 s gap kept (the latest release across the lease logs, by
# time), the device asserted idle first. The fold, the GDN tail and the tail are not re-run here:
# they use no float-precision decoration, and their 3090 Ti receipts at this head stand beside
# the 3060's earlier ones. Launched in the background through sync.sh; log ~/item720-3060-attn42.log.
set -u
export ITEM720_DATA=$HOME/item720-data
cd ~/factory/item720-perrow || exit 1
LOG=$HOME/item720-3060-attn42.log
{
  echo "start $(date -u +%FT%TZ)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
} > "$LOG"
idle() {
  read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
  [ "${util:-0}" -le 10 ] && [ "${mem:-0}" -le 2048 ]
}
gap() {
  local last now ls wait
  last=$(grep -h "lease release" "$HOME"/factory/item720-lease.log "$HOME"/factory/item717-lease.log 2>/dev/null | sed -E 's/.*end=([^ ]+) rc=.*/\1/' | sort | tail -1)
  [ -z "$last" ] && return 0
  now=$(date -u +%s)
  ls=$(date -u -d "$last" +%s 2>/dev/null) || return 0
  wait=$((900 - (now - ls)))
  if [ "$wait" -gt 0 ]; then echo "gap: waiting ${wait}s from the last release $last" >> "$LOG"; sleep "$wait"; fi
}
run() {
  local test=$1 features=$2
  while ! idle; do
    echo "device busy at $(date -u +%FT%TZ): $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | head -1); waiting 120s" >> "$LOG"
    sleep 120
  done
  gap
  bash evidence/item720/run-test.sh 3060 "$test" "" "$features" >> "$LOG" 2>&1
  local rc=$?
  echo "done $test rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
  if [ "$rc" -ne 0 ] && grep -q "lease: GPU busy" "evidence/item720/3060/$test.txt"; then
    echo "retry $test (lease refused)" >> "$LOG"
    run "$test" "$features"
  fi
}
run gpu_attn_read_exact gpu
echo "end $(date -u +%FT%TZ)" >> "$LOG"
