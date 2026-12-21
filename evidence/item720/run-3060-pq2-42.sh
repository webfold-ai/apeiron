#!/usr/bin/env bash
# item 720: the PQ2 suite (the tail and the counting pin) at the Decoration-42 head on the 3060
# box, one binary under the item lease with the 900 s gap kept (the latest release across the
# lease logs, by time), the device asserted idle first. The 3090 Ti's re-run of this suite was
# SIGKILLed beside another lane's load-34 job, so this host's receipt is the fresh one. Launched
# in the background through sync.sh; log ~/item720-3060-pq2-42.log.
set -u
export ITEM720_DATA=$HOME/item720-data
cd ~/factory/item720-perrow || exit 1
LOG=$HOME/item720-3060-pq2-42.log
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
  local test=$1 features=$2 name=$3
  # another lane's leased job holds the item lock: wait for its release, THEN take the gap from it
  while pgrep -f "item723/lease-run|item719-lease-run|review129-lease|lease-run[.]sh" > /dev/null; do
    echo "another lane holds the item lease at $(date -u +%FT%TZ): $(pgrep -af 'lease-run[.]sh' | head -1 | cut -c1-80); waiting 30s" >> "$LOG"
    sleep 30
  done
  while ! idle; do
    echo "device busy at $(date -u +%FT%TZ): $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | head -1); waiting 120s" >> "$LOG"
    sleep 120
  done
  gap
  bash evidence/item720/run-test.sh 3060 "$test" "" "$features" "$name" >> "$LOG" 2>&1
  local rc=$?
  echo "done $test rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
  if [ "$rc" -ne 0 ] && grep -q "lease: GPU busy" "evidence/item720/3060/$name.txt"; then
    echo "retry $test (lease refused)" >> "$LOG"
    run "$test" "$features" "$name"
  fi
}
run gpu_pq2_coopmat gpu,expand-count gpu_pq2_coopmat-decoration42
echo "end $(date -u +%FT%TZ)" >> "$LOG"
