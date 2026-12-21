#!/usr/bin/env bash
# item 720: the remaining device holds on the 3060 box (the GDN tail, the attention read, the
# PQ2_0 suite with the counting pin) when the shared device frees: the lease refuses a busy GPU
# (another lane's job held it at the first attempt), so this waits for an idle device, keeps the
# 900 s gap from the last release, and holds one binary at a time. Launched in the background
# through sync.sh. Usage: nohup bash evidence/item720/run-3060-rest.sh &
set -u
export ITEM720_DATA=$HOME/item720-data
: "${CHECKPOINT:?set CHECKPOINT to the directory holding the artifact}"
cd ~/factory/item720-perrow
LOG=$HOME/item720-3060-rest.log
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
  last=$(grep -h "lease release" "$HOME/factory/item717-lease.log" "$HOME/factory/item720-lease.log" 2>/dev/null | tail -1 | sed -E 's/.*end=([^ ]+) rc=.*/\1/')
  [ -z "$last" ] && return 0
  now=$(date -u +%s)
  ls=$(date -u -d "$last" +%s 2>/dev/null) || return 0
  wait=$((900 - (now - ls)))
  if [ "$wait" -gt 0 ]; then
    echo "gap: waiting ${wait}s from the last release $last" >> "$LOG"
    sleep "$wait"
  fi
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
  # a refused lease (the device taken between the check and the hold) is retried
  if [ "$rc" -ne 0 ] && grep -q "lease: GPU busy" "evidence/item720/3060/$test.txt"; then
    echo "retry $test (lease refused)" >> "$LOG"
    run "$test" "$features"
  fi
}
run gpu_gdn_tail_batch gpu
run gpu_attn_read_exact gpu
run gpu_pq2_coopmat gpu,expand-count
echo "end $(date -u +%FT%TZ)" >> "$LOG"
