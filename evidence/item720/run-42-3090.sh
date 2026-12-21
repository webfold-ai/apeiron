#!/usr/bin/env bash
# item 720: the four oracles at the Decoration-42 head on the 3090 Ti host, each under the host's
# lease when the device is idle (a game holds it for hours at a time; a busy device refuses the
# hold, so this waits). The fold, the GDN tail and the tail use no float-precision decoration and
# are re-run for fresh receipts at this head beside the attention read, whose six sites changed.
# Launched in the background through sync-3090.sh; log ~/item720-42.log.
set -u
export ITEM720_DATA=$HOME/item720-data
cd ~/item720-apeiron || exit 1
LOG=$HOME/item720-42.log
idle() {
  read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
  [ "${util:-0}" -le 10 ] && [ "${mem:-0}" -le 2048 ]
}
run() {
  local test=$1 features=$2 name=$3
  while ! idle; do
    echo "device busy at $(date -u +%FT%TZ): $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | head -1); waiting 60s" >> "$LOG"
    sleep 60
  done
  bash evidence/item720/run-test.sh 3090ti "$test" "" "$features" "$name" >> "$LOG" 2>&1
  echo "done $test rc=$? $(date -u +%FT%TZ)" >> "$LOG"
}
{
  echo "start $(date -u +%FT%TZ)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
} > "$LOG"
run gpu_attn_read_exact gpu gpu_attn_read_exact
run gpu_fold_batch gpu gpu_fold_batch-decoration42
run gpu_gdn_tail_batch gpu gpu_gdn_tail_batch-decoration42
run gpu_pq2_coopmat gpu,expand-count gpu_pq2_coopmat-decoration42
echo "end $(date -u +%FT%TZ)" >> "$LOG"
