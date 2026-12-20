#!/usr/bin/env bash
# item 720: which kv4 test stalls on the merged tree. ONE binary under the item lease (hold.sh),
# each test alone with its own timeout inside the one hold, then the whole filter on one thread.
# Launched in the background through sync.sh; log ~/item720-kv4-hunt.log.
set -u
export ITEM720_DATA=$HOME/item720-data
cd ~/factory/item720-perrow || exit 1
. ./evidence/item720/env.sh
LOG=$HOME/item720-kv4-hunt.log
T=$(printf '%d' 0x78)
export KV4_BIN=$HOME/factory/.target/apeiron-shared/release/deps/nous-83090764991796ae
export KV4_T=$T
{
  echo "start $(date -u +%FT%TZ)"
  ls -la "$KV4_BIN" | cut -c20-120
  sha256sum "$KV4_BIN"
  # the 900 s gap from the latest release across the lease logs, by time (the first run of this
  # script took the last line of the concatenation, an older release: the hold at 16:46:19Z came
  # 59 s after the 16:45:20Z release - the one gap this lane broke, reported to the coordinator)
  last=$(grep -h "lease release" "$HOME"/factory/item720-lease.log "$HOME"/factory/item717-lease.log 2>/dev/null | sed -E 's/.*end=([^ ]+) rc=.*/\1/' | sort | tail -1)
  ls=$(date -u -d "$last" +%s 2>/dev/null || date -u +%s)
  wait=$((900 - ($(date -u +%s) - ls)))
  if [ "$wait" -gt 0 ]; then echo "gap: waiting ${wait}s from the last release $last"; sleep "$wait"; fi
  bash evidence/item720/hold.sh bash -c '
    for t in \
      gpu::nn::attn::kv4_pack_tests::fused_rope_kv_fold_k4_writes_the_cpu_pack \
      gpu::nn::attn::kv4_pack_tests::kv_seed_k4_writes_the_cpu_pack \
      gpu::nn::attn::kv4_pack_tests::pool_fill_v8_k4_is_a_copy \
      gpu::nn::attn::kv4_pack_tests::qkv_rope_absmax_layout_follows_the_subgroup_width \
      gpu::nn::attn::kv4_pack_tests::qkv_rope_batch_k4_seeds_the_cpu_pack \
      gpu::nn::attn::kv4_pack_tests::qkv_rope_batch_v_absmax_is_the_row_at_the_device_width \
      gpu::nn::attn::kv4_read_tests::flash_partial_fold_k4_writes_and_reads_the_cpu_carrier \
      gpu::nn::attn::kv4_read_tests::flash_partial_k4_reads_the_cpu_carrier; do
      echo "== $t $(date -u +%FT%TZ)"
      timeout "$KV4_T" "$KV4_BIN" --exact "$t" --test-threads=1 --nocapture 2>&1 | grep -E "^test |test result|panicked" | head -3
      echo "   rc=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
    done
  ' 2>&1 | grep -vE "^\s*$"
  echo "end $(date -u +%FT%TZ)"
} > "$LOG" 2>&1
