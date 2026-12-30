#!/usr/bin/env bash
# item 720: the kv4 filter in parallel (the default test threads) on the MERGED tree and on
# origin/main, one binary each, under ONE item lease hold with the 900 s gap kept (the gap is
# measured from the latest release across the lease logs, by time, not by file order). The builds
# are CPU and precede the hold; each binary is copied aside because the shared target names both
# by crate metadata. Log: ~/item720-kv4-par.log. Launched in the background through sync.sh.
set -u
export ITEM720_DATA=$HOME/item720-data
export CARGO_TARGET_DIR=$HOME/factory/.target/apeiron-shared
cd ~/factory/item720-perrow || exit 1
. ./evidence/item720/env.sh
LOG=$HOME/item720-kv4-par.log
T=$(printf '%d' 0x12c)
export KV4_T=$T
BIN=$CARGO_TARGET_DIR/release/deps/nous-83090764991796ae
{
  echo "start $(date -u +%FT%TZ)"
  echo "== build merged $(date -u +%FT%TZ)"
  ( cd ~/factory/item720-perrow && cargo test --release --locked -p nous --features gpu --lib --no-run 2>&1 | tail -1 )
  cp "$BIN" ~/item720-bin-merged && sha256sum ~/item720-bin-merged
  echo "== build main $(date -u +%FT%TZ)"
  ( cd ~/factory/item720-main && cargo test --release --locked -p nous --features gpu --lib --no-run 2>&1 | tail -1 )
  cp "$BIN" ~/item720-bin-main && sha256sum ~/item720-bin-main
  # the 900 s gap from the latest release in either lease log
  last=$(grep -h "lease release" "$HOME"/factory/item720-lease.log "$HOME"/factory/item717-lease.log 2>/dev/null | sed -E 's/.*end=([^ ]+) rc=.*/\1/' | sort | tail -1)
  ls=$(date -u -d "$last" +%s 2>/dev/null || date -u +%s)
  w=$((900 - ($(date -u +%s) - ls)))
  if [ "$w" -gt 0 ]; then echo "gap: waiting ${w}s from the last release $last"; sleep "$w"; fi
  echo "== hold $(date -u +%FT%TZ)"
  bash evidence/item720/hold.sh bash -c '
    for side in merged main; do
      for rep in 1 2; do
        echo "== $side parallel run $rep $(date -u +%FT%TZ)"
        timeout "$KV4_T" "$HOME/item720-bin-$side" kv4 --test-threads=8 2>&1 | grep -E "^test |test result|panicked" | tail -10
        echo "   rc=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
        pkill -KILL -f "item720-bin-$side kv4" 2>/dev/null
      done
    done
  ' 2>&1 | grep -vE "^\s*$"
  echo "end $(date -u +%FT%TZ)"
} > "$LOG" 2>&1
