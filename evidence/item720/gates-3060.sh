#!/usr/bin/env bash
# item 720: the contributor gate on the 3060 box. The CPU and documentation checks (check, fmt,
# clippy, claims, book-check) run unleased; the test steps (the loader tests, the kv4 suite, the
# gpu lib suite) run their device tests, so each is ONE binary under the item lease (hold.sh) with
# the 900 s gap before it - a gpu lib suite is a device run under the rule (the chain line's
# lease notice of 14:05Z). Usage (through sync.sh): nohup bash evidence/item720/gates-3060.sh &
set -u
export ITEM720_DATA=${ITEM720_DATA:-$HOME/item720-data}
. ./evidence/item720/env.sh
mkdir -p evidence/item720/gates
G=evidence/item720/gates
step() { local name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; ( "$@" ) > "$G/$name.log" 2>&1; local rc=$?; echo "   rc=$rc $(grep -E 'test result' $G/$name.log | tail -1)"; echo "$name rc=$rc" >> "$G/summary.txt"; }
# the 900 s gap from the last lease release in the item 717/720 lease logs
gap() {
  local last now ls wait
  last=$(grep -h "lease release" "$HOME/factory/item717-lease.log" "$HOME/factory/item720-lease.log" 2>/dev/null | tail -1 | sed -E 's/.*end=([^ ]+) rc=.*/\1/')
  [ -z "$last" ] && return 0
  now=$(date -u +%s)
  ls=$(date -u -d "$last" +%s 2>/dev/null) || return 0
  wait=$((900 - (now - ls)))
  if [ "$wait" -gt 0 ]; then echo "gap: waiting ${wait}s from the last release $last"; sleep "$wait"; fi
}
leased() { local name=$1; shift; gap; step "$name" bash evidence/item720/hold.sh "$@"; }
: > "$G/summary.txt"
step check        timeout 1500 cargo check --workspace --all-features --locked
step fmt          cargo fmt --all -- --check
step clippy       timeout 2400 cargo clippy --workspace --all-features --all-targets --locked -- -D warnings
step claims       python3 tools/check-claims.py
step bookcheck    python3 tools/book-check.py
leased loader     timeout 900 cargo test --release --locked -p nous --features gpu --lib -- gpu::vulkan
leased kv4        timeout 900 cargo test --release --locked -p nous --features gpu --lib -- kv4
leased gpulib     timeout 2400 cargo test --release --locked -p nous --features gpu --lib
cat "$G/summary.txt"
