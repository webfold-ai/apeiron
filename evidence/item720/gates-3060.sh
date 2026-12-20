#!/usr/bin/env bash
# item 720: the contributor gate on the 3060 box (CPU and documentation checks; the GPU suite runs
# without a lease only for its non-ignored device tests, which are correctness checks).
set -u
mkdir -p evidence/item720/gates
G=evidence/item720/gates
step() { local name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; ( "$@" ) > "$G/$name.log" 2>&1; local rc=$?; echo "   rc=$rc $(grep -E 'test result' $G/$name.log | tail -1)"; echo "$name rc=$rc" >> "$G/summary.txt"; }
: > "$G/summary.txt"
step check        timeout 1500 cargo check --workspace --all-features --locked
step fmt          cargo fmt --all -- --check
step clippy       timeout 2400 cargo clippy --workspace --all-features --all-targets --locked -- -D warnings
step loader       timeout 900 cargo test --release --locked -p nous --features gpu --lib -- gpu::vulkan
step kv4          timeout 900 cargo test --release --locked -p nous --features gpu --lib -- kv4
step claims       python3 tools/check-claims.py
step bookcheck    python3 tools/book-check.py
step gpulib       timeout 2400 cargo test --release --locked -p nous --features gpu --lib
cat "$G/summary.txt"
