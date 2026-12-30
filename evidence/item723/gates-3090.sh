#!/usr/bin/env bash
# item 723: the contributor gate on the 3090 Ti host (CPU and documentation checks; the gpu lib suite
# runs UNDER THE LEASE — it is a device run — with the capture staged, so its device tests run).
set -u
mkdir -p evidence/item723/gates-3090
G=evidence/item723/gates-3090
step() { local name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; ( "$@" ) > "$G/$name.log" 2>&1; local rc=$?; echo "   rc=$rc $(grep -E 'test result' $G/$name.log | tail -1)"; echo "$name rc=$rc" >> "$G/summary.txt"; }
: > "$G/summary.txt"
step check        timeout 2400 cargo check --workspace --all-features --locked
step fmt          cargo fmt --all -- --check
step clippy       timeout 3000 cargo clippy --workspace --all-features --all-targets --locked -- -D warnings
step loader       timeout 900 cargo test --release --locked -p nous --features gpu --lib -- gpu::vulkan
step kv4          timeout 900 cargo test --release --locked -p nous --features gpu --lib -- kv4
step claims       python3 tools/check-claims.py
step bookcheck    python3 tools/book-check.py
# the gpu lib suite is a device run: under the lease, the capture staged (the lib's device tests take it)
step gpulib       timeout 3000 bash evidence/item723/hold-3090.sh env DEC_PDL=0 cargo test --release --locked -p nous --features gpu --lib
cat "$G/summary.txt"
