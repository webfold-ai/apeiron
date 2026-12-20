#!/usr/bin/env bash
# item 720: the contributor gate on the 3090 Ti host. The CPU and documentation checks (check,
# fmt, clippy, claims, book-check) run unleased; the test steps (the loader tests, the kv4 suite,
# the gpu lib suite) run their device tests, so each is ONE binary under the host's lease
# (hold-3090.sh); the host has no gap rule - the lease serializes the holds. The host's toolchain
# is newer than the box's, so the base's clippy is red here on two lints this diff does not touch
# (the record names them). Usage (through sync-3090.sh): nohup bash evidence/item720/gates-3090.sh &
set -u
export ITEM720_DATA=${ITEM720_DATA:-$HOME/item720-data}
. ./evidence/item720/env-3090.sh
mkdir -p evidence/item720/gates-3090
G=evidence/item720/gates-3090
step() { local name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; ( "$@" ) > "$G/$name.log" 2>&1; local rc=$?; echo "   rc=$rc $(grep -E 'test result' $G/$name.log | tail -1)"; echo "$name rc=$rc" >> "$G/summary.txt"; }
leased() { local name=$1; shift; step "$name" bash evidence/item720/hold-3090.sh "$@"; }
: > "$G/summary.txt"
step check        timeout 2400 cargo check --workspace --all-features --locked
step fmt          cargo fmt --all -- --check
step clippy       timeout 3000 cargo clippy --workspace --all-features --all-targets --locked -- -D warnings
step claims       python3 tools/check-claims.py
step bookcheck    python3 tools/book-check.py
leased loader     timeout 900 cargo test --release --locked -p nous --features gpu --lib -- gpu::vulkan
leased kv4        timeout 900 cargo test --release --locked -p nous --features gpu --lib -- kv4
leased gpulib     timeout 3000 cargo test --release --locked -p nous --features gpu --lib
cat "$G/summary.txt"
