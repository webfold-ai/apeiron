#!/usr/bin/env bash
# item 723: the contributor gate on the 3060 box (CPU and documentation checks; the gpu lib suite
# runs UNDER THE LEASE — it is a device run — with the capture staged, so its device tests run).
set -u
mkdir -p evidence/item723/gates
G=evidence/item723/gates
step() { local name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; ( "$@" ) > "$G/$name.log" 2>&1; local rc=$?; echo "   rc=$rc $(grep -E 'test result' $G/$name.log | tail -1)"; echo "$name rc=$rc" >> "$G/summary.txt"; }
: > "$G/summary.txt"
step check        timeout 1500 cargo check --workspace --all-features --locked
step fmt          cargo fmt --all -- --check
step clippy       timeout 2400 cargo clippy --workspace --all-features --all-targets --locked -- -D warnings
step loader       timeout 900 cargo test --release --locked -p nous --features gpu --lib -- gpu::vulkan
step kv4          timeout 900 cargo test --release --locked -p nous --features gpu --lib -- kv4
step claims       python3 tools/check-claims.py
step bookcheck    python3 tools/book-check.py
# the gpu lib suite is a device run: under the lease (the device is shared with other lanes, so the
# hold is retried while the lease is refused or times out — rc 75/78 — and the gap is kept), the
# capture staged (the lib's device tests take it); the suite itself is bounded at 5400 s once held
{
  echo "== gpulib $(date -u +%FT%TZ)"
  tries=0
  while :; do
    tries=$((tries + 1))
    timeout 7200 bash evidence/item723/lease-run.sh "gpulib-try-$tries" env DEC_PDL=0 ITEM720_CAPTURE="$HOME/item720-data/bonsai-capture-v1.bin" ITEM720_CAPTURE_SHA256="$(cut -d' ' -f1 "$HOME/item720-data/bonsai-capture-v1.bin.sha256")" timeout 5400 cargo test --release --locked -p nous --features gpu --lib > "$G/gpulib.log" 2>&1
    rc=$?
    echo "gpulib attempt $tries rc=$rc $(date -u +%FT%TZ)" >> "$G/gpulib.log"
    case "$rc" in
      75 | 78) echo "lease not taken (rc=$rc): pausing 300s" >> "$G/gpulib.log"; sleep 300 ;;
      *) break ;;
    esac
  done
  echo "   rc=$rc $(grep -E 'test result' $G/gpulib.log | tail -1)"
  echo "gpulib rc=$rc" >> "$G/summary.txt"
} > "$G/gpulib-step.log" 2>&1
cat "$G/summary.txt"
