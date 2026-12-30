#!/usr/bin/env bash
# item 720 (the Decoration-42 round): the loader tests (the `gpu::vulkan` filter) and the kv4 suite
# (each test alone in its own process: the parallel run stalls at the exit on main's binary), the
# one lib harness binary run under ONE lease hold. Usage (inside hold.sh, through gates.sh):
# loader-kv4.sh <the lib harness binary>
set -u
H=$1
echo "== the loader tests: $H gpu::vulkan"
timeout 300 "$H" gpu::vulkan 2>&1 | grep -E '^test |test result|SKIP|panicked'
echo "== the kv4 suite, each test alone"
bash "$(dirname "$0")/kv4-each.sh" "$H"
