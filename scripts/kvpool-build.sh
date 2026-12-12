#!/usr/bin/env bash
# Build gate + arm-0 reproduction gate for the KV-pool arms harness, in one box round-trip.
set -u
export CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR=/home/ctown-admin/factory/.target/gurnard-kvpool
export APEIRON_PPL_MODEL=/home/ctown-admin/factory/peewee-models/models/gguf/qwen05b-Q4_K_M.gguf
export APEIRON_KV_CARRIER=q32
cd /home/ctown-admin/factory/gurnard || exit 1
mkdir -p /home/ctown-admin/kvpool-tmp

echo "=== fmt (this lane's file; repo-wide fmt --check has a known pre-existing diff in src/engine/loader/nq.rs)"
rustfmt --edition 2024 --check tests/kv_pool_maps.rs && echo FMT_OK

echo "=== build test target (release, --locked)"
timeout 1700 cargo test --release --locked --test kv_pool_maps --no-run 2>&1 | tail -8
echo "BUILD_EXIT=${PIPESTATUS[0]}"

echo "=== clippy (all-features, this test target; matches the contributor gate's all-features)"
timeout 1700 cargo clippy --release --locked --all-features --test kv_pool_maps -- -D warnings 2>&1 | tail -25
echo "CLIPPY_EXIT=${PIPESTATUS[0]}"

echo "=== arm-0 reproduction gate (registered 128-token fixture)"
timeout 600 cargo test --release --locked --test kv_pool_maps arm0_registered_fixture_reproduction -- --ignored --nocapture 2>&1 | tail -12
echo "ARM0_EXIT=${PIPESTATUS[0]}"
echo BUILD_DONE
