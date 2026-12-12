#!/usr/bin/env bash
# The KV-pool arms pipeline on the build box, stripped-profile per the owner's box rules:
# fmt + clippy gate, stage 0 (baselines + arms 0-2), stage 1 (ridge fits + arms 3/4).
# Started only on the owner's relayed health signal; one detached box-run job holds the slot.
set -u
cd /home/ctown-admin/factory/gurnard || exit 1
export CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR=/home/ctown-admin/factory/.target/gurnard-kvpool
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_PROFILE_TEST_DEBUG=0
export CARGO_INCREMENTAL=0
export APEIRON_PPL_MODEL=/home/ctown-admin/factory/peewee-models/models/gguf/qwen05b-Q4_K_M.gguf
export APEIRON_KV_CARRIER=q32
export APEIRON_KVPOOL_TMP=/home/ctown-admin/kvpool-tmp
export APEIRON_KVPOOL_TOKENS=2048
mkdir -p "$APEIRON_KVPOOL_TMP"

echo "=== fmt (this lane's file)"
rustfmt --edition 2024 --check tests/kv_pool_maps.rs && echo FMT_OK || { echo FMT_FAIL; exit 1; }

echo "=== build test target (release, stripped, single test target)"
timeout 1700 cargo test --release --locked --test kv_pool_maps --no-run 2>&1 | tail -6
rc=${PIPESTATUS[0]}
echo "BUILD_EXIT=$rc"
if [ "$rc" -ne 0 ]; then echo PIPELINE_FAIL; exit 1; fi

echo "=== clippy (single test target; -A skips only the pre-existing lib dead-code/unused-import hits the all-features gate profile silences)"
cargo clippy --release --locked --test kv_pool_maps -- -D warnings -A dead-code -A unused-imports 2>&1 | tail -6
rc=${PIPESTATUS[0]}
echo "CLIPPY_EXIT=$rc"
if [ "$rc" -ne 0 ]; then echo PIPELINE_FAIL; exit 1; fi

echo "=== stage 0: baselines + arms 0-2"
bash scripts/kvpool-stage0.sh
echo "=== stage 1: ridge fits + arms 3/4"
bash scripts/kvpool-stage1.sh
echo "=== tmp dir"
du -sh "$APEIRON_KVPOOL_TMP"
echo PIPELINE_DONE
