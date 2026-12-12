#!/usr/bin/env bash
# Stage 1 of the KV-pool arms: ridge fits and arms 3/4, both directions, reusing stage 0's
# baseline caches, logits files and meta files.
set -u
export CARGO_BUILD_JOBS=2
export CARGO_PROFILE_TEST_DEBUG=0
export CARGO_INCREMENTAL=0
export CARGO_TARGET_DIR=/home/ctown-admin/factory/.target/gurnard-kvpool
export APEIRON_PPL_MODEL=/home/ctown-admin/factory/peewee-models/models/gguf/qwen05b-Q4_K_M.gguf
export APEIRON_KV_CARRIER=q32
export APEIRON_KVPOOL_TMP=/home/ctown-admin/kvpool-tmp
export APEIRON_KVPOOL_STAGE=1
export APEIRON_KVPOOL_TOKENS=2048
cd /home/ctown-admin/factory/gurnard || exit 1
timeout 3500 cargo test --release --locked --test kv_pool_maps kvpool_arms -- --ignored --nocapture 2>&1
echo "STAGE1_EXIT=$?"
