#!/bin/bash
# Q2 refit, pre-campaign stages on the GCP L4: the 128x2048 calibration base, the reference
# statistics, the dump, the layer-0 preflight and the 8-token PPL. Idempotent: a stage whose
# output exists is skipped. Run as `lucas` on the host; logs to ~/q2-stages.log.
set -euo pipefail
exec >> "$HOME/q2-stages.log" 2>&1
set -x
cd "$HOME/apeiron"
export DISPLAY=:99
export RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
TAG=s128
ROOT=$HOME/nq-q2
MODEL=$HOME/models/qwen3-8b-base-bf16.gguf
TOKENIZER=$HOME/models/qwen3-8b-base/tokenizer.json
BASE=$ROOT/calib.s128.kld
CACHE=$ROOT/cache
DUMP=$ROOT/dump
LOOP=$ROOT/loop
PACK=$LOOP/nq-100/pack-l0.nqp
mkdir -p "$ROOT" "$CACHE" "$DUMP" "$LOOP/nq-100"
sudo mkdir -p /workspace
sudo ln -sfn "$HOME/NanoQuant" /workspace/NanoQuant

echo "== host $(date -u)"
ls -l /dev/nvidia0 /dev/nvidiactl; DISPLAY=:99 vulkaninfo --summary 2>&1 | grep -m1 -A2 "deviceName.*NVIDIA"
sha256sum "$MODEL" "$TOKENIZER" "$HOME/wiki.train.raw" "$HOME/wiki.test.raw"

echo "== device"
# The banner is printed before the model opens; a path that does not exist fails right after it,
# so this probe does not spend a layer-0 fit. The preflight exercises the device on real weights.
target/release/examples/nq_fit --model "$ROOT/no-such-model.gguf" --layers 0 --kinds q \
  --ones-norm --require-device > "$ROOT/device.out" 2>&1 || true
head -1 "$ROOT/device.out"
grep -q "limb device: present" "$ROOT/device.out"

echo "== base"
if [ ! -s "$BASE" ]; then
  APEIRON_NQ_TEXT=$HOME/wiki.train.raw APEIRON_NQ_TOKENIZER=$TOKENIZER APEIRON_NQ_BASE=$BASE \
  APEIRON_NQ_NCTX=2048 APEIRON_NQ_SAMPLES=128 APEIRON_NQ_SEED=0 \
    cargo test --release --locked --features gpu --test learn_nanoquant -- \
      --ignored --exact nq_calib_base --nocapture
fi

echo "== statistics (reference collect_stats, online, shrink 0.4)"
if [ ! -s "$CACHE/g0.$TAG.qkv.diag.i64" ]; then
  MODEL=$HOME/models/qwen3-8b-base BASE=$BASE OUT=$CACHE NLAYER=36 \
    ~/venv/bin/python bench/gpu/campaign/import_stats.py
fi

echo "== dump"
if [ ! -s "$DUMP/calib_ids.i32" ]; then
  APEIRON_CALIB_MODEL=$MODEL APEIRON_NQ_MODEL=$MODEL APEIRON_CALIB_BASE=$BASE \
  APEIRON_CALIB_CACHE=$CACHE APEIRON_NQ_DUMP=$DUMP APEIRON_NQ_SAMPLES=128 \
  APEIRON_CALIB_STRATEGY=online APEIRON_CALIB_SHRINK=0.4 APEIRON_NQ_PPM=1000000 \
    cargo test --release --locked --features gpu --test learn_calib -- \
      --ignored --exact nq_dump_write --nocapture
fi

echo "== preflight block 0"
APEIRON_NQ_MODEL=$MODEL APEIRON_NQ_DUMP=$DUMP APEIRON_NQ_LOOP=$LOOP APEIRON_NQ_TAG=nq-100 \
APEIRON_NQ_BLOCKS=0..1 APEIRON_NQ_SAMPLES=128 APEIRON_NQ_NCTX=2048 APEIRON_NQ_PACK_ONLY=0 \
APEIRON_NQ_HOST_STREAMS=1 APEIRON_NQ_PACK=$PACK \
  cargo test --release --locked --features gpu --test learn_block_tune -- \
    --ignored --exact block_loop --nocapture

echo "== ppl 8 tokens"
target/release/examples/ppl --model "$MODEL" --tokenizer "$TOKENIZER" --data "$HOME/wiki.test.raw" \
  --pack "$PACK" --tokens 8 --ctx 8 --partial-window

sha256sum "$BASE" "$PACK" "$DUMP/calib_ids.i32" "$CACHE/g0.$TAG.qkv.diag.i64"
echo "== stages done $(date -u)"
