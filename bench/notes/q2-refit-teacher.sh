#!/bin/bash
set -euo pipefail
D=$HOME/models/qwen3-8b-base
REV=49e3418fbbbca6ecbdf9608b4d22e5a407081db4
BASE=https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/$REV
mkdir -p "$D"
{
  echo "== Qwen3-8B-Base download, revision $REV $(date -u)"
  for f in config.json model.safetensors.index.json tokenizer.json tokenizer_config.json \
    vocab.json merges.txt model-00001-of-00005.safetensors model-00002-of-00005.safetensors \
    model-00003-of-00005.safetensors model-00004-of-00005.safetensors \
    model-00005-of-00005.safetensors; do
    curl -fL -C - --retry 5 --retry-delay 5 -o "$D/$f" "$BASE/$f"
    echo "$f $(stat -c%s "$D/$f") B"
  done
  sha256sum "$D"/*
  echo "== done $(date -u)"
} > "$HOME/qwen3-8b-base-dl.out" 2>&1
