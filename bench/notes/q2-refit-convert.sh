#!/bin/bash
set -euo pipefail
D=$HOME/models/qwen3-8b-base
OUT=$HOME/models/qwen3-8b-base-bf16.gguf
{
  echo "== Qwen3-8B-Base BF16 GGUF conversion $(date -u)"
  sha256sum "$D/config.json" "$D/model.safetensors.index.json" "$D"/model-*-of-00005.safetensors
  git -C "$HOME/llama.cpp" log -1 --oneline
  python3 "$HOME/llama.cpp/convert_hf_to_gguf.py" --outtype bf16 --outfile "$OUT" "$D"
  ls -l "$OUT"
  sha256sum "$OUT"
  echo "== done $(date -u)"
} > "$HOME/convert-teacher.out" 2>&1
