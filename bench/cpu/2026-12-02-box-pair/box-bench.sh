#!/usr/bin/env bash
# Paired 8B run on the box: llama.cpp Q4_K_M against the 1.0 b/w pack, same prompt, 2k, 8 threads.
set -euo pipefail
cd "$HOME"
L="$HOME/box-logs"
mkdir -p "$L"
P="$HOME/prompt-2k.txt"
M8="$HOME/models/qwen3-8b-q4km/Qwen3-8B-Q4_K_M.gguf"
LL="$HOME/llama-src/build/bin/llama-completion"
AP="$HOME/Workspace/apeiron-nq/target/release/examples/generate"
MODEL="$HOME/models/nq8b-v4-s0/skeleton.gguf"
PACK="$HOME/models/nq8b-v4-s0/model.nqp"
TOK="$HOME/models/qwen3-8b/tokenizer.json"

sha256sum "$M8" | tee "$L/q4km.sha"
ls -l "$M8" | tee -a "$L/q4km.sha"

for i in 1 2 3; do
  "$LL" -m "$M8" -p "$(cat "$P")" -n 128 -c 2048 -t 8 --temp 0 -st \
    > "$L/llamacpp-q4km-r$i.log" 2>&1
  grep -E 'prompt eval time|eval time' "$L/llamacpp-q4km-r$i.log" | sed "s/^/llama r$i /"
done

for i in 1 2 3; do
  APEIRON_THREADS=8 /usr/bin/time -v "$AP" --model "$MODEL" --pack "$PACK" \
    --tokenizer "$TOK" --n 128 < "$P" > "$L/apeiron-tile-r$i.log" 2>&1
  grep -E 'prefill|decode|Maximum resident' "$L/apeiron-tile-r$i.log" | sed "s/^/apeiron r$i /"
done

for i in 1 2; do
  APEIRON_THREADS=8 APEIRON_ATTN_TILE=0 /usr/bin/time -v "$AP" --model "$MODEL" \
    --pack "$PACK" --tokenizer "$TOK" --n 128 < "$P" > "$L/apeiron-tile0-r$i.log" 2>&1
  grep -E 'prefill|decode|Maximum resident' "$L/apeiron-tile0-r$i.log" | sed "s/^/apeiron-exact r$i /"
done

echo BOX_BENCH_DONE
