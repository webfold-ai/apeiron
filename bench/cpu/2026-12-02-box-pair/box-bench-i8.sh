#!/usr/bin/env bash
# The same 8B pair on the box with the i8 KV carrier (the laptop's T1 base).
set -euo pipefail
cd "$HOME"
L="$HOME/box-logs"
P="$HOME/prompt-2k.txt"
AP="$HOME/Workspace/apeiron-nq/target/release/examples/generate"
MODEL="$HOME/models/nq8b-v4-s0/skeleton.gguf"
PACK="$HOME/models/nq8b-v4-s0/model.nqp"
TOK="$HOME/models/qwen3-8b/tokenizer.json"

for i in 1 2 3; do
  APEIRON_THREADS=8 APEIRON_KV_CARRIER=i8 /usr/bin/time -v "$AP" --model "$MODEL" \
    --pack "$PACK" --tokenizer "$TOK" --n 128 < "$P" > "$L/apeiron-i8-r$i.log" 2>&1
  grep -E 'prefill|decode|Maximum resident' "$L/apeiron-i8-r$i.log" | sed "s/^/apeiron-i8 r$i /"
done
echo BOX_BENCH_I8_DONE
