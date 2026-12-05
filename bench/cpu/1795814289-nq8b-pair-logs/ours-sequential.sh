set -u
cd ~/Workspace/apeiron-nq
export APEIRON_THREADS=8
M=~/models/qwen3-8b
BIN=target/release/examples
for i in 1 2 3; do
  echo "--- prefill $i"
  $BIN/prefill_width --model "$M/skeleton-q6k-q4kembed.gguf" --pack "$M/model.nqp" --tokens 1827 --reps 1 2>&1 | tail -1
  echo "--- decode $i"
  $BIN/generate --model "$M/skeleton-q6k-q4kembed.gguf" --pack "$M/model.nqp" --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --prompt "The" --n 128 2>&1 | grep -E "^decode"
done
