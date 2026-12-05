set -u
cd ~/Workspace/apeiron-nq
export APEIRON_THREADS=8
M=~/models/qwen3-8b
LL=$M/Qwen3-8B-Q4_K_M.gguf
BIN=target/release/examples
for i in 1 2 3; do
  echo "=== round $i"
  echo "-- llama prefill"
  ~/llama.cpp/build/bin/llama-bench -m "$LL" -p 1827 -n 0 -t 8 -r 1 -o csv | tail -1
  echo "-- ours prefill"
  $BIN/prefill_width --model "$M/skeleton-q6k-q4kembed.gguf" --pack "$M/model.nqp" --tokens 1827 --reps 1 | tail -1
  echo "-- llama decode"
  ~/llama.cpp/build/bin/llama-bench -m "$LL" -p 0 -n 128 -t 8 -r 1 -o csv | tail -1
  echo "-- ours decode"
  $BIN/generate --model "$M/skeleton-q6k-q4kembed.gguf" --pack "$M/model.nqp" --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --prompt "The" --n 128 2>&1 | grep "^decode"
done
