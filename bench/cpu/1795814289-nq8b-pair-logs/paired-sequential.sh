set -u
cd ~/Workspace/apeiron-nq
export APEIRON_THREADS=8
M=~/models/qwen3-8b
LL=~/models/qwen3-8b/Qwen3-8B-Q4_K_M.gguf
BIN=target/release/examples
~/bin/adg run -- cargo build --release --locked --examples || exit 1
for i in 1 2 3; do
  echo "=== round $i $(date -u +%H:%M:%S)"
  echo "--- llama prefill"
  ~/llama.cpp/build/bin/llama-bench -m "$LL" -p 1827 -n 0 -t 8 -r 1 -o json 2>&1 | tail -2
  echo "--- ours prefill"
  $BIN/prefill_width --model "$M/skeleton-q6k-q4kembed.gguf" --pack "$M/model.nqp" --tokens 1827 --reps 1 2>&1 | tail -4
  echo "--- llama decode"
  ~/llama.cpp/build/bin/llama-bench -m "$LL" -p 0 -n 128 -t 8 -r 1 -o json 2>&1 | tail -2
  echo "--- ours decode split"
  $BIN/phase_split --model "$M/skeleton-q6k-q4kembed.gguf" --pack "$M/model.nqp" --steps 24 2>&1 | grep -E "decode split|ms/token|^  [a-z]|pass" | head -16
  echo "--- ours drafted"
  $BIN/lookup_accept --model "$M/skeleton-q6k-q4kembed.gguf" --pack "$M/model.nqp" --first 42 --n 128 --ngram 2 --draft 8 --lookup-only 2>&1 | tail -3
done
