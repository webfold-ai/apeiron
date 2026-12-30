#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
LB=/root/llama.cpp/build-vk/bin/llama-bench
for r in 1 2 3 4 5; do
  if [ $((r % 2)) -eq 1 ]; then
    env DEC_PDL=0 /root/gpu-bench-final3 $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/pair-ape-$r.log 2>&1
    $LB -m $M -p 0 -n 128 -r 3 -ngl 99 > /root/pair-llama-$r.log 2>&1
  else
    $LB -m $M -p 0 -n 128 -r 3 -ngl 99 > /root/pair-llama-$r.log 2>&1
    env DEC_PDL=0 /root/gpu-bench-final3 $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/pair-ape-$r.log 2>&1
  fi
done
env DEC_PDL=0 /root/gpu-bench-final3 $M --prefill 512 --reps 3 --tmax 512 --tokenizer $T > /root/pair-pp.log 2>&1
echo PAIRDONE
