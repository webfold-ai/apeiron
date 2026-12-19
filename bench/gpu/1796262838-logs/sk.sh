#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
B=/root/gpu-bench-final3
for sk in 16384 8192 4096 2048 73728; do
  for r in 1 2; do
    env DEC_PDL=0 DEC_TL=0 DEC_SPLITK=$sk $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/sk-$sk-$r.log 2>&1
  done
done
for sk in 16384 4096 2048; do
  env DEC_PDL=0 DEC_TL=0 DEC_SPLITK=$sk DEC_PROF=1 $B $M --gen 16 --reps 1 --tmax 512 --tokenizer $T --prof > /root/sk-prof-$sk.log 2>&1
done
echo SKDONE
