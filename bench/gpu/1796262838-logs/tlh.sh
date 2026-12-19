#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
B=/root/gpu-bench-final4
for r in 1 2 3; do
  for arm in "0 2" "1 2" "1 4" "1 1"; do
    set -- $arm
    env DEC_PDL=0 DEC_TL=$1 DEC_UNROLL=$2 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/tlh-$1-$2-$r.log 2>&1
  done
done
env DEC_PDL=0 DEC_TL=1 DEC_PROF=1 $B $M --gen 16 --reps 1 --tmax 512 --tokenizer $T --prof > /root/tlh-prof.log 2>&1
echo TLHDONE
