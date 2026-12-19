#!/bin/bash
cd /root
cp -f /root/target-shared/release/gpu-bench /root/gpu-bench-fc
B=/root/gpu-bench-fc
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
for r in 1 2; do
  env DEC_PDL=0 DEC_TL=1 DEC_TLI=1 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/fc-on-$r.log 2>&1
  env DEC_PDL=0 DEC_TL=1 DEC_TLI=1 DEC_Q6SUP=0 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/fc-off-$r.log 2>&1
done
echo FCDONE
