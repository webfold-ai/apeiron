#!/bin/bash
cd /root
B=/root/gpu-bench-fc
M7=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T7=/root/models/qwen25-7b-tokenizer.json
M05=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T05=/root/models/qwen25-05b-tokenizer.json
r7() { if [ "$1" = on ]; then env DEC_PDL=0 $B $M7 --gen 128 --reps 5 --tmax 512 --tokenizer $T7 > /root/df-on-$2.log 2>&1; else env DEC_PDL=0 DEC_Q6SUP=0 $B $M7 --gen 128 --reps 5 --tmax 512 --tokenizer $T7 > /root/df-off-$2.log 2>&1; fi; }
r7 on 1; r7 off 2; r7 off 3; r7 on 4
for arm in on off; do
  if [ $arm = on ]; then env $B $M05 --gen 128 --reps 6 --tmax 512 --tokenizer $T05 > /root/df-05-on.log 2>&1
  else env DEC_Q6SUP=0 $B $M05 --gen 128 --reps 6 --tmax 512 --tokenizer $T05 > /root/df-05-off.log 2>&1; fi
done
echo DFDONE
