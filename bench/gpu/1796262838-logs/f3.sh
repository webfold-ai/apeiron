#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
M5=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T=/root/models/qwen25-7b-tokenizer.json
T5=/root/models/qwen25-05b-tokenizer.json
B=/root/gpu-bench-final3
for r in 1 2 3 4 5; do
  if [ $((r % 2)) -eq 1 ]; then
    env DEC_PDL=0 DEC_LM_Q6=0 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/f3-ctl-$r.log 2>&1
    env DEC_PDL=0 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/f3-q6-$r.log 2>&1
  else
    env DEC_PDL=0 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/f3-q6-$r.log 2>&1
    env DEC_PDL=0 DEC_LM_Q6=0 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/f3-ctl-$r.log 2>&1
  fi
done
env DEC_PDL=3 $B $M5 --gen 128 --reps 6 --tmax 512 --tokenizer $T5 > /root/f3-05b.log 2>&1
env DEC_PDL=0 DEC_PROF=1 DEC_LM_Q6=0 $B $M --gen 16 --reps 1 --tmax 512 --tokenizer $T --prof > /root/f3-pr-q8.log 2>&1
env DEC_PDL=0 DEC_PROF=1 $B $M --gen 16 --reps 1 --tmax 512 --tokenizer $T --prof > /root/f3-pr-q6.log 2>&1
echo F3DONE
