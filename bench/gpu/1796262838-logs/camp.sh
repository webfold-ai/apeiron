#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
M5=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T=/root/models/qwen25-7b-tokenizer.json
for r in 1 2 3 4 5; do
  env DEC_PDL=0 DEC_LM_Q6=0 /root/gpu-bench-lm $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/camp-tg-ctl-$r.log 2>&1
  env DEC_PDL=0 /root/gpu-bench-lm $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/camp-tg-q6-$r.log 2>&1
done
for r in 1 2 3; do
  env DEC_PDL=0 DEC_LM_Q6=0 /root/gpu-bench-lm $M --prefill 512 --reps 3 --tmax 512 --tokenizer $T > /root/camp-pp-ctl-$r.log 2>&1
  env DEC_PDL=0 /root/gpu-bench-lm $M --prefill 512 --reps 3 --tmax 512 --tokenizer $T > /root/camp-pp-q6-$r.log 2>&1
done
for r in 1 2 3; do
  env DEC_PDL=0 DEC_LM_Q6=0 /root/gpu-bench-lm $M5 --gen 128 --reps 3 --tmax 512 > /root/camp-05b-ctl-$r.log 2>&1
  env DEC_PDL=0 /root/gpu-bench-lm $M5 --gen 128 --reps 3 --tmax 512 > /root/camp-05b-q6-$r.log 2>&1
done
echo CAMPDONE
