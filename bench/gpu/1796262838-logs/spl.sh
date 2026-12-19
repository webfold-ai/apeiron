#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
M5=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T=/root/models/qwen25-7b-tokenizer.json
for r in 1 2 3 4 5; do
  env DEC_PDL=0 DEC_QKV_SPLIT=0 /root/gpu-bench-lm $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/spl-tg-off-$r.log 2>&1
  env DEC_PDL=0 /root/gpu-bench-lm $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/spl-tg-on-$r.log 2>&1
done
for r in 1 2 3; do
  env DEC_PDL=0 /root/gpu-bench-lm $M --prefill 512 --reps 3 --tmax 512 --tokenizer $T > /root/spl-pp-on-$r.log 2>&1
  env DEC_PDL=0 DEC_QKV_SPLIT=0 /root/gpu-bench-lm $M --prefill 512 --reps 3 --tmax 512 --tokenizer $T > /root/spl-pp-off-$r.log 2>&1
done
for r in 1 2 3; do
  env DEC_PDL=3 DEC_QKV_SPLIT=0 /root/gpu-bench-lm $M5 --gen 128 --reps 3 --tmax 512 > /root/spl-05b-off-$r.log 2>&1
  env DEC_PDL=3 /root/gpu-bench-lm $M5 --gen 128 --reps 3 --tmax 512 > /root/spl-05b-on-$r.log 2>&1
done
echo SPLDONE
