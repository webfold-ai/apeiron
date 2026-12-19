#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
M5=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T5=/root/models/qwen25-05b-tokenizer.json
T=/root/models/qwen25-7b-tokenizer.json
for r in 1 2 3; do
  env DEC_PDL=3 DEC_QKV_SPLIT=0 /root/gpu-bench-lm $M5 --gen 128 --reps 3 --tmax 512 --tokenizer $T5 > /root/b05-off-$r.log 2>&1
  env DEC_PDL=3 /root/gpu-bench-lm $M5 --gen 128 --reps 3 --tmax 512 --tokenizer $T5 > /root/b05-on-$r.log 2>&1
done
env DEC_PDL=0 /root/gpu-bench-lm $M --gen 16 --reps 1 --tmax 512 --tokenizer $T --prof > /root/pf-on.log 2>&1
env DEC_PDL=0 DEC_QKV_SPLIT=0 /root/gpu-bench-lm $M --gen 16 --reps 1 --tmax 512 --tokenizer $T --prof > /root/pf-off.log 2>&1
env DEC_PDL=0 DEC_SEGS=512x3584:8 /root/gpu-bench-lm $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/sg8.log 2>&1
env DEC_PDL=0 DEC_SEGS=512x3584:2 /root/gpu-bench-lm $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/sg2.log 2>&1
echo SPL2DONE
