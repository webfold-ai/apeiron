#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
env DEC_PDL=0 DEC_PROF=5 DEC_LM_Q6=0 /root/gpu-bench-lm $M --gen 128 --reps 1 --tmax 512 --tokenizer $T --prof > /root/prof-ctl.log 2>&1
echo "ctl rc=$?"
env DEC_PDL=0 DEC_PROF=5 /root/gpu-bench-lm $M --gen 128 --reps 1 --tmax 512 --tokenizer $T --prof > /root/prof-q6.log 2>&1
echo "q6 rc=$?"
echo PROFDONE
