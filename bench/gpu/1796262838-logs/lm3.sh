#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
env DEC_PDL=0 DEC_LM_Q6=0 DEC_LM_ACTQ=1 /root/gpu-bench-lm $M --gen 128 --reps 1 --tmax 512 --tokenizer $T --prof > /root/lm3-actq8.log 2>&1
echo "actq8 rc=$?"
env DEC_PDL=0 /root/gpu-bench-lm $M --gen 128 --reps 1 --tmax 512 --tokenizer $T --prof > /root/lm3-q6.log 2>&1
echo "q6 rc=$?"
grep -H "BENCH\|SEQHASH\|prompt\|mismatch" /root/lm3-*.log
echo LM3DONE
