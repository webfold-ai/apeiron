#!/bin/bash
export CARGO_TARGET_DIR=/root/target-shared
cd /root
env DEC_PDL=0 DEC_TL=1 DEC_PROF=1 ./gpu-bench-final /root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf --gen 128 --reps 1 --tmax 512 --tokenizer /root/models/qwen25-7b-tokenizer.json --prof > /root/tl-prof.log 2>&1
echo TLDONE
