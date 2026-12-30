#!/bin/bash
cd /root
cp -f /root/target-shared/release/gpu-bench /root/gpu-bench-f2
B=/root/gpu-bench-f2
M7=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T7=/root/models/qwen25-7b-tokenizer.json
M05=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T05=/root/models/qwen25-05b-tokenizer.json
env DEC_PDL=0 $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/f2-def.log 2>&1
env DEC_PDL=0 DEC_TL=1 $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/f2-hw.log 2>&1
env DEC_PDL=0 DEC_TL=1 DEC_TLI=1 $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/f2-int.log 2>&1
env DEC_PDL=0 DEC_Q6SUP=0 $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/f2-off.log 2>&1
env $B $M05 --gen 128 --reps 6 --tmax 512 --tokenizer $T05 > /root/f2-05.log 2>&1
echo F2DONE
