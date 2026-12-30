#!/bin/bash
cd /root
cp -f /root/target-shared/release/gpu-bench /root/gpu-bench-g6
B=/root/gpu-bench-g6
M7=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T7=/root/models/qwen25-7b-tokenizer.json
M05=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T05=/root/models/qwen25-05b-tokenizer.json
for r in 1 2 3; do
  env DEC_PDL=0 DEC_TL=1 DEC_TLI=1 DEC_Q6SUP=0 $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/g6-off-$r.log 2>&1
  env DEC_PDL=0 DEC_TL=1 DEC_TLI=1            $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/g6-on-$r.log 2>&1
done
env DEC_PDL=0 DEC_TL=1 DEC_TLI=1 DEC_Q6SUP=0 $B $M7 --prefill 512 --reps 3 --tmax 512 --tokenizer $T7 > /root/g6-pp-off.log 2>&1
env DEC_PDL=0 DEC_TL=1 DEC_TLI=1            $B $M7 --prefill 512 --reps 3 --tmax 512 --tokenizer $T7 > /root/g6-pp-on.log 2>&1
env DEC_PDL=0 DEC_TL=1 DEC_TLI=1 DEC_PROF=1 DEC_Q6SUP=0 $B $M7 --gen 16 --reps 1 --tmax 512 --tokenizer $T7 --prof > /root/g6-prof-off.log 2>&1
env DEC_PDL=0 DEC_TL=1 DEC_TLI=1 DEC_PROF=1            $B $M7 --gen 16 --reps 1 --tmax 512 --tokenizer $T7 --prof > /root/g6-prof-on.log 2>&1
for r in 1 2 3; do
  env DEC_TL=1 DEC_TLI=1 DEC_Q6SUP=0 $B $M05 --gen 128 --reps 6 --tmax 512 --tokenizer $T05 > /root/g6-05-off-$r.log 2>&1
  env DEC_TL=1 DEC_TLI=1            $B $M05 --gen 128 --reps 6 --tmax 512 --tokenizer $T05 > /root/g6-05-on-$r.log 2>&1
done
echo G6DONE
