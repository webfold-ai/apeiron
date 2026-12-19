#!/bin/bash
cd /root
cp -f /root/target-shared/release/gpu-bench /root/gpu-bench-aw
B=/root/gpu-bench-aw
M7=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T7=/root/models/qwen25-7b-tokenizer.json
M05=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T05=/root/models/qwen25-05b-tokenizer.json
C="DEC_PDL=0 DEC_TL=1 DEC_TLI=1 DEC_Q6SUP=1"
for r in 1 2; do
  env $C                      $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/aw-ctl-$r.log 2>&1
  env $C DEC_ACTQ_WG=128      $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/aw-128-$r.log 2>&1
  env $C DEC_ACTQ_WG=64       $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/aw-64-$r.log 2>&1
done
env $C DEC_PROF=1               $B $M7 --gen 16 --reps 1 --tmax 512 --tokenizer $T7 --prof > /root/aw-prof-ctl.log 2>&1
env $C DEC_PROF=1 DEC_ACTQ_WG=128 $B $M7 --gen 16 --reps 1 --tmax 512 --tokenizer $T7 --prof > /root/aw-prof-128.log 2>&1
for r in 1 2 3; do
  env DEC_TL=1 DEC_TLI=1 DEC_Q6SUP=1            $B $M05 --gen 128 --reps 6 --tmax 512 --tokenizer $T05 > /root/aw-05-ctl-$r.log 2>&1
  env DEC_TL=1 DEC_TLI=1 DEC_Q6SUP=1 DEC_ACTQ_WG=128 $B $M05 --gen 128 --reps 6 --tmax 512 --tokenizer $T05 > /root/aw-05-128-$r.log 2>&1
done
echo AWDONE
