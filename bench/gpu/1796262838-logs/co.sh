#!/bin/bash
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
B=/root/gpu-bench-final3
run() { name=$1; shift; env DEC_PDL=0 "$@" $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/co-$name.log 2>&1; }
run base
run coop1 DEC_COOP=1
run coop1p4 DEC_COOP=1 DEC_COOP_RPW=4 DEC_COOP_LOCAL=128
run coop1p1 DEC_COOP=1 DEC_COOP_RPW=1 DEC_COOP_LOCAL=32
env DEC_PDL=0 DEC_COOP=1 DEC_PROF=1 $B $M --gen 16 --reps 1 --tmax 512 --tokenizer $T --prof > /root/co-prof.log 2>&1
echo CODONE
