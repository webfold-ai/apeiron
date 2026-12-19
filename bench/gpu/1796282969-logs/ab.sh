#!/bin/bash
cd /root
B=/root/gpu-bench-fc
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
C="DEC_PDL=0 DEC_TL=1 DEC_TLI=1"
run() { # arm seq
  if [ "$1" = on ]; then
    env $C            $B $M --gen 128 --reps 9 --tmax 512 --tokenizer $T > /root/ab-on-$2.log 2>&1
  else
    env $C DEC_Q6SUP=0 $B $M --gen 128 --reps 9 --tmax 512 --tokenizer $T > /root/ab-off-$2.log 2>&1
  fi
}
# A B B A  B A A B : positions balanced 4.5 / 4.5
run on 1; run off 2; run off 3; run on 4
run off 5; run on 6; run on 7; run off 8
echo ABDONE
