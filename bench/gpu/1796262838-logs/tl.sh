#!/bin/bash
cd /root
M=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T=/root/models/qwen25-7b-tokenizer.json
B=/root/gpu-bench-final3
for r in 1 2 3 4 5; do
  if [ $((r % 2)) -eq 1 ]; then
    env DEC_PDL=0 DEC_TL=0 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/tl-off-$r.log 2>&1
    env DEC_PDL=0 DEC_TL=1 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/tl-on-$r.log 2>&1
  else
    env DEC_PDL=0 DEC_TL=1 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/tl-on-$r.log 2>&1
    env DEC_PDL=0 DEC_TL=0 $B $M --gen 128 --reps 3 --tmax 512 --tokenizer $T > /root/tl-off-$r.log 2>&1
  fi
done
env DEC_PDL=0 DEC_TL=1 DEC_PROF=1 $B $M --gen 16 --reps 1 --tmax 512 --tokenizer $T --prof > /root/tl-prof.log 2>&1
echo TLDONE
