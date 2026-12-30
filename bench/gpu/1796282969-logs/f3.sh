#!/bin/bash
cd /root
cp -f /root/target-shared/release/gpu-bench /root/gpu-bench-f3
B=/root/gpu-bench-f3
M7=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T7=/root/models/qwen25-7b-tokenizer.json
M05=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T05=/root/models/qwen25-05b-tokenizer.json
env DEC_PDL=0 $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/f3-def.log 2>&1
env DEC_PDL=0 DEC_TL=1 $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/f3-hw.log 2>&1
env DEC_PDL=0 DEC_TL=1 DEC_TLI=1 $B $M7 --gen 128 --reps 3 --tmax 512 --tokenizer $T7 > /root/f3-int.log 2>&1
env $B $M05 --gen 128 --reps 6 --tmax 512 --tokenizer $T05 > /root/f3-05.log 2>&1
bash -lc "cd /root/apeiron-new && CARGO_TARGET_DIR=/root/target-shared cargo test -p apeiron --lib --features gpu q6 -- --nocapture" > /root/f3-q6-tests.log 2>&1
nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader > /root/f3-clock.log 2>&1
echo F3DONE
