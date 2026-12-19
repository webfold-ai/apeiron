cd /root
run() {
  name=$1; sk=$2; u=$3
  env DEC_PDL=0 DEC_TL=0 DEC_UNROLL=$u DEC_SPLITK=$sk DEC_PROF=5 timeout 900 /root/gpu-bench-unroll /root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf --gen 128 --reps 1 --tmax 512 --tokenizer /root/models/qwen25-7b-tokenizer.json --prof > out/$name.log 2>&1
  echo "$name $(grep -oE 'SEQHASH [0-9a-f]+' out/$name.log) $(grep -oE 'mean [0-9.]+ tok/s' out/$name.log) $(grep -oE 'PROFSUM [0-9.]+' out/$name.log)"
}
run s8k 8192 2
run s32k 32768 2
run s32k4 32768 4
echo RUNDONE
