#!/bin/bash
# Paired 7B campaign: base (published 3e098518) vs the DEC_UNROLL=2 tree. 5 order-balanced
# rounds, reps 3 per run, every run constructs its own model; 7B tg128 / pp512 and 0.5B tg128.
set -u
cd /root || exit 1
rm -rf out-final && mkdir -p out-final
OUT=/root/out-final
M7=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T7=/root/models/qwen25-7b-tokenizer.json
M05=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T05=/root/models/qwen25-05b-tokenizer.json
B=/root/gpu-bench-base
N=/root/gpu-bench-final
LV=/root/llama.cpp/build-vk/bin/llama-bench

{
  date -Is
  echo "base = published 3e098518; new = DEC_UNROLL default 2, DEC_TL default 0"
  sha256sum "$B" "$N" "$M7" "$M05" "$T7" "$T05"
  nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm --format=csv
  vulkaninfo --summary 2>&1 | sed -n '1,30p'
} > "$OUT/meta.txt" 2>&1

idle() {
  for _ in $(seq 1 30); do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    [ "$u" -lt 5 ] && break
    sleep 2
  done
  nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader >> "$OUT/gpu.csv"
}

tg() { # cell bin round
  local cell=$1 bin=$2 r=$3
  local log=$OUT/7b-tg-$cell-r$r.log
  idle
  env DEC_PDL=0 timeout 1800 "$bin" "$M7" --gen 128 --reps 3 --tmax 512 \
    --tokenizer "$T7" >"$log" 2>&1
  echo "EXIT=$?" >>"$log"
}

echo "=== 7B tg128 $(date -Is)" >> "$OUT/run.log"
tg base "$B" 1; tg new "$N" 1
tg new  "$N" 2; tg base "$B" 2
tg base "$B" 3; tg new "$N" 3
tg new  "$N" 4; tg base "$B" 4
tg base "$B" 5; tg new "$N" 5

echo "=== 7B pp512 $(date -Is)" >> "$OUT/run.log"
for cell in base new; do
  bin=$B; [ "$cell" = new ] && bin=$N
  idle
  env DEC_PDL=0 timeout 1800 "$bin" "$M7" --prefill 512 --reps 3 \
    --tokenizer "$T7" >"$OUT/7b-pp-$cell.log" 2>&1
  echo "EXIT=$?" >>"$OUT/7b-pp-$cell.log"
done
idle
timeout 1800 "$LV" -m "$M7" -ngl 99 -p 512 -n 0 -r 3 -o json \
  >"$OUT/7b-lv-pp.json" 2>"$OUT/7b-lv-pp.err"
echo "EXIT=$?" >>"$OUT/7b-lv-pp.err"

echo "=== 7B profile $(date -Is)" >> "$OUT/run.log"
for cell in base new; do
  bin=$B; [ "$cell" = new ] && bin=$N
  idle
  env DEC_PDL=0 DEC_PROF=5 timeout 1800 "$bin" "$M7" --gen 64 --reps 1 \
    --prof --tokenizer "$T7" >"$OUT/7b-prof-$cell.log" 2>&1
  echo "EXIT=$?" >>"$OUT/7b-prof-$cell.log"
done

echo "=== 0.5B tg128 $(date -Is)" >> "$OUT/run.log"
# DEC_PDL stays at its default 3 for the 0.5B (the receipt's 840.72 configuration).
tg05() {
  local cell=$1 bin=$2 r=$3
  local log=$OUT/05b-tg-$cell-r$r.log
  idle
  timeout 1800 "$bin" "$M05" --gen 128 --reps 3 --tmax 512 \
    --tokenizer "$T05" >"$log" 2>&1
  echo "EXIT=$?" >>"$log"
}
tg05 base "$B" 1; tg05 new "$N" 1
tg05 new  "$N" 2; tg05 base "$B" 2
tg05 base "$B" 3; tg05 new "$N" 3
tg05 new  "$N" 4; tg05 base "$B" 4
tg05 base "$B" 5; tg05 new "$N" 5

{
  echo "=== done $(date -Is)"
  grep -H "BENCH\|SEQHASH\|prompt \"The capital\|mismatches\|PDL overflow\|EXIT" "$OUT"/7b-tg-*.log "$OUT"/05b-tg-*.log
  grep -H "BENCH\|argmax prefill\|DIAG\|EXIT" "$OUT"/7b-pp-*.log
  python3 - "$OUT/7b-lv-pp.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(sys.argv[1], [round(r["avg_ts"],2) for r in d], [r["samples_ts"] for r in d])
PY
} > "$OUT/SUMMARY.txt" 2>&1
echo CAMPAIGN_DONE
