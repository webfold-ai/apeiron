#!/bin/bash
# Paired 7B campaign: base (12bb96cd) vs two-level scale face (f267c662), DEC_TL isolates
# the face from the norm-tile gate. 5 order-balanced rounds; every run constructs its own model.
set -u
cd /root || exit 1
mkdir -p out
M7=/root/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
T7=/root/models/qwen25-7b-tokenizer.json
M05=/root/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
T05=/root/models/qwen25-05b-tokenizer.json
B=/root/gpu-bench-base
N=/root/gpu-bench-new
LV=/root/llama.cpp/build-vk/bin/llama-bench

{
  date -Is
  echo "commit f267c662"
  sha256sum "$B" "$N" "$M7" "$M05" "$T7" "$T05"
  lscpu | sed -n '1,20p'
  free -g
  nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm --format=csv
  vulkaninfo --summary 2>&1 | sed -n '1,40p'
} > out/meta.txt 2>&1

idle() {
  # llama-bench leaves the card busy for a moment; a run started inside that tail reads low
  # (the 2026-12-02 receipt's post-llama-bench rep 0 dipped to 448-620 tok/s on the 0.5B).
  for _ in $(seq 1 30); do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    [ "$u" -lt 5 ] && break
    sleep 2
  done
  nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader >> out/gpu.csv
}

# 7B tg128: cell binary DEC_TL round
tg() {
  local cell=$1 bin=$2 tl=$3 r=$4
  local log=out/7b-tg-$cell-r$r.log
  idle
  env DEC_PDL=0 DEC_TL="$tl" timeout 1800 "$bin" "$M7" --gen 128 --reps 3 --tmax 512 \
    --tokenizer "$T7" >"$log" 2>&1
  echo "EXIT=$?" >>"$log"
}

lv() { # llama.cpp Vulkan tg128, round
  local r=$1
  idle
  timeout 1800 "$LV" -m "$M7" -ngl 99 -p 0 -n 128 -r 3 -o json \
    >"out/7b-lv-tg-r$r.json" 2>"out/7b-lv-tg-r$r.err"
  echo "EXIT=$?" >>"out/7b-lv-tg-r$r.err"
}

echo "=== 7B tg128 rounds $(date -Is)" >> out/run.log
# Latin square: every cell in every position across the five rounds.
lv 1;  tg base "$B" 1 1; tg new0 "$N" 0 1; tg new1 "$N" 1 1
tg base "$B" 1 2; tg new1 "$N" 1 2; lv 2; tg new0 "$N" 0 2
tg new0 "$N" 0 3; lv 3; tg new1 "$N" 1 3; tg base "$B" 1 3
tg new1 "$N" 1 4; tg new0 "$N" 0 4; tg base "$B" 1 4; lv 4
lv 5; tg new1 "$N" 1 5; tg new0 "$N" 0 5; tg base "$B" 1 5

echo "=== 7B pp512 $(date -Is)" >> out/run.log
for cell in base new0 new1; do
  bin=$B; tl=1
  [ "$cell" = new0 ] && { bin=$N; tl=0; }
  [ "$cell" = new1 ] && { bin=$N; tl=1; }
  idle
  env DEC_PDL=0 DEC_TL="$tl" timeout 1800 "$bin" "$M7" --prefill 512 --reps 3 \
    --tokenizer "$T7" >"out/7b-pp-$cell.log" 2>&1
  echo "EXIT=$?" >>"out/7b-pp-$cell.log"
done
timeout 1800 "$LV" -m "$M7" -ngl 99 -p 512 -n 0 -r 3 -o json \
  >out/7b-lv-pp.json 2>out/7b-lv-pp.err
echo "EXIT=$?" >>out/7b-lv-pp.err

echo "=== 7B profile $(date -Is)" >> out/run.log
for cell in base new0 new1; do
  bin=$B; tl=1
  [ "$cell" = new0 ] && { bin=$N; tl=0; }
  [ "$cell" = new1 ] && { bin=$N; tl=1; }
  idle
  env DEC_PDL=0 DEC_TL="$tl" DEC_PROF=5 timeout 1800 "$bin" "$M7" --gen 64 --reps 1 \
    --prof --tokenizer "$T7" >"out/7b-prof-$cell.log" 2>&1
  echo "EXIT=$?" >>"out/7b-prof-$cell.log"
done

echo "=== 0.5B tg128 rounds $(date -Is)" >> out/run.log
# DEC_PDL stays at its default 3 for the 0.5B.
tg05() {
  local cell=$1 bin=$2 tl=$3 r=$4
  local log=out/05b-tg-$cell-r$r.log
  idle
  env DEC_TL="$tl" timeout 1800 "$bin" "$M05" --gen 128 --reps 3 --tmax 512 \
    --tokenizer "$T05" >"$log" 2>&1
  echo "EXIT=$?" >>"$log"
}
tg05 base "$B" 1 1; tg05 new0 "$N" 0 1; tg05 new1 "$N" 1 1
tg05 new1 "$N" 1 2; tg05 base "$B" 1 2; tg05 new0 "$N" 0 2
tg05 new0 "$N" 0 3; tg05 new1 "$N" 1 3; tg05 base "$B" 1 3

echo "=== split-K sweep $(date -Is)" >> out/run.log
for k in 24576 32768; do
  idle
  env DEC_PDL=0 DEC_TL=1 DEC_SPLITK=$k timeout 1800 "$N" "$M7" --gen 128 --reps 3 \
    --tmax 512 --tokenizer "$T7" >"out/7b-tg-new1-splitk$k.log" 2>&1
  echo "EXIT=$?" >>"out/7b-tg-new1-splitk$k.log"
done

{
  echo "=== done $(date -Is)"
  grep -H "BENCH\|SEQHASH\|prompt \"The capital\|mismatches\|PDL overflow\|EXIT" out/7b-tg-*.log out/05b-tg-*.log
  grep -H "BENCH\|argmax prefill\|DIAG\|EXIT" out/7b-pp-*.log
  for f in out/7b-lv-tg-r*.json; do
    if command -v python3 >/dev/null; then
      python3 - "$f" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(sys.argv[1], [round(r["avg_ts"],2) for r in d], [r["samples_ts"] for r in d])
PY
    else
      echo "$f $(grep -o '"avg_ts": [0-9.]*' "$f" | tr '\n' ' ')"
    fi
  done
} > out/SUMMARY.txt 2>&1
echo CAMPAIGN_DONE
