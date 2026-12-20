#!/usr/bin/env bash
# item 723: the host twin's `mul_add` on a build WITH the hardware FMA (`-C target-feature=+fma`):
# the baseline x86-64 build lowers `f64::mul_add` to libm's software `fma` (one row, for the
# chain's host read: compile with +fma or the fused score is five times the libm form's cost).
# One hold on the 3090 Ti host, the read's rows only. Usage (through sync-3090.sh):
#   nohup run-test-fma-3090.sh &
set -u
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$HOME/item723-target-fma DEC_PDL=0
export RUSTFLAGS="-C target-feature=+fma"
DATA=$HOME/item720-data
OUT=evidence/item723/3090ti
LOG=$OUT/gpu_attn_read_exact_host_fma.txt
{
  echo "== gpu_attn_read_exact (gpu,expand-count; RUSTFLAGS=-C target-feature=+fma) on 3090ti $(date -u +%FT%TZ)"
  echo "head: $(git -C . rev-parse HEAD 2>/dev/null || echo no-git)"
  echo "host: $(hostname) nproc $(nproc) $(free -m | awk '/MemAvailable/ {print "avail_mib=" $2}')"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,driver_version --format=csv,noheader
} > "$LOG"
BIN=$(cargo build --release --locked -p nous --features gpu,expand-count --test gpu_attn_read_exact --message-format=json 2>/dev/null \
  | python3 -c '
import sys, json
for line in sys.stdin:
    try:
        d = json.loads(line)
    except Exception:
        continue
    if d.get("reason") == "compiler-artifact" and d.get("executable"):
        print(d["executable"])
' | tail -1)
[ -z "$BIN" ] && { echo "BUILD FAILED" >> "$LOG"; exit 1; }
echo "binary: $BIN sha256 $(sha256sum "$BIN" | cut -d' ' -f1)" >> "$LOG"
timeout 3000 bash evidence/item723/hold-3090.sh host-fma env DEC_PDL=0 ITEM720_CAPTURE="$DATA/bonsai-capture-v1.bin" \
  ITEM720_CAPTURE_SHA256="$(cut -d' ' -f1 "$DATA/bonsai-capture-v1.bin.sha256")" \
  APEIRON_EXPECT_DEVICE='NVIDIA GeForce RTX 3090 Ti' \
  "$BIN" --include-ignored --nocapture --test-threads=1 --exact the_device_attention_read_is_the_host_read >> "$LOG" 2>&1
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)" >> "$LOG"
grep -E "^test |test result|ROW|PROJECTION|VERDICT f32" "$LOG" | tail -20
exit $rc
