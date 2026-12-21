#!/usr/bin/env bash
# item 720: build one nous device test binary on a host and run it under that host's lease, the
# output captured to evidence/item720/<card>/<name>.txt. The capture (ITEM720_CAPTURE) and the
# artifact (PQ2_BONSAI) are staged under $ITEM720_DATA and $CHECKPOINT on the host; the capture's
# sha256 is asserted by the test.
# Usage (through sync-3090.sh / sync.sh): run-test.sh 3090ti gpu_fold_batch <filter> [<features>] [<name>]
#        CARD   = 3090ti (hold-3090.sh, the device asserted as RTX 3090 Ti) | 3060 (hold.sh)
set -u
CARD=$1; TEST=$2; FILTER=$3; FEATURES=${4:-gpu}; NAME=${5:-$TEST}
DATA=${ITEM720_DATA:-$HOME/item720-data}
ART=${CHECKPOINT:-$HOME/item688-models}
OUT=evidence/item720/$CARD
mkdir -p "$OUT"
LOG=$OUT/$NAME.txt
{
  echo "== $TEST ${FILTER:-(all)} ($FEATURES) on $CARD $(date -u +%FT%TZ)"
  echo "head: $(git -C . rev-parse HEAD 2>/dev/null || echo no-git)"
  echo "host: $(hostname) nproc $(nproc) $(free -m | awk '/MemAvailable/ {print "avail_mib=" $2}')"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,driver_version,clocks.sm,clocks.mem,clocks.max.sm --format=csv,noheader
  echo "capture: $(cat $DATA/bonsai-capture-v1.bin.sha256 2>/dev/null)"
  echo "capture sha256 (recomputed): $(sha256sum $DATA/bonsai-capture-v1.bin | cut -d' ' -f1)"
} > "$LOG"
BIN=$(cargo build --release --locked -p nous --features "$FEATURES" --test "$TEST" --message-format=json 2>/dev/null \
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
if [ -z "$BIN" ]; then
  # the older cargo layout: target/<profile>/deps/<test>-<hash>
  BIN=$(ls -t "$CARGO_TARGET_DIR"/release/deps/"$TEST"-* 2>/dev/null | grep -v '\.d$' | head -1)
fi
echo "binary: $BIN sha256 $(sha256sum "$BIN" | cut -d' ' -f1)" >> "$LOG"
if [ "$CARD" = 3060 ]; then
  HOLD=evidence/item720/hold.sh
  DEV='NVIDIA GeForce RTX 3060'
else
  HOLD=evidence/item720/hold-3090.sh
  DEV='NVIDIA GeForce RTX 3090 Ti'
fi
NAME_AT=Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf  # the chain's artifact [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23]
timeout 3000 "$HOLD" env DEC_PDL=0 ITEM720_CAPTURE="$DATA/bonsai-capture-v1.bin" \
  ITEM720_CAPTURE_SHA256="$(cut -d' ' -f1 "$DATA/bonsai-capture-v1.bin.sha256")" \
  PQ2_BONSAI="$ART/$NAME_AT" \
  APEIRON_EXPECT_DEVICE="$DEV" \
  "$BIN" --include-ignored --nocapture --test-threads=1 $FILTER >> "$LOG" 2>&1
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)" >> "$LOG"
grep -E "^test |test result|SKIP|panicked|ROW|TAIL|REFUSED|chunk |differ" "$LOG" | tail -60
exit $rc
