#!/usr/bin/env bash
# item 723: build one nous device test binary on a host and run it under that host's lease, the
# output captured to evidence/item723/<card>/<name>.txt. The capture (ITEM720_CAPTURE) is staged
# under $ITEM720_DATA on the host; the capture's sha256 is asserted by the test.
# Usage (through sync-3090.sh / sync.sh): run-test.sh 3090ti <test> <features> [<name>]   (ITEM723_FILTER: a test filter)
#        CARD   = 3090ti (hold-3090.sh) | 3060 (lease-run.sh)
set -u
CARD=$1; TEST=$2; FEATURES=${3:-gpu}; NAME=${4:-$TEST}
DATA=${ITEM720_DATA:-$HOME/item720-data}
OUT=evidence/item723/$CARD
mkdir -p "$OUT"
LOG=$OUT/$NAME.txt
{
  echo "== $TEST ($FEATURES) on $CARD $(date -u +%FT%TZ)"
  echo "head: $(git -C . rev-parse HEAD 2>/dev/null || echo no-git)"
  echo "host: $(hostname) nproc $(nproc) $(free -m | awk '/MemAvailable/ {print "avail_mib=" $2}')"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,driver_version,clocks.sm,clocks.mem,clocks.max.sm --format=csv,noheader
  echo "capture: $(cat $DATA/bonsai-capture-v1.bin.sha256 2>/dev/null)"
  echo "capture sha256 (recomputed): $(sha256sum $DATA/bonsai-capture-v1.bin | cut -d' ' -f1)"
} > "$LOG"
# the shared target directory serves other lanes' trees: a touch forces this tree's fingerprint
touch nous/src/lib.rs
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
  echo "BUILD FAILED: no executable from cargo; the lease is not taken for a stale binary" >> "$LOG"
  echo "BUILD FAILED (see cargo's output above)"; exit 1
fi
echo "binary: $BIN sha256 $(sha256sum "$BIN" | cut -d' ' -f1)" >> "$LOG"
if [ "$CARD" = 3060 ]; then
  HOLD=evidence/item723/lease-run.sh
  DEV='NVIDIA GeForce RTX 3060'
else
  HOLD=evidence/item723/hold-3090.sh
  DEV='NVIDIA GeForce RTX 3090 Ti'
fi
timeout 3000 "$HOLD" "attn-read-$CARD" env DEC_PDL=0 ITEM720_CAPTURE="$DATA/bonsai-capture-v1.bin" \
  ITEM720_CAPTURE_SHA256="$(cut -d' ' -f1 "$DATA/bonsai-capture-v1.bin.sha256")" \
  APEIRON_EXPECT_DEVICE="$DEV" \
  "$BIN" --include-ignored --nocapture --test-threads=1 ${ITEM723_FILTER:-} >> "$LOG" 2>&1
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)" >> "$LOG"
case "$rc" in
  75 | 78) echo "NOT RUN: the lease was not granted (rc=$rc) - the reading is in the lease log; no row was taken" >> "$LOG"; grep -E "NOT RUN|lease" "$HOME/${ITEM723_LEASE_LOG:-item723-lease.log}" 2>/dev/null | tail -2 >> "$LOG" ;;
esac
grep -E "^test |test result|SKIP|panicked|ROW|VERDICT|PROJECTION|chunk|differ|exp " "$LOG" | tail -80
exit $rc
