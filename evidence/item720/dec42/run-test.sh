#!/usr/bin/env bash
# item 720 (the Decoration-42 round): run ONE copied test binary under the lease on a host and
# capture its output to evidence/item720/dec42/<card>/<name>.txt: the host, the device and its
# clocks, the head, the capture's recomputed sha256, the binary's sha256, the run. The capture
# (ITEM720_CAPTURE) is staged under $DATA and the artifact (PQ2_BONSAI) under $CHECKPOINT on the
# host; the tests assert both. One binary per hold; the gap is hold.sh's.
# Usage (through sync.sh / sync-3090.sh): run-test.sh <card> <test> [<filter>] [<name>]
#   card = 3060 (hold.sh, the device asserted as the RTX 3060) | 3090ti (hold-3090.sh)
#   test = a copied binary's name (nous for the lib harness; a test crate's name; a control's)
set -u
CARD=$1; TEST=$2; FILTER=${3:-}; NAME=${4:-$TEST}
: "${CHECKPOINT:?set CHECKPOINT to the directory holding the chain artifact}"
: "${BIN:?the copied binaries directory, from env.sh or env-3090.sh}"
cd "$(dirname "$0")/../../.." || exit 1
head=$(cat .head 2>/dev/null || echo no-head)
OUT=evidence/item720/dec42/$CARD; mkdir -p "$OUT"
LOG=$OUT/$NAME.txt
NAME_AT=Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf  # the chain's artifact
{
  echo "== $TEST ${FILTER:-(all)} on $CARD $(date -u +%FT%TZ)"
  echo "head: $head"
  echo "host: $(hostname) nproc $(nproc) $(free -m | awk '/MemAvailable/ {print "avail_mib=" $2}')"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,driver_version,clocks.sm,clocks.mem,clocks.max.sm --format=csv,noheader
  echo "capture: $(cat "$DATA/bonsai-capture-v1.bin.sha256" 2>/dev/null)"
  echo "capture sha256 (recomputed): $(sha256sum "$DATA/bonsai-capture-v1.bin" | cut -d' ' -f1)"
  echo "binary: $BIN/$TEST-$head sha256 $(sha256sum "$BIN/$TEST-$head" | cut -d' ' -f1)"
} > "$LOG"
if [ "$CARD" = 3060 ]; then HOLD=evidence/item720/dec42/hold.sh; DEV='NVIDIA GeForce RTX 3060'; else HOLD=evidence/item720/dec42/hold-3090.sh; DEV='NVIDIA GeForce RTX 3090 Ti'; fi
timeout 7200 "$HOLD" env -u VK_ICD_FILENAMES DEC_PDL=0 ITEM720_CAPTURE="$DATA/bonsai-capture-v1.bin" \
  ITEM720_CAPTURE_SHA256="$(cut -d' ' -f1 "$DATA/bonsai-capture-v1.bin.sha256")" \
  PQ2_BONSAI="$CHECKPOINT/$NAME_AT" APEIRON_EXPECT_DEVICE="$DEV" \
  "$BIN/$TEST-$head" --include-ignored --nocapture --test-threads=1 $FILTER >> "$LOG" 2>&1
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)" >> "$LOG"
grep -E "^test |test result|SKIP|panicked|ROW|REFUSED|VERDICT|FED|differ|lease|gap" "$LOG" | tail -80
exit $rc
