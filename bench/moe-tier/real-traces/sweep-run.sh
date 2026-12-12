#!/bin/bash
# Three-arm × four-budget sweep on the real model, tier lane (per the window spec:
# PeeWee INTEGRATED instance, heads-as-files; one memory-heavy lane; scope rules below).
# PRIMARY RECEIPT: the per-layer miss table per point (the win condition is a layer at
# zero misses); tok/s is the latency effect. Runs only in a named window.
#
# Heads-as-files contract (peewee/seam-prefetch 007a928b == mainall, RouteHeads::parse):
#   SERVEFOLD_ROUTE_HEADS=<file> arms the layer-ahead prefetch; unset or EMPTY is off;
#   the file is SFHEAD01 little-endian: u32 pairs, u32 experts, then per pair u32 layer
#   (== index) and f32 mean/scale/bias/w[experts·experts] — 39 pairs of 256 experts for
#   this model: 10,343,596 bytes (written by tools/route-sim/predict.py --export-heads).
#   EVERY failure mode is one stderr line and the prefetch silently OFF, so this script
#   preflights the file and greps each point's log for "[moe-prefetch]" refusals — an
#   arm that silently degraded must not pass as measured.
#   This build carries NO temporal knob and NO hidden-second-input knob (the heads file
#   can only hold logits-input linear heads): the temporal arm runs only if the hand-over
#   names TEMPORAL_HEADS_FILE, the hidden-second-input arm only if it names
#   HIDDEN_HEADS_FILE; otherwise they are SKIPPED and the receipt marks them, never a
#   carried table mislabeled.
#
# Trace-level baselines the predictor arms compare against (the tier doc's matrix):
#   carried adjacency 2.9–3.2 recall@8; temporal/recency 29.5–40.4 by trace; the heads
#   arm's file is the logits-input ridge family — same-split refs 66.6 logits
#   (xtrace-heldout-chatx-lam10.txt) vs 63.7 hidden (ridge-refit-heldout.txt) on the
#   chatx 1222/400 split; cross-trace 55.7 (fit longcontext) / 55.9 (fit code) on chatx.
#
# Arms (per the window spec):
#   carried   — the tier's default adjacent-layer carry, no predictor file
#   temporal  — the temporal warm-start predictor (needs the serving-lane predictor
#               wiring; run when the integrated instance carries it)
#   heads     — heads-as-files: SERVEFOLD_ROUTE_HEADS names the fitted-head file
#   hidden    — hidden-second-input heads (runs only when the hand-over names the knob)
# Budget points (per-layer tier0 × tier1 bytes; caps are per-layer):
#   A  0 MiB /  50 MiB    B 50 MiB /  50 MiB    C 50 MiB / 100 MiB    D 50 MiB / 200 MiB
set -euo pipefail

TREE=~/src/webfold/omnigenous
MODEL=/srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
OUT=bench/moe-tier/real-traces/sweep
# Rule: MemoryMax=16G WITH the ~6 GiB expert cache counted inside; MemorySwapMax=0;
# the watcher stops the RUN early under 2 GiB MemAvailable rather than riding the limit.
SCOPE="systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0"
HEADS_FILE=${HEADS_FILE:-}        # the fitted-heads file the integrated instance consumes
TEMPORAL_HEADS_FILE=${TEMPORAL_HEADS_FILE:-}
HIDDEN_HEADS_FILE=${HIDDEN_HEADS_FILE:-}

# The RouteHeads::parse layout, checked before any point burns a server window:
# wrong magic/shape/size is refused by the model load, but silently (prefetch off).
check_heads_file() {  # check_heads_file <file>
  local f=$1 magic nh n pb want
  [ -n "$f" ] && [ -r "$f" ] || { echo "heads file not readable: '$f'"; return 1; }
  magic=$(head -c8 "$f")
  [ "$magic" = "SFHEAD01" ] || { echo "wrong magic: $magic"; return 1; }
  read -r nh n < <(od -An -tu4 -j8 -N8 "$f" | tr -s ' ')
  [ "$nh" -eq 39 ] && [ "$n" -eq 256 ] || {
    echo "shape $nh pairs of $n experts != this model (39 pairs of 256)"; return 1; }
  pb=$((4 + 3*n*4 + n*n*4)); want=$((16 + nh*pb))
  [ "$(stat -c%s "$f")" -eq "$want" ] || {
    echo "size $(stat -c%s "$f") != layout $want"; return 1; }
  echo "heads file OK: $nh pairs of $n experts, $want bytes"
}

mkdir -p "$OUT"

run_point() {  # run_point <arm> <point> <tier0> <tier1>
  local arm=$1 point=$2 t0=$3 t1=$4
  local tag="${arm}-${point}"
  export SERVEFOLD_MOE_TIER0_BYTES=$t0
  export SERVEFOLD_VRAM_POOL=1
  export SERVEFOLD_VRAM_POOL_BYTES=8589934592
  export SERVEFOLD_ROUTE_TRACE_FILE=$OUT/$tag.routetrace.bin
  export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
  if [ -n "$t1" ]; then export SERVEFOLD_MOE_TIERS=$t1; else unset SERVEFOLD_MOE_TIERS; fi
  case $arm in
    carried)  unset SERVEFOLD_ROUTE_HEADS ;;
    heads)    export SERVEFOLD_ROUTE_HEADS=$HEADS_FILE ;;
    temporal) [ -n "$TEMPORAL_HEADS_FILE" ] && export SERVEFOLD_ROUTE_HEADS=$TEMPORAL_HEADS_FILE ;;
    hidden)   [ -n "$HIDDEN_HEADS_FILE" ] && export SERVEFOLD_ROUTE_HEADS=$HIDDEN_HEADS_FILE ;;
  esac

  "$SCOPE" bash -c "
    $TREE/target-native/release/examples/qwen4_serve '$MODEL' > '$OUT/$tag.log' 2>&1 &
    SRV=\$!
    ( while kill -0 \$SRV 2>/dev/null; do
        avail=\$(free -m | awk 'NR==2{print \$7}')
        [ \"\$avail\" -lt 2000 ] && kill \$SRV && echo early-stop >> '$OUT/$tag.log'
        sleep 2
      done ) &
    WATCH=\$!
    sleep 90
    for i in 1 2 3 4 5; do
      curl -s --max-time 120 http://127.0.0.1:8090/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"Sweep '$arm' '$point' prompt '$i': the capital of France is\"}],\"max_tokens\":24}' \
        >> '$OUT/$tag.completions.jsonl'
      echo >> '$OUT/$tag.completions.jsonl'
    done
    kill \$SRV \$WATCH 2>/dev/null || true
  "
  # arming proof: every heads refusal lands here; an empty file means the arm ran armed
  grep -E "\[moe-prefetch\]" "$OUT/$tag.log" > "$OUT/$tag.prefetch-lines.txt" || true
  if [ -s "$OUT/$tag.prefetch-lines.txt" ] && [ "$arm" != carried ]; then
    echo "$tag REFUSED ITS HEADS FILE — arm silently degraded:" >&2
    cat "$OUT/$tag.prefetch-lines.txt" >&2
  fi
  # per-layer miss table: the tier journal names layer + expert per fetch (misses);
  # the route trace records every routed use (hits + misses) — both land per point
  journalctl --user --since "-8 min" --no-pager | grep -E "moe-tiers|fetched" \
    > "$OUT/$tag.fetch-journal.txt"
  awk '/fetched/ {for(i=1;i<=NF;i++) if($i=="layer"){l=$(i+1); break} c[l]++}
       END {for (l in c) print l, c[l]}' "$OUT/$tag.fetch-journal.txt" \
    | sort -n > "$OUT/$tag.misses-per-layer.txt"
  echo "$tag done: $(wc -l < "$OUT/$tag.misses-per-layer.txt") layers with misses"
}

# the arms this build can express; skipped arms are marked in the receipt, never run as carried
ARMS="carried heads"
[ -n "$TEMPORAL_HEADS_FILE" ] && ARMS="$ARMS temporal" || echo "temporal arm SKIPPED: no temporal knob on this build, TEMPORAL_HEADS_FILE unset" | tee "$OUT/temporal-arm.skip.txt"
[ -n "$HIDDEN_HEADS_FILE" ] && ARMS="$ARMS hidden" || echo "hidden-second-input arm SKIPPED: no hidden knob on this build, HIDDEN_HEADS_FILE unset" | tee "$OUT/hidden-arm.skip.txt"
[ -n "$HEADS_FILE" ] || { echo "heads arm needs HEADS_FILE"; exit 2; }
check_heads_file "$HEADS_FILE"
# the build must know the knob: a heads arm on a knob-less tree is a silent carried run
grep -q "SERVEFOLD_ROUTE_HEADS" "$TREE/serving/peregrine/src/serve/model/moe.rs" || {
  echo "TREE ($TREE) has no SERVEFOLD_ROUTE_HEADS — not a heads-contract build; \
check out the integrated build or repoint TREE"; exit 2; }
git -C "$TREE" rev-parse --short HEAD > "$OUT/tree-rev.txt" 2>/dev/null || true

# one lane at a time; the box idles between points
for arm in $ARMS; do
  for p in "A 0 52428800" "B 52428800 52428800" "C 52428800 104857600" "D 52428800 209715200"; do
    set -- $p; run_point "$arm" "$1" "$2" "$3"; sleep 30
  done
done

# the per-layer miss table per point IS the primary receipt; rates ride along
for f in "$OUT"/*.routetrace.bin; do
  base=${f%.routetrace.bin}
  cargo run --release --offline --example trace_hitrate -- "$f" --route-trace \
    > "$base.rates.txt" 2>&1 || true
done
echo "sweep complete: per-layer miss tables in $OUT/*.misses-per-layer.txt"
