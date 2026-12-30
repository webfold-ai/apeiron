#!/usr/bin/env bash
# item 720: the activation capture on the 3060 box (CPU: the engine's tap; no GPU hold needed).
# Runs the built example over the staged artifact and writes the capture plus its sha256 under
# $HOME/item720-data. The artifact's directory is $CHECKPOINT (a mount of the box's own, never
# written into evidence). Usage (through sync.sh): bash evidence/item720/capture-box.sh
set -u
: "${CHECKPOINT:?set CHECKPOINT to the directory holding the artifact}"
DATA=$HOME/item720-data
mkdir -p "$DATA"
NAME=Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf  # the chain's artifact [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23]
ART=$CHECKPOINT/$NAME
BIN=$CARGO_TARGET_DIR/release/examples/bonsai_capture
FLAG=--model
OUT=$DATA/bonsai-capture-v1.bin
nproc; free -m | head -2
date -u +%FT%TZ
timeout 1500 "$BIN" "$FLAG" "$ART" --out "$OUT" --tokens 8
rc=$?
date -u +%FT%TZ
echo "rc=$rc"
ls -la "$DATA"
cat "$OUT.sha256" 2>/dev/null
sha256sum "$BIN" 2>/dev/null
