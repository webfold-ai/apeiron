#!/usr/bin/env bash
# item 720 (the Decoration-42 round): the SPIR-V read. The attention module at the capture's shape
# (hd 256, 24 heads over 4 key heads, a workgroup of 256) is written by the lib harness twice - at
# Decoration 42 (the law's pin) and at 18 (the control's dial) - and spv_decorations.py reads both:
# every decoration by name, the counts of 42 and 18, and the two modules compared word for word.
# CPU-only: the module is built in the library; VK_ICD_FILENAMES is a file that does not exist.
# Usage (through sync.sh): spv-read.sh
set -u
cd "$(dirname "$0")/../../.." || exit 1
. ./evidence/item720/dec42/env.sh
head=$(cat .head 2>/dev/null || echo no-head)
OUT=evidence/item720/dec42/spirv; mkdir -p "$OUT"
VK_ICD_FILENAMES="$NOICD" ITEM720_SPV_OUT="$PWD/$OUT" "$BIN/nous-$head" --exact gpu::nn::attn_read_exact::tests::attn_read_module_dump 2>&1 | grep -E 'wrote|test result'
{
  echo "== the SPIR-V read of the attention module at the head $head, at Decoration 42 and at the control (Decoration 18) $(date -u +%FT%TZ)"
  echo "host: $(hostname); the harness $BIN/nous-$head sha256 $(sha256sum "$BIN/nous-$head" | cut -d' ' -f1)"
  python3 evidence/item720/dec42/spv_decorations.py "$OUT/attn_read_exact-dec42.spv" "$OUT/attn_read_exact-dec18.spv"
  echo "rc=$? end=$(date -u +%FT%TZ)"
} > "$OUT/decorations.txt" 2>&1
cat "$OUT/decorations.txt"
