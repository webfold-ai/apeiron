#!/usr/bin/env bash
# item 720 (the Decoration-42 round): the SPIR-V read. The attention module at the capture's shape
# (hd 256, 24 heads over 4 key heads, a workgroup of 256 — the dump test's) is written by the head's
# lib harness (the dump test) and by the control's harness (the kernel at Decoration 18), and
# spv_decorations.py reads both: every decoration by name, the counts of 42 and 18, and the two
# modules compared word for word. CPU-only: the module is built in the library; VK_ICD_FILENAMES is
# a file that does not exist. Usage (through sync.sh): spv-read.sh
set -u
cd "$(dirname "$0")/../../.." || exit 1
. ./evidence/item720/dec42/env.sh
head=$(cat .head 2>/dev/null || echo no-head)
OUT=evidence/item720/dec42/spirv; mkdir -p "$OUT"
VK_ICD_FILENAMES="$NOICD" ITEM720_SPV_OUT="$PWD/$OUT/attn_read_exact-dec42.spv" "$BIN/nous-$head" --exact gpu::nn::attn_read_exact::tests::attn_read_exact_module_dump 2>&1 | grep -E 'wrote|test result'
VK_ICD_FILENAMES="$NOICD" ITEM720_SPV_OUT="$PWD/$OUT/attn_read_exact-dec18.spv" "$BIN/nous-dec18-$head" --exact gpu::nn::attn_read_exact::tests::attn_read_exact_module_dump 2>&1 | grep -E 'wrote|test result'
{
  echo "== the SPIR-V read of the attention module at the head $head and at the control (Decoration 18) $(date -u +%FT%TZ)"
  echo "host: $(hostname); the head's harness $BIN/nous-$head sha256 $(sha256sum "$BIN/nous-$head" | cut -d' ' -f1)"
  echo "the control's harness $BIN/nous-dec18-$head sha256 $(sha256sum "$BIN/nous-dec18-$head" | cut -d' ' -f1)"
  python3 evidence/item720/dec42/spv_decorations.py "$OUT/attn_read_exact-dec42.spv" "$OUT/attn_read_exact-dec18.spv"
  echo "rc=$? end=$(date -u +%FT%TZ)"
} > "$OUT/decorations.txt" 2>&1
cat "$OUT/decorations.txt"
