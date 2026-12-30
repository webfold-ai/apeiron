#!/usr/bin/env bash
# item 720 (the Decoration-42 round): the CONTROL for the attribution — this tree's attention test
# with the kernel's decoration back at 18 (the first form) and, because the device test's pin
# assertion fires first under 18 (the module carries 6 Invariant), that one assertion's expected
# count set to 6 for this build only, so the rows run and the `fed` counts print. Two named edits,
# the binaries copied out under their own names, both sources restored at once and verified. The
# head's binaries are untouched (copied out already). Usage (through sync.sh): control-fed18.sh
set -u
cd "$(dirname "$0")/../../.." || exit 1
. ./evidence/item720/dec42/env.sh
export TMPDIR=$PWD/.tmp; mkdir -p "$TMPDIR" "$BIN"
head=$(cat .head 2>/dev/null || echo no-head)
K=nous/src/gpu/nn/attn_read_exact.rs
T=nous/tests/gpu_attn_read_exact.rs
cp -p "$K" "$TMPDIR/attn_read_exact.rs.42" && cp -p "$T" "$TMPDIR/gpu_attn_read_exact.rs.head"
sed -i 's/^const DEC_NO_CONTRACTION: u32 = 42;/const DEC_NO_CONTRACTION: u32 = 18;/' "$K"
sed -i 's|^        invariant, 0,$|        invariant, 6, // CONTROL (this build only): the pin assertion deferred so the rows run|' "$T"
echo "the control's edits:"; diff "$TMPDIR/attn_read_exact.rs.42" "$K" | head -5; diff "$TMPDIR/gpu_attn_read_exact.rs.head" "$T" | head -6
touch nous/src/lib.rs
VK_ICD_FILENAMES="$NOICD" timeout 3000 cargo test --no-run --release --locked -p nous --features gpu --test gpu_attn_read_exact \
  --message-format json > .tmp/b18f.json 2> .tmp/b18f.err || { echo "BUILD rc=$?"; tail -5 .tmp/b18f.err; }
b=$(python3 -c '
import json
last=None
for line in open(".tmp/b18f.json"):
    try: d=json.loads(line)
    except Exception: continue
    if d.get("reason")=="compiler-artifact" and d.get("executable") and d["target"]["name"]=="gpu_attn_read_exact": last=d["executable"]
print(last or "")')
cp -p "$TMPDIR/attn_read_exact.rs.42" "$K" && cp -p "$TMPDIR/gpu_attn_read_exact.rs.head" "$T"
echo "the sources restored: $(grep -n 'DEC_NO_CONTRACTION: u32' "$K"); $(grep -c 'invariant, 0,$' "$T") line(s) of 'invariant, 0,'"
diff -q "$TMPDIR/attn_read_exact.rs.42" "$K" && diff -q "$TMPDIR/gpu_attn_read_exact.rs.head" "$T" && echo "the tree is the head's"
[ -n "$b" ] || { echo "no control executable"; exit 1; }
cp -f "$b" "$BIN/gpu_attn_read_exact-fed18-$head" && echo "copied the control -> $BIN/gpu_attn_read_exact-fed18-$head ($(stat -c %s "$BIN/gpu_attn_read_exact-fed18-$head") B)"
sha256sum "$BIN/gpu_attn_read_exact-fed18-$head" "$BIN/gpu_attn_read_exact-$head" | sed "s#$BIN/##"
date -u +%FT%TZ
