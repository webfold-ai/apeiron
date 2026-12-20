#!/usr/bin/env bash
# item 720 (the Decoration-42 round): the CONTROL binary — this tree's attention test against the
# kernel with the first form's Decoration 18 — built in this clone on the box, copied out under its
# own name, the source restored at once and verified (42). The control shows the test can fail
# (the `fed` count under 18) and what the contraction did on these rows. The shared target's nous
# rlib is the 18 one after this build; the next build touches lib.rs (build.sh does).
# Usage (through sync.sh): control.sh
set -u
cd "$(dirname "$0")/../../.." || exit 1
. ./evidence/item720/dec42/env.sh
export TMPDIR=$PWD/.tmp; mkdir -p "$TMPDIR" "$BIN"
head=$(cat .head 2>/dev/null || echo no-head)
F=nous/src/gpu/nn/attn_read_exact.rs
cp -p "$F" "$TMPDIR/attn_read_exact.rs.42"
sed -i 's/^const DEC_NO_CONTRACTION: u32 = 42;/const DEC_NO_CONTRACTION: u32 = 18;/' "$F"
echo "the control source: $(grep -n 'DEC_NO_CONTRACTION: u32' "$F")"
diff "$TMPDIR/attn_read_exact.rs.42" "$F" | head -6
touch nous/src/lib.rs
VK_ICD_FILENAMES="$NOICD" timeout 3000 cargo test --no-run --release --locked -p nous --features gpu --lib \
  --test gpu_attn_read_exact --message-format json > .tmp/b18.json 2> .tmp/b18.err || { echo "BUILD18 rc=$?"; tail -5 .tmp/b18.err; }
b=$(python3 -c '
import json
last=None
for line in open(".tmp/b18.json"):
    try: d=json.loads(line)
    except Exception: continue
    if d.get("reason")=="compiler-artifact" and d.get("executable") and d["target"]["name"]=="gpu_attn_read_exact": last=d["executable"]
print(last or "")')
cp -p "$TMPDIR/attn_read_exact.rs.42" "$F"
echo "the source restored: $(grep -n 'DEC_NO_CONTRACTION: u32' "$F")"
[ -n "$b" ] || { echo "no control executable"; exit 1; }
cp -f "$b" "$BIN/gpu_attn_read_exact-dec18-$head" && echo "copied the control -> $BIN/gpu_attn_read_exact-dec18-$head ($(stat -c %s "$BIN/gpu_attn_read_exact-dec18-$head") B)"
h=$(python3 -c '
import json
last=None
for line in open(".tmp/b18.json"):
    try: d=json.loads(line)
    except Exception: continue
    if d.get("reason")=="compiler-artifact" and d.get("executable") and d["target"]["name"]=="nous": last=d["executable"]
print(last or "")')
[ -n "$h" ] && cp -f "$h" "$BIN/nous-dec18-$head" && echo "copied the control harness -> $BIN/nous-dec18-$head ($(stat -c %s "$BIN/nous-dec18-$head") B; its module dump is the Decoration-18 SPIR-V)"
sha256sum "$BIN/gpu_attn_read_exact-dec18-$head" "$BIN/gpu_attn_read_exact-$head" "$BIN"/nous-*-"$head" | sed "s#$BIN/##"
# the control binary carries 18 where the head's carries 42: the u32 words of the module are in
# rodata; the two binaries differ (sha256 above) and nothing else in the tree does
git -C . status --porcelain 2>/dev/null | head -3 || true
diff -rq "$TMPDIR/attn_read_exact.rs.42" "$F" && echo "the tree is the head's"
date -u +%FT%TZ
