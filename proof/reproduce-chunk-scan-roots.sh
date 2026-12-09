#!/bin/bash
# Reproduce the restricted chunk-scan extraction recorded in proof/ChunkScanRoots.lean.
#
# Run from a checkout whose pinned tools are installed (`proof/bootstrap.sh` materialises
# target/aeneas/), with the toolchain environment of proof/README.md on PATH. Writes nothing
# outside target/chunk-scan-out/ (gitignored): the .llbc, the generated Lean, and the two logs.
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R"
OUT=$R/target/chunk-scan-out
mkdir -p "$OUT"
CHARON=$R/target/aeneas/charon
AENEAS=$R/target/aeneas/aeneas
SYSROOT=$R/target/aeneas-sysroot/nightly-2026-08-18
# The sysroot is built once (by charon's `cargo miri setup`) and kept beside the pinned
# install; a checkout that links `target/aeneas` at an installed tree reads that one.
if [ ! -d "$SYSROOT" ] && [ -d "$R/target/aeneas/aeneas-sysroot/nightly-2026-08-18" ]; then
    SYSROOT=$R/target/aeneas/aeneas-sysroot/nightly-2026-08-18
fi
export CHARON_MIRI_SYSROOT=$SYSROOT CHARON_MIRI_SYSROOTS=$SYSROOT MIRI_SYSROOT=$SYSROOT
ARGS=()
while read -r r; do [ -n "$r" ] && ARGS+=(--start-from "$r"); done < "$R/proof/chunk-scan-roots.txt"
eval "$(sed -n "/^SERVING_OPAQUE=(/,/^)/p" proof/regen.sh)"
"$CHARON" cargo --preset aeneas   --opaque "crate::fp::prim" --opaque "crate::crypto::shake128" --opaque "crate::crypto::shake256"   "${SERVING_OPAQUE[@]}"   --dest-file "$OUT/scan.llbc"   "${ARGS[@]}"   -- --manifest-path proof/extract/Cargo.toml --locked --offline --lib --target-dir "$R/target/apeiron-extract"   > "$OUT/scan.charon.log" 2>&1
echo "charon exit=$?"
timeout 2400 nice -n 10 "$AENEAS" -backend lean -dest "$OUT/scan-out" -no-progress-bar "$OUT/scan.llbc" > "$OUT/scan.aeneas.log" 2>&1
echo "aeneas exit=$?"
echo "=== defs ==="
for f in word_delta_chunk_pair word_delta_chunk_compose word_delta_readout_correct; do
  stem=${f#word_}
  hit=$(grep -hE "^def .*\.$stem\b" "$OUT"/scan-out/*.lean 2>/dev/null | wc -l)
  echo "$f: $hit"
done
echo "=== errors ==="
sed "s/\x1b\[[0-9;]*m//g" "$OUT/scan.aeneas.log" | grep -E "^\[Error\]|Generated" | head -25
echo "=== committed artifact ==="
cmp "$OUT/scan-out/Scan.lean" "$R/proof/ChunkScanRoots.lean" && echo "reproduced proof/ChunkScanRoots.lean byte-for-byte" || echo "DIFFERS from proof/ChunkScanRoots.lean"
df -h ~ | tail -1
