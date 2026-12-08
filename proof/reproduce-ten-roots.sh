#!/bin/bash
# Reproduce the restricted ten-root extraction recorded in proof/Wave1TenRoots.lean.
#
# Run from a checkout whose pinned tools are installed (`proof/bootstrap.sh` materialises
# target/aeneas/), with the toolchain environment of proof/README.md on PATH. Writes nothing
# outside target/wave1-ten-out/ (gitignored): the .llbc, the generated Lean, and the two logs.
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R"
OUT=$R/target/wave1-ten-out
mkdir -p "$OUT"
CHARON=$R/target/aeneas/charon
AENEAS=$R/target/aeneas/aeneas
SYSROOT=$R/target/aeneas-sysroot/nightly-2026-08-18
export CHARON_MIRI_SYSROOT=$SYSROOT CHARON_MIRI_SYSROOTS=$SYSROOT MIRI_SYSROOT=$SYSROOT
ARGS=()
while read -r r; do [ -n "$r" ] && ARGS+=(--start-from "$r"); done < "$R/proof/wave1-ten-roots.txt"
eval "$(sed -n "/^SERVING_OPAQUE=(/,/^)/p" proof/regen.sh)"
"$CHARON" cargo --preset aeneas   --opaque "crate::fp::prim" --opaque "crate::crypto::shake128" --opaque "crate::crypto::shake256"   "${SERVING_OPAQUE[@]}"   --dest-file "$OUT/ten.llbc"   "${ARGS[@]}"   -- --manifest-path proof/extract/Cargo.toml --locked --offline --lib --target-dir "$R/target/apeiron-extract"   > "$OUT/ten.charon.log" 2>&1
echo "charon exit=$?"
timeout 2400 nice -n 10 "$AENEAS" -backend lean -dest "$OUT/ten-out" -no-progress-bar "$OUT/ten.llbc" > "$OUT/ten.aeneas.log" 2>&1
echo "aeneas exit=$?"
echo "=== defs ==="
for f in word_choose_format word_plan_tiers word_tally_routes word_delta_head_step_ref word_delta_head_chunk word_nearest_index word_lloyd_step word_lloyd_fit word_ternary_fit word_sse; do
  stem=${f#word_}
  hit=$(grep -hE "^def .*\.$stem\b" "$OUT"/ten-out/*.lean 2>/dev/null | wc -l)
  echo "$f: $hit"
done
echo "=== errors ==="
sed "s/\x1b\[[0-9;]*m//g" "$OUT/ten.aeneas.log" | grep -E "^\[Error\]|Generated" | head -25
echo "=== committed artifact ==="
cmp "$OUT/ten-out/Ten.lean" "$R/proof/Wave1TenRoots.lean" && echo "reproduced proof/Wave1TenRoots.lean byte-for-byte" || echo "DIFFERS from proof/Wave1TenRoots.lean"
df -h ~ | tail -1
