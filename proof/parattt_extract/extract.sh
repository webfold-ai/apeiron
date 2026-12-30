#!/usr/bin/env bash
# Regenerate proof/ParaTTT.lean from the real nous/src/numeric/parattt.rs.
#
#   proof/parattt_extract/extract.sh
#
# The translator is read from `target/aeneas` (proof/bootstrap.sh) or `$AENEAS_HOME`. The script
# asserts the pinned translator identity before it translates, as proof/regen.sh does.
set -euo pipefail

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROOF_DIR=$(CDPATH= cd -- "$HERE/.." && pwd)
REPO_DIR=$(CDPATH= cd -- "$PROOF_DIR/.." && pwd)

AENEAS_HOME=${AENEAS_HOME:-"$REPO_DIR/target/aeneas"}
CHARON="$AENEAS_HOME/charon"
CHARON_DRIVER="$AENEAS_HOME/charon-driver"
AENEAS="$AENEAS_HOME/aeneas"

for f in "$CHARON" "$CHARON_DRIVER" "$AENEAS"; do
    [ -x "$f" ] || { echo "extract: missing executable $f (run proof/bootstrap.sh)" >&2; exit 2; }
done

if ! python3 "$PROOF_DIR/tool-identity.py" check --proof "$PROOF_DIR" --home "$AENEAS_HOME" \
    --tools aeneas,charon,charon-driver; then
    echo "extract: the translator is not the pinned one" >&2
    exit 1
fi

CHARON_TOOLCHAIN=$("$CHARON" toolchain-version)
SYSROOT="$REPO_DIR/target/aeneas-sysroot/$CHARON_TOOLCHAIN"
CHARON_MIRI_SYSROOT="$SYSROOT"
CHARON_MIRI_SYSROOTS="$SYSROOT"
MIRI_SYSROOT="$SYSROOT"
export CHARON_MIRI_SYSROOT CHARON_MIRI_SYSROOTS MIRI_SYSROOT
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-$CHARON_TOOLCHAIN}

cd "$HERE"
"$CHARON" cargo --preset aeneas \
    --start-from 'apeiron_parattt::word_delta_step' \
    --dest-file "$HERE/ParaTTT.llbc"

mkdir -p "$HERE/gen"
"$AENEAS" -backend lean -dest "$HERE/gen" -no-progress-bar "$HERE/ParaTTT.llbc"

python3 "$PROOF_DIR/strip-modeled-axioms.py" "$HERE/gen/ParaTTT.lean"
sed -i 's/[[:blank:]]*$//' "$HERE/gen/ParaTTT.lean"
# This root only needs externals supplied by the pinned Lean model. Do not
# replace a previously checked file with a stub or a partial translation.
out="$HERE/gen/ParaTTT.lean"
if ! grep -Eq '^def word_delta_step([[:space:]]|$)' "$out" ||
   ! grep -Eq '^def parattt[.]delta_step([[:space:]]|$)' "$out" ||
   grep -Eq '(^|[[:space:]])(axiom|sorry|admit|opaque)([[:space:]]|$)' "$out"; then
    echo "extract: incomplete ParaTTT translation or unmodeled external" >&2
    exit 1
fi
cp "$out" "$PROOF_DIR/ParaTTT.lean"
echo "wrote $PROOF_DIR/ParaTTT.lean"
