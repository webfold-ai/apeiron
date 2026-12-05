#!/usr/bin/env bash
# Regenerate proof/TokenKn.lean from the real src/token_kn.rs.
#
#   proof/token_extract/extract.sh
#
# The tools are read from `target/aeneas` (the `proof/bootstrap.sh` install). The script asserts a
# PINS digest for each tool before it translates, so a release archive or an unpinned local build is
# refused. A build accepts the original installation's digests or the canonical `*_CANON_SHA256`
# set that a fresh `bootstrap.sh` produces; `proof/bootstrap.sh` is the only supported producer.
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

. "$PROOF_DIR/patches/PINS"
check_digest() {
    got=$(sha256sum "$1" | cut -d' ' -f1)
    [ "$got" = "$2" ] || [ "$got" = "$3" ] || [ "$got" = "$4" ] || {
        echo "extract: $1 sha256=$got != pinned $2, canonical $3 or host $4" >&2
        echo "extract: the translator that produced the committed file is identified by these pins" >&2
        exit 1
    }
}
check_digest "$AENEAS" "$AENEAS_TRANSLATOR_SHA256" "$AENEAS_TRANSLATOR_CANON_SHA256" "$AENEAS_TRANSLATOR_HOST_SHA256"
check_digest "$CHARON" "$CHARON_SHA256" "$CHARON_CANON_SHA256" "$CHARON_HOST_SHA256"
check_digest "$CHARON_DRIVER" "$CHARON_DRIVER_SHA256" "$CHARON_DRIVER_CANON_SHA256" "$CHARON_DRIVER_HOST_SHA256"

# Charon invokes the pinned rustc. The sysroot cache is keyed by the toolchain Charon reports, as in
# `proof/regen.sh`; an empty directory is not a built sysroot and is not created here.
CHARON_TOOLCHAIN=$("$CHARON" toolchain-version)
SYSROOT="$REPO_DIR/target/aeneas-sysroot/$CHARON_TOOLCHAIN"
CHARON_MIRI_SYSROOT="$SYSROOT"
CHARON_MIRI_SYSROOTS="$SYSROOT"
MIRI_SYSROOT="$SYSROOT"
export CHARON_MIRI_SYSROOT CHARON_MIRI_SYSROOTS MIRI_SYSROOT
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-$CHARON_TOOLCHAIN}

# `Source:` annotations are relative to the working directory. The extraction crate is the working
# directory, so the committed body records `../../src/token_kn.rs`, not a repo-root path.
cd "$HERE"

rm -f "$HERE/TokenKn.llbc"
"$CHARON" cargo --preset aeneas \
    --start-from 'apeiron_token::word_context_stat_increment' \
    --start-from 'apeiron_token::word_token_kn_read_exact_count' \
    --dest-file "$HERE/TokenKn.llbc"

rm -rf "$HERE/gen"
mkdir -p "$HERE/gen"
"$AENEAS" -backend lean -dest "$HERE/gen" -no-progress-bar "$HERE/TokenKn.llbc"

# The patched Aeneas Lean model defines the two `Option` Try externals. Drop the generated stubs so
# the body resolves to the model; any other axiom is left for the corpus audit to reject.
python3 "$PROOF_DIR/strip-modeled-axioms.py" "$HERE/gen/TokenKn.lean"
# `ControlFlow.cont` collides with `TokenKn.cont`, the continuation-unigram field, inside the
# generated body's namespace; qualify the constructors so `ok (cont depth1)` is the loop
# continuation rather than the field projection.
sed -i -E 's/\(cont /\(ControlFlow.cont /g; s/\(done /\(ControlFlow.done /g' \
    "$HERE/gen/TokenKn.lean"
sed -i 's/[[:blank:]]*$//' "$HERE/gen/TokenKn.lean"
cp "$HERE/gen/TokenKn.lean" "$PROOF_DIR/TokenKn.lean"

echo "wrote $PROOF_DIR/TokenKn.lean"
