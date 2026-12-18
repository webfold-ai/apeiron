#!/bin/sh
# proof/bootstrap.sh — materialise the pinned Aeneas/Charon toolchain into `target/aeneas`.
#
#   proof/bootstrap.sh [options]            install, build and verify the pinned toolchain
#   proof/bootstrap.sh --check              verify an existing --aeneas-home; build nothing
#
# From a fresh clone this is the route to a runnable `proof/regen.sh --check`:
#
#   1. it fetches the pinned public Aeneas release archive and verifies its sha256;
#   2. it materialises the pinned Aeneas and Charon source revisions from the public upstream
#      repositories (local object databases are used when present), verifies each revision's commit
#      and git tree against `proof/patches/PINS`, and applies the two tool patches;
#   3. it builds `charon`/`charon-driver` (Rust) and `aeneas` (OCaml `dune`) when the pinned
#      products are not already present;
#   4. it strips the symbol/debug metadata and the `.note.gnu.build-id` note from `aeneas`,
#      `charon` and `charon-driver`, installs them into `--aeneas-home` (default `target/aeneas`)
#      with `backends/` and `rust-toolchain`, checks the translator by VERSION (the opam switch
#      against `proof/opam-switch.export`, aeneas against `PINS:AENEAS_VERSION`, charon against
#      `PINS:CHARON_VERSION`), records the stripped digests in
#      `$AENEAS_HOME/translator-identity.txt`, and runs `model-patches.sh`.
#
# Version, not digest. A digest identifies one build at one path against one host toolchain; a
# version identifies the translator. The digest is measured and recorded so a receipt can be
# matched to a binary, but bootstrap and regen never refuse a build because its digest is not in
# a list. The strip is still applied: it makes the recorded digest path-independent, so the
# receipt means the same at every build root.
#
# Pinned artifacts:
#   Aeneas release  https://github.com/AeneasVerif/aeneas/releases/tag/nightly-2026.09.09-505b6ca
#                   aeneas-linux-x86_64.tar.gz  (sha256 pinned below)
#   Aeneas source   https://github.com/AeneasVerif/aeneas.git       @ PINS:AENEAS_COMMIT
#   Charon source   https://github.com/AeneasVerif/charon.git       @ PINS:CHARON_COMMIT
#
# Options:
#   --aeneas-home DIR      install destination (default $REPO/target/aeneas)
#   --build-root DIR       pinned source checkouts and build tree (default
#                          $APEIRON_AENEAS_BUILD_ROOT, else ${XDG_CACHE_HOME:-$HOME/.cache}/apeiron/aeneas-build;
#                          the installed digest is path-independent, see above)
#   --archive-cache DIR    downloaded-archive cache (default $REPO/target/tool-archives)
#   --aeneas-src-repo DIR  local Aeneas git object database (default $APEIRON_AENEAS_SRC_REPO,
#                          else the upstream Aeneas URL)
#   --charon-src-repo DIR  local Charon git object database (default $APEIRON_CHARON_SRC_REPO,
#                          else $AENEAS_SRC_REPO/charon when that is a local directory, else the upstream Charon URL)
#   --opamroot DIR         opam root holding the pinned OCaml closure (default
#                          $APEIRON_OPAMROOT, else ${OPAMROOT:-$HOME/.opam})
#   --opam-switch NAME     opam switch inside --opamroot (default default)
#   --jobs N               aeneas parallel jobs (default 16)
#   --step-timeout SEC     per-build timeout (default 570)
#   --check                verify an existing --aeneas-home against the pins; build nothing
#   -h | --help            this text
#
# Exit 0 only when the installed translator is the pinned one. A pin mismatch, a missing tool or a
# build step that reaches its timeout is a failure with a named cause.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PINS="$SCRIPT_DIR/patches/PINS"
INSTALL_PATCHES="$SCRIPT_DIR/install-patches.sh"
MODEL_PATCHES="$SCRIPT_DIR/model-patches.sh"
CHARON_PATCH="$SCRIPT_DIR/patches/charon-repeat-optional-trait.patch"
AENEAS_PATCH="$SCRIPT_DIR/patches/aeneas-array-repeat.patch"
VERSION_SH="$SCRIPT_DIR/translator-version.sh"

# Pinned public artifacts. The archive digest is the sha256 GitHub publishes for the asset; the
# source revisions and patch digests come from proof/patches/PINS.
AENEAS_ARCHIVE_URL="https://github.com/AeneasVerif/aeneas/releases/download/nightly-2026.09.09-505b6ca/aeneas-linux-x86_64.tar.gz"
AENEAS_ARCHIVE_SHA256="d5ba53b1370d30866bcd86de5e34abfbadf09e76b3689a7f70f458cd0c133591"
AENEAS_GIT_URL="https://github.com/AeneasVerif/aeneas.git"
CHARON_GIT_URL="https://github.com/AeneasVerif/charon.git"

AENEAS_HOME=${APEIRON_AENEAS_HOME:-"$REPO_DIR/target/aeneas"}
BUILD_ROOT=${APEIRON_AENEAS_BUILD_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/apeiron/aeneas-build}
ARCHIVE_CACHE=${APEIRON_TOOL_ARCHIVE_CACHE:-"$REPO_DIR/target/tool-archives"}
LOCAL_AENEAS_REPO=${APEIRON_AENEAS_SRC_REPO:-$AENEAS_GIT_URL}
LOCAL_CHARON_REPO=${APEIRON_CHARON_SRC_REPO:-}
OPAMROOT_DIR=${APEIRON_OPAMROOT:-${OPAMROOT:-$HOME/.opam}}
OPAM_SWITCH=default
JOBS=16
STEP_TIMEOUT=570
CHECK=0

die() { echo "bootstrap: $*" >&2; exit 1; }
log() { echo "bootstrap: $*"; }
sha256() { sha256sum "$1" | cut -d' ' -f1; }
# strip_identity SRC DEST — copy SRC to DEST with the symbol table, the debug sections and the
# `.note.gnu.build-id` note removed. OCaml records the compilation directory in debug info and the
# linker derives the build-id from the linked content, so an unstripped or build-id-bearing binary
# gives a different digest at every build root; removing both makes the digest path-independent.
strip_identity() {
    rm -f "$2"
    strip -R .note.gnu.build-id -o "$2" "$1" || die "strip -R .note.gnu.build-id failed for $1"
    chmod 755 "$2"
}
usage() { sed -n '2,55p' "$0"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --aeneas-home) shift; [ $# -gt 0 ] || die "--aeneas-home needs a directory"; AENEAS_HOME=$1 ;;
        --build-root) shift; [ $# -gt 0 ] || die "--build-root needs a directory"; BUILD_ROOT=$1 ;;
        --archive-cache) shift; [ $# -gt 0 ] || die "--archive-cache needs a directory"; ARCHIVE_CACHE=$1 ;;
        --aeneas-src-repo) shift; [ $# -gt 0 ] || die "--aeneas-src-repo needs a directory"; LOCAL_AENEAS_REPO=$1 ;;
        --charon-src-repo) shift; [ $# -gt 0 ] || die "--charon-src-repo needs a directory"; LOCAL_CHARON_REPO=$1 ;;
        --opamroot) shift; [ $# -gt 0 ] || die "--opamroot needs a directory"; OPAMROOT_DIR=$1 ;;
        --opam-switch) shift; [ $# -gt 0 ] || die "--opam-switch needs a name"; OPAM_SWITCH=$1 ;;
        --jobs) shift; [ $# -gt 0 ] || die "--jobs needs a count"; JOBS=$1 ;;
        --step-timeout) shift; [ $# -gt 0 ] || die "--step-timeout needs seconds"; STEP_TIMEOUT=$1 ;;
        --check) CHECK=1 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
    shift
done

if [ -z "$LOCAL_CHARON_REPO" ]; then
    if [ -d "$LOCAL_AENEAS_REPO" ]; then LOCAL_CHARON_REPO="$LOCAL_AENEAS_REPO/charon"; else LOCAL_CHARON_REPO=$CHARON_GIT_URL; fi
fi

[ -f "$PINS" ] || die "missing pins: $PINS"
[ -f "$INSTALL_PATCHES" ] || die "missing patch driver: $INSTALL_PATCHES"
[ -f "$MODEL_PATCHES" ] || die "missing model driver: $MODEL_PATCHES"
[ -f "$CHARON_PATCH" ] || die "missing patch: $CHARON_PATCH"
[ -f "$AENEAS_PATCH" ] || die "missing patch: $AENEAS_PATCH"
[ -f "$VERSION_SH" ] || die "missing version check driver: $VERSION_SH"

# shellcheck source=patches/PINS
. "$PINS"
# shellcheck source=translator-version.sh
. "$VERSION_SH"
[ -n "${AENEAS_VERSION:-}" ] || die "$PINS has no AENEAS_VERSION"
[ -n "${CHARON_VERSION:-}" ] || die "$PINS has no CHARON_VERSION"
[ -n "${TRANSLATOR_OPAM_PINS:-}" ] || die "$PINS has no TRANSLATOR_OPAM_PINS"
[ -n "${AENEAS_COMMIT:-}" ] || die "$PINS has no AENEAS_COMMIT"
[ -n "${CHARON_COMMIT:-}" ] || die "$PINS has no CHARON_COMMIT"
[ -n "${AENEAS_PATCH_SHA256:-}" ] || die "$PINS has no AENEAS_PATCH_SHA256"
[ -n "${CHARON_PATCH_SHA256:-}" ] || die "$PINS has no CHARON_PATCH_SHA256"

AENEAS_PATCH_DIGEST=${AENEAS_PATCH_SHA256%% *}
CHARON_PATCH_DIGEST=${CHARON_PATCH_SHA256%% *}

resolve_path() {
    readlink -m "$1" 2>/dev/null || readlink -f "$1" || die "cannot resolve $1"
}
# Resolve the destination's parent only, so a pre-existing `target/aeneas` symlink cannot redirect
# the install into another tree; the destination itself is a real directory this script owns.
resolve_dest() {
    d=$(dirname "$1"); b=$(basename "$1")
    printf '%s/%s\n' "$(resolve_path "$d")" "$b"
}
AENEAS_HOME=$(resolve_dest "$AENEAS_HOME")
BUILD_ROOT=$(resolve_path "$BUILD_ROOT")
ARCHIVE_CACHE=$(resolve_path "$ARCHIVE_CACHE")
[ "$AENEAS_HOME" != "/" ] || die "refusing --aeneas-home /"
[ "$BUILD_ROOT" != "/" ] || die "refusing --build-root /"

# opam_listing — `name version` for every installed package of the switch, empty when the
# switch is absent, and a refusal (1) when opam is present but its listing fails: a gate that
# cannot establish its answer fails closed rather than skipping the check. opam is used when it
# is installed; otherwise the switch's own `.opam-switch/switch-state` (the same opam 2.0 export
# format as proof/opam-switch.export) is read for the packages TRANSLATOR_OPAM_PINS names, so the
# check runs on a box that has the switch but not the opam binary.
opam_listing() {
    if command -v opam >/dev/null 2>&1 && [ -d "$OPAMROOT_DIR/$OPAM_SWITCH" ]; then
        _listing=$(opam list --root "$OPAMROOT_DIR" --switch "$OPAM_SWITCH" --installed \
            --columns=name,version 2>&1) || {
            printf 'bootstrap: opam list failed for %s/%s: %s\n' "$OPAMROOT_DIR" "$OPAM_SWITCH" "$_listing" >&2
            return 1
        }
        printf '%s\n' "$_listing" | awk '$1 !~ /^#/ && NF >= 2 { print $1, $2 }'
        return 0
    fi
    _state="$OPAMROOT_DIR/$OPAM_SWITCH/.opam-switch/switch-state"
    [ -f "$_state" ] || return 0
    for _key in $TRANSLATOR_OPAM_PINS; do
        _v=$(translator_version_expected "$_state" "$_key")
        [ -n "$_v" ] && printf '%s %s\n' "$_key" "$_v"
    done
    return 0
}

verify_home() {
    [ -f "$AENEAS_HOME/aeneas" ] || die "missing $AENEAS_HOME/aeneas"
    [ -x "$AENEAS_HOME/charon" ] || die "missing executable $AENEAS_HOME/charon"
    [ -x "$AENEAS_HOME/charon-driver" ] || die "missing executable $AENEAS_HOME/charon-driver"
    [ -d "$AENEAS_HOME/backends/lean" ] || die "missing Aeneas Lean backend at $AENEAS_HOME/backends/lean"

    # Version is the acceptance. The switch is compared with the export; the binaries report
    # their own version. No digest is compared. An errored listing is a refusal, not a skip.
    if ! opam_installed=$(opam_listing); then
        die "cannot establish the opam switch's package versions; refusing rather than skipping the check"
    fi
    if [ -n "$opam_installed" ]; then
        translator_version_check_opam "$SCRIPT_DIR/opam-switch.export" "$opam_installed" \
            || die "the opam switch at $OPAMROOT_DIR/$OPAM_SWITCH does not match proof/opam-switch.export"
        log "check: opam switch at $OPAMROOT_DIR/$OPAM_SWITCH matches proof/opam-switch.export ($TRANSLATOR_OPAM_PINS)"
    else
        log "check: no opam switch at $OPAMROOT_DIR/$OPAM_SWITCH; the switch is not checked (the installed binaries are)"
    fi
    aeneas_version=$(timeout 60 "$AENEAS_HOME/aeneas" -version 2>&1 || true)
    translator_version_check_aeneas "$AENEAS_VERSION" "$AENEAS_COMMIT" "$aeneas_version" \
        || die "aeneas is not the pinned version (reported: $aeneas_version)"
    charon_version=$(timeout 60 "$AENEAS_HOME/charon" version 2>&1 || true)
    translator_version_check_charon "$CHARON_VERSION" "$charon_version" \
        || die "charon is not the pinned version (reported: $charon_version)"
    log "check: aeneas == $AENEAS_VERSION, charon == $CHARON_VERSION"

    # The digest is recorded, not compared: it names the build this receipt came from.
    got=$(sha256 "$AENEAS_HOME/aeneas")
    got_c=$(sha256 "$AENEAS_HOME/charon")
    got_d=$(sha256 "$AENEAS_HOME/charon-driver")
    translator_record_digest aeneas "$got" "$AENEAS_HOME/aeneas"
    translator_record_digest charon "$got_c" "$AENEAS_HOME/charon"
    translator_record_digest charon-driver "$got_d" "$AENEAS_HOME/charon-driver"
    log "record: aeneas $got charon $got_c charon-driver $got_d (information, not acceptance)"
}

if [ "$CHECK" = 1 ]; then
    verify_home
    log "OK (installed toolchain matches the pin)"
    exit 0
fi

command -v sha256sum >/dev/null 2>&1 || die "missing tool: sha256sum"
command -v git >/dev/null 2>&1 || die "missing tool: git"
command -v tar >/dev/null 2>&1 || die "missing tool: tar"
command -v patch >/dev/null 2>&1 || die "missing tool: patch"
command -v strip >/dev/null 2>&1 || die "missing tool: strip (binutils; needed for a path-independent binary identity)"
DL=""
for c in curl wget; do command -v "$c" >/dev/null 2>&1 && { DL=$c; break; }; done
[ -n "$DL" ] || die "missing downloader (curl or wget)"

mkdir -p "$REPO_DIR/target" "$ARCHIVE_CACHE" "$BUILD_ROOT"
ARCHIVE="$ARCHIVE_CACHE/aeneas-linux-x86_64.tar.gz"

# --- 1. pinned release archive ------------------------------------------------------------------
# The archive supplies `backends/`, byte-identical to the pinned source tree's bundle and the
# repository the model patch is taken against. A cached file is verified; a changed pin refuses
# rather than re-fetching.
if [ -f "$ARCHIVE" ]; then
    got=$(sha256 "$ARCHIVE")
    [ "$got" = "$AENEAS_ARCHIVE_SHA256" ] \
        || die "cached archive $ARCHIVE sha256=$got != pinned $AENEAS_ARCHIVE_SHA256 (remove it to refetch, or the pin is wrong)"
    log "archive: cached $ARCHIVE sha256=$got == pinned"
else
    log "archive: fetching $AENEAS_ARCHIVE_URL"
    case "$DL" in
        curl) timeout "$STEP_TIMEOUT" curl -fsSL -o "$ARCHIVE.part" "$AENEAS_ARCHIVE_URL" || die "download failed: $AENEAS_ARCHIVE_URL" ;;
        wget) timeout "$STEP_TIMEOUT" wget -q -O "$ARCHIVE.part" "$AENEAS_ARCHIVE_URL" || die "download failed: $AENEAS_ARCHIVE_URL" ;;
    esac
    got=$(sha256 "$ARCHIVE.part")
    [ "$got" = "$AENEAS_ARCHIVE_SHA256" ] \
        || { rm -f "$ARCHIVE.part"; die "archive sha256=$got != pinned $AENEAS_ARCHIVE_SHA256"; }
    mv "$ARCHIVE.part" "$ARCHIVE"
    log "archive: fetched sha256=$got == pinned"
fi

STAGE="$BUILD_ROOT/archive-stage"
rm -rf "$STAGE"
mkdir -p "$STAGE"
tar -xzf "$ARCHIVE" -C "$STAGE" || die "cannot extract $ARCHIVE"
[ -d "$STAGE/backends/lean" ] || die "archive $ARCHIVE has no backends/lean"

# --- 2. pinned sources, verified against PINS ---------------------------------------------------
# materialise DEST REPO_OR_URL COMMIT LABEL — checkout at COMMIT without mutating any remote.
# `read-tree`+`checkout-index` populate the tree; no `checkout`/`reset` runs.
materialise() {
    dest=$1 origin=$2 commit=$3 label=$4
    if [ -e "$dest/.git" ] && [ "$(git -C "$dest" rev-parse --verify HEAD 2>/dev/null || true)" = "$commit" ]; then
        log "$label: reusing $dest at $commit"
        return
    fi
    case "$dest" in
        "$BUILD_ROOT/aeneas"|"$BUILD_ROOT/charon") : ;;
        *) die "internal: refusing to replace $dest" ;;
    esac
    rm -rf "$dest"
    mkdir -p "$dest"
    if [ -d "$origin/.git" ] && git -C "$origin" cat-file -e "$commit^{commit}" 2>/dev/null; then
        git clone -q --no-checkout --shared "$origin" "$dest" || die "$label: clone from $origin failed"
    else
        case "$origin" in
            http://*|https://*|git@*) : ;;
            *) die "$label: $origin is neither a git object database nor a URL" ;;
        esac
        git init -q "$dest"
        git -C "$dest" fetch -q --depth 1 "$origin" "$commit" \
            || die "$label: fetch $commit from $origin failed"
    fi
    # aeneas embeds `git describe --dirty`; the default abbreviation width scales with the clone size.
    git -C "$dest" config core.abbrev 8
    git -C "$dest" update-ref HEAD "$commit" || die "$label: cannot point HEAD at $commit"
    git -C "$dest" read-tree HEAD || die "$label: read-tree failed"
    git -C "$dest" checkout-index -a -f || die "$label: checkout-index failed"
    log "$label: materialised $dest @ $commit"
}

materialise "$BUILD_ROOT/aeneas" "$LOCAL_AENEAS_REPO" "$AENEAS_COMMIT" "aeneas"
materialise "$BUILD_ROOT/charon" "$LOCAL_CHARON_REPO" "$CHARON_COMMIT" "charon"

# src/dune declares `(vendored_dirs charon)`; the aeneas tree carries `src/charon -> ../charon`.
ln -sfn ../charon "$BUILD_ROOT/aeneas/charon"

log "verifying pinned sources against PINS"
"$INSTALL_PATCHES" --check \
    --aeneas-src "$BUILD_ROOT/aeneas" --charon-src "$BUILD_ROOT/charon"
"$INSTALL_PATCHES" \
    --aeneas-src "$BUILD_ROOT/aeneas" --charon-src "$BUILD_ROOT/charon"

# verify_applied SRC WANT LABEL — the whole applied diff must be byte-exactly the pinned patch. `--abbrev=8` fixes the index-line width, which otherwise scales with the object count of the clone.
verify_applied() {
    src=$1 want=$2 label=$3
    got=$(git -C "$src" diff --abbrev=8 | sha256sum | cut -d' ' -f1)
    [ "$got" = "$want" ] || die "$label: applied diff $got != pinned patch $want"
}
verify_applied "$BUILD_ROOT/aeneas" "$AENEAS_PATCH_DIGEST" "aeneas"
verify_applied "$BUILD_ROOT/charon" "$CHARON_PATCH_DIGEST" "charon"

# --- 3. build aeneas (OCaml) --------------------------------------------------------------------
AENEAS_PRODUCT="$BUILD_ROOT/aeneas/src/_build/default/main.exe"
AENEAS_IDENTITY="$BUILD_ROOT/identity/aeneas"
# The stdlib path the product was built against, kept beside the product so a later run that
# reuses the product still knows which recorded identity it must match.
AENEAS_STDLIB_FILE="$BUILD_ROOT/identity/aeneas.stdlib"
mkdir -p "$BUILD_ROOT/identity"
if [ -f "$AENEAS_PRODUCT" ]; then
    log "aeneas: reusing product $AENEAS_PRODUCT"
    [ -f "$AENEAS_STDLIB_FILE" ] \
        || die "reused aeneas product $AENEAS_PRODUCT has no recorded OCaml stdlib path ($AENEAS_STDLIB_FILE); its identity cannot be checked against a recorded one"
else
    command -v opam >/dev/null 2>&1 || die "missing opam (needed to build aeneas)"
    [ -d "$OPAMROOT_DIR" ] || die "missing opam root $OPAMROOT_DIR; set --opamroot to the pinned OCaml closure"
    OPAMROOT="$OPAMROOT_DIR"; export OPAMROOT
    OPAMSWITCH="$OPAM_SWITCH"; export OPAMSWITCH
    eval "$(opam env --root "$OPAMROOT_DIR" --switch="$OPAM_SWITCH" --set-switch --shell=sh)" \
        || die "opam env failed for $OPAMROOT_DIR/$OPAM_SWITCH"
    command -v dune >/dev/null 2>&1 || die "dune not found in opam switch $OPAM_SWITCH"
    log "aeneas: dune build -j $JOBS (timeout ${STEP_TIMEOUT}s) at $BUILD_ROOT/aeneas"
    ( cd "$BUILD_ROOT/aeneas/src" && timeout "$STEP_TIMEOUT" dune build -j "$JOBS" ) \
        || die "aeneas dune build failed or timed out after ${STEP_TIMEOUT}s"
    # The stdlib path is a build input of the identity: the compiler bakes it into the binary (the
    # runtime's CAML_LIBRARY_DIR and the stdlib's `Config.standard_library`), so the same sources
    # and closure at another root give another digest. Record the path this build used.
    AENEAS_STDLIB=$(command -v ocamlc >/dev/null 2>&1 && ocamlc -where || true)
    [ -n "$AENEAS_STDLIB" ] || die "cannot read the OCaml stdlib path (ocamlc -where) in $OPAMROOT_DIR/$OPAM_SWITCH"
    printf '%s\n' "$AENEAS_STDLIB" > "$AENEAS_STDLIB_FILE"
fi
[ -f "$AENEAS_PRODUCT" ] || die "aeneas build produced no $AENEAS_PRODUCT"
strip_identity "$AENEAS_PRODUCT" "$AENEAS_IDENTITY"
built_aeneas=$(sha256 "$AENEAS_IDENTITY")
AENEAS_STDLIB=$(cat "$AENEAS_STDLIB_FILE")
# Version is the acceptance. The stdlib path and the stripped digest are recorded: the path is a
# build input of the digest, and the digest names this build in the receipt.
built_aeneas_version=$(timeout 60 "$AENEAS_IDENTITY" -version 2>&1 || true)
translator_version_check_aeneas "$AENEAS_VERSION" "$AENEAS_COMMIT" "$built_aeneas_version" \
    || die "the built aeneas is not version $AENEAS_VERSION (reported: $built_aeneas_version)"
log "aeneas: version $AENEAS_VERSION for $AENEAS_STDLIB (stripped digest $built_aeneas recorded)"

# --- 4. build charon / charon-driver (Rust) ------------------------------------------------------
# find_bin NAME — the release binary, first in the crate target dir, then the target directory cargo
# reports (the shared-build shim may redirect it).
find_bin() {
    name=$1
    for c in "$BUILD_ROOT/charon/charon/target/release/$name" "$BUILD_ROOT/charon/target/release/$name"; do
        [ -x "$c" ] && { printf '%s\n' "$c"; return 0; }
    done
    td=$(cd "$BUILD_ROOT/charon/charon" 2>/dev/null && cargo metadata --format-version 1 --no-deps 2>/dev/null \
        | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')
    if [ -n "${td:-}" ] && [ -x "$td/release/$name" ]; then
        printf '%s\n' "$td/release/$name"; return 0
    fi
    return 1
}

charon_ok=0
CHARON_BIN=$(find_bin charon || true)
CHARON_DRIVER=$(find_bin charon-driver || true)
if [ -n "${CHARON_BIN:-}" ] && [ -n "${CHARON_DRIVER:-}" ]; then
    charon_version=$(timeout 30 "$CHARON_BIN" version 2>/dev/null || true)
    translator_version_check_charon "$CHARON_VERSION" "$charon_version" 2>/dev/null && charon_ok=1
fi
if [ "$charon_ok" != 1 ]; then
    command -v cargo >/dev/null 2>&1 || die "missing cargo (needed to build charon)"
    log "charon: cargo build --release --locked (timeout ${STEP_TIMEOUT}s)"
    ( cd "$BUILD_ROOT/charon/charon" \
        && RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=${RUSTUP_HOME:-$HOME/.rustup}=/rustup" \
           timeout "$STEP_TIMEOUT" cargo build --release --locked ) \
        || die "charon cargo build failed or timed out after ${STEP_TIMEOUT}s"
    CHARON_BIN=$(find_bin charon || true)
    CHARON_DRIVER=$(find_bin charon-driver || true)
fi
[ -n "${CHARON_BIN:-}" ] || die "charon build produced no charon binary"
[ -n "${CHARON_DRIVER:-}" ] || die "charon build produced no charon-driver binary"
charon_version=$(timeout 30 "$CHARON_BIN" version 2>/dev/null || true)
translator_version_check_charon "$CHARON_VERSION" "$charon_version" \
    || die "charon is not the pinned version (reported: $charon_version)"
log "charon: version $CHARON_VERSION ($charon_version)"
# Rust records dependency source paths under CARGO_HOME and the std source under RUSTUP_HOME in
# panic locations; the build remaps both so the digest does not depend on the user's home. The same
# strip is applied to all three binaries, so the recorded digest is path-independent.
CHARON_IDENTITY="$BUILD_ROOT/identity/charon"
CHARON_DRIVER_IDENTITY="$BUILD_ROOT/identity/charon-driver"
strip_identity "$CHARON_BIN" "$CHARON_IDENTITY"
strip_identity "$CHARON_DRIVER" "$CHARON_DRIVER_IDENTITY"
stripped_charon=$(sha256 "$CHARON_IDENTITY")
stripped_driver=$(sha256 "$CHARON_DRIVER_IDENTITY")
translator_record_digest charon "$stripped_charon" "$CHARON_IDENTITY"
translator_record_digest charon-driver "$stripped_driver" "$CHARON_DRIVER_IDENTITY"
log "charon: $stripped_charon charon-driver: $stripped_driver (information, not acceptance)"

# --- 5. install ----------------------------------------------------------------------------------
case "$AENEAS_HOME" in
    "$BUILD_ROOT"|"$BUILD_ROOT"/*) die "refusing --aeneas-home $AENEAS_HOME inside --build-root" ;;
esac
[ ! -e "$AENEAS_HOME/.git" ] || die "--aeneas-home $AENEAS_HOME is a git checkout, not an install destination; pass --aeneas-home of an empty or install directory"
# A symlink at the destination would make every `install` below write through it; own the path.
[ -L "$AENEAS_HOME" ] && rm -f "$AENEAS_HOME"
mkdir -p "$AENEAS_HOME"
install -m 755 "$AENEAS_IDENTITY" "$AENEAS_HOME/aeneas"
install -m 755 "$CHARON_IDENTITY" "$AENEAS_HOME/charon"
install -m 755 "$CHARON_DRIVER_IDENTITY" "$AENEAS_HOME/charon-driver"
rm -rf "$AENEAS_HOME/backends"
cp -a "$STAGE/backends" "$AENEAS_HOME/backends"
cp -f "$BUILD_ROOT/charon/charon/rust-toolchain" "$AENEAS_HOME/rust-toolchain"
rm -rf "$STAGE"

verify_home

# The receipt: the versions accepted and the digests recorded. It is information; nothing reads it
# back as an acceptance list.
{
    printf '# recorded by proof/bootstrap.sh; versions are the acceptance, digests are information\n'
    printf 'aeneas-version %s\n' "$AENEAS_VERSION"
    printf 'charon-version %s\n' "$CHARON_VERSION"
    printf 'opam-pins %s\n' "$TRANSLATOR_OPAM_PINS"
    printf 'aeneas sha256=%s stdlib=%s\n' "$(sha256 "$AENEAS_HOME/aeneas")" "$(cat "$AENEAS_STDLIB_FILE" 2>/dev/null || true)"
    printf 'charon sha256=%s\n' "$(sha256 "$AENEAS_HOME/charon")"
    printf 'charon-driver sha256=%s\n' "$(sha256 "$AENEAS_HOME/charon-driver")"
} > "$AENEAS_HOME/translator-identity.txt"
log "receipt: $AENEAS_HOME/translator-identity.txt"

# --- 6. patched Lean model -----------------------------------------------------------------------
AENEAS_HOME="$AENEAS_HOME" "$MODEL_PATCHES"

log "installed AENEAS_HOME=$AENEAS_HOME"
log "OK (the translator versions match the pins; the digests are recorded in $AENEAS_HOME/translator-identity.txt)"
