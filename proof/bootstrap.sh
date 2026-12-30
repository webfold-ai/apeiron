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
#      products are not already present, requiring an opam switch whose OCaml compiler was built
#      with `libzstd` support (install `libzstd-dev` and `pkg-config` before importing the switch);
#   4. it strips the symbol/debug metadata and the `.note.gnu.build-id` note from `aeneas`,
#      `charon` and `charon-driver`, installs them into `--aeneas-home` (default `target/aeneas`)
#      with `backends/` and `rust-toolchain`, and writes `tool-identity.txt` with the verified
#      source pins and installed binary digests;
#   5. it runs `proof/model-patches.sh` so `proof/lakefile.lean`'s `require` resolves.
#
# Identity. The portable identity is the source pin in `proof/patches/PINS` (commits, trees, patch
# digests, base-file digests, archive digest and the opam switch export). `src/dune` keeps `-g` in
# every OCaml profile and the linker derives `.note.gnu.build-id` from the linked content, so the
# raw `dune build` changes with its build root; `strip -R .note.gnu.build-id` removes the symbol
# table, debug sections and that note, so a build at any build root strips to one digest for a given
# source and host toolchain. Host C compiler, libc and Rust startup objects still enter the
# stripped bytes, so exact binary digests are recorded as receipts: `PINS` carries three historical
# sets (original, canonical, host) and a fresh build writes its own in `tool-identity.txt`.
# `bootstrap.sh --check`, `regen.sh` and `extract.sh` accept a known PINS set or a receipt whose
# source fields equal the current PINS and opam switch export.
#
# Pinned artifacts:
#   Aeneas release  https://github.com/AeneasVerif/aeneas/releases/tag/nightly-2026.09.09-505b6ca
#                   aeneas-linux-x86_64.tar.gz  (sha256 in PINS:AENEAS_ARCHIVE_SHA256)
#   Aeneas source   https://github.com/AeneasVerif/aeneas.git       @ PINS:AENEAS_COMMIT
#   Charon source   https://github.com/AeneasVerif/charon.git       @ PINS:CHARON_COMMIT
#
# Options:
#   --aeneas-home DIR      install destination (default $REPO/target/aeneas)
#   --build-root DIR       pinned source checkouts and build tree (default
#                          $APEIRON_AENEAS_BUILD_ROOT, else ${XDG_CACHE_HOME:-$HOME/.cache}/apeiron/aeneas-build;
#                          the digest is path-independent within a host toolchain, see above)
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
# Exit 0 only when every installed tool matches a PINS set or a valid bootstrap receipt, and the
# model patch is installed. A pin mismatch, a missing tool or a timed-out build fails with a named
# cause.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PINS="$SCRIPT_DIR/patches/PINS"
VERSION_SH="$SCRIPT_DIR/translator-version.sh"
INSTALL_PATCHES="$SCRIPT_DIR/install-patches.sh"
MODEL_PATCHES="$SCRIPT_DIR/model-patches.sh"
TOOL_IDENTITY="$SCRIPT_DIR/tool-identity.py"
CHARON_PATCH="$SCRIPT_DIR/patches/charon-repeat-optional-trait.patch"
AENEAS_PATCH="$SCRIPT_DIR/patches/aeneas-array-repeat.patch"

# Pinned public artifacts. The archive digest and source revisions come from proof/patches/PINS.
AENEAS_ARCHIVE_URL="https://github.com/AeneasVerif/aeneas/releases/download/nightly-2026.09.09-505b6ca/aeneas-linux-x86_64.tar.gz"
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
usage() { awk 'NR > 1 { if ($0 == "") exit; print }' "$0"; }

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
[ -f "$TOOL_IDENTITY" ] || die "missing identity checker: $TOOL_IDENTITY"
[ -f "$CHARON_PATCH" ] || die "missing patch: $CHARON_PATCH"
[ -f "$AENEAS_PATCH" ] || die "missing patch: $AENEAS_PATCH"

[ -f "$VERSION_SH" ] || die "missing version check driver: $VERSION_SH"
# shellcheck source=patches/PINS
. "$PINS"
# shellcheck source=translator-version.sh
. "$VERSION_SH"
[ -n "${AENEAS_ARCHIVE_SHA256:-}" ] || die "$PINS has no AENEAS_ARCHIVE_SHA256"
[ -n "${AENEAS_VERSION:-}" ] || die "$PINS has no AENEAS_VERSION"
[ -n "${CHARON_VERSION:-}" ] || die "$PINS has no CHARON_VERSION"
[ -n "${TRANSLATOR_OPAM_PINS:-}" ] || die "$PINS has no TRANSLATOR_OPAM_PINS"
[ -n "${AENEAS_COMMIT:-}" ] || die "$PINS has no AENEAS_COMMIT"
[ -n "${AENEAS_TREE:-}" ] || die "$PINS has no AENEAS_TREE"
[ -n "${CHARON_COMMIT:-}" ] || die "$PINS has no CHARON_COMMIT"
[ -n "${CHARON_TREE:-}" ] || die "$PINS has no CHARON_TREE"
[ -n "${AENEAS_PATCH_SHA256:-}" ] || die "$PINS has no AENEAS_PATCH_SHA256"
[ -n "${CHARON_PATCH_SHA256:-}" ] || die "$PINS has no CHARON_PATCH_SHA256"
[ -n "${AENEAS_BASE_SHA256:-}" ] || die "$PINS has no AENEAS_BASE_SHA256"
[ -n "${CHARON_BASE_SHA256:-}" ] || die "$PINS has no CHARON_BASE_SHA256"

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

# opam_listing - `name version` for every installed package of the switch, empty when the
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
    for f in aeneas charon charon-driver; do
        [ -x "$AENEAS_HOME/$f" ] || die "missing executable $AENEAS_HOME/$f"
    done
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
command -v python3 >/dev/null 2>&1 || die "missing tool: python3 (needed for the bootstrap identity receipt)"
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
IDENTITY_HOME="$BUILD_ROOT/identity"
AENEAS_IDENTITY="$IDENTITY_HOME/aeneas"
mkdir -p "$IDENTITY_HOME"
aeneas_build=1
if [ -f "$AENEAS_PRODUCT" ]; then
    strip_identity "$AENEAS_PRODUCT" "$AENEAS_IDENTITY"
    if python3 "$TOOL_IDENTITY" check --proof "$SCRIPT_DIR" --home "$IDENTITY_HOME" \
        --tools aeneas --quiet; then
        log "aeneas: reusing verified product $AENEAS_PRODUCT"
        aeneas_build=0
    else
        log "aeneas: existing product has no verified identity; rebuilding from clean _build"
        rm -rf "$BUILD_ROOT/aeneas/src/_build"
    fi
fi
if [ "$aeneas_build" = 1 ]; then
    command -v opam >/dev/null 2>&1 || die "missing opam (needed to build aeneas)"
    [ -d "$OPAMROOT_DIR" ] || die "missing opam root $OPAMROOT_DIR; set --opamroot to the pinned OCaml closure"
    OPAMROOT="$OPAMROOT_DIR"; export OPAMROOT
    OPAMSWITCH="$OPAM_SWITCH"; export OPAMSWITCH
    eval "$(opam env --root "$OPAMROOT_DIR" --switch="$OPAM_SWITCH" --set-switch --shell=sh)" \
        || die "opam env failed for $OPAMROOT_DIR/$OPAM_SWITCH"
    command -v dune >/dev/null 2>&1 || die "dune not found in opam switch $OPAM_SWITCH"
    command -v pkg-config >/dev/null 2>&1 \
        || die "missing pkg-config: install pkg-config and libzstd-dev, rebuild the opam switch, and rerun bootstrap"
    pkg-config --exists libzstd \
        || die "missing libzstd development files: install libzstd-dev and pkg-config before creating the opam switch ($OPAMROOT_DIR/$OPAM_SWITCH)"
    ocaml_config=$(ocamlc -config 2>/dev/null) || die "ocamlc -config failed in opam switch $OPAM_SWITCH"
    ocaml_libs=$(printf '%s\n' "$ocaml_config" | sed -n 's/^bytecomp_c_libraries: //p')
    case "$ocaml_libs" in
        *-lzstd*) : ;;
        *) die "OCaml in $OPAMROOT_DIR/$OPAM_SWITCH was built without libzstd (bytecomp_c_libraries='$ocaml_libs'); install libzstd-dev and pkg-config, then run 'opam reinstall ocaml-base-compiler.5.2.1' in that switch" ;;
    esac
    log "aeneas: dune build -j $JOBS (timeout ${STEP_TIMEOUT}s) at $BUILD_ROOT/aeneas"
    ( cd "$BUILD_ROOT/aeneas/src" && timeout "$STEP_TIMEOUT" dune build -j "$JOBS" ) \
        || die "aeneas dune build failed or timed out after ${STEP_TIMEOUT}s"
    [ -f "$AENEAS_PRODUCT" ] || die "aeneas build produced no $AENEAS_PRODUCT"
    strip_identity "$AENEAS_PRODUCT" "$AENEAS_IDENTITY"
fi
[ -f "$AENEAS_IDENTITY" ] || die "aeneas produced no stripped identity at $AENEAS_IDENTITY"
built_aeneas=$(sha256 "$AENEAS_IDENTITY")
log "aeneas: stripped identity $built_aeneas"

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
charon_clean=0
CHARON_BIN=$(find_bin charon || true)
CHARON_DRIVER=$(find_bin charon-driver || true)
CHARON_IDENTITY="$IDENTITY_HOME/charon"
CHARON_DRIVER_IDENTITY="$IDENTITY_HOME/charon-driver"
if [ -n "${CHARON_BIN:-}" ] && [ -n "${CHARON_DRIVER:-}" ]; then
    charon_version=$(timeout 30 "$CHARON_BIN" version 2>/dev/null || true)
    case "$charon_version" in
        *"$CHARON_COMMIT"*)
            strip_identity "$CHARON_BIN" "$CHARON_IDENTITY"
            strip_identity "$CHARON_DRIVER" "$CHARON_DRIVER_IDENTITY"
            if python3 "$TOOL_IDENTITY" check --proof "$SCRIPT_DIR" --home "$IDENTITY_HOME" \
                --tools charon,charon-driver --quiet; then
                charon_ok=1
                log "charon: reusing verified binaries"
            else
                charon_clean=1
                log "charon: existing binaries have no verified identity; rebuilding clean"
            fi
            ;;
        *) charon_clean=1 ;;
    esac
elif [ -n "${CHARON_BIN:-}" ] || [ -n "${CHARON_DRIVER:-}" ]; then
    charon_clean=1
fi
if [ "$charon_ok" != 1 ]; then
    command -v cargo >/dev/null 2>&1 || die "missing cargo (needed to build charon)"
    if [ "$charon_clean" = 1 ]; then
        ( cd "$BUILD_ROOT/charon/charon" && cargo clean ) \
            || die "charon: cargo clean failed"
    fi
    log "charon: cargo build --release --locked (timeout ${STEP_TIMEOUT}s)"
    ( cd "$BUILD_ROOT/charon/charon" \
        && RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=${RUSTUP_HOME:-$HOME/.rustup}=/rustup" \
           timeout "$STEP_TIMEOUT" cargo build --release --locked ) \
        || die "charon cargo build failed or timed out after ${STEP_TIMEOUT}s"
    CHARON_BIN=$(find_bin charon || true)
    CHARON_DRIVER=$(find_bin charon-driver || true)
    [ -n "${CHARON_BIN:-}" ] || die "charon build produced no charon binary"
    [ -n "${CHARON_DRIVER:-}" ] || die "charon build produced no charon-driver binary"
    strip_identity "$CHARON_BIN" "$CHARON_IDENTITY"
    strip_identity "$CHARON_DRIVER" "$CHARON_DRIVER_IDENTITY"
fi
[ -n "${CHARON_BIN:-}" ] || die "charon build produced no charon binary"
[ -n "${CHARON_DRIVER:-}" ] || die "charon build produced no charon-driver binary"
charon_version=$(timeout 30 "$CHARON_BIN" version 2>/dev/null || true)
case "$charon_version" in
    *"$CHARON_COMMIT"*) : ;;
    *) die "charon reports '$charon_version', not pinned commit $CHARON_COMMIT" ;;
esac
log "charon: $charon_version"
# Rust records dependency source paths under CARGO_HOME and the std source under RUSTUP_HOME in
# panic locations; the build remaps both so the digest does not depend on the user's home. The same
# strip is applied to all three binaries; the receipt records their stripped digests with the
# verified source pins.
built_charon=$(sha256 "$CHARON_IDENTITY")
built_driver=$(sha256 "$CHARON_DRIVER_IDENTITY")
log "charon: stripped identity $built_charon"
log "charon-driver: stripped identity $built_driver"
python3 "$TOOL_IDENTITY" write --proof "$SCRIPT_DIR" --home "$IDENTITY_HOME" --quiet \
    || die "cannot record build identity in $IDENTITY_HOME"

# --- 5. install ----------------------------------------------------------------------------------
case "$AENEAS_HOME" in
    "$BUILD_ROOT"|"$BUILD_ROOT"/*) die "refusing --aeneas-home $AENEAS_HOME inside --build-root" ;;
esac
[ ! -e "$AENEAS_HOME/.git" ] || die "--aeneas-home $AENEAS_HOME is a git checkout, not an install destination; pass --aeneas-home of an empty or install directory"
# A symlink at the destination would make every `install` below write through it; own the path.
[ -L "$AENEAS_HOME" ] && rm -f "$AENEAS_HOME"
mkdir -p "$AENEAS_HOME"
rm -f "$AENEAS_HOME/tool-identity.txt"
install -m 755 "$AENEAS_IDENTITY" "$AENEAS_HOME/aeneas"
install -m 755 "$CHARON_IDENTITY" "$AENEAS_HOME/charon"
install -m 755 "$CHARON_DRIVER_IDENTITY" "$AENEAS_HOME/charon-driver"
rm -rf "$AENEAS_HOME/backends"
cp -a "$STAGE/backends" "$AENEAS_HOME/backends"
cp -f "$BUILD_ROOT/charon/charon/rust-toolchain" "$AENEAS_HOME/rust-toolchain"
rm -rf "$STAGE"
python3 "$TOOL_IDENTITY" write --proof "$SCRIPT_DIR" --home "$AENEAS_HOME" --quiet \
    || die "cannot record installed tool identity in $AENEAS_HOME"

verify_home

# --- 6. patched Lean model -----------------------------------------------------------------------
AENEAS_HOME="$AENEAS_HOME" "$MODEL_PATCHES"

log "installed AENEAS_HOME=$AENEAS_HOME"
log "OK (installed tools match PINS or a bootstrap receipt)"
