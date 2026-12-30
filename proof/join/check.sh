#!/usr/bin/env bash
# Focused check. No Cargo workspace, full-MIR sysroot, opam or mathlib build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
# With no explicit installation, provision Lean, rustc and the translators together.
# The focus launcher sets JOIN_TOOLS before re-entering this script.
if [[ -z ${JOIN_TOOLS:-} && -z ${JOIN_SYSROOT:-} ]]; then
    focus=$root/tools/cloud-proof/focus
    if [[ ${1:-} == --install ]]; then
        "$focus" install
        exec "$focus" join
    fi
    cache=${APEIRON_FOCUS_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/apeiron/focus}
    if [[ -f $cache/$("$focus" key)/SHA256SUMS ]]; then exec "$focus" join; fi
fi
. "$root/proof/patches/PINS"
tools=${JOIN_TOOLS:-"$root/target/join-tools/$AENEAS_VERSION"}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [[ ${1:-} == --install && ! -x $tools/charon ]]; then
    [[ $(uname -sm) == 'Linux x86_64' ]]
    curl -fLsS --retry 2 "https://github.com/AeneasVerif/aeneas/releases/download/$AENEAS_VERSION/aeneas-linux-x86_64.tar.gz" -o "$tmp/tools.tgz"
    echo "$AENEAS_ARCHIVE_SHA256  $tmp/tools.tgz" | sha256sum -c -
    mkdir -p "$tools"
    tar -xzf "$tmp/tools.tgz" -C "$tools" aeneas charon-driver charon
    rm "$tmp/tools.tgz"
fi
[[ -x $tools/charon && -x $tools/charon-driver && -x $tools/aeneas ]] || {
    echo 'Run check.sh --install or set JOIN_TOOLS to the pinned release directory.' >&2
    exit 1
}
tools=$(cd "$tools" && pwd)
[[ $("$tools/charon" version) == "$CHARON_VERSION ($CHARON_COMMIT)" ]]
[[ $("$tools/aeneas" -version 2>&1) == "aeneas $AENEAS_VERSION" ]]
nightly=$("$tools/charon" toolchain-version)
cd "$root/proof"
if [[ ${1:-} == --install && -z ${JOIN_SYSROOT:-} ]]; then
    rustup toolchain install "$nightly" --profile minimal --no-self-update
fi
sysroot=${JOIN_SYSROOT:-$(rustc +"$nightly" --print sysroot)}
lean=$(command -v lean)
"$lean" -v | grep -F "version $(sed 's/.*:v//' lean-toolchain),"
export RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=1
meter=()
if [[ -n ${JOIN_METER:-} ]]; then meter=("$JOIN_METER"); fi
(
    cd "$root/src/map/hashtrinity"
    export PATH="$sysroot/bin:$PATH" LD_LIBRARY_PATH="$sysroot/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CHARON_TOOLCHAIN_IS_IN_PATH=1
    "${meter[@]}" "$tools/charon" rustc --sysroot "$sysroot" --preset aeneas --dest-file "$tmp/join_kernel.llbc" -- \
        --crate-name join_kernel --crate-type lib --edition=2021 join_kernel.rs
)
"${meter[@]}" "$tools/aeneas" -backend lean -no-progress-bar -dest "$tmp" "$tmp/join_kernel.llbc"
wc -c "$tmp"/{join_kernel.llbc,JoinKernel.lean}
# Preserve the emitted bodies. Only the numeral notation needs a native spelling.
sed -n '/^namespace join_kernel$/,/^end join_kernel$/p' "$tmp/JoinKernel.lean" > "$tmp/body"
[[ $(grep -c '^def ' "$tmp/body") == 2 ]]
if grep -E 'axiom|sorry|admit|opaque' "$tmp/body"; then exit 1; fi
{
    cat corpus/Count/SemiJoin.lean "$here/Native.lean"
    sed -E 's/([0-9]+)#u64/(\1 : UInt64)/g' "$tmp/body"
    cat "$here/Contract.lean"
} > "$tmp/Check.lean"
"${meter[@]}" "$lean" -j1 -DautoImplicit=false -DwarningAsError=true "$tmp/Check.lean"
