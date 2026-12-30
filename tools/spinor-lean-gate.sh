#!/bin/sh
# Run inside the owned, bounded remote gate. No Mathlib cold build or shared cache mutation.
set -eu
CACHE=${ITEM120_LEAN_CACHE:-/home/ctown-admin/factory/.tools/aeneas-lean}
EXPECTED=fabf563a7c95a166b8d7b6efca11c8b4dc9d911f
[ "$(git -C "$CACHE/.lake/packages/mathlib" rev-parse HEAD)" = "$EXPECTED" ] || { echo 'mathlib cache revision mismatch'; exit 77; }
[ "$(head -1 "$CACHE/lean-toolchain")" = "leanprover/lean4:v4.31.0" ] || exit 77
[ -f "$CACHE/.lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean" ] || { echo 'no matching prebuilt Mathlib'; exit 77; }
mkdir -p target/aeneas-model
[ -e target/aeneas-model/lean ] || ln -s "$CACHE" target/aeneas-model/lean
for root in proof proof/canonical proof/corpus; do
    mkdir -p "$root/.lake/packages"
    for path in "$CACHE"/.lake/packages/*; do
        name=$(basename "$path")
        [ -e "$root/.lake/packages/$name" ] || ln -s "$path" "$root/.lake/packages/$name"
    done
done
export PATH="$HOME/.elan/bin:$PATH"
export LEAN_NUM_THREADS=1
HEAP_MB=${ITEM120_LEAN_HEAP_MB:-1600}
mkdir -p "$BOXRUN_WORK/lean-resources"
compile() {
    root=$1; module=$2
    source="$module.lean"; object=".lake/build/lib/lean/$module.olean"
    mkdir -p "$root/$(dirname "$object")"
    if [ -f "$root/$object" ] && [ "$root/$object" -nt "$root/$source" ]; then
        echo "unchanged verified import: $root/$source"
    else
        echo "CHECK $root/$source"
        # Resolve through the project, then let Lake exit before elaboration: retaining
        # Lake's mapped imports concurrently would exceed the 3 GiB group RSS budget.
        (cd "$root"
         search=$(lake env printenv LEAN_PATH)
         lean_bin=$(lake env sh -c 'command -v lean')
         [ -n "$search" ] && [ -x "$lean_bin" ]
         echo "project lean=$lean_bin"
         "$lean_bin" --version
         resource="$BOXRUN_WORK/lean-resources/$(echo "$module" | tr / _).txt"
         LEAN_PATH="$search" /usr/bin/time -v -o "$resource" "$lean_bin" -j1 -M "$HEAP_MB" -DwarningAsError=true -DautoImplicit=false "$source" -o "$object")
    fi
    sha256sum "$root/$source" "$root/$object"
}
compile proof/canonical Apeiron/Linter/Registry
compile proof/canonical Apeiron/Linter/Notation
compile proof/canonical Apeiron/Linter/Citations
compile proof/canonical Apeiron/Linter/Citation
compile proof/canonical Apeiron/Trichotomy/AnyRing
compile proof/corpus Numeric/Quantum/Qubit
compile proof/corpus Numeric/Quantum/SpinorCircuit
