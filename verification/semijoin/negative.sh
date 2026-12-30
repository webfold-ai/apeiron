#!/bin/sh
# The negative controls for the bounded model.
#
# Each control changes one rule of the model in a temporary copy. A correct
# model must reject the changed copy with a Membership violation; a model that
# accepts the changed copy is missing the rule the control names.
#
#   sh negative.sh [control]
#
# Controls: endpoint-only (the default), run-first-only, bits-bound.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
control=${1:-endpoint-only}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp SemiJoin.cfg "$tmp"
case $control in
endpoint-only)
    # Trust the endpoints of a run: only the last offset is checked.
    sed 's@.*DOMAIN build : build.*@       /\\ IF Len(build) = 0 THEN TRUE ELSE build[Len(build)] = First + Len(build) - 1@' \
        SemiJoin.tla >"$tmp/SemiJoin.tla"
    ;;
run-first-only)
    # Trust the first offset of a run: the rest of the run is not read.
    sed 's@.*DOMAIN build : build.*@       /\\ IF Len(build) = 0 THEN TRUE ELSE build[1] = First@' \
        SemiJoin.tla >"$tmp/SemiJoin.tla"
    ;;
bits-bound)
    # Narrow the bitmap's word bound: a member in the last word is lost.
    sed 's@Offset(x) \\div Width <= Last@Offset(x) \\div Width < Last@' \
        SemiJoin.tla >"$tmp/SemiJoin.tla"
    ;;
*)
    echo "unknown negative control: $control" >&2
    exit 2
    ;;
esac
if everystate -workers 1 "$tmp/SemiJoin.tla" >"$tmp/out" 2>&1; then
    echo "missed incorrect $control validation" >&2
    exit 1
fi
grep 'Invariant Membership is violated' "$tmp/out" || { cat "$tmp/out"; exit 1; }
grep 'build =' "$tmp/out" | tail -1
