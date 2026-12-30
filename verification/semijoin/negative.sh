#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp SemiJoin.cfg "$tmp"
sed 's@.*DOMAIN build : build.*@       /\\ IF Len(build) = 0 THEN TRUE ELSE build[Len(build)] = First + Len(build) - 1@' SemiJoin.tla >"$tmp/SemiJoin.tla"
if everystate -workers 1 "$tmp/SemiJoin.tla" >"$tmp/out" 2>&1; then
  echo "missed incorrect endpoint-only validation" >&2; exit 1
fi
grep 'Invariant Membership is violated' "$tmp/out" || { cat "$tmp/out"; exit 1; }
grep 'build =' "$tmp/out" | tail -1
