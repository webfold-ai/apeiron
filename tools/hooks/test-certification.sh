#!/usr/bin/env bash
# Synthetic trailer fixtures only. No commits, identities or signatures are installed.
set -euo pipefail
hook="$(git rev-parse --show-toplevel)/.githooks/commit-msg"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init --quiet
export GIT_AUTHOR_NAME='Fixture Author' GIT_AUTHOR_EMAIL='example@example.invalid'
check() {
    printf '%b\n' "$2" >message
    result=deny
    bash "$hook" message 2>/dev/null && result=allow
    test "$result" = "$1" || { echo "unexpected result $result on $2" >&2; exit 1; }
}
check allow 'test\n\nSigned-off-by: Fixture Author <example@example.invalid>'
check deny 'Merge with no declaration'
check deny 'Revert "sample"'
check deny 'test\n\nSigned-off-by: Other <example@example.invalid>'
check deny 'test\n\nSigned-off-by: Fixture Author <example@example.invalid>\n\nbody'
check deny 'test\n\nAssisted-by: Fixture Agent'
echo '6 certification fixtures passed'
