#!/usr/bin/env bash
# item 720 (the Decoration-42 round): the kv4 suite, each test alone in its own process (the
# parallel run stalls at the process exit on main's binary: a thread the tests leave running does
# not join; every test passes alone in about a second), inside ONE lease hold. Usage (inside
# hold.sh, through gates.sh): kv4-each.sh <the lib harness binary>
set -u
H=$1
names=$("$H" --list kv4 2>/dev/null | grep ': test$' | sed 's/: test$//')
echo "the kv4 tests, each alone: $(echo "$names" | grep -c .)"
rc_all=0
for t in $names; do
  out=$(timeout 300 "$H" --exact --nocapture --test-threads=1 "$t" 2>&1); rc=$?
  echo "== $t rc=$rc $(echo "$out" | grep -E '^test result' | tail -1)"
  echo "$out" | grep -E 'SKIP|panicked|assert|left:|right:' | head -4 | sed 's/^/   /'
  [ "$rc" -eq 0 ] || rc_all=1
done
exit $rc_all
