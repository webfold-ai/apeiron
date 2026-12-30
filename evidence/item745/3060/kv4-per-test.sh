#!/bin/sh
# The kv4 tests one process each, serially, inside the item 745 hold (the parallel run's stall is
# environmental: item 725). The binary is a COPY of the shared target dir's build. rc 0 only if
# every test passed.
B=${BIN:-$HOME/factory/item745-upload-rows/run/bin}
E=${E:-$HOME/factory/item745-upload-rows/evidence/item745/3060}
names=$($B/nous_lib_all kv4 --list 2>/dev/null | grep -E ': test$' | sed 's/: test$//')
rc=0
for n in $names; do
  f=$(echo "$n" | tr ': ' '__')
  out=$(timeout 300 $B/nous_lib_all --exact "$n" --test-threads 1 2>&1); r=$?
  echo "$out" | grep -E "^test |test result|panicked" > $E/kv4-$f.out
  echo "rc=$r" >> $E/kv4-$f.out
  echo "$(date -u +%FT%TZ) $n rc=$r: $(echo "$out" | grep "test result")"
  [ $r -eq 0 ] || rc=$r
done
exit $rc
