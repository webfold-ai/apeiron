#!/bin/sh
# The item 727 holds on the RTX 3060: the chain-pin device leg on both chain files, the gpu lib
# suite (serial: the kv4 parallel stall is environmental, item 725) and the kv4 tests one process
# each inside one hold — every hold through tools/item727-lease-run.sh (flock -w 900 on fd 9
# of the item 523 bench lock, the inode verified, the binary run with fd 9 closed, 900 s after the
# latest release across every lease log). The binaries are built beforehand, outside the holds.
#   Q8_0_UD / Q8_0_GSQ       the two shard-1 paths        BIN  the copied test binaries
#   CARGO_TARGET_DIR         the shared target dir
cd "$(dirname "$0")/../../.."
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HOME/factory/.target/apeiron-shared}
E=evidence/item727/3060
B=${BIN:-$HOME/factory/item727-bin}
: "${Q8_0_UD:?}" "${Q8_0_GSQ:?}"
UDS=d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433
GSQS=d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11
H="head $(git log --oneline -1 2>/dev/null || echo uncommitted) $(date -u +%FT%TZ) host: the box, device asserted RTX 3060 (APEIRON_EXPECT_DEVICE), binaries $(sha256sum $B/q8_0_chain_pin $B/nous_lib_all | cut -c1-16 | tr '\n' ' ')"
L=./tools/item727-lease-run.sh
mkdir -p $E
# the lease script itself waits out the gap and any foreign holder (unbounded by design), so the
# outer timeout is the hold's ceiling (2 h) and the binary's own timeout is the lease script's
# ITEM727_RUN_TIMEOUT (1800 s for a device leg, 3000 s for the suite)
export ITEM727_RUN_TIMEOUT=1800
{ echo "$H"; Q8_0_GGUF=$Q8_0_GSQ Q8_0_GGUF_SHA256=$GSQS timeout 7200 $L device-leg-gsq $B/q8_0_chain_pin --ignored --nocapture --test-threads 1 q8_0_dp4a_row_against_the_cpu_carrier; echo "rc=$?"; } > $E/device-gsq.out 2>&1
{ echo "$H"; Q8_0_GGUF=$Q8_0_UD Q8_0_GGUF_SHA256=$UDS timeout 7200 $L device-leg-ud $B/q8_0_chain_pin --ignored --nocapture --test-threads 1 q8_0_dp4a_row_against_the_cpu_carrier; echo "rc=$?"; } > $E/device-ud.out 2>&1
export ITEM727_RUN_TIMEOUT=3000
{ echo "$H"; timeout 10800 $L gpulib $B/nous_lib_all gpu:: --test-threads 1; echo "rc=$?"; } > $E/gpulib.out 2>&1
export ITEM727_RUN_TIMEOUT=1200
cat > $E/kv4-per-test.sh <<'K'
#!/bin/sh
# the kv4 tests one process each, serially, inside one hold (the parallel run's stall is
# environmental: item 725); rc 0 only if every test passed
B=${BIN:-$HOME/factory/item727-bin}; E=evidence/item727/3060
names=$($B/nous_lib_all kv4 --list 2>/dev/null | grep -E ': test$' | sed 's/: test$//')
rc=0
for n in $names; do
  f=$(echo "$n" | tr ': ' '__')
  out=$($B/nous_lib_all --exact "$n" --test-threads 1 2>&1); r=$?
  echo "$out" | grep -E "^test |test result|panicked" > $E/kv4-$f.out
  echo "rc=$r" >> $E/kv4-$f.out
  echo "$(date -u +%FT%TZ) $n rc=$r: $(echo "$out" | grep "test result")"
  [ $r -eq 0 ] || rc=$r
done
exit $rc
K
chmod +x $E/kv4-per-test.sh
{ echo "$H"; timeout 7200 $L kv4-per-test $E/kv4-per-test.sh; echo "rc=$?"; } > $E/kv4-per-test.out 2>&1
echo 3060-DONE >> $E/kv4-per-test.out
