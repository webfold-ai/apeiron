#!/bin/bash
# The item 727 contributor gate on the box: CPU only (a nonexistent ICD), -j 4, every step timed
# out. The kv4 per-test holds and the gpu lib suite are device runs: evidence/item727/3060/.
#
# The target dir is shared with the other lanes, and two trees building the same package with the
# same features write the same artifacts: a concurrent lane's build can replace this tree's
# `nous` rmeta/rlib/test binary between compile and link, or make cargo consider this tree's
# fresh (and run the other tree's test binary). Every cargo step therefore re-touches the changed
# sources, must show `nous` being checked/compiled in its own output, and is retried otherwise;
# the test steps run the binaries copied out of the target dir after a build that showed them.
cd "$(dirname "$0")/../../.."
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HOME/factory/.target/apeiron-shared}
export VK_ICD_FILENAMES=/nonexistent VK_DRIVER_FILES=/nonexistent
E=evidence/item727/gate
B=${BIN:-$HOME/factory/item727-bin}
mkdir -p $E
L=$E/contributor-gate-box.log
# $1 = label, $2 = the cargo command (word-split), $3 = the pattern that proves nous was built
step() {
  for try in 1 2 3 4 5 6; do
    touch nous/src/lib.rs nous/src/gpu/decode/pack.rs nous/src/gpu/decode/state.rs
    out=$(timeout 3000 $2 2>&1); rc=$?
    if [ $rc -eq 0 ] && echo "$out" | grep -qE "$3"; then
      echo "$out" | grep -vE "^\s+(Compiling|Checking)|^warning: unused|invalid feature .gpu. in required-features" | head -20
      echo "rc=$rc (try $try: $(echo "$out" | grep -oE "$3" | head -1))"
      return 0
    fi
    echo "try $try: rc=$rc $(echo "$out" | grep -E '^error' | head -2 | tr '\n' ' ') $(echo "$out" | grep -cE "$3") nous lines; another lane's build in the shared target dir — retrying in 120 s"
    sleep 120
  done
  echo "rc=FAIL after 6 tries"; return 1
}
{
echo "head $(git log --oneline -1 2>/dev/null || echo uncommitted) $(date -u +%FT%TZ) host: the box (8 threads), toolchain: $(cargo --version), $(rustc --version), clippy $(cargo clippy --version 2>/dev/null | cut -d' ' -f2), no Vulkan device in this run (VK_ICD_FILENAMES nonexistent)"
df -m / | tail -1
echo "== fmt"; timeout 600 cargo fmt --all -- --check; echo "rc=$?"
echo "== clippy (workspace, all features, all targets, -D warnings, -j 4)"
step clippy "cargo clippy --workspace --all-features --all-targets --locked -j 4 -- -D warnings" "(Checking|Compiling) nous "
echo "== check (workspace, all features, -j 4)"
step check "cargo check --workspace --all-features --locked -j 4" "(Checking|Compiling) nous "
echo "== build the lib test binary (all features) and the chain-pin binary, copied out of the target dir"
step libbuild "cargo test --release --locked -j 4 -p nous --all-features --lib --no-run" "(Compiling) nous "
bin=$(timeout 600 cargo test --release --locked -j 4 -p nous --all-features --lib --no-run 2>&1 | sed -n 's/.*Executable unittests src\/lib.rs (\(.*\))/\1/p')
cp "$bin" $B/nous_lib_all && echo "nous_lib_all <- $bin: $($B/nous_lib_all --list 2>/dev/null | grep -c ': test$') tests, q8_0_pack_tests $($B/nous_lib_all q8_0_pack_tests --list 2>/dev/null | grep -c ': test$')"
step pinbuild "cargo test --release --locked -j 4 -p nous --features gpu,expand-count --test q8_0_chain_pin --no-run" "(Compiling) nous "
bin=$(timeout 600 cargo test --release --locked -j 4 -p nous --features gpu,expand-count --test q8_0_chain_pin --no-run 2>&1 | sed -n 's/.*Executable tests\/q8_0_chain_pin.rs (\(.*\))/\1/p')
cp "$bin" $B/q8_0_chain_pin && echo "q8_0_chain_pin <- $bin"
echo "== nous lib (all features): the loader tests"
timeout 1200 $B/nous_lib_all engine::loader::tests 2>&1 | grep -E "^test |test result|panicked|FAILED" ; echo "rc=${PIPESTATUS[0]}"
echo "== nous lib (all features): the new unit tests"
timeout 1200 $B/nous_lib_all q8_0_pack_tests all_q8_0 2>&1 | grep -E "^test |test result|panicked|FAILED" ; echo "rc=${PIPESTATUS[0]}"
echo "== check-claims / book-check (python3, on the box tree)"
timeout 600 python3 tools/check-claims.py 2>&1 | tail -2; echo "rc=${PIPESTATUS[0]}"
timeout 600 python3 tools/book-check.py 2>&1 | tail -2; echo "rc=${PIPESTATUS[0]}"
df -m / | tail -1
} > $L 2>&1
echo GATE-DONE >> $L
