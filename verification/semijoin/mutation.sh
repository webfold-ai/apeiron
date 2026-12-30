#!/usr/bin/env bash
# Mutation controls for the semi-join suite.
#
# Each mutation changes the real production source in a throwaway copy of the
# tree. The suite must turn red on the copy and stay green on the unmutated
# copy. A check that cannot fail carries no weight, so a green mutated copy is
# a failure of this script.
#
#   MUTATION_WORK   scratch directory (default: a fresh temporary directory)
#
# The script copies the whole tree once per mutation, so it needs about 1.5 GiB
# of scratch for eight copies plus the build directory. Point MUTATION_WORK at
# a scratch filesystem, not at a shared disk with a free-space floor.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=${MUTATION_WORK:-$(mktemp -d)}
mkdir -p "$work"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$work/target}
export PROPTEST_RNG_SEED=${PROPTEST_RNG_SEED:-41073}
export PROPTEST_CASES=${PROPTEST_CASES:-1024}
export HASHTRINITY_POOL_WIDTH=${HASHTRINITY_POOL_WIDTH:-4}
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2}
export CARGO_INCREMENTAL=0
export MALLOC_ARENA_MAX=2
export RUST_TEST_THREADS=${RUST_TEST_THREADS:-1}
mutations="run-end-off-by-one word-divisor bitmap-word-bound endpoint-only-run bitmap-bit-shift run-count-end run-first-key-only"
rc=0

copy_tree() {
    # The copy carries the production source and the verification package; the
    # build products and the git directory do not travel.
    mkdir -p "$1"
    rsync -a --delete --exclude .git --exclude target --exclude 'proof/.lake' \
        --exclude 'proof/corpus/.lake' "$root/" "$1/"
}

run_suite() {
    cargo test --locked --manifest-path "$1/verification/semijoin/Cargo.toml"
}

echo "=== green control: the unmutated copy must pass ==="
copy_tree "$work/green"
if run_suite "$work/green" >"$work/green.log" 2>&1; then
    echo "PASS green control"
else
    echo "FAIL green control (see $work/green.log)"
    rc=1
fi

for m in $mutations; do
    echo "=== $m: the mutated copy must fail ==="
    copy_tree "$work/$m"
    if ! python3 "$here/mutate.py" "$work/$m" "$m"; then
        echo "FAIL $m: the mutation did not apply"
        rc=1
        continue
    fi
    if run_suite "$work/$m" >"$work/$m.log" 2>&1; then
        echo "FAIL $m: the suite stayed green on the mutated copy"
        rc=1
    else
        failed=$(grep -c '^test .* FAILED' "$work/$m.log")
        echo "PASS $m: the suite turned red ($failed failing tests, log $work/$m.log)"
    fi
done

echo
if [[ $rc == 0 ]]; then
    echo "every mutation turned the suite red and the unmutated copy stayed green"
else
    echo "at least one mutation did not turn the suite red"
fi
exit $rc
