#!/usr/bin/env bash
# Run the semi-join verification stack with the fixed seeds.
#
# Every stage prints its own line and the script exits non-zero if a stage that
# was asked for failed. A stage whose tool is absent is reported as
# NOT EXECUTED with the reason; it is never counted as a pass.
#
#   PROPTEST_RNG_SEED   proptest seed (default 41073)
#   PROPTEST_CASES      proptest cases per property (default 1024)
#   HASHTRINITY_POOL_WIDTH  hashtrinity pool width (default 4)
#   CARGO_TARGET_DIR    build directory
#   HEGEL_PYTHON        the interpreter that carries the hegeltest module
#   HEGEL_CASES         Hegel cases (default 2000)
#   BOMBADIL_TIME_LIMIT Bombadil time limit (default 8s)
#   MUTATION_WORK       scratch directory for the mutation controls
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
export PROPTEST_RNG_SEED=${PROPTEST_RNG_SEED:-41073}
export PROPTEST_CASES=${PROPTEST_CASES:-1024}
export HASHTRINITY_POOL_WIDTH=${HASHTRINITY_POOL_WIDTH:-4}
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2}
export CARGO_INCREMENTAL=0
export MALLOC_ARENA_MAX=2
export RUST_TEST_THREADS=${RUST_TEST_THREADS:-1}
rc=0
say() { printf '%s\n' "$*"; }
stage() { printf '\n=== %s ===\n' "$*"; }
fail() { printf 'FAIL %s\n' "$*"; rc=1; }
notrun() { printf 'NOT EXECUTED %s\n' "$*"; }

stage "Rust: differential, property and replay tests (seed $PROPTEST_RNG_SEED, $PROPTEST_CASES cases)"
if cargo test --locked -j"${CARGO_BUILD_JOBS}" --manifest-path "$here/Cargo.toml"; then
    say "PASS rust-tests"
else
    fail "rust-tests"
fi

stage "Rust: the committed replay trace"
if cargo test --locked -j"${CARGO_BUILD_JOBS}" --manifest-path "$here/Cargo.toml" --test replay; then
    say "PASS replay-trace"
else
    fail "replay-trace"
fi

stage "Rust: driver build and one replay line"
if cargo build --locked -j"${CARGO_BUILD_JOBS}" --manifest-path "$here/Cargo.toml"; then
    driver="${CARGO_TARGET_DIR:-$root/target}/debug/apeiron-join-check"
    if [[ -x $driver ]]; then
        got=$(printf '0 0 64 18446744073709551615 | 0 0 1 64\n' | "$driver")
        if [[ $got == 3 ]]; then
            say "PASS driver-replay ($got hits)"
        else
            fail "driver-replay: expected 3 hits, got '$got'"
        fi
    else
        fail "driver-replay: no driver at $driver"
    fi
else
    fail "driver-build"
fi

stage "Hegel: differential against a Python set oracle and a Python counter"
hegel_python=${HEGEL_PYTHON:-python3}
if "$hegel_python" -c 'import hegel' >/dev/null 2>&1; then
    if "$hegel_python" "$here/hegel_join.py" "$driver"; then
        say "PASS hegel"
    else
        fail "hegel"
    fi
else
    notrun "hegel: the hegeltest module is not installed (pip install hegeltest==0.6.3)"
fi

stage "Everystate: the bounded specification"
if command -v everystate >/dev/null 2>&1; then
    if everystate -workers 1 "$here/SemiJoin.tla"; then
        say "PASS everystate"
    else
        fail "everystate"
    fi
else
    notrun "everystate: the binary is not on PATH (npm install everystate@0.4.14)"
fi

stage "Everystate: the negative controls (each must be rejected)"
if command -v everystate >/dev/null 2>&1; then
    for control in endpoint-only run-first-only bits-bound; do
        if (cd "$here" && sh negative.sh "$control"); then
            say "PASS negative-$control"
        else
            fail "negative-$control"
        fi
    done
else
    notrun "the negative controls: the binary is not on PATH"
fi

stage "Bombadil: the terminal exploration"
if command -v bombadil >/dev/null 2>&1; then
    if bombadil terminal test --time-limit "${BOMBADIL_TIME_LIMIT:-8s}" --exit-on-violation \
        --specification "$here/terminal.ts" -- "$driver" --terminal; then
        say "PASS bombadil"
    else
        fail "bombadil"
    fi
    if bombadil terminal test --time-limit 2s --exit-on-violation --specification "$here/terminal.ts" \
        -- sh -c 'printf "OK step=1 keys=1 probes=0 hits=1 members=1\n"; sleep 1'; then
        fail "bombadil-negative: the impossible display was not rejected"
    else
        say "PASS bombadil-negative"
    fi
else
    notrun "bombadil: the binary is not on PATH (npm install @antithesishq/bombadil@0.9.0)"
fi

stage "Mutation controls: each mutation of the production source must turn the suite red"
if bash "$here/mutation.sh"; then
    say "PASS mutation-controls"
else
    fail "mutation-controls"
fi

printf '\n=== summary ===\n'
if [[ $rc == 0 ]]; then say "all requested stages passed"; else say "at least one stage failed"; fi
exit $rc
