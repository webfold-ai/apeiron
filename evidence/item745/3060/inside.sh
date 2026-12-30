#!/bin/sh
# Every device run of item 745 inside ONE lease hold: the chain pin's DP4A device leg on the UD
# head group, the gpu lib suite (serial), the kv4 tests one process each. Run by run-3060.sh
# through tools/item727-lease-run.sh; fd 9 of the bench lock is closed for this script.
set -u
E=${E:-$HOME/factory/item745-upload-rows/evidence/item745/3060}
B=${BIN:-$HOME/factory/item745-upload-rows/run/bin}
: "${Q8_0_UD:?}"
echo "== device leg: the Q8_0 UD head group through the DP4A decode kernel and the scalar GEMV"
Q8_0_GGUF=$Q8_0_UD $B/q8_0_chain_pin --ignored --nocapture --test-threads 1 q8_0_dp4a_row_against_the_cpu_carrier
echo "device-leg rc=$?"
echo "== gpu lib suite, serial"
$B/nous_lib_all gpu:: --test-threads 1
echo "gpulib rc=$?"
echo "== kv4 tests, one process each"
E=$E BIN=$B $E/kv4-per-test.sh
echo "kv4 rc=$?"
