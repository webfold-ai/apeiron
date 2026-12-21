#!/bin/sh
# The errata round's device runs inside ONE hold: the device leg through head_chart itself, then
# the kv4 tests one process each. Run by the lease script; fd 9 of the bench lock is closed here.
set -u
E=evidence/item745/3060
B=run/bin
: "${Q8_0_UD:?}"
echo "== device leg through head_chart (the first 512 rows of the UD Q8_0 LM head)"
Q8_0_GGUF=$Q8_0_UD $B/q8_0_chain_pin --ignored --nocapture --test-threads 1 the_head_chart_q8_0_dp4a_row_against_the_cpu_carrier
echo "head-chart rc=$?"
echo "== kv4 tests, one process each"
BIN=$PWD/$B E=$PWD/$E sh $E/kv4-per-test.sh
echo "kv4 rc=$?"
