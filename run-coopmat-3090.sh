#!/bin/bash
set -u
. "$HOME/.cargo/env"
cd "$HOME/item676-iq4xs" || exit 1
touch nous/tests/gpu_coopmat_gemm.rs
exec 9>"$HOME/item676-iq4xs-gpu/gpu.lock"
flock -w 900 9 || { echo LEASE_REFUSED; exit 3; }
IQ4_XS_RAW="$HOME/item676-iq4xs-gpu/iq4xs-row.raw" \
CARGO_TARGET_DIR="$PWD/target" \
timeout 1700 cargo test --release -p nous --features gpu --locked --test gpu_coopmat_gemm coopmat_gemm_iq4_xs -- --nocapture 9>&-
rc=$?
flock -u 9
exit $rc
