#!/bin/sh
# Invoke inside a finite one-core/RSS/disk gate; never builds the unrelated engine/GPU package.
set -eu
cargo fmt -p apeiron-spinor -- --check
cargo clippy --locked -j1 -p apeiron-spinor --all-targets -- -D warnings
cargo test --locked -j1 -p apeiron-spinor --test spinor -- --nocapture
