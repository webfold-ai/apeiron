#!/usr/bin/env bash
# item 720: the mutation proof of the decoration pin. On the host's copy of the tree: the constant
# 42 is replaced by 18 (the first commit's value, Invariant), the pin test runs and must be red;
# the tree is restored (a sync) and the test runs green. No device: the module is assembled on
# the host. Usage (through sync-3090.sh): bash evidence/item720/pin-mutation.sh > the log
set -u
cd ~/item720-apeiron || exit 1
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$HOME/item720-target
F=nous/src/gpu/nn/attn_read_exact.rs
run() {
  timeout 1200 cargo test --release --locked -p nous --features gpu --test gpu_attn_read_exact the_read_pins -- --nocapture 2>&1 \
    | grep -E "^test |test result|THE PIN|panicked|Invariant" | head -12
  echo "rc=${PIPESTATUS[0]}"
}
echo "== as synced $(date -u +%FT%TZ): $(grep -n 'DEC_NO_CONTRACTION: u32' $F)"
run
echo "== the mutation: 42 -> 18 (Invariant) $(date -u +%FT%TZ)"
sed -i 's/DEC_NO_CONTRACTION: u32 = 42/DEC_NO_CONTRACTION: u32 = 18/' "$F"
grep -n 'DEC_NO_CONTRACTION: u32' "$F"
run
echo "== restored: 18 -> 42 $(date -u +%FT%TZ)"
sed -i 's/DEC_NO_CONTRACTION: u32 = 18/DEC_NO_CONTRACTION: u32 = 42/' "$F"
grep -n 'DEC_NO_CONTRACTION: u32' "$F"
run
echo "end $(date -u +%FT%TZ)"
