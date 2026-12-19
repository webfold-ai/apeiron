#!/usr/bin/env bash
HOME_ROOT=${HOME_ROOT:-$HOME}
set -uo pipefail
cargo build --release --example engine_profile 2>&1 | tail -2
BIN=$(find $HOME_ROOT/factory/.target $HOME_ROOT/factory/apeiron/target -name engine_profile -type f 2>/dev/null | head -1)
echo "binary: $BIN"
"$BIN" --model $HOME_ROOT/models/q05b-q8_0.gguf --ids $HOME_ROOT/models/q05b.ids \
  --pp 512 --tg 64 --reps 3 --label new-engine --out $HOME_ROOT/results/paired/new-engine 2>&1 | tail -4
echo "===== OLD ====="; sed -n '/^| metric/,/^$/p' $HOME_ROOT/results/paired/old-engine/*.md | head -9
echo "===== NEW ====="; sed -n '/^| metric/,/^$/p' $HOME_ROOT/results/paired/new-engine/*.md | head -9
