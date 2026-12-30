#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
set -euo pipefail
cd $HOME_ROOT/Workspace/apeiron
D=bench/cpu/1796027574-nq8b-trim-alloc-logs
SRC=$HOME_ROOT/models/arelath/nq8b-nq/qwen3-8b-nanoquant.gguf
R=$HOME_ROOT/models/arelath/nq8b-v4-uniform-repro

{
  echo "== reproduce the three packs from the final converter $(date -u)"
  sha256sum tools/nq_convert.py "$SRC" "$D/trim-map.txt" "$D/trim-map-early.txt"
  echo "-- sel before: $(sha256sum $HOME_ROOT/models/arelath/nq8b-v4-sel/model.nqp)"
  /usr/bin/time -f "sel wall %e s maxrss %M KB" python3 tools/nq_convert.py \
    --source "$SRC" --out-dir $HOME_ROOT/models/arelath/nq8b-v4-sel \
    --share-qkv --trim-rank 64 --trim-map "$D/trim-map.txt"
  sha256sum $HOME_ROOT/models/arelath/nq8b-v4-sel/model.nqp
  echo "-- early before: $(sha256sum $HOME_ROOT/models/arelath/nq8b-v4-early/model.nqp)"
  /usr/bin/time -f "early wall %e s maxrss %M KB" python3 tools/nq_convert.py \
    --source "$SRC" --out-dir $HOME_ROOT/models/arelath/nq8b-v4-early \
    --share-qkv --trim-rank 64 --trim-map "$D/trim-map-early.txt"
  sha256sum $HOME_ROOT/models/arelath/nq8b-v4-early/model.nqp
  rm -rf "$R"
  /usr/bin/time -f "uniform wall %e s maxrss %M KB" python3 tools/nq_convert.py \
    --source "$SRC" --out-dir "$R" --share-qkv --trim-rank 64
  sha256sum "$R/model.nqp"
  rm -rf "$R"
  echo "== done $(date -u)"
} > "$D/convert-repro.out" 2>&1
