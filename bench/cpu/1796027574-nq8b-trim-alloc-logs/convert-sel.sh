#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
set -euo pipefail
cd $HOME_ROOT/Workspace/apeiron
D=bench/cpu/1796027574-nq8b-trim-alloc-logs
{
  echo "== selective trim, full rank on layers 31-35, 64 elsewhere $(date -u)"
  sha256sum tools/nq_convert.py $HOME_ROOT/models/arelath/nq8b-nq/qwen3-8b-nanoquant.gguf \
    "$D/trim-map.txt"
  /usr/bin/time -f "wall %e s maxrss %M KB" python3 tools/nq_convert.py \
    --source $HOME_ROOT/models/arelath/nq8b-nq/qwen3-8b-nanoquant.gguf \
    --out-dir $HOME_ROOT/models/arelath/nq8b-v4-sel \
    --share-qkv --trim-rank 64 --trim-map "$D/trim-map.txt"
  sha256sum $HOME_ROOT/models/arelath/nq8b-v4-sel/model.nqp \
    $HOME_ROOT/models/arelath/nq8b-v4-sel/skeleton.gguf
} > "$D/convert-sel.out" 2>&1
