#!/usr/bin/env bash
# item 720: the extraction and the gate on the MERGED tree (origin/main's IQ2/IQ1 carriers merged
# into the item 720 branch). Order: the extraction regenerated and checked and the extracted
# module built in Lean (CPU, while the lease gap runs), their outputs removed to keep the disk
# over its floor; then the contributor gate (its test steps under the item lease). One heavy job
# at a time on the box. Log: ~/item720-merged2.log. Launched in the background through sync.sh.
set -u
export AENEAS_HOME=$HOME/.cache/apeiron/aeneas-home
export PATH=$HOME/.elan/bin:$PATH
export ITEM720_DATA=$HOME/item720-data
cd ~/factory/item720-perrow || exit 1
LOG=$HOME/item720-merged2.log
REGEN_T=$(printf '%d' 0xbb8)
CHECK_T=$(printf '%d' 0x5dc)
PATCH_T=$(printf '%d' 0x384)
LAKE_T=$(printf '%d' 0xbb8)
{
  echo "start $(date -u +%FT%TZ)"
  df -m / | tail -1
  echo "== regen $(date -u +%FT%TZ)"
  timeout "$REGEN_T" bash proof/regen.sh
  echo "regen rc=$? $(date -u +%FT%TZ)"
  find proof -type f -newer "$LOG" -not -path "*/.lake/*" | head -20
  timeout "$CHECK_T" bash proof/regen.sh --check 2>&1 | grep -E "extraction is fresh|FAIL|differ" | tail -5
  echo "check rc=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
  echo "== backend patches $(date -u +%FT%TZ)"
  timeout "$PATCH_T" bash proof/model-patches.sh
  echo "patches rc=$? $(date -u +%FT%TZ)"
  P=$HOME/factory/apeiron-toolchain/proof/corpus/.lake/packages
  for d in "$P"/*; do
    n=$(basename "$d")
    [ -e "target/aeneas-model/lean/.lake/packages/$n" ] || ln -s "$d" "target/aeneas-model/lean/.lake/packages/$n"
  done
  echo "== lake build ApeironWord $(date -u +%FT%TZ)"
  ( cd proof && LEAN_NUM_THREADS=4 timeout "$LAKE_T" lake build ApeironWord ) 2>&1 | grep -E "^✔|^✖|error|Built ApeironWord" | tail -8
  echo "lake rc=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
  # the build outputs are reproducible; the lines above are the receipt; the disk floor is the rule
  for d in proof/.lake/build target/aeneas-model/lean/.lake/build target/apeiron-extract target/aeneas-sysroot; do
    [ -d "$d" ] || continue
    find "$d" -mindepth 1 -delete && rmdir "$d" && echo "removed $d"
  done
  df -m / | tail -1
  echo "== gate $(date -u +%FT%TZ)"
} > "$LOG" 2>&1
bash evidence/item720/gates-3060.sh >> "$LOG" 2>&1
echo "end $(date -u +%FT%TZ)" >> "$LOG"
