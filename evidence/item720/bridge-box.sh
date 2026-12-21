#!/usr/bin/env bash
# item 720: the Lean bridge on the box (the maintainer gate, step 4 of proof/README.md): the corpus
# built against the packages of the apeiron-toolchain clone (symlinked, the same Mathlib rev as the
# manifest) and the ApeironWord built above; a disk guard stops it below 8,500 MB free (this lane
# kills only the process group it started). Log: ~/item720-bridge.log.
set -u
export PATH=$HOME/.elan/bin:$PATH
cd ~/factory/item720-perrow/proof/corpus || exit 1
mkdir -p .lake
if [ ! -e .lake/packages ]; then
  ln -sfn "$HOME/factory/item720-perrow/target/aeneas-model/lean/.lake/packages" .lake/packages
fi
LOG=$HOME/item720-bridge.log
{
  echo "start $(date -u +%FT%TZ)"
  df -m / | tail -1
  setsid bash -c 'LEAN_NUM_THREADS=4 exec timeout 2700 lake build' &
  BG=$!
  sleep 5
  PG=$(ps -o pgid= -p "$BG" 2>/dev/null | tr -d ' ')
  echo "pgid $PG"
  while kill -0 "$BG" 2>/dev/null; do
    free=$(df -m / | tail -1 | awk '{print $4}')
    if [ "$free" -lt 8500 ]; then
      echo "disk guard: ${free} MB free at $(date -u +%FT%TZ); stopping the build"
      kill -TERM -- "-$PG" 2>/dev/null; sleep 5; kill -KILL -- "-$PG" 2>/dev/null
      break
    fi
    sleep 60
  done
  wait "$BG"
  echo "lake rc=$? $(date -u +%FT%TZ)"
  df -m / | tail -1
  echo "end $(date -u +%FT%TZ)"
} > "$LOG" 2>&1
