#!/usr/bin/env bash
# item 720: regenerate the committed extraction after the gate ends (one heavy job at a time on
# the box), then prove it fresh with --check. The pinned Aeneas/Charon on the box is the one
# proof/bootstrap.sh installed for another lane (~/.cache/apeiron/aeneas-home, bootstrap --check
# OK); Charon's miri sysroot is built on first use under target/aeneas-sysroot. The log is
# ~/item720-regen.log. Launched in the background through sync.sh.
set -u
export AENEAS_HOME=$HOME/.cache/apeiron/aeneas-home
cd ~/factory/item720-perrow
LOG=$HOME/item720-regen.log
{
  echo "start $(date -u +%FT%TZ)"
  while pgrep -f "gate-after-run.sh" > /dev/null; do sleep 30; done
  echo "gate ended $(date -u +%FT%TZ): $(tail -1 "$HOME/item720-3060-gate.log")"
  df -m / | tail -1
} > "$LOG"
{
  echo "== regen $(date -u +%FT%TZ)"
  timeout 3000 bash proof/regen.sh
  echo "regen rc=$? $(date -u +%FT%TZ)"
  find proof -newer "$LOG" -type f | head -20
  echo "== check $(date -u +%FT%TZ)"
  timeout 1500 bash proof/regen.sh --check
  echo "check rc=$? $(date -u +%FT%TZ)"
  df -m / | tail -1
} >> "$LOG" 2>&1
echo "end $(date -u +%FT%TZ)" >> "$LOG"
