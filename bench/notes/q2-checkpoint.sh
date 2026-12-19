#!/bin/bash
# Runs on the L4 (not the laptop): pushes the campaign product and logs to GCS through the 12 h
# signed PUT URLs that bench/notes/q2-sign-urls.sh installs as ~/q2-urls.sh. Re-sources the URL
# file each round so a refresh takes effect; the instance service account has no storage scope.
# Pushes the campaign's pack, preflight pack, cache/dump tar, stage log and base hash to GCS
# through 12 h signed PUT URLs, re-sourced each round so a refreshed URL file takes effect.
set -u
OUT="$HOME/q2-checkpoint.out"
say() { echo "$(date -u +%H:%M:%S) $*" >> "$OUT"; }
put() { curl -sS -o /dev/null -w "%{http_code}" -X PUT --upload-file "$1" "$2"; }
. "$HOME/q2-urls.sh"
say "start"
if [ ! -s "$HOME/nq-q2/cache-dump.tar.gz" ]; then
  tar -czf "$HOME/nq-q2/cache-dump.tar.gz" -C "$HOME/nq-q2" cache dump
  say "cache-dump $(put "$HOME/nq-q2/cache-dump.tar.gz" "$CACHE_TAR_URL")"
fi
if [ ! -s "$HOME/nq-q2/base.sha256" ]; then
  ( sha256sum "$HOME/nq-q2/calib.s128.kld" > "$HOME/nq-q2/base.sha256" 2>/dev/null
    . "$HOME/q2-urls.sh"
    say "base $(put "$HOME/nq-q2/base.sha256" "$BASE_URL")" ) &
fi
while :; do
  . "$HOME/q2-urls.sh"
  say "log $(put "$HOME/q2-stages.log" "$LOG_URL")"
  for pair in "pack-l0.nqp:$L0_URL" "pack.nqp:$PACK_URL"; do
    f=${pair%%:*}; u=${pair#*:}
    p="$HOME/nq-q2/loop/nq-100/$f"
    if [ -s "$p" ]; then
      a=$(stat -c%s "$p"); sleep 30; b=$(stat -c%s "$p")
      if [ "$a" = "$b" ]; then say "$f $(put "$p" "$u") $b B"; fi
    fi
  done
  sleep 300
done
