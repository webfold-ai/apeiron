#!/usr/bin/env bash
# item 723: one device test binary on the 3060 box under the gapped lease, retried while the device
# is taken by another lane: the lease keeps the 900 s gap after the last release on the device (any
# lane), waits out a foreign holder (flock -w 1800) and refuses a busy GPU; a refused or timed-out
# lease (rc 75/78) is retried after a pause, so one hold eventually lands. One binary per hold.
# Launched in the background through sync.sh. Usage: ITEM723_FILTER=... nohup run-3060.sh <test> <features> <name> &
set -u
TEST=${1:?test}; FEATURES=${2:-gpu}; NAME=${3:-$TEST}
export ITEM720_DATA=$HOME/item720-data
tries=0
while :; do
  tries=$((tries + 1))
  bash evidence/item723/run-test.sh 3060 "$TEST" "$FEATURES" "$NAME"
  rc=$?
  echo "attempt $tries rc=$rc $(date -u +%FT%TZ)" >> "evidence/item723/3060/$NAME.log"
  case "$rc" in
    0) exit 0 ;;
    75 | 78) echo "lease not taken (rc=$rc): pausing 300s" >> "evidence/item723/3060/$NAME.log"; sleep 300 ;;
    *) exit "$rc" ;;
  esac
done
