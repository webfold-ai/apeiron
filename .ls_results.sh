#!/usr/bin/env bash
HOME_ROOT=${HOME_ROOT:-$HOME}
ls -1 $HOME_ROOT/results/paired/ 2>/dev/null | head
for d in $HOME_ROOT/results/paired/*/; do echo "-- $d"; ls -1 "$d" 2>/dev/null | head -3; done
