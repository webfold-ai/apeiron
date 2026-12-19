#!/usr/bin/env bash
ls -1 /home/user/results/paired/ 2>/dev/null | head
for d in /home/user/results/paired/*/; do echo "-- $d"; ls -1 "$d" 2>/dev/null | head -3; done
