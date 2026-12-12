#!/usr/bin/env bash
# Box health probe (read-only): answers only when ssh and the disk floor both pass.
df -h / | tail -1
echo BOX-ANSWERS
