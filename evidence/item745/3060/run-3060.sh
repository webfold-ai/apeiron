#!/bin/sh
# The item 745 hold on the RTX 3060: ONE hold around every device run - the chain pin's DP4A
# device leg on the UD head group, the gpu lib suite (serial), the kv4 tests one process each -
# through tools/item727-lease-run.sh (the item 523 bench lock at the script's default path; flock
# -w 900 on fd 9, the held inode verified equal to the path's current inode, the binary run with
# fd 9 closed, 900 s after the latest release by time across every lease log on the host). The
# shared target dir races, so the binaries are COPIED beforehand, outside the hold, and only the
# copies run.
#   Q8_0_UD   the UD-Q4_K_M shard-1 path        BIN  the copied binaries
#   sh evidence/item745/3060/run-3060.sh
cd "$(dirname "$0")/../../.."
E=evidence/item745/3060
B=${BIN:-$HOME/factory/item745-upload-rows/run/bin}
: "${Q8_0_UD:?}"
L=./tools/item727-lease-run.sh
mkdir -p $E
H="head $(git log --oneline -1 2>/dev/null || echo uncommitted) $(date -u +%FT%TZ) host: the box, device RTX 3060; binaries $(sha256sum $B/q8_0_chain_pin $B/nous_lib_all 2>/dev/null | cut -c1-16 | tr '\n' ' ')"
export ITEM727_LOG=$E/lease.log
export ITEM727_LOGS="$HOME/factory/*lease*.log $HOME/factory/item*/evidence/*/3060/lease.log $E/lease.log"
export ITEM727_RUN_TIMEOUT=3600
{ echo "$H"; Q8_0_UD=$Q8_0_UD E=$E BIN=$B timeout 10800 $L all-device-runs sh $E/inside.sh; echo "rc=$?"; } > $E/hold.out 2>&1
echo 3060-DONE >> $E/hold.out
