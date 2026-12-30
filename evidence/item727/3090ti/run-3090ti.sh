#!/bin/sh
# The item 727 holds on the RTX 3090 Ti host: the chain-pin device leg on the GSQ-RCO shard through
# tools/item727-lease-run.sh. Until 2026-12-20T22:44Z a per-item lock with no gap (the item 719
# protocol; device-gsq.out); from the owner rule of that hour the host's ONE shared lease
# /home/user/gpu.lock with the 900 s gap after the latest release across every lease log on the
# host (device-gsq-shared-lease.out). No 27B load here, so the 12,000 MiB gate is not crossed; the
# reading is recorded anyway. The binary is built beforehand, outside the hold.
#   Q8_0_GSQ   the shard-1 path       BIN  the copied test binary       CARGO_TARGET_DIR  a target dir
cd "$(dirname "$0")/../../.."
E=evidence/item727/3090ti
B=${BIN:-$HOME/item727-bin}
: "${Q8_0_GSQ:?}"
GSQS=d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11
mkdir -p $E
H="head $(git log --oneline -1 2>/dev/null || echo uncommitted) $(date -u +%FT%TZ) host: the 3090 Ti host, device asserted RTX 3090 Ti (APEIRON_EXPECT_DEVICE), binary $(sha256sum $B/q8_0_chain_pin | cut -c1-16)"
OUT=${OUT:-device-gsq-shared-lease.out}
export APEIRON_EXPECT_DEVICE="RTX 3090 Ti" ITEM727_LOCK=/home/user/gpu.lock ITEM727_GAP=900 ITEM727_LOG=$PWD/$E/lease.log ITEM727_LOGS="$HOME/factory/*/evidence/*/3090ti/lease.log $HOME/factory/*/evidence/*/lease.log $HOME/*lease*.log $PWD/$E/lease.log" ITEM727_RUN_TIMEOUT=1800
{ echo "$H"; echo "lease: /home/user/gpu.lock, flock -w 900, the binary with fd 9 closed, the 900 s gap after the latest release across $ITEM727_LOGS; no 27B load in this hold (the 12,000 MiB gate is for those), the reading anyway:"; free -m | head -2; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; Q8_0_GGUF=$Q8_0_GSQ Q8_0_GGUF_SHA256=$GSQS timeout 7200 ./tools/item727-lease-run.sh device-leg-gsq $B/q8_0_chain_pin --ignored --nocapture --test-threads 1 q8_0_dp4a_row_against_the_cpu_carrier; echo "rc=$?"; } > $E/$OUT 2>&1
echo 3090TI-DONE >> $E/$OUT
