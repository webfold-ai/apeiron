#!/usr/bin/env bash
# item 723: push the worktree to the 3090 Ti host clone and run a command there.
# The host is `ITEM723_TI` (`user@host`, the owner key in the GCR agent socket `SSH_AUTH_SOCK`).
# Usage: ITEM723_TI=user@host sync-3090.sh '<command>'   (runs inside ~/item723-apeiron with env-3090.sh sourced)
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
: "${ITEM723_TI:?set ITEM723_TI=user@host (the 3090 Ti host)}"
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item723/tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM723_TI":item723-apeiron/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM723_TI" \
  "cd ~/item723-apeiron && . ./evidence/item723/env-3090.sh && free -m | head -2 && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader && $*"
