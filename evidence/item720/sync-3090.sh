#!/usr/bin/env bash
# item 720: push the worktree to the 3090 Ti host clone and run a command there.
# The host is `ITEM720_TI` (`user@host`, the owner key in the GCR agent socket `SSH_AUTH_SOCK`).
# Usage: ITEM720_TI=user@host sync-3090.sh '<command>'   (runs inside ~/item720-apeiron with env-3090.sh sourced)
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
: "${ITEM720_TI:?set ITEM720_TI=user@host (the 3090 Ti host)}"
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item720/tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM720_TI":item720-apeiron/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM720_TI" \
  "cd ~/item720-apeiron && . ./evidence/item720/env-3090.sh && free -m | head -2 && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader && $*"
