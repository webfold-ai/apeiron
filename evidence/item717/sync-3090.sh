#!/usr/bin/env bash
# item 717: push the worktree to the 3090 Ti host clone and run a command there.
# The host is `ITEM717_TI` (`user@host`, the owner key in the GCR agent socket `SSH_AUTH_SOCK`).
# Usage: ITEM717_TI=user@host sync-3090.sh '<command>'   (runs inside ~/item717-apeiron with env-3090.sh sourced)
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
: "${ITEM717_TI:?set ITEM717_TI=user@host (the 3090 Ti host)}"
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item717/tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM717_TI":item717-apeiron/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM717_TI" \
  "cd ~/item717-apeiron && . ./evidence/item717/env-3090.sh && free -m | head -2 && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader && $*"
