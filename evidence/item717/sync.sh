#!/usr/bin/env bash
# item 717: push the worktree to the 3060 box clone (no .git, no target) and run a command there.
# The host is `ITEM717_BOX` (`user@host`, the owner key in the GCR agent socket `SSH_AUTH_SOCK`).
# Usage: ITEM717_BOX=user@host sync.sh '<command>'   (runs inside ~/factory/item717-pq2-coopmat with env.sh sourced)
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
: "${ITEM717_BOX:?set ITEM717_BOX=user@host (the 3060 box)}"
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item717/tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM717_BOX":factory/item717-pq2-coopmat/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM717_BOX" \
  "cd ~/factory/item717-pq2-coopmat && . ./env.sh && df -m / | tail -1 && $*"
