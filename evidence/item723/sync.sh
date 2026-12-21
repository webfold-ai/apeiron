#!/usr/bin/env bash
# item 723: push the worktree to the 3060 box clone (no .git, no target) and run a command there.
# The host is `ITEM723_BOX` (`user@host`, the owner key in the GCR agent socket `SSH_AUTH_SOCK`).
# Usage: ITEM723_BOX=user@host sync.sh '<command>'   (runs inside ~/factory/item723-exp with env.sh sourced)
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
: "${ITEM723_BOX:?set ITEM723_BOX=user@host (the 3060 box)}"
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item723/tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM723_BOX":factory/item723-exp/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM723_BOX" \
  "cd ~/factory/item723-exp && . ./evidence/item723/env.sh && df -m / | tail -1 && $*"
