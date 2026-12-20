#!/usr/bin/env bash
# item 720: push the worktree to the 3060 box clone (no .git, no target) and run a command there.
# The host is `ITEM720_BOX` (`user@host`, the owner key in the GCR agent socket `SSH_AUTH_SOCK`).
# Usage: ITEM720_BOX=user@host sync.sh '<command>'   (runs inside ~/factory/item720-perrow with env.sh sourced)
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
: "${ITEM720_BOX:?set ITEM720_BOX=user@host (the 3060 box)}"
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item720/tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM720_BOX":factory/item720-perrow/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM720_BOX" \
  "cd ~/factory/item720-perrow && . ./evidence/item720/env.sh && df -m / | tail -1 && $*"
