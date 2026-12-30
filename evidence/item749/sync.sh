#!/usr/bin/env bash
# item 749: push the worktree to the 3060 box clone (no .git, no target) and run a command there.
# The host is `ITEM749_BOX` (`user@host`, the owner key in the GCR agent socket `SSH_AUTH_SOCK`).
# Usage: ITEM749_BOX=user@host sync.sh '<command>'   (runs inside ~/item749-apeiron with env.sh sourced)
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
: "${ITEM749_BOX:?set ITEM749_BOX=user@host (the 3060 box)}"
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item749/tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM749_BOX":item749-apeiron/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM749_BOX" \
  "cd ~/item749-apeiron && . ./evidence/item749/env.sh && df -m / | tail -1 && $*"
