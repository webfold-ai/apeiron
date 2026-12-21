#!/usr/bin/env bash
# item 720 (the Decoration-42 round): push the worktree to the 3060 box clone (no .git, no target)
# and run a command there. The host is `ITEM720_BOX` (`login@host`, the owner key in the GCR agent
# socket SSH_AUTH_SOCK). The clone is ~/factory/item720-dec42; the head's sha goes to .head there
# (the clone has no .git; `-dirty` when any non-evidence file differs from the head). Usage: ITEM720_BOX=login@host sync.sh '<command>'
set -u
here=$(cd "$(dirname "$0")/../../.." && pwd)
: "${ITEM720_BOX:?set ITEM720_BOX=login@host (the 3060 box)}"
head=$(git -C "$here" rev-parse HEAD)
dirty=$(git -C "$here" status --porcelain -- . ":!evidence" | grep -c .)  # evidence drafts do not make the code dirty
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item720/dec42/tmp/' --exclude '.tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM720_BOX":factory/item720-dec42/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM720_BOX" \
  "cd ~/factory/item720-dec42 && echo '$head$( [ "$dirty" -gt 0 ] && echo -dirty )' > .head && . ./evidence/item720/dec42/env.sh && df -m / | tail -1 && $*"
