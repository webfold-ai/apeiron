#!/usr/bin/env bash
# item 720 (the Decoration-42 round): push the worktree to the 3090 Ti host clone (no .git, no
# target) and run a command there. The host is `ITEM720_TI` (`login@host`, the owner key in the
# GCR agent socket SSH_AUTH_SOCK). The clone is ~/item720-dec42; the head's sha goes to .head
# there. Usage: ITEM720_TI=login@host sync-3090.sh '<command>'
set -u
here=$(cd "$(dirname "$0")/../../.." && pwd)
: "${ITEM720_TI:?set ITEM720_TI=login@host (the 3090 Ti host)}"
head=$(git -C "$here" rev-parse HEAD)
dirty=$(git -C "$here" status --porcelain -- . ":!evidence" | grep -c .)  # evidence drafts do not make the code dirty
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item720/dec42/tmp/' --exclude '.tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM720_TI":item720-dec42/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM720_TI" \
  "cd ~/item720-dec42 && echo '$head$( [ "$dirty" -gt 0 ] && echo -dirty )' > .head && . ./evidence/item720/dec42/env-3090.sh && free -m | head -2 && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader && df -m / | tail -1 && $*"
