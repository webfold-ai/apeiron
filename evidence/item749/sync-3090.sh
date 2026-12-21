#!/usr/bin/env bash
# item 749: push the worktree to the 3090 Ti host clone and run a command there.
# The host is `ITEM749_TI` (`user@host`, the owner key in the GCR agent socket `SSH_AUTH_SOCK`).
# Usage: ITEM749_TI=user@host sync-3090.sh '<command>'   (runs inside ~/item749-apeiron)
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
: "${ITEM749_TI:?set ITEM749_TI=user@host (the 3090 Ti host)}"
rsync -az --exclude target/ --exclude .git --exclude .intent/ --exclude .claude/ --exclude node_modules/ \
  --exclude _build/ --exclude deps/ --exclude dist/ --exclude 'models/' --exclude 'evidence/item749/tmp/' \
  -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes" "$here/" "$ITEM749_TI":item749-apeiron/ || exit 1
exec ssh -o StrictHostKeyChecking=yes -o BatchMode=yes "$ITEM749_TI" \
  "cd ~/item749-apeiron && export PATH=\$HOME/.cargo/bin:\$PATH CARGO_TARGET_DIR=\$HOME/item749-target DEC_PDL=0 && free -m | head -2 && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader && $*"
