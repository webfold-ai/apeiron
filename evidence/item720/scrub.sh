#!/usr/bin/env bash
# item 720: the evidence files carry no home path, no host name and no box mount path (the item
# 717 lesson): every home directory reads $HOME, the 3090 Ti host reads $HOST, the box reads $BOX
# and the artifact's mount reads $CHECKPOINT. Applied to the captured .txt files before they are committed; the
# exposure scan below then finds none. Usage: scrub.sh   (from anywhere)
set -u
cd "$(dirname "$0")/../.." || exit 1
E=evidence/item720
ART_RE='s#/mnt/item523-checkpoint/data/verified-item523/bonsai-2.5-27b#$CHECKPOINT#g'  # the chain's artifact directory [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23]
for f in $(find $E -name '*.txt' -o -name '*.log' -o -name '*.md' | grep -v "exposure.txt"); do
  sed -i -E \
    -e 's#/home/[A-Za-z0-9_.-]+#$HOME#g' \
    -e 's#twn-desktop-liam#$HOST#g' \
    -e 's#nervous-system-twn#$BOX#g' \
    -e 's#ctown-admin#$BOX_LOGIN#g' \
    -e 's#\bliam\b#$HOST_LOGIN#g' \
    -e "$ART_RE" \
    -e 's#/mnt/[A-Za-z0-9_./-]+#$MOUNT#g' \
    "$f"
done
# the exposure scan: addresses, host names, logins, paths and guest ids in the evidence and the diff
{
  echo "exposure scan $(date -u +%FT%TZ)"
  for f in $(find $E -type f | sort) $(git diff --name-only HEAD | sort) $(git ls-files --others --exclude-standard | sort); do
    [ -f "$f" ] || continue
    case "$f" in *.spv | *.bin | *.comp | *.spvasm | $E/scrub.sh | $E/exposure.txt | $E/run-test.sh | $E/gates-3060.sh | $E/run-3060-all.sh | $E/capture-box.sh) continue ;; esac
    grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|twn-desktop|nervous-system|liam@|ctown-admin|clay@|/home/[a-z]|/mnt/|/Users/|orca_session_id:|ctx_[0-9a-f]{12}|task_[0-9a-f]{12}' "$f" | sed "s#^#$f:#"
  done
  echo "scan end"
} | grep -v "^$E/exposure.txt:" > "$E/exposure.txt.tmp"
mv "$E/exposure.txt.tmp" "$E/exposure.txt"
if grep -qvE '^(exposure scan .*|scan end)$' "$E/exposure.txt"; then
  cat "$E/exposure.txt" >&2
  echo "EXPOSURE: hits above" >&2
  exit 1
fi
echo "exposure 0"
