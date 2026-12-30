#!/usr/bin/env bash
# item 720 hot-fix: the evidence files carry no home path, no host name, no login and no box
# mount path (the item 717 lesson, the item 720 scrub): every home directory reads $HOME, the
# 3060 box reads $BOX and its login $BOX_LOGIN. Applied to the captured .txt/.log/.md files
# before they are committed; the exposure scan below then finds none. Usage: scrub.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
E=evidence/item720-hotfix
for f in $(find $E -name '*.txt' -o -name '*.log' -o -name '*.md' | grep -v "exposure.txt"); do
  sed -i -E \
    -e 's#/home/[A-Za-z0-9_.-]+#$HOME#g' \
    -e 's#nervous-system-twn#$BOX#g' \
    -e 's#ctown-admin#$BOX_LOGIN#g' \
    -e 's#\b10\.0\.63\.10\b#$BOX_ADDR#g' \
    -e 's#/mnt/[A-Za-z0-9_./-]+#$MOUNT#g' \
    "$f"
done
# the exposure scan: addresses, host names, logins, paths and session ids in the evidence and the diff
{
  echo "exposure scan $(date -u +%FT%TZ)"
  for f in $(find $E -type f | sort) $(git diff --name-only HEAD | sort) $(git ls-files --others --exclude-standard | sort); do
    [ -f "$f" ] || continue
    case "$f" in .hf/*) continue ;; esac
    case "$f" in *.spv | *.bin | *.comp | *.spvasm | *.llbc | $E/scrub.sh | $E/exposure.txt) continue ;; esac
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
