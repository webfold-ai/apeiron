#!/usr/bin/env bash
# item 748: the evidence files carry no home path, no host name, no login and no mount path (the
# item 717 lesson): every home directory reads $HOME, each host reads its placeholder, each login
# its placeholder, the artifact's mount reads $CHECKPOINT and any other /mnt path $MOUNT. The host
# names, the logins and the mount are NOT written in this file — a scrub that names them would
# itself be an exposure, and its own scan would have to skip it — the caller passes them in the
# environment as name=PLACEHOLDER pairs, and the script refuses to run without them:
#   EXPOSED_HOSTS="desktop-host-name=HOST box-host-name=BOX"
#   EXPOSED_LOGINS="box-login=BOX_LOGIN desktop-login=HOST_LOGIN"
#   EXPOSED_CHECKPOINT=$MOUNT      (the artifact's mount on the box)
# The exposure scan below then covers EVERY file under evidence/item720 (this script included),
# every file of the diff against the pushed head and every untracked file, with the same
# variables in its pattern; a binary file is skipped by grep as a binary and listed as such.
# Usage (from anywhere): EXPOSED_HOSTS=... EXPOSED_LOGINS=... EXPOSED_CHECKPOINT=... scrub.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
E=evidence/item748
: "${EXPOSED_HOSTS:?set EXPOSED_HOSTS to the host names and their placeholders as name=PLACEHOLDER pairs separated by spaces}"
: "${EXPOSED_LOGINS:?set EXPOSED_LOGINS to the logins and their placeholders as name=PLACEHOLDER pairs separated by spaces}"
: "${EXPOSED_CHECKPOINT:?set EXPOSED_CHECKPOINT to the mount directory of the artifact on the box}"
esc() { printf '%s' "$1" | sed -e 's/[.[\*^$+?(){}|\\]/\\&/g'; }
SEDPROG=(-e 's#/home/[A-Za-z0-9_.-]+#$HOME#g' -e "s#$(esc "$EXPOSED_CHECKPOINT")#\$CHECKPOINT#g" -e 's#/mnt/[A-Za-z0-9_./-]+#$MOUNT#g')
WORDS=''   # the scan's alternatives
for pair in $EXPOSED_HOSTS $EXPOSED_LOGINS; do
  name=${pair%%=*}; ph=${pair#*=}
  [ -n "$name" ] && [ -n "$ph" ] || { echo "scrub: '$pair' is not name=PLACEHOLDER" >&2; exit 1; }
  SEDPROG+=(-e "s#\\b$(esc "$name")\\b#\$$ph#g")
  WORDS="$WORDS|$(esc "$name")"
done
# the files: every text file under the evidence tree; exposure.txt is rewritten by the scan below
for f in $(find $E -type f \( -name '*.txt' -o -name '*.log' -o -name '*.md' -o -name '*.sh' -o -name '*.py' \) | grep -v "exposure.txt"); do
  sed -i -E "${SEDPROG[@]}" "$f"
done
# the exposure scan: addresses, the host names, the logins (as names or as login@host), home paths,
# real mount paths, other users' paths and session ids — in the evidence tree, in the diff against
# the pushed head and in the untracked files: every file. The rules are written so that this
# script's own generic patterns (a bracket after /home/ or /mnt/, a bar after a colon) are not
# hits; a real path or id is.
PAT="([0-9]{1,3}\.){3}[0-9]{1,3}|${WORDS#|}|[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|/home/[a-z]|/mnt/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/|orca_session_id:[0-9a-fA-F-]{8,}|ctx_[0-9a-f]{12}|task_[0-9a-f]{12}"
# the file list is taken BEFORE the scan's own output file exists, and the output file (this
# scan's previous output, rewritten below) is not in it: it is written in a form the pattern cannot
# match, and a hit anywhere makes the script exit 1 before the output is kept.
files=$( { find $E -type f; git diff --name-only "${PUSHED_HEAD:?set PUSHED_HEAD to the base commit of the diff to scan}"; git ls-files --others --exclude-standard; } | grep -v "^$E/exposure.txt$" | sort -u)
{
  echo "exposure scan $(date -u +%FT%TZ): every file under $E except this output, the diff against ${PUSHED_HEAD:?set PUSHED_HEAD to the base commit of the diff to scan} and the untracked files; the pattern's names come from the environment (EXPOSED_HOSTS, EXPOSED_LOGINS), the mount from EXPOSED_CHECKPOINT"
  scanned=0; binaries=0
  for f in $files; do
    [ -f "$f" ] || continue
    if LC_ALL=C grep -qP '\x00' "$f" 2>/dev/null; then
      binaries=$((binaries + 1)); echo "binary (a NUL byte in it; not text): $f"
    else
      scanned=$((scanned + 1))
      grep -nE "$PAT" "$f" | sed "s#^#$f:#"
    fi
  done
  echo "files scanned as text: $scanned; binary files: $binaries"
  echo "scan end"
} > "$E/exposure.txt.tmp"
mv "$E/exposure.txt.tmp" "$E/exposure.txt"
if grep -qvE '^(exposure scan .*|binary \(a NUL byte in it; not text\): .*|files scanned as text: .*|scan end)$' "$E/exposure.txt"; then
  cat "$E/exposure.txt" >&2
  echo "EXPOSURE: hits above" >&2
  exit 1
fi
echo "exposure 0 ($(
  sed -n 's/^files scanned as text: \([0-9]*\); binary files: \([0-9]*\)$/\1 text files scanned, \2 binaries/p' "$E/exposure.txt"))"
