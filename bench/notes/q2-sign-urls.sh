#!/bin/bash
HOME_ROOT=${HOME_ROOT:-$HOME}
# Regenerates the 12 h signed PUT URLs the L4 campaign uses to checkpoint to GCS, and installs
# them on the host. The instance's service account has no storage scope; the URLs are signed by
# the laptop's user through the nq-sync service account. Run every 10 h while the campaign runs.
set -euo pipefail
HOST=${Q2_HOST:-nq-fit-l4.us-central1-a.infrastructure-499103}
GCLOUD=${GCLOUD:-$HOME_ROOT/.local/bin/gcloud}
SSH=${SSH:-/usr/bin/ssh}
SCP=${SCP:-/usr/bin/scp}
BUCKET=gs://sanguine-checkpoints-scribe-461316/nq/q2
OUT=${OUT:-/tmp/opencode/q2-urls.sh}
mkurl() {
  "$GCLOUD" storage sign-url "$BUCKET/$1" --duration=12h --http-verb=PUT \
    --impersonate-service-account=nq-sync@scribe-461316.iam.gserviceaccount.com \
    --region=us-central1 --format='value(signed_url)'
}
mkdir -p "$(dirname "$OUT")"
umask 077
{
  echo "PACK_URL='$(mkurl loop/nq-100/pack.nqp)'"
  echo "L0_URL='$(mkurl loop/nq-100/pack-l0.nqp)'"
  echo "LOG_URL='$(mkurl q2-stages.log)'"
  echo "CACHE_TAR_URL='$(mkurl cache-dump.tar.gz)'"
  echo "BASE_URL='$(mkurl base.sha256)'"
} > "$OUT"
"$SCP" -q "$OUT" "$HOST:q2-urls.sh"
"$SSH" "$HOST" 'chmod 600 ~/q2-urls.sh'
echo "q2-sign-urls: installed on $HOST $(date -u)"
