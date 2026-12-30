#!/usr/bin/env bash
# Contain a proof phase and all of its children. Only the dedicated GitHub
# runner creates a cgroup with sudo. The command always runs as the caller.
#
# The three limits are the phase budget. A phase that needs a different budget
# sets it in the environment, so every stage is bounded and the bound it ran
# under is recorded with it:
#
#   APEIRON_MEMORY_HIGH_BYTES     reclaim threshold   (default 6 GiB)
#   APEIRON_MEMORY_MAX_BYTES      hard RAM limit      (default 8 GiB)
#   APEIRON_MEMORY_SWAP_MAX_BYTES swap ceiling        (default 12 GiB)
set -euo pipefail
(( $# )) || { echo "usage: $0 command [args...]" >&2; exit 2; }
gib=$((1024 * 1024 * 1024))
high=${APEIRON_MEMORY_HIGH_BYTES:-$((6 * gib))}
max=${APEIRON_MEMORY_MAX_BYTES:-$((8 * gib))}
swap=${APEIRON_MEMORY_SWAP_MAX_BYTES:-$((12 * gib))}

# On other Linux hosts use delegated systemd user scopes. Never silently run
# a large proof without the requested limits if delegation is unavailable.
if [[ ${GITHUB_ACTIONS:-} != true || ${RUNNER_ENVIRONMENT:-} != github-hosted ]]; then
    exec systemd-run --user --scope --quiet -p MemoryHigh="$high" \
        -p MemoryMax="$max" -p MemorySwapMax="$swap" -- "$@"
fi

# Hosted Ubuntu VMs are disposable. Use the unified hierarchy directly so
# this works without a runner user session or a user D-Bus.
[[ -f /sys/fs/cgroup/cgroup.controllers ]] || { echo "cgroup v2 required" >&2; exit 1; }
group=/sys/fs/cgroup/apeiron-proof-$$
sudo -n mkdir "$group"
started=$SECONDS
cleanup() {
    status=$?
    set +e
    peak=$(cat "$group/memory.peak" 2>/dev/null || echo unavailable)
    paged=$(cat "$group/memory.swap.peak" 2>/dev/null || echo unavailable)
    kills=$(awk '$1=="oom_kill" {print $2}' "$group/memory.events")
    if [[ $kills != 0 || $peak == unavailable ]]; then status=1; fi
    if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
        {
            echo "| Phase | RAM peak (bytes) | Swap peak (bytes) | RAM cap (bytes) | OOM kills | Seconds | Exit |"
            echo "|---|---:|---:|---:|---:|---:|---:|"
            echo "| ${PROOF_PHASE:-build} | $peak | $paged | $max | $kills | $((SECONDS-started)) | $status |"
            echo
            echo "RAM reclaim threshold: $high bytes; swap ceiling: $swap bytes."
            echo
        } >>"$GITHUB_STEP_SUMMARY"
    fi
    for key in memory.peak memory.swap.peak memory.events; do
        if [[ -r $group/$key ]]; then
            sed "s/^/$key: /" "$group/$key" >&2
        fi
    done
    sudo -n rmdir "$group" || echo "could not remove $group" >&2
    exit "$status"
}
trap cleanup EXIT
limit() {
    local file=$group/$1
    [[ -f $file ]] || { echo "controller missing: $file" >&2; exit 1; }
    echo "$2" | sudo -n tee "$file" >/dev/null
    [[ $(<"$file") == "$2" ]] || { echo "limit rejected: $file" >&2; exit 1; }
}
limit memory.high "$high"
limit memory.max "$max"
limit memory.swap.max "$swap"
(
    # Capture before the pipeline forks. A failed move must never fall
    # through to executing the workload in the runner's own cgroup.
    child=$BASHPID
    echo "$child" | sudo -n tee "$group/cgroup.procs" >/dev/null
    grep -Fxq "$child" "$group/cgroup.procs"
    exec "$@"
)
