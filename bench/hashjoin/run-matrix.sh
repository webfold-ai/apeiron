#!/usr/bin/env bash
# run-matrix.sh -- the hash-JOIN matrix over the arms, the sizes, the seeds and the modes.
#
# Usage: run-matrix.sh <harness-dir> <out-dir> <cpu> [cold-procs] [warm-reps]
#
# The matrix:
#   arms    count table hb
#   sizes   200000 1000000
#   seeds   1 2 3 4 5
#   orders  sequential shuffled
#   cold    <cold-procs> fresh processes, one repetition each
#   warm    one process, <warm-reps> repetitions
#
# Every run is pinned to the named CPU with `taskset`, so the measurement does not depend on where
# the scheduler puts the thread. The rows go to <out-dir>/raw.jsonl; the environment the rows
# were measured in goes to <out-dir>/env.txt.
set -euo pipefail

harness="$1"
out="$2"
cpu="$3"
cold_procs="${4:-3}"
warm_reps="${5:-9}"

bin="$harness/target/release/hashjoin-bench"
if [ ! -x "$bin" ]; then
    echo "run-matrix.sh: missing the benchmark binary" >&2
    exit 1
fi

mkdir -p "$out"
rows="$out/raw.jsonl"
: > "$rows"

{
    printf 'host: '
    hostname
    printf 'kernel: '
    uname -srm
    printf 'cpu_model: '
    sed -n 's/^model name[ \t]*: //p' /proc/cpuinfo | head -n 1
    printf 'pinned_cpu: %s\n' "$cpu"
    printf 'nproc: '
    nproc
    printf 'governor: '
    cat "/sys/devices/system/cpu/cpu${cpu}/cpufreq/scaling_governor" 2>/dev/null || echo unknown
    printf 'rustc: '
    rustc --version
    printf 'cargo: '
    cargo --version
    printf 'loadavg: '
    cut -d' ' -f1-3 /proc/loadavg
    printf 'mem_total_kb: '
    awk '/MemTotal/{print $2}' /proc/meminfo
    printf 'mem_available_kb: '
    awk '/MemAvailable/{print $2}' /proc/meminfo
    printf 'disk_free_mb: '
    df -m / | awk 'NR==2{print $4}'
    printf 'cold_procs: %s\n' "$cold_procs"
    printf 'warm_reps: %s\n' "$warm_reps"
} > "$out/env.txt"

# The cold rows: a fresh process per arm and per repetition, with the three arms of one
# repetition measured back to back, so that the arms of one cell are measured against each other
# inside one time window.
for size in 200000 1000000; do
    for seed in 1 2 3 4 5; do
        for order in sequential shuffled; do
            proc=1
            while [ "$proc" -le "$cold_procs" ]; do
                for arm in count table hb; do
                    taskset -c "$cpu" "$bin" \
                        --impl "$arm" --build-n "$size" --probe-n "$size" \
                        --seed "$seed" --order "$order" --reps 1 --verify \
                        --tag "cold-p${proc}" >> "$rows"
                done
                proc=$((proc + 1))
            done
        done
    done
done

# The warm rows: one process per cell, measuring the three arms in turn inside it, so that the
# arms of one cell are measured against each other inside one time window.
for size in 200000 1000000; do
    for seed in 1 2 3 4 5; do
        for order in sequential shuffled; do
            taskset -c "$cpu" "$bin" \
                --arms count,table,hb --build-n "$size" --probe-n "$size" \
                --seed "$seed" --order "$order" --reps "$warm_reps" --verify \
                --tag "warm" >> "$rows"
        done
    done
done

printf 'rows: '
awk 'END {print NR}' "$rows"
printf 'out: %s\n' "$out"
