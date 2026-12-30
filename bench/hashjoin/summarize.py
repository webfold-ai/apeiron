#!/usr/bin/env python3
"""Summarise the hash-JOIN matrix: per-cell statistics and paired deltas against the baseline.

Usage: summarize.py <raw.jsonl> [<raw.jsonl> ...] [--metric build_ns_per_key|probe_ns_per_key|total_ns_per_key]

The rows are the JSON objects the benchmark prints. A row is a *sample* of one arm at one
(size, order, seed, mode) cell:

* `cold` -- the first (and only) repetition of a fresh process.
* `warm` -- the repetitions after the first of a process that is already running.

The arms are paired: the key sets depend only on the size, the order and the seed, so two arms
measured with the same seed measured the same work. The paired delta is therefore computed per
seed (the arm's mean over that seed's samples minus the baseline's mean over the same seed's
samples) and then summarised across the seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict

# The two-sided 95% Student-t critical values, for df = 1..30. Above df = 30 the normal quantile
# with the standard expansion is used.
T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
    23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045,
    30: 2.042,
}


def t_critical(df: int) -> float:
    """The two-sided 95% Student-t critical value for `df` degrees of freedom."""
    if df <= 0:
        return float("nan")
    if df in T95:
        return T95[df]
    z = 1.959963984540054
    if df <= 100:
        return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
    return z


def summarise(values: list[float]) -> dict:
    """The count, the mean, the spread and the 95% interval of a sample."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    mean = statistics.fmean(values)
    if n == 1:
        return {"n": 1, "mean": mean, "min": mean, "max": mean, "sd": 0.0, "ci95": 0.0}
    sd = statistics.stdev(values)
    half = t_critical(n - 1) * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
        "ci95": half,
    }


def load(paths: list[str], label: str | None) -> list[dict]:
    """The rows of every file. A label prefixes the arm, so several revisions can be read together."""
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if label:
                    row["impl"] = f"{label}:{row['impl']}"
                rows.append(row)
    return rows


def mode_of(row: dict) -> str:
    """The sample class of a row: cold (a fresh process) or warm (a running process)."""
    tag = row.get("tag", "")
    if tag.startswith("cold"):
        return "cold"
    return "warm"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="+", help="the raw JSONL files")
    parser.add_argument(
        "--metric",
        default="build_ns_per_key",
        help=(
            "the row field to summarise; the timing columns are build_ns_per_key, "
            "probe_ns_per_key, total_ns_per_key and alloc_ns_per_key, and the memory columns "
            "are alloc_calls, alloc_bytes, alloc_live_bytes, rss_after_build_kb, rss_hwm_kb, "
            "minor_faults and major_faults"
        ),
    )
    parser.add_argument("--baseline", default="hb", help="the arm the paired deltas are against")
    parser.add_argument(
        "--label",
        default=None,
        help="a prefix for the arm names, so several revisions can be read together",
    )
    args = parser.parse_args()

    rows = load(args.rows, args.label)
    if not rows:
        print("no rows", file=sys.stderr)
        return 1

    unverified = [r for r in rows if not r.get("verified", False)]
    if unverified:
        print(f"FAIL: {len(unverified)} rows did not agree with the reference map", file=sys.stderr)
        return 1

    # Per-cell samples: the arm, the size, the order, the mode and the seed.
    cells: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        mode = mode_of(row)
        if mode == "warm" and row["rep"] == 0:
            # The first repetition of a warm process: it is a running process, but its first
            # repetition still carries the process's cold start. It is reported separately.
            continue
        key = (row["impl"], row["build_n"], row["order"], mode, row["seed"])
        cells[key].append(row[args.metric])

    # The per-arm table pools the seeds: each seed is a sample of the same population, and the
    # seeds differ only in the key set.
    pooled: dict[tuple, list[float]] = defaultdict(list)
    for key, values in cells.items():
        arm, size, order, mode, _seed = key
        pooled[(arm, size, order, mode)].extend(values)

    print(f"# rows: {len(rows)}  metric: {args.metric}  baseline: {args.baseline}")
    print()
    print("| arm | keys | order | mode | n | mean ns/key | sd | ci95 | min | max |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(pooled, key=lambda k: (k[1], k[0], k[2], k[3])):
        stats = summarise(pooled[key])
        if stats["n"] == 0:
            continue
        print(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {stats['n']} | "
            f"{stats['mean']:.3f} | {stats.get('sd', 0.0):.3f} | +/-{stats.get('ci95', 0.0):.3f} | "
            f"{stats['min']:.3f} | {stats['max']:.3f} |"
        )

    # The paired deltas: per seed, then across the seeds.
    print()
    print(f"# paired deltas against `{args.baseline}` (ns/key, negative is faster than the baseline)")
    print()
    print("| arm | keys | order | mode | seeds | mean delta | sd | ci95 | ratio of means |")
    print("|---|---|---|---|---|---|---|---|---|")
    per_seed: dict[tuple, dict[float, float]] = defaultdict(dict)
    for key, values in cells.items():
        arm, size, order, mode, seed = key
        if not values:
            continue
        per_seed[(size, order, mode, seed)][arm] = statistics.fmean(values)
    grouped: dict[tuple, list[float]] = defaultdict(list)
    ratios: dict[tuple, list[float]] = defaultdict(list)
    for (size, order, mode, seed), arms in sorted(per_seed.items()):
        base = arms.get(args.baseline)
        if base is None:
            continue
        for arm, mean in arms.items():
            if arm == args.baseline:
                continue
            grouped[(arm, size, order, mode)].append(mean - base)
            ratios[(arm, size, order, mode)].append(mean / base)
    for key in sorted(grouped, key=lambda k: (k[1], k[0], k[2], k[3])):
        deltas = grouped[key]
        stats = summarise(deltas)
        ratio = statistics.fmean(ratios[key])
        print(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {stats['n']} | "
            f"{stats['mean']:+.3f} | {stats.get('sd', 0.0):.3f} | +/-{stats.get('ci95', 0.0):.3f} | "
            f"{ratio:.3f}x |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
