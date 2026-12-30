#!/usr/bin/env python3
"""Measure GitHub Actions queue health and cache population from the public API.

Reads run and job records through `gh api`, then reports:
  * how long each job waited for a runner before it started,
  * how long each job ran,
  * the runner-minutes each run consumed, and
  * the per-job cache population actually present in the repository.

Usage: python3 tools/actions-queue.py [number_of_runs]
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

REPO = os.environ.get("APEIRON_REPO", "webfold-ai/apeiron")


def gh(path: str) -> object:
    out = subprocess.run(
        ["gh", "api", path], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out)


def ts(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    runs: list[dict] = []
    page = 1
    while len(runs) < limit:
        batch = gh(
            f"repos/{REPO}/actions/runs?per_page=100&page={page}"
        )
        if not batch["workflow_runs"]:
            break
        runs.extend(batch["workflow_runs"])
        page += 1
    runs = runs[:limit]

    rows: list[dict] = []
    for run in runs:
        jobs = gh(f"repos/{REPO}/actions/runs/{run['id']}/jobs")["jobs"]
        for job in jobs:
            created = ts(run["created_at"])
            started = ts(job["started_at"])
            completed = ts(job["completed_at"])
            # GitHub sets `started_at` to the run's creation time for a job that
            # has not been picked up by a runner, so a started job is the one
            # that carries a runner name.
            picked = bool(job.get("runner_name"))
            rows.append(
                {
                    "run": run["id"],
                    "workflow": run["name"],
                    "event": run["event"],
                    "branch": run["head_branch"],
                    "run_status": run["status"],
                    "run_conclusion": run["conclusion"],
                    "job": job["name"],
                    "job_status": job["status"],
                    "job_conclusion": job["conclusion"],
                    "labels": ",".join(job.get("labels") or []),
                    "picked": picked,
                    "wait_s": (started - created).total_seconds()
                    if started and created and picked
                    else None,
                    "run_s": (completed - started).total_seconds()
                    if completed and started and picked
                    else None,
                }
            )

    print(f"# Actions queue health for {REPO}")
    print(f"# runs inspected: {len(runs)}  jobs inspected: {len(rows)}")
    print()

    by_workflow = Counter(r["workflow"] for r in rows)
    print("jobs per workflow:")
    for name, count in by_workflow.most_common():
        print(f"  {name}: {count}")
    print()

    waits = [r["wait_s"] for r in rows if r["wait_s"] is not None]
    runs_len = [r["run_s"] for r in rows if r["run_s"] is not None]
    if waits:
        print(
            "queue wait for a runner (s): "
            f"min={min(waits):.0f} median={statistics.median(waits):.0f} "
            f"p90={sorted(waits)[int(len(waits) * 0.9)]:.0f} max={max(waits):.0f}"
        )
    if runs_len:
        print(
            "job duration (s): "
            f"min={min(runs_len):.0f} median={statistics.median(runs_len):.0f} "
            f"max={max(runs_len):.0f} total={sum(runs_len) / 60:.1f} runner-minutes"
        )
    print()

    print("per-job duration and wait (median over the inspected runs):")
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["job"]].append(row)
    print(f"  {'job':52s} {'n':>4s} {'wait med':>9s} {'dur med':>9s} {'dur max':>9s}")
    for job, group in sorted(grouped.items()):
        waits_j = [g["wait_s"] for g in group if g["wait_s"] is not None]
        durs_j = [g["run_s"] for g in group if g["run_s"] is not None]
        wait_med = statistics.median(waits_j) if waits_j else float("nan")
        dur_med = statistics.median(durs_j) if durs_j else float("nan")
        dur_max = max(durs_j) if durs_j else float("nan")
        print(
            f"  {job[:52]:52s} {len(group):4d} {wait_med:9.0f} {dur_med:9.0f} {dur_max:9.0f}"
        )
    print()

    conclusions = Counter(r["run_conclusion"] or r["run_status"] for r in rows)
    print("job outcomes:")
    for name, count in conclusions.most_common():
        print(f"  {name}: {count}")
    print()

    print("cache population actually stored in the repository:")
    caches = gh(f"repos/{REPO}/actions/caches?per_page=100")
    print(f"  total caches: {caches['total_count']}")
    prefixes: Counter[str] = Counter()
    for cache in caches["actions_caches"]:
        prefixes[cache["key"].split("-")[0] + "-" + cache["key"].split("-")[1]] += 1
    for name, count in sorted(prefixes.items()):
        print(f"  {name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
