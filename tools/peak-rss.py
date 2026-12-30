#!/usr/bin/env python3
"""Measure the peak resident memory of a command's whole process tree.

Usage: peakmem.py [--interval SECONDS] -- command [args...]

Prints one JSON line on stdout:
  {"peak_tree_rss_bytes": N, "peak_process_rss_bytes": N, "peak_process": "name",
   "elapsed_s": T, "exit": E}

The sampler sums the resident set of every descendant of the child, so the
figure is the working set of the whole compilation, not one rustc.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

PAGE = os.sysconf("SC_PAGE_SIZE")


def descendants(root: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/stat", "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        close = data.rfind(b")")
        if close < 0:
            continue
        rest = data[close + 2 :].split()
        if len(rest) < 2:
            continue
        try:
            ppid = int(rest[1])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
    out: set[int] = set()
    stack = [root]
    while stack:
        pid = stack.pop()
        for child in children.get(pid, ()):
            if child not in out:
                out.add(child)
                stack.append(child)
    return out


def rss(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/statm", "rb") as fh:
            return int(fh.read().split()[1]) * PAGE
    except (OSError, IndexError, ValueError):
        return 0


def comm(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/comm", "rb") as fh:
            return fh.read().decode("utf-8", "replace").strip()
    except OSError:
        return "?"


def main() -> int:
    argv = sys.argv[1:]
    interval = 0.2
    if argv[:1] == ["--interval"]:
        interval = float(argv[1])
        argv = argv[2:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if not argv:
        print("usage: peakmem.py [--interval S] -- command [args...]", file=sys.stderr)
        return 2

    started = time.monotonic()
    child = subprocess.Popen(argv)
    peak_tree = 0
    peak_one = 0
    peak_name = ""
    while child.poll() is None:
        tree = descendants(child.pid)
        total = sum(rss(pid) for pid in tree)
        if total > peak_tree:
            peak_tree = total
        for pid in tree:
            one = rss(pid)
            if one > peak_one:
                peak_one = one
                peak_name = comm(pid)
        time.sleep(interval)
    code = child.wait()
    elapsed = time.monotonic() - started
    print(
        json.dumps(
            {
                "peak_tree_rss_bytes": peak_tree,
                "peak_process_rss_bytes": peak_one,
                "peak_process": peak_name,
                "elapsed_s": round(elapsed, 3),
                "exit": code,
                "command": argv,
            }
        ),
        flush=True,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
