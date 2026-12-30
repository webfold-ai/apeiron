#!/usr/bin/env python3
"""Run a command and report peak resident memory and anonymous resident memory.

`VmHWM` is the kernel's exact peak resident set. `RssAnon` is sampled from `/proc/<pid>/status`
at `--interval` seconds; the reported value is the largest sample, so the true instantaneous peak
can be slightly higher. Both are in MiB. The child's stdout and stderr pass through untouched.
"""

import argparse
import subprocess
import sys
import time


def field(status, name):
    for line in status.splitlines():
        if line.startswith(name + ":"):
            return int(line.split()[1])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=0.02)
    ap.add_argument("--label", default="")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        ap.error("a command is required after --")

    started = time.monotonic()
    child = subprocess.Popen(command)
    peak_hwm = 0
    peak_anon = 0
    while child.poll() is None:
        try:
            with open(f"/proc/{child.pid}/status", encoding="ascii") as handle:
                status = handle.read()
        except FileNotFoundError:
            break
        peak_hwm = max(peak_hwm, field(status, "VmHWM"))
        peak_anon = max(peak_anon, field(status, "RssAnon"))
        time.sleep(args.interval)
    code = child.wait()
    wall = time.monotonic() - started
    print(
        f"rss {args.label}: exit {code} wall {wall:.1f}s "
        f"peak_hwm {peak_hwm / 1024:.1f} MiB peak_rss_anon_sample {peak_anon / 1024:.1f} MiB",
        file=sys.stderr,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
