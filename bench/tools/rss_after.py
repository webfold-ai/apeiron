#!/usr/bin/env python3
"""Peak VmRSS/RssAnon after a marker line, for a convex run's inference phase.

The harness builds the table and tunes before generation, and the tune's rows are freed before
generation. `VmHWM` therefore overstates the inference footprint. This poller starts recording
once the score block's last layer line (`cap 3:`) is in the log, which is the end of the score
pass, and reports the max over the generation phase. The whole-run `VmHWM` is reported too.
"""

import subprocess
import sys
import time


def fields(pid):
    try:
        status = open(f"/proc/{pid}/status", encoding="ascii").read()
    except FileNotFoundError:
        return None
    out = {}
    for line in status.splitlines():
        if line.startswith(("VmRSS:", "RssAnon:", "VmHWM:")):
            name, value = line.split(":")
            out[name] = int(value.split()[0]) / 1024.0
    return out


def main():
    log_path = sys.argv[1]
    command = sys.argv[2:]
    log = open(log_path, "w")
    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    wall = time.monotonic()
    started = False
    peak_rss = 0.0
    peak_anon = 0.0
    last = {}
    while child.poll() is None:
        if not started:
            try:
                started = "cap 3:" in open(log_path, encoding="utf-8", errors="replace").read()
            except FileNotFoundError:
                started = False
        if started:
            got = fields(child.pid)
            if got:
                last = got
                peak_rss = max(peak_rss, got.get("VmRSS", 0.0))
                peak_anon = max(peak_anon, got.get("RssAnon", 0.0))
        time.sleep(0.05)
    code = child.wait()
    log.close()
    print(
        f"inference peak VmRSS {peak_rss:.1f} MiB, RssAnon {peak_anon:.1f} MiB; "
        f"last {last.get('VmRSS', 0.0):.1f}/{last.get('RssAnon', 0.0):.1f}; "
        f"whole-run VmHWM {last.get('VmHWM', 0.0):.1f} MiB; "
        f"wall {time.monotonic() - wall:.2f} s; exit {code}"
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
