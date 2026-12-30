#!/usr/bin/env python3
"""Two mutations of a cut pack that `verify-trim.py` must refuse.

A: flip a byte of the first `group = 1` member's `s_post` (the verifier's "post differs").
B: set the header's layer count to one less (the verifier refuses the first out-of-range
   section, `section 245 has layer 35 kind 0`).
The original bytes are restored after each run; the copy is removed at the end.
"""
import mmap
import os
import shutil
import struct
import subprocess
import sys
HOME_ROOT = os.environ.get("HOME_ROOT") or os.path.expanduser("~")

PACK = HOME_ROOT + "/models/arelath/verify-mut.nqp"


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: mutate-check.py <verify-trim.py> <full.nqp> <cut.nqp>")
    verifier, full, cut = sys.argv[1:]
    shutil.copyfile(cut, PACK)
    with open(PACK, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 0)
        version, header_bytes, layers, kinds, linears, _ = struct.unpack_from("<6I", mm, 8)
        at = header_bytes
        post = None
        for _ in range(linears):
            layer, kind, out, inn, rank, uw, vw, k, res, group = struct.unpack_from("<10I", mm, at)
            at += 40
            at += out * uw * 4
            if group == 0:
                at += rank * vw * 4 + inn * 2 + rank * 2
            p = at
            at += out * 2
            if group == 0:
                at += k * 4
            at += out * k * 2
            if group == 1 and post is None:
                post = p
        assert post is not None
        original = mm[post]
        mm[post] = original ^ 1
        mm.flush()
        mm.close()
    run(verifier, full, PACK, "post differs", 0)
    with open(PACK, "r+b") as f:
        f.seek(post)
        f.write(bytes([original]))
    with open(PACK, "r+b") as f:
        f.seek(16)
        f.write(struct.pack("<I", layers - 1))
    run(verifier, full, PACK, None, 0)
    os.unlink(PACK)


def run(verifier, full, cut, want, _):
    result = subprocess.run(
        [sys.executable, verifier, full, cut, "bench/cpu/1796027574-nq8b-trim-alloc-logs/trim-map.txt"],
        capture_output=True, text=True, cwd=HOME_ROOT + "/Workspace/apeiron")
    text = result.stdout + result.stderr
    ok = result.returncode != 0 and (want is None or want in text)
    print(f"{'refused' if ok else 'NOT refused'}: wanted {want!r}, exit {result.returncode}")
    print("  " + "\n  ".join(line for line in text.strip().splitlines()[:3]))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
