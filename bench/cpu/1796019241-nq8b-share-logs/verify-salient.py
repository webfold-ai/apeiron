#!/usr/bin/env python3
"""Check what the salient plane carries and that the rank trim preserves the factor.

For every layer the source's `s_pre` is zero at the salient input columns, so the factor
`U·V` contributes nothing there and the sparse f16 plane is the only carrier. The rank trim
drops the last 64 components of each fused linear; this script asserts that every remaining
stored plane is an exact prefix (or equal) and that the payload delta is the rank arithmetic.
"""
import mmap
import struct
import sys

import numpy as np


def parse(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"APNQPK01":
        raise SystemExit(f"{path}: not an APNQPK01 file")
    version, header_bytes, layers, kinds, linears, _ = struct.unpack_from("<6I", mm, 8)
    if version != 4 or header_bytes != 32 or kinds != 7:
        raise SystemExit(f"{path}: version {version}, header {header_bytes} B, kinds {kinds}")
    at = 32
    sections = []
    for i in range(linears):
        layer, kind, out, inn, rank, uw, vw, k, res, group = struct.unpack_from("<10I", mm, at)
        at += 40
        if group not in (0, 1):
            raise SystemExit(f"{path}: section {i} has group {group}")
        payload = {"u": (at, out * uw * 4)}
        at += payload["u"][1]
        if group == 0:
            for name, length in (("v", rank * vw * 4), ("pre", inn * 2), ("mid", rank * 2)):
                payload[name] = (at, length)
                at += length
        payload["post"] = (at, out * 2)
        at += payload["post"][1]
        if group == 0:
            payload["idx"] = (at, k * 4)
            at += payload["idx"][1]
        payload["sal"] = (at, out * k * 2)
        at += payload["sal"][1]
        sections.append({"i": i, "layer": layer, "kind": kind, "out": out, "inn": inn,
                         "rank": rank, "u_words": uw, "v_words": vw, "k": k, "res": res,
                         "group": group, "payload": payload})
    if at != len(mm):
        raise SystemExit(f"{path}: {len(mm) - at} trailing bytes")
    return {"mm": mm, "sections": sections}


def plane(pack, s, name):
    off, length = s["payload"][name]
    return pack["mm"][off:off + length]


def same_rows(a, b, rows, full_row, kept_row):
    """True when every row of `b` is the `kept_row`-byte prefix of the same row of `a`."""
    x = np.frombuffer(a, np.uint8).reshape(rows, full_row)
    y = np.frombuffer(b, np.uint8).reshape(rows, kept_row)
    return np.array_equal(x[:, :kept_row], y)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: verify-salient.py <k33.nqp> <r64.nqp>")
    full, cut = parse(sys.argv[1]), parse(sys.argv[2])
    bad = 0
    heads = {}
    dropped = 0
    if len(full["sections"]) != len(cut["sections"]):
        raise SystemExit("section counts differ")
    for a, b in zip(full["sections"], cut["sections"]):
        head = heads.get(a["layer"]) if a["group"] else a
        if a["group"] == 0:
            heads[a["layer"]] = a
        elif head is None:
            print(f"section {a['i']}: member precedes its head")
            bad += 1
            continue
        for key in ("layer", "kind", "out", "inn", "v_words", "k", "group", "res"):
            if a[key] != b[key]:
                print(f"section {a['i']}: {key} {a[key]} != {b[key]}")
                bad += 1
        if a["res"] != 0:
            print(f"section {a['i']}: residual layers {a['res']} != 0")
            bad += 1
        if a["rank"] - b["rank"] != 64 or a["u_words"] - b["u_words"] != 2:
            print(f"section {a['i']}: rank {a['rank']}->{b['rank']}, words "
                  f"{a['u_words']}->{b['u_words']}")
            bad += 1
        pre = np.frombuffer(plane(full, head, "pre"), "<u2")
        idx = np.frombuffer(plane(full, head, "idx"), "<u4").astype(np.int64)
        if np.any(pre[idx] != 0):
            print(f"section {a['i']}: s_pre is not zero at a salient column")
            bad += 1
        ua, ub = plane(full, a, "u"), plane(cut, b, "u")
        if not same_rows(ua, ub, a["out"], a["u_words"] * 4, b["u_words"] * 4):
            print(f"section {a['i']}: U is not a word prefix")
            bad += 1
        dropped += len(ua) - len(ub)
        if a["group"] == 0:
            for name, kept in (("v", b["rank"] * a["v_words"] * 4), ("mid", b["rank"] * 2)):
                x, y = plane(full, a, name), plane(cut, b, name)
                if x[:kept] != y:
                    print(f"section {a['i']}: {name} is not a prefix")
                    bad += 1
                dropped += len(x) - len(y)
            for name in ("pre", "idx"):
                if plane(full, a, name) != plane(cut, b, name):
                    print(f"section {a['i']}: {name} differs")
                    bad += 1
        if plane(full, a, "post") != plane(cut, b, "post"):
            print(f"section {a['i']}: post differs")
            bad += 1
        if plane(full, a, "sal") != plane(cut, b, "sal"):
            print(f"section {a['i']}: salient values differ")
            bad += 1
    if dropped != 19_487_232 or dropped != 64 * 304_488:
        print(f"payload delta {dropped} != 19,487,232")
        bad += 1
    print(f"{len(full['sections'])} sections checked; payload delta {dropped} B; "
          f"every U/V/s_mid prefix, every s_pre/s_post/idx and sparse plane; "
          f"rank -64; s_pre zero at every salient column")
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
