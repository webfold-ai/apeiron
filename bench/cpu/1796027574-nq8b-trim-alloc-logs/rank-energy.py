#!/usr/bin/env python3
"""Rank-component energy of a v4 pack: is the stored order sorted, and what do the
`cut` smallest components carry against the last `cut` that `--trim-rank` drops?

For a head `Ŵ = diag(s_post)·U·diag(s_mid)·V·diag(s_pre)` with U/V sign entries, the
energy of component i in one section is `s_mid_i² · ||s_post||² · ||s_pre||²`,
independent of the sign planes. The q/k/v sections share the head's `s_mid` and
`s_pre` and carry their own `s_post`, so the script walks all 252 sections, takes
the bound head's `s_mid`/`s_pre` for a `group == 1` member, and pools the section
energies. The order test is on `|s_mid|`.
"""
import mmap
import struct
import sys

import numpy as np

KINDS = 7


def bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def parse(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"APNQPK01":
        raise SystemExit(f"{path}: not an APNQPK01 file")
    version, header_bytes, layers, kinds, linears, _ = struct.unpack_from("<6I", mm, 8)
    if version != 4 or header_bytes != 32 or kinds != 7:
        raise SystemExit(f"{path}: version {version}, header {header_bytes} B, kinds {kinds}")
    at = 32
    out = []
    for i in range(linears):
        layer, kind, rows, inn, rank, uw, vw, k, res, group = struct.unpack_from("<10I", mm, at)
        at += 40
        if group not in (0, 1):
            raise SystemExit(f"{path}: section {i} has group {group}")
        u = (at, rows * uw * 4); at += u[1]
        v = pre = mid = None
        if group == 0:
            v = (at, rank * vw * 4); at += v[1]
            pre = (at, inn * 2); at += pre[1]
            mid = (at, rank * 2); at += mid[1]
        post = (at, rows * 2); at += post[1]
        idx = None
        if group == 0:
            idx = (at, k * 4); at += idx[1]
        sal = (at, rows * k * 2); at += sal[1]
        out.append(dict(i=i, layer=layer, kind=kind, rows=rows, inn=inn, rank=rank,
                        uw=uw, vw=vw, k=k, group=group,
                        v=v, pre=pre, mid=mid, post=post, idx=idx, sal=sal))
    if at != len(mm):
        raise SystemExit(f"{path}: {len(mm) - at} trailing bytes")
    return mm, out


def sumsq(mm, span):
    off, length = span
    if length == 0:
        return 0.0
    vals = bf16(np.frombuffer(mm[off:off + length], "<u2")).astype(np.float64)
    return float((vals * vals).sum())


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: rank-energy.py <pack.nqp> [cut]")
    mm, secs = parse(sys.argv[1])
    cut = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    if cut <= 0:
        raise SystemExit("cut must be positive")
    heads = {}
    rows = []
    for s in secs:
        if s["group"] == 0:
            heads[s["layer"]] = s
            head = s
        else:
            head = heads.get(s["layer"])
            if head is None:
                raise SystemExit(f"section {s['i']}: member precedes its head")
        if s["rank"] != head["rank"]:
            raise SystemExit(f"section {s['i']}: rank {s['rank']} != head {head['rank']}")
        mid = bf16(np.frombuffer(mm[head["mid"][0]:head["mid"][0] + head["mid"][1]], "<u2"))
        e = mid.astype(np.float64) ** 2
        # the head's s_pre and the section's own s_post scale component i
        e = e * (sumsq(mm, head["pre"]) * sumsq(mm, s["post"]))
        tot = float(e.sum())
        order = np.sort(e)
        rows.append((s["layer"], s["kind"], s["rank"], tot,
                     float(order[:cut].sum()) / tot,
                     float(e[-cut:].sum()) / tot,
                     float(order[-cut:].sum()) / tot,
                     bool(np.all(np.diff(np.abs(mid.astype(np.float64))) >= 0)),
                     bool(np.all(np.diff(np.abs(mid.astype(np.float64))) <= 0))))
    w = np.array([r[3] for r in rows])
    for name, idx in (("min", 4), ("last", 5), ("max", 6)):
        share = float((w * np.array([r[idx] for r in rows])).sum() / w.sum())
        print(f"{name}{cut} pooled share {share:.6f}  "
              f"per-section mean {np.mean([r[idx] for r in rows]):.6f}")
    print()
    print(f"{'layer':>5} {'kind':>4} {'rank':>5} {'min':>7} {'last':>7} {'max':>7}  asc desc")
    for r in rows:
        print(f"{r[0]:5d} {r[1]:4d} {r[2]:5d} {r[4]:7.4f} {r[5]:7.4f} {r[6]:7.4f}  "
              f"{'y' if r[7] else 'n'}    {'y' if r[8] else 'n'}")
    head_rows = [r for r in rows if r[1] in (0, 3, 4, 5, 6)]
    asc = sum(r[7] for r in head_rows)
    desc = sum(r[8] for r in head_rows)
    print(f"\n{len(head_rows)} heads: {asc} ascending, {desc} descending, "
          f"{len(head_rows) - asc - desc} unordered")
    print(f"{len(rows)} sections pooled")


if __name__ == "__main__":
    main()
