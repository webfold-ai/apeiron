#!/usr/bin/env python3
"""Header sums of a v4 pack: factor bytes, bits per fitted weight, rank sum.

Same arithmetic as `examples/nq_stats.rs`: `stored_bits` is the section's own payload
(the U word plane, V, `s_pre`, `s_mid`, `s_post`, `salient_idx` and the salient values),
`dense` is `out × inn` over every linear, and the rate is `stored_bits / dense`.
"""
import mmap
import struct
import sys

KINDS = 7


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: pack-sum.py <pack.nqp>")
    path = sys.argv[1]
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"APNQPK01":
        raise SystemExit(f"{path}: not an APNQPK01 file")
    version, header_bytes, layers, kinds, linears, _ = struct.unpack_from("<6I", mm, 8)
    if version != 4 or header_bytes != 32 or kinds != KINDS:
        raise SystemExit(f"{path}: version {version}, header {header_bytes} B, kinds {kinds}")
    at = header_bytes
    bits = dense = rank_sum = 0
    for i in range(linears):
        layer, kind, out, inn, rank, uw, vw, k, res, group = struct.unpack_from("<10I", mm, at)
        at += 40
        start = at
        at += out * uw * 4
        if group == 0:
            at += rank * vw * 4 + inn * 2 + rank * 2
        at += out * 2
        if group == 0:
            at += k * 4
        at += out * k * 2
        bits += (at - start) * 8
        dense += out * inn
        rank_sum += rank
    if at != len(mm):
        raise SystemExit(f"{path}: {len(mm) - at} trailing bytes")
    print(f"{path}: {linears} linears, {len(mm)} B file, {bits // 8} B factor payload")
    print(f"bits/weight {bits / dense:.6} on {dense} fitted weights, rank sum {rank_sum}")


if __name__ == "__main__":
    main()
