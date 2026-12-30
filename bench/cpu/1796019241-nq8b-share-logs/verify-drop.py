#!/usr/bin/env python3
"""Compare the k=33 pack with the k=0 arm `--drop-salient` writes.

The k=0 arm removes the sparse correction: every section's `k` is 0, and the `salient`
and `salient_idx` planes are absent. Every other stored field must be byte-identical.
The script also checks that the payload delta equals the dropped planes exactly.
"""
import mmap
import struct
import sys


def parse(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    version, header_bytes, layers, kinds, linears, _ = struct.unpack_from("<6I", mm, 8)
    at = 32
    sections = []
    for i in range(linears):
        layer, kind, out, inn, rank, uw, vw, k, res, group = struct.unpack_from("<10I", mm, at)
        at += 40
        payload = {}
        for name, length in (
            ("u", out * uw * 4),
            ("v", 0 if group else rank * vw * 4),
            ("pre", 0 if group else inn * 2),
            ("mid", 0 if group else rank * 2),
            ("post", out * 2),
            ("idx", 0 if group else k * 4),
            ("sal", out * k * 2),
        ):
            payload[name] = (at, length)
            at += length
        if res:
            raise SystemExit(f"{path}: residual {res} not expected")
        sections.append({
            "i": i, "layer": layer, "kind": kind, "out": out, "inn": inn, "rank": rank,
            "u_words": uw, "v_words": vw, "k": k, "group": group, "payload": payload,
        })
    if at != len(mm):
        raise SystemExit(f"{path}: {len(mm) - at} trailing bytes")
    return {"size": len(mm), "version": version, "layers": layers,
            "linears": linears, "mm": mm, "sections": sections}


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: verify-drop.py <k33.nqp> <k0.nqp>")
    full, zero = parse(sys.argv[1]), parse(sys.argv[2])
    bad = 0
    dropped = 0
    if (full["layers"], full["linears"]) != (zero["layers"], zero["linears"]):
        raise SystemExit("layer/linear counts differ")
    for a, b in zip(full["sections"], zero["sections"]):
        for key in ("layer", "kind", "out", "inn", "rank", "u_words", "v_words", "group"):
            if a[key] != b[key]:
                print(f"section {b['i']}: {key} {a[key]} != {b[key]}")
                bad += 1
        if b["k"] != 0 or a["k"] == 0:
            print(f"section {b['i']}: k {a['k']} -> {b['k']}")
            bad += 1
        for name in a["payload"]:
            if name in ("idx", "sal"):
                dropped += a["payload"][name][1]
                if b["payload"][name][1] != 0:
                    print(f"section {b['i']}: {name} still present")
                    bad += 1
                continue
            ao, al = a["payload"][name]
            bo, bl = b["payload"][name]
            if al != bl or full["mm"][ao:ao + al] != zero["mm"][bo:bo + bl]:
                print(f"section {b['i']} ({b['layer']},{b['kind']}): {name} differs")
                bad += 1
    delta = full["size"] - zero["size"]
    if delta != dropped:
        print(f"file delta {delta} != dropped planes {dropped}")
        bad += 1
    print(f"k33: {full['size']} B; k0: {zero['size']} B; dropped {dropped} B")
    print("identity: " + ("every other stored field equal" if bad == 0 else f"{bad} mismatches"))
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
