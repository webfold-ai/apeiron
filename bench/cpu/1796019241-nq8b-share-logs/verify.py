#!/usr/bin/env python3
"""Compare a v2 pack with the v4 pack the sharing converter writes.

Every stored field of every section is compared byte for byte. A v4 `k`/`v` member
stores no `V`, `s_pre`, `s_mid` or `salient_idx`; those bytes must equal the v2
section's own copies and the v4 `q` head's block. The script does not decode the
factors; it proves the two files carry the same bytes to the kernel.
"""
import mmap
import os
import struct
import sys

MAGIC = b"APNQPK01"


def parse(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != MAGIC:
        raise SystemExit(f"{path}: bad magic")
    version, header_bytes, layers, kinds, linears, _ = struct.unpack_from("<6I", mm, 8)
    if header_bytes != 32:
        raise SystemExit(f"{path}: header {header_bytes}")
    if version not in (2, 3, 4):
        raise SystemExit(f"{path}: version {version}")
    if kinds != 7:
        raise SystemExit(f"{path}: {kinds} kinds")
    header = 40 if version == 4 else (36 if version == 3 else 32)
    at = 32
    sections = []
    previous = None
    for i in range(linears):
        fields = struct.unpack_from("<" + "I" * (header // 4), mm, at)
        if version == 2:
            layer, kind, out, inn, rank, u_words, v_words, k = fields
            res, group = 0, 0
        elif version == 3:
            layer, kind, out, inn, rank, u_words, v_words, k, res = fields
            group = 0
        else:
            layer, kind, out, inn, rank, u_words, v_words, k, res, group = fields
        if group not in (0, 1):
            raise SystemExit(f"{path}: section {i} group {group}")
        if kind >= kinds:
            raise SystemExit(f"{path}: section {i} kind {kind}")
        if previous is not None and (layer, kind) <= previous:
            raise SystemExit(f"{path}: section {i} out of order")
        previous = (layer, kind)
        at += header
        if u_words != (rank + 31) // 32 or v_words != (inn + 31) // 32:
            raise SystemExit(f"{path}: section {i} stride")
        u = (at, out * u_words * 4)
        at += u[1]
        payload = {"u": u}
        if group == 0:
            for name, length in (
                ("v", rank * v_words * 4),
                ("pre", inn * 2),
                ("mid", rank * 2),
            ):
                payload[name] = (at, length)
                at += length
        payload["post"] = (at, out * 2)
        at += payload["post"][1]
        if group == 0:
            payload["idx"] = (at, k * 4)
            at += payload["idx"][1]
        payload["sal"] = (at, out * k * 2)
        at += payload["sal"][1]
        if res:
            payload["res"] = (at, res * out * ((inn + 31) // 32) * 4)
            at += payload["res"][1]
            payload["s_res"] = (at, res * out * 2)
            at += payload["s_res"][1]
        sections.append({
            "i": i, "layer": layer, "kind": kind, "out": out, "inn": inn,
            "rank": rank, "u_words": u_words, "v_words": v_words, "k": k,
            "res": res, "group": group, "payload": payload,
        })
    if at != len(mm):
        raise SystemExit(f"{path}: {len(mm) - at} trailing bytes")
    return {"path": path, "size": len(mm), "version": version,
            "layers": layers, "linears": linears, "mm": mm, "sections": sections}


def bytes_of(pack, section, name):
    off, length = section["payload"][name]
    return pack["mm"][off:off + length]


def rate(pack):
    payload = sum(length for s in pack["sections"] for _, length in s["payload"].values())
    weights = sum(s["out"] * s["inn"] for s in pack["sections"])
    return payload, payload * 8 / weights


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: verify.py <v2.nqp> <v4.nqp>")
    old, new = parse(sys.argv[1]), parse(sys.argv[2])
    bad = 0
    if (old["layers"], old["linears"]) != (new["layers"], new["linears"]):
        raise SystemExit("layer/linear counts differ")
    if len(old["sections"]) != len(new["sections"]):
        raise SystemExit("section counts differ")
    heads = {}
    old_heads = {}
    for o, n in zip(old["sections"], new["sections"]):
        for key in ("layer", "kind", "out", "inn", "rank", "u_words", "v_words", "k", "res"):
            if o[key] != n[key]:
                print(f"section {n['i']}: {key} {o[key]} != {n[key]}")
                bad += 1
        if n["group"] == 1:
            if n["kind"] not in (1, 2):
                print(f"section {n['i']}: shared group on kind {n['kind']}")
                bad += 1
            head = heads.get(n["layer"])
            if head is None:
                print(f"section {n['i']}: no q head")
                bad += 1
                continue
        # Every stored plane must be byte-identical to the v2 section's.
        for name in n["payload"]:
            if name in ("v", "pre", "mid", "idx") and n["group"] == 1:
                continue
            if bytes_of(old, o, name) != bytes_of(new, n, name):
                print(f"section {n['i']} ({n['layer']},{n['kind']}): {name} differs")
                bad += 1
        # The omitted block must equal both the v2 copies and the v4 q head.
        if n["group"] == 1:
            old_head = old_heads.get(n["layer"])
            for name in ("v", "pre", "mid", "idx"):
                if old_head is None or bytes_of(old, o, name) != bytes_of(old, old_head, name):
                    print(f"section {n['i']}: v2 {name} != v2 q head")
                    bad += 1
                if bytes_of(old, o, name) != bytes_of(new, head, name):
                    print(f"section {n['i']}: v2 {name} != v4 q head")
                    bad += 1
        if n["kind"] == 0:
            heads[n["layer"]] = n
            old_heads[o["layer"]] = o
    old_payload, old_rate = rate(old)
    new_payload, new_rate = rate(new)
    print(f"v{old['version']}: {old['size']} B file, {old_payload} B payload, {old_rate:.6f} b/w")
    print(f"v{new['version']}: {new['size']} B file, {new_payload} B payload, {new_rate:.6f} b/w")
    print(f"saved: {old['size'] - new['size']} B file, {old_payload - new_payload} B payload")
    print(f"members: {sum(1 for s in new['sections'] if s['group'] == 1)}")
    print("identity: " + ("all stored fields equal" if bad == 0 else f"{bad} mismatches"))
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
