#!/usr/bin/env python3
"""Check a per-section rank trim against the full pack and the trim map.

For every section, the cut pack's rank is `full.rank - trim(layer, kind)`, `u_words` is
`full.u_words - trim/32`, U is a word prefix, and (for a head) V and `s_mid` are prefixes while
`s_pre`, `s_post`, `salient_idx` and the salient values are equal. The sparse values are equal
because `s_pre` is zero at every salient column, so the trim's refit is zero. The q/k/v trims of
a layer must agree, and every `k`/`v` member's rank must equal its `qkv` head's rank: those are
the bindings `src/format/nq.rs` enforces when it reads the shared head.
"""
import mmap
import struct
import sys

import numpy as np

KINDS = ["q", "k", "v", "o", "gate", "up", "down"]


def parse(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"APNQPK01":
        raise SystemExit(f"{path}: not an APNQPK01 file")
    version, header_bytes, layers, kinds, linears, _ = struct.unpack_from("<6I", mm, 8)
    if version != 4 or header_bytes != 32 or kinds != 7:
        raise SystemExit(f"{path}: version {version}, header {header_bytes} B, kinds {kinds}")
    if layers == 0 or linears == 0:
        raise SystemExit(f"{path}: layers {layers}, linears {linears}")
    at = 32
    sections = []
    for i in range(linears):
        layer, kind, out, inn, rank, uw, vw, k, res, group = struct.unpack_from("<10I", mm, at)
        at += 40
        if layer >= layers or kind >= kinds:
            raise SystemExit(f"{path}: section {i} has layer {layer} kind {kind}")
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
    order = [(s["layer"], s["kind"]) for s in sections]
    if order != sorted(order) or len(set(order)) != len(order):
        raise SystemExit(f"{path}: sections are not strictly ordered by (layer, kind)")
    return {"mm": mm, "layers": layers, "sections": sections, "size": len(mm)}


def plane(pack, s, name):
    off, length = s["payload"][name]
    return pack["mm"][off:off + length]


def same_rows(a, b, rows, full_row, kept_row):
    x = np.frombuffer(a, np.uint8).reshape(rows, full_row)
    y = np.frombuffer(b, np.uint8).reshape(rows, kept_row)
    return np.array_equal(x[:, :kept_row], y)


def read_map(path, layers, default):
    if default < 0 or default % 32:
        raise SystemExit(f"default trim {default} is not a non-negative multiple of 32")
    table = {}
    with open(path, encoding="utf-8") as handle:
        for n, line in enumerate(handle, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise SystemExit(f"{path}:{n}: want 'layer kind trim'")
            layer_s, kind, trim_s = parts
            layer, trims = int(layer_s), int(trim_s)
            if not 0 <= layer < layers:
                raise SystemExit(f"{path}:{n}: layer outside 0..{layers - 1}")
            if trims < 0 or trims % 32:
                raise SystemExit(f"{path}:{n}: trim is not a non-negative multiple of 32")
            if kind != "*" and kind not in KINDS:
                raise SystemExit(f"{path}:{n}: kind {kind!r} not in {KINDS} or '*'")
            kinds = range(len(KINDS)) if kind == "*" else (KINDS.index(kind),)
            for k in kinds:
                if table.get((layer, k), trims) != trims:
                    raise SystemExit(f"{path}:{n}: ({layer}, {KINDS[k]}) listed twice")
                table[(layer, k)] = trims
    for layer in range(layers):
        qkv = [table.get((layer, k), default) for k in (0, 1, 2)]
        if len(set(qkv)) != 1:
            raise SystemExit(f"{path}: layer {layer} q/k/v trims {qkv} disagree")
    return table


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: verify-trim.py <full.nqp> <cut.nqp> <trim-map.txt> [default]")
    full, cut = parse(sys.argv[1]), parse(sys.argv[2])
    default = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    if full["layers"] != cut["layers"]:
        raise SystemExit(f"layers {full['layers']} != {cut['layers']}")
    table = read_map(sys.argv[3], full["layers"], default)
    if len(full["sections"]) != len(cut["sections"]):
        raise SystemExit("section counts differ")
    bad = 0
    removed = 0
    full_heads = {}
    cut_heads = {}
    for a, b in zip(full["sections"], cut["sections"]):
        head = full_heads.get(a["layer"]) if a["group"] else a
        cut_head = cut_heads.get(a["layer"])
        if a["group"] == 0:
            full_heads[a["layer"]] = a
            cut_heads[a["layer"]] = b
        elif head is None or cut_head is None:
            print(f"section {a['i']}: member precedes its head")
            bad += 1
            continue
        trim = table.get((a["layer"], a["kind"]), default)
        for key in ("layer", "kind", "out", "inn", "v_words", "k", "group", "res"):
            if a[key] != b[key]:
                print(f"section {a['i']}: {key} {a[key]} != {b[key]}")
                bad += 1
        if a["res"] != 0:
            print(f"section {a['i']}: residual layers {a['res']} != 0")
            bad += 1
        if a["u_words"] != (a["rank"] + 31) // 32:
            print(f"section {a['i']}: full u_words {a['u_words']} != ceil(rank/32)")
            bad += 1
        if b["rank"] <= 0 or b["u_words"] != (b["rank"] + 31) // 32:
            print(f"section {a['i']}: cut rank {b['rank']} u_words {b['u_words']}")
            bad += 1
        if a["rank"] - b["rank"] != trim or a["u_words"] - b["u_words"] != trim // 32:
            print(f"section {a['i']}: rank {a['rank']}->{b['rank']}, words "
                  f"{a['u_words']}->{b['u_words']}, want trim {trim}")
            bad += 1
        if a["group"] == 1:
            if b["rank"] != cut_head["rank"] or head["rank"] != a["rank"]:
                print(f"section {a['i']}: member rank {b['rank']} != cut head "
                      f"{cut_head['rank']} (full {a['rank']} vs {head['rank']})")
                bad += 1
        pre = np.frombuffer(plane(full, head, "pre"), "<u2")
        idx = np.frombuffer(plane(full, head, "idx"), "<u4").astype(np.int64)
        if np.any(idx >= head["inn"]):
            print(f"section {a['i']}: salient index outside 0..{head['inn'] - 1}")
            bad += 1
        # bf16 -0.0 converts to float -0.0, and `-0.0 != 0` is false, so this admits it
        elif np.any(bf16(pre)[idx] != 0):
            print(f"section {a['i']}: s_pre is not zero at a salient column")
            bad += 1
        ua, ub = plane(full, a, "u"), plane(cut, b, "u")
        if b["u_words"] > a["u_words"] or not same_rows(ua, ub, a["out"],
                                                         a["u_words"] * 4, b["u_words"] * 4):
            print(f"section {a['i']}: U is not a word prefix")
            bad += 1
        removed += len(ua) - len(ub)
        if a["group"] == 0:
            for name, kept in (("v", b["rank"] * a["v_words"] * 4), ("mid", b["rank"] * 2)):
                x, y = plane(full, a, name), plane(cut, b, name)
                if len(x) < kept or x[:kept] != y:
                    print(f"section {a['i']}: {name} is not a prefix")
                    bad += 1
                removed += len(x) - len(y)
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
    delta = full["size"] - cut["size"]
    if removed != delta:
        print(f"payload delta {delta} != removed {removed}")
        bad += 1
    if bad:
        raise SystemExit(f"{bad} findings")
    print(f"ok: {len(full['sections'])} sections, payload delta {delta} B, "
          f"default trim {default}")


def bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


if __name__ == "__main__":
    main()
