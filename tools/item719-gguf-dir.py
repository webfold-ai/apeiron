#!/usr/bin/env python3
"""Header-only GGUF directory dump (a partial file is fine: the directory is at the front)."""
import collections
import struct
import sys

path = sys.argv[1]
f = open(path, "rb")


def rs():
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def rv(t):
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if t in fmt:
        return struct.unpack(fmt[t], f.read(struct.calcsize(fmt[t])))[0]
    if t == 8:
        return rs()
    if t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        return [rv(et) for _ in range(n)]
    raise Exception(t)


magic = f.read(4)
(ver,) = struct.unpack("<I", f.read(4))
(nt,) = struct.unpack("<Q", f.read(8))
(nkv,) = struct.unpack("<Q", f.read(8))
print("magic", magic, "ver", ver, "ntensors", nt, "nkv", nkv)
align = 32
show_kv = {"LLAMA.block_count", "LLAMA.embedding_length", "LLAMA.feed_forward_length", "LLAMA.expert_used_count",
           "LLAMA.expert_count", "LLAMA.attention.head_count", "LLAMA.attention.head_count_kv", "LLAMA.embedding_length_per_head",
           "general.alignment", "general.file_type", "split.no", "split.count", "split.tensors.count"}
for _ in range(nkv):
    k = rs()
    (t,) = struct.unpack("<I", f.read(4))
    v = rv(t)
    if k in show_kv:
        print("kv", k, v)
    if k == "general.alignment":
        align = v
types = collections.Counter()
rows = []
for _ in range(nt):
    name = rs()
    (nd,) = struct.unpack("<I", f.read(4))
    dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
    (ty,) = struct.unpack("<I", f.read(4))
    (off,) = struct.unpack("<Q", f.read(8))
    types[ty] += 1
    rows.append((ty, dims, off, name))
data_start = f.tell()
# pad to alignment
pad = (align - data_start % align) % align
print("data start", data_start, "align", align, "padded", data_start + pad)
# ggml.h at af6528e (sha256 36c1c93e…): the enum, ids 0..41. Item 719's table mislabelled ids 24-29
# (24: I8, 25: I16, 26: I32, 27: I64, 28: F64, 29: IQ1_M) and listed IQ1_M at 26; corrected here.
names = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
         11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
         27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0"}
geom = {0: 4, 1: 2, 2: 18, 3: 20, 6: 22, 7: 24, 8: 34, 10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74,
        18: 98, 19: 50, 20: 18, 21: 110, 22: 82, 23: 136, 29: 56, 30: 2, 34: 54, 35: 66}
qk = {0: 1, 1: 1, 2: 32, 3: 32, 6: 32, 7: 32, 8: 32, 10: 256, 11: 256, 12: 256, 13: 256, 14: 256, 16: 256, 17: 256,
      18: 256, 19: 256, 20: 32, 21: 256, 22: 256, 23: 256, 29: 256, 30: 1, 34: 256, 35: 256}
for ty, c in sorted(types.items(), key=lambda kv: -kv[1]):
    def nb(d):
        n = d[0] // qk[ty]
        for x in d[1:]:
            n *= x
        return n
    blocks = sum(nb(d) for (t, d, off, name) in rows if t == ty) if ty in qk else 0
    print(f"type {ty:3d} {names.get(ty, '?'):8s} {c} tensors" + (f" {blocks} blocks {blocks * geom[ty]} bytes" if ty in geom else ""))
print("--- the seven IQ lattice types, all tensors")
for want in (16, 17, 22, 19, 18, 21, 29):
    sel = [r for r in rows if r[0] == want]
    print(f"== {names.get(want, '?')} ({want}): {len(sel)} tensors")
    for (ty, dims, off, name) in sel[:40]:
        print(f"  {name:48s} {dims} off={off}")
    if len(sel) > 40:
        print(f"  ... {len(sel) - 40} more; last off={sel[-1][2]}")
