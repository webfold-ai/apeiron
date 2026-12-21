#!/usr/bin/env python3
"""The synthetic exhaustive block stream of the IQ carriers (items 719 and 724).

Writes, per type, a raw concatenation of N blocks whose code fields come from an LCG and whose
`f16` scale `d` cycles through a fixed list of finite values (normal, subnormal, negative, maximal,
tiny). Every lattice index of the type's grid and every scale code is reachable; the script asserts
coverage of both before writing, and prints the sha256 of each stream. Both oracles read the same
file: llama.cpp's `dequantize_row_*` through `tools/item719-llama-oracle.c --stream`, and the Rust
carrier through the staged `IQ2_XXS_RAW`/`IQ2_XS_RAW`/`IQ2_S_RAW`/`IQ1_S_RAW`/`IQ3_XXS_RAW`/
`IQ3_S_RAW`/`IQ1_M_RAW` test inputs. `IQ1_M` has no `d` field: its `f16` scale is written into the
high nibbles of the odd `scales` bytes (llama.cpp `dequantize_row_iq1_m`'s assembly).

    python3 tools/item719-iq-synth.py <out-dir> [blocks-per-type] [type ...]
"""
import hashlib
import os
import struct
import sys

TYPES = {"IQ2_XXS": (16, 66), "IQ2_XS": (17, 74), "IQ2_S": (22, 82), "IQ1_S": (19, 50),
         "IQ3_XXS": (18, 98), "IQ3_S": (21, 110), "IQ1_M": (29, 56)}
# d as f16 bits: 0.5, the smallest subnormal, -1.0, the largest finite, 2^-14 (smallest normal),
# 0.33325 (a plain fraction), -7.5, 1024.0, 1.0
D_BITS = [0x3800, 0x0001, 0xBC00, 0x7BFF, 0x0400, 0x3555, 0xCB00, 0x6800, 0x3C00]


def lcg(seed):
    s = seed
    while True:
        s = (s * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
        yield (s >> 33) & 0xFF


def coverage(ty, blocks):
    """Lattice-index and scale-code coverage of a byte stream for type `ty` (name), or None."""
    n_grid = {"IQ2_XXS": 256, "IQ2_XS": 512, "IQ2_S": 1024, "IQ1_S": 2048, "IQ3_XXS": 256, "IQ3_S": 512,
              "IQ1_M": 2048}[ty]
    seen = [False] * n_grid
    codes = set()
    bb = TYPES[ty][1]
    for b in range(len(blocks) // bb):
        blk = blocks[b * bb : (b + 1) * bb]
        for ib in range(8):
            for l in range(4):
                if ty == "IQ2_XXS":
                    a0, a1 = struct.unpack_from("<II", blk, 2 + 8 * ib)
                    seen[(a0 >> (8 * l)) & 0xFF] = True
                    codes.add(("ls", a1 >> 28))
                elif ty == "IQ2_XS":
                    q = struct.unpack_from("<H", blk, 2 + 2 * (4 * ib + l))[0]
                    seen[q & 511] = True
                    sc = blk[2 + 64 + ib]
                    codes.add(("sc", sc & 0xF))
                    codes.add(("sc", sc >> 4))
                elif ty == "IQ2_S":
                    qs = blk[2 + 4 * ib + l]
                    qh = blk[2 + 64 + ib]
                    seen[qs | (((qh << (8 - 2 * l)) & 0x300))] = True
                    sc = blk[2 + 64 + 8 + ib]
                    codes.add(("sc", sc & 0xF))
                    codes.add(("sc", sc >> 4))
                elif ty == "IQ1_S":
                    qs = blk[2 + 4 * ib + l]
                    qh = struct.unpack_from("<H", blk, 2 + 32 + 2 * ib)[0]
                    seen[qs | (((qh >> (3 * l)) & 7) << 8)] = True
                    codes.add(("sc", (qh >> 12) & 7))
                    codes.add(("delta", (qh >> 15) & 1))
                elif ty == "IQ3_XXS":
                    # two 4-lane entries per 8-lane group: index bytes 8·ib + 2l (+1); signs 7l, scale 28..31
                    for e in (2 * l, 2 * l + 1):
                        seen[blk[2 + 8 * ib + e]] = True
                    aux = struct.unpack_from("<I", blk, 2 + 64 + 4 * ib)[0]
                    codes.add(("ls", aux >> 28))
                    codes.add(("sign", (aux >> (7 * l)) & 127))
                elif ty == "IQ3_S":
                    # entries 8·ib + 2l (+1), ninth bit = qh[ib] bit e; scale nibble scales[ib/2]
                    qh = blk[2 + 64 + ib]
                    for e in (2 * l, 2 * l + 1):
                        seen[blk[2 + 8 * ib + e] | (((qh >> e) & 1) << 8)] = True
                    sc = blk[2 + 64 + 8 + 32 + ib // 2]
                    codes.add(("sc", sc & 0xF))
                    codes.add(("sc", sc >> 4))
                else:
                    # IQ1_M: qs[l] | qh 3 bits at 4l; delta sign at 4l + 3; two scale codes per sub-block
                    qs = blk[4 * ib + l]
                    qh = struct.unpack_from("<H", blk, 32 + 2 * ib)[0]
                    seen[qs | (((qh >> (4 * l)) & 7) << 8)] = True
                    codes.add(("delta", (qh >> (4 * l + 3)) & 1))
                    sc = struct.unpack_from("<H", blk, 48 + 2 * (ib // 2))[0] >> (6 * (ib % 2))
                    codes.add(("sc", sc & 7))
                    codes.add(("sc", (sc >> 3) & 7))
    return all(seen), codes


def main():
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 65536
    only = set(sys.argv[3:])
    os.makedirs(out, exist_ok=True)
    for ty, (tid, bb) in TYPES.items():
        if only and ty not in only:
            continue
        gen = lcg(0x719 + tid)
        buf = bytearray(bb * n)
        for b in range(n):
            base = b * bb
            for i in range(bb):
                buf[base + i] = next(gen)
            d = D_BITS[b % len(D_BITS)]
            if ty == "IQ1_M":
                # no `d` field: nibble i of d is the high nibble of scales[1, 3, 5, 7]
                for i, nib in ((1, 0), (3, 4), (5, 8), (7, 12)):
                    o = base + 48 + i
                    buf[o] = (buf[o] & 0x0F) | (((d >> nib) & 0xF) << 4)
            else:
                struct.pack_into("<H", buf, base, d)
        ok, codes = coverage(ty, buf)
        n_codes = {"IQ2_XXS": 16, "IQ2_XS": 16, "IQ2_S": 16, "IQ1_S": 8, "IQ3_XXS": 16, "IQ3_S": 16,
                   "IQ1_M": 8}[ty]
        want = {("ls", c) for c in range(n_codes)} if ty in ("IQ2_XXS", "IQ3_XXS") else {
            ("sc", c) for c in range(n_codes)
        } | ({("delta", 0), ("delta", 1)} if ty in ("IQ1_S", "IQ1_M") else set())
        if ty == "IQ3_XXS":
            want |= {("sign", c) for c in range(128)}
        if not ok or not want <= codes:
            raise SystemExit(f"{ty}: coverage incomplete (grid all seen: {ok}, codes {sorted(codes)})")
        path = os.path.join(out, f"{ty}.synth.bin")
        with open(path, "wb") as f:
            f.write(buf)
        print(f"{ty} type {tid} blocks {n} bytes {len(buf)} sha256 {hashlib.sha256(buf).hexdigest()} grid-covered {ok} codes {len(codes)}")


if __name__ == "__main__":
    main()
