#!/usr/bin/env python3
"""The synthetic exhaustive block stream of the IQ2/IQ1 carriers (item 719).

Writes, per type, a raw concatenation of N blocks whose code fields come from an LCG and whose
`f16` scale `d` cycles through a fixed list of finite values (normal, subnormal, negative, maximal,
tiny). Every lattice index of the type's grid and every scale code is reachable; the script asserts
coverage of both before writing, and prints the sha256 of each stream. Both oracles read the same
file: llama.cpp's `dequantize_row_*` through `tools/item719-llama-oracle.c --stream`, and the Rust
carrier through the staged `IQ2_XXS_RAW`/`IQ2_XS_RAW`/`IQ2_S_RAW`/`IQ1_S_RAW` test inputs.

    python3 tools/item719-iq-synth.py <out-dir> [blocks-per-type]
"""
import hashlib
import os
import struct
import sys

TYPES = {"IQ2_XXS": (16, 66), "IQ2_XS": (17, 74), "IQ2_S": (22, 82), "IQ1_S": (19, 50)}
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
    n_grid = {"IQ2_XXS": 256, "IQ2_XS": 512, "IQ2_S": 1024, "IQ1_S": 2048}[ty]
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
                else:
                    qs = blk[2 + 4 * ib + l]
                    qh = struct.unpack_from("<H", blk, 2 + 32 + 2 * ib)[0]
                    seen[qs | (((qh >> (3 * l)) & 7) << 8)] = True
                    codes.add(("sc", (qh >> 12) & 7))
                    codes.add(("delta", (qh >> 15) & 1))
    return all(seen), codes


def main():
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 65536
    os.makedirs(out, exist_ok=True)
    for ty, (tid, bb) in TYPES.items():
        gen = lcg(0x719 + tid)
        buf = bytearray(bb * n)
        for b in range(n):
            base = b * bb
            for i in range(bb):
                buf[base + i] = next(gen)
            struct.pack_into("<H", buf, base, D_BITS[b % len(D_BITS)])
        ok, codes = coverage(ty, buf)
        n_codes = {"IQ2_XXS": 16, "IQ2_XS": 16, "IQ2_S": 16, "IQ1_S": 8}[ty]
        want = {("ls", c) for c in range(n_codes)} if ty == "IQ2_XXS" else {
            ("sc", c) for c in range(n_codes)
        } | ({("delta", 0), ("delta", 1)} if ty == "IQ1_S" else set())
        if not ok or not want <= codes:
            raise SystemExit(f"{ty}: coverage incomplete (grid all seen: {ok}, codes {sorted(codes)})")
        path = os.path.join(out, f"{ty}.synth.bin")
        with open(path, "wb") as f:
            f.write(buf)
        print(f"{ty} type {tid} blocks {n} bytes {len(buf)} sha256 {hashlib.sha256(buf).hexdigest()} grid-covered {ok} codes {len(codes)}")


if __name__ == "__main__":
    main()
