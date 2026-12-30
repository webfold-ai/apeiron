#!/usr/bin/env python3
"""The synthetic block stream of the Q5_K as-stored probe (item 726).

Writes a raw concatenation of N `block_q5_K` (176 B: `f16 d`, `f16 dmin`, `scales[12]`, `qh[32`,
`qs[128]`, the layout of ggml-common.h at af6528e) in which every sub-block position sees every
six-bit `(scale, min)` pair, every lane every five-bit code, and `d`/`dmin` every pair of nine
finite `f16` values (normal, subnormal, negative, maximal, tiny); the code bytes come from an LCG.
The script asserts that coverage before writing and prints the stream's sha256. Both oracles read
the same file: llama.cpp's `dequantize_row_q5_K` through `tools/item719-llama-oracle.c --stream`,
and the Rust probe through the staged `Q5_K_RAW` input of `nous/tests/q5_k_chart_native_pin.rs`.

    python3 tools/item726-q5k-synth.py <out-dir> [blocks]
"""
import hashlib
import os
import struct
import sys

QK = 256
BB = 176
# d / dmin as f16 bits: 0.5, the smallest subnormal, -1.0, the largest finite, 2^-14 (smallest
# normal), 0.33325 (a plain fraction), -14.0, 1024.0, 1.0 - the item 719 list (0xCB00 is -14.0)
D_BITS = [0x3800, 0x0001, 0xBC00, 0x7BFF, 0x0400, 0x3555, 0xCB00, 0x6800, 0x3C00]


def lcg(seed):
    s = seed
    while True:
        s = (s * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
        yield (s >> 33) & 0xFF


def scale_min(blk, j):
    """get_scale_min_k4 on the block's 12 scale bytes."""
    q = blk[4:16]
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def pack_scale_min(blk, j, sc, m):
    """The packing quantize_row_q5_K_impl writes (ggml-quants.c at af6528e), in place at `blk[4..16]`."""
    if j < 4:
        blk[4 + j] = sc
        blk[4 + j + 4] = m
    else:
        blk[4 + j + 4] = (sc & 0xF) | ((m & 0xF) << 4)
        blk[4 + j - 4] |= (sc >> 4) << 6
        blk[4 + j] |= (m >> 4) << 6


def main():
    out_dir = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 65536
    if n % 4096 or n < 4096:
        raise SystemExit("blocks must be a positive multiple of 4096 (every (scale, min) pair)")
    stream = bytearray()
    for b in range(n):
        blk = bytearray(BB)
        struct.pack_into("<HH", blk, 0, D_BITS[b % 9], D_BITS[(b // 9) % 9])
        c = b & 4095
        for j in range(8):
            pack_scale_min(blk, j, (c + j) & 63, (c >> 6) & 63)
        stream += blk
    rand = lcg(0x5EAD_5EED_5A5B_1EAF)
    for b in range(n):
        stream[b * BB + 16 : (b + 1) * BB] = bytes(next(rand) for _ in range(160))  # qh[32], qs[128]
    # coverage: every (sc, m) pair at every position, every 5-bit code at every lane, every (d, dmin)
    pairs = [set() for _ in range(8)]
    lane_codes = [set() for _ in range(256)]
    dd = set()
    for b in range(n):
        blk = stream[b * BB : (b + 1) * BB]
        d, dm = struct.unpack_from("<HH", blk, 0)
        dd.add((d, dm))
        for j in range(8):
            pairs[j].add(scale_min(blk, j))
        for p in range(4):
            for l in range(32):
                qh, ql = blk[16 + l], blk[48 + 32 * p + l]
                lane_codes[64 * p + l].add((ql & 0xF) | (((qh >> (2 * p)) & 1) << 4))
                lane_codes[64 * p + 32 + l].add((ql >> 4) | (((qh >> (2 * p + 1)) & 1) << 4))
    assert all(len(s) == 4096 for s in pairs), "a position misses a (scale, min) pair"
    assert all(len(s) == 32 for s in lane_codes), "a lane misses a 5-bit code"
    assert len(dd) == 81, "the (d, dmin) pairs"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "Q5_K.synth.bin")
    with open(path, "wb") as f:
        f.write(stream)
    print(f"{path} blocks {n} bytes {len(stream)} sha256 {hashlib.sha256(stream).hexdigest()}")


if __name__ == "__main__":
    main()
