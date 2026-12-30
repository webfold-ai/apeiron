#!/usr/bin/env python3
"""The synthetic Q8_0 stream for the item 727 oracle: 65,536 blocks of 34 bytes, block `i` carrying
the f16 scale bits `i` with every exponent field from 24 up moved down by 8 (the scales above
511.75, whose -128·d is no f16, and the 512 non-finite patterns become finite), and code `j` of
lane `j` the int8 byte of `(7·i + 17·j + (i >> 8)) mod 256`.

Coverage, asserted before writing: every finite f16 scale the pack admits (exponent field 0..23,
both signs: 49,152 values) appears, and over the stream every (lane, code) pair appears 256 times.
The bytes are the ones `nous::gpu::decode::pack::q8_0_synthetic_stream` builds, so the Rust pin
and `tools/item719-llama-oracle.c --stream` score the same stream.

    item727-q8-synth.py <out.bin>        writes 2,228,224 bytes and prints the sha256
"""
import hashlib
import struct
import sys

BLOCKS = 65_536
QK = 32
BB = 34


def scale_bits(i: int) -> int:
    h = i & 0xFFFF
    e = (h >> 10) & 0x1F
    if e >= 24:
        return (h & 0x83FF) | ((e - 8) << 10)
    return h


def build() -> bytes:
    raw = bytearray(BLOCKS * BB)
    for i in range(BLOCKS):
        o = i * BB
        raw[o:o + 2] = struct.pack("<H", scale_bits(i))
        for j in range(QK):
            raw[o + 2 + j] = (7 * i + 17 * j + (i >> 8)) & 0xFF
    return bytes(raw)


def main() -> None:
    raw = build()
    # coverage
    scales = {scale_bits(i) for i in range(BLOCKS)}
    admitted = {h for h in range(0x10000) if (h >> 10) & 0x1F <= 23}
    assert admitted <= scales, "every admitted f16 scale appears"
    assert all((h >> 10) & 0x1F <= 23 for h in scales), "no scale above 511.75, none non-finite"
    pairs = set()
    for i in range(BLOCKS):
        for j in range(QK):
            pairs.add((j, (7 * i + 17 * j + (i >> 8)) & 0xFF))
    assert len(pairs) == QK * 256, "every (lane, code) pair appears"
    out = sys.argv[1]
    with open(out, "wb") as f:
        f.write(raw)
    print(f"{out} {len(raw)} B sha256 {hashlib.sha256(raw).hexdigest()} blocks {BLOCKS}")


if __name__ == "__main__":
    main()
