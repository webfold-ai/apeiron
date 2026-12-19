"""Print the version-2 section count, weight count and storage rate of a `.nqp` pack."""

import os
import struct
import sys

for path in sys.argv[1:]:
    with open(path, "rb") as f:
        f.read(8)
        version, _header, layers, _kinds, sections, _res = struct.unpack("<6I", f.read(24))
        weights = 0
        bits = 0
        for _ in range(sections):
            layer, kind, out, inn, rank, u_words, v_words, salient = struct.unpack(
                "<8I", f.read(32)
            )
            weights += out * inn
            bits += 32 * (out * u_words + rank * v_words)
            bits += 16 * (inn + rank + out + out * salient)
            bits += 32 * salient
            stored = 4 * (out * u_words + rank * v_words)
            stored += 2 * (inn + rank + out + out * salient)
            stored += 4 * salient
            f.seek(stored, 1)
    print(
        f"{path}: version={version} layers={layers} sections={sections} "
        f"weights={weights} bytes={os.path.getsize(path)} b/w={bits / weights:.6f}"
    )
