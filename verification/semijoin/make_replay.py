#!/usr/bin/env python3
"""Write the committed replay trace: driver inputs and their expected hits.

The expected hit count is computed here, from a Python set, so the trace is
not a copy of the driver's own output.

    make_replay.py > replay.tsv
"""
import sys

MAX = 2**64 - 1


def rows():
    even = [i * 2 for i in range(200)]
    holed = [i for i in range(200) if i != 100]
    far = [0, 1 << 40, 2 << 40, MAX]
    yield [], [0, 1, 64, MAX]
    yield [0], [0, 1]
    yield [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]
    yield list(range(8)), [0, 2, 4, 6, 8]
    yield [7, 7, 7], [7, 8, 9]
    yield [7, 7, 7, 9, 7], [7, 7, 8, 9]
    yield holed, holed + [100, 199, 200]
    yield even, even[:5] + [1, 3, 199]
    yield far, [0, 1, 1 << 40, (1 << 40) + 1, MAX]
    yield [MAX, MAX - 1], [MAX, MAX - 1, MAX - 2, 0]
    yield [MAX] * 5, [MAX, MAX - 1]
    yield list(range(64)), [63, 64, 65]
    yield list(range(65)), [64, 65, 66]
    yield [1 << 63, (1 << 63) + 2], [1 << 63, (1 << 63) + 1, (1 << 63) + 2]


def main() -> int:
    out = sys.stdout
    out.write("# build\tprobes\texpected hits\n")
    out.write("# The hit count is the number of probe occurrences whose key is a build key.\n")
    for build, probes in rows():
        members = set(build)
        expected = sum(1 for p in probes if p in members)
        out.write(
            "{}\t{}\t{}\n".format(
                " ".join(str(k) for k in build),
                " ".join(str(p) for p in probes),
                expected,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
