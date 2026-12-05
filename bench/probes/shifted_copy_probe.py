#!/usr/bin/env python3
"""Shifted copy keyed on the referent.

The name is two tokens. For each key length (1 = the low digit alone, 2 = both digits), find the
most recent earlier occurrence of that key in the document and read at a fixed distance past it.
A cell that hits in both `near` and `far` is a content match, not a recency artifact.
"""
import struct
import sys


def read_tok(path):
    raw = open(path, "rb").read()
    ids = struct.unpack(f"<{len(raw) // 4}I", raw)
    docs, cur = [], []
    for token in ids:
        if token == 0xFFFFFFFF:
            docs.append(cur)
            cur = []
        else:
            cur.append(token)
    if cur:
        docs.append(cur)
    return docs


docs = read_tok(sys.argv[1])
docs = docs[len(docs) // 2 :]
hits, n = {}, 0
for d in docs:
    if len(d) < 16:
        continue
    t = len(d) - 2
    y = d[t]
    n += 1
    for keylen in (1, 2):
        for rho in range(5, 12):
            end = t - rho + 1  # key occupies [end-keylen, end)
            start = end - keylen
            if start < 1:
                continue
            key = d[start:end]
            for i in range(start - 1, -1, -1):
                if d[i : i + keylen] == key:
                    for delta in range(1, 7):
                        pos = i + keylen - 1 + delta
                        if pos < t and d[pos] == y:
                            hits[(keylen, rho, delta)] = hits.get((keylen, rho, delta), 0) + 1
                    break

print(f"docs {n}")
for (keylen, rho, delta), v in sorted(hits.items(), key=lambda kv: -kv[1])[:14]:
    print(f"key {keylen} rho {rho:2d} delta {delta}: {v:4d} docs, {v / n:.3f}")
