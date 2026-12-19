#!/usr/bin/env python3
"""Count attention with a rarity selector.

Cell = (key length, query offset, read offset). A cell fires when its key occurs earlier in the
document; it predicts the token at read offset delta past that occurrence. Precision alone lets
common local n-grams drown the pointer, so precision is conditioned on the key's rarity bucket and
the head attends to the single most informative firing cell.
"""
import bisect
import math
import struct
import sys
from collections import Counter

GRID = [(k, rho, delta) for k in (1, 2) for rho in range(1, 13) for delta in range(1, 7)]
BUCKETS = [(0, 10), (10, 100), (100, 1000), (1000, 3000), (3000, 10000), (10000, 30000), (30000, 100000), (100000, 1 << 62)]
EPS = 0.15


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


def bucket(count):
    for index, (lo, hi) in enumerate(BUCKETS):
        if lo <= count < hi:
            return index
    return len(BUCKETS) - 1


def index_doc(doc):
    where = {}
    for pos in range(len(doc)):
        for keylen in (1, 2):
            if pos + keylen <= len(doc):
                where.setdefault(tuple(doc[pos : pos + keylen]), []).append(pos)
    return where


def fires(doc, where, t):
    out = []
    for keylen, rho, delta in GRID:
        start = t - rho - keylen + 1
        end = t - rho + 1
        if start < 0:
            continue
        key = tuple(doc[start:end])
        positions = where.get(key)
        if not positions:
            continue
        cut = bisect.bisect_left(positions, start)
        if cut == 0:
            continue
        i = positions[cut - 1]
        pos = i + keylen - 1 + delta
        if pos < t:
            out.append(((keylen, rho, delta), key, doc[pos]))
    return out


train = read_tok(sys.argv[1] + "/train.tok")
near = read_tok(sys.argv[1] + "/near.tok")
far = read_tok(sys.argv[1] + "/far.tok")

uni = Counter()
bigrams = Counter()
for doc in train:
    uni.update(doc)
    bigrams.update(zip(doc, doc[1:]))
total = sum(uni.values())


def key_count(key):
    return uni[key[0]] if len(key) == 1 else bigrams.get(key, 0)


hits = Counter()
counts = Counter()
for doc in train:
    where = index_doc(doc)
    for t in range(6, len(doc), 8):
        y = doc[t]
        for cell, key, cand in fires(doc, where, t):
            slot = (cell, bucket(key_count(key)))
            counts[slot] += 1
            hits[slot] += cand == y

precision = {slot: (hits[slot] + 0.5) / (counts[slot] + 1.0) for slot in counts}
print(f"fit positions, {len(precision)} (cell, bucket) slots")
for slot, p in sorted(precision.items(), key=lambda kv: -kv[1])[:6]:
    print(f"  cell k{slot[0][0]} rho {slot[0][1]:2d} delta {slot[0][2]}, bucket {slot[1]}: "
          f"precision {p:.3f}, fires {counts[slot]}")


def evaluate(docs, side):
    vocab_size = len(uni)
    uniform = 1.0 / vocab_size
    bits = []
    right = 0
    for doc in docs[len(docs) // 2 :]:
        if len(doc) < 16:
            continue
        t = len(doc) - 2
        y = doc[t]
        where = index_doc(doc)
        best = None
        for cell, key, cand in fires(doc, where, t):
            slot = (cell, bucket(key_count(key)))
            p = precision.get(slot, 0.05)
            rarity = -math.log2(max(key_count(key), 1) / total)
            score = rarity + math.log2(max(p, 1e-6))
            if best is None or score > best[0]:
                best = (score, cand, p)
        if best is None:
            p = uniform
        else:
            _, cand, prec = best
            right += cand == y
            p = prec if cand == y else (1.0 - prec) / (vocab_size - 1)
        p = (1.0 - EPS) * p + EPS * uniform
        bits.append(-math.log2(p))
    mean = sum(bits) / len(bits)
    print(f"{side}: {len(bits)} answers, mean {mean:.4f} bits, top-1 {right}/{len(bits)}")


evaluate(near, "near")
evaluate(far, "far")
