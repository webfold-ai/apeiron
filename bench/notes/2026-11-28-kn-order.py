#!/usr/bin/env python3
"""Interpolated absolute discounting at orders 3..K over byte contexts.

The same protocol as `2026-11-28-count-stream.py`: 81 % fit, 9 % calibration folded
unscored, 10 % test scored; every byte is predicted before it is folded.  This script
generalises the order so one run can ask whether the count lane reaches the attention
number when the compute budget buys table order instead of training steps.

The read at order j is the interpolated form over the lower order:

    p_j(c|h) = max(c_j(h,c) - D_j, 0)/N_j(h) + (D_j * T_j(h)/N_j(h)) * p_{j-1}(c|h')

with p_1 the add-alpha unigram and D_j = n1/(n1 + 2 n2) over that order's count table.

Usage: kn_order.py CORPUS [max_order] [--orders 3,4,5,6]
"""
import sys
import time
import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/tinyshakespeare.txt"
MAX_ORDER = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 6
if "--orders" in sys.argv:
    ORDERS = [int(x) for x in sys.argv[sys.argv.index("--orders") + 1].split(",")]
else:
    ORDERS = list(range(3, MAX_ORDER + 1))
ALPHA = 0.1


def load(path):
    data = np.fromfile(path, dtype=np.uint8)
    vocab = np.unique(data)
    V = len(vocab)
    b2i = np.full(256, -1, dtype=np.int32)
    for i, b in enumerate(vocab):
        b2i[b] = i
    return data, [int(x) for x in b2i[data]], V


class Tables:
    """Counts, context totals and distinct successors for orders 2..K."""

    def __init__(self, V, K):
        self.V = V
        self.K = K
        self.cnt = [None] * (K + 1)
        self.tot = [None] * (K + 1)
        self.typ = [None] * (K + 1)
        for j in range(2, K + 1):
            self.cnt[j] = {}
            self.tot[j] = {}
            self.typ[j] = {}

    def fold_range(self, ids, lo, hi):
        """Fold trigram-or-longer observations ending at positions lo..hi-1."""
        cnt, tot, typ, K = self.cnt, self.tot, self.typ, self.K
        for i in range(lo, hi):
            c = ids[i]
            ctx = 0
            for j in range(2, K + 1):
                if i - j + 1 < 0:
                    break
                ctx = (ctx << 8) | ids[i - j + 1]
                key = (ctx << 8) | c
                cj, tj, yj = cnt[j], tot[j], typ[j]
                old = cj.get(key, 0)
                cj[key] = old + 1
                tj[ctx] = tj.get(ctx, 0) + 1
                if old == 0:
                    yj[ctx] = yj.get(ctx, 0) + 1

    def discount(self, j):
        n1 = n2 = 0
        for v in self.cnt[j].values():
            if v == 1:
                n1 += 1
            elif v == 2:
                n2 += 1
        if n1 == 0:
            return 0.5
        return float(np.clip(n1 / (n1 + 2 * n2), 0.1, 0.9))

    def p1(self, c):
        return (self.uni.get(c, 0) + ALPHA) / (self.uni_total + ALPHA * self.V)

    def read(self, ids, i, c, order, discounts):
        p = self.p1(c)
        ctx = 0
        for j in range(2, order + 1):
            ctx = (ctx << 8) | ids[i - j + 1]
            total = self.tot[j].get(ctx, 0)
            if total == 0:
                continue
            count = self.cnt[j].get((ctx << 8) | c, 0)
            d = discounts[j]
            p = max(count - d, 0.0) / total + d * self.typ[j][ctx] / total * p
        return p


def build(ids, lo, hi, V, K):
    t = Tables(V, K)
    uni = {}
    for i in range(lo, hi):
        c = ids[i]
        uni[c] = uni.get(c, 0) + 1
    t.uni = uni
    t.uni_total = float(sum(uni.values()))
    t.fold_range(ids, lo, hi)
    return t


def score(ids, start, end, V, K, orders, discounts):
    n = end - start
    # Frozen: tables from the prefix, no updates. The unseen-trigram stratum is fixed by this
    # table, so both arms are compared on the same positions.
    tables = build(ids, 2, start, V, K)
    unseen = [tables.cnt[3].get(((ids[i - 1] << 16) | (ids[i - 2] << 8) | ids[i]), 0) == 0
              for i in range(start, end)]
    nu = sum(unseen)
    frozen = {}
    t0 = time.time()
    for order in orders:
        all_bits = 0.0
        un_bits = 0.0
        for k, i in enumerate(range(start, end)):
            p = tables.read(ids, i, ids[i], order, discounts)
            cost = -np.log2(max(p, 1e-300))
            all_bits += cost
            if unseen[k]:
                un_bits += cost
        frozen[order] = (all_bits / n, un_bits / max(nu, 1))
    frozen_s = time.time() - t0

    # Streaming: one more pass, predict then fold every test byte.
    tables = build(ids, 2, start, V, K)
    stream = {order: [0.0, 0.0] for order in orders}
    t0 = time.time()
    for k, i in enumerate(range(start, end)):
        c = ids[i]
        for order in orders:
            p = tables.read(ids, i, c, order, discounts)
            cost = -np.log2(max(p, 1e-300))
            stream[order][0] += cost
            if unseen[k]:
                stream[order][1] += cost
        tables.fold_range(ids, i, i + 1)
    stream_s = time.time() - t0
    out = {order: (frozen[order][0], frozen[order][1],
                   stream[order][0] / n, stream[order][1] / max(nu, 1))
           for order in orders}
    return out, nu, n, frozen_s, stream_s, tables


def main():
    t0 = time.time()
    data, ids, V = load(PATH)
    n = len(ids)
    if "--shuffle-blocks" in sys.argv:
        block = 64
        blocks = n // block
        perm = np.random.default_rng(7).permutation(blocks)
        ids = [int(x) for x in np.concatenate(
            [ids[k * block:(k + 1) * block] for k in perm] + [ids[blocks * block:]]
        )]
        print(f"block-shuffled: {blocks} blocks of {block} B, seed 7")
    n_fit = int(0.81 * n)
    n_cal = int(0.90 * n)
    K = min(MAX_ORDER, 7)
    print(f"file {PATH}: {n} B, V {V}, fit {n_fit}, calib {n_cal - n_fit}, test {n - n_cal}, "
          f"max order {K}")
    probe = Tables(V, K)
    probe.uni = {}
    for i in range(2, n_cal):
        probe.uni[ids[i]] = probe.uni.get(ids[i], 0) + 1
    probe.uni_total = float(sum(probe.uni.values()))
    probe.fold_range(ids, 2, n_cal)
    discounts = {j: probe.discount(j) for j in range(2, K + 1)}
    print("discounts:", {j: round(d, 4) for j, d in discounts.items()})
    print("frozen tables:", {j: len(probe.cnt[j]) for j in range(2, K + 1)})

    out, nu, npos, frozen_s, stream_s, tables = score(ids, n_cal, n, V, K, ORDERS, discounts)
    print(f"\n  {'order':<6}{'frozen':>9}{'stream':>9}{'f_unseen':>10}{'s_unseen':>10}")
    for order in ORDERS:
        f, fu, s, su = out[order]
        print(f"  {order:<6}{f:9.4f}{s:9.4f}{fu:10.4f}{su:10.4f}")
    print(f"  unseen trigrams: {nu} of {npos} positions")
    print(f"\ntables after test:", {j: len(tables.cnt[j]) for j in range(2, K + 1)})
    entries = sum(len(tables.cnt[j]) for j in range(2, K + 1))
    print(f"sparse entries 2..{K}: {entries} (~{32 * entries / 2**20:.2f} MiB at 32 B/entry)")
    print(f"wall: build+score frozen {frozen_s:.2f} s, stream {stream_s:.2f} s, total {time.time()-t0:.2f} s")


if __name__ == "__main__":
    main()
