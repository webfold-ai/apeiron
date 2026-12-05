#!/usr/bin/env python3
"""A two-tier read: the order-5 count model plus one long-context level.

A fixed-order KN chain spends its budget on every intermediate order, and those orders are
sparse past about five bytes: the full chain degrades from 2.1954 at order 5 to 2.3204 at
order 7 and 2.4924 at order 9 (AGY's independent probe).  This script keeps the order-5
read as the base and adds one level at `--high 12` or `--high 32`:

    p_high(c|h) = max(c_high(h,c) - D, 0)/N_high(h) + (D*T_high(h)/N_high(h)) * p_5(c)

so the long context is used only when it is actually present, and the read is still a
proper distribution.  Frozen and streaming use the same protocol as the sweep.

Usage: kn_bridge.py CORPUS --high 12 [--high 32] [--base 5]
"""
import importlib.util
import os
import sys
import time

import numpy as np

# The probe file has a dated name, so it is loaded by path; the module parses argv at import.
_argv = sys.argv
sys.argv = ["kn-order"]
_spec = importlib.util.spec_from_file_location(
    "kn_order", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "2026-11-28-kn-order.py"))
kn_order = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kn_order)
sys.argv = _argv
ALPHA, load = kn_order.ALPHA, kn_order.load


class SparseTables(kn_order.Tables):
    """Only the orders in `keep` get a table; the rest are skipped."""

    def __init__(self, V, K, keep):
        self.V = V
        self.K = K
        self.keep = set(keep)
        self.cnt = {j: {} for j in self.keep}
        self.tot = {j: {} for j in self.keep}
        self.typ = {j: {} for j in self.keep}

    def fold_range(self, ids, lo, hi):
        cnt, tot, typ, K, keep = self.cnt, self.tot, self.typ, self.K, self.keep
        for i in range(lo, hi):
            c = ids[i]
            ctx = 0
            for j in range(2, K + 1):
                if i - j + 1 < 0:
                    break
                ctx = (ctx << 8) | ids[i - j + 1]
                if j not in keep:
                    continue
                key = (ctx << 8) | c
                old = cnt[j].get(key, 0)
                cnt[j][key] = old + 1
                tot[j][ctx] = tot[j].get(ctx, 0) + 1
                if old == 0:
                    typ[j][ctx] = typ[j].get(ctx, 0) + 1


def build(ids, lo, hi, V, keep):
    t = SparseTables(V, max(keep), keep)
    uni = {}
    for i in range(lo, hi):
        c = ids[i]
        uni[c] = uni.get(c, 0) + 1
    t.uni = uni
    t.uni_total = float(sum(uni.values()))
    t.fold_range(ids, lo, hi)
    return t


def read_high(t, ids, i, c, high, base, discounts):
    p = t.read(ids, i, c, base, discounts)
    ctx = 0
    for j in range(2, high + 1):
        ctx = (ctx << 8) | ids[i - j + 1]
    total = t.tot[high].get(ctx, 0)
    if total == 0:
        return p
    count = t.cnt[high].get((ctx << 8) | c, 0)
    d = discounts[high]
    return max(count - d, 0.0) / total + d * t.typ[high][ctx] / total * p


def score(ids, start, end, V, highs, base, discounts):
    n = end - start
    keep = list(range(2, base + 1)) + [h for h in highs if h > base]
    tables = build(ids, 2, start, V, keep)
    unseen = [tables.cnt[3].get(((ids[i - 1] << 16) | (ids[i - 2] << 8) | ids[i]), 0) == 0
              for i in range(start, end)]
    nu = sum(unseen)

    frozen = {}
    t0 = time.time()
    for high in highs:
        all_bits = 0.0
        un_bits = 0.0
        for k, i in enumerate(range(start, end)):
            p = read_high(tables, ids, i, ids[i], high, base, discounts)
            cost = -np.log2(max(p, 1e-300))
            all_bits += cost
            if unseen[k]:
                un_bits += cost
        frozen[high] = (all_bits / n, un_bits / max(nu, 1))
    frozen_s = time.time() - t0

    stream = {high: [0.0, 0.0] for high in highs}
    t0 = time.time()
    for k, i in enumerate(range(start, end)):
        c = ids[i]
        for high in highs:
            p = read_high(tables, ids, i, c, high, base, discounts)
            cost = -np.log2(max(p, 1e-300))
            stream[high][0] += cost
            if unseen[k]:
                stream[high][1] += cost
        tables.fold_range(ids, i, i + 1)
    stream_s = time.time() - t0
    out = {high: (frozen[high][0], frozen[high][1],
                  stream[high][0] / n, stream[high][1] / max(nu, 1)) for high in highs}
    return out, nu, n, frozen_s, stream_s, tables


def main():
    t0 = time.time()
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/tinyshakespeare.txt"
    highs = [int(sys.argv[i + 1]) for i, a in enumerate(sys.argv) if a == "--high"]
    if not highs:
        highs = [12, 32]
    base = 5
    if "--base" in sys.argv:
        base = int(sys.argv[sys.argv.index("--base") + 1])
    data, ids, V = load(path)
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
    keep = list(range(2, base + 1)) + [h for h in highs if h > base]
    print(f"file {path}: {n} B, V {V}, fit {n_fit}, calib {n_cal - n_fit}, test {n - n_cal}")
    print(f"base order {base}, high levels {highs}, kept tables {keep}")

    probe = build(ids, 2, n_cal, V, keep)
    discounts = {j: probe.discount(j) for j in keep}
    print("discounts:", {j: round(d, 4) for j, d in discounts.items()})
    print("frozen tables:", {j: len(probe.cnt[j]) for j in keep})

    out, nu, npos, frozen_s, stream_s, tables = score(ids, n_cal, n, V, highs, base, discounts)
    print(f"\n  {'high':<6}{'frozen':>9}{'stream':>9}{'f_unseen':>10}{'s_unseen':>10}")
    for high in highs:
        f, fu, s, su = out[high]
        print(f"  {high:<6}{f:9.4f}{s:9.4f}{fu:10.4f}{su:10.4f}")
    print(f"  unseen trigrams: {nu} of {npos} positions")
    print(f"tables after test:", {j: len(tables.cnt[j]) for j in keep})
    entries = sum(len(tables.cnt[j]) for j in keep)
    print(f"sparse entries: {entries} (~{32 * entries / 2**20:.2f} MiB at 32 B/entry)")
    print(f"wall: frozen {frozen_s:.2f} s, stream {stream_s:.2f} s, total {time.time()-t0:.2f} s")


if __name__ == "__main__":
    main()
