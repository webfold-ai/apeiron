#!/usr/bin/env python3
"""Does a packed count table cost bits? Count-prune vs gain-prune vs count quantisation.

Protocol matches bench/notes/2026-11-28-count-stream.md: 81 % fit, 9 % calibration folded
unscored, 10 % test scored, every byte predicted before it is folded, discounts from the
count-of-counts. Order 5, byte alphabet, Tiny Shakespeare.

The variants are applied to the frozen table built from fit+calibration:
  exact            no change
  count-prune      keep the M highest-count (context, symbol) pairs at the deepest level
  count-context    keep whole contexts, ranked by total count, until M pairs are kept
  gain-prune       keep whole contexts, ranked by their fit-time log-loss gain over the backoff
  count-quant      per-context 8-bit counts, rescaled by the context maximum

The pair and context count arms differ in the unit they rank: a pair cut can break a row, the
context cut cannot. The token table ranks whole contexts in both arms, so `count-context` is its
control and `count-prune` is the harsher row-breaking variant.

The streaming arm is the exact read; it is the reference the packed variants move away from.
"""
import math
import sys
import time

PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/tinyshakespeare.txt"
ORDER = int(sys.argv[2]) if len(sys.argv) > 2 else 5
ALPHA = 0.1


def load(path):
    raw = open(path, "rb").read()
    vocab = sorted(set(raw))
    b2i = {b: i for i, b in enumerate(vocab)}
    ids = [b2i[b] for b in raw]
    return ids, len(vocab)


def fold(ids, order, tables, start, end):
    """Fold ids[start:end] into every level whose context is complete."""
    for t in range(start, end):
        for j in range(1, order + 1):
            if t - j + 1 < 0:
                continue
            h = tuple(ids[t - j + 1:t]) if j > 1 else ()
            c = ids[t]
            row = tables[j].setdefault(h, {})
            row[c] = row.get(c, 0) + 1


def derive(tables, order):
    d = [0.0] * (order + 1)
    for j in range(2, order + 1):
        n1 = n2 = 0
        for row in tables[j].values():
            for k in row.values():
                if k == 1:
                    n1 += 1
                elif k == 2:
                    n2 += 1
        d[j] = min(0.9, max(0.1, n1 / (n1 + 2 * n2))) if n1 else 0.5
    return d


def stats(tables, order):
    total = [dict() for _ in range(order + 1)]
    types = [dict() for _ in range(order + 1)]
    for j in range(1, order + 1):
        for h, row in tables[j].items():
            total[j][h] = sum(row.values())
            types[j][h] = len(row)
    return total, types


def read(ids, t, order, tables, total, types, d, V, counts=None):
    uni = tables[1].get((), {})
    n1 = total[1].get((), 0) or 1
    p = (uni.get(ids[t], 0) + ALPHA) / (n1 + ALPHA * V)
    for j in range(2, order + 1):
        if t - j + 1 < 0:
            break
        h = tuple(ids[t - j + 1:t])
        row = tables[j].get(h)
        if not row:
            continue
        n = total[j][h]
        if n <= 0:
            continue
        k = row.get(ids[t], 0)
        p = max(k - d[j], 0.0) / n + (d[j] * types[j][h] / n) * p
    return p


def score(ids, order, tables, total, types, d, V, start, end, counts, streaming):
    bits = 0.0
    n = 0
    for t in range(max(start, order - 1), end):
        p = read(ids, t, order, tables, total, types, d, V, counts)
        bits -= math.log2(max(p, 1e-300))
        n += 1
        if streaming:
            for j in range(1, order + 1):
                if t - j + 1 < 0:
                    continue
                h = tuple(ids[t - j + 1:t]) if j > 1 else ()
                c = ids[t]
                row = tables[j].setdefault(h, {})
                if c not in row:
                    row[c] = 0
                    types[j][h] = types[j].get(h, 0) + 1
                row[c] += 1
                total[j][h] = total[j].get(h, 0) + 1
    return bits, n


def gain_order(tables, total, types, d, order, V, fit_from, fit_to, ids):
    """Per-context fit-time gain of the deepest level over its backoff."""
    j = order
    gains = {}
    for t in range(max(fit_from, order - 1), fit_to):
        h = tuple(ids[t - j + 1:t])
        row = tables[j].get(h)
        if not row:
            continue
        # backoff is the order-(j-1) interpolated read, computed with the same recursion
        p = read(ids, t, j - 1, tables, total, types, d, V, 0)
        n = total[j][h]
        k = row.get(ids[t], 0)
        p_full = max(k - d[j], 0.0) / n + (d[j] * types[j][h] / n) * p
        if p > 0 and p_full > 0:
            gains[h] = gains.get(h, 0.0) + math.log(p_full / p)
    return gains


def keep_count(tables, total, types, order, budget):
    j = order
    pairs = []
    for h, row in tables[j].items():
        for c, k in row.items():
            pairs.append((k, h, c))
    pairs.sort(reverse=True)
    kept = pairs[:budget]
    new = {}
    for _, h, c in kept:
        new.setdefault(h, {})[c] = tables[j][h][c]
    tables[j] = new


def keep_count_context(tables, total, types, order, budget):
    j = order
    ranked = sorted(tables[j].items(), key=lambda kv: -sum(kv[1].values()))
    new = {}
    used = 0
    for h, row in ranked:
        if used + len(row) > budget:
            continue
        new[h] = row
        used += len(row)
        if used >= budget:
            break
    tables[j] = new


def keep_gain(tables, total, types, order, budget, gains):
    j = order
    ranked = sorted(gains.items(), key=lambda kv: -kv[1])
    new = {}
    used = 0
    for h, _ in ranked:
        size = len(tables[j][h])
        if used + size > budget:
            continue
        new[h] = tables[j][h]
        used += size
        if used >= budget:
            break
    tables[j] = new


def quantise(tables, order, bits):
    j = order
    levels = (1 << bits) - 1
    for h, row in tables[j].items():
        top = max(row.values())
        for c, k in row.items():
            q = max(1, round(k * levels / top))
            row[c] = max(1, round(q * top / levels))


def main():
    ids, V = load(PATH)
    n = len(ids)
    fit_end = int(0.81 * n)
    cal_end = int(0.90 * n)
    print(f"bytes={n} vocab={V} order={ORDER} fit={fit_end} cal={cal_end - fit_end} test={n - cal_end}")

    t0 = time.time()
    tables = [dict() for _ in range(ORDER + 1)]
    fold(ids, ORDER, tables, 0, fit_end)
    fold(ids, ORDER, tables, fit_end, cal_end)
    d = derive(tables, ORDER)
    total, types = stats(tables, ORDER)
    print("fit", round(time.time() - t0, 1), "s; entries", [len(tables[j]) for j in range(1, ORDER + 1)])
    pairs5 = sum(len(r) for r in tables[ORDER].values())
    print("deepest-level pairs", pairs5, "discounts", [round(d[j], 4) for j in range(2, ORDER + 1)])

    bits, cnt = score(ids, ORDER, tables, total, types, d, V, cal_end, n, sum(total[1].values()), False)
    print(f"exact frozen   {bits / cnt:.4f} b/B")
    import copy

    bits, cnt = score(ids, ORDER, copy.deepcopy(tables), total, types, d, V, cal_end, n, sum(total[1].values()), True)
    print(f"exact streaming {bits / cnt:.4f} b/B")

    g = gain_order(tables, total, types, d, ORDER, V, 0, fit_end, ids)
    for frac in (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75):
        budget = int(pairs5 * frac)
        for name, fn in (
            ("count", keep_count),
            ("cctx", keep_count_context),
            ("gain", keep_gain),
        ):
            tb = copy.deepcopy(tables)
            if name == "count":
                fn(tb, total, types, ORDER, budget)
            elif name == "cctx":
                fn(tb, total, types, ORDER, budget)
            else:
                fn(tb, total, types, ORDER, budget, g)
            tt, ty = stats(tb, ORDER)
            kept = sum(len(r) for r in tb[ORDER].values())
            bits, cnt = score(ids, ORDER, tb, tt, ty, d, V, cal_end, n, sum(tt[1].values()), False)
            print(f"prune {name:5s} {frac:.0%} kept {kept:6d}/{pairs5}  {bits / cnt:.4f} b/B")

    for bits_per in (8, 4, 2):
        tb = copy.deepcopy(tables)
        quantise(tb, ORDER, bits_per)
        tt, ty = stats(tb, ORDER)
        bits, cnt = score(ids, ORDER, tb, tt, ty, d, V, cal_end, n, sum(tt[1].values()), False)
        print(f"quant {bits_per:2d}-bit   {bits / cnt:.4f} b/B")


if __name__ == "__main__":
    main()
