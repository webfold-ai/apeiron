#!/usr/bin/env python3
"""Bound the corpus suffix-match (infini-gram) expert on TinyStories.

Story-level retrieval by opening tokens failed (1.6% positional copy). This probe asks the
sharper question: at a held-out position, does the last k tokens occur in the training corpus,
and what does the corpus's continuation distribution cost on the true next token? It is the
ceiling of an infinite-gram expert before the suffix index is built.

Coverage is the fraction of queried positions with at least one k-gram occurrence; accuracy is
the top continuation's hit rate; bits is the smoothed copy distribution against the true token,
with the global unigram as the backoff and the same unigram's bits on the same positions.
"""

import argparse
import math

import numpy as np

MAX = np.uint32(0xFFFFFFFF)
BASE = np.uint64(1_000_003)
GOLDEN = np.uint64(0x9E37_79B9_7F4A_7C15)


def docs_of(array, limit):
    cut = np.flatnonzero(array == MAX)[:limit]
    starts = np.concatenate(([0], cut[:-1] + 1))
    ends = cut
    keep = ends > starts
    return list(zip(starts[keep].tolist(), ends[keep].tolist()))


def hashes(tokens, k):
    """Every k-gram hash, in position order, uint64 wraparound."""
    n = tokens.size - k + 1
    out = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        out = out * BASE + tokens[j : n + j].astype(np.uint64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--train-docs", type=int, default=200_000)
    ap.add_argument("--val-docs", type=int, default=2000)
    ap.add_argument("--probe", type=int, default=800)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lam", type=float, default=4.0)
    args = ap.parse_args()

    raw_train = np.memmap(args.train, dtype="<u4", mode="r")
    raw_valid = np.memmap(args.valid, dtype="<u4", mode="r")
    train_ranges = docs_of(raw_train, args.train_docs + 1)
    val_ranges = docs_of(raw_valid, args.val_docs)
    train = np.asarray(raw_train[: train_ranges[-1][1]])
    valid = np.asarray(raw_valid[: val_ranges[-1][1]])
    body = train[train != MAX]
    vocab = int(body.max()) + 1
    counts = np.bincount(body.astype(np.int64), minlength=vocab).astype(np.float64)
    q = (counts + 0.5) / (counts.sum() + 0.5 * vocab)
    print(f"vocab {vocab} train tokens {body.size} val docs {len(val_ranges)}", flush=True)

    # Index every k-gram in the training prefix: hash -> position of the k-gram's last token.
    # Boundaries are excluded so a match never spans two stories. Sorting once turns query into
    # a binary search over the whole range, so the whole train prefix is indexed.
    all_h = hashes(train.astype(np.uint64), args.k)
    sep = (train == MAX).astype(np.int64)
    prefix = np.concatenate(([0], np.cumsum(sep)))
    invalid = (prefix[args.k :] - prefix[: -args.k]) > 0
    keep = ~invalid
    h = all_h[keep]
    pos = (np.flatnonzero(keep) + (args.k - 1)).astype(np.uint32)
    order = np.argsort(h)
    h = h[order]
    pos = pos[order]
    print(f"indexed {h.size} {args.k}-grams", flush=True)

    coverage = 0
    hit = 0
    queries = 0
    bits_copy = 0.0
    bits_uni = 0.0
    n_match_hist = [0, 0, 0, 0, 0]

    for doc in range(min(args.probe, len(val_ranges))):
        start, end = val_ranges[doc]
        if end - start <= args.k + 8:
            continue
        for t in range(start + args.k, end, args.stride):
            key = np.uint64(0)
            for j in range(args.k):
                key = key * BASE + np.uint64(valid[t - args.k + j])
            left = np.searchsorted(h, key, side="left")
            right = np.searchsorted(h, key, side="right")
            queries += 1
            y = int(valid[t])
            bits_uni += -math.log2(q[y])
            if right == left:
                bits_copy += -math.log2(q[y])
                continue
            coverage += 1
            take = min(int(right - left), 8)
            n_match_hist[min(take, 4)] += 1
            nxt = train[pos[left : left + take].astype(np.int64) + 1]
            nxt = nxt[nxt != MAX].astype(np.int64)
            if nxt.size == 0:
                bits_copy += -math.log2(q[y])
                continue
            counts_y = np.bincount(nxt, minlength=vocab).astype(np.float64)
            total = counts_y.sum()
            p = (counts_y[y] + args.lam * q[y]) / (total + args.lam)
            bits_copy += -math.log2(p)
            hit += int(counts_y.argmax() == y)

    if queries == 0:
        print("no queries")
        return
    print(f"queries {queries} coverage {coverage / queries:.4f}")
    print(f"top-1 copy accuracy {hit / max(coverage, 1):.4f} over covered positions")
    print(f"unigram {bits_uni / queries:.4f} bits/token")
    print(f"copy    {bits_copy / queries:.4f} bits/token")
    print(f"delta   {(bits_uni - bits_copy) / queries:+.4f} bits/token")
    print(f"match-count histogram {n_match_hist} (capped at 4)")


if __name__ == "__main__":
    main()
