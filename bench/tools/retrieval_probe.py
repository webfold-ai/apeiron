#!/usr/bin/env python3
"""Bound the value of story retrieval on TinyStories before building it into the mixture.

The count model has no smooth generalization over unseen contexts. This probe asks whether an
episodic index over the 2.1M training stories supplies that signal: retrieve the top-k stories by
rare-cue overlap with the held-out prefix, then predict the held-out continuation from their
token counts. It reports bits/token for the global unigram, the document's own prefix cache, the
retrieved cache, and both, plus the same-position copy accuracy of the top-1 neighbour.

Nothing here is a product model; it is the falsifier for "retrieval is the missing expert".
"""

import argparse
import math

import numpy as np

MAX = np.uint32(0xFFFFFFFF)


def docs_of(array, limit):
    """Document (start, end) ranges, stopping after `limit` documents."""
    cut = np.flatnonzero(array == MAX)[:limit]
    starts = np.concatenate(([0], cut[:-1] + 1))
    ends = cut
    keep = ends > starts
    return list(zip(starts[keep].tolist(), ends[keep].tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--train-docs", type=int, default=300_000)
    ap.add_argument("--val-docs", type=int, default=2000)
    ap.add_argument("--probe", type=int, default=400)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--df", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=4.0)
    ap.add_argument("--prefix", type=int, default=64)
    args = ap.parse_args()

    raw_train = np.memmap(args.train, dtype="<u4", mode="r")
    raw_valid = np.memmap(args.valid, dtype="<u4", mode="r")
    train_ranges = docs_of(raw_train, args.train_docs + 1)
    val_ranges = docs_of(raw_valid, args.val_docs)
    train = np.asarray(raw_train[: train_ranges[-1][1]])
    valid = np.asarray(raw_valid[: val_ranges[-1][1]])
    body = train[train != MAX]
    vocab = int(max(body.max(), valid[valid != MAX].max())) + 1
    print(f"vocab {vocab} train docs {len(train_ranges)} val docs {len(val_ranges)}", flush=True)

    counts = np.bincount(body.astype(np.int64), minlength=vocab).astype(np.float64)
    q = (counts + 0.5) / (counts.sum() + 0.5 * vocab)

    # Rare-cue postings over each training story's first `prefix` tokens.
    postings = {}
    for doc, (start, end) in enumerate(train_ranges):
        stop = min(start + args.prefix, end)
        window = np.unique(train[start:stop])
        for token in window.tolist():
            postings.setdefault(token, []).append(doc)
    limit = int(args.df * len(train_ranges))
    postings = {token: np.asarray(v) for token, v in postings.items() if len(v) <= limit}
    print(f"postings {len(postings)} cues, max df {limit}", flush=True)

    n_docs = len(train_ranges)
    energy = np.zeros(n_docs, dtype=np.float64)
    for docs in postings.values():
        idf = math.log((n_docs + 1.0) / (len(docs) + 1.0)) + 1.0
        energy[docs] += idf * idf
    energy = np.sqrt(energy)
    q_energy = {}

    def idf(docs):
        key = id(docs)
        value = q_energy.get(key)
        if value is None:
            value = math.log((n_docs + 1.0) / (len(docs) + 1.0)) + 1.0
            q_energy[key] = value
        return value

    totals = {"global": 0.0, "own": 0.0, "ret": 0.0, "both": 0.0, "pos": 0, "pos_hit": 0}
    positions = 0
    used = 0
    for doc in range(min(args.probe, len(val_ranges))):
        start, end = val_ranges[doc]
        if end - start <= args.prefix + 8:
            continue
        query = np.unique(valid[start : start + args.prefix])
        scores = np.zeros(n_docs, dtype=np.float64)
        hits = 0
        for token in query.tolist():
            docs = postings.get(token)
            if docs is None:
                continue
            scores[docs] += idf(docs)
            hits += 1
        if hits < 2:
            continue
        used += 1
        scores /= np.maximum(energy, 1e-9)
        top = np.argpartition(scores, -args.top_k)[-args.top_k :]
        top = top[np.argsort(scores[top])[::-1]]

        # Retrieved cache over the top-k full stories.
        pieces = [train[train_ranges[d][0] : train_ranges[d][1]] for d in top.tolist()]
        stacked = np.concatenate(pieces)
        ret_counts = np.bincount(stacked.astype(np.int64), minlength=vocab).astype(np.float64)
        ret_total = ret_counts.sum()

        own = valid[start : start + args.prefix]
        own_counts = np.bincount(own.astype(np.int64), minlength=vocab).astype(np.float64)
        own_total = own_counts.sum()

        target = valid[start + args.prefix : end]
        if target.size == 0:
            continue
        positions += target.size

        def bits(cache, total):
            p = (cache[target] + args.lam * q[target]) / (total + args.lam)
            return float(-np.log2(p).sum())

        totals["global"] += bits(np.zeros(vocab), 0.0)
        totals["own"] += bits(own_counts, own_total)
        totals["ret"] += bits(ret_counts, ret_total)
        totals["both"] += bits(own_counts + ret_counts, own_total + ret_total)

        # Same-position copy from the top-1 story, aligned on the document start.
        neighbour = pieces[0]
        width = min(neighbour.size, target.size)
        totals["pos"] += width
        totals["pos_hit"] += int((neighbour[:width] == target[:width]).sum())

    if positions == 0:
        print("no usable probe documents")
        return
    for key in ("global", "own", "ret", "both"):
        print(f"{key:8s} {totals[key] / positions:.4f} bits/token")
    print(
        f"position copy top-1 {totals['pos_hit'] / max(totals['pos'], 1):.4f} "
        f"over {totals['pos']} positions"
    )
    print(f"probe docs used {used}, scored positions {positions}")


if __name__ == "__main__":
    main()
