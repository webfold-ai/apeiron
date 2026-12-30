#!/usr/bin/env python3
"""Interpolated absolute discounting (Kneser-Ney) as a streaming count fold.

Arms, all on the same contiguous 90/10 split:
  unigram, bigram add-a, trigram add-a, fixed interpolation (0.6/0.3/0.1),
  KN frozen (counts from fit+calibration), KN streaming (updates on every test byte),
  trigram add-a streaming (same update, no KN).

The KN read at position t uses only counts of bytes < t. The streaming arms predict, then
fold the observed byte. The frozen arms never see the test split.

Discounts are derived from the count-of-counts D = n1 / (n1 + 2 n2), per order, not tuned.
The base unigram is add-alpha with alpha = 0.1, matching the committed harness.
"""
import sys
import time
import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/tinyshakespeare.txt"
ALPHA = 0.1


def load(path):
    data = np.fromfile(path, dtype=np.uint8)
    vocab = np.unique(data)
    V = len(vocab)
    b2i = np.full(256, -1, dtype=np.int32)
    for i, b in enumerate(vocab):
        b2i[b] = i
    return data, b2i[data], V


def counts(ids, V):
    c1 = np.zeros(V, dtype=np.int64)
    np.add.at(c1, ids, 1)
    c2 = np.zeros((V, V), dtype=np.int64)
    np.add.at(c2, (ids[:-1], ids[1:]), 1)
    c3 = np.zeros((V, V, V), dtype=np.int64)
    np.add.at(c3, (ids[:-2], ids[1:-1], ids[2:]), 1)
    return c1, c2, c3


def discount(c):
    """Ney's count-of-counts estimate D = n1 / (n1 + 2 n2), clipped to [0.1, 0.9]."""
    n1 = int(np.count_nonzero(c == 1))
    n2 = int(np.count_nonzero(c == 2))
    if n1 == 0:
        return 0.5
    return float(np.clip(n1 / (n1 + 2 * n2), 0.1, 0.9))


def main():
    t0 = time.time()
    data, ids, V = load(PATH)
    n = len(ids)
    shuffled = "--shuffle-blocks" in sys.argv
    if shuffled:
        block = 64
        blocks = n // block
        perm = np.random.default_rng(7).permutation(blocks)
        ids = np.concatenate(
            [ids[k * block:(k + 1) * block] for k in perm] + [ids[blocks * block:]]
        )
        print(f"block-shuffled: {blocks} blocks of {block} B, seed 7")
    n_fit = int(0.81 * n)
    n_cal = int(0.90 * n)
    fit, cal, test = ids[:n_fit], ids[n_fit:n_cal], ids[n_cal:]
    print(f"file {PATH}: {n} B, fit {len(fit)}, calib {len(cal)}, test {len(test)}, V {V}")

    c1, c2, c3 = counts(fit, V)
    # Stream the calibration split without scoring, so both arms start from 90 % of the bytes.
    # Vectorised fold of the calibration trigrams.
    np.add.at(c3, (cal[:-2], cal[1:-1], cal[2:]), 1)
    np.add.at(c2, (cal[:-1], cal[1:]), 1)
    np.add.at(c1, cal, 1)

    D3 = discount(c3)
    D2 = discount(c2)
    print(f"derived discounts: D3 {D3:.4f} (n1 {np.count_nonzero(c3 == 1)}, "
          f"n2 {np.count_nonzero(c3 == 2)}), D2 {D2:.4f}")

    N1u = float(c1.sum())
    p1 = (c1 + ALPHA) / (N1u + ALPHA * V)
    n2 = c2.sum(1)
    n3 = c3.sum(2)
    N1p2 = (c2 > 0).sum(1).astype(np.int64)
    N1p3 = (c3 > 0).sum(2).astype(np.int64)
    p2 = np.zeros((V, V))
    for b_ in range(V):
        if n2[b_] > 0:
            p2[b_] = np.maximum(c2[b_] - D2, 0) / n2[b_] + (D2 * N1p2[b_] / n2[b_]) * p1
        else:
            p2[b_] = p1
    p3 = np.zeros((V, V, V))
    for a_ in range(V):
        for b_ in range(V):
            if n3[a_, b_] > 0:
                p3[a_, b_] = (np.maximum(c3[a_, b_] - D3, 0) / n3[a_, b_]
                              + (D3 * N1p3[a_, b_] / n3[a_, b_]) * p2[b_])
            else:
                p3[a_, b_] = p2[b_]

    # Working copies for the streaming arms.
    s1, s2, s3 = c1.copy(), c2.copy(), c3.copy()
    S1 = float(c1.sum())
    sn1, sn2, sn3 = S1, c2.sum(1).copy(), c3.sum(2).copy()
    sN1p2, sN1p3 = N1p2.copy(), N1p3.copy()

    aa, bb, cc = test[:-2], test[1:-1], test[2:]
    N = len(cc)
    seen_static = c3[aa, bb, cc] > 0
    seen_stream = np.zeros(N, dtype=bool)

    # Frozen KN probabilities for the true byte.
    pf_kn = np.array([
        (max(int(c3[a_, b_, c_]) - D3, 0) / n3[a_, b_]
         + (D3 * N1p3[a_, b_] / n3[a_, b_]) * p2[b_, c_]) if n3[a_, b_] > 0 else p2[b_, c_]
        for a_, b_, c_ in zip(aa, bb, cc)])
    pf_uni = p1[cc]
    pf_bi = p2[bb, cc]
    pf_big_a = (c2[bb, cc] + ALPHA) / (n2[bb] + ALPHA * V)
    pf_tri_a = (c3[aa, bb, cc] + ALPHA) / (n3[aa, bb] + ALPHA * V)
    # Fixed 0.6/0.3/0.1 interpolation, as committed.
    p2f = np.zeros((V, V, V))
    for a_ in range(V):
        for b_ in range(V):
            p2f[a_, b_] = c2[b_] / max(n2[b_], 1)
    pf_interp = 0.6 * pf_tri_a + 0.3 * p2f[aa, bb, cc] + 0.1 * pf_uni

    # Streaming arms: predict before folding each byte.
    time_knn = 0.0
    time_tri = 0.0
    p_kn = np.empty(N)
    p_tri = np.empty(N)
    for i in range(N):
        a_, b_, c_ = int(aa[i]), int(bb[i]), int(cc[i])
        seen_stream[i] = s3[a_, b_, c_] > 0
        # KN streaming: the whole chain reads the counts as they stand before the fold.
        ts = time.perf_counter()
        p1s_c = (float(s1[c_]) + ALPHA) / (S1 + ALPHA * V)
        p2s_c = p2s_calc(s2, sn2, sN1p2, p1s_c, D2, b_, c_)
        if sn3[a_, b_] > 0:
            p_kn[i] = (max(int(s3[a_, b_, c_]) - D3, 0) / sn3[a_, b_]
                       + (D3 * sN1p3[a_, b_] / sn3[a_, b_]) * p2s_c)
        else:
            p_kn[i] = p2s_c
        time_knn += time.perf_counter() - ts
        # add-a trigram streaming.
        ts = time.perf_counter()
        p_tri[i] = (int(s3[a_, b_, c_]) + ALPHA) / (sn3[a_, b_] + ALPHA * V)
        time_tri += time.perf_counter() - ts
        # Fold.
        if s3[a_, b_, c_] == 0:
            sN1p3[a_, b_] += 1
        s3[a_, b_, c_] += 1
        sn3[a_, b_] += 1
        if s2[b_, c_] == 0:
            sN1p2[b_] += 1
        s2[b_, c_] += 1
        sn2[b_] += 1
        s1[c_] += 1
        S1 += 1

    def bits(p):
        p = np.clip(p, 1e-12, 1.0)
        return -np.log2(p)

    arms = {
        "unigram": pf_uni,
        "bigram a0.1": pf_big_a,
        "trigram a0.1": pf_tri_a,
        "interp 0.6/0.3/0.1": pf_interp,
        "KN frozen": pf_kn,
        "KN streaming": p_kn,
        "trigram a0.1 streaming": p_tri,
    }

    print(f"\npositions {N}; unseen trigram at prediction: static {int((~seen_static).sum())}, "
          f"stream {int((~seen_stream).sum())}")
    print(f"  {'arm':<24}{'all':>9}{'seen_tri':>10}{'unseen_tri':>12}"
          f"{'seen_ctx':>10}{'unseen_ctx':>11}")

    # Fixed context strata: seen (a,b) in the post-calibration counts.
    seen_ctx = n3[aa, bb] > 0
    rows = {}
    for name, p in arms.items():
        bs = bits(p)
        row = {
            "all": bs.mean(),
            "seen_tri": bs[seen_static].mean(),
            "unseen_tri": bs[~seen_static].mean(),
            "seen_ctx": bs[seen_ctx].mean(),
            "unseen_ctx": bs[~seen_ctx].mean(),
        }
        rows[name] = row
        print(f"  {name:<24}{row['all']:9.4f}{row['seen_tri']:10.4f}{row['unseen_tri']:12.4f}"
              f"{row['seen_ctx']:10.4f}{row['unseen_ctx']:11.4f}")

    # Streaming-arm own unseen stratum: positions where its current counts had not seen the trigram.
    print("\n== on the stream's own-unseen positions ==")
    print(f"  {'arm':<24}{'bits':>9}")
    for name, p in arms.items():
        bs = bits(p)
        print(f"  {name:<24}{bs[~seen_stream].mean():9.4f}   n={int((~seen_stream).sum())}")

    # Paired test-time gain, position by position.
    print("\n== paired test-time gain (streaming - frozen) ==")
    for label, stream_p, frozen_p in (
        ("KN", p_kn, pf_kn),
        ("trigram a0.1", p_tri, pf_tri_a),
    ):
        diff = bits(stream_p) - bits(frozen_p)
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        print(f"  {label:<14} mean {diff.mean():+.4f} bits/byte, 95% CI "
              f"[{diff.mean() - 1.96 * se:+.4f}, {diff.mean() + 1.96 * se:+.4f}], SE {se:.5f}")

    # Matched to the transformer's evaluation grid: it scores offsets 1..63 of each 64-byte
    # chunk, so drop the count arm's predictions at offsets divisible by 64.
    print("\n== matched to the transformer's 64-byte evaluation grid ==")
    match = ((np.arange(N) + 2) % 64) != 0
    for name in ("KN frozen", "KN streaming", "trigram a0.1 streaming"):
        print(f"  {name:<24}{bits(arms[name])[match].mean():9.4f}   n={int(match.sum())}")

    # State size: dense arrays and non-zero entries.
    print(f"\nstate after fit+calib: c1 nonzero {int((c1>0).sum())}, c2 {int((c2>0).sum())}, "
          f"c3 {int((c3>0).sum())} of {V**3} cells")
    print(f"state after test:      c1 nonzero {int((s1>0).sum())}, c2 {int((s2>0).sum())}, "
          f"c3 {int((s3>0).sum())}")
    print(f"dense i64 bytes: fit+calib {8*(V + V*V + V**3)/2**20:.2f} MiB; "
          f"sparse (key+count 8 B): fit+calib {8*((c1>0).sum()+(c2>0).sum()+(c3>0).sum())/2**20:.2f} MiB")
    print(f"wall: total {time.time()-t0:.2f} s, KN predict loop {time_knn:.2f} s, "
          f"add-a predict loop {time_tri:.2f} s")


def p2s_calc(c2, n2, N1p2, p1_c, D2, b, c):
    if n2[b] > 0:
        return (max(int(c2[b, c]) - D2, 0) / n2[b]
                + (D2 * N1p2[b] / n2[b]) * p1_c)
    return p1_c


if __name__ == "__main__":
    main()
