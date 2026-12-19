#!/usr/bin/env python3
"""Rank-R factorisation of the trigram interaction matrix, read as softmax(L0 + U V^T).

L0 is the additive log-linear model: bigram(c|b) + skip-gram(c|a) - unigram(c).
Y = log P(c|a,b) - L0 is the interaction (the 79.5% the AGY decomposition isolated).
Rows are active contexts (a,b) with n[a,b] >= 5; the fit is a weighted SVD of Y.

This tests the measured claim directly: the interaction matrix has effective rank 43-59,
rank 32 captures 92.2% of its energy. If the rank-32 read cannot beat the bigram or the
interpolation trigram on held-out bytes, the interaction is not usable at this corpus size.
"""
import sys
import numpy as np
import os
HOME_ROOT = os.environ.get("HOME_ROOT") or os.path.expanduser("~")

PATH = sys.argv[1] if len(sys.argv) > 1 else HOME_ROOT + "/Workspace/apeiron-nq/proof/ApeironWord.lean"
RANKS = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["2", "4", "8", "16", "32", "64"])]
ALPHA = 0.1
FLOOR = 1e-4
MIN_CTX = 5

data = np.fromfile(PATH, dtype=np.uint8)
n = len(data)
split = int(0.9 * n)
tr, va = data[:split], data[split:]
vocab = np.unique(data)
V = len(vocab)
b2i = np.full(256, -1, dtype=np.int32)
for i, b in enumerate(vocab):
    b2i[b] = i
tr_i = b2i[tr]
va_i = b2i[va]
print(f"file {PATH}: {n} B, train {len(tr)} B, held {len(va)} B, V {V}")

idx3 = (tr_i[:-2].astype(np.int64) * V + tr_i[1:-1]) * V + tr_i[2:]
C3 = np.bincount(idx3, minlength=V**3).reshape(V, V, V).astype(np.float64)
N2 = C3.sum(2)
C_bc = C3.sum(0)
N_b = C_bc.sum(1)
C_ac = C3.sum(1)
N_a = C_ac.sum(1)
N1 = C3.sum((0, 1))

uni = (N1 + ALPHA) / (N1.sum() + ALPHA * V)
P_bc = (C_bc + ALPHA) / (N_b[:, None] + ALPHA * V)
P_ac = (C_ac + ALPHA) / (N_a[:, None] + ALPHA * V)
P3 = (C3 + ALPHA) / (N2[..., None] + ALPHA * V)

L0 = np.log(P_bc)[None, :, :] + np.log(P_ac)[:, None, :] - np.log(uni)[None, None, :]
Y = np.log(P3) - L0
Y[~np.isfinite(Y)] = 0.0

# Active context rows.
ctx = np.argwhere(N2 >= MIN_CTX)
print(f"active contexts n2>={MIN_CTX}: {len(ctx)} / {np.count_nonzero(N2)}")
Yr = Y[ctx[:, 0], ctx[:, 1], :]                      # (K, V)
Wr = N2[ctx[:, 0], ctx[:, 1]]                        # (K,)
Yw = Yr * np.sqrt(Wr)[:, None]
U, S, Vt = np.linalg.svd(Yw, full_matrices=False)
energy = np.cumsum(S**2) / np.sum(S**2)
print("interaction matrix energy by rank:", {r: round(float(energy[r - 1]), 4) for r in RANKS})

# Map (a,b) -> row.
row = np.full((V, V), -1, dtype=np.int32)
row[ctx[:, 0], ctx[:, 1]] = np.arange(len(ctx))


def evaluate(Lfull, name):
    L = Lfull - Lfull.max(axis=2, keepdims=True)
    E = np.exp(L)
    P = E / E.sum(axis=2, keepdims=True)
    p = (1.0 - FLOOR) * P[a_idx, b_idx, c_idx] + FLOOR / V
    bits = -np.log2(p)
    out = {}
    for label, m in (
        ("all", np.ones_like(c_idx, dtype=bool)),
        ("seen_ctx", seen_ctx),
        ("unseen_ctx", ~seen_ctx),
        ("seen_tri", seen_tri),
        ("unseen_tri", ~seen_tri),
    ):
        out[label] = float(bits[m].mean()) if m.any() else float("nan")
    print(f"  {name:<18} " + " ".join(f"{out[k]:9.4f}" for k in
          ("all", "seen_ctx", "unseen_ctx", "seen_tri", "unseen_tri")))
    return out


a_idx = va_i[:-2]
b_idx = va_i[1:-1]
c_idx = va_i[2:]
seen_ctx = N2[a_idx, b_idx] > 0
seen_tri = C3[a_idx, b_idx, c_idx] > 0
print(f"positions {len(c_idx)}: seen_ctx {seen_ctx.sum()}, unseen_ctx {(~seen_ctx).sum()}, "
      f"seen_tri {seen_tri.sum()}, unseen_tri {(~seen_tri).sum()}")

print("\n  arm                    all  seen_ctx unseen_ctx  seen_tri unseen_tri")
evaluate(L0, "additive L0")
evaluate(np.log(P3), "trigram table")

results = {}
for R in RANKS:
    Yhat = (U[:, :R] * S[:R]) @ Vt[:R, :]
    Yhat_rows = Yhat / np.sqrt(Wr)[:, None]
    extras = np.zeros((V, V, V))
    extras[ctx[:, 0], ctx[:, 1], :] = Yhat_rows
    out = evaluate(L0 + extras, f"rank-{R}")
    results[R] = (out, len(ctx) * R + V * R)

print("\n== summary ==")
for R, (o, params) in results.items():
    print(f"  rank-{R:<3} all {o['all']:.4f}  unseen_tri {o['unseen_tri']:.4f}  "
          f"params {params} ({params*4/1024:.0f} KiB)")
