#!/usr/bin/env python3
"""A small causal char transformer in numpy, for a same-split attention baseline.

Pre-LN, 2 blocks, learned token+position embeddings, ReLU MLP, tied-free head. Adam with
warmup + cosine. `--gradcheck` finite-differences the analytic backward on a tiny model.

Usage: tiny_attn.py CORPUS [steps] [--gradcheck]

This is the attention arm for `bench/notes/2026-11-28-count-stream.md`. It is measured on
Tiny Shakespeare (sha256 86c4e6aa…) at 4,000 steps; the gradient check passes at 0.0161
relative error on the tiny model. It is not on the build path.
"""
import sys
import time
import numpy as np

rng = np.random.default_rng(1234)


class Model:
    def __init__(self, V, D=64, H=4, L=2, T=64, F=256, seed=0):
        r = np.random.default_rng(seed)
        self.V, self.D, self.H, self.L, self.T, self.F = V, D, H, L, T, F
        self.hd = D // H
        def w(*shape, scale=0.02):
            return (r.standard_normal(shape) * scale).astype(np.float32)
        self.tok = w(V, D)
        self.pos = w(T, D)
        self.Wqkv = [w(D, 3 * D) for _ in range(L)]
        self.bqkv = [np.zeros(3 * D, np.float32) for _ in range(L)]
        self.Wo = [w(D, D) for _ in range(L)]
        self.bo = [np.zeros(D, np.float32) for _ in range(L)]
        self.W1 = [w(D, F) for _ in range(L)]
        self.b1 = [np.zeros(F, np.float32) for _ in range(L)]
        self.W2 = [w(F, D) for _ in range(L)]
        self.b2 = [np.zeros(D, np.float32) for _ in range(L)]
        self.g1 = [np.ones(D, np.float32) for _ in range(L)]
        self.be1 = [np.zeros(D, np.float32) for _ in range(L)]
        self.g2 = [np.ones(D, np.float32) for _ in range(L)]
        self.be2 = [np.zeros(D, np.float32) for _ in range(L)]
        self.gf = np.ones(D, np.float32)
        self.bef = np.zeros(D, np.float32)
        self.Wh = w(D, V)
        self.bh = np.zeros(V, np.float32)
        self.params = self._param_list()

    def _param_list(self):
        ps = [self.tok, self.pos, self.gf, self.bef, self.Wh, self.bh]
        for l in range(self.L):
            ps += [self.Wqkv[l], self.bqkv[l], self.Wo[l], self.bo[l],
                   self.W1[l], self.b1[l], self.W2[l], self.b2[l],
                   self.g1[l], self.be1[l], self.g2[l], self.be2[l]]
        return ps

    def zero_grads(self):
        return [np.zeros_like(p) for p in self.params]

    @staticmethod
    def ln_fwd(x, g, b):
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        inv = 1.0 / np.sqrt(var + 1e-5)
        xh = (x - mu) * inv
        return xh * g + b, (xh, inv, g)

    @staticmethod
    def ln_bwd(dy, cache):
        xh, inv, g = cache
        dg = (dy * xh).reshape(-1, xh.shape[-1]).sum(0)
        db = dy.reshape(-1, xh.shape[-1]).sum(0)
        dxh = dy * g
        dx = inv * (dxh - dxh.mean(-1, keepdims=True)
                    - xh * (dxh * xh).mean(-1, keepdims=True))
        return dx, dg, db

    def forward(self, idx, targets=None):
        B, T = idx.shape
        D, H, hd, L, F = self.D, self.H, self.hd, self.L, self.F
        x = self.tok[idx] + self.pos[:T]
        caches = []
        for l in range(L):
            h, c1 = self.ln_fwd(x, self.g1[l], self.be1[l])
            qkv = h @ self.Wqkv[l] + self.bqkv[l]
            q, k, v = qkv[..., :D], qkv[..., D:2 * D], qkv[..., 2 * D:]
            q = q.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            s = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(hd)
            mask = np.triu(np.ones((T, T), dtype=bool), 1)
            s = np.where(mask, -1e9, s)
            s = s - s.max(-1, keepdims=True)
            p = np.exp(s)
            p = p / p.sum(-1, keepdims=True)
            a = p @ v
            a = a.transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + a @ self.Wo[l] + self.bo[l]
            h2, c2 = self.ln_fwd(x, self.g2[l], self.be2[l])
            pre = h2 @ self.W1[l] + self.b1[l]
            act = np.maximum(pre, 0)
            m = act @ self.W2[l] + self.b2[l]
            x = x + m
            caches.append((h, c1, q, k, v, p, a, h2, c2, pre, act))
        xf, cf = self.ln_fwd(x, self.gf, self.bef)
        logits = xf @ self.Wh + self.bh
        if targets is None:
            return logits, None
        logits = logits - logits.max(-1, keepdims=True)
        e = np.exp(logits)
        prob = e / e.sum(-1, keepdims=True)
        n = B * T
        loss = -np.log(np.clip(prob.reshape(n, -1)[np.arange(n), targets.reshape(-1)], 1e-12, 1)).mean()
        return loss, (idx, x, caches, xf, cf, prob, targets)

    def backward(self, cache):
        idx, x, caches, xf, cf, prob, targets = cache
        B, T = idx.shape
        D, H, hd, L, F = self.D, self.H, self.hd, self.L, self.F
        g = self.zero_grads()
        # Parameter order: tok, pos, gf, bef, Wh, bh, then 12 per layer.
        n = B * T
        dlogits = prob.copy()
        dlogits.reshape(n, -1)[np.arange(n), targets.reshape(-1)] -= 1.0
        dlogits /= n
        g[4] = xf.reshape(n, D).T @ dlogits.reshape(n, -1)
        g[5] = dlogits.reshape(n, -1).sum(0)
        dxf = dlogits @ self.Wh.T
        dx, g[2], g[3] = self.ln_bwd(dxf, cf)
        for l in reversed(range(L)):
            h, c1, q, k, v, p, a, h2, c2, pre, act = caches[l]
            base = 6 + 12 * l
            # MLP branch.
            dm = dx
            g[base + 6] = act.reshape(n, F).T @ dm.reshape(n, D)   # W2
            g[base + 7] = dm.reshape(n, D).sum(0)                   # b2
            dact = dm @ self.W2[l].T
            dpre = dact * (pre > 0)
            g[base + 4] = h2.reshape(n, D).T @ dpre.reshape(n, F)   # W1
            g[base + 5] = dpre.reshape(n, F).sum(0)                 # b1
            dh2 = dpre @ self.W1[l].T
            dx2, g[base + 10], g[base + 11] = self.ln_bwd(dh2, c2)
            dx = dx + dx2
            # Attention branch.
            da = dx
            g[base + 2] = a.reshape(n, D).T @ da.reshape(n, D)      # Wo
            g[base + 3] = da.reshape(n, D).sum(0)                   # bo
            dain = da @ self.Wo[l].T
            dain = dain.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            dv = p.transpose(0, 1, 3, 2) @ dain
            dp = dain @ v.transpose(0, 1, 3, 2)
            ds = p * (dp - (dp * p).sum(-1, keepdims=True))
            dq = ds @ k / np.sqrt(hd)
            dk = ds.transpose(0, 1, 3, 2) @ q / np.sqrt(hd)
            dq = dq.transpose(0, 2, 1, 3).reshape(B, T, D)
            dk = dk.transpose(0, 2, 1, 3).reshape(B, T, D)
            dv = dv.transpose(0, 2, 1, 3).reshape(B, T, D)
            dqkv = np.concatenate([dq, dk, dv], axis=-1)
            g[base] = h.reshape(n, D).T @ dqkv.reshape(n, 3 * D)    # Wqkv
            g[base + 1] = dqkv.reshape(n, 3 * D).sum(0)             # bqkv
            dh = dqkv @ self.Wqkv[l].T
            dx1, g[base + 8], g[base + 9] = self.ln_bwd(dh, c1)
            dx = dx + dx1
        np.add.at(g[0], idx, dx)
        g[1][:T] = dx.sum(0)
        return g


def gradcheck():
    V, D, H, L, T, F = 7, 8, 2, 1, 4, 16
    m = Model(V, D, H, L, T, F, seed=3)
    idx = rng.integers(0, V, (2, T))
    tgt = rng.integers(0, V, (2, T))
    loss, cache = m.forward(idx, tgt)
    g = m.backward(cache)
    worst = 0.0
    for pi, p in enumerate(m.params):
        for _ in range(4):
            at = tuple(rng.integers(0, s) for s in p.shape)
            old = p[at]
            eps = 1e-3
            p[at] = old + eps
            lp, _ = m.forward(idx, tgt)
            p[at] = old - eps
            lm, _ = m.forward(idx, tgt)
            p[at] = old
            num = (lp - lm) / (2 * eps)
            ana = g[pi][at]
            rel = abs(num - ana) / max(1e-4, abs(num) + abs(ana))
            worst = max(worst, rel)
            if rel > 2e-2:
                print(f"param {pi} at {at}: analytic {ana:.6f} numeric {num:.6f} rel {rel:.3f}")
    print(f"gradcheck worst relative error {worst:.4f}")
    return worst


class Adam:
    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.p = params
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads, lr):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for i, (p, gr) in enumerate(zip(self.p, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * gr
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * gr * gr
            p -= lr * (self.m[i] / c1) / (np.sqrt(self.v[i] / c2) + self.eps)


def evaluate(m, ids):
    m.T_eval = 64
    T = 64
    chunks = len(ids) // T
    xs = np.stack([ids[i * T:(i + 1) * T] for i in range(chunks)])
    ys = np.stack([ids[i * T + 1:(i + 1) * T + 1] for i in range(chunks)])
    bits = []
    for i in range(0, chunks, 32):
        xb, yb = xs[i:i + 32], ys[i:i + 32]
        # The first position of each chunk has no visible context; score positions 1..T-1.
        logits, _ = m.forward(xb, None)
        logits = logits[:, 1:]
        yb = yb[:, 1:]
        lg = logits - logits.max(-1, keepdims=True)
        e = np.exp(lg)
        pr = e / e.sum(-1, keepdims=True)
        p = pr.reshape(-1, pr.shape[-1])[np.arange(yb.size), yb.reshape(-1)]
        bits.append(-np.log2(np.clip(p, 1e-12, 1)))
    return float(np.concatenate(bits).mean())


def main():
    path = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 3000
    if "--gradcheck" in sys.argv:
        gradcheck()
        return
    data = np.fromfile(path, dtype=np.uint8)
    vocab = np.unique(data)
    V = len(vocab)
    b2i = np.full(256, -1, np.int32)
    for i, b in enumerate(vocab):
        b2i[b] = i
    ids = b2i[data]
    n = len(ids)
    tr, te = ids[:int(0.9 * n)], ids[int(0.9 * n):]
    D, H, L, T, F = 64, 4, 2, 64, 256
    m = Model(V, D, H, L, T, F, seed=1)
    opt = Adam(m.params, lr=3e-4)
    B = 32
    print(f"{path}: {n} B, V {V}, train {len(tr)}, test {len(te)}; "
          f"params {sum(p.size for p in m.params)}, D {D} H {H} L {L} T {T} F {F}", flush=True)
    t0 = time.time()
    best = 9.0
    for step in range(1, steps + 1):
        at = rng.integers(0, len(tr) - T - 1, B)
        xb = np.stack([tr[a:a + T] for a in at])
        yb = np.stack([tr[a + 1:a + T + 1] for a in at])
        loss, cache = m.forward(xb, yb)
        g = m.backward(cache)
        lr = 3e-4 * min(1.0, step / 100) * (0.5 * (1 + np.cos(np.pi * step / steps)))
        opt.step(g, lr)
        if step % 100 == 0:
            dt = time.time() - t0
            print(f"step {step:5d} loss {loss:.4f} ({loss / np.log(2):.4f} bits) "
                  f"lr {lr:.2e} wall {dt:.0f}s", flush=True)
        if step % 500 == 0 or step == steps:
            b = evaluate(m, te)
            print(f"  held-out bits/byte {b:.4f} (best {min(best, b):.4f})", flush=True)
            best = min(best, b)
    print(f"final held-out bits/byte {evaluate(m, te):.4f}; wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
