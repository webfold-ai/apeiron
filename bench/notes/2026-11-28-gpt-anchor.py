#!/usr/bin/env python3
"""The 10.77M nanoGPT anchor against the order-5 count read, on identical bytes.

The checkpoint (`sosier/nanoGPT-shakespeare-char-weights-not-tied`) is the canonical
char-level nanoGPT: 6 layers, 384 dim, 6 heads, block 256, untied head, 10,770,048
parameters, 43,084,240 bytes f32.  Its published per-token training counts match the first
1,003,854 bytes of Tiny Shakespeare exactly, so its 90/10 split is this split and the last
111,540 bytes are unseen.

There is no torch on the host; the forward pass is NumPy.  LayerNorm, causal attention,
exact GELU and the untied head follow the checkpoint's `model.py`.  On the held-out tail
the port scores 2.1051 bits/B, against the standard nanoGPT anchor of 2.12 bits/B; the
0.015 difference is the 128-255 bytes of cross-block context this scan gives every byte.

Modes:
  tail        GPT on the held-out 10 % of the corpus
  play        GPT on a play absent from the corpus
  count-tail  order-5 KN per-position costs on the held-out 10 %
  count-play  order-5 KN per-position costs on the play
  compare     paired table, 64-byte block bootstrap, conditional xz

Arrays land in --outdir as gpt_tail_bits.npy, count_tail_bits.npy (frozen, stream,
unseen), gpt_play_bits.npy, count_play_bits.npy, play_unseen.npy.
"""
import argparse
import importlib.util
import json
import lzma
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_kn():
    """Import 2026-11-28-kn-order.py without letting it parse this script's argv."""
    path = next(os.path.join(HERE, n) for n in
                ("2026-11-28-kn-order.py", "kn_order.py")
                if os.path.exists(os.path.join(HERE, n)))
    argv = sys.argv
    sys.argv = ["kn-order"]
    try:
        spec = importlib.util.spec_from_file_location("kn_order", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


def load_safetensors(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    buf = f.read()
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        lo, hi = meta["data_offsets"]
        arr = np.frombuffer(buf, dtype=np.float32, count=(hi - lo) // 4, offset=lo)
        out[name] = arr.reshape(meta["shape"]).copy()
    return out


def layer_norm(x, w, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w


def erf(x):
    """A&S 7.1.26, |error| < 1.5e-7; odd reflection for negative x."""
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def forward(ids, p):
    T = len(ids)
    H, hd = 6, 64
    x = p["transformer.wte.weight"][ids] + p["transformer.wpe.weight"][:T]
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    for li in range(6):
        pre = f"transformer.h.{li}."
        h = layer_norm(x, p[pre + "ln_1.weight"])
        qkv = h @ p[pre + "attn.c_attn.weight"].T
        q, k, v = qkv[:, :384], qkv[:, 384:768], qkv[:, 768:]
        q = q.reshape(T, H, hd).transpose(1, 0, 2)
        k = k.reshape(T, H, hd).transpose(1, 0, 2)
        v = v.reshape(T, H, hd).transpose(1, 0, 2)
        att = (q @ k.transpose(0, 2, 1)) / np.sqrt(hd)
        att = np.where(mask[None], -np.inf, att)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        x = x + (att @ v).transpose(1, 0, 2).reshape(T, 384) @ p[pre + "attn.c_proj.weight"].T
        h = layer_norm(x, p[pre + "ln_2.weight"])
        h = gelu(h @ p[pre + "mlp.c_fc.weight"].T) @ p[pre + "mlp.c_proj.weight"].T
        x = x + h
    x = layer_norm(x, p["transformer.ln_f.weight"])
    return x @ p["lm_head.weight"].T


def bits_of(logits, targets):
    z = logits - logits.max(-1, keepdims=True)
    lse = np.log(np.exp(z).sum(-1))
    return (lse - z[np.arange(len(targets)), targets]) / np.log(2.0)


def tokenize(data):
    chars = np.array(sorted(set(data)), dtype=np.uint8)
    ids = np.searchsorted(chars, np.frombuffer(data, dtype=np.uint8)).astype(np.int64)
    return ids, chars


def trigram_lattice(ids, split, V):
    a = np.asarray(ids, dtype=np.int64)
    tri = (a[:split - 2] * V + a[1:split - 1]) * V + a[2:split]
    lat = np.bincount(tri, minlength=V ** 3).astype(np.int32)
    del a, tri
    return lat


def gpt_scan(ids, p, start, lat, V, limit=0, log_every=100):
    bits, marks = [], []
    pos = start
    b = 0
    while pos < len(ids) and (not limit or b < limit):
        ctx = ids[pos - 128:pos + 128]
        logits = forward(ctx, p)
        nt = min(len(ctx) - 127, len(ids) - pos)
        bits.append(bits_of(logits[127:127 + nt], ids[pos:pos + nt]))
        marks.append([lat[(ids[i - 2] * V + ids[i - 1]) * V + ids[i]] == 0
                      for i in range(pos, pos + nt)])
        pos += nt
        b += 1
        if log_every and b % log_every == 0:
            print(f"  {pos - start} / {len(ids) - start} bytes", flush=True)
    return np.concatenate(bits), np.concatenate(marks)


def boot_ci(d, block=64, reps=2000, seed=7):
    rng = np.random.default_rng(seed)
    nb = len(d) // block
    blocks = d[:nb * block].reshape(nb, block).mean(1)
    means = blocks[rng.integers(0, nb, size=(reps, nb))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def report(name, gpt, count, unseen):
    d = gpt - count
    lo, hi = boot_ci(d)
    print(f"\n{name}: GPT {gpt.mean():.4f}  count {count.mean():.4f}  "
          f"delta {d.mean():+.4f} bits  [{lo:+.4f}, {hi:+.4f}]")
    for label, m in (("seen", ~unseen), ("unseen", unseen)):
        dd = d[m]
        lo, hi = boot_ci(dd)
        print(f"  {label:<6} n={int(m.sum()):>6}  GPT {gpt[m].mean():7.4f}  "
              f"count {count[m].mean():7.4f}  delta {dd.mean():+7.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]  GPT wins {100 * (dd < 0).mean():5.1f} %")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tail", "play", "count-tail", "count-play", "compare"])
    ap.add_argument("--corpus", default="/tmp/opencode/tinyshakespeare.txt")
    ap.add_argument("--play", default="/tmp/opencode/kingjohn.txt")
    ap.add_argument("--ckpt", default="/tmp/opencode/gpt-anchor/model.safetensors")
    ap.add_argument("--outdir", default="/tmp/opencode/gpt-anchor")
    ap.add_argument("--limit", type=int, default=0, help="stop after N GPT windows")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    data = open(args.corpus, "rb").read()
    train, chars = tokenize(data)
    split = int(0.9 * len(train))
    V = len(chars)
    kn = load_kn()

    if args.mode in ("tail", "play"):
        p = load_safetensors(args.ckpt)
        if args.mode == "tail":
            ids, start = train, split
        else:
            play = np.fromfile(args.play, dtype=np.uint8)
            ids = np.searchsorted(chars, play).astype(np.int64)
            assert np.array_equal(chars[ids], play), "play has out-of-vocabulary bytes"
            start = 128
        lat = trigram_lattice(train, split, V)
        bits, unseen = gpt_scan(ids, p, start, lat, V, args.limit)
        tag = "tail" if args.mode == "tail" else "play"
        np.save(f"{args.outdir}/gpt_{tag}_bits.npy", bits)
        np.save(f"{args.outdir}/{'play' if tag == 'play' else 'tail'}_unseen.npy", unseen)
        print(f"\nGPT {tag}: {bits.mean():.4f} bits/B, {len(bits)} positions")
        print(f"seen   {bits[~unseen].mean():.4f}  n={int((~unseen).sum())}")
        print(f"unseen {bits[unseen].mean():.4f}  n={int(unseen.sum())}")

    elif args.mode in ("count-tail", "count-play"):
        if args.mode == "count-tail":
            ids, start = [int(x) for x in train], split
        else:
            play = np.fromfile(args.play, dtype=np.uint8)
            ids = [int(x) for x in np.searchsorted(chars, play)]
            start = 128
        probe = kn.build(train, 2, split, V, 7)
        d = {j: probe.discount(j) for j in range(2, 8)}
        print("discounts:", {j: round(v, 4) for j, v in d.items()})
        frozen = np.empty(len(ids) - start)
        for k, i in enumerate(range(start, len(ids))):
            frozen[k] = -np.log2(max(probe.read(ids, i, ids[i], 5, d), 1e-300))
        tables = kn.build(train, 2, split, V, 7)
        stream = np.empty(len(ids) - start)
        for k, i in enumerate(range(start, len(ids))):
            stream[k] = -np.log2(max(tables.read(ids, i, ids[i], 5, d), 1e-300))
            tables.fold_range(ids, i, i + 1)
        lat = trigram_lattice(train, split, V)
        unseen = np.array([lat[(ids[i - 2] * V + ids[i - 1]) * V + ids[i]] == 0
                           for i in range(start, len(ids))])
        tag = "tail" if args.mode == "count-tail" else "play"
        np.save(f"{args.outdir}/count_{tag}_bits.npy", np.stack([frozen, stream]))
        np.save(f"{args.outdir}/{'play' if tag == 'play' else 'tail'}_unseen.npy", unseen)
        print(f"\nKN {tag}: frozen {frozen.mean():.4f}  stream {stream.mean():.4f}")
        print(f"seen   {frozen[~unseen].mean():.4f}/{stream[~unseen].mean():.4f}")
        print(f"unseen {frozen[unseen].mean():.4f}/{stream[unseen].mean():.4f}  "
              f"n={int(unseen.sum())}")

    else:
        g = np.load(f"{args.outdir}/gpt_tail_bits.npy")
        c = np.load(f"{args.outdir}/count_tail_bits.npy")
        u = np.load(f"{args.outdir}/tail_unseen.npy").astype(bool)
        print(f"Tiny Shakespeare held-out 10 % ({len(g)} bytes, identical positions)")
        print(f"GPT {g.mean():.4f}  count frozen {c[0].mean():.4f}  "
              f"count stream {c[1].mean():.4f}")
        report("frozen", g, c[0], u)
        report("streaming", g, c[1], u)
        if os.path.exists(f"{args.outdir}/gpt_play_bits.npy"):
            g = np.load(f"{args.outdir}/gpt_play_bits.npy")
            c = np.load(f"{args.outdir}/count_play_bits.npy")
            u = np.load(f"{args.outdir}/play_unseen.npy").astype(bool)
            print("\nKing John, absent from the training corpus (identical positions)")
            print(f"GPT {g.mean():.4f}  count frozen {c[0].mean():.4f}  "
                  f"count stream {c[1].mean():.4f}")
            report("frozen", g, c[0], u)
            report("streaming", g, c[1], u)
            play = open(args.play, "rb").read()
            preset = 9 | lzma.PRESET_EXTREME
            whole = len(lzma.compress(data[:split] + play, preset=preset))
            alone = len(lzma.compress(data[:split], preset=preset))
            print(f"\nxz -9e conditional on the 90 % prefix: "
                  f"{(whole - alone) * 8 / len(play):.4f} bits/B")


if __name__ == "__main__":
    main()
