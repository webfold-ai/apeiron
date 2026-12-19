#!/usr/bin/env python3
"""Time one causal-LM training step for candidate sizes on CPU.

The number this reports is tokens/s for forward, backward and AdamW, with a full softmax over
`--vocab`. It is a `measured` number on the named machine, not a projection.
"""

import argparse
import time

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, dim, heads, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.ff(self.ln2(x))


class CausalBlock(Block):
    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(
            h, h, h, attn_mask=mask, need_weights=False, is_causal=True
        )
        x = x + a
        return x + self.ff(self.ln2(x))


class Model(nn.Module):
    def __init__(self, vocab, dim, layers, heads, ff, seq, causal=False):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(seq, dim)
        block = CausalBlock if causal else Block
        self.blocks = nn.ModuleList(block(dim, heads, ff) for _ in range(layers))
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, ids, mask):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--causal", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(1)
    model = Model(
        args.vocab, args.dim, args.layers, args.heads, args.ff, args.seq, args.causal
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    mask = torch.triu(torch.ones(args.seq, args.seq, dtype=torch.bool), diagonal=1)
    ids = torch.randint(0, args.vocab, (args.batch, args.seq))
    targets = torch.randint(0, args.vocab, (args.batch, args.seq))
    started = time.monotonic()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        logits = model(ids, mask)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, args.vocab), targets.reshape(-1)
        )
        loss.backward()
        opt.step()
        if step == 0:
            warm = time.monotonic() - started
    elapsed = time.monotonic() - started
    tokens = args.batch * args.seq * args.steps
    print(
        f"causal {args.causal} vocab {args.vocab} dim {args.dim} layers {args.layers} ff {args.ff} "
        f"seq {args.seq} batch {args.batch}: {tokens / elapsed:.0f} tok/s, "
        f"{elapsed / args.steps:.2f} s/step, first step {warm:.2f} s, "
        f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M"
    )


if __name__ == "__main__":
    main()
