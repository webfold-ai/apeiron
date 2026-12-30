#!/usr/bin/env python3
"""Bits per byte for a published causal LM on NUL-separated documents.

The count model reports b/B with the document separator excluded from both the loss and the
byte denominator. This script does the same: each document is one sequence ending in EOS, the
EOS target is ignored, and the denominator is the UTF-8 length of the document text.
"""

import argparse
import math

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--docs", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()
    eos = tokenizer.eos_token_id
    raw = open(args.valid, "rb").read()
    docs = [d for d in raw.split(b"\0") if d.strip()][: args.docs]
    items = []
    for doc in docs:
        text = doc.decode("utf-8", errors="replace")
        ids = tokenizer.encode(text)
        if ids:
            items.append((ids, len(text.encode("utf-8"))))
    items.sort(key=lambda item: len(item[0]))
    total_bits = 0.0
    total_bytes = 0
    total_tokens = 0
    with torch.no_grad():
        for at in range(0, len(items), args.batch):
            batch = items[at : at + args.batch]
            width = max(len(ids) for ids, _ in batch) + 1
            inputs = torch.full((len(batch), width), eos, dtype=torch.long)
            labels = torch.full((len(batch), width), -100, dtype=torch.long)
            for row, (ids, _) in enumerate(batch):
                inputs[row, : len(ids)] = torch.tensor(ids)
                labels[row, : len(ids)] = torch.tensor(ids)
            logits = model(inputs).logits[:, :-1]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_bits += float(loss) / math.log(2.0)
            total_bytes += sum(size for _, size in batch)
            total_tokens += sum(len(ids) for ids, _ in batch)
    print(
        f"docs {len(items)} tokens {total_tokens} bytes {total_bytes} "
        f"bits {total_bits:.1f} b/B {total_bits / total_bytes:.4f} "
        f"bits/token {total_bits / total_tokens:.4f}"
    )


if __name__ == "__main__":
    main()
