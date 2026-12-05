#!/usr/bin/env python3
"""Detokenize a `u32` token stream to NUL-separated raw text.

This is the inverse of `token_bank pretok`: each `u32::MAX` becomes a NUL byte, and every token
id is replaced by its byte-level piece. Raw bytes are concatenated without a UTF-8 round trip, so
a multi-byte character split across token ids survives. The output feeds a tokenizer trainer and
then `token_bank pretok`.
"""

import argparse
import json
import sys

import numpy as np


def byte_decoder():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, default=0)
    args = ap.parse_args()

    with open(args.tokenizer, encoding="utf-8") as handle:
        vocab = json.load(handle)["model"]["vocab"]
    inverse = byte_decoder()
    piece_bytes = {}
    for token, index in vocab.items():
        piece_bytes[index] = bytes(inverse.get(ch, 0x3F) for ch in token)

    raw = np.fromfile(args.tok, dtype="<u4")
    values = raw.tolist()
    del raw
    out = open(args.out, "wb")
    start = 0
    docs = 0
    for at, value in enumerate(values):
        if value != 0xFFFFFFFF:
            continue
        doc = values[start:at]
        out.write(b"".join(piece_bytes[token] for token in doc))
        out.write(b"\0")
        start = at + 1
        docs += 1
        if args.docs and docs >= args.docs:
            break
    out.close()
    print(f"detok text: {docs} documents -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
