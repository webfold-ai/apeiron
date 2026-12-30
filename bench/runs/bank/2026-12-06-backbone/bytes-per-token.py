#!/usr/bin/env python3
"""Bytes per token for the scored positions of `examples/ppl --ids-out`.

The b/B denominator is the UTF-8 byte length of each scored token, from the tokenizer's
byte-level vocabulary: a vocab key is a string over GPT-2's `bytes_to_unicode` alphabet, so
each character is one byte and any character outside that alphabet counts its UTF-8 bytes.
Added tokens count their literal bytes.

`--ids-out` holds the ids after `--skip` and before the window truncation. The ppl example
scores `window[1..ctx-1]` in every window (`predict = len - 1`), so the scored set drops the
first id of each window and the tail the window loop never reaches.

Usage: bytes-per-token.py <ids.u32> <tokenizer.json> [tokens] [ctx ...]
"""

import json
import struct
import sys


def bytes_to_unicode() -> dict[int, str]:
    keep = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    codes = keep[:]
    extra = 0
    for byte in range(256):
        if byte not in keep:
            keep.append(byte)
            codes.append(256 + extra)
            extra += 1
    return dict(zip(keep, map(chr, codes)))


def token_bytes(tokenizer: str) -> dict[int, int]:
    tok = json.load(open(tokenizer))
    unicode_to_byte = {v: k for k, v in bytes_to_unicode().items()}
    widths = {}
    for token, index in tok["model"]["vocab"].items():
        widths[index] = sum(1 if ch in unicode_to_byte else len(ch.encode()) for ch in token)
    for added in tok.get("added_tokens", []):
        widths[added["id"]] = len(added["content"].encode())
    return widths


def main() -> None:
    ids_path, tokenizer = sys.argv[1], sys.argv[2]
    tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 20_000
    contexts = [int(v) for v in sys.argv[4:]] or [512, 1024, 2048]
    raw = open(ids_path, "rb").read()
    ids = struct.unpack(f"<{len(raw) // 4}I", raw)[:tokens]
    widths = token_bytes(tokenizer)
    missing = {i for i in ids if i not in widths}
    if missing:
        raise SystemExit(f"ids outside the tokenizer vocabulary: {sorted(missing)[:5]}")
    print(f"ids {len(ids)}")
    for ctx in contexts:
        windows = tokens // ctx
        scored = [ids[w * ctx + t] for w in range(windows) for t in range(1, ctx)]
        total = sum(widths[i] for i in scored)
        print(
            f"ctx {ctx}: windows {windows}, scored {len(scored)}, "
            f"bytes {total}, B/token {total / len(scored):.4f}"
        )


if __name__ == "__main__":
    main()
