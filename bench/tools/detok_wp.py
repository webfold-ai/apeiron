#!/usr/bin/env python3
"""Detokenize a `u32` token stream written by `token_bank pretok`.

The tokenizer is Qwen3's `tokenizer.json`: byte-level BPE with a GPT-2 byte alphabet, so the
inverse map is computed from the vocabulary itself. Documents are separated by `u32::MAX`.

Two outputs:

- `--out`: one `{"tokens": n, "text": "..."}` per document, for inspection.
- `--records`: one generation-shaped record per document with a `User:`/`Assistant:` split and at
  least `--story-tokens` story tokens. `prompt` is the text through `Assistant:` and `pieces` is
  the first `--story-tokens` story tokens decoded one per token, which is the shape
  `entity_metrics.py` reads. This is the human ceiling for the same statistics.
"""

import argparse
import codecs
import json
import re
import struct
import sys

import bisect


def byte_decoder():
    """Inverse of GPT-2's bytes_to_unicode, read off the printable ranges."""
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


def token_texts(doc, pieces, inverse):
    """Decode each token to the text it completes, so the pieces concatenate to the document."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    texts = []
    for token in doc:
        piece = pieces.get(token)
        if piece is None:
            texts.append("\ufffd")
            continue
        data = bytes(inverse.get(ch, 0x3F) for ch in piece)
        texts.append(decoder.decode(data, final=False))
    texts.append(decoder.decode(b"", final=True))
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--docs", type=int, default=0, help="0 reads every document")
    ap.add_argument("--out")
    ap.add_argument("--records")
    ap.add_argument("--story-tokens", type=int, default=200)
    ap.add_argument("--min-prompt", type=int, default=20)
    args = ap.parse_args()
    if not args.out and not args.records:
        ap.error("one of --out or --records is required")

    with open(args.tokenizer, encoding="utf-8") as handle:
        vocab = json.load(handle)["model"]["vocab"]
    pieces = {index: token for token, index in vocab.items()}
    inverse = byte_decoder()

    raw = open(args.tok, "rb").read()
    ids = struct.unpack(f"<{len(raw) // 4}I", raw)
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    records = open(args.records, "w", encoding="utf-8") if args.records else None
    written = 0
    kept = 0
    doc = []
    for value in list(ids) + [0xFFFFFFFF]:
        if value != 0xFFFFFFFF:
            doc.append(value)
            continue
        if not doc:
            continue
        texts = token_texts(doc, pieces, inverse)
        text = "".join(texts)
        if out is not None:
            out.write(json.dumps({"tokens": len(doc), "text": text}, ensure_ascii=False) + "\n")
        if records is not None:
            marker = "\n\nAssistant:"
            at = text.find(marker)
            prompt = text[: at + len(marker)] if at >= 0 else ""
            if at >= 0 and len(prompt.strip()) >= args.min_prompt:
                starts = []
                offset = 0
                for piece in texts:
                    starts.append(offset)
                    offset += len(piece)
                story_start = bisect.bisect_left(starts, at + len(marker))
                story = texts[story_start : story_start + args.story_tokens]
                if len(story) == args.story_tokens:
                    records.write(
                        json.dumps(
                            {
                                "prompt": prompt,
                                "pieces": story,
                                "human": True,
                                "doc_tokens": len(doc),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    kept += 1
        written += 1
        doc = []
        if args.docs and written >= args.docs:
            break
    if out:
        out.close()
    if records:
        records.close()
    print(f"detok: {written} documents, {kept} records -> {args.out or args.records}", file=sys.stderr)


if __name__ == "__main__":
    main()
