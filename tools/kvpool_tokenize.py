#!/usr/bin/env python3
r"""Tokenise the KV-pool trace texts with the checkpoint's own tokenizer pieces.

Reads the GGUF's own `tokenizer.ggml.tokens` / `merges` (byte-level BPE, the `gpt2` model the
Qwen2 GGUFs carry) and pre-tokenizes with the Qwen2 pre-tokenization regex — the pattern read
off the upstream `Qwen/Qwen2.5-0.5B` tokenizer.json's `pre_tokenizer` (a `Split` over
`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
then `ByteLevel(add_prefix_space=False, use_regex=False)`). The `tokenizers` library is required;
there is no approximate fallback (an approximate pretokenizer would not be the model's own).

Writes whitespace-separated token ids, one output file per input text, and prints the GGUF sha256
for the receipt. `KVPOOL_HF_CHECK=<repo>` cross-checks a prefix against the upstream tokenizer
when the hub is reachable; the ids are written from the GGUF's own vocab either way.

Usage:
  python3 tools/kvpool_tokenize.py --gguf PATH --input TEXT --out IDS [--input TEXT --out IDS ...]
"""

import argparse
import hashlib
import os
import struct
import sys

# The Qwen2 pre-tokenization regex, read from the upstream tokenizer.json (verify with
# KVPOOL_HF_CHECK; a mismatch prints the agreement rate instead of failing silently).
QWEN2_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- minimal GGUF metadata reader (v2/v3) -------------------------------------------

GGUF_TYPES = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
    5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 8: ("s", None), 9: ("a", None),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def u(self, fmt):
        size = struct.calcsize(fmt)
        v = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += size
        return v

    def string(self):
        n = self.u("<Q")
        s = self.data[self.pos:self.pos + n]
        self.pos += n
        return s.decode("utf-8", errors="replace")

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u("<I")
            n = self.u("<Q")
            return [self.value(et) for _ in range(n)]
        fmt, _ = GGUF_TYPES[t]
        if t == 7:
            return bool(self.u(fmt))
        return self.u(fmt)


def read_metadata(path):
    with open(path, "rb") as f:
        data = f.read()
    r = Reader(data)
    if r.data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    r.pos = 4
    r.u("<I")  # version
    r.u("<Q")  # tensor count
    kv_count = r.u("<Q")
    meta = {}
    for _ in range(kv_count):
        key = r.string()
        t = r.u("<I")
        meta[key] = r.value(t)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--out", action="append", required=True)
    args = ap.parse_args()
    assert len(args.input) == len(args.out), "one --out per --input"

    print(f"gguf: {args.gguf}")
    print(f"gguf_sha256: {sha256_file(args.gguf)}")
    meta = read_metadata(args.gguf)
    model = meta.get("tokenizer.ggml.model")
    tokens = meta.get("tokenizer.ggml.tokens")
    merges = meta.get("tokenizer.ggml.merges")
    print(f"tokenizer.ggml.model: {model} tokens: {len(tokens)} merges: {len(merges)}")
    if model != "gpt2":
        sys.exit(f"unsupported GGUF tokenizer model {model!r}; this script handles byte-level BPE")

    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    vocab = {t: i for i, t in enumerate(tokens)}
    hf = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(m.split(" ", 1)) for m in merges]))
    hf.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN2_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    print("pretokenize_engine: tokenizers-lib(qwen2-regex+bytelevel)")

    # Fidelity check against the upstream tokenizer, when the hub is reachable.
    ref = os.environ.get("KVPOOL_HF_CHECK")
    if ref:
        try:
            from transformers import AutoTokenizer  # noqa: PLC0415
            rt = AutoTokenizer.from_pretrained(ref)
            for path in args.input:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()[:4000]
                mine = hf.encode(text, add_special_tokens=False).ids
                theirs = rt.encode(text, add_special_tokens=False)
                agree = sum(1 for a, b in zip(mine, theirs) if a == b)
                n = min(len(mine), len(theirs))
                print(
                    f"hf-check {path}: mine={len(mine)} ref={len(theirs)} "
                    f"prefix_agree={agree}/{n} ({(agree / n if n else 0):.4f})"
                )
        except Exception as e:  # noqa: BLE001 — the check is optional by design
            print(f"hf-check skipped: {type(e).__name__}: {e}")

    for path, out in zip(args.input, args.out):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        enc = hf.encode(text, add_special_tokens=False)
        ids = list(enc.ids)
        with open(out, "w", encoding="utf-8") as f:
            for i in range(0, len(ids), 16):
                f.write(" ".join(str(x) for x in ids[i:i + 16]) + "\n")
        print(f"{path}: {len(ids)} tokens -> {out} (head: {ids[:8]})")


if __name__ == "__main__":
    main()
