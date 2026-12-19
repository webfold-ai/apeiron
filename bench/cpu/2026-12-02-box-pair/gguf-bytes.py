#!/usr/bin/env python3
"""Print the weights a decode reads from one GGUF, excluding the embedding lookup.

Usage: gguf-bytes.py <model.gguf>

QQ8_0 = 34/32 B/weight, Q4_K = 144/256, Q6_K = 210/256, F16 = 2, F32 = 4.
The embedding table is reported separately: a decode reads one row, not the table.
"""
import struct
import sys

BPE = {0: 4, 1: 2, 2: 2, 3: 2, 8: 34 / 32, 12: 144 / 256, 14: 210 / 256}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    struct.unpack("<I", f.read(4))
    nt = struct.unpack("<Q", f.read(8))[0]
    nk = struct.unpack("<Q", f.read(8))[0]

    def u(fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def s():
        n = u("<Q")
        return f.read(n).decode("utf8", "replace")

    def val(t):
        if t == 8:
            return s()
        if t == 7:
            return u("<B")
        return u("<" + {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
                        10: "Q", 11: "q", 12: "d"}[t])

    kv = {}
    for _ in range(nk):
        k = s()
        t = u("<I")
        if t == 9:
            et = u("<I")
            n = u("<Q")
            if et == 8:
                for _ in range(n):
                    s()
            else:
                f.seek(n * SZ[et], 1)
        else:
            kv[k] = val(t)

    tensors = {}
    for _ in range(nt):
        name = s()
        nd = u("<I")
        dims = [u("<Q") for _ in range(nd)]
        tt = u("<I")
        u("<Q")
        n = 1
        for d in dims:
            n *= d
        tensors[name] = int(n * BPE[tt])
    return kv, tensors


def main():
    path = sys.argv[1]
    kv, tensors = read(path)
    emb = tensors.get("token_embd.weight", 0)
    out = tensors.get("output.weight", 0)
    total = sum(tensors.values())
    tied = out == 0
    print(path)
    for k in ("qwen3.block_count", "qwen3.attention.head_count_kv",
              "qwen3.attention.key_length", "qwen3.attention.value_length"):
        if k in kv:
            print(f"  {k} = {kv[k]}")
    print(f"  payload            {total}")
    print(f"  token_embd.weight  {emb}")
    print(f"  output.weight      {out}")
    print(f"  head               {'tied (token_embd is read as the head)' if tied else 'output.weight'}")
    print(f"  decode weights     {total if tied else total - emb}")
    print(f"  tensors            {len(tensors)}")


if __name__ == "__main__":
    main()
