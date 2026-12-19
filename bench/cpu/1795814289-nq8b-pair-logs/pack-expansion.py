#!/usr/bin/env python3
"""Derive the 8B token's state bytes from the pack's own section directory.

The per-token traffic is the stored factor payload, plus the i64 expansion of the five
scale/salient vectors the kernel walks, plus the shared V blocks the 72 v4 members re-read,
plus the skeleton's i64 norm gains and the F32 KV at the split's mean position.

Run on the box: python3 pack-expansion.py
"""
import hashlib
import os
import struct

PACK = os.path.expanduser("~/models/qwen3-8b/model.nqp")
LAYERS = 36
HIDDEN = 4096
HEAD_DIM = 128
KV_HEADS = 8
MEAN_POSITIONS = 12.5  # phase_split --steps 24 starts from a 0-token prefix
LLAMA_WEIGHTS = 4_671_766_528  # CSV tensor payload 5,021,827,072 minus token_embd (one row is read)
HEAD = 510_504_960  # the Q6_K output head, read from the skeleton

b = open(PACK, "rb").read()
magic, ver, hlen, layers, kinds, linears, _res = struct.unpack_from("<8sIIIIII", b, 0)
assert magic == b"APNQPK01", magic
assert (layers, kinds) == (LAYERS, 7), (layers, kinds)

at = hlen
parts = {"s_pre": 0, "s_mid": 0, "s_post": 0, "salient": 0, "s_res": 0}
shared_v = 0
members = 0
u_words = 0
v_words = 0
dense_macs = 0
for i in range(linears):
    layer, kind, out, inn, rank, u_words_row, v_words_row, k, res_layers, group = (
        struct.unpack_from("<10I", b, at)
    )
    at += 40
    shared = group == 1
    if shared:
        members += 1
        # The member holds no V in the file; it reads the layer's q block again.
        shared_v += rank * v_words_row * 4
    u_bytes = out * u_words_row * 4
    v_bytes = 0 if shared else rank * v_words_row * 4
    # The sign planes the reader walks: one word per 32 lanes, U over the rows and V over the rank.
    u_words += out * u_words_row
    v_words += rank * v_words_row
    dense_macs += out * inn
    pre_bytes = 0 if shared else inn * 2
    mid_bytes = 0 if shared else rank * 2
    post_bytes = out * 2
    idx_bytes = 0 if shared else k * 4
    salient_bytes = out * k * 2
    res_words = (inn + 31) // 32
    res_bytes = res_layers * out * res_words * 4
    s_res_bytes = res_layers * out * 2
    at += (
        u_bytes
        + v_bytes
        + pre_bytes
        + mid_bytes
        + post_bytes
        + idx_bytes
        + salient_bytes
        + res_bytes
        + s_res_bytes
    )
    # The kernel decodes every 2-byte scale or salient word into an i64 lane (+6 B each).
    parts["s_pre"] += inn * 6
    parts["s_mid"] += rank * 6
    parts["s_post"] += out * 6
    parts["salient"] += out * k * 6
    parts["s_res"] += res_layers * out * 6

assert at == len(b), (at, len(b))
pack = len(b) - hlen - linears * 40
payload = pack + HEAD
expanded = sum(parts.values())
# DecodeVectors stores every gain as Q32.32 i64; llama's same tensors are F32.
norm_words = LAYERS * 2 * HIDDEN + LAYERS * 2 * HEAD_DIM + HIDDEN
norms = norm_words * 8
llama_norms = norm_words * 4
kv = LAYERS * KV_HEADS * HEAD_DIM * 2 * 4 * MEAN_POSITIONS
total = payload + expanded + shared_v + norms + int(kv)

print("pack", PACK)
print("sha256", hashlib.sha256(b).hexdigest())
print("version", ver, "layers", layers, "linears", linears, "members", members, "bytes", len(b))
for name, value in parts.items():
    print(f"{name:8s} {value:>11d} B  {value / 1e6:8.3f} MB")
print(f"expanded  {expanded:>11d} B  {expanded / 1e6:8.3f} MB")
print(f"pack      {pack:>11d} B  {pack / 1e6:8.3f} MB")
print(f"head      {HEAD:>11d} B  {HEAD / 1e6:8.3f} MB")
print(f"payload   {payload:>11d} B  {payload / 1e6:8.3f} MB")
print(f"shared V  {shared_v:>11d} B  {shared_v / 1e6:8.3f} MB")
print(f"norms     {norms:>11d} B  {norms / 1e6:8.3f} MB  (llama F32 {llama_norms} B)")
print(f"KV        {kv:>11.0f} B  {kv / 1e6:8.3f} MB")
print(f"accounted {total:>11d} B  {total / 1e6:8.3f} MB")
print(f"{total / 0.073413 / 1e9:.2f} GB/s at 73.413 ms")
stored_terms = (u_words + v_words) * 32
shared_terms = (shared_v // 4) * 32
executed_terms = stored_terms + shared_terms
print(f"sign terms {stored_terms} stored, {shared_terms} shared V re-read, {executed_terms} executed")
print(f"dense MACs {dense_macs}; executed/dense {executed_terms / dense_macs:.4f}")
print(
    f"{0.062683 / executed_terms * 1e12:.2f} ps/executed term; "
    f"{pack / executed_terms:.4f} B/executed term"
)
print(f"{0.062683 / dense_macs * 1e12:.2f} ps/dense weight; {pack / dense_macs:.4f} B/dense weight")
print("llama weights ratio", f"{LLAMA_WEIGHTS / payload:.4f}")
print(
    "accounted ratio",
    f"{(LLAMA_WEIGHTS + kv / 2 + llama_norms) / total:.4f}",
)
