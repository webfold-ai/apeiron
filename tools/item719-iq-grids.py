#!/usr/bin/env python3
"""Emit `nous/src/format/iq_grids.rs`, the Rust lattice tables of the IQ2/IQ1 as-stored carriers,
from llama.cpp's `ggml/src/ggml-common.h` at the pinned commit
(af6528e6df5d798f7f1363ec1141699be0f638e2, header sha256
33667042e675da25d8ea0c6d5d0999506f1edfce2b7d97c2d78830ac5fb3fa46).

The grids are FORMAT constants (the IQ2/IQ1 analogues of `kvalues_iq4nl`), not per-file data:
every model in the type indexes the same table. This script exists so the committed table is a
mechanical transcription with a named source, not a hand copy.

    python3 tools/item719-iq-grids.py <path-to-ggml-common.h> > nous/src/format/iq_grids.rs

Only the `GGML_COMMON_IMPL_C` variant of `iq1s_grid` is read (the `uint64_t` one the CPU
dequantizer uses); `iq1s_grid_gpu` is the CUDA packing of the same values and is not needed.
"""
import hashlib
import re
import sys

COMMIT = "af6528e6df5d798f7f1363ec1141699be0f638e2"
HEADER_SHA256 = "33667042e675da25d8ea0c6d5d0999506f1edfce2b7d97c2d78830ac5fb3fa46"

WANTED = [
    (
        "IQ2_XXS_GRID",
        "`IQ2_XXS`'s 256-entry lattice: eight unsigned magnitudes per entry, each one of `{8, 25, 43}`\n"
        "    (llama.cpp `iq2xxs_grid`, bytes little-endian in the `u64`). A code indexes the entry; the sign\n"
        "    comes from `KSIGNS_IQ2XS`.",
        "iq2xxs_grid",
        256,
        "u64",
    ),
    (
        "IQ2_XS_GRID",
        "`IQ2_XS`'s 512-entry lattice, the same three magnitudes (llama.cpp `iq2xs_grid`).",
        "iq2xs_grid",
        512,
        "u64",
    ),
    (
        "IQ2_S_GRID",
        "`IQ2_S`'s 1024-entry lattice, the same three magnitudes (llama.cpp `iq2s_grid`).",
        "iq2s_grid",
        1024,
        "u64",
    ),
    (
        "IQ1_S_GRID",
        "`IQ1_S`'s 2048-entry lattice of `{-1, 0, 1}` as bytes `ff`, `00`, `01` (llama.cpp `iq1s_grid`,\n"
        "    the CPU `uint64_t` form). The weight is `dl·(g + δ)`, so the kernel's int8 value is `8·(g + δ)`.",
        "iq1s_grid",
        2048,
        "u64",
    ),
    (
        "KSIGNS_IQ2XS",
        "The 128 sign patterns of the IQ2 carriers (llama.cpp `ksigns_iq2xs`): a 7-bit index selects one\n"
        "    byte whose bit `j` is the sign of lane `j`.",
        "ksigns_iq2xs",
        128,
        "u8",
    ),
    (
        "KMASK_IQ2XS",
        "The lane masks of the IQ2 sign bytes, bit `j` for lane `j` (llama.cpp `kmask_iq2xs`).",
        "kmask_iq2xs",
        8,
        "u8",
    ),
]


def table(lines, name):
    """The values of the FIRST `GGML_TABLE_BEGIN(.., name, ..) … GGML_TABLE_END()` declaration."""
    out, on = [], False
    for ln in lines:
        m = re.match(r"\s*GGML_TABLE_BEGIN\((\w+),\s*" + re.escape(name) + r",\s*(\w+)\)", ln)
        if m and not on:
            on, ty = True, m.group(1)
            continue
        if on:
            if "GGML_TABLE_END" in ln:
                return ty, out
            out += re.findall(r"0x[0-9a-fA-F]+|\b\d+\b", ln)
    raise SystemExit(f"table {name} not found")


def main():
    raw = open(sys.argv[1], "rb").read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HEADER_SHA256:
        raise SystemExit(f"{sys.argv[1]}: sha256 {digest} is not the pinned header's {HEADER_SHA256}")
    lines = raw.decode().split("\n")
    print("//! The IQ2/IQ1 lattice tables: FORMAT constants every model in the type indexes, transcribed")
    print("//! from llama.cpp `ggml/src/ggml-common.h` at `" + COMMIT + "` (sha256 `" + HEADER_SHA256 + "`)")
    print("//! by `tools/item719-iq-grids.py`, which refuses any other header. Regenerate with the tool;")
    print("//! do not edit here. The IQ2/IQ1 analogue of `KVALUES_IQ4NL`: a code is an index into a table")
    print("//! of eight int8 values, never a weight. `iq1s_grid` is the CPU `uint64_t` form (bytes `00`,")
    print("//! `01`, `ff`); the CUDA `iq1s_grid_gpu` packing of the same values is not needed here.")
    print("#![allow(clippy::unreadable_literal, reason = \"the tables are the header's hex literals, byte for byte\")]")
    for rust_name, doc, c_name, n, ty in WANTED:
        cty, vals = table(lines, c_name)
        if len(vals) != n:
            raise SystemExit(f"{c_name}: {len(vals)} values, expected {n}")
        if cty != ("uint64_t" if ty == "u64" else "uint8_t"):
            raise SystemExit(f"{c_name}: {cty}, expected uint{64 if ty == 'u64' else 8}_t")
        print()
        for dl in doc.rstrip().split("\n"):
            print("/// " + dl.strip() if dl.strip() else "///")
        print(f"pub const {rust_name}: [u{64 if ty == 'u64' else 8}; {n}] = [")
        per = 3 if ty == "u64" else 16
        for i in range(0, n, per):
            print("    " + ", ".join(vals[i : i + per]) + ",")
        print("];")
    print()
    print("/// `IQ1S_DELTA`: the IQ1_S grid offset, `1/8`, in units of the sub-block scale `d·(2·sc+1)`")
    print("/// (llama.cpp `IQ1S_DELTA`).")
    print("pub const IQ1S_DELTA: f32 = 0.125;")


if __name__ == "__main__":
    main()
