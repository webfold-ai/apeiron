#!/usr/bin/env python3
"""ClimbMix parquet shards -> one flat byte stream with NUL document boundaries.

The source is `karpathy/climbmix-400b-shuffle` (NVIDIA ClimbMix, CC-BY-NC-4.0). Each
parquet file holds a `text` column; this script concatenates the rows as UTF-8 bytes and
writes one `0x00` after each document. NUL is the stream's reset symbol and does not occur
in the source text; if it does, it is replaced by a space so the boundary stays unique.

Usage:
  python3 2026-11-28-climbmix.py --out train.bin shard_00000.parquet ...
  python3 2026-11-28-climbmix.py --out val.bin --limit 83886080 shard_00019.parquet
"""

import argparse
import hashlib
import pathlib
import sys

import pyarrow.parquet as pq


def extract(paths: list[pathlib.Path], out: pathlib.Path, limit: int | None) -> None:
    digest = hashlib.sha256()
    written = 0
    documents = 0
    replaced = 0
    with out.open("wb") as sink:
        for path in paths:
            parquet = pq.ParquetFile(path)
            for group in range(parquet.metadata.num_row_groups):
                column = parquet.read_row_group(group, columns=["text"]).column("text")
                for text in column.to_pylist():
                    body = text.encode("utf-8")
                    if b"\x00" in body:
                        replaced += body.count(b"\x00")
                        body = body.replace(b"\x00", b" ")
                    sink.write(body)
                    sink.write(b"\x00")
                    digest.update(body)
                    digest.update(b"\x00")
                    written += len(body) + 1
                    documents += 1
                    if limit is not None and written >= limit:
                        break
                if limit is not None and written >= limit:
                    break
            print(f"{path.name}: {documents} documents, {written} bytes so far", file=sys.stderr)
            if limit is not None and written >= limit:
                break
    print(
        f"{out}: {written} bytes, {documents} documents, {replaced} NULs replaced, "
        f"sha256 {digest.hexdigest()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("shards", type=pathlib.Path, nargs="+")
    args = parser.parse_args()
    extract(args.shards, args.out, args.limit)


if __name__ == "__main__":
    main()
