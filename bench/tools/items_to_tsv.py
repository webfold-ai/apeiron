#!/usr/bin/env python3
"""Convert lm-eval-format JSONL items to the tab-separated input of `examples/bench_items.rs`.

The canonical item files stay JSONL; this adapter exists so the Rust scorer needs no JSON
dependency. One output row is one candidate:

    task \t item \t gold \t norm_len \t prompt_hex \t continuation_hex

`task`, `item`, `gold` and `norm_len` are copied from the JSON object. `prompt` and
`continuation` are UTF-8, hex-encoded so tabs and newlines survive. Rows keep the input order, so
all candidates of an item are adjacent.

Usage:
    python3 bench/tools/items_to_tsv.py --items bench/mmlu/mmlu-200.jsonl \
        --out bench/mmlu/mmlu-200.tsv
    python3 bench/tools/items_to_tsv.py --items bench/quality/items/*.jsonl \
        --out bench/quality/items/all.tsv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def convert(paths: list[Path], out: Path) -> dict:
    rows = 0
    items = 0
    tasks: set[str] = set()
    digest = hashlib.sha256()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for path in paths:
            digest.update(path.read_bytes())
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                item = json.loads(line)
                task = str(item["task"])
                index = int(item["item"])
                gold = int(item["gold"])
                candidates = item["candidates"]
                if not candidates:
                    raise SystemExit(f"{path}: item {index}: no candidates")
                if not 0 <= gold < len(candidates):
                    raise SystemExit(f"{path}: item {index}: gold outside candidates")
                tasks.add(task)
                items += 1
                for candidate in candidates:
                    prompt = candidate["prompt"].encode("utf-8").hex()
                    continuation = candidate["continuation"].encode("utf-8").hex()
                    norm_len = int(candidate["norm_len"])
                    if norm_len <= 0:
                        raise SystemExit(f"{path}: item {index}: norm_len <= 0")
                    handle.write(
                        f"{task}\t{index}\t{gold}\t{norm_len}\t{prompt}\t{continuation}\n"
                    )
                    rows += 1
    return {
        "items": items,
        "rows": rows,
        "tasks": sorted(tasks),
        "out": str(out),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "sources_sha256": digest.hexdigest(),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = convert(args.items, args.out)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
