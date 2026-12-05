#!/usr/bin/env python3
"""Item-level paired flips between two 0-shot arms, with the exact binomial p.

Both arms score the same 600 items in the same order. A flip is a pair where exactly one
arm's primary metric is correct. Under the null the discordant pairs are fair coin flips;
`p` is the exact two-sided binomial probability of a split at least this lopsided.
"""
import json
import math
import sys

PRIMARY = {
    "boolq": "acc",
    "piqa": "acc_norm",
    "hellaswag": "acc_norm",
    "winogrande": "acc",
    "arc_easy": "acc_norm",
    "arc_challenge": "acc_norm",
}


def load(directory, arm):
    rows = {}
    for task in PRIMARY:
        for line in open(f"{directory}/{arm}-{task}.jsonl"):
            row = json.loads(line)
            rows[(task, row["item"])] = float(bool(row["correct"][PRIMARY[task]]))
    return rows


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: flips.py <dir> <arm-a> <arm-b>")
    directory, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
    xa, xb = load(directory, a), load(directory, b)
    if set(xa) != set(xb):
        raise SystemExit("the arms do not score the same (task, item) keys")
    only_a = sum(1 for key in xa if xa[key] and not xb[key])
    only_b = sum(1 for key in xa if xb[key] and not xa[key])
    both = sum(1 for key in xa if xa[key] and xb[key])
    neither = len(xa) - only_a - only_b - both
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    p = min(1.0, 2 * tail)
    print(f"{a}-only {only_a}  {b}-only {only_b}  both {both}  neither {neither}  items {len(xa)}")
    print(f"exact two-sided binomial p {p:.6f} over {n} discordant pairs")


if __name__ == "__main__":
    main()
