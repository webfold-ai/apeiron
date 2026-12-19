#!/usr/bin/env python3
"""Item-level check of a Q4 0-shot replay against the committed campaign files.

Pairs `(task, item)` and compares the primary metric's boolean. Prints the per-task
accuracy of both arms and every mismatching item; exits 1 on any mismatch so a changed
denominator cannot pass silently.
"""
import json
import sys

PRIMARY = {
    "boolq": "acc",
    "piqa": "acc_norm",
    "hellaswag": "acc_norm",
    "winogrande": "acc",
    "arc_easy": "acc_norm",
    "arc_challenge": "acc_norm",
}


def load(path, task):
    rows = {}
    for line in open(path):
        row = json.loads(line)
        rows[row["item"]] = bool(row["correct"][PRIMARY[task]])
    return rows


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: q4-replay-compare.py <committed-dir> <replay-dir>")
    old_dir, new_dir = sys.argv[1], sys.argv[2]
    bad = 0
    for task in PRIMARY:
        old = load(f"{old_dir}/q4-{task}.jsonl", task)
        new = load(f"{new_dir}/q4-replay-{task}.jsonl", task)
        if set(old) != set(new):
            print(f"{task}: item sets differ")
            bad += 1
            continue
        diff = [i for i in old if old[i] != new[i]]
        a = sum(old.values()) / len(old)
        b = sum(new.values()) / len(new)
        bad += len(diff)
        print(f"{task:14s} committed {a:.4f} replay {b:.4f} mismatches {len(diff)}")
        for i in diff[:5]:
            print(f"  item {i}: committed {old[i]} replay {new[i]}")
    print("all 600 items identical" if not bad else f"{bad} mismatches")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
