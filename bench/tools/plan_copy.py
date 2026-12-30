#!/usr/bin/env python3
"""Training-copy for the prompt-selected plan arm.

`prose_metrics.py` reports copy-8 against the prompt. The story plan reads a retrieved training
story, so the relevant copy statistic is against that plan, not the prompt. This tool reads the
`plan` field the generator writes beside each continuation and reports:

- `plan_copy8`: continuation word 8-grams that also occur in the plan;
- `plan_run`: the longest plan word run copied verbatim;
- `plan_head`: the fraction of the first 16 continuation words that occur in the plan in order.

A record without a `plan` field is a configuration that did not run the plan expert; it is counted
in `records` and skipped. The statistic is a copy proxy, not a training-data membership test: a
common 8-gram can occur in the plan by chance, as it can in the prompt.
"""

import argparse
import json
import re

WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")


def words(text):
    return [m.group(0).lower() for m in WORD.finditer(text)]


def shingles(ws, n):
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def longest_run(plan, cont):
    best = 0
    prev = [0] * (len(plan) + 1)
    for word in cont:
        cur = [0] * (len(plan) + 1)
        for j, pword in enumerate(plan, 1):
            if word == pword:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    args = ap.parse_args()
    rows = []
    skipped = 0
    for path in args.records:
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "plan" not in record:
                skipped += 1
                continue
            cont = words(record["cont"])
            plan = words(record["plan"])
            c8 = shingles(cont, 8)
            p8 = shingles(plan, 8)
            head = cont[:16]
            at = 0
            for word in head:
                if at < len(plan) and plan[at] == word:
                    at += 1
            rows.append(
                {
                    "plan_copy8": len(c8 & p8) / len(c8) if c8 else 0.0,
                    "plan_run": longest_run(plan, cont),
                    "plan_head": at / len(head) if head else 0.0,
                    "plan_words": len(plan),
                    "words": len(cont),
                }
            )
    if not rows:
        print(f"records {skipped} without a plan field; nothing scored")
        return
    mean = lambda key: sum(r[key] for r in rows) / len(rows)
    runs = [r["plan_run"] for r in rows]
    print(
        f"records {len(rows)} (+{skipped} skipped), "
        f"plan_copy8 {mean('plan_copy8'):.4f}, "
        f"plan_run {mean('plan_run'):.2f} words "
        f"(min {min(runs)}, max {max(runs)}, at-or-above-16 {sum(r >= 16 for r in runs)}), "
        f"plan_head {mean('plan_head'):.3f}, "
        f"plan_words {mean('plan_words'):.0f}"
    )


if __name__ == "__main__":
    main()
