#!/usr/bin/env python3
"""Held-out coverage ceiling of the turn table on Dolly, without the tokenizer.

The turn table keys are n-grams (widths 1-8) of the `User: ... Assistant:` block, and a cell is
`(key, first answer token)`. A one-occurrence key counts only when it is the whole question; every
other key needs `u >= 2`, the same key followed by the same answer-first token at least twice.

This script bounds the fire rate of that rule on `dolly_val.txt` when the table is fitted on
`dolly_fit.txt`. It is a whitespace proxy, not the tokenizer: the exact numbers are `measured` for
this proxy and `model` for the token-level table.

    python3 bench/probes/turn_coverage.py \
        --fit ~/corpus/dolly_fit.txt --val ~/corpus/dolly_val.txt
"""

import argparse
import collections
import re


def turns(path):
    """Parse `User: ... Assistant: ...` blocks. The question is every line between the markers."""
    out = []
    question = None
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.lstrip("\x00 \t\r\n")
        if s.startswith("User:"):
            if question is not None:
                out.append(("\n".join(question).strip("\x00 \n"), ""))
            question = [s[5:].strip()]
        elif s.startswith("Assistant:"):
            if question is not None:
                out.append(("\n".join(question).strip("\x00 \n"), s[10:].strip()))
                question = None
        elif question is not None:
            question.append(line.rstrip("\x00\n"))
    if question is not None:
        out.append(("\n".join(question).strip("\x00 \n"), ""))
    return out


def words(text):
    return re.findall(r"\S+", text)


def first_line(question):
    return question.split("\n")[0].strip()


def grams(text, width=8):
    w = words(text)
    return {tuple(w[i : i + width]) for i in range(max(0, len(w) - width + 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--width", type=int, default=8)
    args = ap.parse_args()

    fit = turns(args.fit)
    val = turns(args.val)
    fit_q = [q for q, _ in fit]
    val_q = [q for q, _ in val]
    fit_set = set(fit_q)

    print(f"fit turns {len(fit)}  val turns {len(val)}  width {args.width}")

    exact = sum(1 for q in val_q if q in fit_set)
    exact_short = sum(
        1 for q in val_q if len(words(q)) <= args.width and q in fit_set
    )
    print(
        f"exact full block in fit: {exact}/{len(val_q)} = {exact / len(val_q):.4f}"
        f"  (<= {args.width} words: {exact_short})"
    )

    fit_first = collections.Counter(first_line(q) for q in fit_q)
    seen = sum(1 for q in val_q if fit_first[first_line(q)] > 0)
    seen2 = sum(1 for q in val_q if fit_first[first_line(q)] > 1)
    print(
        f"first line in fit: {seen}/{len(val_q)} = {seen / len(val_q):.4f}"
        f"  seen >= 2: {seen2} = {seen2 / len(val_q):.4f}"
    )

    # The cell's u is the count of one (key, first answer word). An upper bound on the table's
    # fire rate is any width-gram whose best first-answer count is >= 2.
    best = collections.defaultdict(collections.Counter)
    for question, answer in fit:
        first = words(answer)[0] if words(answer) else ""
        for g in grams(question, args.width):
            best[g][first] += 1
    any_seen = sum(1 for q in val_q if any(g in best for g in grams(q, args.width)))
    repeat = sum(
        1
        for q in val_q
        if any(best[g].most_common(1)[0][1] >= 2 for g in grams(q, args.width) if g in best)
    )
    print(
        f"any {args.width}-gram in fit: {any_seen}/{len(val_q)} = {any_seen / len(val_q):.4f}"
        f"  cell u >= 2: {repeat} = {repeat / len(val_q):.4f}"
    )

    lengths = [len(words(q)) for q in val_q]
    short = sum(1 for n in lengths if n <= args.width)
    print(
        f"val questions <= {args.width} words: {short}/{len(val_q)} = {short / len(val_q):.4f}"
        f"  median {sorted(lengths)[len(lengths) // 2]}"
    )


if __name__ == "__main__":
    main()
