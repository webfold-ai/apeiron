#!/usr/bin/env python3
"""Repair spaces removed before contraction words by the WritingPrompts normalizer.

The normalizer that produced `wp_train.txt` collapsed the space before a contraction word, so
`laughter won't` became `laughterwon't` and `rain doesn't` became `raindoesn't`. This script finds a
known contraction word glued to a preceding alphabetic run and restores the space. A legitimate
contraction (`won't`, `it's`, `I'm`, `John's`) is left alone: the known-word check is on the whole
matched form, and a possessive whose stem is not a contraction is not split.

Usage:
  python3 repair_wp.py --in wp_train.txt --out wp_train.fixed.txt [--sample N]
"""

import argparse
import re

# Contraction words whose left boundary can be lost. Keys are lower-case.
CONTRACTIONS = {
    "won't", "can't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "hasn't", "haven't", "hadn't", "shouldn't", "wouldn't", "couldn't", "mustn't", "needn't",
    "shan't", "ain't",
    "it's", "that's", "what's", "who's", "there's", "here's", "where's", "when's", "why's",
    "how's", "he's", "she's", "let's", "one's",
    "you're", "we're", "they're", "who're",
    "i've", "you've", "we've", "they've", "could've", "should've", "would've", "might've",
    "must've",
    "i'll", "you'll", "he'll", "she'll", "we'll", "they'll", "it'll", "that'll", "who'll",
    "i'd", "you'd", "he'd", "she'd", "we'd", "they'd", "it'd", "that'd", "who'd",
    "i'm",
}
# Longest first, so `doesn't` is tried before `n't`.
BY_LENGTH = sorted(CONTRACTIONS, key=len, reverse=True)
PATTERN = re.compile(r"([A-Za-z]+)(n't|'s|'t|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE)


def repair_word(match):
    letters = match.group(1)
    suffix = match.group(2)
    whole = letters + suffix
    if whole.lower() in CONTRACTIONS:
        return whole
    # Find the longest contraction word that is a suffix of `letters + suffix` and starts after at
    # least one preceding letter.
    low = whole.lower()
    for word in BY_LENGTH:
        if low.endswith(word) and len(low) > len(word):
            cut = len(whole) - len(word)
            if 0 < cut < len(whole):
                head = whole[:cut]
                tail = whole[cut:]
                if head and head[-1].isalpha():
                    return head + " " + tail
    return whole


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()
    text = open(args.src, encoding="utf-8", errors="replace").read()
    fixed, count = PATTERN.subn(repair_word, text)
    if args.sample:
        shown = 0
        for m in PATTERN.finditer(text):
            rep = repair_word(m)
            if rep != m.group(0):
                lo = max(0, m.start() - 40)
                hi = min(len(text), m.end() + 40)
                print(repr(text[lo:hi]))
                print(" ->", repr(text[lo:m.start()] + rep + text[m.end():hi]))
                shown += 1
                if shown >= args.sample:
                    break
    with open(args.dst, "w", encoding="utf-8") as handle:
        handle.write(fixed)
    print(f"{args.src}: {count} contraction matches, wrote {args.dst}")


if __name__ == "__main__":
    main()
