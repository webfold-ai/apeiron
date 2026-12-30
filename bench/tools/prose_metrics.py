#!/usr/bin/env python3
"""Paragraph metrics for the fixed WritingPrompts protocol.

Reads the JSONL written by `token_bank convex --prompt-file ... --out ...` and reports, per
generation, the four Phase 1 statistics:

- entity persistence: a capitalised, non-sentence-initial word introduced in the first 50
  generated tokens and repeated at or after token 150;
- prompt content-word retention: distinct prompt words (length >= 4, not a function word) that
  occur in the continuation;
- distinct-3: distinct word trigrams over continuation trigrams;
- copy rate: continuation word 8-grams that also occur in the prompt, plus the longest prompt
  word run copied verbatim.

The token index of a word comes from the per-token pieces stored in the JSONL, so "token 50" is
the model's token, not a word estimate. Entity detection is a capitalisation heuristic, not NER:
it is a fixed, reproducible proxy, and the note states that limitation.
"""

import argparse
import bisect
import collections
import json
import re
import statistics

WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")

# Function words and common sentence-initial capitals; an entity is a capitalised word outside
# this list that is not the first word of a sentence.
STOP = set(
    """a about after again all also am an and any are as at be because been before being but by
    can could did do does doing down each even ever every for from had has have having he her here
    hers herself him himself his how i if in into is it its itself just like me more most my
    myself no nor not now of off on once only or other our ours ourselves out over own same she
    should so some such than that the their theirs them themselves then there these they this
    those through to too under until up very was we were what when where which while who whom why
    will with would you your yours yourself yourselves""".split()
)

SENTENCE_START = set(
    """a an the he she they it we you i his her their its our your my this that these those there
    then but and so when after before as if at in on for with without from by to of not no yes
    what why how who where one two three mr mrs ms dr god""".split()
)


def words_with_spans(text):
    return [(m.group(0), m.start(), m.end()) for m in WORD.finditer(text)]


def token_starts(pieces):
    starts = []
    at = 0
    for piece in pieces:
        starts.append(at)
        at += len(piece)
    return starts, at


def token_of(starts, char):
    return max(0, bisect.bisect_right(starts, char) - 1)


def prompt_body(prompt):
    body = prompt
    if body.startswith("User:"):
        body = body[5:]
    marker = "\n\nAssistant:"
    if marker in body:
        body = body.split(marker, 1)[0]
    return body.strip()


def content_words(prompt):
    return {
        word.lower()
        for word, _, _ in words_with_spans(prompt_body(prompt))
        if len(word) >= 4 and word.lower() not in STOP
    }


def is_sentence_start(text, start):
    before = text[:start].rstrip()
    return not before or before[-1] in ".?!\n\"'“”"


def entities(text, starts):
    out = []
    for word, start, _ in words_with_spans(text):
        if word == "I" or word.lower() in STOP or word.lower() in SENTENCE_START:
            continue
        if not word[0].isupper():
            continue
        if is_sentence_start(text, start):
            continue
        out.append((word.lower(), token_of(starts, start)))
    return out


def trigrams(ws):
    return list(zip(ws, ws[1:], ws[2:]))


def shingles(ws, n):
    return {" ".join(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}


def longest_prompt_run(prompt_ws, cont_ws):
    # Dynamic programme on the smaller side; generations are 200 tokens, prompts are short.
    best = 0
    prev = [0] * (len(prompt_ws) + 1)
    for word in cont_ws:
        cur = [0] * (len(prompt_ws) + 1)
        for j, pword in enumerate(prompt_ws, 1):
            if word == pword:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def score(record):
    text = "".join(record["pieces"])
    starts, _ = token_starts(record["pieces"])
    ws = [w for w, _, _ in words_with_spans(text)]
    lower = [w.lower() for w in ws]
    ents = entities(text, starts)
    introduced = {name for name, tok in ents if tok < 50}
    late = {name for name, tok in ents if tok >= 150}
    persist = len(introduced & late) > 0
    content = content_words(record["prompt"])
    hits = content & set(lower)
    tri = trigrams(lower)
    distinct3 = len(set(tri)) / len(tri) if tri else 0.0
    prompt_ws = [w.lower() for w, _, _ in words_with_spans(prompt_body(record["prompt"]))]
    c8 = shingles(lower, 8)
    p8 = shingles(prompt_ws, 8)
    copy8 = len(c8 & p8) / len(c8) if c8 else 0.0
    lcs = longest_prompt_run(prompt_ws, lower)
    return {
        "entity_persist": int(persist),
        "entities": len(introduced),
        "retention": len(hits) / len(content) if content else 0.0,
        "distinct3": distinct3,
        "copy8": copy8,
        "lcs": lcs,
        "words": len(ws),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    per_file = []
    for path in args.files:
        rows = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(score(json.loads(line)))
        per_file.append((path, rows))
    keys = ["entity_persist", "entities", "retention", "distinct3", "copy8", "lcs"]
    print(f"label {args.label or args.files[0]}")
    for path, rows in per_file:
        summary = " ".join(f"{k} {statistics.fmean(r[k] for r in rows):.4f}" for k in keys)
        print(f"{path}: n {len(rows)} {summary}")
    all_rows = [r for _, rows in per_file for r in rows]
    summary = " ".join(f"{k} {statistics.fmean(r[k] for r in all_rows):.4f}" for k in keys)
    print(f"pooled: n {len(all_rows)} {summary}")
    print(
        "prompt pass rates:"
        f" entity>=1 {sum(r['entity_persist'] for r in all_rows) / len(all_rows):.3f}"
        f" retention>=0.60 {sum(r['retention'] >= 0.60 for r in all_rows) / len(all_rows):.3f}"
        f" copy8<0.15 {sum(r['copy8'] < 0.15 for r in all_rows) / len(all_rows):.3f}"
    )


if __name__ == "__main__":
    main()
