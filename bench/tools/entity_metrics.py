#!/usr/bin/env python3
"""Entity and topic metrics that the prompt-unigram baseline cannot game.

The Phase 1 note used a capitalisation heuristic that counted `Assistant`, `WP` and
contractions as entities. On the prompt-weight sweep that heuristic reported 0.65 for a
configuration whose text is word salad; after removing format tokens and cutting the
continuation at the first `User:`/`Assistant:` role marker it reports 0.00.

This tool keeps the old number for comparison and adds four statistics with a stated
domain:

- `late_retention`: prompt content words (length >= 4, not a function word) present in the
  last 50 word tokens of the scored continuation. The old retention counted a prompt word
  anywhere in 200 tokens, so a burst at the start passed.
- `name_late`: the prompt's first proper name (or its head token) appears at or after
  generated token 100. Without `--names`, the detector is the capitalisation heuristic, which
  mistakes sentence-initial prompt verbs (`Based`, `Describe`, `Write`) for names.
- `role_escape`: the continuation emits `User:` or `Assistant:`. The scored text is cut at
  the first marker, because the marker is document format, not prose.
- `old_entity`: the Phase 1 heuristic, reproduced exactly, so the size of the artefact is
  visible in one table.

`--names FILE` reads `index<TAB>surface` lines and replaces the heuristic with the annotated
surface, using its head word (the last word) for the mention test. Prompts absent from the file
are excluded from `name_any`/`name_late`; `name_cov` then reports the annotated fraction.

The entity test is a mention test, not a binding test. A name can recur because the prompt
unigram raises it without any entity variable. There is no causal swap test yet: swapping
the prompt entity and measuring whether the continuation changes beyond the swapped token
is the test that would separate mention from binding. This tool does not claim to measure
property or premise persistence.
"""

import argparse
import bisect
import json
import re
import statistics

from prose_metrics import (
    SENTENCE_START,
    STOP,
    content_words,
    entities,
    prompt_body,
    token_starts,
    token_of,
    words_with_spans,
)

# Document-format markers that the Phase 1 entity heuristic counted as names.
FORMAT = {
    "assistant",
    "user",
    "wp",
    "pi",
    "eu",
    "nsfw",
    "ama",
    "tldr",
    "edit",
    "update",
    "op",
    "oc",
}

ROLE = re.compile(r"\b(?:Assistant|User)\s*:")


def truncate_at_role(text):
    """Cut the continuation at the first chat-role marker.

    The marker is the corpus's document separator. A model that emits it has left the
    paragraph, so the tokens after it are not scored as prose. The cut is reported rather
    than hidden: `role_escape` is the rate.
    """
    match = ROLE.search(text)
    if match is None:
        return text, False
    return text[: match.start()], True


def clean_entities(text):
    """Capitalised, non-sentence-initial tokens minus format markers and contractions."""
    out = []
    for word, start, _ in words_with_spans(text):
        lower = word.lower()
        if "'" in word or "’" in word:
            continue
        if lower in STOP or lower in SENTENCE_START or lower in FORMAT:
            continue
        if not word[0].isupper():
            continue
        before = text[:start].rstrip()
        if not before or before[-1] in ".?!\n\"'“”":
            continue
        out.append(lower)
    return out


def prompt_name(prompt):
    """The first proper name in the prompt body, or None.

    A single capitalised token is enough; `The Shyamalan prompt` yields `shyamalan`.
    """
    names = clean_entities(prompt_body(prompt))
    return names[0] if names else None


def count_word(text, needle):
    return sum(1 for word, _, _ in words_with_spans(text) if word.lower() == needle)


def head_word(surface):
    """The word the mention test tracks: the last word of `Elon Musk` is `musk`."""
    words = re.findall(r"[A-Za-z][A-Za-z'’-]*", surface)
    return words[-1].lower() if words else None


def score(record, annotated=None):
    raw = "".join(record["pieces"])
    text, escaped = truncate_at_role(raw)
    starts, _ = token_starts(record["pieces"])
    # Token index of every word in the scored text. The starts array covers the raw text;
    # a cut only removes a suffix, so the prefix indices stay valid.
    words = [(w, token_of(starts, s)) for w, s, _ in words_with_spans(text)]
    lower = [w.lower() for w, _ in words]

    old_entities = entities(raw, starts)
    old_intro = {name for name, tok in old_entities if tok < 50}
    old_late = {name for name, tok in old_entities if tok >= 150}
    old_persist = int(bool(old_intro & old_late))

    fixed = []
    for word, start, _ in words_with_spans(text):
        lower_word = word.lower()
        if "'" in word or "’" in word:
            continue
        if lower_word in STOP or lower_word in SENTENCE_START or lower_word in FORMAT:
            continue
        if not word[0].isupper():
            continue
        before = text[:start].rstrip()
        if not before or before[-1] in ".?!\n\"'“”":
            continue
        fixed.append((lower_word, token_of(starts, start)))
    fixed_intro = {name for name, tok in fixed if tok < 50}
    fixed_late = {name for name, tok in fixed if tok >= 150}

    content = content_words(record["prompt"])
    late_words = set(lower[-50:])
    late_hits = content & late_words

    if annotated is not None:
        surface = annotated.get(record.get("i"))
        name = head_word(surface) if surface else None
    else:
        name = prompt_name(record["prompt"])
    if name is None:
        name_any = None
        name_late = None
    else:
        # The name is lowercased; the continuation words keep their case. Comparing the two
        # directly made every proper name a miss, so `name_late` read 0.000 on runs that repeat
        # the name twenty times.
        positions = [tok for word, tok in words if word.lower() == name]
        name_any = int(bool(positions))
        name_late = int(bool(positions) and max(positions) >= 100)

    return {
        "old_entity": old_persist,
        "fixed_entity": int(bool(fixed_intro & fixed_late)),
        "name_any": name_any,
        "name_late": name_late,
        "late_retention": len(late_hits) / len(content) if content else 0.0,
        "retention": len(content & set(lower)) / len(content) if content else 0.0,
        "role_escape": int(escaped),
        "scored_tokens": len(text.split()),
        "words": len(lower),
    }


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--label", default="")
    ap.add_argument("--names", help="TSV of prompt index and annotated entity surface")
    args = ap.parse_args()
    annotated = None
    if args.names:
        annotated = {}
        with open(args.names, encoding="utf-8") as handle:
            for line in handle:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                index, surface = line.split("\t", 1)
                annotated[int(index)] = surface
    rows = []
    for path in args.files:
        with open(path, encoding="utf-8") as handle:
            rows.extend(
                score(json.loads(line), annotated) for line in handle if line.strip()
            )
    keys = [
        "old_entity",
        "fixed_entity",
        "name_any",
        "name_late",
        "retention",
        "late_retention",
        "role_escape",
        "scored_tokens",
    ]
    print(f"label {args.label or args.files[0]}  files {len(args.files)}  n {len(rows)}")
    print("  " + " ".join(f"{key} {mean(r[key] for r in rows):.4f}" for key in keys))
    names = sum(r["name_any"] is not None for r in rows)
    print(f"  name_cov {names / len(rows):.3f} ({names}/{len(rows)})")


if __name__ == "__main__":
    main()
